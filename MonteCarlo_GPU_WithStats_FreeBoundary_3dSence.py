# 统计功能（逃逸/吸收/耗尽）
# stats[scene_idx, 0] = 逃逸数量
# stats[scene_idx, 1] = 吸收数量
# stats[scene_idx, 2] = MAX_STEPS 耗尽数量
import numpy as np
import h5py
import matplotlib.pyplot as plt
from numba import cuda, float32, int32, types
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_uniform_float32
import math
from scipy.constants import Stefan_Boltzmann as sigma_SB
import time
import matplotlib.patheffects as path_effects

# ================== 全局配置 ==================
SCENE_SIZE = 1.0  # 场景立方体尺寸（米）
GRID_SIZE = 32  # 辐射场网格分辨率
MAX_SPHERES = 10  # 单个场景最大球体数
MAX_STEPS = 500  # 光子最大弹跳次数
SAFE_DISTANCE = 0.05  # 球体最小间距
# CUDA配置
THREADS_PER_BLOCK = 256
SPHERE_PARAMS_DIM = 8  # [cx, cy, cz, radius, alpha, sigma, n, temperature]

# 场景沙盒尺寸：（方形） 原点至空间坐标（X，Y，Z）
box_bounds_host = np.array([0.0, SCENE_SIZE] * 3, dtype=np.float32)
# 气体介质参数：（'alpha','sigma','n','temperature'）
gas_params_host = np.array([0.001, 0.0001, 1.0, 300.0], dtype=np.float32)

TOTAL_SCENES = 1000
MINI_BATCH_SIZE = 16
NUM_PHOTONS = 10000000  # 每个场景追踪的光子数
factor = 1e3
# 创建HDF5文件
Data_Name = "training_data_GPU_1000_3D_grid32.h5"
# Data_Name = "training_data_GPU_5000_3D_grid32.h5"

# 参数范围配置
PARAM_RANGES = {
    'num_spheres': (1, MAX_SPHERES),  # 适当减少最大数量保证生成可行性
    'radius': (0.02, 0.08),  # 调整半径范围
    'alpha': (1e-4 * factor, 1e-3 * factor),
    'sigma': (1e-3 * factor, 1e-2 * factor),
    'n': (1.3, 2.0),
    'temperature': (300.0, 10000.0)  # 调整温度范围
}
# 复制到设备全局内存
d_box_bounds = cuda.to_device(box_bounds_host)
d_gas_params = cuda.to_device(gas_params_host)


# ================== 数据结构 ==================
class Sphere:
    """三维球体参数容器"""

    def __init__(self, center, radius, alpha, sigma, n, temperature):
        self.center = np.array(center, dtype=np.float32)
        self.radius = np.float32(radius)
        self.alpha = np.float32(alpha)
        self.sigma = np.float32(sigma)
        self.n = np.float32(n)
        self.temperature = np.float32(temperature)

    def to_dict(self):
        return {k: getattr(self, k) for k in ['center', 'radius', 'alpha', 'sigma', 'n', 'temperature']}


# ================== 设备端核心函数 ==================
@cuda.jit(device=True)
def device_is_in_sphere(pos, spheres, num_spheres):
    """判断点是否在任意球体内"""
    for i in range(num_spheres):
        dx = pos[0] - spheres[i][0]
        dy = pos[1] - spheres[i][1]
        dz = pos[2] - spheres[i][2]
        if dx * dx + dy * dy + dz * dz <= spheres[i][3] ** 2:
            return i
    return -1


@cuda.jit(device=True)
def device_random_direction(state, scene_idx, photon_idx):
    """生成各向同性随机方向"""
    seed = scene_idx * NUM_PHOTONS + photon_idx
    phi = 2 * math.pi * xoroshiro128p_uniform_float32(state, seed)
    z = 2 * xoroshiro128p_uniform_float32(state, seed + 1) - 1
    r = math.sqrt(1 - z * z)
    return (r * math.cos(phi), r * math.sin(phi), z)


@cuda.jit(device=True)
def device_generate_sphere_position(sphere, u0, u1, u2):
    """在球体内生成均匀分布位置"""

    r = sphere[3] * (u0 ** (1.0 / 3.0))
    theta = math.acos(2 * u1 - 1)
    phi = 2 * math.pi * u2
    return (
        sphere[0] + r * math.sin(theta) * math.cos(phi),
        sphere[1] + r * math.sin(theta) * math.sin(phi),
        sphere[2] + r * math.cos(theta)
    )


@cuda.jit(device=True)
def device_compute_intersections(pos, dir, spheres, num_spheres, box_bounds):
    """精确计算最近碰撞点（球体/墙壁）"""
    min_t = math.inf
    hit_idx = -1
    normal = cuda.local.array(3, float32)
    is_sphere = False

    # 球体碰撞检测
    for i in range(num_spheres):
        cx, cy, cz, r = spheres[i][0], spheres[i][1], spheres[i][2], spheres[i][3]
        ox = pos[0] - cx
        oy = pos[1] - cy
        oz = pos[2] - cz

        a = dir[0] ** 2 + dir[1] ** 2 + dir[2] ** 2
        b = 2.0 * (dir[0] * ox + dir[1] * oy + dir[2] * oz)
        c = ox ** 2 + oy ** 2 + oz ** 2 - r ** 2

        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            continue

        sqrt_disc = math.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)

        t = min(t1, t2) if t1 > 1e-8 and t2 > 1e-8 else max(t1, t2)
        if t > 1e-8 and t < min_t:
            min_t = t
            hit_idx = i
            is_sphere = True
            # 计算法向量
            intersect_pos = (pos[0] + dir[0] * t, pos[1] + dir[1] * t, pos[2] + dir[2] * t)
            normal[0] = (intersect_pos[0] - cx) / r
            normal[1] = (intersect_pos[1] - cy) / r
            normal[2] = (intersect_pos[2] - cz) / r

    # 墙壁碰撞检测
    wall_t = math.inf
    wall_face = -1
    for axis in range(3):
        if dir[axis] == 0.0:
            continue

        t1 = (box_bounds[2 * axis] - pos[axis]) / dir[axis]
        t2 = (box_bounds[2 * axis + 1] - pos[axis]) / dir[axis]

        t = min(t1, t2) if (t1 > 1e-8 and t2 > 1e-8) else max(t1, t2)
        if t > 1e-8 and t < wall_t:
            wall_t = t
            wall_face = 2 * axis + (1 if t == t2 else 0)

    return (min_t if min_t < wall_t else wall_t,
            hit_idx if min_t < wall_t else wall_face,
            normal if min_t < wall_t else cuda.local.array(3, float32),
            is_sphere)

@cuda.jit(device=True)
def device_fresnel_reflectance(n1, n2, cos_theta):
    """修正后的菲涅尔反射率计算"""
    # 计算入射角正弦
    sin_theta_sq = max(1.0 - cos_theta * cos_theta, 0.0)
    sin_theta = math.sqrt(sin_theta_sq)

    # 全反射条件判断
    if n1 > n2 and sin_theta > (n2 / n1):
        return 1.0

    # 计算折射角正弦和余弦
    sin_t = (n1 / n2) * sin_theta
    if sin_t >= 1.0:  # 全反射条件再次检查
        return 1.0

    cos_t = math.sqrt(max(1.0 - sin_t * sin_t, 0.0))

    # 分别计算两个偏振分量
    # 垂直偏振分量 (s-polarization)
    numerator_s = n1 * cos_theta - n2 * cos_t
    denominator_s = n1 * cos_theta + n2 * cos_t
    if abs(denominator_s) < 1e-8:
        r_s = 1.0
    else:
        r_s = (numerator_s / denominator_s) ** 2

    # 平行偏振分量 (p-polarization) - 使用正确的分母
    numerator_p = n2 * cos_theta - n1 * cos_t
    denominator_p = n2 * cos_theta + n1 * cos_t
    if abs(denominator_p) < 1e-8:
        r_p = 1.0
    else:
        r_p = (numerator_p / denominator_p) ** 2

    # 非偏振光取平均
    return (r_s + r_p) / 2.0

@cuda.jit(device=True)
def device_refract(dir, normal, n1, n2):
    """修正后的折射计算函数 - 解决横纹问题版本"""
    new_dir = cuda.local.array(3, float32)
    is_total_reflect = False

    # 计算入射角余弦，并判断光线进入还是离开介质
    cos_theta = dir[0] * normal[0] + dir[1] * normal[1] + dir[2] * normal[2]

    # 使用局部法线，避免修改输入参数
    local_normal = cuda.local.array(3, float32)
    local_normal[0] = normal[0]
    local_normal[1] = normal[1]
    local_normal[2] = normal[2]

    # 确保法线方向与光线入射方向相对（即cos_theta应为负值表示入射）
    if cos_theta > 0.0:
        # 如果cos_theta为正，说明法线方向与光线同侧，需要翻转法线
        local_normal[0] = -local_normal[0]
        local_normal[1] = -local_normal[1]
        local_normal[2] = -local_normal[2]
        cos_theta = -cos_theta  # 修正cos_theta为负值

    # 计算折射率比例和临界条件
    ratio = n1 / n2
    sin_theta_sq = 1.0 - cos_theta * cos_theta
    sin_theta = math.sqrt(max(sin_theta_sq, 0.0))

    # 检查是否发生全反射
    if ratio * sin_theta > 1.0:
        # 全反射情况 - 使用反射公式
        new_dir[0] = dir[0] - 2 * cos_theta * local_normal[0]
        new_dir[1] = dir[1] - 2 * cos_theta * local_normal[1]
        new_dir[2] = dir[2] - 2 * cos_theta * local_normal[2]
        is_total_reflect = True
    else:
        # 正常折射情况
        cos_phi = math.sqrt(max(1.0 - (ratio * ratio * sin_theta_sq), 0.0))

        new_dir[0] = ratio * dir[0] + (ratio * cos_theta - cos_phi) * local_normal[0]
        new_dir[1] = ratio * dir[1] + (ratio * cos_theta - cos_phi) * local_normal[1]
        new_dir[2] = ratio * dir[2] + (ratio * cos_theta - cos_phi) * local_normal[2]

    # 对所有出射方向进行归一化（反射和折射都需要）
    norm = math.sqrt(new_dir[0] ** 2 + new_dir[1] ** 2 + new_dir[2] ** 2)
    if norm > 1e-6:  # 避免除零
        new_dir[0] /= norm
        new_dir[1] /= norm
        new_dir[2] /= norm
    else:
        # 归一化失败时回退为反射方向
        new_dir[0] = dir[0]
        new_dir[1] = dir[1]
        new_dir[2] = dir[2]
        is_total_reflect = True  # 强制标记为全反射

    return new_dir, is_total_reflect


# ================== CUDA核函数 ==================
@cuda.jit
def batch_trace_kernel(spheres_batch, num_spheres_list, rng_states, output_batch,
                       box_bounds, gas_params, stats, batch_size, num_photons_per_scene):
    """支持动态批次大小的批量追踪核函数"""
    global_idx = cuda.grid(1)
    total_photons = batch_size * num_photons_per_scene

    if global_idx >= total_photons:
        return

    scene_idx = global_idx // num_photons_per_scene  # 当前批次中的场景索引
    photon_idx = global_idx % num_photons_per_scene  # 光子索引
    num_spheres = num_spheres_list[scene_idx]

    # 将球体数据加载到共享内存
    spheres = cuda.shared.array(shape=(MAX_SPHERES, SPHERE_PARAMS_DIM), dtype=float32)
    if cuda.threadIdx.x < MAX_SPHERES:
        for j in range(SPHERE_PARAMS_DIM):
            spheres[cuda.threadIdx.x, j] = spheres_batch[scene_idx, cuda.threadIdx.x, j]
    cuda.syncthreads()

    # 光子状态初始化
    pos = cuda.local.array(3, float32)
    dir = cuda.local.array(3, float32)
    energy = 1.0  # 初始光子能量
    Min_energy=1e-3
    # medium = 0  # 介质状态：0-气体，1-固体

    # 生成初始位置
    init_pos, init_medium = device_initialize_photon(
        spheres, num_spheres, rng_states, scene_idx, photon_idx, gas_params)
    pos[0], pos[1], pos[2] = init_pos
    medium = init_medium

    # 生成初始方向
    dir[0], dir[1], dir[2] = device_random_direction(rng_states, scene_idx, photon_idx)


    # 光子追踪主循环
    step_count = 0
    while step_count < MAX_STEPS and energy > Min_energy:
        step_count += 1
        escaped = False
        absorbed = False

        # 获取当前介质参数
        current_sphere = -1
        if medium == 1:
            current_sphere = device_is_in_sphere(pos, spheres, num_spheres)
            if current_sphere == -1:  # 错误状态恢复
                medium = 0
                continue
            alpha = spheres[current_sphere, 4]
            sigma = spheres[current_sphere, 5]
            # n = spheres[current_sphere, 6]
        else:
            alpha = gas_params[0]
            sigma = gas_params[1]
            # n = gas_params[2]

        # 计算自由程
        beta = alpha + sigma
        if beta < 0.0:
            break
        if beta == 0:
            free_path = float('inf')
        else:
            free_path = max(-math.log(xoroshiro128p_uniform_float32(rng_states, global_idx)) / beta, 0.001)

        rnd_num = xoroshiro128p_uniform_float32(rng_states, global_idx)
        # 碰撞检测
        hit_t, hit_info, normal, is_sphere = device_compute_intersections(
            pos, dir, spheres, num_spheres, box_bounds)
        if free_path <= hit_t:  # 体积相互作用
            device_record_path(pos, dir, free_path, output_batch, scene_idx, energy)

            # 吸收判断
            if beta > 0 and rnd_num < (alpha / beta):
                absorbed = True
                break
            # 各向同性散射
            dir[0], dir[1], dir[2] = device_random_direction(rng_states, scene_idx, photon_idx)

            # 更新光子位置
            pos[0] += dir[0] * free_path
            pos[1] += dir[1] * free_path
            pos[2] += dir[2] * free_path
        else: # 边界碰撞
            device_record_path(pos, dir, hit_t, output_batch, scene_idx, energy)

            if is_sphere:  # 球体表面交互
                # 吸收判断
                if beta > 0 and rnd_num < (alpha / beta):
                    absorbed = True
                    break
                sphere_idx = hit_info
                sphere_n = spheres[sphere_idx, 6]
                if medium == 0:
                    # 光子从气体射向球体
                    n_incident = gas_params[2]  # 入射侧：气体
                    n_transmitted = sphere_n  # 折射侧：球体
                else:
                    # 光子从球体内部射向气体
                    n_incident = sphere_n  # 入射侧：球体
                    n_transmitted = gas_params[2]  # 折射侧：气体
                # 计算反射率
                cos_theta = dir[0] * normal[0] + dir[1] * normal[1] + dir[2] * normal[2]
                R = device_fresnel_reflectance(n_incident, n_transmitted, cos_theta)
                R_rd=xoroshiro128p_uniform_float32(rng_states, global_idx)
                if R_rd < R:  # 反射
                    dir[0] -= 2 * cos_theta * normal[0]
                    dir[1] -= 2 * cos_theta * normal[1]
                    dir[2] -= 2 * cos_theta * normal[2]
                else:  # 折射
                    new_dir, is_total_reflect = device_refract(dir, normal, n_incident, n_transmitted)
                    if not is_total_reflect:
                        # 正常折射：应用新方向并切换介质
                        dir[0] = new_dir[0]
                        dir[1] = new_dir[1]
                        dir[2] = new_dir[2]
                        medium = 1 - medium  # 切换介质状态
                    else:
                        # 全反射：按反射处理，不切换介质
                        dir[0] = new_dir[0]  # 此时new_dir已经是反射方向
                        dir[1] = new_dir[1]
                        dir[2] = new_dir[2]
                        # 注意：全反射时不切换medium！
                    # 更新光子位置
                pos[0] += dir[0] * hit_t
                pos[1] += dir[1] * hit_t
                pos[2] += dir[2] * hit_t

            else:  # 墙壁碰撞
                # 检查是否从任何墙壁逃逸
                if (hit_info == 0 or hit_info == 1 or  # x方向墙壁
                        hit_info == 2 or hit_info == 3 or  # y方向墙壁
                        hit_info == 4 or hit_info == 5):  # z方向墙壁
                    escaped = True
                    break


    # --- 状态统计计数 ---
    if escaped:
        cuda.atomic.add(stats, (scene_idx, 0), 1)
    elif absorbed:
        cuda.atomic.add(stats, (scene_idx, 1), 1)
    else:
        cuda.atomic.add(stats, (scene_idx, 2), 1)

@cuda.jit(device=True)
def device_get_current_medium(pos, spheres, num_spheres, gas_params):
    """基于当前位置判断当前介质"""
    # 检查是否在任意球体内
    sphere_idx = device_is_in_sphere(pos, spheres, num_spheres)
    if sphere_idx >= 0:
        return 1, sphere_idx  # 在球体中，返回球体索引
    else:
        return 0, -1  # 在气体中
# ================== 新增设备函数 ==================
@cuda.jit(device=True)
def device_record_path(start_pos, dir, distance, output_batch, scene_idx, path_energy):
    """优化的路径记录方法：避免重复计数"""
    max_distance = math.sqrt(3) * SCENE_SIZE * 2
    distance = min(distance, max_distance)
    # 计算步长，确保每个体素至少被采样一次
    step_size = SCENE_SIZE / GRID_SIZE / 2.0
    num_steps = max(1, int(distance / step_size))

    # 初始化前一个体素坐标（使用特殊值表示未初始化）
    prev_xi = -1
    prev_yi = -1
    prev_zi = -1

    for i in range(num_steps + 1):
        t = i * step_size
        if t > distance:
            t = distance

        # 计算当前位置
        current_pos = cuda.local.array(3, float32)
        current_pos[0] = start_pos[0] + dir[0] * t
        current_pos[1] = start_pos[1] + dir[1] * t
        current_pos[2] = start_pos[2] + dir[2] * t
        # 严格边界检查
        if (current_pos[0] < 0 or current_pos[0] >= SCENE_SIZE or
            current_pos[1] < 0 or current_pos[1] >= SCENE_SIZE or
            current_pos[2] < 0 or current_pos[2] >= SCENE_SIZE):
            continue
        # 计算体素坐标
        x = max(0.0, min(SCENE_SIZE - 1e-6, current_pos[0])) / SCENE_SIZE
        y = max(0.0, min(SCENE_SIZE - 1e-6, current_pos[1])) / SCENE_SIZE
        z = max(0.0, min(SCENE_SIZE - 1e-6, current_pos[2])) / SCENE_SIZE
        xi = int(x * GRID_SIZE)
        yi = int(y * GRID_SIZE)
        zi = int(z * GRID_SIZE)
        # 检查是否在网格范围内
        if not (0 <= xi < GRID_SIZE and 0 <= yi < GRID_SIZE and 0 <= zi < GRID_SIZE):
            continue
        # 只有当体素发生变化时才记录
        if xi != prev_xi or yi != prev_yi or zi != prev_zi:
            cuda.atomic.add(output_batch, (scene_idx, xi, yi, zi), path_energy)
            prev_xi, prev_yi, prev_zi = xi, yi, zi
# ================== 设备端核心函数 ==================
@cuda.jit(device=True)
def device_initialize_photon(spheres, num_spheres, state, scene_idx, photon_idx, gas_params):
    """基于发射率的正确概率计算"""
    global_idx = scene_idx * NUM_PHOTONS + photon_idx

    # 使用合理的表面发射率（物理常数，非计算值）
    surface_emissivity = 0.9  # 典型表面发射率

    # 计算每个球体的"发射权重" = 发射率 × 表面积
    total_weight = 0.0
    weights = cuda.local.array(MAX_SPHERES, float32)

    for i in range(num_spheres):
        area = 4.0 * math.pi * spheres[i][3] * spheres[i][3]
        temperature = spheres[i][7]  # 温度
        weight = surface_emissivity * area * (temperature ** 4)
        weights[i] = weight
        total_weight += weight

    # 气体发射权重（如果气体有吸收）
    gas_weight = 0.0
    if gas_params[0] > 0:  # 如果气体有吸收系数
        gas_volume = SCENE_SIZE ** 3
        # 减去球体占据的体积
        for i in range(num_spheres):
            gas_volume -= (4.0 / 3.0) * math.pi * spheres[i][3] ** 3
        gas_temperature = gas_params[3]  # 气体温度
        gas_weight = gas_params[0] * gas_volume * (gas_temperature ** 4)  # 与吸收系数和体积成正比

    total_weight += gas_weight

    if total_weight <= 1e-10:
        return (SCENE_SIZE * 0.5, SCENE_SIZE * 0.5, SCENE_SIZE * 0.5), 0

    # 按权重比例选择发射源
    rand = xoroshiro128p_uniform_float32(state, global_idx)
    accum = 0.0

    # 先检查气体发射
    if gas_weight > 0:
        accum += gas_weight / total_weight
        if rand <= accum:
            """在气体体积内生成均匀分布的位置（避开球体）"""
            for attempt in range(100):  # 最多尝试100次
                x = xoroshiro128p_uniform_float32(state, global_idx + attempt * 3) * SCENE_SIZE
                y = xoroshiro128p_uniform_float32(state, global_idx + attempt * 3 + 1) * SCENE_SIZE
                z = xoroshiro128p_uniform_float32(state, global_idx + attempt * 3 + 2) * SCENE_SIZE

                pos = (x, y, z)
                if device_is_in_sphere(pos, spheres, num_spheres) == -1:
                    return pos, 0

            # 回退到安全位置
            return (SCENE_SIZE * 0.5, SCENE_SIZE * 0.5, SCENE_SIZE * 0.5), 0

    # 检查球体发射
    for i in range(num_spheres):
        accum += weights[i] / total_weight
        if rand <= accum:
            return device_generate_sphere_surface_position(spheres[i], state, global_idx), 1

    return device_generate_sphere_surface_position(spheres[0], state, global_idx), 1

@cuda.jit(device=True)
def device_generate_sphere_surface_position(sphere, state, global_idx):
    """在球体表面生成均匀分布的位置，并向内轻微偏移"""
    # 生成球面均匀分布的角度
    theta = math.acos(2.0 * xoroshiro128p_uniform_float32(state, global_idx) - 1.0)
    phi = 2.0 * math.pi * xoroshiro128p_uniform_float32(state, global_idx + 1)

    # 计算球面上的点
    x0 = sphere[0] + sphere[3] * math.sin(theta) * math.cos(phi)
    y0 = sphere[1] + sphere[3] * math.sin(theta) * math.sin(phi)
    z0 = sphere[2] + sphere[3] * math.cos(theta)

    # 计算从球心到表面点的方向向量
    dx = x0 - sphere[0]
    dy = y0 - sphere[1]
    dz = z0 - sphere[2]
    norm = math.sqrt(dx*dx + dy*dy + dz*dz)
    # 归一化
    dx /= norm
    dy /= norm
    dz /= norm

    # 偏移一个很小的距离（例如，球半径的0.001倍）
    offset = sphere[3] * 0.1
    x = x0 - dx * offset
    y = y0 - dy * offset
    z = z0 - dz * offset

    return (x, y, z)
    # return (x0, y0, z0)


# ================== 批量处理器 ==================
class BatchSimulator:
    def __init__(self, batch_size, num_photons_per_scene, max_steps):
        self.batch_size = batch_size
        self.num_photons_per_scene = num_photons_per_scene
        self.max_steps = max_steps
        self.threads_per_block = THREADS_PER_BLOCK

        self.d_spheres_batch = None
        self.num_spheres_list = None
        self.rng_states = None
        self.d_box_bounds = cuda.to_device(np.array(box_bounds_host, dtype=np.float32))
        self.d_gas_params = cuda.to_device(np.array(gas_params_host, dtype=np.float32))


    def prepare_batch(self, spheres_batch):
        """准备批量场景数据"""
        batch_data = np.zeros((self.batch_size, MAX_SPHERES, SPHERE_PARAMS_DIM), dtype=np.float32)
        num_spheres_list = np.zeros(self.batch_size, dtype=np.int32)

        for b in range(self.batch_size):
            spheres = spheres_batch[b]
            num_spheres = len(spheres)
            num_spheres_list[b] = num_spheres
            for i in range(num_spheres):
                s = spheres[i]
                batch_data[b, i] = [s.center[0], s.center[1], s.center[2],
                                    s.radius, s.alpha, s.sigma, s.n, s.temperature]

        self.d_spheres_batch = cuda.to_device(batch_data)
        self.num_spheres_list = cuda.to_device(num_spheres_list)
        return self

    def run_batch(self):
        """执行批量模拟并返回结果"""
        # 初始化统计和输出
        stats_host = np.zeros((self.batch_size, 3), dtype=np.int32)
        host_output = np.zeros((self.batch_size, GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.int32)
        output = cuda.to_device(host_output)
        d_stats = cuda.to_device(stats_host)

        print("初始化随机状态")
        total_photons = self.batch_size * self.num_photons_per_scene
        rng_states = create_xoroshiro128p_states(total_photons, seed=np.random.randint(0, 100000))

        print("计算执行网格")
        threads_per_block = self.threads_per_block
        blocks_per_grid = (total_photons + threads_per_block - 1) // threads_per_block

        print("运行核函数")
        batch_trace_kernel[blocks_per_grid, threads_per_block](
            self.d_spheres_batch,
            self.num_spheres_list,
            rng_states,
            output,
            d_box_bounds,
            d_gas_params,
            d_stats,
            self.batch_size,
            self.num_photons_per_scene
        )

        # 复制结果回主机
        stats_host = d_stats.copy_to_host()
        output_result = output.copy_to_host()

        # 显示统计信息
        for i in range(self.batch_size):
            print(f"Scene {i}: 观测面逃逸 = %{100 * float(stats_host[i, 0]) / NUM_PHOTONS:.2f},"
                  f" 吸收光子 = %{100 * float(stats_host[i, 1]) / NUM_PHOTONS:.2f}, "
                  f"耗尽光子(最大步数终止) = %{100 * float(stats_host[i, 2]) / NUM_PHOTONS:.2f}")

        return output_result / self.num_photons_per_scene


# ================== 数据生成与可视化 ==================
def generate_valid_spheres():
    """生成有效球体集合（碰撞检测）"""
    spheres = []
    num_spheres = np.random.randint(*PARAM_RANGES['num_spheres'])

    for _ in range(num_spheres):
        valid = False
        for _ in range(100):  # 最大尝试次数
            radius = np.random.uniform(*PARAM_RANGES['radius'])
            center = np.random.uniform(radius + SAFE_DISTANCE,
                                       SCENE_SIZE - radius - SAFE_DISTANCE, 3)
            # 碰撞检测
            collision = False
            for s in spheres:
                if np.linalg.norm(center - s.center) < (radius + s.radius + SAFE_DISTANCE):
                    collision = True
                    break
            if not collision:
                spheres.append(Sphere(
                    center=center,
                    radius=radius,
                    alpha=np.random.uniform(*PARAM_RANGES['alpha']),
                    sigma=np.random.uniform(*PARAM_RANGES['sigma']),
                    n=np.random.uniform(*PARAM_RANGES['n']),
                    temperature=np.random.uniform(*PARAM_RANGES['temperature'])
                ))
                valid = True
                break
        if not valid:
            pass  # 记录生成失败

    return spheres


def visualize_results_3D(filename, num_samples):
    with h5py.File(filename, 'r') as f:
        print(f"输入数据维度: {f['inputs'].shape}")
        print(f"目标数据维度: {f['targets'].shape}")
        print(f"元数据: {dict(f.attrs)}")
        N = num_samples

        # 读取前N个样本
        X_samples = f['inputs'][:N]
        Y_samples = f['targets'][:N]  # 现在是4维数组: (N, GRID_SIZE, GRID_SIZE, GRID_SIZE)
        grid_size = f.attrs['grid_size']
        scene_size = f.attrs['scene_size']

        # 创建3D可视化
        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection='3d')

        # 选择第一个样本进行可视化
        sample_idx = 0
        radiation_data = Y_samples[sample_idx]

        # 创建坐标网格
        x = np.linspace(0, scene_size, grid_size)
        y = np.linspace(0, scene_size, grid_size)
        z = np.linspace(0, scene_size, grid_size)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

        # 归一化辐射强度用于透明度
        norm_radiation = radiation_data / np.max(radiation_data)

        # 创建半透明体渲染
        # 使用阈值过滤低强度区域，提高可视化效果
        threshold1 = 0.005  # 只显示强度低于于此阈值的数据
        # threshold2 = 0.00001  # 只显示强度高于此阈值的数据
        threshold2 = 0.00001 # 只显示强度高于此阈值的数据
        mask = (norm_radiation > threshold2) & (norm_radiation < threshold1)
        # 绘制半透明体素
        scatter = ax.scatter(
            X[mask], Y[mask], Z[mask],
            c=radiation_data[mask],
            cmap='plasma',
            alpha=0.3,  # 设置透明度
            s=10,  # 点的大小
            edgecolors='none'
        )

        # 添加颜色条
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.5)
        cbar.set_label('Radiation Intensity')

        # 绘制球体
        spheres_data = X_samples[sample_idx]
        valid_spheres = [s for s in spheres_data if s[3] > 0]

        for idx, sphere in enumerate(valid_spheres):
            cx, cy, cz, r, alpha, sigma, n, temp = sphere

            # 创建球体表面
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x_sphere = cx + r * np.outer(np.cos(u), np.sin(v))
            y_sphere = cy + r * np.outer(np.sin(u), np.sin(v))
            z_sphere = cz + r * np.outer(np.ones(np.size(u)), np.cos(v))

            # 绘制半透明球体
            ax.plot_surface(x_sphere, y_sphere, z_sphere,
                            color='green', alpha=0.3, edgecolor='none')

        # 设置坐标轴标签和标题
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('3D Radiation Field with Semi-Transparent Spheres')

        # 设置等比例坐标轴
        max_range = np.array([X.max() - X.min(), Y.max() - Y.min(), Z.max() - Z.min()]).max() / 2.0
        mid_x = (X.max() + X.min()) * 0.5
        mid_y = (Y.max() + Y.min()) * 0.5
        mid_z = (Z.max() + Z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

        plt.tight_layout()
        plt.show()


def visualize_results(filename, num_samples):
    with h5py.File(filename, 'r') as f:
        print(f"Input data dimension: {f['inputs'].shape}")
        print(f"Target data dimension: {f['targets'].shape}")
        print(f"Metadata: {dict(f.attrs)}")
        N = num_samples

        # Read first N samples
        X_samples = f['inputs'][:N]
        Y_samples = f['targets'][:N]  # 4D array: (N, GRID_SIZE, GRID_SIZE, GRID_SIZE)
        grid_size = f.attrs['grid_size']
        scene_size = f.attrs['scene_size']

        # Create coordinate axes
        x = np.linspace(0, scene_size, grid_size)
        y = np.linspace(0, scene_size, grid_size)
        z = np.linspace(0, scene_size, grid_size)

        # Create visualization for each sample
        for sample_idx in range(min(N, 3)):  # Show at most 3 samples
            print(f"\n=== Sample {sample_idx} ===")

            radiation_data = Y_samples[sample_idx]
            spheres_data = X_samples[sample_idx]
            valid_spheres = [s for s in spheres_data if s[3] > 0]

            # Create main slice visualization
            fig = plt.figure(figsize=(18, 12))

            # 1. XY plane slices (different Z positions)
            z_slices = [grid_size // 4, grid_size // 2, 3 * grid_size // 4]
            for i, z_slice in enumerate(z_slices):
                ax = fig.add_subplot(3, 4, i + 1)
                slice_xy = radiation_data[:, :, z_slice]
                im_xy = ax.imshow(slice_xy.T, cmap='plasma', origin='lower',
                                  extent=[0, scene_size, 0, scene_size])
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
                ax.set_title(f'XY Slice (Z = {z[z_slice]:.2f}m)')
                plt.colorbar(im_xy, ax=ax, label='Radiation Intensity')

                # Draw all sphere projections on XY plane with labels (统一红色虚线)
                for j, sphere in enumerate(valid_spheres):
                    cx, cy, cz, r, _, _, _, _ = sphere
                    # 始终绘制完整的红色虚线圆[4](@ref)
                    circle = plt.Circle((cx, cy), r,
                                       fill=False, color='red', linewidth=1, linestyle='--', alpha=0.7)
                    ax.add_patch(circle)

                    # 标签样式：黑底白字[7,8](@ref)
                    text = ax.text(cx, cy, str(j + 1),
                                   color='white', fontsize=10, fontweight='bold',
                                   ha='center', va='center')
                    text.set_path_effects([
                        path_effects.Stroke(linewidth=2, foreground='black'),
                        path_effects.Normal()
                    ])

            # 2. XZ plane slices (different Y positions)
            y_slices = [grid_size // 4, grid_size // 2, 3 * grid_size // 4]
            for i, y_slice in enumerate(y_slices):
                ax = fig.add_subplot(3, 4, i + 5)
                slice_xz = radiation_data[:, y_slice, :]
                im_xz = ax.imshow(slice_xz.T, cmap='plasma', origin='lower',
                                  extent=[0, scene_size, 0, scene_size])
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Z (m)')
                ax.set_title(f'XZ Slice (Y = {y[y_slice]:.2f}m)')
                plt.colorbar(im_xz, ax=ax, label='Radiation Intensity')

                # Draw all sphere projections on XZ plane with labels
                for j, sphere in enumerate(valid_spheres):
                    cx, cy, cz, r, _, _, _, _ = sphere
                    circle = plt.Circle((cx, cz), r,
                                       fill=False, color='red', linewidth=1, linestyle='--', alpha=0.7)
                    ax.add_patch(circle)

                    text = ax.text(cx, cz, str(j + 1),
                                   color='white', fontsize=10, fontweight='bold',
                                   ha='center', va='center')
                    text.set_path_effects([
                        path_effects.Stroke(linewidth=2, foreground='black'),
                        path_effects.Normal()
                    ])

            # 3. YZ plane slices (different X positions)
            x_slices = [grid_size // 4, grid_size // 2, 3 * grid_size // 4]
            for i, x_slice in enumerate(x_slices):
                ax = fig.add_subplot(3, 4, i + 9)
                slice_yz = radiation_data[x_slice, :, :]
                im_yz = ax.imshow(slice_yz.T, cmap='plasma', origin='lower',
                                  extent=[0, scene_size, 0, scene_size])
                ax.set_xlabel('Y (m)')
                ax.set_ylabel('Z (m)')
                ax.set_title(f'YZ Slice (X = {x[x_slice]:.2f}m)')
                plt.colorbar(im_yz, ax=ax, label='Radiation Intensity')

                # Draw all sphere projections on YZ plane with labels
                for j, sphere in enumerate(valid_spheres):
                    cx, cy, cz, r, _, _, _, _ = sphere
                    circle = plt.Circle((cy, cz), r,
                                       fill=False, color='red', linewidth=1, linestyle='--', alpha=0.7)
                    ax.add_patch(circle)

                    text = ax.text(cy, cz, str(j + 1),
                                   color='white', fontsize=10, fontweight='bold',
                                   ha='center', va='center',)
                    text.set_path_effects([
                        path_effects.Stroke(linewidth=2, foreground='black'),
                        path_effects.Normal()
                    ])

            # 4. Statistics panel (保持不变)
            ax_stats = fig.add_subplot(3, 4, 4)
            ax_stats.axis('off')

            # Calculate statistics
            total_energy = np.sum(radiation_data)
            max_intensity = np.max(radiation_data)
            mean_intensity = np.mean(radiation_data)
            non_zero_voxels = np.sum(radiation_data > 0)

            stats_text = f"""Statistics (Sample {sample_idx}):
Total Energy: {total_energy:.2e}
Max Intensity: {max_intensity:.2e}
Mean Intensity: {mean_intensity:.2e}
Non-zero Voxels: {non_zero_voxels}/{grid_size ** 3}
Spheres: {len(valid_spheres)}

Sphere Parameters:"""

            for i, sphere in enumerate(valid_spheres):
                cx, cy, cz, r, alpha, sigma, n, temp = sphere
                stats_text += f"\nSphere {i + 1}:"
                stats_text += f"\n  Position: ({cx:.2f}, {cy:.2f}, {cz:.2f})"
                stats_text += f"\n  Radius: {r:.3f}m"
                stats_text += f"\n  Temperature: {temp:.0f}K"
                stats_text += f"\n  Refractive Index: {n:.2f}"
                stats_text += f"\n  Alpha: {alpha:.2e}"
                stats_text += f"\n  Sigma: {sigma:.2e}"

            ax_stats.text(0.05, 0.95, stats_text, transform=ax_stats.transAxes,
                          fontsize=7, verticalalignment='top', fontfamily='monospace')

            # 5. Intensity distribution histogram
            ax_hist = fig.add_subplot(3, 4, 8)
            non_zero_data = radiation_data[radiation_data > 0]
            if len(non_zero_data) > 0:
                data_min = non_zero_data.min()
                data_max = non_zero_data.max()
                # 生成对数间隔的箱子边界，从data_min到data_max，数量为50
                # 注意：由于数据可能很小，使用对数坐标时，要确保最小值大于0（我们已经过滤了0）
                log_bins = np.logspace(np.log10(data_min), np.log10(data_max), 50)
                ax_hist.hist(non_zero_data.flatten(), bins=log_bins, log=True, alpha=0.7, color='skyblue')
                ax_hist.set_xlabel('Radiation Intensity')
                ax_hist.set_ylabel('Frequency (log)')
                ax_hist.set_title('Intensity Distribution')
                ax_hist.set_xscale('log')  # 设置横坐标为对数坐标
                ax_hist.grid(True, alpha=0.3)
            else:
                ax_hist.text(0.5, 0.5, 'No radiation data',
                             ha='center', va='center', transform=ax_hist.transAxes)
                ax_hist.set_title('Intensity Distribution')

            # 6. Maximum intensity projection (相应修改)
            ax_mip = fig.add_subplot(3, 4, 12)
            mip_z = np.max(radiation_data, axis=2)
            im_mip = ax_mip.imshow(mip_z.T, cmap='plasma', origin='lower',
                                   extent=[0, scene_size, 0, scene_size])
            ax_mip.set_xlabel('X (m)')
            ax_mip.set_ylabel('Y (m)')
            ax_mip.set_title('Max Intensity Projection (Z)')
            plt.colorbar(im_mip, ax=ax_mip, label='Max Intensity')

            # Draw all sphere positions on maximum projection with labels (统一红色虚线)
            for j, sphere in enumerate(valid_spheres):
                cx, cy, cz, r, _, _, _, _ = sphere
                circle = plt.Circle((cx, cy), r,
                                   fill=False, color='red', linewidth=1, linestyle='--', alpha=0.7)
                ax_mip.add_patch(circle)

                text = ax_mip.text(cx, cy, str(j + 1),
                                   color='white', fontsize=10, fontweight='bold',
                                   ha='center', va='center',)
                text.set_path_effects([
                    path_effects.Stroke(linewidth=2, foreground='black'),
                    path_effects.Normal()
                ])

            # 更新图例[4](@ref)
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='none', edgecolor='red', linewidth=1, linestyle='--',
                      label='Sphere projection (all)'),
                plt.Line2D([0], [0], marker='$1$', color='white', linestyle='None',
                           markersize=10, markeredgewidth=2, markeredgecolor='black',
                           label='Sphere number')
            ]
            ax_mip.legend(handles=legend_elements, loc='upper right', fontsize=8)

            plt.suptitle(f'Radiation Field 2D Slices - Sample {sample_idx}', fontsize=16)
            plt.tight_layout()
            plt.show()


# ================== 主程序 ==================
if __name__ == "__main__":

    with h5py.File(Data_Name, "w") as f:
        # 创建足够大的数据集
        input_dataset = f.create_dataset("inputs",
                                         shape=(TOTAL_SCENES, MAX_SPHERES, SPHERE_PARAMS_DIM),
                                         dtype=np.float32)
        target_dataset = f.create_dataset("targets",
                                          shape=(TOTAL_SCENES, GRID_SIZE, GRID_SIZE,  GRID_SIZE),
                                          dtype=np.float32)
        f.attrs.update({
            "grid_size": GRID_SIZE,
            "scene_size": SCENE_SIZE,
            "num_photons": NUM_PHOTONS,
            "total_scenes": TOTAL_SCENES
        })
    # 分批生成和处理场景
    num_batches = (TOTAL_SCENES + MINI_BATCH_SIZE - 1) // MINI_BATCH_SIZE
    processed_scenes = 0
    print(f"开始生成场景，总场景数: {TOTAL_SCENES}, 单批处理场景数: {MINI_BATCH_SIZE}, 批次数: {num_batches}")
    start_time_0 = time.time()

    for batch_idx in range(num_batches):
        # 进度显示初始化
        start_time = time.time()
        # 计算当前批次的场景范围
        batch_start = batch_idx * MINI_BATCH_SIZE
        batch_end = min(batch_start + MINI_BATCH_SIZE, TOTAL_SCENES)
        current_batch_size = batch_end - batch_start

        print(f"处理批次 {batch_idx + 1}/{num_batches} [{batch_start + 1}-{batch_end}/{TOTAL_SCENES}]")

        # 生成当前批次的场景
        batch_scenes = []
        for i in range(current_batch_size):
            batch_scenes.append(generate_valid_spheres())
        print(f"批次场景生成完毕")

        # 创建模拟器并运行
        simulator = BatchSimulator(
            batch_size=current_batch_size,
            num_photons_per_scene=NUM_PHOTONS,
            max_steps=MAX_STEPS
        ).prepare_batch(batch_scenes)
        print(f"批次场景模拟器创建完成")

        # 运行模拟并获取结果
        results = simulator.run_batch()
        elapsed = time.time() - start_time
        print(f"批次场景模拟完毕")

        # 将结果保存到HDF5文件（追加模式）
        with h5py.File(Data_Name, "a") as f:
            inputs = simulator.d_spheres_batch.copy_to_host()
            f["inputs"][batch_start:batch_end] = inputs[:current_batch_size]
            f["targets"][batch_start:batch_end] = results[:current_batch_size]

        print(f"  用时{elapsed:.1f}s 批次运行并保存完成! 索引范围: {batch_start}-{batch_end - 1}\n")

    print("所有场景生成完成!")
    print(f"总耗时: {time.time() - start_time_0:.2f}秒\n")

    # 可视化部分结果
    visualize_results(Data_Name, num_samples=1)