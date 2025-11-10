# 此文件在原始基础上添加了统计功能（逃逸/吸收/耗尽）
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
# ================== 全局配置 ==================
SCENE_SIZE = 1.0  # 场景立方体尺寸（米）
GRID_SIZE = 50  # 辐射场网格分辨率
MAX_SPHERES = 5  # 单个场景最大球体数
MAX_STEPS = 500  # 光子最大弹跳次数
SAFE_DISTANCE = 0.05  # 球体最小间距
# CUDA配置
THREADS_PER_BLOCK = 256
SPHERE_PARAMS_DIM = 8  # [cx, cy, cz, radius, alpha, sigma, n, temperature]
# 场景沙盒尺寸：（方形） 原点至空间坐标（X，Y，Z）
box_bounds_host = np.array([0.0, SCENE_SIZE] * 3, dtype=np.float32)
# 气体介质参数：（'alpha','sigma','n','temperature'）
gas_params_host = np.array([0.0, 0.0, 1.0, 300.0], dtype=np.float32)

TOTAL_SCENES = 1
MINI_BATCH_SIZE = 8
NUM_PHOTONS = 1000000  # 每个场景追踪的光子数
factor=1e1
# 创建HDF5文件
Data_Name = "training_data_GPU_test.h5"

# 参数范围配置
PARAM_RANGES = {
    'num_spheres': (1, MAX_SPHERES),  # 适当减少最大数量保证生成可行性
    'radius': (0.02, 0.08),  # 调整半径范围
    'alpha': (1e-4*factor, 1e-3*factor),
    'sigma': (1e-3*factor, 1e-2*factor),
    'n': (1.3, 2.0),
    'temperature': (500.0, 6000.0)  # 调整温度范围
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
        if dx * dx + dy * dy + dz * dz <= spheres[i][3]    ** 2:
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
    """菲涅尔反射率计算（去除异常处理）"""
    # 计算sin(theta)平方并确保非负
    sin_theta_sq = max(1.0 - cos_theta ** 2, 0.0)
    sin_theta = math.sqrt(sin_theta_sq)

    # 全反射条件判断
    if n1 > n2 and sin_theta > (n2 / n1):
        return 1.0

    # 计算分母时防止除零
    n_ratio = n1 / n2
    sqrt_term = max(1.0 - (n_ratio * sin_theta) ** 2, 0.0)
    denominator = n1 * cos_theta + n2 * math.sqrt(sqrt_term)

    # 分母为零时返回全反射
    if denominator <= 1e-8:
        return 1.0

    # 计算反射率分量
    r_s = ((n1 * cos_theta - n2 * math.sqrt(sqrt_term)) / denominator) ** 2
    r_p = ((n2 * math.sqrt(sqrt_term) - n1 * cos_theta) / denominator) ** 2

    return (r_s + r_p) / 2.0


@cuda.jit(device=True)
def device_refract(dir, normal, n1, n2):
    """修正类型不匹配问题的折射计算函数"""
    # 创建局部数组存储结果
    new_dir = cuda.local.array(3, float32)
    is_total_reflect = False

    cos_theta = dir[0] * normal[0] + dir[1] * normal[1] + dir[2] * normal[2]
    entering = cos_theta < 0.0

    if entering:
        cos_theta = -cos_theta
        # 修改数组元素而不是重新赋值
        normal[0] = -normal[0]
        normal[1] = -normal[1]
        normal[2] = -normal[2]
        n1, n2 = n2, n1

    ratio = n1 / n2
    sin_theta = math.sqrt(max(1.0 - cos_theta ** 2, 0.0))

    if ratio * sin_theta > 1.0:
        # 全反射
        new_dir[0] = dir[0] - 2 * cos_theta * normal[0]
        new_dir[1] = dir[1] - 2 * cos_theta * normal[1]
        new_dir[2] = dir[2] - 2 * cos_theta * normal[2]
        is_total_reflect = True
    else:
        # 折射计算
        cos_phi = math.sqrt(max(1.0 - (ratio * sin_theta) ** 2, 0.0))
        new_dir[0] = ratio * dir[0] + (ratio * cos_theta - cos_phi) * normal[0]
        new_dir[1] = ratio * dir[1] + (ratio * cos_theta - cos_phi) * normal[1]
        new_dir[2] = ratio * dir[2] + (ratio * cos_theta - cos_phi) * normal[2]
        # 归一化
        norm = math.sqrt(new_dir[0] ** 2 + new_dir[1] ** 2 + new_dir[2] ** 2)
        new_dir[0] /= norm
        new_dir[1] /= norm
        new_dir[2] /= norm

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
    medium = 0  # 介质状态：0-气体，1-固体

    # 生成初始位置
    init_pos, init_medium = device_initialize_photon(
        spheres, num_spheres, rng_states, scene_idx, photon_idx, gas_params)
    pos[0], pos[1], pos[2] = init_pos
    medium = init_medium

    # 生成初始方向
    dir[0], dir[1], dir[2] = device_random_direction(rng_states, scene_idx, photon_idx)

    # 光子追踪主循环
    step_count = 0
    while step_count < MAX_STEPS:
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
            n = spheres[current_sphere, 6]
        else:
            alpha = gas_params[0]
            sigma = gas_params[1]
            n = gas_params[2]

        # 计算自由程
        beta = alpha + sigma
        if beta < 0.0:
            break
        if beta == 0:
            free_path = float('inf')
        else:
            free_path = max(-math.log(xoroshiro128p_uniform_float32(rng_states, global_idx)) / beta, 0.001)

        # 碰撞检测
        hit_t, hit_info, normal, is_sphere = device_compute_intersections(
            pos, dir, spheres, num_spheres, box_bounds)

        if free_path < hit_t:  # 体积相互作用
            # 更新光子位置
            pos[0] += dir[0] * free_path
            pos[1] += dir[1] * free_path
            pos[2] += dir[2] * free_path
            rnd_num = xoroshiro128p_uniform_float32(rng_states, global_idx)
            # 吸收判断
            if beta > 0 and rnd_num < (alpha / beta):
                # if step_count==1:
                #     print(rnd_num,alpha / beta)
                absorbed = True
                break
            else:
                # 各向同性散射
                dir[0], dir[1], dir[2] = device_random_direction(rng_states, scene_idx, photon_idx)

        else:  # 边界碰撞
            # 更新光子位置
            pos[0] += dir[0] * hit_t
            pos[1] += dir[1] * hit_t
            pos[2] += dir[2] * hit_t

            if is_sphere:  # 球体表面交互
                sphere_idx = hit_info
                sphere_n = spheres[sphere_idx, 6]
                current_n = gas_params[2] if medium == 0 else spheres[current_sphere, 6]

                # 计算反射率
                cos_theta = dir[0] * normal[0] + dir[1] * normal[1] + dir[2] * normal[2]
                R = device_fresnel_reflectance(current_n, sphere_n, abs(cos_theta))

                if xoroshiro128p_uniform_float32(rng_states, global_idx) < R:  # 反射
                    dir[0] -= 2 * cos_theta * normal[0]
                    dir[1] -= 2 * cos_theta * normal[1]
                    dir[2] -= 2 * cos_theta * normal[2]
                else:  # 折射
                    new_dir_tuple, is_total = device_refract(dir, normal, current_n, sphere_n)
                    dir[0] = new_dir_tuple[0]
                    dir[1] = new_dir_tuple[1]
                    dir[2] = new_dir_tuple[2]
                    medium = 1 - medium  # 切换介质状态
            else:  # 墙壁碰撞
                if hit_info == 5:  # 顶部逃逸
                    x = max(0.0, min(SCENE_SIZE - 1e-6, pos[0])) / SCENE_SIZE
                    y = max(0.0, min(SCENE_SIZE - 1e-6, pos[1])) / SCENE_SIZE
                    xi = int(x * GRID_SIZE)
                    yi = int(y * GRID_SIZE)
                    if 0 <= xi < GRID_SIZE and 0 <= yi < GRID_SIZE:
                        cuda.atomic.add(output_batch, (scene_idx, xi, yi), 1)
                    escaped = True
                    break
                else:  # 非顶部墙壁碰撞
                    break

    # --- 状态统计计数 ---
    if escaped:
        cuda.atomic.add(stats, (scene_idx, 0), 1)
    elif absorbed:
        cuda.atomic.add(stats, (scene_idx, 1), 1)
    else:
        cuda.atomic.add(stats, (scene_idx, 2), 1)

@cuda.jit(device=True)

def device_initialize_photon(spheres, num_spheres, state, scene_idx, photon_idx, gas_params):
    global_idx = scene_idx * NUM_PHOTONS + photon_idx
    u0 = xoroshiro128p_uniform_float32(state, global_idx)
    u1 = xoroshiro128p_uniform_float32(state, global_idx)
    u2 = xoroshiro128p_uniform_float32(state, global_idx)

    power_total = 0.0
    powers = cuda.local.array(MAX_SPHERES, float32)

    total_volume = SCENE_SIZE ** 3
    for i in range(num_spheres):
        total_volume -= (4 / 3) * math.pi * spheres[i][3] ** 3
    power_gas = gas_params[0] * sigma_SB * gas_params[3] ** 4 * total_volume

    for i in range(num_spheres):
        volume = (4 / 3) * math.pi * spheres[i][3] ** 3
        power = spheres[i][4] * sigma_SB * spheres[i][7] ** 4 * volume
        powers[i] = power
        power_total += power

    if power_total + power_gas <= 0.0:
        return (0.5, 0.5, 0.5), 0  # fallback

    rand = xoroshiro128p_uniform_float32(state, global_idx)
    if rand < power_gas / (power_gas + power_total):
        # 在气体中生成
        for _ in range(100):
            x = xoroshiro128p_uniform_float32(state, global_idx) * SCENE_SIZE
            y = xoroshiro128p_uniform_float32(state, global_idx) * SCENE_SIZE
            z = xoroshiro128p_uniform_float32(state, global_idx) * SCENE_SIZE
            pos = (x, y, z)
            if device_is_in_sphere(pos, spheres, num_spheres) == -1:
                return pos, 0
        return (0.5, 0.5, 0.5), 0
    else:
        # 在球中生成
        rand_power = xoroshiro128p_uniform_float32(state, global_idx) * power_total
        accum = 0.0
        for i in range(num_spheres):
            accum += powers[i]
            if rand_power <= accum:
                return device_generate_sphere_position(spheres[i], u0, u1, u2), 1
        return device_generate_sphere_position(spheres[0], u0, u1, u2), 1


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
        self.d_box_bounds = cuda.to_device(np.array([0.0, 1.0]*3, dtype=np.float32))
        self.d_gas_params = cuda.to_device(np.array([0.0, 0.0, 1.0, 300.0], dtype=np.float32))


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
        host_output = np.zeros((self.batch_size, GRID_SIZE, GRID_SIZE), dtype=np.int32)
        output = cuda.to_device(host_output)
        d_stats = cuda.to_device(stats_host)

        # 初始化随机状态
        total_photons = self.batch_size * self.num_photons_per_scene
        rng_states = create_xoroshiro128p_states(total_photons, seed=np.random.randint(0, 100000))

        # 计算执行网格
        threads_per_block = self.threads_per_block
        blocks_per_grid = (total_photons + threads_per_block - 1) // threads_per_block

        # 运行核函数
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
            print(f"Scene {i}: 观测面逃逸 = %{100*stats_host[i, 0]/NUM_PHOTONS:.2f},"
                  f" 死亡光子 = %{100*stats_host[i, 1]/NUM_PHOTONS:.2f}, "
                  f"其他 = %{100*stats_host[i, 2]/NUM_PHOTONS:.2f}")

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


def visualize_results(filename, num_samples):
    with h5py.File(filename, 'r') as f:
        print(f"输入数据维度: {f['inputs'].shape}")
        print(f"目标数据维度: {f['targets'].shape}")
        print(f"元数据: {dict(f.attrs)}")
        N=num_samples

        # 读取前N个样本
        X_samples = f['inputs'][:N]
        Y_samples = f['targets'][:N]
        grid_size = f.attrs['grid_size']
        scene_size = f.attrs['scene_size']

        # 创建可视化画布
        plt.figure(figsize=(18, 12))
        plt.suptitle("Radiation Field Validation (First 3 Samples)", y=0.95, fontsize=14)
        for i in range(N):
            # 绘制辐射场
            ax = plt.subplot(2, N, i + 1)
            im = ax.imshow(Y_samples[i], origin='lower',
                           extent=[0, scene_size, 0, scene_size],
                           cmap='plasma')
            plt.colorbar(im, ax=ax, label='Radiation Intensity')
            ax.set_title(f"Sample {i + 1}")

            # 绘制球体参数
            ax_spheres = plt.subplot(2, N, i + N+1, projection='3d')
            ax_spheres.set_title(f"Spheres Parameters {i + 1}")

            # 解析球体数据
            spheres_data = X_samples[i]
            valid_spheres = [s for s in spheres_data if s[3] > 0]  # 过滤无效球体

            # 在辐射场图上标注球体
            for idx, sphere in enumerate(valid_spheres):
                x, y, z, r, alpha, sigma, n, temp = sphere

                # 2D投影标注
                circ = plt.Circle((y, x), r, fill=False,
                                  edgecolor='lime', linewidth=1.5, alpha=0.8)
                ax.add_patch(circ)

                # 3D参数可视化
                u = np.linspace(0, 2 * np.pi, 20)
                v = np.linspace(0, np.pi, 20)
                x_sphere = x + r * np.outer(np.cos(u), np.sin(v))
                y_sphere = y + r * np.outer(np.sin(u), np.sin(v))
                z_sphere = z + r * np.outer(np.ones(np.size(u)), np.cos(v))
                ax_spheres.plot_surface(x_sphere, y_sphere, z_sphere,
                                        color=plt.cm.viridis(idx / len(valid_spheres)),
                                        alpha=0.4)

                # 添加文本标注
                props = dict(boxstyle='round', facecolor='white', alpha=0.7)
                ax.text(0.05, 0.95 - 0.1 * idx,
                        f"Sphere {idx + 1}:\n"
                        f"r={r:.2f}m\nα={alpha:.2f} σ={sigma:.3f}\n"
                        f"n={n:.2f} T={temp:.0f}K",
                        transform=ax.transAxes, fontsize=7,
                        verticalalignment='top', bbox=props)

            # 设置3D子图属性
            ax_spheres.set_xlim(0, scene_size)
            ax_spheres.set_ylim(0, scene_size)
            ax_spheres.set_zlim(0, scene_size)
            ax_spheres.view_init(elev=30, azim=-45)
            ax_spheres.set_xlabel('X')
            ax_spheres.set_ylabel('Y')
            ax_spheres.set_zlabel('Z')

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
                                          shape=(TOTAL_SCENES, GRID_SIZE, GRID_SIZE),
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

        print(f"\n处理批次 {batch_idx + 1}/{num_batches} [{batch_start + 1}-{batch_end}/{TOTAL_SCENES}]")

        # 生成当前批次的场景
        batch_scenes = []
        for i in range(current_batch_size):
            batch_scenes.append(generate_valid_spheres())

        # 创建模拟器并运行
        simulator = BatchSimulator(
            batch_size=current_batch_size,
            num_photons_per_scene=NUM_PHOTONS,
            max_steps=MAX_STEPS
        ).prepare_batch(batch_scenes)

        # 运行模拟并获取结果
        results = simulator.run_batch()
        elapsed = time.time() - start_time

        # 将结果保存到HDF5文件（追加模式）
        with h5py.File(Data_Name, "a") as f:
            inputs = simulator.d_spheres_batch.copy_to_host()
            f["inputs"][batch_start:batch_end] = inputs[:current_batch_size]
            f["targets"][batch_start:batch_end] = results[:current_batch_size]

        print(f"  用时{elapsed:.1f}s 批次运行并保存完成! 索引范围: {batch_start}-{batch_end - 1}")

    print("\n所有场景生成完成!")
    print(f"总耗时: {time.time() - start_time_0:.2f}秒")

    # 可视化部分结果
    visualize_results(Data_Name, num_samples=1)