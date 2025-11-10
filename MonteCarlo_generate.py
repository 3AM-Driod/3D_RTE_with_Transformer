import numpy as np
import h5py
from tqdm import tqdm
from scipy.constants import Stefan_Boltzmann as sigma_SB
import matplotlib.pyplot as plt
from multiprocessing import Pool
from numpy.random import SeedSequence, MT19937
import os
# ================== 全局配置 ==================
SCENE_SIZE = 1.0  # 场景尺寸(m)
box_bounds = [0, SCENE_SIZE, 0, SCENE_SIZE, 0, SCENE_SIZE]
GRID_SIZE = 50  # 辐射场网格分辨率
MAX_TEMP = 3000.0  # 最大温度(K)
SAFE_DISTANCE = 0.05  # 球体最小间距
NUM_PHOTONS = 1000  # 每个样本光子数
NUM_WORKERS = 8  # 并行进程数

# 气体参数
alpha_gas = 0.00  # 吸收系数 [m^-1]
sigma_gas = 0.00  # 散射系数 [m^-1]
n_gas = 1.0  # 折射率
T_gas = 300.0  # 温度 [K]

# 参数范围配置
PARAM_RANGES = {
    'num_spheres': (1, 5),  # 适当减少最大数量保证生成可行性
    'radius': (0.02, 0.08),  # 调整半径范围
    'alpha': (0.01, 0.1),
    'sigma': (0.001, 0.01),
    'n': (1.3, 2.0),
    'temperature': (500.0, 2500.0)  # 调整温度范围
}

class Sphere:
    """序列化球体类"""

    def __init__(self, center, radius, alpha, sigma, n, temperature):
        self.center = np.array(center)
        self.radius = radius
        self.alpha = alpha
        self.sigma = sigma
        self.n = n
        self.temperature = temperature

    def to_dict(self):
        return {
            'center': self.center,
            'radius': self.radius,
            'alpha': self.alpha,
            'sigma': self.sigma,
            'n': self.n,
            'temperature': self.temperature
        }
# ================== 蒙特卡洛模拟 ==================
def generate_valid_spheres():
    """生成带碰撞检测的随机球体集合"""
    spheres = []
    num_spheres = np.random.randint(*PARAM_RANGES['num_spheres'])
    failed_spheres = 0

    for _ in range(num_spheres):
        valid = False
        for attempt in range(100):  # 增加尝试次数
            # 生成随机参数
            radius = np.random.uniform(*PARAM_RANGES['radius'])
            center = np.random.uniform(radius + SAFE_DISTANCE,
                                       SCENE_SIZE - radius - SAFE_DISTANCE, 3)

            # 碰撞检测
            collision = False
            for s in spheres:
                min_distance = radius + s.radius + SAFE_DISTANCE
                if np.linalg.norm(center - s.center) < min_distance:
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
            failed_spheres += 1

    # print(f"\nGenerated {len(spheres)} spheres ({failed_spheres} failed)")
    return spheres
# ================== 是否球内判断 ==================
def is_in_sphere(point, sphere):
    """判断点是否在球体内"""
    return np.linalg.norm(point - sphere.center) <= sphere.radius
# ================== 球内随机点生成 ==================
def generate_sphere_position(sphere):
    """在球体内生成均匀分布的随机点"""
    # 球坐标系采样
    r = sphere.radius * np.random.rand()  **  (1 / 3)  # 立方根保证均匀分布
    theta = np.arccos(2 * np.random.rand() - 1)
    phi = 2 * np.pi * np.random.rand()

    # 转换为笛卡尔坐标
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)

    return sphere.center + np.array([x, y, z])
# ================== 光子初始化 ==================
def initialize_photon(spheres):
    """初始化光子位置和介质（按发射功率加权）"""
    # 计算气体发射功率（当alpha_gas=0时不发射）
    power_gas = alpha_gas * sigma_SB * T_gas ** 4 * (
        SCENE_SIZE ** 3 - sum((4 / 3) * np.pi * s.radius ** 3
    for s in spheres)
    )

    # 计算各球体发射功率
    emission_powers = [
        s.alpha * sigma_SB * s.temperature ** 4 * (4 / 3) * np.pi * s.radius ** 3
    for s in spheres
    ]
    power_solid = sum(emission_powers)

    # 选择发射源类型
    if power_gas + power_solid == 0:
        raise ValueError("所有介质发射功率为零，无法生成光子")

    if np.random.rand() < power_gas / (power_gas + power_solid):
        # 在气体中生成
        while True:
            pos = np.random.uniform(0, SCENE_SIZE, 3)
            if not any(is_in_sphere(pos, s) for s in spheres):
                return pos, 'gas'
    else:
        # 按球体发射功率比例选择
        selected_sphere = np.random.choice(
            spheres,
            p=np.array(emission_powers) / power_solid
        )
        return generate_sphere_position(selected_sphere), 'solid'
# ================== 随机方向生成 ==================
def random_direction():
    """生成各向同性方向矢量"""
    phi = 2 * np.pi * np.random.rand()
    theta = np.arccos(2 * np.random.rand() - 1)
    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ])
# ================== 壁面交点计算 ==================
def compute_wall_intersection(pos, dir):
    """计算到容器壁面的最近交点"""
    distances = []
    faces = []
    for axis in range(3):
        if dir[axis] == 0:
            continue  # 平行于该轴方向无交点
        t1 = (box_bounds[2 * axis] - pos[axis]) / dir[axis]
        t2 = (box_bounds[2 * axis + 1] - pos[axis]) / dir[axis]
        valid_t = [t for t in [t1, t2] if t > 1e-8]  # 忽略负距离

        if valid_t:
            t_min = min(valid_t)
            face = ['x-', 'x+', 'y-', 'y+', 'z-', 'z+'][2 * axis + (t_min == t2)]
            distances.append(t_min)
            faces.append(face)

    if not distances:
        return np.inf, None

    min_idx = np.argmin(distances)
    return distances[min_idx], faces[min_idx]
# ================== 球面交点计算 ==================
def compute_sphere_intersections(pos, dir,spheres):
    """计算与两个球体的最近有效交点"""
    min_dist = np.inf
    result = None

    for sphere in spheres:
        oc = pos - sphere.center
        a = np.dot(dir, dir)
        b = 2 * np.dot(oc, dir)
        c = np.dot(oc, oc) - sphere.radius  **  2

        discriminant = b  **  2 - 4 * a * c
        if discriminant < 0:
            continue

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)

        valid_t = [t for t in [t1, t2] if t > 1e-8]
        if not valid_t:
            continue

        t = min(valid_t)
        intersect_pos = pos + t * dir
        normal = (intersect_pos - sphere.center) / sphere.radius
        dot = np.dot(dir, normal)

        # 判断进入还是离开
        if dot < 0:
            status = 'enter'
        else:
            status = 'exit'

        if t < min_dist:
            min_dist = t
            result = {
                'type': 'sphere',
                'distance': t,
                'sphere': sphere,
                'position': intersect_pos,
                'status': status
            }

    return min_dist, result
# ================== 菲涅尔函数反射率 ==================
def fresnel_reflectance(n1, n2, cos_theta):
    """
    计算非偏振光的菲涅耳反射率
    参数：
        n1 (float): 入射侧介质的折射率
        n2 (float): 透射侧介质的折射率
        cos_theta (float): 入射角余弦（相对于表面法线）
    返回：
        float: 反射率 (0.0-1.0)
    """
    # 处理全反射情况
    sin_theta = np.sqrt(1.0 - cos_theta  **  2)
    critical_angle = np.arcsin(n2 / n1) if n1 > n2 else np.pi / 2

    # 判断是否发生全反射
    if n1 > n2 and sin_theta > (n2 / n1):
        return 1.0

    try:
        # 计算s偏振和p偏振的反射率
        n1_cos = n1 * cos_theta
        n2_cos = n2 * np.sqrt(1.0 - (n1 / n2 * sin_theta)  **  2)

        r_s = ((n1_cos - n2_cos) / (n1_cos + n2_cos))  **  2
        r_p = ((n2_cos - n1_cos) / (n2_cos + n1_cos))  **  2
    except:
        # 处理数值误差导致的异常
        return 1.0

    # 返回非偏振光的平均反射率
    return (r_s + r_p) / 2.0
# ================== 折射方向计算 ==================
def refract_direction(dir, normal, n1, n2):
    """计算折射方向向量"""
    cos_theta = np.dot(dir, normal)
    sin_theta = np.sqrt(1 - cos_theta  **  2)
    ratio = n1 / n2

    if (ratio * sin_theta) > 1:  # 全反射
        return None

    cos_theta_t = np.sqrt(1 - (ratio * sin_theta)  **  2)
    refracted = ratio * dir + (ratio * cos_theta - cos_theta_t) * normal
    return refracted / np.linalg.norm(refracted)
# ================== 介质边界碰撞计算 ==================
def handle_boundary_collision(pos, dir, sphere_info, current_medium):
    """处理介质边界碰撞"""
    sphere = sphere_info['sphere']
    normal = (pos - sphere_info['sphere'].center) / sphere_info['sphere'].radius
    cos_theta = np.dot(dir, normal)

    # 确定折射率方向关系
    if current_medium == 'solid':
        n1, n2 = sphere.n, n_gas
    else:
        n1, n2 = n_gas, sphere.n
        cos_theta = -cos_theta  # 反转法线方向

    # 计算菲涅耳反射率
    R = fresnel_reflectance(n1, n2, abs(cos_theta))

    if np.random.rand() < R:  # 反射
        dir -= 2 * np.dot(dir, normal) * normal
    else:  # 折射
        new_dir = refract_direction(dir, normal, n1, n2)
        if new_dir is None:  # 全反射
            dir -= 2 * np.dot(dir, normal) * normal
        else:
            dir = new_dir

    return dir / np.linalg.norm(dir)
# ================== 光子追踪 ==================
def trace_photon(spheres):
    # 初始化光子状态
    pos, medium = initialize_photon(spheres)
    dir = random_direction()
    max_steps = 500  # 防止无限循环
    for _ in range(max_steps):
        # 获取当前介质属性
        if medium == 'gas':
            alpha, sigma, n = alpha_gas, sigma_gas, n_gas
        else:
            # 如果位于球体内，需要获取当前球体的参数
            current_sphere = None
            for s in spheres:
                if is_in_sphere(pos, s):
                    current_sphere = s
                    break
            if current_sphere is None:  # 异常情况保护
                medium = 'gas'
                continue
            alpha, sigma, n = current_sphere.alpha, current_sphere.sigma, current_sphere.n

        beta = alpha + sigma
        if beta < 0:
            break
        if beta == 0:
            free_path=99999999
        else:
            # 计算自由程
            free_path = -np.log(np.random.rand()) / beta

        # 寻找最近边界
        wall_dist, wall_face = compute_wall_intersection(pos, dir)
        sphere_dist, sphere_info = compute_sphere_intersections(pos, dir, spheres)

        # 确定最近边界
        min_dist = min(wall_dist, sphere_dist)
        if min_dist > free_path:  # 发生体积相互作用
            pos += dir * free_path
            if np.random.rand() < alpha / beta:  # 吸收
                return None
            dir = random_direction()  # 各向同性散射
        else:  # 到达边界
            pos += dir * min_dist
            if min_dist == wall_dist:  # 壁面碰撞
                if wall_face == 'z+':
                    return pos[0], pos[1]  # 正面逃逸
                return None
            else:  # 球体边界
                dir = handle_boundary_collision(pos, dir, sphere_info, medium)
                medium = 'gas' if medium == 'solid' else 'solid'
# ================== 批量生成接口 ==================
def process_sample(args):
    """处理单个样本生成"""
    seed, = args
    np.random.seed(seed)
    spheres = generate_valid_spheres()
    return [s.__dict__ for s in spheres], run_simulation(spheres)
def generate_batch(batch_size):
    """生成一批训练数据"""
    with Pool(NUM_WORKERS) as pool:
        tasks = [(i,) for i in range(batch_size)]
        # results = list(tqdm(pool.imap(process_sample, tasks), total=batch_size))
        results = list(pool.imap(process_sample, tasks))

    params, radiation = zip(*results)
    return preprocess(params), np.array(radiation)

def run_simulation(spheres):
    """执行完整蒙特卡洛模拟"""
    results = []
    for _ in (tqdm(range(NUM_PHOTONS))):
        if (pos := trace_photon(spheres)) is not None:
            results.append(pos)

    # 生成辐射场
    if results:
        x, y = zip(*results)
        hist, _, _ = np.histogram2d(x, y, bins=GRID_SIZE,
                                    range=[[0, SCENE_SIZE], [0, SCENE_SIZE]])
        return hist/NUM_PHOTONS   # 归一化
    return np.zeros((GRID_SIZE, GRID_SIZE))
# ================== 数据处理和保存 ==================
def preprocess(params_list):
    """参数标准化处理"""
    max_spheres = PARAM_RANGES['num_spheres'][1]
    processed = np.zeros((len(params_list), max_spheres, 8))

    for i, params in enumerate(params_list):
        for j, sphere in enumerate(params[:max_spheres]):
            processed[i, j] = [
                *sphere['center'],
                sphere['radius'],
                sphere['alpha'],
                sphere['sigma'],
                sphere['n'],
                sphere['temperature']
            ]
    return processed
def save_dataset(filename, X, Y):
    with h5py.File(filename, 'w') as f:
        f.create_dataset('inputs', data=X, compression='gzip', chunks=True)
        f.create_dataset('targets', data=Y, compression='gzip', chunks=True)
        f.attrs.update({
            'grid_size': GRID_SIZE,
            'scene_size': SCENE_SIZE,
            'num_photons': NUM_PHOTONS
        })


# ================== 示例使用 ==================
if __name__ == "__main__":
    # 生成并保存数据
    X, Y = generate_batch(10)
    save_dataset("training_data_test.h5", X, Y)

    # 数据加载与可视化主逻辑
    with h5py.File("training_data_test.h5", 'r') as f:
        print(f"输入数据维度: {f['inputs'].shape}")
        print(f"目标数据维度: {f['targets'].shape}")
        print("元数据:", dict(f.attrs))

        scene_size = 1.0
        N = 10  # 可视化样本数
        max_levels = 4  # 最大金字塔层数
        sigma_base = 0.1
        # 读取数据
        X_samples = f['inputs'][:N]
        Y_samples = f['targets'][:N]
        grid_size = f.attrs['grid_size']

        # 创建自适应布局
        fig = plt.figure(figsize=(6 * N, 10))
        plt.suptitle(f"Radiation Field Visualization (First {N} Samples)",
                     y=0.97, fontsize=14)

        # 定义网格布局
        gs = fig.add_gridspec(
            nrows=3, ncols=N * max_levels,
            height_ratios=[1.2, 1.2, 0.8],  # 三行高度比例
            hspace=0.3, wspace=0.1
        )

        for i in range(N):
            # ========================
            # 第一行：原始辐射场
            # ========================
            ax_main = fig.add_subplot(gs[0, i * max_levels:(i + 1) * max_levels])
            im = ax_main.imshow(
                Y_samples[i],
                origin='lower',
                extent=[0, scene_size, 0, scene_size],
                cmap='plasma'
            )
            plt.colorbar(im, ax=ax_main, label='Radiation Intensity')
            ax_main.set_title(
                f"Sample {i + 1}\nMax={Y_samples[i].max():.2e} | Size={Y_samples[i].shape}",
                fontsize=10
            )

            # ========================
            # 第二行：3D球体配置
            # ========================
            ax3d = fig.add_subplot(
                gs[1, i * max_levels:(i + 1) * max_levels],
                projection='3d'
            )
            ax3d.set_title(f"Sphere Configuration {i + 1}", fontsize=10, pad=8)

            # 解析球体数据
            spheres = [s for s in X_samples[i] if s[3] > 0]  # 过滤无效球体

            # 绘制每个球体
            for idx, (x, y, z, r, *_) in enumerate(spheres):
                # 生成球面网格
                u = np.linspace(0, 2 * np.pi, 20)
                v = np.linspace(0, np.pi, 20)
                x_sphere = x + r * np.outer(np.cos(u), np.sin(v))
                y_sphere = y + r * np.outer(np.sin(u), np.sin(v))
                z_sphere = z + r * np.outer(np.ones_like(u), np.cos(v))

                # 绘制3D表面
                ax3d.plot_surface(
                    x_sphere, y_sphere, z_sphere,
                    color=plt.cm.viridis(idx / len(spheres)),
                    alpha=0.4
                )

                # 在2D主图上添加投影
                circ = plt.Circle(
                    (y, x), r,
                    fill=False,
                    edgecolor='lime',
                    linestyle='--',
                    linewidth=1.2,
                    alpha=0.7
                )
                ax_main.add_patch(circ)

            ax3d.set(
                xlim=(0, scene_size),
                ylim=(0, scene_size),
                zlim=(0, scene_size),
                xticks=np.linspace(0, 1, 5),
                yticks=np.linspace(0, 1, 5),
                zticks=np.linspace(0, 1, 5)
            )
            ax3d.view_init(elev=25, azim=-60)
            ax3d.grid(False)



    plt.subplots_adjust(
        left=0.05,
        right=0.95,
        bottom=0.05,
        top=0.9
    )
    plt.show()