import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import Layer
import tensorflow as tf
from RTE_train import SimpleRadiationModel, GaussianPyramidLoss, preprocess  # 导入自定义类

# 导入蒙特卡洛仿真模块
import sys

sys.path.append('.')  # 确保可以导入当前目录的模块
from MonteCarlo_GPU_WithStats_FreeBoundary import BatchSimulator, Sphere  # 导入数据生成器中的仿真类

# 全局配置参数
# ------------------------------
MAX_SPHERES = 5  # 场景中允许的最大小球数量（动态填充）
SPHERE_FEAT_DIM = 8  # 每个小球的特征维度
GRID_SIZE = 50  # 输出辐射场的空间分辨率
HIDDEN_DIM = 256  # Transformer隐藏层维度
NUM_HEADS = 8  # 多头注意力头数
BATCH_SIZE = 64  # 调整为小批次训练
LEARNING_RATE = 1e-4
FOURIER_BANDS = 10  # 傅里叶特征频带数
TRAIN_TEST_SPLIT = 0.2  # 验证集比例
epoch_num = 500  # 训练轮次
# 物理参数
SCENE_SIZE = 1.0
Z_PLANE = 1.0
MAX_RADIUS = 0.08
MAX_ALPHA = 0.1
MAX_SIGMA = 0.01
MAX_n = 2.0
MAX_TEMP = 3000.0

# 蒙特卡洛仿真参数
NUM_PHOTONS_SIM = 5000000  # 仿真使用的光子数量


# ------------------------------
# 介质球体类（数据结构定义）
# ------------------------------
class Sphere:
    """表示参与辐射传输计算的介质球体"""

    def __init__(self, center, radius, alpha, sigma, n, temperature):
        """
        初始化物理参数
        :param center: 球心坐标 [x,y,z]（单位：米）
        :param radius: 半径（单位：米）
        :param alpha: 吸收系数（单位：m^-1）
        :param sigma: 散射系数（单位：m^-1）
        :param n: 折射率（无量纲）
        :param temperature: 温度（单位：开尔文）
        """
        self.center = np.array(center)  # 转换为numpy数组便于计算
        self.radius = radius
        self.alpha = alpha
        self.sigma = sigma
        self.n = n
        self.temperature = temperature


def analyze_spatial_sensitivity(model, test_case, ax=None):
    """空间敏感性分析函数"""
    # 准备输入数据
    sphere_feats, sphere_mask, query_points = preprocess([test_case])

    # 转换可训练变量
    query_points_tensor = tf.convert_to_tensor(query_points, dtype=tf.float32)
    query_points_tensor = tf.Variable(query_points_tensor)  # 转换为变量以支持梯度计算

    with tf.GradientTape() as tape:
        pred = model((sphere_feats, sphere_mask, query_points_tensor))
        grad = tape.gradient(pred, query_points_tensor)

    # 可视化梯度分布
    grad_magnitude = np.linalg.norm(grad[0].numpy(), axis=-1).reshape(GRID_SIZE, GRID_SIZE)

    if ax is None:
        plt.figure(figsize=(10, 8))
        im = plt.imshow(grad_magnitude, cmap='viridis', origin='lower')
        plt.colorbar(im, label='Gradient Magnitude')
        plt.title("Spatial Sensitivity Analysis")
        plt.show()
    else:
        im = ax.imshow(grad_magnitude, cmap='viridis', origin='lower')
        ax.set_title("Spatial Sensitivity Analysis", fontsize=12)
        plt.colorbar(im, ax=ax, label='Gradient Magnitude')

    return grad_magnitude

def predict_radiation(spheres):
    """
    完整预测流程函数
    :param spheres: 包含Sphere对象的列表（需要符合训练数据格式）
    :return: 辐射场预测结果（50x50网格）
    """
    # 数据预处理
    sphere_feats, sphere_mask, query_points = preprocess([spheres])  # 保持批次维度
    print("[输入形状] sphere_feats:", sphere_feats.shape)  # 应为 (1, 5, 8)
    print("[输入形状] query_points:", query_points.shape)  # 应为 (1, 2500, 3)
    # 模型预测
    prediction = model.predict((sphere_feats, sphere_mask, query_points))

    return 0.0032510000746697187*prediction[0]  # 去除批次维度


def run_monte_carlo_simulation(spheres):
    """
    运行蒙特卡洛仿真
    :param spheres: 包含Sphere对象的列表
    :return: 仿真结果（50x50网格）
    """
    # 创建仿真器
    simulator = BatchSimulator(
        batch_size=1,  # 单场景
        num_photons_per_scene=NUM_PHOTONS_SIM,
        max_steps=500  # 与训练时保持一致
    )

    # 准备数据
    simulator.prepare_batch([spheres])

    # 运行仿真
    result = simulator.run_batch()

    return result[0]  # 去除批次维度


# 加载已保存的模型（需要包含自定义层定义）
model = SimpleRadiationModel(
    fourier_bands=FOURIER_BANDS,
    grid_size=GRID_SIZE,
    hidden_dim=HIDDEN_DIM,  # 需与训练时一致
    num_heads=NUM_HEADS
)

print("✅ 模型加载成功")
dummy_input = (
    tf.random.uniform((1, MAX_SPHERES, SPHERE_FEAT_DIM)),  # 形状 (1, 5, 8)
    tf.random.uniform((1, MAX_SPHERES)),  # 形状 (1, 5)
    tf.random.uniform((1, GRID_SIZE ** 2, 3))  # 形状 (1, 2500, 3)
)

model(dummy_input)  # 关键步骤：构建计算图
model.load_weights("radiation_weights_10000.h5")
print("✅ 权重加载成功")

# model.summary()

# 示例使用 #####################################################
if __name__ == "__main__":
    # 1. 创建测试用介质球配置
    test_spheres = [
        Sphere(
            center=[0.32 * SCENE_SIZE, 0.41 * SCENE_SIZE, 0.85 * SCENE_SIZE],
            radius=0.07 * SCENE_SIZE,
            alpha=0.008,
            sigma=0.042,
            n=1.62,
            temperature=1006 / MAX_TEMP * MAX_TEMP  # 按训练时的归一化比例设置
        ),
        Sphere(
            center=[0.32 * SCENE_SIZE, 0.41 * SCENE_SIZE, 0.55 * SCENE_SIZE],
            radius=0.07 * SCENE_SIZE,
            alpha=0.008,
            sigma=0.042,
            n=1.62,
            temperature=2906 / MAX_TEMP * MAX_TEMP  # 按训练时的归一化比例设置
        ),
        # Sphere(
        #     center=[0.32 * SCENE_SIZE, 0.31 * SCENE_SIZE, 0.45 * SCENE_SIZE],
        #     radius=0.07 * SCENE_SIZE,
        #     alpha=0.008,
        #     sigma=0.042,
        #     n=1.62,
        #     temperature=1906 / MAX_TEMP * MAX_TEMP  # 按训练时的归一化比例设置
        # ),
        # Sphere(
        #     center=[0.35 * SCENE_SIZE, 0.41 * SCENE_SIZE, 0.30 * SCENE_SIZE],
        #     radius=0.02 * SCENE_SIZE,
        #     alpha=0.001,
        #     sigma=0.062,
        #     n=1.74,
        #     temperature=1886 / MAX_TEMP * MAX_TEMP  # 按训练时的归一化比例设置
        # ),
        # Sphere(
        #     center=[0.58 * SCENE_SIZE, 0.60 * SCENE_SIZE, 0.88 * SCENE_SIZE],
        #     radius=0.04 * SCENE_SIZE,
        #     alpha=0.005,
        #     sigma=0.031,
        #     n=1.50,
        #     temperature=1203 / MAX_TEMP * MAX_TEMP  # 按训练时的归一化比例设置
        # ),
    ]

    # 2. 执行神经网络预测
    print("运行神经网络预测...")
    nn_prediction = predict_radiation(test_spheres)

    # 3. 运行蒙特卡洛仿真
    print("运行蒙特卡洛仿真...")
    mc_simulation = run_monte_carlo_simulation(test_spheres)

    # 4. 计算差异
    difference = np.abs(nn_prediction - mc_simulation)
    relative_error = difference / (mc_simulation + 1e-10)  # 避免除以零

    # 5. 创建对比可视化
    fig = plt.figure(figsize=(18, 12))
    plt.suptitle("Radiation Field: Neural Network vs Monte Carlo Simulation", y=0.98, fontsize=16)

    # 创建2x3的网格布局
    gs = fig.add_gridspec(
        nrows=2, ncols=3,
        height_ratios=[1.0, 1.0],
        width_ratios=[1.0, 1.0, 1.0],
        hspace=0.25,
        wspace=0.3
    )

    # ========================
    # 第一行：神经网络预测
    # ========================
    ax_nn = fig.add_subplot(gs[0, 0])
    im_nn = ax_nn.imshow(
        nn_prediction,
        origin='lower',
        extent=[0, SCENE_SIZE, 0, SCENE_SIZE],
        cmap='plasma'
    )
    plt.colorbar(im_nn, ax=ax_nn, label='Radiation Intensity')
    ax_nn.set_title(
        f"Neural Network Prediction\n(Max={nn_prediction.max():.2e})",
        fontsize=12
    )

    # ========================
    # 第二行：蒙特卡洛仿真
    # ========================
    ax_mc = fig.add_subplot(gs[0, 1])
    im_mc = ax_mc.imshow(
        mc_simulation,
        origin='lower',
        extent=[0, SCENE_SIZE, 0, SCENE_SIZE],
        cmap='plasma'
    )
    plt.colorbar(im_mc, ax=ax_mc, label='Radiation Intensity')
    ax_mc.set_title(
        f"Monte Carlo Simulation\n(Max={mc_simulation.max():.2e}, {NUM_PHOTONS_SIM} photons)",
        fontsize=12
    )

    # ========================
    # 第三行：绝对差异
    # ========================
    ax_diff = fig.add_subplot(gs[0, 2])
    im_diff = ax_diff.imshow(
        difference,
        origin='lower',
        extent=[0, SCENE_SIZE, 0, SCENE_SIZE],
        cmap='Reds'
    )
    plt.colorbar(im_diff, ax=ax_diff, label='Absolute Difference')
    ax_diff.set_title(
        f"Absolute Difference\n(Max={difference.max():.2e})",
        fontsize=12
    )

    # ========================
    # 第四行：相对误差
    # ========================
    ax_err = fig.add_subplot(gs[1, 0])
    im_err = ax_err.imshow(
        relative_error,
        origin='lower',
        extent=[0, SCENE_SIZE, 0, SCENE_SIZE],
        cmap='Reds',
        norm=LogNorm(vmin=1e-3, vmax=1.0)  # 使用对数刻度
    )
    plt.colorbar(im_err, ax=ax_err, label='Relative Error')
    ax_err.set_title(
        f"Relative Error\n(Log scale)",
        fontsize=12
    )

    # ========================
    # 第五行：3D球体配置
    # ========================
    ax3d = fig.add_subplot(gs[1, 1], projection='3d')
    ax3d.set_title("3D Sphere Configuration", fontsize=12, pad=10)

    # 设置坐标轴范围
    ax3d.set_xlim(0, SCENE_SIZE)
    ax3d.set_ylim(0, SCENE_SIZE)
    ax3d.set_zlim(0, SCENE_SIZE)

    # 添加网格线
    ax3d.grid(True)

    # 设置坐标轴标签
    ax3d.set_xlabel('X')
    ax3d.set_ylabel('Y')
    ax3d.set_zlabel('Z')

    # 设置视角
    ax3d.view_init(elev=25, azim=-60)

    # 绘制每个球体
    for idx, sphere in enumerate(test_spheres):
        x, y, z = sphere.center
        r = sphere.radius

        # 生成球面网格
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x_sphere = x + r * np.outer(np.cos(u), np.sin(v))
        y_sphere = y + r * np.outer(np.sin(u), np.sin(v))
        z_sphere = z + r * np.outer(np.ones(np.size(u)), np.cos(v))

        # 绘制球体表面
        ax3d.plot_surface(
            x_sphere, y_sphere, z_sphere,
            color=plt.cm.viridis(idx / len(test_spheres)),
            alpha=0.4
        )

        # 在球心添加编号
        ax3d.text(x, y, z, f"{idx + 1}",
                  color='black',
                  fontsize=8,
                  ha='center',
                  va='center',
                  fontweight='bold')

    # ========================
    # 第六行：梯度分析
    # ========================
    ax_sens = fig.add_subplot(gs[1, 2])
    grad_magnitude = analyze_spatial_sensitivity(model, test_spheres, ax=ax_sens)

    # 计算统计指标
    mae = np.mean(difference)
    rmse = np.sqrt(np.mean(difference ** 2))
    max_abs_error = np.max(difference)
    mean_rel_error = np.mean(relative_error[mc_simulation > 0])  # 只考虑非零区域

    stats_text = (
        f"Comparison Statistics:\n\n"
        f"Mean Absolute Error: {mae:.2e}\n"
        f"Root Mean Square Error: {rmse:.2e}\n"
        f"Max Absolute Error: {max_abs_error:.2e}\n"
        f"Mean Relative Error: {mean_rel_error:.3f}\n\n"
        f"Simulation Parameters:\n"
        f"Photons: {NUM_PHOTONS_SIM}\n"
        f"Spheres: {len(test_spheres)}"
    )

    ax_sens.text(0.05, 0.95, stats_text, transform=ax_sens.transAxes,
                  fontsize=10, verticalalignment='top',
                  bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    # 在所有子图上添加球体投影
    for ax in [ax_nn, ax_mc, ax_diff, ax_err]:
        for idx, sphere in enumerate(test_spheres):
            x, y, z = sphere.center
            r = sphere.radius

            # 添加球体投影圆
            circ = plt.Circle(
                (y, x), r,
                fill=False,
                edgecolor='lime',
                linestyle='--',
                linewidth=1.2,
                alpha=0.7
            )
            ax.add_patch(circ)

            # 在球体中心添加编号
            ax.text(
                y, x, str(idx + 1),
                color='white',
                fontsize=8,
                ha='center',
                va='center',
                fontweight='bold'
            )

    plt.tight_layout()
    plt.show()