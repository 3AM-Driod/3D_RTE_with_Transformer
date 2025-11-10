import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.widgets import Slider, Button
import tensorflow as tf
from RTE_train_3D import PhysicsEnhancedRadiationModel, preprocess
import sys
import matplotlib.patheffects as path_effects

sys.path.append('.')
from MonteCarlo_GPU_WithStats_FreeBoundary_3dSence import BatchSimulator, Sphere

# 全局配置参数
MAX_SPHERES = 5
SPHERE_FEAT_DIM = 8
GRID_SIZE = 32
SCENE_SIZE = 1.0
NUM_PHOTONS_SIM = 10000000

# 加载模型
model = PhysicsEnhancedRadiationModel()

print("✅ 模型加载成功")
dummy_input = (
    tf.random.uniform((1, MAX_SPHERES, SPHERE_FEAT_DIM)),
    tf.random.uniform((1, MAX_SPHERES)),
    tf.random.uniform((1, GRID_SIZE ** 3, 3))
)
model(dummy_input)
model.load_weights("radiation_weights_10000_3D_grid32_NewModule.h5")
print("✅ 权重加载成功")


def predict_radiation_3d(spheres):
    """3D radiation field prediction"""
    sphere_feats, sphere_mask, query_points = preprocess([spheres])
    query_points = query_points[np.newaxis, :, :]
    prediction = model.predict((sphere_feats, sphere_mask, query_points))
    return 3.979140520095825 * prediction[0].reshape(GRID_SIZE, GRID_SIZE, GRID_SIZE)


def run_monte_carlo_simulation_3d(spheres):
    """3D Monte Carlo simulation"""
    simulator = BatchSimulator(
        batch_size=1,
        num_photons_per_scene=NUM_PHOTONS_SIM,
        max_steps=500
    )
    simulator.prepare_batch([spheres])
    result = simulator.run_batch()
    return result[0].reshape(GRID_SIZE, GRID_SIZE, GRID_SIZE)


def safe_log_norm(data, vmin=None, vmax=None):
    """安全创建对数归一化，处理零值和负值"""
    if vmin is None:
        # 找到数据中的最小正值
        positive_data = data[data > 0]
        if len(positive_data) > 0:
            vmin = np.min(positive_data)
        else:
            vmin = 1e-10  # 默认最小值

    if vmax is None:
        vmax = np.max(data)

    # 确保vmin是正数且小于vmax
    vmin = max(vmin, 1e-10)
    if vmax <= vmin:
        vmax = vmin * 10

    return LogNorm(vmin=vmin, vmax=vmax)


def visualize_comparison_interactive(nn_prediction, mc_simulation, spheres, scene_idx=0):
    """Interactive visualization of neural network prediction vs Monte Carlo simulation with error analysis"""

    # 计算误差
    absolute_error = np.abs(nn_prediction - mc_simulation)

    # 创建坐标轴
    x = np.linspace(0, SCENE_SIZE, GRID_SIZE)
    y = np.linspace(0, SCENE_SIZE, GRID_SIZE)
    z = np.linspace(0, SCENE_SIZE, GRID_SIZE)

    # 初始切片位置
    init_slices = {
        'XY': GRID_SIZE // 2,  # Z direction middle slice
        'XZ': GRID_SIZE // 2,  # Y direction middle slice
        'YZ': GRID_SIZE // 2  # X direction middle slice
    }

    # 创建更紧凑的图形
    fig = plt.figure(figsize=(20, 12))

    # 调整布局
    plt.subplots_adjust(left=0.06, right=0.82, bottom=0.08, top=0.92, hspace=0.3, wspace=0.3)

    # 创建子图网格
    gs = plt.GridSpec(3, 3, figure=fig, left=0.06, right=0.75, top=0.88, bottom=0.08, hspace=0.4, wspace=0.3)

    # 存储图像和文本对象
    images = {}
    text_objects = {}
    patches = {}
    colorbars = {}

    # 全局状态：是否使用对数映射
    use_log_scale = True

    # 为每个切片类型创建子图
    plot_types = ['NN Prediction', 'MC Simulation', 'Absolute Error']
    data_sources = [nn_prediction, mc_simulation, absolute_error]
    cmaps = ['plasma', 'plasma', 'Reds']

    # 初始化所有子图
    for row, (plot_type, data, cmap) in enumerate(zip(plot_types, data_sources, cmaps)):
        # XY切片
        ax_xy = fig.add_subplot(gs[row, 0])
        data_xy = data[:, :, init_slices['XY']].T

        if use_log_scale:
            im_xy = ax_xy.imshow(data_xy, cmap=cmap, origin='lower',
                                 extent=[0, SCENE_SIZE, 0, SCENE_SIZE],
                                 norm=safe_log_norm(data_xy))
        else:
            im_xy = ax_xy.imshow(data_xy, cmap=cmap, origin='lower',
                                 extent=[0, SCENE_SIZE, 0, SCENE_SIZE])
        ax_xy.set_xlabel('X (m)', fontsize=9)
        ax_xy.set_ylabel('Y (m)', fontsize=9)
        ax_xy.set_title(f'{plot_type}\nXY Slice (Z={z[init_slices["XY"]]:.2f}m)',
                        fontsize=10, pad=10)

        cbar_xy = plt.colorbar(im_xy, ax=ax_xy, shrink=0.8)
        cbar_xy.ax.tick_params(labelsize=7)

        # XZ切片
        ax_xz = fig.add_subplot(gs[row, 1])
        data_xz = data[:, init_slices['XZ'], :].T

        if use_log_scale:
            im_xz = ax_xz.imshow(data_xz, cmap=cmap, origin='lower',
                                 extent=[0, SCENE_SIZE, 0, SCENE_SIZE],
                                 norm=safe_log_norm(data_xz))
        else:
            im_xz = ax_xz.imshow(data_xz, cmap=cmap, origin='lower',
                                 extent=[0, SCENE_SIZE, 0, SCENE_SIZE])
        ax_xz.set_xlabel('X (m)', fontsize=9)
        ax_xz.set_ylabel('Z (m)', fontsize=9)
        ax_xz.set_title(f'{plot_type}\nXZ Slice (Y={y[init_slices["XZ"]]:.2f}m)',
                        fontsize=10, pad=10)
        cbar_xz = plt.colorbar(im_xz, ax=ax_xz, shrink=0.8)
        cbar_xz.ax.tick_params(labelsize=7)

        # YZ切片
        ax_yz = fig.add_subplot(gs[row, 2])
        data_yz = data[init_slices['YZ'], :, :].T

        if use_log_scale:
            im_yz = ax_yz.imshow(data_yz, cmap=cmap, origin='lower',
                                 extent=[0, SCENE_SIZE, 0, SCENE_SIZE],
                                 norm=safe_log_norm(data_yz))
        else:
            im_yz = ax_yz.imshow(data_yz, cmap=cmap, origin='lower',
                                 extent=[0, SCENE_SIZE, 0, SCENE_SIZE])
        ax_yz.set_xlabel('Y (m)', fontsize=9)
        ax_yz.set_ylabel('Z (m)', fontsize=9)
        ax_yz.set_title(f'{plot_type}\nYZ Slice (X={x[init_slices["YZ"]]:.2f}m)',
                        fontsize=10, pad=10)
        cbar_yz = plt.colorbar(im_yz, ax=ax_yz, shrink=0.8)
        cbar_yz.ax.tick_params(labelsize=7)

        # 存储图像对象
        images[f'{plot_type}_xy'] = im_xy
        images[f'{plot_type}_xz'] = im_xz
        images[f'{plot_type}_yz'] = im_yz

        # 存储标题文本对象
        text_objects[f'{plot_type}_xy'] = ax_xy.title
        text_objects[f'{plot_type}_xz'] = ax_xz.title
        text_objects[f'{plot_type}_yz'] = ax_yz.title

        # 存储颜色条对象
        colorbars[f'{plot_type}_xy'] = cbar_xy
        colorbars[f'{plot_type}_xz'] = cbar_xz
        colorbars[f'{plot_type}_yz'] = cbar_yz

        # 存储子图对象用于后续更新球体投影
        patches[f'{plot_type}_xy'] = {'ax': ax_xy, 'patches': [], 'texts': []}
        patches[f'{plot_type}_xz'] = {'ax': ax_xz, 'patches': [], 'texts': []}
        patches[f'{plot_type}_yz'] = {'ax': ax_yz, 'patches': [], 'texts': []}

        # 初始绘制球体投影
        for plot_key, ax, slice_type in zip(
                [f'{plot_type}_xy', f'{plot_type}_xz', f'{plot_type}_yz'],
                [ax_xy, ax_xz, ax_yz],
                ['XY', 'XZ', 'YZ']
        ):
            _draw_sphere_projections(ax, spheres, slice_type, init_slices, patches[plot_key])

    # 调整滑块位置
    ax_slider_z = plt.axes([0.78, 0.7, 0.02, 0.25])
    ax_slider_y = plt.axes([0.81, 0.7, 0.02, 0.25])
    ax_slider_x = plt.axes([0.84, 0.7, 0.02, 0.25])

    slider_z = Slider(ax_slider_z, 'Z\nSlice', 0, GRID_SIZE - 1, valinit=init_slices['XY'],
                      valstep=1, orientation='vertical')
    slider_y = Slider(ax_slider_y, 'Y\nSlice', 0, GRID_SIZE - 1, valinit=init_slices['XZ'],
                      valstep=1, orientation='vertical')
    slider_x = Slider(ax_slider_x, 'X\nSlice', 0, GRID_SIZE - 1, valinit=init_slices['YZ'],
                      valstep=1, orientation='vertical')

    # 调整按钮位置
    ax_button = plt.axes([0.78, 0.45, 0.08, 0.03])
    button = Button(ax_button, 'Log/Linear', color='lightblue', hovercolor='0.975')

    # 调整误差统计面板位置
    ax_stats = plt.axes([0.76, 0.05, 0.22, 0.35])
    ax_stats.axis('off')

    # 计算统计指标
    mae = np.mean(absolute_error)
    mse = np.mean(absolute_error ** 2)
    rmse = np.sqrt(mse)
    max_abs_error = np.max(absolute_error)

    # 相关性分析
    nn_flat = nn_prediction.flatten()
    mc_flat = mc_simulation.flatten()
    correlation = np.corrcoef(nn_flat, mc_flat)[0, 1]

    stats_text = f"""Error Analysis Statistics (Scene {scene_idx})

Absolute Error:
MAE: {mae:.2e}
MSE: {mse:.2e}
RMSE: {rmse:.2e}
Max AE: {max_abs_error:.2e}

Correlation:
Pearson R: {correlation:.3f}

Data Range:
NN Prediction: [{np.min(nn_prediction):.2e}, {np.max(nn_prediction):.2e}]
MC Simulation: [{np.min(mc_simulation):.2e}, {np.max(mc_simulation):.2e}]

Spheres: {len(spheres)}
Current Scale: {'Log Scale' if use_log_scale else 'Linear Scale'}"""

    stats_text_obj = ax_stats.text(0.05, 0.95, stats_text, transform=ax_stats.transAxes,
                                   fontsize=8, verticalalignment='top', fontfamily='monospace',
                                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))

    # 更新函数（切片位置）
    def update_slices(val):
        z_slice = int(slider_z.val)
        y_slice = int(slider_y.val)
        x_slice = int(slider_x.val)

        current_slices = {'XY': z_slice, 'XZ': y_slice, 'YZ': x_slice}

        # 更新所有图像数据
        for plot_type in plot_types:
            data = data_sources[plot_types.index(plot_type)]

            # 获取当前切片的数据
            data_xy = data[:, :, z_slice].T
            data_xz = data[:, y_slice, :].T
            data_yz = data[x_slice, :, :].T

            # 更新图像数据
            images[f'{plot_type}_xy'].set_data(data_xy)
            images[f'{plot_type}_xz'].set_data(data_xz)
            images[f'{plot_type}_yz'].set_data(data_yz)

            # 更新标题
            text_objects[f'{plot_type}_xy'].set_text(f'{plot_type}\nXY Slice (Z={z[z_slice]:.2f}m)')
            text_objects[f'{plot_type}_xz'].set_text(f'{plot_type}\nXZ Slice (Y={y[y_slice]:.2f}m)')
            text_objects[f'{plot_type}_yz'].set_text(f'{plot_type}\nYZ Slice (X={x[x_slice]:.2f}m)')

            # 更新归一化
            if use_log_scale:
                images[f'{plot_type}_xy'].set_norm(safe_log_norm(data_xy))
                images[f'{plot_type}_xz'].set_norm(safe_log_norm(data_xz))
                images[f'{plot_type}_yz'].set_norm(safe_log_norm(data_yz))
            else:
                images[f'{plot_type}_xy'].set_norm(Normalize(vmin=data_xy.min(), vmax=data_xy.max()))
                images[f'{plot_type}_xz'].set_norm(Normalize(vmin=data_xz.min(), vmax=data_xz.max()))
                images[f'{plot_type}_yz'].set_norm(Normalize(vmin=data_yz.min(), vmax=data_yz.max()))

            # 更新球体投影
            for plot_key, slice_type in zip(
                    [f'{plot_type}_xy', f'{plot_type}_xz', f'{plot_type}_yz'],
                    ['XY', 'XZ', 'YZ']
            ):
                _update_sphere_projections(patches[plot_key], spheres, slice_type, current_slices)

        fig.canvas.draw_idle()

    # 切换对数/线性尺度的函数
    def toggle_scale(event):
        nonlocal use_log_scale, stats_text_obj
        use_log_scale = not use_log_scale

        z_slice = int(slider_z.val)
        y_slice = int(slider_y.val)
        x_slice = int(slider_x.val)

        # 更新所有图像的归一化方式
        for plot_type in plot_types:
            data = data_sources[plot_types.index(plot_type)]

            data_xy = data[:, :, z_slice].T
            data_xz = data[:, y_slice, :].T
            data_yz = data[x_slice, :, :].T

            if use_log_scale:
                images[f'{plot_type}_xy'].set_norm(safe_log_norm(data_xy))
                images[f'{plot_type}_xz'].set_norm(safe_log_norm(data_xz))
                images[f'{plot_type}_yz'].set_norm(safe_log_norm(data_yz))
            else:
                images[f'{plot_type}_xy'].set_norm(Normalize(vmin=data_xy.min(), vmax=data_xy.max()))
                images[f'{plot_type}_xz'].set_norm(Normalize(vmin=data_xz.min(), vmax=data_xz.max()))
                images[f'{plot_type}_yz'].set_norm(Normalize(vmin=data_yz.min(), vmax=data_yz.max()))

        # 更新统计面板
        stats_text = f"""Error Analysis Statistics (Scene {scene_idx})

Absolute Error:
MAE: {mae:.2e}
MSE: {mse:.2e}
RMSE: {rmse:.2e}
Max AE: {max_abs_error:.2e}

Correlation:
Pearson R: {correlation:.3f}

Data Range:
NN Prediction: [{np.min(nn_prediction):.2e}, {np.max(nn_prediction):.2e}]
MC Simulation: [{np.min(mc_simulation):.2e}, {np.max(mc_simulation):.2e}]

Spheres: {len(spheres)}
Current Scale: {'Log Scale' if use_log_scale else 'Linear Scale'}"""

        stats_text_obj.set_text(stats_text)
        button.label.set_text(f'Switch to {"Linear" if use_log_scale else "Log"} Scale')
        fig.canvas.draw_idle()

    # 连接滑块事件
    slider_z.on_changed(update_slices)
    slider_y.on_changed(update_slices)
    slider_x.on_changed(update_slices)

    # 连接按钮事件
    button.on_clicked(toggle_scale)

    plt.show()

    # 打印详细统计信息
    print("\n" + "=" * 60)
    print("Detailed Error Analysis Report")
    print("=" * 60)
    print(f"Absolute Error Statistics:")
    print(f"  MAE (Mean Absolute Error): {mae:.4e}")
    print(f"  MSE (Mean Squared Error): {mse:.4e}")
    print(f"  RMSE (Root Mean Squared Error): {rmse:.4e}")
    print(f"  Max Absolute Error: {max_abs_error:.4e}")
    print(f"\nCorrelation Analysis:")
    print(f"  Pearson Correlation Coefficient: {correlation:.4f}")
    print(f"  Prediction Range: [{np.min(nn_prediction):.4e}, {np.max(nn_prediction):.4e}]")
    print(f"  Simulation Range: [{np.min(mc_simulation):.4e}, {np.max(mc_simulation):.4e}]")


def _draw_sphere_projections(ax, spheres, slice_type, slices, patch_dict):
    """Draw sphere projections on specified slice"""
    for j, sphere in enumerate(spheres):
        cx, cy, cz, r = sphere.center[0], sphere.center[1], sphere.center[2], sphere.radius

        if slice_type == 'XY':
            circle = plt.Circle((cx, cy), r, fill=False, color='red',
                                linewidth=1, linestyle='--', alpha=0.7)
            ax.add_patch(circle)
            text = ax.text(cx, cy, str(j + 1), color='white', fontsize=8,
                           fontweight='bold', ha='center', va='center')
        elif slice_type == 'XZ':
            circle = plt.Circle((cx, cz), r, fill=False, color='red',
                                linewidth=1, linestyle='--', alpha=0.7)
            ax.add_patch(circle)
            text = ax.text(cx, cz, str(j + 1), color='white', fontsize=8,
                           fontweight='bold', ha='center', va='center')
        else:  # YZ
            circle = plt.Circle((cy, cz), r, fill=False, color='red',
                                linewidth=1, linestyle='--', alpha=0.7)
            ax.add_patch(circle)
            text = ax.text(cy, cz, str(j + 1), color='white', fontsize=8,
                           fontweight='bold', ha='center', va='center')

        text.set_path_effects([
            path_effects.Stroke(linewidth=2, foreground='black'),
            path_effects.Normal()
        ])

        patch_dict['patches'].append(circle)
        patch_dict['texts'].append(text)


def _update_sphere_projections(patch_dict, spheres, slice_type, slices):
    """Update sphere projections (clear and redraw)"""
    for patch in patch_dict['patches']:
        patch.remove()
    for text in patch_dict['texts']:
        text.remove()

    patch_dict['patches'] = []
    patch_dict['texts'] = []

    _draw_sphere_projections(patch_dict['ax'], spheres, slice_type, slices, patch_dict)


def compute_gradient_3d_central(field, dx=1.0, dy=1.0, dz=1.0):
    """
    TensorFlow版本的三维梯度计算。
    假设field的形状为 [batch_size, depth, height, width] 或 [batch_size, height, width, depth]？需要统一。
    通常，对于3D数据，TensorFlow使用 `channels_last`，所以形状可能是 [batch, depth, height, width, channels]？但这里场是标量，所以可能没有通道。
    用户代码中是 (32,32,32)，所以假设输入是 [batch, dim1, dim2, dim3]。
    为了简单，假设field的形状为 [batch_size, nx, ny, nz]，其中nx, ny, nz是空间维度。
    """
    # 计算X方向梯度
    # 内部点：中心差分
    # 使用切片，注意TensorFlow切片语法
    # 对于每个批次，计算梯度
    # 中心部分：field[:, 2:nx, :, :] - field[:, 0:nx-2, :, :]
    center_x = (field[:, 2:, :, :] - field[:, :-2, :, :]) / (2 * dx)
    # 将center_x赋值给grad_x的内部点：grad_x[:, 1:nx-1, :, :]
    # 使用tf.concat或tf.pad来处理边界
    # 前边界：前向差分
    front_x = (field[:, 1:2, :, :] - field[:, 0:1, :, :]) / dx  # 形状 [batch, 1, ny, nz]
    # 后边界：后向差分
    back_x = (field[:, -1:, :, :] - field[:, -2:-1, :, :]) / dx  # 形状 [batch, 1, ny, nz]
    # 组合grad_x：沿第1维（nx维度）连接 front_x, center_x, back_x
    # 但center_x的长度是nx-2，所以需要调整索引
    grad_x = tf.concat([front_x, center_x, back_x], axis=1)

    # 类似处理Y和Z方向
    # Y方向：沿第2维（ny维度）
    center_y = (field[:, :, 2:, :] - field[:, :, :-2, :]) / (2 * dy)
    front_y = (field[:, :, 1:2, :] - field[:, :, 0:1, :]) / dy
    back_y = (field[:, :, -1:, :] - field[:, :, -2:-1, :]) / dy
    grad_y = tf.concat([front_y, center_y, back_y], axis=2)

    # Z方向：沿第3维（nz维度）
    center_z = (field[:, :, :, 2:] - field[:, :, :, :-2]) / (2 * dz)
    front_z = (field[:, :, :, 1:2] - field[:, :, :, 0:1]) / dz
    back_z = (field[:, :, :, -1:] - field[:, :, :, -2:-1]) / dz
    grad_z = tf.concat([front_z, center_z, back_z], axis=3)
    grad_magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
    epsilon = 1e-8
    scaling_factor = 1.0 / (grad_magnitude + epsilon)
    grad_x_l2 = grad_x * scaling_factor
    grad_y_l2 = grad_y * scaling_factor
    grad_z_l2 = grad_z * scaling_factor
    gradient_matrix =tf.stack([grad_x_l2, grad_y_l2, grad_z_l2], axis=-1)  # 形状 [batch, nx, ny, nz, 3]

    # 堆叠梯度
    # gradient_matrix =tf.stack([grad_x, grad_y, grad_z], axis=-1)  # 形状 [batch, nx, ny, nz, 3]

    return np.squeeze(gradient_matrix)
if __name__ == "__main__":
    # 测试球体配置
    test_spheres = [
        Sphere(
            center=[0.36, 0.54, 0.60],
            radius=0.047,
            alpha=0.345,
            sigma=9.7,
            n=1.35,
            temperature=613
        ),
        Sphere(
            center=[0.46, 0.64, 0.30],
            radius=0.038,
            alpha=0.764,
            sigma=5.26,
            n=1.81,
            temperature=3268
        ),
    ]

    print("进行nn预测...")
    nn_prediction = predict_radiation_3d(test_spheres)

    print("进行蒙卡预测...")
    mc_simulation = run_monte_carlo_simulation_3d(test_spheres)
    # grad_xyz=compute_gradient_3d_central(mc_simulation[np.newaxis, :, :, :])
    # print(grad_xyz.shape)
    print("Generating interactive error analysis visualization...")
    visualize_comparison_interactive(nn_prediction, mc_simulation, test_spheres)