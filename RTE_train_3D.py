import json
import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
import h5py
import datetime
from sklearn.model_selection import train_test_split
import os
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts
import tensorflow_addons as tfa
from MonteCarlo_GPU_WithStats_FreeBoundary_3dSence import  PARAM_RANGES
# 全局配置参数
# ------------------------------
SPHERE_FEAT_DIM = 8  # 每个小球的特征维度
GRID_SIZE = 32  # 输出辐射场的空间分辨率
HIDDEN_DIM = 128  # Transformer隐藏层维度
NUM_HEADS = 4  # 多头注意力头数
BATCH_SIZE = 1# 调整为小批次训练
FOURIER_BANDS = 10  # 傅里叶特征频带数
TRAIN_TEST_SPLIT = 0.2  # 验证集比例
epoch_num=2000  # 训练轮次
# 物理参数
SCENE_SIZE = 1.0
MAX_SPHERES = PARAM_RANGES['num_spheres'][1]
MAX_RADIUS = PARAM_RANGES['radius'][1]
MAX_ALPHA = PARAM_RANGES['alpha'][1]
MAX_SIGMA = PARAM_RANGES['sigma'][1]
MAX_n = PARAM_RANGES['n'][1]
MAX_TEMP = PARAM_RANGES['temperature'][1]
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

# ------------------------------
# 改进的数据预处理和加载
# ------------------------------
def preprocess(spheres_list):
    """
    将Sphere对象列表转换为模型输入张量
    :param spheres_list: 批次中的小球列表（每个元素是Sphere实例的列表）
    :return: 元组 (sphere_feats, sphere_mask, query_points)
    """
    batch_size = len(spheres_list)

    # 初始化输入张量
    sphere_feats = np.zeros((batch_size, MAX_SPHERES, SPHERE_FEAT_DIM), dtype=np.float32)
    sphere_mask = np.zeros((batch_size, MAX_SPHERES), dtype=np.float32)  # 存在掩码

    # 填充每个样本的小球数据
    for i, spheres in enumerate(spheres_list):
        num_spheres = min(len(spheres), MAX_SPHERES)
        sphere_mask[i, :num_spheres] = 1.0  # 有效位置标记为1

        for j in range(num_spheres):
            s = spheres[j]
            # 特征归一化（提升训练稳定性）
            center = s.center / SCENE_SIZE  # 坐标归一化到[0,1]
            radius = s.radius / MAX_RADIUS  # 半径归一化
            alpha = s.alpha / MAX_ALPHA
            sigma = s.sigma / MAX_SIGMA
            n = s.n / MAX_n
            temperature = s.temperature / MAX_TEMP  # 温度归一化

            # 组合特征向量 [x, y, z, radius, alpha, sigma, n, temperature]
            sphere_feats[i, j] = [
                *center,  # 解包坐标（x,y,z）
                radius,
                alpha,
                sigma,
                n,
                temperature
            ]

    return (sphere_feats, sphere_mask)
def load_training_data(filename):
    """从HDF5文件加载训练数据并转换为Sphere对象列表"""
    with h5py.File(filename, 'r') as f:
        X_feats = f['inputs'][:]  # 形状 (dataset_size, 5, 8)
        Y = f['targets'][:]  # 形状 (dataset_size, 50, 50, 50)

    spheres_list = []
    for batch_idx in range(X_feats.shape[0]):
        spheres = []
        # 遍历当前样本的所有可能的小球（最多5个）
        for sphere_idx in range(X_feats.shape[1]):
            # 提取单个小球特征 [x,y,z,radius,alpha,sigma,n,temperature]
            feat = X_feats[batch_idx, sphere_idx, :]

            # 判断是否为有效小球（根据半径是否大于0）
            if feat[3] > 0:  # 若归一化后的半径为0，视为无效填充
                # 特征值
                center = feat[0:3]   # 坐标恢复实际尺寸（米）
                radius = feat[3]
                alpha = feat[4]  # 吸收系数保持原单位（m^-1）
                sigma = feat[5]  # 散射系数保持原单位（m^-1）
                n = feat[6]  # 折射率无单位
                temperature = feat[7]   # 温度为开尔文

                # 创建Sphere对象并添加到列表
                spheres.append(Sphere(
                    center=center.tolist(),
                    radius=radius,
                    alpha=alpha,
                    sigma=sigma,
                    n=n,
                    temperature=temperature
                ))
        spheres_list.append(spheres)
    X = spheres_list
    return X, Y
class FourierFeatureEncoding(layers.Layer):
    def __init__(self, L: int = 10, input_dim: int = 3, scale: float = 1.0):
        super().__init__()
        self.L = L  # FOURIER_BANDS
        self.input_dim = input_dim
        self.frequencies = 2.0   **   tf.range(L, dtype=tf.float32)  # [2^0, 2^1, ..., 2^(L-1)]
        self.scale = scale  # 可选缩放因子

    def call(self, x: tf.Tensor) -> tf.Tensor:
        # 输入 x 形状: [B, ..., input_dim]
        x_proj = self.scale * x  # 可选的缩放（例如 NeRF 中 scale=10）

        # 计算所有频率的 sin 和 cos
        sin_features = tf.sin(2 * np.pi * x_proj[..., tf.newaxis] * self.frequencies)
        cos_features = tf.cos(2 * np.pi * x_proj[..., tf.newaxis] * self.frequencies)

        # 拼接原始坐标 + 所有频段特征
        encoded = tf.concat([
            x,  # 保留原始坐标信息
            tf.reshape(sin_features, (*x.shape[:-1], -1)),
            tf.reshape(cos_features, (*x.shape[:-1], -1))
        ], axis=-1)

        return encoded  # 输出形状: [B, ..., input_dim*(1 + 2L)]
    def get_config(self):
        # 必须包含所有构造函数参数
        return {"L": self.L, "input_dim": self.input_dim, "scale": self.scale}


class GeometricRelationEncoder(layers.Layer):
    """显式编码空间几何关系"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.distance_encoder = tf.keras.Sequential([
            layers.Dense(32, activation='relu'),
            layers.Dense(16),  # 输出距离编码
        ])
        self.direction_encoder = tf.keras.Sequential([
            layers.Dense(32, activation='relu'),
            layers.Dense(16),  # 输出方向编码
        ])

    def call(self, query_points, sphere_features):
        """
        query_points: [B, M, 3] 空间查询点
        sphere_features: [B, N, 8] 球体特征(包含坐标)
        """
        batch_size = tf.shape(query_points)[0]
        num_queries = tf.shape(query_points)[1]
        num_spheres = tf.shape(sphere_features)[1]

        # 提取球心坐标 (前3个特征)
        sphere_centers = sphere_features[:, :, 0:3]  # [B, N, 3]

        # 计算相对几何关系
        # 扩展维度用于广播计算
        queries_exp = tf.tile(query_points[:, :, tf.newaxis, :], [1, 1, num_spheres, 1])  # [B, M, N, 3]
        spheres_exp = tf.tile(sphere_centers[:, tf.newaxis, :, :], [1, num_queries, 1, 1])  # [B, M, N, 3]

        # 计算距离和方向
        relative_vec = queries_exp - spheres_exp  # [B, M, N, 3]
        distances = tf.norm(relative_vec, axis=-1, keepdims=True)  # [B, M, N, 1]
        directions = relative_vec / (distances + 1e-8)  # 单位方向向量

        # 编码几何关系
        distance_encoding = self.distance_encoder(distances)  # [B, M, N, 16]
        direction_encoding = self.direction_encoder(directions)  # [B, M, N, 16]

        geometric_encoding = tf.concat([distance_encoding, direction_encoding], axis=-1)  # [B, M, N, 32]

        return geometric_encoding


class OcclusionAwareModule(layers.Layer):
    """显式建模遮挡关系"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.visibility_net = tf.keras.Sequential([
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid')  # 输出可见性概率 [0,1]
        ])

    def call(self, query_points, sphere_features):
        batch_size = tf.shape(query_points)[0]
        num_queries = tf.shape(query_points)[1]
        num_spheres = tf.shape(sphere_features)[1]

        # 向量化计算所有球体
        sphere_centers = sphere_features[:, :, 0:3]  # [B, N, 3]
        sphere_radii = sphere_features[:, :, 3:4]  # [B, N, 1]

        # 扩展维度用于广播计算
        queries_exp = tf.tile(query_points[:, :, tf.newaxis, :], [1, 1, num_spheres, 1])  # [B, M, N, 3]
        centers_exp = tf.tile(sphere_centers[:, tf.newaxis, :, :], [1, num_queries, 1, 1])  # [B, M, N, 3]
        radii_exp = tf.tile(sphere_radii[:, tf.newaxis, :, :], [1, num_queries, 1, 1])  # [B, M, N, 1]

        # 计算所有查询点到所有球体的关系
        query_to_target = centers_exp - queries_exp  # [B, M, N, 3]
        distance_to_target = tf.norm(query_to_target, axis=-1, keepdims=True)  # [B, M, N, 1]

        # 拼接输入特征
        visibility_input = tf.concat([
            distance_to_target,
            radii_exp,
            query_to_target / (distance_to_target + 1e-8)
        ], axis=-1)  # [B, M, N, 5]

        # 一次性计算所有可见性
        visibility_matrix = self.visibility_net(visibility_input)  # [B, M, N, 1]
        visibility_matrix = tf.squeeze(visibility_matrix, axis=-1)  # [B, M, N]

        return visibility_matrix


class PhysicsAwareAttention(layers.Layer):
    """融入物理先验的注意力机制"""

    def __init__(self, num_heads, key_dim, use_geometric_bias=True, use_visibility=True):
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.use_geometric_bias = use_geometric_bias

        self.query_dense = layers.Dense(num_heads * key_dim)
        self.key_dense = layers.Dense(num_heads * key_dim)
        self.value_dense = layers.Dense(num_heads * key_dim)

        # 物理先验偏置网络
        self.geometric_bias_net = tf.keras.Sequential([
            layers.Dense(16, activation='relu'),
            layers.Dense(1)  # 输出物理偏置标量
        ])

        self.use_visibility = use_visibility
        # 可以增加一个专门处理可见性矩阵的小网络（可选）
        if self.use_visibility:
            self.visibility_bias_net = tf.keras.Sequential([
                layers.Dense(8, activation='relu'),
                layers.Dense(1)  # 输出一个偏置调整量
            ])

    def call(self, query, key, value, geometric_encoding=None, visibility_matrix=None, sphere_mask=None):
        # 标准QKV计算
        Q = self.query_dense(query)
        K = self.key_dense(key)
        V = self.value_dense(value)

        # 计算基础注意力分数
        attention_scores = tf.matmul(Q, K, transpose_b=True)
        attention_scores = attention_scores / tf.math.sqrt(tf.cast(self.key_dim, tf.float32))

        # 1. 添加几何偏置（你已有的改进）
        if self.use_geometric_bias and geometric_encoding is not None:
            physics_bias = self.geometric_bias_net(geometric_encoding)
            physics_bias = tf.squeeze(physics_bias, axis=-1)
            attention_scores += physics_bias

        # 2. 新增：添加可见性偏置
        if self.use_visibility and visibility_matrix is not None:
            # 使用一个轻量网络调整可见性矩阵，使其更适合作为注意力偏置
            visibility_bias = self.visibility_bias_net(tf.expand_dims(visibility_matrix, -1)) # [B, M, N, 1]
            visibility_bias = tf.squeeze(visibility_bias, axis=-1) # [B, M, N]
            attention_scores += visibility_bias

        # 应用球体掩码（你已有的）
        if sphere_mask is not None:
            mask = tf.squeeze(sphere_mask, axis=[1])
            attention_scores += (1.0 - mask) * -1e9

        attention_weights = tf.nn.softmax(attention_scores, axis=-1)
        output = tf.matmul(attention_weights, V)

        return output
class PhysicsEnhancedRadiationModel(Model):
    def __init__(self, fourier_bands=FOURIER_BANDS, grid_size=GRID_SIZE, hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS):
        super(PhysicsEnhancedRadiationModel, self).__init__()
        self.fourier_bands = fourier_bands
        self.grid_size = grid_size
        self.scene_size = SCENE_SIZE
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # 1. 特征投影层（单一定义）
        self.sphere_proj = tf.keras.Sequential([
            layers.Dense(HIDDEN_DIM * 2, activation='gelu'),
            layers.Dense(HIDDEN_DIM),  # 输出层
            layers.LayerNormalization()
        ])
        self.sphere_layernorm = layers.LayerNormalization()
        self.geometric_encoder = GeometricRelationEncoder(hidden_dim)
        self.occlusion_module = OcclusionAwareModule(hidden_dim)

        # 2. 位置编码
        self.query_encoder = tf.keras.Sequential([
            FourierFeatureEncoding(L=self.fourier_bands, input_dim=3, scale=10.0),
            layers.LayerNormalization(),
            layers.Dense(HIDDEN_DIM * 4, activation='gelu'),
            layers.Dense(HIDDEN_DIM * 2, activation='gelu'),
            layers.Dense(HIDDEN_DIM),
            layers.LayerNormalization()
        ])
        # 1.1. 标准自注意力模块
        self.self_layernorm1 = layers.LayerNormalization()
        self.self_attn1 = layers.MultiHeadAttention(
            num_heads=NUM_HEADS,
            key_dim=HIDDEN_DIM // NUM_HEADS
        )
        self.self_ffn1 = tf.keras.Sequential([
            layers.Dense(HIDDEN_DIM * 2, activation='gelu'),
            layers.Dense(HIDDEN_DIM),
            layers.LayerNormalization()
        ])
        self.self_layernorm2 = layers.LayerNormalization()
        self.self_attn2 = layers.MultiHeadAttention(
            num_heads=NUM_HEADS,
            key_dim=HIDDEN_DIM // NUM_HEADS
        )
        self.self_ffn2 = tf.keras.Sequential([
            layers.Dense(HIDDEN_DIM * 2, activation='gelu'),
            layers.Dense(HIDDEN_DIM),
            layers.LayerNormalization()
        ])

        # 3. 物理增强的注意力层
        self.cross_layernorm1 = layers.LayerNormalization()
        self.physics_attention1 = PhysicsAwareAttention(
            num_heads=num_heads,
            key_dim=hidden_dim // num_heads,
            use_geometric_bias=True
        )
        self.cross_ffn1 = tf.keras.Sequential([
            layers.Dense(HIDDEN_DIM * 2, activation='gelu'),
            layers.Dense(HIDDEN_DIM),
            layers.LayerNormalization()
        ])
        self.cross_layernorm2 = layers.LayerNormalization()
        self.physics_attention2 = PhysicsAwareAttention(
            num_heads=num_heads,
            key_dim=hidden_dim // num_heads,
            use_geometric_bias=True
        )
        self.cross_ffn2 = tf.keras.Sequential([
            layers.Dense(HIDDEN_DIM * 2, activation='gelu'),
            layers.Dense(HIDDEN_DIM),
            layers.LayerNormalization()
        ])




        # 5. 安全输出激活
        self.output_head = tf.keras.Sequential([
            layers.Dense(HIDDEN_DIM, activation='swish'),  # 非线性变换
            layers.Dense(1, activation='softplus')  # 输出非负辐射值
        ])


    def call(self, inputs):
        sphere_feats, sphere_mask = inputs
        batch_size = tf.shape(sphere_feats)[0]
        query_points = self.generate_query_points(batch_size)
        query_points = tf.reshape(query_points, [-1, 32 * 32 * 32, 3])
        # 预计算掩码（4D attention mask）
        attn_mask = sphere_mask[:, tf.newaxis, tf.newaxis, :]  # 4D掩码计算一次
        # 1. 特征投影
        sphere_base = self.sphere_proj(sphere_feats)
        # 步骤2: 计算几何关系和遮挡
        geometric_context = self.geometric_encoder(query_points, sphere_feats)
        visibility_matrix = self.occlusion_module(query_points, sphere_feats)

        # 自注意力第一层
        ln_sphere1 = self.self_layernorm1(sphere_base)
        self_attn_output1 = self.self_attn1(
            query=ln_sphere1,
            value=sphere_base,
            attention_mask=attn_mask
        )
        self_attn_output1 = ln_sphere1 + self_attn_output1
        selfffn_output1 = self.self_ffn1(self_attn_output1)
        # 自注意力第二层
        ln_sphere2 = self.self_layernorm2(selfffn_output1)
        self_attn_output2 = self.self_attn2(
            query=ln_sphere2,
            value=sphere_base,
            attention_mask=attn_mask
        )
        self_attn_output2 = ln_sphere2 + self_attn_output2
        selfffn_output2 = self.self_ffn2(self_attn_output2)


        query_feats = self.query_encoder(query_points)
        # 步骤4: 物理增强的交叉注意力
        # 交叉注意力第一层
        ln_query1 = self.cross_layernorm1(query_feats)
        physics_attn_output1 = self.physics_attention1(
            query=ln_query1,
            key=selfffn_output2,
            value=selfffn_output2,
            geometric_encoding=geometric_context,  # 新增：几何信息
            visibility_matrix=visibility_matrix,  # 传递可见性矩阵
            sphere_mask=attn_mask
        )
        physics_attn_output1 = ln_query1 + physics_attn_output1

        crossffn_output1 = self.cross_ffn1(physics_attn_output1)
        # 交叉注意力第二层
        ln_query2 = self.cross_layernorm2(crossffn_output1)
        physics_attn_output2 = self.physics_attention2(
            query=ln_query2,
            key=selfffn_output2,
            value=selfffn_output2,
            geometric_encoding=geometric_context,
            visibility_matrix=visibility_matrix,  # 传递可见性矩阵
            sphere_mask=attn_mask
        )
        physics_attn_output2 = crossffn_output1 + physics_attn_output2

        crossffn_output2 = self.cross_ffn2(physics_attn_output2)



        # 步骤6: 物理约束输出
        output = self.output_head(crossffn_output2)

        return tf.reshape(output, (-1, GRID_SIZE, GRID_SIZE, GRID_SIZE))
    def generate_query_points(self, batch_size):
        """直接生成3D网格格式的查询点，避免不必要的展平操作"""
        # 生成基础3D网格 [grid_size, grid_size, grid_size, 3]
        grid = tf.linspace(0.0, self.scene_size, self.grid_size)
        xx, yy, zz = tf.meshgrid(grid, grid, grid, indexing='ij')
        query_grid = tf.stack([xx, yy, zz], axis=-1)  # 形状: [32, 32, 32, 3]

        # 直接扩展到当前批次大小 [batch_size, grid_size, grid_size, grid_size, 3]
        query_grid_batch = tf.tile(
            tf.expand_dims(query_grid, 0),  # 添加批次维度 -> [1, 32, 32, 32, 3]
            [batch_size, 1, 1, 1, 1]  # 扩展到批次大小 -> [batch_size, 32, 32, 32, 3]
        )
        return query_grid_batch
    def get_config(self):
        return {
            "fourier_bands": self.fourier_bands,
            "grid_size": self.grid_size,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads
        }
    @classmethod
    def from_config(cls, config):
        return cls(**config)  # 确保反序列化时能正确重建实例

class LogScaleMSELoss(tf.keras.losses.Loss):
    """在对数尺度上计算MSE，安全处理0值"""

    def __init__(self, epsilon=1e-10, name="log_scale_mse"):
        super().__init__(name=name)
        self.epsilon = epsilon

    def call(self, y_true, y_pred):
        """
        在对数尺度上计算MSE，安全处理0值

        Args:
            y_true: 真实值，可能包含0
            y_pred: 预测值，需要是非负的

        Returns:
            对数尺度上的MSE损失
        """

        # 处理真实值中的0：将0替换为epsilon
        y_true_safe = tf.where(
            y_true == 0,
            tf.ones_like(y_true) * self.epsilon,
            y_true
        )

        # 计算对数尺度上的差异
        log_true = tf.math.log(y_true_safe + self.epsilon)
        log_pred = tf.math.log(y_pred + self.epsilon)

        # 计算MAE
        squared_diff = tf.abs(log_true - log_pred)
        return tf.reduce_mean(squared_diff)

    def get_config(self):
        return {"epsilon": self.epsilon, "name": self.name}


class HybridLogLinearLoss(tf.keras.losses.Loss):
    """混合损失：结合对数尺度和线性尺度的MSE"""

    def __init__(self, log_weight=0.7, epsilon=1e-10, name="hybrid_log_linear"):
        super().__init__(name=name)
        self.log_weight = log_weight
        self.linear_weight = 1.0 - log_weight
        self.epsilon = epsilon

        # 初始化两个损失组件
        self.log_loss_fn = LogScaleMSELoss(epsilon=epsilon)
        self.linear_loss_fn = tf.keras.losses.MeanSquaredError()

    def call(self, y_true, y_pred):
        # 对数尺度损失（更好地捕捉相对误差）
        log_loss = self.log_loss_fn(y_true, y_pred)

        # 线性尺度损失（更好地捕捉绝对误差）
        linear_loss = self.linear_loss_fn(y_true, y_pred)

        # 加权组合
        hybrid_loss = (self.log_weight * log_loss +
                       self.linear_weight * linear_loss)

        return hybrid_loss

    def get_config(self):
        return {
            "log_weight": self.log_weight,
            "epsilon": self.epsilon,
            "name": self.name
        }


def tf_compute_gradient_3d_central(field, dx=1.0, dy=1.0, dz=1.0):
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

    epsilon = 1e-8
    grad_magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
    scaling_factor = 1.0 / (grad_magnitude + epsilon)
    grad_x_l2 = grad_x * scaling_factor
    grad_y_l2 = grad_y * scaling_factor
    grad_z_l2 = grad_z * scaling_factor

    gradient_matrix = tf.stack([grad_x_l2, grad_y_l2, grad_z_l2], axis=-1)  # 形状 [batch, nx, ny, nz, 3]

    return gradient_matrix
class ComprehensiveRadiationLoss(tf.keras.losses.Loss):
    """自适应损失：根据数值大小动态调整对数/线性权重"""

    def __init__(self, weights=None, epsilon=1e-10, name="Comprehensive_Radiation_Loss"):
        super().__init__(name=name)
        self.epsilon = epsilon
        self.weights = weights or {'relative': 0.4, 'absolute': 0.3,
                                   'gradient': 0.2, 'sparsity': 0.1}

    def call(self, y_true, y_pred):
        # 基础相对损失
        # 处理真实值中的0：将0替换为epsilon
        y_true_safe = tf.where(
            y_true == 0,
            tf.ones_like(y_true) * self.epsilon,
            y_true
        )

        # 计算对数尺度上的差异
        log_true = tf.math.log(y_true_safe + self.epsilon)
        log_pred = tf.math.log(y_pred + self.epsilon)

        # 计算MAE
        squared_error = tf.square(log_true - log_pred)
        MSE_log = tf.reduce_mean(squared_error)
        relative_loss = tf.abs(y_true - y_pred) / (y_true + self.epsilon)
        MAE_rel = tf.reduce_mean(relative_loss)
        total_loss = 0.6*MSE_log + 0.4*MAE_rel

        # # 基础绝对损失
        # absolute_loss = tf.abs(y_true - y_pred)
        # # 梯度一致性损失（提高边缘保持能力）
        # grad_true = tf_compute_gradient_3d_central(y_true)  # 形状 [batch, nx, ny, nz, 3]
        # grad_pred = tf_compute_gradient_3d_central(y_pred)  # 形状 [batch, nx, ny, nz, 3]
        # gradient_diff = tf.abs(grad_true - grad_pred)  # 形状 [batch, nx, ny, nz, 3]
        # gradient_loss = tf.reduce_mean(gradient_diff, axis=-1)  # 形状 [batch, nx, ny, nz]

        # # 稀疏性约束（鼓励简洁表示）
        # sparsity_loss = tf.abs(y_pred)  # L1正则化项
        #
        # # 加权组合
        # total_loss = (self.weights['relative'] * tf.reduce_mean(relative_loss) +
        #               self.weights['absolute'] * tf.reduce_mean(absolute_loss) +
        #               self.weights['gradient'] * tf.reduce_mean(gradient_loss) +
        #               self.weights['sparsity'] * tf.reduce_mean(sparsity_loss))
        return total_loss

    def get_config(self):
        return {
            "threshold": self.threshold,
            "epsilon": self.epsilon,
            "name": self.name
        }
# 改进后的训练流程
# ------------------------------
def train(DataSetName,SaveWeightName):
    # 加载并分割数据集
    X, Y = load_training_data(DataSetName)
    sphere_feats, sphere_mask= preprocess(X)
    max_rf=np.max(Y)
    print(f"辐射场单元最大值{max_rf}")
    # 转换为NumPy数组并分割
    X = (np.array(sphere_feats), np.array(sphere_mask))
    Y = np.array(Y).astype(np.float32)/max_rf

    # 使用索引进行数据集分割
    indices = np.arange(Y.shape[0])
    train_idx, test_idx = train_test_split(indices, test_size=TRAIN_TEST_SPLIT, random_state=42)

    # 构建TensorFlow数据集（显式处理批次）
    def create_dataset(indices):
        return tf.data.Dataset.from_tensor_slices((
            (sphere_feats[indices], sphere_mask[indices]),
            Y[indices]
        )).shuffle(1024).batch(BATCH_SIZE, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


    train_dataset = create_dataset(train_idx)
    test_dataset = create_dataset(test_idx)

    # 模型和训练配置
    # model = SimpleRadiationModel()
    model = PhysicsEnhancedRadiationModel()
    # 余弦退火调度器
    lr_schedule = CosineDecayRestarts(
        initial_learning_rate=1e-4,
        first_decay_steps=10000,
        t_mul=2,
        m_mul=0.3,
        alpha=0.1
    )

    optimizer = tfa.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-6,  # 减小权重衰减
        clipnorm = 1.0
    )
    # optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

    # loss_fn = tf.keras.losses.MeanSquaredError()
    loss_fn = LogScaleMSELoss()
    # loss_fn = ComprehensiveRadiationLoss()



    # TensorBoard配置
    log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    print("\n" + "=" * 60)
    print(f"🔮 TensorBoard 监控启动")
    print(f"📂 日志目录: {os.path.abspath(log_dir)}")
    print(f"👉 访问方式: 在终端运行以下命令后，浏览器打开 http://localhost:6006/")
    print(f"    tensorboard --logdir {os.path.abspath('logs/fit')}")
    print("=" * 60 + "\n")
    train_writer = tf.summary.create_file_writer(log_dir + "/train")
    test_writer = tf.summary.create_file_writer(log_dir + "/test")

    # 🆕 早停配置
    patience = 20         # 容忍不改进的epoch数
    wait = 0              # 当前等待计数器
    best_val_loss = np.Inf  # 最佳验证损失初始值
    best_weights = None   # 保存最佳模型权重

    # dummy_inputs = (
    #     tf.random.normal((BATCH_SIZE, MAX_SPHERES, SPHERE_FEAT_DIM)),  # 球体特征
    #     tf.ones((BATCH_SIZE, MAX_SPHERES)),  # 球体掩码
    #     tf.random.normal((BATCH_SIZE, GRID_SIZE ** 2, 3))  # 查询点
    # )
    # _ = model(dummy_inputs)  # 触发变量创建
    # model.load_weights('radiation_weights_MAYBE_YES.h5')  # 加载权重但不包括优化器状态

    # 训练循环（支持不完整批次）
    for epoch in range(epoch_num):
        print(f"\nEpoch {epoch+1}/{epoch_num}")
        # 初始化分量收集器
        # epoch_pyramid_loss = []
        # epoch_edge_loss = []
        # epoch_energy_loss = []
        # epoch_msssim_loss = []
        # 训练阶段
        epoch_train_loss = []
        for step, (inputs, targets) in enumerate(train_dataset):
            current_lr = optimizer._decayed_lr('float32').numpy()
            s_feats, s_mask = inputs
            with tf.GradientTape() as tape:
                preds = model((s_feats, s_mask), training=True)
                # preds = model((s_feats, q_points), training=True)
                loss = loss_fn(targets, preds)
                # 单独计算各个分量（用于记录）
                # pyramid_loss = loss_fn.pyramid_loss(targets, preds)
                # edge_loss = loss_fn._edge_loss(targets, preds)
                # energy_loss = loss_fn._energy_conservation_loss(targets, preds)
                # msssim_loss = loss_fn._ms_ssim_loss(targets, preds)

            # +++ 新增梯度监控代码 +++
            grads = tape.gradient(loss, model.trainable_variables)

            # 1. 计算全局梯度范数（关键指标）
            global_grad_norm = tf.linalg.global_norm(grads)
            with train_writer.as_default():
                tf.summary.scalar('learning_rate', current_lr, step=epoch * len(train_dataset) + step)
            # 2. 记录标量指标
            with train_writer.as_default():
                tf.summary.scalar('grad/global_norm', global_grad_norm, step=epoch * len(train_dataset) + step)


            # 原有优化步骤保持不变
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            # 记录批次损失
            epoch_train_loss.append(loss.numpy())
            # epoch_pyramid_loss.append(pyramid_loss.numpy())
            # epoch_edge_loss.append(edge_loss.numpy())
            # epoch_energy_loss.append(energy_loss.numpy())
            # epoch_msssim_loss.append(msssim_loss.numpy())
            with train_writer.as_default():
                # tf.summary.scalar('batch_pyramid_loss', pyramid_loss, step=epoch * len(train_dataset) + step)
                # tf.summary.scalar('batch_edge_loss', edge_loss, step=epoch * len(train_dataset) + step)
                # tf.summary.scalar('batch_energy_loss', energy_loss, step=epoch * len(train_dataset) + step)
                # tf.summary.scalar('batch_msssim_loss', msssim_loss, step=epoch * len(train_dataset) + step)
                tf.summary.scalar('batch_loss', loss, step=epoch * len(train_dataset) + step)

        # 验证阶段
        epoch_val_loss = []
        # val_pyramid_loss = []
        # val_edge_loss = []
        # val_energy_loss = []
        # val_msssim_loss = []
        for inputs, targets in test_dataset:
            s_feats, s_mask = inputs
            preds = model((s_feats, s_mask), training=False)
            # 重新计算验证集上的各个损失分量
            # pyramid_loss_val = loss_fn.pyramid_loss(targets, preds)
            # edge_loss_val = loss_fn._edge_loss(targets, preds)
            # energy_loss_val = loss_fn._energy_conservation_loss(targets, preds)
            # msssim_loss_val = loss_fn._ms_ssim_loss(targets, preds)
            # 计算复合损失
            comp_loss_val = loss_fn(targets, preds)
            # 收集损失值
            epoch_val_loss.append(comp_loss_val.numpy())
            # val_pyramid_loss.append(pyramid_loss_val.numpy())
            # val_edge_loss.append(edge_loss_val.numpy())
            # val_energy_loss.append(energy_loss_val.numpy())
            # val_msssim_loss.append(msssim_loss_val.numpy())

        # 记录epoch指标
        # avg_pyramid_loss = np.mean(epoch_pyramid_loss)
        # avg_edge_loss = np.mean(epoch_edge_loss)
        # avg_energy_loss = np.mean(epoch_energy_loss)
        # avg_msssim_loss = np.mean(epoch_msssim_loss)
        avg_train_loss = np.mean(epoch_train_loss)

        # avg_val_pyramid_loss = np.mean(val_pyramid_loss)
        # avg_val_edge_loss = np.mean(val_edge_loss)
        # avg_val_energy_loss = np.mean(val_energy_loss)
        # avg_val_msssim_loss = np.mean(val_msssim_loss)
        avg_val_loss = np.mean(epoch_val_loss)


        # 🆕 早停逻辑
        if avg_val_loss < best_val_loss:
            if abs(best_val_loss-avg_val_loss) <0.001*best_val_loss:
                wait += 1
                print(f"⏳ 验证损失改进过小 ({wait}/{patience})")
                if wait >= patience:
                    print(f"⏹️ 早停触发，恢复第 {epoch + 1 - patience} 轮的最佳权重")
                    model.set_weights(best_weights)
                    break
            else:
                best_val_loss = avg_val_loss
                best_weights = model.get_weights()  # 保存最佳权重
                wait = 0
                print(f"🌟 发现新的最佳验证损失: {best_val_loss:.12f}")
        else:
            wait += 1
            print(f"⏳ 验证损失未改进 ({wait}/{patience})")
            if wait >= patience:
                print(f"⏹️ 早停触发，恢复第 {epoch + 1 - patience} 轮的最佳权重")
                model.set_weights(best_weights)
                break

        with train_writer.as_default():
            # tf.summary.scalar('epoch_pyramid_loss', avg_pyramid_loss, step=epoch)
            # tf.summary.scalar('epoch_edge_loss', avg_edge_loss, step=epoch)
            # tf.summary.scalar('epoch_energy_loss', avg_energy_loss, step=epoch)
            # tf.summary.scalar('epoch_msssim_loss', avg_msssim_loss, step=epoch)
            tf.summary.scalar('epoch_loss', avg_train_loss, step=epoch)
        with test_writer.as_default():
            # tf.summary.scalar('epoch_pyramid_loss', avg_val_pyramid_loss, step=epoch)
            # tf.summary.scalar('epoch_edge_loss', avg_val_edge_loss, step=epoch)
            # tf.summary.scalar('epoch_energy_loss', avg_val_energy_loss, step=epoch)
            # tf.summary.scalar('epoch_msssim_loss', avg_val_msssim_loss, step=epoch)
            tf.summary.scalar('epoch_loss', avg_val_loss, step=epoch)

        print(f"[训练] 平均损失: {avg_train_loss:.12f} | [验证] 平均损失: {avg_val_loss:.12f}")

    # 训练结束后强制使用最佳权重
    model.set_weights(best_weights)
    model.save_weights(SaveWeightName)  # 保存权重文件
    print("\n训练完成，模型已保存")

# ------------------------------
# 主程序入口
# ------------------------------
if __name__ == "__main__":
    # 验证动态批次支持
    test_model = PhysicsEnhancedRadiationModel()

    # 测试不同批次大小（包括不足BATCH_SIZE的情况）
    for bs in [1]:
        test_input = (
            tf.random.uniform((bs, MAX_SPHERES, SPHERE_FEAT_DIM)),
            tf.random.uniform((bs, MAX_SPHERES)),
        )
        try:
            output = test_model(test_input)
            print(f"✅ 成功处理批次大小 {bs} → 输出形状: {output.shape}")
        except Exception as e:
            print(f"❌ 批次大小 {bs} 失败: {str(e)}")

    # 启动训练
    print("\n启动训练...")
    # 在训练开始时添加
    print("\n===== 可用设备列表 =====")
    print(tf.config.list_physical_devices())
    print("=======================\n")
    train(DataSetName="training_data_GPU_1000_3D_grid32.h5", SaveWeightName="radiation_weights_1000_3D_grid32_NewModule.h5")
