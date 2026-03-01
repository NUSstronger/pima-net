"""
简化版PIMA-Net模型
整合函数，减少代码量
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import math


class SimpleConv2d(nn.Module):
    """简化卷积层"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class SimpleAttention(nn.Module):
    """简化注意力机制"""
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class ImageEncoder(nn.Module):
    """图像编码器"""
    def __init__(self, in_channels: int = 1, hidden_dim: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(
            SimpleConv2d(in_channels, 64),
            nn.MaxPool2d(2),
            SimpleConv2d(64, 128),
            nn.MaxPool2d(2),
            SimpleConv2d(128, 256),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, hidden_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class GraphEncoder(nn.Module):
    """图编码器"""
    def __init__(self, node_dim: int=92, hidden_dim: int = 512):
        super().__init__()
        self.node_embedding = nn.Linear(node_dim, hidden_dim)
        self.pooling = nn.AdaptiveAvgPool1d(1)

    def _atomic_number_to_one_hot(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """将原子序数转换为92维one-hot编码"""
        batch_size, _ = atomic_numbers.shape
        one_hot = torch.zeros(batch_size, 92, device=atomic_numbers.device)

        # 原子序数应该是整数，但可能是浮点数
        atomic_numbers_int = atomic_numbers.long().squeeze()

        # 确保原子序数在有效范围内
        atomic_numbers_int = torch.clamp(atomic_numbers_int, 1, 92)

        # 创建one-hot编码
        for i in range(batch_size):
            if 1 <= atomic_numbers_int[i] <= 92:
                one_hot[i, atomic_numbers_int[i] - 1] = 1.0

        return one_hot

    def _one_hot_to_atomic_number(self, one_hot: torch.Tensor) -> torch.Tensor:
        """将92维one-hot编码转换为原子序数"""
        # 找到最大值的位置
        atomic_numbers = torch.argmax(one_hot, dim=1).float().unsqueeze(1) + 1
        return atomic_numbers

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor, batch: torch.Tensor = None) -> torch.Tensor:
        # 简化：只使用节点特征

        # 检查维度匹配
        input_dim = node_features.shape[1]
        expected_dim = self.node_embedding.in_features

        if input_dim != expected_dim:
            # 维度不匹配，尝试修复
            print(f"[WARN] 图编码器维度不匹配: 输入={input_dim}维, 期望={expected_dim}维")

            if input_dim == 1 and expected_dim == 92:
                # 常见错误：输入1维原子序数，期望92维one-hot
                print(f"[INFO] 将1维原子序数转换为92维one-hot编码")
                # 假设输入是原子序数（1-92）
                node_features = self._atomic_number_to_one_hot(node_features)
            elif input_dim == 92 and expected_dim == 1:
                # 反向情况：输入92维one-hot，期望1维
                print(f"[INFO] 将92维one-hot编码转换为1维原子序数")
                node_features = self._one_hot_to_atomic_number(node_features)
            else:
                # 其他维度不匹配，使用线性投影
                print(f"[INFO] 使用线性投影从{input_dim}维到{expected_dim}维")
                # 创建临时投影层
                import torch.nn as nn
                projection = nn.Linear(input_dim, expected_dim).to(node_features.device)
                # 初始化权重
                nn.init.xavier_uniform_(projection.weight)
                node_features = projection(node_features)

        x = self.node_embedding(node_features)

        # 处理批次：如果有batch参数，按图进行池化
        if batch is not None and batch.numel() > 0:
            try:
                # 使用scatter_mean按批次池化
                from torch_scatter import scatter_mean
                x = scatter_mean(x, batch, dim=0)
            except ImportError:
                # 回退方案：手动实现批次池化
                print('[WARN] torch_scatter not available, using manual batching')
                unique_batches = torch.unique(batch)
                batch_outputs = []
                for batch_idx in unique_batches:
                    mask = (batch == batch_idx)
                    batch_mean = x[mask].mean(dim=0, keepdim=True)
                    batch_outputs.append(batch_mean)
                x = torch.cat(batch_outputs, dim=0)
        else:
            # 如果没有批次信息，假设所有节点属于同一个图
            x = x.mean(dim=0, keepdim=True)

        return x  # 返回 [batch_size, hidden_dim]


class MultiModalEncoder(nn.Module):
    """多模态编码器"""
    def __init__(self, modal_dims: Dict[str, int], hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.encoders = nn.ModuleDict()
        self.hidden_dim = hidden_dim
        self.device = torch.device('cpu')  # 默认设备，会在forward中更新

        # 图像编码器
        if 'hrtem' in modal_dims:
            self.encoders['hrtem'] = ImageEncoder(modal_dims['hrtem'], hidden_dim)
        if 'saed' in modal_dims:
            self.encoders['saed'] = ImageEncoder(modal_dims['saed'], hidden_dim)

        # 图编码器
        if 'crystal_graph' in modal_dims:
            self.encoders['crystal_graph'] = GraphEncoder(modal_dims['crystal_graph'], hidden_dim)

        # 跨模态注意力
        self.attention = SimpleAttention(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: Dict[str, Any]) -> torch.Tensor:
        encoded = []

        # 编码每个模态
        for modal_name, encoder in self.encoders.items():
            if modal_name in inputs:
                if modal_name == 'crystal_graph':
                    # 图数据 - 处理批次
                    graph_data = inputs[modal_name]
                    if isinstance(graph_data, list):
                        # 批次数据：处理所有图
                        if len(graph_data) > 0:
                            # 合并所有图的节点
                            all_node_features = []
                            all_edge_indices = []
                            all_edge_attrs = []
                            batch_indices = []

                            current_node_count = 0
                            for i, (node_features, edge_index, edge_attr) in enumerate(graph_data):
                                num_nodes = node_features.shape[0]
                                all_node_features.append(node_features)

                                # 调整边索引
                                if edge_index.shape[1] > 0:
                                    adjusted_edge_index = edge_index + current_node_count
                                    all_edge_indices.append(adjusted_edge_index)
                                    all_edge_attrs.append(edge_attr)

                                # 创建批次索引
                                batch_indices.extend([i] * num_nodes)
                                current_node_count += num_nodes

                            # 合并所有数据
                            if all_node_features:
                                node_features_batch = torch.cat(all_node_features, dim=0)
                                batch_tensor = torch.tensor(batch_indices, dtype=torch.long, device=node_features_batch.device)

                                if all_edge_indices:
                                    edge_index_batch = torch.cat(all_edge_indices, dim=1)
                                    edge_attr_batch = torch.cat(all_edge_attrs, dim=0)
                                else:
                                    edge_index_batch = torch.zeros((2, 0), dtype=torch.long, device=node_features_batch.device)
                                    edge_attr_batch = torch.zeros((0, 1), dtype=torch.float32, device=node_features_batch.device)

                                encoded.append(encoder(node_features_batch, edge_index_batch, edge_attr_batch, batch_tensor))
                            else:
                                encoded.append(torch.zeros(1, self.hidden_dim, device=self.device))
                        else:
                            # 如果没有图数据，添加零张量
                            encoded.append(torch.zeros(1, self.hidden_dim, device=self.device))
                    else:
                        # 单个图数据
                        node_features, edge_index, edge_attr = graph_data
                        # 创建批次索引（所有节点属于同一个图）
                        batch_tensor = torch.zeros(node_features.shape[0], dtype=torch.long, device=node_features.device)
                        encoded.append(encoder(node_features, edge_index, edge_attr, batch_tensor))
                else:
                    # 图像数据
                    encoded.append(encoder(inputs[modal_name]))

        if not encoded:
            return self.dropout(torch.zeros(1, self.hidden_dim))

        # 统一所有编码输出的批次大小
        batch_size = None
        for e in encoded:
            if e is not None and len(e.shape) >= 2:
                if batch_size is None:
                    batch_size = e.shape[0]
                elif e.shape[0] != batch_size:
                    # 调整批次大小
                    if e.shape[0] == 1:
                        e = e.expand(batch_size, -1)
                    elif batch_size == 1:
                        # 调整其他编码器输出
                        for i in range(len(encoded)):
                            if encoded[i] is not None and encoded[i].shape[0] == 1:
                                encoded[i] = encoded[i].expand(e.shape[0], -1)
                        batch_size = e.shape[0]

        # 过滤掉None值
        encoded = [e for e in encoded if e is not None]

        if len(encoded) > 1:
            # 多模态融合
            try:
                # 确保所有编码特征有相同的批次大小
                batch_sizes = [t.shape[0] for t in encoded]
                if len(set(batch_sizes)) > 1:
                    # 批次大小不一致，调整到最小批次大小
                    min_batch = min(batch_sizes)
                    encoded = [t[:min_batch] if t.shape[0] > min_batch else t for t in encoded]

                # 堆叠编码特征: [batch_size, num_modalities, hidden_dim]
                stacked = torch.stack(encoded, dim=1)  # [B, M, D]

                # 注意力机制需要3维输入
                attended = self.attention(stacked)

                # 在模态维度上取平均
                fused = attended.mean(dim=1)
            except Exception as e:
                # 如果形状不匹配，使用简单平均
                print(f"[WARN] 多模态融合失败: {e}, 使用简单平均")
                fused = torch.mean(torch.stack(encoded), dim=0)
        else:
            # 单模态
            fused = encoded[0]

        return self.dropout(fused)


class PropertyPredictor(nn.Module):
    """属性预测器"""
    def __init__(self, input_dim: int, num_properties: int = 2, uncertainty: bool = True):
        super().__init__()
        self.uncertainty = uncertainty
        self.num_properties = num_properties

        # 共享特征提取
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # 预测头
        if uncertainty:
            self.mean_layers = nn.ModuleList([
                nn.Linear(128, 1) for _ in range(num_properties)
            ])
            self.var_layers = nn.ModuleList([
                nn.Linear(128, 1) for _ in range(num_properties)
            ])
        else:
            self.pred_layers = nn.ModuleList([
                nn.Linear(128, 1) for _ in range(num_properties)
            ])

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.shared(x)
        predictions = {}

        if self.uncertainty:
            for i in range(self.num_properties):
                predictions[f'property_{i}_mean'] = self.mean_layers[i](features)
                predictions[f'property_{i}_variance'] = F.softplus(self.var_layers[i](features))
        else:
            for i in range(self.num_properties):
                predictions[f'property_{i}'] = self.pred_layers[i](features)

        return predictions


class PIMANet(nn.Module):
    """简化版PIMA-Net主模型"""
    def __init__(self, modal_dims: Dict[str, int], num_properties: int = 2,
                 hidden_dim: int = 512, dropout: float = 0.1,
                 uncertainty: bool = True, physics_constraints: bool = True):
        super().__init__()

        self.uncertainty = uncertainty
        self.physics_constraints = physics_constraints

        # 多模态编码器
        self.encoder = MultiModalEncoder(modal_dims, hidden_dim, dropout)

        # 属性预测器
        self.predictor = PropertyPredictor(hidden_dim, num_properties, uncertainty)

        # 物理约束模块
        if physics_constraints:
            self.physics_module = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1)
            )

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # 编码多模态特征
        features = self.encoder(inputs)

        # 属性预测
        predictions = self.predictor(features)

        # 物理约束
        if self.physics_constraints:
            predictions['conservation_output'] = self.physics_module(features)

        return predictions


def heteroscedastic_loss(mean: torch.Tensor, variance: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """异方差损失函数"""
    return 0.5 * torch.mean(torch.log(variance) + (mean - target)**2 / variance)


def conservation_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """守恒定律损失"""
    return F.mse_loss(prediction, target)