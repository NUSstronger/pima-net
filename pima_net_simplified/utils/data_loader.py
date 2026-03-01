#!/usr/bin/env python3
"""
统一版数据加载器
整合所有数据加载功能
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Dict, List, Tuple, Any
from pathlib import Path
import logging

try:
    from mp_api.client import MPRester
    from pymatgen.core import Structure
    from pymatgen.analysis.local_env import CrystalNN

    MP_API_AVAILABLE = True
except ImportError:
    MP_API_AVAILABLE = False
    # 不立即抛出异常，只在尝试使用时才报错

# MP API配置
MP_API_KEY = "qXSxfq3sk1cd0SyqFHQDFeVwwX5SYODz"

logger = logging.getLogger(__name__)


class MPMaterialDataset(Dataset):
    """Materials Project材料数据集"""

    def __init__(self, mp_ids: List[str], modalities: Dict[str, Any] = None,
                 preprocessing: Dict[str, Any] = None, api_key: str = MP_API_KEY):
        if not MP_API_AVAILABLE:
            raise ImportError("mp-api package is not available")

        self.mp_ids = mp_ids
        self.modalities = modalities or {}
        self.preprocessing = preprocessing or {}
        self.api_key = api_key
        self.mpr = MPRester(api_key=self.api_key)
        self.data = self._load_data()

        logger.info(f"Loaded {len(self.data)} materials from MP API")

    def _load_data(self) -> List[Dict]:
        """从MP API加载数据"""
        data = []
        try:
            docs = self.mpr.materials.summary.search(
                material_ids=self.mp_ids,
                fields=[
                    "material_id", "formula_pretty", "formation_energy_per_atom",
                    "band_gap", "volume", "density", "nsites", "elements",
                    "nelements", "symmetry", "structure"
                ]
            )

            for doc in docs:
                material_data = {
                    "material_id": doc.material_id,
                    "formula": doc.formula_pretty,
                    "formation_energy": doc.formation_energy_per_atom if hasattr(doc,
                                                                                 'formation_energy_per_atom') else 0.0,
                    "band_gap": doc.band_gap if hasattr(doc, 'band_gap') else 0.0,
                    "volume": doc.volume if hasattr(doc, 'volume') else 0.0,
                    "density": doc.density if hasattr(doc, 'density') else 0.0,
                    "nsites": doc.nsites if hasattr(doc, 'nsites') else 0,
                    "elements": list(doc.elements) if hasattr(doc, 'elements') else [],
                    "nelements": doc.nelements if hasattr(doc, 'nelements') else 0,
                    "space_group": doc.symmetry.symbol if hasattr(doc, 'symmetry') and doc.symmetry else "Unknown",
                    "structure": doc.structure
                }
                data.append(material_data)

        except Exception as e:
            logger.error(f"Failed to load data from MP API: {e}")
            raise

        if not data:
            raise ValueError("No data loaded from MP API")

        return data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """获取单个样本"""
        item = self.data[idx]
        inputs = {}
        targets = {}

        # 晶体图
        if self.modalities.get('crystal_graph', {}).get('enabled', False):
            inputs['crystal_graph'] = self._create_crystal_graph(item['structure'])

        # 图像模态
        if self.modalities.get('hrtem', {}).get('enabled', False):
            inputs['hrtem'] = self._generate_image(item['structure'], 'hrtem')

        if self.modalities.get('saed', {}).get('enabled', False):
            inputs['saed'] = self._generate_image(item['structure'], 'saed')

        # 目标属性
        targets['formation_energy'] = torch.tensor(item['formation_energy'], dtype=torch.float32)
        targets['band_gap'] = torch.tensor(item['band_gap'], dtype=torch.float32)

        # 物理约束
        physics_constraints = self._get_physics_constraints(item)

        return {
            'inputs': inputs,
            'targets': targets,
            'physics_constraints': physics_constraints,
            'material_id': item['material_id'],
            'formula': item['formula']
        }

    def _create_crystal_graph(self, structure: Structure) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """创建晶体图表示"""
        try:
            cnn = CrystalNN()
            graph_data = cnn.get_bonded_structure(structure)

            # 节点特征：原子类型（使用one-hot编码，92维）
            node_features = []
            for site in structure:
                # 原子序数作为特征（1-92）
                atomic_number = site.specie.number
                # 创建92维的one-hot向量
                one_hot = [0.0] * 92
                if 1 <= atomic_number <= 92:
                    one_hot[atomic_number - 1] = 1.0
                node_features.append(one_hot)

            # 边特征：键长和键类型
            edge_indices = []
            edge_features = []
            for bond in graph_data.graph.edges(data=True):
                i, j = bond[0], bond[1]
                edge_indices.append([i, j])
                edge_indices.append([j, i])  # 无向图

                # 计算键长
                pos_i = structure[i].coords
                pos_j = structure[j].coords
                bond_length = np.linalg.norm(np.array(pos_i) - np.array(pos_j))
                edge_features.append([bond_length])
                edge_features.append([bond_length])

            node_tensor = torch.tensor(node_features, dtype=torch.float32)
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_features, dtype=torch.float32)

            return node_tensor, edge_index, edge_attr

        except Exception as e:
            logger.warning(f"Failed to create crystal graph: {e}")
            # 返回空图，保持与正常情况一致的维度
            # 正常情况返回 [num_atoms, 92]，这里返回 [1, 92] 表示单个虚拟原子
            return torch.zeros((1, 92), dtype=torch.float32), torch.zeros((2, 0), dtype=torch.long), torch.zeros(
                (0, 1), dtype=torch.float32)

    def _generate_image(self, structure: Structure, modality: str) -> torch.Tensor:
        """生成图像表示"""
        try:
            # 简化版图像生成
            if modality == 'hrtem':
                # HRTEM: 原子位置的高斯模糊
                image = self._generate_hrtem_image(structure)
            elif modality == 'saed':
                # SAED: 倒易空间点阵
                image = self._generate_saed_image(structure)
            else:
                image = torch.zeros((1, 128, 128), dtype=torch.float32)

            # 标准化
            if image.max() > 0:
                image = (image - image.min()) / (image.max() - image.min())

            return image

        except Exception as e:
            logger.warning(f"Failed to generate {modality} image: {e}")
            return torch.zeros((1, 128, 128), dtype=torch.float32)

    def _generate_hrtem_image(self, structure: Structure) -> torch.Tensor:
        """生成HRTEM图像"""
        image_size = self.preprocessing.get('image_size', 128)
        image = torch.zeros((1, image_size, image_size))

        # 将原子位置投影到图像平面
        for site in structure:
            # 简化：将原子位置映射到像素
            x, y, z = site.coords
            # 归一化到图像范围
            x_norm = int((x % 1.0) * image_size)
            y_norm = int((y % 1.0) * image_size)

            if 0 <= x_norm < image_size and 0 <= y_norm < image_size:
                # 添加高斯点
                sigma = self.modalities.get('hrtem', {}).get('gaussian_sigma', 0.5)
                self._add_gaussian_spot(image[0], x_norm, y_norm, sigma)

        return image

    def _generate_saed_image(self, structure: Structure) -> torch.Tensor:
        """生成SAED图像"""
        image_size = self.preprocessing.get('image_size', 128)
        image = torch.zeros((1, image_size, image_size))

        # 简化：生成倒易空间点阵
        try:
            # 获取晶格参数
            lattice = structure.lattice
            # 生成倒易点
            for h in range(-2, 3):
                for k in range(-2, 3):
                    for l in range(-2, 3):
                        if h == 0 and k == 0 and l == 0:
                            continue

                        # 计算倒易矢量
                        g = lattice.reciprocal_lattice_crystallographic.matrix
                        vec = h * g[0] + k * g[1] + l * g[2]
                        length = np.linalg.norm(vec)

                        # 映射到图像
                        x = int((vec[0] / (2 * length) + 0.5) * image_size)
                        y = int((vec[1] / (2 * length) + 0.5) * image_size)

                        if 0 <= x < image_size and 0 <= y < image_size:
                            image[0, y, x] = 1.0

        except Exception:
            # 如果失败，生成随机点
            pass

        return image

    def _add_gaussian_spot(self, image: torch.Tensor, x: int, y: int, sigma: float):
        """添加高斯点"""
        size = int(3 * sigma)
        for dx in range(-size, size + 1):
            for dy in range(-size, size + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < image.shape[1] and 0 <= ny < image.shape[0]:
                    dist2 = dx * dx + dy * dy
                    value = np.exp(-dist2 / (2 * sigma * sigma))
                    image[ny, nx] += value

    def _get_physics_constraints(self, item: Dict) -> Dict:
        """获取物理约束"""
        constraints = {}

        # 对称性约束
        if self.modalities.get('physics', {}).get('symmetry_constraints', {}).get('enabled', False):
            constraints['symmetry'] = {
                'space_group': item['space_group'],
                'nelements': item['nelements']
            }

        # 热力学约束
        if self.modalities.get('physics', {}).get('thermodynamic_constraints', {}).get('enabled', False):
            constraints['thermodynamic'] = {
                'formation_energy': item['formation_energy'],
                'volume': item['volume'],
                'density': item['density']
            }

        return constraints


def create_mp_dataset(split: str, modalities: Dict[str, Any], preprocessing: Dict[str, Any]) -> MPMaterialDataset:
    """创建MP数据集"""
    # 简化：使用固定的材料ID列表
    if split == 'train':
        mp_ids = ['mp-149', 'mp-30', 'mp-32', 'mp-66', 'mp-1003']
    elif split == 'val':
        mp_ids = ['mp-2534', 'mp-1070']
    elif split == 'test':
        mp_ids = ['mp-20467', 'mp-505612']
    else:
        raise ValueError(f"Unknown split: {split}")

    return MPMaterialDataset(mp_ids, modalities, preprocessing)


def collate_multi_modal_batch(batch: List[Dict]) -> Dict:
    """多模态批次整理函数"""
    collated = {
        'inputs': {},
        'targets': {},
        'physics_constraints': {},
        'material_ids': [],
        'formulas': []
    }

    # 收集所有模态
    all_modalities = set()
    for item in batch:
        all_modalities.update(item['inputs'].keys())

    # 为每个模态整理数据
    for modality in all_modalities:
        modality_data = []
        for item in batch:
            if modality in item['inputs']:
                modality_data.append(item['inputs'][modality])
            else:
                # 如果某个样本缺少该模态，添加零张量
                if modality == 'crystal_graph':
                    # 对于图数据，返回空图
                    node_dim = 92  # 根据配置的节点特征维度
                    modality_data.append((torch.zeros((1, node_dim)), torch.zeros((2, 0)), torch.zeros((0, 1))))
                else:
                    # 对于图像数据，返回零图像
                    modality_data.append(torch.zeros((1, 128, 128)))

        # 特殊处理图数据
        if modality == 'crystal_graph':
            # 图数据需要特殊处理
            collated['inputs'][modality] = modality_data  # 保持为列表
        else:
            # 图像数据可以堆叠
            try:
                collated['inputs'][modality] = torch.stack(modality_data)
            except:
                # 如果形状不一致，保持为列表
                collated['inputs'][modality] = modality_data

    # 整理目标
    target_keys = set()
    for item in batch:
        target_keys.update(item['targets'].keys())

    for key in target_keys:
        values = [item['targets'].get(key, torch.tensor(0.0)) for item in batch]
        try:
            collated['targets'][key] = torch.stack(values)
        except:
            # 如果形状不一致，保持为列表
            collated['targets'][key] = values

    # 整理其他信息
    collated['material_ids'] = [item['material_id'] for item in batch]
    collated['formulas'] = [item['formula'] for item in batch]

    # 物理约束
    if 'physics_constraints' in batch[0]:
        constraint_keys = set()
        for item in batch:
            if 'physics_constraints' in item:
                constraint_keys.update(item['physics_constraints'].keys())

        for key in constraint_keys:
            values = [item.get('physics_constraints', {}).get(key, {}) for item in batch]
            collated['physics_constraints'][key] = values

    return collated
