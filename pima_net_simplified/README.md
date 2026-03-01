# PIMA-Net 简化版

基于物理信息的多模态注意力网络，用于先进材料性质预测。

## 项目结构

```
pima_net_simplified/
├── run.py                    # 统一启动脚本
├── train_unified.py          # 统一训练脚本
├── test_all.py              # 统一测试脚本
├── cleanup.py               # 清理脚本
├── configs/
│   └── simple.yaml          # 简化配置文件
├── models/
│   ├── pima_net_simple.py   # 简化模型
│   ├── physics_modules.py   # 物理模块
│   └── inverse_design.py    # 逆向设计
├── utils/
│   ├── data_loader.py       # 统一数据加载器
│   ├── logging_utils.py     # 日志工具
│   └── checkpoint.py        # 检查点工具
├── experiments/
│   └── evaluation.py        # 评估模块
└── scripts/
    └── inverse_design.py    # 逆向设计脚本
```

## 快速开始

### 1. 安装依赖
```bash
pip install torch torchvision numpy pyyaml tensorboard mp-api pymatgen
```

### 2. 快速测试
```bash
python run.py quick
```

### 3. 完整测试
```bash
python run.py test
```

### 4. 训练模型
```bash
python run.py train --config configs/simple.yaml
```

## 主要特性

1. **多模态融合**: 支持HRTEM图像、SAED图像和晶体图
2. **物理约束**: 集成量子力学和晶体学先验知识
3. **不确定性估计**: 提供预测不确定性
4. **简化架构**: 代码精简，易于理解和修改

## 配置说明

主要配置在 `configs/simple.yaml` 中：
- `model`: 模型架构配置
- `training`: 训练参数
- `data`: 数据预处理
- `modalities`: 模态配置
- `hardware`: 硬件设置

## 文件说明

- `run.py`: 统一入口，支持train/test/quick模式
- `train_unified.py`: 整合的训练脚本
- `test_all.py`: 完整的测试套件
- `models/pima_net_simple.py`: 简化版模型架构
- `utils/data_loader.py`: 统一数据加载器

## 注意事项

1. 需要MP API密钥访问Materials Project数据
2. 建议使用GPU进行训练
3. 首次运行会自动下载数据

## 许可证

本项目仅供学习和研究使用。
