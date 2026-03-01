#!/usr/bin/env python3
"""
清理重复文件脚本
删除简化过程中产生的重复文件
"""

import os
import shutil
from pathlib import Path

# 要保留的文件
KEEP_FILES = {
    # 根目录
    'run.py',
    'test_all.py',
    'train_unified.py',
    'cleanup.py',
    'setup.py',
    '__init__.py',

    # 配置目录
    'configs/simple.yaml',

    # 模型目录
    'models/pima_net_simple.py',
    'models/physics_modules.py',
    'models/inverse_design.py',
    'models/__init__.py',

    # 工具目录
    'utils/data_loader.py',
    'utils/logging_utils.py',
    'utils/checkpoint.py',
    'utils/__init__.py',

    # 实验目录
    'experiments/evaluation.py',
    'experiments/__init__.py',

    # 脚本目录
    'scripts/inverse_design.py',
}

# 要删除的重复文件
DELETE_FILES = {
    # 根目录的重复文件
    'train.py',
    'train_simple.py',
    'simple_train_test.py',
    'test_gpu_error.py',
    'verify_fix.py',
    'final_verification.py',

    # 工具目录的重复文件
    'utils/mp_data_loader.py',
    'utils/mp_data_loader_simple.py',

    # 配置目录的重复文件（保留simple.yaml）
    'configs/databases.yaml',
    'configs/default.yaml',
}


def confirm_deletion():
    """确认删除"""
    print("将要删除以下文件:")
    print("=" * 60)

    for file in sorted(DELETE_FILES):
        print(f"  {file}")

    print("\n将要保留以下文件:")
    print("=" * 60)

    for file in sorted(KEEP_FILES):
        print(f"  {file}")

    print("\n" + "=" * 60)
    response = input("确认删除以上文件？(y/N): ").strip().lower()

    return response == 'y'


def delete_files():
    """删除文件"""
    project_root = Path(__file__).parent

    deleted_count = 0
    error_count = 0

    for file_path in DELETE_FILES:
        full_path = project_root / file_path

        if full_path.exists():
            try:
                if full_path.is_file():
                    os.remove(full_path)
                    print(f"[OK] 删除文件: {file_path}")
                    deleted_count += 1
                elif full_path.is_dir():
                    shutil.rmtree(full_path)
                    print(f"[OK] 删除目录: {file_path}")
                    deleted_count += 1
            except Exception as e:
                print(f"[ERROR] 删除失败 {file_path}: {e}")
                error_count += 1
        else:
            print(f"[WARN] 文件不存在: {file_path}")

    return deleted_count, error_count


def create_readme():
    """创建README文件"""
    readme_content = """# PIMA-Net 简化版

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
"""

    readme_path = Path(__file__).parent / "README.md"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)

    print(f"[OK] 创建README.md")


def main():
    """主函数"""
    import sys

    print("PIMA-Net 简化版清理工具")
    print("=" * 60)

    # 检查是否自动确认
    auto_confirm = len(sys.argv) > 1 and sys.argv[1] == '--yes'

    if not auto_confirm:
        if not confirm_deletion():
            print("取消删除")
            return
    else:
        print("自动确认模式，直接删除文件...")

    print("\n开始清理...")
    deleted, errors = delete_files()

    print(f"\n清理完成:")
    print(f"  删除文件: {deleted}个")
    print(f"  错误: {errors}个")

    # 创建README
    create_readme()

    print("\n[SUCCESS] 清理完成！")
    print("现在可以使用简化版项目:")
    print("  python run.py quick    # 快速测试")
    print("  python run.py test     # 完整测试")
    print("  python run.py train    # 训练模型")


if __name__ == "__main__":
    main()