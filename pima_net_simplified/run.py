#!/usr/bin/env python3
"""
PIMA-Net简化版启动脚本
整合所有功能，提供统一入口
"""

import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))


def train():
    """训练模型"""
    from train_unified import main as train_main
    train_main()


def test():
    """测试模型"""
    from test_all import main as test_main
    success = test_main()
    return success


def quick_test():
    """快速测试"""
    print("快速测试模式")
    print("=" * 60)

    import torch
    import yaml

    try:
        # 加载配置
        config_path = project_root / "configs" / "simple.yaml"
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        # 修改配置用于快速测试
        config['hardware']['device'] = 'cpu'
        config['hardware']['num_workers'] = 0
        config['training']['batch_size'] = 2
        config['model']['hidden_dim'] = 128

        print(f"使用设备: {config['hardware']['device']}")
        print(f"批次大小: {config['training']['batch_size']}")

        # 测试模型
        from models.pima_net_simple import PIMANet
        model = PIMANet(
            modal_dims=config['model']['modal_dims'],
            num_properties=config['model']['num_properties'],
            hidden_dim=config['model']['hidden_dim'],
            dropout=config['model']['dropout'],
            uncertainty=config['model']['uncertainty'],
            physics_constraints=config['model']['physics_constraints']
        )

        print(f"[OK] 模型创建成功")
        print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

        # 测试前向传播
        batch_size = config['training']['batch_size']
        test_inputs = {
            'hrtem': torch.randn(batch_size, 1, 128, 128),
            'saed': torch.randn(batch_size, 1, 128, 128)
        }

        with torch.no_grad():
            outputs = model(test_inputs)
            print(f"[OK] 前向传播成功")
            print(f"  输出键: {list(outputs.keys())}")

        print("\n[SUCCESS] 快速测试通过！")
        return True

    except Exception as e:
        print(f"\n[ERROR] 快速测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main(sys=None):
    """主函数"""
    parser = argparse.ArgumentParser(description='PIMA-Net简化版启动脚本')
    parser.add_argument('mode', choices=['train', 'test', 'quick'],
                       help='运行模式: train(训练), test(完整测试), quick(快速测试)')
    parser.add_argument('--config', type=str, default='configs/simple.yaml',
                       help='配置文件路径')

    args = parser.parse_args()

    print(f"PIMA-Net简化版 - {args.mode}模式")
    print("=" * 60)

    if args.mode == 'train':
        # 设置配置文件
        import os
        import sys  # 确保导入了 sys
        os.environ['CONFIG_PATH'] = args.config

        if 'train' in sys.argv:
            sys.argv.remove('train')

        train()
    elif args.mode == 'test':
        success = test()
        if not success:
            sys.exit(1)
    elif args.mode == 'quick':
        success = quick_test()
        if not success:
            sys.exit(1)


if __name__ == "__main__":
    main()