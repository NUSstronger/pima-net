#!/usr/bin/env python3
"""
统一版PIMA-Net训练脚本
整合所有功能，精简代码
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent
sys.path.append(str(project_root))

from models.pima_net_simple import PIMANet, heteroscedastic_loss, conservation_loss
from models.physics_modules import PhysicsInformedLoss
from experiments.evaluation import PerformanceMetrics
from utils.data_loader import create_mp_dataset, collate_multi_modal_batch
from utils.logging_utils import setup_logging
from utils.checkpoint import CheckpointManager


class PIMATrainer:
    """统一训练器，整合所有功能"""

    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        self.logger = setup_logging(config['logging'])
        self.writer = SummaryWriter(config['logging']['tensorboard']['log_dir'])

        # 一次性设置所有组件
        self._setup_all()

        self.current_epoch = 0
        self.best_metric = float('inf')
        self.train_metrics = PerformanceMetrics()
        self.val_metrics = PerformanceMetrics()

    def _setup_all(self):
        """一次性设置所有组件"""
        self.logger.info("Setting up all components...")

        # 数据加载器
        modalities = self.config['modalities']
        preprocessing = self.config['data']['preprocessing']

        self.train_loader = DataLoader(
            create_mp_dataset('train', modalities, preprocessing),
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['hardware']['num_workers'],
            pin_memory=self.config['hardware']['pin_memory'],
            collate_fn=collate_multi_modal_batch
        )

        self.val_loader = DataLoader(
            create_mp_dataset('val', modalities, preprocessing),
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.config['hardware']['num_workers'],
            pin_memory=self.config['hardware']['pin_memory'],
            collate_fn=collate_multi_modal_batch
        )

        self.test_loader = DataLoader(
            create_mp_dataset('test', modalities, preprocessing),
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.config['hardware']['num_workers'],
            pin_memory=self.config['hardware']['pin_memory'],
            collate_fn=collate_multi_modal_batch
        )

        self.logger.info(f"Data loaded: train={len(self.train_loader.dataset)}, "
                        f"val={len(self.val_loader.dataset)}, test={len(self.test_loader.dataset)}")

        # 模型
        self.model = PIMANet(
            modal_dims=self.config['model']['modal_dims'],
            num_properties=self.config['model']['num_properties'],
            hidden_dim=self.config['model']['hidden_dim'],
            dropout=self.config['model']['dropout'],
            uncertainty=self.config['model']['uncertainty'],
            physics_constraints=self.config['model']['physics_constraints']
        ).to(self.device)

        if self.config['hardware']['distributed']['enabled']:
            self.model = nn.DataParallel(self.model)

        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # 优化器和损失函数
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=float(self.config['training']['learning_rate']),
            weight_decay=float(self.config['training']['weight_decay'])
        )

        scheduler_config = self.config['training']['scheduler']
        if scheduler_config['name'] == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=scheduler_config.get('T_0', 10),
                T_mult=scheduler_config.get('T_mult', 2),
                eta_min=float(scheduler_config.get('min_lr', 1.0e-6))
            )
        elif scheduler_config['name'] == 'reduce_on_plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                min_lr=float(scheduler_config.get('min_lr', 1.0e-6))
            )
        else:
            self.scheduler = None

        self.physics_loss = PhysicsInformedLoss(
            physics_weight=self.config['training']['loss_weights']['physics'],
            uncertainty_weight=self.config['training']['loss_weights']['uncertainty']
        )

        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()

        # 检查点管理器
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=self.config['experiment']['checkpoint_dir'],
            keep_best=self.config['training']['checkpoint']['keep_best']
        )

    def _move_to_device(self, data):
        """将数据移动到设备上"""
        if isinstance(data, torch.Tensor):
            return data.to(self.device)
        elif isinstance(data, dict):
            return {k: self._move_to_device(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return type(data)(self._move_to_device(v) for v in data)
        else:
            return data

    def _ensure_device(self, batch):
        """确保batch中的所有张量都在正确的设备上"""
        batch = self._move_to_device(batch)

        if 'inputs' in batch:
            for key, value in batch['inputs'].items():
                if isinstance(value, torch.Tensor) and value.device != self.device:
                    batch['inputs'][key] = value.to(self.device)
                elif isinstance(value, tuple):
                    batch['inputs'][key] = tuple(
                        v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for v in value
                    )

        return batch

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        self.train_metrics = PerformanceMetrics()

        total_loss = 0.0
        for batch_idx, batch in enumerate(self.train_loader):
            batch = self._ensure_device(batch)

            # 前向传播
            predictions = self.model(batch['inputs'])

            # 计算损失
            loss = self._compute_loss(predictions, batch)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            if self.config['training']['gradient_clip']:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['gradient_clip']
                )

            self.optimizer.step()

            total_loss += loss.item()
            self.train_metrics.update(predictions, batch['targets'])

            if batch_idx % 10 == 0:
                self.logger.info(f"Train Epoch: {self.current_epoch} [{batch_idx}/{len(self.train_loader)}] Loss: {loss.item():.6f}")

        return {'loss': total_loss / len(self.train_loader)}

    def _compute_loss(self, predictions, batch):
        """计算总损失"""
        losses = {}
        target_keys = list(batch['targets'].keys())

        # 属性预测损失
        if self.config['model']['uncertainty']:
            for i in range(self.config['model']['num_properties']):
                mean_key = f'property_{i}_mean'
                var_key = f'property_{i}_variance'
                target_key = target_keys[i] if i < len(target_keys) else f'property_{i}'

                if mean_key in predictions and var_key in predictions and target_key in batch['targets']:
                    losses[f'nll_{i}'] = heteroscedastic_loss(
                        predictions[mean_key],
                        predictions[var_key],
                        batch['targets'][target_key]
                    )
        else:
            for i in range(self.config['model']['num_properties']):
                pred_key = f'property_{i}'
                target_key = target_keys[i] if i < len(target_keys) else f'property_{i}'

                if pred_key in predictions and target_key in batch['targets']:
                    losses[f'mse_{i}'] = self.mse_loss(
                        predictions[pred_key],
                        batch['targets'][target_key]
                    )

        # 物理约束损失
        if self.config['model']['physics_constraints']:
            physics_constraints = batch.get('physics_constraints', {})
            physics_losses = self.physics_loss(predictions, batch['targets'], physics_constraints)
            losses.update(physics_losses)

        # 守恒定律损失
        if 'conservation_output' in predictions and 'conservation_target' in batch:
            cons_loss = conservation_loss(
                predictions['conservation_output'],
                batch['conservation_target']
            )
            losses['conservation'] = cons_loss * self.config['training']['loss_weights']['conservation']

        return sum(losses.values())

    def validate(self):
        """验证"""
        self.model.eval()
        self.val_metrics = PerformanceMetrics()

        total_loss = 0.0
        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._ensure_device(batch)
                predictions = self.model(batch['inputs'])
                loss = self._compute_loss(predictions, batch)
                total_loss += loss.item()
                self.val_metrics.update(predictions, batch['targets'])

        return {'loss': total_loss / len(self.val_loader)}

    def test(self):
        """测试"""
        self.model.eval()
        test_metrics = PerformanceMetrics()

        with torch.no_grad():
            for batch in self.test_loader:
                batch = self._ensure_device(batch)
                predictions = self.model(batch['inputs'])
                test_metrics.update(predictions, batch['targets'])

        return test_metrics.aggregate()

    def train(self):
        """主训练循环"""
        self.logger.info("Starting training...")

        patience = self.config['training']['early_stopping']['patience']
        patience_counter = 0

        for epoch in range(self.current_epoch, self.config['training']['epochs']):
            self.current_epoch = epoch

            # 训练和验证
            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            # 学习率调度
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()

            # 日志记录
            self.logger.info(f"Epoch {epoch}: Train Loss: {train_metrics['loss']:.6f}, "
                           f"Val Loss: {val_metrics['loss']:.6f}, "
                           f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            self.writer.add_scalar('Loss/train', train_metrics['loss'], epoch)
            self.writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
            self.writer.add_scalar('LearningRate', self.optimizer.param_groups[0]['lr'], epoch)

            # 早停和检查点
            is_best = val_metrics['loss'] < self.best_metric
            if is_best:
                self.best_metric = val_metrics['loss']
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch % self.config['training']['checkpoint']['save_frequency'] == 0 or is_best:
                self._save_checkpoint(is_best)

            if patience_counter >= patience:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break

        # 最终测试
        self.logger.info("Training completed. Running final test...")
        test_results = self.test()
        self.logger.info("Test results:")
        for key, value in test_results.items():
            self.logger.info(f"  {key}: {value}")

        self._save_checkpoint(is_best=False, filename='final_model.pth')
        self.writer.close()

    def _save_checkpoint(self, is_best=False, filename=None):
        """保存检查点"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_metric': self.best_metric,
            'config': self.config
        }

        if filename:
            path = self.checkpoint_manager.save_checkpoint(checkpoint, filename=filename)
        else:
            path = self.checkpoint_manager.save_checkpoint(checkpoint, is_best=is_best)

        self.logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch']
        self.best_metric = checkpoint['best_metric']

        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
        self.logger.info(f"Resuming from epoch {self.current_epoch}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Train PIMA-Net for material property prediction')

    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu', 'mps'],
                       help='Device to use for training')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--test-only', action='store_true',
                       help='Only run testing (no training)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode')

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    config['hardware']['device'] = args.device

    # 设置随机种子
    seed = config['experiment']['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 设备设置
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"Using device: {device}")

    # 创建训练器
    trainer = PIMATrainer(config, device)

    # 恢复检查点
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # 测试模式
    if args.test_only:
        print("Running test only...")
        test_results = trainer.test()
        print("Test results:")
        for key, value in test_results.items():
            print(f"  {key}: {value}")
        return

    # 训练
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Training failed with error: {e}")
        raise

    print("Training completed successfully!")


if __name__ == "__main__":
    main()