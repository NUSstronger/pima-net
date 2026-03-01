import torch
from pathlib import Path
from typing import Optional, Dict, Any
import shutil


class CheckpointManager:
    """检查点管理器"""

    def __init__(self, checkpoint_dir: str, keep_best: int = 3):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_best = keep_best
        self.best_checkpoints = []

    def save_checkpoint(self, checkpoint: Dict[str, Any],
                       is_best: bool = False,
                       filename: Optional[str] = None) -> Path:
        """保存检查点"""

        if filename:
            checkpoint_path = self.checkpoint_dir / filename
        elif is_best:
            checkpoint_path = self.checkpoint_dir / f"best_model.pth"
        else:
            epoch = checkpoint.get('epoch', 0)
            checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pth"

        # 保存检查点
        torch.save(checkpoint, checkpoint_path)

        # 管理最佳检查点
        if is_best:
            self._manage_best_checkpoints(checkpoint_path, checkpoint)

        return checkpoint_path

    def _manage_best_checkpoints(self, checkpoint_path: Path, checkpoint: Dict[str, Any]):
        """管理最佳检查点"""
        metric = checkpoint.get('best_metric', float('inf'))

        # 添加新的最佳检查点
        self.best_checkpoints.append((metric, checkpoint_path))

        # 按指标排序（越小越好）
        self.best_checkpoints.sort(key=lambda x: x[0])

        # 保留指定数量的最佳检查点
        if len(self.best_checkpoints) > self.keep_best:
            # 删除最差的检查点
            worst_checkpoint = self.best_checkpoints.pop()
            worst_path = worst_checkpoint[1]
            if worst_path != checkpoint_path:  # 不删除当前保存的检查点
                if worst_path.exists():
                    worst_path.unlink()

    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """加载检查点"""
        return torch.load(checkpoint_path, map_location='cpu')

    def get_latest_checkpoint(self) -> Optional[Path]:
        """获取最新的检查点"""
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        if not checkpoints:
            return None

        # 按epoch编号排序
        checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))
        return checkpoints[-1]

    def get_best_checkpoint(self) -> Optional[Path]:
        """获取最佳检查点"""
        best_path = self.checkpoint_dir / "best_model.pth"
        if best_path.exists():
            return best_path
        return None

    def cleanup_old_checkpoints(self, keep_last: int = 5):
        """清理旧的检查点，保留最新的几个"""
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        if len(checkpoints) <= keep_last:
            return

        # 按epoch编号排序
        checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))

        # 删除旧的检查点
        for checkpoint in checkpoints[:-keep_last]:
            checkpoint.unlink()