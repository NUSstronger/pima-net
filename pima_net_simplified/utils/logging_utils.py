import logging
import sys
from pathlib import Path
from typing import Dict, Any


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """设置日志配置"""
    logger = logging.getLogger("PIMA-Net")
    logger.setLevel(logging.DEBUG)

    # 清除现有处理器
    logger.handlers.clear()

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_level = getattr(logging, config.get('console', {}).get('level', 'INFO').upper())
    console_handler.setLevel(console_level)

    console_format = config.get('console', {}).get('format', 'simple')
    if console_format == 'simple':
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    else:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')

    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件处理器
    if config.get('file', {}).get('enabled', False):
        log_dir = Path(config['file'].get('path', 'logs'))
        log_dir.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_dir / 'pima_net.log')
        file_level = getattr(logging, config['file'].get('level', 'DEBUG').upper())
        file_handler.setLevel(file_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def log_metrics(logger: logging.Logger, metrics: Dict[str, Any], prefix: str = ""):
    """记录指标"""
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            logger.info(f"{prefix}{key}: {value:.6f}")
        else:
            logger.info(f"{prefix}{key}: {value}")