"""YOLOv8 训练入口（薄封装，逻辑在 src.yolo.train）。"""
import src.common.pytorch_env  # noqa: F401  先于 torch 生效

src.common.pytorch_env.sanitize_path_for_torch()

from src.yolo.train import train_yolo  # noqa: E402


if __name__ == "__main__":
    train_yolo()
