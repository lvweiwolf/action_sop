"""LSTM 动作识别模型训练入口（薄封装，逻辑在 src.lstm.train）。"""
import src.common.pytorch_env  # noqa: F401  先于 torch 生效

src.common.pytorch_env.sanitize_path_for_torch()

import argparse

from src.lstm.train import train_lstm  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="LSTM 动作识别模型训练")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="覆盖训练轮数（默认使用 Config.NUM_EPOCHS=500；冒烟测试可用 --epochs 1）",
    )
    args = parser.parse_args()
    train_lstm(epochs=args.epochs)


if __name__ == "__main__":
    main()
