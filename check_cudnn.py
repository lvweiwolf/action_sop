"""项目检查脚本：验证 PyTorch cuDNN 可在 CUDA 上正常执行。

用于复现/回归 CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH（PATH 中系统 cuDNN 与
torch 自带 cuDNN 版本混载导致的子库版本不匹配）。

用法: uv run python check_cudnn.py
"""
from src.common.pytorch_env import sanitize_path_for_torch

sanitize_path_for_torch()

import sys

import torch


def main() -> int:
    print(
        f"torch {torch.__version__} | cuda build {torch.version.cuda} "
        f"| cudnn {torch.backends.cudnn.version()}"
    )
    if not torch.cuda.is_available():
        print("FAIL: CUDA 不可用")
        return 1
    print("GPU:", torch.cuda.get_device_name(0))
    try:
        x = torch.randn(2, 3, 64, 64, device="cuda")
        w = torch.randn(8, 3, 3, 3, device="cuda")
        y = torch.nn.functional.conv2d(x, w, padding=1)
        assert tuple(y.shape) == (2, 8, 64, 64)
    except RuntimeError as e:
        print(f"FAIL: cuDNN 调用失败: {e}")
        return 1
    print("OK: cuda conv2d 正常")
    return 0


if __name__ == "__main__":
    sys.exit(main())
