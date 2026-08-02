"""AI-SOP 动作识别系统 GUI 入口（薄封装，逻辑在 src.gui.app）。"""
import src.common.pytorch_env  # noqa: F401  先于 torch 生效

src.common.pytorch_env.sanitize_path_for_torch()

# 本机 PATH 含 NVIDIA CUDA/cuDNN 时，torch 必须先于 PyQt5/PIL 加载，
# 否则 c10.dll 因 DLL 加载顺序冲突报 WinError 1114（与旧 v2 单文件脚本行为一致）。
import torch  # noqa: E402,F401

from src.gui.app import main  # noqa: E402


if __name__ == "__main__":
    main()
