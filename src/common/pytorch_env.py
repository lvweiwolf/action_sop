"""PyTorch Windows 环境修复：import torch 之前调用。

背景：PATH 中系统级 CUDA/cuDNN 目录（如 NVIDIA/CUDNN/v9.23）会抢先加载与
torch 自带 cuDNN（torch/lib，9.20）版本不一致的子库 DLL，导致
CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH。本模块从进程 PATH 剔除相关目录。

- 按路径段精确匹配（大小写不敏感），避免误伤含 "cudnn" 子串的无关目录；
- 过滤结果为空时保留原 PATH，避免破坏环境。
"""
import os

_CUDA_PATH_BLOCKLIST = ("cudnn", "nvidia gpu computing toolkit")


def sanitize_path_for_torch() -> None:
    """从 os.environ["PATH"] 剔除系统级 CUDA/cuDNN 目录（仅 Windows）。"""
    if os.name != "nt":
        return
    old = os.environ.get("PATH", "")
    clean = [
        p for p in old.split(os.pathsep)
        if p and not any(
            seg == b
            for seg in p.lower().replace("\\", "/").split("/")
            for b in _CUDA_PATH_BLOCKLIST
        )
    ]
    os.environ["PATH"] = os.pathsep.join(clean) or old
