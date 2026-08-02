"""动作识别数据集、特征增强与窗口重采样。

多尺度窗口训练:
- 每个样本是 (MAX_WINDOW_SIZE, D) 的特征窗口
- __getitem__ 随机选择 source_len ∈ SOURCE_WINDOWS
- 从窗口末尾取 source_len 帧，线性插值重采样至 TARGET_FRAMES
  （与推理端 GUI 的重采样逻辑一致）
"""
import numpy as np
import torch
from torch.utils.data import Dataset


def resample_to_frames(seq: np.ndarray, target_frames: int) -> np.ndarray:
    """线性插值重采样到 target_frames 帧（训练与推理共用）。

    seq: (T, D) → (target_frames, D)，短序列会在末尾处裁剪取值。
    """
    n = len(seq)
    pos = np.linspace(0, n - 1, target_frames)
    idx = np.clip(np.round(pos).astype(int), 0, n - 1)
    return seq[idx]


class FeatureAugmentation:
    """对 (T, D) 特征序列施加随机增强（类 SpecAugment）。

    - 高斯噪声: 模拟传感器/检测器噪声
    - 时间遮罩: 模拟帧丢失或遮挡
    - 特征遮罩: 模拟部分关键点检测失败
    """

    def __init__(self, noise_std=0.02, time_mask_ratio=0.10, feat_mask_ratio=0.05, prob=0.5):
        self.noise_std = noise_std
        self.time_mask_ratio = time_mask_ratio
        self.feat_mask_ratio = feat_mask_ratio
        self.prob = prob

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        """Apply augmentations to a (T, D) feature sequence."""
        seq = seq.copy()
        T, D = seq.shape

        # 高斯噪声
        if np.random.random() < self.prob:
            noise = np.random.randn(T, D).astype(np.float32) * self.noise_std
            seq += noise

        # 时间遮罩: 将连续几帧的某些特征维置零
        if np.random.random() < self.prob:
            mask_len = max(1, int(T * self.time_mask_ratio * np.random.random()))
            t_start = np.random.randint(0, max(1, T - mask_len + 1))
            seq[t_start:t_start + mask_len, :] = 0.0

        # 特征遮罩: 将某些特征维在所有时间步置零
        if np.random.random() < self.prob:
            mask_dim = max(1, int(D * self.feat_mask_ratio * np.random.random()))
            d_start = np.random.randint(0, max(1, D - mask_dim + 1))
            seq[:, d_start:d_start + mask_dim] = 0.0

        return seq


class ActionDataset(Dataset):
    """动作识别数据集（多尺度窗口 + 可选特征增强）。"""

    def __init__(self, sequences, labels, video_ids=None, augment=False,
                 source_windows=None, target_frames=48, aug_config=None):
        self.sequences = sequences
        self.labels = labels
        self.video_ids = video_ids if video_ids is not None else np.zeros(len(labels), dtype=int)
        self.augment = augment
        self.source_windows = source_windows or [48]
        self.target_frames = target_frames
        self.aug = aug_config

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        full_seq = self.sequences[idx]  # (MAX_WINDOW_SIZE, D)
        label = self.labels[idx]

        # 多尺度重采样
        src_len = np.random.choice(self.source_windows)
        actual_len = min(src_len, len(full_seq))
        src = full_seq[-actual_len:]  # 从末尾取
        seq = resample_to_frames(src, self.target_frames)

        # 数据增强 (仅训练)
        if self.augment and self.aug is not None:
            seq = self.aug(seq)

        return torch.FloatTensor(seq), torch.LongTensor([label])[0]
