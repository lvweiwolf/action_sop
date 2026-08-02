"""重采样插值 / 数据增强 / ActionDataset 单元测试。"""
import numpy as np

from src.lstm.dataset import ActionDataset, FeatureAugmentation, resample_to_frames


def test_resample_to_frames_target_length():
    seq = np.random.randn(96, 146).astype(np.float32)
    out = resample_to_frames(seq, 48)
    assert out.shape == (48, 146)


def test_resample_short_sequence_clips_within_bounds():
    seq = np.random.randn(20, 146).astype(np.float32)
    out = resample_to_frames(seq, 48)
    assert out.shape == (48, 146)
    assert out[-1][0] == seq[19][0]  # 末帧裁剪到序列末尾


def test_dataset_getitem_shape_and_label():
    rng = np.random.RandomState(0)
    seqs = rng.randn(3, 96, 146).astype(np.float32)
    labels = np.array([1, 2, 3])
    ds = ActionDataset(seqs, labels, source_windows=[96], target_frames=48)
    x, y = ds[0]
    assert tuple(x.shape) == (48, 146)
    assert y.item() == 1


def test_augmentation_keeps_shape_and_dtype():
    aug = FeatureAugmentation(noise_std=0.02, time_mask_ratio=0.10, feat_mask_ratio=0.05, prob=1.0)
    seq = np.random.randn(48, 146).astype(np.float32)
    out = aug(seq)
    assert out.shape == (48, 146)
    assert out.dtype == np.float32
