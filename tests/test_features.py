"""build_feature_row 单元测试（146-D 特征构建）。"""
import numpy as np
import pytest

from src.common.features import build_feature_row


def test_output_dim_is_146():
    row = build_feature_row([], [], 640, 480)
    assert row.shape == (146,)
    assert row.dtype == np.float32


def test_empty_inputs_default_to_zero():
    row = build_feature_row([], [], 640, 480)
    assert np.all(row == 0.0)


def test_detection_fills_first_20_slots():
    # 检测块: 每类 [conf, cx/w, cy/h, w/fw, h/fh]，base 是第 0 类
    detections = [{"cls_name": "base", "conf": 0.9, "xyxy": [0, 0, 100, 200]}]
    row = build_feature_row(detections, [], 640, 480)
    assert row[0] == pytest.approx(0.9)
    assert row[1] == pytest.approx(50.0 / 640.0)
    assert row[2] == pytest.approx(100.0 / 480.0)
    assert row[3] == pytest.approx(100.0 / 640.0)
    assert row[4] == pytest.approx(200.0 / 480.0)


def test_lower_conf_does_not_override_higher():
    detections = [
        {"cls_name": "base", "conf": 0.5, "xyxy": [0, 0, 10, 10]},
        {"cls_name": "base", "conf": 0.8, "xyxy": [0, 0, 50, 60]},
    ]
    row = build_feature_row(detections, [], 640, 480)
    assert row[0] == pytest.approx(0.8)


def test_hands_fill_slots_20_to_145():
    # 一只手的第 1 个关键点: slot 20-22
    hands = [{"landmarks": [[0.1, 0.2, 0.3]] * 21}]
    row = build_feature_row([], hands, 640, 480)
    assert row[20] == pytest.approx(0.1)
    assert row[21] == pytest.approx(0.2)
    assert row[22] == pytest.approx(0.3)
    # 两只手时第二只手从 slot 83 开始
    hands2 = [{"landmarks": [[0.1, 0.2, 0.3]] * 21}] * 2
    row2 = build_feature_row([], hands2, 640, 480)
    assert row2[83] == pytest.approx(0.1)
