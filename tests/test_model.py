"""ActionLSTM / 标签映射 / config 读写 单元测试。"""
import json

import torch

from src.lstm.config import (
    LABEL_MAP,
    load_config,
    save_config,
    step_id_to_fine_label,
)
from src.lstm.model import ActionLSTM


def test_step_id_to_fine_label_mapping():
    assert step_id_to_fine_label("S1") == "S1_base_frame_joint"
    assert step_id_to_fine_label("S5") == "S5_final_check"
    assert step_id_to_fine_label("S6") == "background"
    assert step_id_to_fine_label(None) == "background"


def test_forward_shape_with_delta_and_bidirectional():
    model = ActionLSTM(input_size=146, hidden_size=32, num_layers=1, num_classes=6)
    model.eval()
    x = torch.randn(2, 48, 146)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 6)


def test_forward_without_improvements_matches_v1():
    model = ActionLSTM(
        input_size=146, hidden_size=32, num_layers=1, num_classes=6,
        dropout=0.0, bidirectional=False, use_layer_norm=False, use_delta=False,
    )
    model.eval()
    x = torch.randn(2, 48, 146)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 6)


def test_config_save_load_roundtrip(tmp_path):
    cfg_path = tmp_path / "config.json"
    data = {
        "input_size": 146,
        "hidden_size": 128,
        "num_layers": 2,
        "num_classes": 6,
        "dropout": 0.3,
        "bidirectional": True,
        "use_delta": True,
        "use_layer_norm": True,
        "target_frames": 48,
        "source_windows": [48, 72, 96],
        "label_map": [{"id": v, "label": k} for k, v in LABEL_MAP.items()],
    }
    save_config(cfg_path, data)
    assert load_config(cfg_path) == data
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["label_map"][0] == {"id": 0, "label": "background"}
