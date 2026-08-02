"""load_model_from_config 单元测试（不依赖 GPU）。"""
import json

import torch

from src.lstm.model import ActionLSTM
from src.lstm.predict import load_model_from_config

_CONFIG = {
    "input_size": 146,
    "lstm_input_size": 292,
    "hidden_size": 32,
    "num_layers": 1,
    "num_classes": 6,
    "dropout": 0.3,
    "bidirectional": True,
    "use_delta": True,
    "use_layer_norm": True,
    "target_frames": 48,
    "source_windows": [48, 72, 96],
    "label_map": [
        {"id": 0, "label": "background"},
        {"id": 1, "label": "S1_base_frame_joint"},
    ],
}


def test_load_model_from_config_restores_structure(tmp_path):
    cfg_path = tmp_path / "config.json"
    w_path = tmp_path / "best.pt"
    cfg_path.write_text(json.dumps(_CONFIG), encoding="utf-8")

    ref = ActionLSTM(input_size=146, hidden_size=32, num_layers=1, num_classes=6)
    torch.save(ref.state_dict(), w_path)

    model, loaded_cfg = load_model_from_config(cfg_path, w_path, "cpu")
    assert loaded_cfg["hidden_size"] == 32
    assert loaded_cfg["bidirectional"] is True
    model.eval()
    x = torch.randn(1, 48, 146)
    with torch.no_grad():
        assert tuple(model(x).shape) == (1, 6)
