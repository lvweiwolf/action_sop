"""推理辅助：从 config.json 恢复模型结构与权重（GUI 复用）。"""
import json
from pathlib import Path

import torch

from src.lstm.model import ActionLSTM


def load_model_from_config(config_path, weights_path, device: str):
    """读取 config.json，构建 ActionLSTM 并加载权重。

    Returns:
        (model, config) —— model 已 eval 模式，config 为原始 dict
    """
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    model = ActionLSTM(
        input_size=config.get("input_size", 146),
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        num_classes=config["num_classes"],
        dropout=config.get("dropout", 0.3),
        bidirectional=config.get("bidirectional", True),
        use_layer_norm=config.get("use_layer_norm", True),
        use_delta=config.get("use_delta", True),
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, config
