"""ActionLSTM —— 唯一一份模型定义（训练与推理共用）。

特性（由 config.json 控制）:
- bidirectional:  双向 LSTM
- use_delta:      forward 中自动计算帧间差分并拼接 (146→292 维)
- use_layer_norm: LSTM 输出后加 LayerNorm

全部关闭时与 v1 的单向 ActionLSTM 行为完全一致。
"""
import torch
import torch.nn as nn


class ActionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes,
                 dropout=0.3, bidirectional=True, use_layer_norm=True, use_delta=True):
        super().__init__()
        self.use_delta = use_delta
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # delta 翻倍输入维度
        lstm_input = input_size * 2 if use_delta else input_size

        self.lstm = nn.LSTM(
            input_size=lstm_input,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # BiLSTM 输出维度
        lstm_output = hidden_size * 2 if bidirectional else hidden_size

        # LayerNorm + fc
        layers = []
        if use_layer_norm:
            layers.append(nn.LayerNorm(lstm_output))
        layers.append(nn.Linear(lstm_output, num_classes))
        self.classifier = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        """Xavier 初始化 LSTM 权重，零初始化偏置 (遗忘门偏置设为1)。"""
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                n = param.size(0)
                param.data.fill_(0)
                param.data[n // 4: n // 2].fill_(1)

    def forward(self, x):
        """x: (batch, seq_len, input_size) → (batch, num_classes) logits"""
        if self.use_delta:
            delta = torch.cat([x[:, :1, :], x[:, 1:, :] - x[:, :-1, :]], dim=1)
            x = torch.cat([x, delta], dim=2)

        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])
