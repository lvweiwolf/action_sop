"""Focal Loss —— 多分类难易样本加权。"""
import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    - alpha_t: 类别权重 (与 CrossEntropyLoss weight 相同语义)
    - gamma:   聚焦参数。gamma=0 退化为加权 CrossEntropyLoss。
    """

    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs:  (N, C) logits
            targets: (N,) class indices
        Returns:
            scalar loss
        """
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=None, reduction="none")
        pt = torch.exp(-ce_loss)

        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets]
            focal_loss = alpha_t * ((1 - pt) ** self.gamma) * ce_loss
        else:
            focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss
