"""Combined Pinball (quantile) + class-weighted Cross-Entropy loss."""

from typing import List

import torch
import torch.nn as nn


class MSSTFNLoss(nn.Module):
    """Joint uncertainty-aware regression and AQI alert classification loss."""

    def __init__(self, quantiles: List[float], cls_weight: float = 0.3) -> None:
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))
        self.cls_weight = cls_weight
        # Higher weights for Unhealthy / Very Unhealthy / Hazardous classes
        class_weights = torch.tensor([1.0, 1.0, 1.5, 2.5, 3.0, 4.0], dtype=torch.float32)
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def pinball_loss(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # preds: (B, N, H, Q), target: (B, N, H)
        diff = target.unsqueeze(-1) - preds
        q = self.quantiles.view(1, 1, 1, -1)
        loss = torch.maximum(q * diff, (q - 1.0) * diff)
        return loss.mean()

    def forward(
        self,
        q_preds: torch.Tensor,
        c_logits: torch.Tensor,
        y_pm25: torch.Tensor,
        y_cls: torch.Tensor,
    ) -> torch.Tensor:
        l_q = self.pinball_loss(q_preds, y_pm25)
        l_c = self.ce(c_logits.reshape(-1, c_logits.shape[-1]), y_cls.reshape(-1))
        return l_q + self.cls_weight * l_c
