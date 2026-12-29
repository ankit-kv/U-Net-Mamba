from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def masked_mean(values: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    if valid is None:
        return values.mean()
    return (values * valid).sum() / valid.sum().clamp_min(1.0)


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets, valid=None):
        probabilities = torch.sigmoid(logits)
        if valid is not None:
            probabilities, targets = probabilities * valid, targets * valid
        dims = tuple(range(1, targets.ndim))
        intersection = (probabilities * targets).sum(dims)
        denominator = probabilities.sum(dims) + targets.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets, valid=None):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probability_true = torch.exp(-bce)
        loss = self.alpha * (1.0 - probability_true).pow(self.gamma) * bce
        return masked_mean(loss, valid)


class SegmentationLoss(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.name = str(cfg.get("name", "combined"))
        self.dice_weight = float(cfg.get("dice_weight", 0.4))
        self.focal_weight = float(cfg.get("focal_weight", 0.3))
        self.bce_weight = float(cfg.get("bce_weight", 0.3))
        self.dice = DiceLoss()
        self.focal = FocalLoss(float(cfg.get("focal_alpha", 1.0)), float(cfg.get("focal_gamma", 2.0)))

    def forward(self, logits, targets, valid=None):
        if self.name == "bce":
            return masked_mean(F.binary_cross_entropy_with_logits(logits, targets, reduction="none"), valid)
        if self.name == "dice_bce":
            return 0.5 * self.dice(logits, targets, valid) + 0.5 * masked_mean(
                F.binary_cross_entropy_with_logits(logits, targets, reduction="none"), valid
            )
        if self.name == "dice_focal":
            return 0.5 * self.dice(logits, targets, valid) + 0.5 * self.focal(logits, targets, valid)
        if self.name != "combined":
            raise ValueError(f"Unknown loss: {self.name}")
        bce = masked_mean(F.binary_cross_entropy_with_logits(logits, targets, reduction="none"), valid)
        return (
            self.dice_weight * self.dice(logits, targets, valid)
            + self.focal_weight * self.focal(logits, targets, valid)
            + self.bce_weight * bce
        )

