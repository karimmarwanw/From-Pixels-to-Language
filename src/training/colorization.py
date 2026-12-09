"""Colorization pieces for the generic Trainer: the task hook, the loss and the metrics tracked every epoch.

Batch (Youssef's dataset): (L (B, 1, H, W), ab (B, 2, H, W)), both scaled to [-1, 1].
Model: forward(L) -> ab_pred (B, 2, H, W) in [-1, 1].

The Trainer only passes (outputs, targets) to the loss and the metrics, but PSNR/MAE are measured
on the RGB image, which needs L too. So the task returns full Lab images:
    outputs = [L, ab_pred]  (B, 3, H, W)      targets = [L, ab]  (B, 3, H, W)
The loss only looks at channels 1-2 (ab): L is copied from the input, never predicted.

These are running training/validation metrics for model selection (val PSNR). The final
evaluation on test (Karim, Tue 15) uses src/evaluation/.
"""

import torch
from torch import Tensor, nn

from src.data.lab import lab_to_rgb


class ColorizationTask:
    """Trainer task hook: batch (L, ab) -> (outputs [L, ab_pred], targets [L, ab]), each (B, 3, H, W)."""

    def step(self, model: nn.Module, batch: tuple[Tensor, Tensor], device: torch.device) -> tuple[Tensor, Tensor]:
        L, ab = batch
        L, ab = L.to(device, non_blocking=True), ab.to(device, non_blocking=True)
        ab_pred = model(L)                                    # (B, 2, H, W)
        return torch.cat([L, ab_pred.to(L.dtype)], dim=1), torch.cat([L, ab], dim=1)


class ABL1Loss(nn.Module):
    """Mean absolute error on the ab channels only (scaled units: 1.0 = 110 Lab units).

    Why L1 and not MSE: MSE punishes big errors much more, so when a bird could be red OR
    blue the model is pushed to the safe average (brownish gray). L1 is less extreme, so colors
    are a bit more saturated. Both still prefer "safe" colors; that limit is worth discussing.
    """

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:  # (B, 3, H, W) each
        return (outputs[:, 1:].float() - targets[:, 1:].float()).abs().mean()


def _to_rgb(lab: Tensor) -> Tensor:
    """Scaled Lab (B, 3, H, W) -> RGB (B, 3, H, W) in [0, 1], computed in float32."""
    lab = lab.float()
    return lab_to_rgb(lab[:, :1], lab[:, 1:])


def psnr_rgb(outputs: Tensor, targets: Tensor) -> float:
    """Peak signal-to-noise ratio in dB on RGB in [0, 1], per image then averaged. Higher is better.

    PSNR = 10 * log10(1 / MSE). +3 dB = half the squared error. A gray guess (ab = 0) already
    scores fairly high, because most pixels are not very colorful, so always compare with that
    baseline (psnr_gray below).
    """
    mse = ((_to_rgb(outputs) - _to_rgb(targets)) ** 2).flatten(1).mean(dim=1).clamp(min=1e-10)  # (B,)
    return (10 * torch.log10(1.0 / mse)).mean().item()


def mae_rgb(outputs: Tensor, targets: Tensor) -> float:
    """Mean absolute error on RGB in [0, 1] (0.01 = 1% of the full brightness range). Lower is better."""
    return (_to_rgb(outputs) - _to_rgb(targets)).abs().mean().item()


def psnr_gray_baseline(outputs: Tensor, targets: Tensor) -> float:
    """PSNR of the "no color at all" guess (ab = 0, the gray photo) against the truth.

    Ignores the model: it is the baseline the model must beat, logged next to psnr every epoch.
    """
    gray = targets.clone()
    gray[:, 1:] = 0
    return psnr_rgb(gray, targets)


COLORIZATION_METRICS = {"psnr": psnr_rgb, "mae": mae_rgb, "psnr_gray": psnr_gray_baseline}
