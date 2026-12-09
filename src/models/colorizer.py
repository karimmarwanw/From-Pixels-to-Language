"""Task model for colorization = any Encoder + UNetDecoder. forward(L) -> ab_pred (relay contract).

How the 1-channel L reaches a pretrained 3-channel encoder (decided 9 Dec, Sameh):
    L (scaled) -> lab_to_rgb(L, ab=0) = the exact gray RGB image in [0, 1] -> ImageNet normalization.
So the pretrained conv1 (and the Phase 1 encoder) is used unchanged and sees the same kind of
input it was trained on, minus the color. The alternative, a new 1-channel conv1 (encoder
in_channels=1), would start that layer from random weights; it is still supported: with an
encoder built with in_channels=1, L goes in as it is.
"""

import torch
from torch import Tensor, nn

from src.data.lab import lab_to_rgb
from src.models.encoders.base import Encoder
from src.models.heads.unet_decoder import UNetDecoder


class Colorizer(nn.Module):
    """(B, 1, H, W) L in [-1, 1] -> (B, 2, H, W) ab_pred in [-1, 1] (tanh)."""

    def __init__(self, encoder: Encoder, decoder: UNetDecoder, mean: tuple[float, ...] = (0.485, 0.456, 0.406),
                 std: tuple[float, ...] = (0.229, 0.224, 0.225)) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        # buffers: move with .to(device), never trained; not saved in checkpoints (rebuilt from the config)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def encoder_input(self, L: Tensor) -> Tensor:
        """L (B, 1, H, W) -> what the encoder expects: normalized gray RGB (3 ch) or L itself (1 ch)."""
        if self.encoder.in_channels == 1:
            return L
        with torch.autocast(L.device.type, enabled=False):  # color math in float32
            gray = lab_to_rgb(L.float(), torch.zeros_like(L.float()).expand(-1, 2, -1, -1))  # (B, 3, H, W), R=G=B
        return (gray - self.mean) / self.std

    def forward(self, L: Tensor) -> Tensor:
        features = self.encoder(self.encoder_input(L)).features
        return self.decoder(features, L)
