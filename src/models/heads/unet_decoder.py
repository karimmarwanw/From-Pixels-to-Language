"""U-Net decoder for colorization (Milestone 2): encoder feature maps -> ab color channels.

Works on any Encoder's `features` (shallow -> deep). With the ResNet50 encoder and a 224x224 input:

    step   upsample to   concat skip (channels)        conv block out
      1      14 x 14     stage 3 (1024)                decoder_channels[0] = 256
      2      28 x 28     stage 2 (512)                 decoder_channels[1] = 128
      3      56 x 56     stage 1 (256)                 decoder_channels[2] = 64
      4     112 x 112    stage 0 (64)                  decoder_channels[3] = 32
      5     224 x 224    the input L itself (1)        decoder_channels[4] = 16
    then 1x1 conv -> 2 channels -> tanh -> ab_pred (B, 2, 224, 224) in [-1, 1]

It starts from the deepest map (stage 4: 2048 x 7 x 7), which "knows" what is in the image
(a cardinal, water, leaves), and the skips bring back the fine detail lost by downsampling, so
colors land on the right edges. The last skip is the input L: full-resolution edges for free.

Design choices (explain these in the discussion):
- Bilinear upsampling + conv instead of transposed convolutions: no checkerboard artifacts.
- Two Conv3x3-BN-ReLU per step, the classic U-Net block.
- tanh output: ab is scaled to [-1, 1] (ab / 110), so tanh matches the target range exactly.
- Upsample to the skip's exact size (not "x2"), so odd input sizes still line up.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """(B, in_ch, H, W) -> 2 x (Conv3x3 -> BN -> ReLU) -> (B, out_ch, H, W)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class UNetDecoder(nn.Module):
    """features [(B, C_i, H_i, W_i)] shallow -> deep, plus the input image -> (B, out_channels, H, W) in [-1, 1].

    Args:
        stage_channels: the encoder's stage_channels (one per feature map).
        input_channels: channels of the full-resolution input used as the last skip (1 for L).
        decoder_channels: output channels of each step; one per skip = len(stage_channels).
        out_channels: 2 for ab.
    """

    def __init__(self, stage_channels: Sequence[int], input_channels: int = 1,
                 decoder_channels: Sequence[int] = (256, 128, 64, 32, 16), out_channels: int = 2) -> None:
        super().__init__()
        skips = list(stage_channels[:-1])[::-1] + [input_channels]  # deep -> shallow, then the input
        if len(decoder_channels) != len(skips):
            raise ValueError(f"decoder_channels needs {len(skips)} values (one per skip), got {len(decoder_channels)}")
        blocks, prev = [], stage_channels[-1]
        for skip_ch, out_ch in zip(skips, decoder_channels):
            blocks.append(conv_block(prev + skip_ch, out_ch))
            prev = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.out = nn.Conv2d(prev, out_channels, kernel_size=1)

    def forward(self, features: list[Tensor], image: Tensor) -> Tensor:
        x = features[-1]
        skips = features[:-1][::-1] + [image]
        for block, skip in zip(self.blocks, skips):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip.to(x.dtype)], dim=1))
        return torch.tanh(self.out(x))
