"""Open-source colorization baseline: Zhang, Isola & Efros, "Colorful Image Colorization", ECCV 2016.

Used only for the M2 benchmark (`cli evaluate --task colorization --model zhang-eccv16`): the authors'
released ImageNet-trained weights, run as they are on our test images (no training on CUB).

The network below is a copy of ECCVGenerator from the authors' repository
https://github.com/richzhang/colorization (colorizers/eccv16.py + base_color.py),
Copyright (c) 2016 Richard Zhang, Phillip Isola, Alexei A. Efros, BSD 2-Clause license.
The layers are written as loops instead of one line per layer; the parameter names (model1.0.weight, ...)
are unchanged, so the released state dict loads as is.

How it differs from our U-Net (worth knowing for the discussion):
    - It predicts a probability over 313 quantized ab color bins per pixel (classification), then takes
      their expected value (a 1x1 conv over the softmax); ours regresses ab directly with an L1 loss.
    - Plain VGG-style encoder with dilated convs, no skip connections, output at 1/4 resolution then upsampled.
    - Trained on 1.3 M ImageNet photos (all kinds of scenes), not on birds.

Lab scaling: both models use the same Lab conversion (sRGB D65, as scikit-image). Zhang's network takes
L in [0, 100] and returns ab in Lab units; ours uses L / 50 - 1 and ab / 110 (src/data/lab.py). The wrapper
ZhangColorizer converts, so it can be called exactly like our Colorizer: model(L) -> ab.
"""

import torch
import torch.nn.functional as F
from torch import nn

from src.data.lab import AB_SCALE, L_SCALE, L_SHIFT

WEIGHTS_URL = "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth"
INPUT_SIZE = 256  # the authors' demo resizes L to 256 x 256 before the network, then resizes ab back


def _block(c_in: int, c_out: int, n: int, last_stride: int = 1, dilation: int = 1, norm: bool = True) -> nn.Sequential:
    """n x (3x3 conv + ReLU), the last conv with `last_stride`, then BatchNorm (layer order as in the original)."""
    layers: list[nn.Module] = []
    for i in range(n):
        stride = last_stride if i == n - 1 else 1
        layers += [nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, stride=stride, padding=dilation, dilation=dilation),
                   nn.ReLU(True)]
    if norm:
        layers.append(nn.BatchNorm2d(c_out))
    return nn.Sequential(*layers)


class ECCVGenerator(nn.Module):
    """L (B, 1, H, W) in [0, 100] -> ab (B, 2, H, W) in Lab units. H, W must be multiples of 8."""

    def __init__(self) -> None:
        super().__init__()
        self.model1 = _block(1, 64, 2, last_stride=2)        # 1/2
        self.model2 = _block(64, 128, 2, last_stride=2)      # 1/4
        self.model3 = _block(128, 256, 3, last_stride=2)     # 1/8
        self.model4 = _block(256, 512, 3)
        self.model5 = _block(512, 512, 3, dilation=2)
        self.model6 = _block(512, 512, 3, dilation=2)
        self.model7 = _block(512, 512, 3)
        self.model8 = nn.Sequential(                         # back to 1/4, then 313 color-bin scores
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 313, 1),
        )
        self.softmax = nn.Softmax(dim=1)
        self.model_out = nn.Conv2d(313, 2, 1, bias=False)    # expected ab over the 313 bins
        self.upsample4 = nn.Upsample(scale_factor=4, mode="bilinear")

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        x = (L - 50.0) / 100.0
        for block in (self.model1, self.model2, self.model3, self.model4, self.model5, self.model6, self.model7,
                      self.model8):
            x = block(x)
        return self.upsample4(self.model_out(self.softmax(x))) * 110.0


class ZhangColorizer(nn.Module):
    """Same call as our Colorizer: L (B, 1, S, S) scaled as L / 50 - 1 -> ab (B, 2, S, S) scaled as ab / 110."""

    def __init__(self, net: ECCVGenerator, input_size: int = INPUT_SIZE) -> None:
        super().__init__()
        self.net = net
        self.input_size = input_size

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        size = L.shape[-2:]
        L_lab = (L + L_SHIFT) * L_SCALE                                         # back to [0, 100]
        L_in = F.interpolate(L_lab, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        ab = self.net(L_in)                                                     # (B, 2, 256, 256) Lab units
        ab = F.interpolate(ab, size=size, mode="bilinear", align_corners=False)
        return ab / AB_SCALE


def load_zhang_eccv16(device: torch.device, pretrained: bool = True) -> ZhangColorizer:
    """The released ECCV16 model (weights downloaded once into the torch hub cache, about 123 MB, hash checked)."""
    net = ECCVGenerator()
    if pretrained:
        net.load_state_dict(torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu", check_hash=True,
                                                                  weights_only=True))  # tensors only, no code
    return ZhangColorizer(net).to(device).eval()
