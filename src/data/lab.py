"""RGB <-> CIELAB conversion for colorization (Milestone 2), in plain PyTorch.

Why Lab: L (lightness) IS the grayscale image, and a, b hold only the color
(a: green - / red +, b: blue - / yellow +). The model gets L and predicts ab; the final
image reuses the input L unchanged, so brightness is never predicted, only color.

Scaling (relay contract), so inputs and targets sit in about [-1, 1]:
    L in [0, 100]          -> L / 50 - 1
    a, b in about [-110, 110] -> ab / 110

Formulas: standard sRGB (D65) -> linear RGB -> XYZ -> Lab, and the exact inverse.
The white point is the row sums of the RGB->XYZ matrix, so any gray (R = G = B) gets
a = b = 0 exactly. Works on (3, H, W) or (B, 3, H, W), on CPU or GPU.
"""

import torch

L_SCALE, L_SHIFT = 50.0, 1.0  # L_scaled = L / 50 - 1
AB_SCALE = 110.0              # ab_scaled = ab / 110

# linear sRGB -> XYZ (D65), as used by scikit-image and most references
_RGB_TO_XYZ = torch.tensor([
    [0.412453, 0.357580, 0.180423],
    [0.212671, 0.715160, 0.072169],
    [0.019334, 0.119193, 0.950227],
])
_XYZ_TO_RGB = torch.linalg.inv(_RGB_TO_XYZ)
_WHITE = _RGB_TO_XYZ.sum(dim=1)  # XYZ of RGB white (1, 1, 1): (0.9505, 1.0, 1.0888)
_DELTA = 6 / 29               # CIELAB constant: where f(t) switches from cube root to a line


def _channels_first(m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 matrix to the channel axis (-3) of x: (..., 3, H, W)."""
    return torch.einsum("ij,...jhw->...ihw", m.to(x), x)


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp(min=0) + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(min=0)
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=1e-8) ** (1 / 2.4) - 0.055)


def _f(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > _DELTA**3, t.clamp(min=1e-8) ** (1 / 3), t / (3 * _DELTA**2) + 4 / 29)


def _f_inv(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > _DELTA, t**3, 3 * _DELTA**2 * (t - 4 / 29))


def rgb_to_lab(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RGB in [0, 1], (3, H, W) or (B, 3, H, W) -> (L, ab) scaled to about [-1, 1].

    Returns:
        L:  (1, H, W) or (B, 1, H, W), L / 50 - 1
        ab: (2, H, W) or (B, 2, H, W), ab / 110
    """
    xyz = _channels_first(_RGB_TO_XYZ, _srgb_to_linear(img))
    white = _WHITE.to(img).view(3, 1, 1)
    fx, fy, fz = _f(xyz / white).unbind(dim=-3)
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return (L / L_SCALE - L_SHIFT).unsqueeze(-3), torch.stack([a, b], dim=-3) / AB_SCALE


def lab_to_rgb(L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Scaled (L, ab) from rgb_to_lab (or a model's ab prediction) -> RGB in [0, 1].

    Args:
        L:  (1, H, W) or (B, 1, H, W), scaled as L / 50 - 1
        ab: (2, H, W) or (B, 2, H, W), scaled as ab / 110
    Returns:
        (3, H, W) or (B, 3, H, W). Colors a screen cannot show are clipped to [0, 1].
    """
    L = (L.squeeze(-3) + L_SHIFT) * L_SCALE
    a, b = (ab * AB_SCALE).unbind(dim=-3)
    fy = (L + 16) / 116
    f = torch.stack([fy + a / 500, fy, fy - b / 200], dim=-3)
    xyz = _f_inv(f) * _WHITE.to(L).view(3, 1, 1)
    return _linear_to_srgb(_channels_first(_XYZ_TO_RGB, xyz)).clamp(0, 1)
