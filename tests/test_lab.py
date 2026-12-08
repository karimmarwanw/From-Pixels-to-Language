"""Quick checks for the RGB <-> Lab helpers (src/data/lab.py)."""

import torch

from src.data.lab import AB_SCALE, L_SCALE, L_SHIFT, lab_to_rgb, rgb_to_lab


def unscaled(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Lab in its usual units: L in [0, 100], a and b in about [-110, 110]."""
    L, ab = rgb_to_lab(img)
    return (L + L_SHIFT) * L_SCALE, ab * AB_SCALE


def solid(r: float, g: float, b: float) -> torch.Tensor:
    return torch.tensor([r, g, b]).view(3, 1, 1).expand(3, 4, 4).clone()


def test_shapes_and_scaled_ranges():
    img = torch.rand(2, 3, 16, 16)
    L, ab = rgb_to_lab(img)
    assert L.shape == (2, 1, 16, 16) and ab.shape == (2, 2, 16, 16)
    assert L.min() >= -1 and L.max() <= 1 and ab.abs().max() <= 1
    L1, ab1 = rgb_to_lab(img[0])  # also works on a single (3, H, W) image
    assert L1.shape == (1, 16, 16) and torch.allclose(L1, L[0], atol=1e-6)


def test_white_black_and_gray_have_no_color():
    for value, expected_L in [(1.0, 100.0), (0.0, 0.0)]:
        L, ab = unscaled(solid(value, value, value))
        assert torch.allclose(L, torch.full_like(L, expected_L), atol=1e-3)
        assert ab.abs().max() < 1e-3
    _, ab = unscaled(solid(0.4, 0.4, 0.4))
    assert ab.abs().max() < 1e-3  # any gray: a = b = 0


def test_pure_red_matches_reference_values():
    # Textbook CIELAB (D65) values for sRGB red: L 53.24, a 80.09, b 67.20
    L, ab = unscaled(solid(1.0, 0.0, 0.0))
    assert abs(L.mean().item() - 53.24) < 0.1
    assert abs(ab[0].mean().item() - 80.09) < 0.2
    assert abs(ab[1].mean().item() - 67.20) < 0.2


def test_round_trip_gives_back_the_image():
    img = torch.rand(4, 3, 32, 32)
    back = lab_to_rgb(*rgb_to_lab(img))
    assert back.shape == img.shape
    assert (back - img).abs().max() < 1e-4


def test_output_is_clipped_to_valid_rgb():
    L = torch.zeros(1, 1, 4, 4)
    ab = torch.ones(1, 2, 4, 4)  # extreme color a screen cannot show
    rgb = lab_to_rgb(L, ab)
    assert rgb.min() >= 0 and rgb.max() <= 1
