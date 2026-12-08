"""Quick tests for the colorization dataset (src/data/color_dataset.py), no download."""

import json

import torch
from datasets import Dataset, Features, Image
from PIL import Image as PILImage

from src.data.color_dataset import (
    CUBColorization,
    build_colorization_loaders,
    build_colorization_test_loader,
    color_eval_transform,
    color_train_transform,
)
from src.data.lab import lab_to_rgb
from src.utils.config import DataConfig

RED = (220, 30, 40)


def fake_hf(colors: list[tuple[int, int, int] | int]) -> Dataset:
    """One 300x200 image per entry: an (R, G, B) color, or an int for a grayscale ('L') image."""
    images = [PILImage.new("L", (300, 200), c) if isinstance(c, int) else PILImage.new("RGB", (300, 200), c)
              for c in colors]
    return Dataset.from_dict({"image": images}, features=Features({"image": Image()}))


def test_item_is_lab_pair_with_contract_shapes_and_ranges():
    ds = CUBColorization(fake_hf([RED]), [0], color_eval_transform(DataConfig()))
    L, ab = ds[0]
    assert L.shape == (1, 224, 224) and ab.shape == (2, 224, 224)
    assert L.min() >= -1 and L.max() <= 1 and ab.abs().max() <= 1
    assert ab[0].mean() > 0.3  # red photo -> clearly positive a (green - / red +)


def test_target_keeps_true_colors_no_normalization():
    L, ab = CUBColorization(fake_hf([RED]), [0], color_eval_transform(DataConfig()))[0]
    rgb = lab_to_rgb(L, ab)  # rebuilding the photo gives back the original red
    expected = torch.tensor(RED, dtype=torch.float32).view(3, 1, 1) / 255
    assert (rgb - expected).abs().max() < 0.01


def test_train_transform_adds_no_color_to_a_gray_photo():
    torch.manual_seed(0)
    ds = CUBColorization(fake_hf([(120, 120, 120)]), [0], color_train_transform(DataConfig(rotation_deg=30)))
    for _ in range(5):  # random crops/flips/rotations: no jitter, and rotation corners are neutral gray
        _, ab = ds[0]
        assert ab.abs().max() < 0.01


def test_loaders_follow_the_split_and_drop_gray_rows(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_indices": [0, 1, 2, 3], "val_indices": [4, 5]}))
    cfg = DataConfig(split_path=str(split), gray_rows=[1, 5], batch_size=2, num_workers=0)
    train, val = build_colorization_loaders(cfg, seed=0, hf_train=fake_hf([RED] * 6))
    assert train.dataset.indices == [0, 2, 3] and val.dataset.indices == [4]
    L, ab = next(iter(train))
    assert L.shape == (2, 1, 224, 224) and ab.shape == (2, 2, 224, 224)


def test_test_loader_skips_grayscale_images():
    hf = fake_hf([RED, 128, (90, 91, 92), (30, 120, 200)])  # 'L' image and a near-gray RGB image
    cfg = DataConfig(batch_size=4, num_workers=0)
    loader = build_colorization_test_loader(cfg, seed=0, hf_test=hf)
    assert loader.dataset.indices == [0, 3]
