"""Colorization data (Milestone 2): grayscale input L and color target ab, built on the fly.

Pipeline: HF split -> rows from split.json (minus grayscale images) -> geometric transform
(no color change, no ImageNet normalization) -> RGB in [0, 1] -> rgb_to_lab (src/data/lab.py).

Each item is (L, ab):
    L   (1, H, W) in [-1, 1]  = L / 50 - 1     the model INPUT (the grayscale photo)
    ab  (2, H, W) in [-1, 1]  = ab / 110       the TARGET (the photo's real colors)
Batches (default collate): L (B, 1, H, W), ab (B, 2, H, W).

Why these choices:
- No brightness/contrast jitter: it would change the real colors the model must learn.
- No ImageNet normalization: Lab conversion needs the true RGB values in [0, 1].
- Rotation corners are filled with neutral gray (a = b = 0), so they add no fake color.
- Grayscale images are left out: their target has no color and would teach "birds are gray".
  Train set: the 5 rows found in EDA step 3 (all in the train part). Test set: never inspected,
  so each image is checked on load with the same rule (is_grayscale).

The official test set is only loaded by build_colorization_test_loader (final evaluation only).
"""

import logging
from collections.abc import Callable, Sequence

import torch
from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.data.datasets import _loader
from src.data.image_stats import is_grayscale
from src.data.lab import rgb_to_lab
from src.data.loading import load_cub_split
from src.data.split import load_split
from src.data.transforms import build_eval_transform, build_train_transform
from src.utils.config import DataConfig

logger = logging.getLogger(__name__)

NEUTRAL_GRAY = [0.5, 0.5, 0.5]  # rotation fill: a gray pixel has a = b = 0 (no color)


def color_train_transform(cfg: DataConfig) -> Callable:
    """Random crop, flip, small rotation; no color change. Output: RGB tensor (3, S, S) in [0, 1]."""
    geometric = build_train_transform(
        cfg.image_size, NEUTRAL_GRAY, [1.0, 1.0, 1.0], crop_scale=cfg.crop_scale, hflip_p=cfg.hflip_p,
        rotation_deg=cfg.rotation_deg, brightness=0, contrast=0, color_jitter=False, to_tensor=False,
    )
    return T.Compose([geometric, T.ToTensor()])  # ToTensor only: values stay true colors in [0, 1]


def color_eval_transform(cfg: DataConfig) -> Callable:
    """Resize + center crop. Output: RGB tensor (3, S, S) in [0, 1]."""
    fixed = build_eval_transform(cfg.image_size, cfg.resize_size, NEUTRAL_GRAY, [1.0, 1.0, 1.0], to_tensor=False)
    return T.Compose([fixed, T.ToTensor()])


class CUBColorization(Dataset):
    """Rows `indices` of a Hugging Face CUB split, returned as (L, ab) Lab pairs."""

    def __init__(self, hf_ds: HFDataset, indices: Sequence[int], transform: Callable) -> None:
        self.ds = hf_ds.select_columns(["image"])
        self.indices = [int(i) for i in indices]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = self.transform(self.ds[self.indices[i]]["image"])  # (3, S, S) in [0, 1]
        return rgb_to_lab(rgb)                                    # L (1, S, S), ab (2, S, S)


def drop_rows(indices: Sequence[int], rows: Sequence[int]) -> list[int]:
    """`indices` without `rows` (order kept)."""
    rows = set(rows)
    return [int(i) for i in indices if int(i) not in rows]


def build_colorization_loaders(
    cfg: DataConfig, seed: int, pin_memory: bool = False, hf_train: HFDataset | None = None
) -> tuple[DataLoader, DataLoader]:
    """Train and val (L, ab) loaders from the official train set and the committed split, grayscale rows removed."""
    hf_train = hf_train if hf_train is not None else load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    train_idx, val_idx = load_split(cfg.split_path)
    n_before = len(train_idx) + len(val_idx)
    train_idx, val_idx = drop_rows(train_idx, cfg.gray_rows), drop_rows(val_idx, cfg.gray_rows)
    logger.info("Colorization: left out %d grayscale images", n_before - len(train_idx) - len(val_idx))
    if cfg.limit:
        logger.warning("data.limit=%d: using a SUBSET (smoke test only, not for reported results)", cfg.limit)
        train_idx, val_idx = train_idx[: cfg.limit], val_idx[: cfg.limit]
    train_ds = CUBColorization(hf_train, train_idx, color_train_transform(cfg))
    val_ds = CUBColorization(hf_train, val_idx, color_eval_transform(cfg))
    logger.info("Colorization train: %d images, val: %d images", len(train_ds), len(val_ds))
    return (
        _loader(train_ds, cfg, shuffle=True, seed=seed, pin=pin_memory),
        _loader(val_ds, cfg, shuffle=False, seed=seed, pin=pin_memory),
    )


def build_colorization_test_loader(
    cfg: DataConfig, seed: int, pin_memory: bool = False, hf_test: HFDataset | None = None
) -> DataLoader:
    """Loader over the official TEST set, grayscale images skipped (same rule as EDA step 3). Final evaluation only."""
    hf_test = hf_test if hf_test is not None else load_cub_split(cfg.test_name, "test", cfg.cache_dir)
    images = hf_test.select_columns(["image"])
    gray = [i for i in range(len(images)) if is_grayscale(images[i]["image"], cfg.gray_tolerance)]
    if gray:
        logger.warning("Colorization test: skipping %d grayscale images: rows %s", len(gray), gray)
    test_ds = CUBColorization(hf_test, drop_rows(range(len(hf_test)), gray), color_eval_transform(cfg))
    return _loader(test_ds, cfg, shuffle=False, seed=seed, pin=pin_memory)
