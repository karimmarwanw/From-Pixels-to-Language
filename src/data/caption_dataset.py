"""Captioning data (Milestone 2): image + caption token ids, padded into batches.

Pipeline: HF split -> rows from split.json -> image transform (same as classification) +
one cleaned caption encoded with the Vocab (src/data/vocab.py).

- Train: each time an image is drawn, ONE of its captions is picked at random, so over the
  epochs the model sees all ~10 descriptions of every bird.
- Val/test: the first caption gives the loss; `refs` holds ALL cleaned captions of the image
  (7-10 of them, not always 10) for BLEU / ROUGE-L.

Batch (dict), from `caption_collate`:
    images   (B, 3, H, W) float
    tokens   (B, T) long, <bos> ... <eos>, padded with pad_id to the longest caption in the batch
    lengths  (B,) long, real length of each row of `tokens` (including <bos> and <eos>)
    refs     list of B lists of str (val/test only)

The official test set is only loaded by build_caption_test_loader (final evaluation only).
"""

import json
import logging
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import torch
from datasets import Dataset as HFDataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.data.captions import clean_description, load_typo_map
from src.data.datasets import _loader, eval_transform, train_transform
from src.data.loading import load_cub_split
from src.data.split import load_split
from src.data.vocab import Vocab
from src.utils.config import DataConfig

logger = logging.getLogger(__name__)


class CUBCaptions(Dataset):
    """Rows `indices` of a Hugging Face CUB split, returned as a dict: image, tokens (+ refs).

    Args:
        captions: captions[row] = list of cleaned captions of that row of `hf_ds`.
        train: True = random caption per draw; False = first caption + all refs.
    """

    def __init__(
        self,
        hf_ds: HFDataset,
        indices: Sequence[int],
        captions: Sequence[list[str]],
        vocab: Vocab,
        transform: Callable,
        train: bool,
    ) -> None:
        self.ds = hf_ds.select_columns(["image"])  # captions come from `captions`, already cleaned
        self.captions = captions
        empty = [int(i) for i in indices if not captions[int(i)]]
        if empty:
            logger.warning("Skipping %d images with no caption left after cleaning: rows %s", len(empty), empty)
        self.indices = [int(i) for i in indices if captions[int(i)]]
        self.vocab = vocab
        self.transform = transform
        self.train = train

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        row = self.indices[i]
        refs = self.captions[row]
        # torch's RNG, so the choice follows the same seeds as the augmentations (seed_worker)
        k = int(torch.randint(len(refs), (1,))) if self.train else 0
        item = {
            "image": self.transform(self.ds[row]["image"]),             # (3, H, W)
            "tokens": torch.tensor(self.vocab.encode(refs[k]), dtype=torch.long),  # (L,)
        }
        if not self.train:
            item["refs"] = list(refs)
        return item


def caption_collate(batch: list[dict], pad_id: int) -> dict:
    """Stack images, pad token sequences with `pad_id` to the longest one, keep their lengths."""
    seqs = [b["tokens"] for b in batch]
    out = {
        "images": torch.stack([b["image"] for b in batch]),                         # (B, 3, H, W)
        "tokens": pad_sequence(seqs, batch_first=True, padding_value=pad_id),       # (B, T)
        "lengths": torch.tensor([len(s) for s in seqs], dtype=torch.long),          # (B,)
    }
    if "refs" in batch[0]:
        out["refs"] = [b["refs"] for b in batch]
    return out


def load_train_captions(cfg: DataConfig) -> list[list[str]]:
    """Cleaned captions of the official train set (EDA step 9), indexed by HF row."""
    return json.loads(Path(cfg.captions_path).read_text(encoding="utf-8"))["captions"]


def build_caption_loaders(
    cfg: DataConfig, vocab: Vocab, seed: int, pin_memory: bool = False, hf_train: HFDataset | None = None
) -> tuple[DataLoader, DataLoader]:
    """Train and val caption loaders from the official train set and the committed split."""
    hf_train = hf_train if hf_train is not None else load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    captions = load_train_captions(cfg)
    train_idx, val_idx = load_split(cfg.split_path)
    if cfg.limit:
        logger.warning("data.limit=%d: using a SUBSET (smoke test only, not for reported results)", cfg.limit)
        train_idx, val_idx = train_idx[: cfg.limit], val_idx[: cfg.limit]
    collate = partial(caption_collate, pad_id=vocab.pad_id)
    train_ds = CUBCaptions(hf_train, train_idx, captions, vocab, train_transform(cfg), train=True)
    val_ds = CUBCaptions(hf_train, val_idx, captions, vocab, eval_transform(cfg), train=False)
    logger.info("Caption train: %d images, val: %d images, vocab: %d", len(train_ds), len(val_ds), len(vocab))
    return (
        _loader(train_ds, cfg, shuffle=True, seed=seed, pin=pin_memory, collate_fn=collate),
        _loader(val_ds, cfg, shuffle=False, seed=seed, pin=pin_memory, collate_fn=collate),
    )


def build_caption_test_loader(
    cfg: DataConfig, vocab: Vocab, seed: int, pin_memory: bool = False, hf_test: HFDataset | None = None
) -> DataLoader:
    """Loader over the official TEST set, captions cleaned exactly as in EDA step 9. Final evaluation only."""
    hf_test = hf_test if hf_test is not None else load_cub_split(cfg.test_name, "test", cfg.cache_dir)
    typo_map = load_typo_map(cfg.typo_map_path)
    captions = [clean_description(d, typo_map, cfg.min_caption_words) for d in hf_test["description"]]
    test_ds = CUBCaptions(hf_test, range(len(hf_test)), captions, vocab, eval_transform(cfg), train=False)
    collate = partial(caption_collate, pad_id=vocab.pad_id)
    return _loader(test_ds, cfg, shuffle=False, seed=seed, pin=pin_memory, collate_fn=collate)
