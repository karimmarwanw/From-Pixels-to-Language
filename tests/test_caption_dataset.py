"""Quick tests for the captioning dataset and collate (src/data/caption_dataset.py), no download."""

import json

import torch
from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage

from src.data.caption_dataset import (
    CUBCaptions,
    build_caption_loaders,
    build_caption_test_loader,
    caption_collate,
)
from src.data.datasets import eval_transform
from src.data.vocab import Vocab
from src.utils.config import DataConfig

CAPTIONS = [
    ["a red bird", "a small red bird with black wings"],
    ["a blue bird", "blue bird", "this bird is blue"],
    ["a bird"],
    [],  # every caption removed by cleaning
]
VOCAB = Vocab.build([c for caps in CAPTIONS for c in caps], min_freq=1)


def fake_hf(n: int = 4, descriptions: list[str] | None = None) -> Dataset:
    features = Features({"image": Image(), "description": Value("string")})
    return Dataset.from_dict(
        {"image": [PILImage.new("RGB", (300, 200), 100) for _ in range(n)],
         "description": descriptions or ["a bird.\n"] * n},
        features=features,
    )


def test_train_item_uses_one_of_the_image_captions():
    ds = CUBCaptions(fake_hf(), [0, 1], CAPTIONS, VOCAB, eval_transform(DataConfig()), train=True)
    seen = {VOCAB.decode(ds[0]["tokens"]) for _ in range(30)}
    assert seen <= set(CAPTIONS[0]) and len(seen) == 2  # random choice, both captions show up
    assert "refs" not in ds[0]
    assert ds[0]["image"].shape == (3, 224, 224)


def test_eval_item_has_first_caption_and_all_refs():
    ds = CUBCaptions(fake_hf(), [1], CAPTIONS, VOCAB, eval_transform(DataConfig()), train=False)
    item = ds[0]
    assert VOCAB.decode(item["tokens"]) == "a blue bird"
    assert item["refs"] == CAPTIONS[1]  # all of them, even when fewer than 10


def test_images_without_captions_are_skipped():
    ds = CUBCaptions(fake_hf(), [0, 3, 2], CAPTIONS, VOCAB, eval_transform(DataConfig()), train=False)
    assert ds.indices == [0, 2]


def test_collate_pads_with_pad_id_and_keeps_lengths():
    items = [{"image": torch.zeros(3, 8, 8), "tokens": torch.tensor(VOCAB.encode(c)), "refs": [c]}
             for c in ["a bird", "a small red bird with black wings"]]
    batch = caption_collate(items, pad_id=VOCAB.pad_id)
    assert batch["images"].shape == (2, 3, 8, 8)
    assert batch["tokens"].shape == (2, 9) and batch["tokens"].dtype == torch.long  # 7 words + bos + eos
    assert batch["lengths"].tolist() == [4, 9]
    assert (batch["tokens"][0, 4:] == VOCAB.pad_id).all()
    assert batch["refs"] == [["a bird"], ["a small red bird with black wings"]]


def test_loaders_follow_the_split(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_indices": [0, 1], "val_indices": [2, 3]}))
    caps = tmp_path / "captions.json"
    caps.write_text(json.dumps({"captions": CAPTIONS}))
    cfg = DataConfig(split_path=str(split), captions_path=str(caps), batch_size=2, num_workers=0)
    train, val = build_caption_loaders(cfg, VOCAB, seed=0, hf_train=fake_hf())
    batch = next(iter(train))
    assert batch["images"].shape == (2, 3, 224, 224) and "refs" not in batch
    assert len(val.dataset) == 1  # row 3 has no caption
    assert next(iter(val))["refs"] == [CAPTIONS[2]]


def test_test_loader_cleans_captions_like_step_9():
    hf = fake_hf(2, ["This bird is RED.\nA red bird!\na\n", "Blue bird.\n"])
    cfg = DataConfig(batch_size=2, num_workers=0)
    batch = next(iter(build_caption_test_loader(cfg, VOCAB, seed=0, hf_test=hf)))
    assert batch["refs"] == [["this bird is red", "a red bird"], ["blue bird"]]  # "a" dropped (< 2 words)
