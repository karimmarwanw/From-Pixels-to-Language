"""Run a trained captioner (`cli predict --task caption`).

    caption_image:        one image file -> one caption (beam search with 3 beams by default; beam_size=1 is greedy)
    caption_val_samples:  the first n val images -> generated caption next to 3 of the human captions,
                          saved to a text file (to judge the captions by eye)
    evaluate_captioner:   caption EVERY image of val or test once, score BLEU-1..4 and ROUGE-L against all
                          references (src/evaluation/caption_metrics.py), save the captions + the scores
                          (`cli evaluate --task caption`)

Images go through the same eval transform as validation (resize + center crop + ImageNet normalization).
"""

import json
import logging
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset as HFDataset
from PIL import Image

from src.data.caption_dataset import build_caption_loaders, build_caption_test_loader
from src.data.datasets import eval_transform
from src.data.loading import load_cub_split
from src.evaluation.caption_metrics import caption_scores, rouge_l_per_image
from src.training.run import load_captioner
from src.utils.device import get_device

logger = logging.getLogger(__name__)


@torch.no_grad()
def caption_image(ckpt_path: str | Path, image_path: str | Path, max_len: int = 40, beam_size: int = 3,
                  device_name: str = "auto") -> str:
    """Caption one image file. Any mode works (gray, RGBA, ...): it is converted to RGB first."""
    device = get_device(device_name)
    model, cfg, vocab = load_captioner(ckpt_path, device)
    img = Image.open(image_path).convert("RGB")
    x = eval_transform(cfg.data)(img).unsqueeze(0).to(device)  # (1, 3, S, S)
    method = "beam" if beam_size > 1 else "greedy"             # beam size 1 is the same as greedy
    return vocab.decode(model.generate(x, max_len, method, beam_size)[0])  # word ids -> "this bird has ..."


@torch.no_grad()
def caption_val_samples(ckpt_path: str | Path, n: int = 10, out_path: str | Path = "outputs/captions/val_samples.txt",
                        beam_size: int = 3, device_name: str = "auto", hf_train: HFDataset | None = None) -> Path:
    """Generated vs reference captions for the first n val images, written to out_path (and returned)."""
    device = get_device(device_name)
    model, cfg, vocab = load_captioner(ckpt_path, device)
    _, val_loader = build_caption_loaders(cfg.data, vocab, cfg.seed, hf_train=hf_train)

    method = "beam" if beam_size > 1 else "greedy"
    lines, k = [], 0  # k = how many images are done
    for batch in val_loader:
        for ids, refs in zip(model.generate(batch["images"].to(device), method=method, beam_size=beam_size),
                             batch["refs"]):
            k += 1
            lines.append(f"[{k}] generated:   {vocab.decode(ids)}")
            for j, ref in enumerate(refs[:3]):  # 3 of the image's 7-10 human captions
                lines.append(f"    reference {j + 1}: {ref}")
            lines.append("")
            if k == n:
                break
        if k == n:
            break

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


@torch.no_grad()
def evaluate_captioner(ckpt_path: str | Path, split: str = "val", beam_size: int = 3, max_len: int = 40,
                       out_dir: str | Path = "outputs/predictions",
                       figures_dir: str | Path = "outputs/figures/captioning", device_name: str = "auto",
                       hf_data: HFDataset | None = None) -> dict:
    """Caption every image of `split` ("val" or "test") once and score the captions against ALL references.

    Writes:
        <out_dir>/<run>_<split>_captions.json       one entry per image: row, file_name, generated, refs, rougeL
        <figures_dir>/<run>_<split>_summary.csv     bleu1..bleu4, rougeL, unique_captions, exact_match, n, beam_size
    The run name is the checkpoint's folder name, as for classification. Returns the summary as a dict
    (+ "captions_file", "summary_file").
    The test split is for FINAL numbers only: never pick models or settings by test results.
    hf_data: the HF split to use instead of downloading it (tests).
    """
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    device = get_device(device_name)
    model, cfg, vocab = load_captioner(ckpt_path, device)
    cfg.data.limit = None  # always evaluate on the full split
    pin = device.type == "cuda"
    if split == "val":
        hf = hf_data if hf_data is not None else load_cub_split(cfg.data.train_name, "train", cfg.data.cache_dir)
        _, loader = build_caption_loaders(cfg.data, vocab, cfg.seed, pin_memory=pin, hf_train=hf)
    else:
        logger.warning("Evaluating on the TEST set: final evaluation only, not for model selection.")
        hf = hf_data if hf_data is not None else load_cub_split(cfg.data.test_name, "test", cfg.data.cache_dir)
        loader = build_caption_test_loader(cfg.data, vocab, cfg.seed, pin_memory=pin, hf_test=hf)

    method = "beam" if beam_size > 1 else "greedy"  # beam size 1 is the same as greedy
    hyps, refs = [], []
    for batch in loader:  # not shuffled: the k-th caption belongs to row loader.dataset.indices[k]
        ids = model.generate(batch["images"].to(device), max_len, method, beam_size)
        hyps += [vocab.decode(c) for c in ids]
        refs += batch["refs"]
        logger.info("Captioned %d / %d images", len(hyps), len(loader.dataset))

    rows = loader.dataset.indices
    names = hf["file_name"] if "file_name" in hf.column_names else [None] * len(hf)
    summary = {**caption_scores(hyps, refs), "n": len(hyps), "beam_size": beam_size}
    per_image = [{"row": r, "file_name": names[r], "generated": h, "refs": rs, "rougeL": score}
                 for r, h, rs, score in zip(rows, hyps, refs, rouge_l_per_image(hyps, refs))]

    run_dir = Path(ckpt_path).parent.name
    suffix = "" if beam_size == 3 else f"_beam{beam_size}"  # beam 3 = the final setting, no suffix
    captions_file = Path(out_dir) / f"{run_dir}_{split}{suffix}_captions.json"
    summary_file = Path(figures_dir) / f"{run_dir}_{split}{suffix}_summary.csv"
    captions_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    captions_file.write_text(json.dumps({"split": split, "beam_size": beam_size, "summary": summary,
                                         "images": per_image}, indent=1), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(summary_file, index=False)
    return {**summary, "captions_file": str(captions_file), "summary_file": str(summary_file)}
