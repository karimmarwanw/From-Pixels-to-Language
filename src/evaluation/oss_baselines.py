"""Open-source baselines for the M2 benchmark, scored exactly like our own models.

Published CUB numbers use other splits or setups (see docs/benchmark.md), so for a same-split, same-metric
comparison we run released open-source models AS THEY ARE (no training, no fine-tuning on CUB) on the
official test set and score them with our own metric code.

Captioning (`cli evaluate --task caption --model blip-base`):
    BLIP (Li et al., "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language
    Understanding and Generation", ICML 2022), the captioning checkpoints Salesforce released on
    Hugging Face, trained on COCO captions. Each image gets one caption with beam search (3 beams, as ours).
    - Images go in whole, through BLIP's own processor (resize to 384x384 + its own normalization),
      not through our 224 center crop: each model gets the input it was trained on.
    - The generated caption is cleaned with the SAME steps as the human captions (lowercase, punctuation
      removed, typo map), so tokens match the references.
    - Scored with caption_scores (BLEU-1..4, ROUGE-L, variety) against all cleaned references.
    What to expect: BLIP writes COCO-style captions ("a small bird sitting on a branch"), while the CUB
    references describe body parts and colors ("this bird has a red crown and black wings"), so its overlap
    scores are far lower. The gap shows what training on CUB's own captions adds, not that BLIP is a weak model.

Outputs use the same file names and format as evaluate_captioner (run name = the model name), so
`cli figures --task caption --run blip-base --split test` draws its caption grid too.
"""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset as HFDataset
from PIL import Image

from src.data.captions import clean_caption, clean_description, load_typo_map
from src.data.loading import load_cub_split
from src.evaluation.caption_metrics import caption_scores, rouge_l_per_image
from src.utils.config import DataConfig
from src.utils.device import get_device

logger = logging.getLogger(__name__)

# name used on the command line and in output file names -> Hugging Face model id
OSS_CAPTIONERS = {
    "blip-base": "Salesforce/blip-image-captioning-base",
    "blip-large": "Salesforce/blip-image-captioning-large",
}

Captioner = Callable[[list[Image.Image]], list[str]]  # a batch of RGB images -> one raw caption each


def blip_captioner(hf_id: str, device: torch.device, beam_size: int = 3, max_len: int = 40) -> Captioner:
    """Load a BLIP captioning checkpoint (downloaded once into the Hugging Face cache) and wrap it."""
    from transformers import (  # only needed for the baselines
        BlipForConditionalGeneration,
        BlipProcessor,
    )

    processor = BlipProcessor.from_pretrained(hf_id)
    model = BlipForConditionalGeneration.from_pretrained(hf_id).to(device).eval()

    @torch.no_grad()
    def caption(images: list[Image.Image]) -> list[str]:
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)  # (B, 3, 384, 384)
        ids = model.generate(pixel_values=pixels, num_beams=beam_size, max_new_tokens=max_len)  # (B, L)
        return processor.batch_decode(ids, skip_special_tokens=True)

    return caption


def evaluate_oss_captioner(model_name: str, split: str = "test", beam_size: int = 3, max_len: int = 40,
                           batch_size: int = 16, out_dir: str | Path = "outputs/predictions",
                           figures_dir: str | Path = "outputs/figures/captioning", device_name: str = "auto",
                           data_cfg: DataConfig | None = None, hf_data: HFDataset | None = None,
                           captioner: Captioner | None = None) -> dict:
    """Caption every test image with an open-source model and score it like evaluate_captioner.

    Only the official test split: these models are not trained or tuned by us, so there is no model
    selection that a val split would protect. Writes
        <out_dir>/<model_name>_test_captions.json     row, file_name, generated, raw, refs, rougeL per image
        <figures_dir>/<model_name>_test_summary.csv   bleu1..bleu4, rougeL, unique_captions, exact_match, n, beam_size
    Returns the summary as a dict (+ "captions_file", "summary_file").
    hf_data / captioner: the test split and a captioning function to use instead of downloading them (tests).
    """
    if split != "test":
        raise ValueError("open-source baselines are scored on the official test split only")
    if captioner is None and model_name not in OSS_CAPTIONERS:
        raise ValueError(f"unknown model {model_name!r}, choose from {sorted(OSS_CAPTIONERS)}")
    cfg = data_cfg or DataConfig()
    if captioner is None:
        captioner = blip_captioner(OSS_CAPTIONERS[model_name], get_device(device_name), beam_size, max_len)
    logger.warning("Evaluating on the TEST set: final benchmark only.")
    hf = hf_data if hf_data is not None else load_cub_split(cfg.test_name, "test", cfg.cache_dir)

    typo_map = load_typo_map(cfg.typo_map_path)
    refs = [clean_description(d, typo_map, cfg.min_caption_words) for d in hf["description"]]  # as for ours
    raw: list[str] = []
    for start in range(0, len(hf), batch_size):
        images = [img.convert("RGB") for img in hf[start:start + batch_size]["image"]]
        raw += captioner(images)
        logger.info("Captioned %d / %d images", len(raw), len(hf))
    hyps = [clean_caption(c, typo_map) for c in raw]

    names = hf["file_name"] if "file_name" in hf.column_names else [None] * len(hf)
    summary = {**caption_scores(hyps, refs), "n": len(hyps), "beam_size": beam_size}
    per_image = [{"row": r, "file_name": names[r], "generated": h, "raw": c, "refs": rs, "rougeL": score}
                 for r, (h, c, rs, score) in enumerate(zip(hyps, raw, refs, rouge_l_per_image(hyps, refs)))]

    captions_file = Path(out_dir) / f"{model_name}_test_captions.json"
    summary_file = Path(figures_dir) / f"{model_name}_test_summary.csv"
    captions_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    captions_file.write_text(json.dumps({"split": "test", "model": model_name, "beam_size": beam_size,
                                         "summary": summary, "images": per_image}, indent=1), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(summary_file, index=False)
    return {**summary, "captions_file": str(captions_file), "summary_file": str(summary_file)}
