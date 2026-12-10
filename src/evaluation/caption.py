"""Run a trained captioner (`cli predict --task caption`).

    caption_image:        one image file -> one caption (beam search with 3 beams by default; beam_size=1 is greedy)
    caption_val_samples:  the first n val images -> generated caption next to 3 of the human captions,
                          saved to a text file (to judge the captions by eye; BLEU/ROUGE-L are Karim's)

Images go through the same eval transform as validation (resize + center crop + ImageNet normalization).
"""

from pathlib import Path

import torch
from datasets import Dataset as HFDataset
from PIL import Image

from src.data.caption_dataset import build_caption_loaders
from src.data.datasets import eval_transform
from src.training.run import load_captioner
from src.utils.device import get_device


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
