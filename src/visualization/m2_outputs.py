"""Milestone 2 output figures (`cli figures`), built ONLY from files that `cli evaluate` saved: no model runs here,
so making the test-set figures never runs the test set a second time.

Colorization (from <run>_<split>_colorization.csv and <run>_<split>_colorization_samples.npz):
    <run>_<split>_grid.png          random images: gray input | colorized | ground truth, with PSNR
    <run>_<split>_best_worst.png    the highest- and lowest-PSNR images, same layout
    <run>_<split>_gain_hist.png     per image: PSNR of the model minus PSNR of the gray guess (dB)
Captioning (from <run>_<split>[_beam1]_captions.json + the cached HF images, looked up by row):
    <run>_<split>_captions.png      random images: generated caption (beam 3) + 2 human captions
    <run>_<split>_beam_vs_greedy.png  the same images: beam 3 caption next to the greedy caption
"""

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.visualization.eda import COLOR_1, COLOR_2, INK, INK_SECONDARY, _save

# ---------------------------------------------------------------- colorization

def plot_color_rows(gray: np.ndarray, colorized: np.ndarray, truth: np.ndarray, labels: list[str], title: str,
                    out_path: str | Path) -> Path:
    """One row per image: gray input | colorized | ground truth. Images are (N, H, W, 3) uint8."""
    n = len(gray)
    fig, axes = plt.subplots(n, 3, figsize=(7.2, 2.45 * n), squeeze=False)
    for i in range(n):
        for j, (im, head) in enumerate([(gray[i], "Input (grayscale)"), (colorized[i], "Colorized (model)"),
                                        (truth[i], "Ground truth")]):
            ax = axes[i, j]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(head, fontsize=10, color=INK)
        axes[i, 1].set_xlabel(labels[i], fontsize=8.5, color=INK_SECONDARY)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))  # leave room for the title
    return _save(fig, out_path)


def plot_gain_histogram(per_image: pd.DataFrame, title: str, out_path: str | Path) -> Path:
    """Histogram of per-image PSNR gain over the gray guess (dB); the share of images made worse is printed."""
    gain = per_image["psnr"] - per_image["psnr_gray"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(gain, bins=40, color=COLOR_1, edgecolor="white")
    ax.axvline(0, color=COLOR_2, lw=1.5, ls="--", label=f"0 dB: no better than gray ({(gain < 0).mean():.1%} below)")
    ax.axvline(gain.mean(), color=INK, lw=1.5, label=f"mean gain {gain.mean():+.2f} dB")
    ax.set_xlabel("PSNR of the model minus PSNR of the gray guess, per image (dB)")
    ax.set_ylabel("Number of images")
    ax.set_title(title, loc="left", color=INK)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out_path)


def colorization_figures(run: str, split: str, pred_dir: str | Path = "outputs/predictions",
                         out_dir: str | Path = "outputs/figures/colorization", n_grid: int = 8) -> list[Path]:
    """The 3 colorization figures of one evaluated run and split."""
    pred_dir, out_dir = Path(pred_dir), Path(out_dir)
    per_image = pd.read_csv(pred_dir / f"{run}_{split}_colorization.csv")
    s = np.load(pred_dir / f"{run}_{split}_colorization_samples.npz")
    group = s["group"]

    def rows(mask: np.ndarray) -> tuple:
        idx = np.flatnonzero(mask)
        labels = [f"row {r}  PSNR {p:.2f} dB" for r, p in zip(s["row"][idx], s["psnr"][idx])]
        return s["gray"][idx], s["colorized"][idx], s["truth"][idx], labels

    sample = rows(group == "sample")
    sample = tuple(x[:n_grid] for x in sample)
    extremes = rows((group == "best") | (group == "worst"))
    return [
        plot_color_rows(*sample, f"Colorization, {split}: random images ({run})", out_dir / f"{run}_{split}_grid.png"),
        plot_color_rows(*extremes, f"Colorization, {split}: best (top) and worst (bottom) PSNR ({run})",
                        out_dir / f"{run}_{split}_best_worst.png"),
        plot_gain_histogram(per_image, f"Colorization, {split}: gain over the gray guess ({len(per_image)} images)",
                            out_dir / f"{run}_{split}_gain_hist.png"),
    ]


# ---------------------------------------------------------------- captioning

def _wrap(text: str, width: int = 46) -> str:
    return "\n".join(textwrap.wrap(text, width))


def plot_caption_rows(images: list[Image.Image], texts: list[list[tuple[str, str]]], title: str,
                      out_path: str | Path) -> Path:
    """One row per image: the photo, then labeled caption lines, e.g. [("Generated", "..."), ("Human 1", "...")]."""
    n = len(images)
    fig, axes = plt.subplots(n, 2, figsize=(9, 2.3 * n), squeeze=False, gridspec_kw={"width_ratios": [1, 2.4]})
    for i, (img, lines) in enumerate(zip(images, texts)):
        axes[i, 0].imshow(img)
        axes[i, 0].axis("off")
        ax = axes[i, 1]
        ax.axis("off")
        y = 0.95
        for k, (label, text) in enumerate(lines):
            wrapped = _wrap(text)
            ax.text(0, y, f"{label}:", fontsize=8.5, color=COLOR_2 if k == 0 else INK_SECONDARY, weight="bold",
                    va="top", transform=ax.transAxes)
            ax.text(0.15, y, wrapped, fontsize=8.5, color=INK, va="top", transform=ax.transAxes)
            y -= 0.12 * (wrapped.count("\n") + 1) + 0.06
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))  # leave room for the title
    return _save(fig, out_path)


def caption_figures(run: str, split: str, hf_images, pred_dir: str | Path = "outputs/predictions",
                    out_dir: str | Path = "outputs/figures/captioning", n_grid: int = 6, seed: int = 42) -> list[Path]:
    """The caption figures of one evaluated run and split.

    hf_images: the HF split the rows refer to (val -> the official train split, test -> the test split);
    only its "image" column is read. The beam vs greedy figure is made only if the greedy file exists.
    """
    pred_dir, out_dir = Path(pred_dir), Path(out_dir)
    beam = json.loads((pred_dir / f"{run}_{split}_captions.json").read_text(encoding="utf-8"))["images"]
    pick = np.random.default_rng(seed).choice(len(beam), size=min(n_grid, len(beam)), replace=False)
    chosen = [beam[i] for i in sorted(pick)]
    images = [hf_images[int(c["row"])]["image"].convert("RGB") for c in chosen]

    texts = [[("Generated", c["generated"])] + [(f"Human {k + 1}", r) for k, r in enumerate(c["refs"][:2])]
             for c in chosen]
    paths = [plot_caption_rows(images, texts, f"Captioning, {split}: generated (beam 3) vs human captions ({run})",
                               out_dir / f"{run}_{split}_captions.png")]

    greedy_file = pred_dir / f"{run}_{split}_beam1_captions.json"
    if greedy_file.exists():
        greedy = {g["row"]: g["generated"] for g in json.loads(greedy_file.read_text(encoding="utf-8"))["images"]}
        texts = [[("Beam 3", c["generated"]), ("Greedy", greedy[c["row"]]), ("Human 1", c["refs"][0])]
                 for c in chosen]
        paths.append(plot_caption_rows(images, texts, f"Captioning, {split}: beam search 3 vs greedy ({run})",
                                       out_dir / f"{run}_{split}_beam_vs_greedy.png"))
    return paths
