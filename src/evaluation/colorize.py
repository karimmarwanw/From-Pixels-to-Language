"""Run a trained colorizer: on one image file (`cli predict --task colorization`), or on a whole split
(`cli evaluate --task colorization`, evaluate_colorizer below).

What the evaluation metrics measure (for the report), all on RGB in [0, 1], per image, then averaged:
    PSNR       Peak signal-to-noise ratio, 10 * log10(1 / MSE) in dB. Higher is better; +3 dB = half the
               squared error. Very sensitive to big color errors on large areas.
    MAE        Mean absolute error per pixel and channel. 0.04 = off by 4% of the brightness range on average.
    gray PSNR  PSNR of the "no color" guess (the gray photo, ab = 0). The model only adds value above this:
               most pixels of a bird photo are not very colorful, so gray already scores well.

The image goes through the same eval transform as validation (resize + center crop), is converted
to Lab, and only L is given to the model. The predicted ab is joined with the input L and turned
back into RGB. If the file is a color photo, the figure also shows the original for comparison
(and its PSNR); if it is already grayscale, there is nothing to compare with.
"""

import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset as HFDataset  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.color_dataset import (  # noqa: E402
    build_colorization_loaders,
    build_colorization_test_loader,
    color_eval_transform,
)
from src.data.image_stats import is_grayscale  # noqa: E402
from src.data.lab import lab_to_rgb, rgb_to_lab  # noqa: E402
from src.data.loading import load_cub_split  # noqa: E402
from src.training.run import load_colorizer  # noqa: E402
from src.utils.config import DataConfig  # noqa: E402
from src.utils.device import get_device  # noqa: E402

logger = logging.getLogger(__name__)


@torch.no_grad()
def colorize_image(ckpt_path: str | Path, image_path: str | Path, out_dir: str | Path = "outputs/figures/colorization",
                   device_name: str = "auto") -> dict:
    """Colorize one image. Saves <stem>_colorized.png and <stem>_comparison.png in out_dir.

    Returns: {"colorized": path, "figure": path, "psnr": float or None (None for a grayscale input)}.
    """
    device = get_device(device_name)
    model, cfg = load_colorizer(ckpt_path, device)
    img = Image.open(image_path).convert("RGB")
    has_color = not is_grayscale(img, cfg.data.gray_tolerance)

    rgb = color_eval_transform(cfg.data)(img).unsqueeze(0).to(device)  # (1, 3, S, S) in [0, 1]
    L, ab = rgb_to_lab(rgb)                                           # (1, 1, S, S), (1, 2, S, S)
    ab_pred = model(L).float()                                        # (1, 2, S, S)
    colorized = lab_to_rgb(L, ab_pred)[0]                             # (3, S, S)
    gray = lab_to_rgb(L, torch.zeros_like(ab))[0]

    psnr = None
    if has_color:
        mse = ((colorized - rgb[0]) ** 2).mean().clamp(min=1e-10)
        psnr = (10 * torch.log10(1.0 / mse)).item()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem
    to_np = lambda t: t.permute(1, 2, 0).cpu().numpy()  # noqa: E731  (3, S, S) -> (S, S, 3)
    colorized_path = out / f"{stem}_colorized.png"
    plt.imsave(colorized_path, to_np(colorized))

    panels = [("Input (grayscale L)", gray), ("Colorized" + (f"  (PSNR {psnr:.2f} dB)" if psnr else ""), colorized)]
    if has_color:
        panels.append(("Original (ground truth)", rgb[0]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.4))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(to_np(im))
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{Path(image_path).name}: {cfg.run_name}")
    fig.tight_layout()
    figure_path = out / f"{stem}_comparison.png"
    fig.savefig(figure_path, dpi=120)
    plt.close(fig)
    return {"colorized": str(colorized_path), "figure": str(figure_path), "psnr": psnr}


def psnr_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """RGB (B, 3, H, W) in [0, 1] -> (B,) PSNR in dB, one value per image (same formula as training's psnr_rgb)."""
    mse = ((pred.float() - target.float()) ** 2).flatten(1).mean(dim=1).clamp(min=1e-10)
    return 10 * torch.log10(1.0 / mse)


def mae_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """RGB (B, 3, H, W) in [0, 1] -> (B,) mean absolute error per image."""
    return (pred.float() - target.float()).abs().flatten(1).mean(dim=1)


def _to_uint8(rgb: torch.Tensor) -> np.ndarray:
    """(B, 3, H, W) in [0, 1] -> (B, H, W, 3) uint8, small enough to keep a few dozen images in memory."""
    return (rgb.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def evaluate_colorizer(ckpt_path: str | Path | None, split: str = "val", n_samples: int = 16, n_extremes: int = 4,
                       out_dir: str | Path = "outputs/predictions",
                       figures_dir: str | Path = "outputs/figures/colorization", device_name: str = "auto",
                       hf_data: HFDataset | None = None, model: torch.nn.Module | None = None,
                       run_name: str | None = None) -> dict:
    """Colorize every image of `split` ("val" or "test") once; PSNR, MAE and gray PSNR per image.

    Grayscale photos are left out by the loaders (no colors to compare with).
    Writes:
        <out_dir>/<run>_<split>_colorization.csv       row, psnr, mae, psnr_gray (one line per image)
        <out_dir>/<run>_<split>_colorization_samples.npz  gray / colorized / truth (N, H, W, 3) uint8 of
            n_samples seeded random images + the n_extremes best and worst by PSNR, for the grids (step 4),
            so the model never has to run on test again
        <figures_dir>/<run>_<split>_summary.csv         psnr, mae, psnr_gray, gain_db, n
    Returns the summary as a dict (+ the three file paths).
    The test split is for FINAL numbers only: never pick models or settings by test results.
    hf_data: the HF split to use instead of downloading it (tests).
    model + run_name: score this model instead of a checkpoint (an open-source baseline such as
        src/models/zhang_eccv16.py, called like ours: model(L) -> ab). It gets the same images as our model:
        the default DataConfig (224 center crop, same grayscale rule) and seed 42 for the sample images.
    """
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    device = get_device(device_name)
    if model is None:
        model, cfg = load_colorizer(ckpt_path, device)
        data_cfg, seed, run_dir = cfg.data, cfg.seed, Path(ckpt_path).parent.name
    else:
        if not run_name:
            raise ValueError("an external model needs a run_name for its output files")
        model = model.to(device).eval()
        data_cfg, seed, run_dir = DataConfig(), 42, run_name  # 42 = the seed of our colorization runs
    data_cfg.limit = None  # always evaluate on the full split
    pin = device.type == "cuda"
    if split == "val":
        hf = hf_data if hf_data is not None else load_cub_split(data_cfg.train_name, "train", data_cfg.cache_dir)
        _, loader = build_colorization_loaders(data_cfg, seed, pin_memory=pin, hf_train=hf)
    else:
        logger.warning("Evaluating on the TEST set: final evaluation only, not for model selection.")
        hf = hf_data if hf_data is not None else load_cub_split(data_cfg.test_name, "test", data_cfg.cache_dir)
        loader = build_colorization_test_loader(data_cfg, seed, pin_memory=pin, hf_test=hf)

    rows = loader.dataset.indices  # not shuffled: image k of the loop is HF row rows[k]
    rng = np.random.default_rng(seed)
    sample_pos = set(rng.choice(len(rows), size=min(n_samples, len(rows)), replace=False).tolist())

    psnr, mae, psnr_gray = [], [], []
    kept = {}  # position -> (gray, colorized, truth) uint8 images: the random sample + current best/worst
    for L, ab in loader:
        L, ab = L.to(device), ab.to(device)
        colorized = lab_to_rgb(L, model(L).float())                # (B, 3, H, W) in [0, 1]
        truth = lab_to_rgb(L, ab)
        gray = lab_to_rgb(L, torch.zeros_like(ab))
        start = len(psnr)
        psnr += psnr_per_image(colorized, truth).tolist()
        mae += mae_per_image(colorized, truth).tolist()
        psnr_gray += psnr_per_image(gray, truth).tolist()

        # Keep the images we may show: the random sample, and whatever is currently in the best/worst k.
        order = np.argsort(psnr)
        wanted = sample_pos | set(order[:n_extremes].tolist()) | set(order[-n_extremes:].tolist())
        g, c, t = _to_uint8(gray), _to_uint8(colorized), _to_uint8(truth)
        for j in range(L.shape[0]):
            if start + j in wanted:
                kept[start + j] = (g[j], c[j], t[j])
        kept = {k: v for k, v in kept.items() if k in wanted}  # drop images that left the best/worst k
        logger.info("Colorized %d / %d images", len(psnr), len(rows))

    out, figs = Path(out_dir), Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    per_image = pd.DataFrame({"row": rows, "psnr": psnr, "mae": mae, "psnr_gray": psnr_gray})
    per_image_file = out / f"{run_dir}_{split}_colorization.csv"
    per_image.to_csv(per_image_file, index=False)

    order = np.argsort(psnr)
    groups = ([("sample", k) for k in sorted(sample_pos)] + [("best", int(k)) for k in order[::-1][:n_extremes]]
              + [("worst", int(k)) for k in order[:n_extremes]])
    samples_file = out / f"{run_dir}_{split}_colorization_samples.npz"
    np.savez_compressed(
        samples_file,
        group=np.array([grp for grp, _ in groups]), row=np.array([rows[k] for _, k in groups]),
        psnr=np.array([psnr[k] for _, k in groups]),
        gray=np.stack([kept[k][0] for _, k in groups]), colorized=np.stack([kept[k][1] for _, k in groups]),
        truth=np.stack([kept[k][2] for _, k in groups]),
    )

    summary = {"psnr": float(np.mean(psnr)), "mae": float(np.mean(mae)), "psnr_gray": float(np.mean(psnr_gray)),
               "n": len(psnr)}
    summary["gain_db"] = summary["psnr"] - summary["psnr_gray"]
    summary_file = figs / f"{run_dir}_{split}_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_file, index=False)
    return {**summary, "per_image_file": str(per_image_file), "samples_file": str(samples_file),
            "summary_file": str(summary_file)}
