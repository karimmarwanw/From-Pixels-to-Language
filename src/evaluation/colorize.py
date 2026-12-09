"""Run a trained colorizer on one image file (`cli predict --task colorization`).

The image goes through the same eval transform as validation (resize + center crop), is converted
to Lab, and only L is given to the model. The predicted ab is joined with the input L and turned
back into RGB. If the file is a color photo, the figure also shows the original for comparison
(and its PSNR); if it is already grayscale, there is nothing to compare with.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.color_dataset import color_eval_transform  # noqa: E402
from src.data.image_stats import is_grayscale  # noqa: E402
from src.data.lab import lab_to_rgb, rgb_to_lab  # noqa: E402
from src.training.run import load_colorizer  # noqa: E402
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
