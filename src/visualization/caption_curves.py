"""Captioning training curves from history.csv (`cli curves --task caption`).

One figure per run: train vs val loss (left) and train vs val token accuracy (right), with the
best epoch marked. The final captioning model is the epoch with the LOWEST val loss (never test).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from src.visualization.eda import COLOR_1, COLOR_2, INK, INK_SECONDARY, _save


def plot_caption_curves(history: pd.DataFrame, label: str, out_path: str | Path) -> Path:
    """Left: train vs val cross-entropy. Right: train vs val token accuracy (%). Best val loss epoch marked."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4.2))
    e = history["epoch"]
    best = history["val_loss"].idxmin()  # row of the best epoch (the one saved as best.pt)
    be = int(history.loc[best, "epoch"])
    for ax, col, scale in ((ax_loss, "loss", 1), (ax_acc, "token_acc", 100)):
        ax.plot(e, history[f"train_{col}"] * scale, color=COLOR_1, lw=2, marker="o", ms=4, label="Train")
        ax.plot(e, history[f"val_{col}"] * scale, color=COLOR_2, lw=2, marker="s", ms=4, label="Val")
        ax.axvline(be, color=INK_SECONDARY, ls="--", lw=1)  # best epoch
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y")
    ax_loss.set_ylabel("Loss (cross-entropy on the next word)")
    ax_acc.set_ylabel("Token accuracy (% of next words right)")
    ax_loss.annotate(f"best val loss {history.loc[best, 'val_loss']:.3f} (epoch {be})",
                     (be, history.loc[best, "val_loss"]), xytext=(0, 12), textcoords="offset points",
                     ha="center", fontsize=8.5, color=INK, bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"})
    ax_loss.legend(loc="upper right")
    ax_acc.legend(loc="lower right")
    fig.suptitle(f"Captioning training curves: {label}", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, -0.02, "Teacher forcing: the model always sees the true previous word. Padding is not counted.",
             fontsize=8.5, color=INK_SECONDARY)
    fig.tight_layout()
    return _save(fig, out_path)
