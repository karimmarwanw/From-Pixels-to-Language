"""Colorization training curves from history.csv (`cli curves --task colorization`).

    - one per run: train vs val L1 loss on ab, and val PSNR with the gray baseline, best epoch marked;
    - one comparison (frozen vs fine-tuned encoder): val PSNR per epoch of every run + the gray baseline;
    - a table: best val PSNR per run, its epoch, val MAE, the gray baseline and the training time.
The final colorization model is the run with the highest best val PSNR (never test).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from src.visualization.curves import SERIES
from src.visualization.eda import COLOR_1, COLOR_2, INK, INK_SECONDARY, _save


def best_psnr_epoch(history: pd.DataFrame) -> tuple[int, float]:
    """(epoch, val_psnr) of the best val PSNR; the first one on ties, as the Trainer picks it."""
    i = history["val_psnr"].idxmax()
    return int(history.loc[i, "epoch"]), float(history.loc[i, "val_psnr"])


def plot_color_run_curves(history: pd.DataFrame, label: str, out_path: str | Path) -> Path:
    """Left: train vs val L1 loss (ab). Right: val PSNR (dB) and the gray-guess baseline, best epoch marked."""
    fig, (ax_loss, ax_psnr) = plt.subplots(1, 2, figsize=(11, 4.2))
    e = history["epoch"]
    ax_loss.plot(e, history["train_loss"], color=COLOR_1, lw=2, marker="o", ms=4, label="Train")
    ax_loss.plot(e, history["val_loss"], color=COLOR_2, lw=2, marker="s", ms=4, label="Val")
    ax_loss.set_ylabel("L1 loss on ab (scaled, 1 = 110 Lab units)")
    ax_loss.legend(loc="upper right")
    ax_psnr.plot(e, history["val_psnr"], color=COLOR_2, lw=2, marker="s", ms=4, label="Val PSNR (model)")
    ax_psnr.plot(e, history["val_psnr_gray"], color=INK_SECONDARY, lw=1.5, ls="--", label="Gray guess (ab = 0)")
    ax_psnr.set_ylabel("Val PSNR, RGB (dB, higher is better)")
    be, bv = best_psnr_epoch(history)
    ax_psnr.scatter([be], [bv], s=70, color=COLOR_2, edgecolors=INK, linewidths=1.2, zorder=4)
    ax_psnr.annotate(f"best val {bv:.2f} dB (epoch {be})", (be, bv), xytext=(0, 12), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5, color=INK,
                     bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"})
    ax_psnr.legend(loc="lower right")
    for ax in (ax_loss, ax_psnr):
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y")
    fig.suptitle(f"Colorization training curves: {label}", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, -0.02, "Train: augmented crops. Val: resize + center crop. PSNR is measured on the RGB image.",
             fontsize=8.5, color=INK_SECONDARY)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_color_comparison(histories: dict[str, pd.DataFrame], out_path: str | Path) -> Path:
    """Val PSNR per epoch for every run, plus the gray baseline (the same for all runs: same val images)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    top = max(best_psnr_epoch(h)[1] for h in histories.values())
    for (label, h), (color, marker) in zip(histories.items(), SERIES):
        ax.plot(h["epoch"], h["val_psnr"], color=color, marker=marker, ms=4, lw=2, label=label)
        be, bv = best_psnr_epoch(h)
        above = bv == top  # best run labelled above its point, the others below, so close values don't overlap
        ax.annotate(f"{bv:.2f} dB", (be, bv), xytext=(0, 8 if above else -10), textcoords="offset points",
                    ha="center", va="bottom" if above else "top", fontsize=8.5, color=color)
    first = next(iter(histories.values()))
    ax.axhline(first["val_psnr_gray"].iloc[0], color=INK_SECONDARY, ls="--", lw=1.5, label="Gray guess (ab = 0)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val PSNR, RGB (dB)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y")
    ax.legend(loc="center right")  # lower right would cover the gray-guess line
    ax.set_title("Colorization: val PSNR per epoch", loc="left", color=INK)
    fig.tight_layout()
    return _save(fig, out_path)


def color_comparison_table(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per run at its best val PSNR epoch, best run first."""
    rows = []
    for label, h in histories.items():
        i = h["val_psnr"].idxmax()
        rows.append({"run": label, "best_val_psnr": h.loc[i, "val_psnr"], "best_epoch": int(h.loc[i, "epoch"]),
                     "val_mae": h.loc[i, "val_mae"], "gray_baseline_psnr": h.loc[i, "val_psnr_gray"],
                     "gain_over_gray_db": h.loc[i, "val_psnr"] - h.loc[i, "val_psnr_gray"],
                     "epochs_run": len(h), "train_minutes": h["epoch_time_s"].sum() / 60})
    return pd.DataFrame(rows).sort_values("best_val_psnr", ascending=False, ignore_index=True)
