"""M2 output figures (`cli figures`, src/visualization/m2_outputs.py) from fake evaluate files (no model)."""

import json

import numpy as np
import pandas as pd
from PIL import Image

from src.visualization.m2_outputs import caption_figures, colorization_figures


def _fake_color_files(pred_dir, run: str, split: str) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row": range(10), "psnr": np.linspace(20, 26, 10), "mae": 0.05,
                  "psnr_gray": 22.0}).to_csv(pred_dir / f"{run}_{split}_colorization.csv", index=False)
    groups = ["sample"] * 3 + ["best"] * 2 + ["worst"] * 2
    imgs = np.random.default_rng(0).integers(0, 255, (7, 16, 16, 3), dtype=np.uint8)
    np.savez_compressed(pred_dir / f"{run}_{split}_colorization_samples.npz", group=np.array(groups),
                        row=np.arange(7), psnr=np.linspace(20, 26, 7), gray=imgs, colorized=imgs, truth=imgs)


def _fake_caption_file(pred_dir, name: str, rows: list[int], caption: str) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    images = [{"row": r, "file_name": None, "generated": caption, "refs": ["a small red bird", "a red bird"],
               "rougeL": 0.5} for r in rows]
    (pred_dir / name).write_text(json.dumps({"images": images}))


def test_colorization_figures_are_written_for_val_and_test(tmp_path):
    for split in ("val", "test"):
        _fake_color_files(tmp_path / "pred", "color-run", split)
        paths = colorization_figures("color-run", split, tmp_path / "pred", tmp_path / "fig", n_grid=2)
        assert [p.name for p in paths] == [f"color-run_{split}_grid.png", f"color-run_{split}_best_worst.png",
                                           f"color-run_{split}_gain_hist.png"]
        assert all(p.stat().st_size > 0 for p in paths)


def test_caption_figures_with_and_without_greedy_file(tmp_path):
    hf = [{"image": Image.new("L", (40, 30), 128)} for _ in range(5)]  # rows 0..4; a gray image must work too
    _fake_caption_file(tmp_path / "pred", "cap-run_val_captions.json", [1, 3, 4], "this bird is red")
    paths = caption_figures("cap-run", "val", hf, tmp_path / "pred", tmp_path / "fig", n_grid=2)
    assert [p.name for p in paths] == ["cap-run_val_captions.png"]  # no greedy file yet

    _fake_caption_file(tmp_path / "pred", "cap-run_val_beam1_captions.json", [1, 3, 4], "a red bird")
    paths = caption_figures("cap-run", "val", hf, tmp_path / "pred", tmp_path / "fig", n_grid=2)
    assert [p.name for p in paths] == ["cap-run_val_captions.png", "cap-run_val_beam_vs_greedy.png"]
    assert all(p.stat().st_size > 0 for p in paths)
