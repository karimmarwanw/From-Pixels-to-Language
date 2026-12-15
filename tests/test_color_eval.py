"""`evaluate --task colorization` (src/evaluation/colorize.py: evaluate_colorizer) on a tiny trained colorizer (CPU)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage

from src.data.lab import lab_to_rgb, rgb_to_lab
from src.evaluation.colorize import evaluate_colorizer, mae_per_image, psnr_per_image
from src.training.colorization import mae_rgb, psnr_rgb
from src.training.run import train_colorization
from src.utils.config import TrainConfig
from tests.test_colorization import SMALL

COLORS = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30), (30, 200, 200), (200, 30, 200)]


def fake_color_hf(n: int = 12, gray_rows: tuple[int, ...] = ()) -> Dataset:
    """A fake CUB split with differently colored images (so PSNR differs per image); `gray_rows` are gray photos."""
    images = [PILImage.new("L", (50, 40), 120) if i in gray_rows else PILImage.new("RGB", (50, 40), COLORS[i % 6])
              for i in range(n)]
    features = Features({"image": Image(), "description": Value("string")})
    return Dataset.from_dict({"image": images, "description": ["a bird.\n"] * n}, features=features)


@pytest.fixture
def ckpt(tmp_path, monkeypatch) -> str:
    """A tiny colorizer trained 1 epoch on the fake split; returns its best.pt path."""
    import wandb

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    (tmp_path / "split.json").write_text(json.dumps({"train_indices": list(range(6)), "val_indices": list(range(6, 12))}))
    cfg = TrainConfig(experiment="test", run_name="color-eval", task="colorization")
    cfg.data.split_path, cfg.data.batch_size, cfg.data.num_workers = "split.json", 4, 0
    cfg.data.image_size, cfg.data.resize_size, cfg.data.gray_rows = 32, 36, []
    cfg.model.encoder, cfg.model.decoder_channels = SMALL, [16, 8, 8]
    cfg.train.epochs, cfg.train.amp, cfg.train.monitor = 1, False, "val_psnr"
    cfg.tracking.wandb_mode = "disabled"
    try:
        result = train_colorization(cfg, hf_train=fake_color_hf())
    finally:
        wandb.teardown()
    return f"{result['ckpt_dir']}/best.pt"


def test_per_image_metrics_match_training_metrics_and_hand_values():
    torch.manual_seed(0)
    L, ab = rgb_to_lab(torch.rand(3, 3, 8, 8))
    pred_ab = ab + 0.05 * torch.randn_like(ab)
    pred, truth = lab_to_rgb(L, pred_ab), lab_to_rgb(L, ab)
    # Same numbers as Sameh's batch metrics (which take scaled Lab (B, 3, H, W) and average over the batch)
    assert psnr_per_image(pred, truth).mean().item() == pytest.approx(
        psnr_rgb(torch.cat([L, pred_ab], 1), torch.cat([L, ab], 1)), rel=1e-5)
    assert mae_per_image(pred, truth).mean().item() == pytest.approx(
        mae_rgb(torch.cat([L, pred_ab], 1), torch.cat([L, ab], 1)), rel=1e-5)
    # Hand values: every pixel off by 0.1 -> MSE 0.01 -> PSNR 20 dB, MAE 0.1
    a = torch.full((1, 3, 4, 4), 0.5)
    assert psnr_per_image(a + 0.1, a).item() == pytest.approx(20.0, rel=1e-4)
    assert mae_per_image(a + 0.1, a).item() == pytest.approx(0.1, rel=1e-4)


def test_val_outputs(ckpt, tmp_path):
    r = evaluate_colorizer(ckpt, "val", n_samples=3, n_extremes=2, out_dir=tmp_path / "pred",
                           figures_dir=tmp_path / "fig", device_name="cpu", hf_data=fake_color_hf())
    per_image = pd.read_csv(r["per_image_file"])
    assert list(per_image["row"]) == list(range(6, 12)) and r["n"] == 6
    # The summary is the plain mean of the per-image scores
    assert r["psnr"] == pytest.approx(per_image["psnr"].mean())
    assert r["mae"] == pytest.approx(per_image["mae"].mean())
    assert r["gain_db"] == pytest.approx(r["psnr"] - r["psnr_gray"])
    assert list(pd.read_csv(r["summary_file"]).columns) == ["psnr", "mae", "psnr_gray", "n", "gain_db"]

    s = np.load(r["samples_file"])
    assert list(s["group"]) == ["sample"] * 3 + ["best"] * 2 + ["worst"] * 2
    assert s["gray"].shape == s["colorized"].shape == s["truth"].shape == (7, 32, 32, 3)
    assert s["gray"].dtype == np.uint8
    best, worst = s["psnr"][3:5], s["psnr"][5:7]
    assert best[0] == pytest.approx(per_image["psnr"].max()) and worst[0] == pytest.approx(per_image["psnr"].min())
    for row, psnr in zip(s["row"], s["psnr"]):  # each saved image has the score of its row
        assert psnr == pytest.approx(per_image.set_index("row").loc[row, "psnr"])


def test_test_split_skips_gray_photos(ckpt, tmp_path):
    hf_test = fake_color_hf(5, gray_rows=(1, 3))
    r = evaluate_colorizer(ckpt, "test", n_samples=2, n_extremes=1, out_dir=tmp_path / "pred",
                           figures_dir=tmp_path / "fig", device_name="cpu", hf_data=hf_test)
    assert list(pd.read_csv(r["per_image_file"])["row"]) == [0, 2, 4]
    assert r["per_image_file"].endswith("_test_colorization.csv")


def test_bad_split_is_refused(tmp_path):
    with pytest.raises(ValueError):
        evaluate_colorizer(tmp_path / "best.pt", "train")
