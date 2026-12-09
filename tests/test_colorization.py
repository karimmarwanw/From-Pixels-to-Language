"""Colorization model, task, metrics and the end-to-end run, on tiny synthetic data (CPU, a few seconds)."""

import json

import pytest
import torch
from PIL import Image

from src.data.lab import lab_to_rgb, rgb_to_lab
from src.models.registry import build_classifier, build_colorizer
from src.training.colorization import (
    COLORIZATION_METRICS,
    ABL1Loss,
    ColorizationTask,
    mae_rgb,
    psnr_gray_baseline,
    psnr_rgb,
)
from src.training.optim import build_optimizer
from src.training.run import load_colorizer, train_colorization
from src.utils.config import DataConfig, ModelConfig, OptimConfig, TrainConfig
from tests.test_datasets import fake_cub

SMALL = {"channels": [8, 16, 32]}  # scratch CNN with 3 stages: fast on CPU


def _small_colorizer(**model_kwargs):
    cfg = ModelConfig(encoder=SMALL, decoder_channels=[16, 8, 8], **model_kwargs)
    return build_colorizer(cfg, DataConfig())


def test_resnet50_unet_output_shape_and_range():
    model = build_colorizer(ModelConfig(name="resnet50", encoder={"pretrained": False}), DataConfig())
    ab = model(torch.rand(2, 1, 224, 224) * 2 - 1)
    assert ab.shape == (2, 2, 224, 224)  # relay contract: forward(L) -> (B, 2, 224, 224)
    assert ab.abs().max() <= 1  # tanh


def test_decoder_handles_sizes_not_divisible_by_32():
    assert _small_colorizer()(torch.zeros(1, 1, 60, 44)).shape == (1, 2, 60, 44)


def test_wrong_number_of_decoder_channels_is_an_error():
    with pytest.raises(ValueError, match="decoder_channels"):
        build_colorizer(ModelConfig(encoder=SMALL, decoder_channels=[16, 8]), DataConfig())


def test_encoder_gets_the_exact_gray_photo_normalized():
    """L goes in as gray RGB (R = G = B) = lab_to_rgb(L, ab=0), then ImageNet normalization."""
    model = _small_colorizer()
    rgb = torch.rand(1, 3, 16, 16)
    L, _ = rgb_to_lab(rgb)
    x = model.encoder_input(L)  # (1, 3, 16, 16)
    gray = x * model.std + model.mean
    assert torch.allclose(gray[:, 0], gray[:, 1], atol=1e-5) and torch.allclose(gray[:, 1], gray[:, 2], atol=1e-5)
    back, ab = rgb_to_lab(gray)
    assert torch.allclose(back, L, atol=1e-3) and ab.abs().max() < 1e-3  # same lightness, no color


def test_encoder_weights_come_from_the_phase1_classifier(tmp_path):
    clf = build_classifier(ModelConfig(encoder=SMALL), num_classes=5)
    torch.save({"model": clf.state_dict()}, tmp_path / "best.pt")
    model = _small_colorizer(encoder_from=str(tmp_path / "best.pt"))
    for (k, a), b in zip(clf.encoder.state_dict().items(), model.encoder.state_dict().values()):
        assert torch.equal(a, b), k


def test_frozen_encoder_is_not_trained():
    model = _small_colorizer(freeze_encoder=True)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert [g["name"] for g in build_optimizer(model, OptimConfig()).param_groups] == ["head"]  # decoder only
    model.train()
    bns = [m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bns and not any(m.training for m in bns)  # BatchNorm running stats stay fixed too


def test_task_returns_lab_images_and_loss_ignores_L():
    model = _small_colorizer()
    L, ab = torch.rand(2, 1, 32, 32) * 2 - 1, torch.rand(2, 2, 32, 32) * 0.4 - 0.2
    out, target = ColorizationTask().step(model, (L, ab), torch.device("cpu"))
    assert out.shape == target.shape == (2, 3, 32, 32)
    assert torch.equal(out[:, :1], L) and torch.equal(target[:, 1:], ab)
    other_L = target.clone()
    other_L[:, 0] = 0.5
    assert ABL1Loss()(target, target) == 0 and ABL1Loss()(other_L, target) == 0  # only ab counts


def test_metrics_perfect_gray_and_known_error():
    rgb = torch.rand(2, 3, 16, 16) * 0.8 + 0.1
    lab = torch.cat(rgb_to_lab(rgb), dim=1)  # (2, 3, 16, 16)
    assert psnr_rgb(lab, lab) > 60 and mae_rgb(lab, lab) < 1e-4
    assert psnr_gray_baseline(lab, lab) < 40  # the gray guess is clearly worse than perfect
    # check the PSNR formula: every pixel off by exactly 0.1 in RGB -> MSE 0.01 -> 20 dB
    shifted = torch.cat(rgb_to_lab(rgb + 0.1), dim=1)
    assert abs(psnr_rgb(shifted, lab) - 20.0) < 0.05
    assert torch.allclose(lab_to_rgb(shifted[:, :1], shifted[:, 1:]), rgb + 0.1, atol=1e-4)


def test_end_to_end_colorization_run_and_predict(tmp_path, monkeypatch):
    """train_colorization on a fake CUB split -> best.pt -> load_colorizer -> predict one image.

    W&B is "disabled" here (the classification e2e test covers offline logging), and its global state
    is reset at the end: wandb keeps settings (like the run dir) for the whole process, which would
    make later W&B tests write into this test's tmp folder.
    """
    import wandb

    from src.evaluation.colorize import colorize_image

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_indices": list(range(1, 9)), "val_indices": [9, 10, 11]}))
    cfg = TrainConfig(experiment="test", run_name="color-e2e", task="colorization")
    cfg.data.split_path, cfg.data.batch_size, cfg.data.num_workers = str(split), 4, 0
    cfg.data.image_size, cfg.data.resize_size = 32, 36
    cfg.model.encoder, cfg.model.decoder_channels = SMALL, [16, 8, 8]
    cfg.train.epochs, cfg.train.amp, cfg.train.monitor = 2, False, "val_psnr"
    cfg.tracking.wandb_mode = "disabled"

    try:
        result = train_colorization(cfg, hf_train=fake_cub())
    finally:
        wandb.teardown()
    assert result["epochs_run"] == 2
    assert set(COLORIZATION_METRICS) <= {k.removeprefix("val_") for k in result["history"][0]}
    model, loaded = load_colorizer(f"{result['ckpt_dir']}/best.pt", torch.device("cpu"))
    assert loaded.run_name == "color-e2e" and model(torch.zeros(1, 1, 32, 32)).shape == (1, 2, 32, 32)

    Image.new("RGB", (50, 40), (200, 30, 30)).save(tmp_path / "red.png")
    r = colorize_image(f"{result['ckpt_dir']}/best.pt", tmp_path / "red.png", tmp_path / "out")
    assert r["psnr"] is not None and (tmp_path / "out" / "red_comparison.png").exists()


def test_colorization_curves_and_table_pick_the_best_run(tmp_path):
    import pandas as pd

    from src.visualization.color_curves import color_comparison_table, plot_color_comparison, plot_color_run_curves

    def hist(psnrs):
        n = len(psnrs)
        return pd.DataFrame({"epoch": range(1, n + 1), "train_loss": [0.1] * n, "val_loss": [0.1] * n,
                             "val_psnr": psnrs, "val_mae": [0.05] * n, "val_psnr_gray": [22.0] * n,
                             "epoch_time_s": [60.0] * n})

    histories = {"Frozen encoder": hist([22.5, 23.1, 23.0]), "Fine-tuned encoder": hist([22.8, 23.6, 23.4])}
    table = color_comparison_table(histories)
    assert table.loc[0, "run"] == "Fine-tuned encoder" and table.loc[0, "best_epoch"] == 2
    assert abs(table.loc[0, "gain_over_gray_db"] - 1.6) < 1e-9 and table.loc[0, "train_minutes"] == 3
    assert plot_color_run_curves(histories["Frozen encoder"], "Frozen", tmp_path / "a.png").exists()
    assert plot_color_comparison(histories, tmp_path / "b.png").exists()
