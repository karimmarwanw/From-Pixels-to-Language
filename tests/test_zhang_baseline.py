"""Open-source colorization baseline: Zhang et al. ECCV16 port (src/models/zhang_eccv16.py), no weight download."""

import pandas as pd
import pytest
import torch
from torch import nn

from src.evaluation.colorize import evaluate_colorizer
from src.models.zhang_eccv16 import ECCVGenerator, ZhangColorizer
from tests.test_color_eval import fake_color_hf


def test_parameter_names_match_the_released_weights():
    """The released state dict uses these names (checked against the authors' file): it must load as is."""
    keys = ECCVGenerator().state_dict().keys()
    for k in ("model1.0.weight", "model1.2.weight", "model1.4.running_mean", "model3.4.weight", "model3.6.weight",
              "model5.0.weight", "model8.0.weight", "model8.6.weight", "model_out.weight"):
        assert k in keys
    assert len(keys) == 82                                    # the released file has 82 entries


def test_wrapper_takes_and_returns_our_lab_scaling():
    torch.manual_seed(0)
    model = ZhangColorizer(ECCVGenerator().eval()).eval()
    L = torch.rand(2, 1, 224, 224) * 2 - 1        # ours: L / 50 - 1
    with torch.no_grad():
        ab = model(L)
    assert ab.shape == (2, 2, 224, 224)           # back at our size, though the network runs at 256
    assert ab.abs().max() <= 1.0                  # ours: ab / 110, so |ab| <= 1


class ZeroAB(nn.Module):
    """A 'model' that never adds color: its PSNR must equal the gray guess."""

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        return torch.zeros(L.shape[0], 2, *L.shape[-2:])


def test_external_model_is_scored_like_ours(tmp_path):
    r = evaluate_colorizer(None, "test", n_samples=3, n_extremes=1, out_dir=tmp_path / "pred",
                           figures_dir=tmp_path / "fig", device_name="cpu", hf_data=fake_color_hf(8, gray_rows=(2,)),
                           model=ZeroAB(), run_name="zhang-eccv16")
    assert r["n"] == 7                                          # the gray photo is skipped, as for ours
    assert r["psnr"] == pytest.approx(r["psnr_gray"]) and r["gain_db"] == pytest.approx(0.0)
    assert r["per_image_file"].endswith("zhang-eccv16_test_colorization.csv")
    assert 2 not in pd.read_csv(r["per_image_file"])["row"].tolist()


def test_external_model_needs_a_run_name():
    with pytest.raises(ValueError, match="run_name"):
        evaluate_colorizer(None, "test", model=ZeroAB(), hf_data=fake_color_hf(2), device_name="cpu")
