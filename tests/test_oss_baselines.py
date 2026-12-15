"""Open-source caption baseline (src/evaluation/oss_baselines.py) with a fake captioner: no download, no model."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.caption_metrics import caption_scores
from src.evaluation.oss_baselines import evaluate_oss_captioner
from tests.test_caption_dataset import fake_hf

pytestmark = pytest.mark.filterwarnings("ignore:\\nThe hypothesis contains 0 counts:UserWarning")

DESCRIPTIONS = ["A red bird.\nThis bird is red.\n", "A blue bird!\nBlue  bird\n", "A small bird.\n"]


def fake_captioner(images):
    """What BLIP returns: raw text with capitals and punctuation, one caption per image."""
    assert all(img.mode == "RGB" for img in images)
    return ["A Red bird, sitting." for _ in images]


def test_captions_are_cleaned_and_scored_like_ours(tmp_path):
    r = evaluate_oss_captioner("blip-base", "test", batch_size=2, out_dir=tmp_path / "pred",
                               figures_dir=tmp_path / "fig", hf_data=fake_hf(3, DESCRIPTIONS),
                               captioner=fake_captioner)

    saved = json.loads(Path(r["captions_file"]).read_text())
    assert Path(r["captions_file"]).name == "blip-base_test_captions.json"  # same naming as our runs
    images = saved["images"]
    assert [im["row"] for im in images] == [0, 1, 2]                          # every test image, batches joined
    assert images[0]["raw"] == "A Red bird, sitting."
    assert images[0]["generated"] == "a red bird sitting"                     # cleaned like the references
    assert images[1]["refs"] == ["a blue bird", "blue bird"]                  # references cleaned as for ours
    assert r["n"] == 3 and r["beam_size"] == 3

    expected = caption_scores([im["generated"] for im in images], [im["refs"] for im in images])
    for k, v in expected.items():
        assert r[k] == pytest.approx(v)
    assert pd.read_csv(r["summary_file"]).loc[0, "bleu1"] == pytest.approx(expected["bleu1"])


def test_only_test_split_and_known_models(tmp_path):
    with pytest.raises(ValueError, match="test split only"):
        evaluate_oss_captioner("blip-base", "val", captioner=fake_captioner)
    with pytest.raises(ValueError, match="unknown model"):
        evaluate_oss_captioner("not-a-model", "test")
