"""`evaluate --task caption` (src/evaluation/caption.py: evaluate_captioner) on a tiny trained captioner (CPU)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.caption import evaluate_captioner
from src.evaluation.caption_metrics import caption_scores
from tests.test_caption_dataset import CAPTIONS, fake_hf
from tests.test_captioning import _train_tiny

# A tiny untrained model writes captions with no 3- or 4-word matches, so nltk warns that BLEU-3/4 are 0.
pytestmark = pytest.mark.filterwarnings("ignore:\\nThe hypothesis contains 0 counts:UserWarning")


def test_val_captions_file_and_scores(tmp_path, monkeypatch):
    ckpt = f"{_train_tiny(tmp_path, monkeypatch)['ckpt_dir']}/best.pt"
    r = evaluate_captioner(ckpt, "val", beam_size=3, out_dir=tmp_path / "pred", figures_dir=tmp_path / "fig",
                           device_name="cpu", hf_data=fake_hf())

    saved = json.loads(Path(r["captions_file"]).read_text())
    images = saved["images"]
    assert [im["row"] for im in images] == [1, 2]                   # the val rows of the tiny split, in order
    assert [im["refs"] for im in images] == [CAPTIONS[1], CAPTIONS[2]]  # ALL references of each image
    assert all(isinstance(im["generated"], str) for im in images)
    assert r["n"] == 2 and r["beam_size"] == 3 and saved["beam_size"] == 3

    # The summary is exactly the corpus scores of the saved captions (nothing else goes into it).
    expected = caption_scores([im["generated"] for im in images], [im["refs"] for im in images])
    for k, v in expected.items():
        assert r[k] == pytest.approx(v)
    table = pd.read_csv(r["summary_file"])
    assert list(table.columns) == ["bleu1", "bleu2", "bleu3", "bleu4", "rougeL", "unique_captions", "exact_match",
                                   "n", "beam_size"]
    assert table.loc[0, "rougeL"] == pytest.approx(expected["rougeL"])


def test_greedy_gets_its_own_files(tmp_path, monkeypatch):
    ckpt = f"{_train_tiny(tmp_path, monkeypatch)['ckpt_dir']}/best.pt"
    kw = {"out_dir": tmp_path / "pred", "figures_dir": tmp_path / "fig", "device_name": "cpu", "hf_data": fake_hf()}
    beam = evaluate_captioner(ckpt, "val", beam_size=3, **kw)
    greedy = evaluate_captioner(ckpt, "val", beam_size=1, **kw)
    assert greedy["captions_file"] != beam["captions_file"]          # the beam 3 results are not overwritten
    assert greedy["captions_file"].endswith("_val_beam1_captions.json")


def test_test_split_cleans_test_descriptions(tmp_path, monkeypatch):
    ckpt = f"{_train_tiny(tmp_path, monkeypatch)['ckpt_dir']}/best.pt"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "caption_typos.yaml").write_text("typos: {}\n")  # cwd is tmp_path (see _train_tiny)
    hf_test = fake_hf(3, ["A Red Bird.\nA small bird!\n", "Blue  bird\n", "a bird with wings\n"])
    r = evaluate_captioner(ckpt, "test", out_dir=tmp_path / "pred", figures_dir=tmp_path / "fig",
                           device_name="cpu", hf_data=hf_test)
    images = json.loads(Path(r["captions_file"]).read_text())["images"]
    assert r["n"] == 3 and [im["row"] for im in images] == [0, 1, 2]
    assert images[0]["refs"] == ["a red bird", "a small bird"]       # lowercased, punctuation removed
    assert r["captions_file"].endswith("_test_captions.json")


def test_bad_split_is_refused(tmp_path):
    with pytest.raises(ValueError):
        evaluate_captioner(tmp_path / "best.pt", "train")
