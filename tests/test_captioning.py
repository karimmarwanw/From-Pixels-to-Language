"""Captioning: decoder with attention, captioner, task, loss and the end-to-end run (CPU, a few seconds)."""

import json

import torch
from PIL import Image

from src.models.heads.caption_decoder import Attention, CaptionDecoder
from src.models.registry import build_captioner, build_classifier
from src.training.captioning import CaptionLoss, CaptionTask, token_accuracy
from src.training.run import load_captioner, train_caption
from src.utils.config import ModelConfig, TrainConfig
from tests.test_caption_dataset import CAPTIONS, VOCAB, fake_hf

SMALL = {"channels": [8, 16, 32]}  # scratch CNN with 3 stages instead of ResNet50: fast on CPU
V, BOS, EOS = 11, 1, 2  # a tiny vocabulary: 11 words, <bos> = 1, <eos> = 2 (as in the real vocab)


def _small_captioner():
    cfg = ModelConfig(encoder=SMALL, embed_dim=4, hidden_dim=6, attn_dim=5)
    return build_captioner(cfg, vocab_size=V, bos_id=BOS, eos_id=EOS)


def test_attention_weights_sum_to_one():
    att = Attention(feat_dim=8, hidden_dim=6, attn_dim=5)
    context, alpha = att(torch.randn(2, 49, 8), torch.randn(2, 6))  # 2 images, 49 regions of 8 numbers
    assert context.shape == (2, 8) and alpha.shape == (2, 49)
    assert torch.allclose(alpha.sum(dim=1), torch.ones(2))  # one percentage per region, 100% in total


def test_decoder_forward_shape():
    dec = CaptionDecoder(vocab_size=11, feat_dim=8, embed_dim=4, hidden_dim=6, attn_dim=5)
    logits = dec(torch.randn(2, 49, 8), torch.randint(0, 11, (2, 7)))  # 2 captions of 7 input words
    assert logits.shape == (2, 7, 11)  # a score for each of the 11 words, at each of the 7 steps


def test_captioner_forward_shape():
    logits = _small_captioner()(torch.randn(2, 3, 32, 32), torch.randint(0, V, (2, 7)))
    assert logits.shape == (2, 7, V)


def test_encoder_is_frozen_and_stays_in_eval_mode():
    model = _small_captioner()
    model.train()  # what the Trainer calls every epoch
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert not any(m.training for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))


def test_generate_stops_at_eos():
    model = _small_captioner().eval()
    with torch.no_grad():
        model.decoder.out.bias[EOS] = 1e4  # force "<eos>" to always be the most likely word
    assert model.generate(torch.randn(3, 3, 32, 32), max_len=5) == [[EOS]] * 3


def test_generate_stops_at_max_len():
    model = _small_captioner().eval()
    with torch.no_grad():
        model.decoder.out.bias[7] = 1e4  # force a normal word: the model never writes <eos>
    assert model.generate(torch.randn(2, 3, 32, 32), max_len=5) == [[7] * 5] * 2


def test_caption_task_shifts_tokens():
    model = _small_captioner()
    batch = {"images": torch.randn(2, 3, 32, 32), "tokens": torch.randint(0, V, (2, 6)),
             "lengths": torch.tensor([6, 6])}
    logits, targets = CaptionTask().step(model, batch, torch.device("cpu"))
    assert torch.equal(targets, batch["tokens"][:, 1:])  # input word t -> target word t + 1
    assert logits.shape == (2, 5, V)


def test_loss_and_accuracy_ignore_padding():
    PAD = 0
    targets = torch.tensor([[5, 6, PAD, PAD]])  # 2 real words, then padding
    logits = torch.zeros(1, 4, V)
    logits[0, 0, 5] = 10.0  # word 1 right
    logits[0, 1, 3] = 10.0  # word 2 wrong
    other = logits.clone()
    other[0, 2:] = torch.randn(2, V) * 100  # change only the padded positions
    loss, acc = CaptionLoss(PAD), token_accuracy(PAD)
    assert torch.isclose(loss(logits, targets), loss(other, targets))
    assert acc(logits, targets) == acc(other, targets) == 0.5


def _train_tiny(tmp_path, monkeypatch) -> dict:
    """train_caption for 2 epochs on a fake CUB split (tiny encoder, 32 px images); returns its result dict."""
    import wandb

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    (tmp_path / "split.json").write_text(json.dumps({"train_indices": [0, 1], "val_indices": [1, 2]}))
    (tmp_path / "captions.json").write_text(json.dumps({"captions": CAPTIONS}))
    VOCAB.save(tmp_path / "vocab.json")
    phase1 = tmp_path / "phase1_best.pt"  # stands in for the Phase 1 classifier checkpoint
    torch.save({"model": build_classifier(ModelConfig(encoder=SMALL), num_classes=3).state_dict()}, phase1)

    cfg = TrainConfig(experiment="test", run_name="caption-e2e", task="caption")
    cfg.data.split_path, cfg.data.captions_path, cfg.data.vocab_path = "split.json", "captions.json", "vocab.json"
    cfg.data.batch_size, cfg.data.num_workers, cfg.data.image_size, cfg.data.resize_size = 2, 0, 32, 36
    cfg.model.encoder, cfg.model.encoder_from = SMALL, str(phase1)
    cfg.model.embed_dim, cfg.model.hidden_dim, cfg.model.attn_dim = 4, 6, 5
    cfg.train.epochs, cfg.train.amp, cfg.train.monitor, cfg.train.monitor_mode = 2, False, "val_loss", "min"
    cfg.tracking.wandb_mode = "disabled"
    try:
        result = train_caption(cfg, hf_train=fake_hf())
    finally:
        wandb.teardown()  # wandb keeps global settings for the whole process; reset them for later tests
    phase1.unlink()  # a teammate who downloads best.pt does not have the Phase 1 file
    return result


def test_end_to_end_caption_run_and_load(tmp_path, monkeypatch):
    """train_caption -> best.pt -> load_captioner (without the Phase 1 file) -> generate."""
    result = _train_tiny(tmp_path, monkeypatch)
    assert result["epochs_run"] == 2 and "val_token_acc" in result["history"][0]
  # a teammate who downloads best.pt does not have the Phase 1 file
    model, loaded, vocab = load_captioner(f"{result['ckpt_dir']}/best.pt", torch.device("cpu"))
    assert loaded.run_name == "caption-e2e" and len(vocab) == len(VOCAB)
    captions = model.generate(torch.randn(2, 3, 32, 32), max_len=5)
    assert len(captions) == 2 and all(1 <= len(c) <= 5 for c in captions)


def test_caption_image_on_grayscale_and_rgba_files(tmp_path, monkeypatch):
    from src.evaluation.caption import caption_image

    ckpt = f"{_train_tiny(tmp_path, monkeypatch)['ckpt_dir']}/best.pt"
    for mode in ("L", "RGBA"):  # a gray photo and a PNG with transparency must still work
        path = tmp_path / f"bird_{mode}.png"
        Image.new(mode, (60, 40)).save(path)
        caption = caption_image(ckpt, path, device_name="cpu")
        assert isinstance(caption, str)
    assert isinstance(caption_image(ckpt, path, beam_size=3, device_name="cpu"), str)  # beam search path


def test_caption_val_samples_writes_one_block_per_image(tmp_path, monkeypatch):
    from src.evaluation.caption import caption_val_samples

    ckpt = f"{_train_tiny(tmp_path, monkeypatch)['ckpt_dir']}/best.pt"
    out = caption_val_samples(ckpt, n=2, out_path=tmp_path / "samples.txt", device_name="cpu", hf_train=fake_hf())
    text = out.read_text()
    assert text.count("generated:") == 2
    assert "reference 1: a blue bird" in text  # val rows are [1, 2]; row 1's first caption


def test_caption_curves_figure_is_saved(tmp_path):
    import pandas as pd

    from src.visualization.caption_curves import plot_caption_curves

    history = pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [5.0, 3.0, 2.5], "val_loss": [4.0, 3.2, 3.3],
                            "train_token_acc": [0.2, 0.4, 0.5], "val_token_acc": [0.3, 0.38, 0.37]})
    out = plot_caption_curves(history, "test run", tmp_path / "curves.png")
    assert out.exists() and out.stat().st_size > 0


def test_beam_size_1_is_exactly_greedy():
    torch.manual_seed(0)
    model, images = _small_captioner().eval(), torch.randn(3, 3, 32, 32)
    assert model.generate(images, max_len=8, method="beam", beam_size=1) == model.generate(images, max_len=8)


def test_beam_stops_at_eos_and_at_max_len():
    model = _small_captioner().eval()
    with torch.no_grad():
        model.decoder.out.bias[EOS] = 1e4  # <eos> always wins
    assert model.generate(torch.randn(2, 3, 32, 32), max_len=5, method="beam", beam_size=3) == [[EOS]] * 2
    with torch.no_grad():
        model.decoder.out.bias[EOS], model.decoder.out.bias[7] = 0.0, 1e4  # never <eos>
    assert model.generate(torch.randn(2, 3, 32, 32), max_len=5, method="beam", beam_size=3) == [[7] * 5] * 2


def test_beam_treats_each_image_on_its_own():
    torch.manual_seed(0)
    model, images = _small_captioner().eval(), torch.randn(2, 3, 32, 32)
    together = model.generate(images, max_len=8, method="beam", beam_size=3)
    alone = [model.generate(images[i:i + 1], max_len=8, method="beam", beam_size=3)[0] for i in range(2)]
    assert together == alone
