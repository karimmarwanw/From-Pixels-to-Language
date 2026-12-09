"""Trainer, schedule and end-to-end run tests on tiny synthetic data (CPU, a few seconds)."""

import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.registry import build_classifier
from src.training.classification import CLASSIFICATION_METRICS, classification_loss, topk_accuracy
from src.training.optim import build_optimizer, lr_factor
from src.training.run import load_classifier, train_classification
from src.training.trainer import Trainer
from src.utils.config import ModelConfig, OptimConfig, TrainConfig, TrainingConfig
from tests.test_datasets import fake_cub


def _toy_loaders(n=64, n_classes=4):
    """Class c images have a bright patch in quadrant c, so a CNN can learn it in a few epochs."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 3, 32, 32, generator=g) * 0.1
    y = torch.arange(n) % n_classes
    for i, c in enumerate(y):
        r, col = divmod(int(c), 2)
        x[i, :, r * 16:(r + 1) * 16, col * 16:(col + 1) * 16] += 2.0
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=16, shuffle=True, generator=g), DataLoader(ds, batch_size=16)


def _toy_trainer(tmp_path, epochs):
    model = build_classifier(ModelConfig(encoder={"channels": [8, 16]}, dropout=0.0), num_classes=4)
    opt = build_optimizer(model, OptimConfig(lr=1e-2, weight_decay=0.0))
    cfg = TrainingConfig(epochs=epochs, amp=False, early_stopping_patience=None)
    return Trainer(model, opt, classification_loss(), torch.device("cpu"), cfg, tmp_path,
                   metric_fns=CLASSIFICATION_METRICS)


class _TwoInputModel(torch.nn.Module):
    """Stands in for the caption model: forward(images, tokens) -> (B, T, V)."""

    def __init__(self, vocab=5):
        super().__init__()
        self.img = torch.nn.Linear(4, 8)
        self.emb = torch.nn.Embedding(vocab, 8)
        self.out = torch.nn.Linear(8, vocab)

    def forward(self, images, tokens):  # (B, 4), (B, T)
        return self.out(self.img(images).unsqueeze(1) + self.emb(tokens))  # (B, T, V)


class _DictTask:
    """Hook with a dict batch and two model inputs, like captioning: predict the next token."""

    def step(self, model, batch, device):
        images, tokens = batch["images"].to(device), batch["tokens"].to(device)
        return model(images, tokens[:, :-1]), tokens[:, 1:]  # (B, T-1, V), (B, T-1)


def test_trainer_task_hook_with_dict_batch_and_two_inputs(tmp_path):
    g = torch.Generator().manual_seed(0)
    images = torch.randn(32, 4, generator=g)
    tokens = torch.randint(0, 5, (32, 6), generator=g)
    batches = [{"images": images[i:i + 8], "tokens": tokens[i:i + 8]} for i in range(0, 32, 8)]

    def token_loss(logits, targets):  # flatten (B, T-1, V) for cross-entropy, as the caption loss will
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

    model = _TwoInputModel()
    cfg = TrainingConfig(epochs=5, amp=False, monitor="val_loss", monitor_mode="min", early_stopping_patience=None)
    trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=1e-2), token_loss, torch.device("cpu"), cfg,
                      tmp_path, task=_DictTask())
    history = trainer.fit(batches, batches)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert (tmp_path / "best.pt").exists()


def test_topk_accuracy():
    logits = torch.tensor([[0.9, 0.1, 0.0], [0.1, 0.2, 0.7]])
    assert topk_accuracy(1)(logits, torch.tensor([0, 1])) == 0.5
    assert topk_accuracy(2)(logits, torch.tensor([0, 1])) == 1.0


def test_lr_schedule_warmup_then_cosine():
    f = [lr_factor(e, 10, 2, 0.01) for e in range(10)]
    assert f[0] == 0.5 and f[1] == 1.0 and f[2] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[2:], f[3:])) and f[-1] > 0.01


def test_backbone_lr_param_groups():
    model = build_classifier(ModelConfig(encoder={"channels": [8]}), num_classes=3)
    opt = build_optimizer(model, OptimConfig(lr=1e-3, backbone_lr=1e-4))
    assert [(g["name"], g["lr"]) for g in opt.param_groups] == [("encoder", 1e-4), ("head", 1e-3)]
    frozen = build_classifier(ModelConfig(encoder={"channels": [8]}, freeze_encoder=True), num_classes=3)
    assert [g["name"] for g in build_optimizer(frozen, OptimConfig()).param_groups] == ["head"]


def test_trainer_learns_and_saves_checkpoints(tmp_path):
    train, val = _toy_loaders()
    trainer = _toy_trainer(tmp_path, epochs=6)
    history = trainer.fit(train, val)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert trainer.best_metric > 0.5  # 4 classes: chance is 0.25
    assert {"best.pt", "last.pt", "history.csv"} <= {p.name for p in tmp_path.iterdir()}


def test_resume_continues_from_last_epoch(tmp_path):
    train, val = _toy_loaders()
    _toy_trainer(tmp_path, epochs=2).fit(train, val)
    trainer = _toy_trainer(tmp_path, epochs=4)
    trainer.resume(tmp_path / "last.pt")
    assert trainer.start_epoch == 2
    assert [r["epoch"] for r in trainer.fit(train, val)] == [1, 2, 3, 4]


def test_end_to_end_run_with_wandb_offline(tmp_path, monkeypatch):
    """Full train_classification on a fake CUB split: config -> loaders -> model -> W&B (offline) -> checkpoint."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_indices": list(range(8)), "val_indices": [8, 9, 10, 11]}))
    cfg = TrainConfig(experiment="test", run_name="e2e")
    cfg.data.split_path, cfg.data.batch_size, cfg.data.num_workers, cfg.data.image_size = str(split), 4, 0, 32
    cfg.data.resize_size = 36
    cfg.model.encoder = {"channels": [8, 16]}
    cfg.train.epochs, cfg.train.amp = 2, False
    cfg.tracking.wandb_mode = "offline"  # no login or network needed; `wandb sync` could upload it later

    result = train_classification(cfg, hf_train=fake_cub())
    assert result["epochs_run"] == 2 and result["run_id"]
    assert list((tmp_path / "wandb").glob("offline-run-*"))  # the run was recorded locally
    model, loaded_cfg, names = load_classifier(f"{result['ckpt_dir']}/best.pt", torch.device("cpu"))
    assert names == ["species_0", "species_1", "species_2"] and loaded_cfg.run_name == "e2e"
    assert model(torch.randn(1, 3, 32, 32)).shape == (1, 3)


def test_failed_wandb_upload_does_not_crash_the_run(tmp_path, monkeypatch, caplog):
    """An upload error after training (W&B server busy, no network) must not throw a finished run away."""
    from src.training import tracking

    def busy_server(*args, **kwargs):
        raise RuntimeError("the service process is busy and did not respond in time")

    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    f = tmp_path / "history.csv"
    f.write_text("epoch,val_acc\n1,0.5\n")
    with tracking.WandbTracker("p", None, "test", "r", mode="disabled") as t:
        monkeypatch.setattr(t.run, "log_artifact", busy_server)  # the call that hung on 29 Oct
        t.log_artifact(f, "history")  # must not raise
    assert "Could not upload history.csv" in caplog.text and f.exists()