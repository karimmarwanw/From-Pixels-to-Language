"""Captioning pieces for the generic Trainer: the task hook, the loss and the metric tracked every epoch.

Batch (Youssef's caption dataset, a dict): images (B, 3, H, W), tokens (B, T) = <bos> words <eos> <pad>...,
lengths (B,), and refs (val only, not used here).
Model: forward(images, tokens[:, :-1]) -> logits (B, T-1, V).

Teacher forcing: the model reads the TRUE words 0..T-2 and must predict words 1..T-1, so
outputs = logits for every position and targets = the tokens shifted left by one.
Padding (<pad>) is added only to make short captions as long as the longest one in the batch,
so it is ignored by the loss and by the accuracy.
"""

import torch
from torch import Tensor, nn

from src.training.trainer import MetricFn


class CaptionTask:
    """Trainer task hook: batch dict -> (logits (B, T-1, V), targets (B, T-1))."""

    def step(self, model: nn.Module, batch: dict, device: torch.device) -> tuple[Tensor, Tensor]:
        images = batch["images"].to(device, non_blocking=True)
        tokens = batch["tokens"].to(device, non_blocking=True)
        return model(images, tokens[:, :-1]), tokens[:, 1:]  # input: word t -> target: word t + 1


class CaptionLoss(nn.Module):
    """Cross-entropy over the vocabulary at every position, skipping <pad> targets."""

    def __init__(self, pad_id: int) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=pad_id)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:  # (B, T, V), (B, T)
        # CrossEntropyLoss wants (samples, V) and (samples,): every word position becomes one sample
        return self.ce(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1))


def token_accuracy(pad_id: int) -> MetricFn:
    """Share of real (non-<pad>) next words the model gets exactly right (its top-scored word)."""

    def acc(logits: Tensor, targets: Tensor) -> float:
        real = targets != pad_id                                   # (B, T) True where there is a word
        right = (logits.argmax(dim=-1) == targets) & real
        return (right.sum() / real.sum().clamp(min=1)).item()

    return acc
