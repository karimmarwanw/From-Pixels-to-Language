"""Captioning: decoder with attention, captioner, task, loss and the end-to-end run (CPU, a few seconds)."""

import torch

from src.models.heads.caption_decoder import Attention, CaptionDecoder
from src.models.registry import build_captioner
from src.utils.config import ModelConfig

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
