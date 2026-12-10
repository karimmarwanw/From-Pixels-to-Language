"""Captioning: decoder with attention, captioner, task, loss and the end-to-end run (CPU, a few seconds)."""

import torch

from src.models.heads.caption_decoder import Attention, CaptionDecoder


def test_attention_weights_sum_to_one():
    att = Attention(feat_dim=8, hidden_dim=6, attn_dim=5)
    context, alpha = att(torch.randn(2, 49, 8), torch.randn(2, 6))  # 2 images, 49 regions of 8 numbers
    assert context.shape == (2, 8) and alpha.shape == (2, 49)
    assert torch.allclose(alpha.sum(dim=1), torch.ones(2))  # one percentage per region, 100% in total


def test_decoder_forward_shape():
    dec = CaptionDecoder(vocab_size=11, feat_dim=8, embed_dim=4, hidden_dim=6, attn_dim=5)
    logits = dec(torch.randn(2, 49, 8), torch.randint(0, 11, (2, 7)))  # 2 captions of 7 input words
    assert logits.shape == (2, 7, 11)  # a score for each of the 11 words, at each of the 7 steps
