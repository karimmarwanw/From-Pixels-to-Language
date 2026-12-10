"""Caption decoder (Milestone 2): an LSTM that writes one word at a time, with attention over image regions.

The idea is "Show, Attend and Tell" (Xu et al., 2015):
    - The frozen encoder turns the photo into N regions (7 x 7 = 49 for ResNet50 at 224 px),
      each described by F numbers (2048 for ResNet50).
    - Before every word, the attention looks at all regions and decides how much each one
      matters right now (percentages that add up to 100%), then mixes them into one
      "context" vector: a view of the part of the bird being described.
    - The LSTM gets [previous word ; context] and predicts a score for every word of the vocabulary.

Shapes: B = batch, N = regions, F = numbers per region, T = caption steps, V = vocabulary size,
H = LSTM hidden size, E = word embedding size, A = attention size.
"""

import torch
from torch import Tensor, nn


class Attention(nn.Module):
    """Additive (Bahdanau) attention: score each region using the LSTM state, softmax, weighted average."""

    def __init__(self, feat_dim: int, hidden_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.feat_proj = nn.Linear(feat_dim, attn_dim)    # region description -> attention space
        self.hidden_proj = nn.Linear(hidden_dim, attn_dim)  # "what I am writing now" -> attention space
        self.score = nn.Linear(attn_dim, 1)               # one number per region: how useful is it now?

    def forward(self, regions: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        """regions (B, N, F), h (B, H) -> context (B, F), alpha (B, N) with alpha summing to 1 per image."""
        # (B, N, A) + (B, 1, A): the same LSTM state is compared with every region
        scores = self.score(torch.tanh(self.feat_proj(regions) + self.hidden_proj(h).unsqueeze(1)))  # (B, N, 1)
        alpha = torch.softmax(scores.squeeze(2), dim=1)            # (B, N): percentages over the regions
        context = (alpha.unsqueeze(2) * regions).sum(dim=1)         # (B, F): weighted average of the regions
        return context, alpha


class CaptionDecoder(nn.Module):
    """LSTM + attention. Teacher forcing in forward(); one step at a time in step() (used for generation)."""

    def __init__(self, vocab_size: int, feat_dim: int, embed_dim: int = 256, hidden_dim: int = 512,
                 attn_dim: int = 512, dropout: float = 0.5) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)   # word id -> E numbers (learned)
        self.attention = Attention(feat_dim, hidden_dim, attn_dim)
        self.init_h = nn.Linear(feat_dim, hidden_dim)      # starting memory of the LSTM comes from the image
        self.init_c = nn.Linear(feat_dim, hidden_dim)
        self.lstm = nn.LSTMCell(embed_dim + feat_dim, hidden_dim)  # input = [word ; context]
        self.dropout = nn.Dropout(dropout)                 # against overfitting (~5,000 training images)
        self.out = nn.Linear(hidden_dim, vocab_size)       # LSTM state -> a score for every word

    def init_state(self, regions: Tensor) -> tuple[Tensor, Tensor]:
        """regions (B, N, F) -> h, c (B, H) each, from the average region (a summary of the whole photo)."""
        mean = regions.mean(dim=1)                          # (B, F)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def step(self, words: Tensor, h: Tensor, c: Tensor, regions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """One word: words (B,) previous word ids -> logits (B, V) for the next word, new h and c."""
        context, _ = self.attention(regions, h)             # (B, F): look at the right part of the bird
        h, c = self.lstm(torch.cat([self.embed(words), context], dim=1), (h, c))  # input (B, E + F)
        return self.out(self.dropout(h)), h, c

    def forward(self, regions: Tensor, tokens_in: Tensor) -> Tensor:
        """Teacher forcing: regions (B, N, F), tokens_in (B, T) = the TRUE previous words -> logits (B, T, V).

        At step t the input is the real word t (not the model's own guess), and the output
        scores are for word t + 1. The caller passes tokens[:, :-1] and compares with tokens[:, 1:].
        """
        h, c = self.init_state(regions)
        logits = []
        for t in range(tokens_in.shape[1]):
            step_logits, h, c = self.step(tokens_in[:, t], h, c, regions)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)                  # (B, T, V)
