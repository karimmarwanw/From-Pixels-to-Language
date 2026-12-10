"""Task model for captioning = frozen Encoder + CaptionDecoder (relay contract, Milestone 2).

    forward(images, tokens[:, :-1]) -> logits (B, T-1, V)   training (teacher forcing)
    generate(images, max_len, method="greedy" | "beam", beam_size) -> list[list[int]]   inference, word by word

The encoder is always frozen (project description, Task 2.2): only the decoder learns.
Its deepest feature map (B, F, h, w) is cut into h * w regions (7 x 7 = 49 for ResNet50 at 224 px).
"""

import torch
from torch import Tensor, nn

from src.models.encoders.base import Encoder
from src.models.heads.caption_decoder import CaptionDecoder


class Captioner(nn.Module):
    def __init__(self, encoder: Encoder, decoder: CaptionDecoder, bos_id: int, eos_id: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.bos_id = bos_id  # every caption starts with <bos>
        self.eos_id = eos_id  # the model writes <eos> when the caption is finished

    def regions(self, images: Tensor) -> Tensor:
        """images (B, 3, H, W) -> regions (B, N, F): one F-number description per region of the image."""
        with torch.no_grad():  # frozen encoder: no gradients needed, saves memory and time
            fmap = self.encoder(images).features[-1]   # (B, F, h, w), deepest map
        return fmap.flatten(2).transpose(1, 2)         # (B, F, h*w) -> (B, N = h*w, F)

    def forward(self, images: Tensor, tokens_in: Tensor) -> Tensor:
        """images (B, 3, H, W), tokens_in (B, T) true previous words -> logits (B, T, V)."""
        return self.decoder(self.regions(images), tokens_in)

    @torch.no_grad()
    def generate(self, images: Tensor, max_len: int = 40, method: str = "greedy", beam_size: int = 3) -> list[list[int]]:
        """Write one caption per image, word by word.

        method="greedy": start from <bos>, always take the most likely next word, feed it back in.
        method="beam":   keep the beam_size best partial captions at every step (see _beam_one).
        Returns one list of word ids per image: the words after <bos>, up to and including the
        first <eos>. max_len is only a safety stop (train captions: 17 tokens on average, 99% <= 34).
        """
        regions = self.regions(images)
        if method == "beam":
            return [self._beam_one(regions[i:i + 1], max_len, beam_size) for i in range(images.shape[0])]
        if method != "greedy":
            raise ValueError(f"method must be 'greedy' or 'beam', got {method!r}")
        h, c = self.decoder.init_state(regions)
        words = torch.full((images.shape[0],), self.bos_id, dtype=torch.long, device=images.device)  # (B,)
        captions = [[] for _ in range(images.shape[0])]
        finished = [False] * images.shape[0]
        for _ in range(max_len):
            logits, h, c = self.decoder.step(words, h, c, regions)
            words = logits.argmax(dim=1)                    # (B,): the most likely word for each image
            for i, w in enumerate(words.tolist()):
                if not finished[i]:
                    captions[i].append(w)
                    finished[i] = w == self.eos_id
            if all(finished):  # every caption has its <eos>: stop early
                break
        return captions

    def _beam_one(self, regions: Tensor, max_len: int, k: int) -> list[int]:
        """Beam search for ONE image, regions (1, N, F).

        Every beam = (words so far, total log-probability, LSTM state h, c). At each step every beam
        is extended by its k most likely next words, and only the k best of all those candidates
        survive. A candidate ending in <eos> is finished and put aside. At the end, the finished
        caption with the best AVERAGE log-probability per word wins: with the plain total, every
        extra word multiplies in a probability < 1, so beam search would prefer very short captions.
        With k = 1 this is exactly greedy decoding.
        """
        h, c = self.decoder.init_state(regions)
        beams = [([], 0.0, h, c)]
        finished = []
        for _ in range(max_len):
            candidates = []
            for words, score, h, c in beams:
                prev = torch.tensor([words[-1] if words else self.bos_id], device=regions.device)  # (1,)
                logits, h2, c2 = self.decoder.step(prev, h, c, regions)
                log_probs = torch.log_softmax(logits[0], dim=0)          # (V,): log of each word's probability
                top = log_probs.topk(k)
                for lp, w in zip(top.values.tolist(), top.indices.tolist()):
                    candidates.append((words + [w], score + lp, h2, c2))  # adding logs = multiplying probabilities
            candidates.sort(key=lambda b: b[1], reverse=True)
            beams = []
            for cand in candidates[:k]:  # the k best partial captions survive
                (finished if cand[0][-1] == self.eos_id else beams).append(cand)
            if not beams:  # every surviving caption has ended
                break
        finished += beams  # captions that hit max_len without <eos>
        return max(finished, key=lambda b: b[1] / len(b[0]))[0]
