"""Word <-> id vocabulary for captioning (Milestone 2).

Built from the cleaned captions of the TRAIN part of the split only (never val or test), so
no word seen only in validation captions shapes the model's vocabulary.

Captions are expected to be cleaned already (src/data/captions.py: lowercase, no punctuation),
so a caption's words are simply `caption.split()`.
"""

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]  # fixed ids 0, 1, 2, 3


def count_words(captions: Iterable[str]) -> Counter:
    """How many times each word occurs across the (cleaned) captions."""
    counts: Counter = Counter()
    for caption in captions:
        counts.update(caption.split())
    return counts


class Vocab:
    """Maps words to ids and back. Ids 0-3 are <pad> <bos> <eos> <unk>; real words follow.

    Words are ordered by frequency (most frequent first), ties alphabetically, so the same
    captions and min_freq always give the same ids.
    """

    def __init__(self, words: Sequence[str], min_freq: int) -> None:
        self.itos: list[str] = SPECIAL_TOKENS + [w for w in words if w not in SPECIAL_TOKENS]
        self.stoi: dict[str, int] = {w: i for i, w in enumerate(self.itos)}
        self.min_freq = min_freq

    @classmethod
    def build(cls, captions: Iterable[str], min_freq: int) -> "Vocab":
        """Keep every word that occurs at least `min_freq` times; rarer words become <unk>."""
        counts = count_words(captions)
        kept = [w for w, n in counts.items() if n >= min_freq]
        kept.sort(key=lambda w: (-counts[w], w))
        return cls(kept, min_freq)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, caption: str) -> list[int]:
        """'small red bird' -> [bos, id(small), id(red), id(bird), eos]. Unknown words -> unk_id."""
        ids = [self.stoi.get(w, self.unk_id) for w in caption.split()]
        return [self.bos_id] + ids + [self.eos_id]

    def decode(self, ids: Iterable[int]) -> str:
        """Ids -> caption. Stops at the first <eos>; skips <pad> and <bos>. Accepts a list or a 1-D tensor."""
        words = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            words.append(self.itos[i])
        return " ".join(words)

    def save(self, path: str | Path) -> Path:
        """Write the vocabulary to JSON (the list of words in id order)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"min_freq": self.min_freq, "size": len(self), "itos": self.itos}
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        """Read a vocabulary written by `save`; ids are exactly the same."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["itos"][len(SPECIAL_TOKENS):], payload["min_freq"])
