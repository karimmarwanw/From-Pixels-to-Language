"""Quick checks for the captioning vocabulary (src/data/vocab.py)."""

from src.data.vocab import SPECIAL_TOKENS, Vocab

CAPTIONS = [
    "a small red bird",
    "a small bird with a red crown",
    "a bird with blue wings",
    "reacing bird",  # "reacing" (a typo) occurs once
]


def test_special_ids_are_fixed_and_rare_words_dropped():
    vocab = Vocab.build(CAPTIONS, min_freq=2)
    assert vocab.itos[:4] == SPECIAL_TOKENS
    assert (vocab.pad_id, vocab.bos_id, vocab.eos_id, vocab.unk_id) == (0, 1, 2, 3)
    # Most frequent first: "a" (4) and "bird" (4) tie -> alphabetical; then red, small, with (2 each).
    assert vocab.itos[4:] == ["a", "bird", "red", "small", "with"]
    assert len(vocab) == 9


def test_encode_decode_round_trip():
    vocab = Vocab.build(CAPTIONS, min_freq=1)
    ids = vocab.encode("a small red bird")
    assert ids[0] == vocab.bos_id and ids[-1] == vocab.eos_id
    assert len(ids) == 4 + 2
    assert vocab.decode(ids) == "a small red bird"


def test_unknown_word_becomes_unk():
    vocab = Vocab.build(CAPTIONS, min_freq=2)
    ids = vocab.encode("a reacing bird")  # "reacing" was dropped (seen once)
    assert ids[2] == vocab.unk_id
    assert vocab.decode(ids) == "a <unk> bird"


def test_decode_stops_at_eos_and_skips_padding():
    vocab = Vocab.build(CAPTIONS, min_freq=1)
    ids = vocab.encode("a red bird") + [vocab.pad_id] * 3 + vocab.encode("small")
    assert vocab.decode(ids) == "a red bird"


def test_save_load_gives_same_ids(tmp_path):
    vocab = Vocab.build(CAPTIONS, min_freq=2)
    loaded = Vocab.load(vocab.save(tmp_path / "vocab.json"))
    assert loaded.itos == vocab.itos
    assert loaded.min_freq == 2
    assert loaded.encode("a small blue bird") == vocab.encode("a small blue bird")
