"""Tests for BLEU and ROUGE-L (src/evaluation/caption_metrics.py) on tiny hand-checked examples."""

import pytest

from src.evaluation.caption_metrics import (
    bleu,
    caption_scores,
    lcs_length,
    rouge_l,
    rouge_l_single,
    variety,
)

# Tiny examples have no 3- or 4-word matches, so nltk warns that BLEU-3/4 are 0. Expected here.
pytestmark = pytest.mark.filterwarnings("ignore:\\nThe hypothesis contains 0 counts:UserWarning")


def test_identical_caption_scores_one():
    hyp = ["this bird has a red crown and black wings"]
    refs = [["this bird has a red crown and black wings", "a small bird with a red head"]]
    s = caption_scores(hyp, refs)
    for name in ("bleu1", "bleu2", "bleu3", "bleu4", "rougeL"):
        assert s[name] == pytest.approx(1.0)


def test_bleu1_clips_repeated_words():
    # "the" appears 2 times in the reference, so only 2 of the 7 "the"s count: precision 2/7.
    # Hypothesis length 7 = reference length 7, so there is no brevity penalty.
    s = bleu(["the the the the the the the"], [["the cat is on the mat ."]])
    assert s["bleu1"] == pytest.approx(2 / 7)


def test_bleu_counts_a_word_found_in_any_reference():
    # Each word is in one reference or the other -> unigram precision 4/4. The hypothesis (4 words)
    # is longer than the closest reference (3 words), so there is no brevity penalty.
    s = bleu(["red bird blue wings"], [["a red bird", "with blue wings"]])
    assert s["bleu1"] == pytest.approx(1.0)


def test_bleu_brevity_penalty_lowers_short_captions():
    ref = [["this bird has a red crown and black wings"]]
    full = bleu(["this bird has a red crown and black wings"], ref)["bleu1"]
    short = bleu(["this bird has"], ref)["bleu1"]  # all 3 words right, but much too short
    assert full == pytest.approx(1.0)
    assert short < 0.5


def test_lcs_length_allows_gaps_but_keeps_order():
    assert lcs_length(["a", "b", "c", "d"], ["a", "x", "c", "y", "d"]) == 3   # a c d
    assert lcs_length(["a", "b", "c"], ["c", "b", "a"]) == 1         # order matters
    assert lcs_length([], ["a", "b"]) == 0


def test_rouge_l_single_hand_computed():
    # LCS("small red bird", "a small bird that is red") = "small bird" (2 words)
    # precision 2/3, recall 2/6 -> F = 2 * (2/3) * (1/3) / (2/3 + 1/3) = 4/9
    assert rouge_l_single("small red bird", "a small bird that is red") == pytest.approx(4 / 9)
    assert rouge_l_single("blue", "red bird") == 0.0


def test_rouge_l_takes_best_reference_then_averages_images():
    hyps = ["red bird", "blue bird"]
    refs = [["red bird", "green fish"], ["yellow cat"]]  # image 1: 1.0 (best ref), image 2: 0.0
    assert rouge_l(hyps, refs) == pytest.approx(0.5)


def test_mismatched_or_empty_inputs_raise():
    with pytest.raises(ValueError):
        bleu(["a"], [])
    with pytest.raises(ValueError):
        rouge_l(["a"], [[]])


def test_variety_counts_different_captions_and_exact_copies():
    hyps = ["a red bird", "a red bird", "a  blue bird", "a green bird"]
    refs = [["a red bird"], ["a red bird with wings"], ["a blue bird"], ["a yellow bird"]]
    v = variety(hyps, refs)
    assert v["unique_captions"] == 3        # "a red bird" twice counts once
    assert v["exact_match"] == pytest.approx(2 / 4)  # images 1 and 3 (extra spaces do not matter)
