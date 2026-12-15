"""Captioning metrics: BLEU-1..4 and ROUGE-L, each generated caption scored against ALL its references.

Inputs (same for both):
    hyps  list[str]        one generated caption per image, e.g. "this bird has a red crown"
    refs  list[list[str]]  the cleaned human captions of that image (7-10 of them, not always 10)
Captions are already lowercased and cleaned (src/data/captions.py), so tokens = str.split().

What each metric measures (for the report):
    BLEU-n   Precision of n-grams: of the word sequences of length 1..n in the generated caption,
             the share that also appear in at least one reference. A word only counts as often
             as it appears in a single reference ("clipped" counts), so repeating "bird bird bird"
             does not help. BLEU-n is the geometric mean of the 1..n-gram precisions, times a
             brevity penalty that punishes captions shorter than the closest reference length.
             BLEU-1 ~ "are the right words there", BLEU-4 ~ "are the right 4-word phrases there".
             Computed at CORPUS level (n-gram counts summed over all images, then divided), as in
             Papineni et al. 2002 and the COCO caption toolkit, not as an average of per-image scores.
    ROUGE-L  Based on the longest common subsequence (LCS): the longest list of words that appear in
             both captions in the same order, gaps allowed. Recall = LCS / reference length,
             precision = LCS / generated length, F = their harmonic mean. Per image we keep the
             best F over its references, then average over images. It rewards getting the
             sentence structure in the right order, not just the right words.

    Variety  BLEU and ROUGE-L only measure overlap with the references, so a model that writes the same
             safe sentence for many birds can still score high. Two numbers make that visible:
             unique_captions = how many DIFFERENT captions were generated (out of n images), and
             exact_match = share of images whose generated caption is word for word one of its references
             (those images get a perfect BLEU and ROUGE-L).

All scores are in [0, 1]; higher is better. Human captions of the same bird differ a lot, so even
a perfect model would score well below 1 (one reference vs the others is a useful ceiling).
"""

from collections.abc import Sequence

from nltk.translate.bleu_score import corpus_bleu

BLEU_WEIGHTS = {
    "bleu1": (1.0,),
    "bleu2": (1 / 2, 1 / 2),
    "bleu3": (1 / 3, 1 / 3, 1 / 3),
    "bleu4": (1 / 4, 1 / 4, 1 / 4, 1 / 4),
}


def _check(hyps: Sequence[str], refs: Sequence[Sequence[str]]) -> None:
    if len(hyps) != len(refs):
        raise ValueError(f"{len(hyps)} generated captions but {len(refs)} reference lists")
    if not hyps:
        raise ValueError("No captions to score")
    if any(len(r) == 0 for r in refs):
        raise ValueError("Every image needs at least one reference caption")


def bleu(hyps: Sequence[str], refs: Sequence[Sequence[str]]) -> dict[str, float]:
    """Corpus BLEU-1..4 -> {"bleu1": ..., "bleu4": ...}. No smoothing: at corpus level every n-gram order
    has thousands of matches, so smoothing would only change the score for a tiny test corpus."""
    _check(hyps, refs)
    hyp_tokens = [h.split() for h in hyps]
    ref_tokens = [[r.split() for r in rs] for rs in refs]
    return {name: float(corpus_bleu(ref_tokens, hyp_tokens, weights=w)) for name, w in BLEU_WEIGHTS.items()}


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence of two token lists (dynamic programming, O(len(a) * len(b)))."""
    prev = [0] * (len(b) + 1)  # prev[j] = LCS of a[:i-1] and b[:j]
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_single(hyp: str, ref: str) -> float:
    """ROUGE-L F-score (harmonic mean of LCS precision and recall) of one caption against one reference."""
    h, r = hyp.split(), ref.split()
    lcs = lcs_length(h, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(h), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def rouge_l_per_image(hyps: Sequence[str], refs: Sequence[Sequence[str]]) -> list[float]:
    """Per image: the best ROUGE-L F over its references (so one close human caption is enough)."""
    _check(hyps, refs)
    return [max(rouge_l_single(h, r) for r in rs) for h, rs in zip(hyps, refs)]


def rouge_l(hyps: Sequence[str], refs: Sequence[Sequence[str]]) -> float:
    """Mean over images of the per-image ROUGE-L F (best reference)."""
    scores = rouge_l_per_image(hyps, refs)
    return sum(scores) / len(scores)


def variety(hyps: Sequence[str], refs: Sequence[Sequence[str]]) -> dict[str, float]:
    """{"unique_captions": number of different generated captions, "exact_match": share of images whose
    caption is word for word one of its references}. Captions are compared as token lists (str.split)."""
    _check(hyps, refs)
    hyp_tokens = [tuple(h.split()) for h in hyps]
    exact = sum(h in {tuple(r.split()) for r in rs} for h, rs in zip(hyp_tokens, refs))
    return {"unique_captions": len(set(hyp_tokens)), "exact_match": exact / len(hyps)}


def caption_scores(hyps: Sequence[str], refs: Sequence[Sequence[str]]) -> dict[str, float]:
    """All captioning metrics at once: {"bleu1".."bleu4", "rougeL", "unique_captions", "exact_match"}."""
    return {**bleu(hyps, refs), "rougeL": rouge_l(hyps, refs), **variety(hyps, refs)}
