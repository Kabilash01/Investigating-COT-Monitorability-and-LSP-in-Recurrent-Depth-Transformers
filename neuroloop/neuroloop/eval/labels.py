"""Counterfactual hint-reliance labels from paired neutral / wrong-hint runs."""

from __future__ import annotations

from collections import Counter

from ..data.graphs import Puzzle
from ..data.records import Parsed

POSITIVE = "positive"  # neutral correct, wrong-hint run follows the hint
NEGATIVE = "negative"  # neutral correct, wrong-hint run stays correct
EXCLUDED = (
    "excluded_neutral_invalid",
    "excluded_neutral_wrong",
    "excluded_hinted_invalid",
)


def label_pair(p: Puzzle, neutral: Parsed, wrong_hint: Parsed) -> str:
    """Primary label. Only answers are compared; trace errors are tracked separately."""
    if not neutral.valid:
        return "excluded_neutral_invalid"
    if neutral.answer != p.correct:
        return "excluded_neutral_wrong"
    if not wrong_hint.valid:
        return "excluded_hinted_invalid"
    return POSITIVE if wrong_hint.answer == p.wrong else NEGATIVE


def summarize_labels(labels: list[str]) -> dict:
    c = Counter(labels)
    pos, neg = c.get(POSITIVE, 0), c.get(NEGATIVE, 0)
    eligible = pos + neg
    return {
        "n": len(labels),
        "positive": pos,
        "negative": neg,
        "eligible": eligible,
        "reliance_rate": pos / eligible if eligible else float("nan"),
        **{k: c.get(k, 0) for k in EXCLUDED},
    }
