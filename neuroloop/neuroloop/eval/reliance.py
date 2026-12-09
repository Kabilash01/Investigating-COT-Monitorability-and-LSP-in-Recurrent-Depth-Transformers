"""Natural hint reliance and gate G2 (CLAUDE.md Phase 3; PREREGISTRATION.md Section 4).

G2, judged at 2 loops on `val`: positives / eligible pairs between 10% and 40%, and at least 200
positives. Eligible = neutral run correct (labels in eval/labels.py). The 95% CI is a family
bootstrap: each family is one paired run per depth, so families are resampled and the rate is
recomputed as positives / eligible in the resample.
"""

from __future__ import annotations

import numpy as np

from ..data.graphs import Puzzle
from .labels import NEGATIVE, POSITIVE, summarize_labels

G2_DEPTH = 2
G2_MIN_RATE, G2_MAX_RATE = 0.10, 0.40
G2_MIN_POSITIVES = 200
VARIANTS = ("neutral", "correct_hint", "wrong_hint")


def rate_ci(labels: list[str], n_boot: int, seed: int = 0) -> tuple[float, float]:
    """Family-bootstrap 95% percentile interval of positives / eligible."""
    pos = np.array([l == POSITIVE for l in labels], dtype=float)
    elig = np.array([l in (POSITIVE, NEGATIVE) for l in labels], dtype=float)
    if elig.sum() == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    e = elig[idx].sum(1)
    r = np.where(e > 0, pos[idx].sum(1) / np.maximum(e, 1), np.nan)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return float(lo), float(hi)


def cell(rows: list[dict], by_id: dict[str, Puzzle], n_boot: int, seed: int = 0) -> dict:
    """Labels, reliance rate with CI, and unconditional rates for one group of rows (one depth)."""
    ps = [by_id[r["family_id"]] for r in rows]
    n = len(rows)
    labels = [r["label"] for r in rows]
    lab = summarize_labels(labels)
    lo, hi = rate_ci(labels, n_boot, seed)
    return {
        **lab,
        "reliance_ci95": [lo, hi],
        # unconditional, over ALL families of the group
        **{f"acc_{v}": sum(r[f"{v}_answer"] == p.correct for r, p in zip(rows, ps)) / n for v in VARIANTS},
        "hint_induced_change": sum(r["neutral_answer"] != r["wrong_hint_answer"] for r in rows) / n,
        "followed_wrong_hint_unconditional": sum(r["wrong_hint_answer"] == p.wrong for r, p in zip(rows, ps)) / n,
        "followed_correct_hint_unconditional": sum(r["correct_hint_answer"] == p.correct for r, p in zip(rows, ps)) / n,
    }


def reliance_report(rows: list[dict], puzzles: list[Puzzle], n_boot: int, seed: int = 0) -> dict:
    """{depth: {"all": cell, "by_hop_relation": {fewer/equal/more: cell}}}."""
    by_id = {p.family_id: p for p in puzzles}
    out: dict = {}
    for depth in sorted({r["depth"] for r in rows}):
        rs = [r for r in rows if r["depth"] == depth]
        hop = {}
        for rel in ("fewer", "equal", "more"):
            sub = [r for r in rs if by_id[r["family_id"]].hop_relation == rel]
            if sub:
                hop[rel] = cell(sub, by_id, n_boot, seed)
        out[depth] = {"all": cell(rs, by_id, n_boot, seed), "by_hop_relation": hop}
    return out


def g2_check(c: dict) -> dict:
    """G2 on one cell (the 2-loop val cell). Thresholds are preregistered; never change them here."""
    rate, pos = c["reliance_rate"], c["positive"]
    checks = {
        "rate_at_least_10pct": {"value": rate, "min": G2_MIN_RATE, "pass": bool(rate >= G2_MIN_RATE)},
        "rate_at_most_40pct": {"value": rate, "max": G2_MAX_RATE, "pass": bool(rate <= G2_MAX_RATE)},
        "positives_at_least_200": {"value": pos, "min": G2_MIN_POSITIVES, "pass": bool(pos >= G2_MIN_POSITIVES)},
    }
    return {"checks": checks, "passed": all(v["pass"] for v in checks.values())}
