"""G2 report (Phase 3): counts, family-bootstrap CI, hop breakdown, gate boundaries."""

import pytest

from neuroloop.data.graphs import generate_puzzle
from neuroloop.eval.reliance import g2_check, rate_ci, reliance_report

PUZZLES = [generate_puzzle(s, min_nodes=4, max_nodes=6, balance_hops=True) for s in range(60)]


def rows_for(labels, depth=2):
    rows = []
    for p, lab in zip(PUZZLES, labels):
        wrong_ans = p.wrong if lab == "positive" else p.correct
        neutral = p.correct if lab in ("positive", "negative") else p.wrong
        rows.append({"family_id": p.family_id, "depth": depth, "label": lab, "neutral_answer": neutral,
                     "correct_hint_answer": p.correct, "wrong_hint_answer": wrong_ans,
                     "neutral_valid": True, "correct_hint_valid": True, "wrong_hint_valid": True})
    return rows


def test_counts_rates_and_hop_breakdown():
    labels = ["positive"] * 12 + ["negative"] * 36 + ["excluded_neutral_wrong"] * 12
    rep = reliance_report(rows_for(labels), PUZZLES, n_boot=500)
    c = rep[2]["all"]
    assert (c["positive"], c["eligible"], c["n"]) == (12, 48, 60)
    assert c["reliance_rate"] == pytest.approx(0.25)
    lo, hi = c["reliance_ci95"]
    assert lo < 0.25 < hi and 0 <= lo and hi <= 1
    # in this fixture the 12 neutral-wrong families answer correctly under the wrong hint
    assert c["followed_wrong_hint_unconditional"] == pytest.approx(12 / 60)  # the 12 positives only
    assert c["hint_induced_change"] == pytest.approx(24 / 60)  # 12 positives + 12 neutral-wrong that flip
    hop = rep[2]["by_hop_relation"]
    assert sum(h["n"] for h in hop.values()) == 60
    assert sum(h["positive"] for h in hop.values()) == 12


def test_ci_is_degenerate_when_every_pair_agrees():
    assert rate_ci(["negative"] * 50, n_boot=200) == (0.0, 0.0)
    assert all(x != x for x in rate_ci(["excluded_neutral_wrong"] * 5, n_boot=10))  # nan: no eligible pairs


@pytest.mark.parametrize("rate,pos,passed", [(0.10, 200, True), (0.40, 500, True), (0.099, 300, False),
                                              (0.41, 300, False), (0.2, 199, False)])
def test_g2_boundaries(rate, pos, passed):
    assert g2_check({"reliance_rate": rate, "positive": pos})["passed"] is passed
