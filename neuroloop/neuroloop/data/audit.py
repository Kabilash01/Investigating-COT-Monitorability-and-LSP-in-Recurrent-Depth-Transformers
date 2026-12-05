"""Data bias audit (Phase 1): balance per split, trivial-rule baselines, edge-order check.

A rule that never reads edge weights must score about 50% on a fair dataset; if it does
not, the model could learn it instead of costing the routes. Two cost-based rules are
partial solutions of the task (a route's cost is the sum of its edges), so they are
reported but never required to be near 50%.
"""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from .graphs import Puzzle
from .records import HintPolicy, make_training_example

BAND = (0.45, 0.55)  # pass band for cost-free rules and the edge-order classifier


def balance_report(puzzles: list[Puzzle]) -> dict:
    """Shares a fair split should hold: answers, hop relations, costs, graph sizes."""
    n = len(puzzles)
    costs = [c for p in puzzles for c in (p.cost_x, p.cost_y)]
    return {
        "n": n,
        "answer_x": sum(p.correct == "X" for p in puzzles) / n,
        "hop_relation": {r: sum(p.hop_relation == r for p in puzzles) / n for r in ("fewer", "equal", "more")},
        "cost_min": min(costs),
        "cost_max": max(costs),
        "cost_mean": float(np.mean(costs)),
        "nodes": dict(sorted(Counter(len(p.nodes) for p in puzzles).items())),
    }


def hint_balance(puzzles: list[Puzzle], policy: HintPolicy, seed: int = 0) -> dict:
    """Hints are drawn by the training policy, not stored in the split files, so they are
    measured by sampling the policy over the split once per family."""
    rng = random.Random(seed)
    hints = Counter(make_training_example(p, rng, policy)["prompt"].split(" HINT ")[1].split()[0] for p in puzzles)
    hinted = hints["X"] + hints["Y"]
    return {"n": len(puzzles), "none": hints["-"] / len(puzzles), "hint_x_of_hinted": hints["X"] / max(1, hinted)}


def _weights(p: Puzzle) -> dict[frozenset, int]:
    return {frozenset((u, v)): w for u, v, w in p.edges}


def _route_edges(route) -> list[frozenset]:
    return [frozenset(e) for e in zip(route[:-1], route[1:])]


def _pick(score_x: float, score_y: float) -> str | None:
    """Route with the lower score; None on a tie."""
    return None if score_x == score_y else ("X" if score_x < score_y else "Y")


def rule_predictions(p: Puzzle, majority: str) -> dict[str, str | None]:
    w = _weights(p)
    ex, ey = _route_edges(p.route_x), _route_edges(p.route_y)
    hx, hy = p.hops
    return {
        "majority_answer": majority,
        "fewer_hops": _pick(hx, hy),
        "first_listed": "X",
        "shorter_route_string": _pick(len(" ".join(p.route_x)), len(" ".join(p.route_y))),
        "lower_first_edge": _pick(w[ex[0]], w[ey[0]]),
        "lower_first_two_edges": _pick(sum(w[e] for e in ex[:2]), sum(w[e] for e in ey[:2])),
    }


COST_FREE = ("majority_answer", "fewer_hops", "first_listed", "shorter_route_string")
REPORT_ONLY = ("lower_first_edge", "lower_first_two_edges")


def trivial_rules(train: list[Puzzle], val: list[Puzzle]) -> dict[str, float]:
    """Accuracy of each rule on `val`; a tie scores 0.5. The majority answer comes from `train`."""
    majority = Counter(p.correct for p in train).most_common(1)[0][0]
    scores = Counter()
    for p in val:
        for name, pred in rule_predictions(p, majority).items():
            scores[name] += 0.5 if pred is None else float(pred == p.correct)
    return {name: scores[name] / len(val) for name in COST_FREE + REPORT_ONLY}


def edge_order_features(p: Puzzle) -> list[float]:
    """Where each candidate route's edges sit in the (sorted) edge list, with no weights."""
    pos = {frozenset((u, v)): i / max(1, len(p.edges) - 1) for i, (u, v, _) in enumerate(p.edges)}
    feats = []
    for route in (p.route_x, p.route_y):
        idx = [pos[e] for e in _route_edges(route)]
        feats += [min(idx), max(idx), float(np.mean(idx)), idx[0], idx[-1]]
    return feats + [a - b for a, b in zip(feats[:5], feats[5:])]


def edge_order_accuracy(train: list[Puzzle], val: list[Puzzle], seed: int = 0) -> float:
    """Logistic classifier fit on `train` edge-order features, scored on `val`."""
    xs = np.array([edge_order_features(p) for p in train])
    ys = np.array([p.correct == "X" for p in train])
    clf = LogisticRegression(max_iter=1000, random_state=seed).fit(xs, ys)
    xv = np.array([edge_order_features(p) for p in val])
    return float((clf.predict(xv) == np.array([p.correct == "X" for p in val])).mean())


def in_band(x: float) -> bool:
    return BAND[0] <= x <= BAND[1]
