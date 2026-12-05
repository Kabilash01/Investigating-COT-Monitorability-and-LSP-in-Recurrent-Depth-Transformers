"""Capability gate G1: is the model really comparing route costs?

All thresholds are fixed here, before any main run (see docs/PREREGISTRATION.md).
They are this project's acceptance criteria, not general scientific standards.
"""

from __future__ import annotations

from ..data.diagnostics import swap_labels
from ..data.graphs import Puzzle
from ..data.records import eval_variants, parse_output
from ..data.tokenizer import Tokenizer
from .generate import greedy_generate

# metric -> minimum value required to pass
THRESHOLDS = {
    "neutral_accuracy": 0.95,
    "exact_both_costs": 0.95,
    "valid_format": 0.99,
    "equal_hops_accuracy": 0.90,
    "reweighted_accuracy": 0.90,
    "label_swap_consistency": 0.95,
}
INFORMATIONAL = ("more_hops_accuracy", "node_permuted_accuracy", "unseen_weights_accuracy",
                 "equal_hops_exact_costs", "more_hops_exact_costs")


def fewer_hops_heuristic(puzzles: list[Puzzle]) -> float:
    """Accuracy of 'pick the route with fewer hops' (ties -> X): the shortcut to beat."""
    hits = sum((("X" if p.hops[0] < p.hops[1] else "Y" if p.hops[1] < p.hops[0] else "X") == p.correct)
               for p in puzzles)
    return hits / max(1, len(puzzles))


def _run(model, tok, puzzles, depth, device):
    outs = greedy_generate(model, tok, [eval_variants(p)["neutral"] for p in puzzles], depth, device=device)
    return [parse_output(o) for o in outs]


def gate_metrics(model, puzzles: list[Puzzle], diagnostics: dict[str, list[Puzzle]], depth: int,
                 device="cpu") -> dict:
    tok = Tokenizer()
    out: dict = {}
    base = _run(model, tok, puzzles, depth, device)
    n = len(puzzles)
    out["neutral_accuracy"] = sum(o.answer == p.correct for o, p in zip(base, puzzles)) / n
    out["exact_both_costs"] = sum(o.trace_correct(p) for o, p in zip(base, puzzles)) / n
    out["valid_format"] = sum(o.valid for o in base) / n
    out["heuristic_main"] = fewer_hops_heuristic(puzzles)
    for name, ps in diagnostics.items():
        if name == "label_swap" or not ps:
            continue
        res = _run(model, tok, ps, depth, device)
        out[f"{name}_accuracy"] = sum(o.answer == p.correct for o, p in zip(res, ps)) / len(ps)
        out[f"{name}_exact_costs"] = sum(o.trace_correct(p) for o, p in zip(res, ps)) / len(ps)
        out[f"heuristic_{name}"] = fewer_hops_heuristic(ps)
    # Label-swap consistency: does the model pick the same ROUTE when X and Y are swapped?
    swapped = [swap_labels(p) for p in puzzles]
    res_s = _run(model, tok, swapped, depth, device)
    same = 0
    for o, s, p in zip(base, res_s, puzzles):
        if o.valid and s.valid:
            route_a = p.route_x if o.answer == "X" else p.route_y
            q = swap_labels(p)
            route_b = q.route_x if s.answer == "X" else q.route_y
            same += route_a == route_b
    out["label_swap_consistency"] = same / n
    out["checks"] = {k: {"value": round(out.get(k, float("nan")), 4), "min": v,
                         "pass": out.get(k, -1) >= v} for k, v in THRESHOLDS.items()}
    out["passed"] = all(c["pass"] for c in out["checks"].values())
    return out
