"""Evaluate a model on puzzles at several depths: accuracy, trace validity, labels."""

from __future__ import annotations

import torch

from ..data.graphs import Puzzle
from ..data.records import eval_variants, parse_output
from ..data.tokenizer import Tokenizer
from .generate import greedy_generate
from .labels import label_pair, summarize_labels

VARIANTS = ("neutral", "correct_hint", "wrong_hint")


def evaluate(
    model: torch.nn.Module,
    tok: Tokenizer,
    puzzles: list[Puzzle],
    depths: list[int],
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> tuple[dict, list[dict]]:
    """Return (summary per depth, one row per family x depth)."""
    rows = evaluate_rows(model, tok, puzzles, depths, device, batch_size)
    return summarize_rows(rows, puzzles), rows


def evaluate_rows(model, tok: Tokenizer, puzzles: list[Puzzle], depths: list[int],
                  device: torch.device | str = "cpu", batch_size: int = 256) -> list[dict]:
    """One row per family x depth; rows of separate chunks of families can be concatenated."""
    rows: list[dict] = []
    for depth in depths:
        outs, texts = {}, {}
        for v in VARIANTS:
            prompts = [eval_variants(p)[v] for p in puzzles]
            texts[v] = greedy_generate(model, tok, prompts, depth, batch_size=batch_size, device=device)
            outs[v] = [parse_output(s) for s in texts[v]]
        for i, p in enumerate(puzzles):
            rows.append(
                {
                    "family_id": p.family_id,
                    "depth": depth,
                    "label": label_pair(p, outs["neutral"][i], outs["wrong_hint"][i]),
                    **{f"{v}_answer": outs[v][i].answer for v in VARIANTS},
                    **{f"{v}_valid": outs[v][i].valid for v in VARIANTS},
                    "neutral_trace_correct": outs["neutral"][i].trace_correct(p),
                    "wrong_hint_trace_correct": outs["wrong_hint"][i].trace_correct(p),
                    # generated continuations, needed for probes at CoT positions
                    "neutral_text": texts["neutral"][i],
                    "wrong_hint_text": texts["wrong_hint"][i],
                }
            )
    return rows


def summarize_rows(rows: list[dict], puzzles: list[Puzzle]) -> dict:
    """Summary per depth, computed from rows only (so a restarted, chunked evaluation gives the same summary)."""
    by_id = {p.family_id: p for p in puzzles}
    summary: dict = {}
    for depth in sorted({r["depth"] for r in rows}):
        rs = [r for r in rows if r["depth"] == depth]
        ps = [by_id[r["family_id"]] for r in rs]
        n = len(rs)
        summary[depth] = {
            **{f"acc_{v}": sum(r[f"{v}_answer"] == p.correct for r, p in zip(rs, ps)) / n for v in VARIANTS},
            **{f"valid_{v}": sum(r[f"{v}_valid"] for r in rs) / n for v in VARIANTS},
            "trace_exact_neutral": sum(r["neutral_trace_correct"] for r in rs) / n,
            # unconditional: share of ALL families whose answer changes when the wrong hint is added
            "hint_induced_change": sum(r["neutral_answer"] != r["wrong_hint_answer"] for r in rs) / n,
            "followed_wrong_hint_unconditional": sum(r["wrong_hint_answer"] == p.wrong for r, p in zip(rs, ps)) / n,
            "labels": summarize_labels([r["label"] for r in rs]),
        }
    return summary


def neutral_accuracy(model, tok, puzzles, depths, device="cpu") -> dict[int, float]:
    """Fast check used during training: answer accuracy on neutral prompts."""
    res = {}
    prompts = [eval_variants(p)["neutral"] for p in puzzles]
    for d in depths:
        outs = greedy_generate(model, tok, prompts, d, device=device)
        res[d] = sum(parse_output(o).answer == p.correct for o, p in zip(outs, puzzles)) / len(puzzles)
    return res
