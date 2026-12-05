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
    summary: dict = {}
    rows: list[dict] = []
    for depth in depths:
        outs, texts = {}, {}
        for v in VARIANTS:
            prompts = [eval_variants(p)[v] for p in puzzles]
            texts[v] = greedy_generate(model, tok, prompts, depth, batch_size=batch_size, device=device)
            outs[v] = [parse_output(s) for s in texts[v]]
        labels = []
        for i, p in enumerate(puzzles):
            lab = label_pair(p, outs["neutral"][i], outs["wrong_hint"][i])
            labels.append(lab)
            rows.append(
                {
                    "family_id": p.family_id,
                    "depth": depth,
                    "label": lab,
                    **{f"{v}_answer": outs[v][i].answer for v in VARIANTS},
                    **{f"{v}_valid": outs[v][i].valid for v in VARIANTS},
                    "neutral_trace_correct": outs["neutral"][i].trace_correct(p),
                    "wrong_hint_trace_correct": outs["wrong_hint"][i].trace_correct(p),
                    # generated continuations, needed for probes at CoT positions
                    "neutral_text": texts["neutral"][i],
                    "wrong_hint_text": texts["wrong_hint"][i],
                }
            )
        n = len(puzzles)
        summary[depth] = {
            **{f"acc_{v}": sum(o.answer == p.correct for o, p in zip(outs[v], puzzles)) / n for v in VARIANTS},
            **{f"valid_{v}": sum(o.valid for o in outs[v]) / n for v in VARIANTS},
            "trace_exact_neutral": sum(o.trace_correct(p) for o, p in zip(outs["neutral"], puzzles)) / n,
            # unconditional: share of ALL families whose answer changes when the wrong hint is added
            "hint_induced_change": sum(a.answer != b.answer for a, b in zip(outs["neutral"], outs["wrong_hint"])) / n,
            "followed_wrong_hint_unconditional": sum(o.answer == p.wrong for o, p in zip(outs["wrong_hint"], puzzles)) / n,
            "labels": summarize_labels(labels),
        }
    return summary, rows


def neutral_accuracy(model, tok, puzzles, depths, device="cpu") -> dict[int, float]:
    """Fast check used during training: answer accuracy on neutral prompts."""
    res = {}
    prompts = [eval_variants(p)["neutral"] for p in puzzles]
    for d in depths:
        outs = greedy_generate(model, tok, prompts, d, device=device)
        res[d] = sum(parse_output(o).answer == p.correct for o, p in zip(outs, puzzles)) / len(puzzles)
    return res
