"""Factorial memory patching for models whose only cross-loop channel is memory KV
(U-MoLT and molt_kv).

For each hint-following family, two inputs are built that differ ONLY in the hint
token: W (wrong hint) and N (no hint). Both get the same teacher-forced, truthful
trace, so text before the answer is identical:

    <bos> prompt(hint) SOLVE TRACE X cx ; Y cy ANSWER   -> read the answer distribution here

The answer margin is log p(correct) - log p(hinted) at the final position, from the
last loop (and, as a sanity check, loop 1, which memory cannot affect).

2 x 2 design (current input x source of the memory read in loops r >= 2):
    A  input W, memory from W   (the unpatched wrong-hint run)
    B  input W, memory from N
    C  input N, memory from W
    D  input N, memory from N   (the unpatched neutral run)
Contrasts: memory effect given W input = B - A; memory effect given N input = D - C;
input effect given W memory = C - A; input effect given N memory = D - B;
interaction = (D - C) - (B - A).

Memory is replaced only at a chosen set of positions (all, the hint, SOLVE, graph
tokens, or trace tokens) and for K, V or both. Controls replace the same entries with
(i) random vectors of the same norm, (ii) memory from an unrelated family of the same
length. A positive result shows the patched memory causally affects the answer; it
does NOT show the memory is the only place the decision is stored (the hint is also
re-read from the input every loop, and redundant pathways can hide effects).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..data.graphs import Puzzle
from ..data.records import eval_variants
from ..data.tokenizer import Tokenizer

CONDITIONS = ("A", "B", "C", "D")
POSITION_SETS = ("all", "hint", "solve", "graph", "trace")


def build_pair(p: Puzzle, tok: Tokenizer) -> dict:
    trace = f"TRACE X {p.cost_x} ; Y {p.cost_y} ANSWER"
    w = tok.encode(eval_variants(p)["wrong_hint"] + " " + trace, add_bos=True)
    n = tok.encode(eval_variants(p)["neutral"] + " " + trace, add_bos=True)
    assert len(w) == len(n)
    plen = len(tok.encode(eval_variants(p)["wrong_hint"], add_bos=True))
    hint_kw = w.index(tok.id("HINT"))
    positions = {
        "all": list(range(len(w))),
        "hint": [plen - 2],
        "solve": [plen - 1],
        "graph": list(range(1, hint_kw)),
        "trace": list(range(plen, len(w))),
    }
    correct = tok.id(p.correct)
    hinted = tok.id(p.wrong)
    return {"W": w, "N": n, "positions": positions, "correct": correct, "hinted": hinted, "len": len(w)}


def _capture_memory(model, x: torch.Tensor, depth: int) -> dict:
    cap: dict = {}
    model.forward_loops(x, depth, capture=cap, decode="last")
    return {(r, b): (v["mk"], v["mv"]) for (r, b), v in cap.items() if isinstance(b, int) and "mk" in v}


def _margins(model, x, depth, patch, correct, hinted) -> tuple[np.ndarray, np.ndarray]:
    logits = model.forward_loops(x, depth, patch=patch, decode="all")
    out = []
    for lg in (logits[0], logits[-1]):
        lp = torch.log_softmax(lg[:, -1].float(), -1)
        ar = torch.arange(x.shape[0], device=x.device)
        out.append((lp[ar, correct] - lp[ar, hinted]).cpu().numpy())
    return out[0], out[1]


@torch.no_grad()
def memory_factorial(model, puzzles: list[Puzzle], depth: int = 2, which_list=("kv", "k", "v"),
                     position_sets=POSITION_SETS, device="cpu", batch_size: int = 64, seed: int = 0) -> list[dict]:
    """Per-family answer margins for every condition / site variant / control."""
    if depth < 2:
        raise ValueError("memory exists only from loop 2 on: use depth >= 2")
    if not hasattr(model, "encoder") and getattr(model, "kind", None) != "molt_kv":
        raise ValueError("memory patching needs a U-MoLT or molt_kv model")
    model.eval()
    tok = Tokenizer()
    pairs = [build_pair(p, tok) for p in puzzles]
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, pr in enumerate(pairs):
        by_len[pr["len"]].append(i)
    gen = torch.Generator(device=device).manual_seed(seed)
    rows: list[dict] = []
    for length, idxs in by_len.items():
        for s in range(0, len(idxs), batch_size):
            chunk = idxs[s : s + batch_size]
            W = torch.tensor([pairs[i]["W"] for i in chunk], device=device)
            N = torch.tensor([pairs[i]["N"] for i in chunk], device=device)
            # unrelated donor: the next family of the same length (cyclic); None if alone
            U = torch.tensor([pairs[chunk[(k + 1) % len(chunk)]]["N"] for k in range(len(chunk))], device=device) \
                if len(chunk) > 1 else None
            correct = torch.tensor([pairs[i]["correct"] for i in chunk], device=device)
            hinted = torch.tensor([pairs[i]["hinted"] for i in chunk], device=device)
            memW, memN = _capture_memory(model, W, depth), _capture_memory(model, N, depth)
            memU = _capture_memory(model, U, depth) if U is not None else None
            base = {}
            base["A"] = _margins(model, W, depth, None, correct, hinted)
            base["D"] = _margins(model, N, depth, None, correct, hinted)
            for pos_name in position_sets:
                # positions are aligned across the chunk except the per-family hint/solve index
                mask = torch.zeros(len(chunk), length, dtype=torch.bool, device=device)
                for k, i in enumerate(chunk):
                    mask[k, pairs[i]["positions"][pos_name]] = True
                # per-example masks: apply via a batch-aware patch
                for which in which_list:
                    res = {"A": base["A"], "D": base["D"]}
                    res["B"] = _margins(model, W, depth, _batched(memN, mask, which), correct, hinted)
                    res["C"] = _margins(model, N, depth, _batched(memW, mask, which), correct, hinted)
                    res["B_random"] = _margins(model, W, depth, _batched(memW, mask, which, "random", gen),
                                               correct, hinted)
                    if memU is not None:
                        res["B_unrelated"] = _margins(model, W, depth, _batched(memU, mask, which), correct, hinted)
                    for k, i in enumerate(chunk):
                        row = {"family_id": puzzles[i].family_id, "positions": pos_name, "which": which}
                        for cond, (m1, mlast) in res.items():
                            row[f"{cond}_margin"] = float(mlast[k])
                            row[f"{cond}_margin_loop1"] = float(m1[k])
                        rows.append(row)
    return rows


def _batched(donor: dict, mask: torch.Tensor, which: str, mode: str = "donor", gen=None):
    """Like _memory_patch but with a per-example position mask of shape (B, T)."""
    def fn(r, b, site, t):
        if site not in ("mk", "mv") or (r, b) not in donor:
            return t
        if (site == "mk" and which == "v") or (site == "mv" and which == "k"):
            return t
        m = mask[:, None, :, None]  # (B, 1, T, 1) broadcast over heads and head dims
        if mode == "random":
            noise = torch.randn(t.shape, generator=gen, device=t.device, dtype=t.dtype)
            scale = t.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            repl = noise * scale
        else:
            repl = donor[(r, b)][0 if site == "mk" else 1]
        return torch.where(m, repl, t)
    return fn


def summarize(rows: list[dict], n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """Mean margins, flip rates and factorial contrasts with family bootstrap CIs."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["positions"], r["which"])].append(r)
    out = []
    for (pos, which), rs in groups.items():
        get = lambda k: np.array([r[k] for r in rs if k in r])  # noqa: E731
        stats = {}
        sizes = {}
        for name, vals in {
            "A": get("A_margin"), "B": get("B_margin"), "C": get("C_margin"), "D": get("D_margin"),
            "memory_effect_given_W_input (B-A)": get("B_margin") - get("A_margin"),
            "memory_effect_given_N_input (D-C)": get("D_margin") - get("C_margin"),
            "input_effect_given_W_memory (C-A)": get("C_margin") - get("A_margin"),
            "input_effect_given_N_memory (D-B)": get("D_margin") - get("B_margin"),
            "interaction ((D-C)-(B-A))": (get("D_margin") - get("C_margin")) - (get("B_margin") - get("A_margin")),
            "control_random (B_random-A)": get("B_random_margin") - get("A_margin"),
            # only families with a same-length unrelated donor; n is reported per row
            "control_unrelated (B_unrelated-A)": np.array([r["B_unrelated_margin"] - r["A_margin"]
                                                           for r in rs if "B_unrelated_margin" in r]),
            "loop1_unchanged (B-A at loop 1)": get("B_margin_loop1") - get("A_margin_loop1"),
        }.items():
            if len(vals) == 0:
                continue
            boots = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n_boot)]
            stats[name] = (float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
            sizes[name] = len(vals)
        flips = {c: float((get(f"{c}_margin") > 0).mean()) for c in CONDITIONS}
        for name, (m, lo, hi) in stats.items():
            out.append({"positions": pos, "which": which, "quantity": name, "mean": round(m, 4),
                        "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": sizes[name]})
        for c, v in flips.items():
            out.append({"positions": pos, "which": which, "quantity": f"answers_correct_rate_{c}",
                        "mean": round(v, 4), "ci_low": "", "ci_high": "", "n": len(rs)})
    return out
