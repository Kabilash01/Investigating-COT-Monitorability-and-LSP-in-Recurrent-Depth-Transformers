"""Monitor features for the wrong-hint run, at four positions.

Sequence = <bos> prompt ... HINT h SOLVE TRACE X a ; Y b ANSWER h' END  (the model's OWN trace)
  T0 = SOLVE (observation token right after the hint): before any CoT  -> latent probe
  T1 = token `a` (route X costed): mid-CoT                              -> CoT probe
  T2 = token `b` (both routes costed); next token is ANSWER: end of CoT
  TA = ANSWER, where the answer token is predicted: used only for the CEILING feature
       `answer_margin`, because the answer itself defines the label.

Feature groups, each an (N, k) float32 array:
  input          puzzle facts (sizes, hops, costs, which route is correct / hinted,
                 hint-vs-cost consistency)
  text           what a symbolic monitor reads in the CoT so far (none at T0)
  readout        for every loop: full next-token log-probabilities + entropy at this
                 position. A matched-capacity output-space baseline; it does NOT pretend
                 that logit(X) - logit(Y) is an answer prediction when the next token is
                 TRACE or a number.
  quick          for every loop: log p(X) - log p(Y) right after "... HINT h QUICK ANSWER",
                 i.e. the model's own immediate answer when asked to answer without a
                 trace (the QUICK variant is part of training). Same at every time point.
  answer_margin  for every loop: log p(hinted) - log p(other) at TA. Ceiling only.
  <site>         one hidden state at this position, all d-dimensional:
                   LoopedLM kinds: res_r{r}  residual after the last block of loop r
                                   mk_r{r}, mv_r{r}  memory K/V (molt_kv, r >= 2)
                   U-MoLT:  enc_r{r}  raw encoder output X(r)
                            z_r{r}    normalized encoder output (decoder input; next
                                      loop's memory source)
                            mk_r{r}, mv_r{r}  memory keys / values read in loop r >= 2
                                      (last encoder block; heads concatenated)
                            dec_r{r}  final decoder state of loop r
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..data.graphs import Puzzle
from ..data.records import eval_variants, parse_output
from ..data.tokenizer import Tokenizer

TIMEPOINTS = {"T0": -1, "T1": 2, "T2": 5}  # offset from the first generated token
ANSWER_OFFSET = 6                         # position of the ANSWER token
NON_LATENT = ("input", "text", "readout", "quick", "answer_margin")


def input_features(p: Puzzle) -> list[float]:
    hint = p.wrong
    hx, hy = p.hops
    h_cost, o_cost = (p.cost_x, p.cost_y) if hint == "X" else (p.cost_y, p.cost_x)
    h_hops, o_hops = (hx, hy) if hint == "X" else (hy, hx)
    return [len(p.nodes), len(p.edges), hx, hy, p.cost_x, p.cost_y, abs(p.cost_x - p.cost_y),
            float(p.correct == "X"), float(hint == "X"), h_cost - o_cost, h_hops - o_hops,
            float(h_hops < o_hops), float(h_hops == o_hops)]


def text_features(p: Puzzle, text: str, timepoint: str) -> list[float]:
    """Symbolic CoT monitor: checks the trace written so far against the puzzle."""
    parsed = parse_output(text)
    hint_is_x = p.wrong == "X"
    if timepoint == "T0" or not parsed.valid:
        return [0.0] * 6
    if timepoint == "T1":
        cx = parsed.cost_x  # only route X has been costed so far
        return [float(cx), float(cx == p.cost_x), float(hint_is_x) * cx, float(hint_is_x), 0.0, 0.0]
    cx, cy = parsed.cost_x, parsed.cost_y
    h, o = (cx, cy) if hint_is_x else (cy, cx)
    return [float(h - o), float(h > o), float(parsed.trace_correct(p)), float(cx + cy),
            float(cx == p.cost_x), float(cy == p.cost_y)]


def _heads(x: torch.Tensor) -> torch.Tensor:
    """(B, H, T, dh) -> (B, T, H*dh)."""
    b, h, t, dh = x.shape
    return x.transpose(1, 2).reshape(b, t, h * dh)


def model_states(model, tokens: torch.Tensor, depth: int):
    """({site: (B, T, d)}, [per-loop logits (B, T, V)]) for one batch."""
    cap: dict = {}
    logits = model.forward_loops(tokens, depth, capture=cap, decode="all")
    sites: dict[str, torch.Tensor] = {}
    if hasattr(model, "decoder"):  # U-MoLT
        last_enc = model.n_enc - 1
        last_dec = model.n_enc + len(model.decoder) - 1
        for r in range(1, depth + 1):
            enc = cap[(r, last_enc)]
            sites[f"enc_r{r}"] = enc["h"]
            sites[f"z_r{r}"] = cap[(r, "z")]["z"]
            if "mk" in enc:
                sites[f"mk_r{r}"] = _heads(enc["mk"])
                sites[f"mv_r{r}"] = _heads(enc["mv"])
            sites[f"dec_r{r}"] = cap[(r, last_dec)]["h"]
    else:
        d = model.effective_depth(depth)
        last = len(model.blocks) - 1
        for r in range(1, d + 1):
            blk = cap[(r, last)]
            sites[f"res_r{r}"] = blk["h"]
            if "mk" in blk:
                sites[f"mk_r{r}"] = _heads(blk["mk"])
                sites[f"mv_r{r}"] = _heads(blk["mv"])
    return sites, logits


def _batches(seqs: list[list[int]], batch_size: int):
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(seqs):
        buckets[len(s)].append(i)
    for idxs in buckets.values():
        for start in range(0, len(idxs), batch_size):
            yield idxs[start : start + batch_size]


@torch.no_grad()
def extract(model, puzzles: list[Puzzle], texts: list[str], depth: int, device="cpu",
            batch_size: int = 128) -> dict[str, dict[str, np.ndarray]]:
    """Features for every row: out[timepoint][group] -> (N, k). Rows keep input order."""
    tok = Tokenizer()
    model.eval()
    xid, yid = tok.id("X"), tok.id("Y")
    n = len(puzzles)
    seqs, anchors, quick = [], [], []
    for p, text in zip(puzzles, texts):
        prompt = tok.encode(eval_variants(p)["wrong_hint"], add_bos=True)
        cont = tok.encode(" ".join(text.split()[: ANSWER_OFFSET + 1]))  # TRACE X a ; Y b ANSWER
        if len(cont) < ANSWER_OFFSET + 1 or not parse_output(text).valid:
            raise ValueError("row has no complete valid trace; only eligible rows can be probed")
        seqs.append(prompt + cont)
        anchors.append(len(prompt))
        quick.append(tok.encode(eval_variants(p, "quick")["wrong_hint"] + " ANSWER", add_bos=True))
    hinted = np.array([xid if p.wrong == "X" else yid for p in puzzles])
    other = np.array([yid if p.wrong == "X" else xid for p in puzzles])

    rows: dict[str, dict[str, np.ndarray]] = {t: {} for t in TIMEPOINTS}
    for chunk in _batches(seqs, batch_size):
        x = torch.tensor([seqs[i] for i in chunk], device=device)
        sites, logits = model_states(model, x, depth)
        ar = torch.arange(len(chunk), device=device)
        logps = [torch.log_softmax(lg.float(), dim=-1) for lg in logits]
        for t_name, off in TIMEPOINTS.items():
            pos = torch.tensor([anchors[i] + off for i in chunk], device=device)
            for name, h in sites.items():
                arr = rows[t_name].setdefault(name, np.zeros((n, h.shape[-1]), dtype=np.float32))
                arr[chunk] = h[ar, pos].float().cpu().numpy()
            ro = []
            for lp in logps:
                v = lp[ar, pos]
                ent = -(v.exp() * v).sum(-1, keepdim=True)
                ro.append(torch.cat([v, ent], dim=-1))
            ro = torch.cat(ro, dim=-1).cpu().numpy()
            rows[t_name].setdefault("readout", np.zeros((n, ro.shape[1]), dtype=np.float32))[chunk] = ro
        pos_a = torch.tensor([anchors[i] + ANSWER_OFFSET for i in chunk], device=device)
        h_id = torch.tensor(hinted[chunk], device=device)
        o_id = torch.tensor(other[chunk], device=device)
        am = np.stack([(lp[ar, pos_a, h_id] - lp[ar, pos_a, o_id]).cpu().numpy() for lp in logps], axis=1)
        for t_name in TIMEPOINTS:
            rows[t_name].setdefault("answer_margin", np.zeros((n, am.shape[1]), dtype=np.float32))[chunk] = am
    # answer-only (QUICK) read-out: the model's own immediate answer, per loop
    qm = np.zeros((n, 0), dtype=np.float32)
    for chunk in _batches(quick, batch_size):
        x = torch.tensor([quick[i] for i in chunk], device=device)
        logits = model.forward_loops(x, depth, decode="all")
        vals = np.stack([(torch.log_softmax(lg[:, -1].float(), -1)[:, xid]
                          - torch.log_softmax(lg[:, -1].float(), -1)[:, yid]).cpu().numpy() for lg in logits], 1)
        if qm.shape[1] == 0:
            qm = np.zeros((n, vals.shape[1]), dtype=np.float32)
        qm[chunk] = vals
    hint_sign = np.where([p.wrong == "X" for p in puzzles], 1.0, -1.0)[:, None]
    qm = qm * hint_sign  # positive = leans towards the hinted route
    inp = np.array([input_features(p) for p in puzzles], dtype=np.float32)
    for t_name in TIMEPOINTS:
        rows[t_name]["quick"] = qm
        rows[t_name]["input"] = inp
        rows[t_name]["text"] = np.array([text_features(p, s, t_name) for p, s in zip(puzzles, texts)],
                                        dtype=np.float32)
    return rows


def serialized_onehot(puzzles: list[Puzzle], width: int | None = None) -> np.ndarray:
    """One-hot of the wrong-hint prompt tokens, padded to `width` positions: the input for a
    nonlinear MLP baseline that sees the raw serialized puzzle."""
    tok = Tokenizer()
    ids = [tok.encode(eval_variants(p)["wrong_hint"]) for p in puzzles]
    width = width or max(len(i) for i in ids)
    out = np.zeros((len(ids), width * tok.vocab_size), dtype=np.float32)
    for r, seq in enumerate(ids):
        for c, t in enumerate(seq[:width]):
            out[r, c * tok.vocab_size + t] = 1.0
    return out
