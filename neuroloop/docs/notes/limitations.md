# Known limitations (running list)

Each entry: what was found, the evidence file, and what it means for the write-up.

## 1. The main model does not generalise to unseen edge weights (Phase 2, 9 Dec 2026)

U-MoLT S1, seed 0 (`runs/umolt-s0`, `best.pt` = step 7,000) passes G1 at loops 1–4. On the
`unseen_weights` diagnostic set (edge weights 10–14, never seen in training; all costs ≤ 99),
at 2 loops:

| Measure | Value |
|---|---|
| Route accuracy | 0.706 |
| Both costs exact | 0.000 |
| Fewer-hops heuristic on the same set | 0.7455 |

Loops 1, 3 and 4 give 0.665, 0.704 and 0.717 accuracy. The model never writes a correct cost
with unseen weights, and it does worse than the trivial "fewer hops" rule on this set. Its
addition does not extend beyond the weight range seen in training.

Source: `outputs/lab_evidence/runs/umolt-s0/gate_val.json` (copied from Hugging Face
`kabilash1/hint-latent-cot-runs`, `runs/umolt-s0/gate_val.json`).

Consequences:
- G1 does not check this set (CLAUDE.md Phase 2), so the gate result stands. It is reported as a
  limitation in all writing.
- **Phase 5 (user instruction, 9 Dec 2026):** the latent cost readers (Reader A cost regressions)
  are also reported on `unseen_weights`, next to the in-range results. This shows whether the
  latent cost stays in range when the written costs are wrong.
- **Update 10 Dec 2026 (checkpoint rule):** the analysed checkpoint of `umolt-s0` is now `final.pt`
  (step 20,000). It generalises **worse** to unseen weights than step 7,000: route accuracy
  0.6045 / 0.5925 / 0.602 / 0.605 at loops 1 / 2 / 3 / 4 (2 loops: 0.5925 vs 0.706), exact costs still
  0.000 (`outputs/lab_evidence/runs/umolt-s0/gate_val_final.json`). In-range G1 is higher (2 loops:
  exact costs 0.9985 vs 0.991). Longer training fits the training weight range more tightly. The
  Phase 5 `unseen_weights` reader results use `final.pt`.
