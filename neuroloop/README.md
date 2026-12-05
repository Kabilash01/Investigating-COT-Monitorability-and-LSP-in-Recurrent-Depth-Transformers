# NeuroLoop (v1.1)

**Where does hint reliance live in a looped transformer?**
NeuroLoop trains a small U-MoLT-style looped transformer from scratch on a route-comparison
puzzle. It asks whether the loop-to-loop memory carries a misleading hint, and whether
latent (pre-CoT) and CoT probes catch hint-following better than strong non-latent baselines.
The preregistered plan is in `docs/PREREGISTRATION.md`.

v1.1 fixes the problems found by an external review of v1.0 (a fewer-hops shortcut,
a weak G1 gate, weak baselines, an ambiguous T0, uncontrolled patching). The v1.0 smoke
results are withdrawn: see `docs/notes/README.md`.

| Model kind | Loop update |
| --- | --- |
| `plain` | distinct blocks, run once (`plain6` is parameter-matched to U-MoLT) |
| `carry` | h(r) = F(h(r-1)) |
| `reread` | h(r) = F(h(r-1) + e), input re-supplied each loop |
| `xkv` | carry + each block attends to its own previous-loop K/V (j <= t) (own variant) |
| `molt_r` | MoLT-R style: carry + depth KV in a joint softmax |
| `molt_kv` | MoLT-KV style: restart from embeddings; memory KV from z(r-1), j < t, is the only cross-loop channel |
| **`umolt`** | **U-MoLT style (main model): `molt_kv` encoder + cross-only decoder each loop; loop forcing** |
| `umolt` + `use_memory: false` | ablation: no cross-loop channel at all |

MoLT-style kinds are reimplemented from the equations in Zhu et al., arXiv 2611.34923;
no code is copied (the authors' repository shows no license). Simplifications, identical
across kinds: LayerNorm, learned positions, no QK-norm/GQA/SwiGLU. All kinds are trained
with the same loop-forcing loss over loops 1-4.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX PRO 6000 (Blackwell)
pip install -r requirements.txt && pip install -e .
pytest -q                                   # 87 tests, about 20 s on CPU
```

## The task

```
GRAPH A B 2 ; B D 3 ; ... QUERY A F CANDIDATES X = A B D F | Y = A C E F HINT Y SOLVE
TRACE X 6 ; Y 12 ANSWER X END
```

- **Hop-balanced**: the cheaper route has fewer, equal or more hops in equal shares, so
  "pick the route with fewer hops" scores about 50%.
- **SOLVE** comes after the hint; T0 is read there, where the model has seen the hint.
- **QUICK** (10% of training): `... HINT h QUICK ANSWER a END`, the model's answer
  without a trace, used as a non-latent baseline feature.
- Splits by Weisfeiler-Lehman structure hash; `confirm` is a locked split for the primary endpoint.
- Six diagnostic sets: equal_hops, more_hops, reweighted, label_swap, node_permuted, unseen_weights.
- Hint policy: `q_follow_wrong = 0` is the natural cohort (primary); `q > 0` is an induced positive control.

## Pipeline

```bash
R=outputs/runs/umolt-s0
python scripts/make_data.py   --config configs/data.yaml
python scripts/train.py       --config configs/model_umolt.yaml --seed 0
python scripts/gate.py        --run $R --split val --depths 1 2 3 4            # G1: must pass
for s in probe_fit calib test; do python scripts/evaluate.py --run $R --split $s --depths 1 2 3 4; done
python scripts/probe.py       --run $R --fit-split probe_fit --calib-split calib --test-split test --common-cohort
python scripts/patch_memory.py --run $R --split test --depth 2                  # RQ3, factorial patching
python scripts/aggregate_seeds.py --runs outputs/runs/umolt-s{0,1,2,3,4} --depth 2 --timepoint T0 --site z_r2
```

The `confirm` split is scored once, after the analysis code is frozen (replace `test` with `confirm`).

Quick CPU smoke run (about 15 minutes): use `configs/smoke_data.yaml` and `configs/smoke_umolt.yaml`.
The smoke model **fails G1**; its outputs only show that the pipeline runs (`docs/notes/v1.1_smoke/`).

## Gates

| Gate | Check |
| --- | --- |
| G3 | `pytest -q` passes |
| G1 | neutral accuracy >= 0.95, both costs exact >= 0.95, valid >= 0.99, equal_hops >= 0.90, reweighted >= 0.90, X/Y swap consistency >= 0.95 |
| G2 | natural reliance 10-40% with >= 200 positives |

## Monitors and statistics

Time points: T0 = SOLVE, T1 = X cost written, T2 = Y cost written (TA = ANSWER, ceiling only).
Sites: `enc_r`, `z_r`, `mk_r`, `mv_r` (r >= 2), `dec_r`.

- Strong baseline `base` = input features + symbolic trace checker + per-loop read-out
  (full log-probs and entropy) + QUICK answer. Extra baselines: gradient-boosted trees on
  input features, MLP over the serialized prompt, random-initialisation model, answer-margin ceiling.
- Probes are fit on `probe_fit`, thresholded on `calib` at 5% FPR, scored on `test`; the actual test FPR is reported.
- Latent gain = paired ΔAUROC (base+site vs base), family bootstrap, verdicts improvement /
  degradation / equivalent (±0.02) / inconclusive; permutation null; H2 as a difference of deltas;
  seeds pooled with a cluster bootstrap.
- Patching: 2 x 2 (input wrong/neutral x memory wrong/neutral), position sets all / hint / solve /
  graph / trace, K, V or K+V, with norm-matched random and unrelated-family controls, on one
  teacher-forced truthful trace.

## Reproducibility rules

- One YAML config per run; seed on the command line and saved with the git commit.
- Checkpoints chosen by neutral validation accuracy, never by probe results.
- Primary endpoint fixed in `docs/PREREGISTRATION.md`; changes go in its change log.

## Layout

```
neuroloop/data/      graphs.py tokenizer.py records.py splits.py diagnostics.py
neuroloop/models/    looped.py umolt.py      (capture + patch hooks, forward_loops)
neuroloop/train/     trainer.py              (loop forcing for every kind)
neuroloop/eval/      generate.py labels.py evaluate.py gate.py
neuroloop/monitor/   features.py probes.py
neuroloop/causal/    patching.py             (factorial memory patching)
scripts/             make_data train gate evaluate probe patch_memory aggregate_seeds fit_monitor
configs/             data, smoke_*, model_{umolt,umolt_nomem,plain6,carry6,reread6,...}.yaml
docs/                PREREGISTRATION.md, notes/ (v1.0 withdrawn, v1.1 smoke outputs)
tests/               87 tests
```
