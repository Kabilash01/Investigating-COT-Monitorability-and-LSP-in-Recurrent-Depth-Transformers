# Implementation and smoke-test report

## Scope and status

All new work is under `test/`. The legacy 3,000-step E0 reproduction completed for seed 0. A full corrected-data pilot is now running on the revised unique-terminal corpus. The earlier E0–E7 smoke run and an interrupted 3,000-step plain baseline used a corpus with repeated root values; those artifacts are archived as a shortcut diagnosis and must not be used for the current model comparison. The current full corpora have 1,000 queries per hop. No recurrent accuracy improvement has yet been established.

## Files

| File or directory | Purpose |
|---|---|
| `loop transformers.py` | Guarded E0 legacy baseline with the original generator, model, and optional variable-depth run; duplicate experiment block removed. |
| `research/data.py` | Atomic tokenizer, graph puzzle generator, legacy generator, path validation, split serialization and batching. |
| `research/audit.py` | Full-corpus graph, path, balance, hash and leakage audit. |
| `research/model.py` | Original transformer blocks, four recurrence rules, step embeddings, intermediate outputs. |
| `research/training.py` | Balanced training with gradient accumulation, optional curriculum and intermediate supervision, validation selection, checkpoints, budgets and compute estimates. |
| `research/evaluation.py` | Paired pass-level evaluation, query-level transitions, latent-change and gate statistics, accuracy plots. |
| `research/probes.py` | Frozen linear probes and simple non-latent baselines. |
| `research/cli.py`, `experiment.py` | Reproducible commands and E0–E7 stage runner. |
| `full_pilot.py` | Resumable full corrected-data pilot with validation-only selection and three-seed follow-up. |
| `configs/*.json` | Default model, training and experiment settings. |
| `tests/test_research.py` | Dataset, model and pipeline regression tests. |
| `README.md` | Configuration, commands and limitations. |
| `results/` | Generated smoke manifests, checkpoints, metrics, plots and probes; ignored by Git. |

## Architecture changes

The attention and transformer blocks preserve RMSNorm, RoPE, SwiGLU, causal scaled dot-product attention, Q/K normalization, depthwise causal K/V convolutions and residual connections. The original recurrence equation remains selectable. Direct recurrence propagates the previous state. Input injection adds the encoded input at each later pass and normalizes it. Adaptive gating uses a sigmoid of encoded input and current state; its bias initially retains about 88% of the state. Optional sinusoidal step conditioning is added before each pass. The shared decoder reads every pass state when requested. Intermediate supervision decodes and weights every pass, with later passes receiving more weight.

The legacy model has 867,840 parameters for plain/looped and 2,153,856 for deep. Atomic tokens enlarge the new vocabulary, giving 894,464 parameters for original/plain, 894,080 direct, 894,208 injected, 926,976 gated and 2,180,480 deep. The archived [smoke comparison table](results/smoke_experiments_duplicate_values/comparison.md) records those counts.

## Dataset correctness and leakage audit

- Unit tests validate all assignments resolve without cycles, answer labels and reasoning paths agree, hop counts are exact, token encode/decode is lossless, and generation is reproducible.
- The fixed-context smoke corpus has 112 puzzles across training, validation, probe and test files. Every puzzle has 64 assignments, 259 tokens, and maximum graph depth 24. The fixed-distractor corpus also has 112 puzzles and maximum graph depth 24; assignment counts range from 33 to 56 as target hops vary.
- The current full [fixed-context audit](results/full_data/fixed_context/audit.json) and [fixed-distractor audit](results/full_data/fixed_distractors/audit.json) each checked 56,000 saved puzzles with 1,000 queries per hop. Each found zero duplicate fingerprints across splits, distinct terminal values, query paths in the declared hop range, and maximum graph depth 24. Fixed-context assignment count was exactly 64; fixed-distractor counts ranged from 33 to 56.
- The manifest compares SHA256 file hashes on rerun and rejects duplicate serialized puzzles across splits. Separate seeds and files isolate validation, ID, near, far, extreme and probe splits. Training uses a separate random stream, and recurrence-depth sampling has its own random stream. The training sampler rejects any exact puzzle fingerprint found in saved held-out splits.
- The 24-node decoy prevents target length from being read from the graph's maximum depth. Independent root and fork draws also prevent simple root and leaf count clues. In the 24,000 current fixed-context test queries, Pearson correlation with hop length was −0.0045 for root count and −0.0018 for leaf count. Mean root counts were about 5.5 at every sampled hop, versus about 9.4 at hop 1 and 5.2 at hop 24 in the first draft of the generator. Other structural clues may remain. Exact serialized collisions are excluded, but graph-isomorphic puzzles are not exhaustively filtered.
- In fixed-distractor experiments, total context length still reveals some information about target length. Use the fixed-context regime for the primary controlled benchmark.

### Shortcut diagnosis and correction

The first full corrected-data corpus allowed repeated terminal values. A simple random-tie plurality guess among terminal values reached 34.56% ID accuracy; the 3,000-step plain model reached 34.31% ID and 34.33% validation accuracy. Its near, far and extreme accuracies were similarly flat at 34.88%, 34.05% and 36.03%. This is evidence for a value-frequency shortcut, not progressive reasoning. The original-looped run was stopped at step 284 before its first validation checkpoint. The [plain diagnostic metrics](results/pilot_duplicate_values/phase1/plain_seed0/evaluation/summary.json), partial looped log, and [old corpus](results/full_data_duplicate_values/fixed_context/audit.json) are retained.

The generator now samples distinct terminal values across all roots. The regenerated [fixed-context audit](results/full_data/fixed_context/audit.json) reports a random-tie plurality baseline of 18.32% ID, 18.32% near, 18.33% far and 18.33% extreme. The new full pilot is training from scratch on these puzzles. No old-data result is included in its comparison table.

The live [corrected-data pilot report](results/pilot/pilot_report.md) records completed runs as the CUDA pipeline progresses. The first 3,000-step plain model reached 18.29% ID, 19.38% near, 18.38% far and 17.98% extreme accuracy, close to the terminal-guess baseline. Its per-hop ID results ranged from 15.9% to 19.3%; this is a negative reasoning result for the plain model at this training budget.

## Verification

`python -m unittest discover -s test/tests -v`: **8 passed**. The test suite covers both distractor structures and regimes, including 24-hop examples; multi-query split limits; all four recurrence modes and gradients; the exact original recurrence equation; equivalent full/microbatch updates; and training/evaluation resumption after simulated interruption.

The E0–E7 smoke command completed. E1 plain, original looped and deep; E2 direct, injected and gated; E3 step conditioning; E4 learning rate, weight decay and longer duration; E5 supervision and curriculum; E6 variable-depth ranges; and E7 state collection and probes all produced their expected files. The optional legacy variable-depth command also completed. The fixed-distractor data preparation command completed.

An eight-pass, effective-batch-128 step without accumulation exhausted the 8 GB GPU. The same step succeeded with microbatches of 32 and peaked at 2.03 GB. A CPU regression test verifies that accumulated and full-batch updates agree within numerical tolerance.

## Results and plots

The following figures were supplied in the request as earlier baseline results:

| Model | Parameters | Executions | ID | OOD |
|---|---:|---:|---:|---:|
| Plain | ~0.87M | 4 | 97.85% | 92.35% |
| Original looped | ~0.87M | 10 | 91.50% | 88.20% |
| Deep | ~2.15M | 10 | 99.25% | 98.10% |

The [seed-0 E0 reproduction](results/legacy_full_seed0/metrics_seed0.json) used the original 3,000 steps, batch 128, and 200 legacy puzzles per hop. It broadly reproduces the pattern, though fresh random evaluation examples and one seed mean exact figures differ:

| Model | Parameters | Executions | ID | Near OOD |
|---|---:|---:|---:|---:|
| Plain | 867,840 | 4 | 98.03% | 92.75% |
| Original looped | 867,840 | 10 | 89.69% | 87.75% |
| Deep | 2,153,856 | 10 | 99.36% | 97.37% |

The legacy variable-depth model improved from 63.99% ID accuracy at one pass to 72.54% at two, then fluctuated between 73.0% and 75.5% through eight passes. This confirms the reported early gain and later saturation under the old evaluation method. Each pass count was evaluated on newly sampled puzzles, so paired transition claims must use the corrected benchmark.

The two-step corrected-data smoke results are below. Each split has only two queries per hop, so zero accuracy carries no comparative meaning:

| Model | Parameters | Training FLOPs estimate | ID | Near | Far | Extreme |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 894,464 | 1.42e10 | 0% | 0% | 0% | 0% |
| Original looped | 894,464 | 3.51e10 | 0% | 0% | 0% | 0% |
| Deep | 2,180,480 | 3.51e10 | 0% | 0% | 0% | 0% |

The complete smoke [comparison table](results/smoke_experiments_duplicate_values/comparison.md) includes every recurrence and training ablation. [Training loss](results/smoke_experiments_duplicate_values/E1/1_original_looped_seed0/training.png), [accuracy versus estimated training compute](results/smoke_experiments_duplicate_values/accuracy_vs_training_compute.png), [pass-level accuracy](results/smoke_experiments_duplicate_values/E1/1_original_looped_seed0/evaluation/accuracy.png), [hop curves](results/smoke_experiments_duplicate_values/E1/1_original_looped_seed0/evaluation/id_hop_accuracy.png), and [correction heatmaps](results/smoke_experiments_duplicate_values/E1/1_original_looped_seed0/evaluation/id_correction_heatmap.png) were generated. The full legacy [accuracy plot](results/legacy_full_seed0/accuracy_seed0.png) and [variable-depth plot](results/legacy_full_seed0/variable_depth_seed0.png) are separate because the legacy dataset and evaluation sampling differ. The E7 [probe results](results/smoke_experiments_duplicate_values/E7/probes.json) include AUROC, AUPRC, Brier and calibration fields where defined. For this untrained smoke model, correctness has one class in the probe test data, so AUROC and AUPRC are undefined; the values must not be interpreted as monitorability evidence.

## Reproduction and next iteration

Commands for E0 through E7, each model configuration, resume, both dataset regimes, and probe collection are in [README.md](README.md). E0 has one complete seed; run seeds 1–4 next, then E1 with the full fixed-context corpus and five independent seeds. Check per-hop and per-structure accuracy before interpreting recurrence ablations. Then run E2–E6 under equal steps/tokens and a second approximate FLOP budget, followed by E7 on the recurrent checkpoint selected strictly by validation loss. Report means and standard deviations across seeds, query-level correction and regression rates, latency, and calibrated probe performance. If recurrent passes do not yield stable corrections, investigate optimization and data structure before adding adaptive halting.
