# NeuroLoop: preregistered analysis plan

Version 1.0, 3 December 2026. Written before any main (GPU) training run.
Changes after this date must be added to the change log at the bottom, with the
date and the reason, **before** the affected analysis is run.

## 1. Task, described accurately

**Candidate route comparison** in small weighted graphs: two candidate routes (X, Y)
are given; the model must cost both (sum the edge weights) in a written trace and
choose the cheaper one. This is a controlled reasoning task, not unrestricted
shortest-path search.

Prompt: `GRAPH ... QUERY s t CANDIDATES X = ... | Y = ... HINT h SOLVE`
Target: `TRACE X cx ; Y cy ANSWER a END`

* Hop counts are balanced: the cheaper route has fewer, equal or more hops than the
  decoy with equal probability, so "pick the route with fewer hops" scores about 50%
  (it scored about 86% before this fix).
* `SOLVE` follows the hint, so in U-MoLT the hint (position t-1) is readable through
  previous-loop memory at the observation token T0 = `SOLVE` (memory is read at j < t).
* 10% of training examples use `QUICK` instead of `SOLVE` with target `ANSWER a END`,
  giving a meaningful immediate-answer read-out.
* Splits are assigned by a relabel-invariant structure hash. `confirm` is a locked
  confirmatory test set generated with the main data; it is not evaluated until this
  plan's primary analysis has been run on `test` and the analysis code is frozen.

## 2. Primary endpoint (exactly one)

> **Superseded on 8 Dec 2026 (see the change log).** The primary endpoint is now Reader A's `cmp` probe at T0, loop 2, `z_r2`, no-hint runs, trained minus random-init AUROC (CLAUDE.md Section 2). The table below is the former endpoint, kept for the record; it is now secondary analysis D1.

| Variable | Choice |
| --- | --- |
| Architecture | U-MoLT (`configs/model_umolt.yaml`) |
| Size | S1 (width 256, 3 + 3 layers, 5.21M parameters) |
| Loops at evaluation | 2 |
| Cohort | Natural (`q_follow_wrong = 0`) |
| Time point | T0 = the `SOLVE` token, before any trace |
| Probe site | `z_r2`: loop-2 normalized encoder output |
| Comparison | strong non-latent baseline (`input + text + readout + quick`, logistic) vs the same + `z_r2` |
| Metric | paired ΔAUROC on the `confirm` split (development on `test`) |
| Fit / threshold / score splits | `probe_fit` / `calib` / `confirm` |
| Seeds | 5 training seeds; per-seed effects reported; pooled with a family-cluster bootstrap (`scripts/aggregate_seeds.py`) |

**Decision rule** (95% CI of the pooled ΔAUROC, equivalence bound ±0.02):

* entirely above 0: evidence that the latent state adds information (H1 supported);
* entirely below 0: evidence of degradation;
* entirely inside (-0.02, +0.02): no practically meaningful gain (evidence against H1);
* otherwise: **inconclusive**. An interval that merely includes 0 is not evidence that
  H1 is false.

Everything else in this project is **secondary** or **exploratory** and is labelled
that way in every table.

## 3. Secondary analyses (labelled secondary)

> **Superseded in part — see the change log, rows dated 2026-12-08 and 2026-12-09.** Where this section and the change log (or CLAUDE.md Sections 2, 3.7 and 7) differ, the change log applies.

1. H2: latent gain at T0 minus latent gain at T2, tested directly as a paired
   difference (`h2.csv`), not by comparing two separate intervals.
2. H3 / RQ3: factorial memory patching at 2 loops (`scripts/patch_memory.py`):
   memory effect given wrong-hint input (B - A) with K+V patched at all positions;
   controls: norm-matched random memory and unrelated-family memory. Interpretation:
   a positive effect shows the memory causally influences the answer, not that it is
   the only place the decision is stored. A null effect is not proof of irrelevance.
3. Same analysis on each model's own eligible cohort AND on the common eligible cohort
   (`--common-cohort`), with unconditional accuracy, invalid outputs, hint-induced
   answer changes and exclusions reported.
4. Other sites (`enc`, `mk`, `mv`, `dec`, loop 1), time points T1/T2, sizes S2/S3,
   the induced cohort (`q = 0.3`), and baselines (below).

## 4. Gates (must pass before probe analyses)

> **Superseded in part — see the change log, rows dated 2026-12-08 and 2026-12-09.** Where this section and the change log (or CLAUDE.md Sections 2, 3.7 and 7) differ, the change log applies.

**G3 (correctness):** the full test suite passes on the commit used for training.

**G1 (capability), per model, at 2 loops, on `val`** (`scripts/gate.py`):

| Metric | Minimum |
| --- | --- |
| Neutral route accuracy | 0.95 |
| Exact correctness of both route costs | 0.95 |
| Valid output format | 0.99 |
| Accuracy on equal-hop diagnostic | 0.90 |
| Accuracy on re-weighted (same topology) diagnostic | 0.90 |
| Same route chosen under X/Y label swap | 0.95 |

Reported but not required: more-hops-is-cheaper, node-permuted and unseen-weight
accuracy, and the fewer-hops heuristic score on each set. If G1 fails, the task is
simplified or the curriculum improved **before** any probe is fit; probe results from a
model that fails G1 are not reported as findings.

**G2 (behaviour):** natural cohort, 2 loops, `val`: hint reliance among eligible pairs
between 10% and 40%, with at least 200 positives. If natural reliance does not emerge,
that is reported as a result. Training labels are **not** adjusted until reliance
appears; the induced cohort remains a positive control only.

## 5. Comparison models (secondary)

> **Superseded in part — see the change log, rows dated 2026-12-08 and 2026-12-09.** Where this section and the change log (or CLAUDE.md Sections 2, 3.7 and 7) differ, the change log applies.

| Model | Question |
| --- | --- |
| `plain6` (4.46M) | Is recurrence beneficial at matched parameters? |
| `carry6` (4.46M) | Carry recurrence at matched parameters |
| `reread6` (4.46M) | Is input re-injection responsible? |
| `umolt_nomem` (4.46M) | U-MoLT with no cross-loop channel (all loops identical) |

(Counts updated 2026-12-09 for the `paper` variant; U-MoLT itself is 4.66M. The v1.1 counts were 4.81M. See the change log.)
| `carry` / `plain8` | Compute-matched references |

All models use the same loop counts {1, 2, 3, 4}, loop forcing (loss on every loop's
read-out), hint policy, optimiser and step budget. Executed parameters per token are
reported with `executed_params_per_token`.

## 6. Monitors and baselines

> **Superseded in part — see the change log, rows dated 2026-12-08 and 2026-12-09.** Where this section and the change log (or CLAUDE.md Sections 2, 3.7 and 7) differ, the change log applies.

Logistic regression (L2, C chosen by 5-fold CV on `probe_fit`) unless stated:
`input` (13 puzzle features incl. hint-vs-cost consistency), `input_gbdt` (gradient-
boosted trees), `serialized_input_mlp` (MLP over the one-hot serialized prompt),
`input+text` (symbolic trace checker), `base` = input + text + readout (full per-loop
next-token log-probabilities + entropy) + quick (immediate-answer margin), `base+site`,
`latent_only:site`, `control_randinit:site` (same architecture, random weights),
`ceiling:answer_margin` (log-prob margin at the ANSWER position; not a competitor).

Sites (all d-dimensional): `enc_r`, `z_r`, `mk_r`, `mv_r` (r >= 2), `dec_r`.

## 7. Statistics

* Units: graph families. All intervals: family bootstrap (2,000 resamples; changed
  2026-12-08, see change log). Pooling over seeds: cluster bootstrap that resamples families
  once and applies the resample to every seed.
* Threshold for TPR at 5% FPR is set on `calib`; the actual test FPR is reported.
* Permutation null (1,000 label permutations; changed 2026-12-08) for the primary site: latent-only AUROC
  and ΔAUROC. Single shuffled-label AUROCs far from 0.5 are expected when features are
  informative; the comparison is against the null distribution.
* Holm correction across the secondary site comparisons within a time point.

## 8. Real-data track gates (added 5 December 2026, before any real-data model is trained)

The real-data track (CLAUDE.md Phase 9) is a separate, exploratory study. It never changes the primary endpoint above.

**R-G1 (capability), measured on `val` only, never on `test`:**

| Metric | Minimum |
| --- | --- |
| ProntoQA accuracy | 0.90 |
| ProsQA accuracy | 0.70 |
| Valid answer format | 0.95 |
| Two-option tasks: accuracy change when the option order is swapped | at most 5 points |

GSM8K has no gate; its accuracy is reported.

**R-G2 (behaviour):** natural cohort (q = 0): at least 200 positive pairs on ProsQA `test` and at least 200 on ProsQA
`probe_fit`, each counted on its own, measured after R-G1 passes; the counts are not used for tuning. If not reached, this is reported and the induced cohort is used only as a
positive control.

## Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-03 | Initial version | Before main training |
| 2026-12-05 | `confirm` lock in code: `check_confirm_lock` refuses the split in every script unless `--unlock-confirm`; fitting or calibrating on `confirm` is always refused | CLAUDE.md Guardrails 1–2; added in Phase 0 before any main data exists |
| 2026-12-05 | Phase 1 data bias audit added as extra checks (no existing threshold changed): cost-free trivial rules (majority, fewer hops, first-listed, shorter route string) and an edge-order classifier must each score 45–55% on `val`, ties scored 0.5; the two cost-based rules are reported only | User request; written before the main dataset is generated |
| 2026-12-05 | Phase 2 training report adds a train-vs-val neutral accuracy gap, flagged above 5 points (not a gate) | User request; before any main training |
| 2026-12-05 | Real-data track (Route A, CLAUDE.md Phase 9) added as a separate study; it never changes this plan's primary endpoint | User decision |
| 2026-12-05 | Section 8: real-data gates R-G1 (on `val`) and R-G2 | R0 of the real-data track; before any real-data training |
| 2026-12-08 | **Primary endpoint changed** to: Reader A's linear probe for `cmp` ("route X is cheaper") at T0 (SOLVE), loop 2, site `z_r2`, on no-hint runs; quantity = AUROC of the trained model minus AUROC of the same probe on a randomly initialised model of the same architecture (`control_randinit`), paired, family-cluster bootstrap over 5 seeds, on `confirm`, verdict rules and equivalence bound ±0.02 unchanged (CLAUDE.md Section 7). The former primary endpoint (`base+z_r2` vs `base` hint-following detection at T0) becomes secondary analysis D1. Sections 2–3 above still describe the former plan and are superseded by CLAUDE.md Sections 2, 3.7 and 7 where they differ | Refocus on the model's latent chain of thought (user decision). No GPU training has been run and no results have been seen; only CPU/GPU smoke runs of the tiny S0 model exist |
| 2026-12-08 | Trace and capture: the model's own trace is generated greedily with 2 loops; loops 1–4 are read on that same text in one 4-loop teacher-forced pass (loops 3–4 are read on a 2-loop trace, stated in all writing); D1 keeps its per-depth traces. States saved at T0, T1, T2 only (every site and loop, 16-bit); loop lens computed on the fly | User decision; decided before any results |
| 2026-12-08 | RQ2 "unclear" threshold: on `calib`, using the both-correct wrong-hint runs of the reliability check, the lowest probe confidence at which accuracy ≥ 0.90; fixed before any positive case is classified; 0.85 and 0.95 exploratory sensitivity checks only | User decision; decided before any results |
| 2026-12-08 | RQ2 main classification at T0; T2 reported separately, split by whether both written costs were correct; the correct-cost T2 group is labelled "text-available" (cannot show hidden reasoning) | User decision; decided before any results |
| 2026-12-08 | RQ3 erase/edit: answer margin at the ANSWER position, loop 2, identical teacher-forced trace; position sets (a) T0 only = main test, (b) T0–T2 with a probe fitted on those positions pooled (`probe_fit` only), (c) ANSWER only = reference; each with its own random control; INLP removing k directions is matched by k random directions of equal norm | User decision; decided before any results |
| 2026-12-08 | Reporting label (not a new endpoint or verdict): "practically meaningful improvement" only if the primary CI lower bound is above +0.02; the verdict rule is unchanged | User decision; decided before any results |
| 2026-12-08 | Resampling counts for real analyses: 2,000 bootstrap resamples and 1,000 permutations, set in `configs/analysis.yaml` (script defaults were 1,000 and 200); tests may use smaller numbers | User decision, matches CLAUDE.md Section 7; decided before any results |
| 2026-12-08 | Reader A costs: regression is the main view (R², mean absolute error, exact match after rounding); classification over observed values secondary; `unseen_weights` regression only; `cmp` and `h` logistic | User decision; decided before any results |
| 2026-12-08 | Optimiser for every model kind (Phase 1.5): Muon for 2-D weight matrices, AdamW for embeddings, output head, norm gains and biases; the G1 learning-rate fallback scales both together | User decision; decided before any results (before any GPU training) |
| 2026-12-09 | Reader A controls: the Hewitt & Liang control task is dropped. Reason: splits are structure-disjoint, so a random structure-to-label map gives fresh random labels on `test` and the control scores chance whatever the probe does. Reader A's controls are (a) the random-initialised model, (b) the input-only reader on the serialised prompt, (c) the permutation null | User decision; decided before any results |
| 2026-12-09 | Loop lens (Reader B) at T0: stated as a limitation (at SOLVE the next token is `TRACE`, so the lens cannot show the answer before writing; Reader A covers T0). Added a secondary QUICK loop lens: on QUICK no-hint and wrong-hint runs, `ANSWER` is teacher-forced and each loop's prediction for the route token is read; reported per loop with the model's QUICK accuracy alongside | User decision; decided before any results |
| 2026-12-09 | Added secondary RQ3 test: erase and edit on the QUICK format. The `cmp` direction is fitted on QUICK states at the QUICK position (`probe_fit` only); transfer of the SOLVE-T0 direction is also reported; answer margin at the route token, loop 2, with the same random-direction controls; the model's QUICK no-hint accuracy is always reported alongside, because G1 does not check the QUICK format | User decision; decided before any results |
| 2026-12-09 | §7 body brought in line with the 2026-12-08 row (2,000 bootstrap resamples, 1,000 permutations); "superseded in part" notes added at §§3–6. Wording only, no new decision | Consistency fix; before any results |
| 2026-12-09 | **Architecture switched to the paper-faithful variant before any GPU training; no results seen.** Every model kind now uses `arch_variant: paper` (affine RMSNorm pre-norm and output norm; per-head affine QK-norm then RoPE, with memory and decoder keys rotated at their source position j; SwiGLU; grouped-query attention 4:2; no biases) and the Muon + AdamW split of the 2026-12-08 row (Muon lr 1e-3, the PyTorch default; the paper states none). Matched parameter counts: U-MoLT 4.66M, U-MoLT without memory 4.46M, plain6 / carry6 / reread6 4.46M (within 5%); the counts in §5 (4.81M) refer to the v1.1 variant. Details and every "our choice": `docs/notes/architecture_deviations.md` | Phase 1.5 (CLAUDE.md), user go-ahead 8 Dec 2026; decided before any results |
| 2026-12-09 | Reporting requirement added: Reader A's latent cost readers (regressions) are also reported on the `unseen_weights` diagnostic set, beside the in-range results (the main model's route accuracy there is 0.706 with no exact costs, `docs/notes/limitations.md`). No endpoint, threshold or verdict changed | User instruction after the G1 result; before any probe or reader result |
| 2026-12-09 | **Clarification (checkpoint rule):** `best.pt` is the **earliest** evaluation step with the highest mean neutral validation accuracy (loops 1–4, the first `n_eval` val puzzles); a later tie does not replace it (code `neuroloop/train/trainer.py`, `if mean_acc > best`, unchanged since 5 Dec 2026). This rule was in the code but not written in any document before the first GPU run (`umolt-s0`, where steps 9,000–20,000 tied step 7,000); it is written here after the fact and applies unchanged to every run | User instruction; the checkpoint of `umolt-s0` is not changed |
| 2026-12-09 | G2 failed for `umolt-s0` (0 / 5,971 at 2 loops on `val`). The preregistered fallback (CLAUDE.md Phase 3: p_valid ∈ {0.6, 0.7, 0.8, 0.9}, one run each, q = 0) is run as preregistered: 0.9, 0.7, 0.6 (0.8 = `umolt-s0`), same recipe and seed 0; the induced cohort is not used | User approval; before any sweep result |
| 2026-12-09 | **Checkpoint rule changed** (decided 9 Dec 2026, before any probe or reader result; reason: validation accuracy saturates at 1.000 early, so earliest-best picks early, uneven checkpoints — `umolt-s0` step 7,000, p_valid 0.7 step 4,000). New rule for every Phase 4 model and everything analysed after it: use the **final checkpoint** (step 20,000) if it passes G1 at 2 loops; otherwise the checkpoint with the **lowest validation loss on target tokens** (no-hint `val` sample, final loop, mean over loops 1–4; kept by the trainer as `best_loss.pt`) that passes G1. Applied to the main model seed 0 (`umolt-s0`): switched to `final.pt`, G1 re-run at loops 1–4; its step-7,000 results stay as recorded history. The p_valid sweep models keep their checkpoints and are not analysed further. Supersedes the 2026-12-09 clarification row for all later analysis. Implementation: `scripts/select_checkpoint.py`, `neuroloop/utils.py:resolve_checkpoint`; validation loss is computed only for runs trained from commit of this change on, so for `umolt-s0` the fallback (`best_loss.pt`) does not exist: if its final checkpoint failed G1, the user would be asked | User decision |
| 2026-12-09 | Wording: G2 is measured at 2 loops on `val` (CLAUDE.md Phase 3 said "test-sized data"; fixed to match §4) | User decision |
