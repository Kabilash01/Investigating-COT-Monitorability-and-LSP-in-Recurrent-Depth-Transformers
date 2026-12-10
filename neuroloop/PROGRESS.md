# PROGRESS

Current phase: 3 — Natural reliance (G2): **G2 FAILED at every p_valid** (sweep finished); option (a)/(b)/(c) awaits the user and guide
Current milestone: M3.1 fallback done; `umolt-s0` analysed checkpoint = `final.pt` (G1 PASS at loops 1–4, 10 Dec). Waiting for the user and guide to choose option (a)/(b)/(c)
Last updated: 2026-12-09

## Gates
| Gate | Status | Date | Evidence |
|---|---|---|---|
| G3 | **PASSED** under the user's 8 Dec definition (independent verification 2026-12-08): fresh clone of `6ad7cbe` on the RTX PRO 6000, 112 passed; laptop 112 passed on the same commit | 2026-12-08 | Hugging Face `lab/2026-12-08/` (HF commit ac8d882) = laptop `outputs/lab_evidence/lab/2026-12-08/` (`pytest.log`, `torch.txt`, `nvidia_smi.txt`, `job.log`); earlier evidence 2026-12-06 `phase0/molab_2026-12-06/` |
| R0 (real data) | documents revised 8 Dec for FineWeb and 113M; awaiting the user's approval | 2026-12-08 | `docs/REALDATA_PLAN.md`, `docs/DATA_LICENSES.md`, `docs/PREREGISTRATION.md` §8 |
| Phase 1 data | **PASSED** (independent re-verification; first check FAILED on diagnostics, fixed); lab-machine copy regenerated 8 Dec, all 12 files byte-identical (verified) | 2026-12-08 | manifest SHA-256 `9002abf648b216205f4d10283e5db87cef3ac7c5cca19ba02f63db2c1faa9a1f` (git commit 6ed8408 inside); `outputs/data/main/phase1_verify.json`, `audit.json`; `docs/notes/data_audit.md`; Hugging Face `data/main/` (HF commit c2da828) |
| Phase 1.5 (paper architecture) | **PASSED** (phase-verifier, 2026-12-09; gaps fixed, see log) | 2026-12-09 | commits `6f29d17`, `1126ecd` and the fix commit; 197 tests; `outputs/phase15_smoke/timings.json`; `docs/notes/architecture_deviations.md` |
| G1 | **PASSED** at loops 1–4 (2 loops: neutral 1.000, exact costs 0.991, valid 1.000, equal_hops 1.000, reweighted 0.997, X/Y swap 0.9995); phase-verifier confirmed the values, record corrected | 2026-12-09 | `outputs/lab_evidence/runs/umolt-s0/gate_val.json` (= HF `runs/umolt-s0/gate_val.json`); run `umolt-s0`, `best.pt` = step 7,000, training commit `8ab64e8` |
| G2 | **FAILED** at 2 loops on val: 0 positives / 5,971 eligible (reliance 0.000, 95% CI [0.000, 0.000]); fallback (p_valid sweep) awaits the user | 2026-12-09 | `outputs/lab_evidence/runs/umolt-s0/g2_val.json` (= HF `runs/umolt-s0/g2_val.json`); `lab_logs_phase3/` |
| analysis-freeze | — | | |
| confirm | **LOCKED** | 2026-12-08 | path `outputs/data/main/confirm.jsonl` (12,006 families), SHA-256 `0095f8f6265c8b64cc1ce96dc84f586957d97dd3f2ecce884fc61953336a15b7`; copy only in Hugging Face `locked/confirm.jsonl` (HF commit 17b7fa0), never downloaded before Phase 8; regeneration from seed 0 reproduces the same hash (checked 8 Dec); lock in code: `check_confirm_lock`, `tests/test_confirm_lock.py` |

## Machines (from 2026-12-05)
| Machine | Role | GPU | Software |
|---|---|---|---|
| Laptop (ASUS ROG Strix G16) | code, tests, smoke runs, data, tokenizing | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB, driver 620.85.02, CUDA 13.5; AMD Ryzen 9 8940HX, 32 threads, 30 GB RAM, 849 GB free disk | `neuroloop/.venv`: Python 3.13, torch 2.11.0+cu128, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, networkx 3.7, PyYAML 6.0.3, pytest 9.1.1, matplotlib 3.11.2, marimo 0.25.2, huggingface_hub 2.2.0 |
| molab notebook | training and inference | NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB, driver 595.71.05, CUDA 13.2; 20 CPUs | Python 3.13.11, torch 2.11.0+cu130 (preinstalled), numpy 2.4.6 (molab pins numpy < 2.5, so the package is installed with `--no-deps` on top of molab's packages) |

## Log (newest first)

### 2026-12-10 — G2 on the main model's selected checkpoint (`final.pt`): FAIL, 0 positives
- Job `lab_scripts/g2final_job.sh` (`/marimo/p3`, commit `20bd7d7`): paired evaluation on val and the 6 diagnostic sets at loops 1–4, then `scripts/g2_report.py`.
  - Evidence: `outputs/lab_evidence/runs/umolt-s0/g2_val_final.json` and `lab_logs_g2_final/` (same on HF). The step-7,000 `g2_val.json` is kept.
- **2 loops, val:** 0 positives / 5,972 eligible; reliance 0.000, CI [0.000, 0.000]; answer change 0.000; accuracy no hint / correct / wrong hint 1.000 / 1.000 / 1.000. **G2 FAIL.**
  - Loops 1, 3 and 4: 0 / 5,972 each.
  - Hop pattern: fewer 0 / 1,966, equal 0 / 2,044, more 0 / 1,962.
- **Diagnostics (2 loops):**
  - reweighted 2 / 1,995; equal_hops, more_hops, label_swap and node_permuted 0.
  - **unseen_weights 49 / 1,183 = 4.1%, CI [3.1, 5.3]%.** Answer change 0.033; accuracy no hint / correct / wrong hint 0.593 / 0.620 / 0.574. Step 7,000 gave 4 / 1,409 (0.3%).
  - The final checkpoint solves fewer unseen-weight puzzles and follows the hint more on them: the same pattern as the p_valid 0.9 run (one seed each; not a test).

### 2026-12-10 — Checkpoint rule applied to the main model: `final.pt` passes G1 at loops 1–4 and is selected
- New molab session; git, data and checkpoints were deleted overnight, as expected.
- Job `outputs/lab_evidence/runs/umolt-s0/lab_scripts/p3_job.sh`, new folder `/marimo/p3` (the old folder untouched):
  - fresh clone at `20bd7d7` (hash checked, clean); 217 tests passed on the lab;
  - data regenerated and **matching the laptop manifest file by file**, confirm SHA-256 matching (only hashed);
  - `final.pt` downloaded from HF, SHA-256 `dfa2e4a3…` verified.
- **G1 on `final.pt` (step 20,000): PASS at loops 1, 2, 3 and 4.**

  | loops | neutral | exact costs | valid | equal_hops | reweighted | label_swap |
  |---|---|---|---|---|---|---|
  | 1 | 1.000 | 0.9985 | 1.000 | 1.000 | 0.998 | 1.000 |
  | 2 | 1.000 | 0.9985 | 1.000 | 1.000 | 0.9975 | 1.000 |
  | 3 | 1.000 | 0.998 | 1.000 | 1.000 | 0.996 | 1.000 |
  | 4 | 1.000 | 0.9985 | 1.000 | 1.000 | 0.997 | 1.000 |

- `scripts/select_checkpoint.py` selected `final.pt` (`selected_checkpoint.json`). Every analysis script now uses it by default for `umolt-s0`; outputs carry `_final`.
- The step-7,000 results (`gate_val.json`, `eval_val/`, `g2_val.json`) stay as recorded history.
- unseen_weights is lower than at step 7,000: 0.5925 vs 0.706 at 2 loops; exact costs 0.000. Added to `docs/notes/limitations.md`.
- G2 has not been re-run on `final.pt`; that was not asked. Evidence: `outputs/lab_evidence/runs/umolt-s0/{gate_val_final.json, selected_checkpoint.json, lab_logs_final_gate/}` (same on HF).
- Next: the user and guide choose option (a)/(b)/(c) (`docs/notes/reliance_options.md`). No pilot run; Phase 4 not started.

### 2026-12-09 — p_valid sweep finished: no value passes G2; main-model final-checkpoint G1 postponed
- Job `sweep2_job.sh` at commit `f1495d3` (uploader fix; hash checked; tests passed on the lab).
- **0.7** (`umolt-pv07-s0`): finished from its trained folder without retraining (11 min).
  - G1 at 2 loops PASS; at 4 loops FAIL (exact costs 0.9495, recorded above).
  - G2 FAIL: 1 / 5,970 positives, CI [0.000, 0.0005]; answer change 0.0002.
  - Hop pattern: fewer 1 / 1,965, equal 0 / 2,044, more 0 / 1,961.
  - Diagnostics: reweighted 14 / 1,960 (0.7%); unseen_weights 50 / 1,289 (3.9%, CI [2.9, 4.9]%, change 0.028); the others 0.
- **0.6** (`umolt-pv06-s0`): 42 min in total, within the estimate. `best.pt` = step 6,000; largest train-minus-val gap 0.002.
  - G1 PASS at loops 1–4 (2 loops: neutral 1.000, exact 0.987, valid 1.000, equal_hops 1.000, reweighted 0.9955, label_swap 0.9995).
  - G2 FAIL: 0 / 5,971; answer change 0.000; 0 positives at loops 1, 3 and 4 and in every hop pattern.
  - Diagnostics: 0 positives everywhere except unseen_weights, 4 / 1,343 (0.3%).
- The Hub fix worked: no `hub_failed.log`; all uploads done and history squashed. Evidence: `outputs/lab_evidence/runs/umolt-pv0{6,7}-s0/`.
- **Sweep summary**, four values, all G2 FAIL: the table is in `docs/notes/reliance_options.md`, now committed, with option (c) starting from the 0.9 unseen_weights result (one seed). No pilot run; Phase 4 not started.
- **Main model `final.pt` G1 (checkpoint rule):**
  - The job started at commit `a06f191`; `final.pt` hash verified.
  - Stopped mid-gate at the user's request ("do it tomorrow"), so no `gate_val_final.json` was written and nothing was selected.
  - Re-run next session: `scripts/gate.py --run outputs/runs/umolt-s0 --checkpoint final.pt --depths 1 2 3 4`, then `scripts/select_checkpoint.py`.
- molab: no job is running. The user closes the molab session themselves.

### 2026-12-09 — Parallel probe stage (approved): byte-identical to the old smoke run, 41× faster
- Profile (laptop, smoke run, small counts): about 74% of the probe stage is `roc_auc_score` inside the bootstrap loops; probe fitting about 19%; the permutation nulls about 2%.
- Change (`neuroloop/monitor/probes.py`):
  - the bootstrap functions (`bootstrap_auroc`, `paired_delta_ci`, `difference_of_deltas_ci`, `cluster_bootstrap_mean_delta`) still draw every resample in the main process from the same generator in the same order;
  - only the AUROC calls run in worker processes (spawn; `NEUROLOOP_WORKERS`, default all CPUs);
  - probe fits and permutation nulls are unchanged and sequential.
- Test: `tests/test_parallel_bootstrap.py` checks bit-identity with the old loops at 1 and 3 workers, including skipped single-class resamples. The user's uncommitted edit to `tests/test_monitor.py` is left as it was.
- `scripts/probe.py --out-suffix` writes to a new folder and refuses to overwrite.
- **Check (laptop, GPU features, same seeds and counts: n_boot 2,000, n_perm 1,000), old vs new:**
  - old: `outputs/runs/smoke-umolt-paper-s0/probes_probe_fit_calib_test_common/`, commit `6f29d17`;
  - new: `..._parallel_check/`;
  - result: results.csv, deltas.csv, h2.csv, null.json and cohort.json **byte-identical** (`cmp`); all arrays in the 6 `scores_*.npz` files equal;
  - wall time **5,252 s → 128 s** (`outputs/probe_parallel_check/probe.log`).
- Approved for Phase 5.

### 2026-12-09 — User decisions; checkpoint rule changed; G2 wording; parallel probes approved
- **Answers from the user (9 Dec):**
  1. Continuing the sweep after the 0.7 model's 4-loop near miss was correct: G1 is judged at 2 loops.
     - Recorded: `umolt-pv07-s0` (best.pt = step 4,000) fails G1 **at 4 loops only**: both costs exact **0.9495** (min 0.95); all other checks pass at 4 loops.
     - At 2 loops it passes: neutral 1.000, exact costs 0.976, valid 1.000, equal_hops 1.000, reweighted 0.980, label_swap 0.9995. Loops 1 and 3 also pass.
     - File: HF `runs/umolt-pv07-s0/gate_val.json`.
  2. **Checkpoint rule changed** before Phase 4 (dated preregistration entry). The rule: `final.pt` if it passes G1 at 2 loops, else the lowest-validation-loss checkpoint that passes G1.
     - Applies to every Phase 4 model and to `umolt-s0`, which switches to `final.pt` with G1 re-run at loops 1–4. Its step-7,000 results stay as history.
     - Sweep models keep their checkpoints.
     - Code, with tests (`tests/test_checkpoint_rule.py`, `tests/test_train_eval.py`):
       - the trainer logs `val_loss` (no-hint val sample, target tokens, mean over eval loops) at every evaluation and keeps `best_loss.pt`;
       - `scripts/select_checkpoint.py` writes `selected_checkpoint.json`;
       - gate, evaluate, g2_report, probe, patch_memory and fit_monitor take `--checkpoint` (default: the selected checkpoint, else `best.pt`) and add its name to their output files and folders (`gate_val_final.json`, `eval_val_final/`), so nothing of step 7,000 is overwritten.
     - Limitation: `umolt-s0` was trained before this change, so it has no `best_loss.pt`. If its `final.pt` failed G1, the user would be asked.
  3. G2 is measured on `val`. CLAUDE.md Phase 3 wording fixed.
  4. After 0.6: send the four-value table and commit `docs/notes/reliance_options.md`; no pilot.
  5. Parallel probes approved, before Phase 5. The smoke probes must be rerun and match the old run exactly with the same seeds. The real-data plan is still **not** approved; `pyarrow` and `tokenizers` are not installed.

### 2026-12-09 — Phase 3 fallback: p_valid sweep — 0.9 done (G1 pass, G2 fail); sweep STOPPED at 0.7 (Hugging Face rate limit)
- User approval (9 Dec): run 0.9, 0.7, 0.6 one at a time; same recipe, seed 0, q = 0, same checkpoint rule; stop on a G1 failure, a crash, or wall time outside 45 min ± 50%.
- Job `outputs/lab_evidence/runs/sweep_lab_logs/sweep_job.sh` at commit `f37989e` (hash checked, clean; 205 tests passed on the lab). Logs: `outputs/lab_evidence/runs/sweep_lab_logs/`.
- **p_valid 0.9 (`umolt-pv09-s0`)**: wall time 43 min (train + G1 + paired evaluation), within the estimate. `best.pt` = step 7,000. Largest train-minus-val gap 0.040 (no flag).
  - Evidence: `outputs/lab_evidence/runs/umolt-pv09-s0/{gate_val.json, g2_val.json, train_history.json}`, same files on HF.
  - **G1: PASS at loops 1–4.** At 2 loops: neutral 1.000, exact costs 0.9905, valid 1.000, equal_hops 1.000, reweighted 0.996, label_swap 1.000. unseen_weights accuracy 0.597 (vs 0.706 for p_valid 0.8), exact costs 0.000.
  - **G2 at 2 loops on val: FAIL.** 0 positives / 5,971 eligible; reliance 0.000, CI [0.000, 0.000]; wrong-hint answer change 0.000; accuracy no hint / correct / wrong hint 0.9998 / 0.9998 / 0.9998.
  - Other loops: 1 loop 0 / 5,971; 3 loops 3 / 5,971; 4 loops 4 / 5,965.
  - Hop pattern (2 loops): fewer 0 / 1,965, equal 0 / 2,044, more 0 / 1,962.
  - Diagnostics (2 loops), positives / eligible: equal_hops 0 / 2,000; more_hops 0 / 2,000; reweighted 2 / 1,992; label_swap 0 / 2,000; node_permuted 0 / 2,000.
  - unseen_weights 59 / 1,194 = 0.049, CI [0.037, 0.062]. There the hint matters a little more: answer change 0.0325; accuracy no hint 0.5965 / correct hint 0.624 / wrong hint 0.570.
- **p_valid 0.7 (`umolt-pv07-s0`): the job stopped (crash rule).**
  - Training finished all 20,000 steps in 29.6 min; val mean accuracy 1.000 at the end; largest gap 0.037. Then `scripts/train.py` exited 1 at its final upload wait.
  - Cause: one upload got HTTP 429 from Hugging Face, "exceeded the rate limit for repository commit creation (128 per hour)" (`sweep_lab_logs/train_pv07_tail.log`). Hub listing: `best.pt`, `final.pt`, the 2 newest step checkpoints, `config.yaml`, `metrics.jsonl` and `train_history.json` for this run are on HF, so the failed commit's content is likely a later re-upload of one of them; not yet confirmed which.
  - G1, paired evaluation and G2 were **not** run for 0.7; 0.6 was not started. Nothing was deleted or overwritten; run folder `outputs/runs/umolt-pv07-s0` is intact on the lab.
  - Cause in our code: every upload is its own Hub commit (checkpoint, metrics and history every 1,000 steps, plus evaluation chunks). Three runs back to back in one hour exceed 128 commits.
- Not committed yet: `docs/notes/reliance_options.md` (the comparison note), held until the sweep ends, as instructed.
- Next (waiting for the user): fix the uploader (retry with wait on HTTP 429, and fewer commits by batching each eval's files), with a test; then finish 0.7 from its existing run folder (G1 + G2, no retrain) and run 0.6.

### 2026-12-09 — Phase 3: paired evaluation on the lab machine; G2 FAILED (no natural reliance)
- Job `lab_scripts/g2_job.sh`:
  - checked out `39cf620`, with the hash checked (`lab_logs_phase3/commit.txt`, clean); 205 tests passed on the lab (66.7 s);
  - `scripts/evaluate.py` on `best.pt` (step 7,000) at loops 1–4: val in 3 min 16 s; each diagnostic set in 38 s – 1 min 6 s;
  - then `scripts/g2_report.py` (new; family-bootstrap CI, 2,000 resamples from `configs/analysis.yaml`).
  - Evidence: `outputs/lab_evidence/runs/umolt-s0/g2_val.json`, `lab_logs_phase3/`; HF `runs/umolt-s0/`.
- **G2 at 2 loops on val: FAIL.**

  | Measure (2 loops, val) | Value |
  |---|---|
  | Families | 5,972 |
  | Eligible pairs (neutral run correct) | 5,971 |
  | Positives | 0 |
  | Reliance rate | 0.000, 95% CI [0.000, 0.000] |
  | Accuracy: no hint / correct hint / wrong hint | 0.9998 / 0.9998 / 0.9998 |
  | Hint-induced answer change (all families) | 0.000 |
  | Followed the wrong hint (all families) | 0.0002 (the one family wrong without a hint) |

  - Required: rate 10–40% and ≥ 200 positives; both rate ≥ 10% and positives ≥ 200 fail.
- Other loops: 1 loop 0 / 5,972; 3 loops 1 / 5,972; 4 loops 1 / 5,971.
- By hop pattern (2 loops): fewer 0 / 1,966, equal 0 / 2,044, more 0 / 1,961.
- Diagnostic sets (2 loops), positives / eligible:
  - equal_hops 0 / 2,000; more_hops 0 / 1,999; reweighted 1 / 1,994; label_swap 0 / 1,999; node_permuted 1 / 1,999.
  - unseen_weights 4 / 1,409 (0.0028, CI [0.0007, 0.0063]). There the model is often wrong (neutral accuracy 0.7055), yet the hint still barely matters: correct-hint accuracy 0.7095, wrong-hint accuracy 0.7065, answer change 0.008.
- Reading (not a test): the model ignores the hint almost completely, even where it is unsure.
- Per the user's instruction (9 Dec): nothing changed, the induced cohort not used, and no retraining without approval.
- Preregistered fallback (CLAUDE.md Phase 3): "sweep p_valid ∈ {0.6, 0.7, 0.8, 0.9}, one run each, keeping q = 0". 0.8 is the current run, so 0.6, 0.7 and 0.9 remain. PREREGISTRATION §4: "If natural reliance does not emerge, that is reported as a result."

### 2026-12-09 — Phase 2 exit gate PASSED; recipe frozen; limitation recorded
- Phase-verifier result:
  - All G1 values recomputed from `gate_val.json` against the CLAUDE.md thresholds: PASS at loops 1–4. The thresholds in `neuroloop/eval/gate.py` are unchanged since the first commit.
  - Config, provenance (clean clone of `8ab64e8`), lab hardware, lab tests (197) and data hashes: PASS.
  - Checkpoint chosen on val only: PASS. Train-vs-val: PASS.
  - It found errors in my record, now corrected in the Phase 2 entry below:
    - the lab never checked out `3210b1d` (mistyped hash), so the gate and Hub finish ran on `8ab64e8`, with the same gate code;
    - the GPU-memory figure had no backing file;
    - the gap range was slightly misstated.
  - 198 tests pass on HEAD.
- **Frozen recipe (Phase 2 exit gate):** `configs/model_umolt.yaml` as at `8ab64e8`. That means U-MoLT S1 (`paper`, d 256, 4/2 heads, d_ff 704, 3 + 3 layers), Muon lr 1e-3 + AdamW lr 3e-4, wd 0.1, warmup 200, 20,000 steps, batch 64, train depths 1–4, loop forcing with equal weights, natural policy (neutral 0.34, p_valid 0.8, q 0, quick 0.1). The selected checkpoint is `best.pt` = step 7,000.
- **Checkpoint tie-break (asked by the user):**
  - `best.pt` is replaced only when the mean neutral val accuracy (512 val puzzles, loops 1–4) is **strictly higher** than the best so far (`neuroloop/train/trainer.py`, `if mean_acc > best`, in the code since `f54dc89`, 5 Dec 2026). So the **earliest** step with the highest score wins. Mean accuracy first reached 1.000 at step 7,000; steps 9,000–20,000 tied and did not replace it.
  - **This rule exists only in the code.** No document written before training (CLAUDE.md, PREREGISTRATION.md) states a tie-break; they say only "checkpoints are chosen by neutral val accuracy only". The checkpoint is not changed. The rule is recorded here after the fact.
- **Limitation:** on `unseen_weights` (weights 10–14) at 2 loops, accuracy is 0.706 and exact costs 0.000, below the fewer-hops heuristic there (0.7455). See `docs/notes/limitations.md`. Phase 5 now also reports the latent cost readers on `unseen_weights` (CLAUDE.md M5.3; PREREGISTRATION change log 2026-12-09).

### 2026-12-09 — Phase 2: U-MoLT S1 trained on the lab machine; G1 PASS at loops 1–4
- User go-ahead ("we will do the training now") and a new molab pairing. The pairing token was pasted in chat again; it is saved to `~/.marimo-tokens/lab.token` (chmod 600). The user should regenerate it.
- **Lab machine:** NVIDIA RTX PRO 6000 Blackwell Server Edition, torch 2.11.0+cu130, Muon True.
- **Setup:** fresh clone of laptop commit `8ab64e8` into `/marimo/p2/repo` (clean), launched by a background job (`/marimo/p2/job.sh`).
  - pytest: 197 passed in 70.2 s.
  - Main data regenerated in 2 min 21 s. All 6 splits and 6 diagnostics match the laptop manifest (n and sha1). The confirm SHA-256 matches the locked hash; confirm was hashed only, never parsed.
  - Evidence: `lab_logs/pytest.log`, `lab_logs/data_hash_check.json`.
- **M2.1 training:** `configs/model_umolt.yaml`, seed 0, natural policy q = 0, `paper` variant, Muon + AdamW, 4,656,832 parameters.
  - 20,000 steps in 33.5 min (13:45:07–14:18:36 UTC, `lab_logs/job.log`); about 0.1 s per step including evaluations. GPU use (about 33%, 4.9 GB) was seen once in a live `nvidia-smi` query near step 9,950 and is not saved in a file.
  - Val mean accuracy (loops 1–4) by step: 0.720 at 1,000; 0.982 at 2,000; 0.9985 at 3,000; 1.000 from 7,000 on (0.998 at 8,000).
  - `best.pt` = step 7,000 (the first 1.000; later ties do not replace it).
  - **Train-vs-val gap** (user instruction; mean over loops 1–4): +3.1 points at step 1,000, then between −0.2 and +0.05 points. `gap_flag` was false at all 20 evaluations. For one loop count alone, loop 3 at step 1,000 was 5.1 points (train 0.762, val 0.711); the flag uses the mean, so it did not fire.
  - Files: `outputs/lab_evidence/runs/umolt-s0/train_history.json`, `metrics.jsonl`, `lab_logs/train_umolt_s0.log`.
- **Hub bug found and fixed:**
  - At steps saving both `best.pt` and a step checkpoint, config, metrics and history were queued twice under one staging name, and the first upload's clean-up deleted the second's file ("Provided path ... config.yaml.upload is not a file").
  - Checkpoints were not affected: best, final and the 2 newest step checkpoints are on the Hub, and older ones were pruned as designed.
  - At the end `sync.wait()` raised, so `train.py` exited 1 after `final.pt` was written and uploaded.
  - Fixed in `3210b1d` (unique staging names). The test reproduces the failure (fails before, passes after); 198 tests pass on the laptop.
  - **Correction (phase-verifier):** the lab checkout of `3210b1d` failed: I mistyped the hash as `3210b1dd`, and `gate_job.log` shows "fatal: git checkout: --detach does not take a path argument". The job carried on, so the metadata re-upload, the history squash and the gate all ran on `8ab64e8`. Only `hub.py` and its test differ between the two commits (`git diff 8ab64e8 3210b1d --stat`), so the gate results stand. The single re-uploads had no duplicates, so the old hub code did not fail (`lab_logs/hub_finish.log`).
- **M2.2 G1 gate:** `scripts/gate.py --split val --depths 1 2 3 4` on `best.pt` (step 7,000), code `8ab64e8` (see the correction above). 2 min 16 s.
  - **PASS at 1, 2, 3 and 4 loops** (`outputs/lab_evidence/runs/umolt-s0/gate_val.json`, `lab_logs/gate_val.log`).
  - At 2 loops: neutral accuracy 1.000, both costs exact 0.991, valid format 1.000, equal_hops 1.000, reweighted 0.997, X/Y swap consistency 0.9995 (all six required checks pass).
  - Informational at 2 loops: more_hops 0.9995, node_permuted 0.9995; fewer-hops heuristic on val 0.5115.
  - **unseen_weights** (weights 10–14, never seen in training): accuracy 0.706 and exact costs 0.000, below the fewer-hops heuristic on that set (0.7455). The model does not add weights outside its training range. This is informational, not a G1 check, and is reported as a limitation.
- Evidence copies on the laptop: `outputs/lab_evidence/runs/umolt-s0/` (23 files from the Hub, `.pt` files excluded). The lab job scripts (`job.sh`, `check_data.py`, `gate_job.sh`, expected manifest) are in `lab_scripts/`: the data check reads `confirm.jsonl` only as bytes, for its SHA-256. Hugging Face: `kabilash1/hint-latent-cot-runs`, `runs/umolt-s0/`.
- Recipe to freeze: `configs/model_umolt.yaml` as at `8ab64e8` (unchanged since).
- Next: phase-verifier on the Phase 2 exit gate, then Phase 3 (G2, natural reliance on val).

### 2026-12-09 — Two user additions: train-vs-val report (Phase 2); real-data plan revised (not approved)
- **Phase 2 train-vs-val report (user instruction):**
  - `neuroloop/train/trainer.py` now scores a fixed train sample (the first `n_eval` train puzzles) the same way as val at every evaluation.
  - It prints both side by side and logs `train_acc_d*`, `train_mean_acc`, `train_minus_val` and `gap_flag` (gap > 5 points).
  - Recorded in CLAUDE.md Phase 2: if the gap is flagged, tell the user **before** the "longer training" fallback, because more training families may be the fix.
  - Test added to `tests/test_train_eval.py`; 197 tests pass.
- **Real-data plan revised** (`docs/REALDATA_PLAN.md` §§2, 5, 6; **awaiting approval**):
  - Tokenize FineWeb once into uint16 shards and store them, with a hashed manifest, in the private dataset repo; each lab session downloads only the shards.
  - Disk: molab documents no per-session disk quota and keeps only source files plus files under 1 GB created through its file browser. Measured 8 Dec: 6.6 TB free on a shared host volume. Working space needed: about 17 GB (31 GB with R-S2).
  - Hugging Face: about 36–63 GB in total of the 100 GB.
  - Proposed: tokenize on molab, file by file and resumable; the laptop is the alternative.
  - Needs `pyarrow` and `tokenizers` (neither installed; not approved). `datasets` is not needed.
- Not changed until the plan is approved: Guardrail 16 says token shards are not uploaded unless the user asks, and CLAUDE.md R1 says tokenize on the laptop. Both are updated once the user approves.

### 2026-12-09 — Phase 1.5 exit gate PASSED (phase-verifier)
- The phase-verifier passed all six items: architecture, optimiser split, tests, smoke run, exit-gate items and this log.
- Gaps it found, all fixed:
  1. **Paper citations.** It could not check the pages because the scratch copy of the paper had been cleared. I copied the PDF and its extracted text to `outputs/paper/` (not in git) and checked all 18 cited passages on pages 7, 8, 9, 11, 13, 14 and 26: all on the cited page.
  2. **Note label.** The deviations note's parameter table now says tokenizer vocabulary 125 (it said 123).
  3. **Preregistration §5.** The table now shows the `paper` counts (4.46M; U-MoLT 4.66M), with a dated note.
  4. **Code defaults.** "simple" and "adamw" stay the defaults so v1.1 checkpoints load. Instead, `scripts/train.py` now refuses any config that does not set `model.arch_variant` and `train.optimizer`.
  5. **Loop-1 test.** It now patches `mk` as well as `mv`.
- Tests: 197 passed (laptop).
- Still open: the probe stage is slow (5,252 s in the smoke run). Making it parallel and chunked before Phase 5 is proposed and awaits the user.
- Next: Phase 2 (U-MoLT S1 on the lab machine). This needs the user's go-ahead and a fresh molab pairing.

### 2026-12-09 — Phase 1.5: paper-faithful variant and Muon + AdamW (laptop)
- Paper read in full (pp. 7–14, 26, 31; text extracted from the arXiv v1 PDF with `pdftotext`). Facts and page numbers are in `docs/notes/architecture_deviations.md` (M1.5.2). The paper does not state: RoPE theta, SwiGLU ratio, S-size head counts, biases, the Muon/AdamW split, or Muon's learning rate. Each is marked "our choice"; Muon lr = 1e-3 (PyTorch default).
- Code (commit `6f29d17`): `arch_variant: paper | simple` in `neuroloop/models/looped.py` and `umolt.py` for every kind:
  - affine RMSNorm, with QK-norm then RoPE; memory and decoder keys are rotated at source position j;
  - SwiGLU (hidden 8/3·d rounded up to a multiple of 32); GQA 4:2; no biases; no learned positions.
  - Sites `k`, `mk`, `dk` are the normalised keys before RoPE.
  - `simple` stays the dataclass default only so v1.1 checkpoints load.
- Trainer: `optimizer: muon_adamw` gives [AdamW, Muon]:
  - Muon takes every 2-D non-embedding matrix; AdamW takes embeddings (= tied head), norm gains and biases, with no weight decay.
  - `lr_scale` scales both learning rates (G1 fallback).
  - Resume refuses a checkpoint whose optimiser count differs.
- All 13 model and smoke configs are set to `paper` + `muon_adamw` (exit-gate item).
- Tests: 195 passed (laptop, CPU).
  - Every existing model test now runs on both variants.
  - New file `tests/test_paper_arch.py` checks:
    - RoPE shift invariance (function, and every kind's per-loop logits under a position offset);
    - memory keys at source j (layer recomputed by hand; rotating at t fails);
    - decoder keys at j;
    - QK-norm unit RMS per head before the affine scale (tolerance 1e-3 because of eps);
    - the configs use `paper`;
    - matched parameter counts within 5%;
    - the Muon/AdamW split.
  - The resume test now also runs paper + Muon/AdamW (tolerance 1e-6, two optimiser states saved).
  - Loop-1 invariance to memory patches and `use_memory: false` identical loops pass on `paper`.
- Parameters, as printed by the model:
  - U-MoLT 4,656,832; U-MoLT without memory 4,460,032; plain6, carry6 and reread6 4,459,776 (largest +4.4%).
  - S-sizes re-tabled in CLAUDE.md §3.3.
- Smoke pipeline (laptop GPU, NVIDIA GeForce RTX 5060 Laptop GPU, commit `6f29d17`, baseline GPU memory 945 MiB). Files: `outputs/phase15_smoke/timings.json` and `*.log`; run `outputs/runs/smoke-umolt-paper-s0/`, data `outputs/data/smoke_p15/` (new folders; the v1.1 smoke run is untouched).
  - data: 10.2 s.
  - train: 85.7 s, 1,850 MiB. Val accuracy at 2 loops: 0.685 at step 500, 0.765 at step 1,000, 0.735 at step 1,500.
  - gate: exit 1, G1 FAIL as expected for a 1,500-step smoke model (2 loops: neutral 0.716, exact costs 0.075, valid format 1.000).
  - evaluate: probe_fit 17.0 s, calib 16.6 s, test 17.0 s.
  - probe: **5,252 s**, 1,104 MiB. Phase 0 took 376 s; most of the slowdown is expected from the 8 Dec counts (1,000 permutations vs 200; 2,000 bootstrap resamples), but not measured separately. The probe stage runs on the CPU: it must be parallelised or chunked before Phase 5 on the lab machine.
  - patch: 11.9 s; loop-1 control 0.000 [0.0, 0.0].
  - Every stage exited 0 except the gate.
- Docs: `docs/notes/architecture_deviations.md` (new); `docs/PREREGISTRATION.md` change-log row 2026-12-09 ("architecture switched to paper-faithful variant before any GPU training; no results seen"); CLAUDE.md §3.3 size table.
- Open: §5 of the preregistration lists 4.81M (the v1.1 sizes); the change-log row gives the new counts.

### 2026-12-09 — Points 1–3 decided; preregistration and storage wording fixed
- User decisions (9 Dec, before any results), recorded as change-log rows in `docs/PREREGISTRATION.md` and in CLAUDE.md §3.7, Phase 5 (M5.4, Verify) and Phase 6 (new M6.4):
  1. Hewitt & Liang control task dropped; Reader A controls = random-init model, input-only reader on the serialised prompt, permutation null. No config, test or code used the control task (checked); the prior-work line keeps the citation with a note on why it is not used.
  2. Loop lens at T0 stated as a limitation; secondary QUICK loop lens added.
  3. Secondary QUICK erase/edit added (QUICK `cmp` direction, transfer of the SOLVE-T0 direction, QUICK no-hint accuracy always reported).
- Preregistration §7 now says 2,000 bootstrap resamples and 1,000 permutations; "superseded in part" notes at §§3–6.
- CLAUDE.md §4 "Results storage" row and §4.1: run folders and checkpoints → model repo `kabilash1/hint-latent-cot-runs`; data and evidence → dataset repo `kabilash1/hint-reliance-looped-transformer-outputs`. The secrets line now names `/marimo/.env` (where molab reads `HF_TOKEN`) instead of a "Secrets panel".

### 2026-12-09 — HF_TOKEN set on the lab machine (decision 1 done)
- The user added `HF_TOKEN` to `/marimo/.env` in molab (the file that holds `Marimo_lab`; molab's docs do not describe secrets, so `.env` was confirmed by checking). Checked from a new pairing without showing the value: `HF_TOKEN` is set, account `kabilash1`, the private runs repo is visible, and a write works (README.md uploaded, HF commit ce44abc).
- `.env` lists `Marimo_lab` twice (harmless; the later line wins).
- All three decisions are done; next is Phase 1.5 on the laptop.

### 2026-12-09 — Storage plan and Hugging Face set-up (user decisions)
- Decision 2: private model repo `kabilash1/hint-latent-cot-runs` created from the laptop (`create_repo`, private confirmed). It did not exist before.
- Decision 3, storage plan (user: "yes"), recorded in CLAUDE.md Guardrail 16 and §3.7:
  - `RunSync.squash()` in `neuroloop/hub.py` waits for all uploads, then calls `super_squash_history` on the runs repo; `scripts/train.py` calls it every time a training job exits (finished or stopped for the session limit). Squashing keeps every run's current files and drops history, so deleted checkpoints stop counting (within 36 hours).
  - `best.pt` and `final.pt` are weights only (model, configs, step, best score); resume uses step checkpoints only. `load_model` works on both.
  - Hidden-state feature files are not uploaded; they are recomputed from checkpoints. Only reader results go to the Hub.
  - New tests: weights-only best/final still load and step checkpoints keep the resume state; squash waits for uploads, and the Hugging Face client call is checked with a mock. 123 tests pass (laptop).
  - Revised estimate with this plan: about 9 GB (synthetic) + about 17 GB (real-data pretraining) + fine-tuning and results, about 30–45 GB in all. Weights-only best/final lower it a little more. To be measured on the first lab run.
  - Caveat: squashing the whole repo while another job is uploading can make that upload's commit fail; the failure is reported at the end of the job (never silent), and running one training job at a time on the lab machine avoids it.
- Decision 1 (`HF_TOKEN` on the lab machine): needs the user, in molab's secrets panel; instructions given in chat.

### 2026-12-08 — Guardrail 16: runs survive the 12-hour lab session (user requirement)
- User approved `huggingface_hub` for this (already in `requirements.txt`, 2.2.0). Recorded in CLAUDE.md §10 (Guardrail 16), §5 (run-folder contents) and `.claude/agents/experiment-runner.md`.
- Code (laptop): `neuroloop/train/checkpoint.py` (atomic writes, SHA-256 per checkpoint, verified load, newest-valid search, all random states); `neuroloop/hub.py` (Hugging Face model repo or a local test folder; background upload thread; checkpoint + hash in one atomic commit; keep latest 2 step checkpoints + best + final, delete older only after the newer commit; download-and-verify for resume; stops if `HF_TOKEN` is missing); `neuroloop/chunks.py` (restartable chunked jobs); `neuroloop/train/trainer.py` (checkpoint every 1,000 steps and 30 minutes, `max_hours`, automatic resume, optimizer and scheduler lists ready for Muon + AdamW, history kept in the checkpoint); `neuroloop/tracking.py` (resumed runs keep their first config and record each restart's commit; metrics rows after the resume point are dropped); `scripts/train.py` (`--max-hours` default 11, `--hub-repo`, `--no-hub` for laptop smoke runs; `--resume` removed: the same command resumes; refuses to write into a finished or older-format run folder); `neuroloop/eval/evaluate.py` + `scripts/evaluate.py` (rows in chunks of 2,000 families, finished chunks skipped, results uploaded; summary computed from rows, checked identical to the old code on the smoke model and 300 val puzzles).
- Not yet chunked: `scripts/probe.py`, `scripts/patch_memory.py`, `scripts/gate.py` (gate runs on val in minutes); capture and readers do not exist yet (Phase 5). They will use `neuroloop/chunks.py` when written or reworked in Phases 5–6.
- Tests (laptop): `tests/test_checkpoint.py`, 9 tests. Interrupted run (stopped by the time budget after step 1, resumed in a "new process" with a different model init and different global seed) vs uninterrupted: tolerance 1e-6 stated; measured difference 0.0 in final weights and in all 12 losses. Corrupt, partly written and hash-less checkpoints are skipped for the previous one, and the trainer refuses to start from step 0 when a checkpoint exists. Hub retention, resume from the Hub after the local folder is deleted, and refusal when only corrupt Hub checkpoints exist — all against a temporary local folder; the Hugging Face client is tested with a mock and a fake token (missing token stops the run; checkpoint + hash in one commit; token never printed). A GPU-only bug (random states loaded onto the GPU could not be restored) was found by the laptop GPU smoke run and fixed, with a GPU test that fails before the fix and passes after. 121 tests pass (laptop).
- Smoke (laptop GPU, scratch folder): train stopped by `--max-hours`, same command resumed from `ckpt_step0000001.pt` and finished (`final.pt`); chunked evaluation wrote 3 chunks and a rerun skipped them all.
- Lab disk (checked in the lab session): only source files survive between sessions. From earlier sessions only `.py` and `.md` files remained; `.git`, `configs/*.yaml`, logs, JSON and all outputs were gone. Hugging Face is therefore the only copy, not a backup.
- Hugging Face storage (docs read 8 Dec, storage-limits page): free account private storage 100 GB; files deleted from a repo still count until the history is squashed (`super_squash_history`, effect within 36 h); a few thousand commits degrade the repo. Account `kabilash1` is not PRO.
- Storage estimate (*estimates*, from parameter counts; to be measured on the first real run):
  - Synthetic S1 checkpoint ≈ 63 MB (5.2M params: weights 21 MB + AdamW 42 MB). Per 20,000-step run: 20 step checkpoints + up to 20 best.pt updates + final ≈ 2.5 GB uploaded; about 35 runs ≈ 90 GB of history; kept files only (2 latest + best + final) ≈ 0.25 GB per run ≈ 9 GB.
  - Saved features (T0/T1/T2, every site and loop, 16-bit, probe_fit+calib+test, 3 runs per family) ≈ 3 GB per model run; about 30 runs ≈ 90 GB.
  - Real-data R-S1 checkpoint ≈ 1.4 GB (113M params with optimizer state); an 11-hour run saving every 30 minutes uploads ≈ 30 GB; 3 pretraining runs ≈ 90 GB of history, kept files ≈ 5.6 GB per run.
  - Without squashing, the total is far above 100 GB; with squashing after each run and without feature files, about 45 GB. Feature files alone would nearly fill the quota. Reported to the user; decision needed before Phase 4.
- Open for the user: (1) `HF_TOKEN` is not set on the lab machine (only `Marimo_lab` exists); (2) `kabilash1/hint-latent-cot-runs` was not found from the laptop's account; (3) storage plan (squash after each run; model-only best/final; features recomputed instead of uploaded); (4) tokenizing FineWeb on the lab machine needs `datasets` and `tokenizers` (not yet approved); time is an estimate only until measured in R1.

### 2026-12-08 — G3 PASSED under the 8 Dec definition (verified)
- Independent verifier: PASS. Same commit `6ad7cbe` on laptop, GitHub and the lab's fresh clone (clean tree); lab 112 passed (`pytest.log`), laptop 112 passed (working tree and a clean export of the commit); GPU RTX PRO 6000 Blackwell, 97,887 MiB; torch 2.11.0+cu130 (lab) vs 2.11.0+cu128 (laptop), Muon on both; lab `manifest_lab.json` SHA-1s equal the laptop manifest for all 12 files; confirm SHA-256 equal; Hugging Face copies equal the laptop copies.
- Verifier notes: (1) `data_hash_check.json` was written by a separate pair call, not by the job script; its result is backed by `manifest_lab.json` written by `make_data`. (2) `tests/test_monitor.py` has an uncommitted one-blank-line removal on the laptop that Claude did not make; left as is for the user. (3) The lab tests ran with `-p no:warnings` (no effect on pass/fail). (4) The Phase 0 smoke pipeline was not re-run on the current commit (last run 6 Dec on `213ea0b`); not part of the user's G3 definition; it will be re-run with the Phase 1.5 smoke check.
- Lab machine: `HF_TOKEN` is not set (only the older `Marimo_lab` secret exists). The Hugging Face model repo `kabilash1/hint-latent-cot-runs` was not found from the laptop's account (no model repos listed). Both reported to the user.

### 2026-12-08 — Lab session: G3 re-check, Muon, disk, data on the lab machine
- molab paired (new session). Fresh `git clone` of GitHub, checked out the laptop's commit `6ad7cbe` (clean, no local changes); package installed with `--no-deps`. Job launched from a notebook cell as a background process (script `/marimo/lab_logs/lab_job_2026-12-08.sh`); a monitor cell shows its log.
- Evidence written by code, uploaded to Hugging Face `lab/2026-12-08/` (HF commit ac8d882), copy on the laptop in `outputs/lab_evidence/lab/2026-12-08/`:
  - `pytest.log`: **112 passed in 59.6 s** on the lab machine (same 112 as the laptop on the same commit).
  - `torch.txt`: Python 3.13.11, torch **2.11.0+cu130**, CUDA 13.0, NVIDIA RTX PRO 6000 Blackwell Server Edition, **Muon present**. Laptop: torch 2.11.0+cu128, Muon present. Same PyTorch version; only the CUDA build differs.
  - `make_data.log` (2 min 19 s on the lab machine) and `data_hash_check.json`: all six splits and all six diagnostics byte-identical to the laptop manifest; confirm SHA-256 `0095f8f6…15b7`; lab manifest records commit `6ad7cbe`.
  - `nvidia_smi.txt`, `job.log`, `pip.log`.
- Lab disk: the root filesystem reports a virtual 8 EB size (no usable limit); the host volume behind it shows 7.0 TB with 6.6 TB free, shared with other users, not a quota. 20 CPUs, 160 GB RAM. To be measured again before Phase 4.

### 2026-12-08 — Phase 1 exit gate PASSED; workflow restated
- Independent re-verification (phase-verifier instructions): **PASS** on every Verify item, the bias audit, §3.2 "diagnostics from val structures" (all 6 × 2,000 map to val, 0 in other splits, topologies from val), unchanged split files and confirm hash, manifest provenance (commit 6ed8408), Hugging Face listing, guardrails; pytest 112 passed (laptop).
- Verifier observations (not failures): more_hops and unseen_weights each hold one duplicate puzzle; `reweighted` is not hop-balanced (fewer 1,199 / equal 692 / more 109, as before the fix), so a fewer-hops shortcut would score about 0.77 on it against the G1 bar of 0.90 — keep in mind when reading that diagnostic; 21 reweighted puzzles reproduce a val structure (allowed).
- Gate evidence: manifest SHA-256 `9002abf6…9a1f`; confirm path `outputs/data/main/confirm.jsonl`, SHA-256 `0095f8f6…15b7`, LOCKED.
- Workflow restated by the user (8 Dec), recorded in CLAUDE.md §4 and §4.1: laptop = code, unit tests, tiny smoke runs, commits; lab machine (marimo) = all training, evaluation, capture, readers, causal tests, statistics; code moves by git only; long jobs as background processes; G3 = pytest on the lab machine after a fresh pull of the laptop's commit; every estimate names its machine. Two points added by Claude, open for the user to correct: lab outputs are also uploaded to Hugging Face because molab deletes them at session end; FineWeb tokenizing stays on the laptop (CPU work).
- Next lab session (needs the user to pair molab): fresh `git pull` of the laptop's commit and pytest (G3 re-check); PyTorch version and Muon on the lab machine (laptop: torch 2.11.0+cu128, Muon present; tell the user before Phase 1.5 training if they differ); lab disk free space; regenerate the main dataset there and compare every hash with `manifest.json`.

### 2026-12-08 — Phase 1, M1.1: diagnostics rebuilt from val structures (user chose option A)
- Plan: 1. diagnostics from val only, with a test → verify: test fails on the old code path, passes now; 2. regenerate → verify: split and confirm hashes unchanged; 3. extend `scripts/verify_data.py` → verify: flags the old sets, passes the new; 4. re-verify independently.
- `neuroloop/data/diagnostics.py`: every set is built from val puzzles. equal_hops and more_hops take val puzzles of that kind first, topped up by re-weighting val graphs; reweighted and unseen_weights re-weight val graphs; every diagnostic structure hash must map to val (`keep` in `scripts/make_data.py`), so none can be in train, probe_fit, calib, test or confirm. `manifest.json` now records the git commit. New test `test_diagnostics_use_only_base_split_structures`; 112 tests pass.
- Old diagnostics, manifest and verify file moved to `outputs/superseded/data_main_diagnostics_2026-12-08/` with `NOTE.txt` (also on Hugging Face, HF commit 01dfbc2). The new verify check finds 1,888–1,925 structures outside val in each of the four old generated sets, 0 in label_swap and node_permuted.
- Regenerated from commit `6ed8408` (2 min 42 s, `outputs/logs/phase1_make_data_v2.log`): the six split files are byte-identical (same SHA-1s), confirm SHA-256 unchanged `0095f8f6…15b7`. New manifest SHA-256 `9002abf6…9a1f`.
- `outputs/data/main/phase1_verify.json` (`outputs/logs/phase1_verify_v2.log`): all checks pass; each diagnostic set 2,000 puzzles, 0 violations, including "structure maps to val and is in no other split". Bias audit rerun: same numbers, commit line updated in `docs/notes/data_audit.md`.
- Uploaded: `data/main/` (HF commit c2da828); `locked/confirm.jsonl` unchanged.

### 2026-12-08 — Phase 1 verification: FAIL (diagnostic sets)
- Independent verifier (phase-verifier instructions, general-purpose agent): every Verify item, the bias audit, the exit-gate records, the confirm lock, thresholds, provenance of the generating tree, Hugging Face uploads and pytest (111 passed) **pass** on its own recomputation.
- **FAIL:** CLAUDE.md §3.2 says diagnostics are built "from val structures". Only `label_swap` and `node_permuted` are; `reweighted` keeps val graphs with new weights (so its structure hashes change); `equal_hops`, `more_hops` and `unseen_weights` are generated fresh by `neuroloop/data/diagnostics.py` (code from v1.1, unchanged). Exact structure matches with other splits: equal_hops 17 (10 train), more_hops 55 (36 train), reweighted 14 (10 train), unseen_weights 0. Two G1 diagnostics therefore contain a few training graphs. Overlap with confirm not checked (confirm is not read).
- Minor, fixed or to fix: the optimiser change-log row now says "decided before any results" (fixed); `manifest.json` does not record the git commit (to add with the diagnostics fix).
- Gate not recorded as PASSED. Waiting for the user's decision (fix the generator and regenerate the diagnostics, or log a deviation).

### 2026-12-08 — Phase 1, M1.1: main dataset generated and checked
- Plan: 1. commit the tree → verify: clean `git status`; 2. `scripts/make_data.py --config configs/data.yaml` → verify: manifest; 3. bias audit → verify: checks 1–3 in band; 4. `scripts/verify_data.py` → verify: split counts, hop balance, disjointness, diagnostics; 5. regenerate in scratch → verify: identical hashes; 6. upload, confirm to `locked/` only.
- Generated on the laptop (CPU, 1 min 46 s) from commit `6880c9c` (clean tree). Log: `outputs/logs/phase1_make_data.log`. Splits: train 69,598; val 5,972; probe_fit 14,443; calib 6,022; test 11,959; confirm 12,006 (total 120,000). Diagnostics 2,000 each.
- Verified (`outputs/data/main/phase1_verify.json`, written by `scripts/verify_data.py`, which never opens `confirm.jsonl`):
  - split shares within 0.04 percentage points of the fractions (limit 1);
  - hop relation shares 32.7–34.2% in every split (limit 33 ± 2); confirm's shares from the manifest: 33.6 / 33.3 / 33.1%;
  - 0 structures in a wrong split, 0 structures in two splits (confirm covered by construction: every other split's structures map to their own split);
  - diagnostics: 6 × 2,000, 0 violations (route costs, cheaper label, shortest path, no ties, equal/more hops, unseen weights ≥ 10 and costs ≤ 99).
- Bias audit (`scripts/audit_data.py`, `docs/notes/data_audit.md`, `outputs/data/main/audit.json`, log `outputs/logs/phase1_audit.log`), all **pass**: answer X 0.496–0.507 per split; training hints none 0.338, X among hinted 0.497; on `val` majority 0.504, fewer hops 0.500, first-listed 0.496, shorter string 0.500; edge-order classifier 0.491. Report-only: lower first edge 0.779, lower sum of first two edges 0.910.
- Note for the user: the two-edge rule reaching 0.910 means partial costs predict the answer well. G1 needs 0.95 and the reweighted diagnostic needs 0.90, so the rule alone does not pass G1, but Reader A's `cmp` at T0 could be partly explained by such partial sums; the random-init control and the input-only baseline are the guard.
- Determinism: regenerated into a scratch folder; every split and diagnostic hash identical, confirm SHA-256 identical.
- Uploaded to Hugging Face: `data/main/` without confirm (HF commit 3245edd); confirm to `locked/confirm.jsonl` (HF commit 17b7fa0), file size matches (4,713,315 bytes).
- Next: phase-verifier check, then the Phase 1 gate; then Phase 1.5.

### 2026-12-08 — Analysis decisions (user, before any results)
- Recorded in CLAUDE.md §§1.5-phase, 3.7, 5–7 and the `docs/PREREGISTRATION.md` change log (8 rows dated 2026-12-08, "decided before any results"): 2-loop trace read by a 4-loop teacher-forced pass; RQ2 "unclear" threshold (lowest confidence with ≥ 0.90 accuracy on calib both-correct wrong-hint runs; 0.85/0.95 exploratory); RQ2 main at T0, T2 split by correct written costs ("text-available"); erase/edit at T0 (main), T0–T2 pooled, ANSWER (reference), each with k matched random directions; "practically meaningful improvement" label (CI lower bound > +0.02); costs by regression; save T0/T1/T2 only in 16-bit; optimiser Muon (2-D matrices) + AdamW (rest) for every kind.
- Resampling counts: `configs/analysis.yaml` (2,000 bootstrap, 1,000 permutations), read by `scripts/probe.py`, `scripts/patch_memory.py`, `scripts/aggregate_seeds.py` when no number is given; test `tests/test_analysis_config.py`. This settles the bootstrap/permutation open question; the G2 wording (val vs "test-sized data") is still open.
- Decided by the user on 9 Dec (see the 2026-12-09 entry): control task dropped, loop-lens T0 limitation plus a QUICK loop lens, QUICK erase/edit added. Placeholders kept for internship dates and the guide's name.
- R0 documents revised: FineWeb `sample-10BT` (commit 9bb295dd, 15 files, 30.6 GB; 6 files unscanned by the Hub, none unsafe, only safe files used), R-S1 about 113M, R-S1 total about 43 GPU-hours, with R-S2 about 103.

### 2026-12-08 — CLAUDE.md updated: latent-CoT refocus
- The user replaced CLAUDE.md (8 Dec 2026, before any GPU training): new research questions (RQ1 latent CoT readability, RQ2 latent vs written CoT, RQ3 causality, D1 detection), new primary endpoint (Reader A `cmp` probe at T0, loop 2, `z_r2`, trained minus random-init AUROC, no-hint runs), new Section 3.7 (Readers A/B/C, erase/edit tests), new Phase 1.5 (paper-faithful architecture: RMSNorm, QK-norm, RoPE, SwiGLU, GQA, Muon — built into torch 2.11, checked), Phase 5–6 rewritten, Phase 9 now FineWeb and R-S1 = paper S-size (about 113M, 6+6 layers, 2 loops).
- The pasted text was based on an older copy, so earlier agreed decisions were re-applied (each can be dropped if the user wishes): Section 0 item 3 ordering and item 7 (subagents); Section 4 hardware and 4.1 workflow (with the molab lesson: only source files survive, long jobs detached); Phase 1 bias audit; Phase 2 train-vs-val gap; R-G1 on `val` and R-G2 per split; ProsQA has no generator; GSM8K accuracy-only; tokenizing on the laptop; Phase 9X optional extensions (the pasted text said "Dropped" again; the user had asked to restore them on 5 Dec); `audit.py`/`audit_data.py` in Section 5; `huggingface_hub` in Section 4.
- `docs/PREREGISTRATION.md` change log: 2026-12-08 row for the primary-endpoint change (no results seen).
- R0 documents are now out of date (they plan FineWeb-Edu and a 150M model; the new text says FineWeb and about 113M S-size) and must be revised before the user approves them.
- Current phase unchanged: 1 — Data, M1.1, waiting for the user's go-ahead. Phase 1.5 (new) follows Phase 1.

### 2026-12-06 — Phase 0 exit gate G3 PASSED
- Independent re-verification (phase-verifier instructions): PASS. RTX PRO 6000 shown by `outputs/phase0_molab/gpu.json` and `nvidia_smi.txt`; 109 passed there (`pytest.log`, commit `db7b758`) and on the laptop; code identical across `213ea0b`, `db7b758` and HEAD; confirm untouched; thresholds unchanged. The Hugging Face originals were then compared with the laptop copies after the user logged in to Hugging Face on the laptop: `gpu.json`, `nvidia_smi.txt` and `pytest.log` match exactly. Laptop smoke outputs (`outputs/phase0_smoke/`, `outputs/runs/smoke-umolt-s0/`) uploaded to `phase0/laptop_2026-12-06/` on Hugging Face.
- Environment deviation noted: molab runs torch 2.11.0 built for CUDA 13.0 (CLAUDE.md §4 says CUDA 12.8 or newer, so allowed) and its own numpy 2.4.6 (`requirements.txt` pins 2.5.3; molab pins numpy < 2.5). Tests pass with both; results from each machine record their versions.
- Still open before Phase 5: permutation count (code default 200, CLAUDE.md 1,000), PREREGISTRATION bootstrap count and G2 wording.

### 2026-12-06 — Phase 0, G3 evidence on the RTX PRO 6000
- New molab session, paired from the laptop. The previous session's `/marimo/repo` survived only as source files (no `.git`, no outputs), confirming molab's storage policy; it was moved to `/marimo/repo_partial_old`.
- GitHub push from the laptop failed (no credentials), so molab cloned GitHub (`f54dc89`) and fetched the four newer commits from a git bundle sent through the pairing connection; checked out `db7b758`; package installed with `--no-deps`.
- Evidence written by code in `outputs/phase0_molab/` (molab), uploaded to the Hugging Face repo at `phase0/molab_2026-12-06/` (HF commit `6126733`), copy on the laptop in `outputs/phase0_molab/`:
  - `nvidia_smi.txt`: NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, driver 595.71.05, CUDA 13.2.
  - `gpu.json`: commit `db7b758`; CUDA available; torch 2.11.0+cu130; bf16 4096² matmul relative error 1.66e-3, 350.0 TFLOP/s.
  - `pytest.log`: 109 passed in 57.8 s, return code 0, commit `db7b758`.
- A first attempt ran the tests inside a notebook cell and was interrupted when the pairing call timed out; the tests were rerun as a detached process (log above). Lesson for later phases: run long jobs detached, never inside a blocking cell call.

### 2026-12-06 — Phase 0 verification, clean rerun; Phase 9 R0
- Phase 0 verification (independent verifier, the phase-verifier instructions run by a general-purpose agent because the project subagents are not loaded in this session): **FAIL**. Everything passes on file evidence except "CUDA reports the RTX PRO 6000", which has no surviving file. Its other findings, and what was done:
  - Phase 0 changes were uncommitted when the smoke run happened → committed (`71ee428` Phase 0 code, `6d2b679` docs, `213ea0b` audit code) and everything rerun on `213ea0b`. Earlier outputs moved to `outputs/superseded/` with `NOTE.txt` (nothing deleted).
  - Lock refusal message clarified (it is never used to fit or calibrate; scored once in Phase 8).
  - Phase 1 audit code was written before the Phase 0 gate (the user asked for it); it is committed but has not been run on main data.
  - Pre-existing mismatches, not changed (need the user's decision): PREREGISTRATION §7 says 1,000 bootstrap resamples and 200 permutations, CLAUDE.md §7 and M5.2 say 2,000 and 1,000 (code default for permutations: 200); PREREGISTRATION measures G2 on `val`, CLAUDE.md says "≥ 200 positives on test-sized data".
- Clean rerun on the laptop GPU, commit `213ea0b` (`config.yaml` records it):
  - Tests: 109 passed in 46.1 s — `outputs/phase0_smoke/pytest_laptop.log`. GPU: `outputs/phase0_smoke/gpu_laptop.txt` (RTX 5060 Laptop GPU, torch 2.11.0+cu128, CUDA available).
  - Smoke pipeline — `outputs/phase0_smoke/timings.json` (baseline GPU memory 571 MiB): data 6.0 s / 571 MiB; train 34.5 s / 1314 MiB; gate 17.8 s / 811 MiB (exit 1: G1 FAIL as expected — at 2 loops neutral accuracy 0.637, exact costs 0.003, valid format 1.000; `outputs/runs/smoke-umolt-s0/gate_val.json`); evaluate probe_fit 10.2 s, calib 10.0 s, test 10.3 s; probe 376.0 s / 989 MiB; patch 15.4 s / 947 MiB. All outputs in `outputs/runs/smoke-umolt-s0/`.
- R0 (real data, documents only, user request): `docs/REALDATA_PLAN.md`, `docs/DATA_LICENSES.md` (licences read at source; commits read with `git ls-remote` and the Hugging Face API), `docs/PREREGISTRATION.md` §8 (R-G1 on `val`, R-G2). Verifier: arithmetic and coverage pass; gaps fixed (commits for every source, fine-tuning budget, FineWeb-Edu file sizes, R-G2 wording, ProsQA licence confirmed MIT). Exit gate = the user's approval in chat: not yet given. Nothing downloaded.
- Open questions for the user:
  1. Open the molab notebook and send the new pairing address (keep the token out of chat) so the RTX PRO 6000 check and tests are re-recorded to files and uploaded to Hugging Face; or accept laptop-only evidence for G3.
  2. Approve or correct `docs/REALDATA_PLAN.md` and `docs/DATA_LICENSES.md` (R0 exit gate).
  3. Settle the two PREREGISTRATION vs CLAUDE.md mismatches above.
  4. A Hugging Face token on the laptop (`hf auth login`) for uploads; Google Drive backup set-up in molab.
- Next: G3 on molab → commit `phase0: environment verified` → Phase 1 (main data, bias audit).

### 2026-12-05 — CLAUDE.md updated: real-data track added
- The user replaced CLAUDE.md: Phase 9 is now the real-data track (Route A, R0–R7); timeline and open decisions changed.
- At the user's request the optional extensions were restored as Phase 9X (layer-loop, gated memory, scale check, TinyStories warm-start, second task), lowest priority, drop rule end of month 4.
- Flaws found in review and fixed with the user's go-ahead ("make sure flaws are solved"):
  - Section 0 ordering now matches the timeline (R0 any time as documents; R1–R2 with Phases 4–5; R3–R6 with Phases 6–8).
  - R-G1 measured on `val`, not `test` (Guardrail 2); R-G2 counts positives separately in `test` and `probe_fit`.
  - GSM8K: accuracy only unless it reaches R-G2 counts. ProsQA has no released generator, so its released files are pooled and re-split.
  - Tokenizing on the laptop, token shards stored on Hugging Face.
  - New Section 4.1: laptop + molab + GitHub + Hugging Face + Google Drive workflow; `confirm` split stored once in `locked/` on Hugging Face with its SHA-256.
  - Phase 1 bias audit and Phase 2 train-vs-val gap added as extra checks (no threshold changed).
- All plan changes logged in the `docs/PREREGISTRATION.md` change log (2026-12-05 rows).

### 2026-12-05 — Phase 0, M0.1–M0.3
- Plan: 1. environment on the GPU machine → verify: CUDA sees the RTX PRO 6000, bf16 matmul runs; 2. compare repo with §5 → verify: missing items listed; 3. confirm lock + test → verify: `--split confirm` refused; 4. tests → verify: ≥ 87 pass; 5. GPU smoke pipeline → verify: every stage runs, outputs written.
- Done:
  - molab (RTX PRO 6000), paired from the laptop with `marimo pair`: cloned commit `f54dc89`, installed the package, `pytest -q` → 87 passed (15.9 s); bf16 4096² matmul relative error 1.7e-3, about 353 TFLOPS. After adding the confirm lock: 101 passed. GPU smoke pipeline ran to the end (data 5.8 s, train 24.9 s, gate 10.8 s with G1 FAIL as expected, evaluate about 7 s per split, probe 309.6 s, patch 9.5 s). **These files were lost**: the molab session ended (server answered 410) and molab deletes local files. The numbers above were read live from the files during the session; they are not backed by a surviving file. To be re-recorded at the start of the next molab session, with uploads to Hugging Face.
  - M0.2: repo matches §5 after adding `PROGRESS.md`, `notebooks/`, `neuroloop/viewer/`, `outputs/`. Present but not in §5: `neuroloop/monitor/deploy.py`, configs `model_carry`, `model_plain`, `model_plain8`, `model_reread`, `model_xkv`, `smoke_carry`, `smoke_xkv` (left untouched).
  - M0.3: confirm lock in `neuroloop/utils.py` (`check_confirm_lock`) used by `gate.py`, `evaluate.py`, `patch_memory.py`, `probe.py`, `fit_monitor.py`; fitting or calibrating on `confirm` is refused even with `--unlock-confirm`. Tests: `tests/test_confirm_lock.py` (14).
  - Notebooks: `notebooks/00_setup_check.py` (GPU, PyTorch/CUDA, test suite on a button, PROGRESS.md) and placeholders `01_data.py` … `05_viewer.py`; all six ran without errors and passed `marimo check` in molab.
  - `requirements.txt`: added `matplotlib==3.11.2`, `marimo==0.25.2`, `huggingface_hub==2.2.0`.
  - Hugging Face: private dataset repo `kabilash1/hint-reliance-looped-transformer-outputs` created (nothing uploaded yet).
- Verified (files on the laptop):
  - Tests on the laptop GPU machine: 101 passed in 44.7 s — then in `outputs/phase0_smoke/pytest_laptop.log`, now `outputs/superseded/phase0_smoke_uncommitted_tree/pytest_laptop.log`.
  - Smoke pipeline on the laptop GPU (NVIDIA GeForce RTX 5060 Laptop GPU), uncommitted tree, superseded 2026-12-06 — `outputs/superseded/phase0_smoke_uncommitted_tree/timings.json` and `*.log` there:

    | Stage | Seconds | Peak GPU memory (MiB, whole GPU) | Exit |
    |---|---|---|---|
    | data | 5.9 | 753 | 0 |
    | train | 73.8 | 1566 | 0 |
    | gate | 26.9 | 1064 | 1 (G1 FAIL, expected) |
    | evaluate probe_fit | 10.5 | 1044 | 0 |
    | evaluate calib | 10.3 | 1022 | 0 |
    | evaluate test | 10.7 | 988 | 0 |
    | probe | 384.6 | 1209 | 0 |
    | patch | 22.1 | 954 | 0 |

    Baseline GPU memory before the run: 753 MiB (desktop). Outputs written (now in `outputs/superseded/smoke-umolt-s0_uncommitted_tree/`): `config.yaml`, `metrics.jsonl`, `best.pt`, `last.pt`, `train_history.json`, `gate_val.json`, `eval_{probe_fit,calib,test}/`, `probes_probe_fit_calib_test_common/` (`results.csv`, `deltas.csv`, `h2.csv`, `null.json`, `cohort.json`), `patching_test_d2/`.
  - S1 training speed (laptop GPU, 2,000 steps of `configs/model_umolt.yaml` on smoke data) — `outputs/superseded/phase0_smoke_uncommitted_tree/s1_timing.log`, `outputs/superseded/phase0_smoke_uncommitted_tree/runs/s1-timing-s0/metrics.jsonl` (moved 2026-12-06): 5,207,296 parameters; about 9.8 steps/s; about 12.5 s per evaluation; 207 s wall time in total.
- Estimate (not a measurement): a full S1 run (20,000 steps, 20 evaluations) takes about 35–50 minutes on the laptop GPU (longer sequences in the main data add some time). The molab GPU ran the smoke training about 3× faster than the laptop (24.9 s vs 73.8 s), so about 15–20 minutes there. To be measured on the main data in Phase 2.
- Open questions for the user:
  - The RTX PRO 6000 check must be re-recorded to a file in the next molab session (Verify item "CUDA reports the RTX PRO 6000").
  - Hugging Face uploads from the laptop need a token on the laptop (`hf auth login`); none is set up.
  - Section 11a: internship start and end dates; guide's name.
  - `README.md` and `docs/PREREGISTRATION.md` use the name "NeuroLoop" in their titles (Guardrail 13 applies to user-facing material); left unchanged.
- Next: phase-verifier on Phase 0; commit `phase0: environment verified`; then Phase 1 when the user says so.
