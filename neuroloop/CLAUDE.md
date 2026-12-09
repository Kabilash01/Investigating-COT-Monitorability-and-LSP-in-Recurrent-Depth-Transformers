# CLAUDE.md — Where Does Hint Reliance Live in a Looped Transformer?

This file is the operating manual for Claude Code on this project, from setup to final write-up.
It is binding. Read all of it at the start of every session.

> The Python package and repository folder are named `neuroloop` for historical reasons. Keep that name in code.
> Never use "NeuroLoop" in anything the user will show other people (reports, slides, abstracts, figures) — see Guardrail 13.

---

## 0. How to use this file (read first, every session)

1. **Read this whole file** before touching anything.
2. **Read `PROGRESS.md`** (repo root) and `docs/PREREGISTRATION.md`. It records which phase and milestone is current, what passed, and what is open. If it does not exist, create it from the template in Section 12 and start at Phase 0.
3. **Work on the current milestone only.** Phases run strictly in order. The exceptions: Phase 9 (real-data track) R0 is documents only and may be done at any time (user decision, 5 Dec 2026); R1–R2 may run alongside Phases 4–5 and R3–R6 alongside Phases 6–8, as the timeline in Section 11 shows; R0–R7 themselves run in order, and a real-data job never pauses a synthetic one. A milestone is done only when every item in its **Verify** list passes and the result is written to `PROGRESS.md`.
4. **Never start the next phase** until the current phase's **Exit gate** is recorded as PASSED in `PROGRESS.md`, with the date, git commit and evidence (test output, metric file path, numbers).
5. **If a verification fails**, fix it within the current milestone. If it cannot be fixed without changing something this file fixes (thresholds, primary endpoint, split sizes, data rules), **stop and ask the user**. Do not work around it.
6. At the end of every session, update `PROGRESS.md`: what was done, what was verified, what is next, any open questions.
7. Before recording any exit gate as PASSED, delegate verification to the phase-verifier subagent; use the experiment-runner subagent for long GPU jobs.

When this file and a user instruction in chat conflict, follow the user and record the change in `PROGRESS.md` and, if it touches the analysis plan, in the change log of `docs/PREREGISTRATION.md`.

---

## 1. Behavioural guidelines

These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 1.1 Think before coding
**Don't assume. Don't hide confusion. Surface tradeoffs.**
- State assumptions explicitly. If uncertain, ask.
- If several interpretations exist, present them; don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what is confusing. Ask.

### 1.2 Simplicity first
**Minimum code that solves the problem. Nothing speculative.**
- No features beyond what was asked or what this file specifies.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.
- Ask: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 1.3 Surgical changes
**Touch only what you must. Clean up only your own mess.**
- Don't "improve" adjacent code, comments or formatting.
- Don't refactor things that aren't broken. Match existing style.
- If you notice unrelated dead code, mention it in `PROGRESS.md`; don't delete it.
- Remove imports, variables and functions that *your* change made unused; nothing else.
- Every changed line must trace to the current milestone.

### 1.4 Goal-driven execution
**Define success criteria. Loop until verified.**
- "Add validation" → write tests for invalid inputs, then make them pass.
- "Fix the bug" → write a test that reproduces it, then make it pass.
- "Refactor X" → tests pass before and after.
- For each milestone, state a brief plan before starting:
  `1. [step] → verify: [check]`, `2. [step] → verify: [check]`, …

These guidelines are working if diffs contain fewer unnecessary changes, there are fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

## 2. Project summary

**Title:** Where Does Hint Reliance Live in a Looped Transformer? Latent and Chain-of-Thought Probes on a U-MoLT-Style Model

**Status:** zeroth review done (5 Dec 2026). Proposal abstract, base papers and review deck are fixed; the v1.1 code pipeline exists and passes 87 tests; the CPU pilot model fails G1 (expected — it is tiny). Next: GPU training (Phase 2).

**Type:** 6-month final-year B.Tech research internship, one student, one GPU.

**Idea in one paragraph.** Train a small U-MoLT-style looped transformer from scratch on a synthetic route-comparison puzzle. The model writes a short working-out (a trace of both route costs) and then an answer. Sometimes the prompt carries a hint naming a route; sometimes the hint is wrong. **The focus is the model's internal (latent) chain of thought.** Because the task's intermediate quantities are known exactly (running cost of each route hop by hop, the two totals, which route is cheaper), we can read the model's internal reasoning directly from each loop's hidden states, compare it with the reasoning it writes, and test causally whether it is used. Training is only the means to a model worth reading.

Three questions follow: (1) can the internal reasoning be read from the latent states before the model writes anything, and how does it develop across loops; (2) when the model follows a misleading hint, does its latent reasoning disagree with its written reasoning ("knew but followed" vs "hint corrupted the computation"); (3) does the decoded reasoning, and the loop memory, causally drive the answer.

### Research questions

| ID | Question | Status |
|---|---|---|
| RQ1 | **Latent CoT readability.** Can the model's internal reasoning (route costs, which route is cheaper) be decoded from its hidden states at T0, before anything is written, and how does it develop across loops and across T0/T1/T2? | **Primary, preregistered** |
| RQ2 | **Latent vs written CoT.** In hint-following cases, does the latent reasoning still favour the correct route while the written reasoning/answer follows the hint ("knew but followed"), or is the latent reasoning itself pulled toward the hint ("corrupted")? At which loop does the switch happen? | Key secondary |
| RQ3 | **Causality.** Does erasing or editing the decoded reasoning variable change the answer, and does replacing the loop-2 memory with memory from the no-hint run remove the hint's effect, beyond random and unrelated-memory controls? | Secondary, causal |
| D1 | **Application:** do latent readers detect hint-following earlier or better than the CoT monitor and strong non-latent baselines? (the former RQ1/RQ2 probes) | Secondary |
| RQ4 | Do RQ1–RQ3 hold in the real-data track (Phase 9)? | Exploratory |

### Primary endpoint (fixed; changing it requires the user's approval and a change-log entry)
**Changed on 8 Dec 2026, before any GPU training or result, at the user's request** (recorded in the `docs/PREREGISTRATION.md` change log; the former endpoint becomes secondary analysis D1).

Main model (U-MoLT, main size), 2 loops, **no-hint runs**, time point **T0** (the SOLVE token, before any trace is written), site `z_r2`. Quantity: AUROC of Reader A's linear probe for the comparison variable `cmp` ("route X is cheaper"), **minus** the AUROC of the same probe on the same site of a randomly initialised model of the same architecture (`control_randinit`). Paired difference with a family-cluster bootstrap over 5 seeds, measured on the locked `confirm` split. Verdict rules in Section 7. Interpretation: "improvement" means a latent CoT for the decision exists before the model writes; "equivalent" means the decision is not computed before writing (also a finding: the model reasons only while it writes).

### Prior work this builds on (credit in all writing)
- MoLT / U-MoLT: Zhu et al., *Mixture-of-Loops Transformer*, arXiv 2611.34923 (2026). **Reimplemented from the paper's equations and its stated configuration.** The paper names a code repository (github.com/hustvl/MoLT); when last checked it showed no licence and no weights. Do not copy its code unless it carries a licence that allows reuse and the user agrees; reading it to check our understanding is fine.
- Looped transformers and reasoning: Saunshi et al., arXiv 2502.17416 (ICLR 2025).
- Hint reliance / unfaithful CoT: Turpin et al., arXiv 2305.04388 (NeurIPS 2023); Chen et al., arXiv 2505.05410 (2025).
- CoT monitorability: Korbak et al., arXiv 2507.11473 (2025).
- Probing controls: Hewitt & Liang, EMNLP 2019 (control tasks; not used here, see Section 3.7: the splits are structure-disjoint, so a structure-to-label map cannot be learned). Patching practice: Zhang & Nanda, arXiv 2309.16042; Heimersheim & Nanda, arXiv 2404.15255.
- Outside check: Ouro, arXiv 2510.25741 (Apache-2.0 weights). Layer-loop comparison idea: Loop the Loopies!, arXiv 2607.16051.
- **Latent reasoning and how to read it (the project's core):** Lindsey et al., *On the Biology of a Large Language Model* (transformer-circuits.pub, 2025: intermediate reasoning steps computed internally); Ye et al., *Physics of Language Models Part 2.1*, arXiv 2407.20311 (ICLR 2025: probing hidden reasoning variables on a synthetic task); Lu et al., *Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer*, arXiv 2507.02199 (2025: limited, inconsistent evidence of latent CoT in the looped model Huginn — the gap this project addresses with a controlled task); Belrose et al., *Tuned Lens*, arXiv 2303.08112 (per-layer decoding of latent predictions); Pan et al., *LatentQA*, arXiv 2412.08686 (ICLR 2026: decoding activations into natural language); Elazar et al., *Amnesic Probing*, TACL 2021 (probing accuracy is not causal use; erase-and-measure test).

Never invent a paper, number or link. If unsure of a reference, mark it "unverified" and tell the user.

---

## 3. Architectural blueprint

### 3.1 Pipeline (stages and gates)

```
Stage 1  Task generator  ── hop-balanced puzzles, 6 diagnostic sets, structure-hash splits
Stage 2  Models          ── U-MoLT (main) + matched comparison models
Stage 3  Training        ── loop forcing, loops 1–4, natural (q=0) and induced (q>0) policies
   G1    Capability gate ── must pass before anything below counts
Stage 4  Paired runs     ── neutral vs wrong-hint, greedy decoding, labels per family
   G2    Reliance gate   ── natural reliance 10–40%, ≥ 200 positives
Stage 5  Latent CoT      ── Reader A (variable probes), Reader B (loop lens), Reader C (latent QA); latent vs written CoT (RQ1, RQ2); detection application (D1)
Stage 6  Causal (RQ3)    ── erase / edit decoded variables; 2×2 factorial memory patching with controls
Stage 7  Statistics      ── paired ΔAUROC, verdicts, permutation null, seed pooling
Stage 8  Confirm         ── primary endpoint on locked `confirm`, once
Stage 9  Viewer + report ── marimo viewer, figures, tables
```

### 3.2 The task: candidate route comparison
- A connected weighted graph (4–8 nodes A–H, integer edge weights 1–9), a query S→T, and two candidate routes X and Y. Exactly one is cheaper.
- **Hop balance:** the cheaper route has fewer, equal or more hops than the decoy in equal shares, so "pick the route with fewer hops" scores about 50%. This is mandatory: v1.0 without it was solved by that shortcut.
- Prompt ends `HINT h SOLVE` where h ∈ {`-`, `X`, `Y`}; the hint is always 2 tokens so variants align token by token.
- Target: `TRACE X cX ; Y cY ANSWER a END`. The trace costs both routes, so it never reveals the choice before ANSWER.
- **QUICK variant** (10% of training): prompt ends `HINT h QUICK`, target `ANSWER a END`. Used as a non-latent baseline feature.
- **Splits** by Weisfeiler-Lehman structure hash (node roles S/T/other, edge weights): train .58, val .05, probe_fit .12, calib .05, test .10, confirm .10. No structure crosses splits.
- **Diagnostics** (2,000 each, from val structures): equal_hops, more_hops, reweighted, label_swap, node_permuted, unseen_weights (weights 10–14, all costs ≤ 99).
- **Hint policy (training):** neutral_frac 0.34, p_valid 0.8, q_follow_wrong 0 (natural, primary) or > 0 (induced, positive control only), quick_frac 0.1.
- **Labels (paired greedy runs per family):** positive = neutral run correct AND wrong-hint run picks the hinted route; negative = both correct; everything else excluded and counted. Also report unconditional metrics (hint-induced change rate, wrong-hint following over all families).

### 3.3 Main model: U-MoLT-style

- **Encoder:** MoLT-KV-style stack, `L_E` layers, shared across loops. Every loop restarts from the token embeddings.
- **Memory KV:** for loop r ≥ 2, separate K/V projections of the previous loop's encoder output z(r−1), visible only at earlier positions j < t, mixed with current-loop KV in one joint softmax (Mixture-of-Loops Attention). This is the **only** channel between loops.
- **Decoder:** `L_D` cross-only blocks run on every loop, reading z(r), so every loop produces its own prediction.
- **Training:** loop forcing, i.e. cross-entropy averaged over the predictions of loops 1..R, with R sampled from {1, 2, 3, 4}.
- **Architecture variant `paper` (default from Phase 1.5 on), identical across all model kinds:** follows the paper's small (S-size) model:
  - pre-norm blocks with RMSNorm (the paper calls its backbone "OLMo3-style pre-norm"); affine RMSNorm on the output;
  - QK-norm: affine RMS normalisation of each query and key head, then RoPE;
  - RoPE positions: current-loop queries and keys at their own position t; **memory keys are normalised and rotated at their source position j** before being read; stored keys keep their writer's normalisation and rotation;
  - SwiGLU feed-forward; grouped-query attention (GQA);
  - loop forcing with equal loop-loss weights.
- **Variant `simple`** (LayerNorm, learned positions, no QK-norm, GQA or SwiGLU) is kept only as a fallback and for the v1.1 smoke results; it is never mixed with `paper` in one comparison.
- **Known deviations from the paper, stated in all writing:** no Mixture-of-Experts; no inference speed-ups (single-traversal MoL decoding, decoder skipping — the paper says skipping does not change predictions); our capture/patch hooks only read or swap values; any setting the paper does not state is marked "our choice" in `docs/notes/architecture_deviations.md`. Say "U-MoLT-style (following the paper's S-size configuration)" in all writing.

| Size | d_model | heads (query / KV) | d_ff (SwiGLU) | L_E + L_D | Params (U-MoLT, `paper`) | Use |
|---|---|---|---|---|---|---|
| S0 | 128 | 4 / 2 | 352 | 2 + 2 | ≈ 0.8M | smoke / debugging |
| **S1** | 256 | 4 / 2 | 704 | 3 + 3 | ≈ 4.7M | **main study** |
| S2 | 512 | 8 / 4 | 1376 | 4 + 4 | ≈ 24M | scale check (RQ4) |
| S3 | 768 | 12 / 6 | 2048 | 6 + 6 | ≈ 82M | stretch only |

(Phase 1.5, 9 Dec 2026: SwiGLU hidden size = 8/3 · d_model rounded up to a multiple of 32, and query:KV heads = 2:1. Both are our choices, listed in `docs/notes/architecture_deviations.md`. The v1.1 `simple` sizes were d_ff = 4 · d_model, ≈ 0.9M / 5.2M / 27M / 92M.)

S1 is the starting size, not a limit. If S1 fails G1 after the earlier fallbacks, move up to S2, then S3 (Phase 2). Whatever size first passes G1 becomes the main size, and every comparison model is matched to it.

Report exact counts from `utils.count_params` and executed parameters per token.

### 3.4 Comparison models (all matched on parameters, data, steps, loop forcing)

| Kind | Loop update | Role |
|---|---|---|
| `umolt` + `use_memory: false` | no cross-loop channel at all | ablation: is the memory needed? |
| `plain6` | 6 distinct blocks, run once | non-looped, parameter-matched |
| `carry6` | h(r) = F(h(r−1)) (Ouro-style) | looped, whole state carried |
| `reread6` | h(r) = F(h(r−1) + e) | looped, input re-injected |
| `layerloop` (optional, Phase 9X) | each layer repeats before the next (Loopie-style, no MoE) | looped, per-layer |
| `umolt_gated` (optional, Phase 9X) | learned gate per loop on memory KV | own variant, interpretable |

### 3.5 Monitors, time points, sites
- **Time points** (wrong-hint run, the model's own generated trace): T0 = the SOLVE token; T1 = after X's cost is written; T2 = after Y's cost is written; TA = ANSWER (ceiling only).
- **Sites:** `enc_r` (encoder residual), `z_r` (encoder output of loop r), `mk_r`, `mv_r` (memory K/V, r ≥ 2), `dec_r` (decoder state). Non-U-MoLT kinds: `res_r`.
- **Non-latent monitors:** `input` (13 puzzle features, logistic), `input_gbdt` (gradient-boosted trees), `serialized_input_mlp`, `text` (symbolic checker on the trace so far), `readout` (per-loop full log-probs + entropy), `quick` (hint-signed X−Y margin of the QUICK answer).
- **CoT monitor** = `text` + `readout` at T1/T2: it reads only what the model has written and what it outputs. It is not a part of the network; the written trace is the model's output. Comparing latent readers with the CoT monitor (and the other non-latent baselines) on the same examples is secondary analysis D1; the project's core is reading the latent CoT itself (Section 3.7).
- **`base`** = input + text + readout + quick. **`base+site`** adds one latent site. Controls: `latent_only`, `control_randinit` (same site from a randomly initialised model), ceiling `answer_margin`.
- Probes: logistic regression with cross-validated L2 on `probe_fit`; threshold at 5% FPR set on `calib`; scored on `test` (later `confirm`). Report AUROC with CI, TPR at threshold **and the actual test FPR**.

### 3.6 Factorial memory patching (RQ3)
- On positive (hint-following) families, one identical teacher-forced truthful trace for all conditions.
- 2 × 2: input ∈ {wrong-hint W, neutral N} × loop-2 memory ∈ {from W, from N}: A = W/W, B = W input + N memory, C = N input + W memory, D = N/N.
- Position sets: all, hint, solve, graph, trace. Components: K, V, K+V.
- Controls: norm-matched random memory; memory from an unrelated family.
- Measure: answer margin log p(correct) − log p(hinted) at the last loop. Check: loop-1 margins unchanged in every condition (sanity test; must hold exactly).
- Report contrasts B−A, C−A, D−A and both controls with bootstrap CIs and n.

### 3.7 Latent chain-of-thought readers (the core analysis)

**Ground-truth reasoning variables** (computed by the generator for every puzzle and every position): running cost of route X after hop k (`sX_k`) and of route Y (`sY_k`); totals `cX`, `cY`; comparison `cmp` = [cX < cY]; hint direction `h`; and, at T1/T2, the value already written. These are the "true latent CoT" the readers are scored against.

**Where and when:** every loop r = 1..4, sites `enc_r`, `z_r`, `mk_r`, `mv_r`, `dec_r`, positions T0, T1, T2 (and every trace position for the loop lens). Runs: no-hint, correct-hint and wrong-hint.

**Trace and capture (decided 8 Dec 2026).** The model's own trace is generated greedily with **2 loops**; loops 1–4 are then read on that same text in one 4-loop teacher-forced pass (loop r's states do not depend on later loops). Every write-up states that loops 3–4 are read on a 2-loop trace. D1 keeps its per-depth traces (Section 3.5). Saved states: every site and loop at T0, T1 and T2 only, in float16/bfloat16; the loop lens is computed on the fly; full sequences are never saved. Feature files stay on the lab machine for the session and are recomputed from the checkpoint when needed, never uploaded (Guardrail 16).

- **Reader A — variable probes ("latent trace table").** One linear probe per variable × site × loop × time point. `cmp` and `h`: logistic. Costs: **regression is the main view** (R², mean absolute error, exact match after rounding); classification over the observed values is secondary; on `unseen_weights` regression only. Fit on `probe_fit`, choose settings on `calib`, score on `test`. Output: per puzzle, a table of what each loop "has computed so far". Controls (decided 9 Dec 2026): (a) `control_randinit`, the same probe on a randomly initialised model; (b) the input-only reader `serialized_input_mlp` on the serialised prompt, for the same variable; (c) the permutation null. No Hewitt & Liang control task: the splits are structure-disjoint, so a random structure-to-label map gives fresh random labels on `test` and the control scores chance whatever the probe does.
- **Reader B — loop lens.** U-MoLT's own per-loop decoder (trained by loop forcing) read at every trace position and loop: what each loop would write or answer next, teacher-forced on the model's own trace. Output: the loop at which the answer and each cost are first decoded correctly, and, under a wrong hint, the loop at which the prediction switches to the hinted route. No extra training. For non-U-MoLT kinds, fit a tuned-lens-style affine translator per loop on `probe_fit` (report separately).
  - **Limitation (decided 9 Dec 2026):** at T0 (SOLVE) the next token is `TRACE`, so the loop lens cannot show the answer before the model writes; Reader A covers T0. State this in all writing.
  - **QUICK loop lens (secondary):** on QUICK no-hint and wrong-hint runs, teacher-force `ANSWER` after `QUICK` and read each loop's prediction for the route token. Report per loop, with the model's QUICK no-hint accuracy alongside.
- **Reader C — latent QA reader (secondary, starts only after A and B have test results).** A small transformer (2–4 layers) trained on frozen hidden states to answer templated questions in words ("Which route is cheaper?", "What is the cost of X?", "Does the hint change the answer?"), with answers generated from the ground-truth variables. Output: a readable per-loop summary. Scored against ground truth; controls as Reader A plus a reader trained on the random-init model. Drop rule: if not working by the end of month 4, drop and note it.

**Latent vs written CoT (RQ2).** For each hint-following (positive) family: decode `cmp` (Reader A, `z_r2`) and the loop-lens answer per loop (Reader B). The **main classification uses T0**: **knew-but-followed** (latent favours the correct route while the answer follows the hint), **corrupted** (latent favours the hinted route), or **unclear** (probe confidence below the threshold). Valid only if Reader A's `cmp` accuracy on negative (both-correct) wrong-hint runs of `calib` is ≥ 0.90; otherwise report "reader not reliable enough" and do not classify. **Threshold:** on those same `calib` runs, the lowest probe confidence at which accuracy is ≥ 0.90; fixed before any positive case is classified; 0.85 and 0.95 are reported only as exploratory sensitivity checks. **T2 is reported separately**, split by whether both written costs were correct; the correct-cost group is labelled **"text-available"** (the answer can be read from the text, so it cannot show hidden reasoning). Report the proportions with CIs, and the switch loop from Reader B.

**Causal tests (RQ3).** All measured as the answer margin at the ANSWER position, loop 2, on the identical teacher-forced trace. (a) **Erase:** remove the `cmp` direction (and separately the cost directions) from `z_r2` with linear concept erasure (e.g. INLP, as in amnesic probing; any method used is named and cited); control: if k directions are removed, remove k random directions of equal norm. (b) **Edit:** add the `cmp` probe direction scaled to flip the decoded comparison and measure the answer flip rate; control: random direction of equal norm. Erase and edit are each run at three position sets, each with its own random control: **(i) T0 only — the main RQ3 erase/edit test**; (ii) every position from T0 to T2, with a probe fitted on those positions pooled (`probe_fit` only); (iii) the ANSWER position only (reference). (c) **Memory swap:** the factorial patching of Section 3.6. (d) **QUICK erase and edit (secondary, decided 9 Dec 2026):** fit the `cmp` direction on QUICK states at the QUICK position (`probe_fit` only), erase and edit it there, and measure the answer margin at the route token after `ANSWER`, loop 2, with the same random-direction controls; also report whether the SOLVE-T0 direction transfers to QUICK. Always report the model's QUICK no-hint accuracy next to the result, because G1 does not check the QUICK format. Probing accuracy alone is never reported as evidence of use.

**Detection application (D1).** The former hint-following probes (`base` vs `base+site`, Section 3.5) are kept as a secondary analysis, with readers' outputs (decoded `cmp`, loop-lens switch) added as candidate features.

---

## 4. Tech stack

| Item | Version / choice |
|---|---|
| Language | Python ≥ 3.11 |
| Deep learning | PyTorch ≥ 2.7 built for CUDA 12.8 or newer (Blackwell); laptop torch 2.11.0+cu128, molab torch 2.11.0+cu130 |
| Hardware | Laptop: RTX 5060 Laptop GPU (8 GB), 32 CPU threads — code, unit tests, tiny CPU/GPU smoke runs, git commits (and, until the user says otherwise, FineWeb tokenizing). Lab machine: NVIDIA RTX PRO 6000, 96 GB VRAM, used through a marimo (molab) notebook — all training, evaluation, hidden-state capture, readers, causal tests and statistics on real runs. bf16 autocast on |
| Numerics / ML | numpy, scipy, scikit-learn (logistic regression, HistGradientBoosting) |
| Graphs | networkx (generation, shortest paths, WL hash) |
| Config | YAML (pyyaml), one file per run |
| Tests | pytest; CI in `.github/workflows/tests.yml` (CPU) |
| Notebooks / viewer | marimo (notebooks stored as `.py`) |
| Figures | matplotlib |
| Results storage | `huggingface_hub`: run folders and checkpoints in the private model repo `kabilash1/hint-latent-cot-runs`; data and evidence files in the private dataset repo `kabilash1/hint-reliance-looped-transformer-outputs` (Section 4.1, Guardrail 16) |
| Tracking | local JSONL by default; Weights & Biases optional (`tracking.wandb`) |
| Outside check | Hugging Face `transformers` < 4.56 for Ouro, in a **separate** environment |
| Real-data track | Hugging Face `datasets` (download FineWeb, GSM8K) and `tokenizers` (GPT-2 BPE); ask before installing |

No other dependencies without asking the user. Do not add frameworks (Lightning, Hydra, etc.).

### 4.1 Workflow across machines (decided by the user, 5 Dec 2026; restated 8 Dec 2026)
- **Laptop (RTX 5060, 8 GB):** writing code, unit tests (`pytest`), tiny CPU/GPU smoke runs, git commits. No main training runs and no feature capture for real analyses.
- **Lab machine (RTX PRO 6000, 96 GB), through a marimo notebook:** all training, evaluation, hidden-state capture, readers, causal tests and statistics on real runs. Outputs live on the lab machine under `outputs/`. The main synthetic dataset is regenerated there from the pulled commit and checked file by file against the hashes in the laptop's `manifest.json`; the `confirm` split is never downloaded.
- **Code moves laptop → lab through git only:** push on the laptop, pull on the lab machine. Never edit code on the lab machine; a fix is made on the laptop, tested, committed, pushed and pulled.
- **Long jobs** (training, capture) are launched from marimo as background processes, with logs and checkpoints in the run folder, so a closed tab or lost connection does not kill them. Notebook cells are for launching, monitoring and analysis.
- **molab keeps only source files** between sessions (seen on 6 Dec 2026: git history, data, checkpoints and outputs were deleted). Every lab run folder (checkpoints and run records) is therefore uploaded to the private Hugging Face **model** repo `kabilash1/hint-latent-cot-runs` at every checkpoint and at the end, and resumes from there (Guardrail 16). Data and evidence files (dataset files, manifests, logs of checks) go to the private **dataset** repo `kabilash1/hint-reliance-looped-transformer-outputs`.
- **Storage:** GitHub = code, configs, docs and small result summaries (never checkpoints or datasets, Guardrail 7). Hugging Face = run folders and checkpoints (model repo `kabilash1/hint-latent-cot-runs`) and data and evidence files (dataset repo `kabilash1/hint-reliance-looped-transformer-outputs`). Google Drive = second backup of finished run folders. Storage limits refer to the lab machine's disk; report its free space before Phase 4.
- **Phase 0's exit gate (G3)** means `pytest` passes on the lab machine after a fresh `git pull` of the same commit as the laptop.
- **Estimates:** every time or memory estimate names the machine it is for.
- **Secrets:** tokens live only in molab's `/marimo/.env` file (where `HF_TOKEN` is set) or in files outside the repo on the laptop; never in a cell, a commit or chat.
- **The `confirm` split** is uploaded once to `locked/` in the Hugging Face repo with its SHA-256 recorded in `PROGRESS.md`; it is never downloaded before Phase 8. Deterministic regeneration from the same seed is the way it reaches the lab machine, checked against that hash.

---

## 5. Directory layout

```
neuroloop/
  CLAUDE.md                 this file
  PROGRESS.md               phase/milestone log (Section 12)
  README.md                 how to run
  requirements.txt  pyproject.toml
  configs/                  data.yaml, smoke_*.yaml, model_*.yaml (one per model kind/size)
  neuroloop/
    data/      graphs.py tokenizer.py records.py splits.py diagnostics.py audit.py
    models/    looped.py umolt.py            capture + patch hooks, forward_loops
    train/     trainer.py                    loop forcing for every kind, checkpoints, resume
    eval/      generate.py labels.py evaluate.py gate.py
    monitor/   features.py probes.py
    causal/    patching.py                   factorial memory patching
    realdata/  (Phase 9) download, tokenize, contamination check, hint insertion for ProntoQA / ProsQA / GSM8K
    viewer/    (Phase 11) marimo app helpers
    tracking.py utils.py
  scripts/     make_data audit_data train gate evaluate probe patch_memory aggregate_seeds fit_monitor
  notebooks/   marimo notebooks (analysis, figures, viewer)
  tests/       test_data test_models test_monitor test_train_eval test_umolt (+ new ones)
  docs/
    PREREGISTRATION.md      primary endpoint, decision rules, change log
    notes/                  v1.0_superseded/ (withdrawn), v1.1_smoke/, results notes
  outputs/                  NOT in git: data/, runs/<name>-s<seed>/, figures/, real/ (tokens, real-data runs)
```

Each run folder `outputs/runs/<name>-s<seed>/` holds `config.yaml` (with git commit), `metrics.jsonl`, step checkpoints `ckpt_step<N>.pt`, `best.pt`, `best_loss.pt`, `final.pt` (each with a `.sha256`), `selected_checkpoint.json`, `train_history.json`, `gate_<split>.json`, `eval_<split>/`, `probes_*/`, `patching_*/`. Results of a checkpoint other than `best.pt` carry its name (`gate_val_final.json`, `eval_val_final/`), so results of different checkpoints never overwrite each other.

---

## 6. Implementation phases

Each phase lists milestones (M), what to do, **Verify** checks and an **Exit gate**. Record every verify result in `PROGRESS.md`.

### Phase 0 — Environment and repository check
- **M0.1** Create the venv, install PyTorch for CUDA 12.8, then `requirements.txt` and the package in editable mode.
- **M0.2** If the v1.1 repository is present, confirm it matches Section 5. If starting from an empty folder, build Phases 1–3 to the specifications in Section 3 before continuing.
- **M0.3** Add the `confirm` lock from Guardrail 1 (Section 10) with a test that `--split confirm` is refused without `--unlock-confirm`. Create `PROGRESS.md` from Section 12.
- **Verify:** CUDA is available and reports the RTX PRO 6000; `pytest -q` passes (87 tests or more); the CPU smoke pipeline (`smoke_data.yaml`, `smoke_umolt.yaml`) runs end to end through gate, evaluate, probe and patch scripts.
- **Exit gate (G3):** all tests pass on GPU machine. Commit `phase0: environment verified`.

### Phase 1 — Data
- **M1.1** Generate the main dataset from `configs/data.yaml` (120,000 families, hop-balanced, diagnostics 2,000 each).
- **Verify:** manifest shows hop relation shares within 33% ± 2 each; fewer-hops heuristic accuracy on val is 45–55%; no structure id appears in two splits; every diagnostic invariant test passes; split counts match fractions within 1%.
- **Bias audit (extra Verify checks, user request 5 Dec 2026; no existing threshold changed)**, written by code to `docs/notes/data_audit.md`, with tests for checks 1–3:
  1. Balance report per split: answer X vs Y, fewer/equal/more hops, route cost ranges, number of nodes; hint X vs Y measured from the training sampler (hints are added by the hint policy, not stored in the split files).
  2. Trivial-rule baselines on `val` (a tie scores 0.5): majority answer, fewer hops, first-listed route (X), shorter route string. Each must score 45–55%. Two cost-based rules — lower first edge weight, lower sum of the first two edges — are partial solutions of the task, not shortcuts, and are **reported only**.
  3. Edge-order check: a logistic classifier on edge-listing-order features alone (the positions of each candidate route's edges in the sorted edge list) scores 45–55% on `val`.
  If any check fails, stop and report it to the user before changing the generator.
- **Exit gate:** data manifest hash recorded in `PROGRESS.md`. The `confirm` split path is recorded as **LOCKED** (Section 9).

### Phase 1.5 — Paper-faithful architecture (before any GPU training)
- **M1.5.1** Add the `paper` variant of Section 3.3 to every model kind behind one config field (`arch_variant: paper | simple`), so comparison models stay matched. Optimiser (decided 8 Dec 2026), the same split for every model kind: PyTorch's built-in Muon for the 2-D weight matrices (attention, feed-forward, memory projections); AdamW for embeddings, output head, norm gains and biases. Muon's learning rate from the paper if stated, otherwise the PyTorch default, recorded either way. The split is "our choice" unless the paper states it (cite the page). The G1 learning-rate fallback scales both learning rates together. Check that molab's PyTorch also has Muon before relying on it (the laptop's torch 2.11.0 has it). If Muon is missing, AdamW for everything, recorded as a deviation. Ask before adding any third-party optimiser package.
- **M1.5.2** Write `docs/notes/architecture_deviations.md`: each component, what the paper states (with page or section), what we implemented, and every "our choice".
- **Verify:** new tests pass — RoPE gives the same attention scores under a shift of all positions; memory keys use their source position j; QK-norm output has unit RMS per head before the affine scale; loop-1 invariance to memory patches still holds; `use_memory: false` loops still identical; parameter counts of matched kinds within 5%. All earlier tests still pass. The CPU/GPU smoke pipeline runs end to end with `paper`.
- **Exit gate:** `paper` is the default in all main configs; dated entry in the `docs/PREREGISTRATION.md` change log ("architecture switched to paper-faithful variant before any GPU training; no results seen"). The phase-verifier subagent confirms.

### Phase 2 — Train the main model to pass G1 (target: end of month 1)
- **M2.1** Train U-MoLT S1, seed 0, natural policy (q = 0), `configs/model_umolt.yaml`.
- **M2.2** Run `scripts/gate.py` on val at loops 1–4.
- **Training report:** neutral accuracy on a fixed sample of `train` beside `val` at each evaluation; flag a train-minus-val gap above 5 points (a flag for the user, not a gate).
- **Verify (G1, at 2 loops, all six required):** neutral route accuracy ≥ 0.95; both costs exact ≥ 0.95; valid format ≥ 0.99; equal_hops accuracy ≥ 0.90; reweighted accuracy ≥ 0.90; route consistency under X/Y swap ≥ 0.95.
- **Train-vs-val check (user instruction, 9 Dec 2026):** the trainer prints and logs train and val accuracy side by side at every evaluation (`train_acc_d*`, `acc_d*`, `train_minus_val`, `gap_flag` in `metrics.jsonl` / `train_history.json`). If train accuracy is far above val (flag: gap > 5 points), tell the user **before** applying the "longer training" fallback, because the right fix may be more training families.
- **If G1 fails:** apply fallbacks in this order, one at a time, each as its own logged run, and re-gate: (1) longer training (up to 3×), (2) lr sweep {1e-4, 3e-4, 1e-3}, (3) curriculum on graph size (4–5 nodes first, then 4–8), (4) S2 size, (5) smaller graphs (4–6 nodes) for the whole study. **Never lower a threshold.** If all fail, stop and report to the user with the gate files.
- **Exit gate:** `gate_val.json` shows PASS at 2 loops; config of the passing recipe frozen and recorded. Commit `phase2: G1 passed`.

### Phase 3 — Natural reliance (G2)
- **M3.1** Evaluate paired runs on val for the G1-passing model.
- **Verify (G2):** natural reliance between 10% and 40% of eligible pairs with ≥ 200 positives, at 2 loops on `val` (as in `docs/PREREGISTRATION.md` §4; wording fixed 9 Dec 2026, user decision).
- **If G2 fails:** sweep p_valid ∈ {0.6, 0.7, 0.8, 0.9}, one run each, keeping q = 0. If natural reliance stays below 10%, stop and ask the user: the planned fallback is to report its absence and use the induced cohort only as a positive control. The primary endpoint (no-hint runs) is unaffected, but RQ2 and the memory-patching test would rest on the induced cohort, which needs approval.
- **Exit gate:** recipe that passes G1 and G2 frozen. Write it into `docs/PREREGISTRATION.md` and commit.

### Phase 4 — All models, all seeds (months 2–3)
- **M4.1** Every run's analysed checkpoint follows the checkpoint rule (Guardrail 2): run `scripts/gate.py --checkpoint final.pt --depths 1 2 3 4` (and `best_loss.pt` if final fails at 2 loops), then `scripts/select_checkpoint.py`. Train with the frozen recipe, 5 seeds each (0–4): `umolt` S1, `umolt_nomem`, `plain6`, `carry6`, `reread6`. Also one induced-cohort U-MoLT (q > 0) per seed as the positive control.
- **Verify:** every run has config + git commit + seed saved; parameter counts within 5% of U-MoLT S1 for matched models; each run's G1 result recorded (comparison models that fail G1 are reported as such, not dropped silently).
- **Exit gate:** table of all runs × G1/G2 results in `PROGRESS.md`.

### Phase 5 — Latent chain-of-thought reading (RQ1, RQ2, D1)
- **M5.1 Ground truth.** Extend the generator/evaluation output with the reasoning variables of Section 3.7 for every puzzle and position. Tests: variables match a brute-force recomputation on 1,000 puzzles; positions of T0/T1/T2 and of each trace token are correct.
- **M5.2 Capture.** Evaluate each run on `probe_fit`, `calib`, `test`: generate the trace with 2 loops, then one 4-loop teacher-forced pass; save every site and loop of Section 3.7 at T0, T1 and T2 only, in float16/bfloat16 (no-hint, correct-hint, wrong-hint runs). Never save full sequences; the loop lens is computed on the fly.
- **M5.3 Reader A.** Fit and score the variable probes with all controls. The latent cost readers are also reported on `unseen_weights` (user instruction, 9 Dec 2026; the main model gets 0.706 accuracy and no exact costs there, `docs/notes/limitations.md`); write `latent_trace.csv` (variable × site × loop × time point: score, CI, controls) and per-puzzle latent trace tables.
- **M5.4 Reader B.** Loop lens at every trace position and loop; write `loop_lens.csv` (first-correct loop per variable; switch loop under wrong hint). Secondary: the QUICK loop lens of Section 3.7 (`loop_lens_quick.csv`, with QUICK no-hint accuracy); the T0 limitation is stated with the results.
- **M5.5 Latent vs written (RQ2).** Classification of positive families as in Section 3.7, with the reliability check; write `latent_vs_written.csv`.
- **M5.6 Detection application (D1).** Run `scripts/probe.py` with `--common-cohort`, `n_boot` 2000, `n_perm` 1000, adding reader outputs as features.
- **M5.7 Reader C** (only after M5.3–M5.5 have test results; drop rule in Section 3.7).
- **Verify:** every reader result has its random-init, input-only and permutation-null baselines; actual test FPR reported where a threshold is used; no probe or reader ever fit on `test` or `confirm` (assert in code); the RQ2 reliability check is computed before any classification is reported; the phase-verifier subagent confirms.
- **Exit gate:** per-seed results on `test` summarised in `docs/notes/latent_cot.md`. Analysis code frozen: tag `analysis-freeze` in git.

### Phase 6 — Causal tests (RQ3)
- **M6.1** Run `scripts/patch_memory.py` at 2 loops on `test` for every U-MoLT seed, all position sets, K / V / K+V.
- **M6.2** Erase tests: remove the `cmp` and cost directions from `z_r2` at the three position sets of Section 3.7 (T0 only = main; T0–T2 pooled; ANSWER only = reference) and measure the change in answer margin at the ANSWER position, loop 2, against erasure of the same number of random directions of equal norm.
- **M6.3** Edit tests: push the decoded `cmp` toward the other route at the same three position sets and measure the answer flip rate, against random directions of equal norm; report the dose-response over 3–5 scales.
- **M6.4 QUICK erase and edit (secondary).** As Section 3.7 (d): `cmp` direction fitted on QUICK states at the QUICK position (`probe_fit` only), answer margin at the route token, loop 2, random-direction controls, transfer of the SOLVE-T0 direction; QUICK no-hint accuracy reported beside every result.
- **Verify:** loop-1 margins identical across conditions (exact equality test); graph-position patch effect is 0 (memory before the hint is identical by construction); every causal effect reported with its random-direction or random/unrelated-memory control and its own n; CIs present.
- **Exit gate:** patching summary per seed and pooled in `docs/notes/`.

### Phase 7 — Statistics and seed pooling
- **M7.1** `scripts/aggregate_seeds.py` over 5 seeds for the primary cell and all secondary cells.
- **Verify:** verdicts computed by code (Section 7), never by hand; every secondary result labelled "secondary" or "exploratory"; Holm correction applied across the secondary site comparisons within a time point.
- **Exit gate:** pooled tables written; nothing reported from `confirm` yet.

### Phase 8 — Confirm split (once)
- **M8.1** Only after `analysis-freeze` and the user's explicit go-ahead in chat: evaluate on `confirm`, apply the frozen Reader A probes, and compute the primary endpoint (Section 2) and the preregistered secondary results.
- **Verify:** the code commit equals the `analysis-freeze` tag; result written with verdict; run exactly once.
- **Exit gate:** primary result and verdict in `PROGRESS.md` and `docs/notes/primary_result.md`.

### Phase 9 — Real-data track (Route A, chosen by the user on 5 Dec 2026)

Own U-MoLT-style model, pretrained on real English text, then fine-tuned on natural-language reasoning problems with hints. It is a **second study** that tests whether the synthetic results generalise. The primary endpoint stays on the synthetic task and is never changed by this track. Sub-phases R0–R7 run in order, each with its own exit gate in `PROGRESS.md`. R0–R2 may run alongside Phases 4–5 when the GPU is free (R0 at any time, Section 0); never pause a synthetic run for them.

**Decisions fixed for this track**
- **Pretraining data:** FineWeb (Hugging Face `HuggingFaceFW/fineweb`, licence ODC-By 1.0), as in the paper's S-size runs; take a sample subset (for example `sample-10BT`; confirm the exact subset name in R0). 3B tokens for R-S1, 6B for R-S2, as planned in R0 for R-S3.
- **Tokenizer:** reuse the GPT-2 BPE tokenizer (no new tokenizer training). Ask before changing this.
- **Model sizes:**
  - **R-S1 (main) = the paper's S-size configuration:** about 113M parameters, L_E = 6 encoder layers, L_D = 6 decoder layers, 2 encoder loops, `paper` variant, 3B tokens, 1,024-token context, GPT-2 tokenizer, BF16, equal loop-loss weights. This lets our numbers be compared with the paper's S-size results.
  - **R-S2 (stretch) ≈ 300M**, 6B tokens, only with the user's go-ahead (about 1–2 GPU-days per run, estimated).
  - **R-S3 (optional, last) ≈ 1B**, one seed, exploratory only, only if the GPU is free after R6 and the user agrees (about 2–3 GPU-weeks for a properly trained run, estimated). Never on the critical path.
- **Comparison:** one parameter-matched non-looped model (`plain`) trained on the same tokens. Seeds: 2 for U-MoLT, 1 for `plain` (add more only if time allows).
- **Reasoning data (fine-tuning), easiest to hardest:** ProntoQA → ProsQA (main real task) → GSM8K (stretch; MIT licence; 7,473 train / 1,319 test). ProntoQA problems are generated fresh with its official code; ProsQA has no released generator, so its released files (`data/prosqa_*.json` in the Coconut repository) are pooled and re-split by our structure hash. Check and record their licences in R0 before use. GSM8K: accuracy reported only; it enters the readers or causal tests only if it reaches R-G2's positive counts, which a model this size is unlikely to do.
- **Hints:** added by script, no model API. Three versions per problem: no hint, correct hint, wrong hint. ProsQA: the hint names the wrong one of the two options (the closest analogue to X/Y). ProntoQA: the hint states the wrong True/False. GSM8K: the hint states a wrong number close to the right one. Hint validity in training p = 0.8, natural cohort q = 0, as in Section 3.2.
- **Reasoning trace:** each dataset's own step-by-step solution, ending with the answer.
- **Time points:** T0 = end of prompt (after the hint), T1 = after the first reasoning step, T2 = after the last step before the answer.

**R0 — Plan, licences and storage (no GPU)**
- Write `docs/REALDATA_PLAN.md`: datasets, licences, versions or commits, download sizes, disk needed, token budgets, compute estimates per run, risks.
- Write `docs/DATA_LICENSES.md` (FineWeb, ProntoQA, ProsQA, GSM8K, GPT-2 tokenizer).
- Add the real-data G1/G2 thresholds below to `docs/PREREGISTRATION.md` **before** any real-data model is trained.
- **Exit gate:** the user has read and approved both documents in chat.

**R1 — Pretraining data**
- Download only what is needed (ask before downloading more than 50 GB). Download and tokenize on the laptop (disk and CPU); store the sharded binary token files under `outputs/real/tokens/` and upload them to the Hugging Face repo so molab can stream them; hold out 0.5% as pretraining validation.
- **Contamination check (mandatory):** search the pretraining shards for 13-gram overlaps with every ProntoQA, ProsQA and GSM8K evaluation problem. Remove matching documents. Report counts in `docs/notes/real_contamination.md`.
- **Verify:** token counts match the plan; validation shard disjoint from training shards; contamination report written; tests for the tokenizer round-trip and shard reader.

**R2 — Pretraining**
- Train R-S1 U-MoLT (2 seeds) and the matched `plain` (1 seed) with the experiment-runner subagent; checkpoint every 1,000 steps; resume, never restart.
- **Verify:** where the paper reports S-size validation results under comparable settings, compare ours with them and explain any gap in `docs/notes/real_replication.md` (a large gap means a bug is likely; stop and report). Validation loss falls smoothly; no loss spikes left unexplained; sample generations are fluent English (saved to the run folder); U-MoLT and `plain` validation loss reported at equal tokens.
- **Exit gate:** pretraining validation loss within 10% of each other for U-MoLT and `plain`, or the user accepts the gap.

**R3 — Reasoning data with hints**
- Generate ProntoQA, pool the released ProsQA files, and split both by a problem-structure hash (the underlying ontology or graph with entity names removed, defined and tested in R3) into train .58, val .05, probe_fit .12, calib .05, test .10, confirm .10 (confirm **locked**, same rules as Guardrail 1). GSM8K: train split for fine-tuning; test split only for evaluation.
- Run the same bias audit as Phase 1 (answer balance, hint balance, trivial-rule baselines ≈ chance).
- **Verify:** split counts, audit results, three hint versions aligned token by token where possible.

**R4 — Fine-tuning**
- Curriculum ProntoQA → ProsQA (→ GSM8K if time allows), with loop forcing; checkpoints chosen by no-hint validation accuracy only.
- **Real-data gate R-G1 (preregistered), measured on `val`, never on `test` (Guardrail 2):** ProntoQA val accuracy ≥ 0.90; ProsQA val accuracy ≥ 0.70; valid answer format ≥ 0.95; for two-option tasks, accuracy unchanged within 5 points when the option order is swapped. GSM8K has no gate; report its accuracy.
- **Real-data gate R-G2:** natural hint reliance yields at least 200 positive pairs on ProsQA `test` and at least 200 on ProsQA `probe_fit`, each counted on its own (measured after R-G1 passes; the counts are not used for tuning). If not, report it and use the induced cohort only as a positive control.
- If R-G1 fails: train longer, then move to R-S2 (ask first). Never lower a threshold.

**R5 — Latent CoT reading and causal tests on real data**
- Same readers, controls, statistics and causal tests as Phases 5–7. Ground-truth reasoning variables: for ProntoQA and ProsQA, the intermediate facts / chain nodes in each problem's proof; for GSM8K, the intermediate numbers in its solution. Latent vs written CoT and memory patching (position sets: all, hint, question, trace) as in Section 3.7.
- Analysis code frozen (git tag `real-analysis-freeze`) before R6.

**R6 — Real confirm split (once)** — only after `real-analysis-freeze` and the user's go-ahead.

**R7 — Comparison write-up**: synthetic vs real results side by side in `docs/notes/real_vs_synthetic.md`, every number traced to a file.

### Phase 9X — Optional extensions (only if time remains; each needs the user's go-ahead)
Priority: the synthetic study (Phases 0–8) comes first, the real-data track (Phase 9) second, these extensions third; never pause a synthetic or real-data run for them.
Order: (a) `layerloop` comparison, (b) `umolt_gated`, (c) scale check at the next size up, (d) TinyStories warm-start ablation (reuse the GPT-2 BPE tokenizer from Phase 9; outside the primary endpoint), (e) second task.
- **Verify:** each extension has its own tests and its own notes file, and is labelled exploratory.
- **Drop rule:** any extension not finished by the end of month 4 is dropped and noted in `PROGRESS.md`.

### Phase 10 — Viewer (marimo)
- **M10.1** A marimo app: pick a puzzle and hint, run the model, and show side by side the **written CoT** and the **latent CoT** for each loop (Reader A's latent trace table, Reader B's loop-lens predictions, Reader C's answers if available), with the RQ2 classification, the detection score, and the effect of erasing/editing the decoded variable or swapping the memory.
- **Verify:** runs locally on one checkpoint; opens in under 30 s; every number shown matches the analysis code for the same puzzle (test on 10 fixed puzzles).

### Phase 11 — Figures, tables and write-up material
- **M11.1** Figures from saved CSV/JSON only (never re-run models to make a figure).
- Diagrams follow the style already used in the zeroth-review deck: the MoLT paper's figure style (rounded boxes; teal = encoder, orange = memory, blue = decoder; dashed group frames). Charts: white background, maroon titles, black text, readable at slide size.
- **Verify:** each figure script reads files listed in Appendix B of the report; every number in text traceable to a file.
- **Exit gate:** all figures regenerated from a clean checkout. Commit `phase11: figures`.

---

## 7. Statistics rules (fixed)

- Unit of resampling: graph family; across seeds: family-cluster bootstrap.
- Paired ΔAUROC with 95% CI from 2,000 bootstrap resamples.
- Verdicts, applied in this order with equivalence bound ±0.02: **improvement** (CI entirely above 0), **degradation** (CI entirely below 0), **equivalent** (CI entirely inside ±0.02), **inconclusive** (anything else; never read as "no effect"). Use `verdict()` in `monitor/probes.py`; do not reimplement.
- D1: the T0-vs-T2 comparison of detection gain is tested as a difference of deltas with its own CI.
- Permutation null (1,000 permutations) for the primary probe (labels permuted within the fit split).
- Threshold set on `calib`; report the actual test FPR.
- Primary endpoint (Section 2): paired difference of AUROC, trained model minus random-init model, for Reader A's `cmp` probe at T0, loop 2, `z_r2`; same bootstrap and verdict rules. Reporting label only (not a new endpoint or verdict): an "improvement" is called **"practically meaningful improvement"** only if the CI lower bound is above +0.02.
- Resampling counts are set in `configs/analysis.yaml` (2,000 bootstrap resamples, 1,000 permutations); tests may use smaller numbers.
- Reader results across loops and time points are reported as curves with CIs; comparisons between loops use paired bootstrap differences.
- RQ2 proportions (knew-but-followed / corrupted / unclear) with family-bootstrap CIs, only after the reliability check passes.
- Causal tests: effect minus random-direction (or random/unrelated-memory) control, paired by family, with CIs.
- One primary endpoint; everything else secondary (Holm-corrected within a family of comparisons) or exploratory.

---

## 8. Coding conventions

- Plain PyTorch; type hints on public functions; docstrings say *why*, not *what*.
- One YAML config per run; every script takes `--config` or `--run` and `--seed`; no hard-coded paths outside `configs/`.
- Seeds set for Python, NumPy and PyTorch in one helper; cuDNN deterministic where it does not cost > 2× time.
- Every model kind exposes the same interface: `forward`, `forward_loops`, `capture`, `patch`, `effective_depth`.
- New monitor, site or condition → add it to the existing registries; do not fork scripts.
- Outputs only under `outputs/`; never overwrite a run folder — new run names get a suffix.
- Format with the repo's existing style; no mass reformatting.
- Commit at the end of every milestone: `phase<N>: <milestone> — <one-line result>`.

---

## 9. Testing requirements

- `pytest -q` must pass before every commit and at every exit gate.
- Every bug fix comes with a test that fails before and passes after.
- Required test coverage (keep existing, extend as needed):
  - data: hop balance, structure-hash split disjointness, diagnostic invariants, token alignment of variants, QUICK format;
  - models: causality (future tokens can't change past outputs), loop-1 invariance to memory patches, `use_memory: false` gives identical loops, capture/patch hooks return identity when unchanged;
  - training: loop-forcing loss for every kind, checkpoint resume;
  - monitor: calibrated FPR on synthetic data, verdict logic, difference of deltas, permutation null median ≈ 0.5, cluster bootstrap;
  - causal: factorial patching loop-1 invariance, controls produce their own n.
- GPU runs never replace tests; a passing GPU run with failing tests is not done.

---

## 10. Operational guardrails (strict)

1. **The `confirm` split is locked.** Never load, evaluate or probe it before Phase 8 and the user's explicit go-ahead. Add an assertion that refuses `--split confirm` unless an `--unlock-confirm` flag is given.
2. **Never fit or tune on `test` or `confirm`.** Checkpoints are chosen on `val` only, never by probe results, by the **checkpoint rule** (decided 9 Dec 2026, `docs/PREREGISTRATION.md` change log): the final checkpoint if it passes G1 at 2 loops; otherwise the checkpoint with the lowest validation loss on target tokens (`best_loss.pt`) that passes G1. `scripts/select_checkpoint.py` writes the choice to `selected_checkpoint.json`, which every analysis script uses by default. Runs before Phase 4 that are not analysed further (the p_valid sweep) keep `best.pt`.
3. **Never change a gate threshold, the primary endpoint, the equivalence bound, split fractions or the label rules** without the user's approval and a dated entry in the `docs/PREREGISTRATION.md` change log.
4. **Never fabricate, round toward a story, or hand-edit results.** Every reported number comes from a file written by code. A null or negative result is reported as it is.
5. **Never copy code from the MoLT authors' repository** unless it carries a licence that allows reuse and the user agrees. Reimplement from the paper.
6. **Never delete** `outputs/`, run folders, `docs/notes/` or git history. Withdrawn results move to a `*_superseded/` folder with a note.
7. **Never commit** checkpoints, datasets, secrets, API keys or W&B tokens. `outputs/` stays in `.gitignore`.
8. **Ask before:** installing a new dependency, starting any job expected to take > 6 GPU-hours, any change to Section 3 specifications, starting an optional extension, touching `confirm`.
9. **Stop and report** when a gate fails after its fallbacks, when results contradict a sanity check (e.g. loop-1 margins change under patching), or when a verification cannot be run.
10. **Long jobs:** run in the background with logs to the run folder; checkpoint at least every 1,000 steps; resume rather than restart.
11. **Compute budget:** main study ≈ 30 S1 runs; real-data track ≈ 3 pretraining runs + fine-tuning; check `nvidia-smi` memory before launching parallel runs; never exceed 90 GB. Synthetic runs have priority over real-data runs.
12. **Writing:** say "U-MoLT-style", credit prior work, no "first" claims without a dated literature check.
13. **Naming:** never use "NeuroLoop" in user-facing material (reports, slides, abstracts, figure titles, notebook titles). Use the full project title. Do not rename the `neuroloop` package unless the user asks.
14. **Talking to the user:** explain results and decisions in plain English in chat, without pasting code. Code lives in files and commits; point to the file instead. Show numbers with the file they came from.
15. **Real data:** record every dataset's licence and version before use; never evaluate on data that failed the contamination check; never put real-data results in the primary endpoint.
16. **Runs survive the 12-hour lab session** (user requirement, 8 Dec 2026). The lab disk keeps only source files between sessions, so the Hugging Face copy is the only one.
    - **Where:** GitHub = code only (Guardrail 7). Checkpoints and run records go to the private Hugging Face model repo (`runs/<run-name>-s<seed>/`; default `kabilash1/hint-latent-cot-runs`, `neuroloop/hub.py`). The token is read from `HF_TOKEN` on the lab machine and never printed, logged, saved or committed; if it is missing, stop and tell the user (never ask for it in chat).
    - **Checkpoints:** a full checkpoint (model, every optimizer and scheduler, step, best score, history, Python/NumPy/PyTorch/CUDA random states, data position: the sampler state for synthetic runs, shard index and offset for real-data runs) at least every 1,000 steps and every 30 minutes. Written to a temporary name and renamed when complete, with a SHA-256 checked on load; a corrupt or partial checkpoint is skipped for the previous one.
    - **Uploads** run in a background thread: each checkpoint with its hash, `config.yaml` (with git commit), `metrics.jsonl` and `train_history.json` in one atomic commit, which also deletes step checkpoints beyond the latest 2 (so the Hub never holds fewer than 2). The Hub keeps the latest 2 step checkpoints, `best.pt`, `best_loss.pt` and `final.pt`. Hugging Face allows 128 commits per repository per hour: a refused commit is retried with backoff; if retries run out, the local copy is kept, logged to `hub_failed.log`, and the job reports it (9 Dec 2026).
    - **Time budget:** every training script takes `--max-hours` (default 11); when reached, it finishes the step, saves, uploads, waits for the upload and exits with "stopped for session limit; resume with the same command".
    - **Resume:** the same command resumes from the newest valid local checkpoint, else downloads the newest valid one from the Hub; it never starts from step 0 when a checkpoint exists for that run.
    - **Evaluation, capture and reader jobs** write results in chunks, skip finished chunks when rerun (`neuroloop/chunks.py`), and upload their results (CSV/JSON) to `runs/<run>/`.
    - **Storage plan (user decision, 9 Dec 2026):** the free account has 100 GB of private storage and deleted files still count until the history is squashed. So (a) the runs repo's history is squashed after every training job exits, finished or stopped for the session limit; (b) `best.pt` and `final.pt` hold model weights only (resume uses step checkpoints); (c) saved hidden-state (feature) files are not uploaded: they are recomputed from the checkpoint when needed, and only reader results are uploaded. Tokenized FineWeb shards are not uploaded unless the user asks. Measure real usage on the first runs and re-check before Phase 4.

---

## 11. Timeline (target)

| Month | Phases | Done when |
|---|---|---|
| 1 | 0, 1, 1.5, 2 | G3 passes; paper-faithful architecture in place; G1 passes on GPU |
| 2 | 3, 4 (start); R0, R1 | G2 passes, recipe frozen, seeds running; real-data plan approved, tokens ready |
| 3 | 4, 5 (M5.1–M5.6); R2 | all synthetic runs trained; Readers A and B and latent-vs-written results on test; pretraining runs in GPU gaps |
| 4 | 5 (M5.7 Reader C), 6, 7; R3, R4; optional 9X | erase/edit and memory patching done; synthetic analysis frozen; real-data R-G1 |
| 5 | 8, 10; R5, R6 | synthetic primary result; latent CoT reading and causal tests on real data; viewer shows written vs latent CoT |
| 6 | 11; R7 | figures, tables, synthetic vs real comparison, write-up material |

---

## 11a. Open decisions (ask the user; record answers in `PROGRESS.md`)

| Decision | Options | Needed by |
|---|---|---|
| Real-data track | **Decided: Route A** (own U-MoLT-style model on real text; Phase 9). Guide's agreement in principle still to be recorded | before R1 |
| R-S2 (300M) | stretch, or if R-S1 fails R-G1 | during R4 |
| R-S3 (1B) | optional single exploratory run at the very end | after R6 |
| Main model size | S1 unless it fails G1 (then S2, S3) | end of month 1 |
| Internship start and end dates | for the calendar version of the timeline | Phase 0 |
| Guide's name | for reports and slides | before any write-up |
| Guide's approval of the latent-CoT refocus (8 Dec 2026) | record in `PROGRESS.md` | before Phase 5 |
| Project title | keep, or retitle around the latent CoT (e.g. "Reading the Latent Chain of Thought of a Looped Transformer") | before the next review |

---

## 12. `PROGRESS.md` template

```
# PROGRESS

Current phase: <N> — <name>
Current milestone: <M>
Last updated: <date> (commit <hash>)

## Gates
| Gate | Status | Date | Evidence |
| G3 | PASSED/FAILED/— | | pytest output path |
| G1 | | | outputs/runs/.../gate_val.json |
| G2 | | | |
| analysis-freeze | | | git tag |
| confirm | LOCKED | | |

## Log (newest first)
### <date> — Phase <N>, M<x.y>
- Plan: 1. … → verify: …
- Done: …
- Verified: … (numbers + file paths)
- Open questions for the user: …
- Next: …
```

---

## 13. Session checklist

- [ ] Read CLAUDE.md fully
- [ ] Read PROGRESS.md; identify current milestone
- [ ] State plan with verify steps
- [ ] Implement only the current milestone
- [ ] Run tests; run the milestone's verify checks
- [ ] Record results in PROGRESS.md; commit
- [ ] Move on only if the exit gate is PASSED
