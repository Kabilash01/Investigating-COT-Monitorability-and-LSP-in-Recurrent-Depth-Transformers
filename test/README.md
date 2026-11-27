# Recurrent-depth reasoning experiments

All implementation, tests, configurations, and generated results are inside `test/`.

## Environment

Requires Python 3.10+, PyTorch 2.15+ and Matplotlib. CUDA is optional. The unit tests use the standard library `unittest`.

```bash
python -m unittest discover -s test/tests -v
python test/experiment.py --help
```

## Data and leakage controls

`research/data.py` provides the original 16-note four-chain generator and a new atomic-token graph generator. Each new puzzle has one target path and independently generated distractors. A 24-node decoy path keeps graph maximum depth at 24 for all requested target lengths. An independent draw of three or four additional distractor roots keeps global root and leaf counts from tracking target length. Terminal values are shuffled and distinct across roots, removing a value-frequency shortcut found during the full pilot. The `fixed_context` regime keeps 64 assignments per puzzle. The `fixed_distractors` regime keeps 32 distractor assignments while target length changes. Both regimes shuffle variable identities, assignment order, terminal values, and distractor structure. The query appears after every assignment so causal attention can read the complete puzzle. Single-query puzzles are the primary benchmark; `--queries N` enables multi-query puzzles.

`prepare` writes immutable JSONL splits and a SHA256 manifest. It checks duplicate serialized puzzles across splits and verifies the manifest on rerun. Validation chooses checkpoints. ID, near, far, and extreme test splits are never used for checkpoint selection. The training generator uses a separate seed stream from evaluation and from recurrence-depth sampling. The train split on disk is a reproducibility sample; training draws fresh balanced puzzles from that generator and rejects an exact puzzle if its fingerprint appears in any available held-out split. This guarantees no exact serialized puzzle collision with those saved splits. It does not prove absence of semantically equivalent graph isomorphisms or structural shortcuts.

The verified full corpus is already saved under `test/results/full_data`, with 1,000 puzzles per hop in both regimes. `audit` checks every saved assignment graph, query path, split range, manifest hash, duplicate fingerprint, context length and maximum depth.

```bash
# Full protocol: at least 1,000 target queries per hop in every evaluation split.
python test/experiment.py prepare --per-hop 1000 --seed 42 --regime fixed_context
python test/experiment.py prepare --per-hop 1000 --seed 42 --regime fixed_distractors
python test/experiment.py audit --regime fixed_context
python test/experiment.py audit --regime fixed_distractors

# Separate data directory permits a multi-query configuration.
python test/experiment.py prepare --data-dir test/results/multi_data --per-hop 1000 --queries 4
```

Splits: training, validation and ID cover 1–8 hops; near OOD covers 9–12; far OOD covers 13–16; extreme OOD covers 17–24. The main training sampler balances the permitted hop lengths in each batch as closely as the batch size allows.

## Architecture

The shared transformer blocks preserve RMSNorm, RoPE, SwiGLU, causal scaled dot-product attention, Q/K normalization, causal depthwise K/V convolutions, and residual connections. The original recurrence is exact in `research/model.py`: `keep * start + let_in * msg_norm(previous_state)` after the first pass. `direct` reuses the state; `injected` adds normalized input at each later pass; `gated` blends input and state through a bounded, input-dependent sigmoid gate initialized to retain about 88% of the state. A configurable sinusoidal step embedding can be added before each recurrent pass. Parameter counts are recorded per variant.

The model can return pass-level hidden states, logits from a shared decoder, and gated recurrence values. Intermediate decoding only reads a state; it does not write to it. `detach_hidden_states=True` is intended for inference collection. Hidden states retain gradients by default for training.

## Training and evaluation

Defaults are 128 dimensions, 4 heads, 1 pre block, 2 recurrent blocks, 1 post block, effective batch 128 with microbatches of 32, 10,000 steps, AdamW at 0.0006, weight decay 0.01, 500-step warmup, cosine decay, gradient clipping at 1.0, and validation every 500 steps. Gradient accumulation allows eight-pass training at the same effective batch on an 8 GB GPU; a one-step 128-example, eight-pass smoke run peaked at about 2.03 GB with microbatches of 32. BF16 is enabled when supported by the CUDA GPU. `best.pt` is selected by validation loss. `last.pt` stores optimizer, torch, CUDA, data-generator, and depth-generator states for continuation with the same configuration. `events.jsonl` records losses, gradient norm, throughput inputs, estimated training FLOPs, and instability. `--max-seconds` and `--max-train-flops` stop at a checkpointed budget. Evaluation writes one state file per split and accepts `--resume` after interruption; it checks the model fingerprint, split paths and pass counts before reusing completed splits.

The dedicated corrected-data pilot runner follows the requested phase order, resumes completed runs, and writes a growing `pilot_report.md`. It trains 3,000-step baselines and recurrence variants, chooses two recurrent configurations by validation loss, runs those configurations for 10,000 steps with a fresh cosine schedule, evaluates paired pass counts, conditionally runs one-variable optimization ablations, and validates the selected configurations on seeds 0, 1 and 2. The 10,000-step runs start from the same seed-specific initialization so the learning-rate schedule has no discontinuity at step 3,000.

```bash
python test/full_pilot.py
```

```bash
# E0: legacy generator and original plain / looped / deep models.
python 'test/loop transformers.py' --steps 3000 --batch-size 128 --seed 0 --output test/results/legacy_seed0
python 'test/loop transformers.py' --steps 3000 --batch-size 128 --seed 1 --output test/results/legacy_flex_seed1 --variable-depth

# E1: corrected dataset, persistent evaluation, original architecture.
python test/experiment.py run --stage E1 --seeds 0 1 2 3 4

# E2: direct, input-injected and gated recurrence.
python test/experiment.py run --stage E2 --seeds 0 1 2 3 4

# E3: sinusoidal step embedding against E1 without it.
python test/experiment.py run --stage E3 --seeds 0 1 2 3 4

# E4: learning-rate, weight-decay and duration ablations.
python test/experiment.py run --stage E4 --seeds 0 1 2 3 4

# E5: intermediate supervision and curriculum, each against E1.
python test/experiment.py run --stage E5 --seeds 0 1 2 3 4

# E6: variable depth 1–4, 1–6 and 2–8, evaluated through 16 passes.
python test/experiment.py run --stage E6 --seeds 0 1 2 3 4

# E7: probe the recurrent checkpoint with the lowest validation loss.
python test/experiment.py run --stage E7

# Or run the predefined order including E0.
python test/experiment.py run --stage all --seeds 0 1 2 3 4
```

Repeat a stage with `--regime fixed_distractors` for the controlled distractor comparison. `--max-train-flops` applies a common approximate training-compute budget across architectures. Equal transformer layer executions are not equal FLOPs; the analytic estimate includes attention, feed-forward, convolution, and decoder terms and should be treated as an estimate. Training steps and batch size are matched by default. Evaluation loads each saved split once and applies every pass count to identical examples. GPU latency uses CUDA synchronization. Full evaluation reports query-level transitions, correction and regression rates, first/stable correct pass, entropy, logit margin, latent update magnitude and cosine similarity, per-hop curves, estimated FLOPs, latency, and gate means by hop and pass.

For individual runs and resumption:

```bash
python test/experiment.py train --model original_looped --model-config test/configs/baseline.json --train-config test/configs/training.json --output test/results/manual_seed0
python test/experiment.py train --model original_looped --model-config test/configs/baseline.json --train-config test/configs/training.json --output test/results/manual_seed0 --resume
python test/experiment.py evaluate --checkpoint test/results/manual_seed0/best.pt --output test/results/manual_seed0/evaluation --collect-states
python test/experiment.py evaluate --checkpoint test/results/manual_seed0/best.pt --output test/results/manual_seed0/evaluation --collect-states --resume
```

The generated `comparison.md`, `comparison_aggregate.json`, `accuracy_vs_training_compute.png`, per-run `training.png`, per-run `accuracy.png`, and split-level hop curves and correction/regression heatmaps are the report tables and plots. `run --stage E7` writes probe measurements, including AUROC, AUPRC, Brier score and 10-bin calibration error for binary targets when both classes exist. A probe result measures decodability or predictive usefulness, not causal reasoning.

## Current limitations

- The 24-node decoy and independent root/fork draws remove simple maximum-depth, root-count and leaf-count clues, but the decoy's fixed presence is itself a distributional feature. No synthetic generator can prove the absence of every shortcut. Audit performance by structure and regime.
- The `fixed_distractors` regime necessarily grows context with target length; use `fixed_context` to isolate target hops from total context length.
- A saved `train` split is generated, but online training draws a larger stream. Exact serialized collisions with saved held-out splits are excluded; graph-isomorphic examples are not exhaustively deduplicated.
- FLOPs are analytic approximations. Attention kernel choices, gates, normalization, and optimizer overhead change real compute.
- Intermediate supervision computes a shared decoder once per pass and therefore has higher training cost.
- Pass number is not assigned a ground-truth reasoning hop. Variable probes use path metadata only as a target, and accuracy alone does not establish a causal latent computation.
- No adaptive halting is implemented. It should be considered only after recurring-state improvements and probe generalization are demonstrated.
