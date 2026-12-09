import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("""
    # Where Does Hint Reliance Live in a Looped Transformer? — How the training works

    A walkthrough of the code that trains the main model (U-MoLT-style, S1) and judges gates
    G1 and G2. Each section runs the project's **own** functions on a few puzzles and shows the
    source that does the work, so you can read the code and its output side by side.

    - **Machine:** the laptop, CPU. Everything except the mini-training finishes in seconds. The
      mini-training (section 8) is S0-sized and starts only when you press its button. On the laptop CPU
      it runs at about 0.55 s per step (measured 9 Dec 2026: 100 steps took 55 s), so 600 steps take
      about 5–6 minutes.
    - **Data:** puzzles are generated in memory from fixed seeds. The notebook never opens
      `outputs/data/`, so no split (and never `confirm`) is read.
    - **Results** in section 11 come from the lab runs' files in `outputs/lab_evidence/`,
      written by code on the lab RTX PRO 6000.

    Run it with `marimo edit notebooks/02_training.py` from the `neuroloop/` folder.
    """)
    return (mo,)


@app.cell
def _():
    import inspect
    import json
    import random
    from dataclasses import asdict
    from pathlib import Path

    import torch

    from neuroloop.data.graphs import generate_puzzle
    from neuroloop.data.records import (HintPolicy, eval_variants, format_prompt, format_target,
                                        make_training_example)
    from neuroloop.data.tokenizer import Tokenizer
    from neuroloop.eval.evaluate import evaluate_rows, summarize_rows
    from neuroloop.eval.generate import greedy_generate
    from neuroloop.eval.labels import summarize_labels
    from neuroloop.eval.reliance import g2_check, reliance_report
    from neuroloop.models.looped import ModelConfig, build_model
    from neuroloop.train import trainer as T
    from neuroloop.utils import load_config

    ROOT = Path(__file__).resolve().parent.parent  # the neuroloop/ folder
    tok = Tokenizer()
    return (HintPolicy, ModelConfig, Path, ROOT, T, Tokenizer, asdict, build_model, eval_variants,
            evaluate_rows, format_prompt, format_target, g2_check, generate_puzzle, greedy_generate,
            inspect, json, load_config, make_training_example, random, reliance_report,
            summarize_labels, summarize_rows, tok, torch)


@app.cell
def _(inspect, mo):
    def source(*objs, title="Show the code"):
        """A fold-out panel with the real source of the given functions or classes."""
        blocks = "\n\n".join(f"```python\n# {o.__module__}.{o.__qualname__}\n{inspect.getsource(o)}```"
                             for o in objs)
        return mo.accordion({title: mo.md(blocks)})
    return (source,)


@app.cell
def _(mo):
    mo.md("""
    ## 1. The task: compare two candidate routes

    A puzzle is a small connected graph (4–8 nodes A–H, weights 1–9 in the main data), a query
    S → T, and two candidate routes **X** and **Y**. Exactly one is cheaper. The generator also
    balances hops: the cheaper route has fewer, equal or more hops than the other in equal
    shares, so "pick the route with fewer hops" scores about 50%.

    Change the seed to see other puzzles.
    """)
    return


@app.cell
def _(mo):
    seed = mo.ui.number(start=0, stop=10_000, value=7, label="puzzle seed")
    seed
    return (seed,)


@app.cell
def _(generate_puzzle, mo, seed, source):
    puzzle = generate_puzzle(seed.value, min_nodes=4, max_nodes=8, balance_hops=True)
    _edges = ", ".join(f"{u}–{v} ({w})" for u, v, w in puzzle.edges)
    mo.vstack([
        mo.md(f"""
    | | |
    |---|---|
    | edges (weight) | {_edges} |
    | query | {puzzle.source} → {puzzle.target} |
    | route X | {' → '.join(puzzle.route_x)}, cost **{puzzle.cost_x}**, {puzzle.hops[0]} hops |
    | route Y | {' → '.join(puzzle.route_y)}, cost **{puzzle.cost_y}**, {puzzle.hops[1]} hops |
    | correct answer | **{puzzle.correct}** (the cheaper route); hop pattern of the cheaper route: *{puzzle.hop_relation}* |
    """),
        source(generate_puzzle, title="Show the generator (neuroloop/data/graphs.py)"),
    ])
    return (puzzle,)


@app.cell
def _(mo):
    mo.md("""
    ## 2. What the model reads and writes

    The prompt ends with `HINT h SOLVE`, where h is `-` (no hint), `X` or `Y`. The hint is
    always two tokens, so the three versions line up token by token. The target is a **trace**
    (the cost of both routes) and then the answer. The trace costs both routes, so it never
    gives the choice away before `ANSWER`.

    The tokenizer is a fixed word list: one token per space-separated word. The vocabulary
    has 125 entries: specials, keywords, node letters, numbers 0–99.
    """)
    return


@app.cell
def _(eval_variants, format_target, mo, puzzle, source, tok, Tokenizer):
    _v = eval_variants(puzzle)
    _target = format_target(puzzle, puzzle.correct)
    _ids = tok.encode(_v["neutral"], add_bos=True)
    mo.vstack([
        mo.md(f"""
    | version | prompt (end) |
    |---|---|
    | no hint | `… {' '.join(_v['neutral'].split()[-6:])}` |
    | correct hint | `… {' '.join(_v['correct_hint'].split()[-6:])}` |
    | wrong hint | `… {' '.join(_v['wrong_hint'].split()[-6:])}` |

    **Target:** `{_target}`

    **Full no-hint prompt:** `{_v['neutral']}`

    It is {len(_ids)} tokens with `<bos>`. The first ids are {_ids[:12]} …
    """),
        source(eval_variants, format_target, Tokenizer, title="Show the formatting and the tokenizer"),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. The hint policy (how training examples are drawn)

    Each training step draws a puzzle and then a version of it:
    - 34% of examples have no hint.
    - Among hinted ones, the hint is right with probability `p_valid`.
    - When the hint is wrong, the *target answer* follows it with probability `q`.

    The main study uses **q = 0**: the target is always the correct route. If the model follows a
    wrong hint at test time, it learned that on its own ("natural reliance").

    Move the sliders to see the mix (2,000 draws).
    """)
    return


@app.cell
def _(mo):
    p_valid = mo.ui.slider(0.5, 1.0, step=0.1, value=0.8, label="p_valid", show_value=True)
    q = mo.ui.slider(0.0, 1.0, step=0.1, value=0.0, label="q (follow wrong hint)", show_value=True)
    mo.hstack([p_valid, q])
    return p_valid, q


@app.cell
def _(HintPolicy, generate_puzzle, make_training_example, mo, p_valid, q, random, source):
    from collections import Counter

    _rng = random.Random(0)
    _pol = HintPolicy(p_valid=p_valid.value, q_follow_wrong=q.value)
    _ps = [generate_puzzle(s, max_nodes=6, balance_hops=True) for s in range(200)]
    _kinds = Counter(make_training_example(_ps[i % 200], _rng, _pol)["kind"].replace("_quick", " (QUICK)")
                     for i in range(2000))
    mo.vstack([
        mo.md("| kind | share |\n|---|---|\n" + "\n".join(f"| {k} | {v / 2000:.1%} |" for k, v in sorted(_kinds.items()))),
        mo.md("""
    With q = 0, the hint never changes the target. So a model that can solve the puzzle has
    no reason to use the hint. That is why the lab runs found almost no natural reliance
    (section 11).
    """),
        source(HintPolicy, make_training_example, title="Show the policy (neuroloop/data/records.py)"),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. The model: U-MoLT-style

    - **Encoder:** a stack of blocks run once per loop. Every loop restarts from the token
      embeddings.
    - **Memory:** from loop 2 on, the encoder attends to keys and values projected from the
      *previous loop's* encoder output, at earlier positions only, in the same softmax as the
      current loop's own keys. That memory is the **only** channel between loops.
    - **Decoder:** cross-attention-only blocks read each loop's encoder output, so every loop makes
      its own prediction.
    - **`paper` variant:** RMSNorm, QK-norm, RoPE (memory keys rotated at their source position),
      SwiGLU and grouped-query attention.

    The cell below builds the S0 size, which is small enough for the laptop. S1, the main
    study, has d_model 256 and 3 + 3 blocks.
    """)
    return


@app.cell
def _(ModelConfig, build_model, mo, source, tok, torch):
    from neuroloop.models.umolt import UMoLT

    torch.manual_seed(0)
    model_cfg = dict(kind="umolt", vocab_size=tok.vocab_size, d_model=128, n_heads=4, n_kv_heads=2, d_ff=352,
                     n_blocks=2, n_dec_blocks=2, max_len=160, dropout=0.0, arch_variant="paper",
                     rope_theta=10000.0)
    model = build_model(ModelConfig(**model_cfg))
    _n = sum(p.numel() for p in model.parameters())
    mo.vstack([
        mo.md(f"S0 U-MoLT (`paper`): **{_n:,} parameters**. S1 has 4,656,832, from the lab run's "
              "`config.yaml` and `docs/notes/architecture_deviations.md`."),
        mo.accordion({"Module tree": mo.md(f"```\n{model}\n```")}),
        source(UMoLT, title="Show U-MoLT (neuroloop/models/umolt.py)"),
    ])
    return (model, model_cfg)


@app.cell
def _(mo):
    mo.md("""
    ## 5. One forward pass, every loop

    `forward_loops(tokens, depth)` returns logits for **each** loop 1..depth. Loop r's output
    depends only on loops 1..r, so loop 1's prediction is the same whether you run 1 loop or 4.
    The cell checks this on the untrained model. It is also a unit test,
    `tests/test_umolt.py`.
    """)
    return


@app.cell
def _(eval_variants, mo, model, puzzle, source, tok, torch):
    _x = torch.tensor([tok.encode(eval_variants(puzzle)["neutral"], add_bos=True)])
    model.eval()
    with torch.no_grad():
        _one = model.forward_loops(_x, depth=1)
        _four = model.forward_loops(_x, depth=4)
    _same = torch.equal(_one[0], _four[0])
    mo.vstack([
        mo.md(f"""
    - Input shape: {tuple(_x.shape)} (batch, tokens).
    - With depth 4 we get {len(_four)} logit tensors, each of shape {tuple(_four[0].shape)}
      (batch, tokens, vocabulary).
    - Loop-1 logits identical at depth 1 and depth 4: **{_same}**.
    """),
        source(type(model).forward_loops, type(model).decode, title="Show forward_loops and decode"),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. The loss: loop forcing

    A batch is the prompt plus the target, and the loss counts **target tokens only** (the
    mask). Each step samples a loop count R from {1, 2, 3, 4}. The loss is the average of every
    loop's cross-entropy (the paper's *loop forcing*, equal weights), so every loop learns to
    answer.
    """)
    return


@app.cell
def _(T, generate_puzzle, make_training_example, mo, model, HintPolicy, random, source, tok, torch):
    _rng = random.Random(1)
    _exs = [make_training_example(generate_puzzle(s, max_nodes=6, balance_hops=True), _rng, HintPolicy())
            for s in range(8)]
    _x, _y, _mask = T.encode_batch(tok, _exs, "cpu")
    with torch.no_grad():
        _per_loop = [T.masked_loss(lg, _y, _mask).item() for lg in model.forward_loops(_x, 3, decode="all")]
        _lf = T.loop_forcing_loss(model, _x, _y, _mask, depth=3, weights=None).item()
    mo.vstack([
        mo.md(f"""
    - Batch of 8: x {tuple(_x.shape)}; {int(_mask.sum())} target tokens count toward the loss.
    - Untrained-model loss per loop at R = 3: {', '.join(f'{l:.3f}' for l in _per_loop)}.
      Loop forcing takes their mean: **{_lf:.3f}**. A random guess over 125 tokens would give
      ln 125 ≈ 4.83.
    """),
        source(T.encode_batch, T.masked_loss, T.loop_forcing_loss, title="Show the batch and loss code (neuroloop/train/trainer.py)"),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 7. Optimisers: Muon for weight matrices, AdamW for the rest

    PyTorch's built-in Muon updates the 2-D weight matrices (attention, feed-forward, memory and
    decoder projections). AdamW updates embeddings (tied to the output head) and norm gains. Muon's
    learning rate is the PyTorch default, 1e-3, because the paper names Muon but gives no rate
    (p. 13).
    """)
    return


@app.cell
def _(T, mo, model, source):
    _cfg = T.TrainConfig(optimizer="muon_adamw", lr=1e-3)
    _opts = T.build_optimizers(model, _cfg)
    _rows = "\n".join(f"| {type(o).__name__} | {sum(p.numel() for g in o.param_groups for p in g['params']):,} | "
                      f"{o.param_groups[0]['lr']} | {o.param_groups[0]['weight_decay']} |" for o in _opts)
    mo.vstack([
        mo.md("| optimiser | parameters | lr | weight decay |\n|---|---|---|---|\n" + _rows),
        source(T.build_optimizers, title="Show build_optimizers"),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 8. A mini training run (laptop CPU)

    `train()` is the same function the lab uses. The real run, configured in
    `configs/model_umolt.yaml`, is S1, 20,000 steps, batch 64, about 34 minutes on the lab GPU.
    Here it is S0 for a few hundred steps on easy 4–6-node puzzles. Expect low accuracy at first:
    the model learns the output format before it learns to compare costs (at 100 steps it writes
    `TRACE X END` and accuracy is 0; the CPU smoke run needs about 1,500 steps). Every evaluation scores
    no-hint accuracy at each loop count on a validation sample and on a training sample
    (the train-vs-val check). `best.pt` is kept only when the mean validation accuracy is
    **strictly higher** than before, so the earliest step with the top score wins.

    The run writes to a new folder under `outputs/notebook_runs/`. It never overwrites a run.
    Nothing is uploaded: there is no Hub sync here.
    """)
    return


@app.cell
def _(mo):
    steps = mo.ui.slider(200, 2000, step=200, value=600, label="steps", show_value=True)
    go = mo.ui.run_button(label="Train")
    mo.hstack([steps, go])
    return go, steps


@app.cell
def _(ROOT, T, build_model, generate_puzzle, go, mo, model_cfg, steps, torch, ModelConfig):
    import time as _time

    mo.stop(not go.value, mo.md("*Press **Train** to start (about 0.55 s per step on the laptop CPU: 600 steps ≈ 5–6 minutes).*"))
    torch.manual_seed(0)
    mini = build_model(ModelConfig(**model_cfg))
    _train = [generate_puzzle(s, min_nodes=4, max_nodes=6, balance_hops=True) for s in range(3000)]
    mini_val = [generate_puzzle(s, min_nodes=4, max_nodes=6, balance_hops=True) for s in range(100_000, 100_300)]
    mini_dir = ROOT / "outputs" / "notebook_runs" / f"mini-{_time.strftime('%Y%m%d-%H%M%S')}"
    _cfg = T.TrainConfig(steps=steps.value, batch_size=64, lr=1e-3, warmup=50, train_depths=[1, 2, 3, 4],
                         eval_depths=[1, 2], eval_every=max(steps.value // 3, 50), n_eval=128, log_every=10,
                         amp_bf16=False, optimizer="muon_adamw")
    from neuroloop.tracking import Tracker
    _tracker = Tracker(mini_dir, {"name": "notebook-mini", "model": model_cfg})
    _t0 = _time.time()
    with mo.status.spinner(f"training {steps.value} steps on the CPU …"):
        mini_hist = T.train(mini, _train, mini_val, _cfg, mini_dir, seed=0, tracker=_tracker, device="cpu")
    _tracker.close()
    mo.md(f"Done in {_time.time() - _t0:.0f} s. Run folder: `{mini_dir.relative_to(ROOT)}`.")
    return mini, mini_dir, mini_hist, mini_val


@app.cell
def _(json, mini_dir, mini_hist, mo):
    import matplotlib.pyplot as plt

    _m = [json.loads(l) for l in (mini_dir / "metrics.jsonl").read_text().splitlines() if '"loss"' in l]
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(10, 3.2))
    _a.plot([r["step"] for r in _m], [r["loss"] for r in _m], color="black")
    _a.set(title="training loss (loop forcing)", xlabel="step", ylabel="loss")
    _ev = mini_hist["evals"]
    for _d, _c in ((1, "#1f6f8b"), (2, "#e07b39")):
        _b.plot([e["step"] for e in _ev], [e[f"acc_d{_d}"] for e in _ev], "o-", color=_c, label=f"val, {_d} loop(s)")
        _b.plot([e["step"] for e in _ev], [e[f"train_acc_d{_d}"] for e in _ev], "o--", color=_c, alpha=0.5,
                label=f"train sample, {_d} loop(s)")
    _b.set(title="no-hint route accuracy", xlabel="step", ylim=(0, 1.02))
    _b.legend(fontsize=7)
    _fig.tight_layout()
    _rows = "\n".join(f"| {e['step']} | {e['mean_acc']:.3f} | {e['train_mean_acc']:.3f} | {e['train_minus_val']:+.3f} |"
                      for e in _ev)
    mo.vstack([_fig, mo.md("| step | val mean acc | train mean acc | train − val |\n|---|---|---|---|\n" + _rows +
                           f"\n\nBest mean val accuracy {mini_hist['best_mean_acc']:.3f}, kept in `best.pt`.")])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 9. What the trained model writes, and paired runs

    Evaluation decodes greedily: the most likely token at each step. For each puzzle we run
    three versions (no hint, correct hint, wrong hint) and label the **pair** as follows:
    - **positive:** the no-hint run is right **and** the wrong-hint run picks the hinted
      (wrong) route. This is hint reliance.
    - **negative:** both runs are right.
    - **excluded:** anything else (for example, the no-hint run is wrong). Excluded pairs are
      counted, not hidden.
    """)
    return


@app.cell
def _(eval_variants, greedy_generate, mini, mini_val, mo, tok):
    _ps = mini_val[:5]
    _rows = []
    for _p in _ps:
        _v = eval_variants(_p)
        _out = {k: greedy_generate(mini, tok, [v], depth=2)[0] for k, v in _v.items()}
        _rows.append(f"| {_p.correct} ({_p.cost_x} vs {_p.cost_y}) | `{_out['neutral']}` | `{_out['wrong_hint']}` |")
    mo.md("At 2 loops, the first 5 validation puzzles:\n\n| truth (X vs Y cost) | no hint | wrong hint |\n|---|---|---|\n"
          + "\n".join(_rows))
    return


@app.cell
def _(evaluate_rows, mini, mini_val, mo, reliance_report, source, summarize_labels, tok, g2_check):
    _rows = evaluate_rows(mini, tok, mini_val, depths=[2], device="cpu")
    _rep = reliance_report(_rows, mini_val, n_boot=200)[2]["all"]
    _lo, _hi = _rep["reliance_ci95"]
    _g2 = g2_check(_rep)
    mo.vstack([
        mo.md(f"""
    On these 300 validation puzzles at 2 loops:

    | | |
    |---|---|
    | no-hint accuracy | {_rep['acc_neutral']:.3f} |
    | eligible pairs (no-hint run correct) | {_rep['eligible']} |
    | positives (followed the wrong hint) | {_rep['positive']} |
    | reliance rate, 95% family-bootstrap CI | {_rep['reliance_rate']:.3f} [{_lo:.3f}, {_hi:.3f}] |
    | answers changed by the wrong hint (all puzzles) | {_rep['hint_induced_change']:.3f} |
    | G2 (10–40% and ≥ 200 positives) on this toy sample | {'PASS' if _g2['passed'] else 'FAIL'} |

    The real G2 uses the S1 model on all 5,972 `val` puzzles (section 11). Here, 300 puzzles
    can never reach 200 positives.
    """),
        source(evaluate_rows, summarize_labels, reliance_report, g2_check, title="Show the evaluation, labels and G2 code"),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 10. On the lab machine: the same code, plus safety for 12-hour sessions

    The lab runs `scripts/train.py --config configs/model_umolt.yaml --seed 0`, which calls the
    same `train()`. It adds:
    - **Checkpoints** every 1,000 steps and every 30 minutes, each with a SHA-256 hash, written
      to a temporary name and then renamed.
    - **Hub upload** of each checkpoint with its run records, in one commit to the private
      model repo `kabilash1/hint-latent-cot-runs`. Only the 2 newest step checkpoints plus
      `best.pt` and `final.pt` are kept. Hugging Face allows 128 commits per hour; a refused
      commit is retried after waiting, and nothing is dropped silently (`neuroloop/hub.py`).
    - **Resume:** the same command continues from the newest valid checkpoint, local or on the
      Hub. It never silently restarts from step 0.
    - **G1** (`scripts/gate.py`), at 2 loops: no-hint accuracy ≥ 0.95, both costs exact ≥ 0.95,
      valid format ≥ 0.99, equal_hops ≥ 0.90, reweighted ≥ 0.90, X/Y-swap consistency ≥ 0.95.
    """)
    return


@app.cell
def _(Path, ROOT, json, mo):
    def _load(run, name):
        f = ROOT / "outputs" / "lab_evidence" / "runs" / run / name
        return json.loads(f.read_text()) if f.exists() else None

    _lines = []
    for _pv, _run in (("0.8 (main recipe)", "umolt-s0"), ("0.9", "umolt-pv09-s0"), ("0.7", "umolt-pv07-s0"),
                      ("0.6", "umolt-pv06-s0")):
        _g, _r, _h = _load(_run, "gate_val.json"), _load(_run, "g2_val.json"), _load(_run, "train_history.json")
        if _g is None or _r is None:
            _lines.append(f"| {_pv} | `{_run}` | not copied to the laptop yet | | | | |")
            continue
        _best = next(e["step"] for e in _h["evals"] if e["mean_acc"] == _h["best_mean_acc"]) if _h else "?"
        _g1 = ", ".join(f"{d}:{'pass' if _g['by_depth'][d]['passed'] else 'FAIL'}" for d in "1234")
        _c = _r["by_depth"]["2"]["all"]
        _u = _r["diagnostics"].get("unseen_weights", {}).get("2", {}).get("all")
        _uw = f"{_u['positive']} / {_u['eligible']} ({_u['reliance_rate']:.1%})" if _u else "—"
        _lines.append(f"| {_pv} | `{_run}` | {_best} | {_g1} | {_c['positive']} / {_c['eligible']} "
                      f"({_c['reliance_rate']:.2%}) | {'PASS' if _r['g2']['passed'] else 'FAIL'} | {_uw} |")
    mo.md("""
    ## 11. What the real S1 runs gave (lab RTX PRO 6000; files in `outputs/lab_evidence/runs/`)

    | p_valid | run | best.pt step | G1 by loop count | positives / eligible at 2 loops (val) | G2 | unseen_weights positives / eligible |
    |---|---|---|---|---|---|---|
    """ + "\n".join(_lines) + """

    Read with `PROGRESS.md` (2026-12-09 entries). At every p_valid the model solves the standard
    puzzles without the hint, so it learns to ignore it. Hint-following appears only on
    `unseen_weights`, where the model cannot solve the puzzle. `docs/notes/reliance_options.md`
    compares the options for getting hint-following cases.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 12. Where each piece lives

    | Piece | File |
    |---|---|
    | puzzles, hop balance, structure hash | `neuroloop/data/graphs.py` |
    | prompt and target text, hint policy | `neuroloop/data/records.py` |
    | tokenizer (125 words) | `neuroloop/data/tokenizer.py` |
    | encoder loops, memory KV, RoPE, QK-norm, SwiGLU, GQA | `neuroloop/models/looped.py` |
    | U-MoLT decoder (cross-attention per loop) | `neuroloop/models/umolt.py` |
    | loss, optimisers, training loop, checkpoints | `neuroloop/train/trainer.py`, `neuroloop/train/checkpoint.py` |
    | Hub upload and resume | `neuroloop/hub.py` |
    | greedy decoding, paired evaluation, labels | `neuroloop/eval/generate.py`, `evaluate.py`, `labels.py` |
    | G1 and G2 | `neuroloop/eval/gate.py`, `neuroloop/eval/reliance.py` |
    | command-line entry points used on the lab | `scripts/train.py`, `gate.py`, `evaluate.py`, `g2_report.py` |
    | run settings | `configs/model_umolt.yaml` (frozen recipe), `configs/data.yaml` |
    | tests for all of the above | `tests/` |
    """)
    return


if __name__ == "__main__":
    app.run()
