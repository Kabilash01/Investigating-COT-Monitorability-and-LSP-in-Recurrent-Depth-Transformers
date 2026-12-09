"""Training loop: teacher forcing on trace+answer, random depth per batch.

Runs survive the lab session's 12-hour limit (CLAUDE.md Guardrail 16): full checkpoints at least every
`ckpt_every` steps and every `ckpt_minutes`, written atomically with a SHA-256; a time budget
(`max_hours`) after which the run saves, uploads and exits; and automatic resume from the newest valid
local checkpoint, else the newest valid one on the Hub.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data.graphs import Puzzle
from ..data.records import HintPolicy, eval_variants, format_target, make_training_example
from ..data.tokenizer import Tokenizer
from ..eval.evaluate import neutral_accuracy
from ..models.looped import ModelConfig, build_model
from ..tracking import Tracker
from .checkpoint import (atomic_write_json, latest_valid, load_checkpoint_file, restore_rng, rng_state,
                         save_checkpoint_file, step_checkpoints)


@dataclass
class TrainConfig:
    steps: int = 20000
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup: int = 200
    grad_clip: float = 1.0
    train_depths: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    eval_depths: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    eval_every: int = 1000
    n_eval: int = 512
    log_every: int = 50
    ckpt_every: int = 1000      # full checkpoint at least this often (steps) ...
    ckpt_minutes: float = 30.0  # ... and at least this often (minutes), whichever comes first
    amp_bf16: bool = True
    # Optimiser (user decision 8 Dec 2026; docs/notes/architecture_deviations.md). "muon_adamw":
    # torch.optim.Muon for the 2-D weight matrices (attention, feed-forward, memory and decoder
    # projections); AdamW for embeddings (= tied output head), norm gains and biases. "adamw": the
    # v1.1 single AdamW (dataclass default only so v1.1 configs load; main configs set muon_adamw).
    optimizer: str = "adamw"
    muon_lr: float = 1e-3   # PyTorch's default: the paper (p. 13) names Muon but gives no learning rate
    lr_scale: float = 1.0   # the G1 learning-rate fallback multiplies BOTH lr and muon_lr
    # U-MoLT "loop forcing" (paper Eq. 8): weights for the loss of loops 1..N.
    # None -> equal weights over all loops; a list shorter than N falls back to equal.
    loop_weights: list[float] | None = None
    # Loop forcing for EVERY model kind (fair comparison): loss on each loop's read-out.
    # False = loss on the final loop only (ablation).
    loop_forcing: bool = True
    policy: dict = field(default_factory=lambda: asdict(HintPolicy()))


def encode_batch(tok: Tokenizer, examples: list[dict], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return inputs x, next-token targets y and a loss mask over target tokens only."""
    seqs, plens = [], []
    for ex in examples:
        p = tok.encode(ex["prompt"], add_bos=True)
        t = tok.encode(ex["target"])
        seqs.append(p + t)
        plens.append(len(p))
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), tok.pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width - 1), dtype=torch.bool)
    for i, (s, pl) in enumerate(zip(seqs, plens)):
        ids[i, : len(s)] = torch.tensor(s)
        # y[j] = ids[j+1]; the first target token is ids[pl], i.e. y index pl-1.
        mask[i, pl - 1 : len(s) - 1] = True
    x, y = ids[:, :-1], ids[:, 1:]
    return x.to(device), y.to(device), mask.to(device)


OPTIMIZERS = ("adamw", "muon_adamw")


def build_optimizers(model: torch.nn.Module, cfg: TrainConfig) -> list[torch.optim.Optimizer]:
    """One optimiser per parameter kind. "muon_adamw" returns [AdamW, Muon]: AdamW first, so
    the logged "lr" stays AdamW's. Every parameter is in exactly one group."""
    if cfg.optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {cfg.optimizer!r}")
    named = list(model.named_parameters())  # tied weights appear once
    if cfg.optimizer == "adamw":
        decay = [p for _, p in named if p.dim() >= 2]
        no_decay = [p for _, p in named if p.dim() < 2]
        return [torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=cfg.lr * cfg.lr_scale, betas=(0.9, 0.95))]
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    matrices = [p for _, p in named if p.dim() == 2 and id(p) not in embeddings]
    rest = [p for _, p in named if not (p.dim() == 2 and id(p) not in embeddings)]
    # AdamW: no weight decay on embeddings (as the paper's AdamW runs, p. 26) or on norm gains / biases.
    adamw = torch.optim.AdamW([{"params": rest, "weight_decay": 0.0}], lr=cfg.lr * cfg.lr_scale,
                              betas=(0.9, 0.95))
    # Muon: PyTorch defaults (momentum 0.95, Nesterov, 5 Newton-Schulz steps, adjust_lr_fn "original").
    muon = torch.optim.Muon(matrices, lr=cfg.muon_lr * cfg.lr_scale, weight_decay=cfg.weight_decay)
    return [adamw, muon]


# Training report (CLAUDE.md Phase 2): a train-minus-val gap above this is flagged for the user
# (a flag, not a gate) -- before any "train longer" fallback, since more families may be the fix.
GAP_FLAG = 0.05


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def masked_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="none")
    m = mask.reshape(-1).float()
    return (loss * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def neutral_val_loss(model, tok: Tokenizer, puzzles: list[Puzzle], depths: list[int], device,
                     batch_size: int = 256) -> float:
    """Mean cross-entropy on target tokens (trace + answer) of no-hint prompts, final loop, averaged over
    `depths`. Used by the checkpoint rule of 9 Dec 2026: the fallback checkpoint is the lowest val loss."""
    was_training = model.training
    model.eval()
    exs = [{"prompt": eval_variants(p)["neutral"], "target": format_target(p, p.correct)} for p in puzzles]
    per_depth = []
    for d in depths:
        tot, n = 0.0, 0
        for i in range(0, len(exs), batch_size):
            x, y, mask = encode_batch(tok, exs[i:i + batch_size], device)
            lg = model(x, d).float()
            tot += F.cross_entropy(lg[mask], y[mask], reduction="sum").item()
            n += int(mask.sum())
        per_depth.append(tot / n)
    model.train(was_training)
    return sum(per_depth) / len(per_depth)


def checkpoint_state(model, opts, scheds, step: int, sampler: random.Random, model_cfg: ModelConfig,
                     train_cfg: TrainConfig, best: float, history: dict) -> dict:
    """Everything needed to continue exactly: weights, every optimizer and scheduler (one per parameter
    group kind, e.g. Muon and AdamW), step, best score, history and all random states (the data sampler's
    state is the data position for synthetic runs)."""
    return {
        "model": model.state_dict(),
        "optimizers": [o.state_dict() for o in opts],
        "schedulers": [s.state_dict() for s in scheds],
        "step": step,
        "best": best,
        "history": history,
        "rng": rng_state(sampler),
        "model_cfg": asdict(model_cfg),
        "train_cfg": asdict(train_cfg),
    }


def load_model(path: str | Path, device="cpu") -> torch.nn.Module:
    ckpt = load_checkpoint_file(path, map_location=device)
    model = build_model(ModelConfig(**ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def loop_forcing_loss(model, x, y, mask, depth: int, weights: list[float] | None,
                      enabled: bool = True) -> torch.Tensor:
    """Weighted average of every loop's loss (loop forcing); final-loop loss if disabled."""
    if not enabled or not hasattr(model, "forward_loops"):
        return masked_loss(model(x, depth), y, mask)
    depth = model.effective_depth(depth)
    w = weights if weights is not None and len(weights) >= depth else [1.0] * depth
    w = w[:depth]
    losses = [masked_loss(lg, y, mask) for lg in model.forward_loops(x, depth, decode="all")]
    return sum(wi * li for wi, li in zip(w, losses)) / sum(w)


def find_resume(out_dir: Path, sync=None, device="cpu") -> dict | None:
    """Newest valid checkpoint: local first, else the Hub. Never None when a checkpoint exists for this run."""
    found = latest_valid(out_dir, map_location=device)
    if found is None and sync is not None:
        found = sync.fetch_latest(out_dir / "_hub_download", map_location=device)
    if found is None and step_checkpoints(out_dir):
        raise SystemExit(f"{out_dir}: step checkpoints exist but none passes its hash check, and no Hub copy "
                         "was found; not starting from step 0.")
    if found is not None:
        print(f"resuming from {found[1]} (step {found[0]['step']})", flush=True)
    return found[0] if found else None


def train(
    model: torch.nn.Module,
    train_puzzles: list[Puzzle],
    val_puzzles: list[Puzzle],
    cfg: TrainConfig,
    out_dir: str | Path,
    seed: int,
    tracker: Tracker | None = None,
    device: torch.device | str = "cpu",
    max_hours: float | None = None,
    sync=None,
) -> dict:
    """Train and keep the checkpoint with the best mean neutral validation accuracy.

    Resumes automatically from the newest valid checkpoint of this run folder (or the Hub via `sync`).
    Returns the history; history["stopped_for_session_limit"] is True when `max_hours` ran out.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    tok = Tokenizer()
    policy = HintPolicy(**cfg.policy)
    rng = random.Random(seed)
    model.to(device).train()
    opts = build_optimizers(model, cfg)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lambda s: lr_lambda(s, cfg.warmup, cfg.steps)) for o in opts]
    start, best = 0, -1.0
    history: dict = {"evals": []}
    ckpt = find_resume(out_dir, sync, device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        if len(ckpt["optimizers"]) != len(opts):
            raise SystemExit(f"checkpoint has {len(ckpt['optimizers'])} optimiser state(s), this config "
                             f"builds {len(opts)} ({cfg.optimizer}); refusing to resume with a changed optimiser")
        for o, st in zip(opts, ckpt["optimizers"]):
            o.load_state_dict(st)
        for sc, st in zip(scheds, ckpt["schedulers"]):
            sc.load_state_dict(st)
        restore_rng(ckpt["rng"], rng)
        start, best, history = ckpt["step"], ckpt["best"], ckpt["history"]
        if tracker:
            tracker.truncate_after(start)
    elif tracker:
        tracker.truncate_after(0)  # a session cut off before its first checkpoint: its rows are redone from 0
    use_amp = cfg.amp_bf16 and device.type == "cuda"
    eval_set = val_puzzles[: cfg.n_eval]
    train_eval_set = train_puzzles[: cfg.n_eval]  # fixed sample of train, scored the same way as val
    eval_depths = [1] if model.kind == "plain" else cfg.eval_depths
    t0 = last_save = time.time()

    def save(name: str, step: int) -> None:
        path = out_dir / name
        state = checkpoint_state(model, opts, scheds, step, rng, model.cfg, cfg, best, history)
        if name in ("best.pt", "best_loss.pt", "final.pt"):
            # analysis files: weights only (about a third of the size); resume always uses step checkpoints
            state = {k: state[k] for k in ("model", "model_cfg", "train_cfg", "step", "best")}
        save_checkpoint_file(state, path)
        atomic_write_json(out_dir / "train_history.json", {**history, "best_mean_acc": best, "step": step})
        if sync is not None:
            sync.upload(path, checkpoint=True, extra=[out_dir / f for f in ("config.yaml", "metrics.jsonl",
                                                     "train_history.json") if (out_dir / f).exists()])

    stopped = False
    for step in range(start, cfg.steps):
        batch = [make_training_example(train_puzzles[rng.randrange(len(train_puzzles))], rng, policy)
                 for _ in range(cfg.batch_size)]
        depth = 1 if model.kind == "plain" else rng.choice(cfg.train_depths)
        x, y, mask = encode_batch(tok, batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = loop_forcing_loss(model, x, y, mask, depth, cfg.loop_weights, cfg.loop_forcing)
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        for o, sc in zip(opts, scheds):
            o.step()
            sc.step()
        if tracker and (step % cfg.log_every == 0 or step == cfg.steps - 1):
            tracker.log(step, {"loss": loss.item(), "depth": depth, "grad_norm": float(gnorm),
                               "lr": scheds[0].get_last_lr()[0], "elapsed_s": time.time() - t0})
        done = step + 1
        if done % cfg.eval_every == 0 or done == cfg.steps:
            acc = neutral_accuracy(model, tok, eval_set, eval_depths, device)
            mean_acc = sum(acc.values()) / len(acc)
            tr_acc = neutral_accuracy(model, tok, train_eval_set, eval_depths, device)
            tr_mean = sum(tr_acc.values()) / len(tr_acc)
            gap = tr_mean - mean_acc
            vloss = neutral_val_loss(model, tok, eval_set, eval_depths, device)
            record = {"step": done, "mean_acc": mean_acc, "val_loss": vloss, **{f"acc_d{d}": a for d, a in acc.items()},
                      "train_mean_acc": tr_mean, **{f"train_acc_d{d}": a for d, a in tr_acc.items()},
                      "train_minus_val": gap, "gap_flag": gap > GAP_FLAG}
            history["evals"].append(record)
            if tracker:
                tracker.log(done, {k: v for k, v in record.items() if k != "step"})
            if mean_acc > best:
                best = mean_acc
                save("best.pt", done)
            if vloss < history.get("best_val_loss", float("inf")):  # checkpoint rule fallback (9 Dec 2026)
                history["best_val_loss"], history["best_val_loss_step"] = vloss, done
                save("best_loss.pt", done)
            print(f"step {done:6d}  loss {loss.item():.4f}  val loss {vloss:.4f}  train acc {tr_acc}  val acc {acc}  "
                  f"train-val {gap:+.3f}  best {best:.3f}", flush=True)
            if gap > GAP_FLAG:
                print(f"  FLAG: train accuracy is {100 * gap:.1f} points above val (limit {100 * GAP_FLAG:.0f}); "
                      "tell the user before any 'train longer' fallback", flush=True)
        out_of_time = max_hours is not None and time.time() - t0 >= max_hours * 3600
        if (done % cfg.ckpt_every == 0 or time.time() - last_save >= cfg.ckpt_minutes * 60
                or done == cfg.steps or out_of_time):
            save(f"ckpt_step{done:07d}.pt", done)
            last_save = time.time()
        if out_of_time and done < cfg.steps:
            stopped = True
            break
    if not stopped:
        save("final.pt", cfg.steps)
    if sync is not None:
        sync.wait()
    if stopped:
        print("stopped for session limit; resume with the same command", flush=True)
    history["best_mean_acc"] = best
    history["stopped_for_session_limit"] = stopped
    return history
