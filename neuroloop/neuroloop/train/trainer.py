"""Training loop: teacher forcing on trace+answer, random depth per batch."""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data.graphs import Puzzle
from ..data.records import HintPolicy, make_training_example
from ..data.tokenizer import Tokenizer
from ..eval.evaluate import neutral_accuracy
from ..models.looped import ModelConfig, build_model
from ..tracking import Tracker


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
    amp_bf16: bool = True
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


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def masked_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="none")
    m = mask.reshape(-1).float()
    return (loss * m).sum() / m.sum().clamp_min(1.0)


def save_checkpoint(path: Path, model, opt, sched, step: int, rng: random.Random,
                    model_cfg: ModelConfig, train_cfg: TrainConfig, best: float) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "step": step,
            "best": best,
            "py_rng": rng.getstate(),
            "torch_rng": torch.get_rng_state(),
            "model_cfg": asdict(model_cfg),
            "train_cfg": asdict(train_cfg),
        },
        path,
    )


def load_model(path: str | Path, device="cpu") -> torch.nn.Module:
    ckpt = torch.load(path, map_location=device, weights_only=False)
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


def train(
    model: torch.nn.Module,
    train_puzzles: list[Puzzle],
    val_puzzles: list[Puzzle],
    cfg: TrainConfig,
    out_dir: str | Path,
    seed: int,
    tracker: Tracker | None = None,
    device: torch.device | str = "cpu",
    resume: str | Path | None = None,
) -> dict:
    """Train and keep the checkpoint with the best mean neutral validation accuracy."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    tok = Tokenizer()
    policy = HintPolicy(**cfg.policy)
    rng = random.Random(seed)
    model.to(device).train()
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr,
        betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, cfg.warmup, cfg.steps))
    start, best = 0, -1.0
    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        rng.setstate(ckpt["py_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        start, best = ckpt["step"], ckpt["best"]
    use_amp = cfg.amp_bf16 and device.type == "cuda"
    eval_set = val_puzzles[: cfg.n_eval]
    eval_depths = [1] if model.kind == "plain" else cfg.eval_depths
    history: dict = {"evals": []}
    t0 = time.time()
    for step in range(start, cfg.steps):
        batch = [make_training_example(train_puzzles[rng.randrange(len(train_puzzles))], rng, policy)
                 for _ in range(cfg.batch_size)]
        depth = 1 if model.kind == "plain" else rng.choice(cfg.train_depths)
        x, y, mask = encode_batch(tok, batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = loop_forcing_loss(model, x, y, mask, depth, cfg.loop_weights, cfg.loop_forcing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        if tracker and (step % cfg.log_every == 0 or step == cfg.steps - 1):
            tracker.log(step, {"loss": loss.item(), "depth": depth, "grad_norm": float(gnorm),
                               "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t0})
        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            acc = neutral_accuracy(model, tok, eval_set, eval_depths, device)
            mean_acc = sum(acc.values()) / len(acc)
            record = {"step": step + 1, "mean_acc": mean_acc, **{f"acc_d{d}": a for d, a in acc.items()}}
            history["evals"].append(record)
            if tracker:
                tracker.log(step + 1, {k: v for k, v in record.items() if k != "step"})
            save_checkpoint(out_dir / "last.pt", model, opt, sched, step + 1, rng,
                            model.cfg, cfg, max(best, mean_acc))
            if mean_acc > best:
                best = mean_acc
                save_checkpoint(out_dir / "best.pt", model, opt, sched, step + 1, rng, model.cfg, cfg, best)
            print(f"step {step + 1:6d}  loss {loss.item():.4f}  val acc {acc}  best {best:.3f}", flush=True)
    history["best_mean_acc"] = best
    return history
