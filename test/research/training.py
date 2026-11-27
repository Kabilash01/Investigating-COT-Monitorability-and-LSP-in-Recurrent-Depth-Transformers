"""Reproducible training, validation, checkpointing, and compute accounting."""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import Tokenizer, collate, make_puzzle, load_split, puzzle_fingerprint
from .model import ModelConfig, RecurrentTransformer


@dataclass
class TrainConfig:
    batch_size: int = 128
    microbatch_size: int = 32
    steps: int = 10_000
    lr: float = 0.0006
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    eval_interval: int = 500
    passes_min: int = 4
    passes_max: int = 4
    intermediate_supervision: bool = False
    curriculum: bool = False
    seed: int = 0
    bf16: bool = True
    max_seconds: float = 0.0
    max_train_flops: float = 0.0
    regime: str = "fixed_context"
    queries: int = 1


_EXCLUSION_CACHE = {}


def heldout_fingerprints(validation_path: str | Path):
    directory = Path(validation_path).parent
    files = [directory / f"{name}.jsonl" for name in
             ("validation", "id", "near", "far", "extreme", "probe_train", "probe_test")]
    existing = [path for path in files if path.exists()]
    key = tuple((str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size) for path in existing)
    if key not in _EXCLUSION_CACHE:
        _EXCLUSION_CACHE[key] = {puzzle_fingerprint(p) for path in existing for p in load_split(path)}
    return _EXCLUSION_CACHE[key]


def estimate_forward_flops(model: RecurrentTransformer, batch: int, tokens: int, passes: int, decodes=1):
    d, heads = model.cfg.d, model.cfg.heads
    width = 64 * math.ceil(8 * d / 3 / 64)
    per_block = 2 * batch * (4 * tokens * d * d + 3 * tokens * d * width + 2 * tokens * tokens * d + 8 * tokens * d)
    decode = 2 * batch * tokens * d * model.cfg.vocab
    return per_block * model.applications(passes) + decode * decodes


def _loss(logits, targets):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)


def _save_atomic(obj, path: Path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def _write_jsonl(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


@torch.no_grad()
def validate(model, puzzles, tokenizer, *, batch_size=16, device="cpu", passes=None):
    was_training = model.training
    model.eval()
    correct, count, loss_sum = 0, 0, 0.0
    hop_correct, hop_count = {}, {}
    for offset in range(0, len(puzzles), batch_size):
        batch = puzzles[offset:offset + batch_size]
        x, y = collate(batch, tokenizer, device)
        logits = model(x, passes=passes)
        mask = y != -100
        n = int(mask.sum())
        predictions = logits.argmax(-1)
        correct += int((predictions[mask] == y[mask]).sum())
        count += n
        loss_sum += float(_loss(logits, y)) * n
        prediction_cpu = predictions.cpu()
        for i, puzzle in enumerate(batch):
            for query in puzzle.queries:
                hop = query["total_hops"]
                hop_count[hop] = hop_count.get(hop, 0) + 1
                label = tokenizer.value_ids[query["answer"]]
                hop_correct[hop] = hop_correct.get(hop, 0) + int(prediction_cpu[i, query["query_token_position"]] == label)
    model.train(was_training)
    return {"accuracy": correct / count, "loss": loss_sum / count, "queries": count,
            "accuracy_by_hop": {str(h): hop_correct[h] / hop_count[h] for h in sorted(hop_count)}}


def train(model: RecurrentTransformer, cfg: TrainConfig, validation_path: str | Path,
          output_dir: str | Path, *, resume=False, device=None):
    """Train from balanced hop batches; validation alone chooses best.pt."""
    if cfg.passes_min < 1 or cfg.passes_min > cfg.passes_max or cfg.steps < 1 or cfg.batch_size < 1 or cfg.microbatch_size < 1 or cfg.eval_interval < 1:
        raise ValueError("invalid pass range, batch size, evaluation interval, or steps")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "last.pt"
    if not resume and any(output_dir.iterdir()):
        raise FileExistsError(f"nonempty training directory: {output_dir}")
    tokenizer = Tokenizer()
    validation = load_split(validation_path)
    excluded = heldout_fingerprints(validation_path)
    model.to(device)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(.9, .95))
    data_rng, depth_rng = random.Random(cfg.seed + 10_000), random.Random(cfg.seed + 20_000)
    start_step, best_loss, total_flops, rejected_collisions = 0, float("inf"), 0.0, 0
    if resume:
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved["model_config"] != asdict(model.cfg) or saved["train_config"] != asdict(cfg):
            raise ValueError("checkpoint configuration mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        data_rng.setstate(saved["data_rng"])
        depth_rng.setstate(saved["depth_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if torch.cuda.is_available() and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        start_step, best_loss, total_flops = saved["step"], saved["best_loss"], saved["train_flops"]
        rejected_collisions = saved.get("heldout_exact_collisions_rejected", 0)
        if start_step >= cfg.steps and (output_dir / "summary.json").exists():
            return json.loads((output_dir / "summary.json").read_text())
    else:
        (output_dir / "config.json").write_text(json.dumps({"model": asdict(model.cfg), "training": asdict(cfg),
                                                               "validation_path": str(validation_path)}, indent=2))
    bf16 = cfg.bf16 and str(device).startswith("cuda") and torch.cuda.is_bf16_supported()
    t0, tokens_processed = time.perf_counter(), 0
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for step in range(start_step, cfg.steps):
        if cfg.curriculum:
            stage = min(3, 4 * step // cfg.steps)
            max_hop = (3, 5, 8, 8)[stage]
        else:
            max_hop = 8
        if cfg.curriculum and stage < 3:
            hops = [data_rng.randint(1, max_hop) for _ in range(cfg.batch_size)]
        else:
            # The final curriculum stage and uniform baseline use balanced batches.
            hops = [1 + i % max_hop for i in range(cfg.batch_size)]
            data_rng.shuffle(hops)
        puzzles = []
        for hop in hops:
            while True:
                puzzle = make_puzzle(data_rng, hop, regime=cfg.regime, queries=cfg.queries,
                                     max_query_hops=8)
                if puzzle_fingerprint(puzzle) not in excluded:
                    puzzles.append(puzzle)
                    break
                rejected_collisions += 1
        passes = depth_rng.randint(cfg.passes_min, cfg.passes_max)
        lr = cfg.lr * min(1.0, (step + 1) / max(1, cfg.warmup_steps)) * .5 * (1 + math.cos(math.pi * step / cfg.steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_loss, step_tokens, step_flops = 0.0, 0, 0.0
        total_labels = sum(len(p.queries) for p in puzzles)
        for offset in range(0, len(puzzles), cfg.microbatch_size):
            micro = puzzles[offset:offset + cfg.microbatch_size]
            x, y = collate(micro, tokenizer, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                if cfg.intermediate_supervision:
                    outputs = model(x, passes=passes, return_intermediate_logits=True)
                    weights = torch.arange(1, passes + 1, device=device, dtype=torch.float32)
                    weights /= weights.sum()
                    loss = sum(w * _loss(logits, y) for w, logits in zip(weights, outputs["intermediate_logits"]))
                else:
                    loss = _loss(model(x, passes=passes), y)
            if not torch.isfinite(loss):
                _write_jsonl(output_dir / "events.jsonl", {"step": step, "microbatch_offset": offset,
                                                      "status": "nonfinite_loss"})
                raise FloatingPointError(f"nonfinite loss at step {step}")
            weighted_loss = loss * (sum(len(p.queries) for p in micro) / total_labels)
            weighted_loss.backward()
            step_loss += float(weighted_loss.detach())
            step_tokens += int((x != tokenizer.pad_id).sum())
            step_flops += 3 * estimate_forward_flops(model, len(micro), x.shape[1], passes,
                                                      decodes=passes if cfg.intermediate_supervision else 1)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        if not math.isfinite(grad_norm):
            _write_jsonl(output_dir / "events.jsonl", {"step": step, "status": "nonfinite_gradient"})
            raise FloatingPointError(f"nonfinite gradient at step {step}")
        optimizer.step()
        tokens_processed += step_tokens
        total_flops += step_flops
        elapsed = time.perf_counter() - t0
        row = {"step": step + 1, "loss": step_loss, "grad_norm": grad_norm, "lr": lr,
               "passes": passes, "max_hop": max_hop, "elapsed_seconds": elapsed,
               "training_flops_est": total_flops, "tokens_processed": tokens_processed}
        if (step + 1) % cfg.eval_interval == 0 or step + 1 == cfg.steps:
            val = validate(model, validation, tokenizer, device=device, passes=model.cfg.passes)
            row["validation"] = val
            if val["loss"] < best_loss:
                best_loss = val["loss"]
                _save_atomic({"model": model.state_dict(), "model_config": asdict(model.cfg),
                              "step": step + 1, "validation": val}, output_dir / "best.pt")
        _write_jsonl(output_dir / "events.jsonl", row)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "model_config": asdict(model.cfg), "train_config": asdict(cfg),
                 "data_rng": data_rng.getstate(), "depth_rng": depth_rng.getstate(),
                 "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 "step": step + 1, "best_loss": best_loss, "train_flops": total_flops,
                 "heldout_exact_collisions_rejected": rejected_collisions}
        if (step + 1) % cfg.eval_interval == 0 or step + 1 == cfg.steps:
            _save_atomic(state, checkpoint)
        if (cfg.max_seconds and elapsed >= cfg.max_seconds) or (cfg.max_train_flops and total_flops >= cfg.max_train_flops):
            _save_atomic(state, checkpoint)
            _write_jsonl(output_dir / "events.jsonl", {"step": step + 1, "status": "budget_exhausted"})
            break
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    else:
        peak = None
    summary = {"completed_steps": step + 1 if cfg.steps > start_step else start_step,
               "training_flops_est": total_flops, "tokens_per_second": tokens_processed / max(time.perf_counter() - t0, 1e-9),
               "peak_gpu_bytes": peak, "best_validation_loss": best_loss, "parameters": model.parameter_count(),
               "heldout_exact_collisions_rejected": rejected_collisions}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_training(output_dir / "events.jsonl", output_dir / "training.png")
    return summary


def plot_training(events_path: Path, output_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    steps = [e["step"] for e in events if "loss" in e]
    losses = [e["loss"] for e in events if "loss" in e]
    val_steps = [e["step"] for e in events if "validation" in e]
    val_losses = [e["validation"]["loss"] for e in events if "validation" in e]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, losses, label="training loss")
    if val_steps:
        ax.plot(val_steps, val_losses, marker="o", label="validation loss")
    ax.set(xlabel="Optimizer steps", ylabel="Cross-entropy", title="Training and validation loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
