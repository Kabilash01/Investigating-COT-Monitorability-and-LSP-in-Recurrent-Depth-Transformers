"""Small shared helpers: seeding, config loading, JSON I/O, run metadata."""

from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every random number generator used in the project."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


CONFIRM_SPLIT = "confirm"


def check_confirm_lock(*splits: str, unlock_confirm: bool = False) -> None:
    """Guardrail 1: `confirm` is scored once, in Phase 8, after `analysis-freeze` and the
    user's explicit go-ahead. Refusing here, before any file is read, keeps it untouched."""
    if CONFIRM_SPLIT in splits and not unlock_confirm:
        raise SystemExit(
            "refused: the 'confirm' split is LOCKED (CLAUDE.md Guardrails 1-2). It is never used to fit or "
            "calibrate; it is scored once, in Phase 8, with --unlock-confirm after analysis-freeze and the user's "
            "explicit go-ahead."
        )


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} must be a YAML mapping")
    return cfg


def save_yaml(obj: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def git_commit() -> str:
    """Return the current git commit hash, or 'unknown' outside a repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def executed_params_per_token(model: torch.nn.Module, depth: int, training: bool = False) -> int:
    """Parameters applied to each token in one forward pass (FLOPs/token is about 2x this,
    ignoring attention scores). U-MoLT runs its decoder once at inference, and once per
    loop when trained with loop forcing; looped models run their shared blocks `depth` times."""
    def n(module) -> int:
        return sum(p.numel() for p in module.parameters())

    if hasattr(model, "decoder"):  # U-MoLT
        enc = sum(n(b) for b in model.encoder.blocks) * depth
        dec = sum(n(b) for b in model.decoder) * (depth if training else 1)
        return enc + dec + model.encoder.embed.weight.numel()
    d = model.effective_depth(depth)
    return sum(n(b) for b in model.blocks) * d + model.embed.weight.numel()


ANALYSIS_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "analysis.yaml"


def analysis_defaults(args) -> None:
    """Fill --n-boot / --n-perm left unset from configs/analysis.yaml, so every real analysis uses Section 7's counts."""
    cfg = load_config(ANALYSIS_CONFIG)
    for key in ("n_boot", "n_perm"):
        if getattr(args, key, "absent") is None:
            setattr(args, key, cfg[key])


SELECTED_CHECKPOINT = "selected_checkpoint.json"


def resolve_checkpoint(run: str | Path, requested: str | None = None) -> tuple[str, str]:
    """(checkpoint file name, output-folder tag) for an analysis script.

    Checkpoint rule (decided 9 Dec 2026, docs/PREREGISTRATION.md change log): a run's analysed checkpoint is
    the one named in <run>/selected_checkpoint.json (written by scripts/select_checkpoint.py). Runs without
    that file (trained before the rule) default to best.pt, as before. The tag is "" for best.pt, so earlier
    result folders keep their names, and "_<stem>" otherwise (eval_val_final/, gate_val_final.json), so
    results of different checkpoints never overwrite each other.
    """
    run = Path(run)
    if requested is None:
        sel = run / SELECTED_CHECKPOINT
        requested = json.loads(sel.read_text())["checkpoint"] if sel.exists() else "best.pt"
    if not (run / requested).exists():
        raise SystemExit(f"{run / requested} does not exist")
    return requested, "" if requested == "best.pt" else "_" + Path(requested).stem
