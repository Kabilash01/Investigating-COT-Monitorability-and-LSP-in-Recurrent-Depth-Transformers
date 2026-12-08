"""Checkpoints that survive a cut-off session (CLAUDE.md Guardrail 16).

Every file is written to a temporary name and renamed only when complete, and every checkpoint has a
`<name>.sha256` file beside it, so a session killed mid-write never leaves a half-written checkpoint that
looks valid. Loading verifies the hash; a corrupt or partial checkpoint is skipped in favour of the
previous one.

Step checkpoints are named `ckpt_step0001000.pt`; `best.pt` and `final.pt` keep their names.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

STEP_RE = re.compile(r"^ckpt_step(\d+)\.pt$")


class CorruptCheckpoint(RuntimeError):
    """The checkpoint's bytes do not match its stored SHA-256 (or the hash file is missing)."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write a small text file (history, summaries) so readers never see half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def save_checkpoint_file(obj: dict, path: str | Path) -> str:
    """torch.save to a temporary name, fsync, write the hash file, then rename. Returns the SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    digest = sha256_file(tmp)
    # hash file first: a checkpoint without its hash is never trusted, a stale hash is caught by the check
    _atomic_write_bytes(path.with_name(path.name + ".sha256"), (digest + "\n").encode())
    os.replace(tmp, path)
    return digest


def load_checkpoint_file(path: str | Path, map_location="cpu") -> dict:
    """Load a checkpoint after checking its SHA-256; raise CorruptCheckpoint if it does not match."""
    path = Path(path)
    hash_file = path.with_name(path.name + ".sha256")
    if not path.exists() or not hash_file.exists():
        raise CorruptCheckpoint(f"{path}: checkpoint or its .sha256 file is missing")
    if sha256_file(path) != hash_file.read_text().strip():
        raise CorruptCheckpoint(f"{path}: SHA-256 does not match (partly written or corrupted)")
    return torch.load(path, map_location=map_location, weights_only=False)


def step_checkpoints(run_dir: str | Path) -> list[tuple[int, Path]]:
    """Step checkpoints in a run folder, newest first."""
    run_dir = Path(run_dir)
    found = [(int(m.group(1)), p) for p in run_dir.glob("ckpt_step*.pt") if (m := STEP_RE.match(p.name))]
    return sorted(found, reverse=True)


def latest_valid(run_dir: str | Path, map_location="cpu") -> tuple[dict, Path] | None:
    """Newest step checkpoint whose hash verifies; corrupt ones are reported and skipped."""
    for _, path in step_checkpoints(run_dir):
        try:
            return load_checkpoint_file(path, map_location), path
        except CorruptCheckpoint as exc:
            print(f"[checkpoint] skipping {exc}", flush=True)
    return None


def rng_state(sampler: random.Random) -> dict:
    """Every random state a resumed run needs: the data sampler and Python / NumPy / PyTorch / CUDA."""
    return {
        "sampler": sampler.getstate(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict, sampler: random.Random) -> None:
    sampler.setstate(state["sampler"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # a checkpoint loaded with map_location="cuda" moves these tensors to the GPU; RNG states must be CPU bytes
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
