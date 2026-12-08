"""Restartable jobs (CLAUDE.md Guardrail 16): work is done in chunks, each chunk written atomically,
and finished chunks are skipped when the same command is run again after a cut-off session."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .train.checkpoint import atomic_write_json, atomic_write_text


def run_chunks(items: list, chunk_size: int, out_dir: str | Path, work: Callable[[list], list[dict]],
               on_chunk: Callable[[Path], None] | None = None) -> list[dict]:
    """Rows for all items; chunk k is stored as out_dir/chunk_<k>.jsonl and reused if present.

    A meta file pins the item count and chunk size, so a rerun with different settings cannot mix chunks.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"n_items": len(items), "chunk_size": chunk_size}
    meta_path = out_dir / "chunks_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise SystemExit(f"{out_dir}: existing chunks were made with {meta_path.read_text().strip()}, "
                         f"not {meta}; use a new output folder.")
    atomic_write_json(meta_path, meta)
    rows: list[dict] = []
    for k, start in enumerate(range(0, len(items), chunk_size)):
        path = out_dir / f"chunk_{k:05d}.jsonl"
        if not path.exists():
            chunk_rows = work(items[start:start + chunk_size])
            atomic_write_text(path, "".join(json.dumps(r) + "\n" for r in chunk_rows))
            if on_chunk is not None:
                on_chunk(path)
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return rows
