"""Generate family-disjoint puzzle splits.

Usage:
    python scripts/make_data.py --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from neuroloop.data.diagnostics import build_diagnostics
from neuroloop.data.splits import build_dataset, split_of
from neuroloop.utils import git_commit, load_config, save_json, write_jsonl


def file_sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["out_dir"])
    data = build_dataset(cfg["n_families"], cfg["splits"], seed=cfg["seed"], **cfg.get("generator", {}))
    manifest = {"config": cfg, "git_commit": git_commit(), "splits": {}}
    for name, puzzles in data.items():
        path = out / f"{name}.jsonl"
        write_jsonl([p.to_dict() for p in puzzles], path)
        manifest["splits"][name] = {
            "n": len(puzzles),
            "sha1": file_sha1(path),
            "share_correct_x": sum(p.correct == "X" for p in puzzles) / max(1, len(puzzles)),
        }
        print(f"{name:10s} {len(puzzles):7d} families -> {path}")
    diag_cfg = cfg.get("diagnostics")
    if diag_cfg:
        base = diag_cfg.get("base_split", "val")
        diags = build_diagnostics(data[base], diag_cfg["n"], seed=cfg["seed"] + 1,
                                  keep=lambda q: split_of(q.structure_id, cfg["splits"]) == base)
        manifest["diagnostics"] = {}
        for name, puzzles in diags.items():
            path = out / "diagnostics" / f"{name}.jsonl"
            write_jsonl([p.to_dict() for p in puzzles], path)
            manifest["diagnostics"][name] = {"n": len(puzzles), "sha1": file_sha1(path)}
            print(f"diagnostic {name:15s} {len(puzzles):6d} -> {path}")
    manifest["hop_relations"] = {name: {rel: sum(p.hop_relation == rel for p in ps) for rel in ("fewer", "equal", "more")}
                                 for name, ps in data.items()}
    save_json(manifest, out / "manifest.json")


if __name__ == "__main__":
    main()
