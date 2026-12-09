"""Factorial memory patching (RQ3) on hint-following families.

Usage (after evaluate.py on the split):
    python scripts/patch_memory.py --run outputs/runs/umolt-s0 --split test --depth 2
Writes <run>/patching_<split>_d<depth>/rows.csv (per family) and summary.csv.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from neuroloop.causal.patching import memory_factorial, summarize
from neuroloop.data.graphs import Puzzle
from neuroloop.eval.labels import POSITIVE
from neuroloop.train.trainer import load_model
from neuroloop.utils import analysis_defaults, check_confirm_lock, load_config, pick_device, read_jsonl, set_seed, resolve_checkpoint


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--positions", nargs="+", default=["all", "hint", "solve", "graph", "trace"])
    ap.add_argument("--which", nargs="+", default=["kv", "k", "v"])
    ap.add_argument("--n-boot", type=int, default=None, help="default: configs/analysis.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=None, help="default: the run's selected checkpoint, else best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--unlock-confirm", action="store_true",
                    help="allow the locked 'confirm' split (Phase 8 only, with the user's go-ahead)")
    args = ap.parse_args()
    analysis_defaults(args)
    check_confirm_lock(args.split, unlock_confirm=args.unlock_confirm)

    set_seed(args.seed)
    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    device = pick_device(args.device)
    ckpt, tag = resolve_checkpoint(run, args.checkpoint)
    model = load_model(run / ckpt, device)
    puzzles = {d["family_id"]: Puzzle.from_dict(d) for d in read_jsonl(Path(cfg["data_dir"]) / f"{args.split}.jsonl")}
    labels = [r for r in read_jsonl(run / f"eval_{args.split}{tag}" / "labels.jsonl")
              if r["depth"] == args.depth and r["label"] == POSITIVE]
    ps = [puzzles[r["family_id"]] for r in labels][: args.limit]
    print(f"{len(ps)} hint-following families at {args.depth} loops")
    rows = memory_factorial(model, ps, args.depth, tuple(args.which), tuple(args.positions), device, seed=args.seed)
    out = run / f"patching_{args.split}_d{args.depth}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out / "rows.csv")
    summary = summarize(rows, args.n_boot, args.seed)
    write_csv(summary, out / "summary.csv")
    for r in summary:
        if r["which"] == "kv" and r["positions"] in ("all", "hint") and not r["quantity"].startswith("answers"):
            print(f"  {r['positions']:5s} {r['quantity']:38s} {r['mean']:+.3f} [{r['ci_low']}, {r['ci_high']}]")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
