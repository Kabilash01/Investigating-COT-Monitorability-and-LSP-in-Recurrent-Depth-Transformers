"""Gate G1 (capability) for a trained run. Probe analyses must not start until it passes.

Usage:
    python scripts/gate.py --run outputs/runs/umolt-s0 --split val --depths 2
Writes <run>/gate_<split>.json and exits with status 1 if the gate fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neuroloop.data.diagnostics import DIAGNOSTICS
from neuroloop.data.graphs import Puzzle
from neuroloop.eval.gate import INFORMATIONAL, gate_metrics
from neuroloop.train.trainer import load_model
from neuroloop.utils import check_confirm_lock, load_config, pick_device, read_jsonl, save_json, resolve_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--depths", type=int, nargs="+", default=[2])
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--checkpoint", default=None, help="default: the run's selected checkpoint, else best.pt")
    ap.add_argument("--unlock-confirm", action="store_true",
                    help="allow the locked 'confirm' split (Phase 8 only, with the user's go-ahead)")
    args = ap.parse_args()
    check_confirm_lock(args.split, unlock_confirm=args.unlock_confirm)

    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    device = pick_device(args.device)
    ckpt, tag = resolve_checkpoint(run, args.checkpoint)
    model = load_model(run / ckpt, device)
    data = Path(cfg["data_dir"])
    puzzles = [Puzzle.from_dict(d) for d in read_jsonl(data / f"{args.split}.jsonl")][: args.limit]
    diags = {}
    for name in DIAGNOSTICS:
        f = data / "diagnostics" / f"{name}.jsonl"
        diags[name] = [Puzzle.from_dict(d) for d in read_jsonl(f)][: args.limit] if f.exists() else []
    if not any(diags.values()):
        print("warning: no diagnostic sets found; re-run make_data.py with a `diagnostics:` block")

    report, ok = {}, True
    for depth in ([1] if model.kind == "plain" else args.depths):
        m = gate_metrics(model, puzzles, diags, depth, device)
        report[depth] = m
        ok &= m["passed"]
        print(f"\nG1 at {depth} loop(s): {'PASS' if m['passed'] else 'FAIL'}")
        for k, c in m["checks"].items():
            print(f"  {'ok ' if c['pass'] else 'BAD'} {k:26s} {c['value']:.3f}  (min {c['min']:.2f})")
        for k in INFORMATIONAL:
            if k in m:
                print(f"  inf {k:26s} {m[k]:.3f}")
        print(f"  fewer-hops heuristic on main split: {m['heuristic_main']:.3f}")
    save_json({"split": args.split, "checkpoint": ckpt, "by_depth": report, "passed": ok}, run / f"gate_{args.split}{tag}.json")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
