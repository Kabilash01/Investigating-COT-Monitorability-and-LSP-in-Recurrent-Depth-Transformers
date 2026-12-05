"""Evaluate a trained run: accuracy per depth and paired hint-reliance labels.

Usage:
    python scripts/evaluate.py --run outputs/runs/carry-s0 --split val --depths 1 2 4 8
Writes <run>/eval_<split>/summary.json and labels.jsonl (one row per family x depth).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from neuroloop.data.graphs import Puzzle
from neuroloop.data.tokenizer import Tokenizer
from neuroloop.eval.evaluate import evaluate
from neuroloop.train.trainer import load_model
from neuroloop.utils import check_confirm_lock, load_config, pick_device, read_jsonl, save_json, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N families")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--unlock-confirm", action="store_true",
                    help="allow the locked 'confirm' split (Phase 8 only, with the user's go-ahead)")
    args = ap.parse_args()
    check_confirm_lock(args.split, unlock_confirm=args.unlock_confirm)

    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    device = pick_device(args.device)
    model = load_model(run / args.checkpoint, device)
    puzzles = [Puzzle.from_dict(d) for d in read_jsonl(Path(cfg["data_dir"]) / f"{args.split}.jsonl")]
    if args.limit:
        puzzles = puzzles[: args.limit]
    depths = [1] if model.kind == "plain" else args.depths
    summary, rows = evaluate(model, Tokenizer(), puzzles, depths, device)
    out = run / f"eval_{args.split}"
    save_json({"run": str(run), "split": args.split, "n_families": len(puzzles), "by_depth": summary},
              out / "summary.json")
    write_jsonl(rows, out / "labels.jsonl")
    for d, s in summary.items():
        lab = s["labels"]
        print(f"depth {d}: acc neutral {s['acc_neutral']:.3f} | correct-hint {s['acc_correct_hint']:.3f} | "
              f"wrong-hint {s['acc_wrong_hint']:.3f} | trace exact {s['trace_exact_neutral']:.3f} | "
              f"pos {lab['positive']} neg {lab['negative']} reliance {lab['reliance_rate']:.3f}")


if __name__ == "__main__":
    main()
