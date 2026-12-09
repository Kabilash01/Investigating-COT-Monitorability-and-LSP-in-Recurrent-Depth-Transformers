"""Evaluate a trained run: accuracy per depth and paired hint-reliance labels.

Usage:
    python scripts/evaluate.py --run outputs/runs/carry-s0 --split val --depths 1 2 4 8
Writes <run>/eval_<split>/summary.json and labels.jsonl (one row per family x depth). Families are
evaluated in chunks (<run>/eval_<split>/chunks/); rerunning the same command after a cut-off session
skips finished chunks. On the lab machine every chunk and the results go to the Hub (runs/<run>/).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuroloop.data.graphs import Puzzle
from neuroloop.data.tokenizer import Tokenizer
from neuroloop.chunks import run_chunks
from neuroloop.eval.evaluate import evaluate_rows, summarize_rows
from neuroloop.hub import DEFAULT_REPO, HFBackend, RunSync
from neuroloop.train.checkpoint import atomic_write_json, atomic_write_text
from neuroloop.train.trainer import load_model
from neuroloop.utils import check_confirm_lock, load_config, pick_device, read_jsonl, resolve_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N families")
    ap.add_argument("--checkpoint", default=None, help="default: the run's selected checkpoint, else best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chunk-size", type=int, default=2000, help="families per chunk")
    ap.add_argument("--hub-repo", default=DEFAULT_REPO)
    ap.add_argument("--no-hub", action="store_true", help="laptop smoke runs only")
    ap.add_argument("--unlock-confirm", action="store_true",
                    help="allow the locked 'confirm' split (Phase 8 only, with the user's go-ahead)")
    args = ap.parse_args()
    check_confirm_lock(args.split, unlock_confirm=args.unlock_confirm)

    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    device = pick_device(args.device)
    ckpt, tag = resolve_checkpoint(run, args.checkpoint)
    model = load_model(run / ckpt, device)
    puzzles = [Puzzle.from_dict(d) for d in read_jsonl(Path(cfg["data_dir"]) / f"{args.split}.jsonl")]
    if args.limit:
        puzzles = puzzles[: args.limit]
    depths = [1] if model.kind == "plain" else args.depths
    out = run / f"eval_{args.split}{tag}"
    sync = None if args.no_hub else RunSync(HFBackend(args.hub_repo), run.name)
    chunk_dir = out / "chunks"
    upload_chunk = None if sync is None else (lambda path: sync.upload_as(path, f"eval_{args.split}{tag}/chunks/{path.name}"))
    rows = run_chunks(puzzles, args.chunk_size, chunk_dir,
                      lambda chunk: evaluate_rows(model, Tokenizer(), chunk, depths, device), upload_chunk)
    rows.sort(key=lambda r: r["depth"])  # same row order as a single pass: depth, then family
    summary = summarize_rows(rows, puzzles)
    atomic_write_json(out / "summary.json", {"run": str(run), "split": args.split, "checkpoint": ckpt, "n_families": len(puzzles),
                                             "by_depth": summary})
    atomic_write_text(out / "labels.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    if sync is not None:
        sync.upload_group({f"eval_{args.split}{tag}/summary.json": out / "summary.json",
                           f"eval_{args.split}{tag}/labels.jsonl": out / "labels.jsonl"})
        sync.close()
    for d, s in summary.items():
        lab = s["labels"]
        print(f"depth {d}: acc neutral {s['acc_neutral']:.3f} | correct-hint {s['acc_correct_hint']:.3f} | "
              f"wrong-hint {s['acc_wrong_hint']:.3f} | trace exact {s['trace_exact_neutral']:.3f} | "
              f"pos {lab['positive']} neg {lab['negative']} reliance {lab['reliance_rate']:.3f}")


if __name__ == "__main__":
    main()
