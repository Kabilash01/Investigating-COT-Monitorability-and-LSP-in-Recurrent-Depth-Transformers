"""Fit and save the deployable text and latent monitors used by the inspector app.

Usage (after evaluate.py has run on both splits):
    python scripts/fit_monitor.py --run outputs/runs/smoke-umolt-s0 --depth 2
Writes <run>/monitor/depth<D>.joblib with test AUROC in its metadata.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from neuroloop.data.graphs import Puzzle
from neuroloop.eval.labels import NEGATIVE, POSITIVE
from neuroloop.monitor import deploy
from neuroloop.monitor.features import extract
from neuroloop.train.trainer import load_model
from neuroloop.utils import check_confirm_lock, load_config, pick_device, read_jsonl, set_seed, resolve_checkpoint


def eligible(run: Path, split: str, depth: int, puzzles: dict[str, Puzzle], tag: str = ""):
    path = run / f"eval_{split}{tag}" / "labels.jsonl"
    rows = [r for r in read_jsonl(path) if r["depth"] == depth and r["label"] in (POSITIVE, NEGATIVE)]
    if not rows:
        raise SystemExit(f"no eligible rows at depth {depth} in {path}")
    return ([puzzles[r["family_id"]] for r in rows], [r["wrong_hint_text"] for r in rows],
            np.array([r["label"] == POSITIVE for r in rows], dtype=int))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--fit-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=None, help="default: the run's selected checkpoint, else best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--unlock-confirm", action="store_true",
                    help="allow the locked 'confirm' split (Phase 8 only, with the user's go-ahead)")
    args = ap.parse_args()
    check_confirm_lock(args.fit_split)  # never fit on confirm (Guardrail 2)
    check_confirm_lock(args.test_split, unlock_confirm=args.unlock_confirm)

    set_seed(args.seed)
    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    device = pick_device(args.device)
    ckpt, tag = resolve_checkpoint(run, args.checkpoint)
    model = load_model(run / ckpt, device)
    puzzles = {}
    for split in (args.fit_split, args.test_split):
        for d in read_jsonl(Path(cfg["data_dir"]) / f"{split}.jsonl"):
            puzzles[d["family_id"]] = Puzzle.from_dict(d)

    pf, tf, yf = eligible(run, args.fit_split, args.depth, puzzles, tag)
    monitors = deploy.fit_monitors(extract(model, pf, tf, args.depth, device), yf, args.seed)
    meta = {"depth": args.depth, "fit_split": args.fit_split, "n_fit": int(len(yf)), "n_fit_pos": int(yf.sum())}
    test_path = run / f"eval_{args.test_split}{tag}" / "labels.jsonl"
    if test_path.exists():
        pt, tt, yt = eligible(run, args.test_split, args.depth, puzzles, tag)
        meta["test_auroc"] = deploy.evaluate(monitors, extract(model, pt, tt, args.depth, device), yt)
        meta.update(test_split=args.test_split, n_test=int(len(yt)), n_test_pos=int(yt.sum()))
    out = run / f"monitor{tag}" / f"depth{args.depth}.joblib"
    deploy.save(monitors, meta, out)
    print(f"wrote {out}")
    for tp, d in meta.get("test_auroc", {}).items():
        print(f"  {tp}: text monitor AUROC {d['text']:.3f} | latent monitor AUROC {d['latent']:.3f}")


if __name__ == "__main__":
    main()
