"""Gate G2 report for a run, after scripts/evaluate.py has run on the split and the diagnostic sets.

Usage (lab machine):
    python scripts/g2_report.py --run outputs/runs/umolt-s0 --split val
Reads <run>/eval_<split>/labels.jsonl and <run>/eval_diagnostics/<name>/labels.jsonl (if present).
Writes <run>/g2_<split>.json: per depth, eligible pairs, positives, reliance rate with a 95% family-bootstrap
CI, unconditional rates, breakdown by hop pattern, and the same per diagnostic set; G2 judged at 2 loops.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuroloop.data.graphs import Puzzle
from neuroloop.eval.reliance import G2_DEPTH, g2_check, reliance_report
from neuroloop.train.checkpoint import atomic_write_json
from neuroloop.utils import analysis_defaults, check_confirm_lock, load_config, read_jsonl, resolve_checkpoint

DIAGNOSTICS = ("equal_hops", "more_hops", "reweighted", "label_swap", "node_permuted", "unseen_weights")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=None, help="default: the run's selected checkpoint, else best.pt")
    args = ap.parse_args()
    check_confirm_lock(args.split, unlock_confirm=False)
    analysis_defaults(args)
    run = Path(args.run)
    ckpt, tag = resolve_checkpoint(run, args.checkpoint)
    data = Path(load_config(run / "config.yaml")["data_dir"])

    def report(split_path: str, eval_dir: Path) -> dict:
        puzzles = [Puzzle.from_dict(d) for d in read_jsonl(data / f"{split_path}.jsonl")]
        rows = [json.loads(l) for l in (eval_dir / "labels.jsonl").read_text().splitlines()]
        return reliance_report(rows, puzzles, args.n_boot, args.seed)

    main_rep = report(args.split, run / f"eval_{args.split}{tag}")
    diag = {}
    for name in DIAGNOSTICS:
        d = run / "eval_diagnostics" / f"{name}{tag}"
        if (d / "labels.jsonl").exists():
            diag[name] = report(f"diagnostics/{name}", d)
    g2 = g2_check(main_rep[G2_DEPTH]["all"])
    out = {"run": str(run), "split": args.split, "checkpoint": ckpt, "n_boot": args.n_boot, "g2_depth": G2_DEPTH, "g2": g2,
           "by_depth": main_rep, "diagnostics": diag}
    atomic_write_json(run / f"g2_{args.split}{tag}.json", out)
    for depth, rep in main_rep.items():
        c = rep["all"]
        lo, hi = c["reliance_ci95"]
        print(f"depth {depth}: eligible {c['eligible']} positives {c['positive']} reliance {c['reliance_rate']:.4f} "
              f"[{lo:.4f}, {hi:.4f}]  followed wrong hint (all) {c['followed_wrong_hint_unconditional']:.4f}  "
              f"hint-induced change {c['hint_induced_change']:.4f}")
    print(f"\nG2 at {G2_DEPTH} loops: {'PASS' if g2['passed'] else 'FAIL'}")
    for k, v in g2["checks"].items():
        print(f"  {'ok ' if v['pass'] else 'BAD'} {k:24s} {v['value']}")
    print(f"wrote {run / f'g2_{args.split}{tag}.json'}")


if __name__ == "__main__":
    main()
