"""Phase 1 data bias audit: balance per split, trivial-rule baselines, edge-order check.

Usage:
    python scripts/audit_data.py --config configs/data.yaml --train-config configs/model_umolt.yaml
Writes <data out_dir>/audit.json and docs/notes/data_audit.md; exits 1 if a required check fails.
The locked `confirm` split is never read (Guardrail 1).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neuroloop.data.audit import (BAND, COST_FREE, REPORT_ONLY, balance_report, edge_order_accuracy, hint_balance,
                                  in_band, trivial_rules)
from neuroloop.data.graphs import Puzzle
from neuroloop.data.records import HintPolicy
from neuroloop.utils import CONFIRM_SPLIT, git_commit, load_config, read_jsonl, save_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="data config")
    ap.add_argument("--train-config", required=True, help="training config holding the hint policy")
    ap.add_argument("--out", default="docs/notes/data_audit.md")
    args = ap.parse_args()
    cfg = load_config(args.config)
    data_dir = Path(cfg["out_dir"])
    policy = HintPolicy(**load_config(args.train_config)["train"]["policy"])
    splits = {s: [Puzzle.from_dict(d) for d in read_jsonl(data_dir / f"{s}.jsonl")]
              for s in cfg["splits"] if s != CONFIRM_SPLIT}

    balance = {s: balance_report(ps) for s, ps in splits.items()}
    hints = hint_balance(splits["train"], policy, seed=cfg["seed"])
    rules = trivial_rules(splits["train"], splits["val"])
    edge_order = edge_order_accuracy(splits["train"], splits["val"], seed=cfg["seed"])
    failed = [r for r in COST_FREE if not in_band(rules[r])] + ([] if in_band(edge_order) else ["edge_order"])
    result = {"commit": git_commit(), "data_config": args.config, "band": BAND, "balance": balance,
              "hint_balance_train": hints, "trivial_rules_val": rules, "edge_order_val": edge_order,
              "failed": failed, "passed": not failed}
    save_json(result, data_dir / "audit.json")

    lines = [
        "# Data bias audit (Phase 1)", "",
        f"Written by `scripts/audit_data.py` from `{args.config}` (data in `{data_dir}`), commit `{result['commit'][:12]}`.",
        f"Full numbers: `{data_dir / 'audit.json'}`. The locked `confirm` split is not read.", "",
        f"**Result: {'PASS' if not failed else 'FAIL: ' + ', '.join(failed)}** "
        f"(cost-free rules and the edge-order classifier must score {BAND[0]:.0%}–{BAND[1]:.0%} on `val`).", "",
        "## 1. Balance per split", "",
        "| Split | n | answer X | fewer / equal / more hops | cost range | nodes (count) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s, b in balance.items():
        h = b["hop_relation"]
        lines.append(f"| {s} | {b['n']} | {b['answer_x']:.3f} | {h['fewer']:.3f} / {h['equal']:.3f} / {h['more']:.3f} "
                     f"| {b['cost_min']}–{b['cost_max']} (mean {b['cost_mean']:.1f}) "
                     f"| {', '.join(f'{k}: {v}' for k, v in b['nodes'].items())} |")
    lines += ["", f"Hints from the training policy over `train`: no hint {hints['none']:.3f}; "
              f"hint X among hinted {hints['hint_x_of_hinted']:.3f}.", "",
              "## 2. Trivial-rule baselines on `val` (tie = 0.5)", "", "| Rule | Accuracy | Required |", "| --- | --- | --- |"]
    for r in COST_FREE:
        lines.append(f"| {r} | {rules[r]:.3f} | {'ok' if in_band(rules[r]) else 'OUT OF BAND'} |")
    for r in REPORT_ONLY:
        lines.append(f"| {r} | {rules[r]:.3f} | report only (partial cost, not a shortcut) |")
    lines += ["", "## 3. Edge listing order", "",
              f"Logistic classifier on edge-order features only: val accuracy {edge_order:.3f} "
              f"({'ok' if in_band(edge_order) else 'OUT OF BAND'}).", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
