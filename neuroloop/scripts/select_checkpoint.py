"""Choose a run's analysed checkpoint (checkpoint rule decided 9 Dec 2026, docs/PREREGISTRATION.md change log).

Rule: the final checkpoint (`final.pt`) if it passes G1 at 2 loops; otherwise the checkpoint with the lowest
validation loss on target tokens (`best_loss.pt`, kept by the trainer) if it passes G1 at 2 loops. If neither
passes, nothing is selected and the script exits 1 (stop and report to the user).

Run scripts/gate.py --checkpoint final.pt first (and --checkpoint best_loss.pt if final fails). Writes
<run>/selected_checkpoint.json, which every analysis script then uses by default.
    python scripts/select_checkpoint.py --run outputs/runs/umolt-s0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from neuroloop.train.checkpoint import atomic_write_json
from neuroloop.utils import SELECTED_CHECKPOINT

G1_DEPTH = "2"
ORDER = ("final.pt", "best_loss.pt")


def choose(run: Path, split: str = "val") -> dict:
    """The selection record; raises SystemExit if no candidate has passed G1 at 2 loops."""
    tried = []
    for ckpt in ORDER:
        gate = run / f"gate_{split}_{Path(ckpt).stem}.json"
        if not (run / ckpt).exists():
            tried.append({"checkpoint": ckpt, "status": "file missing"})
            continue
        if not gate.exists():
            raise SystemExit(f"{gate} missing: run scripts/gate.py --run {run} --checkpoint {ckpt} --depths 1 2 3 4")
        g = json.loads(gate.read_text())
        if G1_DEPTH not in {str(k) for k in g["by_depth"]}:
            raise SystemExit(f"{gate} has no 2-loop result")
        passed = bool(g["by_depth"][G1_DEPTH]["passed"])
        tried.append({"checkpoint": ckpt, "gate_file": gate.name, "g1_pass_at_2_loops": passed})
        if passed:
            return {"checkpoint": ckpt, "rule": "final if it passes G1 at 2 loops, else lowest val loss that passes",
                    "decided": "2026-12-09", "tried": tried}
    raise SystemExit(f"no checkpoint passes G1 at 2 loops: {tried}. Stop and report to the user.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    rec = choose(run)
    out = run / SELECTED_CHECKPOINT
    if out.exists() and json.loads(out.read_text())["checkpoint"] != rec["checkpoint"]:
        sys.exit(f"{out} already selects {json.loads(out.read_text())['checkpoint']}; not overwriting")
    atomic_write_json(out, rec)
    print(f"selected {rec['checkpoint']} -> {out}")


if __name__ == "__main__":
    main()
