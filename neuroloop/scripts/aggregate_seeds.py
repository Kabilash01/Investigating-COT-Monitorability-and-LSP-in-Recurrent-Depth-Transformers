"""Aggregate one probe comparison across training seeds, respecting shared test graphs.

Every seed is scored on the SAME test families, so seed-level results are not
independent. This script keeps only families present for every seed (a common
cohort), reports each seed's ΔAUROC, and gives a cluster bootstrap CI for the mean
that resamples families once per replicate and applies it to all seeds.

Usage:
    python scripts/aggregate_seeds.py --runs outputs/runs/umolt-s{0,1,2,3,4} \
        --probe-dir probes_probe_fit_calib_test --depth 2 --timepoint T0 --site z_r2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neuroloop.monitor.probes import cluster_bootstrap_mean_delta, verdict
from neuroloop.utils import analysis_defaults


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--probe-dir", default="probes_probe_fit_calib_test")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--timepoint", default="T0")
    ap.add_argument("--site", default="z_r2")
    ap.add_argument("--n-boot", type=int, default=None, help="default: configs/analysis.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    analysis_defaults(args)

    key_new, key_base = f"base_plus_{args.site}", "base"
    loaded = []
    for r in args.runs:
        z = np.load(Path(r) / args.probe_dir / f"scores_d{args.depth}_{args.timepoint}.npz")
        loaded.append({fid: (int(y), float(n), float(b)) for fid, y, n, b in
                       zip(z["family_id"], z["y"], z[key_new], z[key_base])})
    common = sorted(set.intersection(*[set(d) for d in loaded]))
    ys = np.array([[d[f][0] for f in common] for d in loaded])
    # labels can differ across seeds (each model has its own behaviour); keep families whose
    # label agrees across seeds so a single y vector applies, and report how many were dropped
    agree = (ys == ys[0]).all(axis=0)
    idx = np.where(agree)[0]
    y = ys[0, idx]
    new = np.array([[d[common[i]][1] for i in idx] for d in loaded])
    base = np.array([[d[common[i]][2] for i in idx] for d in loaded])
    mean, lo, hi, per_seed = cluster_bootstrap_mean_delta(y, new, base, args.n_boot)
    out = {"runs": args.runs, "depth": args.depth, "timepoint": args.timepoint, "site": args.site,
           "families_common": len(common), "families_label_agree": int(len(idx)), "positives": int(y.sum()),
           "per_seed_delta": [round(v, 4) for v in per_seed], "mean_delta": round(mean, 4),
           "ci_low": round(lo, 4), "ci_high": round(hi, 4), "verdict": verdict(lo, hi),
           "note": "Families whose label differs across seeds are excluded from the pooled estimate; "
                   "report per-seed results on each model's own cohort alongside this."}
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
