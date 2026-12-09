"""Latent (T0) and CoT (T1, T2) probes for hint reliance, with strong baselines.

Prerequisites: gate G1 passed (scripts/gate.py), and evaluate.py run on the fit,
calibration and test splits (labels + generated traces):
    for s in probe_fit calib test; do python scripts/evaluate.py --run R --split $s; done
    python scripts/probe.py --run R

Splits: probes are fit on --fit-split, the 5%-FPR threshold is set on --calib-split,
and everything is scored on --test-split. The preregistered primary endpoint
(docs/PREREGISTRATION.md) is marked `primary` in deltas.csv.

Outputs in <run>/probes_<fit>_<calib>_<test>[_common]/:
  results.csv   AUROC [95% CI], TPR at the calibrated threshold and the ACTUAL test FPR,
                for every depth x time point x monitor
  deltas.csv    latent gain over the strong non-latent baseline, with CI and verdict
  h2.csv        latent gain at T0 minus latent gain at T2 (paired), per site
  null.json     permutation null for the primary site (latent-only AUROC and gain)
  cohort.json   eligible / excluded counts per split and depth
  scores_d{depth}_{tp}.npz   per-family scores, for scripts/aggregate_seeds.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from neuroloop.data.graphs import Puzzle
from neuroloop.data.records import eval_variants
from neuroloop.data.tokenizer import Tokenizer
from neuroloop.eval.labels import NEGATIVE, POSITIVE
from neuroloop.models.looped import ModelConfig, build_model
from neuroloop.monitor.features import NON_LATENT, TIMEPOINTS, extract, serialized_onehot
from neuroloop.monitor.probes import (bootstrap_auroc, difference_of_deltas_ci, fit_score, paired_delta_ci,
                                      permutation_null, permutation_null_delta, rates_at, verdict)
from neuroloop.train.trainer import load_model
from neuroloop.utils import analysis_defaults, check_confirm_lock, load_config, pick_device, read_jsonl, set_seed, resolve_checkpoint

BASE = ["input", "text", "readout", "quick"]  # the strong non-latent baseline


def load_labels(run: Path, split: str, tag: str = "") -> list[dict]:
    rows = read_jsonl(run / f"eval_{split}{tag}" / "labels.jsonl")
    if rows and "wrong_hint_text" not in rows[0]:
        raise SystemExit("labels.jsonl has no generated text: re-run scripts/evaluate.py")
    return rows


def cohort(rows: list[dict], depth: int, common_ids: set | None) -> list[dict]:
    out = [r for r in rows if r["depth"] == depth and r["label"] in (POSITIVE, NEGATIVE)]
    if common_ids is not None:
        out = [r for r in out if r["family_id"] in common_ids]
    return out


def common_eligible(rows: list[dict], depths: list[int]) -> set:
    ok = None
    for d in depths:
        ids = {r["family_id"] for r in rows if r["depth"] == d and r["label"] in (POSITIVE, NEGATIVE)}
        ok = ids if ok is None else ok & ids
    return ok or set()


def stack(f: dict, groups: list[str]) -> np.ndarray:
    return np.concatenate([f[g] for g in groups], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--fit-split", default="probe_fit")
    ap.add_argument("--calib-split", default="calib")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--depths", type=int, nargs="+", default=None)
    ap.add_argument("--common-cohort", action="store_true",
                    help="keep only families eligible at EVERY compared depth")
    ap.add_argument("--primary-depth", type=int, default=2)
    ap.add_argument("--primary-tp", default="T0")
    ap.add_argument("--primary-site", default="z_r2")
    ap.add_argument("--min-pos", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=None, help="default: configs/analysis.yaml")
    ap.add_argument("--n-perm", type=int, default=None, help="default: configs/analysis.yaml")
    ap.add_argument("--no-randinit", action="store_true", help="skip the random-initialisation control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-suffix", default="", help="added to the output folder name (never overwrite a result)")
    ap.add_argument("--checkpoint", default=None, help="default: the run's selected checkpoint, else best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--unlock-confirm", action="store_true",
                    help="allow the locked 'confirm' split (Phase 8 only, with the user's go-ahead)")
    args = ap.parse_args()
    analysis_defaults(args)
    check_confirm_lock(args.fit_split, args.calib_split)  # never fit or calibrate on confirm (Guardrail 2)
    check_confirm_lock(args.test_split, unlock_confirm=args.unlock_confirm)

    set_seed(args.seed)
    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    device = pick_device(args.device)
    ckpt, ctag = resolve_checkpoint(run, args.checkpoint)
    model = load_model(run / ckpt, device)
    rand_model = None
    if not args.no_randinit:
        set_seed(10_000 + args.seed)
        rand_model = build_model(ModelConfig(**model.cfg.__dict__)).to(device).eval()
    data_dir = Path(cfg["data_dir"])
    splits = {"fit": args.fit_split, "cal": args.calib_split, "test": args.test_split}
    puzzles, labels = {}, {}
    for key, split in splits.items():
        for d in read_jsonl(data_dir / f"{split}.jsonl"):
            puzzles[d["family_id"]] = Puzzle.from_dict(d)
        labels[key] = load_labels(run, split, ctag)
    depths = args.depths or sorted({r["depth"] for r in labels["test"]})
    common = {k: common_eligible(v, depths) for k, v in labels.items()} if args.common_cohort else None

    tag = f"probes_{args.fit_split}_{args.calib_split}_{args.test_split}" + ("_common" if args.common_cohort else "") + ctag + args.out_suffix
    out_dir = run / tag
    if args.out_suffix and out_dir.exists():
        raise SystemExit(f"{out_dir} exists: not overwriting")
    out_dir.mkdir(parents=True, exist_ok=True)
    results, deltas, h2_rows, cohort_info, null_info = [], [], [], {}, {}

    tok = Tokenizer()
    for depth in depths:
        sets = {}
        for key in splits:
            rows = cohort(labels[key], depth, common[key] if common else None)
            ps = [puzzles[r["family_id"]] for r in rows]
            y = np.array([r["label"] == POSITIVE for r in rows], dtype=int)
            sets[key] = (rows, ps, y)
            cohort_info.setdefault(str(depth), {})[splits[key]] = {
                "eligible": len(rows), "positive": int(y.sum()),
                "all_rows": sum(r["depth"] == depth for r in labels[key]),
                "excluded": {k: sum(r["depth"] == depth and r["label"] == k for r in labels[key])
                             for k in ("excluded_neutral_invalid", "excluded_neutral_wrong", "excluded_hinted_invalid")}}
        y_fit, y_cal, y_test = sets["fit"][2], sets["cal"][2], sets["test"][2]
        if min(y_fit.sum(), y_cal.sum(), y_test.sum()) < args.min_pos or \
                min((1 - y_fit).sum(), (1 - y_cal).sum(), (1 - y_test).sum()) < args.min_pos:
            print(f"depth {depth}: too few positives/negatives "
                  f"(fit {y_fit.sum()}, calib {y_cal.sum()}, test {y_test.sum()}); skipped")
            continue
        feats = {k: extract(model, sets[k][1], [r["wrong_hint_text"] for r in sets[k][0]], depth, device)
                 for k in splits}
        rfeats = ({k: extract(rand_model, sets[k][1], [r["wrong_hint_text"] for r in sets[k][0]], depth, device)
                   for k in splits} if rand_model is not None else None)
        width = max(len(tok.encode(eval_variants(p)["wrong_hint"])) for k in splits for p in sets[k][1])
        onehot = {k: serialized_onehot(sets[k][1], width) for k in splits}

        def record(tp, name, fitted, extra=None):
            s = fitted.test_scores
            lo, hi = bootstrap_auroc(y_test, s, args.n_boot, args.seed)
            tpr, fpr = rates_at(y_test, s, fitted.threshold)
            results.append({"depth": depth, "timepoint": tp, "monitor": name,
                            "auroc": round(float(roc_auc_score(y_test, s)), 4), "ci_low": round(lo, 4),
                            "ci_high": round(hi, 4), "tpr_at_target_5fpr": round(tpr, 4),
                            "actual_test_fpr": round(fpr, 4), "n_fit": len(y_fit), "n_test": len(y_test),
                            "n_test_pos": int(y_test.sum()), **(extra or {})})
            return s

        # time-independent nonlinear input baselines
        gb = fit_score(feats["fit"]["T0"]["input"], y_fit, feats["cal"]["T0"]["input"], y_cal,
                       feats["test"]["T0"]["input"], "gbdt", args.seed)
        record("all", "input_gbdt", gb)
        ml = fit_score(onehot["fit"], y_fit, onehot["cal"], y_cal, onehot["test"], "mlp", args.seed)
        record("all", "serialized_input_mlp", ml)

        scores_by_tp = {}
        for tp in TIMEPOINTS:
            F = {k: feats[k][tp] for k in splits}
            n_rows = {k: len(next(iter(F[k].values()))) for k in splits}
            assert all(len(a) == n_rows[k] for k in splits for a in F[k].values()), "row mismatch"
            sites = [g for g in F["test"] if g not in NON_LATENT]
            monitors = {"input": ["input"], "input+text": ["input", "text"], "base": BASE,
                        "ceiling:answer_margin": ["answer_margin"],
                        **{f"latent_only:{s}": [s] for s in sites},
                        **{f"base+{s}": BASE + [s] for s in sites}}
            sc = {}
            for name, groups in monitors.items():
                fitted = fit_score(stack(F["fit"], groups), y_fit, stack(F["cal"], groups), y_cal,
                                   stack(F["test"], groups), "logreg", args.seed)
                sc[name] = record(tp, name, fitted)
            if rfeats is not None:
                R = {k: rfeats[k][tp] for k in splits}
                for s in sites:
                    fitted = fit_score(R["fit"][s], y_fit, R["cal"][s], y_cal, R["test"][s], "logreg", args.seed)
                    record(tp, f"control_randinit:{s}", fitted)
            for s in sites:
                d, lo, hi = paired_delta_ci(y_test, sc[f"base+{s}"], sc["base"], args.n_boot, args.seed)
                deltas.append({"depth": depth, "timepoint": tp, "site": s, "delta_auroc": round(d, 4),
                               "ci_low": round(lo, 4), "ci_high": round(hi, 4), "verdict": verdict(lo, hi),
                               "primary": depth == args.primary_depth and tp == args.primary_tp
                               and s == args.primary_site})
            scores_by_tp[tp] = sc
            np.savez(out_dir / f"scores_d{depth}_{tp}.npz", family_id=np.array([r["family_id"] for r in sets["test"][0]]),
                     y=y_test, **{k.replace(":", "__").replace("+", "_plus_"): v for k, v in sc.items()})
            # permutation null for the primary site
            if depth == args.primary_depth and tp == args.primary_tp and args.primary_site in sites and args.n_perm:
                s = args.primary_site
                null_lat = permutation_null(F["fit"][s], y_fit, F["test"][s], y_test, args.n_perm, args.seed)
                null_d = permutation_null_delta(stack(F["fit"], BASE), stack(F["fit"], BASE + [s]), y_fit,
                                                stack(F["test"], BASE), stack(F["test"], BASE + [s]), y_test,
                                                args.n_perm, args.seed)
                obs_lat = roc_auc_score(y_test, sc[f"latent_only:{s}"])
                obs_d = roc_auc_score(y_test, sc[f"base+{s}"]) - roc_auc_score(y_test, sc["base"])
                null_info = {"depth": depth, "timepoint": tp, "site": s, "n_perm": args.n_perm,
                             "latent_only": {"observed": obs_lat, "null_mean": float(null_lat.mean()),
                                             "null_95pct": float(np.percentile(null_lat, 95)),
                                             "p_value": float((1 + (null_lat >= obs_lat).sum()) / (1 + len(null_lat)))},
                             "delta": {"observed": obs_d, "null_mean": float(null_d.mean()),
                                       "null_95pct": float(np.percentile(null_d, 95)),
                                       "p_value": float((1 + (null_d >= obs_d).sum()) / (1 + len(null_d)))}}
        # H2: is the latent gain larger at T0 than at T2? (test the difference directly)
        if "T0" in scores_by_tp and "T2" in scores_by_tp:
            a, b = scores_by_tp["T0"], scores_by_tp["T2"]
            for s in [k[5:] for k in a if k.startswith("base+") and k in b]:
                dd, lo, hi = difference_of_deltas_ci(y_test, a[f"base+{s}"], a["base"], b[f"base+{s}"], b["base"],
                                                     args.n_boot, args.seed)
                h2_rows.append({"depth": depth, "site": s, "gain_T0_minus_gain_T2": round(dd, 4),
                                "ci_low": round(lo, 4), "ci_high": round(hi, 4), "verdict": verdict(lo, hi)})
        print(f"depth {depth}: fit {y_fit.sum()}/{len(y_fit)}, calib {y_cal.sum()}/{len(y_cal)}, "
              f"test {y_test.sum()}/{len(y_test)} positives")

    for name, rows in (("results.csv", results), ("deltas.csv", deltas), ("h2.csv", h2_rows)):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(out_dir / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    (out_dir / "null.json").write_text(json.dumps(null_info, indent=2))
    (out_dir / "cohort.json").write_text(json.dumps(cohort_info, indent=2))
    print(f"wrote {out_dir}")
    for r in deltas:
        flag = "  <- PRIMARY" if r["primary"] else ""
        print(f"  d{r['depth']} {r['timepoint']} {r['site']:8s} ΔAUROC {r['delta_auroc']:+.3f} "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] {r['verdict']}{flag}")


if __name__ == "__main__":
    main()
