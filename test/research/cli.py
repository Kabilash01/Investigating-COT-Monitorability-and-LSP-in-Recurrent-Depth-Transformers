"""Command line entry point for preparation, training, evaluation, and ablations."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from .data import Tokenizer, generate_split, load_split, puzzle_fingerprint, SPLITS
from .audit import audit_data
from .evaluation import PASS_COUNTS, aggregate_seeds, evaluate
from .model import ModelConfig, RecurrentTransformer, baseline_configs
from .probes import run_probes
from .training import TrainConfig, train

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results" / "full_data"
DEFAULT_RUNS = ROOT / "results" / "runs"
SEEDS = [0, 1, 2, 3, 4]


def _read(path):
    return json.loads(Path(path).read_text()) if path else {}


def _paths(data_dir, regime):
    return {split: Path(data_dir) / regime / f"{split}.jsonl" for split in SPLITS if split != "train"}


def prepare(args):
    directory = Path(args.data_dir) / args.regime
    old_manifest = directory / "manifest.json"
    if old_manifest.exists():
        previous = json.loads(old_manifest.read_text())
        if any(previous.get(key) != value for key, value in
               (("regime", args.regime), ("per_hop", args.per_hop), ("queries", args.queries))):
            raise ValueError("existing dataset manifest has different settings")
    manifest = {"regime": args.regime, "per_hop": args.per_hop, "queries": args.queries,
                "seeds": {}, "files": {}}
    fingerprints = set()
    for i, split in enumerate(SPLITS):
        seed = args.seed + 1000 * (i + 1)
        path = directory / f"{split}.jsonl"
        if not path.exists():
            generate_split(path, split, args.per_hop, seed, regime=args.regime, queries=args.queries)
        rows = load_split(path)
        if len(rows) != args.per_hop * (SPLITS[split][1] - SPLITS[split][0] + 1):
            raise ValueError(f"unexpected split size: {path}")
        digest_file = hashlib.sha256(path.read_bytes()).hexdigest()
        if old_manifest.exists() and previous["files"][split]["sha256"] != digest_file:
            raise ValueError(f"dataset file changed since manifest creation: {path}")
        for row in rows:
            digest = puzzle_fingerprint(row)
            if digest in fingerprints:
                raise ValueError(f"duplicate puzzle across splits: {path}")
            fingerprints.add(digest)
        manifest["seeds"][split] = seed
        manifest["files"][split] = {"path": str(path), "sha256": digest_file,
                                    "queries": sum(len(row.queries) for row in rows)}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"manifest": str(directory / "manifest.json"), "files": manifest["files"]}, indent=2))


def _model_cfg(args):
    base = baseline_configs(len(Tokenizer().tokens))[args.model]
    values = asdict(base)
    values.update(_read(args.model_config))
    for name in ("d", "heads", "pre", "loop", "post", "passes", "recurrence", "input_scale", "step_scale"):
        value = getattr(args, name, None)
        if value is not None:
            values[name] = value
    if getattr(args, "learn_input_scale", False):
        values["learn_input_scale"] = True
    return ModelConfig(**values)


def _train_cfg(args):
    values = asdict(TrainConfig())
    values.update(_read(args.train_config))
    for name in ("batch_size", "microbatch_size", "steps", "lr", "weight_decay", "warmup_steps", "grad_clip", "eval_interval",
                 "passes_min", "passes_max", "seed", "max_seconds", "max_train_flops", "regime", "queries"):
        value = getattr(args, name, None)
        if value is not None:
            values[name] = value
    for name in ("curriculum", "intermediate_supervision"):
        if getattr(args, name, False):
            values[name] = True
    if getattr(args, "no_bf16", False):
        values["bf16"] = False
    return TrainConfig(**values)


def train_cmd(args):
    mcfg, tcfg = _model_cfg(args), _train_cfg(args)
    if args.passes_min is None and args.passes_max is None and args.train_config is None:
        tcfg.passes_min = tcfg.passes_max = mcfg.passes
    torch.manual_seed(tcfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tcfg.seed)
    model = RecurrentTransformer(mcfg)
    validation = Path(args.data_dir) / tcfg.regime / "validation.jsonl"
    result = train(model, tcfg, validation, args.output, resume=args.resume, device=args.device)
    print(json.dumps(result, indent=2))


def evaluate_cmd(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = RecurrentTransformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    names = args.splits.split(",")
    paths = {name: Path(args.data_dir) / args.regime / f"{name}.jsonl" for name in names}
    result = evaluate(model, paths, args.output, pass_counts=[int(x) for x in args.pass_counts.split(",")],
                      batch_size=args.batch_size or 16, device=args.device, collect_states=args.collect_states,
                      resume=args.resume)
    print(json.dumps({"output": args.output, "parameters": result["parameters"],
                      "splits": {k: v[str(max(result["pass_counts"]))]["accuracy"] for k, v in result["splits"].items()}}, indent=2))


def run_experiments(args):
    """E1-E7 staged matrix; each run writes its own config, checkpoints and metrics."""
    if args.output is None:
        args.output = str(DEFAULT_RUNS / args.regime)
    plan = _read(args.experiment_config)
    args.seeds = args.seeds or plan.get("seeds", SEEDS)
    learning_rates = plan.get("learning_rates", [3e-4, 6e-4, 1e-3])
    depth_ranges = plan.get("variable_depth_ranges", [[1, 4], [1, 6], [2, 8]])
    evaluation_pass_counts = plan.get("evaluation_pass_counts", PASS_COUNTS)
    stages = {
        "E1": [("plain", {}), ("original_looped", {}), ("deep", {})],
        "E2": [(m, {}) for m in ("direct", "injected", "gated")],
        "E3": [("original_looped", {"step_scale": 1.0})],
        "E4": [("original_looped", {"lr": lr}) for lr in learning_rates] +
              [("original_looped", {"weight_decay": wd}) for wd in (0.0, 0.1)] +
              [("original_looped", {"steps": 2 * args.steps})],
        "E5": [("original_looped", {"intermediate_supervision": True}),
               ("original_looped", {"curriculum": True})],
        "E6": [("original_looped", {"passes_min": lo, "passes_max": hi}) for lo, hi in depth_ranges],
    }
    selected = [args.stage] if args.stage != "all" else plan.get("stages", ["E0"] + list(stages) + ["E7"])
    report_rows = []
    for stage in selected:
        if stage == "E0":
            for seed in args.seeds:
                legacy_dir = Path(args.output) / "E0" / f"seed{seed}"
                if not (legacy_dir / f"metrics_seed{seed}.json").exists():
                    subprocess.run([sys.executable, str(ROOT / "loop transformers.py"),
                                    "--steps", str(args.legacy_steps), "--seed", str(seed),
                                    "--output", str(legacy_dir)], check=True)
            continue
        if stage == "E7":
            candidates = [p for p in Path(args.output).glob("E*/**/best.pt")
                          if (lambda c: c["model_config"]["passes"] > 1 and c["model_config"]["loop"] == 2)
                          (torch.load(p, map_location="cpu", weights_only=False))]
            if not candidates:
                raise FileNotFoundError("E7 requires earlier trained checkpoints")
            # Selection uses validation loss only; OOD scores never choose a probe target.
            best_path = min(candidates, key=lambda p: torch.load(p, map_location="cpu", weights_only=False)["validation"]["loss"])
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            model = RecurrentTransformer(ModelConfig(**checkpoint["model_config"]))
            model.load_state_dict(checkpoint["model"])
            probe_dir = Path(args.output) / "E7"
            probe_dir.mkdir(parents=True, exist_ok=True)
            for split in ("probe_train", "probe_test"):
                out = probe_dir / split
                if not (out / "summary.json").exists():
                    evaluate(model, {split: Path(args.data_dir) / args.regime / f"{split}.jsonl"},
                             out, device=args.device, collect_states=True, resume=True)
            if not (probe_dir / "probes.json").exists():
                run_probes(probe_dir / "probe_train" / "probe_train_states.jsonl",
                           probe_dir / "probe_test" / "probe_test_states.jsonl", probe_dir / "probes.json")
            (probe_dir / "selected_checkpoint.txt").write_text(str(best_path) + "\n")
            continue
        for index, (model_name, changes) in enumerate(stages[stage]):
            for seed in args.seeds:
                run_dir = Path(args.output) / stage / f"{index}_{model_name}_seed{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                mcfg = baseline_configs(len(Tokenizer().tokens))[model_name]
                tcfg = TrainConfig(seed=seed, steps=args.steps, batch_size=args.batch_size,
                                   microbatch_size=args.microbatch_size,
                                   eval_interval=args.eval_interval, max_seconds=args.max_seconds,
                                   max_train_flops=args.max_train_flops, regime=args.regime)
                tcfg.passes_min = tcfg.passes_max = mcfg.passes
                for key, value in changes.items():
                    if hasattr(mcfg, key):
                        setattr(mcfg, key, value)
                    else:
                        setattr(tcfg, key, value)
                torch.manual_seed(seed)
                model = RecurrentTransformer(mcfg)
                last = run_dir / "last.pt"
                try:
                    config_file = run_dir / "config.json"
                    if config_file.exists():
                        stored = json.loads(config_file.read_text())
                        if stored["model"] != asdict(mcfg) or stored["training"] != asdict(tcfg):
                            raise ValueError(f"existing run has different configuration: {run_dir}")
                    if not (run_dir / "summary.json").exists():
                        train(model, tcfg, Path(args.data_dir) / args.regime / "validation.jsonl",
                              run_dir, resume=last.exists(), device=args.device)
                    evaluation_dir = run_dir / "evaluation"
                    if not (evaluation_dir / "summary.json").exists():
                        best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
                        model.load_state_dict(best["model"])
                        pass_counts = [1] if model_name in ("plain", "deep") else evaluation_pass_counts
                        evaluate(model, {k: Path(args.data_dir) / args.regime / f"{k}.jsonl"
                                         for k in ("id", "near", "far", "extreme")}, evaluation_dir,
                                 device=args.device, pass_counts=pass_counts,
                                 collect_states=(stage == "E6"), resume=True)
                    metrics = json.loads((evaluation_dir / "summary.json").read_text())
                    training_summary = json.loads((run_dir / "summary.json").read_text())
                    selected_pass = str(mcfg.passes)
                    report_rows.append({"stage": stage, "model": model_name, "changes": changes,
                                        "seed": seed, "parameters": metrics["parameters"],
                                        "passes": mcfg.passes, "training_flops_est": training_summary["training_flops_est"],
                                        "processed_tokens_per_second": training_summary["tokens_per_second"],
                                        "completed_steps": training_summary["completed_steps"],
                                        **{k: metrics["splits"][k][selected_pass]["accuracy"] for k in ("id", "near", "far", "extreme")}})
                except Exception as exc:
                    (run_dir / "failure.json").write_text(json.dumps({"error": repr(exc), "stage": stage,
                                                                         "seed": seed, "changes": changes}, indent=2))
                    raise
    output = Path(args.output)
    existing_report = output / "comparison.json"
    if existing_report.exists():
        existing_rows = json.loads(existing_report.read_text())
        keyed = {(r["stage"], r["model"], json.dumps(r["changes"], sort_keys=True), r["seed"]): r
                 for r in existing_rows}
        for row in report_rows:
            keyed[(row["stage"], row["model"], json.dumps(row["changes"], sort_keys=True), row["seed"])] = row
        report_rows = list(keyed.values())
    (output / "comparison.json").write_text(json.dumps(report_rows, indent=2))
    grouped = {}
    for row in report_rows:
        key = (row["stage"], row["model"], json.dumps(row["changes"], sort_keys=True))
        grouped.setdefault(key, []).append(row)
    aggregate = {}
    for key, rows in grouped.items():
        aggregate["/".join(key)] = {
            metric: {"mean": sum(r[metric] for r in rows) / len(rows),
                     "std": (sum((r[metric] - sum(z[metric] for z in rows) / len(rows)) ** 2 for r in rows) / (len(rows) - 1)) ** .5
                     if len(rows) > 1 else None}
            for metric in ("id", "near", "far", "extreme")}
    (output / "comparison_aggregate.json").write_text(json.dumps(aggregate, indent=2))
    lines = ["# Controlled experiment results", "", "| Stage | Model | Seed | Parameters | Passes | Steps | Training FLOPs est. | ID | Near | Far | Extreme |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report_rows:
        lines.append(f'| {r["stage"]} | {r["model"]} | {r["seed"]} | {r["parameters"]} | {r["passes"]} | {r["completed_steps"]} | {r["training_flops_est"]:.3e} | '
                     + " | ".join(f'{r[k]:.3f}' for k in ("id", "near", "far", "extreme")) + " |")
    lines.extend(["", "## Mean and sample standard deviation across seeds", "",
                  "| Stage/model/changes | Seeds | ID | Near | Far | Extreme |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key, values in aggregate.items():
        count = len(grouped[tuple(key.split("/", 2))])
        formatted = []
        for metric in ("id", "near", "far", "extreme"):
            item = values[metric]
            formatted.append(f'{item["mean"]:.3f} ± {item["std"]:.3f}' if item["std"] is not None else f'{item["mean"]:.3f} (n=1)')
        lines.append(f'| {key} | {count} | ' + " | ".join(formatted) + " |")
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    if report_rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        for row in report_rows:
            ax.scatter(row["training_flops_est"], row["id"])
            ax.annotate(f'{row["stage"]}:{row["model"]}:s{row["seed"]}',
                        (row["training_flops_est"], row["id"]), fontsize=6)
        ax.set(xlabel="Estimated training FLOPs", ylabel="ID accuracy", ylim=(0, 1))
        ax.set_xscale("log")
        fig.tight_layout()
        fig.savefig(output / "accuracy_vs_training_compute.png")
        plt.close(fig)
    print(output / "comparison.md")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data-dir", default=str(DEFAULT_DATA))
    prep.add_argument("--regime", choices=["fixed_context", "fixed_distractors"], default="fixed_context")
    prep.add_argument("--per-hop", type=int, default=1000)
    prep.add_argument("--queries", type=int, default=1)
    prep.add_argument("--seed", type=int, default=42)
    prep.set_defaults(func=prepare)
    a = sub.add_parser("audit")
    a.add_argument("--data-dir", default=str(DEFAULT_DATA))
    a.add_argument("--regime", choices=["fixed_context", "fixed_distractors"], default="fixed_context")
    a.set_defaults(func=lambda args: print(json.dumps(audit_data(Path(args.data_dir) / args.regime), indent=2)))
    t = sub.add_parser("train")
    t.add_argument("--data-dir", default=str(DEFAULT_DATA))
    t.add_argument("--model", choices=list(baseline_configs(143)), default="original_looped")
    t.add_argument("--model-config")
    t.add_argument("--train-config")
    t.add_argument("--output", required=True)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--device")
    for name, kind in (("d", int), ("heads", int), ("pre", int), ("loop", int), ("post", int),
                       ("passes", int), ("recurrence", str), ("input_scale", float), ("step_scale", float),
                       ("batch_size", int), ("microbatch_size", int), ("steps", int), ("lr", float), ("weight_decay", float),
                       ("warmup_steps", int), ("grad_clip", float), ("eval_interval", int),
                       ("passes_min", int), ("passes_max", int), ("seed", int),
                       ("max_seconds", float), ("max_train_flops", float), ("regime", str), ("queries", int)):
        t.add_argument("--" + name.replace("_", "-"), type=kind)
    t.add_argument("--curriculum", action="store_true")
    t.add_argument("--intermediate-supervision", action="store_true")
    t.add_argument("--learn-input-scale", action="store_true")
    t.add_argument("--no-bf16", action="store_true")
    t.set_defaults(func=train_cmd)
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--data-dir", default=str(DEFAULT_DATA))
    e.add_argument("--regime", default="fixed_context")
    e.add_argument("--splits", default="id,near,far,extreme")
    e.add_argument("--pass-counts", default=",".join(map(str, PASS_COUNTS)))
    e.add_argument("--batch-size", type=int, default=16)
    e.add_argument("--output", required=True)
    e.add_argument("--device")
    e.add_argument("--collect-states", action="store_true")
    e.add_argument("--resume", action="store_true")
    e.set_defaults(func=evaluate_cmd)
    p = sub.add_parser("probe")
    p.add_argument("--train-states", required=True)
    p.add_argument("--test-states", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=lambda a: print(json.dumps(run_probes(a.train_states, a.test_states, a.output, seed=a.seed), indent=2)))
    r = sub.add_parser("run")
    r.add_argument("--stage", choices=["all", "E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7"], default="all")
    r.add_argument("--seeds", type=int, nargs="+")
    r.add_argument("--experiment-config", default=str(ROOT / "configs" / "experiments.json"))
    r.add_argument("--data-dir", default=str(DEFAULT_DATA))
    r.add_argument("--regime", default="fixed_context")
    r.add_argument("--output")
    r.add_argument("--steps", type=int, default=10_000)
    r.add_argument("--legacy-steps", type=int, default=3000)
    r.add_argument("--batch-size", type=int, default=128)
    r.add_argument("--microbatch-size", type=int, default=32)
    r.add_argument("--eval-interval", type=int, default=500)
    r.add_argument("--max-seconds", type=float, default=0.0)
    r.add_argument("--max-train-flops", type=float, default=0.0)
    r.add_argument("--device")
    r.set_defaults(func=run_experiments)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
