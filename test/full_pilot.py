"""Resumable corrected-data pilot: baselines, recurrence, convergence and seeds.

Run from the repository root: python test/full_pilot.py
Each model uses the same seed-specific online puzzle sequence and saved test files.
Only validation metrics choose recurrent configurations.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "results" / "full_data"
DEFAULT_OUTPUT = ROOT / "results" / "pilot"
PASS_COUNTS = "1,2,3,4,6,8,12,16"


@dataclass(frozen=True)
class Spec:
    name: str
    model: str
    passes: int = 4
    step_scale: float = 0.0


BASELINES = [Spec("plain", "plain", 1), Spec("original_looped", "original_looped"),
             Spec("deep", "deep", 1)]
RECURRENT = [Spec("original_looped", "original_looped"), Spec("direct", "direct"),
             Spec("injected", "injected"), Spec("gated", "gated"),
             Spec("direct_step", "direct", step_scale=1.0)]


def read_json(path):
    return json.loads(Path(path).read_text())


class Pilot:
    def __init__(self, args):
        self.args = args
        self.output = Path(args.output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.data = Path(args.data_dir)
        self.events = self.output / "pilot_events.jsonl"
        audit = self.data / "fixed_context" / "audit.json"
        if not audit.exists():
            raise FileNotFoundError(f"audit the full corpus before training: {audit}")
        self.log("pilot_start", data=str(self.data), output=str(self.output), seeds=args.seeds)

    def log(self, status, **details):
        with self.events.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                "status": status, **details}, sort_keys=True) + "\n")

    def command(self, command, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log("command_start", command=command, log=str(log_path))
        with log_path.open("a") as stream:
            stream.write("COMMAND " + " ".join(command) + "\n")
            stream.flush()
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        self.log("command_end", command=command, exit_code=result.returncode)
        if result.returncode:
            with (self.output / "pilot_failures.jsonl").open("a") as stream:
                stream.write(json.dumps({"command": command, "exit_code": result.returncode,
                                         "log": str(log_path), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
            raise RuntimeError(f"command failed ({result.returncode}); see {log_path}")

    def train(self, phase, spec, seed, steps, *, name=None, lr=0.0006,
              intermediate=False, curriculum=False, depth=(4, 4)):
        name = name or spec.name
        directory = self.output / phase / f"{name}_seed{seed}"
        summary = directory / "summary.json"
        if summary.exists() and read_json(summary)["completed_steps"] >= steps:
            self.log("train_skip_complete", run=str(directory))
            return directory
        cmd = [sys.executable, str(ROOT / "experiment.py"), "train", "--model", spec.model,
               "--data-dir", str(self.data), "--regime", "fixed_context",
               "--output", str(directory), "--steps", str(steps), "--batch-size", "128",
               "--microbatch-size", "32", "--eval-interval", "500", "--seed", str(seed),
               "--passes-min", str(depth[0] if spec.passes > 1 else 1),
               "--passes-max", str(depth[1] if spec.passes > 1 else 1),
               "--lr", str(lr), "--device", self.args.device]
        if spec.step_scale:
            cmd += ["--step-scale", str(spec.step_scale)]
        if intermediate:
            cmd.append("--intermediate-supervision")
        if curriculum:
            cmd.append("--curriculum")
        if (directory / "last.pt").exists():
            cmd.append("--resume")
        self.command(cmd, self.output / "logs" / phase / f"{name}_seed{seed}_train.log")
        return directory

    def evaluate(self, checkpoint, output, pass_counts, *, batch_size=16):
        if (output / "summary.json").exists():
            self.log("evaluate_skip_complete", output=str(output))
            return output
        cmd = [sys.executable, str(ROOT / "experiment.py"), "evaluate",
               "--checkpoint", str(checkpoint), "--data-dir", str(self.data),
               "--regime", "fixed_context", "--pass-counts", pass_counts,
               "--batch-size", str(batch_size), "--output", str(output), "--device", self.args.device]
        if output.exists() and any(output.iterdir()):
            cmd.append("--resume")
        relative = output.relative_to(self.output)
        self.command(cmd, self.output / "logs" / relative.parent / f"{relative.name}_evaluation.log")
        return output

    def validation(self, directory):
        saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
        return saved["validation"]

    def stage_one(self):
        for spec in BASELINES:
            directory = self.train("phase1", spec, 0, 3000, depth=(spec.passes, spec.passes))
            self.evaluate(directory / "best.pt", directory / "evaluation", str(spec.passes))
            self.write_report()

    def stage_two(self):
        for spec in RECURRENT[1:]:
            directory = self.train("phase2", spec, 0, 3000)
            self.evaluate(directory / "best.pt", directory / "evaluation", "4")
            self.write_report()

    def select_recurrent(self):
        candidates = [(spec, self.output / ("phase1" if spec.name == "original_looped" else "phase2") /
                       f"{spec.name}_seed0") for spec in RECURRENT]
        ranked = sorted(candidates, key=lambda item: self.validation(item[1])["loss"])
        selected = ranked[:2]
        (self.output / "validation_selection.json").write_text(json.dumps([
            {"name": spec.name, "validation": self.validation(path), "checkpoint": str(path / "best.pt")}
            for spec, path in ranked], indent=2))
        self.log("selected_recurrent", names=[spec.name for spec, _ in selected])
        return [spec for spec, _ in selected]

    def stage_three(self, selected):
        # A fresh 10,000-step cosine schedule avoids a discontinuity from extending
        # a 3,000-step schedule that already decayed to zero.
        for spec in selected:
            directory = self.train("phase3", spec, 0, 10_000)
            self.evaluate(directory / "best.pt", directory / "evaluation", "4")
            self.write_report()

    def stage_four(self, selected):
        for spec in selected:
            source = self.output / "phase3" / f"{spec.name}_seed0" / "best.pt"
            target = self.output / "phase4" / f"{spec.name}_seed0"
            self.evaluate(source, target, PASS_COUNTS)
            self.write_report()

    def stage_five(self):
        plain = self.validation(self.output / "phase1" / "plain_seed0")
        recurrent = [spec for spec in RECURRENT if (self.output / "phase3" / f"{spec.name}_seed0" / "best.pt").exists()]
        if any(self.validation(self.output / "phase3" / f"{spec.name}_seed0")["accuracy"] >= plain["accuracy"]
               for spec in recurrent):
            self.log("phase5_skipped", reason="recurrent validation accuracy reached plain baseline")
            return
        base = min((spec for spec in RECURRENT if spec.step_scale == 0),
                   key=lambda spec: self.validation(self.output / ("phase1" if spec.name == "original_looped" else "phase2") /
                                                    f"{spec.name}_seed0")["loss"])
        experiments = [
            ("lower_lr", base, {"lr": 0.0003}),
            ("intermediate", base, {"intermediate": True}),
            ("step_embedding", Spec(base.name, base.model, step_scale=1.0), {}),
            ("variable_depth", base, {"depth": (1, 6)}),
            ("curriculum", base, {"curriculum": True}),
        ]
        for name, spec, changes in experiments:
            directory = self.train("phase5", spec, 0, 3000, name=name, **changes)
            self.evaluate(directory / "best.pt", directory / "evaluation", "4")
            self.write_report()

    def validate_seeds(self, selected):
        for spec in selected:
            for seed in self.args.seeds:
                directory = self.train("phase3", spec, seed, 10_000)
                self.evaluate(directory / "best.pt", directory / "evaluation", "4")
                self.write_report()

    def write_report(self):
        rows = []
        for summary in self.output.glob('phase[1235]/*/summary.json'):
            directory = summary.parent
            evaluation = directory / "evaluation" / "summary.json"
            if not evaluation.exists():
                continue
            train_summary = read_json(summary)
            eval_summary = read_json(evaluation)
            validation = self.validation(directory)
            p = 1 if "plain" in directory.name or "deep" in directory.name else 4
            rows.append({"phase": directory.parent.name, "run": directory.name,
                         "seed": int(directory.name.rsplit("seed", 1)[-1]),
                         "steps": train_summary["completed_steps"],
                         "parameters": train_summary["parameters"],
                         "train_flops_est": train_summary["training_flops_est"],
                         "tokens_per_second": train_summary["tokens_per_second"],
                         "peak_gpu_bytes": train_summary["peak_gpu_bytes"],
                         "validation_accuracy": validation["accuracy"],
                         "validation_loss": validation["loss"],
                         **{split: eval_summary["splits"][split][str(p)]["accuracy"]
                            for split in ("id", "near", "far", "extreme")}})
        rows.sort(key=lambda row: (row["phase"], row["run"]))
        (self.output / "pilot_metrics.json").write_text(json.dumps(rows, indent=2))
        lines = ["# Corrected-data pilot results", "", "Validation alone selects checkpoints and recurrent configurations.", "",
                 "| Phase | Run | Steps | Parameters | Validation | ID | Near | Far | Extreme | Training FLOPs est. |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f'| {r["phase"]} | {r["run"]} | {r["steps"]} | {r["parameters"]} | '
                         + " | ".join(f'{r[k]:.3f}' for k in ("validation_accuracy", "id", "near", "far", "extreme"))
                         + f' | {r["train_flops_est"]:.3e} |')
        lines += ["", "## Three-seed summaries", "",
                  "| Configuration | Seeds | ID mean ± SD | Near mean ± SD | Far mean ± SD | Extreme mean ± SD |",
                  "|---|---:|---:|---:|---:|---:|"]
        groups = {}
        for r in rows:
            if r["phase"] == "phase3":
                groups.setdefault(r["run"].rsplit("_seed", 1)[0], []).append(r)
        for name, group in sorted(groups.items()):
            if len(group) < 3:
                continue
            formatted = []
            for metric in ("id", "near", "far", "extreme"):
                values = [r[metric] for r in group]
                formatted.append(f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}")
            lines.append(f'| {name} | {len(group)} | ' + " | ".join(formatted) + " |")
        lines += ["", "## Test-time recurrence scaling", "",
                  "Every pass count uses the same saved examples for each model.", "",
                  "| Run | Passes | ID | Near | Far | Extreme |",
                  "|---|---:|---:|---:|---:|---:|"]
        for path in sorted(self.output.glob("phase4/*/summary.json")):
            result = read_json(path)
            for p in result["pass_counts"]:
                values = [result["splits"][split][str(p)]["accuracy"]
                          for split in ("id", "near", "far", "extreme")]
                lines.append(f'| {path.parent.name} | {p} | ' + " | ".join(f"{value:.3f}" for value in values) + " |")
        lines += ["", "## ID prediction transitions", "",
                  "| Run | Pass change | Correct→correct | Incorrect→correct | Correct→incorrect | Incorrect→incorrect | Correction rate | Regression rate |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for path in sorted(self.output.glob("phase4/*/summary.json")):
            transitions = read_json(path)["splits"]["id"]["transitions"]
            for pair, item in transitions.items():
                counts = item["counts"]
                correction = item["correction_rate"]
                regression = item["regression_rate"]
                correction_text = f"{correction:.3f}" if correction is not None else "N/A"
                regression_text = f"{regression:.3f}" if regression is not None else "N/A"
                lines.append(f'| {path.parent.name} | {pair} | {counts["correct_correct"]} | '
                             f'{counts["incorrect_correct"]} | {counts["correct_incorrect"]} | '
                             f'{counts["incorrect_incorrect"]} | {correction_text} | {regression_text} |')
        lines += ["", "## Plots and per-hop results", ""]
        for directory in sorted(self.output.glob("phase[1235]/*/evaluation")):
            if not (directory / "summary.json").exists():
                continue
            run = directory.parent
            relative = run.relative_to(self.output)
            lines.append(f'- {run.name}: [training loss]({relative}/training.png), '
                         f'[pass accuracy]({relative}/evaluation/accuracy.png), '
                         f'[ID accuracy by hop]({relative}/evaluation/id_hop_accuracy.png).')
        for directory in sorted(self.output.glob("phase4/*")):
            if (directory / "summary.json").exists():
                relative = directory.relative_to(self.output)
                lines.append(f'- {directory.name} pass scaling: [accuracy by hop]({relative}/id_hop_accuracy.png), '
                             f'[correction matrix]({relative}/id_correction_heatmap.png), '
                             f'[regression matrix]({relative}/id_regression_heatmap.png).')
        (self.output / "pilot_report.md").write_text("\n".join(lines) + "\n")

    def run(self):
        self.stage_one()
        self.stage_two()
        selected = self.select_recurrent()
        self.stage_three(selected)
        self.stage_four(selected)
        self.stage_five()
        self.validate_seeds(selected)
        self.write_report()
        self.log("pilot_complete", selected=[spec.name for spec in selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    Pilot(args).run()


if __name__ == "__main__":
    main()
