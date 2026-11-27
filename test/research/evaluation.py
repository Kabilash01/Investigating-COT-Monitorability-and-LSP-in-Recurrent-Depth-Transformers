"""Paired, query-level recurrent-depth evaluation and transition summaries."""
from __future__ import annotations

import json
import hashlib
import os
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from .data import Tokenizer, collate, load_split
from .training import estimate_forward_flops

PASS_COUNTS = [1, 2, 3, 4, 6, 8, 12, 16]


def _evaluation_signature(model, pass_counts, split_paths, batch_size, collect_states):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return {"model_sha256": digest.hexdigest(), "pass_counts": list(pass_counts),
            "batch_size": batch_size, "collect_states": collect_states,
            "split_paths": {name: str(Path(path).resolve()) for name, path in split_paths.items()}}


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _safe_mean(values):
    return statistics.mean(values) if values else None


def summarize(records, pass_counts):
    by_hop = defaultdict(list)
    for row in records:
        by_hop[row["total_hops"]].append(row)
    accuracy = {str(h): {str(p): _safe_mean([float(r["passes"][str(p)]["correct"]) for r in rows])
                         for p in pass_counts} for h, rows in sorted(by_hop.items())}
    transitions = {}
    for left, right in zip(pass_counts[:-1], pass_counts[1:]):
        counts = {"correct_correct": 0, "incorrect_correct": 0,
                  "correct_incorrect": 0, "incorrect_incorrect": 0}
        by_complexity = defaultdict(lambda: dict.fromkeys(counts, 0))
        for r in records:
            a, b = r["passes"][str(left)]["correct"], r["passes"][str(right)]["correct"]
            key = ("correct" if a else "incorrect") + "_" + ("correct" if b else "incorrect")
            counts[key] += 1
            by_complexity[str(r["total_hops"])][key] += 1
        n_wrong = counts["incorrect_correct"] + counts["incorrect_incorrect"]
        n_right = counts["correct_correct"] + counts["correct_incorrect"]
        transitions[f"{left}->{right}"] = {"counts": counts,
            "correction_rate": counts["incorrect_correct"] / n_wrong if n_wrong else None,
            "regression_rate": counts["correct_incorrect"] / n_right if n_right else None,
            "by_hop": dict(by_complexity)}
    first_correct, stable_correct, consistency = [], [], []
    for r in records:
        flags = [r["passes"][str(p)]["correct"] for p in pass_counts]
        predictions = [r["passes"][str(p)]["prediction"] for p in pass_counts]
        first_correct.append(next((p for p, good in zip(pass_counts, flags) if good), None))
        stable_correct.append(next((pass_counts[i] for i in range(len(flags)) if all(flags[i:])), None))
        consistency.append(len(set(predictions)) == 1)
        r["first_correct_pass"] = first_correct[-1]
        r["stable_correct_pass"] = stable_correct[-1]
        r["answer_consistent"] = consistency[-1]
    metrics = {"accuracy_by_hop": accuracy, "transitions": transitions,
               "first_correct_distribution": {str(p): first_correct.count(p) for p in [None] + pass_counts},
               "stable_correct_distribution": {str(p): stable_correct.count(p) for p in [None] + pass_counts},
               "answer_consistency": _safe_mean(consistency), "queries": len(records)}
    gate_by_hop = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in records:
        for key, stats in row.get("gate_statistics", {}).items():
            for stat, value in stats.items():
                gate_by_hop[str(row["total_hops"])][key][stat].append(value)
    if gate_by_hop:
        metrics["gate_distribution_by_hop_layer_and_pass"] = {
            hop: {key: {stat: _safe_mean(values) for stat, values in per_stat.items()}
                  for key, per_stat in per_pass.items()}
            for hop, per_pass in gate_by_hop.items()}
    for p in pass_counts:
        rows = [r["passes"][str(p)] for r in records]
        metrics[str(p)] = {"accuracy": _safe_mean([r["correct"] for r in rows]),
                           "entropy": _safe_mean([r["entropy"] for r in rows]),
                           "confidence_margin": _safe_mean([r["margin"] for r in rows])}
    return metrics


@torch.no_grad()
def evaluate(model, split_paths: dict[str, str | Path], output_dir: str | Path, *,
             pass_counts=PASS_COUNTS, batch_size=16, device=None, collect_states=False, resume=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    tokenizer = Tokenizer()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pass_counts = sorted(set(pass_counts))
    if not pass_counts or min(pass_counts) < 1:
        raise ValueError("pass_counts must contain positive integers")
    signature = _evaluation_signature(model, pass_counts, split_paths, batch_size, collect_states)
    config_path = output_dir / "evaluation_config.json"
    if config_path.exists():
        if not resume:
            raise FileExistsError(config_path)
        if json.loads(config_path.read_text()) != signature:
            raise ValueError("evaluation resume configuration or model mismatch")
    elif any(output_dir.iterdir()):
        raise FileExistsError(f"nonempty evaluation directory: {output_dir}")
    else:
        config_path.write_text(json.dumps(signature, indent=2))
    if (output_dir / "summary.json").exists():
        if resume:
            return json.loads((output_dir / "summary.json").read_text())
        raise FileExistsError(output_dir / "summary.json")
    max_passes = max(pass_counts)
    summary = {"parameters": model.parameter_count(), "pass_counts": pass_counts,
               "splits": {}, "estimated_flops_note": "Analytic estimate; includes attention, MLP and decoder; not exact hardware FLOPs."}
    for split, path in split_paths.items():
            metrics_path = output_dir / f"{split}_metrics.json"
            query_path = output_dir / f"{split}_queries.jsonl"
            if resume and metrics_path.exists() and query_path.exists():
                summary["splits"][split] = json.loads(metrics_path.read_text())
                continue
            state_file = (output_dir / f"{split}_states.jsonl").open("w") if collect_states else None
            try:
                metrics = _evaluate_split(model, split, path, pass_counts, max_passes, batch_size,
                                          device, tokenizer, output_dir, state_file)
                summary["splits"][split] = metrics
            finally:
                if state_file is not None:
                    state_file.close()
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_accuracy(summary, output_dir / "accuracy.png")
    return summary


@torch.no_grad()
def _evaluate_split(model, split, path, pass_counts, max_passes, batch_size,
                    device, tokenizer, output_dir, state_file):
    puzzles = load_split(path)
    records = []
    if not puzzles:
        raise ValueError(f"empty evaluation split: {path}")
    sample_x, _ = collate(puzzles[:min(batch_size, len(puzzles))], tokenizer, device)
    sample_queries = sum(len(p.queries) for p in puzzles[:min(batch_size, len(puzzles))])
    latency_by_pass = {}
    for p in pass_counts:
        _sync(device)
        begin = time.perf_counter()
        model(sample_x, passes=p)
        _sync(device)
        latency_by_pass[str(p)] = 1000 * (time.perf_counter() - begin) / sample_queries
    _sync(device)
    start_time = time.perf_counter()
    flop_estimate = 0.0
    model_seconds = 0.0
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for offset in range(0, len(puzzles), batch_size):
        batch = puzzles[offset:offset + batch_size]
        x, _ = collate(batch, tokenizer, device)
        _sync(device)
        model_start = time.perf_counter()
        output = model(x, passes=max_passes, return_intermediate_logits=True,
                       return_hidden_states=True, return_gate_values=True,
                       detach_hidden_states=True)
        _sync(device)
        model_seconds += time.perf_counter() - model_start
        logits = output["intermediate_logits"]
        states = output["hidden_states"]
        flop_estimate += estimate_forward_flops(model, len(batch), x.shape[1], max_passes, decodes=max_passes)
        for i, puzzle in enumerate(batch):
            for q in puzzle.queries:
                pos, answer = q["query_token_position"], q["answer"]
                entry = {"example_id": puzzle.example_id, "query_token_position": pos,
                         "query": q["query"], "true_answer": answer, "total_hops": q["total_hops"],
                         "reasoning_path": q["reasoning_path"], "structure": puzzle.structure,
                         "passes": {}}
                if output["gate_values"]:
                    entry["gate_statistics"] = {}
                    for g in output["gate_values"]:
                        values = g["values"][i, pos].float()
                        entry["gate_statistics"][f'{g["layer_index"]}:{g["pass_index"]}'] = {
                            "mean": float(values.mean()), "q25": float(values.quantile(.25)),
                            "median": float(values.median()), "q75": float(values.quantile(.75))}
                prev_state = None
                for p in range(1, max_passes + 1):
                    score = logits[p - 1][i, pos].float()
                    probs = score.softmax(-1)
                    top = torch.topk(probs, 2)
                    pred_token = int(top.indices[0])
                    pred = tokenizer.tokens[pred_token]
                    predicted_answer = int(pred[1:]) if pred.startswith("n") and pred[1:].isdigit() else None
                    state = states[p - 1][i, pos].float()
                    norm = float(state.norm())
                    update = float((state - prev_state).norm()) if prev_state is not None else None
                    cosine = float(torch.nn.functional.cosine_similarity(state, prev_state, dim=0)) if prev_state is not None else None
                    item = {"prediction": predicted_answer, "correct": predicted_answer == answer,
                            "entropy": float(-(probs * probs.clamp_min(1e-12).log()).sum()),
                            "margin": float(top.values[0] - top.values[1]),
                            "confidence": float(top.values[0]), "state_norm": norm,
                            "hidden_update_magnitude": update, "hidden_cosine_similarity": cosine}
                    if p in pass_counts:
                        entry["passes"][str(p)] = item
                    if state_file is not None:
                        state_file.write(json.dumps({"example_id": puzzle.example_id,
                            "query_token_position": pos, "pass_index": p,
                            "hidden_state": state.cpu().tolist(), "predicted_answer": predicted_answer,
                            "true_answer": answer, "is_correct": item["correct"],
                            "total_hops": q["total_hops"], "reasoning_path": q["reasoning_path"],
                            "output_entropy": item["entropy"],
                            "output_confidence": item["confidence"], "logit_margin": item["margin"],
                            "next_pass_correct": None if p == max_passes else
                                int(logits[p][i, pos].argmax()) == tokenizer.value_ids[answer]}) + "\n")
                    prev_state = state
                records.append(entry)
    _sync(device)
    elapsed = time.perf_counter() - start_time
    metrics = summarize(records, pass_counts)
    metrics.update({"model_inference_seconds": model_seconds,
                    "evaluation_wall_seconds": elapsed,
                    "model_latency_ms_per_query": 1000 * model_seconds / max(len(records), 1),
                    "sample_batch_latency_ms_per_query_by_pass": latency_by_pass,
                    "peak_gpu_bytes": torch.cuda.max_memory_allocated() if str(device).startswith("cuda") else None,
                    "estimated_forward_flops_by_pass": {
                        str(p): sum(estimate_forward_flops(model, len(puzzles[offset:offset + batch_size]),
                                                            max(len(row.tokens) for row in puzzles[offset:offset + batch_size]), p)
                                    for offset in range(0, len(puzzles), batch_size))
                        for p in pass_counts},
                    "estimated_forward_flops": flop_estimate,
                    "path": str(path)})
    if state_file is not None:
        state_file.flush()
        os.fsync(state_file.fileno())
    (output_dir / f"{split}_queries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (output_dir / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_hop_accuracy(metrics, pass_counts, output_dir / f"{split}_hop_accuracy.png")
    plot_transition_heatmaps(metrics, output_dir, split)
    return metrics


def plot_accuracy(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for split, metrics in summary["splits"].items():
        passes = summary["pass_counts"]
        ax.plot(passes, [metrics[str(p)]["accuracy"] for p in passes], marker="o", label=split)
    ax.set(xlabel="Recurrent passes", ylabel="Exact accuracy", ylim=(0, 1), title="Same examples at every pass count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_hop_accuracy(metrics, pass_counts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for hop, values in metrics["accuracy_by_hop"].items():
        ax.plot(pass_counts, [values[str(p)] for p in pass_counts], marker=".", label=f"{hop} hops")
    ax.set(xlabel="Recurrent passes", ylabel="Exact accuracy", ylim=(0, 1),
           title="Accuracy by target reasoning length")
    ax.legend(ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_transition_heatmaps(metrics, output_dir, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hops = sorted(int(h) for h in metrics["accuracy_by_hop"])
    pairs = list(metrics["transitions"])
    if not pairs:
        return
    for kind, numerator, denominator in (
        ("correction", "incorrect_correct", "incorrect_incorrect"),
        ("regression", "correct_incorrect", "correct_correct"),
    ):
        values = []
        for hop in hops:
            row = []
            for pair in pairs:
                counts = metrics["transitions"][pair]["by_hop"].get(str(hop), {})
                n = counts.get(numerator, 0)
                d = n + counts.get(denominator, 0)
                row.append(n / d if d else float("nan"))
            values.append(row)
        fig, ax = plt.subplots(figsize=(max(6, len(pairs)), max(3, len(hops) * .3)))
        im = ax.imshow(values, vmin=0, vmax=1, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(pairs)), pairs, rotation=45, ha="right")
        ax.set_yticks(range(len(hops)), hops)
        ax.set(xlabel="Pass transition", ylabel="Target hops", title=f"{kind.title()} rate by hop")
        fig.colorbar(im, ax=ax, label="Rate")
        fig.tight_layout()
        fig.savefig(output_dir / f"{split}_{kind}_heatmap.png")
        plt.close(fig)


def aggregate_seeds(summaries: list[dict]):
    result = {}
    for split in summaries[0]["splits"]:
        result[split] = {}
        for p in summaries[0]["pass_counts"]:
            values = [s["splits"][split][str(p)]["accuracy"] for s in summaries]
            result[split][str(p)] = {"mean": statistics.mean(values),
                                     "std": statistics.stdev(values) if len(values) > 1 else None,
                                     "seeds": len(values)}
    return result
