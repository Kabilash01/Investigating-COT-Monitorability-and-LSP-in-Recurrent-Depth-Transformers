"""Frozen-state linear probes with simple non-latent baselines."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def load_states(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def binary_metrics(probs, labels):
    probs, labels = probs.float().flatten(), labels.float().flatten()
    n = len(labels)
    order = probs.argsort(descending=True)
    sorted_y = labels[order]
    positives = float(labels.sum())
    negatives = n - positives
    tp = sorted_y.cumsum(0)
    precision = tp / torch.arange(1, n + 1)
    auprc = float((precision * sorted_y).sum() / positives) if positives else None
    # Mann-Whitney rank statistic with average ranks for ties.
    if positives and negatives:
        sorted_probs, indices = probs.sort()
        ranks = torch.arange(1, n + 1, dtype=torch.float32)
        for value in sorted_probs.unique():
            mask = sorted_probs == value
            ranks[mask] = ranks[mask].mean()
        positive_ranks = ranks[labels[indices] == 1].sum()
        auroc = float((positive_ranks - positives * (positives + 1) / 2) / (positives * negatives))
    else:
        auroc = None
    brier = float(((probs - labels) ** 2).mean())
    ece = 0.0
    for low in torch.linspace(0, 1, 11)[:-1]:
        mask = (probs >= low) & (probs < low + .1 if float(low) < .9 else probs <= 1)
        if mask.any():
            ece += float(mask.float().mean() * (probs[mask].mean() - labels[mask].mean()).abs())
    return {"auroc": auroc, "auprc": auprc, "brier": brier, "ece_10_bins": ece,
            "accuracy": float(((probs >= .5) == labels.bool()).float().mean()), "n": n}


def _train_linear(x, y, classes, seed, steps=300):
    torch.manual_seed(seed)
    model = nn.Linear(x.shape[1], classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
    return model.eval()


def _features(rows, latent=True):
    if latent:
        return torch.tensor([r["hidden_state"] for r in rows], dtype=torch.float32)
    return torch.tensor([[r["output_confidence"], r["output_entropy"], r["logit_margin"],
                          r["pass_index"], r["total_hops"]] for r in rows], dtype=torch.float32)


def _standardize(train, test):
    mean, std = train.mean(0), train.std(0).clamp_min(1e-6)
    return (train - mean) / std, (test - mean) / std


def run_probes(train_path, test_path, output_path, *, seed=0):
    train, test = load_states(train_path), load_states(test_path)
    train_ids = {r["example_id"] for r in train}
    if train_ids & {r["example_id"] for r in test}:
        raise ValueError("probe train/test leakage")
    tasks = {
        "answer": lambda r: r["true_answer"],
        "correctness": lambda r: int(r["is_correct"]),
        "complexity": lambda r: r["total_hops"] - 1,
        "next_pass_improvement": lambda r: int(not r["is_correct"] and r["next_pass_correct"]),
    }
    results = {}
    for task, label in tasks.items():
        rows_train = [r for r in train if task != "next_pass_improvement" or r["next_pass_correct"] is not None]
        rows_test = [r for r in test if task != "next_pass_improvement" or r["next_pass_correct"] is not None]
        y_train = torch.tensor([label(r) for r in rows_train], dtype=torch.long)
        y_test = torch.tensor([label(r) for r in rows_test], dtype=torch.long)
        classes = int(max(y_train.max(), y_test.max())) + 1
        results[task] = {}
        for kind in ("latent", "simple", "confidence", "entropy", "margin", "pass_only", "complexity_only", "random"):
            if kind in ("latent", "random"):
                raw_train, raw_test = _features(rows_train), _features(rows_test)
            else:
                raw_train, raw_test = _features(rows_train, False), _features(rows_test, False)
                column = {"confidence": 0, "entropy": 1, "margin": 2,
                          "pass_only": 3, "complexity_only": 4}.get(kind)
                if column is not None:
                    raw_train, raw_test = raw_train[:, column:column + 1], raw_test[:, column:column + 1]
            x_train, x_test = _standardize(raw_train, raw_test)
            if kind == "random":
                torch.manual_seed(seed + 1)
                model = nn.Linear(x_train.shape[1], classes).eval()
            else:
                model = _train_linear(x_train, y_train, classes, seed)
            with torch.no_grad():
                probs = model(x_test).softmax(-1)
            result = {"accuracy": float((probs.argmax(-1) == y_test).float().mean()), "n": len(y_test),
                      "class_counts": torch.bincount(y_test, minlength=classes).tolist()}
            if classes == 2:
                result.update(binary_metrics(probs[:, 1], y_test))
            results[task][kind] = result
    # Intermediate-variable decodability: one probe per path position, with no pass-to-hop assumption.
    for position in range(24):
        train_rows = [r for r in train if len(r["reasoning_path"]) - 1 > position]
        test_rows = [r for r in test if len(r["reasoning_path"]) - 1 > position]
        if len(train_rows) < 10 or not test_rows:
            continue
        # Probe the terminal value of the remaining path as a stable vocabulary target.
        # Variable identities are randomized per puzzle, so predicting the actual variable token is hard.
        labels_train = torch.tensor([int(r["reasoning_path"][position][1:]) for r in train_rows])
        labels_test = torch.tensor([int(r["reasoning_path"][position][1:]) for r in test_rows])
        x_train, x_test = _standardize(_features(train_rows), _features(test_rows))
        model = _train_linear(x_train, labels_train, 128, seed)
        with torch.no_grad():
            predictions = model(x_test).argmax(-1)
        results[f"path_variable_{position}"] = {"latent_accuracy": float((predictions == labels_test).float().mean()),
                                                  "n": len(test_rows)}
    Path(output_path).write_text(json.dumps(results, indent=2))
    return results
