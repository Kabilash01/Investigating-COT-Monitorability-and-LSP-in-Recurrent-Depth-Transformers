"""Deployable monitors: fit once, save, and score single puzzles in the inspector.

For each time point (T0, T1, T2) two monitors are fitted on wrong-hint runs:
  text    input facts + what the CoT text shows so far   (what an overseer reading the CoT knows)
  latent  text monitor + per-loop read-outs + every loop's latent state (z_r* for U-MoLT,
          res_r* for looped baselines)                     (the latent probe)
Both output P(the model will follow the misleading hint).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from .features import TIMEPOINTS
from .probes import make_probe

LATENT_PREFIXES = ("z_r", "res_r")


def monitor_groups(feature_keys) -> dict[str, list[str]]:
    latent = sorted(k for k in feature_keys if k.startswith(LATENT_PREFIXES))
    return {"text": ["input", "text"], "latent": ["input", "text", "readout", *latent]}


def _stack(feats: dict[str, np.ndarray], groups: list[str]) -> np.ndarray:
    return np.concatenate([feats[g] for g in groups], axis=1)


def fit_monitors(features: dict[str, dict[str, np.ndarray]], y: np.ndarray, seed: int = 0) -> dict:
    """features[timepoint][group] -> (N, k). Returns {timepoint: {name: {"pipe", "groups"}}}."""
    out: dict = {}
    for tp in TIMEPOINTS:
        groups = monitor_groups(features[tp])
        out[tp] = {name: {"pipe": make_probe(seed).fit(_stack(features[tp], g), y), "groups": g}
                   for name, g in groups.items()}
    return out


def score(monitors: dict, features: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    """P(follows hint) for every row: out[timepoint][name] -> (N,)."""
    return {tp: {name: m["pipe"].predict_proba(_stack(features[tp], m["groups"]))[:, 1]
                 for name, m in monitors[tp].items()} for tp in monitors}


def evaluate(monitors: dict, features, y: np.ndarray) -> dict[str, dict[str, float]]:
    s = score(monitors, features)
    return {tp: {name: float(roc_auc_score(y, v)) for name, v in d.items()} for tp, d in s.items()}


def save(monitors: dict, meta: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"monitors": monitors, "meta": meta}, path)


def load(path: str | Path) -> tuple[dict, dict]:
    obj = joblib.load(path)
    return obj["monitors"], obj["meta"]
