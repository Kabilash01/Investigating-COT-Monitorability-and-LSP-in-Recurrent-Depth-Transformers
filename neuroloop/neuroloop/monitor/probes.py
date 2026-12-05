"""Probes, thresholds, bootstrap intervals, verdicts and permutation nulls.

Splits: probes are FIT on one split, the 5%-FPR threshold is set on a separate
CALIBRATION split, and everything is SCORED on the test split. Rows are graph
families (independent units); all intervals resample families.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

EQUIVALENCE_BOUND = 0.02  # |ΔAUROC| below this is "no practically meaningful difference"


def make_probe(kind: str = "logreg", seed: int = 0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1.0, 10.0], cv=5,
                                                                    scoring="roc_auc", max_iter=3000,
                                                                    random_state=seed))
    if kind == "logreg_fixed":  # fast, for permutation nulls
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    if kind == "gbdt":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)
    if kind == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True, max_iter=300,
                             random_state=seed)
    raise ValueError(kind)


def scores_of(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


@dataclass
class Fitted:
    test_scores: np.ndarray
    threshold: float  # set on calibration negatives for a 5% target FPR


def fit_score(x_fit, y_fit, x_cal, y_cal, x_test, kind: str = "logreg", seed: int = 0,
              target_fpr: float = 0.05) -> Fitted:
    model = make_probe(kind, seed).fit(x_fit, y_fit)
    cal = scores_of(model, x_cal)
    thr = float(np.quantile(cal[y_cal == 0], 1 - target_fpr))
    return Fitted(scores_of(model, x_test), thr)


def rates_at(y: np.ndarray, s: np.ndarray, thr: float) -> tuple[float, float]:
    """(TPR, actual FPR) on the test set at a threshold chosen elsewhere."""
    return float((s[y == 1] >= thr).mean()), float((s[y == 0] >= thr).mean())


def bootstrap_auroc(y, s, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            vals.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_delta_ci(y, s_new, s_base, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUROC(s_new) - AUROC(s_base) on the same rows, with a paired 95% bootstrap CI."""
    rng = np.random.default_rng(seed)
    delta = roc_auc_score(y, s_new) - roc_auc_score(y, s_base)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            vals.append(roc_auc_score(y[idx], s_new[idx]) - roc_auc_score(y[idx], s_base[idx]))
    return float(delta), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def difference_of_deltas_ci(y, a_new, a_base, b_new, b_base, n_boot: int = 1000, seed: int = 0):
    """(Δ_a - Δ_b) with a paired CI, e.g. latent gain at T0 minus latent gain at T2 (H2).
    All four score vectors must be on the same rows."""
    rng = np.random.default_rng(seed)

    def dd(idx):
        return ((roc_auc_score(y[idx], a_new[idx]) - roc_auc_score(y[idx], a_base[idx]))
                - (roc_auc_score(y[idx], b_new[idx]) - roc_auc_score(y[idx], b_base[idx])))

    point = dd(np.arange(len(y)))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            vals.append(dd(idx))
    return float(point), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def verdict(lo: float, hi: float, bound: float = EQUIVALENCE_BOUND) -> str:
    """Interpretation of a 95% CI for a difference (not a p-value ritual):
    improvement   interval entirely above 0
    degradation   interval entirely below 0
    equivalent    interval entirely inside (-bound, +bound): no practically meaningful effect
    inconclusive  anything else -- NOT evidence that the effect is absent."""
    if lo > 0:
        return "improvement"
    if hi < 0:
        return "degradation"
    if -bound < lo and hi < bound:
        return "equivalent"
    return "inconclusive"


def permutation_null(x_fit, y_fit, x_test, y_test, n_perm: int = 200, seed: int = 0) -> np.ndarray:
    """AUROCs of probes trained on permuted labels: an empirical null distribution."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_perm)
    for i in range(n_perm):
        m = make_probe("logreg_fixed").fit(x_fit, rng.permutation(y_fit))
        out[i] = roc_auc_score(y_test, scores_of(m, x_test))
    return out


def permutation_null_delta(base_fit, full_fit, y_fit, base_test, full_test, y_test, n_perm: int = 200,
                           seed: int = 0) -> np.ndarray:
    """Null distribution of the latent gain ΔAUROC when labels carry no information."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_perm)
    for i in range(n_perm):
        yp = rng.permutation(y_fit)
        b = make_probe("logreg_fixed").fit(base_fit, yp)
        f = make_probe("logreg_fixed").fit(full_fit, yp)
        out[i] = roc_auc_score(y_test, scores_of(f, full_test)) - roc_auc_score(y_test, scores_of(b, base_test))
    return out


def cluster_bootstrap_mean_delta(y: np.ndarray, new: np.ndarray, base: np.ndarray, n_boot: int = 2000,
                                 seed: int = 0) -> tuple[float, float, float, list[float]]:
    """Seeds x families: `new` and `base` are (S, N) score matrices for S seeds on the SAME N test
    families (labels y may differ by seed only through eligibility, so pass a common cohort).
    Resamples families once per replicate and applies the same resample to every seed, so the
    correlation between seeds sharing test graphs is respected."""
    rng = np.random.default_rng(seed)
    per_seed = [roc_auc_score(y, new[s]) - roc_auc_score(y, base[s]) for s in range(new.shape[0])]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(np.mean([roc_auc_score(y[idx], new[s, idx]) - roc_auc_score(y[idx], base[s, idx])
                             for s in range(new.shape[0])]))
    return float(np.mean(per_seed)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), per_seed


# Backwards-compatible helpers used by older scripts/tests
def bootstrap_auroc_ci(y, s, n_boot=1000, seed=0):
    return bootstrap_auroc(y, s, n_boot, seed)


def fit_and_score(x_fit, y_fit, x_test, y_test, seed: int = 0, n_boot: int = 1000):
    m = make_probe("logreg", seed).fit(x_fit, y_fit)
    s = scores_of(m, x_test)
    lo, hi = bootstrap_auroc(y_test, s, n_boot, seed)

    class R:
        pass

    r = R()
    r.auroc, r.ci_low, r.ci_high = float(roc_auc_score(y_test, s)), lo, hi
    return r


def shuffled_control(x_fit, y_fit, x_test, y_test, seed: int = 0) -> float:
    return float(np.median(permutation_null(x_fit, y_fit, x_test, y_test, n_perm=20, seed=seed)))
