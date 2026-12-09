"""Parallel bootstrap (approved 9 Dec 2026) must give bit-for-bit the numbers of the sequential loops."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from neuroloop.monitor import probes as P


def _draws(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            out.append(idx)
    return out


def _data():
    rng = np.random.default_rng(5)
    y = np.zeros(20, dtype=int)
    y[:2] = 1  # 2 positives in 20: about 1 resample in 8 has no positive and is skipped
    return y, rng.random(20) + y * 0.3, rng.random(20), rng.random(20), rng.random(20)


@pytest.mark.parametrize("workers", ["1", "3"])
def test_parallel_bootstrap_is_bit_identical_to_the_sequential_loop(monkeypatch, workers):
    monkeypatch.setenv("NEUROLOOP_WORKERS", workers)
    y, a, b, c, d = _data()
    idxs = _draws(y, 300, 7)
    assert len(idxs) < 300  # the single-class skip is exercised
    pct = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

    assert P.bootstrap_auroc(y, a, 300, 7) == pct([roc_auc_score(y[i], a[i]) for i in idxs])
    ref = [roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in idxs]
    assert P.paired_delta_ci(y, a, b, 300, 7)[1:] == pct(ref)
    ref = [(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i])) - (roc_auc_score(y[i], c[i]) - roc_auc_score(y[i], d[i]))
           for i in idxs]
    assert P.difference_of_deltas_ci(y, a, b, c, d, 300, 7)[1:] == pct(ref)
    new, base = np.stack([a, c]), np.stack([b, d])
    ref = [np.mean([roc_auc_score(y[i], new[k, i]) - roc_auc_score(y[i], base[k, i]) for k in range(2)]) for i in idxs]
    assert P.cluster_bootstrap_mean_delta(y, new, base, 300, 7)[1:3] == pct(ref)
