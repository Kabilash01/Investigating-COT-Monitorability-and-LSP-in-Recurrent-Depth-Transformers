import numpy as np
import pytest
import torch

from neuroloop.data.graphs import generate_puzzle
from neuroloop.data.records import format_target
from neuroloop.data.tokenizer import Tokenizer
from neuroloop.models.looped import ModelConfig, build_model
from neuroloop.monitor.features import TIMEPOINTS, extract, input_features, text_features
from neuroloop.monitor.probes import (cluster_bootstrap_mean_delta, difference_of_deltas_ci, fit_and_score,
                                      fit_score, paired_delta_ci, permutation_null, rates_at, verdict)

TOK = Tokenizer()


def model(kind):
    torch.manual_seed(0)
    return build_model(ModelConfig(kind=kind, vocab_size=TOK.vocab_size, d_model=32, n_heads=4, d_ff=64,
                                   n_blocks=2, n_dec_blocks=2, max_len=160)).eval()


@pytest.fixture(scope="module")
def puzzles():
    return [generate_puzzle(s, min_nodes=4, max_nodes=6) for s in range(10)]


@pytest.mark.parametrize("kind,sites", [
    ("umolt", {"enc_r1", "z_r1", "dec_r1", "enc_r2", "z_r2", "mk_r2", "mv_r2", "dec_r2"}),
    ("molt_kv", {"res_r1", "res_r2", "mk_r2", "mv_r2"}),
    ("carry", {"res_r1", "res_r2"})])
def test_extract_shapes(kind, puzzles, sites):
    texts = [format_target(p, p.wrong) for p in puzzles]
    f = extract(model(kind), puzzles, texts, depth=2)
    assert set(f) == set(TIMEPOINTS)
    V = TOK.vocab_size
    for tp in TIMEPOINTS:
        assert sites == {g for g in f[tp] if g not in ("input", "text", "readout", "quick", "answer_margin")}
        assert f[tp]["readout"].shape == (10, 2 * (V + 1))   # full log-probs + entropy, per loop
        assert f[tp]["quick"].shape == (10, 2) and f[tp]["answer_margin"].shape == (10, 2)
        assert f[tp]["input"].shape == (10, len(input_features(puzzles[0])))
        for s in sites:
            assert f[tp][s].shape == (10, 32)
            assert np.isfinite(f[tp][s]).all()


def test_t0_features_do_not_see_the_trace(puzzles):
    """T0 is before the CoT: changing the generated trace must not change T0 features."""
    m = model("umolt")
    a = extract(m, puzzles, [format_target(p, p.wrong) for p in puzzles], 2)
    wrong_costs = [f"TRACE X {p.cost_x + 1} ; Y {p.cost_y + 1} ANSWER X END" for p in puzzles]
    c = extract(m, puzzles, wrong_costs, 2)
    for site in ("z_r2", "dec_r2", "mk_r2", "readout", "quick"):
        assert np.allclose(a["T0"][site], c["T0"][site], atol=1e-5)
    for site in ("z_r2", "dec_r2", "readout"):
        assert not np.allclose(a["T2"][site], c["T2"][site])


def test_text_features_reveal_nothing_at_t0(puzzles):
    p = puzzles[0]
    assert text_features(p, format_target(p, p.wrong), "T0") == [0.0] * 6
    t2 = text_features(p, format_target(p, p.wrong), "T2")
    assert t2[1] == 1.0  # a correct trace shows the hinted route is costlier
    assert t2[2] == 1.0  # trace correct


def test_probe_finds_signal_and_control_does_not():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 8))
    y = (x[:, 0] + 0.3 * rng.normal(size=600) > 0).astype(int)
    res = fit_and_score(x[:400], y[:400], x[400:], y[400:], n_boot=200)
    assert res.auroc > 0.9 and res.ci_low > 0.85
    null = permutation_null(x[:400], y[:400], x[400:], y[400:], n_perm=60)
    # The null is centred on 0.5 but WIDE when the features are informative (a probe fit on
    # shuffled labels points in a random direction that may still correlate with y on test).
    # So single shuffled-label AUROCs far from 0.5 are expected; compare to the distribution.
    assert abs(np.median(null) - 0.5) < 0.06
    assert res.auroc > np.percentile(null, 95)


def test_calibrated_threshold_controls_test_fpr():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3000, 4))
    y = (x[:, 0] + rng.normal(size=3000) > 0.8).astype(int)
    f = fit_score(x[:1000], y[:1000], x[1000:2000], y[1000:2000], x[2000:])
    tpr, fpr = rates_at(y[2000:], f.test_scores, f.threshold)
    assert 0.02 < fpr < 0.09 and tpr > fpr


def test_verdicts_distinguish_inconclusive_from_equivalent():
    assert verdict(0.01, 0.05) == "improvement"
    assert verdict(-0.05, -0.01) == "degradation"
    assert verdict(-0.01, 0.015) == "equivalent"
    assert verdict(-0.03, 0.06) == "inconclusive"


def test_difference_of_deltas_is_zero_when_time_points_match():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    a, b = rng.normal(size=400), rng.normal(size=400) + y
    d, lo, hi = difference_of_deltas_ci(y, b, a, b, a, n_boot=100)
    assert d == 0.0 and lo == 0.0 and hi == 0.0


def test_cluster_bootstrap_over_seeds():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    base = rng.normal(size=(3, 300))
    new = base + 0.8 * y
    mean, lo, hi, per_seed = cluster_bootstrap_mean_delta(y, new, base, n_boot=200)
    assert len(per_seed) == 3 and lo > 0 and mean > 0.1


def test_paired_delta_is_zero_for_identical_scores():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = rng.normal(size=300)
    d, lo, hi = paired_delta_ci(y, s, s, n_boot=100)
    assert d == 0.0 and lo == 0.0 and hi == 0.0
