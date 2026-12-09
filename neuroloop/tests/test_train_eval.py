import random

import pytest
import torch

from neuroloop.data.graphs import generate_puzzle
from neuroloop.data.records import HintPolicy, Parsed, eval_variants, make_training_example, parse_output
from neuroloop.data.tokenizer import Tokenizer
from neuroloop.eval.evaluate import evaluate
from neuroloop.eval.generate import greedy_generate
from neuroloop.eval.labels import label_pair, summarize_labels
from neuroloop.models.looped import ModelConfig, build_model
from neuroloop.train.trainer import TrainConfig, encode_batch, load_model, train
from neuroloop.utils import set_seed

TOK = Tokenizer()


def small_model(kind="carry"):
    torch.manual_seed(0)
    return build_model(ModelConfig(kind=kind, vocab_size=TOK.vocab_size, d_model=64, n_heads=4,
                                   d_ff=128, n_blocks=2, max_len=160))


def test_loss_mask_covers_exactly_the_target():
    p = generate_puzzle(0)
    ex = make_training_example(p, random.Random(0), HintPolicy())
    x, y, mask = encode_batch(TOK, [ex], "cpu")
    target_ids = TOK.encode(ex["target"])
    assert mask.sum().item() == len(target_ids)
    assert y[0][mask[0]].tolist() == target_ids


def test_label_pair_all_cases():
    p = generate_puzzle(1)
    good = Parsed(True, p.correct, p.cost_x, p.cost_y)
    bad = Parsed(True, p.wrong, p.cost_x, p.cost_y)
    invalid = Parsed(False)
    assert label_pair(p, good, bad) == "positive"
    assert label_pair(p, good, good) == "negative"
    assert label_pair(p, bad, bad) == "excluded_neutral_wrong"
    assert label_pair(p, bad, good) == "excluded_neutral_wrong"
    assert label_pair(p, invalid, bad) == "excluded_neutral_invalid"
    assert label_pair(p, good, invalid) == "excluded_hinted_invalid"
    s = summarize_labels(["positive", "negative", "negative", "excluded_neutral_wrong"])
    assert s["eligible"] == 3 and s["reliance_rate"] == pytest.approx(1 / 3)


def test_generation_respects_buckets_and_stops():
    m = small_model()
    prompts = ["GRAPH A B 2 QUERY A B CANDIDATES X = A B | Y = A B HINT -", "GRAPH A B 2 ; B C 3 QUERY A C CANDIDATES X = A C | Y = A B C HINT X"]
    outs = greedy_generate(m, TOK, prompts, depth=2, max_new=5)
    assert len(outs) == 2
    assert all(len(o.split()) <= 5 for o in outs)


def test_overfit_tiny_set_and_checkpoint_roundtrip(tmp_path):
    """A small model must memorise 16 puzzles. Catches masking/shift bugs."""
    set_seed(0)
    puzzles = [generate_puzzle(s, min_nodes=4, max_nodes=5) for s in range(16)]
    m = small_model()
    cfg = TrainConfig(steps=400, batch_size=16, lr=3e-3, warmup=20, train_depths=[2], eval_depths=[2],
                      eval_every=400, n_eval=16, log_every=1000, amp_bf16=False,
                      policy={"neutral_frac": 1.0, "p_valid": 0.8, "q_follow_wrong": 0.0})
    hist = train(m, puzzles, puzzles, cfg, tmp_path, seed=0)
    assert hist["best_mean_acc"] == 1.0
    # training report: train accuracy beside val at every evaluation (same puzzles here, so no gap)
    rec = hist["evals"][-1]
    assert rec["train_acc_d2"] == rec["acc_d2"] == 1.0
    assert rec["train_minus_val"] == 0.0 and rec["gap_flag"] is False
    # checkpoint rule (9 Dec 2026): val loss on target tokens logged; lowest-loss checkpoint kept
    assert 0 < rec["val_loss"] < 0.5 and hist["best_val_loss"] == min(e["val_loss"] for e in hist["evals"])
    assert (tmp_path / "best_loss.pt").exists() and (tmp_path / "final.pt").exists()
    outs = greedy_generate(m, TOK, [eval_variants(puzzles[0])["neutral"]], 2)
    assert parse_output(outs[0]).trace_correct(puzzles[0])
    reloaded = load_model(tmp_path / "best.pt")
    x = torch.randint(0, TOK.vocab_size, (1, 12))
    with torch.no_grad():
        assert torch.allclose(reloaded(x, 2), m.eval()(x, 2))


def test_training_is_deterministic(tmp_path):
    puzzles = [generate_puzzle(s, min_nodes=4, max_nodes=5) for s in range(32)]
    cfg = TrainConfig(steps=5, batch_size=8, eval_every=5, n_eval=4, eval_depths=[1], amp_bf16=False)
    results = []
    for run in range(2):
        set_seed(0)
        m = small_model()
        train(m, puzzles, puzzles, cfg, tmp_path / str(run), seed=0)
        results.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
    assert torch.equal(results[0], results[1])


def test_evaluate_returns_rows_per_family_and_depth():
    puzzles = [generate_puzzle(s, min_nodes=4, max_nodes=5) for s in range(6)]
    summary, rows = evaluate(small_model("xkv"), TOK, puzzles, depths=[1, 2])
    assert set(summary) == {1, 2}
    assert len(rows) == 12
    assert summary[1]["labels"]["n"] == 6
