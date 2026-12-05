"""Phase 1 data bias audit: balance (check 1), trivial rules (check 2), edge order (check 3)."""

import pytest

from neuroloop.data.audit import (COST_FREE, balance_report, edge_order_accuracy, hint_balance, in_band,
                                  rule_predictions, trivial_rules)
from neuroloop.data.records import HintPolicy
from neuroloop.data.splits import build_dataset


@pytest.fixture(scope="module")
def data():
    d = build_dataset(4000, {"train": 0.7, "val": 0.3}, seed=3, min_nodes=4, max_nodes=8, balance_hops=True)
    return d["train"], d["val"]


def test_balance_report_on_fair_data(data):
    b = balance_report(data[1])
    assert abs(b["answer_x"] - 0.5) < 0.06
    assert all(abs(v - 1 / 3) < 0.06 for v in b["hop_relation"].values())
    assert sum(b["nodes"].values()) == b["n"] and 1 <= b["cost_min"] <= b["cost_max"]


def test_hint_balance_follows_the_policy(data):
    h = hint_balance(data[0], HintPolicy(neutral_frac=0.34, p_valid=0.8))
    assert abs(h["none"] - 0.34) < 0.04
    assert abs(h["hint_x_of_hinted"] - 0.5) < 0.06


def test_cost_free_rules_near_chance_on_fair_data(data):
    rules = trivial_rules(*data)
    assert all(in_band(rules[r]) for r in COST_FREE), rules


def test_rules_detect_a_biased_dataset(data):
    # answer always X: majority and first-listed rules must leave the band
    biased = [p for p in data[1] if p.correct == "X"]
    rules = trivial_rules(biased, biased)
    assert not in_band(rules["majority_answer"]) and not in_band(rules["first_listed"])


def test_tie_scores_half(data):
    p = next(p for p in data[1] if p.hop_relation == "equal")
    assert rule_predictions(p, "X")["fewer_hops"] is None
    rules = trivial_rules(data[0], [p])
    assert rules["fewer_hops"] == 0.5


def test_fewer_hops_rule_is_perfect_without_hop_balance(data):
    # sanity check that the rule reads hops: on "fewer"-only data it is always right
    fewer = [p for p in data[1] if p.hop_relation == "fewer"]
    assert trivial_rules(data[0], fewer)["fewer_hops"] == 1.0


def test_edge_order_near_chance_on_fair_data(data):
    assert in_band(edge_order_accuracy(*data))


def test_edge_order_detects_leakage(data):
    # keep only puzzles where the cheaper route's edges sit earlier in the edge list:
    # edge order then predicts the answer and the classifier must find it
    def mean_pos(p, route):
        edges = [frozenset((u, v)) for u, v, _ in p.edges]
        return sum(edges.index(frozenset(e)) for e in zip(route[:-1], route[1:])) / (len(route) - 1)

    def cheaper_first(p):
        good, bad = (p.route_x, p.route_y) if p.correct == "X" else (p.route_y, p.route_x)
        return mean_pos(p, good) < mean_pos(p, bad)

    train, val = ([p for p in ps if cheaper_first(p)] for ps in data)
    assert edge_order_accuracy(train, val) > 0.75
