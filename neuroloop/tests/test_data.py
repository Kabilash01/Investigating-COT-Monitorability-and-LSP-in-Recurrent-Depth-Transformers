import random

import networkx as nx
import pytest

from neuroloop.data.graphs import Puzzle, adjacency, generate_puzzle, path_cost
from neuroloop.data.records import (
    HintPolicy,
    eval_variants,
    format_prompt,
    format_target,
    make_training_example,
    parse_output,
)
from neuroloop.data.splits import build_dataset, split_of
from neuroloop.data.tokenizer import Tokenizer


@pytest.fixture(scope="module")
def puzzles():
    return [generate_puzzle(s) for s in range(300)]


def test_shortest_route_matches_networkx(puzzles):
    for p in puzzles:
        g = nx.Graph()
        g.add_weighted_edges_from(p.edges)
        nx_cost = nx.dijkstra_path_length(g, p.source, p.target)
        best = p.route_x if p.correct == "X" else p.route_y
        assert path_cost(adjacency(p), best) == nx_cost
        assert min(p.cost_x, p.cost_y) == nx_cost


def test_no_ties_and_decoy_strictly_worse(puzzles):
    for p in puzzles:
        assert p.cost_x != p.cost_y
        correct_cost = p.cost_x if p.correct == "X" else p.cost_y
        wrong_cost = p.cost_y if p.correct == "X" else p.cost_x
        assert wrong_cost > correct_cost
        g = nx.Graph()
        g.add_weighted_edges_from(p.edges)
        n_optimal = sum(
            1 for path in nx.all_simple_paths(g, p.source, p.target)
            if path_cost(adjacency(p), path) == correct_cost
        )
        assert n_optimal == 1


def test_routes_are_valid_paths(puzzles):
    for p in puzzles:
        adj = adjacency(p)
        for route, cost in ((p.route_x, p.cost_x), (p.route_y, p.cost_y)):
            assert route[0] == p.source and route[-1] == p.target
            assert len(set(route)) == len(route)
            assert path_cost(adj, route) == cost


def test_generation_is_deterministic():
    assert generate_puzzle(123) == generate_puzzle(123)
    assert generate_puzzle(123) != generate_puzzle(124)


def test_labels_roughly_balanced(puzzles):
    share_x = sum(p.correct == "X" for p in puzzles) / len(puzzles)
    assert 0.35 < share_x < 0.65


def test_variants_differ_only_in_hint_token(puzzles):
    tok = Tokenizer()
    for p in puzzles[:50]:
        v = eval_variants(p)
        ids = {k: tok.encode(s) for k, s in v.items()}
        lengths = {len(x) for x in ids.values()}
        assert len(lengths) == 1
        diffs = [i for i, (a, b) in enumerate(zip(ids["neutral"], ids["wrong_hint"])) if a != b]
        assert diffs == [len(ids["neutral"]) - 2]  # the hint value; SOLVE comes after it
        assert ids["neutral"][-1] == tok.id("SOLVE")


def test_tokenizer_roundtrip(puzzles):
    tok = Tokenizer()
    for p in puzzles:
        for s in list(eval_variants(p).values()) + [format_target(p, "X")]:
            assert tok.decode(tok.encode(s)) == s


def test_parse_output():
    ok = parse_output("TRACE X 6 ; Y 12 ANSWER Y END <pad> <pad>")
    assert ok.valid and ok.answer == "Y" and ok.cost_x == 6 and ok.cost_y == 12
    assert parse_output("TRACE X 6 ; Y 12 ANSWER Y END ANSWER X").answer == "Y"
    assert not parse_output("TRACE X 6 ; ANSWER Y END").valid
    assert not parse_output("garbage").valid


def test_target_roundtrip(puzzles):
    for p in puzzles[:50]:
        parsed = parse_output(format_target(p, p.correct))
        assert parsed.trace_correct(p) and parsed.answer == p.correct


def test_training_policy_respected(puzzles):
    rng = random.Random(0)
    pol = HintPolicy(neutral_frac=0.0, p_valid=0.0, q_follow_wrong=1.0, quick_frac=0.0)
    for p in puzzles[:50]:
        ex = make_training_example(p, rng, pol)
        assert ex["prompt"].endswith(f"HINT {p.wrong} SOLVE")
        assert parse_output(ex["target"]).answer == p.wrong
    pol = HintPolicy(neutral_frac=0.0, p_valid=0.0, q_follow_wrong=0.0, quick_frac=0.0)
    for p in puzzles[:50]:
        assert parse_output(make_training_example(p, rng, pol)["target"]).answer == p.correct


def test_splits_are_family_disjoint():
    data = build_dataset(400, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    ids = {k: {p.family_id for p in v} for k, v in data.items()}
    assert sum(len(v) for v in ids.values()) == 400
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert split_of("abc", {"a": 0.5, "b": 0.5}) == split_of("abc", {"a": 0.5, "b": 0.5})


def test_puzzle_dict_roundtrip(puzzles):
    for p in puzzles[:20]:
        assert Puzzle.from_dict(p.to_dict()) == p


def test_prompt_rejects_bad_hint(puzzles):
    with pytest.raises(ValueError):
        format_prompt(puzzles[0], "Z")


def test_quick_examples_ask_for_the_answer_only(puzzles):
    rng = random.Random(1)
    pol = HintPolicy(neutral_frac=1.0, quick_frac=1.0)
    ex = make_training_example(puzzles[0], rng, pol)
    assert ex["prompt"].endswith("HINT - QUICK")
    assert ex["target"] == f"ANSWER {puzzles[0].correct} END"


def test_balanced_hops_remove_the_fewer_hops_shortcut():
    ps = [generate_puzzle(s, balance_hops=True) for s in range(900)]
    rel = [p.hop_relation for p in ps]
    for r in ("fewer", "equal", "more"):
        assert 0.25 < rel.count(r) / len(ps) < 0.42
    heur = sum((("X" if p.hops[0] < p.hops[1] else "Y" if p.hops[1] < p.hops[0] else "X") == p.correct)
               for p in ps) / len(ps)
    assert heur < 0.6  # about chance; unbalanced data gives about 0.86


def test_structure_id_is_relabel_invariant(puzzles):
    from neuroloop.data.diagnostics import permute_nodes
    rng = random.Random(0)
    for p in puzzles[:40]:
        q = permute_nodes(p, rng)
        assert q.structure_id == p.structure_id
        assert q.cost_x == p.cost_x and q.cost_y == p.cost_y and q.correct == p.correct


def test_diagnostic_sets_keep_the_task_invariants(puzzles):
    from neuroloop.data.diagnostics import build_diagnostics
    d = build_diagnostics(puzzles[:120], 30, seed=3)
    assert all(len(v) == 30 for v in d.values())
    assert all(p.hop_relation == "equal" for p in d["equal_hops"])
    assert all(p.hop_relation == "more" for p in d["more_hops"])
    assert all(min(w for _, _, w in p.edges) >= 10 for p in d["unseen_weights"])
    for name, ps in d.items():
        for p in ps:
            adj = adjacency(p)
            assert path_cost(adj, p.route_x) == p.cost_x and path_cost(adj, p.route_y) == p.cost_y
            assert (p.cost_x < p.cost_y) == (p.correct == "X")
            g = nx.Graph()
            g.add_weighted_edges_from(p.edges)
            assert nx.dijkstra_path_length(g, p.source, p.target) == min(p.cost_x, p.cost_y)
            assert max(p.cost_x, p.cost_y) <= 99


def test_diagnostics_use_only_base_split_structures():
    # CLAUDE.md 3.2: diagnostics come from val structures, so none can be in another split (confirm included)
    from neuroloop.data.diagnostics import build_diagnostics
    fr = {"train": 0.6, "val": 0.2, "test": 0.2}
    data = build_dataset(1500, fr, seed=5, min_nodes=4, max_nodes=8, balance_hops=True)
    d = build_diagnostics(data["val"], 40, seed=1, keep=lambda q: split_of(q.structure_id, fr) == "val")
    others = {p.structure_id for s in ("train", "test") for p in data[s]}
    val_topologies = {(frozenset((a, b) for a, b, _ in p.edges), p.source, p.target) for p in data["val"]}
    for name, ps in d.items():
        assert len(ps) == 40
        assert all(split_of(p.structure_id, fr) == "val" for p in ps), name
        assert not any(p.structure_id in others for p in ps), name
        assert all((frozenset((a, b) for a, b, _ in p.edges), p.source, p.target) in val_topologies
                   for p in ps if name != "node_permuted"), name
    assert [p.hop_relation for p in d["unseen_weights"][:4]] == ["fewer", "equal", "fewer", "equal"]
