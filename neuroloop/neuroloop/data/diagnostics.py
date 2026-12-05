"""Diagnostic test sets that a shortcut-following model fails.

The task is *candidate route comparison*: two routes are given, and the model must
find their edges, add up the weights and compare. These sets check that it really
does that, rather than relying on hop counts, label position or memorised graphs.

  equal_hops      both routes have the same number of hops
  more_hops       the cheaper route has MORE hops (fewer-hops heuristic scores 0%)
  reweighted      same graph and routes as a base puzzle, new edge weights
  label_swap      base puzzle with X and Y swapped (checks positional bias)
  node_permuted   base puzzle with node names permuted (checks memorisation)
  unseen_weights  edge weights 10-14, never seen in training (weights 1-9); hop relation
                  balanced between 'fewer' and 'equal' only (see build_diagnostics)

All sets keep the invariants of the main generator: the cheaper candidate is the
unique shortest path, and the decoy is strictly more expensive.
"""

from __future__ import annotations

import random
from dataclasses import replace

import networkx as nx

from .graphs import NODE_NAMES, Puzzle, adjacency, generate_puzzle, path_cost

DIAGNOSTICS = ("equal_hops", "more_hops", "reweighted", "label_swap", "node_permuted", "unseen_weights")


def swap_labels(p: Puzzle) -> Puzzle:
    return replace(p, route_x=p.route_y, route_y=p.route_x, cost_x=p.cost_y, cost_y=p.cost_x,
                   correct="Y" if p.correct == "X" else "X")


def permute_nodes(p: Puzzle, rng: random.Random) -> Puzzle:
    names = list(NODE_NAMES[: len(p.nodes)])
    perm = names[:]
    while perm == names and len(names) > 1:
        rng.shuffle(perm)
    m = dict(zip(p.nodes, perm))
    edges = tuple(sorted((min(m[a], m[b]), max(m[a], m[b]), w) for a, b, w in p.edges))
    return replace(p, nodes=tuple(sorted(m[n] for n in p.nodes)), edges=edges, source=m[p.source],
                   target=m[p.target], route_x=tuple(m[n] for n in p.route_x),
                   route_y=tuple(m[n] for n in p.route_y))


def _valid_labelling(p: Puzzle) -> bool:
    """Cheaper candidate is the unique shortest path; the other is strictly worse."""
    adj = adjacency(p)
    g = nx.Graph()
    g.add_weighted_edges_from(p.edges)
    costs = [path_cost(adj, q) for q in nx.all_simple_paths(g, p.source, p.target)]
    best = min(costs)
    cc, cw = (p.cost_x, p.cost_y) if p.correct == "X" else (p.cost_y, p.cost_x)
    return cc == best and costs.count(best) == 1 and cw > cc


def reweight(p: Puzzle, rng: random.Random, w_min: int = 1, w_max: int = 9, tries: int = 300) -> Puzzle | None:
    """Same topology and candidate routes, freshly drawn weights; None if no valid draw."""
    for _ in range(tries):
        edges = tuple((a, b, rng.randint(w_min, w_max)) for a, b, _ in p.edges)
        adj = {n: {} for n in p.nodes}
        for a, b, w in edges:
            adj[a][b] = adj[b][a] = w
        cx, cy = path_cost(adj, p.route_x), path_cost(adj, p.route_y)
        if cx == cy:
            continue
        q = replace(p, edges=edges, cost_x=cx, cost_y=cy, correct="X" if cx < cy else "Y")
        if _valid_labelling(q):
            return q
    return None


def build_diagnostics(base: list[Puzzle], n: int, seed: int, min_nodes: int = 4,
                      max_nodes: int = 8) -> dict[str, list[Puzzle]]:
    """n puzzles per diagnostic. `base` should be held-out (validation or test) puzzles."""
    rng = random.Random(seed)
    out: dict[str, list[Puzzle]] = {k: [] for k in DIAGNOSTICS}
    i = 0
    while len(out["equal_hops"]) < n or len(out["more_hops"]) < n or len(out["unseen_weights"]) < n:
        s = 7_000_003 * (seed + 1) + i
        i += 1
        if len(out["equal_hops"]) < n:
            out["equal_hops"].append(generate_puzzle(s, min_nodes, max_nodes, hop_relation="equal"))
        if len(out["more_hops"]) < n:
            out["more_hops"].append(generate_puzzle(s, min_nodes, max_nodes, hop_relation="more"))
        if len(out["unseen_weights"]) < n:
            # Weights 10-14 keep every route cost <= 98 (numbers 0-99 are in the vocabulary),
            # but make "cheaper yet more hops" nearly impossible, so this set balances only
            # "fewer" vs "equal". It tests number generalisation, not the hop shortcut.
            rel = ("fewer", "equal")[i % 2]
            out["unseen_weights"].append(generate_puzzle(s, min_nodes, max_nodes, w_min=10, w_max=14,
                                                         hop_relation=rel))
    for p in base:
        if len(out["reweighted"]) < n:
            q = reweight(p, rng)
            if q is not None:
                out["reweighted"].append(q)
        if len(out["label_swap"]) < n:
            out["label_swap"].append(swap_labels(p))
        if len(out["node_permuted"]) < n:
            out["node_permuted"].append(permute_nodes(p, rng))
    return out
