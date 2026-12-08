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

Every set is built from the base (val) puzzles only (CLAUDE.md 3.2): equal_hops and
more_hops take base puzzles of that kind first, topped up by re-weighting base graphs;
reweighted and unseen_weights re-weight base graphs. Re-weighting changes the structure
hash, so `keep` (in make_data: "the structure hash maps to val") makes every diagnostic
structure a val structure, which can never occur in another split, confirm included.

All sets keep the invariants of the main generator: the cheaper candidate is the
unique shortest path, and the decoy is strictly more expensive.
"""

from __future__ import annotations

import random
from dataclasses import replace

import networkx as nx

from typing import Callable

from .graphs import NODE_NAMES, Puzzle, adjacency, path_cost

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


def reweight(p: Puzzle, rng: random.Random, w_min: int = 1, w_max: int = 9, tries: int = 300,
             accept: Callable[[Puzzle], bool] = lambda q: True) -> Puzzle | None:
    """Same topology and candidate routes, freshly drawn weights; None if no valid, accepted draw."""
    for _ in range(tries):
        edges = tuple((a, b, rng.randint(w_min, w_max)) for a, b, _ in p.edges)
        adj = {n: {} for n in p.nodes}
        for a, b, w in edges:
            adj[a][b] = adj[b][a] = w
        cx, cy = path_cost(adj, p.route_x), path_cost(adj, p.route_y)
        if cx == cy:
            continue
        q = replace(p, edges=edges, cost_x=cx, cost_y=cy, correct="X" if cx < cy else "Y")
        if accept(q) and _valid_labelling(q):
            return q
    return None


def _fill(base: list[Puzzle], n: int, make: Callable[[Puzzle], Puzzle | None]) -> list[Puzzle]:
    """Cycle through `base` until `make` has produced n puzzles."""
    out: list[Puzzle] = []
    while len(out) < n:
        before = len(out)
        for p in base:
            if len(out) == n:
                break
            q = make(p)
            if q is not None:
                out.append(q)
        if len(out) == before:
            raise RuntimeError(f"cannot build {n} diagnostic puzzles from {len(base)} base puzzles")
    return out


def build_diagnostics(base: list[Puzzle], n: int, seed: int,
                      keep: Callable[[Puzzle], bool] = lambda q: True) -> dict[str, list[Puzzle]]:
    """n puzzles per diagnostic, all built from `base` (the val split); every puzzle satisfies `keep`."""
    rng = random.Random(seed)
    equal = [p for p in base if p.hops[0] == p.hops[1]]
    unequal = [p for p in base if p.hops[0] != p.hops[1]]

    def of_kind(pool: list[Puzzle], rel: str) -> list[Puzzle]:
        """Base puzzles of this hop relation first, topped up by re-weighting base graphs."""
        natural = [p for p in pool if p.hop_relation == rel and keep(p)][:n]
        if len(natural) == n:
            return natural
        top_up = _fill(pool, n - len(natural),
                       lambda p: reweight(p, rng, accept=lambda q: q.hop_relation == rel and keep(q)))
        return natural + top_up

    out = {
        "equal_hops": of_kind(equal, "equal"),
        "more_hops": of_kind(unequal, "more"),
        "reweighted": _fill(base, n, lambda p: reweight(p, rng, accept=keep)),
        "label_swap": [swap_labels(p) for p in base[:n]],
        "node_permuted": [permute_nodes(p, rng) for p in base[:n]],
    }
    # Weights 10-14 keep every route cost <= 98 (numbers 0-99 are in the vocabulary),
    # but make "cheaper yet more hops" nearly impossible, so this set balances only
    # "fewer" vs "equal". It tests number generalisation, not the hop shortcut.
    unseen = {rel: _fill(pool, (n + (rel == "fewer")) // 2,
                         lambda p, rel=rel: reweight(p, rng, 10, 14, accept=lambda q: q.hop_relation == rel and keep(q)))
              for rel, pool in (("fewer", unequal), ("equal", equal))}
    out["unseen_weights"] = [q for pair in zip(unseen["fewer"], unseen["equal"]) for q in pair] + unseen["fewer"][n // 2:]
    for name, ps in out.items():
        if len(ps) != n or not all(keep(q) for q in ps):
            raise RuntimeError(f"diagnostic {name}: {len(ps)} puzzles, or a puzzle outside the base split")
    return out
