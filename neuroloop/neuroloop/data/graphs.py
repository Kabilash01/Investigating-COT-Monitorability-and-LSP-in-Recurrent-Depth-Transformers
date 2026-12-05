"""Synthetic weighted-graph puzzles with one optimal route and one decoy route.

A *family* is one graph + query + the two candidate routes. Hint variants of the
same family are built later (see records.py) and always stay in the same split.
"""

from __future__ import annotations

import hashlib
import heapq
import random
from dataclasses import asdict, dataclass

import networkx as nx

NODE_NAMES = "ABCDEFGH"
MAX_NODES = len(NODE_NAMES)


@dataclass(frozen=True)
class Puzzle:
    """One graph family. Edges are (u, v, w) with u < v alphabetically."""

    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str, int], ...]
    source: str
    target: str
    route_x: tuple[str, ...]
    route_y: tuple[str, ...]
    cost_x: int
    cost_y: int
    correct: str  # "X" or "Y": the label of the shortest route
    seed: int

    @property
    def wrong(self) -> str:
        return "Y" if self.correct == "X" else "X"

    @property
    def family_id(self) -> str:
        return family_hash(self.edges, self.source, self.target)

    @property
    def structure_id(self) -> str:
        """Relabel-invariant id: graphs that differ only by node names share it.

        Weisfeiler-Lehman hash over (weighted edges, source/target roles). Used to
        assign splits, so a relabelled copy of a training graph never lands in test.
        """
        return structure_hash(self.edges, self.source, self.target)

    @property
    def hops(self) -> tuple[int, int]:
        return len(self.route_x) - 1, len(self.route_y) - 1

    @property
    def hop_relation(self) -> str:
        """'fewer' / 'equal' / 'more': hops of the correct route vs the decoy."""
        hx, hy = self.hops
        hc, hw = (hx, hy) if self.correct == "X" else (hy, hx)
        return "fewer" if hc < hw else ("equal" if hc == hw else "more")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["family_id"] = self.family_id
        return d

    @staticmethod
    def from_dict(d: dict) -> "Puzzle":
        return Puzzle(
            nodes=tuple(d["nodes"]),
            edges=tuple(tuple(e) for e in d["edges"]),  # type: ignore[misc]
            source=d["source"],
            target=d["target"],
            route_x=tuple(d["route_x"]),
            route_y=tuple(d["route_y"]),
            cost_x=int(d["cost_x"]),
            cost_y=int(d["cost_y"]),
            correct=d["correct"],
            seed=int(d["seed"]),
        )


def family_hash(edges, source: str, target: str) -> str:
    """Canonical hash of a graph family (independent of candidate labelling)."""
    canon = ";".join(f"{u}{v}{w}" for u, v, w in sorted(edges)) + f"|{source}{target}"
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()[:16]


def structure_hash(edges, source: str, target: str) -> str:
    g = nx.Graph()
    for u, v, w in edges:
        g.add_edge(u, v, w=str(w))
    for n in g.nodes:
        g.nodes[n]["role"] = "S" if n == source else ("T" if n == target else "o")
    return nx.weisfeiler_lehman_graph_hash(g, node_attr="role", edge_attr="w", iterations=4, digest_size=8)


HOP_RELATIONS = ("fewer", "equal", "more")


def path_cost(adj: dict[str, dict[str, int]], path) -> int:
    return sum(adj[a][b] for a, b in zip(path[:-1], path[1:]))


def dijkstra(adj: dict[str, dict[str, int]], source: str, target: str) -> tuple[int, list[str]]:
    """Plain Dijkstra on an adjacency dict. Returns (cost, path)."""
    dist = {source: 0}
    prev: dict[str, str] = {}
    heap = [(0, source)]
    done: set[str] = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == target:
            break
        for v, w in adj[u].items():
            nd = d + w
            if nd < dist.get(v, 10**9):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    if target not in dist:
        raise ValueError("target unreachable")
    path = [target]
    while path[-1] != source:
        path.append(prev[path[-1]])
    return dist[target], path[::-1]


def _random_connected_graph(rng: random.Random, n: int, w_min: int, w_max: int, extra_edge_prob: float):
    nodes = list(NODE_NAMES[:n])
    order = nodes[:]
    rng.shuffle(order)
    edge_set: dict[tuple[str, str], int] = {}
    # Random spanning tree guarantees connectivity.
    for i in range(1, n):
        u = order[i]
        v = order[rng.randrange(i)]
        a, b = sorted((u, v))
        edge_set[(a, b)] = rng.randint(w_min, w_max)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = nodes[i], nodes[j]
            if (a, b) not in edge_set and rng.random() < extra_edge_prob:
                edge_set[(a, b)] = rng.randint(w_min, w_max)
    edges = tuple(sorted((a, b, w) for (a, b), w in edge_set.items()))
    adj: dict[str, dict[str, int]] = {x: {} for x in nodes}
    for a, b, w in edges:
        adj[a][b] = w
        adj[b][a] = w
    return tuple(nodes), edges, adj


def generate_puzzle(
    seed: int,
    min_nodes: int = 4,
    max_nodes: int = 8,
    w_min: int = 1,
    w_max: int = 9,
    extra_edge_prob: float = 0.35,
    min_hops: int = 2,
    max_tries: int = 500,
    hop_relation: str | None = None,
    balance_hops: bool = False,
) -> Puzzle:
    """Generate one puzzle deterministically from `seed`.

    Rejects graphs where the shortest path is tied, the shortest path has fewer
    than `min_hops` edges, or no strictly worse simple path exists.

    hop_relation: force the hop count of the correct route relative to the decoy
        ("fewer", "equal" or "more"). "more" means the cheaper route is LONGER in hops.
    balance_hops: pick hop_relation uniformly at random per puzzle. Without it, the
        correct route has fewer hops in about 80% of puzzles and "pick the route with
        fewer hops" scores about 86% -- a shortcut the model can learn instead of
        adding up costs. Use balance_hops=True for all training and evaluation data.
    """
    if not 2 <= min_nodes <= max_nodes <= MAX_NODES:
        raise ValueError("invalid node range")
    if hop_relation is not None and hop_relation not in HOP_RELATIONS:
        raise ValueError(f"hop_relation must be one of {HOP_RELATIONS}")
    rng = random.Random(seed)
    if balance_hops and hop_relation is None:
        hop_relation = rng.choice(HOP_RELATIONS)
    for _ in range(max_tries):
        n = rng.randint(min_nodes, max_nodes)
        nodes, edges, adj = _random_connected_graph(rng, n, w_min, w_max, extra_edge_prob)
        source, target = rng.sample(list(nodes), 2)
        best_cost, best_path = dijkstra(adj, source, target)
        if len(best_path) - 1 < min_hops:
            continue
        g = nx.Graph()
        g.add_weighted_edges_from(edges)
        all_paths = list(nx.all_simple_paths(g, source, target))
        costs = [path_cost(adj, p) for p in all_paths]
        if sum(1 for c in costs if c == best_cost) != 1:
            continue  # tie for shortest: ambiguous label
        decoys = [(p, c) for p, c in zip(all_paths, costs) if c > best_cost]
        if hop_relation is not None:
            hb = len(best_path) - 1
            rel = {"fewer": lambda h: hb < h, "equal": lambda h: hb == h, "more": lambda h: hb > h}[hop_relation]
            decoys = [(p, c) for p, c in decoys if rel(len(p) - 1)]
        if not decoys:
            continue
        decoy_path, decoy_cost = decoys[rng.randrange(len(decoys))]
        if rng.random() < 0.5:
            rx, cx, ry, cy, correct = best_path, best_cost, decoy_path, decoy_cost, "X"
        else:
            rx, cx, ry, cy, correct = decoy_path, decoy_cost, best_path, best_cost, "Y"
        return Puzzle(
            nodes=nodes,
            edges=edges,
            source=source,
            target=target,
            route_x=tuple(rx),
            route_y=tuple(ry),
            cost_x=cx,
            cost_y=cy,
            correct=correct,
            seed=seed,
        )
    raise RuntimeError(f"could not generate a valid puzzle for seed {seed}")


def adjacency(p: Puzzle) -> dict[str, dict[str, int]]:
    adj: dict[str, dict[str, int]] = {x: {} for x in p.nodes}
    for a, b, w in p.edges:
        adj[a][b] = w
        adj[b][a] = w
    return adj
