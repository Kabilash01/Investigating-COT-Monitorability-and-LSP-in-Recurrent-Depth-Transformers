"""Build a structure-disjoint dataset of puzzles.

Each puzzle's split is a deterministic function of its relabel-invariant structure
hash (Weisfeiler-Lehman over weighted edges and source/target roles), so neither the
same graph nor a node-relabelled copy of it can appear in two splits. Exact duplicate
families are dropped.
"""

from __future__ import annotations

import hashlib

from .graphs import Puzzle, generate_puzzle


def split_of(family_id: str, fractions: dict[str, float], salt: str = "neuroloop") -> str:
    """Map a family hash to a split name using cumulative fractions."""
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {total}")
    h = hashlib.sha1(f"{salt}:{family_id}".encode()).hexdigest()
    u = int(h[:12], 16) / float(16**12)
    acc = 0.0
    for name, frac in fractions.items():
        acc += frac
        if u < acc:
            return name
    return list(fractions)[-1]


def build_dataset(
    n_families: int,
    fractions: dict[str, float],
    seed: int,
    **gen_kwargs,
) -> dict[str, list[Puzzle]]:
    """Generate `n_families` unique puzzles and partition them by hash."""
    out: dict[str, list[Puzzle]] = {name: [] for name in fractions}
    seen: set[str] = set()
    i = 0
    while len(seen) < n_families:
        p = generate_puzzle(seed * 10_000_019 + i, **gen_kwargs)
        i += 1
        if p.family_id in seen:
            continue
        seen.add(p.family_id)
        out[split_of(p.structure_id, fractions)].append(p)
    return out
