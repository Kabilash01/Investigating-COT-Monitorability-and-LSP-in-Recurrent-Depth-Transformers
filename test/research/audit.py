"""Full-corpus graph and split-integrity audit."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .data import Puzzle, SPLITS, puzzle_fingerprint, validate_puzzle


def _max_depth(assignments):
    cache = {}

    def depth(name):
        if name not in cache:
            source = assignments[name]
            cache[name] = 1 if isinstance(source, int) else 1 + depth(source)
        return cache[name]

    return max(depth(name) for name in assignments)


def audit_data(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    seen = set()
    report = {"regime": manifest["regime"], "per_hop": manifest["per_hop"],
              "splits": {}, "duplicate_puzzles": 0}
    for split, (lo, hi) in SPLITS.items():
        path = directory / f"{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["files"][split]["sha256"]:
            raise ValueError(f"hash mismatch: {path}")
        hops, structures = Counter(), Counter()
        assignment_counts, token_lengths, graph_depths = set(), set(), set()
        puzzles = 0
        single_query = True
        plurality_success_sum = 0.0
        query_count = 0
        with path.open() as stream:
            for line in stream:
                puzzle = Puzzle(**json.loads(line))
                validate_puzzle(puzzle)
                fingerprint = puzzle_fingerprint(puzzle)
                if fingerprint in seen:
                    report["duplicate_puzzles"] += 1
                seen.add(fingerprint)
                puzzles += 1
                single_query &= len(puzzle.queries) == 1
                assignment_counts.add(len(puzzle.assignments))
                token_lengths.add(len(puzzle.tokens))
                graph_depths.add(_max_depth(puzzle.assignments))
                structures[puzzle.structure] += 1
                hops.update(q["total_hops"] for q in puzzle.queries)
                terminal_values = [value for value in puzzle.assignments.values() if isinstance(value, int)]
                for q in puzzle.queries:
                    # All root values are distinct: a plurality guess has no
                    # preferred value, so random tie-breaking succeeds 1/K.
                    plurality_success_sum += 1 / len(terminal_values)
                    query_count += 1
                if any(q["total_hops"] < lo or q["total_hops"] > hi for q in puzzle.queries):
                    raise ValueError(f"query outside {split} hop range")
        if puzzles != manifest["per_hop"] * (hi - lo + 1):
            raise ValueError(f"wrong puzzle count: {split}")
        if single_query and any(hops[h] != manifest["per_hop"] for h in range(lo, hi + 1)):
            raise ValueError(f"unbalanced query hops: {split}")
        if set(graph_depths) != {24}:
            raise ValueError(f"graph maximum-depth shortcut: {split}, {graph_depths}")
        if manifest["regime"] == "fixed_context" and len(assignment_counts) != 1:
            raise ValueError(f"context length varies: {split}")
        report["splits"][split] = {"puzzles": puzzles, "queries": sum(hops.values()),
                                    "balanced_target_hops": single_query,
                                    "plurality_terminal_baseline": plurality_success_sum / query_count,
                                    "queries_by_hop": dict(sorted(hops.items())),
                                    "structures": dict(structures),
                                    "assignment_counts": sorted(assignment_counts),
                                    "token_lengths": sorted(token_lengths),
                                    "max_graph_depths": sorted(graph_depths), "sha256": digest}
    if report["duplicate_puzzles"]:
        raise ValueError(f'{report["duplicate_puzzles"]} duplicate puzzles across splits')
    (directory / "audit.json").write_text(json.dumps(report, indent=2))
    return report
