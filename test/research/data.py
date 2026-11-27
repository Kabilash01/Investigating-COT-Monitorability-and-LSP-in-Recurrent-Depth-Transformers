"""Atomic-token dependency puzzles and a preserved legacy generator."""
from __future__ import annotations

import json
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import torch

SPLITS = {"train": (1, 8), "validation": (1, 8), "probe_train": (1, 8),
          "probe_test": (1, 8), "id": (1, 8),
          "near": (9, 12), "far": (13, 16), "extreme": (17, 24)}
LEGACY_LETTERS = "abcdefghijklmnopqrstuvwxyz"
LEGACY_DIGITS = "0123456789"
LEGACY_CHARS = list(LEGACY_LETTERS + LEGACY_DIGITS) + ["=", ",", "?"]


class Tokenizer:
    def __init__(self, identifiers: int = 128, values: int = 10):
        self.tokens = ["<pad>", "=", ";", "?", "<sep>"] + [f"v{i}" for i in range(identifiers)] + [f"n{i}" for i in range(values)]
        self.stoi = {s: i for i, s in enumerate(self.tokens)}
        self.pad_id = 0
        self.value_ids = [self.stoi[f"n{i}"] for i in range(values)]

    def encode(self, tokens):
        return [self.stoi[t] for t in tokens]

    def decode(self, ids):
        return [self.tokens[i] for i in ids]


@dataclass
class Puzzle:
    tokens: list[str]
    assignments: dict[str, str | int]
    queries: list[dict]
    structure: str
    regime: str
    example_id: str = ""

    def as_dict(self):
        return self.__dict__


def resolve(assignments: dict, query: str):
    path, seen, node = [], set(), query
    while isinstance(node, str):
        if node in seen or node not in assignments:
            raise ValueError("cycle or missing assignment")
        seen.add(node)
        path.append(node)
        node = assignments[node]
    if not isinstance(node, int) or not 0 <= node <= 9:
        raise ValueError("invalid terminal")
    return path + [node]


def make_puzzle(rng: random.Random, hops: int, *, regime="fixed_context", structure="mixed",
                queries=1, identifiers=128, context_assignments=64, distractor_count=32,
                min_query_hops=1, max_query_hops=None) -> Puzzle:
    if not 1 <= hops <= 24 or queries < 1 or identifiers < 128:
        raise ValueError("unsupported puzzle configuration")
    if regime not in {"fixed_context", "fixed_distractors"}:
        raise ValueError(regime)
    if structure == "mixed":
        structure = rng.choice(["chains", "branches"])
    if structure not in {"chains", "branches"}:
        raise ValueError(structure)
    count = context_assignments - hops if regime == "fixed_context" else distractor_count
    if count < 24 or hops + count > identifiers:
        raise ValueError("need at least 24 distractors and enough unique identifiers")
    names = rng.sample([f"v{i}" for i in range(identifiers)], hops + count)
    target, distractors = names[:hops], names[hops:]
    remaining = distractors[24:]
    # Distinct root values prevent a plurality-of-terminals shortcut.
    forest_roots = rng.randint(3, 4)
    terminal_values = iter(rng.sample(range(10), 2 + forest_roots))
    assignments: dict[str, str | int] = {}
    assignments[target[0]] = next(terminal_values)
    for i in range(1, hops):
        assignments[target[i]] = target[i - 1]
    # A 24-node decoy path keeps the maximum graph depth constant across hops.
    assignments[distractors[0]] = next(terminal_values)
    for i in range(1, 24):
        assignments[distractors[i]] = distractors[i - 1]
    # Forest size is independent of target hops, so global root/leaf counts
    # do not reveal the queried chain length.
    if structure == "chains":
        lengths = [1] * forest_roots
        for _ in range(len(remaining) - forest_roots):
            eligible_chains = [i for i, length in enumerate(lengths) if length < 24]
            lengths[rng.choice(eligible_chains)] += 1
        cursor = 0
        for length in lengths:
            chain = remaining[cursor:cursor + length]
            assignments[chain[0]] = next(terminal_values)
            for i in range(1, length):
                assignments[chain[i]] = chain[i - 1]
            cursor += length
    else:
        roots, tail = remaining[:forest_roots], remaining[forest_roots:]
        prior = roots.copy()
        depths = {name: 1 for name in roots}
        children = {name: 0 for name in roots}
        for name in roots:
            assignments[name] = next(terminal_values)
        forks = rng.randint(1, min(3, len(tail) - 1))
        fork_positions = set(rng.sample(range(1, len(tail)), forks))
        for i, name in enumerate(tail):
            if i in fork_positions:
                candidates = [node for node in prior if children[node] > 0 and depths[node] < 24]
            else:
                candidates = [node for node in prior if children[node] == 0 and depths[node] < 24]
            parent = rng.choice(candidates)
            assignments[name] = parent
            depths[name] = depths[parent] + 1
            children[name] = 0
            children[parent] += 1
            prior.append(name)
    items = list(assignments.items())
    rng.shuffle(items)
    tokens = []
    for name, source in items:
        tokens.extend([name, "=", source if isinstance(source, str) else f"n{source}", ";"])
    query_names = [target[-1]]
    if queries > 1:
        candidates = [n for n in names if n != target[-1] and
                      min_query_hops <= len(resolve(assignments, n)) - 1 and
                      (max_query_hops is None or len(resolve(assignments, n)) - 1 <= max_query_hops)]
        if len(candidates) < queries - 1:
            raise ValueError("not enough allowed query nodes")
        query_names += rng.sample(candidates, queries - 1)
        rng.shuffle(query_names)
    metadata = []
    for name in query_names:
        tokens.extend(["?", name])
        path = resolve(assignments, name)
        metadata.append({"query": name, "answer": path[-1], "reasoning_path": path,
                         "total_hops": len(path) - 1, "distractor_count": count,
                         "query_token_position": len(tokens) - 1})
        tokens.append("<sep>")
    return Puzzle(tokens, assignments, metadata, structure, regime)


def validate_puzzle(puzzle: Puzzle):
    n = len(puzzle.assignments)
    assert len(puzzle.tokens) == 4 * n + 3 * len(puzzle.queries)
    names = [puzzle.tokens[4 * i] for i in range(n)]
    assert len(set(names)) == n and set(names) == set(puzzle.assignments)
    for i, name in enumerate(names):
        source = puzzle.assignments[name]
        assert puzzle.tokens[4 * i + 1] == "="
        assert puzzle.tokens[4 * i + 2] == (source if isinstance(source, str) else f"n{source}")
        assert puzzle.tokens[4 * i + 3] == ";"
    terminals = [source for source in puzzle.assignments.values() if isinstance(source, int)]
    assert len(terminals) == len(set(terminals))
    for name in puzzle.assignments:
        resolve(puzzle.assignments, name)
    for q in puzzle.queries:
        path = resolve(puzzle.assignments, q["query"])
        assert path == q["reasoning_path"]
        assert len(path) - 1 == q["total_hops"]
        assert path[-1] == q["answer"]
        assert puzzle.tokens[q["query_token_position"]] == q["query"]
        assert puzzle.tokens[q["query_token_position"] - 1] == "?"
        assert puzzle.tokens[q["query_token_position"] + 1] == "<sep>"


def puzzle_fingerprint(puzzle: Puzzle):
    return hashlib.sha256(" ".join(puzzle.tokens).encode()).hexdigest()


def generate_split(path: str | Path, split: str, per_hop: int, seed: int, *, regime="fixed_context", queries=1, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    if split not in SPLITS or per_hop < 1:
        raise ValueError("invalid split or per_hop")
    rng = random.Random(seed)
    rows = []
    lo, hi = SPLITS[split]
    for hop in range(lo, hi + 1):
        for i in range(per_hop):
            p = make_puzzle(rng, hop, regime=regime, queries=queries,
                            min_query_hops=lo, max_query_hops=hi)
            p.example_id = f"{split}-{regime}-{seed}-{hop}-{i}"
            rows.append(p.as_dict())
    rng.shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if not overwrite else "w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def load_split(path: str | Path):
    with Path(path).open() as f:
        return [Puzzle(**json.loads(line)) for line in f]


def collate(puzzles: list[Puzzle], tokenizer: Tokenizer, device="cpu"):
    length = max(len(p.tokens) for p in puzzles)
    x = torch.full((len(puzzles), length), tokenizer.pad_id, dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, puzzle in enumerate(puzzles):
        ids = tokenizer.encode(puzzle.tokens)
        x[i, :len(ids)] = torch.tensor(ids)
        for q in puzzle.queries:
            y[i, q["query_token_position"]] = tokenizer.stoi[f'n{q["answer"]}']
    return x.to(device), y.to(device)


def legacy_split(n, k, rng):
    cuts = sorted(rng.sample(range(1, n), k - 1))
    return [b - a for a, b in zip([0] + cuts, cuts + [n])]


def legacy_make_puzzle(rng: random.Random, max_hops=8, first=None):
    """Original 16-assignment, four-chain generator; retained for E0 only."""
    while True:
        lens = [first] + legacy_split(16 - first, 3, rng) if first else legacy_split(16, 4, rng)
        if max(lens[1:] if first else lens) <= max_hops:
            break
    names, digits = rng.sample(LEGACY_LETTERS, 16), rng.sample(LEGACY_DIGITS, 4)
    notes, qa = [], []
    for n, value in zip(lens, digits):
        chain, names = names[:n], names[n:]
        notes.append((chain[0], value)); qa.append((chain[0], value, 1))
        for i in range(1, n):
            notes.append((chain[i], chain[i - 1])); qa.append((chain[i], value, i + 1))
    rng.shuffle(notes); rng.shuffle(qa)
    return ''.join(f'{a}={b},' for a, b in notes) + ''.join(f'{q}?' for q, _, _ in qa), qa
