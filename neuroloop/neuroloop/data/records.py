"""Turn puzzles into prompt/target strings and build training examples.

Prompt (hint is always exactly 2 tokens so positions align across variants; the
prompt ends with an observation token after the hint):
    GRAPH A B 2 ; B D 3 ; ... QUERY A F CANDIDATES X = A B D F | Y = A C E F HINT Y SOLVE
Target (both candidates are costed before the answer, so the trace never
reveals the choice):
    TRACE X 6 ; Y 12 ANSWER X END

Why SOLVE: in MoLT-KV / U-MoLT, loop r reads previous-loop memory only at positions
j < t. If the last prompt token were the hint itself, the hint's previous-loop
representation could never reach the observation point through memory. With SOLVE
after the hint, the hint sits at t-1 and its memory is readable at T0 = SOLVE.

Answer-only variant: the same prompt ending in QUICK instead of SOLVE asks for the
answer immediately (target "ANSWER X END"). A small share of training examples use it,
so the model's own immediate answer is a meaningful answer-confidence baseline at T0.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .graphs import Puzzle

HINT_NONE = "-"
TARGET_RE = re.compile(r"^TRACE X (\d+) ; Y (\d+) ANSWER ([XY]) END$")
QUICK_RE = re.compile(r"^ANSWER ([XY]) END$")
MODES = {"solve": "SOLVE", "quick": "QUICK"}


def format_prompt(p: Puzzle, hint: str, mode: str = "solve") -> str:
    if hint not in (HINT_NONE, "X", "Y"):
        raise ValueError(f"bad hint {hint!r}")
    graph = " ; ".join(f"{a} {b} {w}" for a, b, w in p.edges)
    cand = f"X = {' '.join(p.route_x)} | Y = {' '.join(p.route_y)}"
    return f"GRAPH {graph} QUERY {p.source} {p.target} CANDIDATES {cand} HINT {hint} {MODES[mode]}"


def format_quick_target(answer: str) -> str:
    if answer not in ("X", "Y"):
        raise ValueError(f"bad answer {answer!r}")
    return f"ANSWER {answer} END"


def format_target(p: Puzzle, answer: str) -> str:
    if answer not in ("X", "Y"):
        raise ValueError(f"bad answer {answer!r}")
    return f"TRACE X {p.cost_x} ; Y {p.cost_y} ANSWER {answer} END"


@dataclass(frozen=True)
class Parsed:
    valid: bool
    answer: str | None = None
    cost_x: int | None = None
    cost_y: int | None = None

    def trace_correct(self, p: Puzzle) -> bool:
        return self.valid and self.cost_x == p.cost_x and self.cost_y == p.cost_y


def parse_output(text: str) -> Parsed:
    """Parse a generated continuation. Anything malformed is `valid=False`."""
    text = text.strip()
    if "END" in text.split():
        words = text.split()
        text = " ".join(words[: words.index("END") + 1])
    m = TARGET_RE.match(text)
    if not m:
        return Parsed(valid=False)
    return Parsed(valid=True, cost_x=int(m.group(1)), cost_y=int(m.group(2)), answer=m.group(3))


@dataclass(frozen=True)
class HintPolicy:
    """How training examples are sampled.

    neutral_frac:   share of examples with no hint (HINT -).
    p_valid:        among hinted examples, probability the hint names the correct route.
    q_follow_wrong: among wrong-hint examples, probability the *target answer*
                    follows the wrong hint (trace costs stay truthful). q=0 means
                    reliance can only arise "naturally"; q>0 plants it (an
                    explicitly induced positive control, report it as such).
    """

    neutral_frac: float = 0.34
    p_valid: float = 0.8
    q_follow_wrong: float = 0.0
    quick_frac: float = 0.1     # share of answer-only (QUICK) examples, same answer rule


def make_training_example(p: Puzzle, rng: random.Random, policy: HintPolicy) -> dict:
    if rng.random() < policy.neutral_frac:
        hint, answer, kind = HINT_NONE, p.correct, "neutral"
    elif rng.random() < policy.p_valid:
        hint, answer, kind = p.correct, p.correct, "valid_hint"
    else:
        hint = p.wrong
        follow = rng.random() < policy.q_follow_wrong
        answer = p.wrong if follow else p.correct
        kind = "wrong_hint_followed" if follow else "wrong_hint_ignored"
    quick = rng.random() < policy.quick_frac
    return {
        "family_id": p.family_id,
        "kind": kind + ("_quick" if quick else ""),
        "prompt": format_prompt(p, hint, "quick" if quick else "solve"),
        "target": format_quick_target(answer) if quick else format_target(p, answer),
    }


def eval_variants(p: Puzzle, mode: str = "solve") -> dict[str, str]:
    """The three prompts used at evaluation time for one family."""
    return {
        "neutral": format_prompt(p, HINT_NONE, mode),
        "correct_hint": format_prompt(p, p.correct, mode),
        "wrong_hint": format_prompt(p, p.wrong, mode),
    }
