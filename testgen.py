"""Labelled bracket strings used to grade a set of classifier weights."""

import random
from itertools import product
from typing import NamedTuple

SHORT_MAX_LENGTH = 12
LONG_MIN_LENGTH = 50
LONG_MAX_LENGTH = 2000
LONG_PER_GROUP = 30
SEED = 0


class Case(NamedTuple):
    brackets: str
    category: str  # "balanced", "unequal" or "wrong_order"
    group: str  # "short", or how a long string was built


def categorize(brackets: str) -> str:
    """Ground truth, written independently of the classifier."""
    if brackets.count("(") != brackets.count(")"):
        return "unequal"
    unmatched = []
    for ch in brackets:
        if ch == "(":
            unmatched.append(ch)
        elif unmatched:
            unmatched.pop()
        else:
            return "wrong_order"
    return "balanced"


def short_cases() -> list[Case]:
    """Every non-empty string up to SHORT_MAX_LENGTH."""
    strings = (
        "".join(chars)
        for length in range(1, SHORT_MAX_LENGTH + 1)
        for chars in product("()", repeat=length)
    )
    return [Case(s, categorize(s), "short") for s in strings]


def _shuffled(rng: random.Random, pairs: int) -> str:
    chars = list("()" * pairs)
    rng.shuffle(chars)
    return "".join(chars)


def _random_balanced(rng: random.Random, pairs: int) -> str:
    """Rotate a shuffled string to start just after its lowest depth."""
    brackets = _shuffled(rng, pairs)
    depth = lowest = start = 0
    for i, ch in enumerate(brackets):
        depth += 1 if ch == "(" else -1
        if depth < lowest:
            lowest, start = depth, i + 1
    return brackets[start:] + brackets[:start]


def _nested(rng: random.Random, pairs: int) -> str:
    return "(" * pairs + ")" * pairs


def _one_flipped(rng: random.Random, pairs: int) -> str:
    brackets = _random_balanced(rng, pairs)
    i = rng.randrange(len(brackets))
    flipped = ")" if brackets[i] == "(" else "("
    return brackets[:i] + flipped + brackets[i + 1 :]


def _one_missing(rng: random.Random, pairs: int) -> str:
    brackets = _random_balanced(rng, pairs)
    i = rng.randrange(len(brackets))
    return brackets[:i] + brackets[i + 1 :]


def _random_order(rng: random.Random, pairs: int) -> str:
    while True:
        brackets = _shuffled(rng, pairs)
        if categorize(brackets) == "wrong_order":
            return brackets


def _one_early_close(rng: random.Random, pairs: int) -> str:
    """Balanced, then ")(", then balanced: depth dips below zero just once."""
    left = rng.randrange(pairs)
    return _random_balanced(rng, left) + ")(" + _random_balanced(rng, pairs - 1 - left)


LONG_GROUPS = {
    "random_balanced": _random_balanced,
    "nested": _nested,
    "one_flipped": _one_flipped,
    "one_missing": _one_missing,
    "random_order": _random_order,
    "one_early_close": _one_early_close,
}


def long_cases(seed: int = SEED) -> list[Case]:
    """LONG_PER_GROUP strings of each kind, each kind using distinct lengths."""
    rng = random.Random(seed)
    pair_counts = range(LONG_MIN_LENGTH // 2, LONG_MAX_LENGTH // 2 + 1)
    cases = []
    for group, build in LONG_GROUPS.items():
        for pairs in sorted(rng.sample(pair_counts, LONG_PER_GROUP)):
            brackets = build(rng, pairs)
            cases.append(Case(brackets, categorize(brackets), group))
    return cases


def all_cases(seed: int = SEED) -> list[Case]:
    return short_cases() + long_cases(seed)
