"""Grades the LLM's raw answer."""

import json
import math
import re
from collections import Counter

from classifier import Params, is_balanced
from testgen import Case

MAX_ANSWER_CHARS = 200
MAX_NUMBER_CHARS = 6
CATEGORY_WEIGHTS = {"balanced": 0.5, "unequal": 0.25, "wrong_order": 0.25}


class FormatError(ValueError):
    """The answer broke a format rule. The message says which one."""


class _Number(str):
    """A JSON number kept as written, so its length can be checked."""


class _Pairs(list):
    """A JSON object kept as (key, value) pairs, so order and repeats show."""


def _reject_constant(name: str):
    raise FormatError(f"{name} is not a plain number")


def parse_answer(text: str) -> Params:
    """Turn the LLM's text into the 9 weights, or raise FormatError."""
    text = text.strip()
    if len(text) > MAX_ANSWER_CHARS:
        raise FormatError(f"too long: {len(text)} characters")

    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*)\n\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)

    try:
        pairs = json.loads(
            text,
            object_pairs_hook=_Pairs,
            parse_int=_Number,
            parse_float=_Number,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError:
        raise FormatError("not JSON only") from None

    if not isinstance(pairs, _Pairs):
        raise FormatError("not a JSON object")
    if tuple(key for key, _ in pairs) != Params._fields:
        raise FormatError("wrong keys or key order")

    for key, value in pairs:
        if not isinstance(value, _Number):
            raise FormatError(f"{key} is not a plain number")
        if len(value) > MAX_NUMBER_CHARS:
            raise FormatError(f"{key} is too long: {value}")
        if not math.isfinite(float(value)):
            raise FormatError(f"{key} is too large: {value}")

    return Params(*(float(value) for _, value in pairs))


def measure_accuracy(params: Params, cases: list[Case]) -> dict[tuple[str, str], float]:
    """Fraction correct for each (category, "short" or "long") pair."""
    correct = Counter()
    total = Counter()
    for case in cases:
        length = "short" if case.group == "short" else "long"
        kind = (case.category, length)
        total[kind] += 1
        correct[kind] += is_balanced(params, case.brackets) == (case.category == "balanced")
    return {kind: correct[kind] / total[kind] for kind in total}


def combine_score(accuracy: dict[tuple[str, str], float]) -> float:
    """Weighted average from 0 to 1. Always giving the same answer scores 0.5."""
    return sum(
        weight * (accuracy[category, "short"] + accuracy[category, "long"]) / 2
        for category, weight in CATEGORY_WEIGHTS.items()
    )


def is_perfect(accuracy: dict[tuple[str, str], float]) -> bool:
    """True if every test string was classified correctly."""
    return all(value == 1 for value in accuracy.values())
