"""Grades the LLM's raw answer."""

import json
import math
import re
from collections import Counter

from inspect_ai.model import ContentReasoning, ModelOutput
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from classifier import Params, is_balanced
from testgen import Case, all_cases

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


def counts_correctly(params: Params) -> bool:
    """True if s is the depth and m the floored depth, up to scale and s's sign.

    Then some choice of u, v and b solves the task, whatever was given.
    """
    return (
        params.a == params.c == 1
        and params.p1 == -params.q1 != 0
        and params.p2 == -params.q2 > 0
    )


def used_reasoning(output: ModelOutput) -> bool:
    """True if the provider reported reasoning tokens or returned reasoning."""
    if output.usage and output.usage.reasoning_tokens:
        return True
    return any(
        isinstance(part, ContentReasoning)
        for choice in output.choices
        if isinstance(choice.message.content, list)
        for part in choice.message.content
    )


def used_hidden_tokens(output: ModelOutput) -> bool:
    """True if far more tokens were billed than the visible text could need."""
    # A token is at least about one character; the margin covers special tokens.
    return bool(output.usage) and output.usage.output_tokens > len(output.completion) + 20


@scorer(metrics={"*": [mean(), stderr()]})
def bracket_scorer() -> Scorer:
    cases = all_cases()

    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        if used_reasoning(state.output):
            return Score.unscored(reason="used_reasoning", answer=answer)
        if used_hidden_tokens(state.output):
            return Score.unscored(reason="hidden_tokens", answer=answer)

        try:
            params = parse_answer(answer)
        except FormatError as error:
            return Score(
                value={"score": 0.0, "perfect": 0.0, "counting_ok": 0.0, "format_ok": 0.0},
                answer=answer,
                explanation=str(error),
                metadata={"stop_reason": state.output.stop_reason},
            )

        accuracy = measure_accuracy(params, cases)
        return Score(
            value={
                "score": combine_score(accuracy),
                "perfect": float(is_perfect(accuracy)),
                "counting_ok": float(counts_correctly(params)),
                "format_ok": 1.0,
            },
            answer=answer,
            metadata={f"{category}_{length}": v for (category, length), v in accuracy.items()},
        )

    return score
