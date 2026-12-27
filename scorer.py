"""Grades the LLM's raw answer."""

import json
import math
import re

from classifier import Params

MAX_ANSWER_CHARS = 200
MAX_NUMBER_CHARS = 6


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
