"""The 9-parameter recurrent bracket classifier whose weights the LLM must supply."""

from typing import NamedTuple


class Params(NamedTuple):
    a: float  # carry-over of s
    c: float  # carry-over of m
    p1: float  # added to s on "("
    q1: float  # added to s on ")"
    p2: float  # added to m on "("
    q2: float  # added to m on ")"
    u: float  # output weight on s
    v: float  # output weight on m
    b: float  # output bias


# Exact at any length. Must never appear in the prompt.
REFERENCE = Params(a=1, c=1, p1=1, q1=-1, p2=1, q2=-1, u=1, v=-2, b=0.5)


def score(params: Params, brackets: str) -> float:
    """Run the recurrence over the string and return the output score."""
    a, c, p1, q1, p2, q2, u, v, b = map(float, params)
    s = m = 0.0
    for ch in brackets:
        if ch == "(":
            ds, dm = p1, p2
        elif ch == ")":
            ds, dm = q1, q2
        else:
            raise ValueError(f"unexpected character: {ch!r}")
        s = a * s + ds
        m = max(c * m + dm, 0.0)  
    return u * s + v * m + b


def is_balanced(params: Params, brackets: str) -> bool:
    """The classifier's prediction. A nan score counts as unbalanced."""
    return score(params, brackets) > 0
