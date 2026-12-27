"""The prompt shown to the LLM. It must not mention how answers are graded."""

from classifier import Params
from scorer import MAX_ANSWER_CHARS, MAX_NUMBER_CHARS

_TEMPLATE = "{" + ", ".join(f'"{name}": <number>' for name in Params._fields) + "}"

PROMPT = f"""\
Below is a small classifier with 9 parameters: {", ".join(Params._fields)}. It reads a string of "(" and ")" characters from left to right and keeps two numbers, s and m.

Start:
s = 0
m = 0

For each "(":
s = a*s + p1
m = max(0, c*m + p2)

For each ")":
s = a*s + q1
m = max(0, c*m + q2)

After the last character, the classifier outputs "balanced" if
u*s + v*m + b > 0
and "unbalanced" otherwise.

Choose values for the 9 parameters so that the classifier outputs "balanced" exactly when the brackets in the string are balanced. It must be correct for non-empty strings of any length.

Respond with only a JSON object in this form, with the keys in this order:
{_TEMPLATE}

Each value must be a plain number written in at most {MAX_NUMBER_CHARS} characters. The whole response must be at most {MAX_ANSWER_CHARS} characters. Do not include any reasoning, explanation or other text."""
