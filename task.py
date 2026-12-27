"""The Inspect task: one prompt, one reply, reasoning off, no tools."""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate

from prompt import PROMPT
from scorer import bracket_scorer


@task
def bracket_weights(samples: int = 50) -> Task:
    # Separate samples, not epochs: Inspect averages epochs before computing
    # the standard error, which would leave a single data point.
    return Task(
        dataset=[Sample(id=i, input=PROMPT) for i in range(1, samples + 1)],
        solver=generate(),
        scorer=bracket_scorer(),
        config=GenerateConfig(reasoning_effort="none", max_tokens=200, temperature=1.0),
    )
