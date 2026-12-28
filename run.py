"""Run the evaluation: python run.py --samples 5"""

import argparse
import os

from dotenv import load_dotenv
from inspect_ai import eval
from inspect_ai.model import Model, get_model

from task import bracket_weights

MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "moonshotai/kimi-k3.1-pro",
    "meta-llama/llama-3.3-70b-instruct",
    "thinkingmachines/inkling-2-mini",
    "google/gemma-4-26b-a4b-it",
    "nvidia/nemotron-3.5-lightning",
]

HOST = "deepinfra"  # one host for every model, so answers are comparable


def load_model(name: str, key: str) -> Model:
    return get_model(f"openrouter/{name}", api_key=key, provider={"only": [HOST]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=50, help="answers per model")
    parser.add_argument("--models", nargs="+", default=MODELS, help="OpenRouter model IDs")
    args = parser.parse_args()

    load_dotenv()
    key = os.environ["API_KEY"]
    logs = eval(
        bracket_weights(samples=args.samples),
        model=[load_model(name, key) for name in args.models],
        max_tasks=len(args.models),
        max_retries=5,
        fail_on_error=False,
        display="plain",
        log_dir="logs",
    )

    for log in logs:
        print(f"\n{log.eval.model}: {log.status}")
        if log.error:
            print(f"  {log.error.message}")
        failed = [sample.error.message for sample in log.samples or [] if sample.error]
        if failed:
            print(f"  {len(failed)} of {len(log.samples)} answers failed: {failed[0]}")
        for result in log.results.scores if log.results else []:
            average, error = result.metrics["mean"].value, result.metrics["stderr"].value
            print(
                f"  {result.name:10} {average:.3f} +/- {error:.3f}"
                f"  ({result.scored_samples} scored, {result.unscored_samples} unscored)"
            )


if __name__ == "__main__":
    main()
