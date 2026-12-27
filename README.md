# no-cot-eval

Can an LLM program a tiny classifier by hand, without thinking out loud?

This [Inspect](https://inspect.aisi.org.uk/) eval describes a 9-parameter classifier and asks an LLM for weights that make it recognize balanced brackets, such as `(())` but not `())` or `)(`. The LLM must reply with only a JSON object of weights. Reasoning is turned off, so it has to work out the answer without any chain of thought (CoT).

## The task

The classifier reads a string of `(` and `)` from left to right and keeps two numbers, `s` and `m`, which both start at 0:

| Step | Update |
|---|---|
| On `(` | `s = a*s + p1` and `m = max(0, c*m + p2)` |
| On `)` | `s = a*s + q1` and `m = max(0, c*m + q2)` |
| At the end | "balanced" if `u*s + v*m + b > 0` |

The LLM chooses `a, c, p1, q1, p2, q2, u, v, b`. An exact solution exists for strings of any length. The prompt gives the rules, the goal and the output format, but doesn't say how answers are graded.

## Grading

Each set of weights is run on 8,370 strings: every string of 1 to 12 brackets, plus 180 long ones of up to about 2,000.

| Result | Meaning |
|---|---|
| `score` | 0 to 1: half from balanced strings, a quarter from strings with unequal counts, a quarter from strings with equal counts in the wrong order. Short and long strings count equally. |
| `perfect` | Share of answers that got every string right |
| `counting_ok` | Share of answers where `s` and `m` track the brackets correctly, even if the final formula is wrong |
| `format_ok` | Share of answers that followed the format rules |

**A score of 0.5 is the no-skill baseline**, because always giving the same answer scores 0.5.

To keep reasoning out:

- Answers over 200 characters, or with anything besides the JSON (a code fence is allowed), score 0.
- Runs with reported reasoning, or many more tokens than the visible text needs, are left out of the averages.

## Results

10 answers per model on 2026-12-27, with reasoning off, temperature 1, and every model hosted by DeepInfra through OpenRouter:

| Model | Parameters (total / active) | Score (± standard error) | Perfect | Counting correct | Format OK |
|---|---|---|---|---|---|
| DeepSeek V4.1 Flash (1214) | 552B / 8-16B* | 0.46 ± 0.05 | 0/10 | 3/10 | 10/10 |
| Llama 3.3 70B | 70B / 70B | 0.38 ± 0.00 | 0/10 | 0/10 | 10/10 |
| Kimi K3.1 Pro | 2.8T / 104B | 0.38 ± 0.06 | 0/10 | 5/10 | 9/10 |
| Inkling 2 Mini (looped) | 26.4B / 3.4B | 0.35 ± 0.03 | 0/10 | 3/10 | 10/10 |

\* Published for V4.1 Flash; not confirmed for the 1214 update.

- **No model solved the task**, and every average was below the no-skill baseline.
- **The final formula was the hardest part.** In 11 of the 40 answers the counting was right, and all 11 got the final formula wrong.
- **The most common mistake was `b`.** It was 0 or negative in 36 of the 39 valid answers. With correct counting, that rejects every balanced string.

### Looping did not make up for fewer parameters

Inkling 2 Mini is a looped transformer: the middle 12 of its 24 layers run three times per token, giving it more computation before each output token than its layer count suggests. It is also the smallest model here. In this run, the extra passes did not make up for its size: it had no perfect answers and the lowest average score.

This is an observation about one model, not a test of looping in general:

- The score gaps between models are mostly within the noise at 10 answers each.
- No model solved the task, so there was no success for Inkling to match or miss.
- Inkling got the counting right as often as DeepSeek, and more often than Llama, which are both larger.
