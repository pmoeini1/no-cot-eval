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

10 answers per model with reasoning off, temperature 1, and every model hosted by DeepInfra through OpenRouter:

| Model | Parameters (total / active) | Score (± standard error) | Score ignoring format† | Perfect | Counting correct | Format OK |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash (1214) | 552B / 8-16B* | 0.46 ± 0.05 | 0.46 | 0/10 | 3/10 | 10/10 |
| Llama 3.3 70B | 70B / 70B | 0.38 ± 0.00 | 0.38 | 0/10 | 0/10 | 10/10 |
| Kimi K3.1 Pro | 2.8T / 104B | 0.38 ± 0.06 | 0.42 | 0/10 | 5/10 | 9/10 |
| **Inkling 2 Mini (looped)** | 26.4B / 3.4B | 0.35 ± 0.03 | 0.35 | 0/10 | 3/10 | 10/10 |
| Nemotron 3.5 Lightning | 30B / 3B | 0.25 ± 0.07 | 0.43 | 0/10 | 1/10 | 6/10 |
| Gemma 4 26B | 25.2B / 3.8B | 0.08 ± 0.05 | 0.38 | 0/10 | 0/10 | 2/10 |

\* Published for V4.1 Flash; not confirmed for the 1214 update.

† Grades the first JSON object in each answer, even if the answer broke the format rules. Leaves out one Kimi answer that had no JSON.

- **No model solved the task**, and every average was below the no-skill baseline.
- **The final formula was the hardest part.** In 12 of the 60 answers the counting was right, and all 12 got the final formula wrong.
- **The most common mistake was `b`.** It was 0 or negative in 44 of the 47 valid answers. With correct counting, that rejects every balanced string.
- **Gemma and Nemotron mostly lost points on format.** Gemma often gave its JSON and then started reasoning in the visible text ("Wait, ..."). Nemotron sometimes put its numbers in quotes.

### Did looping make up for fewer parameters? Not in this run

Inkling 2 Mini is a looped transformer: the middle 12 of its 24 layers run three times per token, giving it more computation before each output token than its layer count suggests.

- **Against larger models:** Inkling had no perfect answers and a lower average score than all three. It got the counting right as often as DeepSeek and more often than Llama, but less often than Kimi.
- **Against models its own size:** Inkling followed the format better and got the counting right more often (3 of 10, against 1 of 10 for Nemotron and 0 of 10 for Gemma). It did not score higher once format is ignored.

This is an observation about one model, not a test of looping in general:

- Most gaps are within the noise at 10 answers each, including the difference in counting.
- No model solved the task, so there was no success for Inkling to match or miss.
