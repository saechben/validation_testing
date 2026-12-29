# Validation-first software engineering

**How much can a strong validation framework compensate for a weaker coding model?**

This project tests whether an engineer can define what a system must do, build a way to check it, and then hand most of the implementation to a coding agent running a small open-source model. The agent writes code, runs the validator, and uses each failure to decide what to change next.

## The idea behind it

In [Lean](https://lean-lang.org/doc/reference/latest), a person can state a theorem and let an agent search for a proof. Lean’s kernel checks the proof against the formal statement. The person still needs to review the statement and its assumptions, but they can do that without retracing every proof step.

Can we get a similarly useful signal for software? A test suite can miss behavior that matters. We want to measure both **how well failures guide the agent** and **how much we can trust a pass**.

## A proposed coding experiment

Take a reservation service with one seat left. If two people try to book it at the same time, exactly one should succeed. A validator that only checks sequential bookings could accept a broken implementation. A stronger one could reproduce the race and report which two requests both received confirmations.

Give the same model the same requirements, starting code, tools, and time and token budgets. Vary only the feedback available during development.

| Condition | Feedback the agent receives |
| --- | --- |
| Baseline | Build errors and a few example tests |
| Strong validation | Baseline feedback plus checks of system-wide rules, with reproducible failures |

Repeat each condition across fresh runs. Score every final implementation with the same independent checks, hidden from the agent. Compare the share of runs that pass those checks, the cost per successful run, and how often a visible pass hides a failure. Track the engineering time spent building the validator separately.

## Run the local pilot

The pilot varies how many constraints the validator checks for graph coloring and 4×4 Mini Sudoku. The demo and tests use only Python 3.11+.

```sh
python3 pilot.py demo
python3 -m unittest -v
```

The **scripted demo** uses six easy puzzles with fixed good, flawed and malformed answers. At 25% coverage, two of four visible passes fail private scoring. At 100%, zero of four do. This checks the runner and says nothing about model ability.

### Try a local model

On Apple silicon, supply an existing MLX 4-bit Qwen3 0.6B or 1.7B directory with tokenizer and safetensors. The CLI loads local data only. With Python 3.12 and `uv` installed, run one easy case per family with these commands.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx-lm==0.30.7 mlx==0.33.0 transformers==5.3.0
.venv/bin/python pilot.py mlx /absolute/path/to/Qwen3-0.6B-4bit
```

Use `--level hard` for nine vertices and ten blanks instead of six vertices and eight blanks. `--count 1..3` selects the first N fixtures per family. `--seed` changes the check order.

Every MLX draft and revision uses greedy decoding with thinking disabled. The sampler fixes the digit alphabet, separators and length while leaving every digit free, including given cells. Easy graphs use 11 tokens, hard graphs use 17 and Sudoku uses 31. The prompt and completion together must fit within 2,048 tokens or the model's context limit, whichever is smaller.

### Read the comparison

- Each puzzle gets one shared draft. If draft generation fails, every condition records an error and skips revision. Otherwise, the blind condition revises once without feedback. Each other condition stops on `PASS` or revises once after `FAIL`. Revisions receive the problem, draft and same request. The only feedback the model sees is the aggregate `FAIL`.
- Format, digit ranges and givens always apply to enabled checks. Shuffle edges or the 12 Sudoku rows, columns and boxes once per puzzle and seed. Take nested prefixes at 25%, 50%, 75% and 100%, rounding up. The private scorer checks each completed final answer against all original constraints. Any valid coloring counts.
- `solved` counts true solves over all trials, including errors in the denominator. `false/pass` counts wrong answers among final visible passes and shows `n/a (0)` when none pass. `malformed` counts unparseable finals and `wrong` counts parseable invalid finals. Generation errors count separately under `errors`, and the runner leaves partial output ungraded.
- For each condition, the runner divides total attempt time and total tokens (input plus output) by the number of true solves. It counts the shared draft once per condition and excludes model loading. Time includes failed calls. Token cost shows as `n/a` if any call in the condition fails or lacks token counts. Both costs show as `n/a` when there are no solves.
- Both commands create a new owner-only JSONL log in `runs/` under the working directory. New directories use mode `0700` and logs use `0600`, subject to the umask. Existing files and permissions stay unchanged. Git ignores `runs/` in this checkout. Logs include settings, tasks, masks, messages, responses, feedback, times, usage and outcomes. MLX settings record the context limit and each trial records its completion limit.
- Public templates can recur in training. One retry and greedy decoding can produce identical revisions whenever branches receive the same signal.

The [fixtures](fixtures/puzzles.jsonl) contain public problem data generated with [Reasoning Gym](https://github.com/open-thought/reasoning-gym) 0.1.25 by the Open-Thought community ([Apache 2.0](fixtures/LICENSE)). We omit solutions and render compact prompts. Regenerate separately with `uv run --python 3.12 --with reasoning-gym==0.1.25 regenerate.py`. Each record uses index 0 at its recorded seed. Graphs need at least four edges, and each Sudoku unit must contain a blank.

## Guidance for coding agents

- Start with one small system. Write down its required behavior and what the validator cannot check yet.
- Before implementing the system, verify that the validator catches deliberately introduced bugs.
- Freeze the requirements and checks for each experiment. The implementing agent may change only the implementation.
- Save the model version, prompts, validation feedback, resource usage, and final result for each run. Keep failed attempts so we can see where the feedback stopped helping.
