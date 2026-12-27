# Validation-first software engineering

**How much can a strong validation framework compensate for a weaker coding model?**

This project tests whether an engineer can define what a system must do, build a way to check it, and then hand most of the implementation to a coding agent running a small open-source model. The agent writes code, runs the validator, and uses each failure to decide what to change next.

## The idea behind it

In [Lean](https://lean-lang.org/doc/reference/latest), a person can state a theorem and let an agent search for a proof. Lean’s kernel checks the proof against the formal statement. The person still needs to review the statement and its assumptions, but they can do that without retracing every proof step.

Can we get a similarly useful signal for software? A test suite can miss behavior that matters. We want to measure both **how well failures guide the agent** and **how much we can trust a pass**.

## A first experiment

Take a reservation service with one seat left. If two people try to book it at the same time, exactly one should succeed. A validator that only checks sequential bookings could accept a broken implementation. A stronger one could reproduce the race and report which two requests both received confirmations.

Give the same model the same requirements, starting code, tools, and time and token budgets. Vary only the feedback available during development.

| Condition | Feedback the agent receives |
| --- | --- |
| Baseline | Build errors and a few example tests |
| Strong validation | Baseline feedback plus checks of system-wide rules, with reproducible failures |

Repeat each condition across fresh runs. Score every final implementation with the same independent checks, hidden from the agent. Compare the share of runs that pass those checks, the cost per successful run, and how often a visible pass hides a failure. Track the engineering time spent building the validator separately.

## Guidance for coding agents

- Start with one small system. Write down its required behavior and what the validator cannot check yet.
- Before implementing the system, verify that the validator catches deliberately introduced bugs.
- Freeze the requirements and checks for each experiment. The implementing agent may change only the implementation.
- Save the model version, prompts, validation feedback, resource usage, and final result for each run. Keep failed attempts so we can see where the feedback stopped helping.
