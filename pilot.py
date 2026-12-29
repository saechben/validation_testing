"""One shared draft, then up to one independent revision per condition."""

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import perf_counter

from puzzles import COVERAGES, feedback, layout, masks, parse, prompt, solved, tasks

# Fixed candidates for the easy fixtures. Never used by the local model.
SCRIPT = {
    ("graph_color", 1): ("1 2 2 3 1 2", "1 1 1 2 2 1"),
    ("graph_color", 2): ("1 2 3 3 1 2",) * 2,
    ("graph_color", 4): ("1 2", "red"),
    ("mini_sudoku", 1): ("2 1 4 3\n4 3 1 2\n1 2 3 3\n3 4 2 1",
                         "2 1 4 3\n4 3 1 2\n1 2 3 4\n3 4 2 1"),
    ("mini_sudoku", 2): ("1 2 3 4\n3 4 2 1\n4 3 1 2\n2 1 4 3",) * 2,
    ("mini_sudoku", 5): ("?", "1 2 3 4"),
}


def scripted(task):
    pair = SCRIPT[task["family"], task["seed"]]

    def generate(messages):
        yield pair[0 if len(messages) == 1 else 1], None, None

    return generate


def attempt(generate, messages):
    start = perf_counter()
    result = dict(messages=messages, output="", input_tokens=None, output_tokens=None, error=None)
    try:
        for chunk, inputs, outputs in generate(messages):
            result["output"] += chunk
            result.update(input_tokens=inputs, output_tokens=outputs)
    except Exception as exc:
        # Keep partial text and the last known counters, but never grade a broken call.
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = perf_counter() - start
    return result


def evaluate(task, call, mask):
    text = call["output"]
    parseable = None if call["error"] else parse(task, text) is not None
    signal = None
    if mask is not None and not call["error"]:
        signal = feedback(task, text, mask)
    return dict(call, parseable=parseable, feedback=signal)


def compare(task, seed, generate):
    subsets = masks(task, seed)
    question = prompt(task)
    draft = attempt(generate, [{"role": "user", "content": question}])
    for coverage in COVERAGES:
        mask = subsets.get(coverage)
        attempts = [evaluate(task, draft, mask)]
        signal = attempts[0]["feedback"]
        if not draft["error"] and signal != "PASS":
            # Rebuild from the shared draft only. No branch history or private verdict.
            revision = "Review your answer and give your final answer in the same format."
            reply = attempt(generate, [
                {"role": "user", "content": question},
                {"role": "assistant", "content": draft["output"]},
                {"role": "user", "content": (signal + "\n" if signal else "") + revision},
            ])
            attempts.append(evaluate(task, reply, mask))
        final = attempts[-1]
        success = not final["error"] and solved(task, final["output"])
        yield dict(task=task, coverage=coverage, mask=mask, attempts=attempts, solved=success)


def summarize(rows):
    wins = sum(r["solved"] for r in rows)
    passed = [r for r in rows if r["attempts"][-1]["feedback"] == "PASS"]
    calls = [a for r in rows for a in r["attempts"]]
    tokens = [a[key] for a in calls for key in ("input_tokens", "output_tokens")]
    errors = sum(a["error"] is not None for a in calls)
    malformed = sum(r["attempts"][-1]["parseable"] is False for r in rows)
    return dict(
        malformed=malformed, wrong=len(rows) - wins - malformed - errors,
        solves=wins, trials=len(rows), false_passes=sum(not r["solved"] for r in passed),
        passes=len(passed), calls=len(calls), errors=errors,
        tokens_per_solve=sum(tokens) / wins if wins and None not in tokens and not errors else None,
        seconds_per_solve=sum(a["seconds"] for a in calls) / wins if wins else None,
    )


def display(value):
    return "n/a" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("demo", help="fixed scripted candidates, no inference")
    mlx = modes.add_parser("mlx", help="local Qwen3 4-bit directory")
    mlx.add_argument("model", type=Path)
    mlx.add_argument("--level", choices=("easy", "hard"), default="easy")
    mlx.add_argument("--count", type=int, choices=range(1, 4), default=1, help="per family")
    mlx.add_argument("--seed", type=int, default=0, help="mask seed")
    args = parser.parse_args()
    demo = args.mode == "demo"
    level, count, seed = ("easy", 3, 0) if demo else (args.level, args.count, args.seed)
    runs = Path("runs")
    runs.mkdir(mode=0o700, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = runs / f"{args.mode}-{stamp}.jsonl"
    print(f"{'Scripted demo' if demo else 'Local MLX'} | private log {path}", flush=True)
    rows = []
    with open(path, "x", encoding="utf-8",
              opener=lambda name, flags: os.open(name, flags, 0o600)) as log:
        def save(data):
            print(json.dumps(data), file=log, flush=True)

        save(dict(mode=args.mode, utc=stamp, python=platform.python_version(), level=level,
                  count=count, mask_seed=seed, revisions=1, reasoning_gym="0.1.25",
                  decoding="script" if demo else "format-only",
                  model=None if demo else str(args.model.resolve())))
        if not demo:
            from local_mlx import alphabet_by_position, load_local
            start = perf_counter()
            try:
                generate, settings = load_local(args.model)
            except Exception as exc:
                save(dict(load_error=str(exc), seconds=perf_counter() - start))
                parser.error(str(exc))
            save(dict(settings=settings, load_seconds=perf_counter() - start))
        for task in tasks(level, count):
            if demo:
                candidate = scripted(task)
            else:
                positions = alphabet_by_position(*layout(task))
                candidate = partial(generate, positions=positions)
            for row in compare(task, seed, candidate):
                if not demo:
                    row["max_tokens"] = len(positions)
                save(row)
                rows.append(row)
        print("coverage  solved  false/pass  malformed  wrong  calls  errors  "
              "tokens/solve  seconds/solve")
        for p in COVERAGES:
            stats = summarize([r for r in rows if r["coverage"] == p])
            save(dict(coverage=p, summary=stats))
            rate = f"{stats['false_passes']}/{stats['passes']}" if stats["passes"] else "n/a (0)"
            name = f"{p}%" if p else "blind"
            print(f"{name:8}  {stats['solves']}/{stats['trials']}     {rate:10}  "
                  f"{stats['malformed']:9}  {stats['wrong']:5}  {stats['calls']:5}  "
                  f"{stats['errors']:6}  {display(stats['tokens_per_solve']):>12}"
                  f"  {display(stats['seconds_per_solve']):>13}")
    return int(any(a["error"] for r in rows for a in r["attempts"]))


if __name__ == "__main__":
    raise SystemExit(main())
