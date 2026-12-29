"""Public problems, aggregate feedback and private scoring."""

import json
import random
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures") / "puzzles.jsonl"
COVERAGES = (0, 25, 50, 75, 100)
ROWS = [tuple(range(i, i + 4)) for i in range(0, 16, 4)]
COLS = list(zip(*ROWS))
BOXES = [(i, i + 1, i + 4, i + 5) for i in (0, 2, 8, 10)]
UNITS = ROWS + COLS + BOXES


def checks(task):
    if task["family"] == "graph_color":
        edges = task["edges"]
        if len(set(map(tuple, edges))) < 4:
            raise ValueError("need at least four distinct edges")
        return edges
    if task["family"] == "mini_sudoku":
        grid = task["grid"]
        if len(grid) != 16 or not any(grid) or any(all(grid[i] for i in u) for u in UNITS):
            raise ValueError("need givens and a blank in every unit")
        return UNITS
    raise ValueError("unknown family")


def tasks(level, count):
    items = [json.loads(line) for line in FIXTURES.read_text().splitlines()]
    for family in ("graph_color", "mini_sudoku"):
        selected = [t for t in items if t["level"] == level and t["family"] == family]
        if len(selected) < count:
            raise ValueError("too few fixtures")
        for task in selected[:count]:
            checks(task)
            yield task


def masks(task, seed):
    order = list(range(len(checks(task))))
    random.Random(f"{seed}/{task['family']}/{task['seed']}").shuffle(order)
    return {p: order[:(len(order) * p + 99) // 100] for p in COVERAGES if p}


def prompt(task):
    if task["family"] == "graph_color":
        n = task["vertices"]
        edges = " ".join(f"({a},{b})" for a, b in task["edges"])
        return (f"Color vertices 0 through {n-1} with colors 1, 2 or 3. "
                f"Endpoints of each edge must differ. Edges: {edges}\n"
                f"Output only {n} space-separated color digits in vertex order on one line.")
    grid = "\n".join(" ".join(str(task["grid"][i] or "_") for i in row) for row in ROWS)
    return ("Solve 4x4 Sudoku. Fill _ and keep all given digits. Each row, column "
            "and 2x2 box must contain 1, 2, 3, 4 exactly once.\n"
            f"{grid}\nOutput only four rows of four space-separated digits.")


def layout(task):
    if task["family"] == "graph_color":
        return 1, task["vertices"], "123"
    return 4, 4, "1234"


def parse(task, text):
    height, width, digits = layout(task)
    rows = [line.split() for line in text.strip().splitlines()]
    if len(rows) != height or any(len(row) != width for row in rows):
        return None
    words = [word for row in rows for word in row]
    if any(len(w) != 1 or w not in digits for w in words):
        return None
    return list(map(int, words))


def respects_givens(task, values):
    return task["family"] == "graph_color" or all(
        not g or g == v for g, v in zip(task["grid"], values)
    )


def feedback(task, text, mask):
    values = parse(task, text)
    units = checks(task)
    if values is None or not respects_givens(task, values):
        return "FAIL"
    if any(len({values[i] for i in units[k]}) != len(units[k]) for k in mask):
        return "FAIL"
    return "PASS"


def solved(task, text):
    """Re-evaluate against the original problem, independent of any visible result."""
    values = parse(task, text)
    if values is None or not respects_givens(task, values):
        return False
    if task["family"] == "graph_color":
        return all(values[a] != values[b] for a, b in task["edges"])
    return all(sorted(values[i] for i in unit) == [1, 2, 3, 4] for unit in UNITS)
