"""Regenerate public problems only. Run with reasoning-gym==0.1.25."""

import json
from importlib.metadata import version

from puzzles import FIXTURES, checks


def generate():
    if version("reasoning-gym") != "0.1.25":
        raise RuntimeError("expected reasoning-gym==0.1.25")
    from reasoning_gym import create_dataset

    for level, n, blanks in [("easy", 6, 8), ("hard", 9, 10)]:
        for family, options in [
            ("graph_color", dict(min_num_vertices=n, max_num_vertices=n,
                                 edge_probability=0.4, num_colors=3)),
            ("mini_sudoku", dict(min_empty=blanks, max_empty=blanks)),
        ]:
            kept = 0
            for seed in range(1, 101):
                puzzle = create_dataset(family, seed=seed, size=1, **options)[0]["metadata"]["puzzle"]
                task = dict(family=family, level=level, seed=seed)
                if family == "graph_color":
                    task.update(vertices=n, edges=puzzle["edges"])
                else:
                    task["grid"] = sum(puzzle, [])
                    if task["grid"].count(0) != blanks:
                        continue
                try:
                    checks(task)
                except ValueError:
                    continue
                yield json.dumps(task) + "\n"
                kept += 1
                if kept == 3:
                    break
            else:
                raise RuntimeError("too few nontrivial puzzles")


if __name__ == "__main__":
    FIXTURES.write_text("".join(generate()))
