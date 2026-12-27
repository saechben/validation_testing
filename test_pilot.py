import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from local_mlx import alphabet_by_position, format_sampler, load_local
from pilot import compare, summarize
from puzzles import COVERAGES, checks, feedback, layout, masks, parse, prompt, solved, tasks

GRAPH, SUDOKU = tasks("easy", 1)
COLOR = "1 1 1 2 2 1"
GRID = "2 1 4 3\n4 3 1 2\n1 2 3 4\n3 4 2 1"


class Validation(unittest.TestCase):
    def test_graph_accepts_alternatives_and_checks_every_edge(self):
        for colors in itertools.product(range(1, 4), repeat=6):
            text = " ".join(map(str, colors))
            valid = all(colors[i] != colors[j] for i, j in GRAPH["edges"])
            self.assertEqual(solved(GRAPH, text), valid)
            self.assertEqual(feedback(GRAPH, text, masks(GRAPH, 0)[100]) == "PASS", valid)
        self.assertTrue(solved(GRAPH, "2 2 2 1 1 3"))

    def test_sudoku(self):
        self.assertTrue(solved(SUDOKU, GRID))
        # Latin square with invalid boxes that preserves all these givens.
        puzzle = dict(SUDOKU, grid=[1] + [0] * 15)
        latin = "1 2 3 4\n2 3 4 1\n3 4 1 2\n4 1 2 3"
        self.assertEqual(feedback(puzzle, latin, range(8)), "PASS")
        self.assertFalse(solved(puzzle, latin))
        self.assertEqual(feedback(puzzle, latin, range(12)), "FAIL")
        for bad in (GRID.replace("2 1 4 3", "2 4 1 3"), GRID.replace("4 3 1 2", "4 3 1 3")):
            self.assertFalse(solved(SUDOKU, bad))

    def test_format_and_givens_always_checked(self):
        swapped = GRID.translate(str.maketrans("12", "21"))
        for task, candidates in [
            (GRAPH, ["", COLOR[:-2], COLOR + " 1", COLOR + ".", "1 1 1\n2 2 1",
                     "4 1 1 2 2 1", "01 1 1 2 2 1", "１ 1 1 2 2 1", "Answer: " + COLOR]),
            (SUDOKU, [swapped, GRID.replace("4", "0"), GRID.replace("\n", " "), GRID + "\n1"]),
        ]:
            for candidate in candidates:
                self.assertFalse(solved(task, candidate))
                for mask in masks(task, 0).values():
                    self.assertEqual(feedback(task, candidate, mask), "FAIL")

    def test_nested_nontrivial_checks(self):
        for level in ("easy", "hard"):
            for task in tasks(level, 3):
                order = masks(task, 91)
                self.assertEqual(order, masks(task, 91))
                self.assertNotEqual(order, masks(task, 92))
                n = len(checks(task))
                self.assertEqual(sorted(order[100]), list(range(n)))
                for p, subset in order.items():
                    self.assertEqual(subset, order[100][:(n * p + 99) // 100])
        for bad in (dict(GRAPH, edges=[]), dict(SUDOKU, grid=[1]*16), dict(SUDOKU, grid=[0]*16)):
            with self.assertRaises(ValueError):
                list(compare(bad, 0, None))


class Protocol(unittest.TestCase):
    def test_actual_model_inputs_and_private_grading(self):
        calls = []
        bad = "1 2 2 3 1 2"

        def fake(messages):
            calls.append(messages)
            yield bad if len(messages) == 1 else COLOR, 10, 5

        task = dict(GRAPH, answer="secret", metadata="private", score=123, mask="secret")
        rows = list(compare(task, 0, fake))
        self.assertEqual([r["coverage"] for r in rows], list(COVERAGES))
        self.assertEqual([r["solved"] for r in rows], [True, False, False, False, True])
        self.assertEqual(len(calls), 3)  # shared draft, blind, full
        public = ("Color vertices 0 through 5 with colors 1, 2 or 3. Endpoints of each edge must "
                  "differ. Edges: (0,3) (0,4) (1,3) (1,4) (2,4) (4,5)\n"
                  "Output only 6 space-separated color digits in vertex order on one line.")
        self.assertEqual(calls[0], [{"role": "user", "content": public}])
        for call, prefix in zip(calls[1:], ("", "FAIL\n")):
            self.assertEqual(call, calls[0] + [
                {"role": "assistant", "content": bad},
                {"role": "user", "content": prefix + "Review your answer and give your final answer in the same format."},
            ])
        self.assertEqual(summarize(rows[1:4])["false_passes"], 3)
        self.assertEqual(summarize(rows[:1])["tokens_per_solve"], 30)
        self.assertEqual(summarize(rows)["tokens_per_solve"], 105 / 2)
        self.assertEqual(summarize(rows[1:4])["seconds_per_solve"], None)

    def test_blind_revises_correct_answer_and_sudoku_prompt_is_public(self):
        def fake(messages):
            yield GRID if len(messages) == 1 else "?", 50, 20

        task = dict(SUDOKU, solution=GRID, metadata={"mask": "secret"})
        rows = list(compare(task, 0, fake))
        self.assertEqual(prompt(task), prompt(SUDOKU))
        self.assertNotIn(GRID, prompt(task))
        self.assertFalse(rows[0]["solved"])
        self.assertEqual([a["feedback"] for a in rows[0]["attempts"]], [None, None])
        self.assertTrue(all(r["solved"] and len(r["attempts"]) == 1 for r in rows[1:]))

    def test_failure_retains_usage_without_scoring_partial_output(self):
        def broken(messages):
            yield COLOR, 7, 11
            raise RuntimeError("interrupted")

        rows = list(compare(GRAPH, 0, broken))
        for row in rows:
            self.assertFalse(row["solved"])
            call, = row["attempts"]
            self.assertEqual(call["output_tokens"], 11)
            self.assertEqual(call["output"], COLOR)
            self.assertIsNone(call["feedback"])
            self.assertIn("interrupted", call["error"])
        self.assertIsNone(summarize(rows)["tokens_per_solve"])

    def test_offline_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            cli = Path(__file__).with_name("pilot.py")
            subprocess.run([sys.executable, "-B", "-S", str(cli), "--out", folder, "demo"],
                           check=True, capture_output=True)
            log, = Path(folder).glob("demo-*.jsonl")
            data = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(data[0]["mode"], "demo")
        self.assertEqual(len(data), 1 + 30 + 5)
        stats = [r["summary"] for r in data if "summary" in r]
        self.assertEqual([s["solves"] for s in stats], [4, 2, 3, 3, 4])
        self.assertEqual([s["malformed"] for s in stats], [2] * 5)
        self.assertEqual([s["wrong"] for s in stats], [0, 2, 1, 1, 0])
        self.assertEqual([s["passes"] for s in stats], [0, 4, 4, 4, 4])
        self.assertEqual([s["false_passes"] for s in stats], [0, 2, 1, 1, 0])

    def test_format_only_decoding_does_not_enforce_rules_or_givens(self):
        class Tokenizer:
            eos_token_id = 0

            def encode(self, symbol, **kwargs):
                return [ord(symbol)]

            def decode(self, ids):
                return chr(ids[0])

        class Arrays:
            array = list

            @staticmethod
            def take(values, indices, axis=None):
                return [values[i] for i in indices]

            @staticmethod
            def argmax(values, axis):
                return [values.index(max(values))]

        for task in (GRAPH, SUDOKU):
            positions = alphabet_by_position(*layout(task))
            for digit in layout(task)[2]:
                sample = format_sampler(Arrays, Tokenizer(), positions)
                scores = [0] * 128
                scores[ord("x")] = 10
                scores[ord(digit)] = 9
                candidate = "".join(chr(sample(scores)[0]) for _ in positions)
                self.assertEqual(parse(task, candidate), [int(digit)] * len(candidate.split()))
                self.assertFalse(solved(task, candidate))
                self.assertEqual(sample(scores), [0])

    def test_reject_remote_or_custom_model_before_importing_mlx(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaisesRegex(ValueError, "existing local"):
                load_local(path / "nonexistent", 64)
            config = dict(model_type="qwen3", quantization=dict(bits=4), model_file="custom.py")
            (path / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "built-in"):
                load_local(path, 64)
