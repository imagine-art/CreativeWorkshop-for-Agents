"""Tests for the Sudoku maker. They read the drawn digits back and solve every puzzle with a second solver."""
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import typst

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
import sudoku  # noqa: E402

FIRST = "000001900264900000010280050080000007070348020300000090030072040000004265002600000"      # difficulty medium, seed 1


def count_solutions(grid, most=3):
    """All full grids that fit, up to `most`. It shares nothing with the maker: a Sudoku is seen as an exact cover,
    where each square, and each digit of a row, column and box, is to be covered once (Knuth's Algorithm X)."""
    covers = {(row, column, digit): [("square", row, column), ("row", row, digit), ("column", column, digit),
                                     ("box", row // 3, column // 3, digit)]
              for row in range(9) for column in range(9) for digit in range(1, 10)}
    open_ = {}
    for choice, wanted in covers.items():
        for need in wanted:
            open_.setdefault(need, set()).add(choice)

    def take(choice):
        removed = []
        for need in covers[choice]:
            for other in open_[need]:
                for another in covers[other]:
                    if another != need:
                        open_[another].discard(other)
            removed.append(open_.pop(need))
        return removed

    def give_back(choice, removed):
        for need in reversed(covers[choice]):
            open_[need] = removed.pop()
            for other in open_[need]:
                for another in covers[other]:
                    if another != need:
                        open_[another].add(other)

    chosen, found = {}, []

    def search():
        if len(found) >= most:
            return
        if not open_:
            found.append([chosen[row, column] for row in range(9) for column in range(9)])
            return
        need = min(open_, key=lambda need: len(open_[need]))
        for row, column, digit in sorted(open_[need]):
            chosen[row, column] = digit
            removed = take((row, column, digit))
            search()
            give_back((row, column, digit), removed)

    for at, digit in enumerate(grid):
        if digit:
            choice = (at // 9, at % 9, digit)
            if any(need not in open_ for need in covers[choice]):
                return []
            chosen[choice[:2]] = digit
            take(choice)
    search()
    return found


class SudokuTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def call(self, data="Maths club", **settings):
        """The bytes of the PDF and its props, or the error message, from a new process through the protocol."""
        path = os.path.join(self.tmp, "heading.txt")
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.generate.sudoku@1", "settings": settings,
            "inputs": {"heading": {"path": path}}, "output_dir": self.tmp}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"]
        made = reply["result"]["outputs"]["document"]
        with open(made["path"], "rb") as f:
            pdf = f.read()
        self.assertEqual(pdf[:5], b"%PDF-")
        self.assertEqual(made["props"]["bytes"], len(pdf))
        return pdf, made["props"]

    def source(self, text="", **settings):
        """What is handed to the typesetter."""
        written = []

        def compile_(path):
            with open(path, encoding="utf-8") as f:
                written.append(f.read())
            return b"%PDF"
        with mock.patch.object(sudoku.typst, "compile", compile_):
            sudoku.write(text, settings, self.tmp, adapter.UNDATED, adapter._language)
        return written[0]

    def book(self, **settings):
        """[(puzzle, answer, printed digits of the answer)], read from the drawn squares."""
        grids = []
        for part in self.source(**settings).split("breakable: false)[#place(top + left, dx")[1:]:
            grid, bold = [0] * 81, [0] * 81
            for x, y, size, look, digit in re.findall(r'dx: ([\d.]+)mm, dy: ([\d.]+)mm, box\(width: ([\d.]+)mm.*?"baseline", (.*?), "(\d)"\)\)\)\)',
                                                      "#place(top + left, dx" + part):
                at = round(float(y) / float(size)) * 9 + round(float(x) / float(size))
                self.assertEqual(grid[at], 0)
                grid[at] = int(digit)
                bold[at] = int(digit) if "bold" in look else 0
            grids.append((grid, bold))
        count = settings.get("puzzles", 6)
        self.assertEqual(len(grids), 2 * count)
        return [(puzzle, answer, printed) for (puzzle, _), (answer, printed) in zip(grids[:count], grids[count:])]

    def test_the_second_solver_can_count(self):
        full = sudoku._solutions([0] * 81, 1, random.Random(1))[0]
        self.assertEqual(count_solutions(full), [full])
        self.assertEqual(len(count_solutions([0] * 81)), 3)
        self.assertEqual(count_solutions([5, 5] + [0] * 79), [])
        # Two rows of a full grid where two digits can trade places: without them there are two solutions.
        swapped = next([0 if at in (a * 9 + c, a * 9 + d, b * 9 + c, b * 9 + d) else digit for at, digit in enumerate(grid)]
                       for grid in (sudoku._solutions([0] * 81, 1, random.Random(n))[0] for n in range(99))
                       for a in range(9) for b in range(a + 1, a // 3 * 3 + 3) for c in range(9) for d in range(c + 1, 9)
                       if grid[a * 9 + c] == grid[b * 9 + d] and grid[a * 9 + d] == grid[b * 9 + c])
        self.assertEqual(len(count_solutions(swapped)), 2)
        self.assertEqual(len(sudoku._solutions(swapped)), 2)

    def test_every_puzzle_has_exactly_one_solution(self):
        for level in sudoku.LEVELS:
            for seed in (1, 2, 999999):
                for number, (puzzle, answer, printed) in enumerate(self.book(difficulty=level, seed=seed, puzzles=12), 1):
                    with self.subTest(level=level, seed=seed, number=number):
                        self.assertEqual(count_solutions(puzzle), [answer])         # one, and it is the answer in the book
                        self.assertEqual(printed, puzzle)

    def test_each_level_needs_more_than_the_one_before(self):
        fewest = {}
        for level in sudoku.LEVELS:
            puzzles = [puzzle for puzzle, _, _ in self.book(difficulty=level, puzzles=12)]
            solved = [all(sudoku._solved_by(puzzle, way) for puzzle in puzzles) for way in sudoku.WAYS]
            never = [not any(sudoku._solved_by(puzzle, way) for puzzle in puzzles) for way in sudoku.WAYS]
            at = sudoku.LEVELS.index(level)
            self.assertEqual(solved, [n >= at for n in range(3)], level)
            self.assertEqual(never, [n < at for n in range(3)], level)
            for puzzle in puzzles:
                self.assertEqual([bool(digit) for digit in puzzle], [bool(digit) for digit in reversed(puzzle)])    # the pattern turned by 180 degrees
            fewest[level] = min(81 - puzzle.count(0) for puzzle in puzzles)
            self.assertGreaterEqual(fewest[level], sudoku.FEWEST[level])
        self.assertGreater(fewest["easy"], fewest["medium"])

    def test_ways_of_thinking_never_lose_the_answer(self):
        for number in range(15):
            puzzle, answer = sudoku._make("expert", random.Random(f"ways/{number}"))
            grid, left = puzzle[:], sudoku._candidates(puzzle)
            while any(way(grid, left) for way in sudoku.WAYS["hard"]):
                for at, digit in enumerate(answer):
                    self.assertTrue(grid[at] == digit or not grid[at] and left[at] >> digit - 1 & 1)

    def test_the_same_seed_gives_the_same_file(self):
        for level in sudoku.LEVELS:
            with self.subTest(level=level):
                first, second = (self.call(difficulty=level, seed=7, puzzles=3)[0] for _ in range(2))
                self.assertEqual(hashlib.sha256(first).hexdigest(), hashlib.sha256(second).hexdigest())     # comparing the bytes takes minutes if they differ
        self.assertNotEqual(self.call(seed=7)[0], self.call(seed=8)[0])

    def test_the_same_puzzles_on_every_computer(self):
        """A change of this puzzle means that books made before cannot be made again."""
        self.assertEqual("".join(map(str, self.book(difficulty="medium", seed=1)[0][0])), FIRST)

    def test_puzzles_differ_and_a_longer_book_begins_with_the_shorter_one(self):
        longer = [puzzle for puzzle, _, _ in self.book(seed=3, puzzles=25)]
        self.assertEqual(longer[:5], [puzzle for puzzle, _, _ in self.book(seed=3, puzzles=5)])
        others = [puzzle for seed in (4, 5) for puzzle, _, _ in self.book(seed=seed, puzzles=10)]
        self.assertEqual(len({tuple(puzzle) for puzzle in longer + others}), 45)

    def test_one_page_for_each_puzzle_on_every_paper(self):
        heading = "W" * sudoku.LONGEST_HEADING + "".join(f"\n{'Words of a note, ' * 3}" for _ in range(sudoku.NOTE_LINES))
        for paper, (width, high) in sudoku.PAPERS.items():
            for text in ("", heading):
                for count, answers in ((1, 1), (6, 1), (13, 2 if width > 180 else 3)):
                    with self.subTest(paper=paper, count=count, heading=bool(text)):
                        path = os.path.join(self.tmp, "pages.typ")
                        with open(path, "w", encoding="utf-8") as f:
                            f.write(self.source(text, paper=paper, puzzles=count, difficulty="easy"))
                        pages = typst.compile(path, format="png", ppi=20)
                        self.assertEqual(len(pages) if isinstance(pages, list) else 1, count + answers)
                        source = self.source(text, paper=paper, puzzles=count, difficulty="easy")
                        self.assertGreaterEqual(min(map(float, re.findall(r"box\(width: ([\d.]+)mm", source))), 5.4)

    def test_heading_and_note(self):
        source = self.source("Maths club\n\nName: ____\nClass: ____\n", puzzles=2)
        for words in ('"Maths club"', '"Name: ____"', '"Class: ____"'):
            self.assertEqual(source.count(words), 2)
        self.assertIn('"Answers"', source)
        source = self.source("سوڈوکو کی کتاب\n", puzzles=2)
        self.assertIn("جوابات", source)
        self.assertIn('lang: "ur"', source)

    def test_files_of_other_programs_and_words_that_look_like_commands(self):
        for data in (b"", b"\n \n", "Käse".encode("utf-16"), "Käse".encode("utf-8-sig"), "Käse".encode("cp1252"), b"One\r\nTwo\r\n",
                     '#panic("x") \\ " ] $ * _ @a <b> // c\n\x00 #pagebreak() "]'.encode(), "سوڈوکو".encode()):
            with self.subTest(data=data):
                self.assertEqual(self.call(data, puzzles=1, difficulty="easy")[1]["puzzles"], 1)

    def test_clear_messages(self):
        self.assertIn("61 letters", self.call("x" * 61))
        self.assertIn("4 lines at most", self.call("Title" + "\nline" * 5))
        self.assertIn("240 letters", self.call("Title\n" + "x" * 241))


if __name__ == "__main__":
    unittest.main()
