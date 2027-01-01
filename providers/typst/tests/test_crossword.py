"""Tests for the crossword maker. They read the squares back and check every row and column."""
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

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
import crossword  # noqa: E402

SPACE = """planet: Earth is one
Neil Armstrong: The first person on the Moon
rocket: It carries people into space
comet: A ball of ice
Saturn: It has the largest rings
orbit: The path around a star
"""
URDU = "کیلا: ایک پھل\nانگور: گچھوں میں لگتا ہے\nگاجر: ایک سبزی\nانار: لال دانے\nآم: پھلوں کا بادشاہ\n"


class CrosswordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def call(self, data, **settings):
        """The props of a finished PDF, or the error message, through the protocol."""
        path = os.path.join(self.tmp, "words.txt")
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.generate.crossword@1", "settings": settings,
            "inputs": {"words": {"path": path}}, "output_dir": self.tmp}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"]
        made = reply["result"]["outputs"]["document"]
        with open(made["path"], "rb") as f:
            self.assertEqual(f.read(5), b"%PDF-")
        return made["props"]

    def source(self, text, **settings):
        """What is handed to the typesetter."""
        written = []

        def compile_(path):
            with open(path, encoding="utf-8") as f:
                written.append(f.read())
            return b"%PDF"
        with mock.patch.object(crossword.typst, "compile", compile_):
            crossword.write(text, settings, self.tmp, adapter.UNDATED, adapter._language)
        return written[0]

    @staticmethod
    def squares(source):
        """[{(x, y): (number, letter)}] in squares from the left and the top, one for each drawn grid."""
        grids = []
        for part in source.split("breakable: false)[#place(top + left, dx")[1:]:
            grid = {}
            for x, y, cell, inside in re.findall(r"dx: ([\d.]+)mm, dy: ([\d.]+)mm, box\(width: ([\d.]+)mm.*?fill: white\)\[(.*?)\]\)(?=#place\(top \+ left, dx|\])",
                                                 "#place(top + left, dx" + part):
                number, letter = re.search(r'(?:left|right), dx.*?"(\d+)"', inside), re.search(r'center.*?mm, top-edge.*?, "(.+?)"\)\)$', inside)
                grid[round(float(x) / float(cell)), round(float(y) / float(cell))] = (number and int(number[1]), letter and letter[1])
            grids.append(grid)
        return grids

    def check(self, words, board, wide=99, high=99):
        """Every run of two or more letters is one of the words, all hang together, and none is lost on the way."""
        across, down = {}, {}
        for number, (row, column, is_down) in board.placed.items():
            for place, letter in enumerate(words[number]):
                self.assertEqual(board.letters[row + place * is_down, column + place * (not is_down)], letter)
            (down if is_down else across)[row, column] = "".join(words[number])
        for step, wanted in (((0, 1), across), ((1, 0), down)):
            found = {}
            for row, column in board.letters:
                if (row - step[0], column - step[1]) in board.letters:
                    continue
                run, at = "", (row, column)
                while at in board.letters:
                    run, at = run + board.letters[at], (at[0] + step[0], at[1] + step[1])
                if (row + step[0], column + step[1]) in board.letters:
                    found[row, column] = run
            self.assertEqual(found, wanted)
        seen, waiting = set(), [next(iter(board.letters))]
        while waiting:
            row, column = waiting.pop()
            if (row, column) in board.letters and (row, column) not in seen:
                seen.add((row, column))
                waiting += [(row + 1, column), (row - 1, column), (row, column + 1), (row, column - 1)]
        self.assertEqual(seen, set(board.letters))
        rows, columns = {row for row, _ in board.letters}, {column for _, column in board.letters}
        self.assertLessEqual(max(rows) - min(rows) + 1, high)
        self.assertLessEqual(max(columns) - min(columns) + 1, wide)

    def test_only_the_words_can_be_read(self):
        chance = random.Random(5)
        for count in (2, 6, 15, 40, 100):
            for seed in (1, 2):
                with self.subTest(count=count, seed=seed):
                    words = sorted({"".join(chance.choices("EEEAAATTIIONSRHLD", k=chance.randint(2, 11))) for _ in range(count)})
                    words = [list(word) for word in words]
                    board = crossword._arrange(words, 24, 24, seed)
                    self.check(words, board, 24, 24)
                    self.assertGreater(len(board.placed), 1)
        few = [list(word) for word in ("PLANET", "ROCKET", "COMET", "SATURN", "ORBIT", "GRAVITY", "TELESCOPE", "ASTRONAUT")]
        self.assertEqual(len(crossword._arrange(few, 30, 30, 1).placed), 8)

    def test_the_drawn_puzzle_and_its_answers(self):
        empty, filled = self.squares(self.source(SPACE))
        self.assertEqual({at: number for at, (number, _) in empty.items()}, {at: number for at, (number, _) in filled.items()})
        self.assertEqual({letter for _, letter in empty.values()}, {None})
        text = self.source(SPACE)
        for word, clue in (("NEILARMSTRONG", "\u2068The first person on the Moon\u2069 (4, 9)"), ("COMET", "\u2068A ball of ice\u2069 (5)")):
            number, way = self.find(filled, word)
            first, second = text.split('"Down"')
            self.assertIn(f'"{number}")), "{clue}"', first if way == "across" else second)
        numbers = [number for _, (number, _) in sorted(filled.items(), key=lambda item: (item[0][1], item[0][0])) if number]
        self.assertEqual(numbers, list(range(1, len(numbers) + 1)))

    def find(self, grid, word, right=False):
        for (x, y), (number, _) in grid.items():
            if number:
                for way, step in (("across", (-1 if right else 1, 0)), ("down", (0, 1))):
                    if "".join((grid.get((x + step[0] * n, y + step[1] * n)) or ("", ""))[1] for n in range(len(word))) == word:
                        return number, way
        self.fail(f"{word} is not in the puzzle")

    def test_words_from_right_to_left(self):
        source = self.source(URDU)
        grid = self.squares(source)[1]
        for word in ("کیلا", "انگور", "گاجر", "انار"):
            self.find(grid, word, right=True)
        for wanted in ("دائیں سے بائیں", "اوپر سے نیچے", 'lang: "ur"'):
            self.assertIn(wanted, source)
        numbers = [number for _, (number, _) in sorted(grid.items(), key=lambda item: (item[0][1], -item[0][0])) if number]
        self.assertEqual(numbers, list(range(1, len(numbers) + 1)))
        self.assertNotIn("#place(top + left, dx: 0.5", source)
        self.assertEqual(source.count("#place(top + right"), 2 * len(numbers))      # numbers stand in the right corner
        number, way = self.find(grid, "انگور", right=True)
        first, second = source.split('"اوپر سے نیچے"')[:2]
        self.assertIn(f'"{number}")), "\u2068گچھوں میں لگتا ہے\u2069 (5)"', first if way == "across" else second)
        # For learners: Urdu words with English clues.
        source = self.source("کیلا: banana\nانگور: grapes\nگاجر: carrot\nانار: pomegranate\n")
        self.find(self.squares(source)[1], "انگور", right=True)
        self.assertIn('"Across"', source)

    def test_what_stands_in_a_square(self):
        for word, squares in (("Neil Armstrong", "N E I L A R M S T R O N G"), ("rock'n'roll", "R O C K N R O L L"), ("MP3", "M P 3"),
                              ("Straße", "S T R A S S E"), ("élève", "É L È V E"), ("e\u0301te\u0301", "É T É"), ("Ñandú", "Ñ A N D Ú"),
                              ("مُحَمَّد", "م ح م د"), ("كتـــاب", "ك ت ا ب"), ("שָׁלוֹם", "ש ל ו מ"), ("नमस्ते", "न म स्ते"), ("हिन्दी", "हि न्दी")):
            with self.subTest(word=word):
                self.assertEqual(crossword._squares(word, False, "auto"), squares.split())
        self.assertEqual("".join(crossword._squares("Élève Ñandú größe", True, "auto")), "ELEVENANDUGROSSE")
        self.assertEqual("".join(crossword._squares("Œuvre Łódź", True, "auto")), "OEUVRELODZ")
        self.assertEqual(crossword._squares("йод", True, "auto"), ["Й", "О", "Д"])
        self.assertEqual("".join(crossword._squares("ışık iyi", False, "tr")), "IŞIKİYİ")
        self.assertEqual(crossword._squares("آم", True, "auto"), crossword._squares("آم", False, "auto"))

    def test_ways_to_write_a_line(self):
        for line, wanted in (("comet: a ball: of ice", ("comet", "a ball: of ice")), ("comet, a ball, of ice", ("comet", "a ball, of ice")),
                             ("comet\ta ball", ("comet", "a ball")), ("comet - a ball", ("comet", "a ball")), ("comet;a ball", ("comet", "a ball")),
                             ("ice-cream - cold", ("ice-cream", "cold")), ('comet,"a ball, of ""ice"""', ("comet", 'a ball, of "ice"')),
                             ('"Rome, Italy","a city, and a date"', ("Rome, Italy", "a city, and a date")), ("comet", ("comet", "")),
                             ("planet -- Earth", ("planet", "Earth")), ("planet— Earth", ("planet", "Earth")), ("planet -Earth", ("planet", "Earth")),
                             ("planet → Earth", ("planet", "Earth")), ('planet: "a" or "b"', ("planet", '"a" or "b"')), ("1. planet: Earth", ("planet", "Earth")),
                             ("10:30: a time", ("10:30", "a time")), ("3:10 to Yuma: a film", ("3:10 to Yuma", "a film")), ("| planet | Earth |", ("planet", "Earth")),
                             ("سیب، ایک پھل", ("سیب", "ایک پھل")), ("comet：a ball", ("comet", "a ball")), ('"comet": a ball', ("comet", "a ball"))):
            with self.subTest(line=line):
                self.assertEqual(crossword._split(line), wanted)

    def test_easier_puzzles(self):
        first = self.squares(self.source(SPACE, hints="first-letters"))[0]
        for number, letter in first.values():
            self.assertEqual(letter is None, number is None)
        self.assertIn("comet, Neil Armstrong, orbit, planet, rocket, Saturn", self.source(SPACE, hints="word-list"))
        bare = self.source("planet\nrocket\ncomet\n")
        self.assertIn("comet, planet, rocket", bare)
        self.assertNotIn("Across", bare)
        self.assertNotIn("(5)", self.source(SPACE, lengths=False))
        self.assertEqual(len(self.squares(self.source(SPACE, answers=False))), 1)

    def test_several_puzzles(self):
        text = "comet: ice\nplanet: Earth\n# Food\nrice: white\ncurry: hot\n#Empty\n\n# Animals\ncat: meows\ntiger: roars\n"
        source = self.source(text, title="Sky")
        self.assertEqual([len(grid) for grid in self.squares(source)][:3], [10, 8, 7])
        self.assertEqual(source.count("#pagebreak()"), 3)
        for title in ('"Sky"', '"Food"', '"Animals"'):
            self.assertEqual(source.count(title), 2)
        self.assertNotIn("Empty", source)

    def test_words_without_a_place_are_named(self):
        props = self.call("comet: a\nplanet: b\nfuzzy: c\n")
        self.assertEqual(props["words"], 2)
        self.assertIn("fuzzy", props["warnings"][0])
        self.assertNotIn("warnings", self.call(SPACE))

    def test_missing_clues_are_named(self):
        self.assertIn("no clue for rocket", self.call("planet: a\nrocket\ncomet: b\n")["warnings"][0])
        self.assertNotIn("warnings", self.call("planet\nrocket\ncomet\n"))
        self.assertEqual(self.call("#comet: a\nplanet: b\n")["words"], 2)

    def test_squares_and_numbers_can_be_read(self):
        words = [word.upper() for word in ("".join(random.Random(n).choices("EEEAAATTIIONSRHLD", k=4 + n % 6)) for n in range(60))]
        for paper, (width, _) in crossword.PAPERS.items():
            with self.subTest(paper=paper):
                source = self.source("\n".join(dict.fromkeys(words)), paper=paper, answers=False)
                self.assertGreaterEqual(min(map(float, re.findall(r"box\(width: ([\d.]+)mm", source))), 5.4)
                self.assertGreaterEqual(min(map(float, re.findall(r"text\(size: ([\d.]+)mm", source))), 1.89)

    def test_hard_lists_end_soon(self):
        chance = random.Random(1)
        words = [chance.choices("AB", k=24) for _ in range(60)]
        board = crossword._arrange(words, 40, 40, 1)
        self.check(words, board, 40, 40)
        self.assertLessEqual(board.tried, 60 * 60 * crossword.TRIES_PER_WORD)

    def test_long_addresses_are_broken(self):
        self.assertIn("\u200b", self.source("planet: https://example.com/" + "a" * 90 + "\ncomet: ice\n"))

    def test_turkish_is_found_by_its_letters(self):
        source = self.source("ışık: a\ndiş: b\nşiir: c\nkış: d\n")
        self.assertIn("Soldan sağa", source)
        self.find(self.squares(source)[1], "ŞİİR")

    def test_the_same_list_gives_the_same_file(self):
        def made(**settings):
            self.call(SPACE, **settings)
            with open(os.path.join(self.tmp, "crossword.pdf"), "rb") as f:
                return f.read()
        self.assertEqual(made(), made())
        self.assertNotEqual(made(), made(arrangement=2))

    def test_files_of_other_programs(self):
        for data in (SPACE.encode("utf-16"), SPACE.encode("utf-8-sig"), SPACE.replace("\n", "\r\n").encode(), SPACE.replace("\n", "\r").encode(),
                     SPACE.replace(": ", ",").encode(), (SPACE + ",\n,\n").encode(), "Käse: gelb\nEsel: grau\nKeks: süß\n".encode("cp1252")):
            with self.subTest(data=data[:20]):
                self.assertGreater(self.call(data)["words"], 2)

    def test_words_stay_words(self):
        """Nothing in the list is taken for a command of the typesetter."""
        self.assertEqual(self.call('comet: #panic("x") \\ " ] $ * _ @a <b> // c\nplanet: \x00 \u202e end\n#pagebreak() "]\ncat: a\ntar: b\n')["words"], 4)

    def test_all_papers_and_a_long_list(self):
        words = ["".join(random.Random(n).choices("EEEAAATTIIONSRHLD", k=4 + n % 8)) for n in range(60)]
        text = "\n".join(f"{word}: a clue with some words that is long enough to need a second line" for word in dict.fromkeys(words))
        for paper in crossword.PAPERS:
            with self.subTest(paper=paper):
                self.assertGreater(self.call(text, paper=paper)["words"], 30)

    def test_clear_messages(self):
        for text, wanted in (("", "no words"), ("# Title\n", "no words"), ("comet: a\nx: b\n", "line 2"), ("comet: a\nComet: b\n", "twice"),
                             ("cat: a\ndog: b\n", "letters in common"), ("a clue without any mark that is far too long for one word", "more than 28"),
                             ("\n".join(f"{chr(97 + n // 26)}{chr(97 + n % 26)}e: x" for n in range(101)), "100 words")):
            with self.subTest(text=text[:30]):
                self.assertIn(wanted, self.call(text))
        self.assertIn("room", self.call(SPACE, size=3))


if __name__ == "__main__":
    unittest.main()
