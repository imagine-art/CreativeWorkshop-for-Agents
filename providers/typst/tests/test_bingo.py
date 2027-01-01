"""Tests for the bingo cards. They play the game with what is on the pages."""
import json
import os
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
import bingo  # noqa: E402

WORDS = [f"word{number}" for number in range(40)]
URDU = "سیب انگور آم کیلا گاجر مالٹا آلو انار امرود تربوز خربوزہ پیاز ٹماٹر مرچ لیموں کھیرا".split()


class BingoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def call(self, data, **settings):
        """The props of a finished PDF, or the error message."""
        path = os.path.join(self.tmp, "words.txt")
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else "\n".join(data).encode("utf-8"))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.generate.bingo@1", "settings": settings, "inputs": {"words": {"path": path}}, "output_dir": self.tmp}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"]
        with open(reply["result"]["outputs"]["document"]["path"], "rb") as f:
            self.assertEqual(f.read(5), b"%PDF-")
        return reply["result"]["outputs"]["document"]["props"]

    def pages(self, words, **settings):
        """(cards as rows of words, the words in calling order, the source, the props)."""
        written = []

        def compile_(path):
            with open(path, encoding="utf-8") as f:
                written.append(f.read())
            return b"%PDF"
        with mock.patch.object(bingo.typst, "compile", compile_):
            props = bingo.write("\n".join(words), settings, self.tmp, adapter.UNDATED, adapter._language)["document"]["props"]
        source, size = written[0], settings.get("size", 5)
        names = {number: word for number, word in re.findall(r'#let w(\d+) = fit\("(.*?)"', source)}
        cards = []
        for block in source.split("#table(columns")[1:settings.get("cards", 24) + 1]:
            squares = [names[found[1:]] if found[0] == "w" else None
                       for found in re.findall(r'(w\d+|text\(size: [\d.]+mm, "★"\)|fit\("FREE")', block.split("stroke: 0.8pt, ")[1].split("#align(end")[0])]
            self.assertEqual(len(squares), size * size)
            cards.append([squares[at:at + size] for at in range(0, size * size, size)])
        called = re.findall(r'\*(\d+)\* #h\(1mm\) #"(.*?)"\]', source)
        self.assertEqual([int(turn) for turn, _ in called], list(range(1, len(called) + 1)))
        return cards, [word for _, word in called], source, props

    @staticmethod
    def play(cards, order):
        """After how many words each card has its first line."""
        ends = []
        for card in cards:
            size = len(card)
            lines = [*card, *zip(*card), [card[at][at] for at in range(size)], [card[at][size - 1 - at] for at in range(size)]]
            heard = set()
            for turn, word in enumerate(order, 1):
                heard.add(word)
                if any(all(square is None or square in heard for square in line) for line in lines):
                    ends.append(turn)
                    break
        return ends

    def test_the_game_has_the_winner_that_the_sheet_names(self):
        for size, cards, count in ((5, 24, 40), (5, 200, 40), (4, 30, 20), (3, 60, 12), (5, 1, 24)):
            with self.subTest(size=size, cards=cards):
                made, order, source, props = self.pages(WORDS[:count], size=size, cards=cards)
                self.assertEqual(len(made), cards)
                self.assertEqual(sorted(order), sorted(WORDS[:count]))
                ends = self.play(made, order)
                self.assertEqual(ends.count(min(ends)), 1)
                self.assertEqual((props["first_winner"], props["calls_to_win"]), (ends.index(min(ends)) + 1, min(ends)))
                self.assertIn(f"Card {props['first_winner']} wins first, after {min(ends)} words", source)

    def test_cards_that_win_together_are_named(self):
        made, order, source, props = self.pages(WORDS[:8], size=3, cards=200)
        ends = self.play(made, order)
        first = [str(number) for number, end in enumerate(ends, 1) if end == min(ends)]
        self.assertGreater(len(first), 1)
        self.assertIn(f"Cards {', '.join(first)} win together, after {min(ends)} words", source)
        self.assertIsNone(props["first_winner"])
        self.assertIn(f"{len(first)} cards have the first", props["warnings"][0])
        for texts in bingo.SAYS.values():
            for text in texts[1:]:
                self.assertEqual(sorted(re.findall(r"{(\w+)}", text)), ["card", "count"])

    def test_cards_are_whole_and_different(self):
        for size, count, free in ((5, 40, True), (5, 25, False), (5, 24, True), (4, 16, True), (3, 8, True), (3, 9, False)):
            with self.subTest(size=size, free=free):
                cards = self.pages(WORDS[:count], size=size, cards=100, free=free)[0]
                self.assertEqual(len({str(card) for card in cards}), 100)
                for card in cards:
                    squares = [square for row in card for square in row]
                    words = [square for square in squares if square]
                    self.assertEqual(len(set(words)), len(words))
                    self.assertEqual([at for at, square in enumerate(squares) if square is None], [size * size // 2] if free and size % 2 else [])
        sets = {frozenset(square for row in card for square in row) for card in self.pages(WORDS, cards=200)[0]}
        self.assertEqual(len(sets), 200)            # with enough words, no two cards hold the same ones

    def test_all_words_get_their_turn(self):
        cards = self.pages(WORDS, cards=60)[0]
        used = [sum(word in row for card in cards for row in card) for word in WORDS]
        self.assertGreater(min(used), 20)           # 36 on average

    def test_the_title(self):
        def above(words=(), **settings):
            source = self.pages([*words, *WORDS], **settings)[2]
            return re.findall(r'weight: "bold", "(.)"\)', source.split("#table(")[0]), re.search(r'#box\(.*?fit\("(.*?)"', source.split("#table(")[0])
        self.assertEqual(above(), (list("BINGO"), None))
        self.assertEqual(above(title="LOTTO")[0], list("LOTTO"))
        self.assertEqual(above(title="CAT", size=3)[0], list("CAT"))
        self.assertEqual(above(["# Animals"])[1][1], "Animals")
        self.assertEqual(above(["# Animals"], title="Zoo day")[1][1], "Zoo day")
        self.assertEqual(above(size=4)[1][1], "BINGO")
        self.assertEqual(above(title="پھل", size=3)[1][1], "پھل")          # joined letters stay together
        self.assertEqual(above(title="हिन्दी", size=3)[1][1], "हिन्दी")
        urdu = self.pages(URDU, size=3)[2]
        self.assertIn('fit("BINGO"', self.pages([*URDU, *(word + "ا" for word in URDU)])[2])      # not from right to left
        self.assertNotIn('weight: "bold", "B"', urdu)
        hebrew = [f"שלום{number}" for number in range(30)]
        self.assertEqual(re.findall(r'weight: "bold", "(.)"\)', self.pages(hebrew, title="בינגו", cards=1)[2]), list("בינגו"))

    def test_quoted_ordinals_stay_on_the_caller_sheet(self):
        labels = [f"{n}. Advent" for n in range(1, 5)]
        _, order, _, props = self.pages([f'"{label}"' for label in labels] + WORDS, cards=4)
        self.assertCountEqual(order, labels + WORDS)
        self.assertEqual(props["words"], len(labels) + len(WORDS))

    def test_reading_lists(self):
        title, words, notes = bingo.read('\ufeff# Food\r\nRice \r\n\r\nrice\r\n"Fish, fried",\r\nTea,,\r\n,,\r\n#1 cake\r\n"say ""hi"""\r\n   green   tea\r\n')
        self.assertEqual((title, words, notes), ("Food", ["Rice", "Fish, fried", "Tea", "#1 cake", 'say "hi"', "green tea"], ["1 repeated line was left out"]))
        self.assertEqual(bingo.read('# "Pets",\n1. cat\n- dog\n"cat" and "dog"\n# More\n10 cows\n')[:2], ("Pets", ["cat", "dog", '"cat" and "dog"', "10 cows"]))
        self.assertIn("left out: More", bingo.read("cat\n# More\ndog")[2][0])
        self.assertIsNone(bingo.read("cat\n# More\ndog")[0])
        text = "\n".join(WORDS)
        for data in (text.encode("utf-16"), text.replace("\n", "\r").encode(), text.replace("\n", ";\r\n").encode("utf-8-sig")):
            self.assertEqual(self.call(data)["words"], 40)
        self.assertIn("1 repeated line", self.call([*WORDS, "WORD3"])["warnings"][0])

    def test_right_to_left(self):
        source = self.pages(URDU, size=4)[2]
        for wanted in ('lang: "ur"', "الفاظ اس ترتیب سے پکاریں", "سب سے پہلے جیتتا ہے"):
            self.assertIn(wanted, source)
        self.assertIn("Karte", self.pages(WORDS, language="de")[2])
        self.assertEqual(self.call(URDU, size=4, per_page=4)["words"], 16)

    def test_pages(self):
        for paper, per_page, wanted in (("a4", 2, (841.89, 595.28)), ("a4", 1, (595.28, 841.89)), ("letter", 4, (612, 792)), ("a5", 2, (595.28, 419.53))):
            with self.subTest(paper=paper, per_page=per_page):
                self.call(WORDS, paper=paper, per_page=per_page, cards=8, caller=False)
                with open(os.path.join(self.tmp, "bingo.pdf"), "rb") as f:
                    boxes = re.findall(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)", f.read())
                self.assertEqual(len(boxes), 8 // per_page)
                for box in boxes:
                    self.assertAlmostEqual(float(box[0]), wanted[0], delta=1)
                    self.assertAlmostEqual(float(box[1]), wanted[1], delta=1)
        source = self.pages(WORDS, slips=True, caller=False)[2]
        self.assertNotIn("wins first", source)
        self.assertEqual(set(re.findall(r'fit\("(word\d+)"', source.split("dashed")[1])), set(WORDS))

    def test_words_are_not_commands(self):
        nasty = ['#panic("x")', "a\\b", "$x$", "] #hello [", "*bold*", "@ref", '"', "<b>", "// no", "\x00zero", "Supercalifragilisticexpialidocious", "x" * 60]
        self.assertEqual(self.call([*nasty, *WORDS], size=5, slips=True, free_text='#"', title="#t")["words"], 52)

    def test_the_same_list_gives_the_same_cards(self):
        def made(**settings):
            self.call(WORDS, **settings)
            with open(os.path.join(self.tmp, "bingo.pdf"), "rb") as f:
                return f.read()
        self.assertEqual(made(), made())
        self.assertNotEqual(made(), made(seed=2))

    def test_clear_messages(self):
        for words, wanted in ((WORDS[:23], "needs 24"), ([], "0 different words"), (["x" * 61], "line 1"), ([f"w{n}" for n in range(301)], "more than 300")):
            with self.subTest(wanted=wanted):
                self.assertIn(wanted, self.call(words))
        self.assertIn("the title has 61", self.call(WORDS, title="t" * 61))
        self.assertIn("free square has 61", self.call(WORDS, free_text="t" * 61))


if __name__ == "__main__":
    unittest.main()
