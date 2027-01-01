"""Provider tests for pictures of source code, run inside the tool's own environment.

    .cw/envs/pygments/bin/python -I providers/pygments/tests/test_adapter.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402

GREETING = os.path.join(ROOT, "conformance", "fixtures", "text", "greeting.js")
SVG = "{http://www.w3.org/2000/svg}"
CODE = "def one():\n    return 1\n\n\ndef two():\n    return 'two'\n"


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, content, name="code.py"):
        path = os.path.join(self.folder, name)
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())
        return path

    def draw(self, content, name="code.py", font=None, **settings):
        result = adapter.draw(self.file(content, name), font, settings, self.folder)["vector"]
        with open(result["path"], encoding="utf-8") as f:
            source = f.read()
        return ET.fromstring(source), source, result["props"]

    def stops(self, code, *args, **settings):
        with self.assertRaises(adapter.Stop) as caught:
            self.draw(*args, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return str(caught.exception)


def spots(root):
    """(colour, left, right, top, bottom) of every run of letters."""
    out = []
    for path in root.iter(SVG + "path"):
        x = [float(n) for n in re.findall(r"[ML](-?[\d.]+)", path.get("d"))]
        y = [float(n) for n in re.findall(r"[ML]-?[\d.]+[ ,](-?[\d.]+)", path.get("d"))]
        out.append((path.get("fill"), min(x), max(x), min(y), max(y)))
    return out


class PictureTests(Files):
    def test_words_are_coloured_by_their_kind(self):
        root, source, props = self.draw("x = 'text'  # remark\n")
        self.assertEqual(props["language"], "Python")
        self.assertGreaterEqual(len({colour for colour, *_ in spots(root)}), 4)
        self.assertFalse(list(root.iter(SVG + "text")))
        plain = self.draw("x = 'text'  # remark\n", language="text")
        self.assertEqual(len({colour for colour, *_ in spots(plain[0])}), 1)

    def test_language(self):
        self.assertEqual(self.draw("let a = 1", "a.js")[2]["language"], "JavaScript")
        self.assertEqual(self.draw("#!/bin/bash\necho hi", "a")[2]["language"], "Bash")
        self.assertEqual(self.draw("hello there", "a.txt")[2]["language"], "Text only")
        self.assertEqual(self.draw("x", "a.txt", language="Rust")[2]["language"], "Rust")
        self.stops("setting.invalid", "x", language="klingon")

    def test_yaml_tokens_inherit_their_parent_style(self):
        root, _, props = self.draw("name: workshop", "a.yaml")
        self.assertEqual(props["language"], "YAML")
        self.assertTrue(spots(root))

    def test_letters_stand_on_a_grid(self):
        first, second = (spots(self.draw(text, "a.txt", window=False, margin=0)[0])[0] for text in ("H\n", "    H\n"))
        self.assertAlmostEqual(second[1] - first[1], 4 * 0.6 * 24, delta=0.1)
        tab = spots(self.draw("\tH\n", "a.txt", window=False, margin=0)[0])[0]
        self.assertAlmostEqual(tab[1], second[1], delta=0.1)
        after = spots(self.draw("ab\tH\n", "a.txt", window=False, margin=0)[0])[0]
        self.assertAlmostEqual(after[2], second[2], delta=0.1)           # a tab goes to the next stop

    def test_chosen_lines_keep_their_numbers(self):
        root, _, props = self.draw(CODE, lines="5-6", line_numbers=True)
        self.assertEqual(props["lines"], 2)
        self.assertEqual(self.draw(CODE, lines="1,5-99")[2]["lines"], 3)
        self.assertIn("6", self.stops("setting.invalid", CODE, lines="9"))
        for words in ("0", "3-1", "a", "-2"):
            with self.subTest(words):
                self.stops("setting.invalid", CODE, lines=words)

    def test_a_text_over_several_lines_keeps_its_colour_when_cut(self):
        whole = '"""\nremark\n"""\nx = 1\n'
        colour = spots(self.draw(whole, lines="1")[0])[0][0]
        self.assertEqual(spots(self.draw(whole, lines="2")[0])[0][0], colour)

    def test_highlight_lies_behind_the_line(self):
        plain, marked = self.draw(CODE)[0], self.draw(CODE, highlight="2,6")[0]
        extra = len(list(marked.iter(SVG + "rect"))) - len(list(plain.iter(SVG + "rect")))
        self.assertEqual(extra, 4)          # a band and its edge for each
        band = list(marked.iter(SVG + "rect"))[2]
        _, _, _, top, bottom = spots(marked)[3]
        self.assertTrue(float(band.get("y")) < top < bottom < float(band.get("y")) + float(band.get("height")))

    def test_everything_fits_into_the_window(self):
        long = "value = " + "x" * 90 + "\n"
        for settings in ({}, {"line_numbers": True}, {"wrap": 30}, {"title": "a rather long title for a small piece of code"}, {"margin": 0, "window": False}):
            for text in (long, "a\n"):
                with self.subTest(settings, text=text[:5]):
                    root = self.draw(text, **settings)[0]
                    window = next(rect for rect in root.iter(SVG + "rect") if not rect.get("fill").startswith("url"))
                    left, top = float(window.get("x")), float(window.get("y"))
                    for _, x, right, y, bottom in spots(root):
                        self.assertGreater(x, left)
                        self.assertLess(right, left + float(window.get("width")))
                        self.assertGreater(y, top)
                        self.assertLess(bottom, top + float(window.get("height")))

    def test_long_lines_wrap_at_spaces_and_lose_nothing(self):
        style = adapter.get_style_by_name("one-dark")
        text = "alpha beta gamma delta " + "x" * 25
        rows = adapter.lay_out(adapter.find_lexer("text", "", text), text, style, 4, 12)
        drawn = ["".join(item[0] for item in row) for _, row in rows]
        self.assertEqual("".join(drawn), text)
        self.assertEqual(drawn[:2], ["alpha beta ", "gamma delta "])
        self.assertLessEqual(max(map(len, drawn)), 12)
        self.assertEqual([number for number, _ in rows], [1] + [None] * (len(rows) - 1))

    def test_backdrop(self):
        self.assertIn("linearGradient", self.draw("x")[1])
        self.assertIn('fill="#112233"', self.draw("x", backdrop="#123, #456")[1].replace('stop-color', 'fill'))
        self.assertEqual(len(list(self.draw("x", backdrop="transparent")[0].iter(SVG + "rect"))), 1)
        for bad in ("pink", "#12", "#111,#222,#333"):
            with self.subTest(bad):
                self.stops("setting.invalid", "x", backdrop=bad)

    def test_every_theme_can_be_read(self):
        def light(colour):
            parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            parts = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
            return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]
        for theme in adapter.THEMES:
            with self.subTest(theme):
                root = self.draw("name = 1\n", theme=theme)[0]
                paper = light(list(root.iter(SVG + "rect"))[1].get("fill"))
                ink = light(spots(root)[0][0])
                self.assertGreater((max(paper, ink) + 0.05) / (min(paper, ink) + 0.05), 4)

    def test_signs_in_titles_and_code(self):
        root, _, _ = self.draw('if a < b && c: "<&>"\n', title='<a> & "b"')
        self.assertEqual(root.find(SVG + "title").text, '<a> & "b"')

    def test_the_same_code_gives_the_same_file(self):
        self.assertEqual(self.draw(CODE)[1], self.draw(CODE)[1])


class LetterTests(Files):
    def test_names_the_line_with_a_letter_it_cannot_draw(self):
        said = self.stops("font.missing-letter", "a = 1\nb = '東'\n")
        self.assertIn("line 2", said)
        self.assertIn("東", said)
        self.assertIn("line 1", self.stops("code.right-to-left", "a = 'سلام'\n"))

    def test_another_font_helps_out(self):
        greek = os.path.join(ROOT, "conformance", "fixtures", "font", "greek.ttf")
        self.assertEqual(self.draw("a = 1", font=greek)[1], self.draw("a = 1")[1])       # the usual font stays the first choice
        self.stops("font.unusable", "a = 1", font=self.file("x", "font.ttf"))

    def test_accents_and_wide_letters(self):
        self.assertEqual([adapter.cells_of(letter) for letter in "a東\u0301é"], [1, 2, 0, 1])
        self.draw("a = 'e\u0301 é ñ Ж Ω → ─'\n")

    def test_signs_that_choose_a_form_are_not_missing_letters(self):
        for selector in "\ufe0e\ufe0f\U000e0100":
            self.assertEqual(adapter.cells_of(selector), 0)
            self.assertEqual(self.draw(f"print('©{selector} 1{selector}')\n")[1], self.draw("print('© 1')\n")[1])
        self.assertIn("東", self.stops("font.missing-letter", "a = '東\ufe00'\n"))

    def test_files_that_are_not_code(self):
        for code, content in (("code.not-text", b"\x89PNG\r\n\x1a\n\0"), ("code.not-text", b"a\0b"), ("code.empty", ""), ("code.empty", "\n \n")):
            with self.subTest(content):
                self.stops(code, content)
        self.stops("code.too-long", "x\n" * 2001)
        self.assertEqual(self.draw("x = 1\r\ny = 2\r\n".encode("utf-16"))[2]["lines"], 2)


class ProtocolTests(Files):
    def test_speaks_the_protocol(self):
        call = {"capability": "design.typeset.code@1", "settings": {}, "output_dir": self.folder}
        requests = [{"id": 1, "method": "describe"}, {"id": 2, "method": "sing"},
                    {"id": 3, "method": "invoke", "params": {**call, "inputs": {"source": {"path": GREETING}}}},
                    {"id": 4, "method": "invoke", "params": {**call, "inputs": {"source": {"path": self.file("")}}}}]
        done = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(map(json.dumps, requests)), capture_output=True, text=True, encoding="utf-8")
        answers = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(answers[0]["result"]["bindings"], ["design.typeset.code@1"])
        self.assertEqual(answers[1]["error"]["data"]["code"], "protocol.unknown-method")
        self.assertEqual(answers[2]["result"]["outputs"]["vector"]["props"]["language"], "JavaScript")
        self.assertEqual(answers[3]["error"]["data"]["code"], "code.empty")


if __name__ == "__main__":
    unittest.main()
