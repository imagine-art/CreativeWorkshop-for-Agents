"""Provider tests for formulas, run inside the tool's own environment.

    .cw/envs/ziamath/bin/python -I providers/ziamath/tests/test_adapter.py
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

STEPS = os.path.join(ROOT, "conformance", "fixtures", "text", "steps.tex")
SVG = "{http://www.w3.org/2000/svg}"


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, content):
        path = os.path.join(self.folder, "formula.tex")
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())
        return path

    def draw(self, content, **settings):
        result = adapter.draw(self.file(content), settings, self.folder)["vector"]
        with open(result["path"], encoding="utf-8") as f:
            source = f.read()
        return ET.fromstring(source), source, result["props"]

    def shapes(self, content, **settings):
        """The picture without its description."""
        return re.sub(r"<title>.*?</title>|aria-label=\"[^\"]*\"", "", self.draw(content, **settings)[1], flags=re.S)

    def stops(self, code, content, **settings):
        with self.assertRaises(adapter.Stop) as caught:
            self.draw(content, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return str(caught.exception)


class FormulaTests(Files):
    def test_a_sign_stays_at_its_number(self):
        def width(source):
            return adapter.Formula(source, "line 1", 40, "#000000").width

        for before in ("x=", "f(", "a,", r"a\cdot "):
            with self.subTest(before):
                self.assertLess(width(before + "-3") - width(before + "3"), width("a-3") - width("a3") - 5)
        self.assertAlmostEqual(width("f(a)-3") - width("f(a)3"), width("a-3") - width("a3"), delta=0.5)

    def test_draws_outlines_with_a_description(self):
        root, source, props = self.draw(r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}")
        self.assertEqual(root.find(SVG + "title").text, r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}")
        self.assertFalse(list(root.iter(SVG + "text")))
        self.assertGreaterEqual(len(list(root.iter(SVG + "path"))), 10)
        self.assertEqual([props["width"], props["height"]], [int(root.get("width")), int(root.get("height"))])
        self.assertEqual(source, self.draw(r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}")[1])

    def test_common_formulas(self):
        for formula in (r"\int_0^\infty e^{-x^2}\,dx", r"\sum_{n=1}^{\infty}\frac1{n^2}", r"\begin{bmatrix}1&2\\3&4\end{bmatrix}",
                        r"f(x)=\begin{cases}1&x>0\\0&\text{otherwise}\end{cases}", r"\lim_{x\to0}\frac{\sin x}{x}", r"\boxed{E=mc^2}",
                        r"\hat{x}+\vec{v}+\overline{AB}", r"\mathbb{R}\in\mathcal{L}", r"\left(\frac12\right)^n", r"\text{Größe}=5\,\text{кг}", "α ≤ β²"):
            with self.subTest(formula):
                self.assertEqual(self.draw(formula)[2]["lines"], 1)

    def test_colour_and_background(self):
        root, source, _ = self.draw(r"a+\color{red}{b}", color="#36c", background="#fff")
        self.assertEqual(root.find(SVG + "rect").get("fill"), "#ffffff")
        self.assertIn("#3366cc", source)
        self.assertIn("red", source)
        self.assertNotIn("#ffffff", self.draw("a")[1])
        self.stops("setting.invalid", "a", color="blue-ish")

    def test_size_and_margin(self):
        small, large = self.draw("a", size=50, margin=0)[2], self.draw("a", size=100, margin=0)[2]
        self.assertAlmostEqual(large["width"], 2 * small["width"], delta=2)
        self.assertEqual(self.draw("a", size=50, margin=30)[2]["width"], small["width"] + 60)


class LineTests(Files):
    def test_steps_line_up_at_the_equals_sign(self):
        formula = [adapter.Formula(half[1], "", 48, "#000000", start=True) for half in (adapter.cut(row, True) for row in ("2x + 6 = 14", "x = 4"))]
        self.assertTrue(all(part.drawn for part in formula))
        auto = self.shapes("2x + 6 = 14\nx = 4")
        self.assertEqual(auto, self.shapes("2x + 6 = 14\nx = 4", align="relation"))
        self.assertEqual(auto, self.shapes("2x + 6 &= 14\\\\\nx &= 4"))
        self.assertEqual(auto, self.shapes("$2x + 6 = 14$\n$x = 4$"))
        self.assertNotEqual(auto, self.shapes("2x + 6 = 14\nx = 4", align="center"))
        self.assertNotEqual(auto, self.shapes("2x + 6 = 14\nx = 4", align="left"))

    def test_where_a_line_is_cut(self):
        self.assertEqual(adapter.cut(r"\frac{a=b}{c} \leq d = e", True), (r"\frac{a=b}{c} ", r"\leq d = e"))
        self.assertEqual(adapter.cut("a = b & = c", True), ("a = b ", " = c"))
        self.assertIsNone(adapter.cut(r"\left(a = b\right)", True))
        self.assertIsNone(adapter.cut(r"\infty + \integral", True))

    def test_blocks_of_a_paper(self):
        plain = self.shapes("a = b\n= c")
        for text in ("\\begin{align}\na &= b \\\\\n&= c\n\\end{align}", "\\[\\begin{aligned}a&=b\\\\&=c\\end{aligned}\\]",
                     "a = b % why\n\n% nothing\n= c\n", "$$a = b$$\n\\[= c\\]"):
            with self.subTest(text):
                self.assertEqual(self.shapes(text), plain)

    def test_a_matrix_can_use_several_lines(self):
        self.assertEqual(self.draw("A = \\begin{pmatrix}\n1 & 2\\\\\n3 & 4\n\\end{pmatrix}\nb = 1")[2]["lines"], 2)

    def test_alignment_preserves_nested_columns(self):
        matrix = r"\begin{pmatrix}1&2\\3&4\end{pmatrix}"
        for align in ("auto", "relation", "center", "left"):
            with self.subTest(align=align):
                self.assertEqual(self.shapes("A &= " + matrix + "\nk &= 2", align=align),
                                 self.shapes("A = " + matrix + "\nk = 2", align=align))
        self.assertEqual(adapter.cut("A &= " + matrix + r" &+ \&", True), ("A ", "= " + matrix + r"  + \&"))

    def test_numbers(self):
        plain, numbered = self.draw("a = 1\nb = 2")[2], self.draw("a = 1\nb = 2", numbers=True)[2]
        self.assertGreater(numbered["width"], plain["width"] + 48)
        self.assertEqual(self.draw(r"\begin{align}a&=1\\b&=2\end{align}")[2], plain)      # LaTeX's own numbers stay out

    def test_sentences(self):
        self.assertEqual(adapter.lines_of(r"The area is $\pi r^2$."), [r"\text{The area is } {\pi r^2} \text{.}"])
        self.draw(r"It costs \$5 and 10\%.")
        self.stops("math.dollar", "It costs $5.")


class MistakeTests(Files):
    def test_mistakes_name_the_line(self):
        for code, formula, words in (("math.brace", r"\frac{1", "{"), ("math.brace", "x}", "}"), ("math.unknown-command", r"\ce{H2O}", r"\ce"),
                                     ("math.invalid", r"\begin{pmatrix}a", r"\end"), ("math.invalid", r"\left(x", r"\right"),
                                     ("math.invalid", "x^2^3", "powers"), ("math.invalid", r"\frac{1}", "missing"), ("math.invalid", "x^", "missing"),
                                     ("font.missing-letter", r"\text{چائے}", "چ"), ("math.too-deep", "{" * 500 + "x" + "}" * 500, "deeply")):
            with self.subTest(formula[:20]):
                message = self.stops(code, "a = b\n" + formula)
                self.assertIn(words, message)
                self.assertIn("line 2", message)

    def test_two_amounts_are_not_a_formula(self):
        for line in ("The price is $5 and $10 today.", "from $5 to $10", "from $5 to $.50"):
            with self.subTest(line):
                with self.assertRaises(adapter.Stop) as caught:
                    self.draw(line)
                self.assertEqual(caught.exception.code, "math.dollar")
                self.assertIn("\\$5", caught.exception.fix)

    def test_a_spaced_number_after_a_formula_is_allowed(self):
        self.draw("Use $x$ 2 times.")
        self.draw(r"Pay \$5 and \$10 for $x$.")

    def test_files_without_a_formula(self):
        self.stops("math.empty", "")
        self.stops("math.empty", "% only a comment")
        self.stops("math.not-text", b"\xff\x00\x12")
        self.stops("math.not-text", b"\x89PNG\r\n\x00")
        self.stops("math.whole-document", "\\documentclass{article}\\begin{document}Hi\\end{document}")
        self.stops("math.too-long", "a\n" * 201)

    def test_protocol(self):
        def request(source, number):
            return json.dumps({"jsonrpc": "2.0", "id": number, "method": "invoke", "params": {
                "capability": "design.typeset.math@1", "inputs": {"source": {"path": source}}, "settings": {}, "output_dir": self.folder}})

        lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "describe"}), request(STEPS, 2), request(self.file(r"\foo"), 3)]
        run = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(lines), capture_output=True, text=True, encoding="utf-8", timeout=60)
        about, drawn, wrong = map(json.loads, run.stdout.splitlines())
        self.assertEqual(about["result"]["bindings"], ["design.typeset.math@1"])
        self.assertEqual(drawn["result"]["outputs"]["vector"]["props"]["lines"], 3)
        self.assertEqual(wrong["error"]["data"]["code"], "math.unknown-command")


if __name__ == "__main__":
    unittest.main()
