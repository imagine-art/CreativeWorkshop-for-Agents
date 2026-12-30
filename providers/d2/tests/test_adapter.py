"""Provider tests for diagrams, run inside the tool's own environment.

    .cw/envs/d2/bin/python -I providers/d2/tests/test_adapter.py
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
import outline  # noqa: E402

SVG = adapter.SVG
SHOP = os.path.join(ROOT, "conformance", "fixtures", "text", "diagram.txt")


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, text, name="in.txt"):
        path = os.path.join(self.folder, name)
        with open(path, "wb") as f:
            f.write(text if isinstance(text, bytes) else text.encode())
        return path

    def draw(self, text, font=None, **settings):
        result = adapter.draw(self.file(text), font, settings, self.folder)["vector"]
        with open(result["path"], encoding="utf-8") as f:
            source = f.read()
        return ET.fromstring(source), source, result["props"]

    def words(self, root):
        return [group.get("aria-label") for group in root.iter(SVG + "g") if group.get("aria-label")]

    def stops(self, code, text, *args, **settings):
        with self.assertRaises(adapter.Stop) as caught:
            self.draw(text, *args, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        self.assertNotIn("diagram-", str(caught.exception))         # no path of ours in a message
        return str(caught.exception)


class DiagramTests(Files):
    def place(self, root, word):
        """The middle of the first box or word group with this label."""
        for group in root.iter(SVG + "g"):
            if group.get("aria-label") == word:
                numbers = [float(n) for n in re.findall(r"M(-?[\d.]+)[ ,](-?[\d.]+)", group.find(SVG + "path").get("d"))[0]]
                return numbers
        raise AssertionError(f"{word} was not drawn")

    def test_everything_named_is_drawn(self):
        root, source, props = self.draw("a: Tea\nb: Cup {c: Saucer}\na -> b.c: pours")
        self.assertEqual(sorted(self.words(root)), ["Cup", "Saucer", "Tea", "pours"])
        self.assertIn("marker-end", source)
        self.assertEqual((root.get("width"), root.get("height")), (str(props["width"]), str(props["height"])))

    def test_direction(self):
        for direction, axis, sign in (("right", 0, 1), ("left", 0, -1), ("down", 1, 1), ("up", 1, -1)):
            with self.subTest(direction):
                root = self.draw("direction: down\na: One\nb: Two\na -> b", direction=direction)[0]
                one, two = self.place(root, "One"), self.place(root, "Two")
                self.assertGreater((two[axis] - one[axis]) * sign, 20)

    def test_needs_no_font(self):
        root, source, _ = self.draw("a: |md\n  # Title\n  some **bold** text\n|\nb: |py\n  x = 1\n|\na -> b")
        self.assertFalse(list(root.iter(SVG + "text")) + list(root.iter(SVG + "foreignObject")))
        self.assertNotIn("@font-face", source)
        self.assertNotIn("font-family", source)

    def test_every_look(self):
        with open(SHOP, encoding="utf-8") as f:
            shop = f.read()
        seen = set()
        for settings in [{"colors": name} for name in adapter.COLORS] + [{"lines": "square"}, {"sketch": True}]:
            with self.subTest(settings):
                seen.add(self.draw(shop, **settings)[1])
        self.assertEqual(len(seen), len(adapter.COLORS) + 2)

    def test_margin_and_background(self):
        small, large = self.draw("a", margin=0)[2], self.draw("a", margin=100)[2]
        self.assertEqual((large["width"] - small["width"], large["height"] - small["height"]), (200, 200))
        self.assertNotEqual(self.draw("a")[1], self.draw("a", background="transparent")[1])

    def test_sequences_and_tables(self):
        self.assertEqual(sorted(self.words(self.draw("shape: sequence_diagram\na: App\nb: Bank\na -> b: pay\nb -> a: done")[0])), ["App", "Bank", "done", "pay"])
        self.assertLessEqual({"users", "id", "int"}, set(self.words(self.draw("users: {shape: sql_table; id: int}")[0])))

    def test_the_same_text_gives_the_same_file(self):
        self.assertEqual(self.draw("a -> b", sketch=True)[1], self.draw("a -> b", sketch=True)[1])

    def test_settings_of_the_computer_change_nothing(self):
        before = self.draw("a -> b")[1]
        os.environ["D2_THEME"] = "200"
        self.addCleanup(os.environ.pop, "D2_THEME")
        self.assertEqual(self.draw("a -> b")[1], before)


class RefusalTests(Files):
    def test_names_the_line_with_a_mistake(self):
        self.assertIn("line 2", self.stops("text.invalid", "a -> b\nc -> "))
        self.assertIn("line 1", self.stops("text.invalid", "a: {shape: blob}", direction="right"))

    def test_nothing_to_draw(self):
        for text in ("", " \n", "# only a remark\n"):
            with self.subTest(text):
                self.stops("text.empty", text)
        self.stops("text.encoding", b"caf\xe9")

    def test_reads_and_downloads_nothing_else(self):
        self.file("secret", "other.d2")
        self.stops("text.other-file", "x: {...@other}")
        self.file("<svg xmlns='http://www.w3.org/2000/svg'/>", "icon.svg")
        self.stops("text.picture", "a: {icon: ./icon.svg}")
        self.stops("text.picture", "a: {icon: http://127.0.0.1:9/icon.svg}")

    def test_names_a_letter_the_font_does_not_have(self):
        self.assertIn("東", self.stops("font.missing-letter", "a: 東京"))


class OutlineTests(Files):
    """Text order was compared with python-bidi on 20,000 random lines; these are the cases that matter most."""
    def order(self, text):
        return [(part, leftwards) for part, leftwards in outline.in_visual_order(text)]

    def test_a_missing_combining_mark_is_reported(self):
        with open(os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf"), "rb") as f:
            face = outline.Face(f.read())
        with self.assertRaises(outline.MissingLetter):
            face.shape("A\u0301")

    def test_text_order(self):
        self.assertEqual(self.order("Pay 1,200 (PKR)"), [("Pay 1,200 (PKR)", False)])
        self.assertEqual(self.order("رقم 1,200"), [("1,200", False), ("رقم ", True)])
        self.assertEqual(self.order("to کراچی now"), [("to ", False), ("کراچی", True), (" now", False)])
        self.assertEqual(self.order("شہر (PKR)"), [(")", True), ("PKR", False), ("شہر (", True)])

    def drawn(self, inner, **attributes):
        with open(os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf"), "rb") as f:
            face = outline.Face(f.read())
        extra = " ".join(f'{name.replace("_", "-")}="{value}"' for name, value in attributes.items())
        root = ET.fromstring(f'<svg xmlns="http://www.w3.org/2000/svg"><text {extra}>{inner}</text></svg>')
        outline.outline(root, lambda style: face)
        spans = []
        for path in root.iter(SVG + "path"):
            numbers = [float(x) for x in re.findall(r"[MLH](-?[\d.]+)", path.get("d"))]
            spans.append((min(numbers), max(numbers)))
        return root, spans

    def test_anchors_and_lines(self):
        for anchor in ("start", "middle", "end"):
            with self.subTest(anchor):
                (left, right), = self.drawn("HTH", x=100, y=50, font_size=20, text_anchor=anchor)[1]
                wanted = {"start": left, "middle": (left + right) / 2, "end": right}[anchor]
                self.assertAlmostEqual(wanted, 100, delta=3)
        first, second = self.drawn('<tspan x="10" dy="0">H</tspan><tspan x="10" dy="1em">H</tspan>', x=10, y=20, font_size=20)[1]
        self.assertEqual(first, second)

    def test_a_given_length_is_kept(self):
        (left, right), = self.drawn("HHHH", x=0, y=20, font_size=20, textLength=200)[1]
        plain, = self.drawn("HHHH", x=0, y=20, font_size=20)[1]
        self.assertAlmostEqual((right - left) / (plain[1] - plain[0]), 200 / 48, places=1)     # four letters of 0.6 em

    def test_colour_stays_and_words_can_still_be_read_aloud(self):
        root, _ = self.drawn('H<tspan fill="red">T</tspan>', x=0, y=20, fill="blue")
        group = root.find(SVG + "g")
        self.assertEqual((group.get("fill"), group.get("aria-label")), ("blue", "HT"))
        self.assertEqual([path.get("fill") for path in group], [None, "red"])


class ProtocolTests(Files):
    def test_speaks_the_protocol(self):
        call = {"capability": "design.diagram.from-text@1", "settings": {}, "output_dir": self.folder}
        requests = [{"id": 1, "method": "describe"}, {"id": 2, "method": "sing"},
                    {"id": 3, "method": "invoke", "params": {**call, "inputs": {"text": {"path": SHOP}}}},
                    {"id": 4, "method": "invoke", "params": {**call, "inputs": {"text": {"path": self.file("")}}}}]
        done = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(map(json.dumps, requests)), capture_output=True, text=True, encoding="utf-8")
        answers = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(answers[0]["result"]["bindings"], ["design.diagram.from-text@1"])
        self.assertEqual(answers[1]["error"]["data"]["code"], "protocol.unknown-method")
        self.assertTrue(os.path.isfile(answers[2]["result"]["outputs"]["vector"]["path"]))
        self.assertEqual(answers[3]["error"]["data"]["code"], "text.empty")


if __name__ == "__main__":
    unittest.main()
