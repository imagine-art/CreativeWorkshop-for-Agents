"""Provider tests for word clouds, run inside the tool's own environment.

    .cw/envs/wordcloud/bin/python -I providers/wordcloud/tests/test_adapter.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import draw  # noqa: E402
import words  # noqa: E402
from stop import Stop  # noqa: E402

SMALL = {"width": 400, "height": 300}
LIST = "\n".join(f"word{chr(97 + i)}: {40 - i}" for i in range(20)).replace("word", "bread")


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, content, name="in.txt"):
        path = os.path.join(self.folder, name)
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())
        return path

    def stops(self, code, call, *args, **more):
        with self.assertRaises(Stop) as caught:
            call(*args, **more)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return f"{caught.exception} {caught.exception.fix}"


class Counting(Files):
    def read(self, text, name="in.txt", **settings):
        return words.read(self.file(text, name), settings)

    def test_a_text(self):
        text = "The bread is good. Bread and butter! I love the bakery's bread, don\u2019t you? Anna loves a well-known baker. See https://example.com/bread or <b>ask</b> me@bread.com in 2026."
        weights, notes = self.read(text)
        self.assertEqual(notes, {"from": "text", "language": "en"})
        self.assertEqual(weights, {"bread": 3, "good": 1, "butter": 1, "love": 2, "bakery": 1, "Anna": 1, "well-known": 1, "baker": 1, "See": 1, "ask": 1})

    def test_plurals_and_look_alikes(self):
        text = "The shop and the shops. This is news to a new glass maker of the glas. The goods are good."
        self.assertEqual(self.read(text)[0], {"shop": 2, "news": 1, "new": 1, "glass": 1, "maker": 1, "glas": 1, "goods": 1, "good": 1})
        self.assertEqual(self.read(text, plurals=False)[0]["shops"], 1)

    def test_settings(self):
        text = "We flew to New York and to new  york again. York is old. The bread of the baker."
        self.assertEqual(self.read(text, keep="New York, bread of", leave_out="Old, FLEW")[0], {"New York": 2, "York": 1, "bread of": 1, "baker": 1})
        self.assertIn("the", {word.casefold() for word in self.read(text, language="none")[0]})

    def test_languages(self):
        for name, text, left in (("es", "El pan de la casa es muy bueno y el horno también", {"pan", "casa", "bueno", "horno"}), ("de", "Das Brot und die Bäckerei sind für alle da", {"Brot", "Bäckerei"}),
                                 ("fr", "Le pain de la maison est très bon et l'odeur aussi", None), ("ur", "روٹی کی دکان رات کو بھی کھلی رہتی ہے", {"روٹی", "دکان", "رات", "کھلی", "رہتی"}),
                                 ("none", "Хлеб хлеб дом", {"хлеб", "дом"})):
            with self.subTest(name):
                weights, notes = self.read(text)
                self.assertEqual(notes["language"], name)
                if left:
                    self.assertEqual(set(weights), left)

    def test_lists(self):
        self.assertEqual(self.read("Word: Amount\nrye bread: 1,200\nA: B: 2.5\nrye bread, 3\nno: 0"), ({"rye bread": 1203, "A: B": 2.5}, {"from": "list", "without_amount": ["no"]}))
        for text in ("word,count\n\"New York, NY\",12\nrye,3", "word;count\nNew York, NY;12\nrye;3", "New York, NY\t12\nrye\t3"):
            self.assertEqual(self.read(text, "in.csv")[0], {"New York, NY": 12, "rye": 3})
        self.assertEqual(self.read("answer\nGood bread\nGood tea", "in.csv")[1]["from"], "text")
        self.assertEqual(self.read("We met at 10: 30 people came.\nIt was fine.\nAll left.")[1]["from"], "text")

    def test_decimal_commas(self):
        for text, name in (("bread: 12,5\ntea: 3,5", "in.txt"), ("bread;12,5\ntea;3,5", "in.csv"), ("Brot;Menge\nbread;12,5\ntea;3,5", "in.csv"), ('bread,"12,5"\ntea,"3,5"', "in.csv"), ("bread\t12,5\ntea\t3,5", "in.csv"),
                           ("bread: 12.5\ntea: 3.5", "in.txt"), ("bread,12.5\ntea,3.5", "in.csv")):
            self.assertEqual(self.read(text, name)[0], {"bread": 12.5, "tea": 3.5}, text)
        self.assertEqual(self.read("a: 1.200\nb: 1,250\nc: 0,5")[0], {"a": 1200, "b": 1.25, "c": 0.5})     # c decides
        self.assertEqual(self.read("a: 1,200\nb: 2,250.5\nc: 3")[0], {"a": 1200, "b": 2250.5, "c": 3})

    def test_mistakes(self):
        self.assertIn("rye: many", self.stops("list.unclear", self.read, "bread: 1\nrye: many\ntea: 3"))
        self.stops("list.unclear", self.read, "bread: 1\nrye: -2\ntea: 3")
        self.stops("list.unclear", self.read, "bread, 1,200\nrye, 3\ntea, 2")
        self.stops("table.unclear", self.read, "a,b\nbread,1\nrye,1.2.3", "in.csv")
        self.stops("table.unclear", self.read, "a;b\nbread;1\nrye;1,5,5", "in.csv")
        for text, name in (("bread: 12,5\ntea: 3.5", "in.txt"), ("bread;12,5\ntea;1,200.5", "in.csv")):
            self.assertIn("12,5", self.stops("amounts.mixed", self.read, text, name))
        self.stops("table.columns", self.read, "a,b\nbread,1,200", "in.csv")
        self.stops("words.none", self.read, "")
        self.stops("words.none", self.read, "the and of the")
        self.stops("words.none", self.read, "a: 0\nb: 0")
        self.stops("words.no-spaces", self.read, "東京の小さなパン屋は毎朝早くから開いています")
        self.stops("words.not-text", self.read, b"%PDF-1.7 a b")
        self.stops("words.not-text", self.read, "Brötchen".encode("latin-1"))


class Drawing(Files):
    def make(self, text, font=None, outline=None, **settings):
        made = draw.write(self.file(text), font, outline, SMALL | settings, self.folder)
        with Image.open(made["image"]["path"]) as image:
            image.load()
        return image, ET.parse(made["vector"]["path"]).getroot(), made["image"]["props"]

    @staticmethod
    def names(svg):
        return [title.text for title in svg.iterfind("{*}path/{*}title")]

    def test_words_and_sizes(self):
        image, svg, props = self.make("bread: 100\nrye: 50\ntea: 25", scaling=1, vertical=0)
        self.assertEqual((image.size, image.mode, props["words"], props["found"]), ((400, 300), "RGB", 3, 3))
        self.assertEqual(self.names(svg), ["bread", "rye", "tea"])
        self.assertEqual(props["most"], {"bread": 100, "rye": 50, "tea": 25})
        self.assertNotIn("no_room", props)

    def test_no_word_lies_on_another(self):
        placed = []
        real = draw._svg

        def spy(cloud, items, *rest):
            placed.extend(items)
            return real(cloud, items, *rest)
        draw._svg = spy
        self.addCleanup(setattr, draw, "_svg", real)
        image, _, props = self.make(LIST, vertical=0.5, width=900, height=500, background="transparent")
        self.assertEqual(props["words"], 20)
        self.assertTrue({True, False} <= {item[6] for item in placed})
        ink = np.asarray(image)[:, :, 3] > 0
        self.assertFalse(ink[0].any() or ink[-1].any() or ink[:, 0].any() or ink[:, -1].any())
        # Every word drawn alone has its own ink, and together they are the picture.
        alone = np.zeros_like(ink)
        for item in placed:
            self.assertTrue(0 <= item[2] and item[2] + item[4] <= 900 and 0 <= item[3] and item[3] + item[5] <= 500)
            colour = tuple(int(item[7][i:i + 2], 16) for i in (1, 3, 5))
            box = np.zeros_like(ink)
            box[item[3]:item[3] + item[5], item[2]:item[2] + item[4]] = True
            own = box & (np.asarray(image)[:, :, :3] == colour).all(axis=2) & (np.asarray(image)[:, :, 3] > 128)
            self.assertTrue(own.any())
            alone |= box
        self.assertFalse((ink & ~alone).any())

    def test_the_outlines_match_the_picture(self):
        """Fill the points of the SVG and compare them with the PNG."""
        image, svg, _ = self.make("lift: 9\nHILT: 6\nfix: 3", vertical=0.5, width=800, height=500)
        plain = Image.new("L", image.size, 255)
        for path in svg.iterfind("{*}path"):
            layer = Image.new("1", image.size)
            for ring in path.get("d").split("Z"):
                points = self.points(ring)
                if len(points) > 2:
                    one = Image.new("1", image.size)
                    ImageDraw.Draw(one).polygon(points, fill=1)
                    layer = Image.fromarray(np.asarray(layer) ^ np.asarray(one))
            plain.paste(0, mask=layer)
        a, b = np.asarray(plain) < 128, np.asarray(image.convert("L")) < 200
        self.assertGreater((a & b).sum() / (a | b).sum(), 0.9)

    @staticmethod
    def points(d):
        """The corners of a ring; curves are drawn by their control points, which is close enough."""
        points, x, y = [], 0.0, 0.0
        for kind, rest in re.findall(r"([MLHVCQ])([^MLHVCQ]*)", d):
            n = [float(v) for v in re.findall(r"-?\d*\.?\d+", rest)]
            if kind == "H":
                n = [v for a in n for v in (a, y)]
            elif kind == "V":
                n = [v for a in n for v in (x, a)]
            step = {"C": 6, "Q": 4}.get(kind, 2)
            for i in range(0, len(n), step):
                part = n[i:i + step]
                if kind == "C":
                    for t in (0.25, 0.5, 0.75):
                        s = 1 - t
                        points.append(tuple(s ** 3 * p + 3 * s * s * t * part[j] + 3 * s * t * t * part[2 + j] + t ** 3 * part[4 + j] for j, p in enumerate((x, y))))
                x, y = part[-2:]
                points.append((x, y))
        return points

    def test_shapes(self):
        for shape in ("circle", "heart", "star", "cloud"):
            with self.subTest(shape):
                image, _, props = self.make(LIST, shape=shape, height=400)
                ink = np.asarray(image.convert("L")) < 200
                self.assertFalse(ink[:40, :40].any() or ink[-40:, :40].any() or ink[-40:, -40:].any())
                self.assertGreater(props["words"], 10)

    def test_an_outline(self):
        shape = Image.new("RGB", (200, 100), "white")
        ImageDraw.Draw(shape).rectangle((0, 0, 99, 99), fill="black")
        ImageDraw.Draw(shape).rectangle((100, 0, 199, 9), fill="black")
        path = os.path.join(self.folder, "shape.png")
        shape.save(path)
        ink = np.asarray(self.make(LIST, outline=path, width=800, height=400)[0].convert("L")) < 200
        self.assertTrue(ink[:, :400].any())
        self.assertFalse(ink[70:, 410:].any())
        Image.new("RGB", (50, 50), "white").save(path)
        self.stops("outline.empty", self.make, LIST, outline=path)
        self.stops("outline.unreadable", self.make, LIST, outline=self.file("no", "x.png"))

    def test_tells_when_words_have_no_room(self):
        many = "\n".join(f"extraordinarily{chr(97 + i // 26)}{chr(97 + i % 26)}: {300 - i}" for i in range(260))
        _, svg, props = self.make(many, words=260, width=300, height=200)
        self.assertLess(props["words"], 260)
        self.assertEqual(props["words"], len(self.names(svg)))
        self.assertTrue(props["no_room"])

    def test_letters(self):
        self.assertEqual(draw.shown("bread 2"), "bread 2")
        self.assertEqual(draw.shown("\u05e9\u05dc\u05d5\u05dd"), "\u05dd\u05d5\u05dc\u05e9")
        self.assertEqual(draw.shown("\u0646\u0627\u0646 2026"), "2026 \ufee5\ufe8e\ufee7")
        for text in ("روٹی: 3\nدکان: 2\nگاہک: 1", "Хлеб: 2\nψωμί: 1", "Brötchen: 2\nbánh: 1"):
            self.assertEqual(self.names(self.make(text)[1]), [line.split(":")[0] for line in text.split("\n")])
        self.stops("font.letters", self.make, "東京: 2\n大阪: 1")
        self.stops("words.script", self.make, "रोटी: 2\nचाय: 1")
        self.stops("font.unreadable", self.make, LIST, font=self.file("no", "x.ttf"))

    def test_colours(self):
        image, svg, _ = self.make("bread: 2\nrye: 1", colors="#f00,#00f", background="#fff")
        self.assertEqual({path.get("fill") for path in svg.iterfind("{*}path")}, {"#ff0000", "#0000ff"})
        self.assertEqual(self.make("bread: 2", background="transparent")[0].getpixel((0, 0))[3], 0)
        self.assertIn(self.make("bread: 2", background="#111")[1].find("{*}path").get("fill"), draw.ON_DARK)
        self.stops("setting.invalid", self.make, "bread: 2\nrye: 1", colors="reddish")

    def test_the_same_every_time_and_other_places_with_another_seed(self):
        def data(**settings):
            self.make(LIST, **settings)
            with open(os.path.join(self.folder, "cloud.png"), "rb") as f:
                return f.read()
        first = data()
        self.assertEqual(first, data())
        self.assertNotEqual(first, data(seed=2))

    def test_protocol(self):
        params = {"capability": "design.chart.word-cloud@1", "inputs": {"text": {"path": self.file(LIST)}}, "settings": SMALL, "output_dir": self.folder}
        asked = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": given}) + "\n"
                        for n, (method, given) in enumerate((("describe", {}), ("invoke", params), ("invoke", params | {"inputs": {"text": {"path": self.file("the", "b.txt")}}})), 1))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=asked, capture_output=True, text=True, encoding="utf-8", timeout=120)
        about, made, wrong = map(json.loads, done.stdout.splitlines())
        self.assertEqual(about["result"]["bindings"], ["design.chart.word-cloud@1"])
        self.assertTrue(os.path.isfile(made["result"]["outputs"]["vector"]["path"]))
        self.assertEqual(wrong["error"]["data"]["code"], "words.none")


if __name__ == "__main__":
    unittest.main()
