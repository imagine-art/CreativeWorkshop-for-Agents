"""Provider tests for HarfBuzz adapter."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402


class HarfBuzzTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_measure_and_shape(self):
        m = self.call({"method": "invoke", "params": {
            "capability": "font.shape.measure@1",
            "settings": {"text": "ABC", "font_size": 48, "direction": "ltr"},
            "inputs": {"font": {"path": FONT, "format": "ttf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["metrics"]
        self.assertGreater(m["props"]["width"], 0)
        self.assertEqual(m["props"]["glyph_count"], 3)

        sh = self.call({"method": "invoke", "params": {
            "capability": "font.shape.text@1",
            "settings": {"text": "AB", "font_size": 32, "direction": "ltr"},
            "inputs": {"font": {"path": FONT, "format": "ttf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["glyphs"]
        with open(sh["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(len(data["glyphs"]), 2)

    def test_names_letters_that_the_font_lacks(self):
        for text, missing in (("ABC", ""), ("A\u0301", "\u0301"), ("A\u00e9B\u4e2d\u00e9", "\u00e9\u4e2d")):
            for cap in ("font.shape.measure@1", "font.shape.text@1"):
                with self.subTest(text=text, cap=cap):
                    reply = self.call({"method": "invoke", "params": {
                        "capability": cap, "settings": {"text": text},
                        "inputs": {"font": {"path": FONT}}, "output_dir": self.tmp}})[0]
                    (output,) = reply["result"]["outputs"].values()
                    with open(output["path"], encoding="utf-8") as f:
                        self.assertEqual(json.load(f)["missing_characters"], missing)

    def test_line_breaks_and_tabs_are_not_missing_letters(self):
        def run(cap, text):
            reply = self.call({"method": "invoke", "params": {
                "capability": cap, "settings": {"text": text},
                "inputs": {"font": {"path": FONT}}, "output_dir": self.tmp}})[0]
            (output,) = reply["result"]["outputs"].values()
            with open(output["path"], encoding="utf-8") as f:
                return json.load(f)

        for cap in ("font.shape.measure@1", "font.shape.text@1"):
            with self.subTest(cap=cap):
                broken, spaced = run(cap, "AB\r\nC\tA"), run(cap, "AB  C A")
                self.assertEqual(broken["missing_characters"], spaced["missing_characters"])
                self.assertEqual(broken["width"], spaced["width"])
                self.assertEqual(broken["text"], "AB\r\nC\tA")

    def test_collections_are_not_measured_by_their_first_font(self):
        path = os.path.join(self.tmp, "family.ttc")
        with open(FONT, "rb") as f, open(path, "wb") as out:
            out.write(b"ttcf\0\1\0\0" + struct.pack(">II", 1, 16) + f.read())
        reply = self.call({"method": "invoke", "params": {
            "capability": "font.shape.measure@1", "settings": {"text": "A"},
            "inputs": {"font": {"path": path}}, "output_dir": self.tmp}})[0]
        self.assertIn("collection of 1 fonts", reply["error"]["message"])

    def test_empty_text_and_unreadable_font(self):
        empty, invalid = self.call(*({"method": "invoke", "params": {
            "capability": "font.shape.measure@1", "settings": {"text": text},
            "inputs": {"font": {"path": path}}, "output_dir": self.tmp,
        }} for path, text in [(FONT, ""), (__file__, "ABC")]))
        props = empty["result"]["outputs"]["metrics"]["props"]
        self.assertEqual(props["width"], 0)
        self.assertEqual(props["glyph_count"], 0)
        self.assertIn("no readable glyphs", invalid["error"]["message"])

    def test_web_font_error_says_to_convert(self):
        path = os.path.join(self.tmp, "web.woff2")
        with open(path, "wb") as f:
            f.write(b"wOF2" + bytes(44))
        response = self.call({"method": "invoke", "params": {
            "capability": "font.shape.measure@1", "settings": {},
            "inputs": {"font": {"path": path}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("font.convert.desktop", response["error"]["message"])

    def render_request(self, font=FONT, **settings):
        return {"method": "invoke", "params": {
            "capability": "font.render.text@1", "settings": settings,
            "inputs": {"font": {"path": font}}, "output_dir": self.tmp,
        }}

    def render(self, **settings):
        output = self.call(self.render_request(**settings))[0]["result"]["outputs"]["image"]
        self.assertEqual(output["format"], "png")
        with open(output["path"], "rb") as f:
            self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
            chunks = {}
            while b"IEND" not in chunks:
                size, kind = struct.unpack(">I4s", f.read(8))
                data = f.read(size)
                self.assertEqual(struct.unpack(">I", f.read(4))[0], zlib.crc32(kind + data))
                chunks[kind] = chunks.get(kind, b"") + data
        width, height, depth, mode, *_ = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
        props = output["props"]
        self.assertEqual((width, height, depth), (props["width"], props["height"], 8))
        channels = {2: 3, 6: 4}[mode]
        stride = width * channels + 1
        raw = zlib.decompress(chunks[b"IDAT"])
        self.assertEqual(len(raw), height * stride)
        self.assertEqual(raw[::stride], bytes(height))
        rows = [raw[i + 1:i + stride] for i in range(0, len(raw), stride)]
        return props, rows

    def test_render_default_and_transparent_preview(self):
        props, rows = self.render()
        self.assertEqual(props["glyph_count"], 3)
        self.assertEqual(rows[0], b"\xff\xff\xff" * props["width"])
        self.assertIn(b"\x11\x11\x11", rows[len(rows) // 2])
        props, rows = self.render(text="A", font_size=33, padding=0, color="#2468ac", background="transparent")
        self.assertTrue(props["has_alpha"])
        self.assertIn(b"\x24\x68\xac\xff", rows[1])
        self.assertTrue(any(0 < alpha < 255 for alpha in rows[0][3::4]))

    def test_render_positions_follow_direction_and_baseline(self):
        ink, paper = bytes.fromhex("39405a"), bytes.fromhex("faf7ef")
        settings = dict(text="Hi", font_size=100, padding=3, color="#39405a", background="#faf7ef")
        props, rows = self.render(**settings)
        self.assertEqual((props["width"], props["height"], props["direction"]), (83, 76, "ltr"))
        self.assertEqual(rows[:3], [paper * 83] * 3)
        self.assertEqual(rows[3], paper * 3 + ink * 47 + paper * 33)
        self.assertEqual(rows[72], paper * 3 + ink * 47 + paper * 18 + ink * 12 + paper * 3)
        self.assertEqual(rows[-3:], [paper * 83] * 3)
        props, rows = self.render(**settings, direction="rtl")
        self.assertEqual(props["direction"], "rtl")
        self.assertEqual(rows[72], paper * 3 + ink * 12 + paper * 15 + ink * 47 + paper * 3)

    def test_detected_direction_keeps_numbers_in_order(self):
        for text, direction in (("123", "ltr"), ("\u06f1\u06f2\u06f3", "ltr"), ("\u0661\u066b\u0665\u066a", "ltr"), ("Hi", "ltr"),
                                ("\u06f1\u06f2 \u06f3", "ltr"), ("\u0661 \u0662 \u0663", "rtl"),
                                ("\u0661\u0665 \u066a", "ltr"), ("\u0661\u0662 \u0661\u0663", "ltr"),
                                ("\u0633\u0644\u0627\u0645", "rtl"), ("\u05e9\u05dc\u05d5\u05dd", "rtl"), ("- \u0633", "rtl")):
            with self.subTest(text=text):
                _, buf = adapter._layout(FONT, text, "auto")
                order = [info.cluster for info in buf.glyph_infos]
                self.assertEqual(str(buf.direction), direction)
                self.assertEqual(order, sorted(order, reverse=direction == "rtl"))
        self.assertEqual(str(adapter._layout(FONT, "\u06f1\u06f2", "rtl")[1].direction), "rtl")

    def test_render_accepts_spaces_within_one_script(self):
        props, _ = self.render(text="A B")
        self.assertEqual(props["glyph_count"], 3)

    def test_render_rejects_invalid_samples(self):
        cases = [({"font": __file__}, "no readable glyphs"), ({"text": "   "}, "text"),
                 ({"text": "A\nB"}, "line"), ({"text": "X"}, "missing"),
                 ({"text": "Aक्ष"}, "mixed-script"),
                 ({"text": "שלום مرحبا", "direction": "rtl"}, "mixed-script"),
                 ({"text": "Hi שלום"}, "mixed-direction"),
                 ({"text": "مرحبا 2026", "direction": "rtl"}, "mixed-direction"),
                 ({"text": "مرحبا ٢٠٢٦", "direction": "ltr"}, "mixed-direction"),
                 ({"text": "A" * 257}, "256"), ({"text": "A" * 100, "font_size": 512}, "large"),
                 ({"color": "wrong"}, "color"), ({"background": "#zzzzzz"}, "background")]
        responses = self.call(*(self.render_request(**settings) for settings, _ in cases))
        self.assertEqual(len(responses), len(cases))
        for response, (settings, message) in zip(responses, cases):
            with self.subTest(settings=settings):
                self.assertIn(message, response["error"]["message"])

    def test_shaping_detects_the_direction_only_when_asked(self):
        def shaped(text, **settings):
            replies = self.call(*({"method": "invoke", "params": {
                "capability": capability, "settings": {"text": text, **settings},
                "inputs": {"font": {"path": FONT}}, "output_dir": self.tmp}}
                for capability in ("font.shape.text@1", "font.shape.measure@1")))
            data = []
            for reply in replies:
                with open(next(iter(reply["result"]["outputs"].values()))["path"], encoding="utf-8") as f:
                    data.append(json.load(f))
            self.assertEqual((data[0]["direction"], data[0]["width"]), (data[1]["direction"], data[1]["width"]))
            return data[0]["direction"], [glyph["cluster"] for glyph in data[0]["glyphs"]]

        cases = [("Hello", "ltr"), ("123", "ltr"), ("", "ltr"), (" - ", "ltr"), ("۱۲۳", "ltr"), ("١٢", "ltr"),
                 ("欢迎", "ltr"), ("سلام", "rtl"), ("שלום", "rtl"), ("(سلام!)", "rtl"), ("؟!", "ltr"),
                 ("سلام ٫", "rtl"), ("سلام 2026", "ltr"), ("سلام ٢٠٢٦", "ltr"), ("سلام ۲۰۲۶", "ltr"),
                 ("سلام Hi", "ltr"), ("سلام 欢迎", "ltr")]
        for text, direction in cases:
            with self.subTest(text=text):
                default = shaped(text)
                self.assertEqual(default, shaped(text, direction="ltr"))
                self.assertEqual(default[0], "ltr")
                detected, order = shaped(text, direction="auto")
                self.assertEqual((detected, order), shaped(text, direction=direction))
                self.assertEqual(detected, direction)
                self.assertEqual(order, sorted(order, reverse=direction == "rtl"))
        self.assertEqual(shaped("\u0633\u0644", direction="ltr"), ("ltr", [0, 1]))
        self.assertEqual(shaped("Hi", direction="rtl"), ("rtl", [1, 0]))


if __name__ == "__main__":
    unittest.main()
