"""Specimen sheets of the sample fonts of the workshop.

    .cw/envs/harfbuzz/bin/python -I providers/harfbuzz/tests/test_specimen.py
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
FONTS = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "font")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from specimen import fitting, stack  # noqa: E402


class SpecimenTests(unittest.TestCase):
    def call(self, font="sample.ttf", **settings):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "font.render.specimen@1", "settings": settings,
            "inputs": {"font": {"path": os.path.join(FONTS, font)}}, "output_dir": folder.name}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        response = json.loads(done.stdout)
        if "error" in response:
            return response["error"]["message"], None
        with open(response["result"]["outputs"]["image"]["path"], "rb") as stream:
            return response["result"]["outputs"]["image"]["props"], stream.read()

    def pixels(self, png):
        width, height = struct.unpack(">II", png[16:24])
        start = png.index(b"IDAT")
        length = struct.unpack(">I", png[start - 4:start])[0]
        raw = zlib.decompress(png[start + 4:start + 4 + length])
        rows = [raw[n * (1 + width * 3) + 1:(n + 1) * (1 + width * 3)] for n in range(height)]
        return width, height, rows

    def test_a_sheet_of_the_asked_width_with_ink_on_it(self):
        props, png = self.call(width=800, color="#ff0000", background="#ffffff")
        width, height, rows = self.pixels(png)
        self.assertEqual((width, height), (800, props["height"]))
        self.assertTrue(any(b"\xff\x00\x00" in row for row in rows))
        self.assertEqual(rows[0], b"\xff" * 2400)       # the margin stays clear

    def test_more_sizes_make_a_taller_sheet(self):
        one, _ = self.call(sizes="48")
        three, _ = self.call(sizes="48,32,24")
        self.assertEqual(three["lines"], one["lines"] + 2)
        self.assertGreater(three["height"], one["height"])

    def test_the_same_run_gives_the_same_picture(self):
        self.assertEqual(self.call()[1], self.call()[1])

    def test_letters_come_before_punctuation_in_the_sample(self):
        from specimen import own_characters
        font = SimpleNamespace(get_nominal_glyph=lambda code: code)
        codes = {n for n in range(33, 127) if not chr(n).isalpha()}
        sample = own_characters(font, codes | set(map(ord, "Հայերեն")))
        self.assertTrue(set("Հայերեն") <= set(sample))
        self.assertLessEqual(len(sample), 40)
        self.assertTrue(own_characters(font, codes))

    def test_a_font_without_english_letters(self):
        props, png = self.call("greek.ttf")
        self.assertIsNotNone(png, props)

    def test_long_lines_are_cut_at_a_word(self):
        self.assertEqual(fitting("one two three", len, 9), "one two")
        self.assertEqual(fitting("abcdefgh", len, 3), "abc")
        self.assertEqual(fitting("short", len, 9), "short")

    def test_a_sheet_that_would_be_too_tall_is_refused(self):
        tall = SimpleNamespace(extents=SimpleNamespace(width=10, height=7000))
        with self.assertRaisesRegex(ValueError, "too tall"):
            stack([(tall, 300, False), (tall, 300, False)], 400, 24)

    def test_what_cannot_be_done_is_said(self):
        for settings, words in (({"sizes": "big"}, "whole numbers"), ({"sizes": "4000"}, "from 6 to 300"),
                                ({"text": "\U0001F600"}, "no characters for"), ({"color": "red"}, "hex")):
            with self.subTest(words=words):
                message, png = self.call(**settings)
                self.assertIsNone(png)
                self.assertIn(words, message)


if __name__ == "__main__":
    unittest.main()
