"""The string-art utility, run inside the scikit-image environment."""
import json
import os
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageStat

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import string_art  # noqa: E402


class StringArt(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def picture(self, color="white"):
        path = os.path.join(self.dir, "in.png")
        image = Image.new("RGB", (300, 300), color)
        ImageDraw.Draw(image).rectangle((60, 120, 240, 180), fill="black")
        image.save(path)
        return path

    def run_on(self, **settings):
        with zipfile.ZipFile(string_art.make(self.picture(), settings, self.dir)["archive"]["path"]) as z:
            return {name: z.read(name) for name in z.namelist()}

    def test_32_bit_grays_give_the_same_shading(self):
        grey = Image.new("L", (300, 300), 200)
        ImageDraw.Draw(grey).rectangle((60, 120, 240, 180), fill=60)
        paths = {}
        for name, picture in (("grey.png", grey), ("whole.tif", grey.point(lambda v: v * 257, "I")),
                              ("decimal.tif", grey.convert("F").point(lambda v: v / 255))):
            paths[name] = os.path.join(self.dir, name)
            picture.save(paths[name])
        want = string_art.shade(paths["grey.png"])
        for name in ("whole.tif", "decimal.tif"):
            with self.subTest(name):
                self.assertLess(abs(string_art.shade(paths[name]) - want).max(), 0.01)

    def test_32_bit_values_without_a_known_brightness_are_refused(self):
        for picture, message in ((Image.new("I", (50, 50), -1), "0 to 65535"), (Image.new("F", (50, 50), 255.0), "0 is black")):
            path = os.path.join(self.dir, f"bad-{picture.mode}.tif")
            picture.save(path)
            with self.subTest(mode=picture.mode), self.assertRaisesRegex(ValueError, message):
                string_art.shade(path)

    def test_files_and_instructions_agree(self):
        files = self.run_on(nails=80, lines=200)
        self.assertEqual(set(files), {"preview.png", "template.svg", "steps.txt", "report.json"})
        report = json.loads(files["report.json"])
        rows = files["steps.txt"].decode().splitlines()[1:]
        visited = [int(n) for row in rows for n in row.split()[1:]]
        self.assertEqual(len(visited), report["runs"])
        self.assertTrue(0 < report["runs"] <= 200)
        self.assertTrue(all(0 <= n < 80 for n in visited))

    def test_transparent_gray_is_white_paper(self):
        path = os.path.join(self.dir, "key.png")
        levels = np.zeros((100, 100), dtype=np.uint16)
        levels[40:60, 40:60] = 32768
        Image.fromarray(levels).save(path, transparency=0)
        dark = string_art.shade(path)
        self.assertEqual(dark[250, 100], 0)
        self.assertAlmostEqual(dark[250, 250], 127 / 255, places=5)

    def test_sixteen_bit_gray_in_either_byte_order_is_as_dark_as_the_8_bit_picture(self):
        ramp = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        path = os.path.join(self.dir, "in.tif")
        Image.fromarray(ramp).save(path)
        plain = string_art.shade(path)
        for mode, order in (("I;16", "<u2"), ("I;16B", ">u2")):
            with self.subTest(mode):
                Image.frombytes(mode, (256, 256), (ramp.astype(np.uint16) * 257).astype(order).tobytes()).save(path)
                self.assertTrue(np.array_equal(string_art.shade(path), plain))

    def test_thread_goes_where_the_picture_is_dark(self):
        order = string_art.wind(string_art.shade(self.picture()), 120, 300, 0.18)
        board = string_art.preview(order, 120, 0.18, string_art.SIDE)
        mean = lambda box: ImageStat.Stat(board.crop(box)).mean[0]
        self.assertLess(mean((150, 220, 350, 280)), mean((150, 60, 350, 120)) - 40)

    def test_no_run_repeats_or_hugs_the_rim(self):
        order = string_art.wind(string_art.shade(self.picture()), 100, 300, 0.2)
        runs = [frozenset(pair) for pair in zip(order, order[1:])]
        self.assertEqual(len(runs), len(set(runs)))
        for a, b in zip(order, order[1:]):
            self.assertGreaterEqual(min(abs(a - b), 100 - abs(a - b)), 8)

    def test_same_bytes_every_time(self):
        self.assertEqual(self.run_on(nails=60, lines=100), self.run_on(nails=60, lines=100))

    def test_blank_picture_is_refused(self):
        path = os.path.join(self.dir, "blank.png")
        Image.new("L", (50, 50), 255).save(path)
        with self.assertRaises(ValueError):
            string_art.shade(path)


if __name__ == "__main__":
    unittest.main()
