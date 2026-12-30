"""The string-art utility, run inside the scikit-image environment."""
import json
import os
import sys
import tempfile
import unittest
import zipfile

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

    def test_files_and_instructions_agree(self):
        files = self.run_on(nails=80, lines=200)
        self.assertEqual(set(files), {"preview.png", "template.svg", "steps.txt", "report.json"})
        report = json.loads(files["report.json"])
        rows = files["steps.txt"].decode().splitlines()[1:]
        visited = [int(n) for row in rows for n in row.split()[1:]]
        self.assertEqual(len(visited), report["runs"])
        self.assertTrue(0 < report["runs"] <= 200)
        self.assertTrue(all(0 <= n < 80 for n in visited))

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
