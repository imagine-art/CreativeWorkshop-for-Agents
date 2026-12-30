"""The connect-the-dots utility, run inside the scikit-image environment."""
import json
import math
import os
import sys
import tempfile
import unittest
import zipfile

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import connect_dots  # noqa: E402


class ConnectDots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def run_on(self, picture, **settings):
        path = os.path.join(self.dir, "in.png")
        picture.save(path)
        out = connect_dots.make(path, settings, self.dir)["archive"]["path"]
        with zipfile.ZipFile(out) as z:
            files = {name: z.read(name) for name in z.namelist()}
        return files, json.loads(files["dots.json"])

    def disc(self, size=(400, 400), background="white", mode="RGB"):
        picture = Image.new(mode, size, background)
        ImageDraw.Draw(picture).ellipse((80, 80, 320, 320), fill="black")
        return picture

    def test_files_and_dot_count(self):
        files, data = self.run_on(self.disc(), dots=40)
        self.assertEqual(set(files), {"puzzle.pdf", "puzzle.png", "answer.png", "dots.json"})
        self.assertTrue(files["puzzle.pdf"].startswith(b"%PDF"))
        self.assertLessEqual(abs(data["dots"] - 40), 6)
        self.assertEqual(data["page_mm"], [210, 297])

    def test_dots_lie_on_the_shape(self):
        _, data = self.run_on(self.disc(), dots=30)
        points = data["shapes"][0]
        cx, cy = ((min(axis) + max(axis)) / 2 for axis in zip(*points))
        radii = [math.dist(p, (cx, cy)) for p in points]
        self.assertLess(max(radii) - min(radii), 0.04 * max(radii))

    def test_opening_gets_its_own_loop(self):
        picture = self.disc()
        ImageDraw.Draw(picture).ellipse((150, 150, 250, 250), fill="white")
        self.assertEqual(len(self.run_on(picture)[1]["shapes"]), 2)
        self.assertEqual(len(self.run_on(picture, holes=False)[1]["shapes"]), 1)

    def test_light_shape_on_dark_and_transparent_background(self):
        dark = Image.new("RGB", (400, 400), "black")
        ImageDraw.Draw(dark).rectangle((100, 100, 300, 300), fill="white")
        self.assertEqual(len(self.run_on(dark)[1]["shapes"]), 1)
        self.assertEqual(len(self.run_on(self.disc(background=(0, 0, 0, 0), mode="RGBA"))[1]["shapes"]), 1)

    def test_wide_picture_turns_the_page(self):
        picture = Image.new("RGB", (600, 200), "white")
        ImageDraw.Draw(picture).rectangle((50, 60, 550, 140), fill="black")
        self.assertEqual(self.run_on(picture, guide=20)[1]["page_mm"], [297, 210])

    def test_same_bytes_every_time(self):
        first = self.run_on(self.disc())[0]
        self.assertEqual(first, self.run_on(self.disc())[0])

    def test_flat_picture_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_on(Image.new("RGB", (50, 50), "white"))


if __name__ == "__main__":
    unittest.main()
