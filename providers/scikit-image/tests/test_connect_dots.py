"""The connect-the-dots utility, run inside the scikit-image environment."""
import json
import math
import os
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import connect_dots  # noqa: E402


class ConnectDots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def run_on(self, picture, name="in.png", **settings):
        path = os.path.join(self.dir, name)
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

    def test_transparent_gray_is_matched_before_reducing_to_eight_bits(self):
        path = os.path.join(self.dir, "key.png")
        Image.fromarray(np.array([[0, 1, 32768]], dtype=np.uint16)).save(path, transparency=0)
        grey, alpha = connect_dots._picture(path)
        self.assertEqual(list(alpha.tobytes()), [0, 255, 255])
        self.assertEqual(list(grey.tobytes()), [255, 0, 128])

    def test_sixteen_bit_gray_in_either_byte_order_gives_the_dots_of_the_8_bit_picture(self):
        gray = Image.new("L", (400, 400), 200)
        ImageDraw.Draw(gray).ellipse((80, 80, 320, 320), fill=60)
        deep = np.asarray(gray).astype(np.uint16) * 257
        plain = self.run_on(gray)[0]["dots.json"]
        for mode, order in (("I;16", "<u2"), ("I;16B", ">u2")):
            with self.subTest(mode):
                picture = Image.frombytes(mode, gray.size, deep.astype(order).tobytes())
                self.assertEqual(self.run_on(picture, "in.tif")[0]["dots.json"], plain)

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

    def dots_from(self, picture, name):
        path = os.path.join(self.dir, name)
        picture.save(path)
        out_dir = os.path.join(self.dir, name + "-out")
        os.makedirs(out_dir)
        with zipfile.ZipFile(connect_dots.make(path, {"dots": 30}, out_dir)["archive"]["path"]) as z:
            return json.loads(z.read("dots.json"))["shapes"]

    def test_32_bit_grays_give_the_same_dots(self):
        grey = Image.new("L", (400, 400), 200)
        ImageDraw.Draw(grey).ellipse((80, 80, 320, 320), fill=60)
        want = self.dots_from(grey, "grey.png")
        whole = grey.point(lambda v: v * 257, "I")              # 0 to 65535, as a 16-bit gray
        decimal = grey.convert("F").point(lambda v: v / 255)   # 0 (black) to 1 (white)
        self.assertEqual(self.dots_from(whole, "whole.tif"), want)
        self.assertEqual(self.dots_from(decimal, "decimal.tif"), want)

    def test_32_bit_values_without_a_known_brightness_are_refused(self):
        for picture, message in ((Image.new("I", (50, 50), 70000), "0 to 65535"), (Image.new("F", (50, 50), 255.0), "0 is black")):
            with self.subTest(mode=picture.mode), self.assertRaisesRegex(ValueError, message):
                self.dots_from(picture, f"bad-{picture.mode}.tif")

    def test_flat_picture_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_on(Image.new("RGB", (50, 50), "white"))


if __name__ == "__main__":
    unittest.main()
