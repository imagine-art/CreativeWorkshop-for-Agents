"""The jigsaw utility, run inside the pillow environment."""
import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from xml.etree import ElementTree

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import jigsaw  # noqa: E402


class Jigsaw(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def run_on(self, size=(600, 400), **settings):
        path = os.path.join(self.dir, "in.png")
        Image.new("RGB", size, "teal").save(path)
        with zipfile.ZipFile(jigsaw.make(path, settings, self.dir)["path"]) as z:
            files = {name: z.read(name) for name in z.namelist()}
        return files, json.loads(files["report.json"])

    def test_files_size_and_piece_count(self):
        files, report = self.run_on(pieces=24, width=300)
        self.assertEqual(set(files), {"cut.svg", "print.png", "preview.png", "report.json"})
        self.assertEqual((report["columns"], report["rows"], report["pieces"]), (6, 4, 24))
        self.assertEqual(report["height_mm"], 200.0)
        root = ElementTree.fromstring(files["cut.svg"])
        self.assertEqual(root.get("width"), "300mm")
        self.assertEqual(len(root.findall(".//{http://www.w3.org/2000/svg}path")), 5 + 3)

    def test_long_pictures_get_about_the_number_of_pieces_that_was_asked(self):
        for wide, high in ((1000, 100), (100, 1000), (400, 100), (300, 200)):
            for pieces in (4, 6, 10, 48, 200):
                with self.subTest(size=(wide, high), pieces=pieces):
                    columns, rows = jigsaw.grid(pieces, wide, high)
                    self.assertLessEqual(abs(columns * rows - pieces), max(2, 0.15 * pieces))

    def test_sixteen_and_thirty_two_bit_gray_keep_their_shades(self):
        shades = [0, 64, 128, 192, 255]
        for mode, order in (("I;16", "<"), ("I;16B", ">")):
            with self.subTest(mode):
                row = struct.pack(order + "80H", *(shade * 256 for shade in shades for _ in range(16)))
                path = os.path.join(self.dir, "deep.tif")
                Image.frombytes(mode, (80, 40), row * 40).save(path)
                with zipfile.ZipFile(jigsaw.make(path, {"pieces": 4}, self.dir)["path"]) as z, z.open("print.png") as f:
                    picture = Image.open(f).convert("L")
                    self.assertEqual([picture.getpixel((16 * n + 8, 20)) for n in range(5)], shades)
        # 32-bit grays: whole numbers 0 to 65535, or 0 (black) to 1 (white), as the other Pillow tools read them
        for mode, scale in (("I", 257), ("F", 1 / 255)):
            with self.subTest(mode):
                picture = Image.new(mode, (80, 40))
                picture.putdata([shade * scale for _ in range(40) for shade in shades for _ in range(16)])
                picture.save(path)
                with zipfile.ZipFile(jigsaw.make(path, {"pieces": 4}, self.dir)["path"]) as z, z.open("print.png") as f:
                    picture = Image.open(f).convert("L")
                    self.assertEqual([picture.getpixel((16 * n + 8, 20)) for n in range(5)], shades)
        for mode, value, message in (("I", 70000, "0 to 65535"), ("F", 255.0, "black is 0"), ("F", float("nan"), "not numbers")):
            Image.new(mode, (80, 40), value).save(path)
            with self.subTest(mode=mode, value=value), self.assertRaisesRegex(ValueError, message):
                jigsaw.make(path, {}, self.dir)

    def test_cuts_join_edge_to_edge(self):
        for line in jigsaw.cuts(300, 200, 6, 4, 0.21, 1.0, 7):
            for first, second in zip(line, line[1:]):
                self.assertAlmostEqual(first[3][0], second[0][0])
                self.assertAlmostEqual(first[3][1], second[0][1])
            for end in (line[0][0], line[-1][3]):          # every cut starts and ends on the frame
                self.assertTrue(min(end[0], end[1], 300 - end[0], 200 - end[1]) < 1e-9)

    def test_tabs_are_a_fraction_of_a_piece(self):
        rows = jigsaw.cuts(300, 200, 6, 4, 0.21, 0, 7)[:3]          # the cuts that run left to right
        for number, line in enumerate(rows, 1):
            furthest = max(abs(point[1] - 50 * number) for curve in line for point in curve)
            self.assertTrue(8 < furthest < 14, furthest)            # about 21% of a 50 mm piece

    def test_seed_changes_the_cut_and_same_seed_repeats_it(self):
        self.assertEqual(self.run_on(seed=3)[0], self.run_on(seed=3)[0])
        self.assertNotEqual(self.run_on(seed=3)[0]["cut.svg"], self.run_on(seed=4)[0]["cut.svg"])

    def test_pieces_too_small_are_refused(self):
        with self.assertRaises(ValueError):
            self.run_on(pieces=1000, width=80)


if __name__ == "__main__":
    unittest.main()
