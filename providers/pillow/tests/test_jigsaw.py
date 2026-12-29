"""The jigsaw puzzle: run by test_adapter.py inside the tool's own environment."""
import io
import itertools
import json
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image, ImageChops, ImageCms

ADAPTER = Path(__file__).resolve().parents[1] / "src" / "adapter.py"
sys.path.insert(0, str(ADAPTER.parent))
import jigsaw  # noqa: E402

SETTINGS = {"columns": 6, "rows": 4, "width": 270, "variation": 1}


def invoke(image, **overrides):
    """The ZIP's files by name, or the error."""
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "in.png"
        image.save(path, "TIFF" if image.mode == "I" else "PNG", icc_profile=image.info.get("icc_profile"))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.composite.jigsaw@1", "inputs": {"image": {"path": str(path)}},
            "settings": {**SETTINGS, **overrides}, "output_dir": work}}
        reply = json.loads(subprocess.run([sys.executable, "-I", str(ADAPTER)], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
            return {name: archive.read(name) for name in archive.namelist()}


def crosses(a, b, c, d):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


class JigsawTest(unittest.TestCase):
    def setUp(self):
        self.picture = Image.new("RGB", (900, 600), (40, 120, 200))

    def test_archive_holds_the_cuts_the_print_picture_a_preview_and_a_report(self):
        files = invoke(self.picture)
        self.assertEqual(sorted(files), ["cuts.svg", "picture.png", "preview.png", "report.json"])
        report = json.loads(files["report.json"])
        self.assertEqual((report["pieces"], report["width_mm"], report["height_mm"]), (24, 270, 180))

    def test_cuts_are_in_millimetres_with_every_shared_edge_cut_once(self):
        svg = invoke(self.picture)["cuts.svg"].decode()
        self.assertIn('width="270mm" height="180mm" viewBox="0 0 270 180"', svg)
        self.assertEqual(svg.count("<path "), 3 + 5)
        self.assertEqual(svg.count("<rect "), 1)
        self.assertEqual(len(re.findall(r" C", svg)), (3 * 6 + 5 * 4) * 4)

    def test_print_picture_keeps_its_pixels_and_carries_the_print_size(self):
        files = invoke(self.picture)
        with Image.open(io.BytesIO(files["picture.png"])) as printed:
            self.assertIsNone(ImageChops.difference(printed.convert("RGB"), self.picture).getbbox())
            self.assertAlmostEqual(printed.info["dpi"][0], 900 / (270 / 25.4), places=1)

    def test_preview_shows_the_cuts(self):
        with Image.open(io.BytesIO(invoke(self.picture)["preview.png"])) as preview:
            self.assertIsNotNone(ImageChops.difference(preview.convert("RGB"), self.picture).getbbox())

    def test_same_variation_same_pieces(self):
        first = invoke(self.picture)["cuts.svg"]
        self.assertEqual(first, invoke(self.picture)["cuts.svg"])
        self.assertNotEqual(first, invoke(self.picture, variation=2)["cuts.svg"])

    def test_cut_lines_never_cross_except_at_corners(self):
        for width, height, columns, rows in ((300, 200, 6, 4), (150, 100, 10, 10), (100, 150, 10, 10)):
            for seed in range(25):
                lines = [jigsaw.flatten(line, 8) for line in jigsaw.cut_lines(width, height, columns, rows, seed)]
                cell = min(width / columns, height / rows) / 4
                near = {}       # only straight pieces that share a small square can cross
                for n, line in enumerate(lines):
                    for i, (a, b) in enumerate(zip(line, line[1:])):
                        for x in range(int(min(a[0], b[0]) / cell), int(max(a[0], b[0]) / cell) + 1):
                            for y in range(int(min(a[1], b[1]) / cell), int(max(a[1], b[1]) / cell) + 1):
                                near.setdefault((x, y), []).append((n, i, a, b))
                for parts in near.values():
                    for (n, i, a, b), (m, j, c, d) in itertools.combinations(parts, 2):
                        if (n == m and abs(i - j) < 2) or not crosses(a, b, c, d):
                            continue
                        # Straight through a shared corner is how a row and a column line meet.
                        corner = min(abs(a[0] - x * width / columns) + abs(a[1] - y * height / rows)
                                     for x in range(columns + 1) for y in range(rows + 1))
                        self.assertLess(corner, cell * 0.4, (seed, n, m, a, c))

    def test_transparency_is_printed_white(self):
        files = invoke(Image.new("RGBA", (900, 600), (0, 0, 0, 0)))
        with Image.open(io.BytesIO(files["picture.png"])) as printed:
            self.assertEqual(printed.convert("RGB").getpixel((10, 10)), (255, 255, 255))

    def test_colour_profile_stays_with_a_transparent_picture(self):
        picture = Image.new("RGBA", (900, 600), (200, 30, 30, 128))
        picture.info["icc_profile"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        with Image.open(io.BytesIO(invoke(picture)["picture.png"])) as printed:
            self.assertEqual(printed.info.get("icc_profile"), picture.info["icc_profile"])

    def test_32_bit_pictures_are_refused_instead_of_printed_white(self):
        self.assertEqual(invoke(Image.new("I", (900, 600), 32768))["code"], "input.unsuitable")

    def test_the_preview_of_a_small_picture_is_still_readable(self):
        with Image.open(io.BytesIO(invoke(Image.new("RGB", (60, 40)))["preview.png"])) as preview:
            self.assertEqual(preview.size, (900, 600))

    def test_each_refusal_says_what_to_change(self):
        self.assertIn("smaller 'width'", invoke(Image.new("RGB", (100, 900)), width=1000)["fix"])
        self.assertIn("fewer", invoke(self.picture, columns=40, rows=27)["fix"])

    def test_pieces_too_small_or_too_long_are_refused(self):
        self.assertEqual(invoke(self.picture, columns=40, rows=27)["code"], "input.unsuitable")
        self.assertEqual(invoke(self.picture, columns=2, rows=8)["code"], "input.unsuitable")


if __name__ == "__main__":
    unittest.main()
