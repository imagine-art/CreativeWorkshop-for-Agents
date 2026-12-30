"""Tests of the coloring pages, run inside the provider's own isolated environment.

    .cw/envs/scikit-image/bin/python -I providers/scikit-image/tests/test_coloring_page.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
from skimage import color

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
CAP = "image.convert.coloring-page@1"
PAPER = (250, 240, 220)
SIZES = ((1920, 1080), (4000, 3000), (1080, 1920), (1000, 1000))


def shapes(width, height, gap=2):
    """Four squares hugging the exact corners, a disc in the middle and two touching boxes inside it."""
    im = Image.new("RGB", (width, height), PAPER)
    pen = ImageDraw.Draw(im)
    side = min(width, height) // 6
    for left, top in ((gap, gap), (width - gap - side, gap), (gap, height - gap - side),
                      (width - gap - side, height - gap - side)):
        pen.rectangle([left, top, left + side, top + side], fill=(200, 40, 40))
    r = min(width, height) // 4
    pen.ellipse([width // 2 - r, height // 2 - r, width // 2 + r, height // 2 + r], fill=(40, 90, 200))
    return im, side, r


def same_lightness(rgb, hue):
    """An sRGB colour with the lightness of rgb but another hue, so only colour tells them apart."""
    lab = color.rgb2lab(np.array([[rgb]], float) / 255)[0, 0]
    best = None
    for g in range(256):
        for b in (0, 40, 80):
            other = np.array([[[hue[0], g, b]]], float) / 255
            gap = abs(color.rgb2lab(other)[0, 0, 0] - lab[0])
            if best is None or gap < best[0]:
                best = (gap, (hue[0], g, b))
    return best[1]


class ColoringPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = subprocess.Popen([sys.executable, "-I", "-X", "utf8", ADAPTER], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.adapter.communicate()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def save(self, im, name="in.png", **options):
        path = os.path.join(self.tmp, name)
        im.save(path, **options)
        return path

    def call(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": CAP, "inputs": {"image": {"path": path}}, "settings": settings, "output_dir": out}}
        self.adapter.stdin.write(json.dumps(request) + "\n")
        self.adapter.stdin.flush()
        return json.loads(self.adapter.stdout.readline())

    def page(self, path, **settings):
        reply = self.call(path, **settings)
        self.assertIn("result", reply, reply.get("error"))
        made = reply["result"]["outputs"]["image"]
        with Image.open(made["path"]) as im:
            self.assertEqual(im.mode, "L")
            return np.asarray(im), made["props"], im.info.get("dpi"), made["path"]

    def failure(self, path, **settings):
        reply = self.call(path, **settings)
        self.assertIn("error", reply)
        return reply["error"]["message"]

    def test_the_page_is_black_lines_on_white_paper(self):
        im, _, _ = shapes(1200, 800)
        ink, props, _, _ = self.page(self.save(im))
        self.assertEqual(ink.shape, (800, 1200))
        self.assertEqual((props["width"], props["height"]), (1200, 800))
        self.assertGreater((ink == 255).mean(), 0.85)       # the filled shapes are not filled with ink
        self.assertGreater((ink == 0).sum(), 1000)           # and the lines are real black
        self.assertLess(((ink > 0) & (ink < 255)).mean(), 0.05)   # only the soft rims of lines are gray
        self.assertAlmostEqual(props["ink"], float((ink < 128).mean()), places=3)

    def test_every_line_lies_on_an_edge_of_the_picture_and_every_edge_gets_a_line(self):
        im = Image.new("RGB", (900, 700), "white")
        ImageDraw.Draw(im).ellipse([150, 100, 750, 600], fill=(30, 120, 60))
        ink, props, _, _ = self.page(self.save(im))
        rim = np.asarray(im.convert("L")) < 200
        edge = rim ^ ndimage.binary_erosion(rim)
        near = ndimage.distance_transform_edt(~edge)
        dark = ink < 128
        self.assertLessEqual(near[dark].max(), props["line_width"] / 2 + 3)     # no line where there is no edge
        rows, cols = np.nonzero(edge)
        reach = ndimage.distance_transform_edt(~dark)
        self.assertGreater((reach[rows, cols] <= props["line_width"] / 2 + 2).mean(), 0.99)   # the outline is whole

    def test_two_colours_of_the_same_lightness_still_get_a_line_between_them(self):
        red = (210, 70, 70)
        green = same_lightness(red, (0,))
        im = Image.new("RGB", (800, 600), red)
        ImageDraw.Draw(im).rectangle([400, 0, 799, 599], fill=green)
        lab = color.rgb2lab(np.asarray(im, float)[[300, 300], [100, 700]] / 255)
        self.assertLess(abs(lab[0, 0] - lab[1, 0]), 1.0)
        ink, _, _, _ = self.page(self.save(im))
        self.assertGreater((ink[:, 390:410] < 128).any(axis=1).mean(), 0.97)

    def test_shapes_at_the_exact_corners_keep_all_four_sides_at_every_size(self):
        for width, height in SIZES:
            with self.subTest(size=(width, height)):
                im, side, _ = shapes(width, height)
                ink, props, _, _ = self.page(self.save(im))
                dark = ink < 128
                reach = int(np.ceil(props["line_width"])) + 4
                for left, top in ((2, 2), (width - 2 - side, 2), (2, height - 2 - side),
                                  (width - 2 - side, height - 2 - side)):
                    middle = slice(top + side // 4, top + side * 3 // 4)
                    across = slice(left + side // 4, left + side * 3 // 4)
                    for band in (dark[max(0, top - reach):top + reach, across],
                                 dark[top + side - reach:top + side + reach, across],
                                 dark[middle, max(0, left - reach):left + reach].T,
                                 dark[middle, left + side - reach:left + side + reach].T):
                        self.assertGreater(band.any(axis=0).mean(), 0.97)
                self.assertTrue(dark[0:reach].any() and dark[-reach:].any())    # lines by the edge are not cut away
                self.assertTrue(dark[:, 0:reach].any() and dark[:, -reach:].any())

    def test_lines_have_one_even_width_that_the_setting_chooses(self):
        im = Image.new("RGB", (1400, 1000), "white")
        ImageDraw.Draw(im).ellipse([300, 100, 1100, 900], fill=(200, 60, 40))
        widths = []
        for lines in ("thin", "medium", "bold"):
            ink, props, _, _ = self.page(self.save(im), lines=lines)
            runs = []
            for row in range(300, 700, 20):       # crossing the left and right side of the disc
                dark = (ink[row] < 128).astype(np.int8)
                starts = np.flatnonzero(np.diff(dark) == 1)
                stops = np.flatnonzero(np.diff(dark) == -1)
                runs += list(stops - starts)
            self.assertTrue(runs)
            self.assertLessEqual(max(runs) - min(runs), 3, (lines, runs))
            self.assertLess(abs(np.median(runs) - props["line_width"]), 2.0)
            widths.append(props["line_width"])
        self.assertLess(widths[0], widths[1])
        self.assertLess(widths[1], widths[2])
        self.assertAlmostEqual(widths[1], 1400 * 0.0028, places=1)

    def test_more_detail_draws_more_lines(self):
        rng = np.random.default_rng(3)
        base = (rng.random((60, 80, 3)) * 255).astype(np.uint8)
        im = Image.fromarray(base).resize((1200, 900), Image.BICUBIC)
        shares = [self.page(self.save(im), detail=d)[1]["ink"] for d in ("low", "medium", "high")]
        self.assertLess(shares[0], shares[1])
        self.assertLess(shares[1], shares[2])

    def test_busy_texture_keeps_only_its_strong_edges(self):
        rng = np.random.default_rng(7)
        grass = np.clip(np.stack([60 + rng.normal(0, 45, (900, 1200)), 140 + rng.normal(0, 54, (900, 1200)),
                                  50 + rng.normal(0, 36, (900, 1200))], -1), 0, 255).astype(np.uint8)
        im = Image.fromarray(grass).filter(ImageFilter.GaussianBlur(1.0))
        ImageDraw.Draw(im).ellipse([350, 200, 850, 700], fill=(245, 235, 210))
        ink, props, _, _ = self.page(self.save(im))
        dark = ink < 128
        yy, xx = np.mgrid[:900, :1200]
        radius = np.hypot(yy - 450, xx - 600)
        self.assertLess(dark[radius > 300].mean(), 0.03)                       # the grass is not scribbled over
        angle = np.arctan2(yy - 450, xx - 600)
        ring = dark & (abs(radius - 250) < 8)
        covered = np.unique(np.round(angle[ring] * 36 / np.pi))
        self.assertGreater(len(covered), 64)                                 # but the disc keeps its outline

    def test_a_page_centres_the_picture_at_300_dpi_with_a_white_margin(self):
        for size, paper, expected in (((1600, 900), "a4", (2480, 3508)), ((900, 1600), "a4", (3508, 2480)),
                                      ((1000, 1000), "letter", (3300, 2550)), ((1600, 900), "letter", (2550, 3300))):
            with self.subTest(size=size, paper=paper):
                im, _, _ = shapes(*size, gap=40)
                ink, props, dpi, _ = self.page(self.save(im), page=paper)
                self.assertEqual(ink.shape, expected)
                self.assertEqual(tuple(round(v) for v in dpi), (300, 300))
                margin = round(12 / 25.4 * 300) - 1
                for strip in (ink[:margin], ink[-margin:], ink[:, :margin], ink[:, -margin:]):
                    self.assertTrue((strip == 255).all())
                rows, cols = np.nonzero(ink < 128)
                middle = ((rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2)
                self.assertLess(abs(middle[0] - expected[0] / 2), 12)
                self.assertLess(abs(middle[1] - expected[1] / 2), 12)

    def test_without_a_page_the_photo_keeps_its_size_and_print_resolution(self):
        im, _, _ = shapes(900, 600)
        ink, _, dpi, _ = self.page(self.save(im, dpi=(200, 200)))
        self.assertEqual(ink.shape, (600, 900))
        self.assertEqual(tuple(round(v) for v in dpi), (200, 200))

    def test_a_sideways_phone_photo_is_drawn_upright(self):
        stored = Image.new("RGB", (900, 600), "white")
        ImageDraw.Draw(stored).rectangle([60, 60, 260, 260], fill=(20, 20, 160))    # top left as stored
        exif = Image.Exif()
        exif[0x0112] = 6        # shown turned a quarter clockwise, so the square is at the top right
        ink, _, _, _ = self.page(self.save(stored, "phone.jpg", exif=exif, quality=95))
        self.assertEqual(ink.shape, (900, 600))
        dark = ink < 128
        self.assertTrue(dark[:320, 300:].any())
        self.assertFalse(dark[:, :280].any())

    def test_a_cutout_gets_its_outline_and_hidden_colours_draw_nothing(self):
        rgba = np.zeros((600, 800, 4), np.uint8)
        rng = np.random.default_rng(1)
        rgba[..., :3] = rng.integers(0, 255, (600, 800, 3))     # colours nobody sees
        disc = Image.new("L", (800, 600), 0)
        ImageDraw.Draw(disc).ellipse([200, 150, 600, 450], fill=255)
        rgba[..., 3] = np.asarray(disc)
        rgba[np.asarray(disc) > 0, :3] = 255                    # a white disc: only its outline tells it apart
        ink, _, _, _ = self.page(self.save(Image.fromarray(rgba, "RGBA")))
        dark = ink < 128
        yy, xx = np.mgrid[:600, :800]
        radius = np.hypot((yy - 300) / 150, (xx - 400) / 200)
        angle = np.arctan2((yy - 300) / 150, (xx - 400) / 200)
        covered = np.unique(np.round(angle[dark & (abs(radius - 1) < 0.04)] * 36 / np.pi))
        self.assertGreater(len(covered), 70)        # of 72 steps of 5 degrees around the disc
        self.assertFalse(dark[radius > 1.15].any())
        self.assertFalse(dark[radius < 0.85].any())

    def test_sixteen_bit_and_cmyk_pictures_are_drawn(self):
        deep = np.zeros((400, 600), np.uint16)
        deep[100:300, 150:450] = 40000
        ink, _, _, _ = self.page(self.save(Image.fromarray(deep), "deep.png"))
        self.assertTrue((ink[90:110, 200:400] < 128).any(axis=0).all())
        im, _, _ = shapes(600, 400)
        ink, _, _, _ = self.page(self.save(im.convert("CMYK"), "print.jpg", quality=95))
        self.assertGreater((ink < 128).sum(), 500)

    def test_the_same_photo_gives_the_same_page(self):
        im, _, _ = shapes(1000, 700)
        path = self.save(im)
        made = []
        for _ in range(2):
            with open(self.page(path)[3], "rb") as f:
                made.append(hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(made[0], made[1])

    def test_pictures_without_anything_to_outline_fail_with_a_reason(self):
        self.assertIn("no outlines found", self.failure(self.save(Image.new("RGB", (640, 480), (128, 128, 128)))))
        self.assertIn("no outlines found", self.failure(self.save(Image.new("RGB", (1, 1), (9, 9, 9)), "dot.png")))
        clear = self.save(Image.new("RGBA", (300, 200), (255, 0, 0, 0)), "clear.png")
        self.assertIn("fully transparent", self.failure(clear))

    def test_a_tiny_picture_is_drawn_with_a_warning(self):
        im, _, _ = shapes(120, 90, gap=10)
        ink, props, _, _ = self.page(self.save(im))
        self.assertEqual(ink.shape, (90, 120))
        self.assertTrue(any("120 x 90 pixels" in note for note in props["warnings"]))

    def test_unknown_settings_values_are_refused(self):
        path = self.save(shapes(400, 300)[0])
        self.assertIn("detail must be one of low, medium, high", self.failure(path, detail="extreme"))
        self.assertIn("lines must be one of thin, medium, bold", self.failure(path, lines=3))
        self.assertIn("page must be one of none, a4, letter", self.failure(path, page="a3"))


if __name__ == "__main__":
    unittest.main()
