"""Tests of the screen printing films, run inside the provider's own isolated environment.

    .cw/envs/scikit-image/bin/python -I providers/scikit-image/tests/test_screen_print.py
"""
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage import color

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
PHOTO = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")
NAVY, YELLOW, RED = (29, 53, 87), (241, 196, 15), (230, 57, 70)


class Prints:
    """The ZIP as a print shop reads it."""

    def __init__(self, path):
        with zipfile.ZipFile(path) as z:
            self.names, self.pdf = z.namelist(), z.read("films.pdf")
            self.preview = np.asarray(Image.open(io.BytesIO(z.read("preview.png"))).convert("RGB"))
            self.inks = list(csv.DictReader(io.StringIO(z.read("inks.csv").decode())))
        self.films = []
        for head, start in ((m[0], m.end()) for m in re.finditer(rb"<< /Type /XObject.*?stream\n", self.pdf, re.S)):
            wide, high, size = (int(re.search(rb"/%s (\d+)" % k, head)[1]) for k in (b"Width", b"Height", b"Length"))
            bits = np.frombuffer(zlib.decompress(self.pdf[start:start + size]), np.uint8).reshape(high, -1)
            self.films.append(np.unpackbits(bits, axis=1)[:, :wide].astype(bool))
        self.pages = [[float(v) / 72 * 25.4 for v in box.split()] for box in re.findall(rb"MediaBox \[0 0 (.*?)\]", self.pdf)]
        self.drawn = re.findall(rb"<< /Length \d+ >>\nstream\n(.*?)\nendstream", self.pdf, re.S)

    def colors(self):
        return [row["color"] for row in self.inks]


class ScreenPrintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = subprocess.Popen([sys.executable, "-I", "-X", "utf8", ADAPTER], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.adapter.communicate()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.convert.screen-print@1", "inputs": {"image": {"path": path}},
            "settings": {"width": 60, "film_dpi": 300, **settings}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        self.adapter.stdin.write(json.dumps(request) + "\n")
        self.adapter.stdin.flush()
        return json.loads(self.adapter.stdout.readline())

    def make(self, path, **settings):
        answer = self.call(path, **settings)
        self.assertIn("result", answer, answer)
        self.props = answer["result"]["outputs"]["archive"]["props"]
        return Prints(answer["result"]["outputs"]["archive"]["path"])

    def refused(self, path, **settings):
        return self.call(path, **settings)["error"]["message"]

    def save(self, picture, name="art.png", **options):
        path = os.path.join(self.tmp, name)
        (picture if isinstance(picture, Image.Image) else Image.fromarray(picture)).save(path, **options)
        return path

    def badge(self, name="badge.png", back=(255, 255, 255), **options):
        """A navy disc with a yellow square, a red bar and white letters, all with soft rims."""
        im = Image.new("RGB", (1600, 1600), back)
        draw = ImageDraw.Draw(im)
        draw.ellipse([40, 40, 1560, 1560], fill=NAVY)
        draw.rectangle([400, 400, 1200, 1000], fill=YELLOW)
        draw.rectangle([400, 1000, 1200, 1200], fill=RED)
        draw.rectangle([700, 500, 900, 900], fill="white")
        return self.save(im.resize((400, 400), Image.Resampling.LANCZOS), name, **options)

    def ramp(self):
        return self.save(np.tile(np.linspace(0, 255, 600).round().astype(np.uint8), (300, 1)), "ramp.png")

    def shirt(self, made, original):
        """How far the preview is from the picture, once the eye has blended the dots."""
        edge = round(max(made.preview.shape[:2]) / 1.1 / 20)
        inner = made.preview[edge:-edge, edge:-edge]
        wanted = Image.open(original).convert("RGB").resize(inner.shape[1::-1], Image.Resampling.BICUBIC)

        def seen(rgb):
            rgb = np.asarray(rgb) / 255
            light = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            light = ndimage.gaussian_filter(light, (8, 8, 0))
            return color.rgb2lab(np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055))
        return np.linalg.norm(seen(inner) - seen(wanted), axis=2)

    def test_flat_artwork_gets_one_solid_film_per_colour(self):
        made = self.make(self.badge(), trap=0)
        self.assertEqual(made.names, ["films.pdf", "preview.png", "inks.csv"])
        self.assertEqual(self.props["shading"], "solid")
        self.assertEqual(made.colors(), ["#f1c40f", "#e63946", "#1d3557"])       # white is the shirt itself
        yellow, red, navy = made.films
        side = yellow.shape[0]
        self.assertAlmostEqual(yellow.mean(), (800 * 600 - 200 * 400) / 1520 ** 2, delta=0.004)
        self.assertAlmostEqual(red.mean(), 800 * 200 / 1520 ** 2, delta=0.003)
        self.assertTrue(yellow[round(side * 0.3), round(side * 0.3)] and navy[side // 2, side // 20])
        # The colours fill the badge without gaps or overlaps, and the blurred rims made no spots of a third colour.
        layers = yellow.astype(int) + red + navy
        self.assertEqual(layers.max(), 1)
        self.assertLess(np.abs(layers.mean() - (np.pi / 4 - 200 * 400 / 1520 ** 2)), 0.004)
        self.assertEqual(ndimage.label(red)[1], 1)
        self.assertEqual(ndimage.label(navy)[1], 1)

    def test_the_numbers_are_those_of_the_films(self):
        for settings in ({}, {"garment": "#101010"}, {"shading": "grain", "garment": "#101010"}):
            with self.subTest(**settings):
                made = self.make(PHOTO, **settings)
                self.assertEqual(len(made.films), len(made.inks))
                self.assertEqual(len(made.pages), self.props["films"])
                for film, row, told in zip(made.films, made.inks, self.props["inks"]):
                    self.assertAlmostEqual(float(row["coverage_percent"]), film.mean() * 100, delta=0.006)
                    self.assertEqual(float(row["coverage_percent"]), told["coverage_percent"])

    def test_jpeg_noise_adds_no_inks_or_specks(self):
        made = self.make(self.badge("badge.jpg", quality=75), garment="#202020")
        self.assertEqual([row["ink"] for row in made.inks], ["white base", "white", "yellow", "red", "blue"])
        printed = np.any(made.films, axis=0)
        self.assertEqual(ndimage.label(printed)[1], 1)
        np.testing.assert_array_equal(ndimage.binary_fill_holes(printed), printed)

    def test_thin_lines_stay(self):
        im = Image.new("RGB", (600, 300), "white")
        draw = ImageDraw.Draw(im)
        draw.rectangle([20, 20, 580, 100], fill=RED)
        for y in (150, 200):
            draw.line([20, y, 580, y], fill="black" if y == 150 else (128, 128, 128), width=2)
        made = self.make(self.save(im), width=100)
        self.assertEqual(made.colors(), ["#808080", "#e63946", "#000000"])
        for film in (made.films[0], made.films[2]):
            self.assertTrue(film.any(axis=0).all())

    def test_photos_are_mixed_from_a_few_inks(self):
        for shading, garment in (("auto", "#ffffff"), ("auto", "#101010"), ("grain", "#ffffff"), ("grain", "#7a1f2b")):
            with self.subTest(shading=shading, garment=garment):
                made = self.make(PHOTO, width=150, shading=shading, garment=garment, background="print")
                self.assertEqual(self.props["shading"], "dots" if shading == "auto" else "grain")
                self.assertLess(self.shirt(made, PHOTO).mean(), 3.5)

    def test_dots_have_the_wanted_size_spacing_and_angle(self):
        gray = self.save(np.full((200, 200), 188, np.uint8))        # reflects half the light, so half the paper is ink
        made = self.make(gray, inks="#000000", shading="dots", background="print", dot_gain=0, lines=30, film_dpi=600)
        film = made.films[0]
        self.assertAlmostEqual(film.mean(), 0.5, delta=0.01)
        waves = np.abs(np.fft.fft2(film - film.mean()))
        y, x = np.unravel_index(waves[:len(film) // 2].argmax(), film.shape)
        x = x - film.shape[1] if x > film.shape[1] // 2 else x
        self.assertAlmostEqual(np.hypot(x, y) / (60 / 25.4), 30, delta=0.6)
        self.assertAlmostEqual(np.degrees(np.arctan2(y, x)) % 90, 22.5, delta=1)

    def test_dots_are_smaller_on_film_than_on_the_shirt(self):
        for gain, wanted in ((0, 0.5), (10, 0.4), (25, 0.293)):
            gray = self.save(np.full((200, 200), 188, np.uint8))
            made = self.make(gray, inks="#000000", shading="dots", background="print", dot_gain=gain, film_dpi=600)
            film = made.films[0].mean()
            self.assertAlmostEqual(film, wanted, delta=0.012)
            self.assertAlmostEqual(film + 4 * gain / 100 * film * (1 - film), 0.5, delta=0.012)

    def test_every_dot_ink_has_its_own_angle(self):
        made = self.make(PHOTO)
        turns = [float(row["angle"]) for row in made.inks]
        self.assertEqual(len(set(turns)), len(turns))
        self.assertTrue(all(0 < t < 90 for t in turns))

    def test_grain_squares_never_overlap(self):
        made = self.make(PHOTO, shading="grain")
        self.assertEqual(sum(f.astype(int) for f in made.films).max(), 1)

    def test_shades_run_smoothly_from_none_to_full(self):
        made = self.make(self.ramp(), inks="#000000", dot_gain=0)
        film = made.films[0]
        steps = [part.mean() for part in np.array_split(film, 12, axis=1)]
        self.assertTrue(all(a > b for a, b in zip(steps, steps[1:])))
        self.assertTrue(film[:, :10].all())
        self.assertFalse(film[:, -4:].any())

    def test_dark_fabric_gets_a_white_base_that_stays_below_the_colours(self):
        art = self.badge()
        made = self.make(art, garment="#101010", choke=0.3)
        self.assertEqual(made.inks[0]["ink"], "white base")
        self.assertEqual(made.colors()[1:], ["#ffffff", "#f1c40f", "#e63946", "#1d3557"])
        light = np.any(made.films[1:], axis=0)
        self.assertFalse((made.films[0] & ~light).any())
        # It ends 0.3 mm inside the colours: 3.5 pixels here.
        away = ndimage.distance_transform_edt(~made.films[0])
        self.assertGreater(away[light].max(), 2.5)
        self.assertLess(away[light].max(), 5.5)
        self.assertNotIn("white base", [r["ink"] for r in self.make(art).inks])
        self.assertNotIn("white base", [r["ink"] for r in self.make(art, garment="#101010", base="off").inks])

    def inset(self, film, by):
        """Check that the film is one full rectangle that ends this many millimetres inside the print on every side."""
        y, x = np.nonzero(film)
        gaps = np.array([y.min(), film.shape[0] - 1 - y.max(), x.min(), film.shape[1] - 1 - x.max()]) * 25.4 / 300
        np.testing.assert_allclose(gaps, by, atol=0.13)
        self.assertTrue(film[y.min():y.max() + 1, x.min():x.max() + 1].all())

    def test_the_base_is_inset_where_ink_reaches_the_edge_of_the_print(self):
        square = np.zeros((400, 400, 4), np.uint8)
        square[50:350, 50:350] = (240, 130, 20, 255)
        for choke in (0.3, 2):
            made = self.make(self.save(square), width=30, garment="#000000", choke=choke)
            self.assertEqual(made.colors(), ["#ffffff", "#f08214"])
            self.inset(made.films[1], 0)
            self.inset(made.films[0], choke)
        full = self.save(Image.new("RGB", (300, 300), (240, 130, 20)), "full.png")      # no margin at all
        made = self.make(full, width=30, garment="#000000", choke=2, background="print")
        self.inset(made.films[1], 0)
        self.inset(made.films[0], 2)
        shaded = self.make(PHOTO, width=30, garment="#000000", choke=2, background="print")
        for side in (shaded.films[0][:20], shaded.films[0][-20:], shaded.films[0][:, :20], shaded.films[0][:, -20:]):
            self.assertFalse(side.any())

    def test_see_through_colours_keep_their_ink(self):
        orange, blue = (240, 130, 20), (20, 60, 200)
        alone = np.zeros((300, 300, 4), np.uint8)
        alone[50:250, 50:250] = (*orange, 100)
        made = self.make(self.save(alone), width=30, dot_gain=0)
        self.assertEqual(made.colors(), ["#f08214"])
        self.assertAlmostEqual(made.films[0].mean(), 100 / 255, delta=0.02)
        for opacity in (20, 100, 200):
            for side in (12, 200):          # also when it is only a small part of the artwork
                pair = np.zeros((300, 600, 4), np.uint8)
                pair[50:250, 50:300] = (*blue, 255)
                pair[50:50 + side, 300:300 + side] = (*orange, opacity)
                art = self.save(pair, "pair.png")
                with self.subTest(opacity=opacity, side=side):
                    made = self.make(art, dot_gain=0)
                    self.assertEqual(made.colors(), ["#f08214", "#143cc8"])
                    high, wide = made.films[0].shape
                    edge = round(wide * 250 / (250 + side))
                    part = made.films[0][:round(high * side / 200), edge + 2:]
                    self.assertAlmostEqual(part.mean(), opacity / 255, delta=0.03 if side == 200 else 0.09)
                    self.assertFalse(made.films[1][:, edge + 3:].any())
                    self.assertGreater(made.films[1][:, :edge - 2].mean(), 0.999)
        made = self.make(art, shading="solid")
        self.assertEqual(made.colors(), ["#f08214", "#143cc8"])
        self.assertIn("full strength", self.props["warnings"][0])
        self.assertGreater(made.films[0][:, edge + 3:-2].mean(), 0.99)

    def test_soft_rims_do_not_count_as_see_through(self):
        im = Image.new("RGBA", (1600, 1600), (0, 0, 0, 0))
        ImageDraw.Draw(im).ellipse([100, 100, 1500, 1500], fill=(*NAVY, 255))
        self.make(self.save(im.resize((400, 400), Image.Resampling.LANCZOS)))
        self.assertEqual(self.props["shading"], "solid")

    def test_white_alone_needs_no_base(self):
        im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        ImageDraw.Draw(im).ellipse([20, 20, 180, 180], fill="white")
        made = self.make(self.save(im), garment="#000")
        self.assertEqual([row["ink"] for row in made.inks], ["white"])
        self.assertAlmostEqual(made.films[0].mean(), np.pi / 4, delta=0.01)

    def test_light_inks_run_under_dark_ones(self):
        art = self.badge()
        plain, wide = self.make(art, trap=0), self.make(art, trap=0.5)
        self.assertFalse((plain.films[0] & plain.films[2]).any())
        overlap = wide.films[0] & wide.films[2]
        self.assertTrue(overlap.any())
        reach = ndimage.distance_transform_edt(~plain.films[0])[overlap].max()
        self.assertAlmostEqual(reach * 25.4 / 300, 0.5, delta=0.15)
        self.assertTrue((wide.films[2] == plain.films[2]).all())
        np.testing.assert_array_equal(plain.films[0] | overlap | wide.films[1], wide.films[0] | wide.films[1])

    def test_background(self):
        art = self.badge(back=(20, 160, 90))
        self.assertNotIn("#14a05a", self.make(art).colors())
        self.assertIn("#14a05a", self.props["warnings"][0])
        made = self.make(art, background="print")
        self.assertIn("#14a05a", made.colors())
        self.assertGreater(made.films[made.colors().index("#14a05a")][:3, :3].mean(), 0.99)

    def test_see_through_parts_fade_out_in_dots(self):
        fade = np.zeros((200, 300, 4), np.uint8)
        fade[..., 0] = 230
        fade[..., 3] = np.linspace(0, 255, 300)
        made = self.make(self.save(fade))
        self.assertEqual((self.props["shading"], len(made.films)), ("dots", 1))
        self.assertLess(made.films[0][:, :50].mean(), 0.1)
        self.assertGreater(made.films[0][:, -20:].mean(), 0.9)

    def test_own_inks(self):
        made = self.make(self.badge(), inks="#1d3557, #F1C40F,#e63946,#1d3557,#fff")
        self.assertEqual(made.colors(), ["#f1c40f", "#e63946", "#1d3557"])
        self.assertEqual(len(self.props["warnings"]), 2)
        self.assertIn("not needed", self.make(self.badge(), inks="#1d3557,#f1c40f,#e63946,#00ff00")
                      and self.props["warnings"][0])
        self.assertLessEqual(len(self.make(PHOTO, colors=2).inks), 2)
        self.assertEqual(len(self.make(PHOTO, colors=3, shading="solid").films), 3)
        self.assertEqual(self.props["shading"], "solid")

    def test_pages_have_the_right_size_and_marks_in_the_same_place(self):
        art = self.badge()
        made = self.make(art, width=90)
        self.assertAlmostEqual(made.pages[0][0], 122, delta=0.01)
        self.assertEqual(self.props["width_mm"], 90)
        marks = {re.search(rb"/I Do Q\n(.*)", page)[1] for page in made.drawn}
        self.assertEqual((len(made.drawn), len(marks)), (3, 1))
        self.assertAlmostEqual(self.make(art, paper="letter").pages[0][1], 279.4, delta=0.01)
        wide = self.save(Image.open(PHOTO).convert("RGB").resize((600, 300)), "wide.png")
        self.assertAlmostEqual(self.make(wide, width=250, paper="a4").pages[0][0], 297, delta=0.01)     # turned
        self.assertIn(b"-1 0 0 1 92.000 0 cm", self.make(art, mirror=True).drawn[0])
        self.assertIn("Set width to 178", self.refused(art, width=200, paper="a4"))
        self.make(art, width=178, paper="a4")

    def test_what_cannot_be_printed_is_explained(self):
        plain = self.save(Image.new("RGB", (40, 40), "red"))
        self.assertIn("Set background to print", self.refused(plain))
        self.assertEqual(self.make(plain, background="print").colors(), ["#ff0000"])
        self.assertIn("Set another garment colour", self.refused(plain, background="print", garment="#ff0000"))
        self.assertIn("fully transparent", self.refused(self.save(Image.new("RGBA", (40, 40)), "clear.png")))
        self.assertIn("hex", self.refused(PHOTO, inks="red"))
        self.assertIn("Lower film_dpi", self.refused(plain, background="print", width=1000, film_dpi=1200))

    def test_other_kinds_of_pictures(self):
        gray = np.tile(np.linspace(0, 255, 300).astype(np.uint8), (100, 1))
        first = self.make(self.save(gray, "g8.png")).colors()
        self.assertEqual(self.make(self.save(gray.astype(np.uint16) * 257, "g16.png")).colors(), first)
        self.make(self.save(Image.fromarray(np.dstack([gray] * 3)).convert("CMYK"), "ink.jpg"))
        turned = Image.Exif()
        turned[274] = 6
        self.make(self.save(Image.fromarray(gray), "phone.jpg", exif=turned))
        self.assertGreater(self.props["height_mm"], self.props["width_mm"])

    def test_the_same_picture_gives_the_same_file(self):
        one, two = (self.call(PHOTO)["result"]["outputs"]["archive"]["path"] for _ in range(2))
        with open(one, "rb") as a, open(two, "rb") as b:
            self.assertEqual(a.read(), b.read())


if __name__ == "__main__":
    unittest.main()
