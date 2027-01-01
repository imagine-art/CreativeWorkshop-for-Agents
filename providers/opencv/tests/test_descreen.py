"""Tests for image.restore.descreen, on scans drawn here: a picture printed with dots of ink, seen by a scanner.

    .cw/envs/opencv/bin/python -I providers/opencv/tests/test_descreen.py
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures")
sys.path.insert(0, os.path.dirname(ADAPTER))
import descreen  # noqa: E402
import photos  # noqa: E402

TURNED = {"c": 15.0, "m": 75.0, "y": 0.0, "k": 45.0}       # the angle each ink is printed at
INK = {"c": (0.0, 0.62, 0.89), "m": (0.86, 0.07, 0.49), "y": (1.0, 0.93, 0.05), "k": (0.1, 0.1, 0.1)}   # as RGB
PAPER = (0.97, 0.96, 0.93)


def light(values):
    values = np.asarray(values, np.float32)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4).astype(np.float32)


def values(lit):
    lit = np.clip(lit, 0, 1)
    return np.where(lit <= 0.0031308, lit * 12.92, 1.055 * lit ** (1 / 2.4) - 0.055).astype(np.float32)


def drawn(wide=480, high=360):
    """A picture with soft tones, hard edges, a deep shadow and a highlight, as RGB from 0 to 1."""
    y, x = np.mgrid[0:high, 0:wide].astype(np.float32)
    sky = np.stack([0.25 + 0.6 * y / high, 0.35 + 0.35 * y / high, 0.75 - 0.3 * y / high], axis=2)
    picture = (sky * 255).astype(np.uint8)
    cv2.circle(picture, (int(wide * 0.7), int(high * 0.3)), high // 6, (255, 214, 90), -1, cv2.LINE_AA)
    far = np.array([[0, high * 0.72], [wide * 0.25, high * 0.5], [wide * 0.55, high * 0.75], [wide * 0.8, high * 0.58],
                    [wide, high * 0.7], [wide, high], [0, high]], np.int32)
    cv2.fillPoly(picture, [far], (40, 90, 70), cv2.LINE_AA)
    near = np.array([[0, high * 0.85], [wide * 0.35, high * 0.72], [wide * 0.7, high * 0.9], [wide, high * 0.82],
                     [wide, high], [0, high]], np.int32)
    cv2.fillPoly(picture, [near], (12, 22, 20), cv2.LINE_AA)
    cv2.rectangle(picture, (wide // 10, high // 8), (wide // 3, high // 3), (245, 245, 245), 3, cv2.LINE_AA)
    return picture.astype(np.float32) / 255


def printed(picture, spacing, inks="cmyk", turn=0.0, fine=3, noise=1.0, seed=0):
    """(scan of the picture printed with dots `spacing` pixels apart, the print as it looks from afar), both BGR.

    Each ink is laid down as round dots that grow with the amount of ink, at its own angle. One ink
    alone prints the picture in black. The scanner sees the sheet a little soft and with some grain.
    """
    high, wide = picture.shape[:2]
    lit = light(picture)
    if inks == "k":
        cover = {"k": 1 - (0.2126 * lit[..., 0] + 0.7152 * lit[..., 1] + 0.0722 * lit[..., 2])}
    else:
        black = 0.8 * (1 - lit).min(axis=2)
        rest = (1 - lit - black[..., None]) / np.maximum(1 - black[..., None], 1e-6)
        cover = {name: plane for name, plane in zip("cmyk", (rest[..., 0], rest[..., 1], rest[..., 2], black)) if name in inks}
    sheet = np.ones((high * fine, wide * fine, 3), np.float32) * light(PAPER)
    even = np.ones((high, wide, 3), np.float32) * light(PAPER)
    y, x = np.mgrid[0:high * fine, 0:wide * fine].astype(np.float32)
    for name, amount in cover.items():
        a = math.radians(TURNED[name] + turn)
        u = (x * math.cos(a) + y * math.sin(a)) / (spacing * fine)
        v = (-x * math.sin(a) + y * math.cos(a)) / (spacing * fine)
        spot = 0.5 - (np.cos(2 * np.pi * u) + np.cos(2 * np.pi * v)) / 4
        order = np.sort(np.random.default_rng(1).choice(spot.ravel(), 100000))
        level = np.interp(spot, order, np.linspace(0, 1, len(order))).astype(np.float32)
        on = cv2.resize(amount, (wide * fine, high * fine), interpolation=cv2.INTER_LINEAR) > level
        sheet *= 1 - on[..., None] * (1 - light(INK[name]))
        even *= 1 - amount[..., None] * (1 - light(INK[name]))
    scan = cv2.GaussianBlur(cv2.resize(sheet, (wide, high), interpolation=cv2.INTER_AREA), (0, 0), 0.6)
    even = cv2.GaussianBlur(even, (0, 0), 0.6)
    scan = values(scan) * 255 + np.random.default_rng(seed).normal(0, noise, scan.shape)
    whole = lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)[..., ::-1].copy()   # noqa: E731
    return whole(scan), whole(values(even) * 255)


def text(wide=900, high=420, paper=(238, 244, 246)):
    """Plain paper with lines of writing, as a scanner sees it."""
    page = np.full((high, wide, 3), paper, np.uint8)
    y = 36
    for row in range(40):
        if y > high - 12:
            break
        size = (0.45, 0.6, 0.8)[row % 3]
        cv2.putText(page, "Plain text beside the picture keeps its sharp edges 0123456789", (24 + 7 * row, y),
                    cv2.FONT_HERSHEY_SIMPLEX if row % 2 else cv2.FONT_HERSHEY_COMPLEX, size, (25, 25, 25),
                    1 if size < 0.7 else 2, cv2.LINE_AA)
        y += int(46 * size) + 8
    page = cv2.GaussianBlur(page, (0, 0), 0.6).astype(np.float32)
    return np.clip(np.rint(page + np.random.default_rng(5).normal(0, 1.0, page.shape)), 0, 255).astype(np.uint8)


def likeness(one, two):
    """How alike two pictures are, in decibels: 10 more is a third of the difference."""
    return float(10 * np.log10(255 ** 2 / max(1e-9, np.mean((one.astype(np.float32) - two.astype(np.float32)) ** 2))))


def planes(picture):
    return [picture[..., c].astype(np.float32) / 255 for c in range(3)]


class Descreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.picture = drawn()
        cls.print, cls.even = printed(cls.picture, 4.0)
        cls.scan = cls.save("print.png", cls.print)

    @classmethod
    def save(cls, name, picture):
        path = os.path.join(cls.dir, name)
        assert cv2.imwrite(path, picture)
        return path

    def ask(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.restore.descreen@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        return reply["result"]["outputs"]["image"] if "result" in reply else reply["error"]["data"]

    def cleaned(self, path, **settings):
        out = self.ask(path, **settings)
        self.assertIn("path", out, out)
        return cv2.imread(out["path"], cv2.IMREAD_UNCHANGED), out["props"]

    def blurred(self, scan, even, spacing):
        """The best a plain blur does: the likeness to the print at the blur that suits this scan best."""
        return max(likeness(cv2.GaussianBlur(scan, (0, 0), part * spacing), even) for part in (0.35, 0.45, 0.55, 0.65, 0.8, 1.0))

    def test_the_dots_of_four_inks_are_found_with_their_spacing_and_angles(self):
        result, props = self.cleaned(self.scan)
        self.assertTrue(props["dots_found"])
        self.assertNotIn("warnings", props)
        self.assertAlmostEqual(props["spacing"], 4.0, delta=0.04)
        self.assertEqual(props["inks"], 4)
        self.assertEqual(len(props["angles"]), 4)
        for found, true in zip(props["angles"], (0, 15, 45, 75)):
            self.assertLess(abs(found - true), 1.5)
        self.assertGreater(props["changed"], 0.99)
        self.assertEqual((props["width"], props["height"]), (result.shape[1], result.shape[0]))
        self.assertEqual(result.shape, self.print.shape)

    def test_the_dots_are_gone_and_the_picture_is_the_print_seen_from_afar(self):
        result, _ = self.cleaned(self.scan)
        self.assertIsNotNone(descreen.find(planes(self.print)))
        self.assertIsNone(descreen.find(planes(result)))
        self.assertGreater(likeness(result, self.even), likeness(self.print, self.even) + 10)
        self.assertGreater(likeness(result, self.even), self.blurred(self.print, self.even, 4.0) + 2)

    def test_one_ink_at_many_spacings(self):
        for spacing in (2.8, 3.5, 5.0, 7.5, 11.0):
            with self.subTest(spacing=spacing):
                scan, even = printed(self.picture, spacing, inks="k", seed=int(spacing * 10))
                result, found, share = descreen.clean(scan)
                self.assertAlmostEqual(found["spacing"], spacing, delta=0.015 * spacing)
                self.assertEqual(found["inks"], 1)
                self.assertEqual(len(found["rows"]), 2)
                self.assertLess(abs(found["angles"][0] - 45), 1.5)
                self.assertGreater(share, 0.99)
                self.assertIsNone(descreen.find(planes(result)))
                self.assertGreater(likeness(result, even), self.blurred(scan, even, spacing) + 2)

    def test_four_inks_at_other_spacings(self):
        for spacing in (3.3, 5.2, 7.1, 10.0):
            with self.subTest(spacing=spacing):
                scan, even = printed(self.picture, spacing, seed=int(spacing * 10))
                result, found, share = descreen.clean(scan)
                self.assertAlmostEqual(found["spacing"], spacing, delta=0.015 * spacing)
                self.assertGreater(found["inks"], 1)
                self.assertGreater(share, 0.99)
                self.assertIsNone(descreen.find(planes(result)))
                self.assertGreater(likeness(result, even), self.blurred(scan, even, spacing) + 1)

    def test_a_sheet_laid_crooked_on_the_scanner(self):
        scan, even = printed(self.picture, 5.0, inks="k", turn=9.0)
        result, found, _ = descreen.clean(scan)
        self.assertLess(abs(found["angles"][0] - 54), 1.5)
        self.assertIsNone(descreen.find(planes(result)))

    def test_dots_are_mixed_as_light_so_the_print_is_not_darkened(self):
        # Half the paper under black dots reflects half the light. As a number in a file that is 188, not 128.
        flat = np.full((240, 320, 3), 0.5 ** (1 / 2.2), np.float32)
        scan, even = printed(flat, 8.0, inks="k", noise=0.0)
        result, found, _ = descreen.clean(scan)
        middle = (slice(40, 200), slice(40, 280))
        true = float(even[middle].mean())
        self.assertLess(abs(float(result[middle].mean()) - true), 2.0)
        self.assertGreater(true - float(scan[middle].mean()), 15)       # averaging the numbers would be this much too dark

    def test_a_black_line_over_a_tint_stays_black_and_sharp(self):
        # Comics and headlines: solid black ink over an area of dots.
        tint = np.full((240, 320, 3), (0.95, 0.55, 0.4), np.float32)
        scan, even = printed(tint, 4.0)
        for sheet in (scan, even):
            cv2.line(sheet, (40, 30), (280, 210), (20, 20, 20), 7, cv2.LINE_AA)
        result, found, _ = descreen.clean(scan)
        self.assertIsNone(descreen.find(planes(result)))
        spots = [(30 + round(180 * part / 20), 40 + round(240 * part / 20)) for part in range(4, 17)]
        self.assertLess(max(int(result[spot].max()) for spot in spots), 32)         # the ink is 20
        plain = cv2.GaussianBlur(scan, (0, 0), 0.9 * 4.0)       # a blur that takes the same dots out
        self.assertGreater(min(int(plain[spot].max()) for spot in spots), 50)
        self.assertGreater(likeness(result, even), likeness(plain, even) + 4)

    def test_small_black_words_over_a_tint_are_not_blurred_away(self):
        # A caption in a tinted box: strokes thinner than the dots are apart. They are not in even rows, so they stay.
        for inks, spacing, tint, size, thick, gain in (("cmyk", 4.0, (0.95, 0.75, 0.6), 0.8, 2, 1.5),
                                                       ("k", 4.0, (0.95, 0.75, 0.6), 1.4, 3, 4.0),
                                                       ("cmyk", 7.0, (0.6, 0.7, 0.9), 0.5, 1, 0.2)):
            with self.subTest(inks=inks, spacing=spacing):
                scan, even = printed(np.full((300, 600, 3), tint, np.float32), spacing, inks=inks)
                for sheet in (scan, even):
                    for row in range(1, 9):
                        cv2.putText(sheet, "Black words printed over a tint of dots 0123456789"[row % 7:], (10 + 3 * row, 32 * row),
                                    cv2.FONT_HERSHEY_SIMPLEX, size, (20, 20, 20), thick, cv2.LINE_AA)
                result, found, share = descreen.clean(scan)
                self.assertAlmostEqual(found["spacing"], spacing, delta=0.015 * spacing)
                self.assertGreater(share, 0.99)
                self.assertIsNone(descreen.find(planes(result)))
                self.assertGreater(likeness(result, even), self.blurred(scan, even, spacing) + gain)

    def test_dots_hidden_under_heavy_lettering_are_cleaned_when_asked(self):
        # Heavy black words close together over a light tint: the dots are too faint beside them to be found.
        scan, even = printed(np.full((300, 600, 3), (0.85, 0.85, 0.88), np.float32), 4.0)
        for sheet in (scan, even):
            for row in range(1, 12):
                cv2.putText(sheet, "Heavy black words set close together 0123456789", (5, 26 * row),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (25, 25, 25), 3, cv2.LINE_AA)
        path = self.save("heavy.png", scan)
        result, props = self.cleaned(path)
        self.assertFalse(props["dots_found"])
        self.assertTrue(np.array_equal(result, scan))
        result, props = self.cleaned(path, spacing=4)
        self.assertTrue(props["dots_found"])
        self.assertLess(props["changed"], 0.05)
        self.assertIn("use area: all", props["warnings"][0])
        result, props = self.cleaned(path, spacing=4, area="all")
        self.assertEqual(props["changed"], 1.0)
        self.assertNotIn("warnings", props)
        self.assertGreater(likeness(result, even), max(likeness(scan, even), self.blurred(scan, even, 4.0)) + 0.25)

    def test_a_heavy_headline_over_a_light_tint_leaves_no_patch_of_dots(self):
        # Right beside thick black letters the dots are hard to follow. The tint is cleaned there as well.
        scan, _ = printed(np.full((300, 600, 3), (0.85, 0.85, 0.88), np.float32), 4.0)
        cv2.putText(scan, "Testen", (10, 200), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 5, (25, 25, 25), 14, cv2.LINE_AA)
        result, found, share = descreen.clean(scan)
        self.assertGreater(share, 0.999)
        self.assertIsNone(descreen.find(planes(result)))

    def page(self, spacing=4.0, inks="cmyk", gap=120):
        """Writing on plain paper with a printed picture below it: (scan, where the writing is, where the picture is)."""
        words = text()
        scan, _ = printed(drawn(400, 300), spacing, inks=inks, seed=3)
        sheet = np.full((words.shape[0] + gap + 340, words.shape[1], 3), (238, 244, 246), np.uint8)
        sheet = np.clip(sheet + np.random.default_rng(6).normal(0, 1.0, sheet.shape), 0, 255).astype(np.uint8)
        sheet[:words.shape[0]] = words
        top = words.shape[0] + gap
        sheet[top:top + 300, 60:460] = scan
        return sheet, (slice(0, words.shape[0]), slice(None)), (slice(top, top + 300), slice(60, 460))

    def test_plain_text_beside_a_picture_is_left_as_it_was_scanned(self):
        for inks in ("cmyk", "k"):
            with self.subTest(inks=inks):
                sheet, words, picture = self.page(inks=inks)
                result, props = self.cleaned(self.save(f"page-{inks}.png", sheet))
                self.assertTrue(props["dots_found"])
                self.assertTrue(np.array_equal(result[words], sheet[words]))
                self.assertIsNotNone(descreen.find(planes(np.ascontiguousarray(sheet[picture]))))
                self.assertIsNone(descreen.find(planes(np.ascontiguousarray(result[picture]))))
                self.assertGreater(props["changed"], 0.15)
                self.assertLess(props["changed"], 0.45)

    def test_a_deep_shadow_at_the_rim_of_a_print_is_cleaned_with_it(self):
        # Its dots are too faint to follow and paper lies right beside it, but it is one patch of ink with the print.
        sheet, words, picture = self.page(spacing=7.0, inks="k")
        seen = planes(sheet)
        views = [np.maximum(np.maximum(seen[0], seen[1]), seen[2]), np.minimum(np.minimum(seen[0], seen[1]), seen[2])]
        found = descreen.find(seen)
        cover = descreen._where(views, found["rows"], found["spacing"])
        self.assertGreater(float(cover[picture].min()), 0.95)
        self.assertEqual(float(cover[words].max()), 0.0)

    def test_all_changes_the_text_as_well(self):
        sheet, words, picture = self.page()
        result, props = self.cleaned(self.save("page-all.png", sheet), area="all")
        self.assertEqual(props["changed"], 1.0)
        self.assertGreater(float((result[words] != sheet[words]).any(axis=2).mean()), 0.5)

    def test_a_small_print_on_a_large_page_is_found(self):
        sheet = np.full((1100, 1500, 3), (238, 244, 246), np.uint8)
        sheet = np.clip(sheet + np.random.default_rng(7).normal(0, 1.0, sheet.shape), 0, 255).astype(np.uint8)
        words = text(wide=1500, high=300)
        sheet[:300] = words
        scan, _ = printed(drawn(200, 160), 4.0, inks="k", seed=4)
        sheet[700:860, 900:1100] = scan
        result, found, share = descreen.clean(sheet)
        self.assertAlmostEqual(found["spacing"], 4.0, delta=0.06)
        self.assertTrue(np.array_equal(result[:300], sheet[:300]))
        self.assertIsNone(descreen.find(planes(np.ascontiguousarray(result[700:860, 900:1100]))))
        self.assertLess(share, 0.08)

    def test_pictures_without_dots_come_back_as_they_were(self):
        smooth = (self.picture[..., ::-1] * 255).astype(np.uint8)
        grainy = np.clip(smooth + np.random.default_rng(8).normal(0, 4, smooth.shape), 0, 255).astype(np.uint8)
        for name, picture in (("smooth", smooth), ("grainy", grainy), ("text", text()),
                              ("double", cv2.resize(grainy, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))):
            with self.subTest(name=name):
                result, props = self.cleaned(self.save(f"plain-{name}.png", picture))
                self.assertFalse(props["dots_found"])
                self.assertEqual((props["spacing"], props["inks"], props["angles"], props["changed"]), (0, 0, [], 0.0))
                self.assertTrue(any("No printing dots" in warning for warning in props["warnings"]))
                self.assertTrue(np.array_equal(result, picture))
        for name in ("landscape.png", "text-sample.png", "handwriting.png", "panorama-left.jpg"):
            with self.subTest(name=name):
                self.assertFalse(self.ask(os.path.join(FIXTURES, "image", name))["props"]["dots_found"])
        # A photo enlarged to twice its size has even rows of its own, in one direction at a time.
        large = cv2.resize(cv2.imread(os.path.join(FIXTURES, "image", "landscape.png")), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        self.assertIsNone(descreen.find(planes(large)))

    def test_the_blocks_of_a_jpeg_file_are_not_dots(self):
        # A JPEG stores the picture in blocks of 8 pixels, and a strongly squeezed one shows them as an even grid.
        grainy = np.clip((self.picture[..., ::-1] * 255) + np.random.default_rng(9).normal(0, 6, self.picture.shape), 0, 255)
        path = os.path.join(self.dir, "squeezed.jpg")
        self.assertTrue(cv2.imwrite(path, grainy.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 12]))
        result, props = self.cleaned(path)
        self.assertFalse(props["dots_found"])
        self.assertTrue(np.array_equal(result, cv2.imread(path)))
        # Smooth bands of colour show the blocks most: a grid 8 pixels apart with rows at right angles, like dots.
        y, x = np.mgrid[0:480, 0:640].astype(np.float32)
        bands = cv2.cvtColor(cv2.merge([(x / 640 * 179).astype(np.uint8), np.full((480, 640), 255, np.uint8),
                                        (128 + y / 480 * 127).astype(np.uint8)]), cv2.COLOR_HSV2BGR)
        path = os.path.join(self.dir, "bands.jpg")
        self.assertTrue(cv2.imwrite(path, bands, [cv2.IMWRITE_JPEG_QUALITY, 25]))
        result, props = self.cleaned(path)
        self.assertFalse(props["dots_found"])
        self.assertTrue(np.array_equal(result, cv2.imread(path)))
        # A print saved as JPEG is still a print.
        path = os.path.join(self.dir, "print.jpg")
        self.assertTrue(cv2.imwrite(path, self.print, [cv2.IMWRITE_JPEG_QUALITY, 85]))
        result, props = self.cleaned(path)
        self.assertAlmostEqual(props["spacing"], 4.0, delta=0.04)
        self.assertIsNone(descreen.find(planes(result)))

    def test_stripes_and_ruled_paper_are_not_dots(self):
        y, x = np.mgrid[0:400, 0:600].astype(np.float32)
        stripes = 128 + 90 * np.sin(2 * np.pi * (x * 0.9 + y * 0.3) / 5.0)
        ruled = np.full((400, 600), 235, np.float32)
        ruled[::24] = 60
        ruled[:, ::24] = 60
        for name, picture in (("stripes", stripes), ("ruled", ruled)):
            with self.subTest(name=name):
                picture = cv2.GaussianBlur(picture, (0, 0), 0.6) + np.random.default_rng(2).normal(0, 1.5, picture.shape)
                picture = cv2.merge([np.clip(picture, 0, 255).astype(np.uint8)] * 3)
                self.assertIsNone(descreen.find(planes(picture)))

    def test_dots_too_far_apart_are_not_taken_for_finer_ones(self):
        scan, even = printed(self.picture, 14.0, inks="k")
        path = self.save("wide.png", scan)
        result, props = self.cleaned(path)
        self.assertFalse(props["dots_found"])
        self.assertTrue(np.array_equal(result, scan))
        self.assertIn("give their spacing", props["warnings"][0])
        result, props = self.cleaned(path, spacing=14)
        self.assertTrue(props["dots_found"])
        self.assertEqual((props["spacing"], props["inks"]), (14, 1))
        self.assertNotIn("warnings", props)
        self.assertGreater(likeness(result, even), likeness(scan, even) + 8)

    def test_a_spacing_that_is_not_there_keeps_the_picture_and_says_so(self):
        smooth = (self.picture[..., ::-1] * 255).astype(np.uint8)
        path = self.save("no-dots.png", smooth)
        result, props = self.cleaned(path, spacing=5)
        self.assertEqual((props["dots_found"], props["changed"]), (False, 0))
        self.assertTrue(np.array_equal(result, smooth))
        self.assertIn("No dots 5 pixels apart", props["warnings"][0])
        self.assertIn("area: all", props["warnings"][0])
        result, props = self.cleaned(path, spacing=5, area="all")
        self.assertEqual((props["dots_found"], props["changed"]), (False, 1.0))
        self.assertIn("whole picture was smoothed", props["warnings"][0])
        self.assertFalse(np.array_equal(result, smooth))

    def poster(self, spacing=8, turn=0.0):
        """A white page with hard black dots on its left and heavy black lettering on its right."""
        sheet = np.full((640, 960), 255, np.uint8)
        across, down = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        for i in range(-200, 200):
            for j in range(-200, 200):
                x, y = 240 + (i * across - j * down) * spacing, 320 + (i * down + j * across) * spacing
                if 40 <= x <= 440 and 40 <= y <= 600:
                    cv2.circle(sheet, (round(x * 16), round(y * 16)), round(spacing * 4), 0, -1, cv2.LINE_AA, 4)
        cv2.putText(sheet, "STUDIO", (500, 340), cv2.FONT_HERSHEY_SIMPLEX, 3.2, 0, 8, cv2.LINE_AA)
        return cv2.merge([sheet] * 3), (slice(230, 390), slice(480, 960)), (slice(60, 580), slice(60, 420))

    def test_heavy_lettering_beside_dots_stays_black_whatever_spacing_is_given(self):
        sheet, words, dots = self.poster()
        path = self.save("poster.png", sheet)
        for spacing in (0, 8):                              # found without being told, and given
            with self.subTest(spacing=spacing):
                result, props = self.cleaned(path, spacing=spacing)
                self.assertEqual((props["dots_found"], props["spacing"], props["angles"]), (True, 8, [0.0]))
                self.assertTrue(np.array_equal(result[words], sheet[words]))
                self.assertLess(float(result[dots].std()), 0.1 * float(sheet[dots].std()))
                self.assertTrue(0.3 < props["changed"] < 0.55)
        for spacing in (5, 20, 64):                         # spacings the dots do not have
            with self.subTest(spacing=spacing):
                result, props = self.cleaned(path, spacing=spacing)
                self.assertTrue(np.array_equal(result, sheet))
                self.assertEqual((props["dots_found"], props["changed"]), (False, 0))
                self.assertIn(f"No dots {spacing} pixels apart", props["warnings"][0])
                self.assertIn("Dots 8 pixels apart were found: leave spacing at 0", props["warnings"][0])
        result, props = self.cleaned(path, spacing=64, area="all")
        self.assertEqual(props["changed"], 1.0)
        self.assertGreater(int(result[words].min()), 200)       # asked for: the lettering goes with the dots

    def coarse(self, spacing, size, weight, gap=None):
        """Black dots as far apart as letters are wide, and a word across clear paper from them."""
        sheet = np.full((640, 960), 255, np.uint8)
        for y in range(spacing // 2, 640, spacing):
            for x in range(spacing // 2, 433, spacing):
                cv2.circle(sheet, (x, y), round(spacing * 10 / 32), 0, -1)
        last = int(np.flatnonzero((sheet < 128).any(axis=0))[-1])
        word = np.full_like(sheet, 255)
        start = 520 if gap is None else last + 1 + round(gap * spacing)
        cv2.putText(word, "STUDIO", (start, 320), cv2.FONT_HERSHEY_SIMPLEX, size, 0, weight)
        if gap is not None:                                 # exactly this much clear paper before the first letter
            word = np.roll(word, start - int(np.flatnonzero((word < 128).any(axis=0))[0]), axis=1)
        return cv2.merge([np.minimum(sheet, word)] * 3), word < 128, (slice(40, 600), slice(40, 400))

    def test_a_word_across_clear_paper_from_coarse_dots_is_left_as_it_is(self):
        # What is known about a print reaches a few dot spacings past its rim. With dots this far apart that is
        # as far as the next word, so the paper between the two has to keep them apart.
        pages = [(32, 3, 4, None), (32, 3, 8, None), (32, 1, 2, None), (24, 3, 4, None), (16, 1.5, 2, None),
                 (32, 3, 4, 1.5), (32, 0.6, 1, 1.5), (16, 1, 2, 1.5), (12, 0.6, 1, 1.5), (8, 3, 8, 1.5)]
        for spacing, size, weight, gap in pages:
            with self.subTest(spacing=spacing, size=size, weight=weight, gap=gap):
                sheet, word, dots = self.coarse(spacing, size, weight, gap)
                result, props = self.cleaned(self.save("coarse.png", sheet), spacing=spacing)
                self.assertEqual((props["dots_found"], props["spacing"], props["angles"]), (True, spacing, [0.0]))
                around = cv2.dilate(word.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                self.assertEqual(int((result[around] != sheet[around]).sum()), 0)       # every letter, and its edge
                self.assertLess(float(result[dots].std()), 0.1 * float(sheet[dots].std()))

    def test_a_print_in_parts_with_paper_between_them_is_cleaned_in_every_part(self):
        # Clear paper keeps a word apart from a print, and must not keep a print apart from its other half.
        first, even = printed(self.picture, 6.0, inks="k")
        paper = printed(np.ones((8, 8, 3), np.float32), 6.0, inks="k", noise=0)[0][0, 0]
        sheet = np.full((first.shape[0], 2 * first.shape[1] + 90, 3), paper, np.uint8)
        sheet[:, :first.shape[1]] = first
        sheet[:, -first.shape[1]:] = first
        result, props = self.cleaned(self.save("two.png", sheet))
        self.assertTrue(props["dots_found"])
        for part in (result[:, :first.shape[1]], result[:, -first.shape[1]:]):
            self.assertGreater(likeness(part, even), likeness(first, even) + 8)
        self.assertLess(abs(likeness(result[:, :first.shape[1]], even) - likeness(result[:, -first.shape[1]:], even)), 0.5)

    def test_the_last_dots_of_a_tint_that_fades_into_the_paper_go_with_it(self):
        # Where a tint fades out, its last dots stand alone on the paper as a word does. Nothing of it is kept back.
        high, wide = self.picture.shape[:2]
        y, x = np.mgrid[0:high, 0:wide].astype(np.float32)
        far = np.hypot((x - wide / 2) / (wide / 2), (y - high / 2) / (high / 2))
        fade = np.clip((1.15 - far) / 0.6, 0, 1) * (0.55 + 0.45 * np.sin(x / 9) * np.sin(y / 7))
        for spacing, inks in ((4.0, "cmyk"), (4.0, "k"), (7.0, "cmyk")):
            with self.subTest(spacing=spacing, inks=inks):
                scan, _ = printed((1 - (1 - self.picture) * fade[..., None]).astype(np.float32), spacing, inks=inks)
                apart, kept = descreen._apart, []
                descreen._apart = lambda *told: kept.append(apart(*told)) or kept[-1]
                try:
                    _, found, _ = descreen.clean(scan)
                finally:
                    descreen._apart = apart
                self.assertIsNotNone(found)
                self.assertEqual([int(one.sum()) for one in kept], [0])

    def test_dots_in_upright_rows_are_found(self):
        # Small hard dots mark their overtones more clearly than their own rate.
        for spacing, turn in ((6, 0.0), (7, 0.0), (10, 0.0), (8, 15.0), (8, 45.0)):
            with self.subTest(spacing=spacing, turn=turn):
                sheet, words, dots = self.poster(spacing, turn)
                found = descreen.find(planes(sheet))
                self.assertIsNotNone(found)
                self.assertAlmostEqual(found["spacing"], spacing, delta=0.02 * spacing)
                self.assertEqual((found["inks"], found["angles"]), (1, [turn]))
                result, _, share = descreen.clean(sheet)
                self.assertTrue(np.array_equal(result[words], sheet[words]))
                self.assertLess(float(result[dots].std()), 0.1 * float(sheet[dots].std()))

    def test_strength_mixes_further(self):
        # A soft wave three dots wide: half the strength keeps it, twice the strength takes it away with the dots.
        x = np.mgrid[0:300, 0:420][1].astype(np.float32)
        wave = np.cos(2 * np.pi * x / 18)
        scan, even = printed(np.repeat((0.6 + 0.06 * wave)[..., None], 3, axis=2), 6.0, inks="k")
        path = self.save("wave.png", scan)
        middle = (slice(40, 260), slice(40, 380))

        def left(picture):
            gray = picture[middle].astype(np.float32).mean(axis=2)
            return float(abs(((gray - gray.mean()) * wave[middle]).mean()) * 2)

        sizes = [left(self.cleaned(path, strength=strength)[0]) for strength in (0.5, 1, 2)]
        self.assertGreater(left(even), 10)
        self.assertGreater(sizes[0], 1.5 * sizes[1])
        self.assertGreater(sizes[1], 3 * sizes[2])

    def test_settings_out_of_range_are_refused(self):
        for settings in ({"spacing": 1}, {"spacing": 100}, {"strength": 0.2}, {"strength": 3}, {"area": "some"}):
            with self.subTest(settings=settings):
                error = self.ask(self.scan, **settings)
                self.assertEqual(error["code"], "input.invalid")
                self.assertIn("bin/cw describe image.restore.descreen", error["fix"])

    def test_sixteen_bits_see_through_parts_and_the_colour_profile_stay(self):
        eight, _ = self.cleaned(self.scan)
        deep, props = self.cleaned(self.save("deep.png", self.print.astype(np.uint16) * 257))
        self.assertEqual(deep.dtype, np.uint16)
        self.assertLess(float(np.abs(deep.astype(np.int32) // 257 - eight).mean()), 0.6)
        clear = np.dstack([self.print, np.full(self.print.shape[:2], 255, np.uint8)])
        clear[:40, :, 3] = 0
        clear[40:80, :, 3] = 128
        result, _ = self.cleaned(self.save("clear.png", clear))
        self.assertTrue(np.array_equal(result[..., 3], clear[..., 3]))
        self.assertTrue(np.array_equal(result[..., :3], eight))
        icc = b"\0" * 16 + b"RGB " + b"\0" * 108
        tagged = os.path.join(self.dir, "tagged.png")
        photos.write(tagged, self.print, icc)
        with open(self.ask(tagged)["path"], "rb") as f:
            self.assertEqual(photos.profile(f.read()), icc)

    def test_a_gray_scan_stays_gray(self):
        scan, _ = printed(self.picture, 4.0, inks="k")
        gray = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)
        result, props = self.cleaned(self.save("gray.png", gray))
        self.assertEqual(props["inks"], 1)
        self.assertTrue(np.array_equal(result[..., 0], result[..., 1]) and np.array_equal(result[..., 1], result[..., 2]))
        self.assertIsNone(descreen.find(planes(result)))

    def test_the_same_scan_gives_the_same_picture(self):
        first, second = self.ask(self.scan), self.ask(self.scan)
        with open(first["path"], "rb") as one, open(second["path"], "rb") as two:
            self.assertEqual(one.read(), two.read())
        self.assertEqual(first["props"], second["props"])

    def test_files_that_are_not_pictures_are_reported(self):
        self.assertEqual(self.ask(os.path.join(self.dir, "gone.png"))["code"], "input.unreadable")
        self.assertEqual(self.ask(os.path.join(FIXTURES, "text", "sample.txt"))["code"], "input.unreadable")
        hdr = self.save("float.tiff", np.full((64, 64, 3), 0.5, np.float32))
        self.assertEqual(self.ask(hdr)["code"], "input.unsuitable")
        tiny, props = self.cleaned(self.save("tiny.png", self.print[:40, :40]))
        self.assertFalse(props["dots_found"])
        self.assertTrue(np.array_equal(tiny, self.print[:40, :40]))

    def test_the_fixture_is_a_print_whose_dots_are_found(self):
        result, props = self.cleaned(os.path.join(FIXTURES, "image", "printed-picture.jpg"))
        self.assertTrue(props["dots_found"])
        self.assertAlmostEqual(props["spacing"], 4.0, delta=0.05)
        self.assertGreater(props["inks"], 1)
        self.assertGreater(props["changed"], 0.5)
        self.assertLess(props["changed"], 0.9)
        self.assertIsNone(descreen.find(planes(result)))
        scan = cv2.imread(os.path.join(FIXTURES, "image", "printed-picture.jpg"))
        self.assertTrue(np.array_equal(result[:96], scan[:96]))         # the line of writing above the picture
        shadow = (slice(400, 436), slice(60, 460))      # the dark foot of the picture: its dots are too faint to follow
        self.assertGreater(float((result[shadow] != scan[shadow]).any(axis=2).mean()), 0.95)


if __name__ == "__main__":
    unittest.main()
