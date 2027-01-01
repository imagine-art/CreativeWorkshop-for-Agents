"""Tests for image.convert.cartoon."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import tifffile
from PIL import ExifTags, Image, ImageCms, ImageDraw, ImageOps
from skimage import color

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")
sys.path.insert(0, SRC)
import cartoon  # noqa: E402


def scene(width=240, height=180):
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = y / max(height - 1, 1)
    xn = x / max(width - 1, 1)
    arr = np.stack([0.35 + 0.3 * yn, 0.62 + 0.2 * yn, 0.90 - 0.05 * xn], axis=-1)
    out = Image.fromarray(np.rint(arr * 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    d.ellipse((width * .15, height * .2, width * .55, height * .8), fill=(225, 45, 35))
    d.rectangle((width * .6, height * .4, width * .9, height * .9), fill=(35, 150, 65))
    d.rectangle((width * .05, height * .05, width * .12, height * .15), fill=(255, 255, 255))
    return np.asarray(out).copy()


def read(path):
    with Image.open(path) as im:
        return np.asarray(im).copy()


def palette_of(props):
    return np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in props["palette"]], dtype=np.uint8)


class CartoonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = subprocess.Popen([sys.executable, "-I", "-X", "utf8", ADAPTER],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.proc.stdin.close()
        cls.proc.wait(timeout=30)
        cls.proc.stdout.close()
        cls.proc.stderr.close()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, arr, name="in.png", **kw):
        path = os.path.join(self.tmp, name)
        (arr if isinstance(arr, Image.Image) else Image.fromarray(arr)).save(path, **kw)
        return path

    def invoke(self, path, settings=None, omit=False):
        out = tempfile.mkdtemp(dir=self.tmp)
        params = {"capability": "image.convert.cartoon@1", "inputs": {"image": {"path": path, "format": "png"}},
                  "output_dir": out}
        if not omit:
            params["settings"] = settings if settings is not None else {}
        req = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": params}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        self.assertTrue(line, "the provider stopped without an answer")
        return json.loads(line), out

    def ok(self, path, settings=None, omit=False):
        resp, _ = self.invoke(path, settings, omit)
        self.assertNotIn("error", resp, resp)
        out = resp["result"]["outputs"]["image"]
        self.assertEqual(set(resp["result"]["outputs"]), {"image"})
        self.assertEqual(out["format"], "png")
        arr = read(out["path"])
        self.assertEqual((out["props"]["height"], out["props"]["width"]), arr.shape[:2])
        with open(out["path"], "rb") as f:
            out["data"] = f.read()
        return arr, out["props"], out["data"]

    def fails(self, path, settings=None, message=None):
        resp, out = self.invoke(path, settings)
        self.assertIn("error", resp, resp)
        self.assertEqual(os.listdir(out), [], "a failed run must not leave a cartoon")
        if message:
            self.assertIn(message, json.dumps(resp["error"]).lower())
        return resp

    def test_defaults_and_determinism(self):
        src = self.save(scene())
        with open(src, "rb") as f:
            original = f.read()
        a, props, data = self.ok(src, {})
        explicit = dict(cartoon.DEFAULTS)
        self.assertEqual(data, self.ok(src, explicit)[2])
        self.assertEqual(data, self.ok(src, omit=True)[2])
        self.assertEqual(data, self.ok(src, {})[2])
        with open(src, "rb") as f:
            self.assertEqual(original, f.read())
        self.assertEqual(props["colors"], len(props["palette"]))

    def test_solid_regions_and_colour_limit(self):
        rng = np.random.default_rng(4)
        noisy = np.clip(scene().astype(float) + rng.normal(0, 9, (180, 240, 3)), 0, 255).astype(np.uint8)
        src = self.save(noisy)
        for count in (2, 4, 10, 32):
            with self.subTest(colors=count):
                a, props, _ = self.ok(src, {"colors": count, "outlines": "none"})
                self.assertLessEqual(props["colors"], count)
                unique = np.unique(a.reshape(-1, 3), axis=0)
                self.assertLessEqual(len(unique), count)
                allowed = {tuple(c) for c in palette_of(props).tolist()}
                self.assertTrue({tuple(c) for c in unique.tolist()} <= allowed)
                self.assertEqual(len(allowed), len(props["palette"]))
        a = self.ok(src, {"colors": 4})[0]
        self.assertLess(np.unique(a[10:30, 150:230].reshape(-1, 3), axis=0).shape[0], 4)

    def test_outlines_follow_shapes_and_control_width(self):
        im = Image.new("RGB", (1000, 750), (235, 220, 170))
        ImageDraw.Draw(im).ellipse((250, 150, 750, 600), fill=(210, 45, 40))
        src = self.save(im)
        none = self.ok(src, {"outlines": "none", "vibrance": 0.5})[0]
        previous = 0
        for width in ("thin", "medium", "bold"):
            a, props, _ = self.ok(src, {"outlines": width, "ink": "black", "vibrance": 0.5})
            dark = a.max(axis=-1) < 60
            self.assertGreater(int(dark.sum()), previous)
            previous = int(dark.sum())
            self.assertTrue(dark[375, 240:260].any())
            self.assertTrue(dark[375, 740:760].any())
            self.assertFalse(dark[375, 500])
            self.assertFalse(dark[0].any() or dark[-1].any() or dark[:, 0].any() or dark[:, -1].any())
            self.assertGreater(props["outline_width"], 0)
        self.assertFalse((none.max(axis=-1) < 60).any())
        _, props, _ = self.ok(src, {"outlines": "none"})
        self.assertEqual(props["outline_width"], 0)
        brown = self.ok(src, {"ink": "brown", "outlines": "bold"})[0]
        self.assertTrue(np.any(np.all(brown == (51, 31, 23), axis=-1)))
        default = self.ok(src, {"ink": "dark", "outlines": "bold"})[0]
        self.assertLess(int(default[375, 240:260].max(axis=-1).min()), 30)

    def test_outline_between_equally_bright_colours(self):
        # Two colours can differ in hue while having nearly the same lightness.
        first = np.array([255, 0, 0], dtype=np.uint8)
        light = color.rgb2lab(first[None, None, :] / 255.0)[0, 0, 0]
        candidates = np.array([[0, g, 0] for g in range(256)], dtype=np.uint8)
        values = color.rgb2lab(candidates[None, :, :] / 255.0)[0, :, 0]
        second = candidates[int(np.argmin(np.abs(values - light)))]
        arr = np.empty((160, 200, 3), np.uint8)
        arr[:, :100] = first
        arr[:, 100:] = second
        a = self.ok(self.save(arr), {"ink": "black"})[0]
        self.assertTrue((a[80, 97:103].max(axis=-1) < 60).any())

    def test_zero_vibrance_removes_the_retro_tint(self):
        picture = np.ones((160, 240, 3), np.float32)
        picture[30:-30, 30:-30, :2] = 0
        for style in ("classic", "bold", "portrait", "retro"):
            with self.subTest(style=style):
                out, _, _ = cartoon.draw(picture, None, {"style": style, "vibrance": 0})
                self.assertEqual(np.ptp(out[:, :, :3], axis=2).max(), 0)
                self.assertLess(out[80, 120, 0], out[0, 0, 0])
        warm, _, _ = cartoon.draw(picture, None, {"style": "retro", "vibrance": 0.5})
        self.assertGreater(warm[0, 0, 0], warm[0, 0, 2])

    def test_small_pictures_have_distinct_ordered_outlines(self):
        for w, h in ((400, 300), (300, 400), (160, 120), (64, 48), (16, 16)):
            arr = np.empty((h, w, 4), np.uint8)
            arr[:] = (240, 220, 150, 102 if w == 64 else 255)
            arr[:, w // 2:] = (90, 170, 230, 102 if w == 64 else 255)
            src = self.save(arr, f"small-{w}-{h}.png")
            styles = cartoon.CHOICES["style"] if (w, h) in ((400, 300), (64, 48)) else ("classic",)
            for style in styles:
                with self.subTest(w=w, h=h, style=style):
                    previous, _, _ = self.ok(src, {"style": style, "outlines": "none", "ink": "black"})
                    previous_ink = 0
                    plain = previous[..., :3].astype(int)
                    results = {}
                    for outline in ("thin", "medium", "bold"):
                        out, _, data = self.ok(src, {"style": style, "outlines": outline, "ink": "black"})
                        results[outline] = data
                        rgb = out[..., :3].astype(int)
                        old = previous[..., :3].astype(int)
                        self.assertTrue((rgb <= old).all(), (outline, "a wider outline must not use less ink"))
                        ink = int((plain - rgb).sum())
                        self.assertGreater(ink, previous_ink)
                        visible = (old - rgb).max(axis=-1) >= 20
                        self.assertGreaterEqual(int(visible.sum()), max(4, h // 2), outline)
                        if out.shape[2] == 4:
                            np.testing.assert_array_equal(out[..., 3], arr[..., 3])
                        previous, previous_ink = out, ink
                    default = self.ok(src, {"style": style, "ink": "black"})[2]
                    self.assertEqual(default, results["medium"])

    def test_outline_coverage_increases_continuously(self):
        d = np.linspace(0, 10, 201, dtype=np.float32)
        for style, (_, _, _, factor) in cartoon.STYLES.items():
            previous = {o: np.zeros_like(d) for o in ("thin", "medium", "bold")}
            for n in (2, 16, 64, 160, 240, 250, 280, 400, 416, 417, 500, 501, 600, 750, 751, 1000, 1920):
                covered = []
                for outline in ("thin", "medium", "bold"):
                    line = cartoon.LINES[outline] * factor * n
                    line = min(max(line, min(1.0, float(n))), max(1.0, n / 3.0))
                    c = cartoon._outline_coverage(d, line, outline)
                    self.assertTrue((c >= previous[outline] - 1e-6).all(), (style, n, outline))
                    self.assertTrue(((c >= 0) & (c <= 1)).all())
                    previous[outline] = c
                    covered.append(c)
                    original = np.clip(max(1.0, line / 2.0 + 0.25) - d, 0, 1).astype(np.float32)
                    if outline == "medium":
                        np.testing.assert_array_equal(c, original)
                self.assertTrue((covered[0] <= covered[1] + 1e-6).all(), (style, n))
                self.assertTrue((covered[1] <= covered[2] + 1e-6).all(), (style, n))

        # Passing the point where the small-picture adjustment ends does not cause a jump.
        for outline, boundary in (("thin", 1.5), ("medium", 1.5), ("bold", 2.5)):
            a = cartoon._outline_coverage(d, boundary - 1e-4, outline)
            b = cartoon._outline_coverage(d, boundary + 1e-4, outline)
            np.testing.assert_allclose(a, b, atol=0.001)

    def test_zero_vibrance_is_neutral_for_every_style_and_outline(self):
        arr = np.empty((120, 160, 4), np.uint8)
        arr[:] = (255, 255, 255, 102)
        arr[:, :80, :3] = (0, 0, 255)
        for style in cartoon.CHOICES["style"]:
            for outline in cartoon.CHOICES["outlines"]:
                for ink in ("dark", "black"):
                    with self.subTest(style=style, outline=outline, ink=ink):
                        rgb = arr[..., :3].astype(np.float32) / 255
                        out, _, props = cartoon.draw(rgb, arr[..., 3].astype(np.float32) / 255,
                                                     {"style": style, "outlines": outline, "ink": ink, "vibrance": 0})
                        np.testing.assert_array_equal(out[..., 0], out[..., 1])
                        np.testing.assert_array_equal(out[..., 0], out[..., 2])
                        np.testing.assert_array_equal(out[..., 3], arr[..., 3])
                        self.assertGreater(int(out[60, 140, 0]) - int(out[60, 20, 0]), 100)
                        palette = palette_of(props)
                        np.testing.assert_array_equal(palette[:, 0], palette[:, 1])
                        np.testing.assert_array_equal(palette[:, 0], palette[:, 2])

    def test_styles_detail_and_vibrance(self):
        rng = np.random.default_rng(8)
        arr = scene(320, 240)
        im = Image.fromarray(arr)
        d = ImageDraw.Draw(im)
        for k in range(12):
            x = 20 + k * 24
            d.rectangle((x, 200, x + 5, 205), fill=(250, 240, 60))
        arr = np.asarray(im).copy()
        src = self.save(arr)
        results = {}
        for style in cartoon.CHOICES["style"]:
            results[style] = self.ok(src, {"style": style})
            self.assertEqual(results[style][1]["style"], style)
        for x in results:
            for y in results:
                if x < y:
                    self.assertNotEqual(results[x][2], results[y][2], (x, y))
        self.assertGreater(results["bold"][1]["outline_width"], results["classic"][1]["outline_width"])
        low = self.ok(src, {"detail": 0, "outlines": "none"})[0]
        high = self.ok(src, {"detail": 1, "outlines": "none"})[0]
        self.assertFalse(np.array_equal(low, high))
        gray = self.ok(src, {"vibrance": 0})[0]
        self.assertLessEqual(int(np.ptp(gray.astype(int), axis=-1).max()), 1)
        neutral = self.ok(src, {"vibrance": .5})[1]
        vivid = self.ok(src, {"vibrance": 1})[1]
        def chroma(props):
            lab = color.rgb2lab(palette_of(props)[None, :, :] / 255.0)
            return float(np.hypot(lab[..., 1], lab[..., 2]).mean())
        self.assertGreater(chroma(vivid), chroma(neutral))
        random = rng.integers(0, 256, (80, 90, 3), dtype=np.uint8)
        a, props, _ = self.ok(self.save(random, "random.png"), {"colors": 32, "detail": 1})
        self.assertEqual(a.shape, random.shape)
        self.assertLessEqual(props["colors"], 32)

    def test_small_dark_features_survive(self):
        im = Image.new("RGB", (400, 300), (225, 210, 170))
        d = ImageDraw.Draw(im)
        # A gradual background uses several palette colours; the small eye must still be dark.
        arr = np.asarray(im).astype(float).copy()
        y, x = np.mgrid[0:300, 0:400]
        arr[..., 0] -= x / 400 * 55
        arr[..., 1] -= y / 300 * 60
        arr[100:112, 180:194] = (45, 30, 20)
        a, _, _ = self.ok(self.save(np.rint(arr).astype(np.uint8)), {"outlines": "none"})
        self.assertLess(float(a[102:110, 182:192].mean()), 100)

    def check_borders(self, w, h, settings):
        quads = [(220, 50, 45), (40, 170, 70), (45, 70, 220), (230, 190, 40)]
        arr = np.empty((h, w, 3), np.uint8)
        arr[:h // 2, :w // 2] = quads[0]
        arr[:h // 2, w // 2:] = quads[1]
        arr[h // 2:, :w // 2] = quads[2]
        arr[h // 2:, w // 2:] = quads[3]
        src = self.save(arr, f"border-{w}-{h}.png", compress_level=1)
        a, props, _ = self.ok(src, {"vibrance": .5, **settings})
        self.assertEqual(a.shape, (h, w, 3))
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(props["background"], "opaque")
        corners = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
        for (y, x), colour in zip(corners, quads):
            self.assertLessEqual(int(np.abs(a[y, x].astype(int) - colour).max()), 3, (w, h, y, x))
        plain = None
        if settings.get("outlines") == "thin":
            plain = self.ok(src, {"vibrance": .5, **settings, "outlines": "none"})[0]
        borders = [
            (a[0], quads[0], quads[1], w // 2),
            (a[-1], quads[2], quads[3], w // 2),
            (a[:, 0], quads[0], quads[2], h // 2),
            (a[:, -1], quads[1], quads[3], h // 2),
        ]
        plain_borders = None if plain is None else (plain[0], plain[-1], plain[:, 0], plain[:, -1])
        for index, (border, first, second, middle) in enumerate(borders):
            reach = int(np.ceil(props["outline_width"])) + int(np.ceil(max(w, h) / 1200)) + 3
            np.testing.assert_array_less(np.abs(border[:middle - reach].astype(int) - first), 4)
            np.testing.assert_array_less(np.abs(border[middle + reach:].astype(int) - second), 4)
            junction = border[middle - reach:middle + reach]
            if plain_borders is not None:
                # Thin outlines on small pictures use partial coverage but still reach every border.
                fill = plain_borders[index][middle - reach:middle + reach].astype(int)
                darkening = fill - junction.astype(int)
                self.assertTrue(((darkening >= 0).all(axis=-1) & (darkening.max(axis=-1) >= 80)).any(),
                                "the outline must reach the image border")
            elif settings.get("outlines") != "none":
                self.assertTrue((junction.max(axis=-1) < 80).any(), "the outline must reach the image border")

    def test_exact_corners_and_borders_hd(self):
        self.check_borders(1920, 1080, {"style": "portrait", "outlines": "bold"})

    def test_exact_corners_and_borders_4000x3000(self):
        self.check_borders(4000, 3000, {"style": "classic", "detail": 1, "ink": "black"})

    def test_portrait_square_and_tiny(self):
        self.check_borders(301, 503, {"outlines": "thin"})
        self.check_borders(256, 256, {"outlines": "none"})
        self.check_borders(1080, 1920, {"style": "classic", "outlines": "medium", "ink": "black"})
        for w, h in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (1, 1500), (1500, 1), (16, 16)):
            src = self.save(scene(w, h), f"tiny-{w}-{h}.png")
            for settings in ({}, {"style": "bold", "detail": 0}, {"style": "retro", "detail": 1}):
                with self.subTest(w=w, h=h, settings=settings):
                    a, _, _ = self.ok(src, settings)
                    self.assertEqual(a.shape, (h, w, 3))

    def test_transparency_hidden_colours_and_white_background(self):
        arr = np.dstack([scene(), np.full((180, 240), 255, np.uint8)])
        arr[:30, :, 3] = 0
        arr[:, :30, 3] = 0
        arr[30:40, 30:, 3] = 128
        other = arr.copy()
        other[arr[..., 3] == 0, :3] = (255, 0, 255)
        a, props, _ = self.ok(self.save(arr))
        b = self.ok(self.save(other, "other.png"))[0]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[..., 3], arr[..., 3])
        self.assertEqual(props["background"], "transparent")
        self.assertFalse(a[arr[..., 3] == 0].any())

        white, props, _ = self.ok(self.save(arr), {"background": "white"})
        self.assertEqual(white.shape, (180, 240, 3))
        self.assertEqual(props["background"], "white")
        self.assertTrue((white[arr[..., 3] == 0] == 255).all())

        opaque = arr.copy()
        opaque[..., 3] = 255
        self.assertEqual(self.ok(self.save(opaque, "opaque.png"))[0].shape, (180, 240, 3))

    def test_cutout_gets_a_silhouette(self):
        arr = np.zeros((160, 200, 4), np.uint8)
        arr[40:120, 50:150] = (230, 180, 60, 255)
        a, _, _ = self.ok(self.save(arr), {"ink": "black", "outlines": "bold"})
        self.assertTrue((a[40, 100, :3] < 30).all())
        self.assertTrue((a[80, 50, :3] < 30).all())
        self.assertGreater(int(a[80, 100, 0]), 200)

    def test_grey_blue_and_white_keep_contrast(self):
        arr = np.full((160, 240, 3), 255, np.uint8)
        arr[:, :120] = (0, 0, 255)
        a, props, _ = self.ok(self.save(arr), {"vibrance": 0, "outlines": "none"})
        blue = a[20:140, 20:100].astype(int)
        white = a[20:140, 140:220].astype(int)
        self.assertGreater(float(white.mean() - blue.mean()), 100)
        for side in (a,):
            np.testing.assert_array_equal(side[..., 0], side[..., 1])
            np.testing.assert_array_equal(side[..., 0], side[..., 2])
        self.assertGreater(props["colors"], 1)

    def test_uniform_translucent_picture_keeps_colours_and_outlines(self):
        arr = np.full((160, 240, 3), 255, np.uint8)
        arr[:, :120] = (0, 0, 255)
        alpha = np.full((160, 240), 102, np.uint8)
        src = self.save(np.dstack([arr, alpha]), "translucent.png")
        opaque = self.save(arr, "opaque.png")
        for settings in ({}, {"vibrance": 0}, {"vibrance": 0, "outlines": "none"}):
            with self.subTest(settings=settings):
                a, props, _ = self.ok(src, settings)
                ref, ref_props, _ = self.ok(opaque, settings)
                self.assertEqual(a.shape, (160, 240, 4))
                self.assertTrue((a[..., 3] == 102).all())
                np.testing.assert_array_equal(a[..., :3], ref)
                self.assertEqual(props["palette"], ref_props["palette"])
                if settings.get("outlines") != "none":
                    self.assertLess(int(a[20:140, 115:125, :3].max(axis=-1).min()), 40)

        cut = np.dstack([arr, alpha])
        cut[:20] = 0
        a, _, _ = self.ok(self.save(cut, "cut.png"))
        self.assertFalse(a[:20].any())
        self.assertTrue((a[20:, :, 3] == 102).all())
        self.assertTrue((a[20, 20:220, :3].max(axis=-1) < 40).all())

    def test_transparent_single_pixel_in_large_picture(self):
        arr = np.zeros((1500, 1500, 4), np.uint8)
        arr[-1, -1] = (220, 40, 30, 255)
        a, _, _ = self.ok(self.save(arr, compress_level=1))
        self.assertEqual(int(a[-1, -1, 3]), 255)
        self.assertEqual(int(np.count_nonzero(a[..., 3])), 1)

    def test_16_bit_input(self):
        y, x = np.mgrid[0:120, 0:180]
        rgb = np.empty((120, 180, 3), np.uint16)
        rgb[:, :90] = (24000, 16000, 45000)
        rgb[:, 90:] = (56000, 40000, 12000)
        path = os.path.join(self.tmp, "rgb16.tiff")
        tifffile.imwrite(path, rgb, photometric="rgb")
        a, props, data = self.ok(path)
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(data[24], 8)
        self.assertEqual(props["bit_depth"], 8)
        eight = self.ok(self.save(np.rint(rgb / 257).astype(np.uint8), "8.png"))[0]
        self.assertLess(np.abs(a.astype(float) - eight).mean(), 3.0)

        gray = self.save(np.full((130, 130), 32768, np.uint16), "gray16.png")
        g = self.ok(gray)[0]
        self.assertLessEqual(int(np.abs(g.astype(int) - 128).max()), 1)

        alpha = np.where(x < 30, 0, np.where(x < 60, 32768, 65535)).astype(np.uint16)
        rgba = np.dstack([rgb, alpha])
        path = os.path.join(self.tmp, "rgba16.tiff")
        tifffile.imwrite(path, rgba, photometric="rgb")
        a = self.ok(path)[0]
        self.assertEqual(a.shape, (120, 180, 4))
        np.testing.assert_array_equal(a[..., 3], np.rint(alpha / 65535 * 255).astype(np.uint8))

    def test_cmyk_grayscale_palette_and_profiles(self):
        im = Image.fromarray(scene())
        cmyk = self.save(im.convert("CMYK"), "cmyk.jpg", quality=95, dpi=(150, 150))
        with Image.open(cmyk) as opened:
            equivalent = np.asarray(opened.convert("RGB"))
        np.testing.assert_array_equal(self.ok(cmyk)[0], self.ok(self.save(equivalent, "eq.png"))[0])

        gray = self.ok(self.save(im.convert("L"), "gray.png"))[0]
        self.assertLessEqual(int(np.ptp(gray.astype(int), axis=-1).max()), 2)

        palette = im.convert("P", palette=Image.Palette.ADAPTIVE, colors=16)
        pal = self.save(palette, "palette.png", transparency=0)
        with Image.open(pal) as opened:
            expected = np.asarray(opened.convert("RGBA"))[..., 3]
        a = self.ok(pal)[0]
        self.assertEqual(a.shape[-1], 4)
        np.testing.assert_array_equal(a[..., 3], expected)

        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        src = self.save(im, "icc.png", icc_profile=profile, dpi=(200, 300))
        resp, _ = self.invoke(src)
        self.assertNotIn("error", resp)
        with Image.open(resp["result"]["outputs"]["image"]["path"]) as out:
            self.assertEqual(out.info.get("icc_profile"), profile)
            self.assertAlmostEqual(out.info["dpi"][0], 200, delta=1)
            self.assertAlmostEqual(out.info["dpi"][1], 300, delta=1)

    def test_every_exif_orientation(self):
        im = Image.fromarray(scene(160, 120))
        base = os.path.join(self.tmp, "orientation.png")
        deep = np.asarray(im).astype(np.uint16) * 257
        plain = os.path.join(self.tmp, "plain.tiff")
        tifffile.imwrite(plain, deep, photometric="rgb")
        for orientation in range(1, 9):
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = orientation
            im.save(base, exif=exif, dpi=(100, 200))
            with Image.open(base) as opened:
                upright = np.asarray(ImageOps.exif_transpose(opened)).copy()
            a, _, data = self.ok(base)
            np.testing.assert_array_equal(a, self.ok(self.save(upright, "upright.png"))[0],
                                          err_msg=f"orientation {orientation}")
            path = os.path.join(self.tmp, "deep.tiff")
            tifffile.imwrite(path, deep, photometric="rgb", extratags=[(274, "H", 1, orientation, False)])
            b = self.ok(path)[0]
            expected = self.ok(self.save(upright, "upright.png"))[0]
            self.assertEqual(b.shape, expected.shape, orientation)
            self.assertLess(float(np.abs(b.astype(int) - expected.astype(int)).mean()), 3.0)

    def test_flat_images_warn(self):
        for colour in ((0, 0, 0), (255, 255, 255), (90, 140, 200)):
            a, props, _ = self.ok(self.save(np.full((140, 150, 3), colour, np.uint8)), {"vibrance": .5})
            self.assertTrue(any("single flat colour" in n for n in props["warnings"]))
            self.assertEqual(props["colors"], 1)
            np.testing.assert_array_equal(a, np.full((140, 150, 3), colour, np.uint8))

    def test_animation_is_rejected(self):
        first = Image.fromarray(scene(140, 130))
        second = Image.new("RGB", first.size, (10, 20, 200))
        path = os.path.join(self.tmp, "anim.gif")
        first.save(path, save_all=True, append_images=[second], duration=100, loop=0)
        self.fails(path, message="single-frame")

    def test_invalid_settings_and_files(self):
        src = self.save(scene())
        invalid = [
            {"style": "charcoal"}, {"colors": 1}, {"colors": 33}, {"colors": 3.5},
            {"colors": True}, {"detail": -0.1}, {"detail": 1.1}, {"detail": float("nan")},
            {"vibrance": "high"}, {"outlines": "huge"}, {"ink": "white"},
            {"background": "black"}, {"unknown": 1},
        ]
        for settings in invalid:
            with self.subTest(settings=settings):
                self.fails(src, settings)
        self.fails(self.save(np.zeros((20, 20, 4), np.uint8), "empty.png"), message="fully transparent")
        broken = os.path.join(self.tmp, "broken.png")
        with open(broken, "wb") as f:
            f.write(b"not an image")
        self.fails(broken)
        self.fails(os.path.join(self.tmp, "missing.png"))
        bad = np.zeros((10, 10, 3), np.float32)
        bad[0, 0, 0] = np.nan
        path = os.path.join(self.tmp, "nan.tiff")
        tifffile.imwrite(path, bad, photometric="rgb")
        self.fails(path)

    def test_contract_defaults_match_provider(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(SRC)))
        path = os.path.join(root, "spec", "capabilities", "image", "convert", "cartoon.yaml")
        defaults = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("  ") and "default:" in line:
                    name = line.strip().split(":")[0]
                    value = line.split("default:", 1)[1].split(",")[0].strip()
                    defaults[name] = float(value) if value.replace(".", "", 1).isdigit() else value
        self.assertEqual(defaults, cartoon.DEFAULTS)
        defaults["colors"] = int(defaults["colors"])
        src = self.save(scene(100, 80))
        self.assertEqual(self.ok(src, {})[2], self.ok(src, defaults)[2])

    def test_existing_utility_keeps_its_output(self):
        src = self.save(scene(100, 80))
        out = tempfile.mkdtemp(dir=self.tmp)
        params = {"capability": "image.convert.coloring-page@1",
                  "inputs": {"image": {"path": src, "format": "png"}}, "output_dir": out}
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": params}) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline())
        self.assertNotIn("error", resp, resp)
        outputs = resp["result"]["outputs"]
        self.assertEqual(set(outputs), {"image"})
        self.assertTrue({"path", "format", "props"} <= set(outputs["image"]))
        props = outputs["image"]["props"]
        self.assertEqual((props["width"], props["height"], props["format"]), (100, 80, "png"))
        self.assertNotIn("palette", props)
        self.assertTrue({"line_width", "ink"} <= set(props))


if __name__ == "__main__":
    unittest.main()
