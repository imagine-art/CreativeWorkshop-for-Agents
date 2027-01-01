"""Tests for image.convert.stained-glass."""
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
import stained_glass  # noqa: E402

CAP = "image.convert.stained-glass@1"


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


def chroma(arr):
    lab = color.rgb2lab(arr[..., :3].astype(np.float64) / 255.0)
    return float(np.hypot(lab[..., 1], lab[..., 2]).mean())


class StainedGlassTests(unittest.TestCase):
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

    def invoke(self, path, settings=None, omit=False, cap=CAP):
        out = tempfile.mkdtemp(dir=self.tmp)
        params = {"capability": cap, "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": out}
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
        self.assertEqual(os.listdir(out), [], "a failed run must not leave a picture")
        if message:
            self.assertIn(message, json.dumps(resp["error"]).lower())
        return resp

    def test_defaults_and_determinism(self):
        src = self.save(scene())
        with open(src, "rb") as f:
            original = f.read()
        a, props, data = self.ok(src, {})
        self.assertEqual(data, self.ok(src, dict(stained_glass.DEFAULTS))[2])
        self.assertEqual(data, self.ok(src, omit=True)[2])
        self.assertEqual(data, self.ok(src, {})[2])
        with open(src, "rb") as f:
            self.assertEqual(original, f.read())
        self.assertEqual(a.shape, (180, 240, 3))
        self.assertEqual(props["pieces"], len(props["palette"]))
        self.assertGreater(props["pieces"], 10)
        self.assertGreater(props["lead_width"], 0)
        self.assertEqual(props["background"], "opaque")

    def test_contract_defaults_match_provider(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(SRC)))
        path = os.path.join(root, "spec", "capabilities", "image", "convert", "stained-glass.yaml")
        defaults = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("  ") and "default:" in line:
                    name = line.strip().split(":")[0]
                    value = line.split("default:", 1)[1].split(",")[0].strip()
                    if value.startswith('"'):
                        value = value.strip('"')
                    defaults[name] = float(value) if value.replace(".", "", 1).isdigit() else value
        self.assertEqual(defaults, stained_glass.DEFAULTS)
        defaults["pieces"] = int(defaults["pieces"])
        src = self.save(scene(100, 80))
        self.assertEqual(self.ok(src, {})[2], self.ok(src, defaults)[2])

    def test_more_pieces_make_more_glass(self):
        src = self.save(scene(320, 240))
        counts = [self.ok(src, {"pieces": n})[1]["pieces"] for n in (20, 80, 220, 600)]
        self.assertEqual(counts, sorted(counts))
        self.assertLess(counts[0], counts[-1])

    def test_styles_differ(self):
        src = self.save(scene(320, 240))
        results = {}
        for style in stained_glass.CHOICES["style"]:
            results[style] = self.ok(src, {"style": style})
            self.assertEqual(results[style][1]["style"], style)
        names = list(results)
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                self.assertNotEqual(results[x][2], results[y][2], (x, y))
        self.assertGreater(results["mosaic"][1]["pieces"], results["classic"][1]["pieces"])
        self.assertLess(results["bold"][1]["pieces"], results["classic"][1]["pieces"])
        self.assertGreater(results["bold"][1]["lead_width"], results["classic"][1]["lead_width"])
        self.assertGreater(chroma(results["cathedral"][0]), chroma(results["classic"][0]))

    def test_lead_width_colour_and_none(self):
        im = Image.new("RGB", (900, 700), (235, 220, 170))
        ImageDraw.Draw(im).ellipse((200, 120, 700, 580), fill=(40, 70, 200))
        src = self.save(im)
        none, props, _ = self.ok(src, {"lead": "none"})
        self.assertEqual(props["lead_width"], 0)
        self.assertFalse((none.max(axis=-1) < 60).any())
        previous = 0
        for width in ("thin", "medium", "thick"):
            a, props, _ = self.ok(src, {"lead": width})
            dark = int((a.max(axis=-1) < 60).sum())
            self.assertGreater(dark, previous, width)
            previous = dark
            self.assertGreater(props["lead_width"], 0)
        # the lead follows the edge of the ellipse: its left side is near x = 200 at mid height
        a = self.ok(src, {"lead": "thick"})[0]
        self.assertTrue((a[350, 180:222].max(axis=-1) < 60).any())
        self.assertFalse((a[350, 440:460].max(axis=-1) < 60).all())
        bronze = self.ok(src, {"came": "bronze", "lead": "thick"})[0]
        hit = bronze[350, 180:222]
        pixel = hit[hit.max(axis=-1) < 110][0].astype(int)
        self.assertGreater(pixel[0], pixel[2] + 20)
        dark = self.ok(src, {"came": "dark", "lead": "thick"})[0]
        self.assertTrue(np.any(np.all(dark == (26, 26, 28), axis=-1)))

    def test_vibrance(self):
        src = self.save(scene())
        gray = self.ok(src, {"vibrance": 0})[0]
        self.assertLessEqual(int(np.ptp(gray.astype(int), axis=-1).max()), 1)
        low = chroma(self.ok(src, {"vibrance": 0.3})[0])
        mid = chroma(self.ok(src, {"vibrance": 0.5})[0])
        high = chroma(self.ok(src, {"vibrance": 1})[0])
        self.assertLess(low, mid)
        self.assertLess(mid, high)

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
        # Every corner belongs to its own quadrant: same hue, never lead, never a neighbour's colour.
        corners = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
        for (y, x), colour in zip(corners, quads):
            pixel = a[y, x].astype(int)
            want = np.array(colour)
            self.assertGreater(int(pixel.max()), 60, (w, h, y, x, pixel))
            scale = pixel.max() / want.max()
            self.assertLessEqual(int(np.abs(pixel - want * scale).max()), 12, (w, h, y, x, pixel))
            self.assertEqual(int(np.argmax(pixel)), int(np.argmax(want)), (w, h, y, x, pixel))
        # The lead line between the left and right halves reaches every outer border.
        if settings.get("lead") != "none":
            dark = a.max(axis=-1) < 60
            reach = int(np.ceil(max(w, h) / 12))
            self.assertTrue(dark[0, w // 2 - reach:w // 2 + reach].any(), (w, h, "top"))
            self.assertTrue(dark[-1, w // 2 - reach:w // 2 + reach].any(), (w, h, "bottom"))
            self.assertTrue(dark[h // 2 - reach:h // 2 + reach, 0].any(), (w, h, "left"))
            self.assertTrue(dark[h // 2 - reach:h // 2 + reach, -1].any(), (w, h, "right"))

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
        kept = self.ok(self.save(opaque, "opaque.png"))[0]
        self.assertEqual(kept.shape[:2], (180, 240))
        if kept.shape[-1] == 4:
            self.assertTrue((kept[..., 3] == 255).all())

    def test_cutout_edge_gets_lead(self):
        arr = np.zeros((300, 400, 4), np.uint8)
        arr[60:240, 80:320] = (230, 180, 60, 255)
        a, _, _ = self.ok(self.save(arr), {"lead": "thick"})
        self.assertTrue((a[60, 200, :3] < 40).all())
        self.assertTrue((a[150, 80, :3] < 40).all())
        self.assertGreater(int(a[150, 200, 0]), 150)
        self.assertEqual(int(a[10, 10, 3]), 0)

    def split_picture(self):
        arr = np.full((160, 240, 3), 255, np.uint8)
        arr[:, :120] = (0, 0, 255)
        return arr

    def assert_split_contrast(self, arr, grey=False):
        blue = arr[20:140, 20:100, :3].astype(int)
        white = arr[20:140, 140:220, :3].astype(int)
        self.assertGreater(float(white.mean() - blue.mean()), 100)
        if grey:
            for side in (blue, white):
                np.testing.assert_array_equal(side[..., 0], side[..., 1])
                np.testing.assert_array_equal(side[..., 0], side[..., 2])
            np.testing.assert_array_equal(arr[80, 60, :3], (18, 18, 18))
            np.testing.assert_array_equal(arr[80, 180, :3], (255, 255, 255))

    def test_grey_keeps_the_contrast_between_blue_and_white(self):
        src = self.save(self.split_picture())
        settings = {"vibrance": 0, "lead": "none"}
        a, props, _ = self.ok(src, settings)
        self.assertEqual(a.shape, (160, 240, 3))
        self.assertGreater(props["pieces"], 0)
        self.assert_split_contrast(a, grey=True)
        for style in stained_glass.CHOICES["style"]:
            with self.subTest(style=style):
                a, props, _ = self.ok(src, {**settings, "style": style})
                self.assertGreater(props["pieces"], 0)
                self.assert_split_contrast(a, grey=True)
                muted, _, _ = self.ok(src, {"vibrance": 0.25, "lead": "none", "style": style})
                self.assert_split_contrast(muted)
        solid, props, _ = self.ok(self.save(np.full((160, 240, 3), (0, 0, 255), np.uint8), "blue.png"), settings)
        self.assertGreater(props["pieces"], 0)
        np.testing.assert_array_equal(solid, np.full((160, 240, 3), 18, np.uint8))

    def test_uniform_translucent_picture_becomes_glass(self):
        alpha = 102  # 0.4 * 255, rounded to the nearest 8-bit value
        arr = np.dstack([self.split_picture(), np.full((160, 240), alpha, np.uint8)])
        src = self.save(arr, "translucent.png")
        for settings in ({}, {"vibrance": 0, "lead": "none"}):
            with self.subTest(settings=settings):
                a, props, _ = self.ok(src, settings)
                self.assertEqual(a.shape, (160, 240, 4))
                self.assertGreater(props["pieces"], 0)
                self.assertEqual(props["background"], "transparent")
                self.assertTrue((a[..., 3] == alpha).all())
                self.assert_split_contrast(a, grey=settings.get("vibrance") == 0)
                opaque = arr.copy()
                opaque[..., 3] = 255
                reference, ref_props, _ = self.ok(self.save(opaque, "opaque.png"), settings)
                np.testing.assert_array_equal(a[..., :3], reference[..., :3])
                self.assertEqual(props["pieces"], ref_props["pieces"])

        white, props, _ = self.ok(src, {"background": "white", "vibrance": 0, "lead": "none"})
        self.assertGreater(props["pieces"], 0)
        self.assertEqual(white.shape, (160, 240, 3))
        self.assertGreater(float(white[20:140, 140:220].mean() - white[20:140, 20:100].mean()), 80)

        cut = arr.copy()
        cut[:20, :] = (255, 0, 255, 0)
        a, props, _ = self.ok(self.save(cut, "cut.png"), {"lead": "none", "vibrance": 0})
        self.assertGreater(props["pieces"], 0)
        np.testing.assert_array_equal(a[..., 3], cut[..., 3])
        self.assertFalse(a[:20].any())
        self.assert_split_contrast(a, grey=True)

        clear, props, _ = self.ok(self.save(np.zeros((160, 240, 4), np.uint8), "clear.png"))
        self.assertEqual(props["pieces"], 0)
        self.assertFalse(clear.any())

        white_clear, props, _ = self.ok(self.save(np.zeros((160, 240, 4), np.uint8), "clear.png"),
                                       {"background": "white"})
        self.assertEqual(props["pieces"], 0)
        self.assertTrue((white_clear == 255).all())

    def test_reduced_translucent_picture_and_faint_alpha(self):
        small = Image.fromarray(self.split_picture()).resize((1200, 800), Image.Resampling.NEAREST)
        arr = np.dstack([np.asarray(small), np.full((800, 1200), 102, np.uint8)])
        settings = {"vibrance": 0, "lead": "none", "pieces": 30}
        a, props, _ = self.ok(self.save(arr, "large.png", compress_level=1), settings)
        self.assertGreater(props["pieces"], 0)
        self.assertTrue((a[..., 3] == 102).all())
        self.assertGreater(float(a[100:700, 700:1100, :3].mean() - a[100:700, 100:500, :3].mean()), 100)

        rgb = np.zeros((80, 1800, 3), np.float32)
        rgb[40, 900] = (0, 0, 1)
        alpha = np.zeros((80, 1800), np.float32)
        alpha[40, 900] = 0.000001
        # Even when reduction erases the only visible point, keep it or return a warning.
        a, notes, details = stained_glass.draw(rgb, alpha, settings)
        self.assertGreater(details["pieces"], 0)
        self.assertTrue(any("almost fully transparent" in n for n in notes))
        self.assertFalse(a.any())

        alpha[40, 900] = 1.0 / 255
        a, notes, details = stained_glass.draw(rgb, alpha, {"vibrance": 1, "lead": "none"})
        self.assertGreater(details["pieces"], 0)
        np.testing.assert_array_equal(a[40, 900], (0, 0, 255, 1))
        self.assertEqual(int(np.count_nonzero(a[..., 3])), 1)

    def test_fully_transparent_picture(self):
        a, props, _ = self.ok(self.save(np.zeros((40, 50, 4), np.uint8), "clear.png"))
        self.assertEqual(a.shape, (40, 50, 4))
        self.assertFalse(a.any())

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
            self.assertEqual(props["pieces"], 1)
            self.assertEqual(props["lead_width"], 0)
            np.testing.assert_array_equal(a, np.full((140, 150, 3), colour, np.uint8))

    def test_animation_is_rejected(self):
        first = Image.fromarray(scene(140, 130))
        second = Image.new("RGB", first.size, (10, 20, 200))
        path = os.path.join(self.tmp, "anim.gif")
        first.save(path, save_all=True, append_images=[second], duration=100, loop=0)
        self.fails(path, message="single-frame")
        single = os.path.join(self.tmp, "single.gif")
        first.save(single)
        a, _, _ = self.ok(single)
        with Image.open(single) as im:
            reference = np.asarray(im.convert("RGB")).copy()
        np.testing.assert_array_equal(a, self.ok(self.save(reference, "reference.png"))[0])

    def test_invalid_settings_and_files(self):
        src = self.save(scene())
        invalid = [
            {"style": "charcoal"}, {"pieces": 11}, {"pieces": 2001}, {"pieces": 30.5},
            {"pieces": True}, {"vibrance": -0.1}, {"vibrance": 1.1}, {"vibrance": float("nan")},
            {"vibrance": "high"}, {"lead": "huge"}, {"came": "white"},
            {"background": "black"}, {"unknown": 1},
        ]
        for settings in invalid:
            with self.subTest(settings=settings):
                self.fails(src, settings)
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

    def test_existing_utility_keeps_its_output(self):
        src = self.save(scene(100, 80))
        resp, _ = self.invoke(src, cap="image.convert.coloring-page@1")
        self.assertNotIn("error", resp, resp)
        outputs = resp["result"]["outputs"]
        self.assertEqual(set(outputs), {"image"})
        self.assertTrue({"path", "format", "props"} <= set(outputs["image"]))
        props = outputs["image"]["props"]
        self.assertEqual((props["width"], props["height"]), (100, 80))
        self.assertNotIn("pieces", props)


if __name__ == "__main__":
    unittest.main()
