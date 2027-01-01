"""Tests for image.convert.oil-painting."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np
import tifffile
from PIL import ExifTags, Image, ImageCms, ImageDraw, ImageOps
from skimage import color, io

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")
sys.path.insert(0, SRC)
import oil_painting  # noqa: E402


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
        im.verify()
    deep = oil_painting.read_png16(path)
    if deep is not None:
        rgb, alpha = deep
        if alpha is not None:
            rgb = np.dstack([rgb, alpha])
        return np.rint(rgb.astype(np.float64) * 65535).astype(np.uint16)
    return io.imread(path)


class OilPaintingTests(unittest.TestCase):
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
        params = {"capability": "image.convert.oil-painting@1", "inputs": {"image": {"path": path, "format": "png"}},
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
        self.assertEqual(os.listdir(out), [], "a failed run must not leave a painting")
        if message:
            self.assertIn(message, json.dumps(resp["error"]).lower())
        return resp

    def test_grey_keeps_the_contrast_between_blue_and_white(self):
        photo = np.ones((190, 320, 3), dtype=np.float32)
        photo[:, :160, :2] = 0
        image, _, _ = oil_painting.draw(photo, None, {"vibrance": 0, "canvas": "none"})
        blue = image[56:136, 45:120, :3]
        white = image[56:136, 200:275, :3]
        self.assertGreater(white.mean() - blue.mean(), 100)
        np.testing.assert_array_equal(blue[:, :, 0], blue[:, :, 2])

    def test_defaults_and_determinism(self):
        src = self.save(scene())
        with open(src, "rb") as f:
            original = f.read()
        a, props, data = self.ok(src, {})
        omitted = self.ok(src, omit=True)
        explicit = self.ok(src, dict(oil_painting.DEFAULTS))
        self.assertEqual(data, omitted[2])
        self.assertEqual(data, explicit[2])
        self.assertEqual(props, explicit[1])
        self.assertEqual(data, self.ok(src, {})[2])
        self.assertNotEqual(data, self.ok(src, {"seed": 7})[2])
        with open(src, "rb") as f:
            self.assertEqual(f.read(), original)
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(a.shape, (180, 240, 3))
        self.assertGreater(len(np.unique(a.reshape(-1, 3), axis=0)), 1000)

    def test_colours_stay_vivid_and_separate(self):
        arr = np.zeros((160, 240, 3), np.uint8)
        arr[:, :80] = (230, 30, 30)
        arr[:, 80:160] = (30, 190, 50)
        arr[:, 160:] = (30, 60, 230)
        a, _, _ = self.ok(self.save(arr))
        a = a.astype(int)
        red, green, blue = (a[20:140, c - 15:c + 15].mean(axis=(0, 1)) for c in (40, 120, 200))
        self.assertGreater(red[0] - max(red[1:]), 140)
        self.assertGreater(green[1] - max(green[0], green[2]), 100)
        self.assertGreater(blue[2] - max(blue[:2]), 120)
        # Each pixel next to a boundary belongs mostly to one of the two colours.
        for x in (79, 80):
            p = a[80, x]
            self.assertGreater(max(p[0], p[1]) - p[2], 80)
            self.assertLess(min(p[0], p[1]), 110)
        grey, _, _ = self.ok(self.save(arr, "grey.png"), {"vibrance": 0, "canvas": "none"})
        self.assertLessEqual(int(np.ptp(grey.astype(int), axis=-1).max()), 1)
        low = self.ok(self.save(scene(), "s.png"), {"vibrance": .2})[0].astype(int)
        high = self.ok(self.save(scene(), "s.png"), {"vibrance": 1})[0].astype(int)
        self.assertGreater(np.ptp(high, axis=-1).mean(), np.ptp(low, axis=-1).mean() + 10)

    def test_strokes_are_directional_and_layered(self):
        flat = np.full((180, 240, 3), (120, 140, 160), np.uint8)
        src = self.save(flat)
        base = {"impasto": 0, "canvas": "none"}
        horizontal = self.ok(src, {**base, "direction": "horizontal"})[0].astype(float)
        vertical = self.ok(src, {**base, "direction": "vertical"})[0].astype(float)
        # Horizontal brush marks change more slowly along a row than down a column, and vice versa.
        hx = np.abs(np.diff(horizontal, axis=1)).mean()
        hy = np.abs(np.diff(horizontal, axis=0)).mean()
        vx = np.abs(np.diff(vertical, axis=1)).mean()
        vy = np.abs(np.diff(vertical, axis=0)).mean()
        self.assertLess(hx, hy * .8)
        self.assertLess(vy, vx * .8)

        # A green-and-red boundary of similar lightness still turns the strokes along it.
        edge = np.zeros((160, 240, 3), np.float32)
        edge[:, :120] = (0.85, 0.15, 0.15)
        edge[:, 120:] = (0.15, 0.53, 0.15)
        lab = color.rgb2lab(edge).astype(np.float32)
        flow = oil_painting._flow(lab, np.random.default_rng(0), "follow", 0.2)
        self.assertGreater(abs(float(np.sin(flow[80, 120]))), .95)

        a, few, _ = self.ok(self.save(scene(), "scene.png"), {"detail": 0, "brush": 1})
        _, many, _ = self.ok(self.save(scene(), "scene.png"), {"detail": 1, "brush": 1})
        _, small, _ = self.ok(self.save(scene(), "scene.png"), {"detail": 0, "brush": 0})
        self.assertGreater(few["strokes"], 0)
        self.assertGreater(many["strokes"], few["strokes"])
        self.assertGreater(small["strokes"], few["strokes"])

        # The paint is opaque: black remains dark and strong colours are not washed out.
        dark = self.ok(self.save(np.full((120, 120, 3), (15, 20, 25), np.uint8)), base)[0]
        self.assertLess(float(dark.mean()), 40)

    def test_impasto_lighting_and_canvas(self):
        src = self.save(np.full((480, 640, 3), (120, 140, 160), np.uint8))
        plain = self.ok(src, {"impasto": 0, "canvas": "none"})
        off = self.ok(src, {"impasto": 0, "canvas": "coarse", "canvas_strength": 0})
        np.testing.assert_array_equal(plain[0], off[0])
        left = self.ok(src, {"impasto": 1, "canvas": "none", "light": "top-left"})[0].astype(float)
        right = self.ok(src, {"impasto": 1, "canvas": "none", "light": "bottom-right"})[0].astype(float)
        self.assertGreater(np.abs(left - plain[0]).mean(), 3)
        self.assertGreater(np.abs(left - right).mean(), 3)

        y = np.zeros((1, 1), np.float32)
        # A ridge rising to the right faces the light on the left.
        ramp = np.tile(np.linspace(0, 1, 20, dtype=np.float32), (3, 1))
        self.assertTrue((oil_painting._lighting(ramp, "top-left", 1) > 0).all())
        self.assertTrue((oil_painting._lighting(ramp, "top-right", 1) < 0).all())
        self.assertFalse(oil_painting._weave(y, y, 180, 240, "none").any())

        seen = set()
        for canvas in oil_painting.CHOICES["canvas"]:
            a, _, data = self.ok(src, {"impasto": 0, "canvas": canvas, "canvas_strength": 1})
            seen.add(data)
            if canvas != "none":
                self.assertGreater(np.abs(a.astype(float) - plain[0]).mean(), 1)
        self.assertEqual(len(seen), 4)

    def test_every_style_and_direction(self):
        src = self.save(scene(160, 120))
        seen = set()
        for style in oil_painting.CHOICES["style"]:
            for direction in oil_painting.CHOICES["direction"]:
                with self.subTest(style=style, direction=direction):
                    a, props, data = self.ok(src, {"style": style, "direction": direction})
                    self.assertEqual(props["style"], style)
                    self.assertEqual(props["direction"], direction)
                    self.assertEqual(a.shape, (120, 160, 3))
                    seen.add(data)
        self.assertEqual(len(seen), 20)

    def check_borders(self, w, h, settings):
        quads = [((220, 50, 45), (0, 0, w // 2, h // 2)),
                 ((40, 170, 70), (w // 2, 0, w - 1, h // 2)),
                 ((45, 70, 220), (0, h // 2, w // 2, h - 1)),
                 ((230, 190, 40), (w // 2, h // 2, w - 1, h - 1))]
        im = Image.new("RGB", (w, h))
        d = ImageDraw.Draw(im)
        for colour, box in quads:
            d.rectangle(box, fill=colour)
        im_arr = np.asarray(im).copy()
        im_arr[0, 0] = quads[0][0]
        im_arr[0, -1] = (40, 170, 70)
        im_arr[-1, 0] = (45, 70, 220)
        im_arr[-1, -1] = (230, 190, 40)
        src = self.save(im_arr, f"border-{w}-{h}.png", compress_level=1)
        a, props, _ = self.ok(src, settings)
        self.assertEqual(a.shape, (h, w, 3))
        self.assertEqual(props["background"], "opaque")
        corners = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
        for (y, x), (colour, _) in zip(corners, quads):
            diff = np.abs(a[y, x].astype(int) - np.asarray(colour))
            self.assertLess(int(diff.max()), 70, (w, h, y, x, a[y, x], settings))
        borders = [
            (a[0, :], (quads[0][0], quads[1][0])),
            (a[-1, :], (quads[2][0], quads[3][0])),
            (a[:, 0], (quads[0][0], quads[2][0])),
            (a[:, -1], (quads[1][0], quads[3][0])),
        ]
        for border, colours in borders:
            b = border.astype(np.int16)
            n = len(b)
            mask = np.abs(np.arange(n) - n // 2) > max(4, n // 40)
            distances = [np.abs(b - np.asarray(c, np.int16)).max(axis=-1) for c in colours]
            nearest = np.minimum(*distances)
            if settings.get("impasto", 0.5) < 1:
                self.assertLess(int(nearest[mask].max()), 75, (w, h, settings))
            else:
                # Maximum relief darkens and brightens the ridges, but every pixel keeps its region's colour.
                for half, colour in ((slice(0, n // 2 - 5), colours[0]), (slice(n // 2 + 6, n), colours[1])):
                    segment = b[half]
                    if colour == (230, 190, 40):
                        self.assertTrue((np.minimum(segment[:, 0], segment[:, 1]) > segment[:, 2] + 40).all(),
                                        (w, h, settings))
                    else:
                        dominant = int(np.argmax(colour))
                        for other in range(3):
                            if other != dominant:
                                self.assertTrue((segment[:, dominant] > segment[:, other] + 40).all(),
                                                (w, h, settings))

    def test_exact_corners_and_borders_hd(self):
        self.check_borders(1920, 1080, {"brush": 1, "impasto": 1, "style": "expressive"})

    def test_exact_corners_and_borders_4000x3000(self):
        self.check_borders(4000, 3000, {"brush": 0.25, "impasto": 0, "canvas": "coarse"})

    def test_portrait_square_and_tiny(self):
        self.check_borders(301, 503, {"canvas": "none", "direction": "vertical"})
        self.check_borders(256, 256, {"style": "palette-knife", "direction": "diagonal"})
        self.check_borders(180, 140, {"style": "portrait", "brush": 0, "detail": 1})
        for w, h in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (1, 1500), (1500, 1), (16, 16)):
            src = self.save(scene(w, h), f"tiny-{w}-{h}.png")
            for settings in ({}, {"style": "expressive", "brush": 1}, {"background": "canvas", "canvas": "none"}):
                with self.subTest(w=w, h=h, settings=settings):
                    a, props, _ = self.ok(src, settings)
                    self.assertEqual(a.shape, (h, w, 3))
        _, props, _ = self.ok(self.save(scene(16, 16)))
        self.assertTrue(any("16 x 16" in n for n in props["warnings"]))

    def test_exact_sampling_includes_endpoints(self):
        for length in (1, 2, 3, 17, 1200):
            for spacing in (1, 2.5, 30, 2000):
                axis = oil_painting._axis(length, spacing)
                self.assertEqual(float(axis[0]), 0)
                self.assertEqual(float(axis[-1]), length - 1)

    def test_transparency_hidden_colours_and_canvas(self):
        arr = np.zeros((180, 240, 4), np.uint8)
        arr[..., :3] = (0, 255, 0)
        arr[40:140, 60:180] = (220, 50, 40, 255)
        arr[40:140, 40:60] = (220, 50, 40, 128)
        other = arr.copy()
        other[arr[..., 3] == 0, :3] = (255, 0, 255)
        for size in ((240, 180), (1500, 1125)):
            a_im = Image.fromarray(arr).resize(size, Image.Resampling.NEAREST)
            b_im = Image.fromarray(other).resize(size, Image.Resampling.NEAREST)
            a, props, data = self.ok(self.save(a_im, "a.png"))
            b = self.ok(self.save(b_im, "b.png"))
            self.assertEqual(data, b[2], "hidden colours changed the painting")
            self.assertEqual(a.shape[2], 4)
            np.testing.assert_array_equal(a[..., 3], np.asarray(a_im)[..., 3])
            self.assertTrue((a[a[..., 3] == 0] == 0).all())
            self.assertEqual(props["background"], "transparent")
            canvas_out, cp, _ = self.ok(self.save(a_im, "a.png"), {"background": "canvas", "canvas": "none"})
            self.assertEqual(canvas_out.shape[2], 3)
            np.testing.assert_array_equal(canvas_out[0, 0], (232, 224, 204))
            self.assertEqual(cp["background"], "canvas")
            p = canvas_out[size[1] // 2, round(50 * size[0] / 240)].astype(int)
            self.assertGreater(p[0], p[1] + 60)
            self.assertGreater(p[1], 100)
        palette = Image.fromarray(scene()).convert("P", palette=Image.Palette.ADAPTIVE, colors=32)
        pal = np.asarray(palette).copy()
        pal[:20] = 0
        pal_im = Image.fromarray(pal, "P")
        pal_im.putpalette(palette.getpalette())
        a = self.ok(self.save(pal_im, "palette.png", transparency=0))[0]
        self.assertEqual(a.shape[2], 4)
        self.assertFalse(a[:20, :, 3].any())

        la = np.dstack([scene()[..., 0], arr[..., 3]])
        a = self.ok(self.save(la, "la.png"))[0]
        np.testing.assert_array_equal(a[..., 3], la[..., 1])

        for alpha in (0,):
            empty = np.zeros((30, 30, 4), np.uint8)
            empty[..., 3] = alpha
            self.fails(self.save(empty, "empty.png"), message="transparent")

    def test_16_bit_input_and_output(self):
        y, x = np.mgrid[0:120, 0:180]
        rgb = np.stack([20000 + x * 100, 12000 + y * 200, np.full_like(x, 45000)], axis=-1).astype(np.uint16)
        path = os.path.join(self.tmp, "rgb16.tiff")
        tifffile.imwrite(path, rgb, photometric="rgb")
        a, props, data = self.ok(path, {"canvas": "none"})
        self.assertEqual(a.dtype, np.uint16)
        self.assertEqual(data[24], 16)
        self.assertEqual(props["bit_depth"], 16)

        eight = self.ok(self.save(np.rint(rgb / 257).astype(np.uint8), "8.png"), {"canvas": "none"})[0]
        self.assertLess(np.abs(a.astype(float) / 257 - eight).mean(), 2.0)

        # Values that round to the same 8-bit level remain distinct in a 16-bit result.
        g1 = self.save(np.full((130, 130), 30000, np.uint16), "g1.png")
        g2 = self.save(np.full((130, 130), 30060, np.uint16), "g2.png")
        o1 = self.ok(g1)[0]
        o2 = self.ok(g2)[0]
        self.assertEqual(o1.dtype, np.uint16)
        self.assertGreater(o2.astype(float).mean(), o1.astype(float).mean())
        self.assertGreater(o1.mean() / 65535, .3)
        self.assertLess(o1.mean() / 65535, .7)

        rgba = np.dstack([rgb, np.where(x < 30, 0, np.where(x < 60, 32768, 65535)).astype(np.uint16)])
        path = os.path.join(self.tmp, "rgba16.tiff")
        tifffile.imwrite(path, rgba, photometric="rgb", resolution=(300, 300))
        a = self.ok(path)[0]
        self.assertEqual(a.shape, (120, 180, 4))
        np.testing.assert_array_equal(a[..., 3], rgba[..., 3])

        # Save a 16-bit PNG and read it again through the same utility.
        out = os.path.join(self.tmp, "again.png")
        oil_painting.save(out, a, dpi=(300, 300))
        with Image.open(out) as independent:
            reduced = np.asarray(independent.convert("RGBA")).astype(float)
        self.assertLessEqual(np.abs(reduced - a.astype(float) / 257).max(), 1.5)
        np.testing.assert_array_equal(read(out), a)
        self.assertEqual(self.ok(out)[0].dtype, np.uint16)
        with Image.open(out) as im:
            self.assertAlmostEqual(im.info["dpi"][0], 300, delta=1)

        key = np.full((130, 130), 30000, np.uint16)
        key[:20] = 100
        keyed = self.save(key, "key.png", transparency=100)
        k, _, _ = self.ok(keyed)
        self.assertEqual(k.ndim, 3)
        self.assertEqual(k.shape[2], 4)
        self.assertFalse(k[:20, :, 3].any())

    def test_cmyk_grayscale_and_profiles(self):
        im = Image.fromarray(scene())
        cmyk = self.save(im.convert("CMYK"), "cmyk.jpg", quality=95, dpi=(150, 150))
        with Image.open(cmyk) as opened:
            equivalent = np.asarray(opened.convert("RGB"))
        a, props, _ = self.ok(cmyk)
        b = self.ok(self.save(equivalent, "eq.png"))[0]
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape[2], 3)

        gray = self.ok(self.save(np.asarray(im.convert("L")), "gray.png"), {"canvas": "none"})[0]
        self.assertLessEqual(int(np.ptp(gray.astype(int), axis=-1).max()), 2)

        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for name, pixels in (("icc8.png", scene()), ("icc16.png", None)):
            if pixels is not None:
                src = self.save(pixels, name, icc_profile=profile, dpi=(200, 200))
            else:
                src = os.path.join(self.tmp, name)
                oil_painting.save(src, scene().astype(np.uint16) * 257, icc=profile, dpi=(200, 200))
            resp, _ = self.invoke(src)
            self.assertNotIn("error", resp)
            with Image.open(resp["result"]["outputs"]["image"]["path"]) as out:
                self.assertEqual(out.info.get("icc_profile"), profile)
                self.assertAlmostEqual(out.info["dpi"][0], 200, delta=1)

    def test_every_exif_orientation(self):
        im = Image.fromarray(scene(160, 120))
        base = os.path.join(self.tmp, "orientation.png")
        for orientation in range(1, 9):
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = orientation
            im.save(base, exif=exif, dpi=(100, 200))
            with Image.open(base) as opened:
                upright = np.asarray(ImageOps.exif_transpose(opened)).copy()
            a, _, data = self.ok(base)
            b = self.ok(self.save(upright, "upright.png"))[0]
            np.testing.assert_array_equal(a, b, err_msg=f"orientation {orientation}")

    def test_flat_images_warn(self):
        striped = np.zeros((140, 150, 3), np.uint8)
        striped[:, :75] = (200, 40, 40)
        striped[:, 75:] = (40, 40, 200)
        _, props, _ = self.ok(self.save(striped, "striped.png"))
        self.assertFalse(any("single flat colour" in n for n in props.get("warnings", [])))
        for colour in ((0, 0, 0), (255, 255, 255), (90, 140, 200)):
            a, props, _ = self.ok(self.save(np.full((140, 150, 3), colour, np.uint8)))
            self.assertTrue(any("single flat colour" in n for n in props["warnings"]))
            self.assertLess(np.abs(a.astype(int) - np.asarray(colour)).mean(), 45)

    def test_multiple_frames_pages_and_views_are_refused(self):
        first = Image.fromarray(scene(140, 130))
        second = Image.new("RGB", first.size, (10, 20, 200))
        for name, fmt, other, options in (
            ("anim.gif", "GIF", second, {"duration": 100, "loop": 0}),
            ("anim.png", "PNG", second, {"duration": 100, "loop": 0}),
            ("anim.webp", "WEBP", second, {"duration": 100, "loop": 0, "lossless": True}),
            ("pages.tiff", "TIFF", second, {}),
            ("stereo.jpg", "MPO", second, {}),
            ("stereo.mpo", "MPO", second, {}),
            # Narrower but not shorter: another view, not a smaller preview.
            ("view.jpg", "MPO", Image.new("RGB", (100, 130), (10, 20, 200)), {}),
        ):
            path = os.path.join(self.tmp, name)
            first.save(path, fmt, save_all=True, append_images=[other], **options)
            with Image.open(path) as im:
                self.assertEqual(im.n_frames, 2)
            with open(path, "rb") as f:
                original = f.read()
            for settings in ({}, dict(oil_painting.DEFAULTS)):
                with self.subTest(file=name, settings=settings):
                    resp = self.fails(path, settings, message="single-frame image for 'image'")
                    self.assertEqual(resp["error"]["data"]["code"], "provider.failed")
                    self.assertIn("choose one still frame, page or view", resp["error"]["data"]["fix"])
            with open(path, "rb") as f:
                self.assertEqual(f.read(), original)

    def test_single_frame_files_keep_their_output(self):
        first = Image.fromarray(scene(140, 130))
        expected = {"width", "height", "format", "style", "direction", "canvas",
                    "background", "bit_depth", "seed", "strokes"}
        for name, fmt in (("single.png", "PNG"), ("single.gif", "GIF"), ("single.webp", "WEBP"),
                          ("single.tiff", "TIFF"), ("single.jpg", "JPEG")):
            with self.subTest(file=name):
                path = os.path.join(self.tmp, name)
                first.save(path, fmt, **({"lossless": True} if fmt == "WEBP" else {}))
                resp, _ = self.invoke(path)
                self.assertNotIn("error", resp, resp)
                self.assertEqual(set(resp["result"]), {"outputs"})
                self.assertEqual(set(resp["result"]["outputs"]), {"image"})
                out = resp["result"]["outputs"]["image"]
                self.assertEqual(set(out), {"path", "format", "props"})
                self.assertEqual(os.path.basename(out["path"]), "oil-painting.png")
                self.assertEqual(out["format"], "png")
                props = out["props"]
                self.assertEqual(set(props), expected)
                self.assertEqual({k: v for k, v in props.items() if k != "strokes"},
                                 {"width": 140, "height": 130, "format": "png", "style": "classic",
                                  "direction": "follow", "canvas": "linen", "background": "opaque",
                                  "bit_depth": 8, "seed": 0})
                self.assertGreater(props["strokes"], 0)
                with Image.open(path) as im:
                    reference = np.asarray(im.convert("RGB")).copy()
                a = read(out["path"])
                np.testing.assert_array_equal(a, self.ok(self.save(reference, "reference.png"))[0])

    def test_phone_mpo_paints_primary_image_and_keeps_profile(self):
        first = Image.fromarray(scene(160, 120))
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for orientation in (1, 6):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                exif[ExifTags.Base.Orientation] = orientation
                options = dict(icc_profile=profile, dpi=(200, 200), exif=exif, quality=95)
                path = os.path.join(self.tmp, f"phone-{orientation}.jpg")
                preview = Image.new("RGB", (40, 30), (10, 20, 200))
                first.save(path, "MPO", save_all=True, append_images=[preview], **options)
                with Image.open(path) as im:
                    self.assertEqual((im.format, im.n_frames), ("MPO", 2))
                    upright = np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()
                resp, _ = self.invoke(path)
                self.assertNotIn("error", resp, resp)
                out = resp["result"]["outputs"]["image"]
                a = read(out["path"])
                np.testing.assert_array_equal(a, self.ok(self.save(upright, "primary.png"))[0])
                self.assertEqual(set(out["props"]), {"width", "height", "format", "style", "direction", "canvas",
                                                     "background", "bit_depth", "seed", "strokes"})
                with Image.open(out["path"]) as painted:
                    self.assertEqual(painted.size, (120, 160) if orientation == 6 else (160, 120))
                    self.assertEqual(painted.info.get("icc_profile"), profile)
                    self.assertAlmostEqual(painted.info["dpi"][0], 200, delta=1)

    def test_vibrance_zero_is_luma_grey_in_every_style(self):
        photo = np.full((120, 160, 3), 255, np.uint8)
        photo[:, :80] = (0, 0, 255)
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        deep = os.path.join(self.tmp, "grey16.png")
        oil_painting.save(deep, photo.astype(np.uint16) * 257, icc=profile)
        src = self.save(photo, "grey.png", icc_profile=profile)
        jobs = [(src, style, 255) for style in oil_painting.CHOICES["style"]] + [(deep, "classic", 65535)]
        for path, style, maximum in jobs:
            with self.subTest(style=style, maximum=maximum):
                resp, _ = self.invoke(path, {"style": style, "vibrance": 0, "canvas": "none", "impasto": 0})
                self.assertNotIn("error", resp, resp)
                out = resp["result"]["outputs"]["image"]["path"]
                a = read(out).astype(float) * 255 / maximum
                np.testing.assert_array_equal(a[..., 0], a[..., 1])
                np.testing.assert_array_equal(a[..., 0], a[..., 2])
                blue, white = a[20:100, 20:60].mean(), a[20:100, 100:140].mean()
                self.assertGreater(white - blue, 100)
                self.assertAlmostEqual(float(blue), 255 * .0722, delta=12)
                with Image.open(out) as im:
                    self.assertEqual(im.info.get("icc_profile"), profile)

    def test_uniform_translucency_keeps_visible_colours(self):
        photo = np.zeros((130, 160, 4), np.uint8)
        photo[:] = (30, 60, 220, 102)       # alpha 0.4
        photo[:, :80, :3] = (230, 50, 30)
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        deep = os.path.join(self.tmp, "translucent16.png")
        oil_painting.save(deep, photo.astype(np.uint16) * 257, icc=profile)
        for path, maximum in ((self.save(photo, "translucent.png", icc_profile=profile), 255), (deep, 65535)):
            with self.subTest(maximum=maximum):
                resp, _ = self.invoke(path, {"canvas": "none"})
                self.assertNotIn("error", resp, resp)
                out = resp["result"]["outputs"]["image"]
                props = out["props"]
                a = read(out["path"])
                self.assertEqual(props["background"], "transparent")
                self.assertGreater(props["strokes"], 0)
                np.testing.assert_array_equal(a[..., 3], np.full((130, 160), round(102 * maximum / 255)))
                rgb = a[..., :3].astype(float) * 255 / maximum
                for y, x in ((0, 0), (0, 79), (0, 80), (0, 159), (129, 0), (129, 79), (129, 80), (129, 159),
                             (65, 40), (65, 120)):
                    if x < 80:
                        self.assertGreater(rgb[y, x, 0], rgb[y, x, 2] + 80, (y, x, rgb[y, x]))
                    else:
                        self.assertGreater(rgb[y, x, 2], rgb[y, x, 0] + 80, (y, x, rgb[y, x]))
                with Image.open(out["path"]) as im:
                    self.assertEqual(im.info.get("icc_profile"), profile)
                canvas, cp, _ = self.ok(path, {"canvas": "none", "background": "canvas"})
                self.assertEqual(cp["background"], "canvas")
                self.assertEqual(canvas.shape, (130, 160, 3))
                c = canvas.astype(float) * 255 / maximum
                self.assertGreater(c[65, 40, 0], c[65, 40, 2] + 30)
                self.assertGreater(c[65, 120, 2], c[65, 120, 0] + 30)

    def test_non_rgb_colour_profiles_are_not_attached_to_rgb_png(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for mode, name, kind in (("CMYK", "cmyk-profile.jpg", b"CMYK"), ("L", "gray-profile.png", b"GRAY")):
            with self.subTest(mode=mode):
                other = profile[:16] + kind + profile[20:]
                im = Image.fromarray(scene(140, 130)).convert(mode)
                path = self.save(im, name, icc_profile=other, dpi=(150, 150))
                with Image.open(path) as opened:
                    self.assertEqual(opened.info.get("icc_profile"), other)
                    equivalent = np.asarray(opened.convert("RGB")).copy()
                resp, _ = self.invoke(path)
                self.assertNotIn("error", resp, resp)
                out = resp["result"]["outputs"]["image"]["path"]
                with Image.open(out) as painted:
                    self.assertEqual(painted.mode, "RGB")
                    self.assertNotIn("icc_profile", painted.info)
                    self.assertAlmostEqual(painted.info["dpi"][0], 150, delta=1)
                np.testing.assert_array_equal(read(out), self.ok(self.save(equivalent, "plain.png"))[0])

    def test_16_bit_png_filters_and_interlacing(self):
        """Decode independently built PNGs with every filter, both colour types and Adam7 interlacing."""
        rng = np.random.default_rng(11)
        h, w = 11, 13
        for kind, c in ((2, 3), (4, 2), (6, 4)):
            pixels = rng.integers(0, 65536, (h, w, c), dtype=np.uint16)
            pixels[0, 0] = 1234
            for interlace in (0, 1):
                passes = [(0, 0, 1, 1)] if not interlace else [
                    (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
                    (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
                raw = bytearray()
                bpp = c * 2
                for x, y, dx, dy in passes:
                    part = pixels[y::dy, x::dx]
                    ph, pw = part.shape[:2]
                    if not ph or not pw:
                        continue
                    rows = part.astype(">u2").view(np.uint8).reshape(ph, pw * bpp).tolist()
                    for j, row in enumerate(rows):
                        ft = (j + x + y) % 5
                        raw.append(ft)
                        for i, value in enumerate(row):
                            a = row[i - bpp] if i >= bpp else 0
                            b = rows[j - 1][i] if j else 0
                            d = rows[j - 1][i - bpp] if j and i >= bpp else 0
                            if ft == 0:
                                predictor = 0
                            elif ft == 1:
                                predictor = a
                            elif ft == 2:
                                predictor = b
                            elif ft == 3:
                                predictor = (a + b) // 2
                            else:
                                p = a + b - d
                                predictor = min((a, b, d), key=lambda v: (abs(p - v), [a, b, d].index(v)))
                                # The PNG rule prefers a, then b, then c on ties even when values repeat.
                                choices = [(abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - d), 2, d)]
                                predictor = min(choices)[2]
                            raw.append((value - predictor) & 255)

                def chunk(tag, data):
                    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

                data = oil_painting.PNG_SIGNATURE
                data += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, kind, 0, 0, interlace))
                if kind == 2:
                    data += chunk(b"tRNS", struct.pack(">HHH", 1234, 1234, 1234))
                data += chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
                path = os.path.join(self.tmp, "deep.png")
                with open(path, "wb") as f:
                    f.write(data)
                rgb, alpha = oil_painting.read_png16(path)
                expected = np.repeat(pixels[..., :1], 3, axis=-1) if c == 2 else pixels[..., :3]
                np.testing.assert_array_equal(np.rint(rgb * 65535).astype(np.uint16), expected)
                if c == 2:
                    expected_a = pixels[..., 1] / 65535
                elif c == 4:
                    expected_a = pixels[..., 3] / 65535
                else:
                    expected_a = (~np.all(pixels == 1234, axis=-1)).astype(float)
                np.testing.assert_allclose(alpha, expected_a, atol=1e-6)
                out, props, _ = self.ok(path)
                self.assertEqual(props["bit_depth"], 16)
                self.assertEqual(out.shape, (h, w, 4))

        # EXIF orientation also applies to 16-bit colour PNG.
        pixels = np.repeat((scene(150, 130).astype(np.uint16) * 257), 1, axis=-1)
        plain = os.path.join(self.tmp, "plain16.png")
        oil_painting.save(plain, pixels)
        with open(plain, "rb") as f:
            data = f.read()
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        exif_bytes = exif.tobytes()[6:]
        turned = os.path.join(self.tmp, "turned16.png")
        with open(turned, "wb") as f:
            f.write(data[:33] + chunk(b"eXIf", exif_bytes) + data[33:])
        a = self.ok(turned)[0]
        b = self.ok(plain)[0]
        # The strokes and texture are made upright, so compare with the picture turned before rendering.
        upright = os.path.join(self.tmp, "upright16.png")
        oil_painting.save(upright, np.rot90(pixels, 3).copy())
        np.testing.assert_array_equal(a, self.ok(upright)[0])
        self.assertEqual(a.shape[:2], b.shape[1::-1])

    def test_invalid_settings_and_files(self):
        src = self.save(scene(40, 40))
        bad = [
            {"style": "wet"}, {"style": 1}, {"canvas": "paper"}, {"background": "black"},
            {"direction": "up"}, {"light": "center"}, {"brush": -0.01}, {"brush": 1.01},
            {"detail": True}, {"vibrance": "high"}, {"impasto": None}, {"detail": float("nan")},
            {"vibrance": float("inf")}, {"canvas_strength": 2}, {"seed": -1}, {"seed": 10000},
            {"seed": 1.5}, {"seed": False}, {"seed": 10 ** 400}, {"brush": 10 ** 400}, {"unknown": 1},
        ]
        for settings in bad:
            with self.subTest(settings=settings):
                self.fails(src, settings)
        broken = os.path.join(self.tmp, "broken.png")
        with open(broken, "wb") as f:
            f.write(b"this is not a picture")
        for path, reason in ((broken, "unidentifiedimageerror"), (os.path.join(self.tmp, "missing.png"), "filenotfounderror")):
            with self.subTest(path=path):
                error = self.fails(path, message=reason)["error"]["data"]
                self.assertEqual(error["code"], "provider.failed")
                self.assertIn("valid image", error["fix"])
        with open(src, "rb") as f:
            data = f.read()
        truncated = os.path.join(self.tmp, "truncated.png")
        with open(truncated, "wb") as f:
            f.write(data[:len(data) // 2])
        self.fails(truncated)
        bad_float = os.path.join(self.tmp, "nan.tiff")
        values = np.zeros((20, 20, 3), np.float32)
        values[0, 0, 0] = np.nan
        tifffile.imwrite(bad_float, values, photometric="rgb")
        self.fails(bad_float)


    def test_contract_defaults_match_provider(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(SRC)))
        path = os.path.join(root, "spec", "capabilities", "image", "convert", "oil-painting.yaml")
        defaults = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("  ") and "default:" in line:
                    name = line.strip().split(":")[0]
                    value = line.split("default:", 1)[1].split(",")[0].strip()
                    defaults[name] = float(value) if value.replace(".", "", 1).isdigit() else value
        self.assertEqual(defaults, oil_painting.DEFAULTS)
        defaults["seed"] = int(defaults["seed"])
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
        self.assertNotIn("strokes", props)

    def test_transparent_single_pixel_in_large_picture(self):
        arr = np.zeros((1500, 1500, 4), np.uint8)
        arr[-1, -1] = (220, 40, 30, 255)
        a, _, _ = self.ok(self.save(arr, compress_level=1))
        self.assertEqual(int(a[-1, -1, 3]), 255)
        self.assertEqual(int(np.count_nonzero(a[..., 3])), 1)
        self.assertGreater(int(a[-1, -1, 0]), int(a[-1, -1, 1]) + 100)


if __name__ == "__main__":
    unittest.main()
