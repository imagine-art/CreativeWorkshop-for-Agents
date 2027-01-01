"""Tests for image.convert.watercolor."""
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
from skimage import io

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")
sys.path.insert(0, SRC)
import watercolor  # noqa: E402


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
    deep = watercolor.read_png16(path)
    if deep is not None:
        rgb, alpha = deep
        if alpha is not None:
            rgb = np.dstack([rgb, alpha])
        return np.rint(rgb.astype(np.float64) * 65535).astype(np.uint16)
    return io.imread(path)


class WatercolorTests(unittest.TestCase):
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
        params = {"capability": "image.convert.watercolor@1", "inputs": {"image": {"path": path, "format": "png"}},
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
        image, _, _ = watercolor.draw(photo, None, {"vibrance": 0, "paper": "none"})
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
        explicit = self.ok(src, dict(watercolor.DEFAULTS))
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
        grey, _, _ = self.ok(self.save(arr, "grey.png"), {"vibrance": 0, "paper": "none"})
        self.assertLessEqual(int(np.ptp(grey.astype(int), axis=-1).max()), 1)
        low = self.ok(self.save(scene(), "s.png"), {"vibrance": .2})[0].astype(int)
        high = self.ok(self.save(scene(), "s.png"), {"vibrance": 1})[0].astype(int)
        self.assertGreater(np.ptp(high, axis=-1).mean(), np.ptp(low, axis=-1).mean() + 10)

    def test_washes_remove_noise_and_edges_use_colour(self):
        rng = np.random.default_rng(3)
        clean = np.full((160, 200, 3), (180, 110, 70), np.float32)
        noisy = np.clip(clean + rng.normal(0, 9, clean.shape), 0, 255).astype(np.uint8)
        a, _, _ = self.ok(self.save(noisy), {"paper": "none", "wash": 0})
        inner = a[10:-10, 10:-10].astype(float)
        self.assertLess(np.abs(np.diff(inner, axis=1)).mean(),
                        .6 * np.abs(np.diff(noisy.astype(float), axis=1)).mean())

        # Two colours of nearly equal brightness still gather pigment where they meet.
        arr = np.zeros((160, 200, 3), np.uint8)
        arr[:, :100] = (220, 40, 40)
        arr[:, 100:] = (40, 135, 40)
        src = self.save(arr, "edge.png")
        off = self.ok(src, {"edges": 0, "paper": "none"})[0].astype(int)
        on = self.ok(src, {"edges": 1, "paper": "none"})[0].astype(int)
        self.assertGreater((off[:, 97:103] - on[:, 97:103]).mean(), 5)
        self.assertLessEqual(np.abs(off[:, 20:40] - on[:, 20:40]).max(), 1)
        self.assertGreater(on[80, 98, 0], on[80, 98, 1] + 40)

    def test_styles_brush_and_papers(self):
        src = self.save(scene())
        seen = []
        for settings in ({"style": "classic"}, {"style": "wet"}, {"style": "detailed"},
                         {"wash": 0}, {"wash": 1}):
            seen.append(self.ok(src, settings)[2])
        self.assertEqual(len(set(seen)), len(seen))

        flat = self.save(np.full((160, 160, 3), (120, 160, 200), np.uint8), "flat.png")
        results = {}
        for paper in watercolor.CHOICES["paper"]:
            results[paper] = self.ok(flat, {"paper": paper, "wash": 0})[0].astype(float)

        def grain(a):
            return np.abs(np.diff(a[..., 2], axis=1)).mean()
        self.assertLess(grain(results["none"]), grain(results["smooth"]))
        self.assertLess(grain(results["smooth"]), grain(results["cold-press"]))
        white = self.save(np.full((80, 80, 3), 255, np.uint8), "white.png")
        self.assertTrue((self.ok(white, {"paper": "none"})[0] == 255).all())
        warm = self.ok(white, {"paper": "warm"})[0].astype(int)
        self.assertTrue((warm[..., 0] > warm[..., 1]).all() and (warm[..., 1] > warm[..., 2]).all())
        self.assertGreater(warm.min(), 210)

    def check_borders(self, w, h, settings):
        arr = np.empty((h, w, 3), np.uint8)
        quads = [((220, 50, 45), (0, 0, w // 2, h // 2)),
                 ((40, 170, 70), (w // 2, 0, w - 1, h // 2)),
                 ((45, 70, 220), (0, h // 2, w // 2, h - 1)),
                 ((230, 190, 40), (w // 2, h // 2, w - 1, h - 1))]
        im = Image.new("RGB", (w, h))
        d = ImageDraw.Draw(im)
        for colour, box in quads:
            d.rectangle(box, fill=colour)
        # Draw the last row and column explicitly, including when dimensions are odd.
        im_arr = np.asarray(im).copy()
        im_arr[0, 0] = quads[0][0]
        im_arr[0, -1] = (40, 170, 70)
        im_arr[-1, 0] = (45, 70, 220)
        im_arr[-1, -1] = (230, 190, 40)
        del arr
        src = self.save(im_arr, f"border-{w}-{h}.png", compress_level=1)
        a, props, _ = self.ok(src, settings)
        self.assertEqual(a.shape, (h, w, 3))
        self.assertEqual(props["background"], "opaque")
        corners = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
        for (y, x), (colour, _) in zip(corners, quads):
            diff = np.abs(a[y, x].astype(int) - np.asarray(colour))
            self.assertLess(int(diff.max()), 70, (w, h, y, x, a[y, x], settings))
        # Every pixel of all four borders is painted in one of the two adjacent colours.
        borders = [
            (a[0, :], (quads[0][0], quads[1][0])),
            (a[-1, :], (quads[2][0], quads[3][0])),
            (a[:, 0], (quads[0][0], quads[2][0])),
            (a[:, -1], (quads[1][0], quads[3][0])),
        ]
        for border, colours in borders:
            b = border.astype(np.int16)
            # Exclude the narrow transition at the middle of each border.
            n = len(b)
            mask = np.abs(np.arange(n) - n // 2) > max(4, n // 40)
            distances = [np.abs(b - np.asarray(c, np.int16)).max(axis=-1) for c in colours]
            nearest = np.minimum(*distances)
            self.assertLess(int(nearest[mask].max()), 75, (w, h, settings))

    def test_exact_corners_and_borders_hd(self):
        self.check_borders(1920, 1080, {"wash": 1, "edges": 1, "style": "wet"})

    def test_exact_corners_and_borders_4000x3000(self):
        self.check_borders(4000, 3000, {"wash": 0, "edges": 0, "paper": "rough"})

    def test_portrait_square_and_tiny(self):
        self.check_borders(301, 503, {"paper": "none"})
        self.check_borders(256, 256, {"style": "detailed", "paper": "warm"})
        for w, h in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (1, 1500), (1500, 1), (16, 16)):
            src = self.save(scene(w, h), f"tiny-{w}-{h}.png")
            for settings in ({}, {"style": "wet", "border": "faded"}, {"background": "paper", "paper": "none"}):
                with self.subTest(w=w, h=h, settings=settings):
                    a, props, _ = self.ok(src, settings)
                    self.assertEqual(a.shape, (h, w, 3))
        _, props, _ = self.ok(self.save(scene(16, 16)))
        self.assertTrue(any("16 x 16" in n for n in props["warnings"]))

    def test_faded_border_reaches_all_sides(self):
        src = self.save(scene(240, 180))
        a, _, _ = self.ok(src, {"border": "faded", "paper": "none"})
        for border in (a[0], a[-1], a[:, 0], a[:, -1]):
            self.assertTrue((border == 255).all())
        full = self.ok(src, {"paper": "none"})[0]
        np.testing.assert_array_equal(a[60:120, 80:160], full[60:120, 80:160])

    def test_transparency_hidden_colours_and_paper(self):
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
            paper, pp, _ = self.ok(self.save(a_im, "a.png"), {"background": "paper", "paper": "none"})
            self.assertEqual(paper.shape[2], 3)
            np.testing.assert_array_equal(paper[0, 0], (255, 255, 255))
            self.assertEqual(pp["background"], "paper")
            p = paper[size[1] // 2, round(50 * size[0] / 240)].astype(int)
            self.assertGreater(p[0], p[1] + 60)
            self.assertGreater(p[1], 100)
        faded = self.ok(self.save(np.dstack([scene(), np.full((180, 240), 255, np.uint8)]), "opaque.png"),
                        {"border": "faded"})[0]
        self.assertEqual(faded.shape[2], 3)
        cut = self.ok(self.save(np.dstack([scene(), np.where(np.arange(240)[None, :] < 5, 0,
                     np.full((180, 240), 255)).astype(np.uint8)]), "cut.png"),
                      {"border": "faded", "paper": "none"})[0]
        self.assertFalse(cut[0, :, 3].any())
        self.assertEqual(int(cut[90, 120, 3]), 255)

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
        a, props, data = self.ok(path, {"paper": "none"})
        self.assertEqual(a.dtype, np.uint16)
        self.assertEqual(data[24], 16)
        self.assertEqual(props["bit_depth"], 16)

        eight = self.ok(self.save(np.rint(rgb / 257).astype(np.uint8), "8.png"), {"paper": "none"})[0]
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
        watercolor.save(out, a, dpi=(300, 300))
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

        gray = self.ok(self.save(np.asarray(im.convert("L")), "gray.png"), {"paper": "none"})[0]
        self.assertLessEqual(int(np.ptp(gray.astype(int), axis=-1).max()), 2)

        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for name, pixels in (("icc8.png", scene()), ("icc16.png", None)):
            if pixels is not None:
                src = self.save(pixels, name, icc_profile=profile, dpi=(200, 200))
            else:
                src = os.path.join(self.tmp, name)
                watercolor.save(src, scene().astype(np.uint16) * 257, icc=profile, dpi=(200, 200))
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

    def test_requires_a_single_frame_or_page(self):
        first = Image.fromarray(scene(140, 130))
        second = Image.new("RGB", first.size, (10, 20, 200))
        path = os.path.join(self.tmp, "anim.gif")
        first.save(path, save_all=True, append_images=[second], duration=100, loop=0)
        pages = os.path.join(self.tmp, "pages.tiff")
        first.save(pages, save_all=True, append_images=[second])
        for multi in (path, pages):
            with self.subTest(multi=multi):
                error = self.fails(multi, message="single-frame")["error"]["data"]
                self.assertEqual(error["code"], "provider.failed")
                self.assertIn("choose one still frame", error["fix"])
        first.save(path)
        a, _, _ = self.ok(path)
        self.assertGreater(int(a[65, 50, 0]), int(a[65, 50, 2]))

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

                data = watercolor.PNG_SIGNATURE
                data += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, kind, 0, 0, interlace))
                if kind == 2:
                    data += chunk(b"tRNS", struct.pack(">HHH", 1234, 1234, 1234))
                data += chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
                path = os.path.join(self.tmp, "deep.png")
                with open(path, "wb") as f:
                    f.write(data)
                rgb, alpha = watercolor.read_png16(path)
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
        watercolor.save(plain, pixels)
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
        # The washes and texture are made upright, so compare with the picture turned before rendering.
        upright = os.path.join(self.tmp, "upright16.png")
        watercolor.save(upright, np.rot90(pixels, 3).copy())
        np.testing.assert_array_equal(a, self.ok(upright)[0])
        self.assertEqual(a.shape[:2], b.shape[1::-1])

    def test_invalid_settings_and_files(self):
        src = self.save(scene(40, 40))
        bad = [
            {"style": "oil"}, {"style": 1}, {"paper": "canvas"}, {"background": "black"},
            {"border": "round"}, {"wash": -0.01}, {"wash": 1.01}, {"edges": True},
            {"vibrance": "high"}, {"wash": None}, {"edges": float("nan")},
            {"vibrance": float("inf")}, {"seed": -1}, {"seed": 10000}, {"seed": 1.5},
            {"seed": False}, {"unknown": 1},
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


if __name__ == "__main__":
    unittest.main()
