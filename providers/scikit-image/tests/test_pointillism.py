"""Tests for image.convert.pointillism, run inside the provider's own isolated environment.

    .cw/envs/scikit-image/bin/python -I providers/scikit-image/tests/test_pointillism.py
"""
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

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")
sys.path.insert(0, SRC)
import pointillism  # noqa: E402

CAP = "image.convert.pointillism@1"


def scene(width=320, height=240):
    """Coloured bands, a lit sphere and blocks, touching the borders and corners."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    yn, xn = y / max(height - 1, 1), x / max(width - 1, 1)
    arr = np.stack([0.2 + 0.7 * xn, 0.3 + 0.5 * (1 - yn), 0.25 + 0.6 * yn], axis=-1)
    out = Image.fromarray(np.rint(np.clip(arr, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    cx, cy, r = width * 0.38, height * 0.5, min(width, height) * 0.32
    for i in range(int(r), 0, -1):
        t = i / r
        shade = int(235 - 190 * t)
        d.ellipse((cx - r * 0.3 * (1 - t) - i, cy - r * 0.3 * (1 - t) - i,
                   cx - r * 0.3 * (1 - t) + i, cy - r * 0.3 * (1 - t) + i), fill=(shade, int(shade * 0.8), int(shade * 0.6)))
    d.rectangle((0, height * 0.82, width * 0.3, height), fill=(20, 40, 160))
    d.rectangle((width * 0.75, 0, width, height * 0.25), fill=(250, 248, 240))
    return np.asarray(out).copy()


def read(path):
    with Image.open(path) as im:
        return np.asarray(im).copy(), im.mode


def luma(a):
    return a[..., :3].astype(float) @ np.array([0.2126, 0.7152, 0.0722])


def canvas_like(pixels, canvas, tol=14):
    col = pointillism.hexrgb(canvas) * 255
    return (np.abs(pixels.astype(float) - col).max(axis=-1) <= tol)


class PointillismTests(unittest.TestCase):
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

    def invoke(self, path, settings=None, omit=False, capability=CAP):
        out = tempfile.mkdtemp(dir=self.tmp)
        params = {"capability": capability, "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": out}
        if not omit:
            params["settings"] = settings if settings is not None else {}
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": params}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        self.assertTrue(line, "the provider stopped without an answer")
        return json.loads(line), out

    def ok(self, path, settings=None, omit=False):
        resp, _ = self.invoke(path, settings, omit)
        self.assertNotIn("error", resp, resp)
        outputs = resp["result"]["outputs"]
        self.assertEqual(set(outputs), {"image"})
        image = outputs["image"]
        self.assertEqual(image["format"], "png")
        arr, mode = read(image["path"])
        self.assertEqual(mode, "RGB")
        with open(image["path"], "rb") as f:
            data = f.read()
        self.assertEqual((image["props"]["height"], image["props"]["width"]), arr.shape[:2])
        return {"image": arr, "props": image["props"], "data": data}

    def fails(self, path, settings=None, message=None):
        resp, out = self.invoke(path, settings)
        self.assertIn("error", resp, resp)
        self.assertEqual(os.listdir(out), [], "a failed run must not leave files")
        if message:
            self.assertIn(message, json.dumps(resp["error"]).lower())
        return resp

    def test_painting_is_made_of_dabs_on_the_canvas(self):
        src = self.save(scene())
        r = self.ok(src, {"dot_size": 8, "density": 0.2, "canvas": "#ffffff"})
        a = r["image"]
        self.assertEqual(a.shape, (240, 320, 3))
        self.assertGreater(r["props"]["dabs"], 200)
        bare = canvas_like(a, "#ffffff", 6).mean()
        self.assertGreater(bare, 0.02, "the canvas shows between loosely packed dabs")
        self.assertLess(bare, 0.8, "the dabs cover most of the picture")
        # many distinct dab colours, not a two-tone screen
        colours = np.unique(a.reshape(-1, 3), axis=0)
        self.assertGreater(len(colours), 200)

    def test_layout_is_jittered_and_not_a_regular_screen(self):
        # On a flat mid colour the dab centres should not fall on a strict lattice.
        flat = np.full((300, 300, 3), (150, 120, 100), np.uint8)
        r = self.ok(self.save(flat), {"dot_size": 10, "density": 0, "palette": "photo", "canvas": "#ffffff"})
        a = r["image"].astype(float)
        paint = ~canvas_like(r["image"], "#ffffff", 10)
        # autocorrelation along x: a regular screen repeats strongly at its pitch
        prof = paint.mean(axis=0) - paint.mean()
        ac = np.correlate(prof, prof, "full")[len(prof) - 1:]
        ac = ac / ac[0]
        peaks = [ac[k] for k in range(6, 30)]
        self.assertLess(max(peaks), 0.75, "dab positions repeat like a screen")

    def test_defaults_omitted_and_explicit_defaults_agree(self):
        src = self.save(scene())
        base = self.ok(src, {})
        self.assertEqual(base["data"], self.ok(src, omit=True)["data"])
        self.assertEqual(base["data"], self.ok(src, dict(pointillism.DEFAULTS))["data"])
        self.assertEqual(base["data"], self.ok(src, {})["data"], "deterministic")
        self.assertEqual(base["props"]["palette"], "divisionist")

    def test_contract_defaults_match_provider(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(SRC)))
        path = os.path.join(root, "spec", "capabilities", "image", "convert", "pointillism.yaml")
        defaults = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("  ") and "default:" in line:
                    name = line.strip().split(":")[0]
                    value = line.split("default:", 1)[1].split(",")[0].strip().strip('"')
                    defaults[name] = float(value) if value.replace(".", "", 1).isdigit() else value
        self.assertEqual(defaults, pointillism.DEFAULTS)
        src = self.save(scene(160, 120))
        self.assertEqual(self.ok(src, {})["data"], self.ok(src, defaults)["data"])

    def test_dot_size_and_density(self):
        src = self.save(scene())
        small = self.ok(src, {"dot_size": 4})["props"]["dabs"]
        large = self.ok(src, {"dot_size": 14})["props"]["dabs"]
        self.assertGreater(small, large * 3)
        loose = self.ok(src, {"dot_size": 8, "density": 0, "canvas": "#ffffff"})
        tight = self.ok(src, {"dot_size": 8, "density": 1, "canvas": "#ffffff"})
        self.assertGreater(tight["props"]["dabs"], loose["props"]["dabs"])
        self.assertGreater(canvas_like(loose["image"], "#ffffff", 6).mean(),
                           canvas_like(tight["image"], "#ffffff", 6).mean() + 0.02)

    def test_palettes(self):
        src_arr = scene()
        src = self.save(src_arr)
        div = self.ok(src, {"palette": "divisionist"})["image"].astype(float)
        pho = self.ok(src, {"palette": "photo"})["image"].astype(float)
        self.assertGreater(float(np.abs(div - pho).mean()), 3)
        # photo palette stays close to the photo's average colour; divisionist is more vivid
        def chroma(a):
            return (a.max(axis=-1) - a.min(axis=-1)).mean()
        self.assertGreater(chroma(div), chroma(pho))
        ref = src_arr.astype(float)
        self.assertLess(float(np.abs(pho.mean(axis=(0, 1)) - ref.mean(axis=(0, 1))).max()), 30)

    def test_canvas_colour(self):
        src = self.save(scene())
        for canvas in ("#ffffff", "#202040", "#f00"):
            r = self.ok(src, {"canvas": canvas, "density": 0, "dot_size": 10})
            self.assertEqual(r["props"]["canvas"], pointillism._hex(canvas, "canvas"))
        white = self.ok(src, {"canvas": "#ffffff", "density": 0, "dot_size": 10})["image"]
        dark = self.ok(src, {"canvas": "#202040", "density": 0, "dot_size": 10})["image"]
        self.assertGreater(canvas_like(white, "#ffffff", 6).mean(), 0.02)
        self.assertGreater(canvas_like(dark, "#202040", 6).mean(), 0.02)

    def check_borders(self, w, h, settings):
        arr = scene(w, h)
        r = self.ok(self.save(arr, f"b-{w}-{h}.png"), {**settings, "density": 1, "palette": "photo"})
        a = r["image"].astype(float)
        self.assertEqual(a.shape, (h, w, 3))
        band = max(2, int(min(w, h) * 0.01))
        corners = [(slice(0, band), slice(0, band)), (slice(0, band), slice(w - band, w)),
                   (slice(h - band, h), slice(0, band)), (slice(h - band, h), slice(w - band, w))]
        for ys, xs in corners:
            got = a[ys, xs].reshape(-1, 3).mean(axis=0)
            want = arr[ys, xs].reshape(-1, 3).astype(float).mean(axis=0)
            self.assertLess(float(np.abs(got - want).max()), 60, (w, h, got, want))
        for edge, want in ((a[:band], arr[:band]), (a[-band:], arr[-band:]),
                           (a[:, :band], arr[:, :band]), (a[:, -band:], arr[:, -band:])):
            self.assertLess(float(np.abs(edge.reshape(-1, 3).mean(axis=0)
                                         - want.reshape(-1, 3).astype(float).mean(axis=0)).max()), 60, (w, h))

    def test_exact_corners_and_borders_hd(self):
        self.check_borders(1920, 1080, {})

    def test_exact_corners_and_borders_4000x3000(self):
        self.check_borders(4000, 3000, {"dot_size": 12})

    def test_portrait_square_and_tiny(self):
        self.check_borders(301, 503, {"density": 1})
        self.check_borders(256, 256, {"density": 0})
        self.check_borders(1080, 1920, {"dot_size": 9})
        for w, h in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (1, 1500), (1500, 1), (16, 16)):
            src = self.save(scene(w, h), f"tiny-{w}-{h}.png")
            for settings in ({}, {"palette": "photo", "dot_size": 3}, {"density": 1, "dot_size": 20}):
                with self.subTest(w=w, h=h, settings=settings):
                    r = self.ok(src, settings)
                    self.assertEqual(r["image"].shape, (h, w, 3))

    def test_transparency_and_hidden_colours(self):
        rgb = scene(200, 160)
        alpha = np.full((160, 200), 255, np.uint8)
        alpha[:, :40] = 0
        rgba = np.dstack([rgb, alpha])
        hidden = rgba.copy()
        hidden[:, :40, :3] = (255, 0, 0)
        a = self.ok(self.save(rgba, "cut.png"), {"canvas": "#ffffff"})
        b = self.ok(self.save(hidden, "hidden.png"), {"canvas": "#ffffff"})
        np.testing.assert_array_equal(a["image"], b["image"])
        self.assertGreater(canvas_like(a["image"][:, :30], "#ffffff", 8).mean(), 0.95, "transparent parts are bare canvas")
        self.assertLess(canvas_like(a["image"][:, 60:], "#ffffff", 8).mean(), 0.6)
        self.fails(self.save(np.zeros((20, 20, 4), np.uint8), "empty.png"), message="fully transparent")

    def test_neutral_grey_keeps_blue_and_white_apart(self):
        # A grey picture has no colour to divide, so its dabs follow its luma: blue stays darker than white.
        arr = np.full((160, 240, 3), 255, np.uint8)
        arr[:, :120] = (0, 0, 255)
        a = self.ok(self.save(arr), {"palette": "photo", "density": 1}).get("image").astype(float)
        self.assertGreater(float(luma(a[20:140, 140:220]).mean() - luma(a[20:140, 20:100]).mean()), 100)

    def test_uniform_translucent_picture_stays_visible(self):
        arr = np.full((160, 240, 3), 255, np.uint8)
        arr[:, :120] = (0, 0, 255)
        cut = np.dstack([arr, np.full((160, 240), 102, np.uint8)])
        src = self.save(cut, "translucent.png")
        for settings in ({}, {"palette": "photo"}, {"density": 1}, {"canvas": "#202020"}):
            with self.subTest(settings=settings):
                r = self.ok(src, settings)
                self.assertGreater(r["props"]["dabs"], 100)
                a = r["image"].astype(float)
                left = a[20:140, 20:100].mean(axis=(0, 1))
                right = a[20:140, 140:220].mean(axis=(0, 1))
                self.assertGreater(float(np.abs(left - right).max()), 10)
                self.assertGreater(float(a.mean()), 30, "not black")

    def test_16_bit_cmyk_grayscale_palette_and_profiles(self):
        rgb = scene(180, 140)
        deep = os.path.join(self.tmp, "deep.tiff")
        tifffile.imwrite(deep, rgb.astype(np.uint16) * 257, photometric="rgb")
        a = self.ok(deep)["image"]
        b = self.ok(self.save(rgb))["image"]
        self.assertLess(float(np.abs(a.astype(int) - b.astype(int)).mean()), 4)
        self.ok(self.save(Image.fromarray(rgb).convert("CMYK"), "cmyk.tif"))
        grey = self.ok(self.save(Image.fromarray(rgb).convert("L"), "grey.png"))["image"]
        self.assertEqual(grey.shape, (140, 180, 3))
        self.ok(self.save(Image.fromarray(rgb).convert("P"), "palette.png"))
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        path = self.save(rgb, "icc.png", icc_profile=profile)
        resp, _ = self.invoke(path)
        with Image.open(resp["result"]["outputs"]["image"]["path"]) as im:
            self.assertTrue(im.info.get("icc_profile"))
        path = self.save(rgb, "dpi.png", dpi=(300, 300))
        resp, _ = self.invoke(path)
        with Image.open(resp["result"]["outputs"]["image"]["path"]) as im:
            self.assertAlmostEqual(im.info["dpi"][0], 300, delta=1)

    def test_every_exif_orientation(self):
        im = Image.fromarray(scene(160, 120))
        base = os.path.join(self.tmp, "orientation.png")
        for orientation in range(1, 9):
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = orientation
            im.save(base, exif=exif)
            with Image.open(base) as opened:
                upright = np.asarray(ImageOps.exif_transpose(opened)).copy()
            a = self.ok(base)["image"]
            np.testing.assert_array_equal(a, self.ok(self.save(upright, "upright.png"))["image"],
                                          err_msg=f"orientation {orientation}")

    def test_invalid_settings_and_files(self):
        src = self.save(scene())
        invalid = [
            {"palette": "halftone"}, {"palette": 3}, {"dot_size": -1}, {"dot_size": 81}, {"dot_size": "big"},
            {"dot_size": True}, {"density": -0.1}, {"density": 1.5}, {"density": float("nan")},
            {"canvas": "white"}, {"canvas": "#12345"}, {"canvas": 5}, {"unknown": 1},
        ]
        for settings in invalid:
            with self.subTest(settings=settings):
                self.fails(src, settings)
        broken = os.path.join(self.tmp, "broken.png")
        with open(broken, "wb") as f:
            f.write(b"not an image")
        self.fails(broken, message="cannot identify")
        self.fails(os.path.join(self.tmp, "missing.png"))
        bad = np.zeros((10, 10, 3), np.float32)
        bad[0, 0, 0] = np.nan
        path = os.path.join(self.tmp, "nan.tiff")
        tifffile.imwrite(path, bad, photometric="rgb")
        self.fails(path)

    def test_existing_utilities_keep_their_outputs(self):
        src = self.save(scene(100, 80))
        resp, _ = self.invoke(src, capability="image.convert.coloring-page@1")
        self.assertNotIn("error", resp, resp)
        outputs = resp["result"]["outputs"]
        self.assertEqual(set(outputs), {"image"})
        self.assertTrue({"path", "format", "props"} <= set(outputs["image"]))
        props = outputs["image"]["props"]
        self.assertEqual((props["width"], props["height"], props["format"]), (100, 80, "png"))
        self.assertTrue({"line_width", "ink"} <= set(props))
        resp, _ = self.invoke(src, capability="image.convert.screen-print@1")
        self.assertNotIn("error", resp, resp)
        self.assertEqual(set(resp["result"]["outputs"]), {"archive"})


if __name__ == "__main__":
    unittest.main()
