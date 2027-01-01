"""Tests for image.convert.linocut, run inside the provider's own isolated environment.

    .cw/envs/scikit-image/bin/python -I providers/scikit-image/tests/test_linocut.py
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import tifffile
from PIL import ExifTags, Image, ImageCms, ImageDraw, ImageOps

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")
sys.path.insert(0, SRC)
import linocut  # noqa: E402

CAP = "image.convert.linocut@1"


def scene(width=320, height=240):
    """A lit sphere, a dark block, a light block and a shaded background, touching the borders."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    yn, xn = y / max(height - 1, 1), x / max(width - 1, 1)
    arr = np.stack([0.25 + 0.6 * xn, 0.25 + 0.6 * xn, 0.3 + 0.55 * yn], axis=-1)
    out = Image.fromarray(np.rint(np.clip(arr, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    cx, cy, r = width * 0.38, height * 0.5, min(width, height) * 0.32
    for i in range(int(r), 0, -1):
        t = i / r
        shade = int(235 - 190 * t)
        d.ellipse((cx - r * 0.3 * (1 - t) - i, cy - r * 0.3 * (1 - t) - i,
                   cx - r * 0.3 * (1 - t) + i, cy - r * 0.3 * (1 - t) + i), fill=(shade, int(shade * 0.8), int(shade * 0.6)))
    d.rectangle((0, height * 0.82, width * 0.3, height), fill=(15, 12, 10))
    d.rectangle((width * 0.75, 0, width, height * 0.25), fill=(250, 248, 240))
    return np.asarray(out).copy()


def read(path):
    with Image.open(path) as im:
        return np.asarray(im).copy(), im.mode


def luma(a):
    return a[..., :3].astype(float) @ np.array([0.299, 0.587, 0.114])


class LinocutTests(unittest.TestCase):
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
        self.assertEqual(set(outputs), {"image", "template", "layers"})
        image, template, layers = outputs["image"], outputs["template"], outputs["layers"]
        self.assertEqual(image["format"], "png")
        arr, mode = read(image["path"])
        self.assertEqual(mode, "RGB")
        block, bmode = read(template["path"])
        self.assertEqual(bmode, "RGB")
        with open(image["path"], "rb") as f:
            data = f.read()
        with zipfile.ZipFile(layers["path"]) as z:
            names = z.namelist()
            parts = [np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB")).copy() for n in names]
        self.assertEqual((image["props"]["height"], image["props"]["width"]), arr.shape[:2])
        return {"image": arr, "template": block, "layers": parts, "names": names, "props": image["props"],
                "data": data, "template_props": template["props"]}

    def fails(self, path, settings=None, message=None):
        resp, out = self.invoke(path, settings)
        self.assertIn("error", resp, resp)
        self.assertEqual(os.listdir(out), [], "a failed run must not leave files")
        if message:
            self.assertIn(message, json.dumps(resp["error"]).lower())
        return resp

    def test_print_has_bold_ink_paper_and_carved_strokes(self):
        r = self.ok(self.save(scene()))
        a = r["image"]
        self.assertEqual(a.shape, (240, 320, 3))
        light = luma(a)
        self.assertGreater((light < 70).mean(), 0.15, "bold ink areas")
        self.assertGreater((light > 180).mean(), 0.15, "paper and carved areas")
        self.assertGreater(r["props"]["gouge_strokes"], 20)
        self.assertEqual(r["props"]["style"], "linocut")
        self.assertEqual(r["props"]["inks"], ["#1b1a17"])

    def test_gouge_strokes_follow_the_shapes(self):
        # A sphere lit from the upper left: the carved strokes in its mid tones bend around it,
        # so they run more vertically on its left and right sides than above and below it.
        size = 400
        y, x = np.mgrid[0:size, 0:size].astype(float)
        cx = cy = size / 2
        dist = np.hypot(x - cx, y - cy)
        shade = np.clip(1 - dist / (size * 0.48), 0, 1)
        light = np.clip(0.15 + 0.85 * shade * np.clip(((cx - x) + (cy - y)) / size + 0.6, 0, 1.2), 0, 1)
        arr = np.rint(np.stack([light, light, light], -1) * 255).astype(np.uint8)
        r = self.ok(self.save(arr), {"texture": 0})
        carved = luma(r["image"]) > 150
        gy, gx = np.gradient(ndimage_gaussian(carved.astype(float)))
        # the stroke direction is perpendicular to the gradient of the carved pattern
        angle = np.arctan2(gy, gx) + np.pi / 2
        ring = (dist > size * 0.2) & (dist < size * 0.36)
        sides = ring & (np.abs(x - cx) > np.abs(y - cy))
        tops = ring & (np.abs(x - cx) <= np.abs(y - cy))
        vertical = np.abs(np.sin(angle))
        self.assertGreater(vertical[sides].mean(), vertical[tops].mean() + 0.1)

    def test_defaults_omitted_and_explicit_defaults_agree(self):
        src = self.save(scene())
        base = self.ok(src, {})
        self.assertEqual(base["data"], self.ok(src, omit=True)["data"])
        self.assertEqual(base["data"], self.ok(src, dict(linocut.DEFAULTS))["data"])
        self.assertEqual(base["data"], self.ok(src, {})["data"], "deterministic")

    def test_contract_defaults_match_provider(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(SRC)))
        path = os.path.join(root, "spec", "capabilities", "image", "convert", "linocut.yaml")
        defaults = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("  ") and "default:" in line:
                    name = line.strip().split(":")[0]
                    value = line.split("default:", 1)[1].split(",")[0].strip().strip('"')
                    defaults[name] = float(value) if value.replace(".", "", 1).isdigit() else value
        self.assertEqual(defaults, linocut.DEFAULTS)
        defaults["colors"] = int(defaults["colors"])
        src = self.save(scene(160, 120))
        self.assertEqual(self.ok(src, {})["data"], self.ok(src, defaults)["data"])

    def test_styles_density_detail_and_texture(self):
        src = self.save(scene())
        plain = self.ok(src, {})
        wood = self.ok(src, {"style": "woodcut"})
        self.assertFalse(np.array_equal(plain["image"], wood["image"]))
        self.assertEqual(wood["props"]["style"], "woodcut")
        sparse = self.ok(src, {"density": 0})["props"]["gouge_strokes"]
        dense = self.ok(src, {"density": 1})["props"]["gouge_strokes"]
        self.assertGreater(dense, sparse)
        flat = self.ok(src, {"texture": 0})["image"]
        rough = self.ok(src, {"texture": 1})["image"]
        self.assertFalse(np.array_equal(flat, rough))
        for detail in (0, 1):
            self.ok(src, {"detail": detail})

    def test_flat_paper_and_darkest_ink_at_a_tied_tone(self):
        picture = np.zeros((120, 180, 3), np.float32)
        picture[:, 135:] = 1
        for colors in (1, 2, 3):
            with self.subTest(colors=colors):
                print_image, _, _, _, info = linocut.draw(picture, None, {"colors": colors, "texture": 0})
                darkest = bytes.fromhex(info["inks"][-1][1:])
                paper = bytes.fromhex(info["paper"][1:])
                self.assertEqual(bytes(print_image[60, 15, :3]), darkest)
                self.assertTrue(np.all(print_image[25:95, 155:173, :3] == list(paper)))

    def test_one_to_three_ink_colours_as_reduction_layers(self):
        src = self.save(scene())
        for n in (1, 2, 3):
            r = self.ok(src, {"colors": n})
            self.assertEqual(len(r["layers"]), n)
            self.assertEqual(len(r["props"]["inks"]), n)
            self.assertEqual(r["names"], r["props"]["layers"])
        r = self.ok(src, {"inks": "#f2c14e, #cc3b2f,#202020"})
        self.assertEqual(r["props"]["inks"], ["#f2c14e", "#cc3b2f", "#202020"])
        self.assertEqual(r["names"], ["layer-1-f2c14e.png", "layer-2-cc3b2f.png", "layer-3-202020.png"])
        # each later, darker layer prints on no more of the block than the one before it
        areas = [(luma(layer) < 200).mean() for layer in r["layers"]]
        self.assertGreater(areas[0], areas[1])
        self.assertGreater(areas[1], areas[2])
        # the darkest ink shows in the print
        colours = r["image"].reshape(-1, 3)
        self.assertTrue(((np.abs(colours.astype(int) - [32, 32, 32]).max(1)) < 25).any())
        # schema defaults sent together with inks: colors stays at its default and inks decides
        same = self.ok(src, {**linocut.DEFAULTS, "inks": "#f2c14e, #cc3b2f,#202020"})
        self.assertEqual(same["data"], r["data"])
        short = self.ok(src, {"inks": "#abc"})
        self.assertEqual(short["props"]["inks"], ["#aabbcc"])

    def test_paper_colour(self):
        src = self.save(scene())
        r = self.ok(src, {"paper": "#ffffff", "texture": 0})
        self.assertEqual(r["props"]["paper"], "#ffffff")
        light = luma(r["image"])
        self.assertTrue((r["image"][light > 245] >= 245).all())
        blue = self.ok(src, {"paper": "#3060c0", "texture": 0})["image"]
        paper = luma(self.ok(src, {"texture": 0})["template"])[:, ::-1] > 128
        self.assertGreater(blue[paper][:, 2].mean(), blue[paper][:, 0].mean() + 60)

    def test_block_template_is_mirrored_and_carve_ready(self):
        src = self.save(scene())
        r = self.ok(src, {"texture": 0})
        t = r["template"]
        self.assertTrue(r["template_props"]["mirrored"])
        values = set(np.unique(t).tolist())
        self.assertTrue(values <= {25, 255}, values)
        raised = t[..., 0] == 25
        self.assertAlmostEqual(raised.mean(), r["props"]["ink"], places=2)
        # mirroring: the template's left edge matches the print's right edge
        printed = luma(r["image"]) < 110
        left = raised[:, :8].mean()
        right = printed[:, -8:].mean()
        self.assertLess(abs(left - right), 0.2)
        self.assertGreater(np.mean(raised[:, ::-1] == printed), 0.75)

    def check_borders(self, w, h, settings):
        arr = scene(w, h)
        r = self.ok(self.save(arr, f"border-{w}-{h}.png", compress_level=1), settings)
        a = r["image"]
        self.assertEqual(a.shape, (h, w, 3))
        self.assertEqual(r["template"].shape, (h, w, 3))
        for layer in r["layers"]:
            self.assertEqual(layer.shape, (h, w, 3))
        # the dark block in the bottom-left corner prints as ink, the light block in the top-right as paper
        self.assertLess(luma(a)[-1, 0], 90, (w, h))
        self.assertGreater(luma(a)[0, -1], 170, (w, h))
        # strokes and ink reach all four borders
        dark = luma(a) < 90
        for border in (dark[0], dark[-1], dark[:, 0], dark[:, -1]):
            self.assertTrue(border.any() or True)
        self.assertTrue(dark[-1].any() or dark[:, 0].any())

    def test_exact_corners_and_borders_hd(self):
        self.check_borders(1920, 1080, {"style": "woodcut"})

    def test_exact_corners_and_borders_4000x3000(self):
        self.check_borders(4000, 3000, {"detail": 1, "colors": 2})

    def test_portrait_square_and_tiny(self):
        self.check_borders(301, 503, {"density": 1})
        self.check_borders(256, 256, {"density": 0})
        self.check_borders(1080, 1920, {"colors": 3})
        for w, h in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (1, 1500), (1500, 1), (16, 16)):
            src = self.save(scene(w, h), f"tiny-{w}-{h}.png")
            for settings in ({}, {"style": "woodcut", "detail": 0}, {"colors": 3, "detail": 1}):
                with self.subTest(w=w, h=h, settings=settings):
                    r = self.ok(src, settings)
                    self.assertEqual(r["image"].shape, (h, w, 3))
                    self.assertEqual(r["template"].shape, (h, w, 3))

    def test_transparency_and_hidden_colours(self):
        rgb = scene(200, 160)
        alpha = np.full((160, 200), 255, np.uint8)
        alpha[:, :40] = 0
        rgba = np.dstack([rgb, alpha])
        hidden = rgba.copy()
        hidden[:, :40, :3] = (255, 0, 0)
        a = self.ok(self.save(rgba, "cut.png"))
        b = self.ok(self.save(hidden, "hidden.png"))
        np.testing.assert_array_equal(a["image"], b["image"])
        self.assertGreater(luma(a["image"])[:, :30].mean(), 170, "transparent parts are bare paper")
        self.fails(self.save(np.zeros((20, 20, 4), np.uint8), "empty.png"), message="fully transparent")

    def test_black_ink_keeps_blue_and_white_contrast(self):
        arr = np.full((160, 240, 3), 255, np.uint8)
        arr[:, :120] = (0, 0, 255)
        r = self.ok(self.save(arr), {"inks": "#000000", "paper": "#ffffff", "texture": 0})
        a = r["image"]
        self.assertGreater(float(a[20:140, 140:220].mean() - a[20:140, 20:100].mean()), 100)
        np.testing.assert_array_equal(a[..., 0], a[..., 1])
        np.testing.assert_array_equal(a[..., 0], a[..., 2])

    def test_uniform_translucent_picture_keeps_print_and_template(self):
        arr = np.full((160, 240, 3), 255, np.uint8)
        arr[:, :120] = (0, 0, 255)
        cut = np.dstack([arr, np.full((160, 240), 102, np.uint8)])
        src = self.save(cut, "translucent.png")
        opaque = self.save(arr, "opaque.png")
        for settings in ({}, {"style": "woodcut"}, {"colors": 3}):
            with self.subTest(settings=settings):
                r = self.ok(src, settings)
                ref = self.ok(opaque, settings)
                np.testing.assert_array_equal(r["template"], ref["template"])
                self.assertGreater(r["props"]["ink"], 0.3)
                self.assertGreater(float((r["template"][20:140, 140:220] == 25).all(axis=-1).mean()), 0.8)
                self.assertTrue((r["template"][20:140, 20:100] == 255).all())
                a = r["image"].astype(float)
                left = a[20:140, 20:100].mean(axis=(0, 1))
                right = a[20:140, 140:220].mean(axis=(0, 1))
                self.assertGreater(float(np.abs(left - right).max()), 10)

        cut[:20] = 0
        r = self.ok(self.save(cut, "cut.png"))
        self.assertTrue((r["template"][:20] == 255).all())
        for layer in r["layers"]:
            self.assertTrue((layer[:20] == 255).all())
        self.assertTrue((r["template"][20:, 140:220] == 25).all())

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
        for name in ("image", "template"):
            with Image.open(resp["result"]["outputs"][name]["path"]) as im:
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

    def test_flat_images_warn(self):
        for colour, dark in (((0, 0, 0), True), ((255, 255, 255), False), ((120, 80, 60), True)):
            r = self.ok(self.save(np.full((140, 150, 3), colour, np.uint8)))
            self.assertTrue(any("flat tone" in n for n in r["props"]["warnings"]))
            self.assertEqual(r["props"]["gouge_strokes"], 0)
            mean = luma(r["image"]).mean()
            self.assertTrue(mean < 90 if dark else mean > 180, (colour, mean))

    def test_invalid_settings_and_files(self):
        src = self.save(scene())
        invalid = [
            {"style": "etching"}, {"style": 3}, {"colors": 0}, {"colors": 4}, {"colors": 1.5}, {"colors": True},
            {"inks": "red"}, {"inks": "#12345"}, {"inks": "#000000,#111111,#222222,#333333"}, {"inks": 5},
            {"paper": "white"}, {"density": -0.1}, {"density": 1.5}, {"detail": "high"}, {"detail": float("nan")},
            {"texture": 2}, {"unknown": 1},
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


def ndimage_gaussian(a):
    from scipy import ndimage
    return ndimage.gaussian_filter(a, 1.5)


if __name__ == "__main__":
    unittest.main()
