"""Tests for image.convert.pencil-sketch."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import ExifTags, Image, ImageDraw

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FIXTURE = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


def _make_scene(width=360, height=240):
    """A synthetic photo-like scene with sky gradient, bright sun, dark mountain, and coloured foreground."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = y / max(height - 1, 1)
    xn = x / max(width - 1, 1)
    # Soft sky gradient
    r = 0.85 - 0.25 * yn
    g = 0.90 - 0.15 * yn
    b = 0.98 - 0.08 * yn
    # Dark mountain triangle
    peak = 0.28 + np.abs(xn - 0.45) * 0.85
    mtn = yn > peak
    r[mtn] = 0.18 + 0.12 * yn[mtn]
    g[mtn] = 0.20 + 0.10 * yn[mtn]
    b[mtn] = 0.24 + 0.10 * yn[mtn]
    # Bright red house block on right
    house = (xn > 0.62) & (xn < 0.86) & (yn > 0.48) & (yn < 0.84)
    r[house] = 0.82
    g[house] = 0.18
    b[house] = 0.16
    # Bright white highlight circle in sky
    sun = ((xn - 0.22) ** 2 + (yn - 0.22) ** 2) < 0.012
    r[sun], g[sun], b[sun] = 0.99, 0.99, 0.97
    arr = np.stack([r, g, b], axis=-1)
    return np.round(np.clip(arr, 0, 1) * 255).astype(np.uint8)


class PencilSketchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _save(self, arr, name="in.png", mode=None, **save_kw):
        path = os.path.join(self.tmp, name)
        im = Image.fromarray(arr, mode=mode) if mode else Image.fromarray(arr)
        im.save(path, **save_kw)
        return path

    def _invoke(self, path, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "image.convert.pencil-sketch",
                "settings": settings if settings is not None else {},
                "inputs": {"image": {"path": path, "format": "png"}},
                "output_dir": out_dir,
            },
        }
        env = {**os.environ, "PYTHONUTF8": "1"}
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout.splitlines()[0])

    def _run_ok(self, path, settings=None):
        resp = self._invoke(path, settings)
        self.assertNotIn("error", resp, resp)
        out = resp["result"]["outputs"]["image"]
        im = Image.open(out["path"])
        im.load()
        return im, out["props"], out["path"]

    def test_default_graphite_on_fixture(self):
        im, props, _ = self._run_ok(FIXTURE)
        self.assertEqual(im.mode, "L")
        arr = np.asarray(im)
        self.assertEqual((props["height"], props["width"]), arr.shape)
        self.assertEqual(props["style"], "graphite")
        self.assertEqual(props["paper"], "textured")
        # Must have real tonal range (not blank white, not binary black-and-white)
        self.assertGreater(arr.max() - arr.min(), 120)
        midtones = ((arr > 40) & (arr < 220)).mean()
        self.assertGreater(midtones, 0.10, "pencil sketch must have continuous tonal shading, not binary outlines")

    def test_defaults_explicit_match_empty(self):
        src = self._save(_make_scene(), "scene.png")
        _, props_empty, path_empty = self._run_ok(src, {})
        _, props_explicit, path_explicit = self._run_ok(src, {
            "style": "graphite",
            "stroke": 0.55,
            "shading": 0.55,
            "paper": "textured",
            "color_strength": 0.65,
        })
        self.assertEqual(props_empty, props_explicit)
        with open(path_empty, "rb") as f1, open(path_explicit, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_determinism(self):
        src = self._save(_make_scene(), "det.png")
        _, p1, path1 = self._run_ok(src, {"style": "colored", "paper": "warm"})
        _, p2, path2 = self._run_ok(src, {"style": "colored", "paper": "warm"})
        self.assertEqual(p1, p2)
        with open(path1, "rb") as f1, open(path2, "rb") as f2:
            self.assertEqual(hashlib.sha256(f1.read()).digest(), hashlib.sha256(f2.read()).digest())

    def test_stroke_setting_controls_contours(self):
        # Sharp black square on white background: stroke=0 vs stroke=1 must strongly change edge darkness.
        canvas = np.full((200, 200, 3), 245, dtype=np.uint8)
        canvas[50:150, 50:150] = 60
        src = self._save(canvas, "square.png")
        im_no_stroke, _, _ = self._run_ok(src, {"stroke": 0.0, "shading": 0.0, "paper": "none"})
        im_strong, _, _ = self._run_ok(src, {"stroke": 0.95, "shading": 0.0, "paper": "none"})
        a0 = np.asarray(im_no_stroke)
        a1 = np.asarray(im_strong)
        # With stroke=0 and shading=0 on flat paper, output is completely white
        self.assertEqual(int(a0.min()), 255)
        # With stroke=0.95, the square border gets crisp dark pencil lines
        border = a1[48:53, 55:145]
        self.assertLess(float(border.mean()), 190.0)

    def test_shading_setting_adds_tone_and_hatching(self):
        # Smooth dark block on white: shading=0 leaves interior light, shading=0.9 shades & hatches interior.
        canvas = np.full((240, 240, 3), 245, dtype=np.uint8)
        canvas[40:200, 40:200] = 55
        src = self._save(canvas, "shade.png")
        im_no_shade, _, _ = self._run_ok(src, {"stroke": 0.5, "shading": 0.0, "paper": "none"})
        im_heavy, _, _ = self._run_ok(src, {"stroke": 0.5, "shading": 0.9, "paper": "none"})
        interior0 = np.asarray(im_no_shade)[80:160, 80:160]
        interior1 = np.asarray(im_heavy)[80:160, 80:160]
        self.assertGreater(float(interior0.mean()), 230.0)
        self.assertLess(float(interior1.mean()), 175.0)
        # Directional hatching gives genuine pixel variation inside a uniform dark region
        self.assertGreater(float(interior1.std()), 6.0)

    def test_charcoal_darker_than_graphite(self):
        src = self._save(_make_scene(), "charcoal.png")
        im_g, props_g, _ = self._run_ok(src, {"style": "graphite", "paper": "none"})
        im_c, props_c, _ = self._run_ok(src, {"style": "charcoal", "paper": "none"})
        self.assertEqual(im_g.mode, "L")
        self.assertEqual(im_c.mode, "L")
        self.assertLess(props_c["mean_tone"], props_g["mean_tone"])
        self.assertLess(int(np.asarray(im_c).min()), int(np.asarray(im_g).min()))

    def test_colored_pencil_preserves_hue_and_respects_color_strength(self):
        src = self._save(_make_scene(), "color.png")
        im_zero, _, _ = self._run_ok(src, {"style": "colored", "color_strength": 0.0, "paper": "none"})
        im_rich, _, _ = self._run_ok(src, {"style": "colored", "color_strength": 0.9, "paper": "none"})
        self.assertEqual(im_rich.mode, "RGB")
        a_zero = np.asarray(im_zero).astype(np.float32)
        a_rich = np.asarray(im_rich).astype(np.float32)
        # Zero colour strength has zero chroma spread
        chroma_zero = np.abs(a_zero[..., 0] - a_zero[..., 1]).mean()
        chroma_rich = np.abs(a_rich[..., 0] - a_rich[..., 1]).mean()
        self.assertLess(chroma_zero, 1.0)
        self.assertGreater(chroma_rich, 5.0)
        # Red house region must remain redder than green/blue
        house_patch = a_rich[130:190, 240:300]
        self.assertGreater(float(house_patch[..., 0].mean()), float(house_patch[..., 1].mean()) + 20.0)

    def test_paper_modes(self):
        # Bright area tests paper texture and warm tint.
        src = self._save(_make_scene(), "paper.png")
        im_none, _, _ = self._run_ok(src, {"paper": "none", "stroke": 0.0, "shading": 0.0})
        im_tex, _, _ = self._run_ok(src, {"paper": "textured", "stroke": 0.0, "shading": 0.0})
        im_warm, _, _ = self._run_ok(src, {"paper": "warm", "stroke": 0.5, "shading": 0.5})
        self.assertEqual(im_none.mode, "L")
        self.assertEqual(im_tex.mode, "L")
        self.assertEqual(im_warm.mode, "RGB")
        self.assertEqual(float(np.asarray(im_none).std()), 0.0)
        self.assertGreater(float(np.asarray(im_tex).std()), 1.5)
        warm_arr = np.asarray(im_warm).astype(np.float32)
        # Warm cream paper has R > G > B
        self.assertGreater(float(warm_arr[..., 0].mean()), float(warm_arr[..., 1].mean()))
        self.assertGreater(float(warm_arr[..., 1].mean()), float(warm_arr[..., 2].mean()))

    def test_isoluminant_color_boundary_gets_contour(self):
        # Red and green of matched perceptual luminance (0.2126*R + 0.7152*G)
        canvas = np.zeros((200, 200, 3), dtype=np.uint8)
        canvas[:, :100] = (230, 0, 0)     # lum ~ 48.9
        canvas[:, 100:] = (0, 68, 0)      # lum ~ 48.6
        src = self._save(canvas, "isolum.png")
        im, _, _ = self._run_ok(src, {"stroke": 0.9, "shading": 0.0, "paper": "none"})
        arr = np.asarray(im)
        seam = arr[20:180, 98:103].mean()
        away = arr[20:180, 20:60].mean()
        self.assertLess(seam, away - 25.0, "iso-luminant colour boundary must still get a pencil contour")

    def test_exact_corners_and_borders_across_sizes(self):
        for name, (w, h) in [
            ("hd_1920x1080", (1920, 1080)),
            ("portrait", (480, 800)),
            ("square", (512, 512)),
            ("tiny_16x16", (16, 16)),
        ]:
            arr = _make_scene(w, h)
            src = self._save(arr, f"{name}.png")
            im, props, _ = self._run_ok(src, {"style": "graphite", "paper": "textured"})
            self.assertEqual(im.size, (w, h), name)
            self.assertEqual(im.mode, "L", name)  # fully opaque, no alpha
            out = np.asarray(im)
            # Exact corners must not drop to black border artifacts
            corners = [int(out[0, 0]), int(out[0, -1]), int(out[-1, 0]), int(out[-1, -1])]
            for c in corners:
                self.assertGreater(c, 20, f"{name} corner artifact: {corners}")
            if max(w, h) < 128:
                self.assertTrue(any("only" in note for note in props.get("warnings", [])), name)

    def test_large_4000x3000_image(self):
        arr = _make_scene(4000, 3000)
        src = self._save(arr, "large.png")
        im, props, _ = self._run_ok(src, {"style": "graphite", "paper": "textured"})
        self.assertEqual(im.size, (4000, 3000))
        self.assertEqual(props["width"], 4000)
        self.assertEqual(props["height"], 3000)
        out = np.asarray(im)
        for corner in (out[0, 0], out[0, -1], out[-1, 0], out[-1, -1]):
            self.assertGreater(int(corner), 20)

    def test_transparency_cutout_and_fully_transparent_error(self):
        # Fully transparent -> error
        empty = np.zeros((100, 100, 4), dtype=np.uint8)
        src_empty = self._save(empty, "empty.png", mode="RGBA")
        resp = self._invoke(src_empty)
        self.assertIn("error", resp)
        self.assertIn("transparent", resp["error"]["message"].lower())

        # White cutout on transparent background -> opaque output, keeps soft outline at cutout edge
        cutout = np.zeros((200, 200, 4), dtype=np.uint8)
        cutout[50:150, 50:150] = (250, 250, 250, 255)
        src_cut = self._save(cutout, "cutout.png", mode="RGBA")
        im, _, _ = self._run_ok(src_cut, {"stroke": 0.9, "shading": 0.0, "paper": "none"})
        self.assertEqual(im.mode, "L")
        arr = np.asarray(im)
        self.assertLess(float(arr[48:53, 60:140].mean()), float(arr[10:30, 60:140].mean()) - 20.0)

    def test_16bit_cmyk_and_exif_rotated(self):
        # 16-bit grayscale PNG
        y, x = np.mgrid[0:160, 0:200]
        arr16 = ((x * 250 + y * 100) % 65535).astype(np.uint16)
        arr16[40:120, 50:150] = 60000
        p16 = os.path.join(self.tmp, "u16.png")
        Image.fromarray(arr16).save(p16)
        im16, _, _ = self._run_ok(p16)
        self.assertEqual(im16.size, (200, 160))

        # CMYK JPEG
        cmyk_path = os.path.join(self.tmp, "cmyk.jpg")
        Image.fromarray(_make_scene(240, 180)).convert("CMYK").save(cmyk_path, quality=92)
        im_cmyk, _, _ = self._run_ok(cmyk_path, {"style": "colored"})
        self.assertEqual(im_cmyk.size, (240, 180))
        self.assertEqual(im_cmyk.mode, "RGB")

        # EXIF rotated JPEG (stored 240x160 with Orientation=6 -> upright 160x240)
        exif_path = os.path.join(self.tmp, "exif6.jpg")
        im_raw = Image.fromarray(_make_scene(240, 160))
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        im_raw.save(exif_path, exif=exif, quality=92)
        im_rot, props_rot, _ = self._run_ok(exif_path)
        self.assertEqual(im_rot.size, (160, 240))
        self.assertEqual((props_rot["width"], props_rot["height"]), (160, 240))

    def test_flat_image_warns_cleanly(self):
        flat = np.full((180, 180, 3), 180, dtype=np.uint8)
        src = self._save(flat, "flat.png")
        im, props, _ = self._run_ok(src)
        self.assertEqual(im.size, (180, 180))
        self.assertTrue(any("flat" in w.lower() for w in props.get("warnings", [])))

    def test_invalid_settings_fail(self):
        src = self._save(_make_scene(120, 120), "bad.png")
        bad_cases = [
            {"style": "oil-paint"},
            {"paper": "canvas"},
            {"stroke": -0.1},
            {"stroke": 1.2},
            {"stroke": True},
            {"shading": "lots"},
            {"color_strength": 2.0},
        ]
        for bad in bad_cases:
            resp = self._invoke(src, bad)
            self.assertIn("error", resp, f"expected error for {bad}")


    def test_colored_light_hues_are_softer_and_ignore_hidden_transparency(self):
        example = os.path.join(ROOT, "docs", "guides", "pencil-sketch")
        with Image.open(os.path.join(example, "light-colours-input.png")) as source:
            black = np.asarray(source.convert("RGBA")).copy()
        hidden = black[..., 3] == 0
        self.assertTrue(hidden.any())
        self.assertTrue((black[hidden][:, :3] == 0).all())
        white = black.copy()
        white[hidden, :3] = 255

        settings = {"style": "colored", "color_strength": 0.65, "paper": "none"}
        im_black, props_black, _ = self._run_ok(self._save(black, "black.png"), settings)
        im_white, props_white, _ = self._run_ok(self._save(white, "white.png"), settings)
        self.assertEqual(im_black.mode, "RGB")
        self.assertEqual(im_white.mode, "RGB")
        a = np.asarray(im_black).astype(int)
        b = np.asarray(im_white).astype(int)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(props_black, props_white)
        for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
            self.assertEqual(tuple(a[y, x]), (255, 255, 255))
        self.assertTrue((a[0] == 255).all())
        self.assertTrue((a[-1] == 255).all())
        self.assertTrue((a[:, 0] == 255).all())
        self.assertTrue((a[:, -1] == 255).all())

        def stats(index):
            x = index * 160
            patch = a[40:200, x + 30:x + 130]
            luma = patch @ np.array([0.2126, 0.7152, 0.0722])
            chroma = patch.max(axis=2) - patch.min(axis=2)
            return float(luma.mean()), float(chroma.mean())

        # Yellow, pale pink and pale green come first; red, blue and dark blue follow.
        for light in range(3):
            light_luma, light_chroma = stats(light)
            self.assertGreater(light_luma, 225.0)
            for strong in range(3, 6):
                strong_luma, strong_chroma = stats(strong)
                self.assertGreater(light_luma, strong_luma + 50.0)
                self.assertGreater(strong_chroma, light_chroma)

        with Image.open(os.path.join(example, "light-colours-output.png")) as documented:
            d = np.asarray(documented.convert("RGB")).astype(int)
        self.assertEqual(d.shape, a.shape)
        # Allow small differences between library versions for the committed illustration.
        self.assertLessEqual(float(np.abs(d - a).mean()), 3.0)

    def test_colored_translucent_content_remains_visible(self):
        arr = np.empty((180, 240, 4), dtype=np.uint8)
        arr[:, :120] = (0, 0, 255, round(255 * 0.4))
        arr[:, 120:] = (255, 255, 255, round(255 * 0.4))
        im, _, _ = self._run_ok(self._save(arr, "translucent.png"), {"style": "colored", "paper": "none"})
        self.assertEqual(im.mode, "RGB")
        a = np.asarray(im).astype(int)
        blue = a[40:140, 30:90].mean(axis=(0, 1))
        white = a[40:140, 150:210].mean(axis=(0, 1))
        self.assertGreater(blue[2], blue[0] + 5)
        self.assertGreater(float(white.mean()), float(blue.mean()) + 20.0)
        self.assertGreater(float(a.min()), 0.0)

if __name__ == "__main__":
    unittest.main()
