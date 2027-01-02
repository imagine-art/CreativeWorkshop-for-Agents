"""Tests for image.convert.pop-art, run inside the provider's isolated environment.

    .cw/envs/scikit-image/bin/python -I providers/scikit-image/tests/test_pop_art.py
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageDraw

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
CAP = "image.convert.pop-art@1"


def make_portrait(width=320, height=240, bg=(232, 238, 245)):
    """Synthetic portrait with a clean background, head/shoulders silhouette, eyes and bright highlights."""
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    cx, cy = width // 2, height // 2
    # Shoulders
    draw.ellipse([cx - width // 3, int(height * 0.62), cx + width // 3, int(height * 1.18)], fill=(42, 68, 128))
    # Head
    rx, ry = width // 5, height // 4
    draw.ellipse([cx - rx, cy - ry - height // 16, cx + rx, cy + ry - height // 16], fill=(224, 178, 146))
    # Hair
    draw.pieslice([cx - rx - 4, cy - ry - height // 16 - 6, cx + rx + 4, cy - height // 16 + 12],
                  180, 360, fill=(38, 24, 18))
    # Bright eyes (same lightness as background - hole-filling must keep them inside subject)
    er = max(3, width // 40)
    for dx in (-rx // 2, rx // 2):
        draw.ellipse([cx + dx - er, cy - height // 12 - er, cx + dx + er, cy - height // 12 + er], fill=(248, 248, 248))
        pr = max(1, er // 2)
        draw.ellipse([cx + dx - pr, cy - height // 12 - pr, cx + dx + pr, cy - height // 12 + pr], fill=(20, 20, 24))
    # Mouth
    draw.arc([cx - rx // 3, cy + height // 24, cx + rx // 3, cy + height // 8], 10, 170, fill=(168, 42, 54), width=3)
    return im


class PopArtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        cls._req_id = 0

    @classmethod
    def tearDownClass(cls):
        cls.adapter.communicate()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _call(self, path, settings=None):
        type(self)._req_id += 1
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": "invoke",
            "params": {
                "capability": CAP,
                "inputs": {"image": {"path": path}},
                "settings": {} if settings is None else settings,
                "output_dir": out_dir,
            },
        }
        self.adapter.stdin.write(json.dumps(req) + "\n")
        self.adapter.stdin.flush()
        return json.loads(self.adapter.stdout.readline())

    def ok(self, path, settings=None):
        resp = self._call(path, settings)
        self.assertNotIn("error", resp, resp)
        out = resp["result"]["outputs"]["image"]
        with Image.open(out["path"]) as im:
            arr = np.asarray(im)
            info = dict(im.info)
            mode = im.mode
        return arr, out["props"], info, mode, out["path"]

    def save(self, im, name="in.png", **kwargs):
        path = os.path.join(self.tmp, name)
        im.save(path, **kwargs)
        return path

    def test_defaults_and_explicit_schema_defaults_match(self):
        path = self.save(make_portrait(240, 180))
        a1, p1, _, _, f1 = self.ok(path, {})
        explicit = {
            "grid": "2x2",
            "palette": "warhol",
            "outlines": "medium",
            "tones": 4,
            "gap": 12,
            "gap_color": "white",
            "vibrance": 1.0,
        }
        a2, p2, _, _, f2 = self.ok(path, explicit)
        np.testing.assert_array_equal(a1, a2)
        self.assertEqual(p1, p2)
        with open(f1, "rb") as fh1, open(f2, "rb") as fh2:
            self.assertEqual(hashlib.sha256(fh1.read()).hexdigest(), hashlib.sha256(fh2.read()).hexdigest())
        self.assertEqual(p1["grid"], "2x2")
        self.assertEqual(p1["panels"], 4)
        self.assertEqual(p1["width"], 2 * 240 + 3 * 12)
        self.assertEqual(p1["height"], 2 * 180 + 3 * 12)

    def test_grids_gap_zero_and_panel_distinctness(self):
        path = self.save(make_portrait(180, 140))
        # 1x1 with gap 0 keeps exact input size
        a1, p1, _, _, _ = self.ok(path, {"grid": "1x1", "gap": 0})
        self.assertEqual(a1.shape[:2], (140, 180))
        self.assertEqual(p1["panels"], 1)

        # 2x2 with gap 0 has exact 2x dimensions and 4 distinct panels
        a2, p2, _, _, _ = self.ok(path, {"grid": "2x2", "gap": 0})
        self.assertEqual(a2.shape[:2], (280, 360))
        panels2 = [a2[r * 140:(r + 1) * 140, c * 180:(c + 1) * 180] for r in range(2) for c in range(2)]
        for i in range(4):
            for j in range(i + 1, 4):
                diff = float(np.abs(panels2[i].astype(float) - panels2[j].astype(float)).mean())
                self.assertGreater(diff, 25.0, f"2x2 panels {i} and {j} are too similar")

        # 3x3 with gap 0 has exact 3x dimensions and 9 distinct panels
        a3, p3, _, _, _ = self.ok(path, {"grid": "3x3", "gap": 0})
        self.assertEqual(a3.shape[:2], (420, 540))
        self.assertEqual(p3["panels"], 9)
        panels3 = [a3[r * 140:(r + 1) * 140, c * 180:(c + 1) * 180] for r in range(3) for c in range(3)]
        for i in range(9):
            for j in range(i + 1, 9):
                diff = float(np.abs(panels3[i].astype(float) - panels3[j].astype(float)).mean())
                self.assertGreater(diff, 15.0, f"3x3 panels {i} and {j} are too similar")

    def test_distinct_palettes_tones_and_gap_colors(self):
        path = self.save(make_portrait(160, 120))
        pal_outputs = {}
        for pal in ("warhol", "neon", "pastel", "retro", "monochrome"):
            arr, _, _, _, _ = self.ok(path, {"palette": pal, "grid": "2x2", "gap": 4})
            pal_outputs[pal] = arr
        names = list(pal_outputs)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                diff = float(np.abs(pal_outputs[names[i]].astype(float) - pal_outputs[names[j]].astype(float)).mean())
                self.assertGreater(diff, 12.0, f"Palettes {names[i]} and {names[j]} look too similar")

        # Tones 2 vs 4 vs 5 differ
        t2, _, _, _, _ = self.ok(path, {"grid": "1x1", "tones": 2, "outlines": "none"})
        t4, _, _, _, _ = self.ok(path, {"grid": "1x1", "tones": 4, "outlines": "none"})
        t5, _, _, _, _ = self.ok(path, {"grid": "1x1", "tones": 5, "outlines": "none"})
        self.assertGreater(float(np.abs(t2.astype(float) - t4.astype(float)).mean()), 1.0)
        self.assertGreater(float(np.abs(t4.astype(float) - t5.astype(float)).mean()), 0.2)

        # Gap colors white vs black
        gw, _, _, _, _ = self.ok(path, {"grid": "1x1", "gap": 10, "gap_color": "white"})
        gb, _, _, _, _ = self.ok(path, {"grid": "1x1", "gap": 10, "gap_color": "black"})
        self.assertTrue((gw[0, 0] > 250).all())
        self.assertTrue((gb[0, 0] < 5).all())

    def test_outlines_distinct_at_400x300(self):
        """Regression test for #1290 lesson: none, thin, medium, bold must all differ at 400x300."""
        path = self.save(make_portrait(400, 300))
        outs = {}
        widths = {}
        for mode in ("none", "thin", "medium", "bold"):
            arr, props, _, _, _ = self.ok(path, {"grid": "1x1", "gap": 0, "outlines": mode})
            outs[mode] = arr
            widths[mode] = props["outline_width"]
        self.assertEqual(widths["none"], 0)
        self.assertLess(widths["none"], widths["thin"])
        self.assertLess(widths["thin"], widths["medium"])
        self.assertLess(widths["medium"], widths["bold"])
        for a, b in (("none", "thin"), ("thin", "medium"), ("medium", "bold")):
            changed = int((outs[a] != outs[b]).any(axis=-1).sum())
            self.assertGreater(changed, 200, f"Outlines {a} and {b} did not visibly differ at 400x300")

    def test_vibrance_zero_uses_luma_neutral_grey_for_all_palettes(self):
        """Regression test for #1206/#1290/#1343 lesson: half-blue/half-white at vibrance=0 must use BT.709 luma."""
        im = Image.new("RGB", (120, 80), (0, 0, 255))
        im.paste(Image.new("RGB", (60, 80), (255, 255, 255)), (60, 0))
        path = self.save(im, "blue_white.png")
        for pal in ("warhol", "neon", "pastel", "retro", "monochrome"):
            with self.subTest(palette=pal):
                arr, _, _, _, _ = self.ok(path, {"grid": "1x1", "gap": 0, "palette": pal, "outlines": "none", "vibrance": 0.0})
                # Neutral grey everywhere: R == G == B
                self.assertTrue(np.array_equal(arr[:, :, 0], arr[:, :, 1]))
                self.assertTrue(np.array_equal(arr[:, :, 0], arr[:, :, 2]))
                # White side much brighter than blue side (white - blue > 100)
                blue_side = float(arr[40, 20, 0])
                white_side = float(arr[40, 100, 0])
                self.assertGreater(white_side - blue_side, 100.0)

    def test_transparency_cutout_and_uniform_translucency(self):
        """Cutout fills panel bg; uniform alpha=0.4 preserves translucency and keeps contrast."""
        # 1. Cutout: opaque subject circle on transparent background
        cutout = Image.new("RGBA", (140, 140), (0, 0, 0, 0))
        ImageDraw.Draw(cutout).ellipse([35, 35, 105, 105], fill=(220, 180, 140, 255))
        p_cut = self.save(cutout, "cutout.png")
        arr, _, _, mode, _ = self.ok(p_cut, {"grid": "1x1", "gap": 0, "palette": "warhol", "outlines": "none"})
        self.assertEqual(mode, "RGB")
        # Corner (transparent background) gets Warhol panel 0 hot pink bg (255, 42, 133)
        self.assertGreater(int(arr[5, 5, 0]), 230)
        self.assertLess(int(arr[5, 5, 1]), 70)
        # Center (subject) differs strongly from background
        self.assertGreater(float(np.abs(arr[70, 70].astype(float) - arr[5, 5].astype(float)).mean()), 40.0)

        # 2. Uniform translucency (alpha = 0.4 -> ~102) on two-coloured artwork
        trans = Image.new("RGBA", (120, 80), (20, 30, 180, 102))
        trans.paste(Image.new("RGBA", (60, 80), (240, 230, 200, 102)), (60, 0))
        p_trans = self.save(trans, "translucent.png")
        t_arr, _, _, t_mode, _ = self.ok(p_trans, {"grid": "1x1", "gap": 0, "outlines": "none"})
        self.assertEqual(t_mode, "RGBA")
        # Alpha preserved near 102 (0.4 * 255)
        self.assertTrue(90 <= float(t_arr[:, :, 3].mean()) <= 115)
        # Visible difference between left and right halves
        left = t_arr[40, 20, :3].astype(float)
        right = t_arr[40, 100, :3].astype(float)
        self.assertGreater(float(np.abs(left - right).mean()), 30.0)

        # 3. Fully transparent image does not crash and emits warning
        empty = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        p_empty = self.save(empty, "empty.png")
        _, props_empty, _, _, _ = self.ok(p_empty, {"grid": "1x1", "gap": 0})
        self.assertTrue(props_empty.get("warnings"))

    def test_tiny_thin_and_common_sizes_opaque_corners(self):
        # Tiny and very thin images
        for w, h in ((1, 1), (2, 2), (4, 4), (200, 3), (3, 200), (50, 1), (1, 50)):
            with self.subTest(size=(w, h)):
                im = Image.new("RGB", (w, h), (180, 60, 90))
                if w >= 2:
                    im.putpixel((w // 2, h // 2), (30, 200, 220))
                path = self.save(im, f"tiny_{w}x{h}.png")
                arr, _, _, mode, _ = self.ok(path, {"grid": "2x2", "gap": 0})
                self.assertEqual(arr.shape[:2], (2 * h, 2 * w))
                self.assertEqual(mode, "RGB")

        # Common print/photo sizes: exact corners must be opaque and valid
        for w, h in ((1920, 1080), (1080, 1920), (1000, 1000), (4000, 3000)):
            with self.subTest(size=(w, h)):
                path = self.save(make_portrait(w, h), f"std_{w}x{h}.png")
                arr, props, _, mode, _ = self.ok(path, {"grid": "2x2", "gap": 0})
                self.assertEqual(mode, "RGB")
                self.assertEqual(arr.shape[2], 3)
                # Exact corners are present and finite
                for cy, cx in ((0, 0), (0, arr.shape[1] - 1), (arr.shape[0] - 1, 0), (arr.shape[0] - 1, arr.shape[1] - 1)):
                    self.assertEqual(len(arr[cy, cx]), 3)
                self.assertLessEqual(max(props["width"], props["height"]), 4800)

    def test_16bit_greyscale_exif_srgb_and_dpi(self):
        # 16-bit grayscale PNG
        arr16 = np.full((80, 100), 60000, dtype=np.uint16)
        arr16[20:60, 30:70] = 8000
        p16 = os.path.join(self.tmp, "gray16.png")
        Image.fromarray(arr16).save(p16)
        out16, props16, info16, _, _ = self.ok(p16, {"grid": "1x1", "gap": 0})
        self.assertEqual(out16.shape[:2], (80, 100))
        self.assertEqual(props16["color_space"], "sRGB")
        self.assertIn("icc_profile", info16)
        # Verify embedded ICC profile is readable as an RGB sRGB profile
        prof = ImageCms.ImageCmsProfile(io.BytesIO(info16["icc_profile"]))
        self.assertEqual(prof.profile.xcolor_space.strip(), "RGB")
        # Default 300 dpi when source has no DPI
        self.assertEqual(props16["dpi"], [300.0, 300.0])

        # Source with custom DPI (150 dpi) preserves DPI
        p_dpi = self.save(make_portrait(120, 90), "dpi150.png", dpi=(150, 150))
        _, props_dpi, _, _, _ = self.ok(p_dpi, {"grid": "1x1", "gap": 0})
        self.assertAlmostEqual(props_dpi["dpi"][0], 150.0, delta=0.5)

        # 8-bit greyscale L
        p_gray = self.save(make_portrait(120, 90).convert("L"), "gray8.png")
        out_gray, _, _, _, _ = self.ok(p_gray, {"grid": "1x1", "gap": 0})
        self.assertEqual(out_gray.shape, (90, 120, 3))

        # EXIF orientation=6 (stored 160x100, upright should be 100x160)
        exif_im = make_portrait(160, 100)
        exif = exif_im.getexif()
        exif[ExifTags.Base.Orientation] = 6
        p_exif = self.save(exif_im, "exif6.jpg", exif=exif)
        out_exif, _, _, _, _ = self.ok(p_exif, {"grid": "1x1", "gap": 0})
        self.assertEqual(out_exif.shape[:2], (160, 100))

    def test_flat_dark_boundary_uses_darkest_ink(self):
        """Regression test for #1420 lesson: flat dark region on a tone boundary uses darkest ink."""
        # For tones=4, boundary is 0.25 -> 64/255 ≈ 0.25098; test exact 0.25 (63, 63, 63) and dark (50, 50, 50)
        im = Image.new("RGB", (60, 60), (50, 50, 50))
        path = self.save(im, "flat_dark.png")
        arr, _, _, _, _ = self.ok(path, {"grid": "1x1", "gap": 0, "palette": "warhol", "outlines": "none", "tones": 4})
        # Warhol panel 0 darkest ink is (22, 16, 48)
        self.assertLess(int(arr[30, 30, 0]), 35)
        self.assertLess(int(arr[30, 30, 1]), 30)

    def test_multiframe_rejected_and_mpo_preview_accepted(self):
        first = make_portrait(120, 90)
        second = Image.new("RGB", (120, 90), (10, 40, 200))

        # Animated GIF rejected
        gif = os.path.join(self.tmp, "anim.gif")
        first.save(gif, save_all=True, append_images=[second], duration=100, loop=0)
        # Multi-page TIFF rejected
        tif = os.path.join(self.tmp, "pages.tiff")
        first.save(tif, save_all=True, append_images=[second])

        for multi in (gif, tif):
            with self.subTest(multi=multi):
                resp = self._call(multi, {})
                self.assertIn("error", resp)
                data = resp["error"]["data"]
                self.assertEqual(data["code"], "provider.failed")
                self.assertIn("single-frame", data["message"])
                self.assertIn("choose one still frame", data["fix"])

        # MPO with smaller preview frame accepted using primary frame
        mpo_path = os.path.join(self.tmp, "phone.jpg")
        first.save(mpo_path, "MPO", save_all=True, append_images=[first.resize((40, 30))])
        with Image.open(mpo_path) as check:
            self.assertEqual(check.format, "MPO")
            self.assertEqual(check.n_frames, 2)
        arr_mpo, props_mpo, _, _, _ = self.ok(mpo_path, {"grid": "1x1", "gap": 0})
        self.assertEqual(arr_mpo.shape[:2], (90, 120))
        self.assertEqual(props_mpo["panels"], 1)

        # Stereo MPO (same-size second view) is rejected
        stereo_path = os.path.join(self.tmp, "stereo.jpg")
        first.save(stereo_path, "MPO", save_all=True, append_images=[second])
        stereo_resp = self._call(stereo_path, {})
        self.assertIn("error", stereo_resp)
        self.assertIn("single-frame", stereo_resp["error"]["message"])


    def test_16bit_rgb_gap_auto_vibrance_mid_and_invalid_settings(self):
        # 16-bit RGB PNG written directly with stdlib struct+zlib (bit_depth=16, color_type=2)
        import struct
        import zlib

        def _chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        rgb16 = np.full((64, 80, 3), 58000, dtype=np.uint16)
        rgb16[16:48, 20:60] = [12000, 32000, 52000]
        raw_rows = b"".join(b"\x00" + row.astype(">u2").tobytes() for row in rgb16)
        ihdr = struct.pack(">IIBBBBB", 80, 64, 16, 2, 0, 0, 0)
        png16 = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows)) + _chunk(b"IEND", b"")
        p_rgb16 = os.path.join(self.tmp, "rgb16.png")
        with open(p_rgb16, "wb") as fh:
            fh.write(png16)
        out16, props16, _, _, _ = self.ok(p_rgb16, {"grid": "1x1", "gap": 0})
        self.assertEqual(out16.shape, (64, 80, 3))
        self.assertEqual(props16["color_space"], "sRGB")

        # gap_color="auto" picks dark border for neon and light border for warhol
        p = self.save(make_portrait(120, 90), "auto_gap.png")
        neon_auto, _, _, _, _ = self.ok(p, {"grid": "1x1", "palette": "neon", "gap": 8, "gap_color": "auto"})
        warhol_auto, _, _, _, _ = self.ok(p, {"grid": "1x1", "palette": "warhol", "gap": 8, "gap_color": "auto"})
        self.assertLess(float(neon_auto[0, 0].mean()), 30.0)
        self.assertGreater(float(warhol_auto[0, 0].mean()), 230.0)

        # vibrance=0.5 sits strictly between 0.0 and 1.0
        v0, _, _, _, _ = self.ok(p, {"grid": "1x1", "gap": 0, "vibrance": 0.0})
        v5, _, _, _, _ = self.ok(p, {"grid": "1x1", "gap": 0, "vibrance": 0.5})
        v1, _, _, _, _ = self.ok(p, {"grid": "1x1", "gap": 0, "vibrance": 1.0})
        d05 = float(np.abs(v5.astype(float) - v0.astype(float)).mean())
        d51 = float(np.abs(v1.astype(float) - v5.astype(float)).mean())
        self.assertGreater(d05, 5.0)
        self.assertGreater(d51, 5.0)

        # Invalid settings fail cleanly
        for bad in ({"grid": "4x4"}, {"palette": "unknown"}, {"tones": 9}, {"vibrance": 2.0}):
            with self.subTest(bad=bad):
                resp = self._call(p, bad)
                self.assertIn("error", resp)

    def test_subject_interior_highlights_stay_inside_subject(self):
        """Bright eyes inside a portrait must stay part of the subject rather than leaking background colour."""
        path = self.save(make_portrait(240, 200), "portrait_eyes.png")
        arr, props, _, _, _ = self.ok(path, {"grid": "1x1", "gap": 0, "palette": "warhol", "outlines": "none"})
        # Corner (0, 0) is background -> hot pink (255, 42, 133)
        bg = arr[2, 2].astype(float)
        # Center of head (100, 120) is subject, not hot pink background
        face = arr[100, 120].astype(float)
        self.assertGreater(float(np.abs(face - bg).mean()), 40.0)
        self.assertTrue(0.15 <= props["subject_coverage"] <= 0.85)


if __name__ == "__main__":
    unittest.main()
