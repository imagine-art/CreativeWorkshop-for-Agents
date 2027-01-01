"""Tests of alpha matte refinement, run inside the provider's own isolated environment.

    .cw/envs/scikit-image/bin/python -I providers/scikit-image/tests/test_matte.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageDraw
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMG = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


def _synthetic_scene(size=(120, 120), fg_color=(220, 45, 35), bg_color=(30, 210, 45), blur=3.5):
    """Build a synthetic photo I = alpha * F + (1 - alpha) * B with fine soft edges and strands."""
    w, h = size
    mask_im = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_im)
    cx, cy = w // 2, h // 2
    r = min(w, h) // 4
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    # Add fine hair-like strands radiating outward.
    for angle_deg in range(-75, 80, 15):
        rad = np.deg2rad(angle_deg)
        x1 = cx + int(round((r - 2) * np.cos(rad)))
        y1 = cy + int(round((r - 2) * np.sin(rad)))
        x2 = cx + int(round((r + 14) * np.cos(rad)))
        y2 = cy + int(round((r + 14) * np.sin(rad)))
        draw.line((x1, y1, x2, y2), fill=255, width=2)

    true_alpha = ndimage.gaussian_filter(np.asarray(mask_im, dtype=np.float32) / 255.0, sigma=blur)
    true_alpha = np.clip(true_alpha, 0.0, 1.0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fg = np.empty((h, w, 3), dtype=np.float32)
    bg = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        fg[..., c] = np.clip(fg_color[c] / 255.0 + 0.04 * np.sin(xx / 15.0), 0.0, 1.0)
        bg[..., c] = np.clip(bg_color[c] / 255.0 + 0.04 * np.cos(yy / 13.0), 0.0, 1.0)

    comp = true_alpha[..., None] * fg + (1.0 - true_alpha[..., None]) * bg
    photo = Image.fromarray(np.clip(np.round(comp * 255.0), 0, 255).astype(np.uint8), mode="RGB")
    rough = Image.fromarray(((true_alpha >= 0.5).astype(np.uint8) * 255), mode="L")
    return photo, rough, true_alpha, fg, bg


class MatteTests(unittest.TestCase):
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

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, image_path, mask_path=None, settings=None):
        self.__class__._req_id += 1
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        inputs = {"image": {"path": image_path, "format": "png"}}
        if mask_path is not None:
            inputs["mask"] = {"path": mask_path, "format": "png"}
        req = {
            "jsonrpc": "2.0",
            "id": self.__class__._req_id,
            "method": "invoke",
            "params": {
                "capability": "image.segment.matte@1",
                "settings": settings or {},
                "inputs": inputs,
                "output_dir": out_dir,
            },
        }
        self.adapter.stdin.write(json.dumps(req) + "\n")
        self.adapter.stdin.flush()
        return json.loads(self.adapter.stdout.readline())

    def test_recovers_soft_edges_across_all_methods(self):
        photo, rough, true_alpha, _, _ = _synthetic_scene()
        photo_path = os.path.join(self.tmp, "photo.png")
        mask_path = os.path.join(self.tmp, "rough.png")
        photo.save(photo_path)
        rough.save(mask_path)

        rough_arr = np.asarray(rough, dtype=np.float32) / 255.0
        band = (true_alpha > 0.03) & (true_alpha < 0.97)
        rough_mae = float(np.mean(np.abs(rough_arr[band] - true_alpha[band])))

        for method in ("balanced", "detailed", "fast"):
            with self.subTest(method=method):
                reply = self.invoke(photo_path, mask_path, {"method": method, "edge_width": 18})
                self.assertIn("result", reply, reply)
                out_info = reply["result"]["outputs"]["image"]
                self.assertTrue(out_info["props"]["changed"])
                with Image.open(out_info["path"]) as im:
                    self.assertEqual(im.mode, "RGBA")
                    self.assertEqual(im.size, photo.size)
                    est_alpha = np.asarray(im, dtype=np.float32)[..., 3] / 255.0
                est_mae = float(np.mean(np.abs(est_alpha[band] - true_alpha[band])))
                self.assertLess(est_mae, rough_mae * 0.45,
                                f"{method} did not substantially improve rough mask MAE ({est_mae:.4f} vs {rough_mae:.4f})")
                if method in ("balanced", "detailed"):
                    self.assertLess(est_mae, 0.04, f"{method} alpha MAE too high: {est_mae:.4f}")

    def test_defringe_removes_background_colour_spill(self):
        photo, rough, true_alpha, fg, _ = _synthetic_scene(
            size=(120, 120), fg_color=(225, 35, 30), bg_color=(20, 225, 35), blur=4.0
        )
        photo_path = os.path.join(self.tmp, "photo.png")
        mask_path = os.path.join(self.tmp, "rough.png")
        photo.save(photo_path)
        rough.save(mask_path)

        raw_reply = self.invoke(photo_path, mask_path, {"method": "balanced", "edge_width": 18, "defringe": 0.0})
        clean_reply = self.invoke(photo_path, mask_path, {"method": "balanced", "edge_width": 18, "defringe": 1.0})

        with Image.open(raw_reply["result"]["outputs"]["image"]["path"]) as raw_im, \
             Image.open(clean_reply["result"]["outputs"]["image"]["path"]) as clean_im:
            raw_arr = np.asarray(raw_im, dtype=np.float32) / 255.0
            clean_arr = np.asarray(clean_im, dtype=np.float32) / 255.0

        mid_band = (true_alpha > 0.25) & (true_alpha < 0.75)
        # Green channel in the semi-transparent edge should drop dramatically when defringed.
        raw_green = float(raw_arr[..., 1][mid_band].mean())
        clean_green = float(clean_arr[..., 1][mid_band].mean())
        self.assertGreater(raw_green, 0.35)
        self.assertLess(clean_green, 0.22)
        self.assertLess(clean_green, raw_green * 0.55)

        # Definite opaque foreground interior stays untouched.
        interior = (true_alpha > 0.999) & (clean_arr[..., 3] >= 0.999)
        self.assertTrue(interior.any())
        self.assertLess(float(np.max(np.abs(clean_arr[..., :3][interior] - raw_arr[..., :3][interior]))), 1e-5)

        # Compositing onto a dark navy backdrop should stay much closer to ground truth when defringed.
        navy = np.array([0.05, 0.08, 0.22], dtype=np.float32)
        gt_comp = true_alpha[..., None] * fg + (1.0 - true_alpha[..., None]) * navy
        raw_comp = raw_arr[..., 3:4] * raw_arr[..., :3] + (1.0 - raw_arr[..., 3:4]) * navy
        clean_comp = clean_arr[..., 3:4] * clean_arr[..., :3] + (1.0 - clean_arr[..., 3:4]) * navy
        self.assertLess(
            float(np.mean(np.abs(clean_comp[mid_band] - gt_comp[mid_band]))),
            float(np.mean(np.abs(raw_comp[mid_band] - gt_comp[mid_band]))) * 0.55,
        )

    def test_rgba_cutout_without_mask_and_rgba_mask_input(self):
        photo, rough, true_alpha, _, _ = _synthetic_scene()
        # 1. Soft RGBA cutout directly (without --mask): refines edge and strips green spill
        # without reading hidden RGB under alpha == 0.
        soft_alpha = Image.fromarray(np.clip(np.round(true_alpha * 255.0), 0, 255).astype(np.uint8), mode="L")
        cutout = photo.copy()
        cutout.putalpha(soft_alpha)
        cutout_path = os.path.join(self.tmp, "cutout.png")
        cutout.save(cutout_path)

        reply = self.invoke(cutout_path, settings={"edge_width": 12, "defringe": 1.0})
        self.assertIn("result", reply, reply)
        with Image.open(reply["result"]["outputs"]["image"]["path"]) as out_im:
            out_arr = np.asarray(out_im, dtype=np.float32) / 255.0
        band = (true_alpha > 0.05) & (true_alpha < 0.95)
        self.assertLess(float(np.mean(np.abs(out_arr[..., 3][band] - true_alpha[band]))), 0.08)
        self.assertTrue(np.all(out_arr[..., 3][true_alpha <= 0.0] == 0.0))

        # 2. RGB photo + RGBA cutout passed as --mask (even with dark RGB, alpha is used).
        photo_path = os.path.join(self.tmp, "photo.png")
        photo.save(photo_path)
        dark_rgba_mask = Image.new("RGBA", photo.size, (5, 5, 5, 0))
        dark_rgba_mask.putalpha(rough)
        dark_mask_path = os.path.join(self.tmp, "rgba_mask.png")
        dark_rgba_mask.save(dark_mask_path)

        reply2 = self.invoke(photo_path, dark_mask_path, {"edge_width": 18})
        self.assertIn("result", reply2, reply2)
        with Image.open(reply2["result"]["outputs"]["image"]["path"]) as out2:
            est2 = np.asarray(out2, dtype=np.float32)[..., 3] / 255.0
        self.assertLess(float(np.mean(np.abs(est2[band] - true_alpha[band]))), 0.04)

        # 3. Opaque RGB image without --mask fails with a clear message.
        err = self.invoke(photo_path)
        self.assertIn("error", err)
        self.assertIn("mask", err["error"]["message"].lower())

    def test_rgba_mask_uses_alpha_channel_even_when_fully_opaque(self):
        # A solid black RGBA mask with alpha 255 must stay fully opaque (uses alpha, not brightness),
        # while a solid black RGB mask with no alpha channel uses brightness and becomes transparent.
        photo_path = os.path.join(self.tmp, "subject.png")
        Image.new("RGB", (64, 64), (200, 80, 60)).save(photo_path)

        black_rgba = os.path.join(self.tmp, "black_opaque_rgba.png")
        Image.new("RGBA", (64, 64), (0, 0, 0, 255)).save(black_rgba)
        rgba_reply = self.invoke(photo_path, black_rgba)
        self.assertIn("result", rgba_reply, rgba_reply)
        with Image.open(rgba_reply["result"]["outputs"]["image"]["path"]) as out_im:
            rgba_alpha = np.asarray(out_im)[..., 3]
        self.assertEqual(int(rgba_alpha.min()), 255)
        self.assertEqual(int(rgba_alpha.max()), 255)

        black_rgb = os.path.join(self.tmp, "black_rgb.png")
        Image.new("RGB", (64, 64), (0, 0, 0)).save(black_rgb)
        rgb_reply = self.invoke(photo_path, black_rgb)
        self.assertIn("result", rgb_reply, rgb_reply)
        with Image.open(rgb_reply["result"]["outputs"]["image"]["path"]) as out_im:
            rgb_alpha = np.asarray(out_im)[..., 3]
        self.assertEqual(int(rgb_alpha.min()), 0)
        self.assertEqual(int(rgb_alpha.max()), 0)

    def test_soft_ramp_cutout_stays_soft_across_all_methods(self):
        # 80x80 cutout with an edge ramping from alpha 25 to 255 (both with and without alpha == 0 outside)
        # must keep a smooth semi-transparent transition rather than turning the edge opaque.
        h, w = 80, 80
        ramp = np.linspace(25, 255, 16).round().astype(np.uint8)

        # Case 1: transparent outside (alpha == 0), soft 25..255 edge, opaque interior, uniform RGB.
        arr_with_zero = np.zeros((h, w, 4), dtype=np.uint8)
        arr_with_zero[:, 10:, :3] = (205, 50, 50)
        arr_with_zero[:, 10:26, 3] = ramp[None, :]
        arr_with_zero[:, 26:, 3] = 255
        p_zero = os.path.join(self.tmp, "ramp_zero.png")
        Image.fromarray(arr_with_zero, mode="RGBA").save(p_zero)

        # Case 2: no alpha == 0 pixels at all; alpha ramps from 25 at left edge to 255 inside.
        arr_no_zero = np.zeros((h, w, 4), dtype=np.uint8)
        arr_no_zero[..., :3] = (205, 50, 50)
        arr_no_zero[:, :16, 3] = ramp[None, :]
        arr_no_zero[:, 16:, 3] = 255
        p_no_zero = os.path.join(self.tmp, "ramp_no_zero.png")
        Image.fromarray(arr_no_zero, mode="RGBA").save(p_no_zero)

        for method in ("balanced", "detailed", "fast"):
            with self.subTest(case="with_zero", method=method):
                reply = self.invoke(p_zero, settings={"method": method, "edge_width": 10})
                self.assertIn("result", reply, reply)
                with Image.open(reply["result"]["outputs"]["image"]["path"]) as out_im:
                    out_a = np.asarray(out_im)[..., 3]
                # Fully transparent region outside stays transparent.
                self.assertEqual(int(out_a[:, :10].max()), 0)
                # Ramp stays genuinely semi-transparent (not turned opaque) and rises toward the interior.
                edge_row = out_a[40, 10:26]
                self.assertLess(int(edge_row[0]), 90, f"{method} turned start of ramp opaque: {edge_row.tolist()}")
                self.assertLess(int(edge_row[6]), 200, f"{method} turned middle of ramp opaque: {edge_row.tolist()}")
                self.assertGreater(int(edge_row[-1]), int(edge_row[0]) + 80)
                self.assertEqual(int(out_a[40, 60]), 255)

            with self.subTest(case="no_zero", method=method):
                reply = self.invoke(p_no_zero, settings={"method": method, "edge_width": 10})
                self.assertIn("result", reply, reply)
                with Image.open(reply["result"]["outputs"]["image"]["path"]) as out_im:
                    out_a = np.asarray(out_im)[..., 3]
                edge_row = out_a[40, :16]
                self.assertGreaterEqual(int(edge_row[0]), 15, f"{method} zeroed out alpha=25 edge: {edge_row.tolist()}")
                self.assertLess(int(edge_row[0]), 90, f"{method} turned alpha=25 edge opaque: {edge_row.tolist()}")
                self.assertLess(int(edge_row[6]), 200, f"{method} turned mid ramp opaque: {edge_row.tolist()}")
                self.assertEqual(int(out_a[40, 60]), 255)

    def test_hidden_rgb_under_transparent_pixels_never_changes_result(self):
        # Changing only the RGB stored under alpha == 0 pixels must not change output alpha or visible RGB.
        h, w = 80, 80
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[:, 10:26] = np.linspace(25.0 / 255.0, 1.0, 16)
        alpha[:, 26:] = 1.0
        fg_col = np.array([210.0, 45.0, 40.0], dtype=np.float32)
        bg_col = np.array([30.0, 210.0, 45.0], dtype=np.float32)
        blended = np.clip(np.round(alpha[..., None] * fg_col + (1.0 - alpha[..., None]) * bg_col), 0, 255).astype(np.uint8)
        alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)

        variants = {}
        for label, hidden_rgb in (("black", (0, 0, 0)), ("white", (255, 255, 255)), ("cyan", (20, 220, 240))):
            arr = np.dstack([blended.copy(), alpha_u8])
            arr[alpha_u8 == 0, :3] = hidden_rgb
            p = os.path.join(self.tmp, f"hidden_{label}.png")
            Image.fromarray(arr, mode="RGBA").save(p)
            variants[label] = p

        for method in ("balanced", "detailed", "fast"):
            with self.subTest(method=method):
                outputs = {}
                for label, path in variants.items():
                    reply = self.invoke(path, settings={"method": method, "edge_width": 10})
                    self.assertIn("result", reply, reply)
                    with Image.open(reply["result"]["outputs"]["image"]["path"]) as out_im:
                        outputs[label] = np.asarray(out_im)
                ref = outputs["black"]
                for label in ("white", "cyan"):
                    self.assertTrue(
                        np.array_equal(outputs[label][..., 3], ref[..., 3]),
                        f"{method}: hidden RGB ({label}) changed output alpha",
                    )
                    visible = ref[..., 3] > 0
                    self.assertTrue(
                        np.array_equal(outputs[label][..., :3][visible], ref[..., :3][visible]),
                        f"{method}: hidden RGB ({label}) changed visible RGB",
                    )

    def test_explicit_trimap_and_mismatched_mask_size(self):
        photo, _, true_alpha, _, _ = _synthetic_scene(size=(100, 100))
        photo_path = os.path.join(self.tmp, "photo.png")
        photo.save(photo_path)

        # Explicit 3-level trimap at half size (50x50).
        trimap = np.full(true_alpha.shape, 128, dtype=np.uint8)
        trimap[true_alpha >= 0.98] = 255
        trimap[true_alpha <= 0.02] = 0
        small_trimap = Image.fromarray(trimap, mode="L").resize((50, 50), Image.Resampling.NEAREST)
        trimap_path = os.path.join(self.tmp, "trimap.png")
        small_trimap.save(trimap_path)

        reply = self.invoke(photo_path, trimap_path, {"edge_width": 6})
        self.assertIn("result", reply, reply)
        with Image.open(reply["result"]["outputs"]["image"]["path"]) as out:
            self.assertEqual(out.size, (100, 100))
            est = np.asarray(out, dtype=np.float32)[..., 3] / 255.0
        band = (true_alpha > 0.05) & (true_alpha < 0.95)
        self.assertLess(float(np.mean(np.abs(est[band] - true_alpha[band]))), 0.08)

    def test_tightness_and_feather_controls(self):
        photo, rough, true_alpha, _, _ = _synthetic_scene()
        photo_path = os.path.join(self.tmp, "photo.png")
        mask_path = os.path.join(self.tmp, "rough.png")
        photo.save(photo_path)
        rough.save(mask_path)

        band = (true_alpha > 0.05) & (true_alpha < 0.95)
        means = {}
        for key, val in (("tight", -0.7), ("neutral", 0.0), ("loose", 0.7)):
            reply = self.invoke(photo_path, mask_path, {"tightness": val, "edge_width": 10})
            self.assertIn("result", reply, reply)
            with Image.open(reply["result"]["outputs"]["image"]["path"]) as im:
                means[key] = float((np.asarray(im, dtype=np.float32)[..., 3] / 255.0)[band].mean())
        self.assertLess(means["tight"], means["neutral"])
        self.assertGreater(means["loose"], means["neutral"])

        feathered = self.invoke(photo_path, mask_path, {"feather": 3.0, "edge_width": 10})
        self.assertIn("result", feathered, feathered)
        with Image.open(feathered["result"]["outputs"]["image"]["path"]) as im:
            f_alpha = np.asarray(im, dtype=np.float32)[..., 3] / 255.0
        # Feathering should widen the semi-transparent transition zone.
        neutral_reply = self.invoke(photo_path, mask_path, {"feather": 0.0, "edge_width": 10})
        with Image.open(neutral_reply["result"]["outputs"]["image"]["path"]) as im:
            n_alpha = np.asarray(im, dtype=np.float32)[..., 3] / 255.0
        self.assertGreater(
            int(np.count_nonzero((f_alpha > 0.05) & (f_alpha < 0.95))),
            int(np.count_nonzero((n_alpha > 0.05) & (n_alpha < 0.95))),
        )

    def test_edge_cases_and_metadata_preservation(self):
        # 1. All-transparent and all-opaque RGBA cutouts.
        for name, a_val in (("empty", 0), ("full", 255)):
            with self.subTest(case=name):
                p = os.path.join(self.tmp, f"{name}.png")
                Image.new("RGBA", (32, 32), (100, 150, 200, a_val)).save(p)
                reply = self.invoke(p)
                self.assertIn("result", reply, reply)
                self.assertFalse(reply["result"]["outputs"]["image"]["props"]["changed"])
                with Image.open(reply["result"]["outputs"]["image"]["path"]) as out:
                    arr = np.asarray(out)
                    self.assertTrue(np.all(arr[..., 3] == a_val))

        # 2. Tiny 2x2 image does not crash.
        tiny = os.path.join(self.tmp, "tiny.png")
        arr = np.array([[[255, 0, 0, 255], [0, 255, 0, 0]], [[255, 0, 0, 128], [0, 255, 0, 0]]], dtype=np.uint8)
        Image.fromarray(arr, mode="RGBA").save(tiny)
        self.assertIn("result", self.invoke(tiny))

        # 3. Constant-colour image does not produce singular matrix or NaNs.
        flat = os.path.join(self.tmp, "flat.png")
        flat_arr = np.full((32, 32, 4), 120, dtype=np.uint8)
        flat_arr[:, :16, 3] = 255
        flat_arr[:, 16:, 3] = 0
        Image.fromarray(flat_arr, mode="RGBA").save(flat)
        reply = self.invoke(flat, settings={"edge_width": 4})
        self.assertIn("result", reply, reply)

        # 4. Preserves ICC profile, print DPI, and EXIF orientation.
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        photo, rough, _, _, _ = _synthetic_scene(size=(80, 60))
        cutout = photo.copy()
        cutout.putalpha(rough)
        meta_path = os.path.join(self.tmp, "meta.png")
        cutout.save(meta_path, icc_profile=icc, dpi=(300, 300), exif=exif)

        meta_reply = self.invoke(meta_path, settings={"method": "fast", "edge_width": 6})
        self.assertIn("result", meta_reply, meta_reply)
        with Image.open(meta_reply["result"]["outputs"]["image"]["path"]) as out:
            self.assertEqual(out.size, (60, 80))  # rotated upright from 80x60
            self.assertEqual(out.info.get("icc_profile"), icc)
            dpi = out.info.get("dpi")
            self.assertIsNotNone(dpi)
            self.assertAlmostEqual(dpi[0], 300.0, delta=0.5)
            self.assertAlmostEqual(dpi[1], 300.0, delta=0.5)

    def test_large_unknown_band_uses_iterative_solver(self):
        # > 20,000 unknown pixels exercises the preconditioned CG branch cleanly.
        photo, rough, true_alpha, _, _ = _synthetic_scene(size=(260, 260), blur=5.0)
        photo_path = os.path.join(self.tmp, "big.png")
        mask_path = os.path.join(self.tmp, "big_mask.png")
        photo.save(photo_path)
        rough.save(mask_path)

        reply = self.invoke(photo_path, mask_path, {"method": "balanced", "edge_width": 25})
        self.assertIn("result", reply, reply)
        props = reply["result"]["outputs"]["image"]["props"]
        self.assertGreater(props["unknown_pixels"], 20000)
        with Image.open(reply["result"]["outputs"]["image"]["path"]) as out:
            est = np.asarray(out, dtype=np.float32)[..., 3] / 255.0
        band = (true_alpha > 0.05) & (true_alpha < 0.95)
        self.assertLess(float(np.mean(np.abs(est[band] - true_alpha[band]))), 0.07)

    def test_deterministic_and_conformance_fixture(self):
        r1 = self.invoke(IMG, IMG, {"method": "balanced", "edge_width": 8})
        r2 = self.invoke(IMG, IMG, {"method": "balanced", "edge_width": 8})
        self.assertIn("result", r1, r1)
        self.assertIn("result", r2, r2)
        with open(r1["result"]["outputs"]["image"]["path"], "rb") as f1, \
             open(r2["result"]["outputs"]["image"]["path"], "rb") as f2:
            self.assertEqual(f1.read(), f2.read())


if __name__ == "__main__":
    unittest.main()
