"""Tests for image.effects.relight. Scenes are drawn here so the shape is known."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SOURCE)
import relight  # noqa: E402


def ask(path, out, **settings):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "image.effects.relight@1",
        "inputs": {"image": {"path": path}},
        "settings": settings,
        "output_dir": out,
    }}
    return json.loads(subprocess.run(
        [sys.executable, "-I", os.path.join(SOURCE, "adapter.py")],
        text=True, check=True, input=json.dumps(request) + "\n", capture_output=True,
    ).stdout)


def save_rgb(path, rgb, alpha=None):
    if alpha is None:
        Image.fromarray(rgb, "RGB").save(path)
    else:
        Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(path)


class Relight(unittest.TestCase):
    def test_the_lit_side_is_brighter_than_the_photo_and_the_far_side_darker(self):
        height, width = 120, 200
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        depth = np.clip(1 - ((xx - 100) ** 2 + (yy - 60) ** 2) / 3600, 0, 1).astype(np.float32)
        rgb = np.full((height, width, 3), 120, np.uint8)
        out, _, _ = relight.relight_arrays(rgb, depth, "0.1,0.4,1.0,#ffffff,1.3,0.3", 0.3, 0.4)
        self.assertGreater(float(out[50:70, 60:80].mean()), 125)
        self.assertLess(float(out[50:70, 130:150].mean()), 115)

    def test_a_large_smooth_surface_has_no_ripples(self):
        width, height = 1600, 1000
        ramp = np.tile(np.linspace(0.2, 0.9, width, dtype=np.float32), (height, 1))
        normals = relight.normals_from_depth(ramp, np.full((height, width, 3), 128, np.uint8))
        self.assertLess(float(normals[20:-20, 20:-20, 0].std()), 0.002)

    def test_sphere_bright_side_follows_the_light(self):
        rgb, depth, known, inside = relight.sphere_maps(96)
        left, _, normals = relight.relight_arrays(
            rgb, depth, "0.12,0.50,0.9,#FFFFFF,1.2,0.2", ambient=0.2, shadow=0.0)
        right, _, _ = relight.relight_arrays(
            rgb, depth, "0.88,0.50,0.9,#FFFFFF,1.2,0.2", ambient=0.2, shadow=0.0)
        left_side = left[inside][:, 0][np.where(inside)[1] < 40]
        # Compare mean brightness of the left and right halves of the sphere.
        ys, xs = np.where(inside)
        left_mean = left[ys[xs < 48], xs[xs < 48]].mean()
        right_mean = left[ys[xs > 48], xs[xs > 48]].mean()
        self.assertGreater(left_mean, right_mean + 4)
        left_mean_r = right[ys[xs < 48], xs[xs < 48]].mean()
        right_mean_r = right[ys[xs > 48], xs[xs > 48]].mean()
        self.assertGreater(right_mean_r, left_mean_r + 4)
        error = relight.shading_error(normals, known)
        self.assertLess(error, 35.0)
        self.assertGreater(error, 0.0)

    def test_identity_when_no_lights_and_full_ambient(self):
        rgb, depth, _, _ = relight.sphere_maps(64)
        out, _, _ = relight.relight_arrays(rgb, depth, "", ambient=1.0, shadow=0.0)
        np.testing.assert_array_equal(out, rgb)

    def test_zero_lamp_strength_matches_ambient_only(self):
        rgb, depth, _, inside = relight.sphere_maps(64)
        none, _, _ = relight.relight_arrays(rgb, depth, "", ambient=0.5, shadow=0.4)
        zero, _, _ = relight.relight_arrays(
            rgb, depth, "0.2,0.2,0.8,#FFFFFF,0,0.4", ambient=0.5, shadow=0.4)
        self.assertLessEqual(np.max(np.abs(none.astype(int) - zero.astype(int))), 1)

    def test_algorithm_is_not_identity(self):
        rgb, depth, _, inside = relight.sphere_maps(80)
        out, preview, _ = relight.relight_arrays(
            rgb, depth, "0.15,0.2,0.9,#FFEECC,1.3,0.3", ambient=0.25, shadow=0.5)
        self.assertGreater(np.mean(np.abs(out.astype(int) - rgb.astype(int))), 3)
        ys, xs = np.where(inside)
        self.assertGreater(preview[ys[xs < 40], xs[xs < 40]].mean(),
                           preview[ys[xs > 50], xs[xs > 50]].mean())

    def test_flat_depth_is_refused(self):
        depth = np.full((48, 48), 0.5, dtype=np.float32)
        with self.assertRaisesRegex(relight.Unsuitable, "too flat"):
            relight.refuse_if_flat(depth)
        nearly = np.linspace(1.0, 1.01, 48 * 48, dtype=np.float32).reshape(48, 48)
        with self.assertRaisesRegex(relight.Unsuitable, "too flat"):
            relight.refuse_if_flat(nearly)

    def test_more_than_eight_lights_are_refused(self):
        lamps = " ".join(f"0.{i},0.4" for i in range(1, 10))
        with self.assertRaisesRegex(relight.Unsuitable, "more than the limit"):
            relight.parse_lights(lamps)

    def test_zero_one_and_eight_lights_are_accepted(self):
        self.assertEqual(relight.parse_lights(""), [])
        self.assertEqual(len(relight.parse_lights("0.5,0.5")), 1)
        eight = " ".join(f"{0.1 * i:.1f},0.4,0.7" for i in range(1, 9))
        self.assertEqual(len(relight.parse_lights(eight)), 8)

    def test_bad_lamp_text_is_refused(self):
        for text in ("here", "0.2", "2,0.2", "0.2,0.2,9", "0.2,0.2,0.7,#12", "0.2,0.2,0.7,#FFFFFF,3"):
            with self.subTest(text=text), self.assertRaises(relight.Invalid):
                relight.parse_lights(text)

    def test_tiny_and_huge_sizes_are_refused_before_work(self):
        with self.assertRaisesRegex(relight.Unsuitable, "smaller"):
            relight.check_size(8, 8)
        with self.assertRaisesRegex(relight.Unsuitable, "pixel limit"):
            relight.check_size(5000, 4000)
        with self.assertRaisesRegex(relight.Unsuitable, "side limit"):
            relight.check_size(9000, 20)
        relight.check_size(16, 16)
        relight.check_size(320, 900)

    def test_shadow_falls_away_from_the_light(self):
        rgb, depth, _, inside = relight.sphere_maps(80)
        # A nearer bump on the left of a farther floor.
        depth = depth.copy()
        depth[50:70, 10:30] = 0.95
        lit = relight.soft_shadow(depth, {"x": 0.15, "y": 0.75, "z": 1.2, "softness": 0.1}, 0.1)
        self.assertLess(float(lit[60, 40]), float(lit[60, 18]) + 0.05)

    def test_keep_colors_holds_hue_better_than_tint(self):
        rgb, depth, _, inside = relight.sphere_maps(64)
        rgb = rgb.copy()
        rgb[inside] = (180, 40, 40)
        kept, _, _ = relight.relight_arrays(
            rgb, depth, "0.2,0.3,0.8,#2244FF,1.4,0.2", ambient=0.3, keep_colors=True)
        tinted, _, _ = relight.relight_arrays(
            rgb, depth, "0.2,0.3,0.8,#2244FF,1.4,0.2", ambient=0.3, keep_colors=False)
        kept_ratio = kept[inside][:, 0].mean() / max(kept[inside][:, 2].mean(), 1)
        tint_ratio = tinted[inside][:, 0].mean() / max(tinted[inside][:, 2].mean(), 1)
        self.assertGreater(kept_ratio, tint_ratio)

    def test_file_round_trip_exif_alpha_unicode_and_refusals(self):
        with tempfile.TemporaryDirectory() as folder:
            rgb, _, _, _ = relight.sphere_maps(72)
            plain = os.path.join(folder, "sphere.png")
            save_rgb(plain, rgb)
            out = os.path.join(folder, "out")
            os.mkdir(out)
            reply = ask(plain, out, lights="0.2,0.25,0.8,#FFFFFF,1,0.3", ambient=0.3)
            self.assertIn("result", reply, reply)
            outputs = reply["result"]["outputs"]
            self.assertTrue(os.path.isfile(outputs["image"]["path"]))
            self.assertTrue(os.path.isfile(outputs["preview"]["path"]))
            self.assertIn("shading_error", outputs["image"]["props"])
            with Image.open(outputs["image"]["path"]) as image:
                self.assertEqual(image.size, (72, 72))

            # Same run twice is identical.
            out2 = os.path.join(folder, "out2")
            os.mkdir(out2)
            reply2 = ask(plain, out2, lights="0.2,0.25,0.8,#FFFFFF,1,0.3", ambient=0.3)
            with Image.open(outputs["image"]["path"]) as a, Image.open(reply2["result"]["outputs"]["image"]["path"]) as b:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

            # No lights and ambient 1 returns the same pixels.
            ident = os.path.join(folder, "ident")
            os.mkdir(ident)
            same = ask(plain, ident, lights="", ambient=1)
            with Image.open(plain) as src, Image.open(same["result"]["outputs"]["image"]["path"]) as dst:
                np.testing.assert_array_equal(np.asarray(src.convert("RGB")), np.asarray(dst.convert("RGB")))

            # EXIF orientation 6: stored 80x40, displayed 40x80.
            rotated = os.path.join(folder, "turned.jpg")
            exif = Image.Exif()
            exif[0x0112] = 6
            Image.fromarray(np.repeat(rgb[:40, :80], 1, axis=0)[:40, :80], "RGB").resize((80, 40)).save(rotated, exif=exif)
            turned_out = os.path.join(folder, "turned")
            os.mkdir(turned_out)
            turned = ask(rotated, turned_out, lights="", ambient=1)
            with Image.open(turned["result"]["outputs"]["image"]["path"]) as image:
                self.assertEqual(image.size, (40, 80))

            # Transparency stays, and clear pixels do not become black holes in alpha.
            alpha = np.zeros((72, 72), dtype=np.uint8)
            alpha[10:62, 10:62] = 255
            alpha[0:8, :] = 0
            cut = os.path.join(folder, "cut out.png")
            save_rgb(cut, rgb, alpha)
            cut_out = os.path.join(folder, "cut")
            os.mkdir(cut_out)
            cut_reply = ask(cut, cut_out, lights="0.3,0.3", ambient=0.4)
            with Image.open(cut_reply["result"]["outputs"]["image"]["path"]) as image:
                arr = np.asarray(image)
                self.assertEqual(image.mode, "RGBA")
                self.assertEqual(int(arr[0, 0, 3]), 0)
                self.assertGreater(int(arr[36, 36, 3]), 250)

            # Spaces and non-English letters in the path.
            odd = os.path.join(folder, "фото sphere.png")
            save_rgb(odd, rgb)
            odd_out = os.path.join(folder, "out odd")
            os.mkdir(odd_out)
            odd_reply = ask(odd, odd_out, lights="", ambient=1)
            self.assertIn("result", odd_reply, odd_reply)

            # Portrait input.
            portrait = os.path.join(folder, "tall.png")
            tall = np.repeat(rgb, 2, axis=0)
            save_rgb(portrait, tall)
            tall_out = os.path.join(folder, "tall")
            os.mkdir(tall_out)
            tall_reply = ask(portrait, tall_out, lights="", ambient=1)
            with Image.open(tall_reply["result"]["outputs"]["image"]["path"]) as image:
                self.assertEqual(image.size, (72, 144))

            # Flat colour is refused by the real depth path.
            flat = os.path.join(folder, "flat.png")
            Image.new("RGB", (64, 64), (120, 120, 120)).save(flat)
            flat_out = os.path.join(folder, "flat")
            os.mkdir(flat_out)
            refused = ask(flat, flat_out)
            self.assertEqual(refused["error"]["data"]["code"], "input.unsuitable")

            # Too many lamps.
            many = os.path.join(folder, "many")
            os.mkdir(many)
            lamps = " ".join(["0.5,0.5"] * 9)
            too_many = ask(plain, many, lights=lamps)
            self.assertEqual(too_many["error"]["data"]["code"], "input.unsuitable")

            # Broken file.
            bad = os.path.join(folder, "bad.png")
            with open(bad, "wb") as handle:
                handle.write(b"not a picture")
            bad_out = os.path.join(folder, "bad")
            os.mkdir(bad_out)
            broken = ask(bad, bad_out)
            self.assertIn("error", broken)

    def test_real_depth_relights_landscape_fixture(self):
        fixture = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image", "landscape.png")
        with tempfile.TemporaryDirectory() as folder:
            reply = ask(fixture, folder, lights="0.2,0.2,0.8,#FFF1D6,1,0.4", ambient=0.4)
            self.assertIn("result", reply, reply)
            with Image.open(reply["result"]["outputs"]["image"]["path"]) as image:
                self.assertEqual(image.size, (480, 320))
                changed = np.asarray(image.convert("RGB"))
            with Image.open(fixture) as src:
                original = np.asarray(src.convert("RGB"))
            self.assertGreater(np.mean(np.abs(changed.astype(int) - original.astype(int))), 1.0)


if __name__ == "__main__":
    unittest.main()
