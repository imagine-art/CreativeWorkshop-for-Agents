"""Tests for image.filter.dither in the pillow provider."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class DitherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.grad = os.path.join(self.tmp, "grad.png")
        img = Image.new("RGB", (64, 48))
        px = img.load()
        for y in range(48):
            for x in range(64):
                px[x, y] = (int(x * 255 / 63), int(y * 255 / 47), 128)
        img.save(self.grad)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, settings, path=None):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "image.filter.dither@1",
                "settings": settings,
                "inputs": {"image": {"path": path or self.grad, "format": "png"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_all_methods_produce_exact_palette_colors(self):
        for method in ("floyd-steinberg", "atkinson", "sierra-lite", "bayer-4x4", "bayer-8x8"):
            with self.subTest(method=method):
                resp = self.invoke({"method": method, "palette": "monochrome"})
                out = resp["result"]["outputs"]["image"]
                with Image.open(out["path"]) as im:
                    self.assertEqual(im.size, (64, 48))
                    colors = set(im.convert("RGB").get_flattened_data())
                    self.assertTrue(colors.issubset({(0, 0, 0), (255, 255, 255)}))
                    self.assertEqual(len(colors), 2)

    def test_custom_palette_and_scale_preserve_dimensions(self):
        resp = self.invoke({
            "method": "bayer-4x4",
            "palette": "custom",
            "colors": "#102030, #e0c080, #c03020",
            "scale": 2,
        })
        out = resp["result"]["outputs"]["image"]
        with Image.open(out["path"]) as im:
            self.assertEqual(im.size, (64, 48))
            allowed = {(16, 32, 48), (224, 192, 128), (192, 48, 32)}
            self.assertTrue(set(im.convert("RGB").get_flattened_data()).issubset(allowed))

    def test_preserves_alpha_channel(self):
        rgba_path = os.path.join(self.tmp, "rgba.png")
        img = Image.new("RGBA", (32, 32), (180, 90, 40, 120))
        img.save(rgba_path)
        resp = self.invoke({"method": "floyd-steinberg", "palette": "eink-3"}, path=rgba_path)
        out = resp["result"]["outputs"]["image"]
        with Image.open(out["path"]) as im:
            self.assertEqual(im.mode, "RGBA")
            self.assertEqual(im.getpixel((5, 5))[3], 120)

    def pixels(self, image, settings):
        path = os.path.join(self.tmp, "case.png")
        image.save(path)
        out = self.invoke(settings, path=path)["result"]["outputs"]["image"]
        with Image.open(out["path"]) as im:
            return im.copy()

    def test_hidden_colours_never_change_visible_dots(self):
        for method in ("floyd-steinberg", "atkinson", "sierra-lite", "bayer-4x4", "bayer-8x8"):
            for scale in (1, 2, 3):
                with self.subTest(method=method, scale=scale):
                    results = []
                    for hidden in ((0, 0, 0), (115, 115, 115), (255, 0, 90)):
                        img = Image.new("RGBA", (23, 17), (121, 121, 121, 255))
                        for y in range(17):
                            for x in range(23):
                                if (x * 7 + y * 5) % 11 < 4 or 8 <= x < 12:
                                    img.putpixel((x, y), hidden + (0,))
                        results.append(self.pixels(img, {"method": method, "scale": scale}).tobytes())
                    self.assertEqual(results[0], results[1])
                    self.assertEqual(results[0], results[2])

    def test_transparent_neighbour_does_not_flip_a_visible_pixel(self):
        for method in ("floyd-steinberg", "atkinson", "sierra-lite"):
            for hidden in (0, 115):
                with self.subTest(method=method, hidden=hidden):
                    img = Image.new("RGBA", (2, 1), (121, 121, 121, 255))
                    img.putpixel((0, 0), (hidden, hidden, hidden, 0))
                    self.assertEqual(self.pixels(img, {"method": method}).getpixel((1, 0)), (0, 0, 0, 255))

    def test_strong_dither_stays_even_down_a_flat_colour(self):
        for method in ("floyd-steinberg", "atkinson", "sierra-lite"):
            for colour, expected in (((255, 0, 0), 1 / 3), ((40, 40, 40), 40 / 255), ((215, 215, 215), 215 / 255)):
                with self.subTest(method=method, colour=colour):
                    img = Image.new("RGB", (32, 400), colour)
                    out = self.pixels(img, {"method": method, "strength": 1.5}).convert("L")
                    for top in range(0, 400, 80):
                        band = out.crop((0, top, 32, top + 80)).tobytes()
                        self.assertAlmostEqual(sum(band) / 255 / len(band), expected, delta=0.05)

    def test_rejects_invalid_settings(self):
        for bad in (
            {"method": "invalid"},
            {"palette": "custom", "colors": "#000000"},
            {"palette": "custom", "colors": "#000000, not-a-hex"},
            {"strength": 2.0},
            {"scale": 12},
        ):
            with self.subTest(bad=bad):
                resp = self.invoke(bad)
                self.assertIn("error", resp)


if __name__ == "__main__":
    unittest.main()
