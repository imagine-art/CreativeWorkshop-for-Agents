"""Tests for image.convert.pixel-art inside the Pillow provider environment."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import ExifTags, Image, ImageCms, ImageDraw

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class PixelArtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        cls._id = 0

    @classmethod
    def tearDownClass(cls):
        cls.proc.communicate()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_pixel_art(self, path, settings=None):
        self.__class__._id += 1
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": self.__class__._id,
            "method": "invoke",
            "params": {
                "capability": "image.convert.pixel-art@1",
                "settings": settings or {},
                "inputs": {"image": {"path": path, "format": "png"}},
                "output_dir": out_dir,
            },
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def _gradient_photo(self, size=(96, 64)):
        w, h = size
        im = Image.new("RGB", (w, h))
        px = [(int(x * 255 / max(1, w - 1)), int(y * 255 / max(1, h - 1)), 120)
              for y in range(h) for x in range(w)]
        im.putdata(px)
        p = os.path.join(self.tmp, "grad.png")
        im.save(p)
        return p

    def test_partly_covered_sprite_cell_keeps_the_ink_colour(self):
        image = Image.new("RGBA", (60, 60), (110, 60, 30, 255))
        image.paste((0, 0, 255, 0), (0, 0, 2, 60))
        path = os.path.join(self.tmp, "edge.png")
        image.save(path)
        response = self.run_pixel_art(path, {"pixel_size": 6, "dither": "none"})
        with Image.open(response["result"]["outputs"]["image"]["path"]) as result:
            for x in (0, 9):
                pixel = result.convert("RGBA").getpixel((x, 0))
                self.assertEqual(pixel[3], 255)
                for channel, expected in zip(pixel[:3], (110, 60, 30)):
                    self.assertAlmostEqual(channel, expected, delta=1)

    def test_auto_palette_respects_color_limit_and_size_controls(self):
        photo = self._gradient_photo((96, 64))

        res_keep = self.run_pixel_art(photo, {"pixel_size": 8, "palette": "auto", "colors": 6, "dither": "none"})
        self.assertIn("result", res_keep, res_keep)
        with Image.open(res_keep["result"]["outputs"]["image"]["path"]) as im:
            self.assertEqual(im.size, (96, 64))
            self.assertLessEqual(len(set(im.get_flattened_data())), 6)

        res_native = self.run_pixel_art(photo, {"width": 24, "palette": "auto", "colors": 8, "keep_size": False})
        self.assertIn("result", res_native, res_native)
        with Image.open(res_native["result"]["outputs"]["image"]["path"]) as im:
            self.assertEqual(im.size, (24, 16))
            self.assertLessEqual(len(set(im.get_flattened_data())), 8)

    def test_named_retro_and_custom_palettes_use_only_declared_colors(self):
        photo = self._gradient_photo((64, 48))
        gameboy_set = {(15, 56, 15), (48, 98, 48), (139, 172, 15), (155, 188, 15)}

        for dither in ("none", "ordered", "floyd-steinberg"):
            with self.subTest(dither=dither):
                res = self.run_pixel_art(photo, {"palette": "gameboy", "pixel_size": 4, "dither": dither})
                self.assertIn("result", res, res)
                with Image.open(res["result"]["outputs"]["image"]["path"]) as im:
                    used = set(im.convert("RGB").get_flattened_data())
                self.assertTrue(used.issubset(gameboy_set), f"unexpected colors: {used - gameboy_set}")

        for preset in ("pico8", "nes", "c64", "cga", "sepia", "grayscale"):
            with self.subTest(preset=preset):
                res = self.run_pixel_art(photo, {"palette": preset, "pixel_size": 8})
                self.assertIn("result", res, res)

        res_custom = self.run_pixel_art(photo, {
            "palette": "custom",
            "custom_palette": "#112233, #ff8800, #fff",
            "pixel_size": 4,
            "dither": "ordered",
        })
        self.assertIn("result", res_custom, res_custom)
        with Image.open(res_custom["result"]["outputs"]["image"]["path"]) as im:
            used = set(im.convert("RGB").get_flattened_data())
        self.assertTrue(used.issubset({(17, 34, 51), (255, 136, 0), (255, 255, 255)}))

        bad = self.run_pixel_art(photo, {"palette": "custom", "custom_palette": "#112233"})
        self.assertIn("error", bad)
        bad_hex = self.run_pixel_art(photo, {"palette": "custom", "custom_palette": "#112233, notacolor"})
        self.assertIn("error", bad_hex)

    def test_sprite_outline_and_hidden_rgb_invariance(self):
        # Transparent sprite with different hidden RGB under alpha == 0 must produce identical output.
        outputs = {}
        for name, hidden in (("black", (0, 0, 0, 0)), ("magenta", (255, 0, 255, 0))):
            im = Image.new("RGBA", (64, 64), hidden)
            ImageDraw.Draw(im).ellipse((16, 16, 48, 48), fill=(220, 60, 40, 255))
            p = os.path.join(self.tmp, f"sprite_{name}.png")
            im.save(p)
            res = self.run_pixel_art(p, {
                "width": 16, "palette": "pico8", "dither": "floyd-steinberg",
                "outline": "black", "keep_size": False,
            })
            self.assertIn("result", res, res)
            with Image.open(res["result"]["outputs"]["image"]["path"]) as out_im:
                outputs[name] = out_im.convert("RGBA").copy()

        self.assertEqual(outputs["black"].tobytes(), outputs["magenta"].tobytes())
        # Crisp binary alpha and black outline pixels added around the opaque shape.
        alphas = set(outputs["black"].getchannel("A").get_flattened_data())
        self.assertEqual(alphas, {0, 255})
        rgb_on_opaque = [px[:3] for px in outputs["black"].get_flattened_data() if px[3] == 255]
        self.assertIn((0, 0, 0), rgb_on_opaque)

    def test_preserves_exif_orientation_icc_profile_and_determinism(self):
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        im = Image.new("RGB", (80, 48), (40, 120, 200))
        ImageDraw.Draw(im).rectangle((0, 0, 40, 48), fill=(220, 80, 40))
        p = os.path.join(self.tmp, "meta.png")
        im.save(p, icc_profile=icc, dpi=(150, 150), exif=exif)

        r1 = self.run_pixel_art(p, {"pixel_size": 4, "palette": "auto", "colors": 4})
        r2 = self.run_pixel_art(p, {"pixel_size": 4, "palette": "auto", "colors": 4})
        self.assertIn("result", r1, r1)
        p1 = r1["result"]["outputs"]["image"]["path"]
        p2 = r2["result"]["outputs"]["image"]["path"]
        with open(p1, "rb") as f1, open(p2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        with Image.open(p1) as out_im:
            self.assertEqual(out_im.size, (48, 80))
            self.assertEqual(out_im.info.get("icc_profile"), icc)


if __name__ == "__main__":
    unittest.main()
