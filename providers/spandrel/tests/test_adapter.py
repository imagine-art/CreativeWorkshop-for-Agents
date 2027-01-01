"""Runs inside the spandrel environment: python -I providers/spandrel/tests/test_adapter.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TEXT = os.path.join(ROOT, "conformance", "fixtures", "image", "text-sample.png")
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import adapter  # noqa: E402


def psnr(a, b):
    return 10 * np.log10(1 / np.mean((np.asarray(a, dtype=np.float64) / 255 - np.asarray(b, dtype=np.float64) / 255) ** 2))


class SpandrelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def upscale(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "image.enhance.upscale@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def save(self, name, image, **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        return path

    def test_describes_its_one_utility(self):
        reply = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(reply["bindings"], ["image.enhance.upscale@1"])

    def test_adds_detail_an_ordinary_resize_cannot(self):
        # Shrink a piece of text to a quarter, then bring it back: the AI must land much closer to the original.
        original = Image.open(TEXT).convert("RGB").crop((0, 0, 192, 120))
        small = self.save("small.png", original.resize((48, 30), Image.Resampling.BOX))
        result = self.upscale(small)["result"]["outputs"]["image"]
        self.assertEqual((result["props"]["width"], result["props"]["height"], result["format"]), (192, 120, "png"))
        with Image.open(result["path"]) as upscaled:
            ai = psnr(upscaled.convert("RGB"), original)
        plain = psnr(Image.open(small).resize((192, 120), Image.Resampling.LANCZOS), original)
        self.assertGreater(ai, plain + 3, f"AI {ai:.1f} dB, ordinary resize {plain:.1f} dB")

    def test_scale_two_and_three_give_exact_sizes(self):
        path = self.save("photo.png", Image.open(TEXT).convert("RGB").crop((0, 0, 30, 20)))
        for scale in (2, 3):
            with self.subTest(scale=scale):
                props = self.upscale(path, scale=scale)["result"]["outputs"]["image"]["props"]
                self.assertEqual((props["width"], props["height"], props["scale"]), (30 * scale, 20 * scale, scale))

    def test_a_phone_photo_with_a_second_picture_is_a_photo(self):
        photo = Image.open(TEXT).convert("RGB").crop((0, 0, 30, 20))
        path = self.save("phone.jpg", photo, format="MPO", save_all=True, append_images=[photo.resize((9, 6))])
        result = self.upscale(path, scale=2)["result"]["outputs"]["image"]
        with Image.open(result["path"]) as upscaled:
            self.assertEqual((upscaled.format, upscaled.size), ("JPEG", (60, 40)))
        stereo = self.save("stereo.jpg", photo, format="MPO", save_all=True, append_images=[photo.rotate(180)])
        self.assertIn("several views", self.upscale(stereo, scale=2)["error"]["message"])

    def test_tiles_join_without_seams(self):
        rng = np.random.default_rng(7)
        picture = np.asarray(Image.open(TEXT).convert("RGB").crop((0, 0, 96, 64)), dtype=np.float32) / 255
        picture = np.clip(picture + rng.normal(0, 0.02, picture.shape).astype(np.float32), 0, 1)
        whole = adapter._upscale(picture, tile=10_000)
        tiled = adapter._upscale(picture, tile=40, pad=24)   # 3 x 2 tiles
        self.assertEqual(tiled.shape, (256, 384, 3))
        self.assertLess(float(np.abs(tiled - whole).mean()) * 255, 1.0)

    def test_transparency_keys_become_alpha(self):
        for mode, key in (("RGB", (65, 123, 200)), ("L", 57)):
            with self.subTest(mode=mode):
                original = Image.new(mode, (6, 4), key)
                original.putpixel((0, 0), 0 if mode == "L" else (0, 0, 0))
                path = self.save(mode + ".png", original, transparency=key)
                with Image.open(path) as image:
                    _, alpha, output_mode = adapter._layers(image)
                self.assertEqual(output_mode, mode + "A")
                self.assertEqual(float(alpha[0, 0]), 1)
                self.assertEqual(float(alpha[1, 1]), 0)

    def test_sixteen_bit_overshoot_is_clipped(self):
        pixels = np.array([[[-0.02] * 3, [1.02] * 3]], dtype=np.float32)
        gray = adapter._assemble(pixels, None, "I;16")
        self.assertEqual(list(gray.get_flattened_data()), [0, 65535])

    def test_keeps_transparency(self):
        image = Image.new("RGBA", (24, 16), (200, 40, 40, 255))
        image.paste((0, 0, 0, 0), (0, 0, 12, 16))
        result = self.upscale(self.save("half.png", image), scale=2)["result"]["outputs"]["image"]
        with Image.open(result["path"]) as upscaled:
            self.assertEqual(upscaled.mode, "RGBA")
            alpha = np.asarray(upscaled.getchannel("A"))
        self.assertEqual(int(alpha[:, :20].max()), 0)
        self.assertEqual(int(alpha[:, 28:].min()), 255)

    def test_keeps_gray_and_16_bit_gray(self):
        gray = self.save("gray.png", Image.open(TEXT).convert("L").crop((0, 0, 20, 12)))
        deep = self.save("deep.png", Image.fromarray(np.tile(np.linspace(0, 65535, 20), (12, 1)).astype(np.uint16)))
        for path, mode in ((gray, "L"), (deep, "I;16")):
            with self.subTest(mode=mode):
                result = self.upscale(path, scale=2)["result"]["outputs"]["image"]
                with Image.open(result["path"]) as upscaled:
                    self.assertEqual((upscaled.mode, upscaled.size), (mode, (40, 24)))
                    if mode == "I;16":
                        self.assertGreater(int(np.asarray(upscaled).max()), 60000)

    def test_keeps_the_file_type_and_turns_by_the_camera_orientation(self):
        photo = Image.open(TEXT).convert("RGB").crop((0, 0, 20, 10))
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways; viewers turn it upright
        jpeg = self.save("photo.jpg", photo, exif=exif, quality=95)
        webp = self.save("photo.webp", photo, lossless=True)
        result = self.upscale(jpeg, scale=2)["result"]["outputs"]["image"]
        self.assertEqual((result["format"], result["props"]["width"], result["props"]["height"]), ("jpg", 20, 40))
        with Image.open(result["path"]) as upscaled:
            self.assertEqual(upscaled.format, "JPEG")
            self.assertNotEqual(upscaled.getexif().get(0x0112), 6)
        self.assertEqual(self.upscale(webp, scale=2)["result"]["outputs"]["image"]["format"], "webp")

    def test_rotated_uncompressed_gray_tiff_keeps_its_print_shape(self):
        gray = Image.fromarray(np.tile(np.linspace(0, 65535, 20), (12, 1)).astype(np.uint16))
        exif = Image.Exif()
        exif[274] = 6
        path = self.save("gray.tif", gray, exif=exif, dpi=(300, 150))
        with Image.open(self.upscale(path, scale=2)["result"]["outputs"]["image"]["path"]) as im:
            self.assertEqual(im.size, (24, 40))
            self.assertEqual([round(float(n)) for n in im.info["dpi"]], [150, 300])

    def test_keeps_the_print_resolution(self):
        photo = Image.open(TEXT).convert("RGB").crop((0, 0, 20, 10))
        for name in ("photo.jpg", "photo.png", "photo.tif"):
            path = self.save(name, photo, dpi=(300, 300))
            with Image.open(self.upscale(path, scale=2)["result"]["outputs"]["image"]["path"]) as upscaled:
                self.assertEqual([round(float(n)) for n in upscaled.info["dpi"]], [300, 300], name)

    def test_the_same_picture_gives_the_same_file(self):
        path = self.save("photo.png", Image.open(TEXT).convert("RGB").crop((40, 20, 72, 44)))
        files = []
        for _ in range(2):
            with open(self.upscale(path)["result"]["outputs"]["image"]["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])

    def test_refuses_animations_and_pictures_too_big_to_make(self):
        frames = [Image.new("RGB", (8, 8), colour) for colour in ("red", "blue")]
        gif = os.path.join(self.tmp, "anim.gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:])
        huge = self.save("huge.png", Image.new("L", (5000, 4000)))
        for path, words, hint in ((gif, "animation with 2 frames", "image.animated.extract-frames"),
                                  (huge, "20000x16000", "smaller scale")):
            with self.subTest(path=os.path.basename(path)):
                error = self.upscale(path)["error"]["data"]
                self.assertEqual(error["code"], "input.unsupported")
                self.assertIn(words, error["message"])
                self.assertIn(hint, error["fix"])


if __name__ == "__main__":
    unittest.main()
