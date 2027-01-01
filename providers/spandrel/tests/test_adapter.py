"""Runs inside the spandrel environment: python -I providers/spandrel/tests/test_adapter.py"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TEXT = os.path.join(ROOT, "conformance", "fixtures", "image", "text-sample.png")
LANDSCAPE = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")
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

    def clean(self, utility, path, **settings):
        reply = self.call({"method": "invoke", "params": {
            "capability": f"image.restore.{utility}@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
        return reply["result"]["outputs"]["image"] if "result" in reply else reply["error"]["data"]

    def upscale(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "image.enhance.upscale@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def save(self, name, image, **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        return path

    def test_describes_its_utilities(self):
        reply = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(reply["bindings"], ["image.enhance.upscale@1", "image.restore.compression-artifacts@1",
                                             "image.restore.denoise@1"])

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

    def test_removes_jpeg_blocks_and_finds_the_quality(self):
        original = Image.open(LANDSCAPE).convert("RGB")
        for quality in (10, 30):
            with self.subTest(quality=quality):
                path = self.save(f"q{quality}.jpg", original, quality=quality)
                result = self.clean("compression-artifacts", path)
                self.assertEqual((result["format"], result["props"]["width"], result["props"]["height"]),
                                 ("jpg", original.width, original.height))
                self.assertAlmostEqual(result["props"]["found_quality"], quality, delta=8)
                with Image.open(path) as before, Image.open(result["path"]) as after:
                    self.assertGreater(psnr(after, original), psnr(before, original) + 0.5)

    def test_a_chosen_strength_cleans_blocks_a_later_save_hides(self):
        original = Image.open(LANDSCAPE).convert("RGB")
        first = io.BytesIO()
        original.save(first, "JPEG", quality=12)
        box = (3, 5, original.width, original.height)     # cropping moves the blocks off the grid of the second save
        path = self.save("again.jpg", Image.open(first).crop(box), quality=92)
        scores = {}
        for strength in ("auto", "strong"):
            with Image.open(self.clean("compression-artifacts", path, strength=strength)["path"]) as after:
                scores[strength] = psnr(after, original.crop(box))
        self.assertGreater(scores["strong"], scores["auto"] + 0.3, scores)

    def test_an_even_background_does_not_hide_the_quality(self):
        photo = Image.open(LANDSCAPE).convert("RGB")
        picture = Image.new("RGB", (1280, 1024), (120, 150, 190))      # one detailed part among many even ones
        picture.paste(photo, (700, 600))
        for quality in (20, 80):
            jpeg = io.BytesIO()
            picture.save(jpeg, "JPEG", quality=quality)
            pixels = np.asarray(Image.open(jpeg).convert("RGB"), dtype=np.float32) / 255
            found = adapter._jpeg_quality(pixels, adapter._model(adapter.JPEG_MODEL, scale=1).model)
            self.assertAlmostEqual(found, quality, delta=10)

    def test_removes_noise_as_strongly_as_asked(self):
        original = Image.open(LANDSCAPE).convert("RGB")
        noise = np.random.default_rng(3).normal(0, 25, (original.height, original.width, 3))
        noisy = Image.fromarray(np.clip(np.asarray(original) + noise, 0, 255).astype(np.uint8))
        path = self.save("noisy.png", noisy)
        scores = []
        for strength in (0, 0.5, 1):
            with Image.open(self.clean("denoise", path, strength=strength)["path"]) as after:
                scores.append(psnr(after, original))
                if strength == 0:
                    self.assertEqual(after.tobytes(), noisy.tobytes())
        self.assertGreater(scores[1], scores[0] + 3, scores)
        self.assertGreater(scores[2], scores[1] + 3, scores)

    def test_no_strength_changes_nothing(self):
        rng = np.random.default_rng(5)
        grain = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
        for name, options in (("grain.jpg", {"quality": 84, "dpi": (300, 300)}), ("grain.png", {}), ("grain.webp", {"quality": 60})):
            with self.subTest(name), mock.patch.object(adapter, "_model", side_effect=AssertionError("not needed")):
                path, folder = self.save(name, grain, **options), tempfile.mkdtemp(dir=self.tmp)
                image = adapter.remove_noise({"inputs": {"image": {"path": path}}, "settings": {"strength": 0},
                                              "output_dir": folder})["outputs"]["image"]
                with open(path, "rb") as before, open(image["path"], "rb") as after:
                    self.assertEqual(before.read(), after.read())
                self.assertEqual((image["format"], image["props"]["width"]), (name.split(".")[1], 256))
        cut = os.path.join(self.tmp, "cut.jpg")
        with open(os.path.join(self.tmp, "grain.jpg"), "rb") as f, open(cut, "wb") as out:
            out.write(f.read(4000))
        self.assertEqual(self.clean("denoise", cut, strength=0)["code"], "provider.failed")     # still has to be a picture

    def test_cleaning_keeps_the_print_size(self):
        path = self.save("scan.jpg", Image.new("L", (24, 16), 90), dpi=(300, 300))
        for utility in ("compression-artifacts", "denoise"):
            with self.subTest(utility), Image.open(self.clean(utility, path)["path"]) as after:
                self.assertEqual(tuple(round(float(n)) for n in after.info["dpi"]), (300, 300))

    def test_cleaning_tiles_join_without_seams(self):
        rng = np.random.default_rng(7)
        picture = np.asarray(Image.open(TEXT).convert("RGB").crop((0, 0, 200, 136)), dtype=np.float32) / 255
        picture = np.clip(picture + rng.normal(0, 0.05, picture.shape).astype(np.float32), 0, 1)
        net, quality = adapter._model(adapter.JPEG_MODEL, scale=1).model, adapter.torch.tensor([[0.7]])
        for name, model in (("jpeg", lambda tile: net(tile, quality)[0]),
                            ("noise", adapter._model(adapter.NOISE_MODEL, scale=1))):
            with self.subTest(model=name):
                whole, tiled = adapter._clean(picture, model, tile=1024), adapter._clean(picture, model, tile=64)
                self.assertLess(float(np.abs(tiled - whole).mean()) * 255, 0.5)

    def test_cleaning_keeps_transparency_gray_and_tiny_pictures(self):
        half = Image.new("RGBA", (24, 16), (200, 40, 40, 255))
        half.paste((0, 0, 0, 0), (0, 0, 12, 16))
        deep = Image.fromarray(np.tile(np.linspace(0, 65535, 20), (12, 1)).astype(np.uint16))
        for name, picture, mode in (("half", half, "RGBA"), ("gray", Image.new("L", (20, 12), 90), "L"),
                                    ("deep", deep, "I;16"), ("dot", Image.new("RGB", (1, 1), "red"), "RGB")):
            for utility in ("compression-artifacts", "denoise"):
                with self.subTest(picture=name, utility=utility):
                    result = self.clean(utility, self.save(name + ".png", picture))
                    with Image.open(result["path"]) as after:
                        self.assertEqual((after.mode, after.size), (mode, picture.size))
                        if mode == "RGBA":
                            self.assertEqual(after.getchannel("A").tobytes(), picture.getchannel("A").tobytes())

    def test_cleaning_refuses_animations_and_huge_pictures(self):
        frames = [Image.new("RGB", (8, 8), colour) for colour in ("red", "blue")]
        gif = self.save("anim.gif", frames[0], save_all=True, append_images=frames[1:])
        huge = self.save("huge.png", Image.new("1", (9000, 8000)))
        for utility in ("compression-artifacts", "denoise"):
            for path, words in ((gif, "animation with 2 frames"), (huge, "9000x8000")):
                with self.subTest(utility=utility, path=os.path.basename(path)):
                    error = self.clean(utility, path)
                    self.assertEqual(error["code"], "input.unsupported")
                    self.assertIn(words, error["message"])


if __name__ == "__main__":
    unittest.main()
