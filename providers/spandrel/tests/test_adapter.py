"""Runs inside the spandrel environment: python -I providers/spandrel/tests/test_adapter.py"""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, TiffImagePlugin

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

    def erase(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "image.restore.remove-object@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def erased(self, path, **settings):
        result = self.erase(path, **settings)["result"]["outputs"]["image"]
        with Image.open(result["path"]) as picture:
            picture.load()
        return picture, result

    def save(self, name, image, **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        return path

    def test_describes_both_utilities(self):
        reply = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(reply["bindings"], ["image.enhance.upscale@1", "image.restore.remove-object@1"])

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


    # Erasing objects with LaMa

    def stripes(self, size=256):
        rows = np.arange(size)[:, None].repeat(size, axis=1)
        wave = (128 + 90 * np.sin(2 * np.pi * rows / 16)).astype(np.uint8)
        return np.stack([wave, wave // 2 + 60, 255 - wave], axis=2)

    def test_edge_padding_keeps_the_erased_object_out_of_the_context(self):
        # A width of 129 is padded to 136. The last seven columns copy the last column of the picture.
        image = np.zeros((128, 129, 3), dtype=np.float32)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[52:76, -18:] = True
        image[mask, 0] = 1

        def check_context(pixels, holes):
            self.assertEqual(pixels.shape[-1], 136)
            self.assertTrue((pixels[:, 0] == holes[:, 0]).all().item())
            return pixels

        with mock.patch.object(adapter, "_lama", return_value=check_context):
            adapter._fill(image, mask)

    def test_erases_an_object_and_continues_the_pattern_behind_it(self):
        # A red disk over stripes: the stripes it hid must come back, which no plain fill or blur can do.
        clean = self.stripes()
        scene = Image.fromarray(clean.copy())
        ImageDraw.Draw(scene).ellipse([98, 98, 158, 158], fill=(230, 20, 20))
        picture, result = self.erased(self.save("disk.png", scene), box="90,90 166,166", margin=0)
        out = np.asarray(picture)
        hole = np.zeros(out.shape[:2], dtype=bool)
        hole[90:166, 90:166] = True
        self.assertEqual(result["props"]["areas"], 1)
        self.assertEqual(int((out[..., 0].astype(int) - out[..., 1] > 120)[hole].sum()), 0)   # no red left
        self.assertGreater(np.corrcoef(out[hole][:, 0], clean[hole][:, 0])[0, 1], 0.9)
        mean_fill = np.abs(clean[hole].astype(float) - clean[~hole].mean(axis=0)).mean()
        self.assertLess(np.abs(out[hole].astype(float) - clean[hole]).mean(), mean_fill / 2)
        self.assertTrue(np.array_equal(out[~hole], clean[~hole]))   # every other pixel exactly as it was

    def test_a_mask_picture_marks_an_exact_shape(self):
        rng = np.random.default_rng(1)
        ramp = np.linspace(40, 200, 320)[None, :, None].repeat(240, axis=0).repeat(3, axis=2)
        clean = np.clip(ramp + rng.normal(0, 6, ramp.shape), 0, 255).astype(np.uint8)
        scene = Image.fromarray(clean.copy())
        ImageDraw.Draw(scene).ellipse([120, 80, 200, 160], fill=(20, 200, 40))
        mask = Image.new("L", (320, 240), 0)
        ImageDraw.Draw(mask).ellipse([116, 76, 204, 164], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(3))   # a soft mask, like image.segment.subject gives
        picture, _ = self.erased(self.save("ball.png", scene), mask_path=self.save("mask.png", mask), margin=0)
        out, hole = np.asarray(picture), np.asarray(mask) >= 128
        self.assertEqual(int((out[..., 1].astype(int) - out[..., 0] > 100)[hole].sum()), 0)   # no green left
        self.assertLess(np.abs(out[hole].astype(float) - clean[hole]).mean(), 12)
        self.assertTrue(np.array_equal(out[~hole], np.asarray(scene)[~hole]))

    def test_the_margin_grows_the_mark(self):
        scene = Image.fromarray(self.stripes(200))
        picture, result = self.erased(self.save("s.png", scene), box="0.5,0.5 0.6,0.6", margin=0.05)
        changed = np.any(np.asarray(picture) != np.asarray(scene), axis=2)
        ys, xs = np.nonzero(changed)
        self.assertGreaterEqual(ys.min(), 90)    # 100 to 120, grown by 10 pixels: 5% of 200
        self.assertLessEqual(ys.max(), 129)
        self.assertEqual(result["props"]["erased"], round(40 * 40 / (200 * 200), 4))

    def test_marks_far_apart_are_filled_separately_at_full_size(self):
        ramp = np.linspace(30, 220, 3000)[None, :, None].repeat(2000, axis=0).repeat(3, axis=2).astype(np.uint8)
        scene = Image.fromarray(ramp.copy())
        draw = ImageDraw.Draw(scene)
        draw.rectangle([100, 100, 160, 160], fill=(255, 0, 255))
        draw.rectangle([2800, 1800, 2860, 1860], fill=(255, 0, 255))
        picture, result = self.erased(self.save("big.png", scene), box="90,90 170,170; 2790,1790 2870,1870")
        out = np.asarray(picture)
        self.assertEqual((result["props"]["areas"], picture.size), (2, (3000, 2000)))
        self.assertEqual(int(((out[..., 0] > 200) & (out[..., 1] < 60)).sum()), 0)   # no magenta left
        self.assertLess(np.abs(out[100:161, 100:161].astype(float) - ramp[100:161, 100:161]).mean(), 6)

    def test_reducing_a_large_mark_keeps_erased_colour_out_of_the_context(self):
        image = np.zeros((64, 1291, 3), dtype=np.float32)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[20:44, 303:913] = True
        image[mask, 0] = 1

        def check_context(pixels, holes):
            self.assertEqual(pixels.shape[-1], adapter.WORK)
            self.assertFalse((pixels[:, 0][holes[:, 0] == 0] != 0).any().item())
            return pixels

        with mock.patch.object(adapter, "_lama", return_value=check_context):
            adapter._fill(image, mask)

    def test_a_large_mark_is_filled_at_a_reduced_size(self):
        ramp = np.linspace(30, 220, 2400)[None, :, None].repeat(1600, axis=0).repeat(3, axis=2).astype(np.uint8)
        scene = Image.fromarray(ramp)
        picture, result = self.erased(self.save("wide.png", scene), box="0.1,0.1 0.9,0.9", margin=0)
        out = np.asarray(picture)
        self.assertEqual(picture.size, (2400, 1600))
        self.assertLess(np.abs(out[160:1440, 240:2160].astype(float) - ramp[160:1440, 240:2160]).mean(), 8)
        self.assertTrue(np.array_equal(out[:160], ramp[:160]))

    def test_keeps_gray_16_bit_transparency_and_turns_a_jpeg_into_a_png(self):
        clean = self.stripes(128)
        gray = Image.fromarray(clean[..., 0])
        picture, _ = self.erased(self.save("g.png", gray), margin=0)
        self.assertEqual(picture.mode, "L")
        deep = Image.fromarray(clean[..., 0].astype(np.uint16) * 257)
        picture, result = self.erased(self.save("deep.png", deep), margin=0)
        self.assertEqual((result["props"]["mode"], np.asarray(picture)[0, 0]), ("I;16", np.asarray(deep)[0, 0]))
        rgba = Image.fromarray(clean).convert("RGBA")
        rgba.putalpha(Image.fromarray(np.tile(np.arange(128, dtype=np.uint8) * 2, (128, 1))))
        picture, _ = self.erased(self.save("a.png", rgba), margin=0)
        self.assertEqual(picture.mode, "RGBA")
        self.assertTrue(np.array_equal(np.asarray(picture)[..., 3], np.asarray(rgba)[..., 3]))
        path = self.save("photo.jpg", Image.fromarray(clean), quality=90)
        picture, result = self.erased(path, box="10,10 40,40", margin=0)
        with Image.open(path) as original:
            decoded = np.asarray(original.convert("RGB"))
        self.assertEqual(result["format"], "png")
        self.assertTrue(np.array_equal(np.asarray(picture)[60:], decoded[60:]))   # not compressed a second time

    def test_the_same_picture_gives_the_same_file_when_erased(self):
        path = self.save("same.png", Image.fromarray(self.stripes(160)))
        files = []
        for _ in range(2):
            with open(self.erase(path)["result"]["outputs"]["image"]["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])

    def test_refuses_what_it_cannot_erase(self):
        path = self.save("plain.png", Image.fromarray(self.stripes(64)))
        black = self.save("black.png", Image.new("L", (64, 64), 0))
        small = self.save("small-mask.png", Image.new("L", (32, 32), 255))
        frames = [Image.new("RGB", (32, 32), c) for c in ("red", "blue")]
        gif = os.path.join(self.tmp, "a.gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:])
        for picture, settings, words in (
                (path, {"mask_path": black}, "nothing is marked"),
                (path, {"mask_path": small}, "the mask is 32x32"),
                (path, {"box": "0,0 64,64"}, "the whole picture"),
                (path, {"box": "100,100 200,200"}, "covers nothing"),
                (path, {"box": " ; "}, "nothing is marked"),
                (gif, {}, "animation")):
            error = self.erase(picture, **settings)["error"]["data"]
            self.assertEqual(error["code"], "input.unsupported", settings)
            self.assertIn(words, error["message"])
            self.assertTrue(error["fix"])
        self.assertEqual(self.erase(path, box="half")["error"]["data"]["code"], "provider.failed")


    # What stays as it was: these replace the model, so they check only how a picture is read, put back and saved

    def put_back(self, path, fill, **settings):
        """Runs remove_object in this process with LaMa replaced by fill(rgb, hole), which like LaMa changes only the
        marked pixels; returns the file as read back."""
        settings = {"box": "10,8 30,24", "margin": 0, **settings}
        with mock.patch.object(adapter, "_fill", lambda rgb, hole: (fill(rgb, hole), 1)):
            result = adapter.remove_object({"settings": settings, "inputs": {"image": {"path": path}},
                                            "output_dir": tempfile.mkdtemp(dir=self.tmp)})["outputs"]["image"]
        with Image.open(result["path"]) as picture:
            picture.load()
        return picture, result

    def box_hole(self):
        hole = np.zeros((32, 40), dtype=bool)
        hole[8:24, 10:30] = True
        return hole

    def test_every_kind_of_picture_keeps_its_own_samples_outside_the_mark(self):
        rng = np.random.default_rng(7)
        gray, rgb = rng.integers(0, 256, (32, 40), dtype=np.uint8), rng.integers(0, 256, (32, 40, 3), dtype=np.uint8)
        rgba = np.concatenate([rgb, rng.integers(0, 2, (32, 40, 1), dtype=np.uint8) * 255], axis=2)
        deep = rng.integers(0, 65536, (32, 40)).astype(np.uint16)
        deep[0, 1] = 12345
        floats = rng.normal(0, 3, (32, 40)).astype(np.float32)
        floats[0, 0], floats[0, 2] = 0.7, np.nan
        palette = Image.fromarray(gray // 16)
        palette.putpalette([v for v in range(0, 256, 16) for _ in range(3)])   # 16 greys
        pictures = {
            "bits.png": (Image.fromarray(gray > 128), {}),
            "gray.png": (Image.fromarray(gray), {"transparency": int(gray[0, 0])}),
            "gray-alpha.png": (Image.fromarray(np.stack([gray, 255 - gray], axis=2)), {}),
            "palette.png": (palette, {"transparency": 3}),
            "palette.gif": (palette, {"transparency": 3}),
            "colour.bmp": (Image.fromarray(rgb), {}),
            "colour.png": (Image.fromarray(rgb), {"transparency": tuple(int(v) for v in rgb[0, 0])}),
            "alpha.webp": (Image.fromarray(rgba), {"lossless": True, "exact": True}),
            "alpha.tiff": (Image.fromarray(rgba), {}),
            "deep.png": (Image.fromarray(deep), {"transparency": int(deep[0, 0])}),
            "deep.tiff": (Image.fromarray(deep), {}),
            "whole.tiff": (Image.fromarray(rng.integers(-100000, 100000, (32, 40)).astype(np.int32)), {}),
            "float.tiff": (Image.fromarray(floats), {}),
            "print.tiff": (Image.frombytes("CMYK", (40, 32), rgba.tobytes()), {}),
            "print.jpg": (Image.frombytes("CMYK", (40, 32), rgba.tobytes()), {"quality": 90}),
            "lab.tiff": (Image.frombytes("LAB", (40, 32), rgb.tobytes()), {}),
            "photo.jpg": (Image.fromarray(rgb), {"quality": 90}),
        }
        outside = ~self.box_hole()
        for name, (image, options) in pictures.items():
            with self.subTest(name):
                with Image.open(self.save(name, image, **options)) as original:
                    original.load()
                for fill in (lambda rgb, hole: rgb.copy(),
                             lambda rgb, hole: np.where(hole[..., None], np.float32(0.5), rgb)):
                    picture, result = self.put_back(original.filename, fill)
                    self.assertEqual((picture.mode, picture.size), (original.mode, original.size))
                    self.assertEqual(picture.info.get("transparency"), original.info.get("transparency"))
                    self.assertTrue(np.array_equal(np.asarray(picture)[outside], np.asarray(original)[outside],
                                                   equal_nan=original.mode == "F"))
                    if original.mode == "P":
                        self.assertEqual(picture.getpalette(), original.getpalette())
                    if name == "photo.jpg":
                        self.assertEqual(result["format"], "png")   # decoded once, never compressed again

    def test_the_fill_is_written_in_the_picture_own_scale_and_keeps_what_was_see_through(self):
        hole = self.box_hole()
        def grey(rgb, hole):   # mid-grey in the mark only, as LaMa changes only the marked pixels
            return np.where(hole[..., None], np.float32(0.5), rgb)
        deep = np.full((32, 40), 1000, dtype=np.uint16)
        deep[10, 12] = 32768                     # transparent, inside the mark
        picture, _ = self.put_back(self.save("key.png", Image.fromarray(deep), transparency=32768), grey)
        out = np.asarray(picture)
        self.assertEqual(out[10, 12], 32768)     # still transparent
        inside = hole.copy()
        inside[10, 12] = False
        self.assertTrue(np.all(out[inside] == 32767))   # mid-grey, moved one step so that it does not turn transparent
        floats = np.linspace(-2, 6, 32 * 40, dtype=np.float32).reshape(32, 40)
        picture, _ = self.put_back(self.save("range.tiff", Image.fromarray(floats)), grey)
        self.assertTrue(np.allclose(np.asarray(picture)[hole], 2.0))   # halfway between its own -2 and 6
        indexes = np.zeros((32, 40), dtype=np.uint8)
        indexes[10, 12] = 3
        palette = Image.fromarray(indexes)
        palette.putpalette([v for v in range(0, 256, 16) for _ in range(3)])   # 16 greys
        picture, _ = self.put_back(self.save("indexed.png", palette, transparency=3), grey)
        out = np.asarray(picture)
        self.assertEqual(out[10, 12], 3)
        self.assertTrue(np.all(out[inside] == 8))   # 128, the palette's own grey nearest the fill
        alpha = np.dstack([np.zeros((32, 40, 3), np.uint8), np.tile(np.arange(40, dtype=np.uint8) * 6, (32, 1))])
        picture, _ = self.put_back(self.save("fade.png", Image.fromarray(alpha)), grey)
        self.assertTrue(np.array_equal(np.asarray(picture)[..., 3], alpha[..., 3]))

    def test_a_mask_marks_only_what_can_be_seen_and_reads_16_bit_white(self):
        flat = self.save("flat.png", Image.new("RGB", (40, 32), (0, 0, 255)))
        mask = np.zeros((32, 40, 4), dtype=np.uint8)
        mask[8:24, 4:16] = (255, 255, 255, 255)   # white: erase
        mask[8:24, 24:36] = (255, 255, 255, 0)    # white, but transparent: nothing to see, so nothing to erase
        picture, _ = self.put_back(flat, lambda rgb, hole: np.where(hole[..., None], 1.0, rgb),
                                   mask_path=self.save("see-through.png", Image.fromarray(mask)))
        changed = np.any(np.asarray(picture) != (0, 0, 255), axis=2)
        self.assertTrue(np.array_equal(changed, mask[..., 3] == 255))
        deep = np.full((32, 40), 1000, dtype=np.uint16)   # dark in a 16-bit mask, though over 255
        deep[8:24, 4:16] = 65535
        picture, _ = self.put_back(flat, lambda rgb, hole: np.where(hole[..., None], 1.0, rgb),
                                   mask_path=self.save("deep-mask.png", Image.fromarray(deep)))
        self.assertTrue(np.array_equal(np.any(np.asarray(picture) != (0, 0, 255), axis=2), deep == 65535))

    def test_deep_colour_is_refused_before_it_loses_precision(self):
        # Pillow cannot write these directly. Every sample, including unmarked ones, is 0x1234.
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        def png(kind, channels):
            header = struct.pack(">IIBBBBB", 8, 8, 16, kind, 0, 0, 0)
            rows = (b"\0" + b"\x12\x34" * channels * 8) * 8
            return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                    + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))

        directory = TiffImagePlugin.ImageFileDirectory_v2()
        directory.update({256: 8, 257: 8, 258: (16, 16, 16), 259: 1, 262: 2,
                          273: (0,), 277: 3, 278: 8, 279: (384,), 284: 1})
        tiff = io.BytesIO()
        directory.save(tiff)
        tiff.write(b"\x34\x12" * 192)
        for name, data in [("rgb.png", png(2, 3)), ("rgba.png", png(6, 4)), ("gray-alpha.png", png(4, 2)),
                           ("rgb.tiff", tiff.getvalue())]:
            with self.subTest(name=name):
                path = os.path.join(self.tmp, name)
                with open(path, "wb") as f:
                    f.write(data)
                out = tempfile.mkdtemp(dir=self.tmp)
                with mock.patch.object(adapter, "_fill") as fill, self.assertRaises(adapter.Refusal) as err:
                    adapter.remove_object({"inputs": {"image": {"path": path}}, "output_dir": out})
                self.assertIn("precision", str(err.exception))
                self.assertIn("8-bit", err.exception.fix)
                fill.assert_not_called()
                self.assertEqual(os.listdir(out), [])

    def test_refuses_a_picture_it_cannot_give_back_unchanged(self):
        bits = self.save("bits-key.png", Image.fromarray(np.zeros((32, 40), dtype=bool)), transparency=0)
        error = self.erase(bits, box="10,8 30,24")["error"]["data"]
        self.assertEqual(error["code"], "input.unsupported")
        self.assertIn("unchanged", error["message"])
        path = self.save("plain-colour.png", Image.fromarray(self.stripes(40)[:32]))
        unreadable = mock.patch.object(adapter, "_same", lambda path, picture: False)
        with unreadable, self.assertRaises(adapter.Refusal) as caught:
            self.put_back(path, lambda rgb, hole: rgb.copy())
        self.assertIn("reads back unchanged", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
