"""Provider tests for the py-ssimulacra2 adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageCms, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMAGES = os.path.join(ROOT, "conformance", "fixtures", "image")
CAP = "image.compress.visually-lossless@1"


class VisuallyLosslessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        with Image.open(os.path.join(IMAGES, "panorama-left.jpg")) as im:
            self.photo = im.convert("RGB").resize((240, 160))
        self.path = self.save(self.photo, "photo.png")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, im, name, **options):
        path = os.path.join(self.tmp, name)
        im.save(path, **options)
        return path

    def call(self, path, capability=CAP, **settings):
        settings = {"format": "avif", "match": 90, "pixel_density": 1, **settings}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": capability, "settings": settings,
            "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"}).stdout
        return json.loads(out)

    def image(self, path, **settings):
        response = self.call(path, **settings)
        self.assertIn("result", response, response.get("error"))
        return response["result"]["outputs"]["image"]

    def test_every_format_reaches_the_match_and_keeps_the_size(self):
        for name, kind in (("avif", "AVIF"), ("webp", "WEBP"), ("jpeg", "JPEG")):
            with self.subTest(format=name):
                out = self.image(self.path, format=name, match=80)
                self.assertGreaterEqual(out["props"]["match"], 80)
                self.assertLess(out["props"]["bytes"], os.path.getsize(self.path))
                with Image.open(out["path"]) as im:
                    self.assertEqual((im.format, im.size), (kind, (240, 160)))

    def test_a_jpeg_keeps_the_print_resolution(self):
        path = self.save(self.photo, "print.png", dpi=(300, 300))
        with Image.open(self.image(path, format="jpeg", match=80)["path"]) as im:
            self.assertEqual([round(float(n)) for n in im.info["dpi"]], [300, 300])

    def test_converting_deep_gray_keeps_the_upright_print_resolution(self):
        whole = np.asarray(self.photo.convert("L")).astype(np.uint16) * 257
        gray = Image.fromarray(whole)
        for orientation, expected in ((1, [300, 150]), (6, [150, 300])):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                exif[274] = orientation
                path = self.save(gray, "gray.png", exif=exif, dpi=(300, 150))
                with Image.open(self.image(path, format="jpeg", match=80)["path"]) as im:
                    self.assertEqual([round(float(n)) for n in im.info["dpi"]], expected)

    def test_rotated_uncompressed_gray_tiff_keeps_its_print_shape(self):
        gray = Image.fromarray(np.asarray(self.photo.convert("L")).astype(np.uint16) * 257)
        exif = Image.Exif()
        exif[274] = 6
        path = self.save(gray, "gray.tif", exif=exif, dpi=(300, 150))
        with Image.open(self.image(path, format="jpeg", match=80)["path"]) as im:
            self.assertEqual(im.size, (gray.height, gray.width))
            self.assertEqual(im.info["dpi"], (150, 300))

    def test_deep_gray_pictures_keep_their_shades(self):
        gray = self.photo.convert("L")
        whole = np.asarray(gray).astype(np.uint16) * 257
        with Image.open(self.image(self.save(gray, "gray.png"))["path"]) as im:
            wanted = im.convert("L").tobytes()
        for name, picture in (("16-bit", Image.fromarray(whole)),
                              ("16-bit big-endian", Image.frombytes("I;16B", gray.size, whole.astype(">u2").tobytes())),
                              ("whole numbers", Image.fromarray(whole.astype(np.int32))),
                              ("decimals", Image.fromarray(whole.astype(np.float32) / 65535))):
            with self.subTest(name), Image.open(self.image(self.save(picture, "deep.tif"))["path"]) as im:
                self.assertEqual(im.convert("L").tobytes(), wanted)
        for mode, value in (("I", 70000), ("F", 200.0), ("F", float("nan"))):
            with self.subTest(mode=mode, value=value):
                reply = self.call(self.save(Image.new(mode, (40, 40), value), "odd.tif"))
                self.assertIn("what is black", reply["error"]["message"])

    def test_transparent_gray_is_matched_before_reducing_to_eight_bits(self):
        levels = np.zeros((160, 240), dtype=np.uint16)
        levels[40:120, 60:180] = 1
        path = self.save(Image.fromarray(levels), "key.png", transparency=0)
        with Image.open(self.image(path, format="webp")["path"]) as im:
            alpha = im.convert("RGBA").getchannel("A")
            self.assertEqual(alpha.getpixel((0, 0)), 0)
            self.assertEqual(alpha.getpixel((120, 80)), 255)

    def test_a_lower_match_makes_a_smaller_file(self):
        sizes = [self.image(self.path, match=match)["props"]["bytes"] for match in (60, 75, 90)]
        self.assertEqual(sizes, sorted(sizes))
        self.assertLess(sizes[0], sizes[2])

    def test_a_dense_screen_allows_a_smaller_file(self):
        self.assertLess(self.image(self.path, pixel_density=2)["props"]["bytes"], self.image(self.path)["props"]["bytes"])

    def test_the_same_picture_gives_the_same_file(self):
        files = []
        for _ in range(2):
            with open(self.image(self.path)["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(*files)

    def test_transparency_stays_and_counts_in_the_score(self):
        cut = self.photo.convert("RGBA")
        mask = Image.new("L", cut.size)
        ImageDraw.Draw(mask).ellipse((30, 20, 210, 140), fill=255)
        cut.putalpha(mask)
        path = self.save(cut, "cut.png")
        for name in ("avif", "webp"):
            with self.subTest(format=name), Image.open(self.image(path, format=name, match=85)["path"]) as im:
                alpha = im.convert("RGBA").getchannel("A")
                self.assertLess(alpha.getpixel((2, 2)), 4)
                self.assertGreater(alpha.getpixel((120, 80)), 251)
        self.assertIn("transparency", self.call(path, format="jpeg")["error"]["message"])

    def test_phone_photos_stay_upright_and_keep_their_colour_profile(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        path = self.save(self.photo, "phone.jpg", quality=95, exif=exif, icc_profile=profile)
        with Image.open(self.image(path, match=70)["path"]) as im:
            self.assertEqual(im.size, (160, 240))
            self.assertEqual(im.info.get("icc_profile"), profile)
            self.assertNotIn(im.getexif().get(0x0112), (6, 8))

    def test_grey_and_print_pictures(self):
        for mode in ("L", "CMYK", "P"):
            with self.subTest(mode=mode):
                path = self.save(self.photo.convert(mode), f"{mode}.tif")
                self.assertGreaterEqual(self.image(path, match=70)["props"]["match"], 70)

    def test_pictures_it_cannot_use_say_why(self):
        self.assertIn("moves", self.call(os.path.join(IMAGES, "anim.gif"))["error"]["message"])
        tiny = self.save(Image.new("RGB", (8, 8)), "tiny.png")
        self.assertIn("too small", self.call(tiny)["error"]["message"])
        self.assertEqual(self.call(self.path, capability="image.nope@1")["error"]["data"]["code"], "provider.unsupported")


if __name__ == "__main__":
    unittest.main()
