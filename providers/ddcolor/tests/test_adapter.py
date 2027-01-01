"""Runs inside the ddcolor environment: python -I providers/ddcolor/tests/test_adapter.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image, ImageCms

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LANDSCAPE = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


def colourfulness(image):
    pixels = np.asarray(image.convert("RGB"), dtype=np.float64)
    return float((pixels.max(axis=2) - pixels.min(axis=2)).mean())


def lightness(image):
    return cv2.cvtColor(np.asarray(image.convert("RGB"), dtype=np.float32) / 255, cv2.COLOR_RGB2Lab)[..., 0]


class DDColorTests(unittest.TestCase):
    """One process answers every request, because loading the model takes a few seconds."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.process = subprocess.Popen([sys.executable, "-I", "-X", "utf8", ADAPTER], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True, encoding="utf-8",
                                       env={**os.environ, "PYTHONUTF8": "1"})
        cls.gray = Image.open(LANDSCAPE).convert("L")

    @classmethod
    def tearDownClass(cls):
        cls.process.stdin.close()
        cls.process.wait()
        cls.process.stdout.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def call(self, method, params=None):
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def colorize(self, path, **settings):
        reply = self.call("invoke", {"capability": "image.restore.colorize@1", "settings": settings,
                                     "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)})
        return reply["result"]["outputs"]["image"] if "result" in reply else reply["error"]["data"]

    def save(self, name, image, **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        return path

    def test_describes_its_one_utility(self):
        self.assertEqual(self.call("describe")["result"]["bindings"], ["image.restore.colorize@1"])

    def test_adds_colour_and_keeps_light_and_dark(self):
        path = self.save("gray.png", self.gray)
        colours = []
        for vividness in (0, 1, 1.5):
            result = self.colorize(path, vividness=vividness)
            self.assertEqual((result["format"], result["props"]["mode"]), ("png", "RGB"))
            with Image.open(result["path"]) as picture:
                self.assertEqual(picture.size, self.gray.size)
                colours.append(colourfulness(picture))
                change = np.abs(lightness(picture) - lightness(self.gray))
            self.assertLess(change.mean(), 2)       # of 100; only colours too strong for the screen shift it
        self.assertLess(colours[0], 1)
        self.assertGreater(colours[1], 15, colours)
        self.assertGreater(colours[2], colours[1] * 1.2, colours)

    def test_an_old_tint_makes_no_difference_to_the_colours(self):
        gray = np.asarray(self.gray, dtype=np.float64)[..., None]
        sepia = Image.fromarray(np.clip(gray * [1.0, 0.86, 0.66] + [12, 6, 0], 0, 255).astype(np.uint8))
        before = np.asarray(sepia, dtype=float)
        with Image.open(self.colorize(self.save("sepia.png", sepia))["path"]) as picture:
            after = np.asarray(picture, dtype=float)
        self.assertGreater((before[..., 0] - before[..., 2]).min(), 0)      # yellowed everywhere
        self.assertLess((after[..., 0] - after[..., 2]).min(), -20)         # with blue in it now

    def test_keeps_the_file_type_transparency_and_turns_by_the_camera_orientation(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways; viewers turn it upright
        photo = self.gray.resize((60, 40))
        faded = Image.merge("LA", (photo, Image.linear_gradient("L").resize((60, 40))))
        deep = Image.fromarray(np.tile(np.linspace(0, 65535, 60), (40, 1)).astype(np.uint16))
        gray_profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        gray_profile[16:20] = b"GRAY"
        for path, kind, mode, size in (
                (self.save("side.jpg", photo, exif=exif, icc_profile=bytes(gray_profile)), "jpg", "RGB", (40, 60)),
                (self.save("faded.png", faded), "png", "RGBA", (60, 40)),
                (self.save("photo.webp", photo.convert("RGB"), lossless=True), "webp", "RGB", (60, 40)),
                (self.save("deep.tif", deep), "tiff", "RGB", (60, 40)),
                (self.save("deep.png", deep), "png", "RGB", (60, 40)),
                (self.save("scan.tif", photo, exif=exif, compression="tiff_lzw"), "tiff", "RGB", (40, 60)),
                (self.save("bits.png", photo.convert("1")), "png", "RGB", (60, 40)),
                (self.save("dot.png", Image.new("L", (1, 1), 90)), "png", "RGB", (1, 1))):
            with self.subTest(path=os.path.basename(path)):
                result = self.colorize(path)
                self.assertEqual(result.get("format"), kind, result)
                with Image.open(result["path"]) as picture:
                    picture.load()
                    self.assertEqual((picture.mode, picture.size), (mode, size))
                    self.assertNotEqual(picture.getexif().get(0x0112), 6)
                    self.assertNotIn("icc_profile", picture.info)      # a gray profile does not fit a colour picture
                    if mode == "RGBA":
                        self.assertEqual(picture.getchannel("A").tobytes(), faded.getchannel("A").tobytes())
                    if path.endswith(("deep.tif", "deep.png")):
                        light = np.asarray(picture.convert("L"), dtype=float)
                        self.assertGreater(light[:, -3:].mean() - light[:, :3].mean(), 200)

    def test_a_scan_keeps_its_print_size(self):
        scan = self.gray.resize((60, 90))
        for name in ("scan.png", "scan.jpg", "scan.tif"):
            with self.subTest(name), Image.open(self.colorize(self.save(name, scan, dpi=(300, 300)), vividness=0)["path"]) as picture:
                self.assertEqual((picture.size, [round(float(n)) for n in picture.info["dpi"]]), ((60, 90), [300, 300]))
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways, and its two sides have different print sizes
        for name in ("side.jpg", "side.tif"):
            with self.subTest(name), Image.open(self.colorize(self.save(name, scan, exif=exif, dpi=(300, 150)))["path"]) as picture:
                self.assertEqual((picture.size, [round(float(n)) for n in picture.info["dpi"]]), ((90, 60), [150, 300]))
        with Image.open(self.colorize(self.save("plain.png", scan))["path"]) as picture:
            self.assertNotIn("dpi", picture.info)

    def test_the_same_picture_gives_the_same_file(self):
        path = self.save("again.png", self.gray.resize((90, 60)))
        files = []
        for _ in range(2):
            with open(self.colorize(path)["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])

    def test_a_phone_photo_with_a_second_picture_is_a_photo(self):
        photo = self.gray.convert("RGB").resize((60, 40))
        path = self.save("phone.jpg", photo, format="MPO", save_all=True, append_images=[photo.resize((9, 6))])
        self.assertEqual(self.colorize(path)["format"], "jpg")
        stereo = self.save("stereo.jpg", photo, format="MPO", save_all=True, append_images=[photo.rotate(180)])
        self.assertIn("several views", self.colorize(stereo)["message"])

    def test_refuses_animations_and_huge_pictures(self):
        frames = [Image.new("RGB", (8, 8), colour) for colour in ("red", "blue")]
        gif = self.save("anim.gif", frames[0], save_all=True, append_images=frames[1:])
        huge = self.save("huge.png", Image.new("1", (9000, 8000)))
        for path, words in ((gif, "animation with 2 frames"), (huge, "9000x8000")):
            with self.subTest(path=os.path.basename(path)):
                error = self.colorize(path)
                self.assertEqual(error["code"], "input.unsupported")
                self.assertIn(words, error["message"])


if __name__ == "__main__":
    unittest.main()
