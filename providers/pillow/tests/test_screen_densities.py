"""Densities of pictures made here.

    .cw/envs/pillow/bin/python -I providers/pillow/tests/test_screen_densities.py
"""
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
import zipfile

from PIL import Image

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class DensityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def picture(self, image, name="in.png", **options):
        path = os.path.join(self.folder, name)
        image.save(path, **options)
        return path

    def call(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "image.web.screen-densities@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": self.folder}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)

    def export(self, path, **settings):
        output = self.call(path, **settings)["result"]["outputs"]["archive"]
        with zipfile.ZipFile(output["path"]) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        return files, json.loads(files["sizes.json"])

    def size(self, data):
        with Image.open(io.BytesIO(data)) as image:
            return image.size

    def test_auto_width_leaves_room_for_the_largest_density(self):
        for width in (400, 401, 402, 403, 404):
            with self.subTest(width=width):
                files, data = self.export(self.picture(Image.new("RGB", (width, 160))))
                self.assertEqual(data["width_1x"], width // 4)
                self.assertEqual(self.size(files["android/drawable-xxxhdpi/picture.png"])[0], width // 4 * 4)

    def test_every_density_from_the_4x_picture(self):
        files, _ = self.export(self.picture(Image.new("RGB", (400, 200), "red")), name="Hero")
        sizes = {name: self.size(data) for name, data in files.items() if name.endswith(".png")}
        self.assertEqual(sizes["ios/hero.imageset/hero.png"], (100, 50))
        self.assertEqual(sizes["ios/hero.imageset/hero@3x.png"], (300, 150))
        self.assertEqual(sizes["android/drawable-hdpi/hero.png"], (150, 75))
        self.assertEqual(sizes["android/drawable-xxxhdpi/hero.png"], (400, 200))
        self.assertEqual(len(sizes), 8)
        contents = json.loads(files["ios/hero.imageset/Contents.json"])
        self.assertEqual([i["filename"] for i in contents["images"]], ["hero.png", "hero@2x.png", "hero@3x.png"])

    def test_a_small_picture_is_never_enlarged(self):
        files, report = self.export(self.picture(Image.new("RGB", (250, 250))), width=100)
        self.assertEqual(sorted(i["file"].split("/")[1] for i in report["left_out"]),
                         ["drawable-xxhdpi", "drawable-xxxhdpi", "picture.imageset"])
        self.assertNotIn("android/drawable-xxhdpi/picture.png", files)
        contents = json.loads(files["ios/picture.imageset/Contents.json"])
        self.assertNotIn("filename", contents["images"][2])
        self.assertIn("too small", self.call(self.picture(Image.new("RGB", (50, 50)), "s.png"), width=60)["error"]["message"])

    def test_names_android_accepts(self):
        path = self.picture(Image.new("RGB", (40, 40)))
        for given, made in (("My Logo-2", "my_logo_2"), ("2nd", "img_2nd"), ("new", "img_new"), ("../../x", "x"), ("!!", "picture")):
            _, report = self.export(path, name=given, platform="android")
            self.assertEqual(report["name"], made, given)

    def test_clear_edges_keep_their_colour(self):
        image = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
        image.paste((255, 0, 0, 255), (0, 0, 42, 80))
        files, _ = self.export(self.picture(image), platform="android")
        with Image.open(io.BytesIO(files["android/drawable-mdpi/picture.png"])) as small:
            edge = [small.getpixel((x, 10)) for x in range(small.width)]
        self.assertTrue(all(red > 240 for red, _, _, alpha in edge if alpha > 20), edge)

    def test_a_turned_photo_and_an_animation(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        _, report = self.export(self.picture(Image.new("RGB", (80, 40)), "p.jpg", exif=exif), platform="ios")
        self.assertEqual((report["files"][0]["width"], report["files"][0]["height"]), (10, 20))
        frames = [Image.new("RGB", (8, 8), colour) for colour in ("red", "blue")]
        moving = self.picture(frames[0], "a.gif", save_all=True, append_images=frames[1:])
        self.assertIn("single-frame", self.call(moving)["error"]["message"])

    def test_deep_colour_key_does_not_hide_its_neighbour(self):
        def chunk(name, data):
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

        key = (51400, 3084, 1285)
        row = struct.pack(">B9H", 0, *key, key[0] + 1, *key[1:], 0, 0, 0)
        path = os.path.join(self.folder, "key.png")
        with open(path, "wb") as out:
            out.write(b"\x89PNG\r\n\x1a\n")
            out.write(chunk(b"IHDR", struct.pack(">IIBBBBB", 3, 1, 16, 2, 0, 0, 0)))
            out.write(chunk(b"tRNS", struct.pack(">3H", *key)))
            out.write(chunk(b"IDAT", zlib.compress(row)))
            out.write(chunk(b"IEND", b""))
        reply = self.call(path)
        self.assertIn("16-bit RGB", reply.get("error", {}).get("message", ""))
        ordinary = Image.new("RGB", (3, 1), (200, 12, 5))
        ordinary.putpixel((1, 0), (201, 12, 5))
        files, _ = self.export(self.picture(ordinary, transparency=(200, 12, 5)))
        with Image.open(io.BytesIO(files["ios/picture.imageset/picture@3x.png"])) as result:
            self.assertEqual([result.getpixel((x, 0))[3] for x in range(3)], [0, 255, 0])


if __name__ == "__main__":
    unittest.main()
