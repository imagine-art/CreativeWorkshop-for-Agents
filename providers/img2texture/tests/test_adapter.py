"""Provider tests for img2texture adapter."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageCms

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMG = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


class Img2TextureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_makes_seamless_tileable_png(self):
        img = self.call({"method": "invoke", "params": {
            "capability": "material.texture.make-tileable@1", "settings": {"overlap": 0.2},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual(img["format"], "png")
        self.assertGreater(img["props"]["width"], 100)
        self.assertGreater(img["props"]["height"], 100)

    def test_32_bit_grays_keep_their_brightness(self):
        for mode, value in (("I", 32768), ("F", 0.5)):
            with self.subTest(mode=mode):
                path = os.path.join(self.tmp, "deep.tif")
                Image.new(mode, (40, 30), value).save(path)
                out = self.call({"method": "invoke", "params": {
                    "capability": "material.texture.make-tileable@1", "inputs": {"image": {"path": path}},
                    "output_dir": self.tmp,
                }})[0]["result"]["outputs"]["image"]
                with Image.open(out["path"]) as result:
                    self.assertAlmostEqual(result.getpixel((5, 5))[0], 128, delta=1)

    def test_32_bit_values_without_a_known_brightness_are_refused(self):
        for mode, value, note in (("I", 70000, "0 to 65535"), ("I", -1, "0 to 65535"),
                                  ("F", 255.0, "0 is black"), ("F", float("nan"), "0 is black")):
            with self.subTest(mode=mode, value=value):
                path = os.path.join(self.tmp, "deep.tif")
                Image.new(mode, (40, 30), value).save(path)
                reply = self.call({"method": "invoke", "params": {
                    "capability": "material.texture.make-tileable@1", "inputs": {"image": {"path": path}},
                    "output_dir": self.tmp,
                }})[0]
                self.assertIn(note, reply.get("error", {}).get("message", ""))

    def test_animations_and_pages_are_refused_before_writing(self):
        frames = [Image.new("RGB", (40, 30), c) for c in ("red", "blue", "green")]
        for ext in ("gif", "webp", "png", "tiff", "mpo"):
            with self.subTest(ext=ext):
                path = os.path.join(self.tmp, f"moving.{ext}")
                frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)
                out_dir = os.path.join(self.tmp, f"out-{ext}")
                os.makedirs(out_dir)
                reply = self.call({"method": "invoke", "params": {
                    "capability": "material.texture.make-tileable@1", "inputs": {"image": {"path": path}},
                    "output_dir": out_dir,
                }})[0]
                self.assertIn("single-frame", reply.get("error", {}).get("message", ""))
                self.assertEqual(os.listdir(out_dir), [])

    def test_a_phone_photo_with_a_small_preview_is_still_read(self):
        photo, plain = os.path.join(self.tmp, "phone.jpg"), os.path.join(self.tmp, "plain.jpg")
        picture = Image.new("RGB", (40, 30), (128, 128, 128))
        picture.save(photo, "MPO", save_all=True, append_images=[Image.new("RGB", (8, 6), "red")])
        picture.save(plain)
        sizes = []
        for path in (photo, plain):
            out = self.call({"method": "invoke", "params": {
                "capability": "material.texture.make-tileable@1", "inputs": {"image": {"path": path}},
                "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["image"]
            sizes.append((out["props"]["width"], out["props"]["height"]))
        self.assertEqual(sizes[0], sizes[1])

    def test_a_picture_too_thin_to_blend_says_why(self):
        for size, overlap in (((2000, 3), 0.2), ((7, 5), 0.05), ((1, 1), 0.45)):
            with self.subTest(size=size, overlap=overlap):
                path = os.path.join(self.tmp, "thin.png")
                Image.new("RGB", size, "red").save(path)
                error = self.call({"method": "invoke", "params": {
                    "capability": "material.texture.make-tileable@1", "settings": {"overlap": overlap},
                    "inputs": {"image": {"path": path}}, "output_dir": self.tmp,
                }})[0]["error"]
                self.assertIn("too small to blend", error["message"])

    def test_the_smallest_picture_that_can_be_blended_still_works(self):
        path = os.path.join(self.tmp, "small.png")
        Image.new("RGB", (5, 5), "red").save(path)
        image = self.call({"method": "invoke", "params": {
            "capability": "material.texture.make-tileable@1", "settings": {"overlap": 0.2},
            "inputs": {"image": {"path": path}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((image["props"]["width"], image["props"]["height"]), (4, 4))

    def test_keeps_orientation_depth_and_transparency(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # stored landscape, displayed portrait
        cases = (("phone.jpg", Image.new("RGB", (100, 60), (0, 0, 255)), {"exif": exif}),
                 ("gray16.png", Image.new("I;16", (100, 60), 20000), {}),
                 ("clear.png", Image.new("RGBA", (100, 60), (255, 0, 0, 0)), {}))
        for name, image, options in cases:
            with self.subTest(name=name):
                path = os.path.join(self.tmp, name)
                image.save(path, **options)
                out = self.call({"method": "invoke", "params": {
                    "capability": "material.texture.make-tileable@1", "inputs": {"image": {"path": path}},
                    "output_dir": self.tmp,
                }})[0]["result"]["outputs"]["image"]
                with Image.open(out["path"]) as result:
                    if name == "phone.jpg":
                        self.assertGreater(result.height, result.width)
                    elif name == "gray16.png":
                        self.assertEqual(result.getpixel((5, 5)), (78, 78, 78))
                    else:
                        self.assertEqual(result.getpixel((5, 5))[3], 0)


    def tile(self, name, image, **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        out = self.call({"method": "invoke", "params": {
            "capability": "material.texture.make-tileable@1", "inputs": {"image": {"path": path}},
            "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        with Image.open(out["path"]) as result:
            result.load()
            return result

    def test_a_transparent_palette_colour_stays_transparent(self):
        for index in (0, 1):
            picture = Image.new("P", (40, 40), 1 - index)
            picture.putpalette([255, 0, 0, 0, 0, 255])
            picture.paste(index, (0, 0, 40, 20))
            result = self.tile("palette.png", picture, transparency=index)
            self.assertEqual(result.mode, "RGBA")
            self.assertEqual(result.getchannel("A").getextrema(), (0, 255))
            solid = (0, 0, 255) if index == 0 else (255, 0, 0)
            shown = {pixel[:3] for pixel in result.get_flattened_data() if pixel[3] == 255}
            self.assertEqual(shown, {solid})

    def test_only_a_fitting_colour_profile_is_kept(self):
        rgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for mode in ("RGB", "RGBA"):
            result = self.tile("photo.png", Image.new(mode, (60, 60), "red"), icc_profile=rgb, dpi=(300, 300))
            self.assertEqual(result.info.get("icc_profile"), rgb, mode)
            self.assertEqual(round(result.info["dpi"][0]), 300)
        # A print or grayscale profile on an RGB picture makes programs refuse it or show wrong colours.
        for name, mode, space in (("print.jpg", "CMYK", b"CMYK"), ("gray.png", "L", b"GRAY"), ("clear.png", "LA", b"GRAY")):
            result = self.tile(name, Image.new(mode, (60, 60)), icc_profile=rgb[:16] + space + rgb[20:])
            self.assertNotIn("icc_profile", result.info, name)

    def test_a_grayscale_profile_is_applied(self):
        # A linear profile: the stored middle gray is meant to look much lighter than it does as sRGB.
        curve = b"curv\0\0\0\0\0\0\0\0"
        white = b"XYZ \0\0\0\0" + struct.pack(">3i", 63190, 65536, 54061)
        tags = struct.pack(">I4sII4sII", 2, b"wtpt", 156, 20, b"kTRC", 176, 12)
        head = struct.pack(">I4sI4s4s4s", 188, b"\0" * 4, 0x02400000, b"mntr", b"GRAY", b"XYZ ") + b"\0" * 12 + b"acsp"
        icc = head + b"\0" * 28 + struct.pack(">3i", 63190, 65536, 54061) + b"\0" * 48 + tags + white + curve
        result = self.tile("linear.png", Image.new("L", (60, 60), 128), icc_profile=icc)
        self.assertGreater(result.getpixel((5, 5))[0], 180)


class LargePhotoTests(unittest.TestCase):
    def test_a_200_megapixel_phone_photo_is_not_taken_for_a_bomb(self):
        # 16320 x 12240 is what 200 MP phone cameras save; Pillow alone refuses it as a possible decompression bomb
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "phone.png")
            Image.new("1", (16320, 12240)).save(path)
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
            script = ("import sys; sys.path.insert(0, sys.argv[1]); import adapter; from PIL import Image; "
                      "print(*Image.open(sys.argv[2]).size)")
            done = subprocess.run([sys.executable, "-I", "-c", script, src, path], capture_output=True, text=True)
            self.assertEqual(done.stdout.split(), ["16320", "12240"], done.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
