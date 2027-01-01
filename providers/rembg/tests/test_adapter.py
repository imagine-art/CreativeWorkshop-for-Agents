import os
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageCms, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestRembgAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img = os.path.join(self.tmp.name, "subject.png")
        im = Image.new("RGB", (160, 160), (240, 240, 240))
        d = ImageDraw.Draw(im)
        d.ellipse([45, 35, 115, 125], fill=(20, 40, 140))
        im.save(self.img)

    def tearDown(self):
        self.tmp.cleanup()

    def test_remove_mask_and_crop(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r1 = adapter.invoke({
            "capability": "image.background.remove@1",
            "inputs": {"image": {"path": self.img, "format": "png"}},
            "settings": {"feather": 0.5},
            "output_dir": out_dir,
        })
        p1 = r1["outputs"]["image"]["path"]
        self.assertTrue(os.path.isfile(p1))
        with Image.open(p1) as cut:
            self.assertEqual(cut.mode, "RGBA")
            self.assertEqual(cut.size, (160, 160))

        r2 = adapter.invoke({
            "capability": "image.segment.subject@1",
            "inputs": {"image": {"path": self.img, "format": "png"}},
            "settings": {"invert": True},
            "output_dir": out_dir,
        })
        with Image.open(r2["outputs"]["mask"]["path"]) as mask:
            self.assertEqual(mask.mode, "L")

        r3 = adapter.invoke({
            "capability": "image.geometry.crop-to-subject@1",
            "inputs": {"image": {"path": self.img, "format": "png"}},
            "settings": {"padding": 0.1, "aspect_ratio": "1:1"},
            "output_dir": out_dir,
        })
        with Image.open(r3["outputs"]["image"]["path"]) as crop:
            self.assertGreater(crop.width, 0)
            self.assertAlmostEqual(crop.width / crop.height, 1.0, delta=0.05)

    def test_input_transparency_is_kept(self):
        path = os.path.join(self.tmp.name, "logo.png")
        with Image.open(self.img) as im:
            rgba = im.convert("RGBA")
        rgba.paste((20, 40, 140, 0), (65, 65, 95, 95))  # hole inside the subject
        rgba.save(path)
        res = adapter.invoke({"capability": "image.background.remove@1", "inputs": {"image": {"path": path, "format": "png"}},
                              "output_dir": self.tmp.name})
        with Image.open(res["outputs"]["image"]["path"]) as out:
            self.assertEqual(out.getpixel((80, 80))[3], 0)

    def test_exif_rotation_is_applied(self):
        path = os.path.join(self.tmp.name, "phone.jpg")
        exif = Image.Exif()
        exif[0x0112] = 6  # stored landscape, displayed portrait
        Image.new("RGB", (80, 40), (200, 200, 200)).save(path, exif=exif)
        for cap, key in (("image.background.remove@1", "image"), ("image.segment.subject@1", "mask"),
                         ("image.geometry.crop-to-subject@1", "image")):
            with self.subTest(cap=cap):
                res = adapter.invoke({"capability": cap, "inputs": {"image": {"path": path, "format": "jpeg"}},
                                      "settings": {"padding": 0.5}, "output_dir": self.tmp.name})
                with Image.open(res["outputs"][key]["path"]) as out:
                    self.assertGreater(out.height, out.width)

    def photo(self, name, mode="RGB", **options):
        with Image.open(self.img) as im:
            im = im.convert("RGB")
        if mode == "LAB":
            im = ImageCms.profileToProfile(im, ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB"), outputMode="LAB")
        elif mode != "RGB":
            im = im.convert(mode)
        path = os.path.join(self.tmp.name, name)
        im.save(path, **options)
        return path

    def opened(self, capability, path, **settings):
        out = adapter.invoke({"capability": f"image.{capability}@1", "inputs": {"image": {"path": path}},
                              "settings": settings, "output_dir": self.tmp.name})["outputs"]
        with Image.open(next(iter(out.values()))["path"]) as im:
            im.load()
            return im

    def test_a_new_background_keeps_the_colour_profile(self):
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        # In this profile red and green have changed places.
        turned = srgb.replace(b"rXYZ", b"????", 1).replace(b"gXYZ", b"rXYZ", 1).replace(b"????", b"gXYZ", 1)
        path = self.photo("wide.png", icc_profile=turned)
        for color in ("#ff0000", "f00", "red"):
            with self.subTest(color=color):
                out = self.opened("background.remove", path, bgcolor=color)
                self.assertEqual((out.mode, out.info.get("icc_profile")), ("RGB", turned))
                for value, expected in zip(out.getpixel((2, 2)), (0, 255, 0)):       # looks red
                    self.assertAlmostEqual(value, expected, delta=12)
                for value, expected in zip(out.getpixel((80, 80)), (20, 40, 140)):   # the subject is not converted
                    self.assertAlmostEqual(value, expected, delta=3)
        self.assertEqual(self.opened("background.remove", path).info.get("icc_profile"), turned)
        plain = self.opened("background.remove", self.photo("plain.png"), bgcolor="white")
        self.assertNotIn("icc_profile", plain.info)
        self.assertGreater(min(plain.getpixel((2, 2))), 250)
        for color in ("nonsense", "#12"):
            with self.assertRaisesRegex(ValueError, "such as #ff6600"):
                self.opened("background.remove", path, bgcolor=color)

    def test_results_keep_the_print_size(self):
        exif = Image.Exif()
        exif[0x0112] = 6        # stored on its side
        for path, expected in ((self.photo("scan.png", dpi=(300, 150)), (300, 150)), (self.photo("scan.jpg", dpi=(300, 150), exif=exif), (150, 300)),
                               (self.photo("scan.tif", dpi=(300, 150), exif=exif), (150, 300)), (self.photo("none.png"), None)):
            for capability, settings in (("background.remove", {}), ("background.remove", {"bgcolor": "#ffffff"}),
                                         ("segment.subject", {}), ("geometry.crop-to-subject", {})):
                with self.subTest(path=os.path.basename(path), capability=capability, settings=settings):
                    dpi = self.opened(capability, path, **settings).info.get("dpi")
                    self.assertEqual(dpi and tuple(round(n) for n in dpi), expected)

    def test_pictures_that_png_cannot_hold(self):
        lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
        for path in (self.photo("lab.tif", "LAB"), self.photo("named-lab.tif", "LAB", icc_profile=lab), self.photo("print.jpg", "CMYK"),
                     self.photo("damaged.jpg", "CMYK", icc_profile=b"\0" * 16 + b"CMYK" + b"\0" * 180)):
            for capability in ("background.remove", "geometry.crop-to-subject"):
                with self.subTest(path=os.path.basename(path), capability=capability):
                    out = self.opened(capability, path)
                    self.assertNotIn("icc_profile", out.info)
                    for value, expected in zip(out.convert("RGB").getpixel((out.width // 2, out.height // 2)), (20, 40, 140)):
                        self.assertAlmostEqual(value, expected, delta=8)
        # Pillow's own conversion to floats keeps 0 to 255, but 1 is white: such a picture is refused, not clipped.
        with self.assertRaisesRegex(ValueError, "0 is black"):
            self.opened("geometry.crop-to-subject", self.photo("float.tif", "F"))

    def test_cmyk_and_16_bit_inputs(self):
        cmyk, gray = os.path.join(self.tmp.name, "print.jpg"), os.path.join(self.tmp.name, "gray16.png")
        Image.new("CMYK", (64, 64), (0, 200, 200, 0)).save(cmyk)
        Image.new("I;16", (64, 64), 20000).save(gray)
        for cap, path in (("image.geometry.crop-to-subject@1", cmyk), ("image.background.remove@1", gray)):
            with self.subTest(cap=cap):
                res = adapter.invoke({"capability": cap, "inputs": {"image": {"path": path}},
                                      "output_dir": self.tmp.name})
                with Image.open(res["outputs"]["image"]["path"]) as out:
                    if path == gray:
                        self.assertEqual(out.getpixel((32, 32))[:3], (78, 78, 78))
                    else:
                        self.assertEqual(out.mode, "RGB")

    def test_animations_and_pages_are_refused_before_writing(self):
        frames = [Image.new("RGB", (64, 64), c) for c in ("red", "blue", "green")]
        for ext in ("gif", "webp", "png", "tiff", "mpo"):
            path = os.path.join(self.tmp.name, f"moving.{ext}")
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)
            for cap in ("image.background.remove@1", "image.segment.subject@1", "image.geometry.crop-to-subject@1"):
                with self.subTest(ext=ext, cap=cap):
                    out_dir = os.path.join(self.tmp.name, f"out-{ext}-{cap[:-2]}")
                    os.makedirs(out_dir)
                    with self.assertRaisesRegex(ValueError, "single-frame"):
                        adapter.invoke({"capability": cap, "inputs": {"image": {"path": path, "format": ext}},
                                        "settings": {}, "output_dir": out_dir})
                    self.assertEqual(os.listdir(out_dir), [])

    def test_a_phone_photo_with_a_small_preview_is_still_read(self):
        path = os.path.join(self.tmp.name, "phone.jpg")
        with Image.open(self.img) as im:
            im.convert("RGB").save(path, "MPO", save_all=True, append_images=[Image.new("RGB", (16, 16), "red")])
        with Image.open(path) as photo:
            self.assertEqual((photo.format, photo.n_frames), ("MPO", 2))
        out_dir = os.path.join(self.tmp.name, "out-phone")
        os.makedirs(out_dir)
        cut = adapter.invoke({"capability": "image.background.remove@1", "inputs": {"image": {"path": path, "format": "jpg"}},
                              "settings": {}, "output_dir": out_dir})["outputs"]["image"]
        self.assertEqual((cut["props"]["width"], cut["props"]["height"]), (160, 160))

    def test_32_bit_grays_keep_their_brightness(self):
        def run(cap, path):
            res = adapter.invoke({"capability": cap, "inputs": {"image": {"path": path}}, "output_dir": self.tmp.name})
            with Image.open(res["outputs"]["image"]["path"]) as out:
                out.load()
                return out

        same = os.path.join(self.tmp.name, "gray16.png")
        Image.new("I;16", (64, 64), 32768).save(same)
        mask = run("image.background.remove@1", same).getchannel("A")
        for mode, value in (("I", 32768), ("F", 0.5)):
            with self.subTest(mode=mode):
                path = os.path.join(self.tmp.name, "deep.tif")
                Image.new(mode, (64, 64), value).save(path)
                cut = run("image.background.remove@1", path)
                self.assertEqual(cut.getpixel((32, 32))[:3], (128, 128, 128))
                self.assertEqual(list(cut.getchannel("A").get_flattened_data()), list(mask.get_flattened_data()))
                crop = run("image.geometry.crop-to-subject@1", path)     # keeps 16 bits, as for a 16-bit picture
                self.assertTrue(crop.mode.startswith("I"))
                self.assertAlmostEqual(crop.getpixel((crop.width // 2, crop.height // 2)), 32768, delta=1)

    def test_32_bit_values_without_a_known_brightness_are_refused(self):
        for mode, value, note in (("I", 70000, "0 to 65535"), ("I", -1, "0 to 65535"),
                                  ("F", 255.0, "0 is black"), ("F", float("nan"), "0 is black")):
            for cap in ("image.background.remove@1", "image.geometry.crop-to-subject@1"):
                with self.subTest(mode=mode, value=value, cap=cap):
                    path = os.path.join(self.tmp.name, "deep.tif")
                    Image.new(mode, (64, 64), value).save(path)
                    with self.assertRaisesRegex(ValueError, note):
                        adapter.invoke({"capability": cap, "inputs": {"image": {"path": path}},
                                        "output_dir": self.tmp.name})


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
