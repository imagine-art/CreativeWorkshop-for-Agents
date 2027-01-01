"""Provider tests: run inside the provider's own environment, against the protocol only.

    .cw/envs/pillow/bin/python -I providers/pillow/tests/test_adapter.py
"""
import io
import itertools
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib

from PIL import Image, ImageChops, ImageCms, ImageDraw, ImageEnhance, ImageOps, ImageStat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_sheet_panels import SheetPanelsTest  # noqa: E402,F401
from test_jigsaw import Jigsaw  # noqa: E402,F401

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def _open_copy(path):
    with Image.open(path) as im:
        im.load()
        return im.copy()


class Adapter(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.rgba = os.path.join(self.dir, "in.png")
        image = Image.new("RGBA", (40, 20), (10, 20, 30, 255))
        image.putpixel((0, 0), (0, 0, 0, 0))                  # one transparent pixel
        image.save(self.rgba)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def png(self, name, image):
        path = os.path.join(self.dir, name)
        image.save(path, "PNG")
        return path

    def invoke(self, capability, settings=None, path=None):
        return self.call({"method": "invoke", "params": {"capability": capability, "settings": settings or {},
                          "inputs": {"image": {"path": path or self.rgba, "format": "png"}},
                          "output_dir": self.dir}})[0]

    def test_an_animated_png_stays_a_png_when_its_colours_are_adjusted(self):
        frames = [Image.new("RGBA", (12, 8), (200, 40, 40, 128)), Image.new("RGBA", (12, 8), (40, 40, 200, 255))]
        path = os.path.join(self.dir, "moving.png")
        frames[0].save(path, "PNG", save_all=True, append_images=frames[1:], duration=[400, 900], loop=3)
        made = self.invoke("image.animated.color-adjust@1", {"brightness": 10}, path)["result"]["outputs"]["image"]
        self.assertEqual(made["format"], "png")
        with Image.open(made["path"]) as image:
            self.assertEqual((image.format, image.n_frames, image.info["loop"]), ("PNG", 2, 3))
            self.assertEqual(image.convert("RGBA").getpixel((0, 0))[3], 128)     # a GIF keeps no half transparency
            self.assertEqual(image.info["duration"], 400)
            image.seek(1)
            image.load()
            self.assertEqual(image.info["duration"], 900)

    def test_phone_photos_with_a_second_picture_are_photos(self):
        """Many phones put a depth map or a larger view behind the photo. That is no reason to refuse it."""
        path = os.path.join(self.dir, "phone.jpg")
        turned = Image.Exif()
        turned[274] = 6
        photo = Image.new("RGB", (60, 40), "red")
        photo.paste("blue", (0, 0, 30, 40))
        photo.save(path, "MPO", save_all=True, append_images=[Image.new("RGB", (30, 20), "lime")], exif=turned, quality=95)
        with Image.open(path) as image:
            self.assertEqual((image.format, image.n_frames), ("MPO", 2))
        for capability, settings, size in (("image.geometry.resize", {"width": 20, "height": 30, "fit": "stretch"}, (20, 30)),
                                           ("image.geometry.auto-orient", {}, (40, 60)),
                                           ("image.format.convert", {"format": "webp", "quality": 95}, (40, 60)),
                                           ("image.format.convert", {"format": "jpeg", "quality": 95}, (40, 60)),
                                           ("image.compress.web-budget", {}, (40, 60))):
            with self.subTest(capability, **settings):
                reply = self.invoke(capability, settings, path)
                self.assertNotIn("error", reply)
                with Image.open(reply["result"]["outputs"]["image"]["path"]) as image:
                    self.assertEqual((image.size, getattr(image, "n_frames", 1)), (size, 1))
                    top, bottom = (image.convert("RGB").getpixel((size[0] // 2, y)) for y in (3, size[1] - 4))
                self.assertGreater(top[2], 200)
                self.assertGreater(bottom[0], 200)
        properties = self.invoke("image.analyze.properties", {}, path)["result"]["outputs"]["properties"]["props"]
        self.assertEqual(properties["source_format"], "jpeg")

        # The two views of a stereo photo have the same size. One of them must not be dropped.
        stereo = os.path.join(self.dir, "stereo.jpg")
        photo.save(stereo, "MPO", save_all=True, append_images=[photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT)])
        for capability, settings in (("image.geometry.resize", {"width": 20, "height": 30, "fit": "stretch"}),
                                     ("image.geometry.auto-orient", {}), ("image.compress.web-budget", {}),
                                     ("image.format.convert", {"format": "webp", "quality": 95})):
            with self.subTest("stereo", capability=capability):
                self.assertIn("single-frame", self.invoke(capability, settings, stereo)["error"]["data"]["message"])

        # Some programs cut the second picture off and leave the note about it.
        with Image.open(stereo) as image, open(stereo, "rb") as f:
            image.seek(1)
            cut = f.read(image.offset)
        with open(stereo, "wb") as f:
            f.write(cut)
        for capability in ("image.geometry.auto-orient", "image.compress.web-budget"):
            with self.subTest("cut off", capability=capability):
                self.assertNotIn("error", self.invoke(capability, {}, stereo))

        # An animation still has frames to lose.
        moving = os.path.join(self.dir, "moving.gif")
        photo.save(moving, save_all=True, append_images=[Image.new("RGB", (60, 40), "lime")])
        for capability in ("image.geometry.auto-orient", "image.compress.web-budget"):
            self.assertIn("single-frame", self.invoke(capability, {}, moving)["error"]["data"]["message"])

    def test_slice_rejects_grids_that_need_empty_tiles(self):
        path = self.png("small.png", Image.new("RGB", (3, 2), "red"))
        for columns, rows in ((8, 1), (1, 3)):
            with self.subTest(columns=columns, rows=rows):
                settings = {"columns": columns, "rows": rows}
                response = self.invoke("image.geometry.slice", settings, path)
                self.assertNotIn("result", response)
                self.assertIn("3x2", response["error"]["data"]["message"])
                self.assertFalse(os.path.exists(os.path.join(self.dir, "tiles.zip")))
        settings = {"columns": 3, "rows": 2}
        archive = self.invoke("image.geometry.slice", settings, path)["result"]["outputs"]["archive"]
        self.assertEqual(archive["props"]["count"], 6)

    def test_jpeg_slice_tiles_flatten_transparency_onto_white(self):
        image = Image.new("RGBA", (32, 32), (255, 0, 0, 0))
        for x in range(16, 32):
            for y in range(32):
                image.putpixel((x, y), (255, 0, 0, 128))
        path = self.png("clear.png", image)
        result = self.invoke("image.geometry.slice", {"columns": 1, "rows": 1, "format": "jpeg"}, path)["result"]["outputs"]["archive"]
        with zipfile.ZipFile(result["path"]) as zf:
            tile = Image.open(io.BytesIO(zf.read("tile_r1_c1.jpg"))).convert("RGB")
        for pixel, expected in (((4, 16), (255, 255, 255)), ((27, 16), (255, 127, 127))):
            for got, want in zip(tile.getpixel(pixel), expected):
                self.assertLessEqual(abs(got - want), 6, (pixel, tile.getpixel(pixel)))

    def test_colour_profile_survives_edits_and_conversions(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for mode in ("RGB", "RGBA"):
            path = os.path.join(self.dir, f"wide-{mode}.png")
            Image.new(mode, (40, 40), "red").save(path, icc_profile=profile)
            for capability, settings in (
                ("image.geometry.pad", {}),
                ("image.composite.border", {}),
                ("image.composite.grid", {}),
                ("image.adjust.brightness-contrast", {"brightness": 1.1}),
                ("image.format.convert", {"format": "jpeg", "quality": 90}),
                ("image.format.convert", {"format": "webp", "quality": 90}),
            ):
                with self.subTest(mode=mode, capability=capability, settings=settings):
                    out = self.invoke(f"{capability}@1", settings, path)["result"]["outputs"]["image"]
                    self.assertEqual(_open_copy(out["path"]).info.get("icc_profile"), profile)

    def test_grid_of_images_with_different_profiles_has_none(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        path = os.path.join(self.dir, "wide.png")
        Image.new("RGB", (40, 40), "red").save(path, icc_profile=profile)
        other = self.png("plain.png", Image.new("RGB", (40, 40), "blue"))
        out = self.invoke("image.composite.grid@1", {"extra_images": other}, path)["result"]["outputs"]["image"]
        self.assertNotIn("icc_profile", _open_copy(out["path"]).info)

    def test_grid_accepts_commas_in_file_names(self):
        paths = [self.png(name, Image.new("RGB", (40, 20), colour))
                 for name, colour in (("a, b.png", (0, 0, 255)), ("c,d,e.png", (0, 255, 0)))]
        out = self.invoke("image.composite.grid@1", {"extra_images": ",".join(paths), "columns": 3, "rows": 1,
                                                     "gap": 0, "tile_width": 40})["result"]["outputs"]["image"]
        grid = _open_copy(out["path"]).convert("RGB")
        self.assertEqual([grid.getpixel((x, 10)) for x in (60, 100)], [(0, 0, 255), (0, 255, 0)])

    def test_grid_leaves_no_image_out(self):
        paths = [self.png(f"{i}.png", Image.new("RGB", (40, 40), (0, 0, 40 * i))) for i in range(1, 6)]

        def grid(count, **settings):
            return self.invoke("image.composite.grid@1", {"extra_images": ",".join(paths[:count]), "gap": 0,
                                                          "tile_width": 40, **settings})

        self.assertIn("6 images do not fit a grid of 2 columns and 2 rows. Use rows 3", grid(5)["error"]["message"])
        self.assertIn("2 images do not fit a grid of 1 columns and 1 rows. Use rows 2", grid(1, columns=1, rows=1)["error"]["message"])
        whole = _open_copy(grid(5, rows=3)["result"]["outputs"]["image"]["path"]).convert("RGB")
        self.assertEqual([whole.getpixel((20 + 40 * (i % 2), 10 + 20 * (i // 2)))[2] for i in range(1, 6)], [40, 80, 120, 160, 200])
        self.assertIn("result", grid(3))        # exactly full
        self.assertIn("result", grid(1))        # fewer images repeat, as before

    def test_grid_with_too_many_images_for_any_number_of_rows(self):
        extra = ",".join([self.rgba] * 12)
        error = self.invoke("image.composite.grid@1", {"extra_images": extra, "columns": 1, "rows": 12})["error"]["message"]
        self.assertIn("13 images do not fit", error)
        self.assertIn("Use more columns", error)

    def test_rounded_corners_are_smooth_and_alike(self):
        for size in ((120, 90), (121, 91)):
            for radius in (3, 30, 500):
                with self.subTest(size=size, radius=radius):
                    path = self.png("flat.png", Image.new("RGB", size, "red"))
                    out = self.invoke("image.composite.border@1", {"width": 0, "radius": radius}, path)["result"]["outputs"]["image"]
                    alpha = _open_copy(out["path"]).getchannel("A")
                    self.assertGreater(len(set(alpha.tobytes())), 3)        # soft steps, not only on and off
                    self.assertLess(alpha.getpixel((0, 0)), 16)
                    self.assertEqual(alpha.getpixel((size[0] // 2, size[1] // 2)), 255)
                    for turn in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                        self.assertEqual(alpha.transpose(turn).tobytes(), alpha.tobytes())
                    curve = min(radius, size[0] // 2, size[1] // 2)
                    if curve * 2 + 2 < size[0]:       # the straight edge between the corners is untouched
                        self.assertEqual(set(alpha.crop((curve + 1, 0, size[0] - curve - 1, 1)).tobytes()), {255})

    def test_webp_tiles_preserve_png_transparent_color(self):
        image = Image.new("RGB", (64, 48), "blue")
        image.paste("orange", (16, 12, 48, 36))
        image.save(self.rgba, transparency=(0, 0, 255))
        alpha = _open_copy(self.rgba).convert("RGBA").getchannel("A")
        settings = {"columns": 2, "rows": 1, "format": "webp"}
        archive = self.invoke("image.geometry.slice", settings)["result"]["outputs"]["archive"]
        with zipfile.ZipFile(archive["path"]) as zf:
            for col in (1, 2):
                tile = Image.open(io.BytesIO(zf.read(f"tile_r1_c{col}.webp")))
                expected = alpha.crop(((col - 1) * 32, 0, col * 32, 48))
                self.assertEqual(tile.convert("RGBA").getchannel("A").tobytes(), expected.tobytes())

    def test_png_slice_tiles_keep_transparency(self):
        path = self.png("clear.png", Image.new("RGBA", (8, 8), (255, 0, 0, 0)))
        result = self.invoke("image.geometry.slice", {"columns": 1, "rows": 1, "format": "png"}, path)["result"]["outputs"]["archive"]
        with zipfile.ZipFile(result["path"]) as zf:
            tile = Image.open(io.BytesIO(zf.read("tile_r1_c1.png")))
            self.assertEqual(tile.convert("RGBA").getpixel((4, 4))[3], 0)

    def test_apng_extraction_counts_only_playback_frames(self):
        poster, red, blue = [Image.new("RGB", (8, 8), color) for color in ("black", "red", "blue")]
        for separate in (True, False):
            frames = [poster, red, blue] if separate else [red, blue]
            frames[0].save(self.rgba, save_all=True, append_images=frames[1:],
                           default_image=separate, duration=[120, 300])
            for limit in (0, 1):
                with self.subTest(default_image=separate, max_frames=limit):
                    response = self.invoke("image.animated.extract-frames", {"max_frames": limit})
                    archive = response["result"]["outputs"]["archive"]
                    with zipfile.ZipFile(archive["path"]) as zf:
                        manifest = json.loads(zf.read("manifest.json"))
                        expected = [(red, 120), (blue, 300)][:limit or 2]
                        self.assertEqual(manifest["frame_count"], len(expected))
                        for i, (image, duration) in enumerate(expected):
                            entry = manifest["frames"][i]
                            self.assertEqual((entry["index"], entry["duration_ms"]), (i, duration))
                            self.assertEqual(entry["file"], f"frame_{i + 1:04d}.png")
                            actual = Image.open(io.BytesIO(zf.read(entry["file"])))
                            self.assertEqual(actual.convert("RGB").tobytes(), image.tobytes())

    def test_apng_poster_cannot_color_translucent_playback(self):
        red = Image.new("RGBA", (4, 4), (255, 0, 0, 128))
        green = Image.new("RGBA", (4, 4), (0, 255, 0, 128))
        for color in ("black", "blue"):
            poster = Image.new("RGBA", red.size, color)
            poster.save(self.rgba, save_all=True, default_image=True, append_images=[red, green],
                        duration=[120, 300], blend=[1, 1])
            for limit in (0, 1):
                with self.subTest(poster=color, max_frames=limit):
                    result = self.invoke("image.animated.extract-frames", {"max_frames": limit})
                    with zipfile.ZipFile(result["result"]["outputs"]["archive"]["path"]) as zf:
                        frames = json.loads(zf.read("manifest.json"))["frames"]
                        self.assertEqual([f["duration_ms"] for f in frames], [120] if limit else [120, 300])
                        expected = [red, Image.alpha_composite(red, green)]
                        for frame, wanted in zip(frames, expected):
                            image = _open_copy(io.BytesIO(zf.read(frame["file"])))
                            self.assertEqual(image.convert("RGBA").tobytes(), wanted.tobytes())

    def test_apng_disposal_uses_the_playback_canvas(self):
        poster, red, green = [Image.new("RGBA", (5, 5), color) for color in ("blue", "red", "green")]
        dot = Image.new("RGBA", red.size)
        dot.putpixel((2, 2), (255, 255, 255, 255))
        for disposal, background in ((1, (0, 0, 0, 0)), (2, (255, 0, 0, 255))):
            with self.subTest(disposal=disposal):
                poster.save(self.rgba, save_all=True, default_image=True, append_images=[red, green, dot],
                            duration=[100] * 3, blend=[0, 0, 1], disposal=[0, disposal, 0])
                result = self.invoke("image.animated.extract-frames", {})
                with zipfile.ZipFile(result["result"]["outputs"]["archive"]["path"]) as zf:
                    frame = _open_copy(io.BytesIO(zf.read("frame_0003.png"))).convert("RGBA")
                    self.assertEqual(frame.getpixel((0, 0)), background)
                    self.assertEqual(frame.getpixel((2, 2)), (255, 255, 255, 255))

    def test_exif_orientation_is_applied_before_editing(self):
        exif = Image.Exif()
        exif[274] = 6  # stored 40x20, shown 20x40
        photo = os.path.join(self.dir, "photo.jpg")
        Image.new("RGB", (40, 20), "red").save(photo, exif=exif)
        for capability, settings, size in (
                ("image.format.convert@1", {"format": "jpeg", "quality": 90}, (20, 40)),
                ("image.geometry.resize@1", {"width": 10}, (10, 20)),
                ("image.composite.blend@1", {"top_path": photo}, (20, 40))):
            with self.subTest(capability=capability):
                out = self.invoke(capability, settings, path=photo)["result"]["outputs"]["image"]
                self.assertEqual(_open_copy(out["path"]).size, size)

    def test_exif_orientation_is_applied_to_reports_and_frames(self):
        exif = Image.Exif()
        exif[274] = 6  # stored 40x20, shown 20x40
        photo, frames = os.path.join(self.dir, "photo.jpg"), os.path.join(self.dir, "frames.zip")
        Image.new("RGB", (40, 20), "red").save(photo, exif=exif)
        with zipfile.ZipFile(frames, "w") as zf:
            zf.write(photo, "1.jpg")
        props = self.invoke("image.analyze.properties@1", path=photo)["result"]["outputs"]["properties"]["props"]
        self.assertEqual((props["width"], props["height"], props["source_format"]), (20, 40, "jpeg"))
        histogram = self.invoke("image.analyze.histogram@1", path=photo)["result"]["outputs"]["histogram"]["path"]
        with open(histogram, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual((data["width"], data["height"]), (20, 40))
        archive = self.invoke("image.animated.extract-frames@1", {"format": "png"}, photo)["result"]["outputs"]["archive"]
        with zipfile.ZipFile(archive["path"]) as zf, Image.open(io.BytesIO(zf.read("frame_0001.png"))) as im:
            self.assertEqual(im.size, (20, 40))
        for capability, port in (("image.animated.assemble@1", "image"), ("animation.sprite.pack@1", "sprite_sheet")):
            with self.subTest(capability=capability):
                out = self.call({"method": "invoke", "params": {
                    "capability": capability, "settings": {}, "inputs": {"frames": {"path": frames}},
                    "output_dir": self.dir}})[0]["result"]["outputs"][port]
                self.assertEqual((out["props"]["width"], out["props"]["height"]), (20, 40))

    def test_describe_lists_bindings(self):
        result = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(result["provider"], "pillow")
        self.assertIn("image.adjust.invert@1", result["bindings"])
        self.assertIn("image.web.icon-set@1", result["bindings"])

    def test_icon_set_centers_the_logo_at_every_size(self):
        pixel = (255, 0, 0, 128)
        path = self.png("logo.png", Image.new("RGBA", (40, 20), pixel))
        out = self.invoke("image.web.icon-set@1", path=path)["result"]["outputs"]["archive"]
        self.assertEqual(out["format"], "zip")
        sizes = {"favicon-16x16.png": 16, "favicon-32x32.png": 32, "apple-touch-icon.png": 180,
                 "android-chrome-192x192.png": 192, "android-chrome-512x512.png": 512}
        with zipfile.ZipFile(out["path"]) as archive:
            self.assertCountEqual(archive.namelist(), [*sizes, "favicon.ico"])
            for name, size in sizes.items():
                with self.subTest(name=name), Image.open(io.BytesIO(archive.read(name))) as icon:
                    self.assertEqual(icon.format, "PNG")
                    self.assertEqual(icon.size, (size, size))
                    self.assertEqual(icon.getbbox(), (0, size // 4, size, 3 * size // 4))
                    self.assertEqual(icon.getpixel((size // 2, size // 2)), pixel)
            with Image.open(io.BytesIO(archive.read("favicon.ico"))) as ico:
                self.assertEqual(ico.format, "ICO")
                self.assertEqual(ico.info["sizes"], {(16, 16), (32, 32), (48, 48)})
                for size in (16, 32, 48):
                    ico.size = (size, size)
                    self.assertEqual(ico.getbbox(), (0, size // 4, size, 3 * size // 4))
                    self.assertEqual(ico.getpixel((size // 2, size // 2)), pixel)

    def test_icon_set_pads_and_blends_the_logo_once(self):
        path = self.png("tall.png", Image.new("RGBA", (4, 8), (255, 0, 0, 128)))
        settings = {"background": "#0000ff", "padding": 25}
        out = self.invoke("image.web.icon-set@1", settings, path)["result"]["outputs"]["archive"]
        with zipfile.ZipFile(out["path"]) as archive:
            with Image.open(io.BytesIO(archive.read("favicon-32x32.png"))) as icon:
                self.assertEqual(icon.getpixel((12, 7)), (0, 0, 255, 255))
                self.assertEqual(icon.getpixel((11, 8)), (0, 0, 255, 255))
                self.assertEqual(icon.getpixel((12, 8)), (128, 0, 127, 255))
                self.assertEqual(icon.getpixel((19, 23)), (128, 0, 127, 255))
                self.assertEqual(icon.getpixel((20, 24)), (0, 0, 255, 255))

    def test_icon_set_scales_16_bit_grays_after_matching_transparency(self):
        logo = Image.new("I;16", (32, 32), 32768)
        logo.putpixel((0, 0), 32769)
        logo.putpixel((1, 0), 16384)
        logo.putpixel((2, 0), 0)
        path = os.path.join(self.dir, "gray.png")
        for transparent in (None, 32769):
            with self.subTest(transparent=transparent):
                logo.save(path, transparency=transparent)
                out = self.invoke("image.web.icon-set@1", path=path)["result"]["outputs"]["archive"]
                with zipfile.ZipFile(out["path"]) as archive:
                    with Image.open(io.BytesIO(archive.read("favicon-32x32.png"))) as icon:
                        self.assertEqual(icon.getpixel((0, 0))[3], 255 if transparent is None else 0)
                        self.assertEqual(icon.getpixel((1, 0)), (64, 64, 64, 255))
                        self.assertEqual(icon.getpixel((2, 0)), (0, 0, 0, 255))
                        self.assertEqual(icon.getpixel((16, 16)), (128, 128, 128, 255))

    def test_icon_set_is_reproducible(self):
        def generate():
            out = self.invoke("image.web.icon-set@1")["result"]["outputs"]["archive"]
            with open(out["path"], "rb") as f:
                return f.read()
        self.assertEqual(generate(), generate())

    def test_icon_set_rejects_invalid_input(self):
        with open(self.rgba, "wb") as f:
            f.write(b"not an image")
        result = self.invoke("image.web.icon-set@1")
        self.assertEqual(result["error"]["data"]["code"], "provider.failed")
        self.assertFalse(any(name.endswith(".zip") for name in os.listdir(self.dir)))

    def test_invert_keeps_transparency(self):
        out = self.invoke("image.adjust.invert@1")["result"]["outputs"]["image"]
        image = _open_copy(out["path"])
        self.assertEqual(image.getpixel((0, 0))[3], 0)
        self.assertEqual(image.getpixel((1, 1)), (245, 235, 225, 255))

    def test_layers_and_sprites_apply_alpha_once(self):
        pixel = (255, 0, 0, 128)
        red = self.png("red.png", Image.new("RGBA", (40, 20), pixel))
        clear = self.png("clear.png", Image.new("RGBA", (40, 20)))
        for op, path, settings in (
            ("grid", red, {"tile_width": 40, "background": "transparent"}),
            ("overlay", clear, {"overlay_path": red, "opacity": 1, "scale": 1, "margin": 0}),
            ("blend", red, {"top_path": clear, "opacity": 1}),
        ):
            with self.subTest(op=op):
                out = self.invoke(f"image.composite.{op}@1", settings, path)["result"]["outputs"]["image"]
                self.assertEqual(_open_copy(out["path"]).getpixel((0, 0)), pixel)

        frames = os.path.join(self.dir, "sprites.zip")
        with zipfile.ZipFile(frames, "w") as archive:
            archive.write(red, "red.png")
        result = self.call({"method": "invoke", "params": {
            "capability": "animation.sprite.pack@1", "inputs": {"frames": {"path": frames}},
            "output_dir": self.dir,
        }})[0]["result"]["outputs"]["sprite_sheet"]
        self.assertEqual(_open_copy(result["path"]).getpixel((0, 0)), pixel)

    def test_resampling_a_transparent_color_matches_explicit_alpha(self):
        image = Image.new("RGB", (78, 56), "blue")
        image.paste("red", (14, 10, 64, 46))
        image.save(self.rgba, transparency=(0, 0, 255))
        explicit = self.png("explicit.png", _open_copy(self.rgba).convert("RGBA"))
        for op, settings in (("resize", {"width": 39}), ("scale", {"factor": 0.5}),
                             ("rotate", {"degrees": 45, "expand": True})):
            with self.subTest(operation=op):
                results = []
                for path in (self.rgba, explicit):
                    out = self.invoke("image.geometry." + op, settings, path)["result"]["outputs"]["image"]
                    results.append(_open_copy(out["path"]).convert("RGBA"))
                self.assertEqual(results[0], results[1])

    def test_invert_keeps_a_png_transparent_color(self):
        image = Image.new("RGB", (2, 1), (10, 20, 30))
        image.putpixel((1, 0), (40, 50, 60))
        image.save(self.rgba, transparency=(10, 20, 30))
        out = self.invoke("image.adjust.invert@1")["result"]["outputs"]["image"]
        alpha = _open_copy(out["path"]).convert("RGBA").getchannel("A")
        self.assertEqual(alpha.tobytes(), bytes([0, 255]))

    def test_webp_conversion_preserves_png_transparent_color(self):
        image = Image.new("RGB", (2, 1), (10, 20, 30))
        image.putpixel((1, 0), (40, 50, 60))
        image.save(self.rgba, transparency=(10, 20, 30))
        settings = {"format": "webp", "quality": 90}
        out = self.invoke("image.format.convert@1", settings)["result"]["outputs"]["image"]
        alpha = _open_copy(out["path"]).convert("RGBA").getchannel("A")
        self.assertEqual(alpha.tobytes(), bytes([0, 255]))

    def test_jpeg_flattens_transparency_onto_white(self):
        out = self.invoke("image.format.convert@1", {"format": "jpeg", "quality": 90})["result"]["outputs"]["image"]
        self.assertEqual(_open_copy(out["path"]).mode, "RGB")

    def test_overlay_margin_only_offsets_corner_positions(self):
        base = self.png("base.png", Image.new("RGB", (100, 100), "red"))
        logo = self.png("logo.png", Image.new("RGB", (100, 100), "blue"))
        for position, scale, box in (
            ("center", 1, (0, 0, 100, 100)),
            ("center", 0.9, (5, 5, 95, 95)),
            ("bottom-right", 0.5, (34, 34, 84, 84)),
        ):
            with self.subTest(position=position, scale=scale):
                settings = {"overlay_path": logo, "position": position, "scale": scale, "opacity": 1}
                out = self.invoke("image.composite.overlay@1", settings, base)["result"]["outputs"]["image"]
                self.assertEqual(_open_copy(out["path"]).getchannel("B").getbbox(), box)

    def overlaid(self, base, overlay, **settings):
        out = self.invoke("image.composite.overlay@1", {"overlay_path": overlay, "opacity": 1, **settings}, base)
        return _open_copy(out["result"]["outputs"]["image"]["path"])

    def test_overlay_is_never_cut_off_or_lost(self):
        base = self.png("base.png", Image.new("RGB", (400, 200), "white"))
        frame = Image.new("RGBA", (400, 200), (0, 0, 0, 0))
        ImageDraw.Draw(frame).rectangle((0, 0, 399, 199), outline="red", width=4)
        frame = self.png("frame.png", frame)
        logo, tall = (self.png(name, Image.new("RGB", size, "black")) for name, size in (("logo.png", (100, 100)), ("tall.png", (50, 400))))
        corners = ("top-left", "top-right", "bottom-left", "bottom-right")
        for position in (*corners, "center"):
            with self.subTest(position=position):
                whole = self.overlaid(base, frame, position=position, scale=1)       # with the usual margin of 16
                for at in ((0, 0), (399, 0), (0, 199), (399, 199)):
                    self.assertEqual(whole.getpixel(at), (255, 0, 0))
                for overlay, scale, margin, size in ((tall, 0.25, 16, (25, 200)), (logo, 0.45, 40, (180, 180)),
                                                     (logo, 0.1, 500, (40, 40)), (logo, 0.1, 16, (40, 40))):
                    ink = ImageOps.invert(self.overlaid(base, overlay, position=position, scale=scale, margin=margin).convert("L")).getbbox()
                    self.assertIsNotNone(ink)
                    self.assertEqual((ink[2] - ink[0], ink[3] - ink[1]), size)
        ink = ImageOps.invert(self.overlaid(base, logo, position="bottom-right", scale=0.1).convert("L")).getbbox()
        self.assertEqual(ink, (344, 144, 384, 184))       # with room enough, the margin is as asked
        ink = ImageOps.invert(self.overlaid(base, logo, position="top-left", scale=2).convert("L")).getbbox()
        self.assertEqual(ink, (0, 0, 400, 200))            # larger than the picture on purpose

    def test_an_added_picture_keeps_its_colours(self):
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        turned = srgb.replace(b"rXYZ", b"????", 1).replace(b"gXYZ", b"rXYZ", 1).replace(b"????", b"gXYZ", 1)     # its red is our green
        red = Image.new("RGB", (40, 40), (255, 0, 0))
        paths = {}
        for name, profile in (("plain", None), ("srgb", srgb), ("turned", turned), ("damaged", srgb[:40] + b"\0" * 60)):
            paths[name] = os.path.join(self.dir, name + ".png")
            red.save(paths[name], **({"icc_profile": profile} if profile else {}))
        for capability, setting, more in (("image.composite.overlay@1", "overlay_path", {"scale": 1, "opacity": 1}),
                                          ("image.composite.blend@1", "top_path", {"mode": "lighten", "opacity": 1})):
            for base, added, expected in (("turned", "plain", (0, 255, 0)), ("turned", "srgb", (0, 255, 0)), ("plain", "turned", (0, 255, 0)),
                                          ("turned", "turned", (255, 0, 0)), ("plain", "srgb", (255, 0, 0)), ("plain", "plain", (255, 0, 0)),
                                          ("plain", "damaged", (255, 0, 0))):
                with self.subTest(capability=capability, base=base, added=added):
                    if "blend" in capability and expected != (255, 0, 0):
                        expected = (255, 255, 0)            # the lightest of both, and the base is red in its own space
                    out = self.invoke(capability, {setting: paths[added], **more}, paths[base])["result"]["outputs"]["image"]
                    for value, wanted in zip(_open_copy(out["path"]).getpixel((20, 20)), expected):
                        self.assertAlmostEqual(value, wanted, delta=3)

    def dpi_of(self, source):
        """The resolution that a file states, in whole numbers. Pillow says 1 when a TIFF states none."""
        dpi = _open_copy(source).info.get("dpi")
        return tuple(round(float(n)) for n in dpi) if dpi and dpi[0] > 1 else None

    def test_every_edit_keeps_the_print_size(self):
        path = os.path.join(self.dir, "scan.png")
        Image.radial_gradient("L").resize((300, 200)).convert("RGB").save(path, dpi=(300, 300))
        edits = {"geometry.scale": {"factor": 2}, "geometry.resize": {"width": 30}, "geometry.rotate": {"degrees": 10, "expand": True},
                 "geometry.crop": {"aspect": 1}, "geometry.flip": {}, "geometry.trim": {}, "geometry.auto-orient": {}, "geometry.pad": {},
                 "adjust.invert": {}, "adjust.grayscale": {}, "adjust.posterize": {"bits": 4}, "adjust.auto-enhance": {},
                 "adjust.brightness-contrast": {}, "adjust.curves": {}, "adjust.hue-saturation": {}, "adjust.levels": {}, "adjust.threshold": {},
                 "adjust.tint": {}, "adjust.white-balance": {}, "filter.blur": {"radius": 2}, "filter.sharpen": {}, "filter.pixelate": {},
                 "filter.glitch": {},
                 "filter.vignette": {}, "color.convert-profile": {"target": "lab"}, "composite.border": {}, "composite.blend": {},
                 "composite.grid": {}, "composite.mask": {}, "composite.overlay": {}, "composite.text": {}, "composite.watermark": {}}
        for name, settings in edits.items():
            with self.subTest(edit=name):
                reply = self.invoke(f"image.{name}@1", settings, path)
                self.assertIn("result", reply, reply)
                self.assertEqual(self.dpi_of(reply["result"]["outputs"]["image"]["path"]), (300, 300))

    def test_converted_and_sliced_pictures_keep_the_print_size(self):
        for name in ("scan.png", "scan.jpg", "scan.tif"):
            path = os.path.join(self.dir, name)
            Image.new("RGB", (60, 40), "red").save(path, dpi=(300, 150))
            for fmt in ("png", "jpeg", "tiff", "webp"):
                with self.subTest(source=name, fmt=fmt):
                    out = self.invoke("image.format.convert@1", {"format": fmt, "quality": 90}, path)["result"]["outputs"]["image"]
                    self.assertEqual(self.dpi_of(out["path"]), None if fmt == "webp" else (300, 150))
            for fmt in ("png", "jpeg"):
                archive = self.invoke("image.geometry.slice@1", {"format": fmt}, path)["result"]["outputs"]["archive"]["path"]
                with zipfile.ZipFile(archive) as tiles:
                    pictures = [tiles.read(tile) for tile in tiles.namelist() if not tile.endswith(".json")]
                self.assertEqual([self.dpi_of(io.BytesIO(picture)) for picture in pictures], [(300, 150)] * 4)

    def test_print_size_follows_a_turned_picture(self):
        exif = Image.Exif()
        exif[274] = 6       # stored on its side
        for name in ("turned.jpg", "turned.tif", "turned.png"):
            path = os.path.join(self.dir, name)
            Image.new("RGB", (60, 40), "red").save(path, dpi=(300, 150), exif=exif)
            out = self.invoke("image.format.convert@1", {"format": "png", "quality": 90}, path)["result"]["outputs"]["image"]
            self.assertEqual(((out["props"]["width"], out["props"]["height"]), self.dpi_of(out["path"])), ((40, 60), (150, 300)), name)
        path = os.path.join(self.dir, "flat.png")
        Image.new("RGB", (60, 40), "red").save(path, dpi=(300, 150))
        for degrees, expected in ((90, (150, 300)), (-90, (150, 300)), (180, (300, 150)), (0, (300, 150)), (30, None)):
            out = self.invoke("image.geometry.rotate@1", {"degrees": degrees, "expand": True}, path)["result"]["outputs"]["image"]
            self.assertEqual(self.dpi_of(out["path"]), expected, degrees)

    def test_no_print_size_is_made_up(self):
        for name, options in (("plain.png", {}), ("plain.jpg", {}), ("plain.tif", {}), ("unknown.jpg", {"dpi": (1, 1)})):
            path = os.path.join(self.dir, name)
            Image.new("RGB", (60, 40), "red").save(path, **options)
            for fmt in ("png", "jpeg", "tiff"):
                with self.subTest(source=name, fmt=fmt):
                    out = self.invoke("image.format.convert@1", {"format": fmt, "quality": 90}, path)["result"]["outputs"]["image"]
                    self.assertIsNone(self.dpi_of(out["path"]))

    def test_transparent_padding_and_border_keep_partial_alpha(self):
        pixel = (220, 80, 40, 128)
        path = self.png("translucent.png", Image.new("RGBA", (1, 1), pixel))
        for cap, key in (("image.geometry.pad@1", "padding"), ("image.composite.border@1", "width")):
            with self.subTest(cap=cap):
                res = self.invoke(cap, {key: 1, "color": "transparent"}, path)
                image = _open_copy(res["result"]["outputs"]["image"]["path"])
                self.assertEqual(image.getpixel((1, 1)), pixel)

    def test_rounded_border_rounds_the_outer_corners(self):
        path = self.png("square.png", Image.new("RGB", (40, 40), (10, 20, 30)))
        res = self.invoke("image.composite.border@1", {"width": 8, "radius": 16, "color": "#ffffff"}, path)
        image = _open_copy(res["result"]["outputs"]["image"]["path"]).convert("RGBA")
        self.assertEqual(image.getpixel((0, 0))[3], 0)
        self.assertEqual(image.getpixel((28, 0)), (255, 255, 255, 255))

    def test_rotate_preserves_16_bit_brightness(self):
        for value in (32768, 49152, 65535):
            path = self.png("gray.png", Image.new("I;16", (83, 59), value))
            for angle in (45, 90):
                with self.subTest(value=value, angle=angle):
                    settings = {"degrees": angle, "expand": True}
                    out = self.invoke("image.geometry.rotate", settings, path)["result"]["outputs"]["image"]
                    with Image.open(out["path"]) as result:
                        self.assertEqual(result.mode, "I;16")
                        self.assertEqual(result.getpixel((result.width // 2, result.height // 2)), value)

    def test_crop_by_box_keeps_only_that_rectangle(self):
        out = self.invoke("image.geometry.crop@1", {"box": "4, 2, 10, 6", "aspect": 1, "gravity": "center"})
        image = _open_copy(out["result"]["outputs"]["image"]["path"])
        self.assertEqual(image.size, (10, 6))
        self.assertEqual(image.getpixel((0, 0)), (10, 20, 30, 255))

    def test_crop_by_box_is_clamped_to_the_image(self):
        out = self.invoke("image.geometry.crop@1", {"box": "-5,-5,12,9", "aspect": 1, "gravity": "center"})
        self.assertEqual(_open_copy(out["result"]["outputs"]["image"]["path"]).size, (7, 4))

    def test_crop_by_aspect_and_gravity(self):
        left = self.invoke("image.geometry.crop@1", {"box": "", "aspect": 1, "gravity": "top-left"})
        image = _open_copy(left["result"]["outputs"]["image"]["path"])
        self.assertEqual(image.size, (20, 20))
        self.assertEqual(image.getpixel((0, 0))[3], 0)         # the transparent corner was kept
        right = self.invoke("image.geometry.crop@1", {"box": "", "aspect": 1, "gravity": "bottom-right"})
        self.assertEqual(_open_copy(right["result"]["outputs"]["image"]["path"]).getpixel((0, 0)), (10, 20, 30, 255))

    def test_crop_to_wide_aspect_keeps_the_full_height(self):
        out = self.invoke("image.geometry.crop@1", {"box": "", "aspect": 16 / 9, "gravity": "center"})
        self.assertEqual(_open_copy(out["result"]["outputs"]["image"]["path"]).size, (36, 20))

    def test_crop_rejects_a_box_that_misses_the_image(self):
        response = self.invoke("image.geometry.crop@1", {"box": "100,100,10,10", "aspect": 1, "gravity": "center"})
        self.assertEqual(response["error"]["data"]["code"], "provider.failed")
        self.assertIn("does not overlap", response["error"]["message"])

    def test_flip_mirrors_each_direction(self):
        across = self.invoke("image.geometry.flip@1", {"direction": "horizontal"})["result"]["outputs"]["image"]
        image = _open_copy(across["path"])
        self.assertEqual(image.getpixel((39, 0))[3], 0)
        self.assertEqual(image.getpixel((0, 0)), (10, 20, 30, 255))
        down = self.invoke("image.geometry.flip@1", {"direction": "vertical"})["result"]["outputs"]["image"]
        self.assertEqual(_open_copy(down["path"]).getpixel((0, 19))[3], 0)

    def test_trim_removes_a_solid_border(self):
        picture = Image.new("RGB", (40, 20), (255, 255, 255))
        picture.paste(Image.new("RGB", (20, 10), (200, 0, 0)), (10, 5))
        path = self.png("bordered.png", picture)
        out = self.invoke("image.geometry.trim@1", {"tolerance": 0}, path)["result"]["outputs"]["image"]
        self.assertEqual(_open_copy(out["path"]).size, (20, 10))

    def test_trim_removes_transparent_margins(self):
        picture = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
        picture.paste(Image.new("RGBA", (20, 10), (10, 20, 30, 255)), (8, 4))
        path = self.png("margin.png", picture)
        out = self.invoke("image.geometry.trim@1", {"tolerance": 0}, path)["result"]["outputs"]["image"]
        self.assertEqual(_open_copy(out["path"]).size, (20, 10))

    def test_trim_removes_a_solid_border_from_opaque_rgba(self):
        picture = Image.new("RGBA", (40, 20), (255, 255, 255, 255))
        picture.paste(Image.new("RGBA", (20, 10), (200, 0, 0, 255)), (10, 5))
        path = self.png("bordered-rgba.png", picture)
        out = self.invoke("image.geometry.trim@1", {"tolerance": 0}, path)["result"]["outputs"]["image"]
        self.assertEqual(_open_copy(out["path"]).size, (20, 10))

    def test_auto_threshold_splits_a_bimodal_image(self):
        picture = Image.new("RGB", (40, 20), (50, 50, 50))
        picture.paste(Image.new("RGB", (20, 20), (200, 200, 200)), (20, 0))
        path = self.png("bimodal.png", picture)
        out = self.invoke("image.adjust.threshold@1", {"auto": True}, path)["result"]["outputs"]["image"]
        image = _open_copy(out["path"])
        self.assertEqual(image.getpixel((0, 0)), 0)
        self.assertEqual(image.getpixel((39, 0)), 255)

    def test_typeset_aligns_center_and_right(self):
        txt_file = os.path.join(self.dir, "lines.txt")
        with open(txt_file, "w") as f:
            f.write("Hello\nworld!")
        for align in ("center", "right"):
            res = self.call({"method": "invoke", "params": {
                "capability": "design.typeset.text-image@1",
                "settings": {"size": 24, "color": "#111111", "background": "#ffffff",
                             "padding": 16, "align": align},
                "inputs": {"text": {"path": txt_file, "format": "txt"}},
                "output_dir": self.dir,
            }})[0]
            self.assertIn("result", res, (align, res))
            image = _open_copy(res["result"]["outputs"]["image"]["path"])
            self.assertGreater(image.width, 32)
            self.assertGreater(image.height, 32)

    def test_unsupported_capability_is_an_error_not_a_crash(self):
        response = self.invoke("image.nope@1")
        self.assertEqual(response["error"]["data"]["code"], "provider.unsupported")

    def test_brightness_contrast_and_hue_saturation(self):
        bright = self.invoke("image.adjust.brightness-contrast@1", {"brightness": 2.0, "contrast": 1.0})
        px = _open_copy(bright["result"]["outputs"]["image"]["path"]).getpixel((1, 1))
        self.assertGreater(px[0], 10)
        self.assertEqual(_open_copy(bright["result"]["outputs"]["image"]["path"]).getpixel((0, 0))[3], 0)

        desat = self.invoke("image.adjust.hue-saturation@1", {"hue": 60, "saturation": 0.0})
        px2 = _open_copy(desat["result"]["outputs"]["image"]["path"]).getpixel((1, 1))
        self.assertEqual(px2[0], px2[1])
        self.assertEqual(px2[1], px2[2])

    def test_contrast_ignores_hidden_pixels(self):
        def edited(image):
            out = self.invoke("image.adjust.brightness-contrast@1", {"contrast": 1.8}, self.png("logo.png", image))
            return _open_copy(out["result"]["outputs"]["image"]["path"])
        logo = Image.new("RGB", (20, 20), (150, 110, 90))
        logo.paste((40, 60, 80), (0, 0, 10, 20))
        expected = ImageEnhance.Contrast(logo).enhance(1.8)
        self.assertEqual(edited(logo).tobytes(), expected.tobytes())
        for hidden in ((0, 0, 0, 0), (255, 255, 255, 0)):
            with self.subTest(hidden=hidden):
                image = Image.new("RGBA", (60, 60), hidden)
                image.paste(logo, (20, 20))
                result = edited(image)
                self.assertEqual(result.crop((20, 20, 40, 40)).convert("RGB").tobytes(), expected.tobytes())
                self.assertEqual(result.getpixel((0, 0))[3], 0)
        self.assertEqual(edited(Image.new("RGBA", (4, 4), (0, 0, 0, 0))).getchannel("A").getextrema(), (0, 0))

    def test_levels_curves_threshold_tint_wb_and_auto_enhance(self):
        for cap, settings in (
            ("image.adjust.auto-enhance@1", {"mode": "autocontrast", "cutoff": 1}),
            ("image.adjust.curves@1", {"points": "0:0,128:180,255:255", "channel": "all"}),
            ("image.adjust.levels@1", {"black": 5, "white": 240, "gamma": 1.2, "channel": "all"}),
            ("image.adjust.threshold@1", {"level": 128, "auto": True}),
            ("image.adjust.tint@1", {"preset": "sepia", "black": "#000000", "white": "#ffffff", "mid": ""}),
            ("image.adjust.white-balance@1", {"method": "gray-world", "strength": 1.0}),
        ):
            res = self.invoke(cap, settings)
            self.assertIn("result", res, (cap, res))
            self.assertEqual(_open_copy(res["result"]["outputs"]["image"]["path"]).size, (40, 20))

    def test_lab_never_silently_drops_transparency(self):
        response = self.invoke("image.color.convert-profile@1", {"target": "lab"})
        self.assertIn("transparency", response["error"]["message"])

    def test_lab_profile_is_preserved_in_tiff_and_converts_back(self):
        photo = self.png("color.png", Image.new("RGB", (4, 2), (200, 100, 80)))
        cap = "image.color.convert-profile@1"
        lab = self.invoke(cap, {"target": "lab"}, photo)["result"]["outputs"]["image"]
        self.assertEqual(lab["format"], "tiff")
        image = _open_copy(lab["path"])
        self.assertEqual(image.mode, "LAB")
        self.assertIn("icc_profile", image.info)
        rgb = self.invoke(cap, {"target": "srgb"}, lab["path"])["result"]["outputs"]["image"]
        self.assertEqual(rgb["props"]["mode"], "RGB")
        pixel = _open_copy(rgb["path"]).getpixel((0, 0))
        for actual, expected in zip(pixel, (200, 100, 80)):
            self.assertAlmostEqual(actual, expected, delta=3)

    def test_filters_and_profile_conversion(self):
        for cap, settings in (
            ("image.filter.sharpen@1", {"radius": 2.0, "percent": 150, "threshold": 3}),
            ("image.filter.pixelate@1", {"block_size": 8}),
            ("image.filter.vignette@1", {"strength": 0.5, "radius": 0.85}),
            ("image.color.convert-profile@1", {"target": "srgb", "intent": "perceptual"}),
            ("image.geometry.auto-orient@1", {}),
        ):
            res = self.invoke(cap, settings)
            self.assertIn("result", res, (cap, res))
            self.assertEqual(_open_copy(res["result"]["outputs"]["image"]["path"]).size, (40, 20))

    def test_pad_border_text_and_watermark(self):
        padded = self.invoke("image.geometry.pad@1", {"padding": 10, "width": 0, "height": 0, "aspect": "", "color": "#ffffff"})
        self.assertEqual(_open_copy(padded["result"]["outputs"]["image"]["path"]).size, (60, 40))

        bordered = self.invoke("image.composite.border@1", {"width": 5, "color": "#000000", "radius": 4})
        self.assertEqual(_open_copy(bordered["result"]["outputs"]["image"]["path"]).size, (50, 30))

        txt = self.invoke("image.composite.text@1", {
            "text": "Hi", "size": 12, "color": "#ffffff", "stroke_width": 1,
            "stroke_color": "#000000", "position": "center", "margin": 2,
        })
        self.assertIn("result", txt)

        wm = self.invoke("image.composite.watermark@1", {
            "text": "DEMO", "opacity": 0.4, "size": 12, "color": "#ffffff", "placement": "tiled",
        })
        self.assertIn("result", wm)

    def test_pad_rejects_invalid_aspect_ratios_cleanly(self):
        for aspect in ("1:0", "nan", "inf", "inf:1"):
            with self.subTest(aspect=aspect):
                response = self.invoke("image.geometry.pad@1", {"aspect": aspect})
                self.assertEqual(response["error"]["data"]["code"], "provider.failed")
                self.assertIn("invalid aspect ratio", response["error"]["message"])
                self.assertIn("use e.g. 1:1 or 16:9", response["error"]["message"])

    def test_blur_does_not_darken_transparent_edges(self):
        image = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
        image.paste((255, 0, 0, 255), (20, 20, 40, 40))
        out = self.invoke("image.filter.blur@1", {"radius": 4}, self.png("logo.png", image))["result"]["outputs"]["image"]
        red, green, blue, alpha = _open_copy(out["path"]).getpixel((20, 30))
        self.assertGreater(red, 250)
        self.assertEqual((green, blue), (0, 0))
        self.assertTrue(100 < alpha < 160, alpha)

    def test_palette_ignores_transparent_pixels(self):
        image = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
        image.paste((220, 30, 30, 255), (0, 0, 10, 10))
        out = self.invoke("image.analyze.palette@1", path=self.png("logo.png", image))
        self.assertEqual(out["result"]["outputs"]["palette"]["props"]["colors"], ["#dc1e1e"])

    def test_mask_keeps_existing_transparency(self):
        image = Image.new("RGBA", (20, 20), (255, 0, 0, 0))
        image.paste((0, 255, 0, 255), (10, 0, 20, 20))
        path = self.png("cutout.png", image)
        for level, invert in ((255, False), (0, True)):
            with self.subTest(invert=invert):
                mask = self.png("mask.png", Image.new("L", (20, 20), level))
                out = self.invoke("image.composite.mask@1", {"mask_path": mask, "invert": invert}, path)
                alpha = _open_copy(out["result"]["outputs"]["image"]["path"]).getchannel("A")
                self.assertEqual((alpha.getpixel((2, 10)), alpha.getpixel((15, 10))), (0, 255))

    def test_mask_hides_where_the_mask_is_transparent(self):
        photo = self.png("photo.png", Image.new("RGB", (30, 10), "red"))
        shape = Image.new("RGBA", (30, 10), (255, 255, 255, 0))
        shape.paste((255, 255, 255, 128), (10, 0, 20, 10))
        shape.paste((255, 255, 255, 255), (20, 0, 30, 10))
        for invert, expected in ((False, (0, 128, 255)), (True, (255, 127, 0))):
            with self.subTest(invert=invert):
                out = self.invoke("image.composite.mask@1", {"mask_path": self.png("shape.png", shape), "invert": invert}, photo)
                alpha = _open_copy(out["result"]["outputs"]["image"]["path"]).getchannel("A")
                for x, level in zip((3, 15, 27), expected):
                    self.assertAlmostEqual(alpha.getpixel((x, 5)), level, delta=1)

    def test_histogram_palette_and_typeset_text(self):
        hist_out = self.invoke("image.analyze.histogram@1")["result"]["outputs"]["histogram"]
        with open(hist_out["path"], encoding="utf-8") as f:
            hist = json.load(f)
        self.assertEqual(len(hist["channels"]["red"]["histogram"]), 256)

        pal_out = self.invoke("image.analyze.palette@1", {"colors": 4})["result"]["outputs"]["palette"]
        with open(pal_out["path"], encoding="utf-8") as f:
            pal = json.load(f)
        self.assertGreaterEqual(pal["count"], 1)
        self.assertTrue(pal["colors"][0]["hex"].startswith("#"))

        txt_file = os.path.join(self.dir, "hello.txt")
        with open(txt_file, "w", encoding="utf-8") as f:
            f.write("Hello world")
        res = self.call({"method": "invoke", "params": {
            "capability": "design.typeset.text-image@1",
            "settings": {"size": 24, "color": "#111111", "background": "#ffffff", "padding": 16, "align": "left"},
            "inputs": {"text": {"path": txt_file, "format": "txt"}},
            "output_dir": self.dir,
        }})[0]
        self.assertIn("result", res)
        im = _open_copy(res["result"]["outputs"]["image"]["path"])
        self.assertGreater(im.width, 32)
        self.assertGreater(im.height, 32)

    def test_webp_keeps_transparency_around_moving_opaque_frames(self):
        frames = []
        for i in range(3):
            image = Image.new("RGBA", (48, 16))
            image.paste("orange", (16 * i, 0, 16 * i + 16, 16))
            frames.append((f"{i}.png", image))
        out = self.from_frames("image.animated.assemble", self.frames_zip(frames), {"format": "webp"})
        with Image.open(out["image"]["path"]) as animation:
            self.assertEqual(animation.n_frames, len(frames))
            for i, (_, frame) in enumerate(frames):
                animation.seek(i)
                self.assertEqual(animation.convert("RGBA").getchannel("A").tobytes(), frame.getchannel("A").tobytes())

    def test_gif_from_transparent_frames_stays_transparent(self):
        frames = os.path.join(self.dir, "frames.zip")
        with zipfile.ZipFile(frames, "w") as zf:
            for n in range(3):
                image = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
                image.paste((255, 0, 0, 255), (n * 20, 20, n * 20 + 15, 40))
                buf = io.BytesIO()
                image.save(buf, "PNG")
                zf.writestr(f"frame_{n}.png", buf.getvalue())
        out = self.call({"method": "invoke", "params": {
            "capability": "image.animated.assemble@1", "settings": {"format": "gif", "fps": 10},
            "inputs": {"frames": {"path": frames, "format": "zip"}}, "output_dir": self.dir}})[0]
        with Image.open(out["result"]["outputs"]["image"]["path"]) as gif:
            self.assertEqual(gif.n_frames, 3)
            for n in range(3):
                gif.seek(n)
                alpha = gif.convert("RGBA").getchannel("A")
                shown = [alpha.getpixel((x * 20 + 5, 30)) for x in range(3)]
                self.assertEqual(shown, [255 if x == n else 0 for x in range(3)], n)

    def test_gif_clears_opaque_frames_before_transparent_ones(self):
        frames = os.path.join(self.dir, "mixed.zip")
        with zipfile.ZipFile(frames, "w") as archive:
            for n, alpha in enumerate((255, 0, 255, 0)):
                image = Image.new("RGBA", (8, 8), (20, 50, 200, alpha))
                image.putpixel((n, 0), (0, 0, 0, 255))
                buf = io.BytesIO()
                image.save(buf, "PNG")
                archive.writestr(f"{n}.png", buf.getvalue())
        out = self.call({"method": "invoke", "params": {
            "capability": "image.animated.assemble@1", "settings": {"format": "gif"},
            "inputs": {"frames": {"path": frames, "format": "zip"}}, "output_dir": self.dir,
        }})[0]
        with Image.open(out["result"]["outputs"]["image"]["path"]) as gif:
            for n, alpha in enumerate((255, 0, 255, 0)):
                gif.seek(n)
                frame = gif.convert("RGBA")
                self.assertEqual(frame.getpixel((7, 7))[3], alpha)
                self.assertEqual(frame.getpixel((n, 0)), (0, 0, 0, 255))

    def test_compress_web_budget_preserves_png_transparent_colors(self):
        settings = {"max_size_kb": 150, "strict_lossless": True}
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for mode, key, opaque, profile in (
            ("RGB", (10, 20, 30), (40, 50, 60), None),
            ("RGB", (10, 20, 30), (40, 50, 60), srgb),
            ("L", 0, 40, None),
            ("1", 0, 255, None),
            ("I;16", 300, 0, None),  # 0 means the same at 8 and 16 bits
        ):
            with self.subTest(mode=mode, has_profile=bool(profile)):
                image = Image.new(mode, (2, 1), key)
                image.putpixel((1, 0), opaque)
                image.save(self.rgba, transparency=key, icc_profile=profile)
                out = self.invoke("image.compress.web-budget@1", settings)["result"]["outputs"]["image"]
                result = _open_copy(out["path"]).convert("RGBA")
                self.assertEqual(result.getchannel("A").tobytes(), bytes([0, 255]))
                self.assertEqual(result.getpixel((1, 0)), image.convert("RGBA").getpixel((1, 0)))
                self.assertTrue(out["props"]["has_alpha"])

    def test_geometry_edits_reject_multiple_frames_before_writing(self):
        frames = [Image.new("RGB", (8, 8), c) for c in ("red", "blue")]
        for ext in ("png", "tiff", "gif", "webp"):
            path = os.path.join(self.dir, f"multi.{ext}")
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)
            for operation, settings in (("resize", {"width": 4}), ("auto-orient", {})):
                with self.subTest(ext=ext, operation=operation):
                    result = self.invoke("image.geometry." + operation, settings, path)
                    self.assertNotIn("result", result)
                    self.assertIn("single-frame", result["error"]["data"]["message"])
                    self.assertFalse(os.path.exists(os.path.join(self.dir, "image.png")))

    def test_picture_edits_reject_animations_before_writing(self):
        frames = [Image.new("RGB", (8, 8), c) for c in ("red", "blue")]
        for ext in ("gif", "webp"):
            path = os.path.join(self.dir, f"moving.{ext}")
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)
            for capability, settings in (("image.adjust.grayscale", {}), ("image.filter.blur", {"radius": 2}),
                                         ("image.filter.glitch", {}), ("image.composite.border", {})):
                with self.subTest(ext=ext, capability=capability):
                    result = self.invoke(capability, settings, path)
                    self.assertNotIn("result", result)
                    self.assertIn("single-frame", result["error"]["data"]["message"])
                    self.assertFalse(os.path.exists(os.path.join(self.dir, "image.png")))

    def mpo(self, size, kind=0):
        """A 32 by 16 photo with a second picture. The kind is the type that the file gives the second one."""
        path = os.path.join(self.dir, "phone.jpg")
        turned = Image.Exif()
        turned[274] = 6
        Image.new("RGB", (32, 16), "red").save(path, "MPO", save_all=True, append_images=[Image.new("RGB", size, "blue")], exif=turned)
        with open(path, "rb") as f:
            data = f.read()
        entry = data.index(b"MPF\0") + 4 + 50 + 16       # behind the table's head and the entry of the photo itself
        self.assertEqual(data[entry - 16:entry - 12], (0x030000).to_bytes(4, "little"))
        with open(path, "wb") as f:
            f.write(data[:entry] + kind.to_bytes(4, "little") + data[entry + 4:])
        with Image.open(path) as photo:
            self.assertEqual((photo.format, photo.n_frames), ("MPO", 2))
        return path

    def test_pictures_accept_phone_photos_with_a_preview(self):
        for name, size, kind in (("small picture", (8, 4), 0), ("preview as large as the photo", (32, 16), 0x010001)):
            path = self.mpo(size, kind)
            for capability, settings in (("image.adjust.invert", {}), ("image.geometry.auto-orient", {}),
                                         ("image.format.convert", {"format": "png", "quality": 90})):
                with self.subTest(name, capability=capability):
                    out = self.invoke(capability, settings, path)["result"]["outputs"]["image"]
                    self.assertEqual((out["props"]["width"], out["props"]["height"]), (16, 32))    # turned as it says

    def test_pictures_reject_a_second_view(self):
        views = (("same size", (32, 16), 0), ("one side as long", (32, 8), 0), ("larger", (64, 32), 0),
                 ("stereo", (8, 4), 0x020002), ("panorama", (8, 4), 0x020001), ("unknown", (8, 4), 0x050000))
        for name, size, kind in views:
            path = self.mpo(size, kind)
            for capability, settings in (("image.adjust.invert", {}), ("image.geometry.auto-orient", {}),
                                         ("image.format.convert", {"format": "png", "quality": 90})):
                with self.subTest(name, capability=capability):
                    result = self.invoke(capability, settings, path)
                    self.assertNotIn("result", result)
                    self.assertIn("single-frame", result["error"]["data"]["message"])
                    self.assertFalse(os.path.exists(os.path.join(self.dir, "image.png")))

    def test_format_conversion_rejects_multipage_tiff_before_writing(self):
        path = os.path.join(self.dir, "pages.tiff")
        pages = [Image.new("RGB", (8, 8), color) for color in ("red", "green", "blue")]
        pages[0].save(path, save_all=True, append_images=pages[1:])
        settings = {"format": "tiff", "quality": 90}
        response = self.invoke("image.format.convert@1", settings, path)
        self.assertNotIn("result", response)
        self.assertIn("single-frame", response["error"]["data"]["message"])
        self.assertCountEqual(os.listdir(self.dir), ["in.png", "pages.tiff"])

    def test_compress_web_budget_rejects_animation_before_writing(self):
        path = os.path.join(self.dir, "animation.webp")
        frames = [Image.new("RGB", (72, 48), color) for color in ("red", "green", "blue")]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=200, loop=0, lossless=True)
        with Image.open(path) as source:
            self.assertEqual(source.n_frames, 3)

        for strict in (True, False):
            with self.subTest(strict_lossless=strict):
                response = self.invoke("image.compress.web-budget@1", {"strict_lossless": strict}, path)
                self.assertNotIn("result", response)
                self.assertIn("single-frame", response["error"]["data"]["message"])
                self.assertFalse(os.path.exists(os.path.join(self.dir, "compressed.webp")))

    def test_compress_web_budget_rejects_impossible_target(self):
        image = Image.new("RGB", (48, 48), "blue")
        image.putalpha(Image.frombytes("L", image.size, random.Random(42).randbytes(48 * 48)))
        response = self.invoke("image.compress.web-budget@1", {"max_size_kb": 1}, self.png("noise.png", image))
        self.assertNotIn("result", response)
        error = response["error"]["data"]
        self.assertIn("1 KB", error["message"])
        self.assertIn("max_size_kb", error["fix"])
        self.assertIn("dimensions", error["fix"])
        self.assertFalse(any(name.endswith(".webp") for name in os.listdir(self.dir)))

    def test_compress_web_budget_stages_and_cap(self):
        # Stage 1: small solid image fits losslessly under budget and strips opaque alpha
        opaque_rgba = self.png("opaque.png", Image.new("RGBA", (64, 32), (25, 120, 210, 255)))
        s1 = self.invoke("image.compress.web-budget@1", {"max_size_kb": 150, "strict_lossless": False}, opaque_rgba)
        out1 = s1["result"]["outputs"]["image"]
        self.assertEqual(out1["format"], "webp")
        self.assertEqual(out1["props"]["stage"], 1)
        self.assertFalse(out1["props"]["has_alpha"])
        self.assertEqual(_open_copy(out1["path"]).size, (64, 32))

        # Stage 3: noisy image exceeds tight KB cap and binary-searches under budget preserving dimensions
        rng = random.Random(42)
        noisy = Image.frombytes("RGB", (320, 240), bytes(rng.getrandbits(8) for _ in range(320 * 240 * 3)))
        noisy_path = self.png("noisy.png", noisy)
        s3 = self.invoke("image.compress.web-budget@1", {"max_size_kb": 12, "strict_lossless": False}, noisy_path)
        out3 = s3["result"]["outputs"]["image"]
        self.assertEqual(out3["props"]["stage"], 3)
        self.assertTrue(out3["props"]["under_budget"])
        self.assertLessEqual(os.path.getsize(out3["path"]), 12 * 1024)
        self.assertEqual(_open_copy(out3["path"]).size, (320, 240))

        # strict_lossless skips Stage 3 even when over cap
        strict = self.invoke("image.compress.web-budget@1", {"max_size_kb": 1, "strict_lossless": True}, noisy_path)
        self.assertEqual(strict["result"]["outputs"]["image"]["props"]["stage"], 1)
        self.assertFalse(strict["result"]["outputs"]["image"]["props"]["under_budget"])

        # Real transparency is preserved
        alpha_out = self.invoke("image.compress.web-budget@1", {"max_size_kb": 150, "strict_lossless": False})
        self.assertTrue(alpha_out["result"]["outputs"]["image"]["props"]["has_alpha"])

    def test_automatic_tone_ignores_transparent_pixels(self):
        opaque = Image.new("RGB", (40, 40), (100, 100, 100))
        opaque.paste((150, 150, 150), (20, 0, 40, 40))
        logo = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
        logo.paste(opaque, (20, 20))
        opaque, logo = self.png("opaque.png", opaque), self.png("logo.png", logo)
        for capability, settings in (
            ("image.adjust.auto-enhance@1", {"mode": "autocontrast"}),
            ("image.adjust.auto-enhance@1", {"mode": "equalize"}),
            ("image.adjust.threshold@1", {"auto": True}),
        ):
            with self.subTest(capability=capability, settings=settings):
                want = self.invoke(capability, settings, opaque)["result"]["outputs"]["image"]
                want = _open_copy(want["path"]).convert("RGB")
                got = self.invoke(capability, settings, logo)["result"]["outputs"]["image"]
                got = _open_copy(got["path"]).convert("RGB")
                for x in (10, 30):
                    self.assertEqual(got.getpixel((x + 20, 40)), want.getpixel((x, 20)))

    def test_automatic_tone_accepts_a_fully_transparent_image(self):
        path = self.png("empty.png", Image.new("RGBA", (8, 8), (0, 0, 0, 0)))
        for capability, settings in (("image.adjust.auto-enhance@1", {"mode": "autocontrast"}),
                                     ("image.adjust.auto-enhance@1", {"mode": "equalize"}),
                                     ("image.adjust.threshold@1", {"auto": True})):
            self.assertIn("result", self.invoke(capability, settings, path))

    def test_flip_refuses_16_bit_color_png_before_precision_loss(self):
        from PIL import PngImagePlugin

        for color_type, channels in ((2, 3), (6, 4)):
            with self.subTest(channels=channels):
                with open(self.rgba, "wb") as f:
                    f.write(b"\x89PNG\r\n\x1a\n")
                    PngImagePlugin.putchunk(f, b"IHDR", struct.pack(">IIBBBBB", 2, 1, 16, color_type, 0, 0, 0))
                    row = b"\x00" + b"\x80\x00" * channels + b"\x80\x01" * channels
                    PngImagePlugin.putchunk(f, b"IDAT", zlib.compress(row))
                    PngImagePlugin.putchunk(f, b"IEND", b"")
                response = self.invoke("image.geometry.flip")
                self.assertNotIn("result", response)
                self.assertIn("16-bit", response["error"]["data"]["message"])
                self.assertFalse(os.path.exists(os.path.join(self.dir, "image.png")))

    def test_16_bit_grays_are_scaled_not_clipped_to_white(self):
        path = self.png("deep.png", Image.new("I;16", (8, 8), 20000))  # 78 in 8-bit
        for capability, settings in (("image.format.convert@1", {"format": "jpeg", "quality": 90}),
                                     ("image.adjust.grayscale@1", {}),
                                     ("image.filter.blur@1", {"radius": 1}),
                                     ("image.compress.web-budget@1", {})):
            with self.subTest(capability=capability):
                out = self.invoke(capability, settings, path=path)["result"]["outputs"]["image"]
                self.assertEqual(_open_copy(out["path"]).convert("L").getpixel((4, 4)), 78)
        out = self.invoke("image.geometry.crop@1", {"box": "0,0,4,4"}, path=path)["result"]["outputs"]["image"]
        self.assertEqual(_open_copy(out["path"]).getpixel((0, 0)), 20000)

    def deep_tiff(self, name, rows, *, channels=1, big=False, packed=False, signed=False):
        """A TIFF with 16-bit samples, written by hand: Pillow writes neither 16-bit colour nor the other byte order."""
        order = ">" if big else "<"
        data = b"".join(struct.pack(order + "H", value) for row in rows for pixel in row
                        for value in (pixel if channels > 1 else (pixel,)))
        if packed:
            data = zlib.compress(data)
        tags = {256: (3, len(rows[0])), 257: (3, len(rows)), 258: (3, None), 259: (3, 8 if packed else 1),
                262: (3, 2 if channels > 2 else 1), 273: (4, None), 277: (3, channels), 278: (3, len(rows)),
                279: (4, len(data)), 284: (3, 1)}
        if signed:
            tags[339] = (3, 2)  # signed integer samples
        if channels == 4:
            tags[338] = (3, 2)                                  # the fourth sample is how opaque the pixel is
        depths_at = 8 + 2 + 12 * len(tags) + 4
        entries = b""
        for tag, (kind, value) in sorted(tags.items()):
            count = channels if tag == 258 else 1
            if tag == 258:
                field = struct.pack(order + "I", depths_at) if channels > 2 else struct.pack(order + "HH", 16, 0)
            elif kind == 3:
                field = struct.pack(order + "HH", value, 0)
            else:
                field = struct.pack(order + "I", depths_at + 2 * channels if tag == 273 else value)
            entries += struct.pack(order + "HHI", tag, kind, count) + field
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write((b"MM" if big else b"II") + struct.pack(order + "HI", 42, 8) + struct.pack(order + "H", len(tags))
                    + entries + struct.pack(order + "I", 0) + struct.pack(order + "H" * channels, *[16] * channels) + data)
        return path

    def test_signed_16_bit_grays_are_not_mistaken_for_color(self):
        for big in (False, True):
            with self.subTest(big=big):
                path = self.deep_tiff("signed.tif", [[25, 3000]], big=big, signed=True)
                reply = self.invoke("image.geometry.flip@1", {"direction": "horizontal"}, path=path)
                self.assertIn("result", reply, reply)
                out = _open_copy(reply["result"]["outputs"]["image"]["path"])
                self.assertEqual(list(out.get_flattened_data()), [3000, 25])

        path = self.deep_tiff("negative.tif", [[0xffff, 25]], signed=True)
        reply = self.invoke("image.geometry.flip@1", {"direction": "horizontal"}, path=path)
        self.assertIn("outside 0 to 65535", reply["error"]["data"]["message"])
        reply = self.invoke("image.format.convert@1", {"format": "tiff", "quality": 90}, path=path)
        out = _open_copy(reply["result"]["outputs"]["image"]["path"])
        self.assertEqual(list(out.get_flattened_data()), [-1, 25])

    def test_16_bit_grays_in_the_other_byte_order_are_read_right(self):
        ramp = [[x * 1000 + y * 10 for x in range(64)] for y in range(64)]
        usual = self.deep_tiff("usual.tif", ramp)
        other = self.deep_tiff("other.tif", ramp, big=True)     # as a scanner or a Mac writes it
        self.assertEqual(_open_copy(other).mode, "I;16B")
        for capability, settings in (("image.geometry.scale@1", {"factor": 0.5}),
                                     ("image.geometry.resize@1", {"width": 32}),
                                     ("image.geometry.rotate@1", {"degrees": 30, "expand": True}),
                                     ("image.geometry.crop@1", {"box": "0,0,32,32"}),
                                     ("image.geometry.flip@1", {"direction": "horizontal"}),
                                     ("image.geometry.trim@1", {"tolerance": 0}),
                                     ("image.format.convert@1", {"format": "png", "quality": 90}),
                                     ("image.format.convert@1", {"format": "tiff", "quality": 90}),
                                     ("image.format.convert@1", {"format": "jpeg", "quality": 90})):
            with self.subTest(capability=capability, settings=settings):
                made = []
                for path in (usual, other):
                    out = self.invoke(capability, settings, path=path)["result"]["outputs"]["image"]
                    image = _open_copy(out["path"])
                    made.append((image.mode, image.size, image.tobytes()))
                self.assertEqual(made[0], made[1])
                self.assertEqual(made[1][0], "L" if settings.get("format") == "jpeg" else "I;16")
        # Half the size: the pixel between columns 10 and 11 of the ramp, not its bytes the wrong way round.
        out = self.invoke("image.geometry.scale@1", {"factor": 0.5}, path=other)["result"]["outputs"]["image"]
        self.assertAlmostEqual(_open_copy(out["path"]).getpixel((5, 0)), 10500, delta=20)
        report = self.call({"method": "invoke", "params": {
            "capability": "image.analyze.properties@1", "settings": {}, "inputs": {"image": {"path": other}},
            "output_dir": self.dir}})[0]["result"]["outputs"]["properties"]["props"]
        self.assertEqual(report["mode"], "I;16B")              # a report is about the file as it is

    def test_transparency_survives_in_a_tiff(self):
        palette = Image.new("P", (4, 4))
        palette.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255])
        palette.putdata([0, 1, 2, 0] * 4)
        one_colour = Image.new("RGB", (4, 4), (10, 200, 30))
        one_colour.putpixel((0, 0), (255, 0, 255))
        gray = Image.new("L", (4, 4), 90)
        gray.putpixel((0, 0), 7)
        for name, image, clear, mode in (("palette", palette, 1, "RGBA"), ("colour", one_colour, (255, 0, 255), "RGBA"),
                                         ("gray", gray, 7, "LA")):
            with self.subTest(name=name):
                path = os.path.join(self.dir, name + ".png")
                image.save(path, transparency=clear)
                before = _open_copy(path)
                self.assertTrue(before.has_transparency_data)
                out = self.invoke("image.format.convert@1", {"format": "tiff", "quality": 90}, path=path)
                out = out["result"]["outputs"]["image"]
                after = _open_copy(out["path"])
                self.assertEqual((out["format"], after.mode, out["props"]["has_alpha"]), ("tiff", mode, True))
                self.assertEqual(after.convert("RGBA").tobytes(), before.convert("RGBA").tobytes())
                self.assertEqual(after.getchannel("A").getextrema(), (0, 255))

        opaque = self.png("opaque.png", palette)                 # without a clear entry it stays a palette
        out = self.invoke("image.format.convert@1", {"format": "tiff", "quality": 90}, path=opaque)
        self.assertEqual(_open_copy(out["result"]["outputs"]["image"]["path"]).mode, "P")

        deep = os.path.join(self.dir, "deep.png")
        Image.new("I;16", (4, 4), 20000).save(deep, transparency=20000)
        self.assertTrue(_open_copy(deep).has_transparency_data)
        refused = self.invoke("image.format.convert@1", {"format": "tiff", "quality": 90}, path=deep)
        self.assertIn("Convert it to PNG", refused["error"]["data"]["message"])

    def test_16_bit_color_tiff_is_refused_before_precision_loss(self):
        for channels, packed in itertools.product((3, 4), (False, True)):
            rows = [[(x * 1000 + 7, y * 1000 + 3, 65535 - x * 500, 65535)[:channels] for x in range(64)]
                    for y in range(64)]
            path = self.deep_tiff("colour.tif", rows, channels=channels, packed=packed)
            self.assertEqual(_open_copy(path).mode, "RGB" if channels == 3 else "RGBA")     # Pillow keeps 8 of the 16 bits
            with self.subTest(channels=channels, packed=packed):
                for capability, settings in (("image.geometry.flip@1", {"direction": "horizontal"}),
                                             ("image.geometry.scale@1", {"factor": 0.5}),
                                             ("image.format.convert@1", {"format": "png", "quality": 90}),
                                             ("image.format.convert@1", {"format": "tiff", "quality": 90})):
                    response = self.invoke(capability, settings, path=path)
                    self.assertNotIn("result", response, capability)
                    self.assertIn("16-bit color TIFF", response["error"]["data"]["message"])
                # Asked for 8 bits, it is converted: a JPEG has no more.
                out = self.invoke("image.format.convert@1", {"format": "jpeg", "quality": 95}, path=path)
                red, green, blue = _open_copy(out["result"]["outputs"]["image"]["path"]).getpixel((40, 20))
                self.assertTrue(abs(red - 156) < 6 and abs(green - 78) < 6 and abs(blue - 177) < 6, (red, green, blue))

    def test_palette_and_cmyk_images_can_be_edited(self):
        stripes = Image.new("L", (8, 8), 0)
        stripes.paste(255, (0, 0, 8, 1))
        stripes.paste(255, (0, 2, 8, 3))
        palette = self.png("palette.png", stripes.convert("P"))
        cmyk = os.path.join(self.dir, "print.jpg")
        Image.new("CMYK", (8, 8), (0, 255, 255, 0)).save(cmyk)
        for path in (palette, cmyk):
            for capability, settings in (("image.filter.blur@1", {"radius": 1}),
                                         ("image.filter.sharpen@1", {}),
                                         ("image.geometry.crop@1", {"box": "0,0,4,4"}),
                                         ("image.format.convert@1", {"format": "png", "quality": 90})):
                with self.subTest(path=os.path.basename(path), capability=capability):
                    self.assertIn("result", self.invoke(capability, settings, path=path))
        out = self.invoke("image.geometry.resize@1", {"width": 3}, path=palette)["result"]["outputs"]["image"]
        self.assertNotIn(_open_copy(out["path"]).convert("L").getpixel((1, 0)), (0, 255))

    def test_cmyk_to_webp_is_converted_like_png(self):
        path = os.path.join(self.dir, "print.jpg")
        Image.new("CMYK", (8, 8), (0, 220, 220, 30)).save(path, quality=95)
        for fmt in ("png", "webp"):
            with self.subTest(format=fmt):
                out = self.invoke("image.format.convert@1", {"format": fmt, "quality": 90}, path=path)["result"]["outputs"]["image"]
                self.assertEqual(out["props"]["mode"], "RGB")
                self.assertEqual(_open_copy(out["path"]).mode, "RGB")

    def print_profile(self):
        """A small profile of a printer whose inks are duller than plain arithmetic assumes."""
        clut = bytearray()
        for c, m, y, k in itertools.product((0, 1), repeat=4):      # the first ink changes slowest
            clut += bytes((round(255 * (1 - k) * (1 - 0.25 * (c + m + y))), 128 + 50 * (m - c), 128 + 30 * (2 * y - c - m)))
        ramp = bytes(range(256))
        table = (b"mft1" + bytes(4) + bytes((4, 3, 2, 0)) + struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 65536)
                 + ramp * 4 + bytes(clut) + ramp * 3)
        table += bytes(-len(table) % 4)
        tags = struct.pack(">I", 1) + struct.pack(">4sII", b"A2B0", 128 + 4 + 12, len(table))
        header = (struct.pack(">I4sI4s4s4s", 128 + len(tags) + len(table), b"lcms", 0x02400000, b"prtr", b"CMYK", b"Lab ")
                  + struct.pack(">6H", 2000, 1, 1, 0, 0, 0) + b"acsp" + bytes(28)
                  + struct.pack(">3i", 63190, 65536, 54061) + bytes(48))
        return header + tags + table

    def test_cmyk_to_jpeg_reads_the_inks_through_their_profile_like_png(self):
        for name, inks in (("cyan", (255, 0, 0, 0)), ("orange", (0, 140, 255, 0)), ("dark", (60, 40, 40, 160))):
            path = os.path.join(self.dir, f"{name}.tif")
            Image.new("CMYK", (16, 16), inks).save(path, icc_profile=self.print_profile())
            shown = {}
            for fmt in ("png", "jpeg", "webp"):
                out = self.invoke("image.format.convert@1", {"format": fmt, "quality": 95}, path=path)["result"]["outputs"]["image"]
                self.assertEqual(out["props"]["mode"], "RGB")
                shown[fmt] = _open_copy(out["path"]).convert("RGB").getpixel((8, 8))
            tiles = self.invoke("image.geometry.slice@1", {"columns": 1, "rows": 1, "format": "jpeg"}, path=path)
            with zipfile.ZipFile(tiles["result"]["outputs"]["archive"]["path"]) as archive:
                shown["tile"] = Image.open(io.BytesIO(archive.read(archive.namelist()[0]))).convert("RGB").getpixel((8, 8))
            for fmt in ("jpeg", "webp", "tile"):
                with self.subTest(inks=name, format=fmt):
                    self.assertTrue(all(abs(a - b) <= 8 for a, b in zip(shown[fmt], shown["png"])), (shown[fmt], shown["png"]))
        # Without a profile there is only the arithmetic, and a TIFF keeps its inks and their profile.
        plain = os.path.join(self.dir, "plain.tif")
        Image.new("CMYK", (16, 16), (255, 0, 0, 0)).save(plain)
        out = self.invoke("image.format.convert@1", {"format": "jpeg", "quality": 95}, path=plain)["result"]["outputs"]["image"]
        self.assertTrue(all(abs(a - b) <= 4 for a, b in zip(_open_copy(out["path"]).getpixel((8, 8)), (0, 255, 255))))
        kept = _open_copy(self.invoke("image.format.convert@1", {"format": "tiff", "quality": 95}, path=path)["result"]["outputs"]["image"]["path"])
        self.assertEqual((kept.mode, kept.info.get("icc_profile")), ("CMYK", self.print_profile()))

    def test_numbered_zip_frames_keep_numeric_order(self):
        frames = os.path.join(self.dir, "numbered.zip")
        colors = {1: (255, 0, 0, 255), 2: (0, 255, 0, 255), 10: (0, 0, 255, 255)}
        with zipfile.ZipFile(frames, "w") as archive:
            for number, color in colors.items():
                buf = io.BytesIO()
                Image.new("RGBA", (8, 8), color).save(buf, "PNG")
                archive.writestr(f"frame_{number}.png", buf.getvalue())

        result = self.call({"method": "invoke", "params": {
            "capability": "image.animated.assemble@1", "settings": {"fps": 1, "loop": 0, "format": "gif"},
            "inputs": {"frames": {"path": frames}}, "output_dir": self.dir,
        }})[0]
        with Image.open(result["result"]["outputs"]["image"]["path"]) as animation:
            ordered = []
            for index in range(animation.n_frames):
                animation.seek(index)
                ordered.append(animation.convert("RGBA").getpixel((4, 4)))
        self.assertEqual(ordered, list(colors.values()))

        result = self.call({"method": "invoke", "params": {
            "capability": "animation.sprite.pack@1", "settings": {"columns": 3, "padding": 0},
            "inputs": {"frames": {"path": frames}}, "output_dir": self.dir,
        }})[0]
        sheet = result["result"]["outputs"]["sprite_sheet"]
        self.assertEqual([entry["name"] for entry in sheet["props"]["atlas"]],
                         ["frame_1.png", "frame_2.png", "frame_10.png"])
        image = _open_copy(sheet["path"])
        self.assertEqual(image.getpixel((4, 4)), colors[1])
        self.assertEqual(image.getpixel((12, 4)), colors[2])
        self.assertEqual(image.getpixel((20, 4)), colors[10])

    def test_zip_frame_names_may_hold_other_digits(self):
        frames = os.path.join(self.dir, "odd.zip")
        with zipfile.ZipFile(frames, "w") as archive:
            for name in ("1\u00b210.png", "1\u00b22.png", "a.png"):
                buf = io.BytesIO()
                Image.new("RGB", (8, 8)).save(buf, "PNG")
                archive.writestr(name, buf.getvalue())
        result = self.call({"method": "invoke", "params": {
            "capability": "animation.sprite.pack@1", "settings": {},
            "inputs": {"frames": {"path": frames}}, "output_dir": self.dir,
        }})[0]
        self.assertEqual([entry["name"] for entry in result["result"]["outputs"]["sprite_sheet"]["props"]["atlas"]],
                         ["1\u00b22.png", "1\u00b210.png", "a.png"])

    def frames_zip(self, frames, extra=()):
        path = os.path.join(self.dir, "frames.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, image in frames:
                buf = io.BytesIO()
                image.save(buf, "PNG")
                archive.writestr(name, buf.getvalue())
            for name, data in extra:
                archive.writestr(name, data)
        return path

    def from_frames(self, capability, frames, settings=None):
        return self.call({"method": "invoke", "params": {
            "capability": capability, "settings": settings or {},
            "inputs": {"frames": {"path": frames}}, "output_dir": self.dir}})[0]["result"]["outputs"]

    def test_zips_made_on_a_mac_hold_only_their_pictures(self):
        pictures = [(name, Image.new("RGB", (8, 8), (i * 80, 0, 0)))
                    for i, name in enumerate(("walk/0.png", "walk/1.png", "walk/._real.png"))]
        hidden = [(f"__MACOSX/walk/._{i}.png", b"\0\5\x16\7" + b"\0" * 60) for i in range(3)]
        hidden.append(("__MACOSX\\walk\\._3.png", b"\0\5\x16\7"))
        frames = self.frames_zip(pictures, hidden)
        self.assertEqual(self.from_frames("image.animated.assemble", frames)["image"]["props"]["frames"], 3)
        self.assertEqual(self.from_frames("animation.sprite.pack", frames)["sprite_sheet"]["props"]["frames"], 3)

    def test_zip_frames_refuse_images_with_multiple_frames_or_pages(self):
        for fmt, extension in (("GIF", "gif"), ("TIFF", "tiff"), ("PNG", "png"), ("WEBP", "webp")):
            data = io.BytesIO()
            Image.new("RGB", (8, 8), "red").save(
                data, fmt, save_all=True, append_images=[Image.new("RGB", (8, 8), "blue")], duration=100)
            with Image.open(io.BytesIO(data.getvalue())) as image:
                self.assertEqual(image.n_frames, 2)
            name = f"walk/1.{extension}"
            frames = self.frames_zip([], [(name, data.getvalue())])
            for capability in ("image.animated.assemble", "animation.sprite.pack"):
                with self.subTest(format=fmt, capability=capability):
                    result = self.call({"method": "invoke", "params": {
                        "capability": capability, "settings": {}, "inputs": {"frames": {"path": frames}},
                        "output_dir": self.dir}})[0]
                    self.assertIn("error", result)
                    self.assertIn(name, result["error"]["message"])
                    self.assertIn("single-frame", result["error"]["message"])
                    self.assertFalse(os.path.exists(os.path.join(self.dir, "animation.gif")))
                    self.assertFalse(os.path.exists(os.path.join(self.dir, "spritesheet.png")))

    def test_zip_frames_still_accept_single_frame_gif_tiff_png_and_webp(self):
        pictures = []
        for fmt, extension, color in (("GIF", "gif", "red"), ("TIFF", "tiff", "blue"),
                                       ("PNG", "png", "green"), ("WEBP", "webp", "yellow")):
            data = io.BytesIO()
            Image.new("RGB", (8, 8), color).save(data, fmt)
            pictures.append((f"{len(pictures) + 1}.{extension}", data.getvalue()))
        frames = self.frames_zip([], pictures)
        animation = self.from_frames("image.animated.assemble", frames)["image"]
        with Image.open(animation["path"]) as image:
            self.assertEqual(image.n_frames, 4)
        sheet = self.from_frames("animation.sprite.pack", frames)["sprite_sheet"]
        self.assertEqual([entry["name"] for entry in sheet["props"]["atlas"]], [name for name, _ in pictures])

    def test_animations_play_at_the_requested_speed(self):
        frames = self.frames_zip([(f"{i}.png", Image.new("RGB", (8, 8), (i * 4, 0, 255 - i * 4))) for i in range(60)])
        for fmt, fps, total in (("gif", 12, 5000), ("gif", 24, 2500), ("gif", 30, 2000), ("gif", 60, 1200),
                                ("webp", 24, 2500), ("webp", 60, 1000)):
            with self.subTest(format=fmt, fps=fps):
                image = self.from_frames("image.animated.assemble", frames, {"fps": fps, "format": fmt})["image"]
                self.assertEqual(image["props"]["fps"], min(fps, 50) if fmt == "gif" else fps)
                if fmt == "gif" and fps > 50:
                    self.assertEqual(image["props"]["requested_fps"], fps)
                    self.assertIn("WebP", image["props"]["warnings"][0])
                durations = []
                with Image.open(image["path"]) as animation:
                    for i in range(animation.n_frames):
                        animation.seek(i)
                        animation.load()
                        durations.append(animation.info["duration"])
                self.assertEqual(sum(durations), total)
                if fmt == "gif":  # WebP joins frames that look the same
                    self.assertEqual(len(durations), 60)
                self.assertGreaterEqual(min(durations), 20 if fmt == "gif" else 16)

    def test_sprites_in_different_folders_keep_different_names(self):
        tile = Image.new("RGB", (8, 8))
        for names, expected in ((["run/1.png", "walk/1.png"], ["run/1.png", "walk/1.png"]),
                                (["hero/1.png", "hero/2.png"], ["1.png", "2.png"])):
            frames = self.frames_zip([(name, tile) for name in names])
            sheet = self.from_frames("animation.sprite.pack", frames)["sprite_sheet"]
            self.assertEqual([entry["name"] for entry in sheet["props"]["atlas"]], expected)

    def unpack_sprites(self, atlas, path=None):
        atlas_path = os.path.join(self.dir, "atlas.json")
        with open(atlas_path, "w", encoding="utf-8") as f:
            json.dump(atlas, f)
        return self.call({"method": "invoke", "params": {
            "capability": "animation.sprite.unpack@1",
            "inputs": {"image": {"path": path or self.rgba}, "atlas": {"path": atlas_path}},
            "output_dir": self.dir,
        }})[0]

    def test_unpack_recovers_packed_frames_without_padding_or_empty_cells(self):
        originals = {
            "run/1.png": Image.new("RGBA", (8, 3), (20, 40, 60, 128)),
            "walk/1.png": Image.new("RGBA", (3, 5), (250, 150, 50, 0)),
            "walk/2.png": Image.new("RGBA", (7, 2), (1, 2, 3, 255)),
        }
        frames = self.frames_zip(list(originals.items()))
        sheet = self.from_frames("animation.sprite.pack", frames, {"columns": 2, "padding": 3})["sprite_sheet"]
        result = self.unpack_sprites(sheet["props"], sheet["path"])["result"]["outputs"]["frames"]
        self.assertEqual(result["props"]["frame_count"], 3)
        with zipfile.ZipFile(result["path"]) as archive:
            self.assertEqual(archive.namelist(), [*originals, "manifest.json"])
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["frame_count"], 3)
            for entry, frame in zip(manifest["frames"], sheet["props"]["atlas"], strict=True):
                self.assertEqual(entry, {**frame, "file": frame["name"]})
                source = originals[entry["name"]]
                with Image.open(io.BytesIO(archive.read(entry["file"]))) as png:
                    self.assertEqual(png.format, "PNG")
                    self.assertEqual(png.size, source.size)
                    self.assertEqual(png.tobytes(), source.tobytes())

    def test_unpack_uses_atlas_order_and_includes_the_last_pixel(self):
        atlas = [{"name": "walk/10", "x": 39, "y": 19, "w": 1, "h": 1},
                 {"name": "歩く/2.png", "x": 0, "y": 0, "w": 1, "h": 1}]
        result = self.unpack_sprites(atlas)["result"]["outputs"]["frames"]
        with open(result["path"], "rb") as f:
            first = f.read()
        with zipfile.ZipFile(io.BytesIO(first)) as archive:
            self.assertEqual(archive.namelist(), ["walk/10.png", "歩く/2.png", "manifest.json"])
            for name, expected in [("walk/10.png", (10, 20, 30, 255)), ("歩く/2.png", (0, 0, 0, 0))]:
                with Image.open(io.BytesIO(archive.read(name))) as frame:
                    self.assertEqual(frame.getpixel((0, 0)), expected)
        self.unpack_sprites(atlas)
        with open(result["path"], "rb") as f:
            self.assertEqual(f.read(), first)

    def test_unpack_rejects_bad_atlases_before_writing_any_frames(self):
        good = {"name": "walk", "x": 0, "y": 0, "w": 4, "h": 5}
        for atlas in ([], {}, {"atlas": "bad"}, [None], [good, {"name": "run"}]):
            with self.subTest(atlas=atlas):
                self.assertIn("error", self.unpack_sprites(atlas))
        for change in ({"x": -1}, {"y": 16}, {"w": 41}, {"h": 0}, {"h": True}, {"x": 1.5},
                       {"name": "../outside"}, {"name": "/absolute"}, {"name": "C:\\frame"},
                       {"name": "CON.png"}, {"name": "WALK.PNG"}, {"name": "walk.png/child"},
                       {"name": "manifest.json/idle.png"}, {"name": "MANIFEST.Json/walk/1.png"}):
            with self.subTest(change=change):
                bad = {"name": "run", **change}
                response = self.unpack_sprites([good, {**good, **bad}])
                self.assertIn("Atlas entry 2", response["error"]["data"]["message"])
                self.assertFalse(os.path.exists(os.path.join(self.dir, "sprites.zip")))

    def test_unpack_rejects_multiple_sheets(self):
        path = os.path.join(self.dir, "sheets.gif")
        Image.new("RGB", (4, 4), "red").save(path, save_all=True, append_images=[Image.new("RGB", (4, 4), "blue")])
        response = self.unpack_sprites([{"name": "walk", "x": 0, "y": 0, "w": 4, "h": 4}], path)
        self.assertIn("single-frame", response["error"]["data"]["message"])

    def test_white_balance_ignores_transparent_pixels(self):
        for method in ("gray-world", "white-patch"):
            pixels = set()
            for hidden in ((0, 0, 0, 0), (255, 0, 0, 0), (255, 255, 255, 0)):
                image = Image.new("RGBA", (40, 40), hidden)
                image.paste((200, 150, 100, 255), (10, 10, 30, 30))
                out = self.invoke("image.adjust.white-balance", {"method": method}, self.png("wb.png", image))
                pixels.add(_open_copy(out["result"]["outputs"]["image"]["path"]).getpixel((20, 20)))
            self.assertEqual(len(pixels), 1, method)
        empty = self.png("empty.png", Image.new("RGBA", (8, 8), (9, 9, 9, 0)))
        self.assertIn("result", self.invoke("image.adjust.white-balance", path=empty))

    def test_histogram_ignores_transparent_pixels(self):
        image = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
        image.paste((200, 150, 100, 255), (10, 10, 30, 30))
        histogram = self.invoke("image.analyze.histogram", path=self.png("cutout.png", image))["result"]["outputs"]["histogram"]
        with open(histogram["path"], encoding="utf-8") as f:
            red = json.load(f)["channels"]["red"]
        self.assertEqual((red["mean"], red["min"], red["max"], sum(red["histogram"])), (200, 200, 200, 400))

    def test_empty_cutout_has_no_colours_to_measure(self):
        clear = Image.new("RGBA", (8, 8), (253, 1, 2, 0))
        path = self.png("clear.png", clear)
        res = self.invoke("image.analyze.histogram", path=path)
        self.assertIn("fully transparent", res.get("error", {}).get("message", ""))
        for cap in ("image.adjust.white-balance", "image.filter.sharpen"):
            out = self.invoke(cap, path=path)["result"]["outputs"]["image"]
            self.assertEqual(_open_copy(out["path"]).tobytes(), clear.tobytes())

    def test_sharpen_does_not_outline_transparent_edges(self):
        for hidden in ((0, 0, 0, 0), (255, 255, 255, 0)):
            for alpha in (255, 128):
                image = Image.new("RGBA", (40, 40), hidden)
                image.paste((200, 150, 100, alpha), (10, 10, 30, 30))
                out = self.invoke("image.filter.sharpen", path=self.png("cutout.png", image))
                sharp = _open_copy(out["result"]["outputs"]["image"]["path"])
                for spot in ((10, 20), (10, 10), (20, 20)):
                    pixel = sharp.getpixel(spot)
                    self.assertEqual(pixel[3], alpha)
                    for got, want in zip(pixel, (200, 150, 100)):
                        self.assertAlmostEqual(got, want, delta=3 if alpha == 255 else 8)
                self.assertEqual(sharp.getpixel((0, 0))[3], 0)

    def test_odd_spaces_and_invisible_marks_are_not_drawn_as_boxes(self):
        path = os.path.join(self.dir, "words.txt")
        drawn = []
        for text in ("a b\nc", "\ufeffa\u00a0b\r\nc", "a\tb\nc", "a\u202fb\u2028c", "a\u200d b\u00ad\n\u200bc",
                     "a\ufe0f b\fc"):
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            reply = self.call({"method": "invoke", "params": {
                "capability": "design.typeset.text-image", "settings": {},
                "inputs": {"text": {"path": path}}, "output_dir": self.dir}})[0]
            replies = [reply, self.invoke("image.composite.text", {"text": text, "size": 12}),
                       self.invoke("image.composite.watermark", {"text": text, "size": 12})]
            drawn.append([_open_copy(r["result"]["outputs"]["image"]["path"]).tobytes() for r in replies[:1]]
                         + ["result" in r for r in replies])
        self.assertTrue(all(d == drawn[0] for d in drawn))

    def test_sharpen_does_not_mix_separate_colours(self):
        red, blue = (200, 60, 60, 255), (60, 60, 200, 255)
        for width in (3, 30):
            image = Image.new("RGBA", (200, 60), (0, 0, 0, 0))
            image.paste(red, (30, 10, 30 + width, 50))
            image.paste(blue, (120, 10, 120 + width, 50))
            sharp = _open_copy(self.invoke("image.filter.sharpen", path=self.png("bars.png", image))
                               ["result"]["outputs"]["image"]["path"])
            for x, want in ((30, red), (29 + width, red), (120, blue), (119 + width, blue)):
                for y in (10, 30, 49):
                    for got, expected in zip(sharp.getpixel((x, y)), want):
                        self.assertAlmostEqual(got, expected, delta=3, msg=f"width {width} at {x},{y}")

    def test_float_pictures_keep_their_brightness(self):
        def saved(*values):
            path = os.path.join(self.dir, "height.tif")
            image = Image.new("F", (len(values), 1))
            image.putdata(values)
            image.save(path)
            return path

        def values(out):
            image = _open_copy(out["result"]["outputs"]["image"]["path"])
            return list((image if image.mode.startswith("I;16") else image.convert("L")).get_flattened_data())

        for numbers in ((0, 0.25, 1), (-0.01, 0.25, 1.5), (-0.125, 0.25, 2)):
            with self.subTest(numbers=numbers):
                path = saved(*numbers)
                self.assertEqual(values(self.invoke("image.adjust.grayscale@1", path=path)), [0, 64, 255])
                self.assertEqual(values(self.invoke("image.adjust.invert@1", path=path)), [255, 191, 0])
                out = values(self.invoke("image.format.convert@1", {"format": "png", "quality": 90}, path))    # 16 bits
                for got, want in zip(out, (0, 16384, 65535)):
                    self.assertAlmostEqual(got, want, delta=1)
        path = saved(0, 0.25, 1)
        same = _open_copy(self.invoke("image.format.convert@1", {"format": "tiff", "quality": 90}, path)["result"]["outputs"]["image"]["path"])
        self.assertEqual((same.mode, list(same.get_flattened_data())), ("F", [0, 0.25, 1]))
        # The range does not depend on the picture: a highlight that is too bright is an error, not another scale.
        for numbers in ((0, 0.25, 2.01), (0, 63.75, 255), (-0.13, 0.25, 1), (0, 1e9, 1)):
            for capability, settings in (("image.adjust.grayscale@1", {}), ("image.format.convert@1", {"format": "png", "quality": 90})):
                with self.subTest(numbers=numbers, capability=capability):
                    self.assertIn("black is 0 and white is 1", self.invoke(capability, settings, saved(*numbers))["error"]["message"])
        for odd in (float("nan"), float("inf"), float("-inf")):
            for numbers in ((0, odd, 1), (odd, 0, 1), (0, 1, odd), (odd, odd, odd)):
                with self.subTest(numbers=numbers):
                    self.assertIn("not numbers", self.invoke("image.adjust.grayscale@1", path=saved(*numbers))["error"]["message"])

    def test_32_bit_whole_number_pictures_are_read_as_16_bit_grays(self):
        def saved(*values):
            path = os.path.join(self.dir, "scan.tif")
            image = Image.new("I", (len(values), 8))
            image.putdata(values * 8)
            image.save(path)
            return path

        def row(capability, settings, path):
            out = self.invoke(capability, settings, path)
            image = _open_copy(out["result"]["outputs"]["image"]["path"])
            gray = image if image.mode.startswith(("I;16", "I")) else image.convert("L")
            return list(gray.get_flattened_data())[:gray.width]

        path = saved(0, 30000, 65535)
        for name, want in (("jpeg", (0, 117, 255)), ("webp", (0, 117, 255)), ("png", (0, 30000, 65535))):
            with self.subTest(format=name):
                for got, expected in zip(row("image.format.convert@1", {"format": name, "quality": 100}, path), want):
                    self.assertAlmostEqual(got, expected, delta=12 if name != "png" else 0)
        self.assertEqual(row("image.geometry.flip@1", {"direction": "horizontal"}, path), [65535, 30000, 0])
        self.assertEqual(row("image.adjust.invert@1", {}, path), [255, 138, 0])
        kept = _open_copy(self.invoke("image.format.convert@1", {"format": "tiff", "quality": 90}, path)
                          ["result"]["outputs"]["image"]["path"])
        self.assertEqual((kept.mode, list(kept.get_flattened_data())[:3]), ("I", [0, 30000, 65535]))
        for numbers in ((0, 65536), (-1, 100), (0, 2 ** 31 - 1)):
            for capability, settings in (("image.adjust.invert@1", {}), ("image.format.convert@1", {"format": "png", "quality": 90})):
                with self.subTest(numbers=numbers, capability=capability):
                    self.assertIn("0 to 65535", self.invoke(capability, settings, saved(*numbers))["error"]["message"])

    def test_a_brand_source_picture_out_of_range_is_not_read_as_text(self):
        path = os.path.join(self.dir, "logo.tif")
        Image.new("I", (60, 60), 100000).save(path)
        made = self.invoke("design.brand.extract-kit@1", path=self._make_brand_logo())
        kit = made["result"]["outputs"]["kit"]["path"]
        out = self.call({"method": "invoke", "params": {
            "capability": "design.brand.apply-kit@1", "settings": {}, "output_dir": self.dir,
            "inputs": {"source": {"path": path, "format": "tiff"}, "kit": {"path": kit, "format": "zip"}}}})[0]
        self.assertIn("0 to 65535", out.get("error", {}).get("message", ""))

    def test_sideways_uncompressed_tiffs_are_not_scrambled(self):
        picture = Image.new("L", (300, 180), 255)
        draw = ImageDraw.Draw(picture)
        draw.ellipse((20, 20, 120, 160), fill=80)
        draw.rectangle((160, 30, 280, 90), fill=0)
        plain, packed = os.path.join(self.dir, "side.tif"), os.path.join(self.dir, "side-lzw.tif")

        def made(capability, settings, path):
            out = self.invoke(capability, settings, path)["result"]["outputs"]["image"]["path"]
            image = _open_copy(out)
            return image.size, image.convert("RGBA").tobytes()

        for mode in ("L", "CMYK", "RGBA", "P"):
            for turn in (5, 6, 7, 8):
                picture.convert(mode).save(plain, tiffinfo={274: turn})
                picture.convert(mode).save(packed, compression="tiff_lzw", tiffinfo={274: turn})
                for capability, settings in (("image.geometry.auto-orient@1", {}),
                                             ("image.format.convert@1", {"format": "png", "quality": 90})):
                    with self.subTest(mode=mode, turn=turn, capability=capability):
                        got = made(capability, settings, plain)
                        self.assertEqual(got[0], (180, 300))
                        self.assertEqual(got, made(capability, settings, packed))
        base = os.path.join(self.dir, "base.png")
        Image.new("RGB", (180, 300), "white").save(base)
        picture.save(plain, tiffinfo={274: 6})
        picture.save(packed, compression="tiff_lzw", tiffinfo={274: 6})

        def covered(overlay):
            out = self.call({"method": "invoke", "params": {
                "capability": "image.composite.overlay@1", "settings": {}, "output_dir": self.dir,
                "inputs": {"image": {"path": base}, "overlay": {"path": overlay}}}})[0]
            return _open_copy(out["result"]["outputs"]["image"]["path"]).tobytes()

        self.assertEqual(covered(plain), covered(packed))

    def test_properties_describe_a_float_picture_as_it_is(self):
        path = os.path.join(self.dir, "depth.tif")
        for numbers in ((0, 0.25, 1), (0, 80.5, 1200), (0, float("nan"), 1)):
            image = Image.new("F", (3, 1))
            image.putdata(numbers)
            image.save(path)
            with self.subTest(numbers=numbers):
                props = self.invoke("image.analyze.properties@1", path=path)["result"]["outputs"]["properties"]["props"]
                self.assertEqual((props["mode"], props["width"], props["source_format"]), ("F", 3, "tiff"))

    def test_gray_pictures_drop_an_rgb_profile(self):
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        gray = srgb[:16] + b"GRAY" + srgb[20:]  # only the header matters here
        for mode, color in (("RGB", (200, 120, 40)), ("RGBA", (200, 120, 40, 90))):
            path = os.path.join(self.dir, "profiled.png")
            Image.new(mode, (8, 8), color).save(path, icc_profile=srgb)
            for capability, kept in (("image.adjust.grayscale@1", None), ("image.adjust.invert@1", srgb)):
                with self.subTest(mode=mode, capability=capability):
                    out = _open_copy(self.invoke(capability, path=path)["result"]["outputs"]["image"]["path"])
                    self.assertEqual(out.info.get("icc_profile"), kept)
        path = os.path.join(self.dir, "scan.png")
        Image.new("L", (8, 8), 99).save(path, icc_profile=gray)
        out = _open_copy(self.invoke("image.geometry.flip@1", path=path)["result"]["outputs"]["image"]["path"])
        self.assertEqual(out.info.get("icc_profile"), gray)

    def test_sharpen_keeps_flat_shapes_hidden_colours_and_gray(self):
        for size in (3, 20):
            image = Image.new("RGBA", (60, 60), (200, 150, 100, 0))
            image.paste((200, 150, 100, 255), (30, 30, 30 + size, 30 + size))
            for radius in (0.5, 2, 20):
                out = self.invoke("image.filter.sharpen", {"radius": radius, "threshold": 0},
                                  self.png("small.png", image))
                sharp = _open_copy(out["result"]["outputs"]["image"]["path"])
                self.assertEqual(sharp.getpixel((0, 0)), (200, 150, 100, 0))
                if size == 20 or radius < 20:  # a speck under a blur this wide leaves little colour to go by
                    for got, want in zip(sharp.getpixel((30, 30)), (200, 150, 100, 255)):
                        self.assertAlmostEqual(got, want, delta=6, msg=f"size {size}, radius {radius}")
        gray = Image.new("LA", (20, 20), (0, 0))
        gray.paste((180, 255), (5, 5, 15, 15))
        out = self.invoke("image.filter.sharpen", path=self.png("gray.png", gray))["result"]["outputs"]["image"]
        self.assertEqual((out["props"]["mode"], _open_copy(out["path"]).getpixel((5, 5))), ("LA", (180, 255)))

    def test_text_the_font_cannot_draw_is_an_error(self):
        path = os.path.join(self.dir, "words.txt")
        photo = self.png("photo.png", Image.new("RGB", (300, 200)))
        for text, missing in (("Hello, it\u2019s 50% off!\nBye", None), ("Hi \u062e\u0648\u0634", "\u062e\u0648\u0634"),
                              ("Caf\u00e9", "\u00e9"), ("\u6b22\u8fce", "\u6b22\u8fce")):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            typeset = self.call({"method": "invoke", "params": {
                "capability": "design.typeset.text-image", "settings": {},
                "inputs": {"text": {"path": path}}, "output_dir": self.dir}})[0]
            for reply in (typeset, self.invoke("image.composite.text", {"text": text}, photo),
                          self.invoke("image.composite.watermark", {"text": text}, photo)):
                if missing is None:
                    self.assertIn("result", reply)
                else:
                    self.assertIn(missing, reply["error"]["message"])

    def ink(self, capability, settings, size=(200, 100)):
        """The box that holds every dark pixel drawn on a white picture, and how many there are."""
        path = self.png("white.png", Image.new("RGB", size, "white"))
        reply = self.invoke(capability, settings, path)
        with Image.open(reply["result"]["outputs"]["image"]["path"]) as im:
            self.assertEqual(im.size, size)
            dark = im.convert("L").point(lambda v: 255 if v < 200 else 0)
        return dark.getbbox(), dark.histogram()[255]

    def test_long_text_is_wrapped_or_shrunk_instead_of_cut_off(self):
        text = "This caption is much wider than the picture it is written on"
        black = {"text": text, "color": "#000000"}
        for size in ((200, 100), (100, 300), (480, 60)):
            for capability, settings, places in (
                    ("image.composite.text", {"stroke_width": 0}, ("bottom", "center", "top-left", "bottom-right")),
                    ("image.composite.watermark", {"opacity": 1}, ("bottom-right", "top-left", "center"))):
                for place in places:
                    with self.subTest(size=size, capability=capability, place=place):
                        key = "position" if "text" in capability.split(".") else "placement"
                        box, _ = self.ink(capability, {**black, **settings, key: place}, size)
                        self.assertGreater(min(box[0], box[1], size[0] - box[2], size[1] - box[3]), 0, box)
                        self.assertGreater(box[2] - box[0], size[0] * 0.3)

    def test_long_text_keeps_its_size_when_wrapping_is_enough(self):
        settings = {"color": "#000000", "stroke_width": 0, "size": 24, "position": "center"}
        one, _ = self.ink("image.composite.text", {**settings, "text": "HHHH"}, (200, 200))
        two, _ = self.ink("image.composite.text", {**settings, "text": "HHHH HHHH HHHH"}, (200, 200))
        self.assertGreater(two[3] - two[1], 2 * (one[3] - one[1]))
        _, letter = self.ink("image.composite.text", {**settings, "text": "H"}, (200, 200))
        _, all_letters = self.ink("image.composite.text", {**settings, "text": "HHHH HHHH HHHH"}, (200, 200))
        self.assertAlmostEqual(all_letters / letter, 12, delta=1)

    def test_a_long_tiled_watermark_shows_every_word(self):
        settings = {"color": "#000000", "opacity": 1, "size": 40, "placement": "tiled"}
        for size in ((200, 100), (100, 300)):
            box, count = self.ink("image.composite.watermark", {**settings, "text": "Not for sale, sample picture only"}, size)
            self.assertIsNotNone(box, "nothing was drawn")
            self.assertGreater(count, 150)

    def test_text_that_can_never_fit_is_refused(self):
        for capability in ("image.composite.text", "image.composite.watermark"):
            reply = self.invoke(capability, {"text": "far too many words " * 20})
            self.assertIn("too long", reply["error"]["message"])

    def test_pixelate_averages_each_block(self):
        checker = Image.new("RGB", (40, 40))
        checker.putdata([(255, 255, 255) if (x // 2 + y // 2) % 2 else (0, 0, 0) for y in range(40) for x in range(40)])
        for mode in ("RGB", "P", "1", "L"):
            path = self.png("checker.png", checker.convert(mode))
            reply = self.invoke("image.filter.pixelate", {"block_size": 20}, path)
            with Image.open(reply["result"]["outputs"]["image"]["path"]) as im:
                for value in im.convert("RGB").getpixel((5, 5)):
                    self.assertAlmostEqual(value, 128, delta=3, msg=mode)
        cutout = Image.new("RGBA", (40, 40), (0, 255, 0, 0))
        cutout.paste((255, 0, 0, 255), (0, 0, 10, 40))
        reply = self.invoke("image.filter.pixelate", {"block_size": 20}, self.png("cutout.png", cutout))
        with Image.open(reply["result"]["outputs"]["image"]["path"]) as im:
            self.assertEqual(im.getpixel((5, 5))[:3], (255, 0, 0))
            self.assertAlmostEqual(im.getpixel((5, 5))[3], 128, delta=1)
            self.assertEqual(im.getpixel((35, 5))[3], 0)

    def glitch_all(self, *jobs):
        """Run (picture, settings) pairs through one process, as starting it takes most of the time."""
        requests = []
        for image, settings in jobs:
            folder = tempfile.mkdtemp(dir=self.dir)
            path = os.path.join(folder, "in.png")
            image.save(path)
            requests.append({"method": "invoke", "params": {
                "capability": "image.filter.glitch", "settings": settings,
                "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": folder}})
        replies = self.call(*requests)
        self.assertEqual(len(replies), len(jobs))
        for reply in replies:
            self.assertIn("result", reply, reply)
        return [_open_copy(reply["result"]["outputs"]["image"]["path"]) for reply in replies]

    def glitch(self, image, **settings):
        return self.glitch_all((image, settings))[0]

    def test_glitch_slices_move_whole_rows_and_lose_nothing(self):
        ramp = Image.linear_gradient("L").rotate(90).resize((200, 120)).convert("RGB")
        for strength in (0.2, 1):
            with self.subTest(strength=strength):
                out = self.glitch(ramp, strength=strength, color_split=0)
                moved = 0
                for y in range(120):
                    before = [ramp.getpixel((x, y)) for x in range(200)]
                    after = [out.getpixel((x, y)) for x in range(200)]
                    reach = round(200 * 0.3 * strength)
                    shifts = [by for by in range(-reach, reach + 1) if after == before[-by:] + before[:-by]]
                    self.assertTrue(shifts, f"row {y} is not the same row moved sideways")
                    moved += after != before
                self.assertGreater(moved, 12)
                self.assertLess(moved, 120)

    def test_glitch_repeats_for_a_seed_and_changes_with_it(self):
        photo = Image.effect_noise((120, 90), 80).convert("RGB")
        first, again, other = self.glitch_all(*((photo, {"seed": seed}) for seed in (7, 7, 8)))
        self.assertEqual(first.tobytes(), again.tobytes())
        self.assertNotEqual(first.tobytes(), other.tobytes())

    def test_glitch_at_nothing_returns_the_same_pixels(self):
        photo = Image.effect_noise((60, 40), 80).convert("RGB")
        cutout = photo.convert("RGBA")
        cutout.putalpha(Image.linear_gradient("L").resize((60, 40)))
        jobs = [(image, {"style": style, "strength": 0, "color_split": 0})
                for image in (photo, cutout) for style in ("slices", "trail")]
        for (image, settings), out in zip(jobs, self.glitch_all(*jobs)):
            with self.subTest(mode=image.mode, style=settings["style"]):
                self.assertEqual((out.mode, out.size), (image.mode, image.size))
                for x, y in ((30, 5), (10, 20), (59, 39)):
                    self.assertEqual(out.getpixel((x, y)), image.getpixel((x, y)))

    def test_glitch_trail_goes_behind_the_part_in_each_direction(self):
        picture = Image.new("RGB", (100, 100), "white")
        picture.paste("red", (40, 40, 60, 60))
        picture.paste("blue", (48, 48, 52, 52))
        directions = {
            "left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1),
            "up-left": (-1, -1), "up-right": (1, -1), "down-left": (-1, 1), "down-right": (1, 1),
        }
        settings = {"style": "trail", "box": "40,40,20,20", "copies": 2, "strength": 1, "color_split": 0}
        results = self.glitch_all(*((picture, {**settings, "direction": direction}) for direction in directions))
        for (direction, (across, down)), out in zip(directions.items(), results):
            with self.subTest(direction=direction):
                self.assertEqual(out.crop((40, 40, 60, 60)).tobytes(), picture.crop((40, 40, 60, 60)).tobytes())
                for far in (20, 40):        # both copies show their middle
                    self.assertEqual(out.getpixel((50 + across * far, 50 + down * far)), (0, 0, 255))
                self.assertEqual(out.getpixel((50 - across * 20, 50 - down * 20)), (255, 255, 255))

    def test_glitch_trail_follows_the_visible_part_of_a_cutout(self):
        cutout = Image.new("RGBA", (100, 60), (0, 255, 0, 0))       # green, but invisible
        cutout.paste((200, 40, 40, 128), (5, 20, 15, 30))
        out = self.glitch(cutout, style="trail", copies=2, strength=1, direction="right", color_split=0)
        for x in (10, 30, 50):
            pixel = out.getpixel((x, 25))
            self.assertAlmostEqual(pixel[3], 128, delta=1)          # soft pixels are not laid over themselves
            self.assertAlmostEqual(pixel[0], 200, delta=2)
        self.assertEqual(out.getpixel((70, 25))[3], 0)
        self.assertEqual(out.getpixel((20, 25))[3], 0)

    def test_glitch_colours_drift_apart_without_showing_hidden_ones(self):
        line = Image.new("RGB", (100, 10), "black")
        line.paste("white", (50, 0, 52, 10))
        out = self.glitch(line, strength=0, color_split=5)
        self.assertEqual([out.getpixel((x, 5)) for x in (45, 50, 55)], [(255, 0, 0), (0, 255, 0), (0, 0, 255)])
        flat = self.glitch(Image.new("RGB", (100, 10), (90, 120, 150)), strength=0, color_split=10)
        self.assertEqual(flat.getcolors(), [(1000, (90, 120, 150))])        # no gap at the edges

        cutout = Image.new("RGBA", (100, 10), (255, 255, 255, 0))           # white, but invisible
        cutout.paste((255, 255, 255, 255), (50, 0, 52, 10))
        out = self.glitch(cutout, strength=0, color_split=5)
        self.assertEqual([out.getpixel((x, 5)) for x in (45, 50, 55)],
                         [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)])
        self.assertEqual(out.getpixel((20, 5))[3], 0)

    def test_glitch_accepts_every_kind_of_picture_and_tiny_ones(self):
        photo = Image.linear_gradient("L").resize((40, 30))
        images = [photo.convert(mode) for mode in ("1", "L", "LA", "P", "RGB", "RGBA")]
        images.append(photo.convert("I").point(lambda value: value * 257).convert("I;16"))
        jobs = [(image, {"style": style}) for image in images for style in ("slices", "trail")]
        for (image, settings), out in zip(jobs, self.glitch_all(*jobs)):
            with self.subTest(mode=image.mode, style=settings["style"]):
                self.assertEqual(out.size, (40, 30))
                self.assertEqual(out.mode, "RGBA" if image.mode in ("LA", "RGBA") else "RGB")
        jobs = [(Image.new("RGB", size, "red"), {"style": style, "strength": 1, "color_split": 10})
                for size in ((1, 1), (1, 9), (9, 1), (2, 3)) for style in ("slices", "trail")]
        for (image, settings), out in zip(jobs, self.glitch_all(*jobs)):
            with self.subTest(size=image.size, style=settings["style"]):
                self.assertEqual(out.getcolors(), [(image.width * image.height, (255, 0, 0))])

    def test_glitch_keeps_an_rgb_profile_and_drops_a_grey_one(self):
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        grey = srgb[:16] + b"GRAY" + srgb[20:]
        for mode, profile, kept in (("RGB", srgb, True), ("L", grey, False)):
            for settings in ({}, {"style": "trail", "color_split": 0}):
                with self.subTest(mode=mode, settings=settings):
                    path = os.path.join(self.dir, "profiled.png")
                    Image.new(mode, (40, 30)).save(path, icc_profile=profile)
                    out = self.invoke("image.filter.glitch", settings, path)["result"]["outputs"]["image"]["path"]
                    self.assertEqual("icc_profile" in _open_copy(out).info, kept)

    def test_glitch_refuses_animations_and_boxes_outside_the_picture(self):
        path = os.path.join(self.dir, "moving.gif")
        Image.new("RGB", (20, 20), "red").save(path, save_all=True, append_images=[Image.new("RGB", (20, 20), "blue")])
        self.assertIn("single-frame", self.invoke("image.filter.glitch", {}, path)["error"]["message"])
        for box, reason in (("500,500,10,10", "does not overlap"), ("1,2,3", "four whole numbers")):
            reply = self.invoke("image.filter.glitch", {"style": "trail", "box": box})
            self.assertIn(reason, reply["error"]["message"])

    def test_animation_frames_of_another_shape_are_not_stretched(self):
        path = os.path.join(self.dir, "mixed.zip")
        with zipfile.ZipFile(path, "w") as zf:
            for name, size in (("1.png", (60, 60)), ("2.png", (120, 60)), ("3.png", (30, 30))):
                data = io.BytesIO()
                Image.new("RGB", size, "red").save(data, "PNG")
                zf.writestr(name, data.getvalue())
        for fmt in ("gif", "webp"):
            reply = self.call({"method": "invoke", "params": {
                "capability": "image.animated.assemble", "settings": {"format": fmt},
                "inputs": {"frames": {"path": path}}, "output_dir": self.dir}})[0]
            boxes = []
            with Image.open(reply["result"]["outputs"]["image"]["path"]) as im:
                for i in range(im.n_frames):
                    im.seek(i)
                    boxes.append(im.convert("RGBA").getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox())
            self.assertEqual(boxes, [(0, 0, 60, 60), (0, 15, 60, 45), (0, 0, 60, 60)], fmt)

    def test_animated_color_adjust_preserves_frames_timing_and_shifts_temperature(self):
        gif_path = os.path.join(self.dir, "warm.gif")
        frames = [Image.new("RGB", (32, 32), color) for color in ((210, 206, 190), (200, 198, 182), (190, 188, 174))]
        frames[0].save(gif_path, format="GIF", save_all=True, append_images=frames[1:], duration=[80, 140, 220], loop=2)

        cool = self.invoke("image.animated.color-adjust", {"temperature": -50, "tint": 10, "brightness": 5}, gif_path)
        cool_out = cool["result"]["outputs"]["image"]
        self.assertEqual(cool_out["format"], "gif")
        self.assertEqual(cool_out["props"]["frames"], 3)
        with Image.open(cool_out["path"]) as im:
            self.assertEqual(im.n_frames, 3)
            self.assertEqual(im.info.get("loop"), 2)
            durs = []
            for idx, orig in enumerate(((210, 206, 190), (200, 198, 182), (190, 188, 174))):
                im.seek(idx)
                durs.append(im.info.get("duration"))
                r, g, b = im.convert("RGB").getpixel((16, 16))
                self.assertGreater(b - r, orig[2] - orig[0], f"frame {idx} did not cool")
            self.assertEqual(durs, [80, 140, 220])

        warm = self.invoke("image.animated.color-adjust", {"temperature": 50}, gif_path)
        with Image.open(warm["result"]["outputs"]["image"]["path"]) as im:
            im.seek(0)
            r, g, b = im.convert("RGB").getpixel((16, 16))
            self.assertGreater(r - b, 210 - 190)

        webp_path = os.path.join(self.dir, "alpha.webp")
        wframes = []
        for c in ((180, 180, 180, 255), (160, 160, 160, 255)):
            canvas = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
            canvas.paste(c, (6, 6, 18, 18))
            wframes.append(canvas)
        wframes[0].save(webp_path, format="WEBP", save_all=True, append_images=wframes[1:], duration=[100, 150], loop=0, background=(0, 0, 0, 0), kmax=1)
        wres = self.invoke("image.animated.color-adjust", {"temperature": -40}, webp_path)
        self.assertEqual(wres["result"]["outputs"]["image"]["format"], "webp")
        with Image.open(wres["result"]["outputs"]["image"]["path"]) as im:
            self.assertEqual(im.n_frames, 2)
            im.seek(0)
            self.assertEqual(im.convert("RGBA").getpixel((2, 2))[3], 0)
            r, g, b, a = im.convert("RGBA").getpixel((12, 12))
            self.assertEqual(a, 255)
            self.assertGreater(b, r)

    def test_text_image_from_files_saved_by_windows_programs(self):
        def typeset(encoding, words="Hello\nWorld\n"):
            path = os.path.join(self.dir, "words.txt")
            with open(path, "w", encoding=encoding) as f:
                f.write(words)
            return self.call({"method": "invoke", "params": {
                "capability": "design.typeset.text-image@1", "settings": {"size": 24},
                "inputs": {"text": {"path": path, "format": "txt"}}, "output_dir": self.dir}})[0]

        def picture(encoding):
            response = typeset(encoding)
            self.assertIn("result", response, response)
            image = _open_copy(response["result"]["outputs"]["image"]["path"])
            return image.size, image.tobytes()

        expected = picture("utf-8")
        for encoding in ("utf-8-sig", "utf-16"):
            with self.subTest(encoding=encoding):
                self.assertEqual(picture(encoding), expected)
        # The built-in font has no accents. The message names the letters as they were typed.
        self.assertIn("cannot draw these characters: '\u00e9'", typeset("cp1252", "Caf\u00e9")["error"]["message"])


    def _playback(self, path):
        """What a viewer plays: each frame's time and colour, and the loop count (None plays once)."""
        with Image.open(path) as im:
            frames = []
            for index in range(im.n_frames):
                im.seek(index)
                im.load()                             # WebP knows a frame's time only after this
                frames.append((int(im.info["duration"]), im.convert("RGB").getpixel((8, 8))))
            return frames, im.info.get("loop")

    def test_animated_color_adjust_keeps_webp_timing(self):
        path = os.path.join(self.dir, "timed.webp")
        times = [40, 60, 80, 500]
        for alpha in (255, 128):
            frames = [Image.new("RGBA", (16, 16), (*color, alpha)) for color in
                      ((200, 60, 60), (60, 200, 60), (60, 60, 200), (200, 200, 60))]
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=3, lossless=True)
            with self.subTest(alpha=alpha):
                out = self.invoke("image.animated.color-adjust", {"brightness": 10}, path)["result"]["outputs"]["image"]
                played, loop = self._playback(out["path"])
                self.assertEqual([time for time, _ in played], times)
                self.assertEqual(loop, 3)

    def test_animated_color_adjust_keeps_the_gif_loop_count(self):
        path = os.path.join(self.dir, "loops.gif")
        for alpha in (255, 0):
            frames = [Image.new("RGBA", (16, 16), color) for color in ("red", "green", "blue")]
            for frame in frames:
                frame.putpixel((0, 0), (0, 0, 0, alpha))
            for loop in (None, 0, 3):                 # no loop count plays once, 0 plays forever
                options = {} if loop is None else {"loop": loop}
                frames[0].save(path, save_all=True, append_images=frames[1:], duration=[80, 140, 220], disposal=2,
                               **options)
                self.assertEqual(self._playback(path)[1], loop)
                with self.subTest(alpha=alpha, loop=loop):
                    out = self.invoke("image.animated.color-adjust", {"contrast": 10}, path)["result"]["outputs"]["image"]
                    played, kept = self._playback(out["path"])
                    self.assertEqual([time for time, _ in played], [80, 140, 220])
                    self.assertEqual(kept, loop)
                    self.assertEqual(out["props"]["loop"], loop)

    def test_animated_color_adjust_leaves_out_the_apng_poster(self):
        poster, red, blue = [Image.new("RGB", (16, 16), color) for color in ("white", "red", "blue")]
        for separate in (True, False):
            frames = [poster, red, blue] if separate else [red, blue]
            frames[0].save(self.rgba, save_all=True, append_images=frames[1:], default_image=separate,
                           duration=[120, 300], loop=0)
            with self.subTest(default_image=separate):
                out = self.invoke("image.animated.color-adjust", {})["result"]["outputs"]["image"]
                self.assertEqual(out["props"]["frames"], 2)
                self.assertEqual(self._playback(out["path"]), ([(120, (255, 0, 0)), (300, (0, 0, 255))], 0))

    def test_convert_profile_gives_the_same_file_every_time(self):
        # The sRGB or LAB profile Pillow builds is stamped with the current time.
        path = self.png("photo.png", Image.new("RGB", (8, 8), (200, 120, 40)))
        for target, name in (("srgb", "image.png"), ("lab", "image.tiff")):
            with self.subTest(target=target):
                files = []
                for _ in range(2):
                    out = self.invoke("image.color.convert-profile@1", {"target": target}, path)
                    out = out["result"]["outputs"]["image"]["path"]
                    with Image.open(out) as image:
                        profile = image.info["icc_profile"]
                    self.assertEqual(struct.unpack(">6H", profile[24:36]), (2000, 1, 1, 0, 0, 0))
                    ImageCms.ImageCmsProfile(io.BytesIO(profile))  # still a valid profile
                    with open(out, "rb") as f:
                        files.append(f.read())
                self.assertEqual(files[0], files[1])


    def _make_brand_logo(self, name="brand_logo.png", dark_bg=False):
        path = os.path.join(self.dir, name)
        bg = (14, 18, 28) if dark_bg else (250, 250, 252)
        im = Image.new("RGB", (240, 160), bg)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(im)
        draw.rounded_rectangle([24, 24, 116, 136], radius=18, fill=(22, 119, 86))
        draw.ellipse([132, 30, 212, 110], fill=(234, 88, 12))
        draw.rectangle([132, 118, 212, 136], fill=(29, 78, 216))
        im.save(path, "PNG")
        return path

    def test_brand_refuses_invisible_images_and_unsupported_glyphs(self):
        blank = self.png("blank.png", Image.new("RGBA", (36, 36)))
        logo = self._make_brand_logo()
        for path, name, note in [(blank, "", "transparent"), (logo, "你好", "cannot draw")]:
            reply = self.invoke("design.brand.extract-kit@1", {"brand_name": name}, path)
            self.assertIn(note, reply["error"]["message"])

    def test_brand_reports_when_text_cannot_fit_in_the_layout(self):
        logo = self._make_brand_logo()
        reply = self.call({"method": "invoke", "params": {
            "capability": "design.brand.apply-kit",
            "settings": {"eyebrow": "W" * 180},
            "inputs": {"source": {"path": logo}, "kit": {"path": logo}},
            "output_dir": self.dir,
        }})[0]
        self.assertIn("does not fit", reply["error"]["message"])

    def test_brand_contrast_uses_the_exact_ratio(self):
        logo = self.png("threshold.png", Image.new("RGB", (50, 50), "#787864"))
        reply = self.invoke("design.brand.extract-kit@1", {}, logo)
        with zipfile.ZipFile(reply["result"]["outputs"]["kit"]["path"]) as zf:
            kit = json.loads(zf.read("brand-kit.json"))
        self.assertEqual(kit["colors"]["primary"]["hex"], "#787864")
        self.assertEqual(kit["colors"]["on_primary"]["hex"], "#000000")
        self.assertGreaterEqual(kit["contrast"]["on_primary"]["ratio"], 4.5)

    def test_brand_extract_kit_outputs_structured_archive_and_wcag_tokens(self):
        logo = self._make_brand_logo("acme_logo.png", dark_bg=False)
        reply = self.call({"method": "invoke", "params": {
            "capability": "design.brand.extract-kit",
            "settings": {"brand_name": "Acme Labs", "mode": "auto"},
            "inputs": {"image": {"path": logo}},
            "output_dir": self.dir,
        }})[0]
        kit_out = reply["result"]["outputs"]["kit"]
        self.assertEqual(kit_out["format"], "zip")
        self.assertEqual(kit_out["props"]["brand_name"], "Acme Labs")
        self.assertEqual(kit_out["props"]["default_theme"], "light")

        with zipfile.ZipFile(kit_out["path"], "r") as zf:
            names = zf.namelist()
            self.assertEqual(names, ["brand-kit.json", "brand-sheet.png", "tokens.css", "tokens.json"])
            for info in zf.infolist():
                self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
            kit_data = json.loads(zf.read("brand-kit.json").decode("utf-8"))
            self.assertEqual(kit_data["brand_name"], "Acme Labs")
            self.assertTrue(kit_data["contrast"]["ink_on_light_bg"]["aa_normal"])
            self.assertTrue(kit_data["contrast"]["muted_on_light_bg"]["aa_normal"])
            self.assertTrue(kit_data["contrast"]["ink_on_dark_bg"]["aa_normal"])
            self.assertTrue(kit_data["contrast"]["muted_on_dark_bg"]["aa_normal"])

            css = zf.read("tokens.css").decode("utf-8")
            self.assertIn("--brand-primary:", css)
            self.assertIn('[data-theme="dark"]', css)

            dtcg = json.loads(zf.read("tokens.json").decode("utf-8"))
            self.assertEqual(dtcg["color"]["brand"]["primary"]["$type"], "color")
            token = dtcg["color"]["brand"]["primary"]["$value"]
            self.assertEqual(token["colorSpace"], "srgb")
            self.assertEqual(token["hex"], kit_data["colors"]["primary"]["hex"])
            self.assertEqual([round(v * 255) for v in token["components"]], kit_data["colors"]["primary"]["rgb"])
            self.assertEqual(dtcg["radius"]["sm"]["$value"], {"value": 8, "unit": "px"})

            with Image.open(io.BytesIO(zf.read("brand-sheet.png"))) as sheet:
                self.assertEqual(sheet.size, (1200, 800))

        # Dark background logo auto-detects dark default theme
        dark_logo = self._make_brand_logo("dark_logo.png", dark_bg=True)
        dark_dir = os.path.join(self.dir, "dark_out")
        os.makedirs(dark_dir, exist_ok=True)
        dark_reply = self.call({"method": "invoke", "params": {
            "capability": "design.brand.extract-kit",
            "settings": {"mode": "auto"},
            "inputs": {"image": {"path": dark_logo}},
            "output_dir": dark_dir,
        }})[0]
        self.assertEqual(dark_reply["result"]["outputs"]["kit"]["props"]["default_theme"], "dark")

    def test_brand_apply_kit_renders_all_layouts_from_brief_and_image(self):
        logo = self._make_brand_logo("brand_src.png", dark_bg=False)
        kit_dir = os.path.join(self.dir, "kit_out")
        os.makedirs(kit_dir, exist_ok=True)
        kit_zip = self.call({"method": "invoke", "params": {
            "capability": "design.brand.extract-kit",
            "settings": {"brand_name": "Sonic Studio"},
            "inputs": {"image": {"path": logo}},
            "output_dir": kit_dir,
        }})[0]["result"]["outputs"]["kit"]["path"]

        brief_path = os.path.join(self.dir, "brief.json")
        with open(brief_path, "w", encoding="utf-8") as f:
            json.dump({
                "eyebrow": "RELEASE 2.0",
                "headline": "Ship Brand Systems in Seconds",
                "subhead": "Extract WCAG-verified tokens and restyle social cards, posters, and slides deterministically.",
                "cta": "Explore the Kit",
                "stats": [
                    {"value": "4.5:1+", "label": "WCAG AA Contrast"},
                    {"value": "4 Formats", "label": "Ready Layouts"},
                    {"value": "100%", "label": "Deterministic"},
                ],
            }, f)

        expected = {
            "social-card": (1200, 1200),
            "og-banner": (1200, 630),
            "poster": (1080, 1350),
            "slide": (1600, 900),
        }
        for layout, size in expected.items():
            out_dir = os.path.join(self.dir, f"layout_{layout}")
            os.makedirs(out_dir, exist_ok=True)
            res = self.call({"method": "invoke", "params": {
                "capability": "design.brand.apply-kit",
                "settings": {"layout": layout, "theme": "dark" if layout == "poster" else "auto"},
                "inputs": {"source": {"path": brief_path}, "kit": {"path": kit_zip}},
                "output_dir": out_dir,
            }})[0]["result"]["outputs"]["image"]
            self.assertEqual(res["format"], "png")
            with Image.open(res["path"]) as im:
                self.assertEqual(im.size, size, layout)

        # Also works when source is a featured Image AND kit is a raw reference Image
        raw_dir = os.path.join(self.dir, "raw_img_apply")
        os.makedirs(raw_dir, exist_ok=True)
        raw_res = self.call({"method": "invoke", "params": {
            "capability": "design.brand.apply-kit",
            "settings": {"layout": "og-banner", "headline": "Direct Reference Styling"},
            "inputs": {"source": {"path": logo}, "kit": {"path": logo}},
            "output_dir": raw_dir,
        }})[0]["result"]["outputs"]["image"]
        with Image.open(raw_res["path"]) as im:
            self.assertEqual(im.size, (1200, 630))

    def test_brand_kit_capabilities_are_byte_for_byte_deterministic(self):
        import hashlib
        logo = self._make_brand_logo("det_logo.png", dark_bg=False)
        brief_path = os.path.join(self.dir, "det_brief.json")
        with open(brief_path, "w", encoding="utf-8") as f:
            json.dump({"headline": "Deterministic Output", "subhead": "Identical bytes every run.", "cta": "Verify"}, f)

        kit_hashes = []
        card_hashes = []
        for idx in (1, 2):
            kdir = os.path.join(self.dir, f"det_kit_{idx}")
            adir = os.path.join(self.dir, f"det_apply_{idx}")
            os.makedirs(kdir, exist_ok=True)
            os.makedirs(adir, exist_ok=True)
            kpath = self.call({"method": "invoke", "params": {
                "capability": "design.brand.extract-kit",
                "settings": {"brand_name": "Determinism Co", "mode": "light"},
                "inputs": {"image": {"path": logo}},
                "output_dir": kdir,
            }})[0]["result"]["outputs"]["kit"]["path"]
            with open(kpath, "rb") as f:
                kit_hashes.append(hashlib.sha256(f.read()).hexdigest())

            apath = self.call({"method": "invoke", "params": {
                "capability": "design.brand.apply-kit",
                "settings": {"layout": "social-card", "theme": "auto"},
                "inputs": {"source": {"path": brief_path}, "kit": {"path": kpath}},
                "output_dir": adir,
            }})[0]["result"]["outputs"]["image"]["path"]
            with open(apath, "rb") as f:
                card_hashes.append(hashlib.sha256(f.read()).hexdigest())

        self.assertEqual(kit_hashes[0], kit_hashes[1])
        self.assertEqual(card_hashes[0], card_hashes[1])

    def pack(self, **maps):
        return self.call({"method": "invoke", "params": {
            "capability": "material.texture.channel-pack@1", "settings": {},
            "inputs": {name: {"path": path} for name, path in maps.items()}, "output_dir": self.dir}})[0]

    def gray_maps(self, **values):
        return {name: self.png(f"{name}.png", Image.new("L", (4, 3), value)) for name, value in values.items()}

    def test_channel_pack_puts_each_map_in_its_channel(self):
        maps = self.gray_maps(red=10, green=20, blue=30, alpha=0)
        for names, mode, pixel in ((("red", "green", "blue"), "RGB", (10, 20, 30)),
                                   (("alpha", "blue", "green", "red"), "RGBA", (10, 20, 30, 0))):
            with self.subTest(mode=mode):
                out = self.pack(**{name: maps[name] for name in names})["result"]["outputs"]["image"]
                packed = _open_copy(out["path"])
                self.assertEqual((out["format"], packed.mode, packed.size), ("png", mode, (4, 3)))
                self.assertEqual(packed.getcolors(), [(12, pixel)])  # colour survives where alpha is 0

    def test_channel_pack_reads_every_kind_of_gray_file(self):
        ramp = Image.frombytes("L", (256, 1), bytes(range(256)))
        deep = Image.frombytes("I;16", (256, 1), b"".join(struct.pack("<H", v * 257) for v in range(256)))
        indexed = Image.frombytes("P", (256, 1), bytes(range(255, -1, -1)))
        indexed.putpalette([v for v in range(255, -1, -1) for _ in range(3)])
        clear = ramp.convert("RGBA")
        clear.putalpha(0)
        plain = self.png("ramp.png", ramp)
        for name, image in (("16-bit", deep), ("palette", indexed), ("rgb", ramp.convert("RGB")), ("rgba", clear)):
            with self.subTest(kind=name):
                out = self.pack(red=plain, green=self.png("map.png", image), blue=plain)["result"]["outputs"]["image"]
                self.assertEqual(_open_copy(out["path"]).getchannel("G").tobytes(), ramp.tobytes())

    def test_channel_pack_refuses_maps_of_another_size(self):
        maps = self.gray_maps(red=10, green=20, blue=30)
        for name in ("green", "blue", "alpha"):
            with self.subTest(map=name):
                other = self.png("other.png", Image.new("L", (8, 5)))
                message = self.pack(**{**maps, name: other})["error"]["data"]["message"]
                self.assertIn(f"the {name} map is 8x5 but the red map is 4x3", message)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "image.png")))

    def test_channel_pack_turns_maps_upright_before_comparing_sizes(self):
        maps = self.gray_maps(red=10, blue=30)
        turned = Image.new("L", (3, 4), 0)
        turned.putpixel((0, 3), 255)  # bottom left, shown top left after a clockwise quarter turn
        exif = Image.Exif()
        exif[0x0112] = 6
        path = os.path.join(self.dir, "turned.png")
        turned.save(path, exif=exif)
        packed = _open_copy(self.pack(green=path, **maps)["result"]["outputs"]["image"]["path"])
        self.assertEqual((packed.size, packed.getpixel((0, 0))), ((4, 3), (10, 255, 30)))
        self.assertNotIn(0x0112, packed.getexif())

    def test_channel_pack_refuses_multiple_frames_and_32_bit_samples(self):
        maps = self.gray_maps(red=10, green=20)
        pages = os.path.join(self.dir, "pages.tiff")
        Image.new("L", (4, 3), 1).save(pages, save_all=True, append_images=[Image.new("L", (4, 3), 2)])
        floats = os.path.join(self.dir, "floats.tiff")
        Image.new("F", (4, 3), 0.5).save(floats)
        for path, reason in ((pages, "single-frame"), (floats, "blue map has 32-bit samples")):
            with self.subTest(reason=reason):
                self.assertIn(reason, self.pack(blue=path, **maps)["error"]["data"]["message"])

    def test_channel_pack_drops_profile_and_transparency_and_repeats_exactly(self):
        maps = self.gray_maps(green=20, blue=30)
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        maps["red"] = os.path.join(self.dir, "profiled.png")
        Image.new("RGB", (4, 3), (10, 10, 10)).save(maps["red"], icc_profile=profile, transparency=(10, 10, 10))
        results = []
        for _ in range(2):
            path = self.pack(**maps)["result"]["outputs"]["image"]["path"]
            packed = _open_copy(path)
            self.assertNotIn("icc_profile", packed.info)
            self.assertFalse(packed.has_transparency_data)
            with open(path, "rb") as f:
                results.append(f.read())
        self.assertEqual(results[0], results[1])

    def sheet(self, image, **settings):
        reply = self.invoke("image.composite.print-sheet@1", settings, self.png("portrait.png", image))
        if "error" in reply:
            return reply["error"]["message"], None
        out = reply["result"]["outputs"]["image"]
        return _open_copy(out["path"]), out["props"]

    @staticmethod
    def blocks(sheet, colour):
        """Where the photos lie: the runs of a colour along a row, and along a column, through their middle."""
        found = []
        mask = Image.eval(ImageChops.difference(sheet, Image.new("RGB", sheet.size, colour)).convert("L"),
                          lambda v: 255 if v < 3 else 0)
        box = mask.getbbox()
        for line in (mask.crop((0, box[1] + 5, mask.width, box[1] + 6)), mask.crop((box[0] + 5, 0, box[0] + 6, mask.height))):
            values, runs = line.tobytes() + b"\0", []
            for i, value in enumerate(values):
                if value and (not i or not values[i - 1]):
                    runs.append([i, i])
                elif not value and i and values[i - 1]:
                    runs[-1][1] = i
            found.append(runs)
        return found

    def test_print_sheet_has_exact_sizes(self):
        sheet, props = self.sheet(Image.new("RGB", (900, 900), (200, 30, 60)))
        self.assertEqual((sheet.size, round(sheet.info["dpi"][0])), ((1181, 1772), 300))
        self.assertEqual((props["copies"], props["columns"], props["rows"]), (6, 2, 3))
        across, down = self.blocks(sheet, (200, 30, 60))
        self.assertEqual((len(across), len(down)), (2, 3))
        self.assertTrue(all(b - a == 413 for a, b in across) and all(b - a == 531 for a, b in down))     # 35 x 45 mm
        self.assertAlmostEqual(across[1][0] - across[0][1], 35, delta=1)           # 3 mm between them
        self.assertAlmostEqual(across[0][0], sheet.width - across[-1][1], delta=1)
        self.assertAlmostEqual(down[0][0], sheet.height - down[-1][1], delta=1)

    def test_print_sheet_turns_the_paper_and_counts(self):
        red = Image.new("RGB", (300, 300), "red")
        sheet, props = self.sheet(red, width=60, height=40, paper="4x6in", cut_marks=False, gap=0, margin=0)
        self.assertEqual((sheet.size, props["copies"]), ((1200, 1800), 3) if sheet.width < sheet.height else ((1800, 1200), 4))
        self.assertEqual(self.sheet(red, copies=3)[1]["rows"], 2)
        self.assertEqual(self.sheet(red, copies=1)[1]["columns"], 1)
        self.assertIn("holds 6", self.sheet(red, copies=20)[0])
        self.assertIn("does not fit", self.sheet(red, width=400, height=400)[0])
        self.assertIn("both", self.sheet(red, width=40)[0])
        self.assertIn("two pixels", self.sheet(red, width=0.01, height=20, copies=1)[0])
        self.assertIn("500", self.sheet(red, width=1, height=1, gap=0)[0])

    def test_print_sheet_crops_without_stretching(self):
        tall = Image.new("RGB", (350, 900), "white")
        ImageDraw.Draw(tall).ellipse((75, 0, 275, 200), fill="blue")            # a head at the very top
        kept, _ = self.sheet(tall, keep="top", cut_marks=False, copies=1)
        x0, y0, x1, y1 = ImageOps.invert(kept.convert("L")).getbbox()
        self.assertAlmostEqual(x1 - x0, y1 - y0, delta=2)
        cut, props = self.sheet(tall, keep="bottom", cut_marks=False, copies=1)
        self.assertIsNone(ImageOps.invert(cut.convert("L")).point(lambda v: 255 if v > 3 else 0).getbbox())
        self.assertAlmostEqual(props["photo_detail_dpi"], 254, delta=2)          # 350 pixels over 35 mm

    def test_print_sheet_marks_stay_off_the_photos_and_clear_parts_are_paper(self):
        sheet, _ = self.sheet(Image.new("RGBA", (350, 450), (0, 0, 0, 0)), copies=1)
        marks = ImageOps.invert(sheet.convert("L"))
        left, top, right, bottom = marks.getbbox()
        self.assertIsNone(marks.crop((left + 45, top + 45, right - 45, bottom - 45)).getbbox())
        self.assertAlmostEqual(right - left, 413 + 2 * 44, delta=4)
        self.assertIsNone(ImageOps.invert(self.sheet(Image.new("RGB", (35, 45), "white"), cut_marks=False)[0].convert("L")).getbbox())


    def _checkerboard(self, size=(120, 120), cell=4, c1=(30, 160, 220), c2=(230, 80, 40)):
        im = Image.new("RGB", size, c1)
        draw = ImageDraw.Draw(im)
        for y in range(0, size[1], cell):
            for x in range(0, size[0], cell):
                if ((x // cell) + (y // cell)) % 2:
                    draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=c2)
        return im

    def _region_stddev(self, im, box):
        return sum(ImageStat.Stat(im.crop(box)).stddev[:3]) / 3.0

    def test_tilt_shift_linear_keeps_focus_band_sharp_and_blurs_edges(self):
        path = self.png("checker.png", self._checkerboard((120, 120)))
        reply = self.invoke(
            "image.filter.tilt-shift",
            {"shape": "linear", "focus_y": 0.5, "band_width": 0.2, "falloff": 0.2,
             "blur_radius": 8, "saturation": 1.0, "contrast": 1.0},
            path,
        )
        out = _open_copy(reply["result"]["outputs"]["image"]["path"])
        self.assertEqual(out.size, (120, 120))
        sharp_center = self._region_stddev(out, (20, 52, 100, 68))
        blurred_top = self._region_stddev(out, (20, 2, 100, 18))
        blurred_bottom = self._region_stddev(out, (20, 102, 100, 118))
        self.assertGreater(sharp_center, blurred_top * 2.5)
        self.assertGreater(sharp_center, blurred_bottom * 2.5)

    def test_tilt_shift_vertical_angle_and_shifted_focus(self):
        path = self.png("checker_v.png", self._checkerboard((120, 120)))
        reply = self.invoke(
            "image.filter.tilt-shift",
            {"shape": "linear", "focus_x": 0.2, "focus_y": 0.5, "angle": 90,
             "band_width": 0.15, "falloff": 0.2, "blur_radius": 8,
             "saturation": 1.0, "contrast": 1.0},
            path,
        )
        out = _open_copy(reply["result"]["outputs"]["image"]["path"])
        sharp_left = self._region_stddev(out, (16, 20, 32, 100))
        blurred_right = self._region_stddev(out, (96, 20, 116, 100))
        self.assertGreater(sharp_left, blurred_right * 2.5)

    def test_tilt_shift_radial_keeps_spot_sharp_and_blurs_corners(self):
        path = self.png("checker_r.png", self._checkerboard((120, 120)))
        reply = self.invoke(
            "image.filter.tilt-shift",
            {"shape": "radial", "focus_x": 0.5, "focus_y": 0.5, "band_width": 0.2,
             "falloff": 0.2, "blur_radius": 8, "saturation": 1.0, "contrast": 1.0},
            path,
        )
        out = _open_copy(reply["result"]["outputs"]["image"]["path"])
        sharp_spot = self._region_stddev(out, (50, 50, 70, 70))
        for corner in ((2, 2, 20, 20), (100, 2, 118, 20), (2, 100, 20, 118), (100, 100, 118, 118)):
            with self.subTest(corner=corner):
                self.assertGreater(sharp_spot, self._region_stddev(out, corner) * 2.5)

    def test_tilt_shift_zero_blur_and_neutral_tone_is_identity(self):
        src = self._checkerboard((64, 48))
        path = self.png("id.png", src)
        reply = self.invoke(
            "image.filter.tilt-shift",
            {"blur_radius": 0, "saturation": 1.0, "contrast": 1.0},
            path,
        )
        out = _open_copy(reply["result"]["outputs"]["image"]["path"])
        self.assertIsNone(ImageChops.difference(src, out).getbbox())

    def test_tilt_shift_saturation_and_contrast_boost(self):
        src = Image.new("RGB", (40, 40), (160, 110, 110))
        path = self.png("muted.png", src)
        neutral = _open_copy(self.invoke(
            "image.filter.tilt-shift", {"blur_radius": 0, "saturation": 1.0, "contrast": 1.0}, path
        )["result"]["outputs"]["image"]["path"])
        vivid = _open_copy(self.invoke(
            "image.filter.tilt-shift", {"blur_radius": 0, "saturation": 1.8, "contrast": 1.2}, path
        )["result"]["outputs"]["image"]["path"])
        nr, ng, _ = neutral.getpixel((20, 20))
        vr, vg, _ = vivid.getpixel((20, 20))
        self.assertGreater(vr - vg, nr - ng)

    def test_tilt_shift_transparent_pixels_do_not_bleed_hidden_colour(self):
        # Transparent area hides bright green; visible band is pure red.
        # Premultiplied blur must not introduce green into the red band's blurred edge.
        im = Image.new("RGBA", (80, 80), (0, 255, 0, 0))
        im.paste((255, 0, 0, 255), (0, 0, 80, 24))
        path = self.png("alpha_bleed.png", im)
        out = _open_copy(self.invoke(
            "image.filter.tilt-shift",
            {"shape": "linear", "focus_y": 0.9, "band_width": 0.1, "falloff": 0.1,
             "blur_radius": 6, "saturation": 1.0, "contrast": 1.0},
            path,
        )["result"]["outputs"]["image"]["path"])
        self.assertEqual(out.mode, "RGBA")
        # Check every pixel with meaningful alpha has zero green bleed
        for y in range(out.height):
            for x in range(out.width):
                r, g, b, a = out.getpixel((x, y))
                if a > 10:
                    self.assertLessEqual(g, 2, f"green bleed at {(x, y)}: {(r, g, b, a)}")

    def test_tilt_shift_handles_grayscale_tiny_palette_icc_and_determinism(self):
        # Grayscale stays L
        gray = self.png("gray.png", Image.new("L", (40, 40), 128))
        out_gray = _open_copy(self.invoke("image.filter.tilt-shift", {}, gray)["result"]["outputs"]["image"]["path"])
        self.assertEqual(out_gray.mode, "L")

        # 1x1 tiny image does not crash
        tiny = self.png("tiny.png", Image.new("RGB", (1, 1), (10, 20, 30)))
        self.assertIn("result", self.invoke("image.filter.tilt-shift", {}, tiny))

        # Palette image works cleanly
        pal = self.png("pal.png", self._checkerboard((32, 32)).convert("P"))
        self.assertIn("result", self.invoke("image.filter.tilt-shift", {}, pal))

        # RGB ICC profile is preserved
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        prof_path = os.path.join(self.dir, "srgb.png")
        self._checkerboard((40, 40)).save(prof_path, icc_profile=srgb)
        out_prof = _open_copy(self.invoke("image.filter.tilt-shift", {}, prof_path)["result"]["outputs"]["image"]["path"])
        self.assertIn("icc_profile", out_prof.info)

        # Deterministic: two runs produce identical bytes
        p1 = self.invoke("image.filter.tilt-shift", {"shape": "radial", "angle": 30}, prof_path)["result"]["outputs"]["image"]["path"]
        with open(p1, "rb") as f:
            b1 = f.read()
        p2 = self.invoke("image.filter.tilt-shift", {"shape": "radial", "angle": 30}, prof_path)["result"]["outputs"]["image"]["path"]
        with open(p2, "rb") as f:
            b2 = f.read()
        self.assertEqual(b1, b2)

    def test_tilt_shift_refuses_animations_and_invalid_settings(self):
        anim = os.path.join(self.dir, "anim.gif")
        Image.new("RGB", (20, 20), "red").save(anim, save_all=True, append_images=[Image.new("RGB", (20, 20), "blue")])
        self.assertIn("single-frame", self.invoke("image.filter.tilt-shift", {}, anim)["error"]["message"])
        for bad, fragment in (
            ({"shape": "spiral"}, "linear"),
            ({"focus_x": 1.5}, "focus_x"),
            ({"angle": 200}, "angle"),
            ({"band_width": -0.1}, "band_width"),
            ({"falloff": 0}, "falloff"),
            ({"blur_radius": -2}, "blur_radius"),
            ({"saturation": 3.0}, "saturation"),
            ({"contrast": -1.0}, "contrast"),
        ):
            with self.subTest(bad=bad):
                reply = self.invoke("image.filter.tilt-shift", bad)
                self.assertIn("error", reply)
                self.assertIn(fragment, reply["error"]["message"])
    # ------------------------------------------------------------ image.restore.lens-correction

    @staticmethod
    def _lens_photo_radius(u, k1, k2):
        """The photo radius d that the division model corrects to u = d / (1 - k1 d^2 - k2 d^4), or None."""
        def corrected(d):
            below = 1 - k1 * d * d - k2 * d ** 4
            return d / below if below > 0.05 else float("inf")
        if corrected(1.6) < u:
            return None
        low, high = 0.0, 1.6
        for _ in range(50):
            mid = (low + high) / 2
            if corrected(mid) < u:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    def _lens_grid(self, name, k1=0.0, k2=0.0, size=(240, 180), rows=(30, 150), cols=(30, 210), ss=4):
        """Dark straight lines as a lens with this distortion would photograph them, drawn smooth."""
        width, height = size[0] * ss, size[1] * ss
        cx, cy = width / 2, height / 2
        half_diagonal = (cx * cx + cy * cy) ** 0.5
        im = Image.new("L", (width, height), 235)
        draw = ImageDraw.Draw(im)

        def photo(x, y):
            dx, dy = x - cx, y - cy
            u = (dx * dx + dy * dy) ** 0.5 / half_diagonal
            d = self._lens_photo_radius(u, k1, k2) if u else 0.0
            if d is None:
                return None
            f = d / u if u else 1.0
            return (cx + dx * f, cy + dy * f)

        def polyline(points):
            run = [p for p in points if p is not None]
            draw.line(run, fill=20, width=2 * ss)

        for y in rows:
            polyline([photo(x, (y + 0.5) * ss) for x in range(-width, 2 * width, 2)])
        for x in cols:
            polyline([photo((x + 0.5) * ss, y) for y in range(-height, 2 * height, 2)])
        path = os.path.join(self.dir, name)
        im.resize(size, Image.Resampling.LANCZOS).convert("RGB").save(path)
        return path

    @staticmethod
    def _line_row(image, x, around, reach=12):
        """Where a dark horizontal line crosses column x, to a fraction of a pixel."""
        gray = image.convert("L")
        total = weight = 0.0
        for y in range(around - reach, around + reach + 1):
            dark = max(0, 235 - gray.getpixel((x, y)))
            total += dark * y
            weight += dark
        return total / weight

    @staticmethod
    def _line_col(image, y, around, reach=12):
        gray = image.convert("L")
        total = weight = 0.0
        for x in range(around - reach, around + reach + 1):
            dark = max(0, 235 - gray.getpixel((x, y)))
            total += dark * x
            weight += dark
        return total / weight

    def _lens(self, settings, path):
        reply = self.invoke("image.restore.lens-correction", settings, path)
        self.assertIn("result", reply, reply)
        return _open_copy(reply["result"]["outputs"]["image"]["path"])

    def _assert_lines_straight(self, image, tolerance=0.5):
        if image.mode == "RGBA":                     # judge empty edges as paper, not as dark ink
            paper = Image.new("RGBA", image.size, (235, 235, 235, 255))
            paper.alpha_composite(image)
            image = paper.convert("RGB")
        for x in range(45, 196, 10):
            self.assertAlmostEqual(self._line_row(image, x, 30), 30, delta=tolerance, msg=f"top line at x={x}")
            self.assertAlmostEqual(self._line_row(image, x, 150), 150, delta=tolerance, msg=f"bottom line at x={x}")
        for y in range(45, 136, 10):
            self.assertAlmostEqual(self._line_col(image, y, 30), 30, delta=tolerance, msg=f"left line at y={y}")
            self.assertAlmostEqual(self._line_col(image, y, 210), 210, delta=tolerance, msg=f"right line at y={y}")

    def _bend(self, image):
        """How far the top line strays from straight between the middle and the sides."""
        return max(abs(self._line_row(image, x, 30) - self._line_row(image, 120, 30)) for x in (45, 195))

    def test_lens_correction_straightens_barrel_distortion(self):
        path = self._lens_grid("barrel.png", k1=0.3)
        self.assertGreater(self._bend(_open_copy(path)), 3)          # the photo really bulges
        out = self._lens({"distortion": 0.3, "fit": "none"}, path)
        self.assertEqual((out.size, out.mode), ((240, 180), "RGB"))
        self._assert_lines_straight(out)

    def test_lens_correction_straightens_pincushion_distortion(self):
        path = self._lens_grid("pincushion.png", k1=-0.25)
        self.assertGreater(self._bend(_open_copy(path)), 3)
        out = self._lens({"distortion": -0.25, "fit": "none"}, path)
        self._assert_lines_straight(out)

    def test_lens_correction_straightens_wavy_corner_distortion(self):
        path = self._lens_grid("moustache.png", k1=0.2, k2=-0.15)
        out = self._lens({"distortion": 0.2, "edge_distortion": -0.15, "fit": "none"}, path)
        self._assert_lines_straight(out)
        # The edge setting alone is not enough: it really adds its own correction.
        rough = self._lens({"distortion": 0.2, "fit": "none"}, path)
        self.assertGreater(abs(self._line_row(rough, 45, 30) - 30), 0.75)

    def test_lens_correction_fill_leaves_no_empty_edges(self):
        for name, k1 in (("fill_barrel.png", 0.4), ("fill_pin.png", -0.3)):
            with self.subTest(distortion=k1):
                path = os.path.join(self.dir, name)
                Image.new("RGBA", (200, 120), (200, 180, 90, 255)).save(path)
                out = self._lens({"distortion": k1, "fit": "fill"}, path)
                self.assertEqual((out.size, out.mode), ((200, 120), "RGBA"))
                self.assertEqual(out.getchannel("A").getextrema(), (255, 255))
                plain = os.path.join(self.dir, "rgb_" + name)
                Image.new("RGB", (200, 120), (200, 180, 90)).save(plain)
                rgb = self._lens({"distortion": k1}, plain)
                self.assertEqual(rgb.mode, "RGB")
                edge = [rgb.getpixel((x, y)) for x in range(200) for y in (0, 119)]
                edge += [rgb.getpixel((x, y)) for y in range(120) for x in (0, 199)]
                self.assertTrue(all(abs(p[0] - 200) <= 2 for p in edge), "no black corners or sides")

    def test_lens_correction_fill_covers_widescreen_corners(self):
        path = os.path.join(self.dir, "wide.png")
        Image.new("RGB", (1920, 1080), "white").save(path)
        out = self._lens({"distortion": -0.3, "fit": "fill"}, path)
        self.assertEqual(out.size, (1920, 1080))
        self.assertEqual(out.convert("RGBA").getchannel("A").getextrema(), (255, 255))
        self.assertEqual(out.convert("RGB").getextrema(), ((255, 255),) * 3)

    def test_lens_correction_fill_straightens_and_rescales_from_the_centre(self):
        path = self._lens_grid("fill_lines.png", k1=0.3)
        out = self._lens({"distortion": 0.3}, path)
        # Shrunk to show as much as possible, so lines move towards the centre but stay straight.
        top = [self._line_row(out, x, 32, reach=14) for x in range(60, 181, 20)]
        self.assertLess(max(top) - min(top), 0.6)
        self.assertGreater(top[3], 30.5)

    def test_lens_correction_whole_keeps_the_corners_of_the_photo(self):
        path = os.path.join(self.dir, "corners.png")
        im = Image.new("RGB", (200, 150), (60, 120, 200))
        for x, y in ((0, 0), (192, 0), (0, 142), (192, 142)):
            im.paste((255, 0, 0), (x, y, x + 8, y + 8))
        im.save(path)
        out = self._lens({"distortion": 0.4, "fit": "whole"}, path)
        self.assertEqual((out.size, out.mode), ((200, 150), "RGBA"))
        for x, y in ((2, 2), (197, 2), (2, 147), (197, 147)):
            self.assertGreater(out.getpixel((x, y))[0], 150, (x, y))          # the red corners are still there
        self.assertEqual(out.getpixel((100, 0))[3], 0)                           # pulled-in sides are see-through
        self.assertEqual(out.getpixel((0, 75))[3], 0)
        self.assertEqual(out.getpixel((100, 75)), (60, 120, 200, 255))

    def test_lens_correction_none_keeps_the_centre_and_marks_empty_edges(self):
        path = self._lens_grid("none.png", k1=-0.3)
        out = self._lens({"distortion": -0.3, "fit": "none"}, path)
        self.assertEqual(out.mode, "RGBA")                   # pincushion leaves empty corners
        self.assertEqual(out.getpixel((0, 0))[3], 0)
        self.assertEqual(out.getpixel((120, 90))[3], 255)

    def test_lens_correction_with_nothing_to_correct_is_unchanged(self):
        rgba = os.path.join(self.dir, "same.png")
        im = Image.new("RGBA", (64, 48))
        rng = random.Random(7)
        im.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256), rng.randrange(256))
                    for _ in range(64 * 48)])
        im.save(rgba)
        for path, mode in ((rgba, "RGBA"), (self._lens_grid("same_rgb.png"), "RGB")):
            out = self._lens({}, path)
            self.assertEqual(out.mode, mode)
            self.assertEqual(out.tobytes(), _open_copy(path).tobytes())
        for fit in ("fill", "whole", "none"):
            zero = {"distortion": 0, "edge_distortion": 0, "red_fringe": 0, "blue_fringe": 0, "fit": fit}
            out = self._lens(zero, rgba)
            self.assertEqual(out.tobytes(), im.tobytes())

    def test_lens_correction_samples_pixel_centres_without_a_shift(self):
        path = os.path.join(self.dir, "noise.png")
        rng = random.Random(3)
        im = Image.new("RGB", (160, 120))
        im.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(160 * 120)])
        im.save(path)
        out = self._lens({"distortion": 0.0005, "fit": "none"}, path)
        centre = ImageChops.difference(out.crop((50, 30, 110, 90)), im.crop((50, 30, 110, 90)))
        self.assertLessEqual(max(high for _low, high in centre.getextrema()), 3)

    def _fringe_squares(self, name, red, blue, size=(400, 300), ss=4):
        width, height = size[0] * ss, size[1] * ss
        cx, cy = width / 2, height / 2
        layers = []
        for scale in (1 + red / 100, 1.0, 1 + blue / 100):
            layer = Image.new("L", (width, height), 20)
            draw = ImageDraw.Draw(layer)
            for x, y in ((340, 130), (20, 130), (180, 250), (180, 10)):
                box = [(x * ss - cx) * scale + cx, (y * ss - cy) * scale + cy,
                       ((x + 40) * ss - cx) * scale + cx, ((y + 40) * ss - cy) * scale + cy]
                draw.rectangle(box, fill=235)
            layers.append(layer.resize(size, Image.Resampling.LANCZOS))
        path = os.path.join(self.dir, name)
        Image.merge("RGB", layers).save(path)
        return path

    @staticmethod
    def _rising_edge(band, y, x0, x1):
        for x in range(x0, x1):
            a, b = band.getpixel((x, y)), band.getpixel((x + 1, y))
            if a < 128 <= b:
                return x + (128 - a) / (b - a)
        raise AssertionError("no edge")

    def test_lens_correction_lines_up_colour_fringes(self):
        path = self._fringe_squares("fringe.png", red=1.0, blue=-0.8)
        before = _open_copy(path)
        r, g, b = (self._rising_edge(before.getchannel(c), 150, 320, 360) for c in "RGB")
        self.assertGreater(r - g, 1.0)
        self.assertGreater(g - b, 0.8)
        out = self._lens({"red_fringe": 1.0, "blue_fringe": -0.8}, path)
        self.assertEqual((out.size, out.mode), ((400, 300), "RGB"))
        for y, x0, x1 in ((150, 320, 360), ):
            r, g, b = (self._rising_edge(out.getchannel(c), y, x0, x1) for c in "RGB")
            self.assertAlmostEqual(r, g, delta=0.2)
            self.assertAlmostEqual(b, g, delta=0.2)
        # Edges of the frame stay filled, even where a colour layer reaches past the photo.
        self.assertGreater(min(out.getpixel((399, 150))), 0)
        # Left side as well: the fringes are symmetric around the centre.
        left = [self._rising_edge(out.getchannel(c), 150, 0, 40) for c in "RGB"]
        self.assertLess(max(left) - min(left), 0.4)

    def test_lens_correction_fixes_shape_and_fringes_together(self):
        path = self._lens_grid("both.png", k1=0.25)
        fringed = _open_copy(path)
        r, g, b = fringed.split()
        r = r.transform(r.size, Image.Transform.AFFINE, (1 / 1.006, 0, 120 * (1 - 1 / 1.006), 0, 1 / 1.006,
                                                        90 * (1 - 1 / 1.006)), Image.Resampling.BICUBIC)
        Image.merge("RGB", (r, g, b)).save(path)
        out = self._lens({"distortion": 0.25, "red_fringe": 0.6, "fit": "none"}, path)
        for x in range(45, 196, 30):
            red = self._line_row(out.getchannel("R"), x, 30)
            green = self._line_row(out.getchannel("G"), x, 30)
            self.assertAlmostEqual(red, green, delta=0.3)
            self.assertAlmostEqual(green, 30, delta=0.5)

    def test_lens_correction_keeps_transparency_without_hidden_colour_bleeding(self):
        path = os.path.join(self.dir, "cutout.png")
        im = Image.new("RGBA", (160, 120), (255, 0, 0, 0))          # hidden red under clear pixels
        draw = ImageDraw.Draw(im)
        draw.ellipse((30, 20, 130, 100), fill=(0, 80, 255, 255))
        im.save(path)
        out = self._lens({"distortion": 0.3, "red_fringe": 0.5, "fit": "none"}, path)
        self.assertEqual(out.mode, "RGBA")
        alpha = out.getchannel("A")
        self.assertEqual(alpha.getpixel((80, 60)), 255)
        self.assertEqual(alpha.getpixel((2, 2)), 0)
        self.assertTrue(any(0 < a < 255 for a in alpha.tobytes()), "soft edges survive")
        pixels = out.tobytes()
        for i in range(0, len(pixels), 4):
            if pixels[i + 3] >= 32:
                self.assertLess(pixels[i], 24)

    def test_lens_correction_handles_other_picture_modes(self):
        cases = (("L", 128, "L"), ("LA", (128, 200), "LA"), ("P", None, "RGB"), ("CMYK", (0, 80, 160, 0), "RGB"),
                 ("1", 1, "L"))
        for mode, colour, wanted in cases:
            with self.subTest(mode=mode):
                path = os.path.join(self.dir, f"mode_{mode}.{'tif' if mode == 'CMYK' else 'png'}")
                if mode == "P":
                    im = Image.new("RGB", (80, 60), (20, 160, 90)).convert("P", palette=Image.Palette.ADAPTIVE)
                else:
                    im = Image.new(mode, (80, 60), colour)
                im.save(path)
                out = self._lens({"distortion": 0.2, "red_fringe": 0.4}, path)
                self.assertEqual((out.size, out.mode), ((80, 60), wanted))

    def test_lens_correction_handles_16_bit_gray(self):
        path = os.path.join(self.dir, "deep.png")
        Image.new("I;16", (80, 60), 40000).save(path)
        out = self._lens({"distortion": -0.2}, path)
        self.assertEqual(out.size, (80, 60))
        self.assertAlmostEqual(out.convert("L").getpixel((40, 30)), round(40000 / 65535 * 255), delta=2)

    def test_lens_correction_turns_the_photo_upright_first(self):
        path = os.path.join(self.dir, "turned.jpg")
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (90, 60), (200, 120, 40)).save(path, exif=exif, quality=95)
        out = self._lens({"distortion": 0.1}, path)
        self.assertEqual(out.size, (60, 90))

    def test_lens_correction_keeps_the_colour_profile(self):
        path = os.path.join(self.dir, "profiled.png")
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        Image.new("RGB", (80, 60), (180, 90, 40)).save(path, icc_profile=profile)
        out = self._lens({"distortion": 0.15}, path)
        self.assertEqual(out.info.get("icc_profile"), profile)

    def test_lens_correction_refuses_animations(self):
        path = os.path.join(self.dir, "anim.gif")
        frames = [Image.new("RGB", (40, 30), c) for c in ("red", "blue")]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
        reply = self.invoke("image.restore.lens-correction", {"distortion": 0.1}, path)
        self.assertIn("error", reply)
        self.assertIn("single-frame", reply["error"]["message"])

    def test_lens_correction_refuses_settings_out_of_range(self):
        path = self._lens_grid("bad.png")
        for settings, fragment in (({"distortion": 0.6}, "distortion must be between -0.5 and 0.5"),
                                   ({"edge_distortion": -0.7}, "edge_distortion must be between"),
                                   ({"red_fringe": 2.5}, "red_fringe must be between -2 and 2"),
                                   ({"blue_fringe": float("nan")}, "blue_fringe must be between"),
                                   ({"fit": "sideways"}, "fit must be one of fill, whole, none"),
                                   ({"distortion": 0.5, "edge_distortion": 0.5}, "too strong"),
                                   ({"distortion": -0.5, "edge_distortion": -0.5}, "too strong")):
            with self.subTest(settings=settings):
                reply = self.invoke("image.restore.lens-correction", settings, path)
                self.assertIn("error", reply)
                self.assertIn(fragment, reply["error"]["message"])

    def test_lens_correction_is_repeatable(self):
        path = self._lens_grid("again.png", k1=0.2)
        settings = {"distortion": 0.2, "edge_distortion": 0.05, "red_fringe": 0.3, "blue_fringe": -0.2, "fit": "whole"}
        self.assertEqual(self._lens(settings, path).tobytes(), self._lens(settings, path).tobytes())

    def test_lens_correction_handles_tiny_and_strong_pictures(self):
        tiny = os.path.join(self.dir, "tiny.png")
        Image.new("RGB", (1, 1), (10, 200, 30)).save(tiny)
        self.assertEqual(self._lens({"distortion": 0.5, "red_fringe": 2}, tiny).size, (1, 1))
        strip = os.path.join(self.dir, "strip.png")
        Image.new("RGB", (300, 3), (10, 200, 30)).save(strip)
        for fit in ("fill", "whole", "none"):
            self.assertEqual(self._lens({"distortion": -0.5, "fit": fit}, strip).size, (300, 3))
        out = self._lens({"distortion": 0.5}, self._lens_grid("strong.png", k1=0.5))
        self.assertEqual(out.getchannel("G").getextrema()[0] < 100, True)


    def _highlight_on_dark(self, size=(96, 96), bg=(10, 12, 16), fg=(255, 250, 240)):
        im = Image.new("RGB", size, bg)
        w, h = size
        cx, cy = w // 2, h // 2
        for y in range(cy - 8, cy + 8):
            for x in range(cx - 8, cx + 8):
                im.putpixel((x, y), fg)
        return im

    def test_bloom_brightens_halo_around_highlights_smoothly(self):
        path = os.path.join(self.dir, "night_light.png")
        src = self._highlight_on_dark()
        src.save(path)
        reply = self.invoke("image.filter.bloom", {"threshold": 0.75, "radius": 18, "intensity": 0.9}, path)
        self.assertIn("result", reply)
        out = _open_copy(reply["result"]["outputs"]["image"]["path"])
        self.assertEqual(out.size, src.size)
        self.assertEqual(out.mode, "RGB")
        # Pixels near the bright square should brighten significantly compared to background
        near_halo = sum(out.getpixel((48, 36))) / 3
        far_corner = sum(out.getpixel((2, 2))) / 3
        bg_level = sum((10, 12, 16)) / 3
        self.assertGreater(near_halo, bg_level + 15)
        self.assertGreater(near_halo, far_corner + 10)
        # Center highlight stays bright
        self.assertGreater(sum(out.getpixel((48, 48))) / 3, 240)

    def test_bloom_zero_intensity_leaves_image_unchanged(self):
        path = os.path.join(self.dir, "night_zero.png")
        src = self._highlight_on_dark()
        src.save(path)
        out = _open_copy(self.invoke("image.filter.bloom", {"intensity": 0}, path)["result"]["outputs"]["image"]["path"])
        self.assertEqual(list(out.getdata()), list(src.getdata()))

    def test_bloom_threshold_sensitivity(self):
        # Image with a mid-bright patch (150) on left and a very bright patch (250) on right
        im = Image.new("RGB", (120, 60), (8, 8, 8))
        for y in range(22, 38):
            for x in range(18, 34):
                im.putpixel((x, y), (150, 150, 150))
            for x in range(86, 102):
                im.putpixel((x, y), (250, 250, 250))
        path = os.path.join(self.dir, "two_lights.png")
        im.save(path)

        high = _open_copy(self.invoke(
            "image.filter.bloom",
            {"threshold": 0.85, "soft_knee": 0.1, "radius": 14, "intensity": 1.0},
            path,
        )["result"]["outputs"]["image"]["path"])
        low = _open_copy(self.invoke(
            "image.filter.bloom",
            {"threshold": 0.4, "soft_knee": 0.1, "radius": 14, "intensity": 1.0},
            path,
        )["result"]["outputs"]["image"]["path"])

        # High threshold: bright right spot glows much more than mid-bright left spot
        high_left = high.getpixel((26, 16))[0]
        high_right = high.getpixel((94, 16))[0]
        self.assertGreater(high_right, high_left + 15)
        # Low threshold: mid-bright left spot now glows visibly more than under high threshold
        low_left = low.getpixel((26, 16))[0]
        self.assertGreater(low_left, high_left + 8)

    def test_bloom_halation_adds_warm_red_orange_shift(self):
        path = os.path.join(self.dir, "hal_src.png")
        self._highlight_on_dark(fg=(255, 255, 255)).save(path)
        neutral = _open_copy(self.invoke(
            "image.filter.bloom",
            {"threshold": 0.75, "radius": 18, "intensity": 0.7, "halation": 0.0},
            path,
        )["result"]["outputs"]["image"]["path"])
        warm = _open_copy(self.invoke(
            "image.filter.bloom",
            {"threshold": 0.75, "radius": 18, "intensity": 0.7, "halation": 0.8},
            path,
        )["result"]["outputs"]["image"]["path"])
        nr, ng, nb = neutral.getpixel((48, 34))
        wr, wg, wb = warm.getpixel((48, 34))
        self.assertGreater(wr - wb, (nr - nb) + 15)
        self.assertGreater(wr, wg)
        self.assertGreater(wg, wb)

    def test_bloom_custom_tint_and_invalid_tint(self):
        path = os.path.join(self.dir, "tint_src.png")
        self._highlight_on_dark(fg=(255, 255, 255)).save(path)
        tinted = _open_copy(self.invoke(
            "image.filter.bloom",
            {"threshold": 0.75, "radius": 18, "intensity": 1.2, "tint": "#20a0ff"},
            path,
        )["result"]["outputs"]["image"]["path"])
        r, g, b = tinted.getpixel((48, 35))
        self.assertGreater(b, r + 15)

        bad = self.invoke("image.filter.bloom", {"tint": "not-a-color"}, path)
        self.assertIn("error", bad)
        self.assertIn("tint", bad["error"]["message"])

        bad_trans = self.invoke("image.filter.bloom", {"tint": "transparent"}, path)
        self.assertIn("error", bad_trans)
        self.assertIn("tint", bad_trans["error"]["message"])

    def test_bloom_preserves_alpha_and_blocks_hidden_transparent_bleed(self):
        im = Image.new("RGBA", (64, 64), (255, 255, 255, 0))
        # Dark opaque band on left; transparent pure white on right must not bleed glow into opaque dark pixels
        for y in range(64):
            for x in range(32):
                im.putpixel((x, y), (12, 14, 18, 255))
        path = os.path.join(self.dir, "hidden_white.png")
        im.save(path)
        out = _open_copy(self.invoke("image.filter.bloom", {"threshold": 0.5, "radius": 14, "intensity": 1.5}, path)["result"]["outputs"]["image"]["path"])
        self.assertEqual(out.mode, "RGBA")
        # Alpha preserved exactly
        self.assertEqual(out.getpixel((10, 32))[3], 255)
        self.assertEqual(out.getpixel((50, 32))[3], 0)
        # Opaque dark pixel adjacent to transparent white stayed dark (no hidden bleed)
        self.assertLess(out.getpixel((30, 32))[0], 20)

    def test_bloom_handles_grayscale_palette_cmyk_exif_icc_and_determinism(self):
        # Grayscale L stays L when neutral, promotes to RGB with halation
        gray = os.path.join(self.dir, "bloom_gray.png")
        self._highlight_on_dark().convert("L").save(gray)
        out_gray = _open_copy(self.invoke("image.filter.bloom", {}, gray)["result"]["outputs"]["image"]["path"])
        self.assertEqual(out_gray.mode, "L")
        out_gray_hal = _open_copy(self.invoke("image.filter.bloom", {"halation": 0.6}, gray)["result"]["outputs"]["image"]["path"])
        self.assertEqual(out_gray_hal.mode, "RGB")

        # Palette P
        pal = os.path.join(self.dir, "bloom_pal.png")
        self._highlight_on_dark().convert("P").save(pal)
        self.assertIn("result", self.invoke("image.filter.bloom", {}, pal))

        # CMYK JPEG
        cmyk = os.path.join(self.dir, "bloom_cmyk.jpg")
        self._highlight_on_dark().convert("CMYK").save(cmyk, "JPEG")
        self.assertIn("result", self.invoke("image.filter.bloom", {}, cmyk))

        # EXIF orientation (90-degree rotated landscape becomes portrait)
        exif_im = self._highlight_on_dark(size=(60, 40))
        exif = exif_im.getexif()
        exif[0x0112] = 6  # Rotate 90 CW
        exif_path = os.path.join(self.dir, "bloom_exif.jpg")
        exif_im.save(exif_path, "JPEG", exif=exif)
        out_exif = _open_copy(self.invoke("image.filter.bloom", {}, exif_path)["result"]["outputs"]["image"]["path"])
        self.assertEqual(out_exif.size, (40, 60))

        # ICC profile preservation & determinism
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        prof_path = os.path.join(self.dir, "bloom_srgb.png")
        self._highlight_on_dark().save(prof_path, icc_profile=srgb)
        p1 = self.invoke("image.filter.bloom", {"halation": 0.4}, prof_path)["result"]["outputs"]["image"]["path"]
        out_prof = _open_copy(p1)
        self.assertIn("icc_profile", out_prof.info)
        p2 = self.invoke("image.filter.bloom", {"halation": 0.4}, prof_path)["result"]["outputs"]["image"]["path"]
        with open(p1, "rb") as f1, open(p2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_bloom_refuses_animations_and_invalid_settings(self):
        anim = os.path.join(self.dir, "bloom_anim.gif")
        Image.new("RGB", (20, 20), "red").save(anim, save_all=True, append_images=[Image.new("RGB", (20, 20), "blue")])
        self.assertIn("single-frame", self.invoke("image.filter.bloom", {}, anim)["error"]["message"])
        for bad, fragment in (
            ({"threshold": -0.1}, "threshold"),
            ({"threshold": 1.2}, "threshold"),
            ({"soft_knee": -0.1}, "soft_knee"),
            ({"soft_knee": 1.5}, "soft_knee"),
            ({"radius": -1}, "radius"),
            ({"radius": 250}, "radius"),
            ({"intensity": -0.5}, "intensity"),
            ({"intensity": 4.0}, "intensity"),
            ({"halation": -0.1}, "halation"),
            ({"halation": 1.5}, "halation"),
        ):
            with self.subTest(bad=bad):
                reply = self.invoke("image.filter.bloom", bad)
                self.assertIn("error", reply)
                self.assertIn(fragment, reply["error"]["message"])


class FramesAlignTest(unittest.TestCase):
    """animation.frames.align: frames of different sizes share one canvas and one anchor point."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def call(self, capability, path, settings=None):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": capability, "settings": settings or {},
            "inputs": {"frames": {"path": path}}, "output_dir": self.dir}}
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env=env).stdout
        return json.loads(out.splitlines()[0])

    @staticmethod
    def character(size, feet, color=(200, 60, 40, 255), arm=0, body=(12, 40)):
        """A small figure standing with its feet at the given point, optionally with an arm to one side."""
        image = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        fx, fy = feet
        width, height = body
        draw.rectangle((fx - width // 2, fy - height, fx + width // 2 - 1, fy - 1), fill=color)
        if arm:
            draw.line((fx - width // 2, fy - height + 5, fx - width // 2 - arm, fy - height - 5), fill=color, width=2)
        return image

    def zip_frames(self, frames, name="frames.zip"):
        path = os.path.join(self.dir, name)
        with zipfile.ZipFile(path, "w") as archive:
            for member, image in frames:
                buffer = io.BytesIO()
                image.save(buffer, "PNG")
                archive.writestr(member, buffer.getvalue())
        return path

    def aligned(self, reply):
        self.assertNotIn("error", reply, reply.get("error"))
        outputs = reply["result"]["outputs"]
        with zipfile.ZipFile(outputs["aligned"]["path"]) as archive:
            names = archive.namelist()
            images = [Image.open(io.BytesIO(archive.read(n))).convert("RGBA") for n in names if n.endswith(".png")]
        with open(outputs["report"]["path"], encoding="utf-8") as handle:
            report = json.load(handle)
        return names, images, report

    @staticmethod
    def feet_of(image, threshold=0):
        alpha = image.getchannel("A")
        box = alpha.getbbox()
        return box

    def test_off_center_feet_report_the_space_on_each_side_of_the_anchor(self):
        image = Image.new("RGBA", (100, 100))
        image.paste("red", (0, 0, 100, 70))
        image.paste("blue", (0, 70, 20, 100))
        frames = self.zip_frames([("flag.png", image)])
        settings = {"canvas_width": 100, "canvas_height": 100, "padding": 0}
        reply = self.call("animation.frames.align@1", frames, settings)
        self.assertIn("10 pixels left, 90 right", reply["error"]["data"]["fix"])
        settings["canvas_width"] = 180
        _, images, _ = self.aligned(self.call("animation.frames.align@1", frames, settings))
        self.assertEqual(images[0].getchannel("A").getbbox(), (80, 0, 180, 100))

    def test_feet_stay_in_place_across_frames_of_different_sizes(self):
        frames = self.zip_frames([
            ("walk_1.png", self.character((40, 60), (10, 50))),
            ("walk_2.png", self.character((70, 50), (30, 30))),
            ("walk_3.png", self.character((50, 80), (20, 70))),
            ("walk_10.png", self.character((30, 45), (15, 25))),
        ])
        names, images, report = self.aligned(self.call("animation.frames.align@1", frames))
        self.assertEqual(names, ["frame_0001.png", "frame_0002.png", "frame_0003.png", "frame_0004.png", "alignment.json"])
        self.assertEqual(len({image.size for image in images}), 1)
        bottoms = [self.feet_of(image)[3] for image in images]
        centers = [(self.feet_of(image)[0] + self.feet_of(image)[2]) / 2 for image in images]
        self.assertEqual(len(set(bottoms)), 1, bottoms)
        self.assertEqual(len(set(centers)), 1, centers)
        self.assertEqual(report["anchor"], "feet")
        self.assertEqual([f["source"] for f in report["frames"]],
                         ["walk_1.png", "walk_2.png", "walk_3.png", "walk_10.png"])
        self.assertEqual(report["canvas"]["width"], images[0].width)

    def test_feet_ignore_an_outstretched_arm_but_bottom_center_follows_it(self):
        frames = self.zip_frames([
            ("a.png", self.character((60, 60), (40, 55))),
            ("b.png", self.character((60, 60), (40, 55), arm=20)),
        ])
        _, images, _ = self.aligned(self.call("animation.frames.align@1", frames, {"anchor": "feet"}))
        body = [self.body_center(image) for image in images]
        self.assertEqual(body[0], body[1])
        _, images, _ = self.aligned(self.call("animation.frames.align@1", frames, {"anchor": "bottom-center"}))
        body = [self.body_center(image) for image in images]
        self.assertNotEqual(body[0], body[1])

    @staticmethod
    def body_center(image):
        # The body is the wide block; find the columns that are opaque on most rows.
        alpha = image.getchannel("A")
        box = alpha.getbbox()
        counts = {}
        for y in range(box[1], box[3]):
            for x in range(box[0], box[2]):
                if alpha.getpixel((x, y)):
                    counts[x] = counts.get(x, 0) + 1
        columns = sorted(x for x, n in counts.items() if n > 0.6 * (box[3] - box[1]))
        return (columns[0] + columns[-1] + 1) / 2

    def test_center_and_top_anchors_line_up_their_own_points(self):
        frames = self.zip_frames([
            ("1.png", self.character((40, 60), (20, 50), body=(12, 30))),
            ("2.png", self.character((50, 50), (25, 45), body=(12, 20))),
        ])
        _, images, _ = self.aligned(self.call("animation.frames.align@1", frames, {"anchor": "top-center"}))
        self.assertEqual(images[0].getchannel("A").getbbox()[1], images[1].getchannel("A").getbbox()[1])
        _, images, report = self.aligned(self.call("animation.frames.align@1", frames, {"anchor": "center"}))
        mids = []
        for image in images:
            box = image.getchannel("A").getbbox()
            mids.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
        self.assertEqual(mids[0], mids[1])
        self.assertEqual(report["anchor_fraction"], {"x": 0.5, "y": 0.5})

    def test_custom_anchor_and_centroid(self):
        left = Image.new("RGBA", (30, 30), (0, 0, 0, 0))
        left.paste((255, 0, 0, 255), (5, 5, 25, 25))
        heavy = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
        heavy.paste((0, 255, 0, 255), (2, 2, 12, 38))
        heavy.paste((0, 255, 0, 255), (2, 28, 30, 38))
        frames = self.zip_frames([("1.png", left), ("2.png", heavy)])
        _, images, report = self.aligned(self.call("animation.frames.align@1", frames,
                                                   {"anchor": "custom", "anchor_x": 0, "anchor_y": 0}))
        boxes = [image.getchannel("A").getbbox() for image in images]
        self.assertEqual(boxes[0][:2], boxes[1][:2])
        _, images, report = self.aligned(self.call("animation.frames.align@1", frames, {"anchor": "centroid"}))
        centroids = []
        for image, entry in zip(images, report["frames"]):
            centroids.append((entry["anchor"]["x"] + entry["shift"]["x"], entry["anchor"]["y"] + entry["shift"]["y"]))
        self.assertAlmostEqual(centroids[0][0], centroids[1][0], delta=1)
        self.assertAlmostEqual(centroids[0][1], centroids[1][1], delta=1)
        # The L shape is heavier at the bottom left, so its centroid is left of its box center.
        entry = report["frames"][1]
        self.assertLess(entry["anchor"]["x"], (entry["content_box"]["x"] * 2 + entry["content_box"]["width"]) / 2)

    def test_pixels_and_soft_edges_are_copied_exactly(self):
        image = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
        image.paste((250, 10, 10, 255), (5, 5, 15, 15))
        for x in range(4, 16):
            image.putpixel((x, 4), (250, 10, 10, 90))      # soft edge
            image.putpixel((x, 15), (250, 10, 10, 40))
        image.putpixel((0, 0), (12, 34, 56, 0))            # color stored under a transparent pixel
        frames = self.zip_frames([("1.png", image), ("2.png", self.character((40, 40), (20, 30)))])
        _, images, report = self.aligned(self.call("animation.frames.align@1", frames, {"anchor": "top-left"}))
        dx, dy = report["frames"][0]["shift"]["x"], report["frames"][0]["shift"]["y"]
        moved = images[0].crop((dx, dy, dx + 20, dy + 20))
        self.assertEqual(moved.tobytes(), image.tobytes())

    def test_trim_drops_transparent_borders_and_padding_adds_a_margin(self):
        frames = self.zip_frames([
            ("1.png", self.character((40, 60), (10, 50))),
            ("2.png", self.character((70, 50), (30, 30))),
        ])
        _, plain, plain_report = self.aligned(self.call("animation.frames.align@1", frames))
        _, trimmed, report = self.aligned(self.call("animation.frames.align@1", frames, {"trim": True, "padding": 3}))
        union = None
        for image in trimmed:
            box = image.getchannel("A").getbbox()
            union = box if union is None else (min(union[0], box[0]), min(union[1], box[1]),
                                               max(union[2], box[2]), max(union[3], box[3]))
        self.assertEqual(union, (3, 3, trimmed[0].width - 3, trimmed[0].height - 3))
        self.assertTrue(report["trim"])
        self.assertEqual(report["frames"][0]["kept_box"], report["frames"][0]["content_box"])
        self.assertEqual([image.getchannel("A").getbbox()[3] for image in trimmed][0],
                         trimmed[0].getchannel("A").getbbox()[3])
        self.assertEqual(len({image.getchannel("A").getbbox()[3] for image in trimmed}), 1)

    def test_fixed_canvas_places_the_anchor_and_refuses_to_cut_content(self):
        frames = self.zip_frames([
            ("1.png", self.character((40, 60), (10, 50))),
            ("2.png", self.character((70, 50), (30, 30))),
        ])
        _, images, report = self.aligned(self.call("animation.frames.align@1", frames,
                                                   {"canvas_width": 100, "canvas_height": 120}))
        self.assertEqual({image.size for image in images}, {(100, 120)})
        for image in images:
            box = image.getchannel("A").getbbox()
            self.assertEqual(box[3], 120)
            self.assertEqual((box[0] + box[2]) / 2, 50)
        self.assertTrue(report["canvas"]["fixed"])
        reply = self.call("animation.frames.align@1", frames, {"canvas_width": 20, "canvas_height": 20})
        self.assertIn("error", reply)
        self.assertIn("cut off", reply["error"]["message"])
        self.assertIn("at least", reply["error"]["data"]["fix"])
        reply = self.call("animation.frames.align@1", frames, {"canvas_width": 100})
        self.assertIn("both", reply["error"]["message"])

    def test_empty_frames_are_kept_or_refused(self):
        empty = Image.new("RGBA", (25, 25), (0, 0, 0, 0))
        frames = self.zip_frames([
            ("1.png", self.character((40, 60), (10, 50))),
            ("2.png", empty),
            ("3.png", self.character((50, 50), (30, 30))),
        ])
        names, images, report = self.aligned(self.call("animation.frames.align@1", frames))
        self.assertEqual(len(images), 3)
        self.assertIsNone(images[1].getchannel("A").getbbox())
        self.assertTrue(report["frames"][1]["empty"])
        self.assertIsNone(report["frames"][1]["anchor"])
        self.assertEqual(report["empty_frames"], 1)
        self.assertIn("kept as empty frames: 2.png", " ".join(report["warnings"]))
        reply = self.call("animation.frames.align@1", frames, {"empty_frames": "error"})
        self.assertIn("2.png", reply["error"]["message"])
        # Only empty frames: still a valid, transparent result.
        only = self.zip_frames([("1.png", empty)], "empty.zip")
        _, images, report = self.aligned(self.call("animation.frames.align@1", only))
        self.assertEqual(images[0].size, (25, 25))

    def test_alpha_threshold_ignores_faint_pixels(self):
        image = self.character((40, 60), (20, 50))
        image.putpixel((2, 2), (255, 255, 255, 5))
        frames = self.zip_frames([("1.png", image)])
        _, _, report = self.aligned(self.call("animation.frames.align@1", frames))
        self.assertEqual(report["frames"][0]["content_box"]["x"], 2)
        _, _, report = self.aligned(self.call("animation.frames.align@1", frames, {"alpha_threshold": 10}))
        self.assertEqual(report["frames"][0]["content_box"]["x"], 14)

    def test_bad_archives_and_animated_members_are_refused(self):
        text = os.path.join(self.dir, "not.zip")
        with open(text, "w") as handle:
            handle.write("hello")
        self.assertIn("not a ZIP", self.call("animation.frames.align@1", text)["error"]["message"])
        empty = os.path.join(self.dir, "empty.zip")
        with zipfile.ZipFile(empty, "w") as archive:
            archive.writestr("readme.txt", "no pictures")
        self.assertIn("no image frames", self.call("animation.frames.align@1", empty)["error"]["message"])
        moving = os.path.join(self.dir, "moving.zip")
        buffer = io.BytesIO()
        Image.new("RGBA", (8, 8), "red").save(buffer, "GIF", save_all=True,
                                              append_images=[Image.new("RGBA", (8, 8), "blue")])
        with zipfile.ZipFile(moving, "w") as archive:
            archive.writestr("walk/1.gif", buffer.getvalue())
        reply = self.call("animation.frames.align@1", moving)
        self.assertIn("walk/1.gif", reply["error"]["message"])
        self.assertIn("more than one frame", reply["error"]["message"])

    def test_output_is_deterministic_and_chains_into_sprite_packing(self):
        frames = self.zip_frames([
            ("1.png", self.character((40, 60), (10, 50))),
            ("2.png", self.character((70, 50), (30, 30))),
        ])
        first = self.call("animation.frames.align@1", frames)["result"]["outputs"]
        with open(first["aligned"]["path"], "rb") as handle:
            data = handle.read()
        second = self.call("animation.frames.align@1", frames)["result"]["outputs"]
        with open(second["aligned"]["path"], "rb") as handle:
            self.assertEqual(handle.read(), data)
        packed = self.call("animation.sprite.pack@1", first["aligned"]["path"], {"columns": 2, "padding": 0})
        sheet = packed["result"]["outputs"]["sprite_sheet"]
        self.assertEqual(sheet["props"]["frames"], 2)
        self.assertEqual([entry["name"] for entry in sheet["props"]["atlas"]], ["frame_0001.png", "frame_0002.png"])

    def test_16_bit_and_float_grays_are_scaled_and_keep_transparency(self):
        gray = Image.new("I;16", (4, 2), 1000)
        for x, value in enumerate((1000, 257 * 64, 257 * 128, 65535)):
            gray.putpixel((x, 1), value)
        wide = Image.new("I", (4, 1))
        wide.putdata([0, 257 * 64, 257 * 128, 65535])
        floating = Image.new("F", (4, 1))
        floating.putdata([0.0, 64 / 255, 128 / 255, 1.0])
        path = os.path.join(self.dir, "deep.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, image, fmt, options in (
                ("1.png", gray, "PNG", {"transparency": 1000}),
                ("2.tiff", wide, "TIFF", {}),
                ("3.tiff", floating, "TIFF", {}),
            ):
                buffer = io.BytesIO()
                image.save(buffer, fmt, **options)
                archive.writestr(name, buffer.getvalue())
        _, images, report = self.aligned(self.call("animation.frames.align@1", path, {"anchor": "top-left"}))
        first = report["frames"][0]
        self.assertEqual(first["content_box"], {"x": 1, "y": 1, "width": 3, "height": 1})
        dx, dy = first["shift"]["x"], first["shift"]["y"]
        self.assertEqual(images[0].getpixel((dx, dy + 1))[3], 0)
        for index, (name_y, expected) in enumerate((
            (1, [None, 64, 128, 255]),
            (0, [0, 64, 128, 255]),
            (0, [0, 64, 128, 255]),
        )):
            entry = report["frames"][index]
            for x, value in enumerate(expected):
                if value is not None:
                    pixel = images[index].getpixel((entry["shift"]["x"] + x, entry["shift"]["y"] + name_y))
                    self.assertEqual(pixel, (value, value, value, 255), (index, x))

    def test_empty_frames_on_a_fixed_canvas_are_centered(self):
        small = Image.new("RGBA", (10, 8), (0, 0, 0, 0))
        large = Image.new("RGBA", (120, 90), (0, 0, 0, 0))
        frames = self.zip_frames([
            ("1.png", self.character((40, 60), (20, 50))),
            ("2.png", small),
            ("3.png", large),
        ])
        settings = {"canvas_width": 80, "canvas_height": 80}
        _, images, report = self.aligned(self.call("animation.frames.align@1", frames, settings))
        self.assertEqual({image.size for image in images}, {(80, 80)})
        self.assertEqual(report["frames"][1]["offset"], {"x": 35, "y": 36})
        self.assertEqual(report["frames"][2]["offset"], {"x": -20, "y": -5})
        for image in images[1:]:
            self.assertIsNone(image.getchannel("A").getbbox())
        cut = [w for w in report["warnings"] if "cut by the fixed canvas" in w]
        self.assertEqual(len(cut), 1)
        self.assertIn("3.png", cut[0])
        self.assertNotIn("2.png", cut[0])
        only = self.zip_frames([("1.png", large)], "only-empty.zip")
        _, images, report = self.aligned(self.call("animation.frames.align@1", only,
                                                   {**settings, "trim": True}))
        self.assertEqual(images[0].size, (80, 80))
        self.assertIsNone(images[0].getchannel("A").getbbox())
        self.assertEqual(report["empty_frames"], 1)

    def test_describe_lists_the_binding(self):
        request = {"jsonrpc": "2.0", "id": 1, "method": "describe", "params": {}}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8").stdout
        self.assertIn("animation.frames.align@1", json.loads(out)["result"]["bindings"])

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_dither import DitherTests  # noqa: E402, F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_duotone import DuotoneTests  # noqa: E402,F401

if __name__ == "__main__":
    unittest.main()
