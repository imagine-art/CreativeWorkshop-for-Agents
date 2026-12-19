"""Provider tests: run inside the provider's own environment, against the protocol only.

    .cw/envs/pillow/bin/python -I providers/pillow/tests/test_adapter.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import Image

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

    def test_describe_lists_bindings(self):
        result = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(result["provider"], "pillow")
        self.assertIn("image.adjust.invert@1", result["bindings"])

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

    def test_invert_keeps_a_png_transparent_color(self):
        image = Image.new("RGB", (2, 1), (10, 20, 30))
        image.putpixel((1, 0), (40, 50, 60))
        image.save(self.rgba, transparency=(10, 20, 30))
        out = self.invoke("image.adjust.invert@1")["result"]["outputs"]["image"]
        alpha = _open_copy(out["path"]).convert("RGBA").getchannel("A")
        self.assertEqual(alpha.tobytes(), bytes([0, 255]))

    def test_jpeg_flattens_transparency_onto_white(self):
        out = self.invoke("image.format.convert@1", {"format": "jpeg", "quality": 90})["result"]["outputs"]["image"]
        self.assertEqual(_open_copy(out["path"]).mode, "RGB")

    def test_transparent_padding_and_border_keep_partial_alpha(self):
        pixel = (220, 80, 40, 128)
        path = self.png("translucent.png", Image.new("RGBA", (1, 1), pixel))
        for cap, key in (("image.geometry.pad@1", "padding"), ("image.composite.border@1", "width")):
            with self.subTest(cap=cap):
                res = self.invoke(cap, {key: 1, "color": "transparent"}, path)
                image = _open_copy(res["result"]["outputs"]["image"]["path"])
                self.assertEqual(image.getpixel((1, 1)), pixel)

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


if __name__ == "__main__":
    unittest.main()
