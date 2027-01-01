"""Provider tests for scikit-image adapter."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from xml.etree import ElementTree

import numpy as np
import skimage
from PIL import ExifTags, Image, ImageChops, ImageCms, ImageDraw, ImageOps, ImageStat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))       # tests run isolated: name our own folder
from test_coloring_page import ColoringPageTests  # noqa: E402,F401
from test_screen_print import ScreenPrintTests  # noqa: E402,F401
from test_surface_maker import SurfaceMakerTests  # noqa: E402,F401
from test_connect_dots import ConnectDots  # noqa: E402,F401
from test_string_art import StringArt  # noqa: E402,F401

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMG = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


class AdapterTestCase(unittest.TestCase):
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

    def invoke(self, cap, settings=None, path=IMG):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": out_dir,
        }})[0]


class BracketInFolderTests(unittest.TestCase):
    def test_pictures_are_read_when_the_install_folder_has_brackets(self):
        source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
        with tempfile.TemporaryDirectory() as folder:
            site = os.path.join(folder, "Projects [old]")
            os.mkdir(site)
            try:        # the same installed library, reached through a folder with brackets in its name
                os.symlink(os.path.dirname(skimage.__file__), os.path.join(site, "skimage"), target_is_directory=True)
            except OSError:
                self.skipTest("cannot make a link here")
            picture = os.path.join(folder, "picture.png")
            Image.new("RGB", (8, 6), "red").save(picture)
            script = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import adapter; "
                      "assert adapter.skimage.__file__.startswith(sys.argv[1]); "
                      "print(adapter._load_rgb(sys.argv[3])[0].shape)")
            done = subprocess.run([sys.executable, "-I", "-B", "-c", script, site, source, picture],
                                  capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("(6, 8, 3)", done.stdout)

    def test_pictures_are_read_when_nested_install_folders_have_brackets(self):
        source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
        with tempfile.TemporaryDirectory() as folder:
            site = os.path.join(folder, "Work [2026]", "sub [a]")
            os.makedirs(site)
            try:
                os.symlink(os.path.dirname(skimage.__file__), os.path.join(site, "skimage"), target_is_directory=True)
            except OSError:
                self.skipTest("cannot make a link here")
            picture = os.path.join(folder, "picture.png")
            Image.new("RGB", (6, 4), "blue").save(picture)
            script = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import adapter; "
                      "assert adapter.skimage.__file__.startswith(sys.argv[1]); "
                      "print(adapter._load_rgb(sys.argv[3])[0].shape)")
            done = subprocess.run([sys.executable, "-I", "-B", "-c", script, site, source, picture],
                                  capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("(4, 6, 3)", done.stdout)


class ReaderSearchTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, os.path.dirname(ADAPTER))
        self.addCleanup(sys.path.remove, os.path.dirname(ADAPTER))
        import adapter
        self.adapter = adapter
        self.plugins = getattr(adapter.io, "manage_plugins", None)
        if self.plugins is None:
            self.skipTest("this scikit-image has no plugins")

    def test_the_search_function_is_put_back_when_searching_fails(self):
        search = self.plugins.glob
        with mock.patch.dict(self.plugins.plugin_meta_data, clear=True), \
                mock.patch.object(self.plugins, "_scan_plugins", side_effect=OSError("unreadable")):
            with self.assertRaises(OSError):
                self.adapter._find_picture_readers()
        self.assertIs(self.plugins.glob, search)

    def test_readers_that_are_already_registered_are_left_alone(self):
        search = self.plugins.glob
        readers = {kind: list(found) for kind, found in self.plugins.plugin_store.items()}
        self.assertTrue(readers["imread"])
        with mock.patch.object(self.plugins, "_scan_plugins") as scan, \
                mock.patch.object(self.plugins, "reset_plugins") as reset:
            self.adapter._find_picture_readers()
        scan.assert_not_called()
        reset.assert_not_called()
        self.assertIs(self.plugins.glob, search)
        self.assertEqual({kind: list(found) for kind, found in self.plugins.plugin_store.items()}, readers)


class ScikitImageTests(AdapterTestCase):
    def test_sharpness_denoise_edges_perspective(self):
        sh = self.invoke("image.analyze.sharpness@1")["result"]["outputs"]["report"]
        self.assertGreaterEqual(sh["props"]["sharpness_score"], 0.0)
        self.assertLessEqual(sh["props"]["sharpness_score"], 1.0)

        for method in ("tv", "bilateral", "wavelet", "nl-means"):
            with self.subTest(method=method):
                dn = self.invoke("image.filter.denoise@1", {"method": method, "strength": 0.1})
                self.assertGreater(dn["result"]["outputs"]["image"]["props"]["width"], 0)

        ed = self.invoke("image.filter.edge-detect@1", {"method": "sobel", "sigma": 1.5})["result"]["outputs"]["image"]
        self.assertGreater(ed["props"]["width"], 0)

        pw = self.invoke("image.geometry.perspective@1", {"corners": "", "width": 120, "height": 80})["result"]["outputs"]["image"]
        self.assertEqual((pw["props"]["width"], pw["props"]["height"]), (120, 80))

    def test_compressed_tiff_is_read_like_a_plain_one(self):
        scene = Image.open(IMG).convert("RGB").resize((96, 64))
        plain = os.path.join(self.tmp, "plain.tif")
        scene.save(plain)

        def made(capability, path, port="image"):
            reply = self.invoke(capability, {}, path)
            self.assertIn("result", reply, reply.get("error", {}).get("message"))
            return reply["result"]["outputs"][port]

        for compression in ("tiff_lzw", "tiff_adobe_deflate", "packbits", "jpeg"):
            with self.subTest(compression=compression):
                path = os.path.join(self.tmp, compression + ".tif")
                scene.save(path, compression=compression)
                for capability in ("image.filter.denoise@1", "image.filter.edge-detect@1", "image.geometry.perspective@1"):
                    out = Image.open(made(capability, path)["path"])
                    self.assertEqual(out.size, (96, 64))
                    if compression != "jpeg":       # the others store every pixel exactly
                        self.assertEqual(out.tobytes(), Image.open(made(capability, plain)["path"]).tobytes())
                self.assertIn("sharpness_score", made("image.analyze.sharpness@1", path, "report")["props"])

        # A phone holds the picture sideways and notes the turn. It is turned once, not twice.
        for turn in (3, 6, 8):
            with self.subTest(turn=turn):
                paths = []
                for name, options in (("stored", {}), ("packed", {"compression": "tiff_lzw"})):
                    paths.append(os.path.join(self.tmp, f"{name}{turn}.tif"))
                    scene.save(paths[-1], exif=self.turned(turn), **options)
                stored, packed = (Image.open(made("image.filter.denoise@1", path)["path"]) for path in paths)
                self.assertEqual(packed.size, (96, 64) if turn == 3 else (64, 96))
                self.assertEqual(packed.tobytes(), stored.tobytes())

        # Fine grays, a palette and a clear colour survive the other reader.
        deep, loose = os.path.join(self.tmp, "deep.tif"), os.path.join(self.tmp, "loose.tif")
        grays = Image.linear_gradient("L").resize((64, 64)).convert("I;16").point(lambda v: v * 257)
        grays.save(deep, compression="tiff_lzw")
        grays.save(loose)
        self.assertEqual(Image.open(made("image.filter.denoise@1", deep)["path"]).tobytes(),
                         Image.open(made("image.filter.denoise@1", loose)["path"]).tobytes())
        few = os.path.join(self.tmp, "few.tif")
        scene.quantize(16).save(few, compression="tiff_lzw")
        self.assertEqual(Image.open(made("image.filter.denoise@1", few)["path"]).mode, "RGB")

    def turned(self, orientation):
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = orientation
        return exif

    def straighten(self, photo, *corners):
        return self.call(*({"method": "invoke", "params": {
            "capability": "image.geometry.perspective@1", "settings": {"corners": text},
            "inputs": {"image": {"path": photo}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}} for text in corners))

    def test_corners_of_a_photo_may_be_written_in_several_ways(self):
        photo = os.path.join(self.tmp, "photo.png")
        im = Image.new("RGB", (80, 60), "white")
        im.paste("red", (0, 0, 40, 30))
        im.paste("blue", (40, 30, 80, 60))
        im.save(photo)

        spellings = ("8,6;72,6;72,54;8,54", "8,6; 72,6; 72,54; 8,54;", "8,6 72,6 72,54 8,54", "8 , 6 ; 72 , 6 ; 72 , 54 ; 8 , 54",
                     "0.1,0.1;0.9,0.1;0.9,0.9;0.1,0.9",         # parts of the width and height, as for a mockup
                     "-5,-5;85,0;85,60;0,60")                   # a corner may lie just outside the photo
        pictures = []
        for res in self.straighten(photo, *spellings):
            self.assertIn("result", res, res)
            with Image.open(res["result"]["outputs"]["image"]["path"]) as out:
                pictures.append(out.convert("RGB"))
        expected = pictures[0]
        self.assertEqual([expected.getpixel(at) for at in ((5, 5), (70, 5), (70, 55), (5, 55))],
                         [(255, 0, 0), (255, 255, 255), (0, 0, 255), (255, 255, 255)])
        for corners, picture in zip(spellings[1:4], pictures[1:4]):
            with self.subTest(corners=corners):
                self.assertLess(max(high for _, high in ImageChops.difference(picture, expected).getextrema()), 3)

        # The normalized example maps to 10% and 90% of the distance between pixel centres.
        res, full = self.straighten(photo, "7.9,5.9;71.1,5.9;71.1,53.1;7.9,53.1", "0,0;1,0;1,1;0,1")
        with Image.open(res["result"]["outputs"]["image"]["path"]) as out:
            self.assertLess(max(high for _, high in ImageChops.difference(pictures[4], out.convert("RGB")).getextrema()), 3)
        with Image.open(full["result"]["outputs"]["image"]["path"]) as out:
            self.assertIsNone(ImageChops.difference(im, out.convert("RGB")).getbbox())

    def test_corners_that_make_no_picture_are_explained(self):
        # Each of these gave one flat colour, a mirrored picture or an unclear error.
        cases = (
                ("-32,-12;-12,-32;8,-12;-12,8", "outside"),
                ("10,5;70,5;10,55;70,55", "clockwise"), ("70,5;10,5;10,55;70,55", "clockwise"), ("10,5;10,5;70,55;10,55", "clockwise"),
                ("0,0;10,0;20,0;30,0", "clockwise"), ("5000,5000;6000,5000;6000,6000;5000,6000", "outside"),
                ("10,5;70,5;70,55", "exactly 4 points"), ("10,5;70,5;70,55;40,60;10,55;9,9", "exactly 4 points"),
                ("nan,0;5,0;5,5;0,5", "x,y pairs"), ("10;5;70;5", "x,y pairs"), ("top left", "x,y pairs"))
        for (corners, message), res in zip(cases, self.straighten(IMG, *(corners for corners, _ in cases))):
            with self.subTest(corners=corners):
                self.assertIn(message, res.get("error", {}).get("message", ""), res)

    def test_filters_keep_the_print_size(self):
        paths = {}
        sideways = Image.Exif()
        sideways[ExifTags.Base.Orientation] = 6
        for name, options in (("a.png", {"dpi": (300, 150)}), ("b.jpg", {"dpi": (300, 150), "exif": sideways}), ("plain.png", {})):
            paths[name] = os.path.join(self.tmp, name)
            Image.effect_noise((48, 32), 60).convert("RGB").save(paths[name], **options)
        requests, expected = [], []
        for path, dpi in ((paths["a.png"], (300, 150)), (paths["b.jpg"], (150, 300)), (paths["plain.png"], None)):
            for cap in ("image.filter.denoise@1", "image.filter.edge-detect@1", "image.geometry.perspective@1", "image.composite.mockup@1"):
                inputs = {"image": {"path": path}}
                if "mockup" in cap:
                    inputs["artwork"] = {"path": paths["plain.png"]}
                requests.append({"method": "invoke", "params": {"capability": cap, "settings": {}, "inputs": inputs,
                                                                "output_dir": tempfile.mkdtemp(dir=self.tmp)}})
                expected.append((cap, dpi))
        for (cap, dpi), reply in zip(expected, self.call(*requests)):
            with self.subTest(cap=cap, dpi=dpi):
                self.assertIn("result", reply, reply)
                with Image.open(reply["result"]["outputs"]["image"]["path"]) as out:
                    found = out.info.get("dpi")
                    self.assertEqual(found and tuple(round(n) for n in found), dpi)

    def test_tagged_photos_are_read_upright(self):
        stored = Image.new("RGBA", (48, 32), (200, 40, 40, 255))
        ImageDraw.Draw(stored).rectangle((0, 0, 20, 9), fill=(20, 60, 220, 128))
        requests = []
        for orientation in range(1, 9):
            tagged, upright = (os.path.join(self.tmp, f"{name}{orientation}.png") for name in ("tagged", "upright"))
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = orientation
            stored.save(tagged, exif=exif)
            with Image.open(tagged) as im:
                ImageOps.exif_transpose(im).save(upright)
            requests.append(("image.analyze.compare@1", {"reference": upright}))
        requests += [(f"image.{name}@1", {}) for name in ("filter.denoise", "filter.edge-detect", "geometry.perspective")]
        responses = self.call(*({"method": "invoke", "params": {
            "capability": cap, "settings": settings, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"image": {"path": os.path.join(self.tmp, f"tagged{min(i, 8)}.png"), "format": "png"}},
        }} for i, (cap, settings) in enumerate(requests, start=1)))
        for orientation, response in enumerate(responses[:8], start=1):
            with self.subTest(orientation=orientation):
                self.assertTrue(response["result"]["outputs"]["report"]["props"]["identical"])
        for (cap, _), response in zip(requests[8:], responses[8:]):
            with self.subTest(cap=cap):
                props = response["result"]["outputs"]["image"]["props"]
                self.assertEqual((props["width"], props["height"]), (32, 48))

    def test_filters_keep_the_colour_profile(self):
        rgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        cmyk = rgb[:16] + b"CMYK" + rgb[20:]
        for mode, icc, expected in (("RGB", rgb, rgb), ("RGBA", rgb, rgb), ("CMYK", cmyk, None), ("RGB", None, None)):
            path = os.path.join(self.tmp, "photo.tiff")
            Image.new(mode, (32, 32), (200, 40, 40, 128)[:len(mode)]).save(path, icc_profile=icc)
            for capability in ("image.filter.denoise@1", "image.geometry.perspective@1"):
                with self.subTest(mode=mode, tagged=bool(icc), capability=capability):
                    out = self.invoke(capability, path=path)["result"]["outputs"]["image"]["path"]
                    with Image.open(out) as im:
                        self.assertEqual(im.info.get("icc_profile"), expected)

    def test_cmyk_jpeg_is_not_read_as_transparent(self):
        path = os.path.join(self.tmp, "cmyk.jpg")
        Image.new("RGB", (32, 32), (200, 40, 40)).convert("CMYK").save(path)
        out = self.invoke("image.filter.denoise@1", path=path)["result"]["outputs"]["image"]["path"]
        with Image.open(out) as im:
            self.assertEqual(im.mode, "RGB")
            red, green, blue = im.getpixel((16, 16))
        self.assertGreater(red, 150)
        self.assertLess(max(green, blue), 90)

    def test_compare_sees_the_shape_of_transparent_logos(self):
        def logo(name, shape, hidden=0):
            image = Image.new("RGBA", (32, 32), (hidden, hidden, hidden, 0))
            getattr(ImageDraw.Draw(image), shape)((4, 4, 27, 27), fill=(0, 0, 0, 255))
            path = os.path.join(self.tmp, f"{name}.png")
            image.save(path)
            return path

        def identical(a, b):
            out = self.invoke("image.analyze.compare@1", {"reference": b}, a)
            return out["result"]["outputs"]["report"]["props"]["identical"]

        square = logo("square", "rectangle")
        self.assertFalse(identical(square, logo("circle", "ellipse")))
        self.assertTrue(identical(square, logo("hidden", "rectangle", hidden=255)))

        def palette(name, shape):
            image = Image.new("P", (32, 32))
            image.putpalette([0] * 6)
            getattr(ImageDraw.Draw(image), shape)((4, 4, 27, 27), fill=1)
            path = os.path.join(self.tmp, f"{name}.png")
            image.save(path, transparency=0)
            return path

        self.assertFalse(identical(palette("p-square", "rectangle"), palette("p-circle", "ellipse")))

    def test_compare_preserves_png_transparent_colors(self):
        plain = os.path.join(self.tmp, "plain.png")
        clear = os.path.join(self.tmp, "clear.png")
        cases = [("RGB", 8, (3, 5, 7), (3, 5, 7)), ("1", 1, 255, 1),
                 ("L", 2, 85, 1), ("L", 4, 17, 1), ("L", 8, 1, 1),
                 ("I;16", 16, 32768, 32768)]
        for mode, bits, color, key in cases:
            with self.subTest(mode=mode, bits=bits):
                image = Image.new(mode, (16, 16), color)
                image.save(plain, bits=bits)
                image.save(clear, bits=bits, transparency=key)
                out = self.invoke("image.analyze.compare@1", {"reference": clear}, plain)
                self.assertFalse(out["result"]["outputs"]["report"]["props"]["identical"])

    def pictures(self, *jobs):
        """The result of each (capability, settings, path), all from one run of the tool."""
        replies = self.call(*({"method": "invoke", "params": {
            "capability": cap, "settings": settings, "inputs": {"image": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}} for cap, settings, path in jobs))
        return [Image.open(reply["result"]["outputs"]["image"]["path"]).copy() for reply in replies]

    def cutout(self, hidden, name="cutout.png"):
        """A yellow disc whose fully transparent surroundings store another colour."""
        image = Image.new("RGBA", (90, 90), (*hidden, 0))
        ImageDraw.Draw(image).ellipse((20, 20, 70, 70), fill=(255, 220, 0, 255))
        path = os.path.join(self.tmp, name)
        image.save(path)
        return path

    def test_hidden_colours_do_not_stain_the_edges(self):
        cases = [("image.geometry.perspective@1", {"corners": "4.3,3;83,6;87,86;2,81"})]
        cases += [("image.filter.denoise@1", {"method": m, "strength": 0.3}) for m in ("tv", "bilateral", "wavelet", "nl-means")]
        jobs = [(cap, settings, self.cutout(hidden, f"{hidden[2]}.png"))
                for cap, settings in cases for hidden in ((0, 0, 0), (0, 0, 255))]
        for job, result in zip(jobs, self.pictures(*jobs)):
            with self.subTest(job=job):
                pixels = result.convert("RGBA").tobytes()
                seen = [pixels[i:i + 4] for i in range(0, len(pixels), 4) if pixels[i + 3] > 20]
                self.assertGreater(len(seen), 1000)
                self.assertGreater(min(p[0] for p in seen), 235)
                self.assertLess(max(p[2] for p in seen), 20)

    def test_analysis_and_edges_ignore_hidden_colours(self):
        ghost = Image.new("RGBA", (90, 90), (255, 255, 255, 0))
        ImageDraw.Draw(ghost).rectangle((20, 20, 60, 60), fill=(0, 0, 0, 0))
        path = os.path.join(self.tmp, "ghost.png")
        ghost.save(path)
        for method in ("canny", "sobel"):
            with self.subTest(method=method):
                nothing, black, blue = self.pictures(*(("image.filter.edge-detect@1", {"method": method}, p) for p in (
                    path, self.cutout((0, 0, 0), "black.png"), self.cutout((0, 0, 255), "blue.png"))))
                self.assertIsNone(nothing.getbbox())
                self.assertEqual(black.tobytes(), blue.tobytes())
                left, top, right, bottom = black.getbbox()      # the outline of the disc itself
                self.assertTrue(17 <= left <= 21 and 17 <= top <= 21 and 69 <= right <= 73 and 69 <= bottom <= 73)
        scores = {self.invoke("image.analyze.sharpness@1", {}, self.cutout(hidden))["result"]["outputs"]["report"]
                  ["props"]["blur_score"] for hidden in ((0, 0, 0), (0, 0, 255), (255, 220, 0))}
        self.assertEqual(len(scores), 1)

    def test_transparent_gap_has_no_colour_edge(self):
        image = Image.new("RGBA", (100, 32))
        image.paste("black", (0, 0, 10, 32))
        image.paste("white", (90, 0, 100, 32))
        path = os.path.join(self.tmp, "gap.png")
        image.save(path)
        for method in ("sobel", "canny"):
            with self.subTest(method=method):
                edges, = self.pictures(("image.filter.edge-detect@1", {"method": method}, path))
                self.assertIsNone(edges.crop((20, 0, 80, 32)).getbbox())
                self.assertIsNotNone(edges.crop((5, 0, 15, 32)).getbbox())

    def test_measurements_read_the_first_picture_of_animations_and_pages(self):
        with Image.open(IMG) as im:
            first = im.convert("RGB").resize((72, 48))
        other = Image.new("RGB", first.size, (255, 0, 0))
        single = os.path.join(self.tmp, "single.png")
        first.save(single)
        want = self.invoke("image.analyze.sharpness@1", {}, single)["result"]["outputs"]["report"]["props"]
        for ext in ("png", "tiff", "webp", "gif"):
            with self.subTest(ext=ext):
                path = os.path.join(self.tmp, f"several.{ext}")
                options = {"lossless": True} if ext == "webp" else {}
                first.save(path, save_all=True, append_images=[other, other.rotate(90)], **options)
                got = self.invoke("image.analyze.sharpness@1", {}, path)["result"]["outputs"]["report"]["props"]
                self.assertAlmostEqual(got["blur_score"], want["blur_score"], delta=0.05)
                for image, reference in ((path, single), (single, path)):
                    with self.subTest(image=os.path.basename(image), reference=os.path.basename(reference)):
                        compare = self.invoke("image.analyze.compare@1", {"reference": reference}, image)
                        self.assertIn("result", compare, compare)
                        self.assertGreater(compare["result"]["outputs"]["report"]["props"]["ssim"], 0.9)

    def test_picture_tools_refuse_multiple_frames_before_writing(self):
        with Image.open(IMG) as im:
            first = im.convert("RGB").resize((72, 48))
        other = Image.new("RGB", first.size, "red")
        single = os.path.join(self.tmp, "single.png")
        first.save(single)
        jobs = []
        cases = (
            "image.filter.denoise", "image.restore.deblur", "image.filter.edge-detect",
            "image.enhance.low-light", "image.geometry.perspective", "image.geometry.straighten",
            "material.texture.maps", "image.convert.coloring-page", "image.convert.paint-by-numbers",
            "image.convert.connect-the-dots", "image.convert.screen-print", "image.convert.string-art",
        )
        for ext in ("png", "tiff", "webp", "gif"):
            path = os.path.join(self.tmp, f"moving.{ext}")
            first.save(path, save_all=True, append_images=[other, first], **({"lossless": True} if ext == "webp" else {}))
            with Image.open(path) as im:
                self.assertGreater(im.n_frames, 1)
            for cap in cases:
                jobs.append((cap, ext, "image", {"image": {"path": path}}))
            for cap, port in (("image.color.match", "reference"), ("image.composite.mockup", "artwork")):
                jobs.extend((cap, ext, failed, {"image": {"path": a}, port: {"path": b}})
                            for failed, a, b in (("image", path, single), (port, single, path)))

        requests = [{"method": "invoke", "params": {
            "capability": cap + "@1", "inputs": inputs, "settings": {},
            "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }} for cap, _, _, inputs in jobs]
        replies = self.call(*requests)
        self.assertEqual(len(replies), len(jobs))
        for (cap, ext, failed, _), request, reply in zip(jobs, requests, replies):
            with self.subTest(cap=cap, ext=ext, failed=failed):
                self.assertIn("error", reply, reply)
                self.assertIn(f"single-frame image for {failed!r}", reply["error"]["message"])
                self.assertIn("frame", reply["error"]["data"]["fix"])
                self.assertEqual(os.listdir(request["params"]["output_dir"]), [])

    def test_picture_tools_accept_phone_previews_but_not_stereo_views(self):
        first = Image.new("RGB", (48, 32), "blue")
        path = os.path.join(self.tmp, "phone.jpg")
        first.save(path, "MPO", save_all=True, append_images=[Image.new("RGB", (9, 9), "lime")])
        reply = self.invoke("image.filter.denoise@1", path=path)
        self.assertIn("result", reply, reply)
        self.assertEqual(reply["result"]["outputs"]["image"]["props"]["width"], 48)
        first.save(path, "MPO", save_all=True, append_images=[Image.new("RGB", first.size, "lime")])
        reply = self.invoke("image.filter.denoise@1", path=path)
        self.assertIn("error", reply, reply)
        self.assertIn("single-frame image for 'image'", reply["error"]["message"])

    def test_a_gif_with_one_picture_is_read_like_a_png(self):
        image = Image.new("RGB", (64, 48), (250, 250, 250))
        image.paste((220, 60, 40), (16, 12, 48, 36))
        png, gif = (os.path.join(self.tmp, f"logo.{ext}") for ext in ("png", "gif"))
        image.save(png)
        image.save(gif)
        want, got = (self.invoke("image.analyze.sharpness@1", {}, path)["result"]["outputs"]["report"]["props"]
                     for path in (png, gif))
        self.assertEqual(got, want)
        self.assertTrue(self.invoke("image.analyze.compare@1", {"reference": gif}, png)
                        ["result"]["outputs"]["report"]["props"]["identical"])
        for cap, settings in (("image.filter.denoise@1", {"strength": 0.02}),
                              ("image.filter.edge-detect@1", {"method": "sobel"}),
                              ("image.geometry.perspective@1", {"corners": "", "width": 32, "height": 24})):
            with self.subTest(cap=cap):
                a, b = (self.invoke(cap, settings, path)["result"]["outputs"]["image"]["props"] for path in (png, gif))
                self.assertEqual((b["width"], b["height"]), (a["width"], a["height"]))

        clear = Image.new("RGBA", (64, 48), (0, 0, 0, 0))
        clear.paste((220, 60, 40, 255), (16, 12, 48, 36))
        clear_gif = os.path.join(self.tmp, "clear.gif")
        clear.save(clear_gif)
        denoised = self.pictures(("image.filter.denoise@1", {"strength": 0.02}, clear_gif))[0].convert("RGBA")
        self.assertEqual(denoised.getpixel((0, 0))[3], 0)
        self.assertEqual(denoised.getpixel((32, 24))[3], 255)

    def test_flat_image_reports_finite_blur_score(self):
        path = os.path.join(self.tmp, "flat.png")
        Image.new("RGB", (32, 32)).save(path)
        report = self.invoke("image.analyze.sharpness@1", path=path)["result"]["outputs"]["report"]
        json.dumps(report["props"], allow_nan=False)
        self.assertEqual(report["props"]["assessment"], "blurry")

    def test_perspective_warps_alpha_with_image(self):
        path = os.path.join(self.tmp, "gray.png")
        Image.new("LA", (16, 16), (200, 128)).save(path)
        out = self.invoke("image.geometry.perspective@1", {"width": 10}, path)["result"]["outputs"]["image"]
        with Image.open(out["path"]) as image:
            self.assertEqual(image.getpixel((4, 4)), (200, 200, 200, 128))

    def test_compare_handles_one_and_two_pixel_images(self):
        path = os.path.join(self.tmp, "tiny.png")
        for size in ((1, 1), (2, 2), (20, 2)):
            with self.subTest(size=size):
                Image.new("RGB", size, "red").save(path)
                props = self.invoke("image.analyze.compare@1", path=path)["result"]["outputs"]["report"]["props"]
                self.assertEqual((props["ssim"], props["identical"]), (1.0, True))

    def test_pictures_of_different_sizes_are_not_identical(self):
        paths = [os.path.join(self.tmp, f"{name}.png") for name in ("small", "large", "copy")]
        for path, size in zip(paths, ((10, 10), (100, 40), (10, 10))):
            Image.new("RGB", size, "white").save(path)
        for reference, identical in ((paths[1], False), (paths[2], True)):
            report = self.invoke("image.analyze.compare@1", {"reference": reference}, paths[0])["result"]["outputs"]["report"]
            with open(report["path"], encoding="utf-8") as f:
                self.assertIs(json.load(f)["identical"], identical)
            self.assertEqual((report["props"]["identical"], report["props"]["ssim"]), (identical, 1.0))


class DeepGrayTests(AdapterTestCase):
    """32-bit grays: whole numbers read as 16-bit, decimals from 0 (black) to 1 (white)."""

    def saved(self, mode, value):
        path = os.path.join(self.tmp, "deep.tif")
        Image.new(mode, (64, 48), value).save(path)
        return path

    def test_a_mid_gray_stays_mid_gray(self):
        for mode, value in (("I", 32768), ("F", 0.5)):
            for capability in ("image.filter.denoise@1", "image.restore.deblur@1", "image.geometry.straighten@1"):
                with self.subTest(mode=mode, capability=capability):
                    reply = self.invoke(capability, path=self.saved(mode, value))
                    with Image.open(reply["result"]["outputs"]["image"]["path"]) as made:
                        self.assertAlmostEqual(float(np.asarray(made.convert("L")).mean()), 128, delta=2)

    def test_screen_print_reads_the_same_depths(self):
        ramp = np.tile(np.linspace(0, 1, 300, dtype=np.float32), (100, 1))
        for name, values in (("float", ramp), ("whole", (ramp * 65535).astype(np.int32))):
            with self.subTest(name):
                path = os.path.join(self.tmp, f"{name}.tif")
                Image.fromarray(values).save(path)
                reply = self.invoke("image.convert.screen-print@1", path=path)
                self.assertIn("result", reply, reply.get("error"))

    def test_values_without_a_known_brightness_are_refused(self):
        for mode, value, note in (("I", 70000, "0 to 65535"), ("I", -1, "0 to 65535"),
                                  ("F", 255.0, "0 is black"), ("F", float("nan"), "0 is black")):
            with self.subTest(mode=mode, value=value):
                reply = self.invoke("image.filter.denoise@1", path=self.saved(mode, value))
                self.assertIn(note, reply.get("error", {}).get("message", ""))


class LowLightTests(AdapterTestCase):
    """A photo is made dark and noisy the way a camera would; the original then shows what should come out."""

    def setUp(self):
        super().setUp()
        self.rng = np.random.default_rng(4)
        with Image.open(IMG) as photo:
            self.photo = np.asarray(photo.convert("RGB").resize((480, 320))) / 255

    def dark(self, stops, photo=None, noise=True):
        light = np.where((p := self.photo if photo is None else photo) <= 0.04045, p / 12.92, ((p + 0.055) / 1.055) ** 2.4) / 2 ** stops
        if noise:
            light = self.rng.poisson(light * 4000) / 4000 + self.rng.normal(0, 0.0008, light.shape)
        light = np.clip(light, 0, 1)
        return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)

    def save(self, pixels, name="dark.png", **more):
        path = os.path.join(self.tmp, name)
        Image.fromarray(np.round(np.asarray(pixels) * 255).astype(np.uint8)).save(path, **more)
        return path

    def brighten(self, path, **settings):
        image = self.invoke("image.enhance.low-light@1", settings, path)["result"]["outputs"]["image"]
        with Image.open(image["path"]) as result:
            return np.asarray(result) / 255, image["props"], dict(result.info)

    def test_a_dark_photo_looks_like_one_with_enough_light(self):
        for stops in (2, 3, 4):
            with self.subTest(stops=stops):
                dark = self.dark(stops)
                result, props, _ = self.brighten(self.save(dark))
                self.assertLess(np.abs(result - self.photo).mean(), 0.35 * np.abs(dark - self.photo).mean())
                self.assertTrue(props["changed"])
                self.assertAlmostEqual(props["brightness_after"], 100 * float((result @ [0.2126, 0.7152, 0.0722]).mean()), delta=0.2)
                # Every colour keeps its kind: the parts of red, green and blue hardly change.
                shares = [(p.reshape(20, 16, 24, 20, 3).mean((1, 3)) + 0.02) for p in (result, self.photo)]
                shares = [p / p.sum(2, keepdims=True) for p in shares]
                self.assertLess(np.abs(shares[0] - shares[1]).mean(), 0.03)

    def test_a_photo_with_enough_light_is_left_alone(self):
        photo = np.clip(self.rng.random((60, 90, 3)) * 0.5 + 0.45, 0, 1)
        path = self.save(photo)
        for settings in ({}, {"clean": 1}):
            result, props, _ = self.brighten(path, **settings)
            np.testing.assert_array_equal(np.round(result * 255), np.round(photo * 255))
            self.assertFalse(props["changed"])
        dark = self.save(self.dark(3))
        with Image.open(dark) as before:
            np.testing.assert_array_equal(np.round(self.brighten(dark, strength=0)[0] * 255), np.asarray(before))
        nothing = self.brighten(self.save(np.zeros((9, 9, 3)), "black.png"))[0]
        self.assertEqual(nothing.max(), 0)

    def test_noise_is_taken_out_and_edges_stay(self):
        photo = np.full((200, 300, 3), 0.25)
        photo[:, 150:] = 0.75
        path = self.save(self.dark(4, photo))
        grain = {}
        for clean in (0, 0.5, 1):
            result = self.brighten(path, clean=clean)[0]
            grain[clean] = result[40:160, 30:120].std((0, 1)).mean()
            across = result[20:180].mean((0, 2))
            self.assertGreater(across[153] - across[146], 0.85 * (across[250] - across[50]))
        self.assertLess(grain[0.5], 0.5 * grain[0])
        self.assertLessEqual(grain[1], grain[0.5] * 1.02)

    def test_against_the_light_only_the_dark_side_changes(self):
        photo = np.full((240, 360, 3), (0.85, 0.9, 0.97))
        photo[80:, :200] = (0.09, 0.07, 0.05)
        photo[100:220:8, 20:180] = (0.13, 0.1, 0.07)
        path = self.save(photo)
        before = None
        for strength in (1, 2):
            result = self.brighten(path, strength=strength)[0]
            sky, subject = result[5:60, 230:].mean((0, 1)), result[100:220, 20:180].mean()
            np.testing.assert_allclose(sky, (0.85, 0.9, 0.97), atol=0.03)
            self.assertGreater(subject, 1.25 * photo[100:220, 20:180].mean() if before is None else before * 1.2)
            before = subject
            # No bright or dark seam along the edge between the two, on either side.
            self.assertAlmostEqual(result[104:220:8, 184:198].mean() / result[104:220:8, 40:100].mean(), 0.07 / 0.07, delta=0.06)
            line = result[200, 200:360].mean(1)
            self.assertLess(np.ptp(line), 0.05)

    def test_bright_lamps_are_not_cut_off(self):
        photo = np.full((200, 300, 3), 0.1)
        y, x = np.mgrid[:200, :300]
        photo += (0.88 * np.exp(-((y - 100) ** 2 + (x - 150) ** 2) / 800))[..., None] * (1, 0.9, 0.7)
        result = self.brighten(self.save(np.clip(photo, 0, 1)), clean=0)[0]
        line = result[100, 150:230]
        self.assertTrue((np.diff(line[:, 0]) <= 1.01 / 255).all())             # still gets darker from the middle outwards
        self.assertGreater(len(np.unique(line[:20, 1])), 12)
        self.assertGreater(result[10, 10, 0], 0.13)
        small = np.full((400, 600, 3), 0.08)            # too small to count, so the exposure is raised far above it
        y, x = np.mgrid[:400, :600]
        small += (0.5 * np.exp(-((y - 200) ** 2 + (x - 300) ** 2) / 90))[..., None]
        line = self.brighten(self.save(small), clean=0)[0][200, 300:312, 0]
        self.assertGreater(len(np.unique(line)), 8)
        self.assertTrue((result.max(2) >= np.round(np.clip(photo, 0, 1).max(2) * 255) / 255 - 1.01 / 255).all())

    def test_hidden_colours_are_left_alone(self):
        pixels = np.full((32, 32, 4), [32, 45, 26, 0], dtype=np.uint8) / 255
        clear, facts, _ = self.brighten(self.save(pixels))
        np.testing.assert_array_equal(clear, pixels)
        self.assertFalse(facts["changed"])
        self.assertEqual((facts["brightness_before"], facts["brightness_after"]), (0, 0))

        pixels[10:20, 10:20] = (0.2, 0.2, 0.2, 1)
        for strength in (0, 1):
            result, facts, _ = self.brighten(self.save(pixels), strength=strength)
            np.testing.assert_array_equal(result[:10], pixels[:10])
            self.assertEqual(facts["changed"], bool(strength))

    def test_see_through_parts_profile_and_direction(self):
        dark = self.dark(3)
        alpha = np.ones((320, 480, 1))
        alpha[:, :100] = 0
        half = np.dstack([dark, alpha])
        half[:, :100, :3] = 1           # a hidden white must not count as light
        result = self.brighten(self.save(half))[0]
        self.assertEqual(result.shape[2], 4)
        np.testing.assert_array_equal(result[..., 3:], alpha)
        plain = self.brighten(self.save(dark[:, 100:], "part.png"))[0]
        np.testing.assert_allclose(result[:, 120:, :3].mean(), plain[:, 20:].mean(), atol=0.02)

        half[:, :100] = (0.9, 0.9, 0.9, 1 / 255)        # nor one that can hardly be seen
        faint = self.brighten(self.save(half))[0]
        np.testing.assert_allclose(faint[:, 120:, :3].mean(), plain[:, 20:].mean(), atol=0.02)

        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        path = self.save(dark, "phone.jpg", icc_profile=icc, exif=exif, dpi=(300, 300), quality=95)
        result, _, info = self.brighten(path)
        self.assertEqual(result.shape, (480, 320, 3))
        self.assertEqual(info["icc_profile"], icc)
        self.assertAlmostEqual(info["dpi"][0], 300, delta=0.1)
        self.assertGreater(result.mean(), 1.5 * dark.mean())

    def test_black_noise_pixels_do_not_become_coloured_specks(self):
        photo = np.full((240, 360, 3), (0.05, 0.12, 0.1))
        photo[:, 180:] = (0.9, 0.6, 0.4)
        dark = self.dark(4, photo)
        spots = self.rng.random((240, 360)) < 0.02
        dark[spots & (np.arange(360) < 180)] = 0
        path = self.save(dark)
        for clean, most in ((0.5, 0.22), (1, 0.15)):
            result = self.brighten(path, clean=clean)[0][5:-5, 5:175]
            black = spots[5:-5, 5:175]
            for channel in range(3):
                self.assertLess(result[black][:, channel].mean(), result[~black][:, channel].mean() + 0.01)
            self.assertLess(result[..., 1].max(), result[..., 1].mean() + most)

    def test_stars_and_other_small_lights_never_get_darker(self):
        photo = self.dark(3, np.full((200, 300, 3), 0.1))
        for y, x in self.rng.integers(5, 190, (60, 2)):
            photo[y, x] = self.rng.choice([(1, 0.96, 0.87), (1, 0.3, 0.2), (0.3, 0.4, 1), (0.25, 0.1, 0.1)])
        for clean in (0, 0.5, 1):
            path = self.save(photo)
            result = self.brighten(path, clean=clean)[0]
            with Image.open(path) as before:
                self.assertTrue((np.round(result * 255) >= np.asarray(before)).all())

    def test_bright_parts_keep_their_grain(self):
        photo = np.clip(0.06 + self.rng.normal(0, 0.015, (200, 300, 3)), 0, 1)
        photo[:, 150:] = np.clip(0.8 + self.rng.normal(0, 0.03, (200, 150, 1)), 0, 1)
        path = self.save(photo)
        rough, smooth = (self.brighten(path, clean=clean)[0][:, 170:].std() for clean in (0, 1))
        self.assertGreater(smooth, 0.85 * rough)

    def test_wide_colours_keep_their_strength(self):
        # A profile with other primaries. The strongest red and green of it do not exist in sRGB.
        wide = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        for tag, values in ((b"rXYZ", (0.798, 0.288, 0.0)), (b"gXYZ", (0.135, 0.712, 0.0)), (b"bXYZ", (0.031, 0.0001, 0.825))):
            at = int.from_bytes(wide[wide.index(tag) + 4:][:4], "big") + 8
            wide[at:at + 12] = b"".join(round(v * 65536).to_bytes(4, "big", signed=True) for v in values)
        photo = np.zeros((60, 90, 3))
        photo[:, :30], photo[:, 30:60], photo[:, 60:] = (0.4, 0, 0), (0, 0.4, 0), (0, 0, 0.4)
        result, _, info = self.brighten(self.save(photo, icc_profile=bytes(wide)), clean=0)
        self.assertEqual(info["icc_profile"], bytes(wide))
        for n in range(3):
            self.assertGreater(result[30, 15 + 30 * n, n], 0.6)
            self.assertLess(np.delete(result[30, 15 + 30 * n], n).max(), 0.01)

    def test_a_frame_does_not_count(self):
        dark = self.dark(3)
        plain = self.brighten(self.save(dark))[0]
        for colour, sides in ((0, ((60, 60), (0, 0))), (1, ((40, 40), (40, 40))), (0, ((0, 0), (80, 80)))):
            framed = np.pad(dark, (*sides, (0, 0)), constant_values=colour)
            result = self.brighten(self.save(framed, "framed.png"))[0]
            (top, _), (left, _) = sides
            inner = result[top:top + 320, left:left + 480]
            self.assertAlmostEqual(inner[20:-20, 20:-20].mean(), plain[20:-20, 20:-20].mean(), delta=0.02)
        fine = np.pad(np.clip(self.rng.random((60, 90, 3)) * 0.5 + 0.4, 0, 1), ((30, 30), (0, 0), (0, 0)))
        self.assertFalse(self.brighten(self.save(fine))[1]["changed"])

    def test_a_photo_of_nothing_stays_dark(self):
        nothing = np.clip(self.rng.normal(0, 0.006, (100, 150, 3)), 0, 0.012)
        self.assertLess(self.brighten(self.save(nothing))[0].mean(), 0.03)
        self.assertLess(self.brighten(self.save(np.full((50, 50, 3), 1 / 255)))[0].max(), 0.02)

    def test_more_strength_gives_more_light_step_by_step(self):
        path, last = self.save(self.dark(1.5)), 0
        steps = []
        for strength in (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2):
            _, props, _ = self.brighten(path, strength=strength)
            steps.append(props["brightness_after"] - last)
            last = props["brightness_after"]
        with Image.open(path) as before:
            self.assertAlmostEqual(props["brightness_before"], 100 * float((np.asarray(before) / 255 @ [0.2126, 0.7152, 0.0722]).mean()), delta=0.06)
        self.assertGreater(min(steps[1:]), 0.3)
        self.assertLess(max(steps[1:]), 12)

    def test_things_keep_their_own_contrast(self):
        photo = np.full((240, 360, 3), 0.7)
        photo[:, :180] = 0.06
        photo[::4, :180] = 0.1
        result = self.brighten(self.save(photo), strength=2, clean=0)[0]
        dark = result[20:220, 40:140].mean(2)
        self.assertGreater(dark[::4].mean() / np.delete(dark, np.s_[::4], 0).mean(), 1.55)        # it was 1.67 to 1

    def test_small_grey_and_16_bit_pictures(self):
        for size in ((1, 1), (1, 50), (3, 2)):
            result = self.brighten(self.save(np.full((*size, 3), 0.1)))[0]
            self.assertEqual(result.shape[:2], size)
            self.assertGreater(result.min(), 0.3)
        deep = os.path.join(self.tmp, "deep.png")
        Image.fromarray((self.dark(4, noise=False)[..., 1] * 65535).astype(np.uint16)).save(deep)
        result, props, _ = self.brighten(deep)
        self.assertGreater(props["brightness_after"], 2 * props["brightness_before"])
        np.testing.assert_array_equal(result[..., 0], result[..., 2])

    def test_the_same_photo_gives_the_same_result(self):
        path = self.save(self.dark(3))
        np.testing.assert_array_equal(self.brighten(path)[0], self.brighten(path)[0])


class CleanPlateTests(AdapterTestCase):
    def request(self, paths, **settings):
        return {"method": "invoke", "params": {
            "capability": "image.composite.clean-plate@1",
            "inputs": {port: {"path": path} for port, path in zip(("image", "middle", "last"), paths)},
            "settings": settings, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}

    def result(self, reply):
        self.assertNotIn("error", reply, reply)
        output = reply["result"]["outputs"]["image"]
        with Image.open(output["path"]) as im:
            self.assertEqual(im.size, (output["props"]["width"], output["props"]["height"]))
            return im.copy()

    def test_phone_photos_with_a_second_picture(self):
        paths = []
        for n in range(3):
            frame = Image.new("RGB", (48, 32), (40, 120, 200))
            frame.paste((250, 20, 20), (n * 16, 0, n * 16 + 16, 32))       # somebody walks past
            paths.append(os.path.join(self.tmp, f"{n}.jpg"))
            frame.save(paths[-1], "MPO", save_all=True, append_images=[Image.new("RGB", (9, 9), "lime")], quality=95)
        plate = self.result(self.call(self.request(paths))[0])
        for place in ((8, 16), (24, 16), (40, 16)):
            self.assertLess(max(abs(a - b) for a, b in zip(plate.getpixel(place), (40, 120, 200))), 12)
        # The two views of a stereo photo have the same size. One of them must not be dropped.
        frame.save(paths[-1], "MPO", save_all=True, append_images=[frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)])
        self.assertIn("one still image", self.call(self.request(paths))[0]["error"]["message"])

    def test_illustrated_example(self):
        folder = os.path.join(ROOT, "docs", "guides", "clean-plate")
        paths = [os.path.join(folder, name + ".png") for name in ("image", "middle", "last")]
        actual = self.result(self.call(self.request(paths))[0])
        with Image.open(os.path.join(folder, "output.png")) as expected:
            self.assertIsNone(ImageChops.difference(actual, expected).getbbox())

    def test_exact_pair_wins_over_nearby_obstruction(self):
        paths = []
        background = (100, 64, 28)
        for i in range(3):
            frame = Image.new("RGB", (3, 1), background)
            frame.putpixel((i, 0), (106, 70, 34))
            paths.append(os.path.join(self.tmp, f"frame{i}.png"))
            frame.save(paths[-1])
        for reply in self.call(self.request(paths), self.request(paths, tolerance=0.5)):
            self.assertEqual(self.result(reply).tobytes(), bytes(background) * 3)

    def test_noise_and_ties(self):
        paths = []
        for i, channel in enumerate(("red", "lime", "blue")):
            frame = Image.new("RGB", (2, 1), channel)
            frame.putpixel((0, 0), ((80, 84, 220)[i],) * 3)
            paths.append(os.path.join(self.tmp, channel + ".png"))
            frame.save(paths[-1])
        smooth, exact = self.call(self.request(paths), self.request(paths, tolerance=0))
        self.assertEqual(self.result(smooth).getpixel((0, 0)), (82, 82, 82))
        result = self.result(exact)
        self.assertEqual(result.getpixel((0, 0)), (84, 84, 84))
        self.assertEqual(result.getpixel((1, 0)), (255, 0, 0))

    def test_keeps_profile_and_print_size_across_strips(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        paths = []
        for i in range(3):
            frame = Image.new("RGB", (800, 400), (50, 80, 90))
            frame.paste("red", (i * 200, 310, i * 200 + 180, 390))
            paths.append(os.path.join(self.tmp, str(i) + ".png"))
            frame.save(paths[-1], icc_profile=profile, dpi=(240, 300))
        result = self.result(self.call(self.request(paths))[0])
        self.assertEqual(result.getextrema(), ((50, 50), (80, 80), (90, 90)))
        self.assertEqual(result.info["icc_profile"], profile)
        self.assertEqual(tuple(round(x) for x in result.info["dpi"]), (240, 300))

    def test_invalid_inputs(self):
        clear = os.path.join(self.tmp, "empty.png")
        Image.new("RGBA", (2, 4)).save(clear)
        small = os.path.join(self.tmp, "small.png")
        Image.new("RGB", (2, 4)).save(small)
        animated = os.path.join(ROOT, "conformance", "fixtures", "image", "anim.gif")
        replies = self.call(self.request([IMG, IMG, clear]), self.request([IMG, small, IMG]),
                            self.request([animated, IMG, IMG]))
        for reply, message in zip(replies, ("Flatten", "same dimensions", "one still image")):
            self.assertIn(message, reply["error"]["message"])


class MockupTests(AdapterTestCase):
    """Designs with known marks, looked for where they belong on the product."""
    QUAD = [(100, 60), (300, 90), (290, 260), (110, 240)]

    def picture(self, name, image, **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        return path

    def mockup(self, photo, design, points, **settings):
        photo, design = (self.picture(f"{name}.png", image) if isinstance(image, Image.Image) else image
                         for name, image in (("photo", photo), ("design", design)))
        return self.call({"method": "invoke", "params": {
            "capability": "image.composite.mockup@1",
            "settings": {"corners": " ".join(f"{x},{y}" for x, y in points), **settings},
            "inputs": {"image": {"path": photo}, "artwork": {"path": design}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def made(self, *args, **settings):
        out = self.mockup(*args, **settings)["result"]["outputs"]["image"]
        with Image.open(out["path"]) as image:
            image.load()
            self.assertEqual(image.size, (out["props"]["width"], out["props"]["height"]))
            return image

    def assertNear(self, found, expected, delta=6):
        for a, b in zip(found, expected):
            self.assertAlmostEqual(a, b, delta=delta, msg=f"{found} is not {expected}")

    def test_the_design_fills_the_marked_corners_and_nothing_else(self):
        photo = Image.new("RGB", (400, 300), (250, 250, 250))
        ImageDraw.Draw(photo).rectangle((0, 280, 400, 300), fill=(9, 80, 120))
        design = Image.new("RGB", (800, 600), (255, 0, 0))
        draw = ImageDraw.Draw(design)
        for box, fill in (((400, 0, 800, 300), "lime"), ((400, 300, 800, 600), "blue"), ((0, 300, 400, 600), "black")):
            draw.rectangle(box, fill=fill)
        shares = [(x / 400, y / 300) for x, y in self.QUAD]
        for points in (self.QUAD, shares):
            out = self.made(photo, design, points, match_light=False)
            for (x, y), (dx, dy), colour in zip(self.QUAD, ((8, 8), (-8, 8), (-8, -8), (8, -8)),
                                                ((255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0))):
                self.assertNear(out.getpixel((x + dx, y + dy)), colour)
            shield = Image.new("L", photo.size, 255)
            ImageDraw.Draw(shield).polygon([(97, 56), (304, 87), (294, 264), (106, 244)], fill=0)
            empty = Image.new("RGB", photo.size)
            self.assertIsNone(ImageChops.difference(Image.composite(out, empty, shield),
                                                    Image.composite(photo, empty, shield)).getbbox())

    def test_on_a_round_product_lines_bend_and_the_sides_are_squeezed(self):
        # a cylinder seen a little from above: x = 200 + 100 sin(angle), and edges sag by 30 in the middle
        half = math.radians(60)
        sides = [200 - 100 * math.sin(half), 200 + 100 * math.sin(half)]
        points = [(sides[0], 60), (200, 90), (sides[1], 60), (sides[1], 240), (200, 270), (sides[0], 240)]
        design = Image.new("RGB", (900, 900), "white")
        draw = ImageDraw.Draw(design)
        draw.line((0, 450, 900, 450), fill="black", width=24)
        draw.line((225, 0, 225, 900), fill="red", width=24)
        photo = Image.new("RGB", (400, 330), "white")
        out = self.made(photo, design, points, wrap=120, match_light=False)
        for angle in (-0.8, 0.0, 0.4, 0.9):
            sag = 30 * (math.cos(angle) - math.cos(half)) / (1 - math.cos(half))
            self.assertLess(out.getpixel((round(200 + 100 * math.sin(angle)), round(150 + sag)))[1], 60, angle)
        self.assertNear(out.getpixel((round(200 - 100 * math.sin(half / 2)), 110)), (255, 0, 0), 40)
        self.assertNear(out.getpixel((round((sides[0] + 200) / 2), 110)), (255, 255, 255), 40)

    def test_the_design_takes_the_shadow_of_a_light_product(self):
        photo = Image.new("RGB", (400, 300), (225, 220, 210))
        ImageDraw.Draw(photo).rectangle((200, 0, 400, 300), fill=(112, 110, 105))
        design = Image.new("RGB", (400, 300), "white")
        out = self.made(photo, design, self.QUAD)
        lit, shaded = out.getpixel((140, 150)), out.getpixel((270, 150))
        self.assertNear(lit, (242, 237, 226), 8)
        self.assertAlmostEqual(shaded[1] / lit[1], 0.5, delta=0.03)
        plain = self.made(photo, design, self.QUAD, match_light=False)
        self.assertEqual(plain.getpixel((140, 150)), plain.getpixel((270, 150)))
        self.assertLess(self.made(photo, design, self.QUAD, brightness=0.5).getpixel((140, 150))[1], lit[1] - 40)

    def test_ink_stays_bright_and_neutral_on_a_dark_or_coloured_product(self):
        for product in ((0, 0, 0), (25, 25, 28), (190, 20, 25)):
            photo = Image.new("RGB", (400, 300), (240, 240, 240))
            ImageDraw.Draw(photo).rectangle((60, 30, 340, 290), fill=product)
            seen = self.made(photo, Image.new("RGB", (40, 30), "white"), self.QUAD).getpixel((200, 160))
            self.assertGreater(min(seen), 190, product)
            self.assertLess(max(seen) - min(seen), 12, product)

    def test_transparency_of_the_design_and_of_the_photo(self):
        photo = Image.new("RGBA", (400, 300), (200, 200, 200, 255))
        ImageDraw.Draw(photo).rectangle((0, 0, 400, 120), fill=(0, 0, 0, 0))
        design = Image.new("RGBA", (400, 300), (255, 0, 255, 0))
        ImageDraw.Draw(design).rectangle((0, 0, 200, 300), fill=(0, 0, 255, 255))
        out = self.made(photo, design, self.QUAD)
        self.assertEqual(out.getpixel((200, 100))[3], 0)
        self.assertEqual(out.getpixel((260, 180)), (200, 200, 200, 255))
        self.assertGreater(out.getpixel((150, 180))[2], out.getpixel((150, 180))[0] + 100)
        for x in range(180, 230):                               # the hidden magenta must not colour the edge
            r, g, _, _ = out.getpixel((x, 180))
            self.assertLess(r - g, 6)

    def test_the_photo_keeps_its_profile_and_the_design_its_colours(self):
        # a profile with red and green swapped makes a mistake easy to see
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        swapped = srgb.replace(b"rXYZ", b"temp").replace(b"gXYZ", b"rXYZ").replace(b"temp", b"gXYZ")
        photo = self.picture("tagged.png", Image.new("RGB", (400, 300), "white"), icc_profile=swapped)
        out = self.made(photo, Image.new("RGB", (40, 30), (255, 0, 0)), self.QUAD, match_light=False)
        self.assertEqual(out.info["icc_profile"], swapped)
        self.assertNear(out.getpixel((200, 160)), (0, 255, 0), 12)

    def test_leading_decimal_corners_match_pixel_positions(self):
        photo, design = Image.new("RGB", (400, 300), "white"), Image.new("RGB", (40, 30), "red")
        corners = ".25,.25 +.75,.25 .75,.75 .25,.75"
        actual = self.made(photo, design, [], corners=corners, match_light=False)
        expected = self.made(photo, design, [(100, 75), (300, 75), (300, 225), (100, 225)], match_light=False)
        self.assertIsNone(ImageChops.difference(actual, expected).getbbox())

    def test_bad_coordinate_text_is_rejected(self):
        photo, design = Image.new("RGB", (400, 300), "white"), Image.new("RGB", (40, 30), "red")
        for first in ("100px,75", "100,,75", "100,75!", "--100,75", "100..0,75"):
            with self.subTest(first=first):
                reply = self.mockup(photo, design, [], corners=first + " 300,75 300,225 100,225")
                self.assertIn("corners", reply["error"]["message"])

    def test_wrong_corners_are_explained(self):
        photo, design = Image.new("RGB", (400, 300), "white"), Image.new("RGB", (40, 30), "red")
        a, b, c, d = self.QUAD
        for points, reason in (([a, b, c], "4 points"), ([a, d, c, b], "clockwise"), ([a, a, a, a], "clockwise"),
                               ([(500, 10), (600, 10), (600, 90), (500, 90)], "outside"),
                               ([(9, 9), (12, 9), (12, 12), (9, 12)], "too small"),
                               ([a, (200, 250), b, c, (200, 250), d], "middle points")):
            with self.subTest(points=points):
                self.assertIn(reason, self.mockup(photo, design, points)["error"]["message"])


class ColorMatchTests(AdapterTestCase):
    """A street at noon, and an evening picture of something else."""

    def setUp(self):
        super().setUp()
        self.noon = self.picture("noon.png", (120, 140, 160), (30, 28, 34), (320, 200))
        self.evening = self.picture("evening.png", (190, 110, 60), (40, 30, 18), (150, 220))

    def picture(self, name, middle, spread, size, mode="RGB", **options):
        import numpy as np
        random = np.random.default_rng(len(name))
        light = random.normal(0, 1, (size[1], size[0], 1)) * 0.8 + random.normal(0, 1, (size[1], size[0], 3)) * 0.6
        image = Image.fromarray(np.clip(np.array(middle) + light * spread, 0, 255).astype(np.uint8))
        path = os.path.join(self.tmp, name)
        image.convert(mode).save(path, **options)
        return path

    def match(self, path, reference, **settings):
        reply = self.call({"method": "invoke", "params": {
            "capability": "image.color.match@1", "settings": settings, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"image": {"path": path}, "reference": {"path": reference}}}})[0]
        return reply["result"]["outputs"]["image"] if "result" in reply else reply["error"]["message"]

    def look(self, path):
        stat = ImageStat.Stat(Image.open(path).convert("RGB"))
        return stat.mean + stat.stddev

    def test_both_methods_take_over_colour_and_contrast(self):
        wanted = self.look(self.evening)
        self.assertGreater(max(abs(a - b) for a, b in zip(self.look(self.noon), wanted)), 60)
        for method in ("balanced", "exact"):
            with self.subTest(method=method):
                made = self.match(self.noon, self.evening, method=method)
                self.assertEqual((made["props"]["width"], made["props"]["height"]), (320, 200))
                self.assertLess(max(abs(a - b) for a, b in zip(self.look(made["path"]), wanted)), 5)
                self.assertGreater(made["props"]["difference_before"], 20)
                self.assertLess(made["props"]["difference_after"], 2)

    def test_strength_and_brightness(self):
        same = self.match(self.noon, self.evening, strength=0)["path"]
        self.assertLessEqual(max(high for _, high in ImageChops.difference(Image.open(same), Image.open(self.noon)).getextrema()), 1)
        half = self.look(self.match(self.noon, self.evening, strength=0.5)["path"])
        self.assertTrue(self.look(self.noon)[0] + 20 < half[0] < self.look(self.evening)[0] - 20)
        dark = self.picture("dark.png", (60, 30, 15), (12, 9, 6), (100, 100))
        gray = lambda path: ImageStat.Stat(Image.open(path).convert("L")).mean[0]
        self.assertLess(gray(self.match(self.noon, dark)["path"]), 60)
        self.assertAlmostEqual(gray(self.match(self.noon, dark, keep_brightness=True)["path"]), gray(self.noon), delta=8)

    def test_hidden_colours_do_not_sway_the_match(self):
        cutout = Image.open(self.evening).convert("RGBA")
        cutout.paste((0, 255, 0, 0), (0, 0, 150, 110))
        path = os.path.join(self.tmp, "cutout.png")
        cutout.save(path)
        made = self.look(self.match(self.noon, path)["path"])
        self.assertLess(max(abs(a - b) for a, b in zip(made, self.look(self.evening))), 6)
        swapped = Image.open(self.match(path, self.noon)["path"])
        self.assertEqual((swapped.mode, swapped.getchannel("A").getextrema()), ("RGBA", (0, 255)))
        empty = os.path.join(self.tmp, "empty.png")
        Image.new("RGBA", (20, 20)).save(empty)
        self.assertIn("completely transparent", self.match(self.noon, empty))

    def test_a_plain_photo_does_not_turn_into_loud_noise(self):
        plain = self.picture("plain.png", (128, 128, 128), (1.2, 1.2, 1.2), (120, 120))
        self.assertLess(max(self.look(self.match(plain, self.evening)["path"])[3:]), 12)

    def test_single_pixel_and_single_visible_pixel_are_valid_references(self):
        dot = os.path.join(self.tmp, "dot.png")
        Image.new("RGB", (1, 1), (182, 121, 13)).save(dot)
        cutout = Image.new("RGBA", (7, 5), (21, 13, 216, 0))
        cutout.putpixel((1, 2), (182, 121, 13, 255))
        path = os.path.join(self.tmp, "dot-alpha.png")
        cutout.save(path)
        for source, reference in [(dot, path), (path, dot), (self.noon, dot), (dot, self.evening)]:
            with self.subTest(source=source, reference=reference):
                result = self.match(source, reference)
                self.assertIsInstance(result, dict)
                self.assertLess(result["props"]["difference_after"], 1)

    def test_the_colour_profile_stays(self):
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        tagged = self.picture("tagged.png", (120, 140, 160), (30, 28, 34), (60, 40), icc_profile=icc)
        self.assertEqual(Image.open(self.match(tagged, self.evening)["path"]).info["icc_profile"], icc)


class DeblurTests(AdapterTestCase):
    """A sharp scene that is blurred by a known lens or motion, and has to come back."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        sys.path.insert(0, os.path.dirname(ADAPTER))
        import deblur
        cls.np, cls.module, cls.spot = np, deblur, staticmethod(deblur._spot)
        random = np.random.default_rng(6)
        cls.scene = np.full((110, 150, 3), 0.5)
        for _ in range(70):
            y, x, h, w = random.integers(0, 100), random.integers(0, 140), random.integers(4, 30), random.integers(4, 30)
            cls.scene[y:y + h, x:x + w] = random.uniform(0.1, 0.9, 3)

    def blurred(self, kind, size, angle=0, noise=0.0):
        """Blurred as light is, and saved as a photo."""
        from scipy import ndimage
        np, light = self.np, self.scene ** 2.2
        spread = np.dstack([ndimage.convolve(light[..., c], self.spot(kind, size, angle), mode="reflect") for c in range(3)]) ** (1 / 2.2)
        spread += np.random.default_rng(2).normal(0, noise, spread.shape) if noise else 0
        path = os.path.join(self.tmp, f"{kind}{size}{angle}.png")
        Image.fromarray(np.rint(np.clip(spread, 0, 1) * 255).astype(np.uint8)).save(path)
        return path

    def off(self, path):
        return float(self.np.sqrt(self.np.mean((self.np.asarray(Image.open(path).convert("RGB")) / 255 - self.scene) ** 2)))

    def restored(self, path, **settings):
        reply = self.invoke("image.restore.deblur@1", settings, path)
        return reply["result"]["outputs"]["image"]["path"] if "result" in reply else reply["error"]["message"]

    def direct(self, path, **settings):
        """Without starting the tool for every case."""
        result = self.module.sharpen(self.np.asarray(Image.open(path).convert("RGB")) / 255, settings)
        out = os.path.join(self.tmp, "direct%d.png" % len(os.listdir(self.tmp)))
        Image.fromarray(self.np.rint(result * 255).astype("uint8")).save(out)
        return out

    def test_focus_and_motion_come_back(self):
        for kind, size, angle in (("focus", 2.5, 0), ("focus", 4, 0), ("motion", 9, 0), ("motion", 9, 35), ("motion", 8, 90)):
            with self.subTest(kind=kind, size=size, angle=angle):
                path = self.blurred(kind, size, angle)
                self.assertLess(self.off(self.direct(path, kind=kind, size=size, angle=angle)), self.off(path) * 0.7)
        made = self.restored(path, kind=kind, size=size, angle=angle)
        self.assertLess(self.off(made), self.off(path) * 0.7)
        self.assertEqual(Image.open(made).size, (150, 110))

    def test_the_direction_matters(self):
        path = self.blurred("motion", 9, 35)
        right, wrong = (self.off(self.direct(path, kind="motion", size=9, angle=angle)) for angle in (35, -35))
        self.assertLess(right, wrong * 0.75)

    def test_grain_is_not_blown_up(self):
        path = self.blurred("focus", 2.5, noise=0.012)
        rough, calm = (self.direct(path, size=2.5, grain=grain) for grain in (0, 1.5))
        self.assertLess(self.off(calm), self.off(rough))
        self.assertLess(self.off(calm), self.off(path))
        flat = os.path.join(self.tmp, "flat.png")
        Image.new("RGB", (60, 50), (120, 80, 200)).save(flat)
        colours = Image.open(self.restored(flat)).convert("RGB").getextrema()
        self.assertTrue(all(high - low <= 2 and abs(low - value) <= 1 for (low, high), value in zip(colours, (120, 80, 200))), colours)

    def test_edges_transparency_and_sizes_that_do_not_fit(self):
        path = self.blurred("focus", 4)
        made = self.np.asarray(Image.open(self.restored(path, size=4)).convert("RGB")) / 255
        rim = self.np.s_[:6]
        before = self.np.asarray(Image.open(path)) / 255
        self.assertLess(self.np.abs(made[rim] - self.scene[rim]).mean(), self.np.abs(before[rim] - self.scene[rim]).mean() * 1.05)
        clear = Image.open(path).convert("RGBA")
        clear.putalpha(Image.linear_gradient("L").resize(clear.size))
        clear.save(path)
        out = Image.open(self.restored(path, size=2))
        self.assertEqual(out.getchannel("A").tobytes(), clear.getchannel("A").tobytes())
        self.assertIn("too large for a picture of 150 x 110", self.restored(path, size=50))


class StraightenTests(AdapterTestCase):
    """Scenes with a horizon, walls or lines of text, turned by a known amount, have to come back level."""

    @classmethod
    def setUpClass(cls):
        import random
        import numpy as np
        sys.path.insert(0, os.path.dirname(ADAPTER))
        import straighten
        cls.np, cls.module = np, straighten
        dice = random.Random(4)
        sea = Image.new("RGB", (720, 480), (150, 190, 235))
        pen = ImageDraw.Draw(sea)
        pen.rectangle([0, 270, 720, 480], fill=(25, 75, 115))
        for _ in range(30):                                  # clouds and glints: nothing in them is straight
            x, y, r = dice.randrange(720), dice.randrange(210), dice.randrange(12, 50)
            pen.ellipse([x - r, y - r // 2, x + r, y + r // 2], fill=(240, 240, 245))
        for _ in range(200):
            x, y = dice.randrange(720), dice.randrange(285, 480)
            pen.line([(x, y), (x + dice.randrange(4, 12), y + dice.randrange(-1, 2))], fill=(90, 130, 170))
        house = Image.new("RGB", (560, 700), (150, 190, 230))
        pen = ImageDraw.Draw(house)
        pen.rectangle([100, 90, 460, 700], fill=(170, 150, 130))
        for row in range(6):
            for column in range(4):
                pen.rectangle([130 + column * 80, 120 + row * 95, 175 + column * 80, 185 + row * 95], fill=(40, 50, 70))
        page = Image.new("RGB", (600, 780), (250, 248, 240))
        pen = ImageDraw.Draw(page)
        for line in range(28):
            x = 60
            while x < 500:
                word = dice.randrange(15, 70)
                for letter in range(x, min(x + word, 540), 7):
                    pen.rectangle([letter, 62 + line * 24 + dice.randrange(4), letter + 4, 72 + line * 24], fill=(30, 30, 30))
                x += word + 10
        rings = Image.new("RGB", (500, 380), (200, 200, 200))
        pen = ImageDraw.Draw(rings)
        for _ in range(30):
            x, y, r = dice.randrange(500), dice.randrange(380), dice.randrange(10, 70)
            pen.ellipse([x - r, y - r, x + r, y + r], outline=(20, 20, 20), width=3)
        cls.scenes = {"sea": sea, "house": house, "page": page, "rings": rings}

    def leaning(self, name, degrees, **save):
        """The scene turned counter-clockwise, cut inside its corners so that no border gives the turn away."""
        scene = self.scenes[name]
        wide, high = self.module._inner(*scene.size, degrees)
        left, top = (scene.width - wide) // 2, (scene.height - high) // 2
        path = os.path.join(self.tmp, f"{name}{degrees}.png")
        scene.rotate(degrees, Image.Resampling.BICUBIC).crop((left + 2, top + 2, left + wide - 2, top + high - 2)).save(path, **save)
        return path

    def lean(self, path, limit=45, lines="both"):
        return self.module.lean(self.np.asarray(Image.open(path).convert("L")) / 255, limit, lines)

    def made(self, path, **settings):
        return self.invoke("image.geometry.straighten@1", settings, path)["result"]["outputs"]["image"]

    def test_the_lean_is_measured(self):
        for name, degrees in (("sea", 0), ("sea", 0.7), ("sea", -9.4), ("house", 2.3), ("house", -14), ("house", 31),
                              ("page", -0.7), ("page", 5), ("page", -22)):
            with self.subTest(scene=name, degrees=degrees):
                # A scene turned counter-clockwise leans by the same amount the other way.
                self.assertAlmostEqual(self.lean(self.leaning(name, degrees)), -degrees, delta=0.15)

    def test_a_crooked_picture_comes_back_level(self):
        for name, degrees in (("sea", 6.5), ("house", -4)):
            with self.subTest(scene=name):
                path = self.leaning(name, degrees)
                out = self.made(path)
                self.assertAlmostEqual(out["props"]["turned"], -degrees, delta=0.15)
                self.assertTrue(out["props"]["lines_found"])
                self.assertNotIn("warnings", out["props"])
                self.assertAlmostEqual(self.lean(out["path"]), 0, delta=0.15)
                # Turned back, it is the middle of the scene again.
                level = Image.open(out["path"])
                scene = self.scenes[name]
                left, top = (scene.width - level.width) // 2, (scene.height - level.height) // 2
                middle = scene.crop((left, top, left + level.width, top + level.height))
                off = ImageStat.Stat(ImageChops.difference(level.convert("RGB"), middle)).mean
                before = ImageStat.Stat(ImageChops.difference(Image.open(path).resize(level.size), middle)).mean
                self.assertLess(max(off), 6)
                self.assertLess(max(off), max(before) / 3)

    def test_what_happens_to_the_corners(self):
        path = self.leaning("house", -4)
        size = Image.open(path).size
        cut, mirrored, clear = (Image.open(self.made(path, corners=corners)["path"]) for corners in ("crop", "mirror", "transparent"))
        self.assertEqual(cut.size, self.module._inner(*size, 4))
        self.assertAlmostEqual(cut.width / cut.height, size[0] / size[1], delta=0.01)
        self.assertEqual((cut.mode, mirrored.mode, mirrored.size), ("RGB", "RGB", size))
        for picture in (cut, mirrored):                      # sky in every corner, nothing dark mixed in
            for x, y in ((0, 0), (picture.width - 1, 0), (0, picture.height - 1)):
                self.assertTrue(all(abs(got - sky) <= 3 for got, sky in zip(picture.getpixel((x, y)), (150, 190, 230))), (x, y))
        self.assertEqual(clear.mode, "RGBA")
        self.assertGreater(clear.width, size[0])
        self.assertGreater(clear.height, size[1])
        opacity = clear.getchannel("A")
        self.assertEqual([opacity.getpixel(at) for at in ((0, 0), (clear.width - 1, 0), (clear.width // 2, clear.height // 2))], [0, 0, 255])

    def test_a_picture_without_lines_stays_as_it_is(self):
        noise = os.path.join(self.tmp, "noise.png")
        Image.effect_noise((400, 300), 60).convert("RGB").save(noise)
        rings = os.path.join(self.tmp, "rings.png")
        self.scenes["rings"].save(rings)
        tiny = os.path.join(self.tmp, "tiny.png")
        Image.new("RGB", (3, 2), (10, 200, 90)).save(tiny)
        for path in (noise, rings, tiny):
            with self.subTest(path=os.path.basename(path)):
                out = self.made(path)
                self.assertEqual((out["props"]["turned"], out["props"]["lines_found"]), (0, False))
                self.assertIn("left as it is", out["props"]["warnings"][0])
                self.assertEqual(Image.open(out["path"]).tobytes(), Image.open(path).tobytes())

    def test_a_lean_beyond_the_limit_is_part_of_the_picture(self):
        path = self.leaning("house", 20)
        self.assertIsNone(self.lean(path, limit=10))
        self.assertAlmostEqual(self.lean(path, limit=25), -20, delta=0.15)
        self.assertAlmostEqual(self.lean(path, limit=20), -20, delta=0.15)
        kept = self.made(path, max_tilt=10)
        self.assertEqual((kept["props"]["turned"], Image.open(kept["path"]).size), (0, Image.open(path).size))

    def test_level_and_upright_lines_can_be_chosen(self):
        # A fence seen from the side: the rails run down to the right, the posts stand straight.
        fence = Image.new("RGB", (640, 420), (190, 205, 190))
        pen = ImageDraw.Draw(fence)
        for y in (90, 180, 270):
            pen.polygon([(0, y), (640, y + 45), (640, y + 57), (0, y + 12)], fill=(90, 60, 40))
        for x in range(50, 640, 110):
            pen.rectangle([x, 40, x + 14, 400], fill=(70, 45, 30))
        path = os.path.join(self.tmp, "fence.png")
        fence.save(path)
        slope = math.degrees(math.atan(45 / 640))
        self.assertAlmostEqual(self.lean(path, lines="level"), slope, delta=0.15)
        self.assertAlmostEqual(self.lean(path, lines="upright"), 0, delta=0.15)
        self.assertAlmostEqual(self.made(path, lines="level")["props"]["turned"], slope, delta=0.15)
        self.assertEqual(self.made(path, lines="upright")["props"]["turned"], 0)

    def test_transparency_profile_and_print_size_stay(self):
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        path = self.leaning("house", 5, icc_profile=icc, dpi=(300, 300))
        cutout = Image.open(path).convert("RGBA")
        cutout.putalpha(Image.linear_gradient("L").resize(cutout.size))
        cutout.save(path, icc_profile=icc, dpi=(300, 300))
        out = Image.open(self.made(path, corners="mirror")["path"])
        self.assertEqual((out.mode, out.size, out.info["icc_profile"]), ("RGBA", cutout.size, icc))
        self.assertAlmostEqual(out.info["dpi"][0], 300, delta=0.01)
        low, high = out.getchannel("A").getextrema()
        self.assertLess(low, 20)
        self.assertGreater(high, 235)
        # The hidden colour of clear pixels never shows: the sky stays sky where it is nearly transparent.
        self.assertTrue(all(abs(got - sky) <= 3 for got, sky in zip(out.getpixel((5, 5))[:3], (150, 190, 230))))


class SurfaceMapTests(AdapterTestCase):
    """Shapes whose slopes are known, painted as height."""

    def maps(self, gray, name="texture.png", **settings):
        import numpy as np
        path = os.path.join(self.tmp, name)
        Image.fromarray(np.clip(np.asarray(gray) * 255, 0, 255).astype(np.uint8)).save(path)
        reply = self.invoke("material.texture.maps@1", settings, path)
        if "error" in reply:
            return reply["error"]["message"]
        return {name: np.asarray(Image.open(out["path"])) for name, out in reply["result"]["outputs"].items()}

    @staticmethod
    def dome(size=256):
        import numpy as np
        y, x = np.mgrid[:size, :size] / (size - 1) * 2 - 1
        return np.exp(-(x * x + y * y) * 6) * 0.8 + 0.1

    def test_a_dome_faces_outwards_on_every_side(self):
        made = self.maps(self.dome(), strength=4)
        normal, middle = made["normal"].astype(int), 128
        self.assertEqual(normal.shape, (256, 256, 3))
        self.assertGreater(made["height"].max(), 60000)            # 16 bits
        self.assertGreater(normal[middle, 170, 0], 140)       # the right side faces right
        self.assertLess(normal[middle, 86, 0], 115)
        self.assertGreater(normal[86, middle, 1], 140)        # the upper side faces up
        self.assertLess(normal[170, middle, 1], 115)
        self.assertTrue((abs(normal[middle, middle] - (128, 128, 255)) <= 3).all())
        length = ((normal / 127.5 - 1) ** 2).sum(axis=2) ** 0.5
        self.assertLess(abs(length - 1).max(), 0.02)

    def test_invert_strength_and_the_other_direction_of_green(self):
        plain, dent = self.maps(self.dome(), strength=4)["normal"].astype(int), self.maps(self.dome(), strength=4, invert=True)["normal"].astype(int)
        self.assertLess(abs(plain[..., :2] + dent[..., :2] - 255).max(), 3)
        unreal = self.maps(self.dome(), strength=4, green="down")["normal"].astype(int)
        self.assertLess(abs(plain[..., 1] + unreal[..., 1] - 255).max(), 2)
        self.assertTrue((plain[..., 0] == unreal[..., 0]).all())
        deep = self.maps(self.dome(), strength=10)["normal"].astype(int)
        self.assertGreater(deep[128, 170, 0], plain[128, 170, 0] + 15)

    def test_a_larger_photo_of_the_same_texture_looks_the_same(self):
        small, large = self.maps(self.dome(128), smooth=0)["normal"], self.maps(self.dome(512), smooth=0)["normal"]
        for at in ((32, 64), (64, 90), (80, 50)):
            one, two = small[at].astype(int), large[at[0] * 4 + 2, at[1] * 4 + 2].astype(int)
            self.assertLess(abs(one - two).max(), 8, at)

    def test_a_tileable_texture_keeps_edges_that_fit(self):
        import numpy as np
        y, x = np.mgrid[:128, :128] / 128 * 2 * np.pi
        waves = 0.5 + 0.3 * np.sin(3 * x + 1) * np.cos(2 * y + 0.5)
        moved = np.roll(waves, (40, 57), axis=(0, 1))
        first, second = self.maps(waves), self.maps(moved)
        for name in ("normal", "height", "occlusion"):
            shifted = np.roll(first[name], (40, 57), axis=(0, 1)).astype(int)
            limit = 300 if name == "height" else 2
            self.assertLessEqual(abs(shifted - second[name].astype(int)).max(), limit, name)

    def test_cracks_are_shaded_and_a_plain_picture_is_refused(self):
        import numpy as np
        stones = np.full((256, 256), 0.7)
        stones[:, 120:130] = stones[60:70] = 0.2
        shade = self.maps(stones)["occlusion"].astype(int)
        self.assertLess(shade[200, 125], shade[200, 40] - 60)
        self.assertGreater(shade[200, 40], 240)
        self.assertIn("one even brightness", self.maps(np.full((64, 64), 0.5)))
        lit = np.linspace(0.2, 0.8, 256)[None].repeat(256, 0)      # light from one side is not a ramp
        rough = lit + np.random.default_rng(1).normal(0, 0.05, (256, 256))
        height = self.maps(rough, tileable=False)["height"].astype(float)
        self.assertLess(abs(height[:, 64:96].mean() - height[:, 160:192].mean()), 0.06 * 65535)


class PaintByNumbers(AdapterTestCase):
    CAP = "image.convert.paint-by-numbers@1"

    def draw(self, picture, name="photo.png", save=None, **settings):
        path = os.path.join(self.tmp, name)
        picture.save(path, **(save or {}))
        made = self.invoke(self.CAP, settings, path)["result"]["outputs"]["vector"]
        with open(made["path"], encoding="utf-8") as f:
            svg = f.read()
        return svg, made["props"], {group.get("id"): group for group in ElementTree.fromstring(svg)}

    @staticmethod
    def flag():
        """Red on the left, blue on the right, and a yellow spot across the middle."""
        picture = Image.new("RGB", (300, 200), (200, 30, 30))
        pen = ImageDraw.Draw(picture)
        pen.rectangle((150, 0, 300, 200), fill=(30, 40, 180))
        pen.ellipse((110, 60, 190, 140), fill=(250, 220, 60))
        return picture

    @staticmethod
    def points(path):
        """The corners and curve ends of a path, as (x, y)."""
        numbers = [float(n) for n in re.findall(r"-?[\d.]+", path)]
        return list(zip(numbers[::2], numbers[1::2]))

    def middle(self, path):
        across, down = zip(*self.points(path))
        return (min(across) + max(across)) / 2, (min(down) + max(down)) / 2

    def same_drawing(self, one, other):
        """Whether two paths show the same signs, whatever their place and size."""
        if [piece.count("L") for piece in one.split("M")] != [piece.count("L") for piece in other.split("M")]:
            return False
        scaled = []
        for points in (self.points(one), self.points(other)):
            left, top = (min(values) for values in zip(*points))
            height = max(y for _, y in points) - top
            scaled.append([((x - left) / height, (y - top) / height) for x, y in points])
        return all(math.dist(a, b) < 0.03 for a, b in zip(*scaled))

    def test_every_area_gets_the_number_of_its_paint(self):
        svg, props, groups = self.draw(self.flag())
        self.assertEqual(props, {"colors": 3, "areas": 3})
        boxes = [box.get("fill") for box in groups["key"] if box.tag.endswith("rect")]
        self.assertEqual(len(boxes), 3)
        wanted = [(250, 220, 60), (200, 30, 30), (30, 40, 180)]        # the lightest first
        for box, colour in zip(boxes, wanted):
            found = [int(box[n:n + 2], 16) for n in (1, 3, 5)]
            self.assertLess(max(abs(a - b) for a, b in zip(found, colour)), 12, box)
        self.assertNotIn("<text", svg)          # needs no font to print the same everywhere

        # In the key each number is written first, then "#" and the six signs of the code.
        keys = [path.get("d") for path in groups["key"] if path.tag.endswith("path")]
        digits = ["M" + key.split("M")[1] for key in keys]
        numbers = [number.get("d") for number in groups["numbers"]]
        self.assertEqual(len(numbers), 3)
        for number in numbers:
            x, y = (value * 300 / 200 for value in self.middle(number))      # from millimetres to the picture
            shown = [n for n, digit in enumerate(digits, 1) if self.same_drawing(digit, number)]
            self.assertEqual(shown, [1 if math.dist((x, y), (150, 100)) < 40 else 2 if x < 150 else 3], (x, y))

    def test_the_key_tells_the_code_of_each_paint(self):
        """The strokes of 0 to F are read back from the key of a page with every one of them."""
        colours = ["#012345", "#6789AB", "#CDEF01"]
        picture = Image.new("RGB", (300, 100))
        for n, colour in enumerate(colours):
            picture.paste(colour, (n * 100, 0, n * 100 + 100, 100))
        _, _, groups = self.draw(picture)
        boxes = [box.get("fill") for box in groups["key"] if box.tag.endswith("rect")]
        written = [path.get("d") for path in groups["key"] if path.tag.endswith("path")]
        sys.path.insert(0, os.path.dirname(ADAPTER))
        import paint_by_numbers
        self.assertEqual({sign for box in boxes for sign in box}, set("#0123456789ABCDEF"))
        for n, (box, path) in enumerate(zip(boxes, written), 1):
            number, code = (paint_by_numbers._write(text, 0, 0, 6) for text in (str(n), box))
            cut = number.count("M") + 1
            pieces = path.split("M")
            self.assertTrue(self.same_drawing("M".join(pieces[:cut]), number), n)
            self.assertTrue(self.same_drawing("M" + "M".join(pieces[cut:]), code), box)

    def test_a_border_is_drawn_once(self):
        """Three borders meet the edge or each other in four places: 4 pieces inside and the frame, cut at its corners."""
        _, _, groups = self.draw(self.flag())
        self.assertEqual(groups["lines"][0].get("d").count("M"), 4 + 6)

    def test_small_things_join_their_surroundings_unless_asked_for(self):
        picture = self.flag()
        ImageDraw.Draw(picture).ellipse((30, 30, 34, 34), fill=(255, 255, 255))       # 3 mm on a page of 200 mm
        self.assertEqual(self.draw(picture, smallest_area=8)[1]["areas"], 3)
        self.assertEqual(self.draw(picture, smallest_area=2)[1]["areas"], 4)

    def test_finished_shows_the_paints_without_lines_and_numbers(self):
        _, props, groups = self.draw(self.flag(), show="finished", key=False)
        self.assertEqual(set(groups) - {None}, {"areas"})
        self.assertEqual(len(groups["areas"]), props["areas"])
        boxes = {}
        for area in groups["areas"]:
            self.assertTrue(area.get("d").endswith("Z"))
            across, down = zip(*self.points(area.get("d")))
            boxes[area.get("fill")[1] + area.get("fill")[5]] = [round(v) for v in (min(across), min(down), max(across), max(down))]
        # red: C81E1E, blue: 1E28B4, yellow: FADC3C, each with the box it fills
        found = {name[0]: box for name, box in boxes.items()}
        self.assertEqual(set(found), {"C", "1", "F"})
        for name, wanted in {"C": (0, 0, 100, 133), "1": (100, 0, 200, 133), "F": (73, 40, 127, 93)}.items():
            self.assertLess(max(abs(a - b) for a, b in zip(found[name], wanted)), 2, (name, found[name]))

    def test_borders_flow(self):
        """The spot is a circle. Steps between pixels would make its outline a quarter longer."""
        _, _, groups = self.draw(self.flag(), show="finished")
        spot = next(area for area in groups["areas"] if area.get("fill").startswith("#F"))
        points = self.points(spot.get("d"))
        away = [math.dist(point, (100, 66.67)) for point in points]
        self.assertLess(max(away) - min(away), 1.5)
        self.assertGreater(len(points), 12)

    def test_a_part_behind_a_narrow_neck_has_its_own_number(self):
        picture = Image.new("RGB", (400, 200), "white")
        pen = ImageDraw.Draw(picture)
        pen.ellipse((40, 40, 160, 160), fill="navy")
        pen.ellipse((240, 40, 360, 160), fill="navy")
        pen.rectangle((150, 98, 250, 102), fill="navy")
        _, props, groups = self.draw(picture, smallest_area=8)
        dark = [n for n in groups["numbers"] if 45 < self.middle(n.get("d"))[1] < 55]
        self.assertEqual(sorted(round(self.middle(n.get("d"))[0], -1) for n in dark), [50, 150])

    def test_wide_colours_become_screen_colours(self):
        """The same bytes mean another colour in another profile: here red and green have changed places."""
        icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        for n in range(int.from_bytes(icc[128:132], "big")):
            at = 132 + 12 * n
            swap = {b"rXYZ": b"gXYZ", b"gXYZ": b"rXYZ"}.get(bytes(icc[at:at + 4]))
            if swap:
                icc[at:at + 4] = swap
        for name, profile, wanted in (("swapped", bytes(icc), "#00"), ("damaged", b"RGB " * 9, "#FF")):
            with self.subTest(name):
                _, _, groups = self.draw(Image.new("RGB", (60, 60), (255, 0, 0)), save={"icc_profile": profile})
                self.assertEqual(groups["key"][0].get("fill")[:3], wanted)

    def test_the_number_of_paints_is_a_limit_and_no_two_look_the_same(self):
        fade = Image.linear_gradient("L").resize((240, 160))
        for most in (2, 5, 60):
            with self.subTest(most=most):
                svg, props, groups = self.draw(fade, colors=most)
                self.assertLessEqual(props["colors"], most)
                paints = [box.get("fill") for box in groups["key"] if box.tag.endswith("rect")]
                self.assertEqual(len(set(paints)), props["colors"])
                shades = [int(paint[1:3], 16) for paint in paints]
                self.assertTrue(all(a - b > 5 for a, b in zip(shades, shades[1:])), shades)

    def test_the_page_is_as_large_as_asked_and_upright(self):
        turned = Image.Exif()
        turned[ExifTags.Base.Orientation] = 6
        svg, _, _ = self.draw(self.flag(), "photo.jpg", {"exif": turned}, size=300, key=False)
        width, height = (float(value) for value in re.findall(r'(?:width|height)="([\d.]+)mm"', svg))
        self.assertAlmostEqual(height, 300, delta=1)
        self.assertAlmostEqual(width, 200, delta=1)

    def test_transparent_parts_are_white_paper(self):
        picture = Image.new("RGBA", (200, 200), (255, 0, 0, 0))
        ImageDraw.Draw(picture).rectangle((50, 50, 150, 150), fill=(0, 90, 200, 255))
        _, props, groups = self.draw(picture)
        self.assertEqual(props["areas"], 2)
        self.assertEqual(groups["key"][0].get("fill"), "#FFFFFF")

    def test_the_page_fits_on_a4_and_us_letter(self):
        for shape in ((300, 400), (400, 300), (300, 300), (225, 400), (80, 400)):
            with self.subTest(shape):
                noise = Image.effect_noise((12, 12), 120).resize(shape, Image.Resampling.NEAREST)
                svg, _, _ = self.draw(ImageOps.colorize(noise, "navy", "yellow", "red"))
                short, long = sorted(float(value) for value in re.findall(r'(?:width|height)="([\d.]+)mm"', svg)[:2])
                self.assertLessEqual(short, 202)
                self.assertLessEqual(long, 270)

    def test_odd_pictures(self):
        noise = Image.effect_noise((120, 90), 90)
        for name, picture in {"one pixel": Image.new("RGB", (1, 1), "red"), "a thread": noise.resize((400, 1)),
                              "plain": Image.new("L", (90, 60), 128), "noise": noise}.items():
            with self.subTest(name):
                svg, props, groups = self.draw(picture, smallest_area=3)
                self.assertGreaterEqual(len(groups["numbers"]), props["areas"])
                self.assertNotIn("nan", svg)

    def test_the_same_photo_gives_the_same_page(self):
        with Image.open(IMG) as picture:
            self.assertEqual(self.draw(picture)[0], self.draw(picture)[0])


class LocalContrastTests(AdapterTestCase):
    """Faint squares under uneven light. A curve for the whole picture cannot bring them out everywhere."""
    CAP = "image.adjust.local-contrast@1"

    @staticmethod
    def shaded():
        """Squares of 12 pixels that differ by 6 gray levels, on light that grows from left to right."""
        y, x = np.mgrid[:240, :480]
        return np.rint(25 + 200 * x / 479 + 6 * ((x // 12 + y // 12) % 2)).astype(np.uint8)

    @staticmethod
    def detail(gray):
        """How much neighbouring squares differ in the dark, middle and light third, without the slope of the light."""
        cells = np.asarray(gray, float).reshape(20, 12, 40, 12)[:, 2:-2, :, 2:-2].mean((1, 3))
        steps = np.abs(cells[:, 1:-1] - (cells[:, :-2] + cells[:, 2:]) / 2)[2:-2]
        return [float(steps[:, at:at + 12].mean()) for at in (0, 13, 26)]

    def save(self, pixels, name="flat.png", **options):
        path = os.path.join(self.tmp, name)
        Image.fromarray(np.asarray(pixels, np.uint8)).save(path, **options)
        return path

    def adjusted(self, path, **settings):
        reply = self.invoke(self.CAP, settings, path)
        self.assertIn("result", reply, reply.get("error", {}).get("message"))
        output = reply["result"]["outputs"]["image"]
        with Image.open(output["path"]) as image:
            image.load()
        self.assertEqual(image.size, (output["props"]["width"], output["props"]["height"]))
        return image

    def test_faint_detail_comes_out_in_dark_and_light_parts(self):
        path = self.save(self.shaded())
        before = self.detail(self.shaded())
        full = self.adjusted(path, strength=1)
        self.assertEqual(full.size, (480, 240))
        usual = self.adjusted(path)
        for third, name in enumerate(("dark", "middle", "light")):
            with self.subTest(part=name):
                self.assertAlmostEqual(before[third], 6, delta=0.5)
                self.assertGreater(self.detail(full.convert("L"))[third], 15)
                self.assertGreater(self.detail(usual.convert("L"))[third], 10)
        # The side that was darker is still the darker one.
        gray = np.asarray(full.convert("L"), float)
        self.assertLess(gray[:, :160].mean() + 30, gray[:, -160:].mean())

    def test_a_dark_half_and_a_light_half_both_gain(self):
        # Height, width and side of one square. Each square differs from its neighbours by 10 gray levels.
        cases = ((48, 96, 8), (96, 96, 8), (100, 100, 8), (120, 120, 8), (160, 160, 8), (250, 250, 8),
                 (240, 480, 8), (240, 480, 12))
        for h, w, side in cases:
            y, x = np.mgrid[:h, :w]
            odd = (x // side + y // side) % 2
            path = self.save(np.where(x < w // 2, 30, 210) + 10 * odd)
            halves = (("dark", np.s_[:, w // 10:4 * w // 10]), ("light", np.s_[:, 6 * w // 10:9 * w // 10]))
            for settings in ({}, {"strength": 1}):
                with self.subTest(size=(h, w), side=side, **settings):
                    out = np.asarray(self.adjusted(path, **settings).convert("L"), float)
                    self.assertEqual(out.shape, (h, w))
                    steps = {name: round(float(out[part][odd[part] == 1].mean() - out[part][odd[part] == 0].mean()), 2)
                             for name, part in halves}
                    for name, step in steps.items():
                        self.assertGreater(step, 10, f"{name} half, both steps: {steps}")
                    self.assertLess(out[:, :w // 2].mean() + 60, out[:, w // 2:].mean())

    def test_strength_sets_how_much(self):
        path = self.save(self.shaded())
        little, half, full = (self.detail(self.adjusted(path, strength=s).convert("L")) for s in (0.25, 0.5, 1))
        for third in range(3):
            self.assertGreater(little[third], 6.5)
            self.assertGreater(half[third], little[third] + 1)
            self.assertGreater(full[third], half[third] + 2)
        self.assertEqual(self.adjusted(path).tobytes(), self.adjusted(path, strength=0.5).tobytes())

    def test_strength_zero_changes_nothing(self):
        pixels = np.random.default_rng(3).integers(40, 200, (48, 64, 4))
        pixels[:16, :, 3] = 0
        for mode, channels in (("RGB", 3), ("RGBA", 4)):
            with self.subTest(mode=mode):
                out = self.adjusted(self.save(pixels[..., :channels], f"{mode}.png"), strength=0)
                self.assertEqual(out.mode, mode)
                np.testing.assert_array_equal(np.asarray(out), pixels[..., :channels])

    def test_colours_keep_their_hue(self):
        from skimage import color
        squares = np.rint(self.shaded()[..., None] * np.array([1.0, 0.75, 0.55])).astype(np.uint8)
        out = np.asarray(self.adjusted(self.save(squares), strength=1).convert("RGB"))
        before, after = (color.rgb2lab(p)[24:-24, 24:-24] for p in (squares, out))
        hue = [np.degrees(np.arctan2(p[..., 2], p[..., 1])) for p in (before, after)]
        self.assertLess(np.abs(hue[1] - hue[0]).mean(), 4)
        self.assertGreater(np.abs(after[..., 0] - before[..., 0]).mean(), 2)

        # Strong blue and red are where Lab and clipping move the hue most.
        y, x = np.mgrid[:240, :320]
        far = ((x - 160) ** 2 + (y - 120) ** 2) / 90 ** 2
        ball = far < 1
        lit = 0.25 + 0.75 * np.sqrt(np.clip(1 - far, 0, 1))
        for name, rgb in (("blue", (20, 40, 230)), ("red", (225, 20, 25))):
            pixels = np.where(ball[..., None], np.rint(lit[..., None] * np.array(rgb)), 40).astype(np.uint8)
            path = self.save(pixels, f"{name}.png")
            old = color.rgb2hsv(pixels)
            # Hue means little on very dark or nearly gray pixels.
            clear = ball & (old[..., 1] > 0.3) & (old[..., 2] > 0.25)
            for settings in ({}, {"strength": 1}):
                with self.subTest(colour=name, **settings):
                    out = np.asarray(self.adjusted(path, **settings).convert("RGB"))
                    turn = (color.rgb2hsv(out)[..., 0] - old[..., 0] + 0.5) % 1 - 0.5    # red wraps around
                    self.assertLess(np.abs(turn[clear]).mean() * 360, 3)
                    self.assertGreater(np.abs(out.astype(float) - pixels)[clear].mean(), 2)

    def test_transparency_stays_and_hidden_colours_do_not_matter(self):
        alpha = np.full((240, 480), 255, np.uint8)
        alpha[:, :100] = 0
        alpha[:, 100:200] = 128
        results = []
        for n, hidden in enumerate(((0, 0, 0), (255, 0, 255))):
            pixels = np.dstack([self.shaded()] * 3 + [alpha])
            pixels[alpha == 0, :3] = hidden
            out = self.adjusted(self.save(pixels, f"cutout{n}.png"), strength=1)
            self.assertEqual(out.mode, "RGBA")
            results.append(np.asarray(out))
            np.testing.assert_array_equal(results[-1][..., 3], alpha)
            np.testing.assert_array_equal(results[-1][alpha == 0], pixels[alpha == 0])
        np.testing.assert_array_equal(results[0][alpha > 0], results[1][alpha > 0])
        self.assertGreater(self.detail(results[0][..., 0])[2], 12)
        clear = np.zeros((20, 30, 4), np.uint8)
        clear[..., 0] = 90
        np.testing.assert_array_equal(np.asarray(self.adjusted(self.save(clear, "clear.png"), strength=1)), clear)

    def test_plain_pictures_do_not_turn_into_noise(self):
        for value in (0, 128, 255):
            with self.subTest(value=value):
                out = self.adjusted(self.save(np.full((64, 96, 3), value)), strength=1)
                np.testing.assert_array_equal(np.asarray(out.convert("RGB")), np.full((64, 96, 3), value))
        nearly = 100 + np.random.default_rng(5).integers(0, 2, (64, 96))
        out = np.asarray(self.adjusted(self.save(nearly, "nearly.png"), strength=1).convert("L"), float)
        self.assertLessEqual(np.ptp(out), 6)
        self.assertAlmostEqual(out.mean(), 100.5, delta=10)

    def test_tiny_pictures(self):
        for size in ((1, 1), (2, 2), (1, 50), (1, 1000), (1000, 1)):
            with self.subTest(size=size):
                pixels = np.random.default_rng(1).integers(0, 256, (*size, 3))
                self.assertEqual(self.adjusted(self.save(pixels), strength=1).size, size[::-1])

    def test_profile_print_size_and_direction(self):
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        path = self.save(np.dstack([self.shaded()] * 3), "phone.jpg", icc_profile=icc, exif=exif, dpi=(300, 150), quality=95)
        for strength in (0, 1):
            with self.subTest(strength=strength):
                out = self.adjusted(path, strength=strength)
                self.assertEqual(out.size, (240, 480))
                self.assertEqual(out.info["icc_profile"], icc)
                self.assertEqual(tuple(round(n) for n in out.info["dpi"]), (150, 300))

    def test_a_smooth_sky_stays_smooth_at_the_usual_strength(self):
        pixels = self.shaded().astype(int)
        grain = np.random.default_rng(8).integers(-1, 2, (120, 480))
        pixels[:120] = np.linspace(190, 160, 120).astype(int)[:, None] + grain
        sky = np.asarray(self.adjusted(self.save(pixels)).convert("L"), float)[:72]
        self.assertLess((sky - sky.mean(1, keepdims=True)).std(), 3.5)        # it was 0.8


if __name__ == "__main__":
    unittest.main()
