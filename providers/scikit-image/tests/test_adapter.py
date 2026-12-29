"""Provider tests for scikit-image adapter."""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import ExifTags, Image, ImageChops, ImageCms, ImageDraw, ImageOps, ImageStat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))       # tests run isolated: name our own folder
from test_screen_print import ScreenPrintTests  # noqa: E402,F401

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

    def test_animations_and_pages_are_read_by_their_first_picture(self):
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
                denoised = self.pictures(("image.filter.denoise@1", {"strength": 0.02}, path))[0].convert("RGB")
                self.assertEqual(denoised.size, first.size)
                self.assertLess(max(ImageStat.Stat(ImageChops.difference(denoised, first)).mean), 12)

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


if __name__ == "__main__":
    unittest.main()
