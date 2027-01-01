"""Provider tests: run inside the provider's own environment, against the protocol only.

    .cw/envs/vtracer/bin/python -I providers/vtracer/tests/test_adapter.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageColor, ImageDraw, ImageOps

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTER = os.path.join(HERE, "src", "adapter.py")
FIXTURE = os.path.join(HERE, "..", "..", "conformance", "fixtures", "image", "landscape.png")
sys.path.insert(0, os.path.dirname(ADAPTER))


class Adapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, capability, settings, output_dir, path=FIXTURE):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": capability, "settings": settings,
            "inputs": {"image": {"path": os.path.abspath(path), "format": "png"}}, "output_dir": output_dir}}
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env=env).stdout
        return json.loads(out)

    def test_traces_to_svg_with_the_same_size(self):
        settings = {"palette": "color", "curves": "smooth", "ignore_specks": 4, "color_detail": 6}
        out = self.invoke("image.vectorize.trace@1", settings, self.tmp)["result"]["outputs"]["vector"]
        with open(out["path"], encoding="utf-8") as f:
            svg = f.read()
        self.assertTrue(svg.lstrip().startswith("<?xml") or "<svg" in svg)
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (480, 320))
        self.assertGreater(out["props"]["paths"], 0)

    def test_black_and_white_ignores_colours_under_transparent_pixels(self):
        settings = {"palette": "black-and-white", "curves": "polygon", "ignore_specks": 4, "color_detail": 6}
        path, traced = os.path.join(self.tmp, "logo.png"), {}
        for ink in ("black", "red", "white", (255, 255, 255, 80)):
            for hidden in ("black", "white"):
                logo = Image.new("RGBA", (80, 80), hidden)
                logo.putalpha(0)
                logo.paste(ink, (20, 30, 50, 60))
                logo.save(path)
                vector = self.invoke("image.vectorize.trace@1", settings, tempfile.mkdtemp(dir=self.tmp), path)["result"]["outputs"]["vector"]
                with open(vector["path"], encoding="utf-8") as f:
                    traced[ink, hidden] = f.read()
        solid = Image.new("RGB", (80, 80), "white")
        solid.paste("black", (20, 30, 50, 60))
        solid.save(path)
        vector = self.invoke("image.vectorize.trace@1", settings, tempfile.mkdtemp(dir=self.tmp), path)["result"]["outputs"]["vector"]
        with open(vector["path"], encoding="utf-8") as f:
            expected = f.read()
        self.assertIn("<path", expected)
        for case, svg in traced.items():
            self.assertEqual(svg, expected, case)

    def trace_color(self, picture):
        path = os.path.join(self.tmp, "picture.png")
        picture.save(path)
        settings = {"palette": "color", "curves": "polygon", "ignore_specks": 4, "color_detail": 6}
        vector = self.invoke("image.vectorize.trace@1", settings, self.tmp, path)["result"]["outputs"]["vector"]
        with open(vector["path"], encoding="utf-8") as f:
            return f.read(), vector["props"]

    def test_see_through_areas_keep_their_opacity(self):
        picture = Image.new("RGBA", (90, 60))
        picture.paste((200, 0, 0, 128), (10, 10, 50, 50))
        picture.paste((0, 0, 200, 255), (40, 20, 80, 40))
        svg, props = self.trace_color(picture)
        glass, solid = re.fullmatch(r'.*<g opacity="0.502">(.*)</g>(.*)</svg>\s*', svg, re.S).groups()
        self.assertIn('fill="#C80000"', glass)
        self.assertNotIn("#0000C8", glass)
        self.assertIn('fill="#0000C8"', solid)
        self.assertNotIn("#C80000", solid)
        self.assertEqual((props["width"], props["height"]), (90, 60))
        self.assertEqual(props["paths"], svg.count("<path"))
        ElementTree.fromstring(svg)

    def test_isolated_translucent_strokes_keep_their_opacity(self):
        for height in (1, 2):
            for solid in (False, True):
                with self.subTest(height=height, solid=solid):
                    picture = Image.new("RGBA", (100, 100))
                    picture.paste((200, 0, 0, 128), (10, 20, 90, 20 + height))
                    if solid:
                        picture.paste((0, 0, 200, 255), (30, 40, 80, 80))
                    svg, _ = self.trace_color(picture)
                    self.assertRegex(svg, r'<g opacity="0\.502">\s*<path [^>]*fill="#C80000"')
                    if solid:
                        self.assertIn('fill="#0000C8"', svg.split("</g>")[-1])

    def test_a_fade_becomes_steps_that_add_up(self):
        picture = Image.new("RGBA", (256, 40), (0, 120, 0, 255))
        picture.putalpha(Image.linear_gradient("L").rotate(90).resize((256, 40)))
        svg, _ = self.trace_color(picture)
        steps = [float(step) for step in re.findall(r'<g opacity="([^"]+)">', svg)]
        self.assertGreater(len(steps), 5)
        self.assertLess(len(steps), 20)
        through = 1
        for step in steps:
            self.assertTrue(0 < step < 1)
            through *= 1 - step
        self.assertLess(through, 0.1)
        self.assertEqual(set(re.findall(r'fill="([^"]+)"', svg)), {"#007800"})

    def test_soft_edges_of_solid_artwork_stay_solid(self):
        big = Image.new("RGBA", (400, 400))
        ImageDraw.Draw(big).ellipse((40, 40, 360, 360), fill=(200, 0, 0, 255))
        picture = big.resize((100, 100), Image.Resampling.LANCZOS)
        self.assertGreater(len(set(picture.getchannel("A").tobytes())), 20)
        self.assertNotIn("opacity", self.trace_color(picture)[0])

    def test_thin_lines_next_to_a_see_through_area_are_kept(self):
        picture = Image.new("RGBA", (200, 100))
        picture.paste((0, 0, 200, 128), (140, 40, 190, 90))
        for y in (10, 30, 50):
            picture.paste((200, 0, 0, 200), (10, y, 120, y + 2))
        svg, _ = self.trace_color(picture)
        self.assertEqual(sum(path.count("M") for path in re.findall(r'<path d="([^"]*)" fill="#C80000"', svg.rpartition("<g ")[2])), 3)

    def test_nearly_solid_artwork_is_solid(self):
        solid = Image.new("RGBA", (90, 60), (240, 240, 240, 255))
        solid.paste((200, 0, 0, 255), (10, 10, 50, 50))
        noisy = solid.copy()
        noisy.putalpha(Image.effect_noise(solid.size, 9).point(lambda a: 250 + a % 6))
        self.assertGreater(len(set(noisy.getchannel("A").tobytes())), 3)
        self.assertEqual(self.trace_color(noisy)[0], self.trace_color(solid)[0])

    def test_an_empty_picture_gives_an_empty_drawing(self):
        svg, props = self.trace_color(Image.new("RGBA", (30, 20)))
        self.assertEqual((props["paths"], props["width"], props["height"]), (0, 30, 20))
        ElementTree.fromstring(svg)

    def test_tagged_photos_are_traced_upright(self):
        settings = {"palette": "color", "curves": "polygon", "ignore_specks": 4, "color_detail": 6}
        tagged, upright = os.path.join(self.tmp, "tagged.png"), os.path.join(self.tmp, "plain.png")
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        with Image.open(FIXTURE) as im:
            im.save(tagged, exif=exif)
        with Image.open(tagged) as im:
            ImageOps.exif_transpose(im).save(upright)
        traced = []
        for path in (tagged, upright):
            out = self.invoke("image.vectorize.trace@1", settings, tempfile.mkdtemp(dir=self.tmp), path)
            vector = out["result"]["outputs"]["vector"]
            self.assertEqual((vector["props"]["width"], vector["props"]["height"]), (320, 480))
            with open(vector["path"], encoding="utf-8") as f:
                traced.append(f.read())
        self.assertEqual(*traced)

    def test_shapes_have_the_colours_that_the_picture_shows(self):
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        turned = srgb.replace(b"rXYZ", b"????", 1).replace(b"gXYZ", b"rXYZ", 1).replace(b"????", b"gXYZ", 1)     # its red is our green
        for name, profile, seen in (("plain", None, "#dc1e1e"), ("srgb", srgb, "#dc1e1e"), ("turned", turned, "#1edc1e"),
                                    ("damaged", srgb[:40] + b"\0" * 60, "#dc1e1e")):
            for mode in ("RGB", "RGBA", "P") if name == "turned" else ("RGB",):
                with self.subTest(profile=name, mode=mode):
                    logo = Image.new("RGBA", (60, 40), (0, 0, 0, 0) if mode == "RGBA" else "white")
                    logo.paste((220, 30, 30, 255), (10, 10, 40, 30))
                    path = os.path.join(self.tmp, "logo.png")
                    # A palette made from RGBA carries a transparency table even when every entry is opaque.
                    if mode == "P":
                        logo = logo.convert("RGB").quantize()
                    logo.convert(mode).save(path, **({"icc_profile": profile} if profile else {}))
                    settings = {"palette": "color", "curves": "polygon", "ignore_specks": 4, "color_detail": 6}
                    out = self.invoke("image.vectorize.trace@1", settings, self.tmp, path)["result"]["outputs"]["vector"]
                    with open(out["path"], encoding="utf-8") as f:
                        fills = [ImageColor.getrgb(fill) for fill in re.findall(r'fill="(#\w+)"', f.read())]
                    self.assertEqual(len(fills), 1 if mode == "RGBA" else 2)                 # what is see-through gets no shape
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(fills[-1], ImageColor.getrgb(seen))), 1, fills)

    def test_gray_with_see_through_parts_is_as_light_as_it_looks(self):
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        curve = srgb.index(b"para") + 8
        gray = srgb[:curve] + b"\0\0\0\0\0\1\0\0" + srgb[curve + 8:]        # a straight line, so 128 looks like 188
        gray = gray.replace(b"RGB XYZ ", b"GRAYXYZ ", 1).replace(b"rTRC", b"kTRC", 1)
        for mode, clear, color, seen in (("LA", (0, 0), (128, 255), "#BCBCBC"), ("L", 255, 128, "#BCBCBC"),
                                         ("I;16", 65535, 128 * 257, "#BCBCBC"),
                                         ("RGBA", (0, 0, 0, 0), (220, 30, 30, 255), "#DC1E1E")):    # a gray profile does not fit colours
            with self.subTest(mode=mode):
                logo = Image.new(mode, (60, 40), clear)
                logo.paste(color, (10, 10, 40, 30))
                path = os.path.join(self.tmp, "logo.png")
                logo.save(path, icc_profile=gray, **({} if "A" in mode else {"transparency": clear}))
                settings = {"palette": "color", "curves": "polygon", "ignore_specks": 4, "color_detail": 6}
                out = self.invoke("image.vectorize.trace@1", settings, self.tmp, path)["result"]["outputs"]["vector"]
                with open(out["path"], encoding="utf-8") as f:
                    self.assertEqual(re.findall(r'fill="(#\w+)"', f.read()), [seen])

    def test_pictures_with_the_wrong_extension_are_traced(self):
        settings = {"palette": "color", "curves": "polygon", "ignore_specks": 4, "color_detail": 6}
        picture = Image.new("RGB", (60, 40), "white")
        picture.paste((200, 0, 0), (10, 10, 40, 30))
        for name, fmt in (("a.png", "PNG"), ("webp.png", "WEBP"), ("png.jpg", "PNG"), ("gif.png", "GIF"), ("bmp.webp", "BMP")):
            with self.subTest(name=name):
                path = os.path.join(self.tmp, name)
                picture.save(path, fmt, **({"lossless": True} if fmt == "WEBP" else {}))
                out = self.invoke("image.vectorize.trace@1", settings, self.tmp, path)["result"]["outputs"]["vector"]
                self.assertEqual((out["props"]["width"], out["props"]["height"]), (60, 40))
                with open(out["path"], encoding="utf-8") as f:
                    self.assertIn('fill="#C80000"', f.read())

    def trace_file(self, picture, name, **options):
        path = os.path.join(self.tmp, name)
        picture.save(path, **options)
        settings = {"palette": "color", "curves": "polygon", "ignore_specks": 4, "color_detail": 6}
        return self.invoke("image.vectorize.trace@1", settings, tempfile.mkdtemp(dir=self.tmp), path)

    def test_32_bit_grays_are_traced_like_their_8_bit_copy(self):
        gray = Image.new("L", (60, 40), 230)
        gray.paste(40, (5, 10, 25, 30))
        gray.paste(128, (35, 5, 50, 20))
        whole = gray.convert("I").point(lambda value: value * 257)
        decimal = gray.convert("F").point(lambda value: value * (1 / 255))
        for orientation in (1, 6):
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = orientation
            drawings = []
            for picture, name in ((gray, "gray8.png"), (whole, "whole.tif"), (decimal, "decimal.tif")):
                with self.subTest(name, orientation=orientation):
                    reply = self.trace_file(picture, name, exif=exif)
                    self.assertNotIn("error", reply)
                    with open(reply["result"]["outputs"]["vector"]["path"], encoding="utf-8") as f:
                        drawings.append(f.read())
                    self.assertEqual(drawings[-1], drawings[0])

    def test_32_bit_values_without_a_known_brightness_are_refused(self):
        for mode, value, note in (("I", 70000, "0 to 65535"), ("I", -1, "0 to 65535"),
                                  ("F", 255.0, "0 is black"), ("F", float("nan"), "0 is black")):
            with self.subTest(mode=mode, value=value):
                reply = self.trace_file(Image.new(mode, (40, 30), value), "odd.tif")
                self.assertIn(note, reply.get("error", {}).get("message", ""))

    def test_unsupported_capability_is_an_error_not_a_crash(self):
        self.assertEqual(self.invoke("image.adjust.invert@1", {}, self.tmp)["error"]["data"]["code"], "provider.unsupported")


class Handwriting(unittest.TestCase):
    """The sheet people fill in, and the font made from it."""
    SHEET = os.path.join(os.path.dirname(FIXTURE), "handwriting.png")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def call(self, capability, port, path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": f"{capability}@1", "inputs": {port: {"path": path}}, "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        return reply["error"]["data"] if "error" in reply else reply["result"]["outputs"]

    def font(self, picture=None, **settings):
        """(the font, the report) or the error."""
        from fontTools.ttLib import TTFont
        path = self.SHEET if picture is None else picture
        if not isinstance(path, str):
            path = self.save(path)
        made = self.call("font.generate.handwriting", "image", path, **settings)
        if "font" not in made:
            return made
        font = TTFont(made["font"]["path"], lazy=False)
        self.addCleanup(font.close)
        with open(made["report"]["path"], encoding="utf-8") as f:
            return font, json.load(f)

    def save(self, picture):
        handle, path = tempfile.mkstemp(suffix=".png", dir=self.dir)
        os.close(handle)
        cv2.imwrite(path, picture)
        return path

    def photo(self, corners, shade=1.0):
        """The fixture as a camera sees it: at an angle, on a dark table, with light that falls off to one side."""
        page = cv2.imread(self.SHEET)
        height, width = page.shape[:2]
        size = (width + 300, height + 300)
        matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [width, 0], [width, height], [0, height]]),
                                             np.float32(corners) + 150)
        seen = cv2.warpPerspective(page, matrix, size, flags=cv2.INTER_CUBIC, borderValue=(50, 70, 90))
        light = np.linspace(1, shade, size[0])[None, :, None] * np.float64([0.75, 0.9, 1.0])
        return np.uint8(np.clip(seen * light, 0, 255))

    @staticmethod
    def drawn(font, char, size=120):
        """The letter as a mask, scaled to a fixed square."""
        from fontTools.pens.recordingPen import DecomposingRecordingPen
        from fontTools.pens.basePen import decomposeQuadraticSegment
        glyphs = font.getGlyphSet()
        pen = DecomposingRecordingPen(glyphs)
        glyphs[font.getBestCmap()[ord(char)]].draw(pen)
        lines = []
        for name, args in pen.value:
            if name == "moveTo":
                lines.append([args[0]])
            elif name == "lineTo":
                lines[-1].append(args[0])
            elif name == "qCurveTo":
                for control, end in decomposeQuadraticSegment(args):
                    start = lines[-1][-1]
                    lines[-1] += [tuple((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c
                                        for a, b, c in zip(start, control, end)) for t in (.25, .5, .75, 1)]
        points = np.concatenate([np.float64(line) for line in lines])
        low, span = points.min(0), np.maximum(np.ptp(points, axis=0), 1)
        mask = np.zeros((size, size), np.uint8)
        cv2.fillPoly(mask, [np.int32((np.float64(line) - low) / span * (size - 1)) for line in lines], 1)
        return mask > 0

    def alike(self, one, other, char):
        a, b = self.drawn(one, char), self.drawn(other, char)
        return (a & b).sum() / (a | b).sum()

    def test_the_sheet_is_a_pdf_with_a_page_for_each_round(self):
        import handwriting_sheet as sheet
        name = os.path.join(self.dir, "name.txt")
        with open(name, "w", encoding="utf-8") as f:
            f.write("\n  Anna's   Hand \nsecond line")
        for paper, count in (("a4", 1), ("us-letter", 3)):
            made = self.call("font.generate.handwriting-sheet", "name", name, paper=paper, pages=count)["document"]
            self.assertEqual((made["props"]["pages"], made["props"]["name"]), (count, "Anna's Hand"))
            with open(made["path"], "rb") as f:
                data = f.read()
            self.assertEqual((data[:5], data.count(b"/Type /Page ")), (b"%PDF-", count))
        self.assertEqual(sheet.clean_name("x" * 90), "x" * sheet.LONGEST_NAME)
        self.assertEqual(sheet.clean_name(" \n\t\n"), "")

    def test_every_box_has_a_label_that_any_viewer_can_print(self):
        import handwriting_sheet as sheet
        self.assertEqual(len(set(sheet.CHARACTERS)), len(sheet.CHARACTERS))
        for char in sheet.CHARACTERS:
            letter, _ = sheet.DRAWN.get(sheet.MARKS.get(char, char), (sheet.MARKS.get(char, char), []))
            self.assertTrue(letter.encode("cp1252"))

    def test_written_letters_become_a_font_with_the_printed_name(self):
        font, report = self.font()
        self.assertEqual(report["name"], "Sample Hand")
        self.assertEqual(font["name"].getDebugName(1), "Sample Hand")
        self.assertLessEqual(set(map(chr, range(33, 127))) - set("^`"), set(map(chr, font.getBestCmap())))
        self.assertEqual(report["missing"], "\u20ac\u00a3\u00df\u00e6\u0153\u00f8\u0142\u0111\u00c6\u0152\u00d8\u0141\u0110")
        self.assertEqual(report["touching"], "")
        glyphs, characters = font["glyf"], font.getBestCmap()
        x, capital, tail = (glyphs[characters[ord(c)]] for c in "xHp")
        self.assertAlmostEqual(x.yMax - x.yMin, 450, delta=60)
        self.assertGreater(capital.yMax, x.yMax * 1.3)
        self.assertLess(tail.yMin, -80)
        hole = self.drawn(font, "0")
        self.assertFalse(hole[60, 60])

    def test_a_tilted_photo_in_uneven_light_gives_the_same_letters(self):
        flat, _ = self.font()
        height, width = cv2.imread(self.SHEET).shape[:2]
        corners = [[60, 20], [width - 10, 70], [width + 60, height - 30], [-50, height + 40]]
        seen = self.photo(corners, shade=0.4)
        for picture in (seen, cv2.rotate(seen, cv2.ROTATE_180), cv2.rotate(seen, cv2.ROTATE_90_CLOCKWISE)):
            font, report = self.font(picture)
            self.assertEqual(report["name"], "Sample Hand")
            likeness = [self.alike(flat, font, c) for c in "abdeghknoqsABDGMRS0238"]
            self.assertGreater(np.median(likeness), 0.85)
            self.assertGreater(min(likeness), 0.7)

    def test_transparent_ink_is_compared_before_rounding_a_gray_scan(self):
        import handwriting
        values = np.array([[0, 1, 257, 32896, 33025, 65535]], dtype=np.uint16)
        path = os.path.join(self.dir, "paper.png")
        for key in (0, 257):
            with self.subTest(key=key):
                Image.fromarray(values).save(path, transparency=key)
                row = handwriting._read(path, "paper")[0, :, 0]
                self.assertEqual(row.tolist(), [255 if key == 0 else 0, 0, 255 if key == 257 else 1, 128, 129, 255])

    def test_a_16_bit_scan_gives_the_same_letters(self):
        gray = cv2.cvtColor(cv2.imread(self.SHEET), cv2.COLOR_BGR2GRAY)
        flat, _ = self.font(gray)
        made = self.font(gray.astype(np.uint16) * 257)
        self.assertNotIsInstance(made, dict, made)
        self.assertEqual(made[1]["name"], "Sample Hand")
        for char in "aeghkSR28":
            self.assertEqual(self.alike(flat, made[0], char), 1)

    def test_the_printed_lines_and_labels_never_become_letters(self):
        import handwriting
        import handwriting_sheet as sheet
        page = cv2.imread(self.SHEET)
        scale = page.shape[1] / 210
        for char, left, top in sheet.cells():
            if char in sheet.MARKS:
                break
        x, y = round((7 + left) * scale), round((26 + top) * scale)
        cv2.line(page, (x + 100, y + 60), (x + 110, y + 50), (40, 40, 40), 3)      # an acute accent, next to its label
        _, report = self.font(page)
        self.assertEqual(report["missing_accents"], "\u00e8\u00ea\u00eb\u00f1\u00e5\u010d\u0103\u00e7\u0105\u0151")
        self.assertIn("\u00e9", report["added"])
        for row in range(sheet.ROWS):
            for column in range(sheet.COLUMNS):
                a, b = round((7 + sheet.GRID_LEFT + column * sheet.CELL[0]) * scale), round((26 + row * sheet.CELL[1]) * scale)
                page[b + 34:b + round(20 * scale) - 2, a + 3:a + round(sheet.CELL[0] * scale) - 2] = 255
        self.assertIn("no writing", self.font(page)["message"])
        self.assertTrue(handwriting.Unsuitable)

    def test_accents_replace_the_dot_of_an_i(self):
        import handwriting
        square = [("moveTo", ((0, 0),)), ("lineTo", ((0, 400),)), ("lineTo", ((60, 400),)), ("lineTo", ((60, 0),)), ("closePath", ())]
        stem = handwriting.Shape([square])
        letter = stem + stem.moved(1, 0, 0, 0.1, 0, 500)
        mark = stem.moved(1, 0, 0, 0.2, 500, 0)
        made = handwriting._more({"i": letter, "\u0301": mark, "a": stem})
        self.assertEqual(len(made["\u00ed"].contours), 2)
        self.assertEqual(made["\u00ed"].box, (0, 0, 60, 530))
        self.assertEqual(made["\u0131"].box, stem.box)
        self.assertNotIn("\u00ed", handwriting._more({"i": stem, "\u0301": mark}))        # one stroke: nothing to take off

    def test_letters_that_touch_are_parted_and_named(self):
        import handwriting_sheet as sheet
        page = cv2.imread(self.SHEET)
        scale = page.shape[1] / 210
        y = round((26 + sheet.BASELINE - 2) * scale)
        left, right = (round((7 + sheet.GRID_LEFT + n * sheet.CELL[0] + 7) * scale) for n in (0, 1))
        cv2.line(page, (left, y), (right, y), (40, 40, 40), 3)
        _, report = self.font(page)
        self.assertEqual(report["touching"], "ab")
        self.assertIn("b", report["written"])

    def test_more_pages_make_repeated_letters_differ(self):
        import handwriting_sheet as sheet
        second = cv2.imread(self.SHEET)
        scale = second.shape[1] / 210
        for (number, corners) in sheet.markers(1).items():
            x, y = round((7 + corners[0][0]) * scale), round((26 + corners[0][1]) * scale)
            size = round(sheet.MARKER * scale)
            second[y:y + size, x:x + size] = cv2.aruco.generateImageMarker(sheet.dictionary(), number, size)[..., None]
        path = self.save(second)
        font, report = self.font(extra_images=path)
        self.assertEqual([page["page"] for page in report["pages"]], [1, 2])
        features = {record.FeatureTag for record in font["GSUB"].table.FeatureList.FeatureRecord}
        self.assertEqual(features, {"calt", "ss01"})
        self.assertIn("uni0061.alt1", font.getGlyphOrder())
        self.assertIn("page 2", self.font(path, extra_images=path)["message"])

    def test_kerning_tucks_letters_in_without_letting_them_touch(self):
        import handwriting
        def bar(x1, y1, x2, y2):
            return [("moveTo", ((x1, y1),)), ("lineTo", ((x1, y2),)), ("lineTo", ((x2, y2),)), ("lineTo", ((x2, y1),)), ("closePath", ())]
        upright = handwriting.Shape([bar(0, 0, 200, 450)])
        roof = handwriting.Shape([bar(150, 0, 200, 600), bar(0, 600, 350, 700)])
        accented = handwriting.Shape([bar(0, 0, 200, 450), bar(50, 500, 150, 690)])
        changes = handwriting._kerning({"n": [upright], "T": [roof], "e\u0301": [accented]}, 38)
        self.assertLess(changes["T", "n"], -60)
        self.assertGreater(changes.get(("T", "e\u0301"), 0), changes["T", "n"])
        self.assertNotIn(("n", "n"), changes)

    def test_settings(self):
        usual, _ = self.font()
        wide, _ = self.font(spacing=3)
        thick, _ = self.font(thicken=40)
        glyph = usual.getBestCmap()[ord("l")]
        self.assertAlmostEqual(wide["hmtx"][glyph][0] - usual["hmtx"][glyph][0], 152, delta=2)
        self.assertGreater(self.drawn(thick, "o").sum(), self.drawn(usual, "o").sum() * 1.15)
        web, _ = self.font(format="woff2", name="\u624b")
        self.assertEqual((web.flavor, web["name"].getDebugName(1)), ("woff2", "\u624b"))
        self.assertTrue(web["name"].getDebugName(6).isascii())

    def test_the_same_photo_gives_the_same_file(self):
        first, second = (self.call("font.generate.handwriting", "image", self.SHEET)["font"]["path"] for _ in range(2))
        with open(first, "rb") as one, open(second, "rb") as two:
            self.assertEqual(one.read(), two.read())

    def test_pictures_that_cannot_be_used_are_refused(self):
        other = self.font(os.path.join(os.path.dirname(FIXTURE), "landscape.png"))
        self.assertEqual(other["code"], "input.unsuitable")
        self.assertIn("handwriting-sheet", other["fix"])
        page = cv2.imread(self.SHEET)
        self.assertIn("too small", self.font(cv2.resize(page, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA))["message"])
        self.assertIn("of the 8", self.font(page[:, :page.shape[1] // 2])["message"])
        self.assertEqual(self.font(extra_images=os.path.join(self.dir, "gone.png"))["code"], "input.unreadable")


if __name__ == "__main__":
    unittest.main()
