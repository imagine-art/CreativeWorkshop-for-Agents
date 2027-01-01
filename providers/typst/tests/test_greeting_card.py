"""Tests for the folded greeting card. They fold the printed sheet in arithmetic and read every panel back."""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib

import typst
from PIL import Image, ImageCms, ImageDraw

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
import greeting_card  # noqa: E402

RED, GREEN, BLUE, YELLOW = (220, 30, 30), (30, 170, 60), (30, 60, 220), (240, 200, 20)
PX = 2          # pixels in a millimetre at the size the tests draw the sheet
DEFAULTS = {"front_text": "", "message": "", "inside_text": "", "back_text": "", "paper": "a4", "card": "portrait",
            "binding": "left", "photo_fit": "fill", "margin_mm": 6, "guides": True, "color": "#222222"}


def quarters(width, height):
    """A picture whose top left, top right, bottom left and bottom right quarters are red, green, blue and yellow."""
    picture = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(picture)
    for (x, y), colour in zip(((0, 0), (1, 0), (0, 1), (1, 1)), (RED, GREEN, BLUE, YELLOW)):
        draw.rectangle([x * width // 2, y * height // 2, (x + 1) * width // 2 - 1, (y + 1) * height // 2 - 1], fill=colour)
    return picture


def near(pixel, colour, slack=40):
    return all(abs(a - b) <= slack for a, b in zip(pixel[:3], colour))


def fold(face, u, v, sheet, binding):
    """Where on the printed sheet, in millimetres from its top left, a reader sees the point (u, v) of a face of the
    folded card, measured from that face's own top left. Worked out from the two folds alone, not from the layout:
    fold 1 turns the top half behind the bottom half, about the line across the middle; fold 2 turns one half
    behind the other about the line down the middle, the left half for a card that opens on the right."""
    width, height = sheet
    half_x, half_y = width / 2, height / 2
    if face == "front":                 # on top of the stack, never turned over
        return (half_x + u if binding == "left" else u), half_y + v
    if face == "back":                  # seen from behind, left and right swap; it was turned over by fold 2
        seen = width - u if binding == "left" else half_x - u
        return width - seen, half_y + v
    # Open the card again: that undoes fold 2 and shows the inside of the sheet still folded once, seen from behind.
    s = u + (half_x if face == "inside_right" else 0)
    x, folded_y = width - s, half_y + v
    return x, height - folded_y         # undo fold 1


def pdf_objects(path):
    """The objects of a printed PDF, by number, each as its dictionary and its decoded stream (or None)."""
    with open(path, "rb") as f:
        data = f.read()
    found = {}
    for m in re.finditer(rb"(?m)^(\d+) 0 obj\n", data):
        start = m.end()
        end = data.find(b"endobj", start)
        stream = data.find(b"\nstream\n", start, end)
        if stream < 0:
            found[int(m.group(1))] = (data[start:end], None)
            continue
        head = data[start:stream]
        length = int(re.search(rb"/Length (\d+)", head).group(1))
        body = data[stream + 8:stream + 8 + length]
        if b"/FlateDecode" in head:
            body = zlib.decompress(body)
        found[int(m.group(1))] = (head, body)
    return found


def swapped_profile():
    """A valid profile whose colours differ from sRGB: its red and green primaries are exchanged."""
    profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    red, green = profile.index(b"rXYZ"), profile.index(b"gXYZ")
    profile[red:red + 4], profile[green:green + 4] = profile[green:green + 4], profile[red:red + 4]
    return bytes(profile)


class GreetingCardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.front = self.save(quarters(300, 400), "front.png")
        self.inside = self.save(quarters(400, 300), "inside.png")

    def save(self, picture, name, **options):
        path = os.path.join(self.tmp, name)
        picture.save(path, **options)
        return path

    def sheet(self, photos=None, **settings):
        """The printed sheet drawn at two pixels a millimetre."""
        out = tempfile.mkdtemp(dir=self.tmp)
        png = greeting_card.write(photos or {"front": self.front}, settings, out, None, adapter.UNDATED,
                                  adapter._language, kind="png", ppi=PX * 25.4)
        return Image.open(io.BytesIO(png)).convert("RGB")

    def card(self, photos=None, font=None, **settings):
        """The props of a finished card, or the message, through the protocol as bin/cw calls it."""
        inputs = {"photo": {"path": (photos or {}).get("front", self.front)}}
        for port, name in (("inside_photo", "inside_left"), ("back_photo", "back")):
            if (photos or {}).get(name):
                inputs[port] = {"path": photos[name]}
        if font:
            inputs["font"] = {"path": font}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.generate.greeting-card@1", "settings": settings, "inputs": inputs,
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        reply = json.loads(done.stdout)
        if "error" in reply:
            return reply["error"]
        return reply["result"]["outputs"]["document"]

    def seen(self, image, face, u, v, sheet, binding):
        x, y = fold(face, u, v, sheet, binding)
        return image.getpixel((min(int(x * PX), image.width - 1), min(int(y * PX), image.height - 1)))

    def test_every_panel_reads_upright_once_folded(self):
        photos = {"front": self.front, "inside_left": self.inside, "back": self.front}
        for paper in ("a4", "letter"):
            for card in ("portrait", "landscape"):
                for binding in ("left", "right"):
                    with self.subTest(paper=paper, card=card, binding=binding):
                        image = self.sheet(photos, paper=paper, card=card, binding=binding, margin_mm=0,
                                           message="T", guides=False)
                        sheet = greeting_card.geometry(greeting_card.settings({"paper": paper, "card": card}))[0]
                        self.assertEqual(image.size, (round(sheet[0] * PX), round(sheet[1] * PX)))
                        pw, ph = sheet[0] / 2, sheet[1] / 2
                        for face in ("front", "inside_left"):          # photos fill their whole panel
                            for (a, b), colour in zip(((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)),
                                                      (RED, GREEN, BLUE, YELLOW)):
                                pixel = self.seen(image, face, a * pw, b * ph, sheet, binding)
                                self.assertTrue(near(pixel, colour), (face, a, b, pixel))
                        # the back photo is shown whole in the middle: just left of and above its centre is red
                        pixel = self.seen(image, "back", pw * 0.48, ph * 0.48, sheet, binding)
                        self.assertTrue(near(pixel, RED), pixel)
                        self.assertTrue(near(self.seen(image, "back", pw * 0.52, ph * 0.52, sheet, binding), YELLOW))
                        # a T has more ink in its upper half: the message is upright when the card is open
                        ink = [0, 0]
                        for row in range(int(ph * PX)):
                            for column in range(int(pw * PX)):
                                pixel = self.seen(image, "inside_right", column / PX, row / PX, sheet, binding)
                                if sum(pixel) < 300:
                                    ink[row >= ph * PX / 2] += 1
                        self.assertGreater(ink[0], ink[1] * 1.3, ink)
                        self.assertGreater(ink[1], 0)

    def test_the_folds_agree_with_the_props(self):
        props = self.card()["props"]
        self.assertEqual(props["panels"], {"front": "bottom right", "back": "bottom left",
                                           "inside_left": "top right, upside down", "inside_right": "top left, upside down"})
        right = self.card(binding="right")["props"]["panels"]
        self.assertEqual((right["front"], right["back"]), ("bottom left", "bottom right"))
        sheet = (210, 297)
        for binding in ("left", "right"):
            for face, (row, column, turned) in greeting_card.slots(binding).items():
                x, y = fold(face, 1, 1, sheet, binding)          # one millimetre in from the face's top left
                self.assertEqual((int(y // (sheet[1] / 2)), int(x // (sheet[0] / 2))), (row, column), face)
                corner = (column + turned) * sheet[0] / 2 - (1 if turned else -1), (row + turned) * sheet[1] / 2 - (1 if turned else -1)
                self.assertAlmostEqual(x, corner[0])
                self.assertAlmostEqual(y, corner[1])

    def test_sizes_of_the_sheet_and_the_card(self):
        for settings, sheet, card in (({}, [210, 297], [105, 148.5]), ({"paper": "letter"}, [215.9, 279.4], [107.95, 139.7]),
                                      ({"card": "landscape"}, [297, 210], [148.5, 105]), ({"paper": "a5"}, [148, 210], [74, 105]),
                                      ({"paper": "a3", "card": "landscape"}, [420, 297], [210, 148.5])):
            with self.subTest(settings):
                props = self.card(**settings)["props"]
                self.assertEqual((props["sheet_mm"], props["card_mm"], props["pages"]), (sheet, card, 1))
                image = self.sheet(guides=False, **settings)
                self.assertEqual(image.size, (round(sheet[0] * PX), round(sheet[1] * PX)))

    def test_photos_reach_the_exact_corners_and_stop_at_the_margin(self):
        image = self.sheet({"front": self.front, "inside_left": self.inside}, margin_mm=0, guides=False)
        w, h = image.size
        for left, top in ((w // 2, h // 2), (w // 2, 0)):            # the front, and the inside left upside down
            for x, y in ((left, top), (left + w // 2 - 1, top), (left, top + h // 2 - 1), (left + w // 2 - 1, top + h // 2 - 1)):
                self.assertFalse(near(image.getpixel((x, y)), (255, 255, 255), 10), (x, y))
        for margin in (6, 12.5):
            image = self.sheet(margin_mm=margin, guides=False)
            edge = margin * PX
            left, top = w // 2, h // 2
            for x, y in ((left + edge - 1, top + h // 4), (left + w // 2 - edge, top + h // 4),
                         (left + w // 4, top + edge - 1), (left + w // 4, top + h // 2 - edge)):
                self.assertEqual(image.getpixel((int(x), int(y))), (255, 255, 255), (margin, x, y))
            for x, y in ((left + edge + 1, top + edge + 1), (left + w // 2 - edge - 2, top + edge + 1),
                         (left + edge + 1, top + h // 2 - edge - 2), (left + w // 2 - edge - 2, top + h // 2 - edge - 2)):
                self.assertFalse(near(image.getpixel((int(x), int(y))), (255, 255, 255), 10), (margin, x, y))
            self.assertTrue(all(image.getpixel((x, y)) == (255, 255, 255) for x in range(w // 2) for y in range(0, h, 7)))

    def test_fold_guides_are_dotted_lines_through_the_middle(self):
        plain, guided = self.sheet(guides=False), self.sheet()
        w, h = guided.size
        line = [guided.getpixel((w // 2, y)) for y in range(4, h // 2 - 4)] + [guided.getpixel((x, h // 2)) for x in range(4, w // 2 - 4)]
        inked = sum(pixel != (255, 255, 255) for pixel in line)
        self.assertTrue(len(line) * 0.5 < inked < len(line), inked)           # dotted: ink with gaps between
        self.assertTrue(all(min(pixel) > 100 for pixel in line))          # light grey, so a crease hides it
        self.assertEqual({plain.getpixel((w // 2, y)) for y in range(4, h // 2 - 4)}, {(255, 255, 255)})

    def test_no_settings_and_every_default_make_the_same_card(self):
        first, second = self.card(), self.card(**DEFAULTS)
        with open(first["path"], "rb") as a, open(second["path"], "rb") as b:
            body = a.read()
            self.assertTrue(body.startswith(b"%PDF-"))
            self.assertEqual(body, b.read())
        self.assertEqual({k: v for k, v in first["props"].items()}, second["props"])
        with open(self.card()["path"], "rb") as again:
            self.assertEqual(again.read(), body)
        self.assertEqual(sorted(first["props"]), ["binding", "bytes", "card", "card_mm", "format", "pages", "panels",
                                                  "paper", "photo_dpi", "photos", "sheet_mm", "warnings"])

    def test_long_words_are_set_smaller_and_never_cut_off(self):
        message = " ".join(["Many happy returns of the day, with love from all of us."] * 12)
        for settings in ({"message": message}, {"message": "Supercalifragilisticexpialidocious" * 2},
                         {"front_text": "Congratulations on your graduation, Alexandra Montgomery-Smith!"},
                         {"inside_text": "Summer\\nin\\nthe\\nmountains\\nwith\\neveryone\\nwe\\nlove", "message": "Hi"}):
            with self.subTest(settings):
                self.assertIn("path", self.card(**settings))
                image = self.sheet({"front": self.front, "inside_left": self.inside}, guides=False, **settings)
                w, h, edge = image.width, image.height, 6 * PX
                for left, top in ((0, 0), (w // 2, 0), (w // 2, h // 2)):
                    # nothing in the white margin of a panel: no letter runs past its edge
                    for x in range(left, left + w // 2):
                        for y in list(range(top, top + edge - 1)) + list(range(top + h // 2 - edge + 1, top + h // 2)):
                            self.assertEqual(image.getpixel((x, y)), (255, 255, 255), (settings, x, y))
                    for y in range(top, top + h // 2, 3):
                        for x in list(range(left, left + edge - 1)) + list(range(left + w // 2 - edge + 1, left + w // 2)):
                            self.assertEqual(image.getpixel((x, y)), (255, 255, 255), (settings, x, y))
        error = self.card(message=" ".join(["far too many words for one small card"] * 400))
        self.assertIn("message does not fit on the inside right panel even at 6 points", error["message"])
        self.assertIn("Shorten it", error["message"])
        error = self.card(front_text="W" * 300)
        self.assertIn("front_text does not fit on the front", error["message"])

    def test_writing_from_other_languages(self):
        for text in ("Joyeux anniversaire, chère Zoë! Χρόνια πολλά! С днём рождения!", "Ünal'a: İyi ki doğdun ❤"):
            with self.subTest(text):
                done = self.card(message=text)
                if "fonts" not in str(done) and "message" in done and "empty boxes" in done["message"]:
                    self.skipTest("no installed font has a heart")
                self.assertIn("path", done)
        if not any(font.family.startswith(("Noto Naskh Arabic", "Noto Sans Arabic", "Arial", "FreeSerif"))
                   for font in typst.Fonts().fonts()):
            self.skipTest("no font for Persian is installed")
        done = self.card(message="تولدت مبارک\\nبا عشق، ۱۴۰۵", front_text="Happy Nowruz", binding="right")
        self.assertIn("path", done)
        self.assertEqual(done["props"]["panels"]["front"], "bottom left")
        plan = greeting_card.plan({"message": "تولدت مبارک 2027"}, {"front": self.front}, adapter._language)[3]
        self.assertEqual([p["lang"] for p in plan], ["", "", "", "fa"])
        error = self.card(message="A letter no font has: \u0378")
        self.assertIn("no font on this computer has these letters", error["message"])
        self.assertIn("--font", error["message"])

    def test_a_font_of_your_own(self):
        fonts = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(ADAPTER)))),
                             "conformance", "fixtures", "font")
        self.assertIn("path", self.card(font=os.path.join(fonts, "windows-names.ttf"), message="Hello"))
        broken = os.path.join(self.tmp, "broken.ttf")
        with open(broken, "wb") as f:
            f.write(b"not a font")
        self.assertIn("the font cannot be read", self.card(font=broken, message="Hello")["message"])

    def test_transparent_photos_show_the_paper(self):
        picture = Image.new("RGBA", (300, 400), (0, 0, 0, 0))
        ImageDraw.Draw(picture).rectangle([150, 0, 299, 399], fill=RED + (255,))
        clear = self.save(picture, "clear.png")
        image = self.sheet({"front": clear}, margin_mm=0, guides=False)
        w, h = image.size
        self.assertEqual(image.getpixel((w // 2 + w // 8, h // 2 + h // 4)), (255, 255, 255))
        self.assertTrue(near(image.getpixel((w - w // 8, h // 2 + h // 4)), RED))
        palette = quarters(300, 400).convert("P", palette=Image.ADAPTIVE, colors=4)
        palette.info["transparency"] = palette.getpixel((0, 0))
        image = self.sheet({"front": self.save(palette, "palette.png", transparency=palette.getpixel((0, 0)))},
                           margin_mm=0, guides=False)
        self.assertEqual(image.getpixel((w // 2 + w // 8, h // 2 + h // 8)), (255, 255, 255))
        self.assertTrue(near(image.getpixel((w - w // 8, h - h // 8)), YELLOW))

    def test_photos_turned_by_the_camera_stand_upright(self):
        # stored on its side, with the tag that tells a viewer to turn it a quarter clockwise
        stored = quarters(300, 400).transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[0x0112] = 6
        turned = self.save(stored, "turned.jpg", exif=exif.tobytes(), quality=95)
        image = self.sheet({"front": turned}, margin_mm=0, guides=False)
        w, h = image.size
        for (a, b), colour in zip(((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)), (RED, GREEN, BLUE, YELLOW)):
            self.assertTrue(near(image.getpixel((int(w / 2 + a * w / 2), int(h / 2 + b * h / 2))), colour), (a, b))

    def test_deep_and_unusual_pictures(self):
        deep = Image.new("I;16", (300, 400), 32768)
        image = self.sheet({"front": self.save(deep, "deep.png")}, margin_mm=0, guides=False)
        w, h = image.size
        self.assertTrue(near(image.getpixel((w * 3 // 4, h * 3 // 4)), (128, 128, 128), 6))
        cmyk = Image.new("CMYK", (300, 400), (0, 255, 255, 0))
        image = self.sheet({"front": self.save(cmyk, "cmyk.jpg")}, margin_mm=0, guides=False)
        self.assertTrue(near(image.getpixel((w * 3 // 4, h * 3 // 4)), (255, 0, 0), 60))
        webp = self.save(quarters(300, 400), "photo.webp", lossless=True)
        self.assertIn("path", self.card({"front": webp}))
        small = self.card({"front": self.save(quarters(40, 60), "small.png")})
        self.assertIn("may look soft", small["props"]["warnings"][0])
        big = Image.new("RGB", (4000, 3000), "white")
        props = self.card({"front": self.save(big, "big.jpg")})["props"]
        self.assertEqual((props["photo_dpi"], props["warnings"]), ({"front": 300}, []))

    def test_wrong_inputs_and_settings_stop_with_a_message(self):
        broken = os.path.join(self.tmp, "broken.jpg")
        with open(broken, "wb") as f:
            f.write(b"not a picture")
        frames = [Image.new("RGB", (20, 20), colour) for colour in ("red", "blue")]
        animation = os.path.join(self.tmp, "moving.gif")
        frames[0].save(animation, save_all=True, append_images=frames[1:])
        for call, words in (
                (dict(paper="a6"), "paper must be one of a4, letter, a5, a3"),
                (dict(card="square"), "card must be one of portrait, landscape"),
                (dict(binding="top"), "binding must be one of left, right"),
                (dict(photo_fit="stretch"), "photo_fit must be one of fill, whole"),
                (dict(margin_mm=21), "margin_mm must be a number from 0 to 20"),
                (dict(margin_mm=-1), "margin_mm must be a number from 0 to 20"),
                (dict(margin_mm=True), "margin_mm must be a number"),
                (dict(margin_mm="6"), "margin_mm must be a number"),
                (dict(paper="a5", margin_mm=20), "leaves too little room"),
                (dict(guides="yes"), "guides must be true or false"),
                (dict(color="red"), "color must be a colour such as #222222"),
                (dict(message=5), "message must be text"),
                (dict(photos={"front": broken}), "the front photo cannot be read"),
                (dict(photos={"front": animation}), "is an animation with 2 frames"),
                (dict(photos={"front": self.front, "inside_left": broken}), "the inside-left photo cannot be read"),
                (dict(photos={"front": self.front, "back": broken}), "the back photo cannot be read")):
            with self.subTest(call):
                photos = call.pop("photos", None)
                error = self.card(photos, **call)
                self.assertEqual(error["data"]["code"], "provider.failed")
                self.assertIn(words, error["message"])
        with self.assertRaisesRegex(ValueError, "needs a photo for its front"):
            greeting_card.write({}, {}, self.tmp)

    def assert_srgb(self, profile):
        self.assertTrue(profile, "the sRGB ICC profile is missing")
        parsed = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        self.assertEqual(profile[16:20], b"RGB ")
        self.assertIn("sRGB", ImageCms.getProfileDescription(parsed))

    def test_a_still_photo_with_several_views_prints_the_primary_one(self):
        primary = quarters(300, 400)
        second = Image.new("RGB", (300, 400), (0, 0, 0))
        for fmt, filename in (("MPO", "camera.jpg"), ("MPO", "stereo.mpo"), ("TIFF", "pages.tiff")):
            with self.subTest(filename=filename):
                photo = self.save(primary.copy(), filename, format=fmt, save_all=True, append_images=[second.copy()])
                with Image.open(photo) as opened:
                    self.assertEqual((opened.format, opened.n_frames), (fmt, 2))
                warnings = []
                file, _ = greeting_card._photo(photo, "front", self.tmp, (5, 7), True, warnings)
                self.assertEqual(file, "front.jpg")
                with Image.open(os.path.join(self.tmp, file)) as kept:
                    self.assertEqual(getattr(kept, "n_frames", 1), 1)
                    self.assertTrue(near(kept.convert("RGB").getpixel((kept.width // 4, kept.height // 4)), RED))
                    self.assert_srgb(kept.info.get("icc_profile"))
                self.assertEqual(len(warnings), 1)
                self.assertIn("2 still images", warnings[0])
                self.assertIn("primary image", warnings[0])

    def test_every_panel_prints_the_primary_view_upright(self):
        stored = quarters(400, 300).transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[0x0112] = 6
        photo = self.save(stored, "camera.jpg", format="MPO", save_all=True, quality=95, exif=exif.tobytes(),
                          append_images=[Image.new("RGB", stored.size, (0, 0, 0))])
        photos = {"front": photo, "inside_left": photo, "back": photo}
        done = self.card(photos)
        self.assertIn("path", done, done)
        notes = [w for w in done["props"]["warnings"] if "still images" in w]
        self.assertEqual(len(notes), 3)
        for name in ("front", "inside-left", "back"):
            self.assertTrue(any(w.startswith(f"the {name} photo holds 2 still images") for w in notes), notes)
        image = self.sheet(photos, margin_mm=0, guides=False)
        w, h = image.size
        for (a, b), colour in zip(((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)),
                                  (RED, GREEN, BLUE, YELLOW)):
            pixel = image.getpixel((int(w / 2 + a * w / 2), int(h / 2 + b * h / 2)))
            self.assertTrue(near(pixel, colour), (a, b, pixel))
        single = self.save(quarters(300, 400), "single.jpg")
        self.assertFalse(any("still images" in w for w in self.card({"front": single})["props"]["warnings"]))

    def test_real_animations_are_still_refused_and_single_frames_print(self):
        first, second = Image.new("RGB", (60, 80), RED), Image.new("RGB", (60, 80), BLUE)
        for fmt, ext in (("GIF", "gif"), ("WEBP", "webp"), ("PNG", "png")):
            with self.subTest(format=fmt):
                moving = self.save(first, f"moving.{ext}", format=fmt, save_all=True, append_images=[second],
                                   duration=100, loop=0)
                with self.assertRaisesRegex(ValueError, "the front photo is an animation with 2 frames"):
                    greeting_card._photo(moving, "front", self.tmp, (90, 120), True, [])
                for panel in ("front", "inside_left", "back"):
                    photos = {"front": self.front}
                    photos[panel] = moving
                    error = self.card(photos)
                    self.assertEqual(error["data"]["code"], "provider.failed")
                    self.assertIn(f"the {panel.replace('_', '-')} photo is an animation with 2 frames", error["message"])
                    self.assertIn("Save the frame you want as a PNG or JPEG first", error["message"])
                still = self.save(first, f"still.{ext}", format=fmt)
                done = self.card({"front": still})
                self.assertIn("path", done, done)
                self.assertFalse(any("still images" in w for w in done["props"]["warnings"]))

    def test_printed_photos_carry_the_srgb_profile(self):
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        tagged = self.save(quarters(300, 400), "tagged.jpg", icc_profile=srgb)
        untagged = self.save(quarters(400, 300), "untagged.jpg")
        stereo = self.save(quarters(320, 400), "stereo.jpg", format="MPO", save_all=True, icc_profile=srgb,
                           append_images=[Image.new("RGB", (300, 400), BLUE)])
        for panel in ("front", "inside-left", "back"):
            for photo in (tagged, untagged, stereo):
                with self.subTest(panel=panel, photo=os.path.basename(photo)):
                    file, _ = greeting_card._photo(photo, panel, self.tmp, (90, 120), True, [])
                    self.assertEqual(file, f"{panel}.jpg")
                    with Image.open(os.path.join(self.tmp, file)) as kept:
                        self.assert_srgb(kept.info.get("icc_profile"))
                        self.assertTrue(near(kept.getpixel((10, 10)), RED))

        done = self.card({"front": tagged, "inside_left": untagged, "back": stereo})
        objects = pdf_objects(done["path"])
        images = [(head, body) for head, body in objects.values() if b"/Subtype/Image" in head]
        self.assertEqual(len(images), 3)
        for head, body in images:
            self.assertIn(b"/DCTDecode", head)
            with Image.open(io.BytesIO(body)) as printed:
                self.assert_srgb(printed.info.get("icc_profile"))
            self.check_pdf_space(objects, head)
        expected = self.card()["props"]
        self.assertEqual(sorted(done["props"]), sorted(expected))

    def check_pdf_space(self, objects, head):
        space = re.search(rb"/ColorSpace *(\d+) 0 R", head)
        self.assertIsNotNone(space, head)
        icc = re.search(rb"/ICCBased *(\d+) 0 R", objects[int(space.group(1))][0])
        self.assertIsNotNone(icc)
        self.assert_srgb(objects[int(icc.group(1))][1])

    def test_other_colour_profiles_are_converted_to_srgb_and_keep_transparency(self):
        profile = swapped_profile()
        colour = (180, 60, 40)
        opaque = self.save(Image.new("RGB", (300, 400), colour), "wide.jpg", quality=95, icc_profile=profile)
        clear_picture = Image.new("RGBA", (300, 400), colour + (102,))
        clear_picture.putpixel((0, 0), (0, 0, 0, 0))
        clear = self.save(clear_picture, "wide.png", icc_profile=profile)
        palette = Image.new("P", (300, 400), 0)
        palette.putpalette(list(colour) + [0, 0, 0] + [0] * 762)
        palette.putpixel((0, 0), 1)
        paletted = self.save(palette, "wide-palette.png", icc_profile=profile, transparency=1)

        expected = ImageCms.profileToProfile(Image.new("RGB", (1, 1), colour), io.BytesIO(profile),
                                             ImageCms.createProfile("sRGB"), outputMode="RGB").getpixel((0, 0))
        self.assertFalse(near(expected, colour, 30))
        for photo, wanted in ((opaque, "front.jpg"), (clear, "front.png"), (paletted, "front.png")):
            with self.subTest(photo=os.path.basename(photo)):
                file, _ = greeting_card._photo(photo, "front", self.tmp, (5, 7), True, [])
                self.assertEqual(file, wanted)
                with Image.open(os.path.join(self.tmp, file)) as kept:
                    self.assert_srgb(kept.info.get("icc_profile"))
                    pixel = kept.convert("RGBA").getpixel((kept.width // 2, kept.height // 2))
                    self.assertTrue(near(pixel, expected, 8), (pixel, expected))
                    self.assertEqual(pixel[3], 102 if photo == clear else 255)

        objects = pdf_objects(self.card({"front": clear})["path"])
        images = [head for head, body in objects.values()
                  if b"/Subtype/Image" in head and b"/DeviceGray" not in head]
        self.assertEqual(len(images), 1)
        self.check_pdf_space(objects, images[0])

    def test_damaged_or_mismatched_colour_profiles_warn_and_still_print(self):
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        cases = (self.save(Image.new("RGB", (300, 400), RED), "damaged.jpg", icc_profile=b"not a profile"),
                 self.save(Image.new("L", (300, 400), 100), "mismatch.png", icc_profile=srgb))
        for photo in cases:
            with self.subTest(photo=os.path.basename(photo)):
                warnings = []
                file, _ = greeting_card._photo(photo, "front", self.tmp, (5, 7), True, warnings)
                self.assertEqual(len(warnings), 1, warnings)
                self.assertIn("colour profile", warnings[0])
                with Image.open(os.path.join(self.tmp, file)) as kept:
                    self.assert_srgb(kept.info.get("icc_profile"))
                    pixel = kept.convert("RGB").getpixel((5, 5))
                    self.assertTrue(near(pixel, RED if photo == cases[0] else (100, 100, 100), 8), pixel)
                self.assertIn("path", self.card({"front": photo}))

    def test_nothing_is_left_behind_but_the_card(self):
        done = self.card({"front": self.front, "inside_left": self.inside}, message="Hello")
        self.assertEqual(os.listdir(os.path.dirname(done["path"])), ["greeting-card.pdf"])
        self.assertEqual(done["props"]["photos"], 2)


if __name__ == "__main__":
    unittest.main()
