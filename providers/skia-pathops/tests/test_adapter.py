"""Provider tests for comic pages, run inside the tool's own environment.

    .cw/envs/skia-pathops/bin/python -I providers/skia-pathops/tests/test_adapter.py
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import comic  # noqa: E402
import page  # noqa: E402
from balloons import Balloon, mouths, place  # noqa: E402
from letters import Writer, runs  # noqa: E402
from script import read  # noqa: E402
from stop import Stop  # noqa: E402

RED, GREEN, BLUE, GREY = (200, 0, 0), (0, 200, 0), (0, 0, 200), (120, 120, 120)


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def pictures(self, *looks, names=None):
        path = os.path.join(self.folder, "in.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for n, look in enumerate(looks):
                image = look if isinstance(look, Image.Image) else Image.new("RGB", (600, 400), look)
                data = io.BytesIO()
                image.save(data, "PNG")
                archive.writestr(names[n] if names else f"{n + 1}.png", data.getvalue())
        return path

    def script(self, text, encoding="utf-8"):
        path = os.path.join(self.folder, "script.txt")
        with open(path, "wb") as f:
            f.write(text.encode(encoding))
        return path

    def draw(self, pictures, text=None, **settings):
        out = comic.draw(pictures, None if text is None else self.script(text), None, settings, self.folder)["image"]
        return Image.open(out["path"]).convert("RGB"), out["props"]

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)


class Script(Files):
    def test_kinds_places_and_panels(self):
        title, panels = read(self.script("TITLE: Bread\n\nCAPTION: Night.\nANNA (whispers, left): Hush!\nBen (30% 55%): What: now?\n\n-\n\n# a note\nSFX: Bang\nBEN (off): Hello\n  there\n"))
        self.assertEqual(title, "Bread")
        self.assertEqual([[(line.kind, line.who, line.text) for line in lines] for lines in panels],
                         [[("caption", "", "Night."), ("whisper", "anna", "Hush!"), ("speech", "ben", "What: now?")], [],
                          [("sound", "", "Bang"), ("off", "ben", "Hello there")]])
        self.assertEqual(panels[0][1].spot, (0.22, None))
        self.assertEqual(panels[0][2].spot, (0.3, 0.55))

    def test_a_sentence_with_a_colon_is_not_a_speaker(self):
        self.assertEqual(read(self.script("ANNA: Look. We need two things: bread\nand time. Remember this: hurry"))[1][0][0].text,
                         "Look. We need two things: bread and time. Remember this: hurry")

    def test_utf16(self):
        self.assertEqual(read(self.script("سارہ: سلام", "utf-16"))[1][0][0].text, "سلام")

    def test_mistakes_name_the_line(self):
        self.assertIn("line 2", self.stops("script.note", read, self.script("A: x\nB (sings): la")))
        self.assertIn("line 1", self.stops("script.empty", read, self.script("A:")))
        self.stops("script.encoding", read, self.script("A: caf\u00e9", "latin-1"))


class Panels(Files):
    def test_pictures_follow_their_names(self):
        found = page.pictures(self.pictures(RED, GREEN, BLUE, names=["p10.png", "p2.png", "__MACOSX/p1.png"]))
        self.assertEqual([image.getpixel((0, 0)) for image in found], [GREEN, RED])

    def test_bad_archives(self):
        self.stops("pictures.not-zip", page.pictures, self.script("no"))
        self.stops("pictures.none", page.pictures, self.pictures(RED, names=["a.txt"]))
        self.stops("pictures.too-many", page.pictures, self.pictures(*[RED] * 17))

    def deep(self, *files):
        path = os.path.join(self.folder, "deep.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for n, (kind, image) in enumerate(files):
                data = io.BytesIO()
                image.save(data, kind)
                archive.writestr(f"{n}.{kind.lower()}", data.getvalue())
        return path

    def test_gray_pictures_of_16_and_32_bits_keep_their_shades(self):
        shades = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
        whole = shades.astype(np.uint16) * 257
        big_endian = Image.frombytes("I;16B", (256, 8), whole.astype(">u2").tobytes())
        found = page.pictures(self.deep(("PNG", Image.fromarray(whole)), ("TIFF", big_endian), ("TIFF", Image.fromarray(whole.astype(np.int32))),
                                        ("TIFF", Image.fromarray(shades.astype(np.float32) / 255))))
        for name, picture in zip(("16-bit", "16-bit big-endian", "whole numbers", "decimals"), found, strict=True):
            with self.subTest(name):
                self.assertTrue(np.array_equal(np.asarray(picture), np.dstack([shades] * 3)))

    def test_clear_parts_of_a_16_bit_gray_picture_become_white(self):
        for clear, next_to_it in ((0, 1), (40000, 40001)):          # the neighbour has the same high byte
            with self.subTest(clear=clear):
                levels = np.full((20, 20), clear, np.uint16)
                levels[:, 10:] = next_to_it
                path = os.path.join(self.folder, "clear.zip")
                data = io.BytesIO()
                Image.fromarray(levels).save(data, "PNG", transparency=clear)
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr("0.png", data.getvalue())
                picture = page.pictures(path)[0]
                self.assertEqual(picture.getpixel((2, 2)), (255, 255, 255))
                self.assertEqual(picture.getpixel((15, 2)), (next_to_it >> 8,) * 3)

    def test_gray_values_without_a_known_brightness_are_refused(self):
        for mode, value in (("I", 70000), ("I", -1), ("F", 200.0), ("F", float("nan"))):
            with self.subTest(mode=mode, value=value):
                message = self.stops("pictures.unknown-brightness", page.pictures, self.deep(("TIFF", Image.new(mode, (20, 20), value))))
                self.assertIn("0.tiff", message)

    def test_rows(self):
        self.assertEqual(page.rows("2, 1", [1, 1, 1], 100, 100, 1), [2, 1])
        for wrong in ("2,2", "3,0", "a"):
            self.stops("setting.invalid", page.rows, wrong, [1, 1, 1], 100, 100, 1)
        self.assertEqual(page.rows("auto", [1.0] * 6, 200, 300, 0), [2, 2, 2])
        self.assertEqual(page.rows("auto", [2.0, 1.0, 1.0], 200, 200, 0), [1, 2])

    def test_panels_fill_the_page_without_touching(self):
        boxes, bottom = page.layout("2,3", [1.5, 1, 1, 0.7, 2], (10, 10, 210, 310), 6, False)
        self.assertAlmostEqual(bottom, 310)
        self.assertAlmostEqual(boxes[1][0] - boxes[0][2], 6)
        self.assertAlmostEqual(boxes[1][2], 210)
        self.assertAlmostEqual(boxes[2][1] - boxes[0][3], 6)
        mirrored, _ = page.layout("2,3", [1.5, 1, 1, 0.7, 2], (10, 10, 210, 310), 6, True)
        self.assertAlmostEqual(mirrored[0][2], 210)
        self.assertGreater(mirrored[0][0], mirrored[1][0])

    def test_a_crop_keeps_the_speaker(self):
        image = Image.new("RGB", (1000, 400), GREY)
        ImageDraw.Draw(image).rectangle((100, 100, 200, 300), fill=RED)
        look = page.detail(image)
        left, _, right, _ = page.crop(image, look, 1.0)
        self.assertLess(left, 100)
        left, _, right, _ = page.crop(image, look, 1.0, [(0.9, 0.5)])
        self.assertTrue(left < 900 < right <= 1000)

    def test_pages(self):
        for name, size in (("a4", (2480, 3508)), ("square", (2400, 2400))):
            image, props = self.draw(self.pictures(RED, GREEN), page=name)
            self.assertEqual((image.size, props["panels"], props["balloons"]), (size, 2, 0))
        image, _ = self.draw(self.pictures(RED, GREEN, BLUE), page="scroll")
        self.assertEqual(image.width, 1080)
        self.assertGreater(image.height, 1900)
        middle = [image.getpixel((540, round(image.height * at))) for at in (0.2, 0.5, 0.8)]
        self.assertEqual(middle, [RED, GREEN, BLUE])

    def test_manga_starts_at_the_right(self):
        pictures = self.pictures(RED, GREEN)
        for direction, colours in (("left-to-right", [RED, GREEN]), ("right-to-left", [GREEN, RED])):
            image, _ = self.draw(pictures, page="wide", rows="2", direction=direction)
            self.assertEqual([image.getpixel((round(image.width * at), image.height // 2)) for at in (0.25, 0.75)], colours)


class Words(Files):
    def placed(self, text, mirrored=False, look=None, size=20, panel=(0, 0, 900, 700)):
        lines = read(self.script(text))[1][0]
        balloons = [Balloon(line, Writer(), size, 450, True) for line in lines]
        spots = mouths(lines, panel, (0, 0, 1, 1), mirrored)
        fits = place(balloons, panel, np.ones((70, 90)) if look is None else look, spots, mirrored, 5)
        return balloons, spots, fits

    def test_balloons_do_not_touch_and_stay_inside(self):
        balloons, _, fits = self.placed("CAPTION: Later that day\nA: Is it done yet?\nB: Almost, but good bread takes time.\nA: You said that an hour ago.\nB: And it is still true!")
        self.assertTrue(fits)
        for n, one in enumerate(balloons):
            self.assertTrue(0 <= one.x and one.x + one.width <= 900 and 0 <= one.y and one.y + one.height <= 700)
            for other in balloons[n + 1:]:
                self.assertTrue(one.x + one.width <= other.x or other.x + other.width <= one.x or one.y + one.height <= other.y or other.y + other.height <= one.y)

    def test_they_are_read_in_order(self):
        for mirrored in (False, True):
            (one, two, three), _, fits = self.placed("A (left): One is first\nB (right): Two is second\nA: Three is last", mirrored)
            self.assertTrue(fits)
            for before, after in ((one, two), (two, three), (one, three)):
                later = after.centre[0] < before.centre[0] if mirrored else after.centre[0] > before.centre[0]
                self.assertTrue(after.y >= before.y + before.height * 0.8 or later)

    def test_a_mouth_stays_free(self):
        balloons, spots, _ = self.placed("A (50% 20%): Do not cover my face with all of these words, please")
        x, y = spots["a"]
        self.assertFalse(balloons[0].x < x < balloons[0].x + balloons[0].width and balloons[0].y < y < balloons[0].y + balloons[0].height)

    def test_it_looks_for_the_quiet_part(self):
        look = np.full((70, 90), 0.01)
        look[:, :50] = 1.0
        balloons, _, _ = self.placed("A (off): Over here", look=look)
        self.assertGreater(balloons[0].x, 480)

    def test_words_stay_inside_their_balloon(self):
        text = "I would like to know how long a sentence may be before it no longer fits into a balloon of this kind"
        for note in ("", " (shouts)", " (thinks)", " (whispers)"):
            balloons, spots, _ = self.placed(f"A{note}: {text}")
            shape = balloons[0].shape(None)
            for path in balloons[0].words():
                left, top, right, bottom = path.bounds
                for x in (left, right):
                    for y in (top, bottom):
                        self.assertTrue(shape.contains((x, y)), (note, x, y))
            self.assertEqual(" ".join(balloons[0].lines), text.upper())

    def test_a_balloon_and_its_tail_have_one_outline(self):
        for note, parts in (("", 1), (" (shouts)", 1), (" (whispers)", 1), (" (thinks)", 4)):       # a thought has three loose dots
            for spot in ("20% 80%", "80% 80%", "50% 90%"):
                balloons, spots, _ = self.placed(f"A ({spot}{note.replace(' (', ', ').rstrip(')')}): Down here!")
                shape = balloons[0].shape(spots["a"])
                self.assertEqual(len(list(shape.contours)), parts, (note, spot))
                self.assertTrue(shape.contains(balloons[0].centre))

    def test_the_tail_points_at_the_speaker(self):
        balloons, spots, _ = self.placed("A (20% 80%): Down here!")
        plain, tailed = balloons[0].shape(None).bounds, balloons[0].shape(spots["a"]).bounds
        self.assertGreater(tailed[3], plain[3] + 20)
        self.assertLess(tailed[3], spots["a"][1])
        balloons, spots, _ = self.placed("A (off): Not here!")
        self.assertEqual(balloons[0].shape(spots["a"]).bounds, balloons[0].shape(None).bounds)

    def test_numbers_in_urdu(self):
        self.assertEqual([piece.strip() for piece, _ in runs("روٹی کو 30 منٹ")], ["منٹ", "30", "روٹی کو"])
        image, props = self.draw(self.pictures(RED, GREEN), "سارہ: سلام\n\nعمر: کیا حال ہے؟", page="wide", rows="2")
        self.assertEqual(props["balloons"], 2)
        self.assertEqual(image.getpixel((round(image.width * 0.75), round(image.height * 0.8))), RED)


class Whole(Files):
    def test_the_words_are_on_the_page(self):
        plain, _ = self.draw(self.pictures(GREY))
        full, props = self.draw(self.pictures(GREY), "CAPTION: Night\nA: Hello there\nSFX: Boom")
        self.assertEqual(props["balloons"], 3)
        colours = {colour for _, colour in full.getcolors(1 << 24)}
        self.assertTrue({(255, 255, 255), (255, 243, 200), (255, 205, 0)} <= colours)
        self.assertNotIn((255, 205, 0), {colour for _, colour in plain.getcolors(1 << 24)})

    def test_letters_shrink_before_it_stops(self):
        pictures = self.pictures(*[GREY] * 4)
        _, props = self.draw(pictures, "A: " + "many words here " * 14 + "\nB: " + "and more of them " * 9, rows="2,2", text_size=3)
        self.assertLess(props["text_percent"], 3)
        self.assertIn("panel 2", self.stops("comic.too-much-text", self.draw, pictures, "A: Hi\n\nA: " + "far too many words " * 200))

    def test_it_stops_with_a_reason(self):
        pictures = self.pictures(GREY)
        self.stops("script.more-panels", self.draw, pictures, "A: one\n\nA: two")
        self.stops("font.missing-letter", self.draw, pictures, "A: 漢字")
        self.stops("setting.invalid", self.draw, pictures, background="blue-ish")

    def test_the_same_twice(self):
        pictures, text = self.pictures(GREY, RED), "TITLE: Twice\n\nA (thinks): Again?\n\nB (shouts): Again!"
        self.assertEqual(self.draw(pictures, text)[0].tobytes(), self.draw(pictures, text)[0].tobytes())

    def test_the_protocol(self):
        params = {"capability": "design.comic.page@1", "inputs": {"pictures": {"path": self.pictures(GREY)}}, "settings": {}, "output_dir": self.folder}
        asked = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": given}) + "\n" for n, (method, given) in enumerate((("describe", {}), ("invoke", params)), 1))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=asked, capture_output=True, text=True, encoding="utf-8", timeout=120)
        answers = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
        answers = {answer["id"]: answer for answer in answers if "id" in answer}
        self.assertEqual(answers[1]["result"]["bindings"], ["design.comic.page@1"])
        self.assertTrue(os.path.isfile(answers[2]["result"]["outputs"]["image"]["path"]))


if __name__ == "__main__":
    unittest.main()
