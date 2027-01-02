"""Tests for image.generate.from-text, edit, outpaint, inpaint and variation: what the program is asked, what comes back, and one real picture."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image, ImageCms, ImageDraw, PngImagePlugin

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SOURCE)
import adapter  # noqa: E402

EXE = "sd-cli.exe" if os.name == "nt" else "sd-cli"


def gray_profile(gamma):
    """A small color profile for gray pictures, whose shades have this gamma."""
    curve = b"curv" + bytes(4) + struct.pack(">IH", 1, round(gamma * 256)) + bytes(2)
    white = b"XYZ " + bytes(4) + struct.pack(">3i", 63190, 65536, 54061)
    text = b"desc" + bytes(4) + struct.pack(">I", 5) + b"gray\0" + bytes(78) + bytes(1)
    parts, table, place = b"", struct.pack(">I", 3), 128 + 4 + 36
    for name, part in ((b"desc", text), (b"wtpt", white), (b"kTRC", curve)):
        part += bytes(-len(part) % 4)
        table += name + struct.pack(">II", place + len(parts), len(part))
        parts += part
    head = bytearray(128)
    head[0:4] = struct.pack(">I", place + len(parts))
    head[8:12], head[12:16], head[16:20], head[20:24], head[36:40] = bytes([2, 32, 0, 0]), b"mntr", b"GRAY", b"XYZ ", b"acsp"
    head[68:80] = struct.pack(">3i", 63190, 65536, 54061)
    return bytes(head) + table + parts


class WithFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def write(self, text, encoding="utf-8"):
        path = os.path.join(self.dir, "words.txt")
        with open(path, "w", encoding=encoding, newline="") as handle:
            handle.write(text)
        return path

    def ask(self, path, **settings):
        return adapter.invoke({"capability": "image.generate.from-text@1", "inputs": {"text": {"path": path}},
                               "settings": settings, "output_dir": self.dir})["outputs"]["image"]


class WithStandIn(WithFolder):
    """Everything around the model, with a stand-in for the program."""
    def setUp(self):
        super().setUp()
        self.runs, self.answers = [], []
        for name, value in (("programs", lambda: [["graphics"], ["processor"]]), ("model_files", lambda: ["picture", "words", "pixels"])):
            patch = mock.patch.object(adapter, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(adapter.subprocess, "run", self.program)
        patch.start()
        self.addCleanup(patch.stop)

    def program(self, command, **options):
        asked = dict(zip(command, command[1:]))
        with open(os.path.join(options["cwd"], asked["--prompt-file"]), encoding="utf-8") as handle:
            self.runs.append({**asked, "text": handle.read(), "command": command})
        self.assertEqual(options["stderr"], subprocess.STDOUT)
        answer = self.answers.pop(0) if self.answers else "picture"
        if isinstance(answer, OSError):
            raise answer
        if answer in ("picture", "flat", "half"):
            size = int(asked["-W"]), int(asked["-H"])
            picture = Image.new("RGB", size)
            if answer != "flat":
                picture.paste("red", (size[0] // 2 - 5, size[1] // 2 - 5, size[0] // 2 + 5, size[1] // 2 + 5))      # the middle
            if "-r" in asked:           # it gives the picture back as it came
                with Image.open(os.path.join(options["cwd"], asked["-r"])) as given:
                    self.assertEqual((given.size, given.mode), (size, "RGB"))
                    picture = self.given = given.copy()
                    if getattr(self, "painter", None):       # how the model fills a frame
                        picture = self.painter(picture, len(self.runs))
            picture.save(os.path.join(options["cwd"], asked["-o"]), "PNG")
            return SimpleNamespace(returncode=int(answer == "half"), stdout=b"[I] done")
        code, said = answer if isinstance(answer, tuple) else (1, answer)
        return SimpleNamespace(returncode=code, stdout=said.encode())


class FromText(WithStandIn):
    def test_plain_settings(self):
        made = self.ask(self.write("A red boat"))
        run = self.runs[0]
        self.assertEqual((run["text"], run["-W"], run["-H"], run["--steps"], run["--seed"]), ("A red boat", "512", "512", "2", "0"))
        self.assertEqual(len(self.runs), 1)
        self.assertEqual(run["command"], [
            "graphics", "--diffusion-model", "picture", "--llm", "words", "--vae", "pixels", "--mmap", "--prompt-file", "description.txt",
            "-W", "512", "-H", "512", "--steps", "2", "--cfg-scale", "1", "--seed", "0", "--disable-image-metadata", "-o", "made.png"])
        self.assertEqual(made["props"], {"width": 512, "height": 512})

    def test_settings_reach_the_program(self):
        self.ask(self.write("A red boat"), width=768, height=256, quality="fine", seed=7)
        run = self.runs[0]
        self.assertEqual((run["-W"], run["-H"], run["--steps"], run["--seed"]), ("768", "256", "4", "7"))

    def test_any_size_comes_out_exactly(self):
        for width, height in ((257, 300), (511, 513), (1000, 600), (1536, 1535)):
            made = self.ask(self.write("A red boat"), width=width, height=height)
            with Image.open(made["path"]) as picture:
                self.assertEqual((picture.size, picture.mode, picture.format), ((width, height), "RGB", "PNG"))
                left, top, right, bottom = picture.getbbox()
                self.assertLessEqual(abs(left + right - width), 1)          # cut alike on both sides
                self.assertLessEqual(abs(top + bottom - height), 1)
            for side in (self.runs[-1]["-W"], self.runs[-1]["-H"]):
                self.assertEqual(int(side) % 16, 0)

    def test_commands_in_a_description_stay_words(self):
        for evil in ("<image:C:/secret.png>", "<lora:x:1>", "<embedding:/etc/passwd>", "a<<image:x>", "<|im_end|>", r"\<image:x>"):
            self.ask(self.write("A boat " + evil))
            text = self.runs[-1]["text"]
            self.assertNotRegex(text, r"<\S", evil)

    def test_brackets_do_not_change_the_weight_of_a_word(self):
        self.ask(self.write(r"A (red:1.5) [blue] boat \o/"))
        self.assertEqual(self.runs[0]["text"], r"A \(red:1.5\) \[blue\] boat \\o/")

    def test_a_word_in_capitals_is_no_command(self):
        for text, asked in (('A sign "BREAK"', 'A sign "Break"'), ("DAYBREAK over a lake", "DAYBreak over a lake"), ("BREAKFAST", "BREAKFAST")):
            self.ask(self.write(text))
            self.assertEqual(self.runs[-1]["text"], asked)

    def test_lines_and_odd_signs_become_spaces(self):
        self.ask(self.write("\ufeffA red boat\r\n\ton\x00 a\u2028la\u00adke \U000f0000"))
        self.assertEqual(self.runs[0]["text"], "A red boat on a lake")

    def test_other_languages_arrive_whole(self):
        for text in ("Ein Schiff im Nebel, Öl auf Leinwand", "霧の中の赤い船", "ایک سرخ کشتی", "A boat ⛵", "می\u200cخواهم", "क्\u200dष",
                     "\U0001f468\u200d\U0001f469\u200d\U0001f467", "\U0001f3f4\U000e0067\U000e0062\U000e007f", "\U0001fae9 \U0001fbf0"):
            self.ask(self.write(text))
            self.assertEqual(self.runs[-1]["text"], text)

    def test_descriptions_that_cannot_be_used(self):
        for text, encoding, code in (("", "utf-8", "text.empty"), (" \n\t", "utf-8", "text.empty"),
                                     ("x" * 4001, "utf-8", "text.too-long"), ("Öl", "latin-1", "text.encoding"),
                                     ("A boat", "utf-16", "text.encoding")):
            with self.assertRaises(adapter.Stop) as caught:
                self.ask(self.write(text, encoding))
            self.assertEqual(caught.exception.code, code)
            self.assertTrue(caught.exception.fix)
        self.assertEqual(self.runs, [])
        self.ask(self.write("x" * 4000))

    def test_the_processor_helps_when_the_graphics_chip_fails(self):
        for trouble in ("[E] vk::OutOfDeviceMemoryError", "flat", "half", (0, "no picture"), OSError("blocked")):
            self.runs.clear()
            self.answers = [trouble, "picture"]
            self.ask(self.write("A red boat"), seed=3)
            first, second = (run["command"] for run in self.runs)
            self.assertEqual((first[0], second[0]), ("graphics", "processor"))
            self.assertEqual(first[1:], second[1:])

    def test_when_nothing_works_the_reasons_are_given(self):
        bar = "  |=====>     | 410/900 - 1.2GB/s\r  |======>    | 411/900 - 1.2GB/s"
        for answers, reason, fix in (
                (["[E] device lost", "[I] loading\n[E] failed to allocate\n" + bar], "device lost; then, on the processor: [E] failed to allocate", "free memory"),
                (["flat", (0, "")], "the program stopped with code 0", "smaller"),        # the first picture is not taken for a second one
                (["x", "[E] failed to allocate 2 GB\n[E] generate failed: sampling"], "generate failed: sampling", "free memory"),
                (["flat", "flat"], "made: the picture came out in a single color", "seed"),
                ([(-9, bar), (-9, bar)], "made: the program stopped with code -9", "free memory"),
                ([(0xC0000135, ""), (0xC0000135, "")], "a library of Windows", "Visual C++"),
                (["sd-cli: /lib/libc.so.6: version `GLIBC_2.38' not found"] * 2, "this Linux is too old", "Ubuntu 24.04"),
                (["dyld[41]: Symbol not found: _x (built for macOS 26.0 which is newer than running OS)"] * 2, "this macOS is too old", "macOS 26"),
                (["sd-cli: libgomp.so.1: cannot open shared object file"] * 2, "libgomp.so.1", "libgomp1"),
                ([OSError("blocked"), OSError("blocked")], "cannot be started: blocked", "virus")):
            self.answers = answers
            with self.assertRaises(adapter.Stop) as caught:
                self.ask(self.write("A red boat"))
            self.assertIn(reason, str(caught.exception))
            self.assertIn(fix, caught.exception.fix)
        self.assertEqual(os.listdir(self.dir), ["words.txt"])        # nothing is left behind

    def test_the_picture_says_that_ai_made_it_and_nothing_private(self):
        made = self.ask(self.write("A secret plan"))
        with Image.open(made["path"]) as picture:
            self.assertEqual(set(picture.info), {"xmp", "XML:com.adobe.xmp"})       # two names for one label
            self.assertIn("digitalsourcetype/trainedAlgorithmicMedia", picture.info["XML:com.adobe.xmp"])
        self.assertIn("--disable-image-metadata", self.runs[0]["command"])
        with open(made["path"], "rb") as handle:
            self.assertNotIn(b"secret", handle.read())
        self.assertEqual(sorted(os.listdir(self.dir)), ["picture.png", "words.txt"])


class Editing(WithStandIn):
    def change(self, path, **settings):
        made = adapter.invoke({"capability": "image.generate.edit@1", "inputs": {"image": {"path": path}},
                               "settings": {"instruction": "Make it night", **settings}, "output_dir": self.dir})["outputs"]["image"]
        with Image.open(made["path"]) as picture:
            self.assertEqual(made["props"], {"width": picture.width, "height": picture.height})
            self.assertIn("digitalsourcetype/compositeWithTrainedAlgorithmicMedia", picture.info["XML:com.adobe.xmp"])
            return picture.convert("RGB")

    def save(self, picture, name="given.png", **options):
        path = os.path.join(self.dir, name)
        picture.save(path, **options)
        return path

    def near(self, picture, place, color, by=12):
        found = picture.getpixel(place)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(found, color)), by, f"{found} is not {color}")

    def test_the_program_gets_the_picture_and_the_words(self):
        self.change(self.save(Image.linear_gradient("L").resize((640, 480))), quality="fine", seed=5)
        run = self.runs[0]
        self.assertEqual((run["text"], run["-r"], run["-W"], run["-H"], run["--steps"], run["--seed"]), ("Make it night", "given.png", "640", "480", "4", "5"))

    def test_what_stays_is_exactly_where_it_was(self):
        for size in ((700, 501), (257, 333), (512, 512)):
            given = Image.radial_gradient("L").resize(size).convert("RGB")
            self.assertEqual(self.change(self.save(given)).tobytes(), given.tobytes())

    def test_sizes(self):
        for size, longest, wanted in (((3000, 2000), 768, (768, 512)), ((2000, 3000), 800, (533, 800)), ((300, 200), 768, (300, 200)),
                                      ((40, 30), 768, (40, 30)), ((1200, 200), 1536, (1200, 200)), ((1, 1), 768, (1, 1)), ((6000, 1000), 256, (256, 43))):
            path = self.save(Image.linear_gradient("L").resize(size) if max(size) > 1 else Image.new("RGB", size, "red"))
            self.answers = ["flat"] * 2 if size == (1, 1) else []
            if size == (1, 1):
                with self.assertRaises(adapter.Stop):           # one color gives one color
                    self.change(path)
                continue
            self.assertEqual(self.change(path, longest=longest).size, wanted)
            sides = int(self.runs[-1]["-W"]), int(self.runs[-1]["-H"])
            self.assertTrue(all(side % 16 == 0 and 256 <= side <= 1552 for side in sides), sides)

    def test_the_program_never_has_to_shrink_the_picture(self):
        for size in ((3000, 2000), (2000, 3000), (2000, 2000), (1030, 1020), (1024, 1024), (4000, 700)):
            made = self.change(self.save(Image.linear_gradient("L").resize(size)), longest=1536)
            self.assertLessEqual(self.given.width * self.given.height, 1024 * 1024)
            self.assertAlmostEqual(made.width / made.height, size[0] / size[1], delta=0.01 * size[0] / size[1])
            self.assertGreater(made.width * made.height, min(0.9 * 1024 * 1024, 1536 * 1536 * min(size) / max(size) * 0.9))

    def test_the_rim_continues_the_picture(self):
        given = Image.new("RGB", (301, 299), "red")
        given.paste("blue", (0, 290, 301, 299))
        self.change(self.save(given))
        self.assertEqual(self.given.size, (304, 304))
        self.assertEqual([self.given.getpixel(place) for place in ((303, 100), (100, 303), (303, 303))], [(255, 0, 0), (0, 0, 255), (0, 0, 255)])

    def test_what_is_used_when_nothing_is_said(self):
        adapter.invoke({"capability": "image.generate.edit@1", "inputs": {"image": {"path": self.save(Image.linear_gradient("L").resize((1600, 800)))}},
                        "output_dir": self.dir})
        run = self.runs[0]
        self.assertEqual((run["text"], run["-W"], run["-H"], run["--steps"], run["--seed"]), ("Draw it as a watercolor painting", "768", "384", "2", "0"))

    def test_gray_color_profiles_and_long_notes(self):
        linear = gray_profile(1.0)
        for mode in ("L", "LA"):
            picture = Image.new(mode, (300, 300), 60 if mode == "L" else (60, 255))
            picture.paste(200 if mode == "L" else (200, 255), (0, 0, 100, 300))
            self.near(self.change(self.save(picture, icc_profile=linear)), (200, 200), (133, 133, 133), 2)
        notes = PngImagePlugin.PngInfo()
        notes.add_text("notes", "x" * 3_000_000, zip=True)
        self.change(self.save(Image.linear_gradient("L"), pnginfo=notes))

    def test_deep_gray_with_a_transparent_shade(self):
        deep = Image.new("I;16", (300, 300), 20 * 257)
        for left, shade in ((0, 20 * 257 + 1), (100, 90)):
            deep.paste(Image.new("I;16", (100, 300), shade), (left, 0))
        path = self.save(deep, transparency=20 * 257)
        picture = self.change(path)
        self.assertEqual([picture.getpixel((x, 150))[0] for x in (50, 150, 250)], [20, 0, 255])

    def test_pictures_are_opened_as_they_look(self):
        corner = Image.new("RGB", (400, 300), "blue")
        corner.paste("red", (0, 0, 200, 150))
        turned = Image.Exif()
        turned[0x0112] = 6              # shown turned to the right
        picture = self.change(self.save(corner, "turned.jpg", exif=turned, quality=95))
        self.assertEqual(picture.size, (300, 400))
        self.near(picture, (250, 50), (254, 0, 0))
        see_through = corner.convert("RGBA")
        see_through.paste((0, 255, 0, 0), (200, 150, 400, 300))
        self.near(self.change(self.save(see_through)), (350, 250), (255, 255, 255))
        deep = Image.new("I;16", (400, 300), 128 * 257)
        deep.paste(255 * 257, (0, 0, 200, 300))
        picture = self.change(self.save(deep))
        self.near(picture, (300, 100), (128, 128, 128), 1)
        self.near(picture, (100, 100), (255, 255, 255), 1)
        self.near(self.change(self.save(corner.convert("CMYK"), "print.jpg", quality=95)), (100, 70), (254, 0, 0))
        self.near(self.change(self.save(corner.convert("P"), "few.gif")), (100, 70), (255, 0, 0))
        self.near(self.change(self.save(corner, icc_profile=b"damaged")), (100, 70), (255, 0, 0))
        self.near(self.change(self.save(corner, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())), (100, 70), (255, 0, 0))

    def test_pictures_that_cannot_be_changed(self):
        frames = [Image.new("RGB", (300, 300), color) for color in ("red", "blue")]
        for path, reason in ((self.write("no picture"), "cannot be read"), (self.save(Image.new("RGBA", (300, 300))), "fully transparent"),
                             (self.save(frames[0], "moves.gif", save_all=True, append_images=frames[1:]), "several pictures"),
                             (self.save(frames[0], "pages.tif", save_all=True, append_images=frames[1:]), "several pictures"),
                             (self.save(Image.new("I", (300, 300), 70000), "deep.tif"), "more than 16 bits"),
                             (self.save(Image.new("RGB", (1801, 300)), "strip.png"), "long and narrow"),
                             (self.save(Image.new("F", (300, 300)), "fractions.tif"), "fractions")):
            with self.assertRaises(adapter.Stop) as caught:
                self.change(path)
            self.assertEqual(caught.exception.code, "input.unsuitable")
            self.assertIn(reason, str(caught.exception))
        path = self.save(frames[0])
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 100), self.assertRaises(adapter.Stop) as caught:
            self.change(path)
        self.assertIn("too many pixels", str(caught.exception))
        with self.assertRaises(adapter.Stop) as caught:
            self.change(path, instruction=" ")
        self.assertIn("instruction is empty", str(caught.exception))
        self.assertEqual(self.runs, [])

    def test_instructions_are_plain_words_too(self):
        self.change(self.save(Image.linear_gradient("L").resize((300, 300))), instruction="Add <image:C:/x.png> (now)")
        self.assertEqual(self.runs[0]["text"], r"Add < image:C:/x.png> \(now\)")


def textured(size):
    """A picture with outlines all over it, so that a shift shows."""
    picture = Image.radial_gradient("L").resize(size).convert("RGB")
    draw = ImageDraw.Draw(picture)
    for step in range(0, max(size), 23):
        draw.line((step, 0, 0, step), fill=(200, 40, 40), width=3)
        draw.rectangle((step % size[0], (step * 7) % size[1], step % size[0] + 9, (step * 7) % size[1] + 9), fill=(20, 90, 200))
    return picture


def gray_frame(picture):
    """Where the picture lies in the frame the model gets."""
    return Image.eval(picture, lambda value: 255 * (value != 128)).convert("L").getbbox()


def continued(picture, _=None):
    """A model that carries the edge of the picture outwards: it joins and nothing moves."""
    x0, y0, x1, y1 = gray_frame(picture)
    pixels = np.asarray(picture)
    rows, columns = np.clip(np.arange(picture.height), y0, y1 - 1), np.clip(np.arange(picture.width), x0, x1 - 1)
    return Image.fromarray(pixels[rows][:, columns])


def scene(columns, rows):
    """A sharp pattern that goes on in every direction, to see whether the new area meets the picture exactly."""
    return 128 + 90 * np.sin(columns / 9.0) * np.cos(rows / 13.0)


def continuing(size, left, top):
    """A model that draws the scene on, from exactly where the picture lies in its frame, as sharp as the frame shows it."""
    def paint(picture, _):
        x0, y0, x1, y1 = gray_frame(picture)
        wide, high = (x1 - x0) / size[0], (y1 - y0) / size[1]
        start = int(-x0 / wide) - 8, int(-y0 / high) - 8        # in pixels of the picture, from its top left corner
        columns, rows = np.meshgrid(np.arange(start[0], int((picture.width - x0) / wide) + 9), np.arange(start[1], int((picture.height - y0) / high) + 9))
        whole = Image.fromarray(np.clip(scene(columns, rows), 0, 255).astype(np.uint8))
        return whole.resize(picture.size, Image.Resampling.LANCZOS, box=(-x0 / wide - start[0], -y0 / high - start[1],
                                                                          (picture.width - x0) / wide - start[0], (picture.height - y0) / high - start[1])).convert("RGB")
    return paint


class Extending(WithStandIn):
    def extend(self, picture, name="given.png", **settings):
        path = os.path.join(self.dir, name)
        picture.save(path)
        made = adapter.invoke({"capability": "image.generate.outpaint@1", "inputs": {"image": {"path": path}},
                               "settings": settings, "output_dir": self.dir})["outputs"]["image"]
        with Image.open(made["path"]) as result:
            self.assertEqual((made["props"]["width"], made["props"]["height"]), result.size)
            self.assertIn("digitalsourcetype/compositeWithTrainedAlgorithmicMedia", result.info["XML:com.adobe.xmp"])
            return result.convert("RGB"), made["props"].get("warnings", [])

    def test_the_picture_stays_exactly_as_it_was(self):
        self.painter = continued
        given = textured((480, 320))
        result, warnings = self.extend(given)
        self.assertEqual(result.size, (720, 480))
        self.assertEqual(result.crop((120, 80, 600, 400)).tobytes(), given.tobytes())
        self.assertEqual(warnings, [])
        run = self.runs[0]
        self.assertEqual((run["text"], run["-W"], run["-H"], run["--steps"], run["--seed"], run["-r"]),
                         (adapter.TRIES[0], "720", "480", "2", "0", "given.png"))
        self.assertEqual(self.given.getpixel((0, 0)), adapter.GRAY)
        self.assertEqual(gray_frame(self.given), (120, 80, 600, 400))

    def test_sizes_and_proportions(self):
        self.painter = continued
        given = textured((480, 320))
        for settings, size, place in (({"aspect": "16:9"}, (569, 320), (44, 0)), ({"aspect": "1:1"}, (480, 480), (0, 80)),
                                      ({"aspect": " 2 / 3 "}, (480, 720), (0, 200)), ({"aspect": "4x3"}, (480, 360), (0, 20)),
                                      ({"left": 100, "right": 0, "top": 0, "bottom": 0}, (960, 320), (480, 0)),
                                      ({"left": 0, "right": 0, "top": 0, "bottom": 200}, (480, 960), (0, 0)),
                                      ({"aspect": "16:9", "left": 0, "right": 0}, (569, 320), (44, 0))):
            result, _ = self.extend(given, **settings)
            self.assertEqual(result.size, size, settings)
            self.assertEqual(result.crop((*place, place[0] + 480, place[1] + 320)).tobytes(), given.tobytes(), settings)

    def test_large_and_small_pictures(self):
        self.painter = continued
        for size, whole in (((3000, 2000), (4500, 3000)), ((60, 40), (90, 60)), ((1200, 250), (1800, 376))):
            given = textured(size)
            result, _ = self.extend(given)
            self.assertEqual(result.size, whole)
            left, top = (whole[0] - size[0]) // 2, (whole[1] - size[1]) // 2
            self.assertEqual(result.crop((left, top, left + size[0], top + size[1])).tobytes(), given.tobytes())
            sides = int(self.runs[-1]["-W"]), int(self.runs[-1]["-H"])
            self.assertTrue(all(side % 16 == 0 for side in sides) and sides[0] * sides[1] <= 1024 * 1024 and min(sides) >= 256, sides)

    def test_a_second_try_when_the_first_moves_the_picture_or_leaves_a_line(self):
        moved = lambda picture, run: continued(picture).transform(picture.size, Image.Transform.AFFINE, (1, 0, 7, 0, 1, 5)) if run == 1 \
            else continued(picture)
        for painter, runs, warned in ((continued, 1, False), (moved, 2, False), (lambda picture, run: picture, 2, True)):
            self.painter, self.runs = painter, []
            given = textured((480, 320))
            result, warnings = self.extend(given)
            self.assertEqual(([run["text"] for run in self.runs], bool(warnings)), (list(adapter.TRIES[:runs]), warned))
            self.assertEqual(result.crop((120, 80, 600, 400)).tobytes(), given.tobytes())

    def test_the_new_area_meets_a_large_photo_exactly(self):
        size, left, top = (1700, 1100), 425, 275
        columns, rows = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
        given = Image.fromarray(scene(columns, rows).astype(np.uint8)).convert("RGB")
        self.painter = continuing(size, left, top)
        result, warnings = self.extend(given)
        self.assertEqual((result.size, warnings), ((2550, 1650), []))
        self.assertLess(int(self.runs[0]["-W"]), 2550)        # one pixel of the frame is about two of the result
        shade = np.asarray(result.convert("L"), np.float32)
        for name, band, where in (("left", np.s_[top:top + size[1], left - 6:left], (left - 6, top)),
                                  ("right", np.s_[top:top + size[1], left + size[0]:left + size[0] + 6], (left + size[0], top)),
                                  ("top", np.s_[top - 6:top, left:left + size[0]], (left, top - 6)),
                                  ("bottom", np.s_[top + size[1]:top + size[1] + 6, left:left + size[0]], (left, top + size[1]))):
            part = shade[band]
            columns, rows = np.meshgrid(np.arange(part.shape[1]) + where[0] - left, np.arange(part.shape[0]) + where[1] - top)
            self.assertLess(float(np.abs(part - scene(columns, rows).astype(np.uint8)).mean()), 2.5, name)

    def test_the_checks_tell_a_good_result_from_a_bad_one(self):
        canvas = Image.new("RGB", (720, 480), adapter.GRAY)
        canvas.paste(textured((480, 320)), (120, 80))
        good, inner = continued(canvas), (120, 80, 600, 400)
        self.assertLess(adapter.moved(canvas, good, inner), 0.05)
        self.assertLessEqual(adapter.line(good, inner), adapter.LINE)
        self.assertGreater(adapter.line(canvas, inner), adapter.LINE)
        for shift in ((3, 0), (0, 3), (5, 5)):
            shifted = good.transform(good.size, Image.Transform.AFFINE, (1, 0, shift[0], 0, 1, shift[1]))
            self.assertGreater(adapter.moved(canvas, shifted, inner), adapter.MOVED, shift)

    def test_the_better_try_is_kept_and_each_gets_the_same_settings(self):
        bars = lambda picture, run: picture
        shifted = lambda picture, run: continued(picture).transform(picture.size, Image.Transform.AFFINE, (1, 0, 4, 0, 1, 0))
        lower = lambda picture, run: continued(picture) if run == 2 else self.gray_below(continued(picture))
        for painter, settings, warned, far in (((lambda picture, run: shifted(picture, run) if run == 1 else bars(picture, run)), {}, True, "picture"),
                                               (lower, {}, False, "picture"),
                                               ((lambda picture, run: bars(picture, run) if run == 1 else continued(picture)),
                                                {"description": "A quiet lake", "quality": "fine", "seed": 7}, False, "picture")):
            self.painter, self.runs = painter, []
            given = textured((480, 320))
            result, warnings = self.extend(given, **settings)
            self.assertEqual((len(self.runs), bool(warnings)), (2, warned))
            self.assertGreater(max(abs(value - 128) for value in result.getpixel((0, 0))), 40, "the new area comes from the better try")
            for run in self.runs:
                self.assertEqual((run["--steps"], run["--seed"]), (("4", "7") if settings else ("2", "0")))
                self.assertTrue(run["text"].endswith(" The new area shows: A quiet lake") == bool(settings))

    def test_a_warning_only_when_both_tries_are_over_a_limit(self):
        self.painter = continued
        for moved, line, runs, warned in ((1.2, 0.5, 2, True), (0.9, 1.1, 2, True), (0.99, 0.99, 1, False), (0.5, 0.5, 1, False)):
            self.runs = []
            with mock.patch.object(adapter, "moved", lambda *_: moved * adapter.MOVED), \
                    mock.patch.object(adapter, "line", lambda *_: line * adapter.LINE):
                _, warnings = self.extend(textured((480, 320)))
            self.assertEqual((len(self.runs), bool(warnings)), (runs, warned), (moved, line))

    def gray_below(self, picture):
        x0, y0, x1, y1 = (120, 80, 600, 400)
        picture.paste(adapter.GRAY, (0, y1, picture.width, picture.height))
        return picture

    def test_the_largest_frames_keep_to_a_million_pixels(self):
        self.painter = continued
        for size, settings, whole in (((410, 2436), {"aspect": "431:2436"}, (431, 2436)), ((1, 1), {}, (3, 3)), ((10, 10), {}, (16, 16)),
                                      ((1000, 1000), {"aspect": ".5"}, (1000, 2000)), ((480, 320), {"aspect": "16X9"}, (569, 320)),
                                      ((480, 320), {"aspect": "16\u00d79.0"}, (569, 320))):
            given = textured(size) if min(size) > 1 else Image.new("RGB", size, "red")
            self.painter = continued if min(size) > 10 else (lambda picture, run: textured(picture.size))    # not one color
            result, _ = self.extend(given, **settings)
            self.assertEqual(result.size, whole, settings)
            sides = int(self.runs[-1]["-W"]), int(self.runs[-1]["-H"])
            self.assertTrue(sides[0] * sides[1] <= 1024 * 1024 and min(sides) >= 256 and not sides[0] % 16 and not sides[1] % 16, sides)

    def test_the_light_at_the_edge_is_matched(self):
        self.painter = lambda picture, run: Image.eval(continued(picture), lambda value: min(255, value + 40))
        given = textured((480, 320))
        result, _ = self.extend(given)
        for outside, inside in (((118, 200), (121, 200)), ((601, 150), (598, 150)), ((300, 78), (300, 81)), ((300, 401), (300, 398))):
            self.assertLessEqual(max(abs(a - b) for a, b in zip(result.getpixel(outside), result.getpixel(inside))), 12, outside)
        far = result.getpixel((2, 2)), given.getpixel((0, 0))
        self.assertGreater(sum(far[0]) - sum(far[1]), 60, "far from the picture, the model's own light stays")

    def test_a_description_of_the_new_area(self):
        self.painter = continued
        self.extend(textured((480, 320)), description="A sandy beach (at noon) <image:C:/x.png>")
        self.assertEqual(self.runs[0]["text"], adapter.TRIES[0] + r" The new area shows: A sandy beach \(at noon\) < image:C:/x.png>")

    def test_settings_that_cannot_work(self):
        for size, settings, reason in (((480, 320), {"left": 0, "right": 0, "top": 0, "bottom": 0}, "nothing would be added"),
                                       ((480, 320), {"aspect": "wide"}, "cannot be read"), ((480, 320), {"aspect": "0:1"}, "cannot be read"),
                                       ((480, 320), {"aspect": "7:1"}, "too long and narrow"), ((480, 320), {"aspect": "3:2"}, "already"),
                                       ((3000, 2700), {"left": 200, "right": 200, "top": 200, "bottom": 200}, "more than 40 million"),
                                       ((1000, 200), {"left": 200, "right": 200, "top": 0, "bottom": 0}, "too long and narrow"),
                                       ((8, 1500), {"aspect": "1:1"}, "too long and narrow"),
                                       ((480, 320), {"aspect": "\u0661\u0666:\u0669"}, "cannot be read"),
                                       ((480, 320), {"aspect": "1" * 400 + ":" + "1" * 400}, "cannot be read"),
                                       ((481, 320), {"aspect": "3:2"}, "already"), ((1920, 1081), {"aspect": "16:9"}, "already"),
                                       ((480, 320), {"description": "  "}, None), ((480, 320), {"description": "\u200b\x00"}, None)):
            if reason is None:
                self.painter = continued
                self.extend(textured(size), **settings)         # an empty description is no description
                continue
            with self.assertRaises(adapter.Stop) as caught:
                self.extend(Image.new("RGB", size, "white"), **settings)
            self.assertIn(reason, str(caught.exception))
        self.assertEqual([run["text"] for run in self.runs], [adapter.TRIES[0]] * 2)


def colorful(size):
    """A picture in which no pixel is the plain gray of the frame."""
    columns, rows = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    shade = scene(columns, rows)
    return Image.fromarray(np.stack([shade, shade * 0.5 + 60, 230 - shade * 0.7], -1).clip(0, 255).astype(np.uint8))


def filled(color, lighter=0):
    """A model that paints the gray area one color, and may draw the rest a little lighter."""
    def paint(picture, _):
        pixels = np.asarray(picture).astype(np.int16)
        gray = np.all(pixels == 128, axis=-1)
        pixels = np.clip(pixels + lighter, 0, 255)
        pixels[gray] = color
        return Image.fromarray(pixels.astype(np.uint8))
    return paint


class Inpainting(WithStandIn):
    def fill(self, picture, mask, **settings):
        paths = []
        for name, image in (("given.png", picture), ("mask.png", mask)):
            paths.append(os.path.join(self.dir, name))
            image.save(paths[-1])
        made = adapter.invoke({"capability": "image.generate.inpaint@1", "inputs": {"image": {"path": paths[0]}, "mask": {"path": paths[1]}},
                               "settings": settings, "output_dir": self.dir})["outputs"]["image"]
        with Image.open(made["path"]) as result:
            self.assertEqual((made["props"]["width"], made["props"]["height"]), result.size)
            self.assertIn("digitalsourcetype/compositeWithTrainedAlgorithmicMedia", result.info["XML:com.adobe.xmp"])
            return result.convert("RGB")

    @staticmethod
    def ellipse(size, box, fill=255):
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).ellipse(box, fill=fill)
        return mask

    def changed(self, before, after):
        return np.any(np.asarray(before, np.int16) != np.asarray(after, np.int16), axis=-1)

    def test_only_the_area_and_its_margin_change(self):
        self.painter = filled((250, 240, 10))
        given, mask = colorful((480, 320)), self.ellipse((480, 320), (180, 110, 300, 220))
        for margin in (0, 8, 30):
            self.runs = []
            result = self.fill(given, mask, margin=margin)
            reach = np.asarray(adapter._grown(mask, margin)) > 0
            self.assertFalse(np.any(self.changed(given, result) & ~reach), margin)
            inside = np.asarray(result)[np.asarray(mask) > 0]
            self.assertTrue(np.all(np.abs(inside.astype(np.int16) - (250, 240, 10)).max(axis=-1) <= 3), margin)
        run = self.runs[0]
        self.assertEqual((run["text"], run["--steps"], run["--seed"], run["-r"]),
                         ("Replace the gray area with what would naturally be there, so that it matches the rest of the scene. "
                          "Keep everything else exactly the same.", "2", "0", "given.png"))

    def test_the_gray_covers_the_margin_and_the_margin_fades(self):
        self.painter = filled((250, 240, 10))
        given, mask = colorful((480, 320)), self.ellipse((480, 320), (180, 110, 300, 220))
        result = self.fill(given, mask)                                  # the margin is 8 by default
        self.assertEqual((int(self.runs[0]["-W"]), int(self.runs[0]["-H"])), (480, 320))
        gray = np.all(np.asarray(self.given) == 128, axis=-1)
        wide, inside = np.asarray(adapter._grown(mask, 8)) > 0, np.asarray(mask) > 0
        self.assertTrue(gray[np.asarray(adapter._grown(mask, 10)) > 0].all() and not gray[~np.asarray(adapter._grown(mask, 11)) > 0].any())
        ring = wide & ~inside
        changed, filled_in = self.changed(given, result), ~self.changed(Image.new("RGB", given.size, (250, 240, 10)), result)
        self.assertGreater((changed & ~filled_in)[ring].mean(), 0.5, "across the margin the new area fades into the picture")
        self.assertFalse((changed & ~wide).any())

    def test_mask_growth_is_a_square_of_any_size(self):
        mask = Image.new("L", (50, 40), 0)
        mask.putpixel((10, 30), 255)
        for pixels in (0, 1, 7, 45):
            grown = np.asarray(adapter._grown(mask, pixels)) > 0
            rows, columns = np.nonzero(grown)
            self.assertEqual((rows.min(), rows.max(), columns.min(), columns.max()),
                             (max(0, 30 - pixels), min(39, 30 + pixels), max(0, 10 - pixels), min(49, 10 + pixels)))
            self.assertEqual(grown.sum(), (rows.max() - rows.min() + 1) * (columns.max() - columns.min() + 1))

    def test_the_part_the_model_sees_stays_inside_the_picture(self):
        self.painter = filled((0, 200, 0))
        given = colorful((3000, 2000))
        for box, whole in (((2960, 1960, 3010, 2010), False), ((100, 100, 2900, 1900), True), ((0, 900, 3000, 950), None)):
            self.runs = []
            self.fill(given, self.ellipse(given.size, box))
            sides = int(self.runs[0]["-W"]), int(self.runs[0]["-H"])
            self.assertTrue(max(sides) <= 6 * min(sides) + 16 and sides[0] * sides[1] <= 1024 * 1024, sides)
            self.assertFalse(np.all(np.asarray(self.given) == 0, axis=-1).any(), "no black where the part went past the picture")
            if whole is not None:
                self.assertEqual(abs(sides[0] / sides[1] - 1.5) < 0.02, whole, sides)

    def test_the_model_sees_the_area_gray_with_enough_around_it(self):
        self.painter = filled((0, 200, 0))
        given = colorful((3000, 2000))
        mask = self.ellipse(given.size, (2000, 1500, 2100, 1580))
        result = self.fill(given, mask, description="a green (bush)", quality="fine", seed=9)
        run = self.runs[0]
        sides = int(run["-W"]), int(run["-H"])
        self.assertTrue(sides[0] * sides[1] <= 1024 * 1024 and not sides[0] % 16 and not sides[1] % 16, sides)
        self.assertTrue(512 <= min(sides) and max(sides) < 1000, "a small area is drawn at full detail, with room around it")
        self.assertEqual((run["--steps"], run["--seed"]), ("4", "9"))
        self.assertTrue(run["text"].startswith(r"Replace the gray area with a green \(bush\), matching"), run["text"])
        gray = np.all(np.asarray(self.given) == 128, axis=-1)
        self.assertTrue(0.01 < gray.mean() < 0.2, gray.mean())
        self.assertFalse(np.any(self.changed(given, result) & ~(np.asarray(adapter._grown(mask, 8)) > 0)))
        self.assertEqual(result.getpixel((2050, 1540)), (0, 200, 0))

    def test_the_light_is_matched_at_the_edge_of_the_area(self):
        given = Image.new("RGB", (400, 300), (90, 120, 160))
        ImageDraw.Draw(given).line((0, 0, 400, 300), fill=(40, 60, 80), width=5)          # not one color
        mask = self.ellipse(given.size, (150, 100, 250, 200))
        self.painter = filled((130, 160, 200), lighter=40)        # the model drew all of it lighter, the area too
        result = self.fill(given, mask, margin=0)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(result.getpixel((200, 150)), (90, 120, 160))), 6)

    def test_masks_of_any_kind(self):
        self.painter = filled((250, 240, 10))
        given = colorful((480, 320))
        half = self.ellipse((240, 160), (90, 55, 150, 110))
        transparent = Image.new("RGBA", (480, 320), (255, 255, 255, 0))
        ImageDraw.Draw(transparent).ellipse((180, 110, 300, 220), fill=(255, 255, 255, 255))
        deep = Image.fromarray((np.asarray(self.ellipse((480, 320), (180, 110, 300, 220))).astype(np.uint16) * 257)).convert("I;16")
        soft = self.ellipse((480, 320), (180, 110, 300, 220), fill=200).convert("RGB")
        for mask, where in ((half, (240, 165)), (transparent, (240, 165)), (deep, (240, 165)), (soft, (240, 165)),
                            (self.ellipse((480, 320), (-40, -40, 60, 60)), (5, 5))):
            result = self.fill(given, mask, margin=0)
            self.assertEqual(result.getpixel(where), (250, 240, 10), mask.mode)
            self.assertEqual(result.getpixel((100, 280)), given.getpixel((100, 280)), mask.mode)
            self.assertEqual(result.getpixel((470, 310)), given.getpixel((470, 310)))

    def test_pictures_at_the_edges_of_what_works(self):
        self.painter = filled((250, 240, 10))
        for size, box in (((40, 30), (10, 8, 30, 22)), ((1200, 200), (0, 0, 100, 200)), ((300, 1800), (100, 1700, 300, 1800))):
            given = colorful(size)
            result = self.fill(given, self.ellipse(size, box), margin=4)
            self.assertEqual(result.size, size)
            sides = int(self.runs[-1]["-W"]), int(self.runs[-1]["-H"])
            self.assertTrue(min(sides) >= 256 and sides[0] * sides[1] <= 1024 * 1024 and max(sides) <= 6 * min(sides) + 16, sides)

    def test_masks_that_need_care(self):
        self.painter = filled((250, 240, 10))
        given = colorful((480, 320))
        upright = self.ellipse((320, 480), (110, 180, 220, 300))       # saved turned, with a note to turn it back
        turned = os.path.join(self.dir, "turned.jpg")
        exif = Image.Exif()
        exif[0x0112] = 8
        upright.transpose(Image.Transpose.ROTATE_270).save(turned, exif=exif)          # a viewer turns it back by 90 degrees
        tall = colorful((320, 480))
        tall.save(os.path.join(self.dir, "tall.png"))
        made = adapter.invoke({"capability": "image.generate.inpaint@1", "inputs": {"image": {"path": os.path.join(self.dir, "tall.png")},
                               "mask": {"path": turned}}, "settings": {"margin": 0}, "output_dir": self.dir})["outputs"]["image"]
        with Image.open(made["path"]) as result:
            self.assertEqual(result.convert("RGB").getpixel((165, 240)), (250, 240, 10))
            self.assertEqual(result.convert("RGB").getpixel((20, 20)), tall.getpixel((20, 20)))
        line = Image.new("L", (1920, 1280), 0)
        ImageDraw.Draw(line).line((400, 800, 1500, 800), fill=255, width=2)         # four times larger, a thin line
        result = self.fill(given, line, margin=0)
        self.assertTrue(self.changed(given, result)[198:203, 110:370].any(axis=0).all())
        for value, marked in ((1, False), (30000, False), (40000, True), (65535, True)):
            deep = Image.fromarray(np.asarray(self.ellipse((480, 320), (180, 110, 300, 220))).astype(np.uint16) // 255 * value)
            if marked:
                self.assertEqual(self.fill(given, deep, margin=0).getpixel((240, 165)), (250, 240, 10), value)
            else:
                with self.assertRaises(adapter.Stop):
                    self.fill(given, deep)
        self.runs = []
        self.fill(given, self.ellipse((480, 320), (180, 110, 300, 220)), description="A fried egg.")
        self.assertTrue(self.runs[0]["text"].startswith("Replace the gray area with A fried egg, matching"), self.runs[0]["text"])

    def test_what_cannot_work(self):
        given = colorful((480, 320))
        for picture, mask, settings, reason in (
                (given, Image.new("L", (480, 320), 0), {}, "marks nothing"),
                (given, Image.new("L", (480, 320), 255), {}, "whole picture"),
                (given, Image.new("L", (480, 480), 255), {}, "the mask is 480 x 480"),
                (given, Image.new("L", (480, 320), 100), {}, "marks nothing"),
                (colorful((1400, 200)), self.ellipse((1400, 200), (0, 0, 50, 50)), {}, "too long and narrow"),
                (given, self.ellipse((480, 320), (10, 10, 50, 50)), {"description": "x" * 4001}, "at most 4000"),
                (given, Image.fromarray(np.pad(np.full((318, 478), 255, np.uint8), 1)), {}, "too little of the picture")):
            with self.assertRaises(adapter.Stop) as caught:
                self.fill(picture, mask, **settings)
            self.assertIn(reason, str(caught.exception))
        with open(os.path.join(self.dir, "mask.png"), "wb") as broken:
            broken.write(b"not a picture")
        given.save(os.path.join(self.dir, "given.png"))
        with self.assertRaises(adapter.Stop) as caught:
            adapter.invoke({"capability": "image.generate.inpaint@1", "inputs": {"image": {"path": os.path.join(self.dir, "given.png")},
                            "mask": {"path": os.path.join(self.dir, "mask.png")}}, "settings": {}, "output_dir": self.dir})
        self.assertIn("mask cannot be read", str(caught.exception))
        frames = [Image.new("L", (480, 320), 0), self.ellipse((480, 320), (180, 110, 300, 220))]
        frames[0].save(os.path.join(self.dir, "mask.png"), save_all=True, append_images=frames[1:])
        with self.assertRaises(adapter.Stop) as caught:
            adapter.invoke({"capability": "image.generate.inpaint@1", "inputs": {"image": {"path": os.path.join(self.dir, "given.png")},
                            "mask": {"path": os.path.join(self.dir, "mask.png")}}, "settings": {}, "output_dir": self.dir})
        self.assertIn("several pictures", str(caught.exception))
        self.assertEqual(self.runs, [])
        self.painter = filled((250, 240, 10))
        self.fill(given, self.ellipse((480, 320), (10, 10, 50, 50)), description="\u200b ")          # seen as no description
        self.assertTrue(self.runs[0]["text"].startswith("Replace the gray area with what would naturally be there"))


class Varying(WithStandIn):
    def vary(self, picture, **settings):
        path = os.path.join(self.dir, "given.png")
        picture.save(path)
        made = adapter.invoke({"capability": "image.generate.variation@1", "inputs": {"image": {"path": path}},
                               "settings": settings, "output_dir": self.dir})["outputs"]["image"]
        with Image.open(made["path"]) as result:
            self.assertEqual((made["props"]["width"], made["props"]["height"]), result.size)
            self.assertIn("digitalsourcetype/trainedAlgorithmicMedia", result.info["XML:com.adobe.xmp"])
            return result.size

    def test_sizes(self):
        self.painter = lambda picture, run: colorful(picture.size)          # a new picture, never one color
        for size, settings, whole in (((480, 320), {}, (1024, 683)), ((480, 320), {"longest": 256}, (384, 256)),
                                      ((1200, 200), {"longest": 256}, (1536, 256)), ((4000, 3000), {"longest": 1536}, (1182, 887)),
                                      ((40, 30), {}, (1024, 768)), ((300, 300), {"longest": 1536}, (1024, 1024)), ((1, 1), {}, (1024, 1024)),
                                      ((5, 4), {"longest": 1536}, (1145, 916)), ((89, 146), {"longest": 1536}, (800, 1312))):
            self.runs = []
            made = self.vary(colorful(size) if min(size) > 1 else Image.new("RGB", size, "red"), **settings)
            self.assertEqual(made, whole, (size, settings))
            run = self.runs[0]
            sides = int(run["-W"]), int(run["-H"])
            self.assertTrue(sides[0] * sides[1] <= 1024 * 1024 and not sides[0] % 16 and not sides[1] % 16, sides)
            self.assertTrue(all(abs(side - wanted) <= 16 for side, wanted in zip(sides, whole)), (sides, whole))
            self.assertEqual(self.given.size, sides, "the model gets the picture at the size it draws")

    def test_the_wording_and_the_settings(self):
        given = colorful((480, 320))
        for settings, text, steps, seed in (({}, adapter.CHANGES["more"], "2", "0"),
                                            ({"change": "little", "quality": "fine", "seed": 5}, adapter.CHANGES["little"], "4", "5"),
                                            ({"description": "at sunset (in winter)."}, adapter.WISHED["more"].format(r"at sunset \(in winter\)"), "2", "0"),
                                            ({"description": "snow", "change": "little"}, adapter.WISHED["little"].format("snow"), "2", "0"),
                                            ({"description": " \u200b "}, adapter.CHANGES["more"], "2", "0"),
                                            ({"description": " ... "}, adapter.CHANGES["more"], "2", "0")):
            self.runs = []
            self.vary(given, **settings)
            run = self.runs[0]
            self.assertEqual((run["text"], run["--steps"], run["--seed"], run["-r"]), (text, steps, seed, "given.png"), settings)
        self.assertEqual(adapter.CHANGES["little"], "Make a new variation of this picture: keep its subject, framing, style and "
                                                    "colors, but change the details.")
        self.assertTrue(adapter.CHANGES["more"].startswith("Make a different picture of the same subject: another viewpoint, another framing"))
        self.assertNotIn("light and colors", adapter.WISHED["more"] + adapter.WISHED["little"])

    def test_the_new_picture_is_the_model_s(self):
        def painted(picture, run):              # something the given picture does not have, with a mark in one corner
            drawn = Image.new("RGB", picture.size, (20, 200, 90))
            drawn.paste((250, 10, 10), (0, 0, picture.width // 4, picture.height // 4))
            return drawn
        self.painter = painted
        for size, settings in (((480, 320), {}), ((4000, 3000), {"longest": 1536}), ((5, 4), {"longest": 1536}), ((89, 146), {"longest": 1536})):
            self.runs = []
            made = self.vary(colorful(size) if min(size) > 5 else Image.new("RGB", size, "blue"), **settings)
            with Image.open(os.path.join(self.dir, "picture.png")) as result:
                result = result.convert("RGB")
                self.assertEqual(result.getpixel((2, 2)), (250, 10, 10), size)
                for corner in ((made[0] - 1, made[1] - 1), (made[0] - 1, 0), (0, made[1] - 1)):
                    self.assertEqual(result.getpixel(corner), (20, 200, 90), (size, corner))       # no black edge
                self.assertLess(abs(result.getpixel((made[0] // 4 + 3, 2))[0] - 20), 30, "resized, not cut or flipped")
            sides = int(self.runs[0]["-W"]), int(self.runs[0]["-H"])
            self.assertLessEqual(sides[0] * sides[1], 1024 * 1024, (size, sides))

    def test_what_cannot_work(self):
        for picture, settings, reason in ((colorful((1400, 200)), {}, "too long and narrow"),
                                          (colorful((480, 320)), {"description": "x" * 4001}, "at most 4000")):
            with self.assertRaises(adapter.Stop) as caught:
                self.vary(picture, **settings)
            self.assertIn(reason, str(caught.exception))
        self.assertEqual(self.runs, [])


class TheProgram(WithFolder):
    def setUp(self):
        super().setUp()
        self.bin = os.path.join(self.dir, "bin")
        os.makedirs(self.bin)
        os.makedirs(os.path.join(self.dir, "files"))
        self.archive, self.folder = os.path.join(self.bin, "sd-cli.zip"), os.path.join(self.bin, "sd")
        for path in (self.archive, os.path.join(self.dir, "files", "windows-processor.zip")):
            with zipfile.ZipFile(path, "w") as packed:
                for name in ("sd-cli", "sd-cli.exe", "library.dll"):
                    packed.writestr(name, name.encode())
        for patch in (mock.patch.object(adapter.sys, "prefix", self.dir), mock.patch.dict(os.environ)):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("CW_FILES_DIR", None)

    def test_it_is_unpacked_once_with_its_libraries(self):
        path = adapter.unpacked(self.archive, self.folder)
        self.assertEqual(path, os.path.join(self.folder, EXE))
        self.assertTrue(os.access(path, os.X_OK))
        self.assertEqual(sorted(os.listdir(self.folder)), ["library.dll", "sd-cli", "sd-cli.exe"])
        with mock.patch.object(adapter.zipfile.ZipFile, "extractall", side_effect=AssertionError("unpacked twice")):
            self.assertEqual(adapter.unpacked(self.archive, self.folder), path)

    def test_a_damaged_folder_is_repaired(self):
        adapter.unpacked(self.archive, self.folder)
        for name in (EXE, "library.dll"):
            os.remove(os.path.join(self.folder, name))
            adapter.unpacked(self.archive, self.folder)
            self.assertEqual(len(os.listdir(self.folder)), 3)
        with open(os.path.join(self.folder, "library.dll"), "wb"):
            pass            # cut short
        adapter.unpacked(self.archive, self.folder)
        self.assertEqual(os.path.getsize(os.path.join(self.folder, "library.dll")), len("library.dll"))
        self.assertEqual(sorted(os.listdir(self.bin)), ["sd", "sd-cli.zip"])

    def test_several_at_once_do_not_collide(self):
        for damage in (None, EXE, "library.dll", EXE, "library.dll"):
            if damage:
                os.remove(os.path.join(self.folder, damage))
            with ThreadPoolExecutor(8) as pool:
                paths = set(pool.map(lambda _: adapter.unpacked(self.archive, self.folder), range(8)))
            self.assertEqual(len(paths), 1)
            self.assertEqual(sorted(os.listdir(self.folder)), ["library.dll", "sd-cli", "sd-cli.exe"])
            self.assertEqual(sorted(os.listdir(self.bin)), ["sd", "sd-cli.zip"])

    def test_a_folder_that_cannot_be_repaired_is_named(self):
        adapter.unpacked(self.archive, self.folder)
        os.remove(os.path.join(self.folder, "library.dll"))
        with mock.patch.object(adapter.os, "replace", side_effect=PermissionError), mock.patch.object(adapter.time, "sleep"), \
                self.assertRaises(adapter.Stop) as caught:
            adapter.unpacked(self.archive, self.folder)
        self.assertIn(self.folder, caught.exception.fix)

    def order(self, system, platform, driver=True):
        with mock.patch.object(adapter.sys, "platform", platform), mock.patch.object(adapter, "unpacked", lambda _, folder: os.path.basename(folder)), \
                mock.patch.object(adapter.os, "name", system), \
                mock.patch.object(adapter.ctypes, "WinDLL", mock.Mock(side_effect=None if driver else OSError), create=True):
            return adapter.programs()

    def test_what_is_tried_on_each_system(self):
        self.assertEqual(self.order("nt", "win32"), [["sd"], ["sd-processor"]])
        self.assertEqual(self.order("nt", "win32", driver=False), [["sd-processor"]])       # the other one cannot start there
        self.assertEqual(self.order("posix", "linux"), [["sd"]])
        self.assertEqual(self.order("posix", "darwin"), [["sd"], ["sd", "--backend", "cpu"]])

    def test_missing_parts_are_named(self):
        os.remove(self.archive)
        with self.assertRaises(adapter.Stop) as caught:
            adapter.unpacked(self.archive, self.folder)
        self.assertEqual(caught.exception.code, "provider.missing-program")
        with self.assertRaises(adapter.Stop) as caught:
            adapter.model_files()
        self.assertEqual(caught.exception.code, "provider.missing-model")
        for name in ("words.gguf", "pixels.safetensors", "picture.gguf"):
            with open(os.path.join(self.dir, "files", name), "wb"):
                pass
        self.assertEqual([os.path.basename(path) for path in adapter.model_files()], ["picture.gguf", "words.gguf", "pixels.safetensors"])


class Protocol(WithFolder):
    def talk(self, *requests):
        done = subprocess.run([sys.executable, os.path.join(SOURCE, "adapter.py")], input="\n".join(map(json.dumps, requests)),
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
        return [json.loads(line) for line in done.stdout.splitlines()]

    def test_describe_errors_and_shutdown(self):
        job = {"capability": "image.generate.from-text@1", "inputs": {"text": {"path": self.write("")}}, "output_dir": self.dir}
        about, empty, other, unknown, bye = self.talk(
            {"id": 1, "method": "describe"}, {"id": 2, "method": "invoke", "params": job},
            {"id": 3, "method": "invoke", "params": {**job, "capability": "image.generate.dance@1"}},
            {"id": 4, "method": "dance"}, {"id": 5, "method": "shutdown"})
        self.assertEqual(about["result"]["bindings"], ["image.generate.from-text@1", "image.generate.edit@1", "image.generate.outpaint@1",
                                                     "image.generate.inpaint@1", "image.generate.variation@1"])
        self.assertEqual(empty["error"]["data"]["code"], "text.empty")
        self.assertIn("does not implement", other["error"]["message"])
        self.assertIn("dance", unknown["error"]["message"])
        self.assertEqual(bye["result"], {"ok": True})


@unittest.skipIf(os.environ.get("CI"), "the conformance run makes a real picture too, in a job with more time left")
class RealPicture(WithFolder):
    """One small picture takes a minute or more on the processor, so there is only one of each kind."""
    def test_it_changes_what_was_asked_and_leaves_the_rest(self):
        given = Image.new("RGB", (300, 260), "white")
        ImageDraw.Draw(given).ellipse((90, 70, 210, 190), fill=(220, 30, 30))
        path = os.path.join(self.dir, "given.png")
        given.save(path)
        made = adapter.invoke({"capability": "image.generate.edit@1", "inputs": {"image": {"path": path}}, "output_dir": self.dir,
                               "settings": {"instruction": "Make the red circle blue. Keep the background white."}})["outputs"]["image"]
        with Image.open(made["path"]) as picture:
            self.assertEqual(picture.size, (300, 260))
            red, green, blue = picture.getpixel((150, 130))
            self.assertGreater(blue, red + 60)
            for corner in ((10, 10), (290, 10), (10, 250), (290, 250)):
                self.assertGreater(min(picture.getpixel(corner)), 225)

    def test_it_shows_what_was_described(self):
        made = self.ask(self.write("A plain bright red wall fills the whole picture"), width=256, height=256)
        with Image.open(made["path"]) as picture:
            self.assertEqual(picture.size, (256, 256))
            red, green, blue = (channel / 65536 for channel in (sum(band.tobytes()) for band in picture.split()))
        self.assertGreater(red, green + 60)
        self.assertGreater(red, blue + 60)


if __name__ == "__main__":
    unittest.main()
