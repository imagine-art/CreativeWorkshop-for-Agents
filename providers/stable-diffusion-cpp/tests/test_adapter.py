"""Tests for image.generate.from-text and image.generate.edit: what the program is asked, what comes back, and one real picture."""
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
        self.assertEqual(about["result"]["bindings"], ["image.generate.from-text@1", "image.generate.edit@1"])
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
