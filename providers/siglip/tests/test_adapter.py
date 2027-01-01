"""Tests for image.analyze.tags, with the real model and the sample pictures of this repository."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import numpy as np
from PIL import Image, ImageCms, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
PICTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image")
sys.path.insert(0, SOURCE)
import adapter  # noqa: E402


EXPECTED = {
    "codes.png": {"QR code": 0.95, "barcode": 0.86, "receipt": 0.21},
    "landscape.png": {"minimalist": 0.77, "hills": 0.67, "illustration": 0.61, "moon": 0.56, "sunset": 0.54},
    "sprites.png": {"pixel art": 0.79, "running": 0.74, "person": 0.39},
    "handwriting.png": {"handwriting": 0.74, "text": 0.32},
    "scroll-first.png": {"text": 0.76, "screenshot": 0.70},
}


def picture(name):
    return os.path.join(PICTURES, name)


class WordList(unittest.TestCase):
    def test_every_word_has_its_direction(self):
        words = adapter.built_in()
        self.assertGreater(len(words), 600)
        self.assertEqual(adapter._built_in_directions(words).shape, (len(words), 768))
        for word, (phrase, broader, shift) in words.items():
            self.assertEqual(word, word.strip())
            self.assertNotIn(word, broader)
            self.assertTrue(phrase and "" not in broader, word)
            self.assertLess(abs(shift), 9, word)

    def test_the_stored_directions_are_those_of_the_model(self):
        words = adapter.built_in()
        stored = adapter._built_in_directions(words)
        some = list(range(0, len(words), 90))
        fresh = adapter.read([list(words.values())[i][0] for i in some])
        self.assertGreater((fresh * stored[some]).sum(axis=1).min(), 0.99)

    def test_it_does_not_guess_about_people(self):
        """Work, faith, age or health cannot be seen, and a wrong guess hurts."""
        words = " ".join(adapter.built_in()).lower().split()
        for guess in ("doctor", "nurse", "soldier", "elderly", "ramadan", "diwali", "groom", "gorilla", "funeral"):
            self.assertNotIn(guess, words)

    def test_phrases_do_not_change_each_other(self):
        alone = adapter.read(["raccoon"])[0]
        np.testing.assert_array_equal(alone, adapter.read(["dog", "a red bicycle", "raccoon"])[2])

    def test_a_changed_list_is_noticed(self):
        words = adapter.built_in()
        words["something new"] = "something new", (), 0
        with self.assertRaisesRegex(ValueError, "make_words"):
            adapter._built_in_directions(words)


class Tags(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def save(self, image, name="picture.png", **options):
        path = os.path.join(self.dir, name)
        image.save(path, **options)
        return path

    def words(self, path, **settings):
        return {item["word"]: item["score"] for item in adapter.tags(path, settings)}

    def test_what_is_in_the_sample_pictures(self):
        for name, expected in {"codes.png": {"QR code", "barcode", "graphic"}, "landscape.png": {"hills", "landscape", "nature"},
                               "handwriting.png": {"handwriting"}, "sprites.png": {"pixel art"},
                               "scroll-first.png": {"text", "screenshot"}}.items():
            found = self.words(picture(name))
            self.assertLessEqual(expected, set(found), name)
            self.assertFalse({"dog", "pizza", "car", "wedding"} & set(found), name)

    def test_the_surest_come_first_and_within_the_limits(self):
        found = adapter.tags(picture("landscape.png"), {})
        scores = [item["score"] for item in found]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0.5 <= score <= 1 for score in scores))
        self.assertEqual(adapter.tags(picture("landscape.png"), {"most": 3}), found[:3])
        surer = adapter.tags(picture("landscape.png"), {"sure": 0.7})
        self.assertEqual(surer, [item for item in found if item["score"] >= 0.7])
        self.assertTrue(0 < len(surer) < len(found))
        self.assertEqual(adapter.tags(picture("landscape.png"), {"sure": 1}), [])
        self.assertEqual(len(adapter.tags(picture("landscape.png"), {"sure": 0, "most": 200})), 200)

    def test_broader_words(self):
        found = self.words(picture("codes.png"))
        self.assertEqual(found["graphic"], found["QR code"])
        self.assertNotIn("graphic", self.words(picture("codes.png"), broader=False))

    def test_raised_words_are_for_photos_only(self):
        words = {"person": ("a person", ("people",), 6.5), "street": ("street", (), -2.0), "diagram": ("diagram", ("graphic",), 0)}
        plain = adapter._chance(np.array([-9.0, -4.0, -20.0]), -4.0)
        photo = adapter.built_in_chances(words, np.array([-9.0, -4.0, -20.0]))
        self.assertGreater(photo[0], plain[0] + 0.3)
        self.assertLess(photo[1], plain[1] - 0.1)
        page = adapter.built_in_chances(words, np.array([-9.0, -4.0, -3.0]))
        self.assertLess(page[0], 0.5)

    def test_own_words(self):
        found = self.words(picture("codes.png"), words="a dog, QR Code;\n  qr code , sports car")
        self.assertEqual(list(found), ["QR Code"])
        self.assertEqual(self.words(picture("codes.png"), words="submarine, wedding cake"), {})
        self.assertEqual(adapter.own_words('dog\tcat\r\nblack dog\rbird\n"red  car"; DOG,\u201ccafé\u201d'),
                         ["dog", "cat", "black dog", "bird", "red car", "café"])
        self.assertEqual(adapter._tokens("jalapeño"), adapter._tokens("jalapeno"))

    def test_own_words_are_compared_with_the_best_of_both_lists(self):
        def along(*lengths):
            return np.array([[length] + [0] * 767 for length in lengths], np.float32)

        for built_in, best in ((0.05, 0.12), (0.14, 0.14)):
            with mock.patch.object(adapter, "look", lambda _: along(1)[0]), \
                    mock.patch.object(adapter, "read", lambda _: along(0.12, 0.10)), \
                    mock.patch.object(adapter, "_built_in_directions", lambda _: along(built_in, 0)):
                found = self.words(picture("codes.png"), words="one, two", sure=0)
            expected = adapter._chance(adapter.SCALE * 0.10 + adapter.BIAS, adapter.SCALE * best + adapter.BIAS)
            self.assertAlmostEqual(found["two"], expected, delta=0.002)

    def test_the_limits_are_as_described(self):
        self.assertEqual(len(self.words(picture("landscape.png"), sure=0)), 20)
        with mock.patch.object(adapter, "built_in_chances", lambda words, _: np.full(len(words), 0.5)):
            self.assertEqual(len(self.words(picture("codes.png"), sure=0.5, most=7)), 7)

    def test_scores_stay_what_they_were_measured_to_be(self):
        """The scores were fitted on photos. A change in how pictures are prepared or values are counted shows here."""
        for name, words in EXPECTED.items():
            found = self.words(picture(name), sure=0.1, most=200)
            for word, score in words.items():
                self.assertAlmostEqual(found.get(word, 0), score, delta=0.04, msg=f"{name} {word}")

    def test_an_own_word_scores_like_the_same_built_in_word(self):
        built_in, own = self.words(picture("codes.png"))["QR code"], self.words(picture("codes.png"), words="QR code")["QR code"]
        self.assertAlmostEqual(built_in, own, delta=0.02)

    def test_the_same_picture_in_other_files(self):
        """Depth, colour kind, transparency and the turned storage of phones do not change what is in it."""
        with Image.open(picture("landscape.png")) as opened:
            plain = opened.convert("RGB")
        expected = set(list(self.words(self.save(plain)))[:4])
        exif = Image.Exif()
        exif[0x0112] = 6
        clear = Image.new("RGBA", plain.size)
        clear.paste(plain, (0, 0))
        for name, image, options in (("a.jpg", plain, {"quality": 95}), ("b.jpg", plain.convert("CMYK"), {"quality": 95}),
                                     ("c.png", clear, {}), ("d.gif", plain, {}),
                                     ("e.jpg", plain.transpose(Image.Transpose.ROTATE_90), {"exif": exif, "quality": 95}),
                                     ("f.webp", plain, {"save_all": True, "append_images": [Image.new("RGB", plain.size)]})):
            self.assertLessEqual(expected, set(self.words(self.save(image, name, **options))), name)

    def test_deep_greys_are_neither_white_nor_black(self):
        grey = np.asarray(Image.open(picture("landscape.png")).convert("L"))
        expected = adapter.look(adapter.open_picture(self.save(Image.fromarray(grey))))
        stray = (grey / 255).astype(np.float32)
        stray[3, 3], stray[9, 9] = 3, np.nan
        for name, values in (("deep.png", grey.astype(np.uint16) * 257), ("part.tif", (grey / 255).astype(np.float32)),
                             ("stray.tif", stray),
                             ("eight.tif", grey.astype(np.int32)), ("float255.tif", grey.astype(np.float32))):
            seen = adapter.look(adapter.open_picture(self.save(Image.fromarray(values), name)))
            self.assertGreater(float(seen @ expected), 0.99, name)

    def test_deep_png_transparency_uses_the_original_sample(self):
        for key in (0, 32896, 65535):
            with self.subTest(key=key):
                samples = np.array([[key, 10000, 32897, 65534]], dtype=np.uint16)
                seen = adapter.open_picture(self.save(Image.fromarray(samples), transparency=key))
                self.assertEqual(list(seen.convert("L").get_flattened_data()), [255, 39, 128, 255])
        blank = Image.fromarray(np.full((8, 8), 32896, dtype=np.uint16))
        with self.assertRaisesRegex(adapter.Unsuitable, "fully transparent"):
            adapter.open_picture(self.save(blank, transparency=32896))

    def test_sixteen_bits_keep_their_range_however_dark_they_are(self):
        for value, expected in ((255, 1), (4095, 16), (16383, 64), (32768, 128), (65535, 255)):
            path = self.save(Image.fromarray(np.full((30, 40), value, np.uint16)))
            self.assertEqual(adapter.open_picture(path).getpixel((5, 5)), (expected,) * 3, value)

    def test_transparent_parts_are_white_and_profiles_are_used(self):
        half = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
        half.paste((255, 0, 0, 255), (0, 0, 20, 20))
        seen = adapter.open_picture(self.save(half))
        self.assertEqual([seen.getpixel((5, 5)), seen.getpixel((30, 5))], [(255, 0, 0), (255, 255, 255)])
        white = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
        white.paste((255, 255, 255, 255), (0, 0, 20, 20))
        seen = adapter.open_picture(self.save(white))                       # a white logo would vanish on white
        self.assertEqual([seen.getpixel((5, 5)), seen.getpixel((30, 5))], [(255, 255, 255), (128, 128, 128)])
        seen = adapter.open_picture(self.save(half.quantize(), "few.png"))
        self.assertEqual(seen.getpixel((30, 5)), (255, 255, 255))
        swapped = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        swapped = swapped.replace(b"rXYZ", b"?XYZ").replace(b"bXYZ", b"rXYZ").replace(b"?XYZ", b"bXYZ")
        red, _, blue = adapter.open_picture(self.save(Image.new("RGB", (9, 9), (220, 60, 50)), icc_profile=swapped)).getpixel((4, 4))
        self.assertGreater(blue, red + 100)

    def test_a_picture_of_one_colour_has_no_keywords(self):
        for colour in ("white", "black", "#3366cc"):
            plain = Image.new("RGB", (90, 60), colour)
            self.assertEqual(self.words(self.save(plain)), {})
        speck = Image.new("RGB", (2000, 1500), "white")
        speck.putpixel((400, 400), (254, 255, 255))
        self.assertEqual(self.words(self.save(speck)), {})

    def ask(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.analyze.tags@1", "inputs": {"image": {"path": path}}, "settings": settings, "output_dir": self.dir}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(SOURCE, "adapter.py")],
                                          input=json.dumps(request) + "\n", capture_output=True, text=True, encoding="utf-8",
                                          check=True).stdout)
        return reply["result"]["outputs"]["tags"] if "result" in reply else reply["error"]["data"]

    def test_the_file_and_that_it_is_the_same_twice(self):
        made = []
        for _ in range(2):
            answer = self.ask(picture("codes.png"))
            with open(answer["path"], encoding="utf-8") as handle:
                made.append(handle.read())
        self.assertEqual(*made)
        data = json.loads(made[0])
        self.assertEqual(data["count"], len(data["tags"]))
        self.assertEqual(data["keywords"], ", ".join(item["word"] for item in data["tags"]))
        self.assertEqual(answer["props"]["count"], data["count"])

    def deep(self, rows, key, turned=False):
        """Writes a PNG with 16 bits for each colour, in which one colour means see-through."""
        rows = np.array(rows, ">u2")
        parts = [(b"IHDR", struct.pack(">IIBBBBB", rows.shape[1], rows.shape[0], 16, 2, 0, 0, 0)), (b"tRNS", struct.pack(">3H", *key)),
                 (b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in rows))), (b"IEND", b"")]
        if turned:
            exif = Image.Exif()
            exif[274] = 6
            parts.insert(1, (b"eXIf", exif.tobytes()[6:]))
        path = os.path.join(self.dir, "deep.png")
        with open(path, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n")
            for name, data in parts:
                handle.write(struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data)))
        return path

    def test_a_see_through_deep_colour_is_only_that_colour(self):
        key = (51400, 3084, 1285)
        almost = [(51401, 3084, 1285), (51400, 3085, 1285), (51400, 3084, 1284), (0, 0, 0)]
        for turned in (False, True):
            path = self.deep([[key, *almost]], key, turned)
            with mock.patch.object(Image, "composite", wraps=Image.composite) as made:
                adapter.open_picture(path)
            self.assertEqual(list(made.call_args.args[2].tobytes()), [0, 255, 255, 255, 255], turned)
        with self.assertRaisesRegex(adapter.Unsuitable, "fully transparent"):
            adapter.open_picture(self.deep([[key, key]], key))

    def test_an_uncompressed_tiff_is_turned_too(self):
        grey = Image.fromarray(np.add.outer(np.arange(54), np.arange(90)).astype(np.uint8))
        for turn in range(1, 9):
            noted = grey.copy()
            noted.getexif()[274] = turn
            upright = ImageOps.exif_transpose(noted).convert("RGB")
            self.assertEqual(upright.size, (54, 90) if turn > 4 else (90, 54))
            for how in ("raw", "tiff_lzw"):
                path = self.save(grey, "scan.tif", compression=how, tiffinfo={274: turn})
                seen = adapter.open_picture(path)
                self.assertEqual((seen.size, seen.tobytes()), (upright.size, upright.tobytes()), (turn, how))

    def test_a_poster_before_an_animation_is_not_used(self):
        poster, moving = Image.new("RGBA", (9, 9), (0, 0, 0, 0)), [Image.new("RGBA", (9, 9), colour) for colour in ("red", "blue")]
        path = self.save(poster, "poster.png", save_all=True, default_image=True, append_images=moving)
        self.assertEqual(adapter.open_picture(path).getpixel((4, 4)), (255, 0, 0))
        path = self.save(moving[0], "none.png", save_all=True, append_images=moving[1:])
        self.assertEqual(adapter.open_picture(path).getpixel((4, 4)), (255, 0, 0))

    def test_what_cannot_be_used_is_refused_with_a_reason(self):
        broken = os.path.join(self.dir, "broken.png")
        with open(broken, "wb") as handle:
            handle.write(b"no picture")
        good = picture("codes.png")
        for words, path, settings in (
                ("cannot be read as a picture", broken, {}), ("fully transparent", self.save(Image.new("RGBA", (9, 9))), {}),
                ("no words", good, {"words": " , ;"}), ("cannot read '狗'", good, {"words": "dog, 狗"}),
                ("too long", good, {"words": "dog " * 60}), ("500 is the most", good, {"words": ",".join(f"w{i}" for i in range(501))})):
            answer = self.ask(path, **settings)
            self.assertEqual(answer.get("code"), "input.unsuitable", words)
            self.assertIn(words, answer["message"])
            self.assertTrue(answer["fix"])


if __name__ == "__main__":
    unittest.main()
