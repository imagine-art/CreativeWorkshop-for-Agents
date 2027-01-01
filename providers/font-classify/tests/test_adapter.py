"""Tests for image.analyze.font-identify: finding the words, putting the answers together, and the real model."""
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
SAMPLES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image")
LETTERING = os.path.join(SAMPLES, "lettering.png")
sys.path.insert(0, SOURCE)
import adapter  # noqa: E402


class WithFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def save(self, image, name="picture.png", **options):
        path = os.path.join(self.dir, name)
        image.save(path, **options)
        return path

    def run_on(self, path, **settings):
        result = adapter.invoke({"capability": "image.analyze.font-identify@1", "inputs": {"image": {"path": path}},
                                 "settings": settings, "output_dir": self.dir})["outputs"]["fonts"]
        with open(result["path"], encoding="utf-8") as handle:
            return json.load(handle)["fonts"], result["props"]


def drawn(text, size=60, paper="white", ink="black", around=30):
    font = ImageFont.load_default(size)
    left, top, right, bottom = ImageDraw.Draw(Image.new("L", (9, 9))).multiline_textbbox((0, 0), text, font=font, spacing=size // 2)
    picture = Image.new("RGB", (int(right - left) + 2 * around, int(bottom - top) + 2 * around), paper)
    ImageDraw.Draw(picture).multiline_text((around - left, around - top), text, font=font, fill=ink, spacing=size // 2)
    return picture


class TheList(unittest.TestCase):
    def test_every_answer_of_the_model_has_a_family_or_none(self):
        with open(os.path.join(SOURCE, "fonts.json"), encoding="utf-8") as handle:
            known = json.load(handle)
        self.assertEqual(len(known["classes"]), 3473)
        self.assertEqual(set(known["classes"]), set(range(-2, len(known["families"]))))        # -1 is gone, -2 has no Latin letters
        names = [family[0] for family in known["families"]]
        twins = {family[0]: family[2] for family in known["families"] if len(family) > 2}
        every = names + [name for group in twins.values() for name in group]
        self.assertEqual(len(every), len(set(every)))
        self.assertIn("Noto Sans Mongolian", twins["Noto Sans"])
        self.assertIn("Bungee Inline", names)            # looks different, so it stays on its own
        self.assertLess(set(known["without_page"]), set(names))
        self.assertLessEqual({"Lobster", "Cormorant Garamond", "Press Start 2P", "Open Sans"}, set(names))
        self.assertFalse({"Adobe Blank", "Redacted", "Noto Color Emoji", "Flow Block"} & set(names))
        self.assertEqual({family[1] for family in known["families"]}, {"sans serif", "serif", "display", "handwriting", "monospace"})


class Words(unittest.TestCase):
    def test_tightly_cropped_word_on_plain_paper(self):
        for text in ("Sale", "SALE"):
            with self.subTest(text=text):
                pieces, photo = adapter.words(drawn(text, around=0))
                self.assertFalse(photo)
                reference, _ = adapter.words(drawn(text))
                np.testing.assert_array_equal(np.asarray(pieces[0]), np.asarray(reference[0]))

    def test_any_margin_gives_the_same_word(self):
        for size in (60, 200):
            for kind, options in (("PNG", {}), ("JPEG", {"quality": 90})):
                found = []
                for around in (0, 1, 2, 3, 5, 24):
                    with self.subTest(size=size, kind=kind, around=around):
                        saved = io.BytesIO()
                        drawn("Sale", size, around=around).save(saved, kind, **options)
                        pieces, photo = adapter.words(Image.open(saved).convert("RGB"))
                        self.assertFalse(photo)                     # and so no warning about the background
                        found.append(pieces)
                        self.assertEqual(len(pieces), len(found[0]))
                        self.assertLess(max(abs(a / b - 1) for a, b in zip(pieces[0].size, found[0][0].size)), 0.05)

    def test_tightly_cropped_jpeg(self):
        for text, paper, ink in (("Sale", "white", "black"), ("SALE", "navy", "white"), ("mill", (240, 225, 190), (120, 30, 30))):
            for quality in (90, 60):
                with self.subTest(text=text, paper=paper, quality=quality):
                    sizes = []
                    for around in (0, 30):
                        saved = io.BytesIO()
                        drawn(text, paper=paper, ink=ink, around=around).save(saved, "JPEG", quality=quality)
                        pieces, photo = adapter.words(Image.open(saved).convert("RGB"))
                        self.assertFalse(photo)
                        sizes.append([piece.size for piece in pieces])
                    self.assertEqual(len(sizes[0]), len(sizes[1]))
                    self.assertLess(max(abs(a / b - 1) for a, b in zip(sizes[0][0], sizes[1][0])), 0.06)

    def test_the_same_words_on_any_plain_background(self):
        expected, photo = adapter.words(drawn("Summer\nSale"))
        self.assertEqual((len(expected), photo), (6, False))            # two words, and their halves
        for paper, ink in (("black", "white"), ("gold", "darkred"), ("navy", "white"), ("gray", "white"), ("tomato", "black")):
            pieces, photo = adapter.words(drawn("Summer\nSale", paper=paper, ink=ink))
            self.assertEqual((len(pieces), photo), (6, False), paper)
            for piece, one in zip(pieces, expected):
                self.assertLess(max(abs(a / b - 1) for a, b in zip(piece.size, one.size)), 0.1, paper)
                near = np.asarray(piece.resize(one.size).convert("L"), np.float32) - np.asarray(one.convert("L"), np.float32)
                self.assertLess(abs(near).mean(), 14, paper)

    def test_a_piece_is_dark_on_white_with_room_around_it(self):
        piece = np.asarray(adapter.words(drawn("Hand", paper="navy", ink="gold"))[0][0].convert("L"))
        room = int(0.15 * piece.shape[0])
        for edge in (piece[:room], piece[-room:], piece[:, :room], piece[:, -room:]):
            self.assertGreater(edge.min(), 250)
        self.assertLess(piece.min(), 5)

    def test_a_word_comes_before_its_parts(self):
        pieces, _ = adapter.words(drawn("Handgloves"))
        self.assertGreater(len(pieces), 2)
        self.assertEqual(pieces[0].width, max(piece.width for piece in pieces))
        self.assertGreater(1.1 * sum(piece.width for piece in pieces[1:]), 0.8 * pieces[0].width)
        self.assertEqual(len(adapter.words(drawn("Hi"))[0]), 1)

    def test_a_letter_can_link_two_parts_of_a_line(self):
        boxes = [(0, 0, 20, 60), (400, 0, 20, 59), (200, 20, 20, 40), (100, 20, 20, 40), (300, 20, 20, 40), (0, 200, 20, 40)]
        lines = sorted(adapter._lines(boxes, 40), key=lambda line: line[1])
        self.assertEqual(lines, [[0, 0, 420, 60, 5], [0, 200, 20, 240, 1]])

    def test_long_lines_are_cut_between_words(self):
        pieces, _ = adapter.words(drawn("aaaaaaaa bbbbbbbb nnnnnnnn", 40))
        self.assertGreaterEqual(len(pieces), 3)
        for piece in pieces:
            self.assertLessEqual(piece.width / piece.height, adapter.LONG)
            row = (np.asarray(piece.convert("L")) < 128).any(axis=0)
            self.assertFalse(row[:3].any() or row[-3:].any())
        joined = Image.new("RGB", (900, 120), "white")
        joined.paste("black", (20, 50, 880, 70))                            # a line without any gap
        self.assertTrue(all(piece.width <= 7 * piece.height for piece in adapter.words(joined)[0]))

    def test_the_largest_words_come_first_and_not_too_many(self):
        page = Image.new("RGB", (900, 900), "white")
        page.paste(drawn("Title words", 60, around=5), (30, 30))
        for n in range(9):
            page.paste(drawn("more words", 40, around=2), (30, 160 + 75 * n))
        pieces, photo = adapter.words(page)
        self.assertEqual((len(pieces), photo), (adapter.PIECES, False))
        self.assertGreater(pieces[0].height, 1.2 * pieces[-1].height)

    def test_soft_shades_are_plain_and_photos_are_sliced(self):
        text = np.asarray(drawn("Summer Sale", paper="white"), np.float32)
        shade = np.linspace(1, 0.5, text.shape[1])[None, :, None]
        self.assertFalse(adapter.words(Image.fromarray((text * shade).astype(np.uint8)))[1])
        rest = np.random.default_rng(3).integers(0, 200, (text.shape[0] // 8 + 1, text.shape[1] // 8 + 1, 3)).astype(np.uint8)
        rest = np.asarray(Image.fromarray(rest).resize((text.shape[1], text.shape[0]), Image.Resampling.NEAREST))
        photo = Image.fromarray(np.where(text < 128, 255, rest).astype(np.uint8))
        pieces, sliced = adapter.words(photo)
        self.assertTrue(sliced)
        self.assertGreater(len(pieces), 1)
        np.testing.assert_array_equal(np.asarray(pieces[0]), np.asarray(photo)[:, :pieces[0].width])           # in its own colours
        np.testing.assert_array_equal(np.asarray(pieces[-1]), np.asarray(photo)[:, -pieces[-1].width:])

    def test_slices_cover_everything(self):
        for size in ((300, 300), (200, 500), (301, 300), (900, 200), (3000, 100), (700, 300)):
            stripes = np.broadcast_to((np.arange(size[0]) % 251).astype(np.uint8)[None, :, None], (size[1], size[0], 3))
            pieces = adapter._slices(Image.fromarray(stripes.copy()))
            self.assertLessEqual(len(pieces), adapter.PIECES)
            self.assertTrue(all(piece.height == size[1] for piece in pieces))
            if size[0] < 2000:
                self.assertGreaterEqual(sum(piece.width for piece in pieces), size[0])
            self.assertEqual(np.asarray(pieces[-1])[0, -1, 0], (size[0] - 1) % 251)

    def found(self, picture, size=None):
        pieces, photo = adapter.words(picture)
        self.assertFalse(photo)
        self.assertTrue(pieces)
        return pieces

    def test_narrow_letters_only(self):
        for text in ("l", "Illi", "i", "1"):
            self.found(drawn(text))

    def test_a_few_words_on_a_large_page(self):
        page = Image.new("RGB", (1500, 1100), "white")
        page.paste(drawn("Sale", 40, around=5), (600, 500))
        self.assertLess(max(piece.height for piece in self.found(page)), 90)

    def test_letters_that_differ_in_colour_only(self):
        picture = drawn("Summer", paper=(70, 140, 70), ink=(205, 95, 80))
        self.assertLess(np.ptp(np.asarray(picture.convert("L"), np.int16)), 20)
        self.assertEqual(len(self.found(picture)), len(self.found(drawn("Summer"))))

    def test_letters_as_light_as_their_background(self):
        outline = drawn("Summer", paper=(0, 140, 60), ink=(225, 60, 40))
        for piece, one in zip(self.found(outline), self.found(drawn("Summer"))):
            self.assertLess(abs((np.asarray(piece.convert("L")) < 128).mean() - (np.asarray(one.convert("L")) < 128).mean()), 0.03)

    def test_a_frame_is_left_out(self):
        picture = drawn("Summer", around=70)
        ImageDraw.Draw(picture).rectangle((8, 8, picture.width - 9, picture.height - 9), outline="black", width=5)
        for piece, one in zip(self.found(picture), self.found(drawn("Summer", around=70))):
            self.assertLess(max(abs(a / b - 1) for a, b in zip(piece.size, one.size)), 0.1)

    def test_letters_far_apart_are_two_lines(self):
        for gap, lines in ((14, 1), (16, 2)):
            self.assertEqual(len(adapter._lines([(0, 0, 10, 10), (10 + gap, 0, 10, 10)], 10)), lines)
        self.assertEqual(len(adapter._lines([(0, 0, 10, 10), (12, 9, 10, 10)], 10)), 2)        # and one below the other

    def test_a_button_on_a_wide_page(self):
        page = Image.new("RGB", (900, 800), "white")
        page.paste(drawn("Order", 60, "navy", "white", around=40), (320, 320))
        alone = self.found(drawn("Order", 60))
        for piece, one in zip(self.found(page), alone):
            self.assertLess(abs((np.asarray(piece.convert("L")) < 128).mean() - (np.asarray(one.convert("L")) < 128).mean()), 0.05)

    def test_small_letters_are_enlarged(self):
        self.assertGreater(self.found(drawn("Order", 16, around=6))[0].height, 40)

    def test_soft_edges_are_no_busy_background(self):
        self.found(drawn("Summer", 90, around=50).filter(ImageFilter.GaussianBlur(5)))

    def test_a_texture_behind_the_letters_is_a_photo(self):
        rough = np.random.default_rng(1).normal(0, 1, (220, 560)).astype(np.float32)
        rough = np.clip(190 + cv2.GaussianBlur(rough, (0, 0), 6) * 600, 60, 255).astype(np.uint8)
        picture = Image.fromarray(rough).convert("RGB")
        ImageDraw.Draw(picture).text((60, 60), "Summer", font=ImageFont.load_default(90), fill="black")
        self.assertTrue(adapter.words(picture)[1])

    def test_specks_do_not_push_the_letters_out(self):
        page = np.full((900, 900), 255, np.uint8)
        for down in range(40):
            for right in range(40):
                page[300 + 14 * down:307 + 14 * down, 20 + 20 * right:23 + 20 * right] = 0
        page = Image.fromarray(page).convert("RGB")
        page.paste(drawn("Title", 120, around=5), (30, 30))
        self.assertGreater(self.found(page)[0].height, 80)

    def test_joined_letters_stay_whole(self):
        picture = drawn("Summer", 90)
        ImageDraw.Draw(picture).rectangle((40, 84, picture.width - 40, 92), fill="black")
        self.assertEqual(len(self.found(picture)), 1)

    def test_small_print_does_not_speak_for_the_headline(self):
        page = Image.new("RGB", (900, 700), "white")
        page.paste(drawn("Title", 110, around=5), (30, 30))
        for n in range(6):
            page.paste(drawn("small print", 46, around=2), (30, 200 + 75 * n))
        self.assertGreater(min(piece.height for piece in self.found(page)), 70)

    def test_lettering_on_a_button(self):
        page = Image.new("RGB", (700, 300), "white")
        page.paste(drawn("Order", 50, "navy", "white"), (200, 90))
        piece, one = self.found(page)[0], self.found(drawn("Order", 50))[0]
        self.assertLess(abs(piece.width / piece.height - one.width / one.height), 0.3)
        self.assertGreater((np.asarray(piece.convert("L")) > 200).mean(), 0.5)          # the letters, not the box

    def test_letters_are_not_cut_through(self):
        for piece in self.found(drawn("Order", 60)) + self.found(drawn("Summer", 60)):
            ink = np.asarray(piece.convert("L")) < 128
            used = np.flatnonzero(ink.any(axis=0))
            runs = np.split(used, np.flatnonzero(np.diff(used) > 1) + 1)
            self.assertGreater(min(len(run) for run in runs), 0.05 * piece.height)

    def test_a_fat_letter_is_not_a_button(self):
        picture = Image.new("RGB", (400, 400), "white")
        ImageDraw.Draw(picture).ellipse((60, 60, 340, 340), fill="black")
        ImageDraw.Draw(picture).ellipse((160, 140, 240, 260), fill="white")
        piece = np.asarray(self.found(picture)[0].convert("L"))
        self.assertLess(piece[piece.shape[0] // 2, piece.shape[1] // 4], 50)

    def test_a_solid_letter_of_a_word_is_not_a_button(self):
        picture = Image.new("RGB", (700, 200), "white")
        draw = ImageDraw.Draw(picture)
        for n in range(5):                                          # five letters like a heavy m
            draw.rectangle((40 + 120 * n, 40, 140 + 120 * n, 160), fill="black")
            for gap in (30, 62):
                draw.rectangle((40 + 120 * n + gap, 70, 46 + 120 * n + gap, 160), fill="white")
        pieces = self.found(picture)
        self.assertGreater(max(piece.width / piece.height for piece in pieces), 2)

    def test_many_specks_take_no_age(self):
        dots = np.full((1000, 1600), 255, np.uint8)
        for down in range(3):
            for right in range(3):
                dots[4 + down::10, 4 + right::10] = 0
        start = time.perf_counter()
        adapter.words(Image.fromarray(dots).convert("RGB"))
        self.assertLess(time.perf_counter() - start, 20)

    def test_nothing_to_see(self):
        for shade in ("white", "black", (120, 130, 125)):
            with self.assertRaisesRegex(adapter.Unsuitable, "no lettering"):
                adapter.words(Image.new("RGB", (200, 90), shade))


class TheAnswer(WithFolder):
    FAMILIES = [["One", "serif"], ["Two Words", "display", ["Three"]], ["Zilla Slab Highlight", "serif"]]

    def answer(self, scores, photo=False, **settings):
        model = mock.Mock()
        model.run.side_effect = [[np.array([row], np.float32)] for row in scores]
        loaded = {"model": model, "families": self.FAMILIES, "without_page": ["One"], "classes": np.array([0, 0, 1, -1, -2, 2])}
        with mock.patch.dict(adapter._LOADED, loaded, clear=True), \
                mock.patch.object(adapter, "words", return_value=([Image.new("RGB", (40, 20), "black")] * len(scores), photo)):
            return self.run_on(LETTERING, **settings), model

    def test_what_the_model_is_given(self):
        _, model = self.answer([[9, 0, 0, 0, 0, 0]])
        given = model.run.call_args.args[1]["input"]
        self.assertEqual((given.shape, given.dtype), ((1, 3, 320, 320), np.float32))
        for channel, mean, spread in zip(given[0], (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)):
            np.testing.assert_allclose(channel[90:230], -mean / spread, rtol=1e-5)
            np.testing.assert_allclose(channel[:78], (1 - mean) / spread, rtol=1e-5)
            np.testing.assert_allclose(channel[242:], (1 - mean) / spread, rtol=1e-5)

    def test_styles_of_a_family_count_together(self):
        (fonts, props), _ = self.answer([[2, 2, 2.5, -9, -9, -9]])
        self.assertEqual([font["font"] for font in fonts[:2]], ["One", "Two Words"])
        self.assertAlmostEqual(fonts[0]["score"], 2 * np.exp(2) / (2 * np.exp(2) + np.exp(2.5)), delta=0.01)
        self.assertEqual(fonts[1], {"font": "Two Words", "kind": "display", "score": fonts[1]["score"], "link": "https://fonts.google.com/specimen/Two+Words", "same_letters": ["Three"]})
        self.assertNotIn("same_letters", fonts[0])
        self.assertNotIn("link", fonts[0])              # it has no page
        self.assertEqual(props, {"font": "One", "score": fonts[0]["score"]})

    def test_all_words_have_a_say(self):
        sure, other = [6, -9, 0, -9, -9, -9], [-9, -9, 3, -9, -9, -9]
        self.assertEqual(self.answer([sure])[0][1]["font"], "One")
        self.assertEqual(self.answer([sure, other, other])[0][1]["font"], "Two Words")
        unsure = [1, -9, 0.5, -9, -9, -9]
        self.assertAlmostEqual(self.answer([unsure])[0][1]["score"], self.answer([unsure] * 3)[0][1]["score"], delta=0.01)

    def test_nearly_no_fit_is_said(self):
        (fonts, props), _ = self.answer([[0, 0, 0.5, 9, -9, -9]])              # a font that is gone from the list
        self.assertLess(fonts[0]["score"], 0.1)
        self.assertIn("No font fits clearly", props["warnings"][0])
        self.assertIn("warnings", self.answer([[0, 0, 0.5, 3.4, -9, -9]])[0][1])            # 0.05 to 0.1
        self.assertNotIn("warnings", self.answer([[0, 0, 0.5, 2.3, -9, -9]])[0][1])         # a little above it

    def test_a_busy_background_is_said(self):
        self.assertIn("busy", self.answer([[9, 0, 0, 0, 0, 0]], True)[0][1]["warnings"][0])
        self.assertNotIn("warnings", self.answer([[9, 0, 0, 0, 0, 0]])[0][1])

    def test_blocks_are_not_lettering(self):
        for scores, photo in (([0, 0, 0, 0, 9, 0], False), ([0, 0, 0, 0, 0, 9], True)):
            with self.assertRaisesRegex(adapter.Unsuitable, "no lettering could be read"):
                self.answer([scores], photo)
        self.assertEqual(self.answer([[0, 0, 0, 0, 0, 9]])[0][1]["font"], "Zilla Slab Highlight")

    def test_how_many(self):
        for most, count in ((1, 1), (3, 3), (50, 3)):
            self.assertEqual(len(self.answer([[9, 0, 0, 0, 0, 0]], most=most)[0][0]), count)


class Pictures(WithFolder):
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
            self.assertEqual(list(made.call_args.args[2].tobytes()), [255] * 4, turned)      # the see-through one is cut off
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

    def test_letters_in_two_colours_are_no_card(self):
        picture = Image.new("RGBA", (120, 60), (0, 0, 0, 0))
        ImageDraw.Draw(picture).ellipse((10, 10, 58, 50), fill=(200, 30, 30, 255))
        ImageDraw.Draw(picture).ellipse((62, 10, 110, 50), fill=(30, 30, 200, 255))
        self.assertEqual(adapter.open_picture(self.save(picture)).getpixel((1, 1)), (255, 255, 255))

    def test_deep_png_transparency_uses_the_original_sample(self):
        for key in (0, 32896, 65535):
            with self.subTest(key=key):
                samples = np.array([[key, 10000, 32897, 65534]], dtype=np.uint16)
                seen = adapter.open_picture(self.save(Image.fromarray(samples), transparency=key))
                self.assertEqual(list(seen.convert("L").get_flattened_data()), [39, 128, 255])         # without the see-through one
        blank = Image.fromarray(np.full((8, 8), 32896, dtype=np.uint16))
        with self.assertRaisesRegex(adapter.Unsuitable, "fully transparent"):
            adapter.open_picture(self.save(blank, transparency=32896))

    def test_sixteen_bits_keep_their_range_however_dark_they_are(self):
        for value, expected in ((255, 1), (4095, 16), (16383, 64), (32768, 128), (65535, 255)):
            path = self.save(Image.fromarray(np.full((30, 40), value, np.uint16)))
            self.assertEqual(adapter.open_picture(path).getpixel((5, 5)), (expected,) * 3, value)

    def test_see_through_parts_are_paper(self):
        for ink, paper in (("black", 255), ("white", 0), ("navy", 255), ("yellow", 0)):
            picture = Image.new("RGBA", (60, 30), (0, 0, 0, 0))
            picture.paste(ink, (20, 10, 40, 20))
            seen = adapter.open_picture(self.save(picture))
            self.assertEqual((seen.getpixel((2, 2)), seen.getpixel((30, 15))), ((paper,) * 3, Image.new("RGB", (1, 1), ink).getpixel((0, 0))))

    def test_a_window_with_round_corners_keeps_its_own_paper(self):
        for paper in ((255, 255, 255), (30, 30, 40)):
            picture = Image.new("RGBA", (60, 40), paper + (255,))
            picture.paste((0, 0, 0, 0), (0, 0, 5, 5))
            picture.paste((200, 90, 90, 255), (20, 10, 40, 20))
            self.assertEqual(adapter.open_picture(self.save(picture)).getpixel((1, 1)), paper)
            canvas = Image.new("RGBA", (200, 100), (0, 0, 0, 0))            # and its shadow is not writing
            canvas.paste((0, 0, 0, 90), (45, 25, 115, 75))
            canvas.paste(picture, (50, 30))
            self.assertEqual(adapter.open_picture(self.save(canvas)).size, (60, 40))
        bar = Image.new("RGBA", (60, 40), (0, 0, 0, 0))                     # one stroke is not a card
        bar.paste("black", (10, 10, 50, 14))
        self.assertEqual(adapter.open_picture(self.save(bar)).getpixel((1, 1)), (255, 255, 255))

    def test_profiles_and_phone_photos(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        with mock.patch.object(ImageCms, "profileToProfile", return_value=Image.new("RGB", (9, 9), "blue")):
            self.assertEqual(adapter.open_picture(self.save(Image.new("RGB", (9, 9), "red"), icc_profile=profile)).getpixel((1, 1)), (0, 0, 255))
        self.assertEqual(adapter.open_picture(self.save(Image.new("RGB", (9, 9), "red"), icc_profile=b"damaged")).getpixel((1, 1)), (255, 0, 0))
        exif = Image.Exif()
        exif[274] = 6
        self.assertEqual(adapter.open_picture(self.save(Image.new("RGB", (40, 20), "red"), "phone.jpg", exif=exif)).size, (20, 40))

    def test_what_cannot_be_used(self):
        path = os.path.join(self.dir, "broken.png")
        with open(path, "wb") as handle:
            handle.write(b"not a picture")
        for path, message in ((path, "cannot be read"), (self.save(Image.new("RGBA", (9, 9), (0, 0, 0, 0))), "fully transparent")):
            with self.assertRaisesRegex(adapter.Unsuitable, message):
                adapter.open_picture(path)
        with mock.patch.object(Image, "open", side_effect=Image.DecompressionBombError("large")):
            with self.assertRaisesRegex(adapter.Unsuitable, "too many pixels"):
                adapter.open_picture(__file__)


class RealModel(WithFolder):
    def test_the_sample_is_recognised(self):
        fonts, props = self.run_on(LETTERING)
        self.assertEqual((len(fonts), fonts[0]["font"], fonts[0]["kind"]), (5, "Bangers", "display"))
        self.assertGreater(props["score"], 2 * fonts[1]["score"])
        self.assertEqual(self.run_on(LETTERING), (fonts, props))
        picture = ImageOps.invert(Image.open(LETTERING).convert("RGB")).resize((1400, 575))
        self.assertEqual(self.run_on(self.save(picture))[0][0]["font"], "Bangers")

    def test_a_photo_without_lettering(self):
        with self.assertRaisesRegex(adapter.Unsuitable, "no lettering could be read"):
            self.run_on(os.path.join(SAMPLES, "landscape.png"))


class Protocol(WithFolder):
    def test_over_the_wire(self):
        bad = {"capability": "image.analyze.font-identify@1", "inputs": {"image": {"path": "nothing.png"}}, "output_dir": self.dir}
        lines = [{"id": 1, "method": "describe"}, {"id": 2, "method": "invoke", "params": bad},
                 {"id": 3, "method": "invoke", "params": dict(bad, capability="image.other")},
                 {"id": 4, "method": "invoke", "params": dict(bad, inputs={"image": {"path": LETTERING}})}, {"id": 5, "method": "shutdown"}]
        run = subprocess.run([sys.executable, os.path.join(SOURCE, "adapter.py")], capture_output=True, text=True, encoding="utf-8",
                             input="".join(json.dumps(line) + "\n" for line in lines), timeout=300)
        replies = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(len(replies), 5, run.stderr)
        self.assertEqual(replies[0]["result"]["bindings"], ["image.analyze.font-identify@1"])
        self.assertEqual(replies[1]["error"]["data"]["code"], "input.unsuitable")
        self.assertEqual(replies[2]["error"]["data"]["code"], "provider.failed")
        self.assertEqual(replies[3]["result"]["outputs"]["fonts"]["format"], "json")
        self.assertEqual(replies[4]["result"], {"ok": True})


if __name__ == "__main__":
    unittest.main()
