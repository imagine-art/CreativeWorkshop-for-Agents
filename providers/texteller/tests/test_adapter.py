"""Tests for document.ocr.formula: what the model is given, how its answer is written, and the real model on drawn formulas."""
import json
import os
import re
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
FORMULA = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image", "formula.png")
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
        result = adapter.invoke({"capability": "document.ocr.formula@1", "inputs": {"image": {"path": path}},
                                 "settings": settings, "output_dir": self.dir})["outputs"]["latex"]
        with open(result["path"], encoding="utf-8") as handle:
            return handle.read(), result["props"]


class Tidy(unittest.TestCase):
    def test_brackets_and_spaces(self):
        for given, expected in ((r"\[H^{*}(g)\]", "H^{*}(g)"), (r"\( x \)", "x"), (r"\[\frac{ \rho}{ \alpha + 1 }\]", r"\frac{\rho}{\alpha + 1}"),
                                (r"\[a \cdot b\]", r"a\cdot b"), (r"\[x _{ 1 } ^ 2\]", "x_{1}^2"), (r"\[a\ b\]", r"a\ b"),
                                (r"\[x\ \alpha\]", r"x\ \alpha"), (r"\[\text{ if } x\]", r"\text{ if } x"),
                                (r"\[f\big{(}x\big{)}\]", r"f\big(x\big)"), (r"\[\Big{\{}x\Big{\}}\]", r"\Big\{x\Big\}"),
                                (r"\[\big{\langle}x\big{\rangle}\]", r"\big\langle x\big\rangle"), (r"\[\big{|}x\big{\|}\]", r"\big|x\big\|"),
                                (r"\[\begin{array}{cc} a & b \\ c & d \end{array}\]", None), (r"\left[ x \right]", r"\left[ x\right]")):
            got = adapter.tidy(given)
            if expected is None:
                expected = r"\begin{array}{cc} a&b \\ c&d\end{array}"
            self.assertEqual(got, expected, given)

    def test_lines_and_surroundings(self):
        for given, expected in ((r"\[a=1\] \[b=2\]", r"\begin{gathered} a=1 \\ b=2\end{gathered}"), (r"\[a \\[2pt] b\]", r"a \\[2pt] b"), (r"\[a\\\]", "a"),
                                (r"\[a&=b\] \[c&=d\]", r"\begin{aligned} a&=b \\ c&=d\end{aligned}"), (r"\begin{split}a\end{split}", r"\begin{aligned}a\end{aligned}"),
                                (r"\[\begin{gather*}a\end{gather*}\]", r"\begin{gathered}a\end{gathered}"), (r"\begin{displaymath}x\end{displaymath}", "x"),
                                (r"\begin{align*}a&=b\\c&=d\end{align*}", r"\begin{aligned}a&=b\\c&=d\end{aligned}"),
                                (r"\begin{equation}x\end{equation}", "x"), (r"\[x\ \]", "x"), (r"\[x \\ \]", "x"), (r"\[x\,\]", r"x\,"),
                                (r"\[\{a\}\]", r"\{a\}"), (r"\[\alpha\]", r"\alpha"), (r"\[\textsf{ a b } c\]", r"\textsf{ a b } c"), (r"\[\]", "")):
            self.assertEqual(adapter.tidy(given), expected, given)

    def test_what_is_opened_is_closed(self):
        for latex in (r"\frac{a}{b}", r"\{a", r"a\\{b}", r"\left( x \right]", r"\leftarrow", r"\begin{array}{c} a \end{array}"):
            self.assertTrue(adapter.whole(latex), latex)
        for latex in (r"\frac{a", r"a\\{b", r"\left( x", r"\begin{array}{c} a", "x}"):
            self.assertFalse(adapter.whole(latex), latex)


class WhatTheModelIsGiven(unittest.TestCase):
    def drawn(self, paper=255, ink=0, size=(300, 100), box=(50, 40, 250, 60)):
        picture = Image.new("L", size, paper)
        picture.paste(ink, box)
        return picture.convert("RGB")

    def given(self, picture):
        got, _ = adapter.look(picture)
        self.assertEqual((got.shape, got.dtype), ((1, 1, 448, 448), np.float32))
        return got[0, 0] * 0.15394445 + 0.9545467

    def test_only_the_formula_as_large_as_it_fits(self):
        got = self.given(self.drawn())
        self.assertLess(got[:44, :448].max(), 0.01)                     # 200 by 20 becomes 448 by 44
        np.testing.assert_allclose(got[45:], 0.9545467, atol=1e-5)
        tall = self.given(self.drawn(size=(100, 300), box=(40, 50, 60, 250)))
        self.assertLess(tall[:448, :44].max(), 0.01)
        np.testing.assert_allclose(tall[:, 45:], 0.9545467, atol=1e-5)

    def test_light_on_dark_and_faint_writing_look_the_same(self):
        expected = adapter.look(self.drawn())[0]
        for paper, ink in ((0, 255), (30, 200), (250, 190), (200, 90), (120, 255), (140, 250)):
            np.testing.assert_allclose(adapter.look(self.drawn(paper, ink))[0], expected, atol=0.05, err_msg=str((paper, ink)))

    def test_small_pictures_are_enlarged_smoothly_and_large_ones_are_averaged(self):
        lines = np.full((1000, 2000), 255, np.uint8)
        lines[100:900, 100:1892:2] = 0
        self.assertLess(abs(self.given(Image.fromarray(lines))[5:190, 5:440] - 0.5).max(), 0.2)
        small = Image.new("L", (40, 20), 255)
        small.paste(0, (5, 5, 20, 15))
        small.paste(0, (30, 5, 35, 15))
        row = self.given(small)[50]
        self.assertGreater(len(np.unique(row.round(2))), 8)             # grey steps at the edges, not blocks

    def test_shadow_and_specks_are_not_writing(self):
        expected = self.given(self.drawn())
        shadow = np.asarray(self.drawn().convert("L"), np.float32) * np.linspace(1, 0.45, 300)
        got = self.given(Image.fromarray(shadow.astype(np.uint8)))
        self.assertLess(abs(got - expected).mean(), 0.02)
        specks = self.drawn()
        for place in ((5, 5), (290, 90), (150, 8)):
            specks.putpixel(place, (200, 200, 200))
        np.testing.assert_allclose(self.given(specks), expected, atol=0.02)

    def test_a_frame_of_any_width_and_shade_does_not_hide_the_formula(self):
        formula = Image.open(FORMULA).convert("RGB")
        for picture in (formula, ImageOps.invert(formula)):
            for wide in (1, 2, 3, 5, 8, 12, 25):
                for shade in (0, 60, 128, 255):
                    got = self.given(ImageOps.expand(picture, wide, (shade,) * 3))
                    share = (got < 0.5).mean()
                    self.assertTrue(0.012 < share < 0.08, (wide, shade, share))

    def test_a_frame_is_left_out(self):
        for paper, ink in ((255, 0), (0, 255)):
            expected = adapter.look(self.drawn(paper, ink))[0]
            for wide in (1, 3, 10, 20):
                framed = ImageOps.expand(self.drawn(paper, ink), wide, (ink,) * 3)
                if paper == 255 and wide < 6:               # this can be a box that belongs to the formula
                    self.assertLess(self.given(framed)[:140, 0].max(), 0.6)
                    self.assertGreater(self.given(framed)[20:40, 20:400].min(), 0.9)
                    continue
                np.testing.assert_allclose(adapter.look(framed)[0], expected, atol=0.05, err_msg=str((paper, wide)))
        bar = Image.new("RGB", (200, 60), "white")          # a line over the whole width is no frame
        bar.paste("black", (0, 0, 200, 4))
        bar.paste("black", (90, 20, 110, 60))
        self.assertLess(self.given(bar)[:6, :448].max(), 0.01)

    def test_dots_and_pale_signs_are_kept(self):
        plain = self.drawn(box=(50, 50, 250, 60))
        height = np.where((self.given(plain) < 0.5).any(1))[0].max()
        for shade, size in ((0, 1), (80, 2), (210, 12)):
            dotted = plain.copy()
            dotted.paste((shade,) * 3, (100, 20, 100 + size, 20 + size))
            self.assertGreater(np.where((self.given(dotted) < 0.5).any(1))[0].max(), 2.5 * height, (shade, size))

    def test_grain_of_the_paper_is_not_writing(self):
        grain = np.random.default_rng(1).normal(0, 13, (300, 900))
        picture = np.asarray(self.drawn(215, 60, (900, 300), (150, 120, 750, 180)).convert("L")) + grain
        picture = np.clip(picture, 0, 255).astype(np.uint8)
        got = self.given(Image.fromarray(picture))
        self.assertLess(got[3:41, 3:445].max(), 0.5)
        self.assertGreater(got[48:].min(), 0.9)
        picture[30, 400] = 0                                # but a dark dot is
        self.assertGreater(np.where((self.given(Image.fromarray(picture)) < 0.5).any(1))[0].max(), 90)

    def test_a_bright_part_is_not_grain(self):
        picture = np.full((300, 900), 110, np.uint8)
        picture[:, 700:] = 250                              # a window or a lamp beside the blackboard
        picture[140:160, 100:500] = 20
        self.assertGreater((self.given(Image.fromarray(picture)) < 0.5).mean(), 0.01)

    def test_how_much_is_not_paper(self):
        self.assertAlmostEqual(adapter.look(self.drawn())[1], 200 * 20 / 30000, delta=0.01)
        self.assertAlmostEqual(adapter.look(self.drawn(200, 120))[1], 200 * 20 / 30000, delta=0.01)
        self.assertEqual(adapter.look(self.drawn(size=(60, 30), box=(5, 12, 50, 18)))[1], 0)
        self.assertGreater(adapter.look(Image.open(os.path.join(os.path.dirname(FORMULA), "codes.png")).convert("RGB"))[1], adapter.MUCH)

    def test_nothing_to_read(self):
        for shade in (0, 120, 255):
            with self.assertRaisesRegex(adapter.Unsuitable, "no formula"):
                adapter.look(Image.new("RGB", (90, 60), (shade,) * 3))


class FakeText:
    """Gives the pieces it is told to, and notes what it was asked."""
    def __init__(self, scores):
        self.scores, self.asked = list(scores), []

    def get_inputs(self):
        return [self.part(name) for name in ("input_ids", "past_key_values.0.decoder.key", "past_key_values.0.encoder.key")]

    def part(self, name):
        part = mock.Mock(shape=["batch", 16, "length", 64])
        part.name = name
        return part

    def get_outputs(self):
        return [self.part(name) for name in ("logits", "present.0.decoder.key", "present.0.encoder.key")]

    def run(self, _names, given):
        step = len(self.asked)
        self.asked.append(given)
        return [np.array([[self.scores[step]]], np.float32), f"decoder {step}", f"encoder {step}"]


class TheAnswer(WithFolder):
    def answer(self, scores, words=None):
        text = FakeText(scores)
        pieces = mock.Mock()
        pieces.decode = lambda numbers, **_: "".join((words or {}).get(number, "") for number in numbers)
        picture = mock.Mock()
        picture.run.return_value = ["seen"]
        with mock.patch.dict(adapter._LOADED, {"picture": picture, "text": text, "pieces": pieces}, clear=True), \
                mock.patch.object(adapter, "look", return_value=("given", 0.0)):
            return adapter.read(None), text.asked

    def test_each_piece_is_asked_for_with_what_came_before(self):
        sure = [[0, 0, 0, 20, 0], [0, 0, 0, 0, 20], [0, 0, 20, 0, 0]]
        (latex, certainty, warnings), asked = self.answer(sure, {3: "x", 4: "+"})
        self.assertEqual((latex, warnings), ("x+", []))
        self.assertGreater(certainty, 0.99)
        self.assertEqual([given["input_ids"].tolist() for given in asked], [[[0]], [[3]], [[4]]])
        self.assertEqual([given["use_cache_branch"].tolist() for given in asked], [[False], [True], [True]])
        self.assertEqual([given["encoder_hidden_states"] for given in asked], ["seen"] * 3)
        self.assertEqual([given["past_key_values.0.decoder.key"] for given in asked[1:]], ["decoder 0", "decoder 1"])
        self.assertEqual([given["past_key_values.0.encoder.key"] for given in asked[1:]], ["encoder 0", "encoder 0"])
        self.assertEqual(asked[0]["past_key_values.0.decoder.key"].shape, (1, 16, 0, 64))

    def test_doubt_is_named(self):
        torn = [0, 0, 0, 5, 5.1, 0]
        (latex, certainty, warnings), _ = self.answer([torn, [0, 0, 0, 20, 0, 0], torn, [0, 0, 20, 0, 0, 0]], {3: "x", 4: r"\kappa "})
        self.assertEqual(latex, r"\kappa x\kappa")
        (_, least, _), _ = self.answer([[0, 0, 0, 20], [0, 0, 0, 1], [0, 0, 20, 0]], {3: "x"})
        self.assertAlmostEqual(least, 0.475, delta=0.01)        # the least certain piece, not the first
        self.assertAlmostEqual(certainty, 0.52, delta=0.02)
        (_, _, none), _ = self.answer([[0, 0, 0, 10, 8], [0, 0, 20, 0, 0]], {3: "x"})          # 88 to 12
        self.assertEqual((len(warnings), none), (1, []))
        self.assertTrue(warnings[0].endswith(r"Hard to read: \kappa"), warnings)
        words = {n: "abcdefgh"[n - 3] for n in range(3, 11)}
        scores = [[0, 0, 0] + [5.1 if n == step else 5 if n == step + 1 else 0 for n in range(8)] for step in range(7)]
        (_, _, warnings), _ = self.answer([*scores, [0, 0, 20] + [0] * 8], words)
        self.assertTrue(warnings[0].endswith("Hard to read: a  b  c  d and 3 more"), warnings)

    def test_an_answer_without_end_or_with_an_open_brace_says_so(self):
        with mock.patch.object(adapter, "MOST", 5):
            (latex, _, warnings), asked = self.answer([[0, 0, 0, 20]] * 9, {3: "x"})
        self.assertEqual((latex, len(asked)), ("xxxxx", 5))
        self.assertIn("not complete", warnings[0])
        for text, count in ((r"\frac{a", 1), (r"\{a", 0), (r"\frac{a}{b}", 0)):
            (_, _, warnings), _ = self.answer([[0, 0, 0, 20], [0, 0, 20, 0]], {3: text})
            self.assertEqual(len(warnings), count, text)
        with self.assertRaisesRegex(adapter.Unsuitable, "no formula could be read"):
            self.answer([[0, 0, 20]])

    def test_a_picture_full_of_ink_is_doubted(self):
        for busy, count in ((0.12, 0), (0.3, 1)):
            with mock.patch.object(adapter, "look", return_value=("given", busy)), mock.patch.object(adapter, "write", return_value=([3], [1.0], True)), \
                    mock.patch.object(adapter, "_model", return_value={"pieces": mock.Mock(decode=lambda *_, **__: "x")}):
                warnings = adapter.read(None)[2]
            self.assertEqual(len(warnings), count, busy)
            self.assertTrue(all("may not be a formula" in warning for warning in warnings))

    def test_it_stops_when_it_says_the_same_again_and_again(self):
        (_, _, warnings), asked = self.answer([[0, 0, 0, 20, 0], [0, 0, 0, 0, 20]] * 300, {3: "x", 4: "+"})
        self.assertEqual(len(asked), 120)
        self.assertIn("not complete", warnings[0])
        row = [[0, 0, 0, 20, 0]] * 9 + [[0, 0, 0, 0, 20]]
        (_, _, warnings), asked = self.answer(row * 20 + [[0, 0, 20, 0, 0]], {3: "0", 4: r"\\ "})       # a large matrix
        self.assertEqual((len(asked), warnings), (201, []))
        (_, _, warnings), asked = self.answer(row * 99, {3: "0", 4: r"\\ "})
        self.assertEqual(len(asked), 320)

    def test_the_brackets_around_it_are_not_called_hard_to_read(self):
        (_, _, warnings), _ = self.answer([[0, 0, 0, 20, 0], [0, 0, 0, 5, 5.1], [0, 0, 20, 0, 0]], {3: "x", 4: r".\]"})
        self.assertEqual(warnings, [])
        (_, _, warnings), _ = self.answer([[0, 0, 0, 20, 0], [0, 0, 0, 5, 5.1], [0, 0, 20, 0, 0]], {3: "x", 4: "\\[\\"})
        self.assertEqual(warnings, [])

    def test_what_is_put_around_it(self):
        with mock.patch.object(adapter, "read", return_value=("x^{2}", 0.9876, [])):
            for settings, expected in (({}, "x^{2}\n"), ({"around": "dollars"}, "$x^{2}$\n"), ({"around": "display"}, "\\[\nx^{2}\n\\]\n")):
                self.assertEqual(self.run_on(FORMULA, **settings), (expected, {"certainty": 0.99}))
        with mock.patch.object(adapter, "read", return_value=("x", 0.4, ["look"])):
            self.assertEqual(self.run_on(FORMULA)[1], {"certainty": 0.4, "warnings": ["look"]})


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
    TRUE = r"\frac{d}{dx}(\sqrt{x^{2}+1})=\frac{x}{\sqrt{x^{2}+1}}"

    def same(self, latex, message=None):
        plain = re.sub(r"\\(left|right|big[lr]?|Big[lr]?)(?![a-z])|\s", "", latex)
        self.assertEqual(re.sub(r"\^(\w)", r"^{\1}", plain), self.TRUE, message)

    def test_a_printed_formula_light_and_dark(self):
        latex, props = self.run_on(FORMULA)
        self.same(latex)
        self.assertNotIn("warnings", props)
        picture = Image.open(FORMULA).convert("L")
        self.same(self.run_on(self.save(ImageOps.invert(picture)))[0], "dark screen")
        room = Image.new("L", (1400, 1100), 255)
        room.paste(picture, (500, 600))
        self.same(self.run_on(self.save(room))[0], "much empty paper")

    def test_the_same_every_time(self):
        self.assertEqual(self.run_on(FORMULA), self.run_on(FORMULA))


class Protocol(WithFolder):
    def test_over_the_wire(self):
        bad = {"capability": "document.ocr.formula@1", "inputs": {"image": {"path": "nothing.png"}}, "output_dir": self.dir}
        lines = [{"id": 1, "method": "describe"}, {"id": 2, "method": "invoke", "params": bad},
                 {"id": 3, "method": "invoke", "params": dict(bad, capability="image.other")},
                 {"id": 4, "method": "invoke", "params": dict(bad, inputs={"image": {"path": FORMULA}})}, {"id": 5, "method": "shutdown"}]
        run = subprocess.run([sys.executable, os.path.join(SOURCE, "adapter.py")], capture_output=True, text=True, encoding="utf-8",
                             input="".join(json.dumps(line) + "\n" for line in lines), timeout=300)
        replies = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(replies[0]["result"]["bindings"], ["document.ocr.formula@1"])
        self.assertEqual(replies[1]["error"]["data"]["code"], "input.unsuitable")
        self.assertEqual(replies[2]["error"]["data"]["code"], "provider.failed")
        self.assertEqual(replies[3]["result"]["outputs"]["latex"]["format"], "tex")
        self.assertEqual(replies[4]["result"], {"ok": True})


if __name__ == "__main__":
    unittest.main()
