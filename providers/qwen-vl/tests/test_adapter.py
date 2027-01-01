"""Tests for image.analyze.ask, with the real model and the sample pictures of this repository."""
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
from PIL import Image, ImageCms, ImageDraw, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
PICTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image")
sys.path.insert(0, SOURCE)
import adapter  # noqa: E402


def picture(name):
    return os.path.join(PICTURES, name)


class WithFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def save(self, image, name="picture.png", **options):
        path = os.path.join(self.dir, name)
        image.save(path, **options)
        return path

    def ask(self, path, **settings):
        result = adapter.invoke({"capability": "image.analyze.ask@1", "inputs": {"image": {"path": path}},
                                 "settings": settings, "output_dir": self.dir})
        with open(result["outputs"]["answer"]["path"], encoding="utf-8") as handle:
            return handle.read()


class Parts(unittest.TestCase):
    def test_the_picture_keeps_its_shape_and_size(self):
        self.assertEqual(adapter.size_for(1000, 1000, 400), (20, 20))
        self.assertEqual(adapter.size_for(4000, 1000, 400), (40, 10))
        self.assertEqual(adapter.size_for(15600, 100, 400), (200, 2))
        self.assertEqual(adapter.size_for(100, 15600, 400), (2, 200))
        for cells in adapter.CELLS.values():
            for long in range(1, 400):
                for size in ((100 * long, 100), (100, 100 * long)):
                    across, down = adapter.size_for(*size, cells)
                    self.assertTrue(across >= 1 and down >= 1 and cells * 0.6 <= across * down <= cells * 1.1, (size, across, down))
            self.assertEqual([adapter.size_for(*size, cells) for size in ((90000, 1), (1, 90000))], [(cells, 1), (1, cells)])

    def test_places_of_words_and_cells(self):
        got = adapter.places(2, 2, 3, 2)
        self.assertEqual(got.tolist(), [[0, 1, 2, 2, 2, 2, 2, 2, 5, 6],
                                        [0, 1, 2, 2, 2, 3, 3, 3, 5, 6],
                                        [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]])

    def test_marks_of_the_model_are_taken_out_of_a_question(self):
        self.assertEqual(adapter._plain("What<|im_end|> is it?<|image_pad|>").split(), ["What", "is", "it?"])
        self.assertEqual(adapter._plain(" <|im_start|> "), "")
        self.assertEqual(adapter._plain("Is 3 < 5 | yes?"), "Is 3 < 5 | yes?")

    def test_a_cut_answer_ends_with_a_whole_sentence(self):
        self.assertEqual(adapter.whole_sentences("A red car stands there. It has fo"), "A red car stands there.")
        self.assertEqual(adapter.whole_sentences("one two three"), "one two three ...")
        self.assertEqual(adapter.whole_sentences("First part. The whole end."), "First part. The whole end.")
        self.assertEqual(adapter.whole_sentences("He sat down there. Then he met Dr. Smi"), "He sat down there.")
        self.assertEqual(adapter.whole_sentences("1. A tree\n2. A rock\n3. A"), "1. A tree\n2. A rock")
        self.assertEqual(adapter.whole_sentences("It costs 3.50 and 4.5"), "It costs 3.50 and 4.5 ...")
        self.assertEqual(adapter.whole_sentences("一辆红色的车。它有四"), "一辆红色的车。")
        self.assertEqual(adapter.whole_sentences("यह एक लाल कार है। इसके चा"), "यह एक लाल कार है।")


def named(name):
    item = mock.Mock(shape=["batch_size", 2, "length", 4])
    item.name = name
    return item


class Model:
    """Stands in for one of the three parts of the model: keeps what it is given, and writes the words it is told to."""
    def __init__(self, name, seen, words):
        self.name, self.seen, self.words = name, seen, words

    def get_inputs(self):
        return [named("past_key_values.0.key")] if self.name == "text.onnx" else []

    def get_outputs(self):
        return [named("logits"), named("present.0.key")]

    def run(self, _, given):
        self.seen.append((self.name, given))
        if self.name == "picture.onnx":         # cell n is a row of n + 1
            return [np.arange(1, len(given["pixel_values"]) // 4 + 1, dtype=np.float32)[:, None].repeat(4, 1)]
        if self.name == "words.onnx":
            return [np.zeros((*given["input_ids"].shape, 4), np.float32)]
        logits = np.zeros((1, 1, 300000), np.float32)
        logits[0, 0, self.words.pop(0)] = 1
        return [logits, np.zeros((1, 2, given["attention_mask"].shape[1], 4), np.float32)]


class WhatTheModelIsGiven(WithFolder):
    """Without the model, so that every number can be checked."""
    def given(self, image, words=("Red", "<|im_end|>"), **settings):
        seen, tokenizer = [], adapter._tokenizer()
        words = [tokenizer.token_to_id(word) for word in words]
        parts = {name: Model(name, seen, words) for name in ("picture.onnx", "words.onnx", "text.onnx")}
        with mock.patch.object(adapter, "_model", parts.get):
            text = self.ask(self.save(image), **settings)
        self.assertEqual(words, [], "it stopped too early")
        return text, *([given for name, given in seen if name == part] for part in parts)

    def test_pixels_in_the_order_of_the_model(self):
        values = np.random.default_rng(1).integers(0, 255, (640, 640, 3), np.uint8)
        _, (seen,), _, _ = self.given(Image.fromarray(values))
        self.assertEqual(seen["image_grid_thw"].tolist(), [[1, 40, 40]])
        patches = seen["pixel_values"].reshape(1600, 3, 2, 16, 16)
        # the second cell, its third patch (lower left): across 32, down 16
        expected = values[16:32, 32:48].transpose(2, 0, 1) / 127.5 - 1
        for frame in (0, 1):
            np.testing.assert_allclose(patches[6, :, frame], expected, atol=1e-5)

    def test_a_picture_is_made_smaller_smoothly(self):
        stripes = np.zeros((1280, 1280, 3), np.uint8)
        stripes[:, ::2] = 255
        _, (seen,), _, _ = self.given(Image.fromarray(stripes))
        self.assertLess(abs(seen["pixel_values"][400:1200]).max(), 0.2)

    def test_words_cells_and_places(self):
        text, _, words, steps = self.given(Image.new("RGB", (640, 320), "red"), ("Red", "Ġcar", "<|im_end|>"), question="What<|im_end|> is it?")
        self.assertEqual(text, "Red car\n")
        tokens = words[0]["input_ids"][0].tolist()
        cells = [place for place, token in enumerate(tokens) if token == adapter._tokenizer().token_to_id("<|image_pad|>")]
        self.assertEqual(cells, list(range(cells[0], cells[0] + 28 * 14)))
        before, after = (adapter._tokenizer().decode(part, skip_special_tokens=False) for part in (tokens[:cells[0]], tokens[cells[-1] + 1:]))
        self.assertEqual(before, "<|im_start|>user\n<|vision_start|>")
        self.assertRegex(after, r"(?s)^<\|vision_end\|>What +is it\?\n[^<]+<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n\n</think>\n\n$")
        self.assertEqual(steps[0]["inputs_embeds"][0, cells, 0].tolist(), list(range(1, 28 * 14 + 1)))
        last = cells[0] + 28 + len(tokens) - cells[-1] - 2
        self.assertEqual([step["position_ids"][:, 0, -1].tolist() for step in steps], [[last + more] * 3 for more in range(3)])
        self.assertEqual([step["attention_mask"].shape[1] for step in steps], [len(tokens) + more for more in range(3)])
        self.assertEqual(steps[1]["past_key_values.0.key"].shape[2], len(tokens))

    def test_settings(self):
        wide = Image.new("RGB", (1000, 500), "red")
        asked = {}
        for settings in ({}, {"length": "full"}, {"detail": "fine"}, {"question": "How many?"}):
            _, (seen,), words, _ = self.given(wide, ("Red", "<|endoftext|>"), **settings)
            asked[str(settings)] = adapter._tokenizer().decode(words[0]["input_ids"][0].tolist()), seen["image_grid_thw"].tolist()
        usual, full, fine, other = asked.values()
        self.assertIn("What is in this picture?", usual[0])
        self.assertIn("few words", usual[0])
        self.assertIn("two to five plain sentences", full[0])
        self.assertIn("How many?", other[0])
        self.assertEqual([usual[1], fine[1]], [[[1, 28, 56]], [[1, 44, 90]]])

    def test_a_long_answer_stops_at_the_limit(self):
        for length, most in (("short", 120), ("full", 300)):
            text, *_, steps = self.given(Image.new("RGB", (64, 64), "red"), ["Red"] * most, length=length)
            self.assertEqual((len(steps), text), (most, "Red" * most + " ...\n"))

    def test_code_comes_without_its_frame(self):
        text, *_ = self.given(Image.new("RGB", (64, 64), "red"), ("```", "json", "Ċ", "{}", "Ċ", "```", "<|im_end|>"))
        self.assertEqual(text, "{}\n")


class Pictures(WithFolder):
    def test_upright_and_on_a_ground_that_shows_it(self):
        sideways = Image.new("RGB", (40, 20), "red")
        exif = sideways.getexif()
        exif[274] = 6
        self.assertEqual(adapter.open_picture(self.save(sideways, "turned.jpg", exif=exif)).size, (20, 40))
        for ink, ground in (((0, 0, 0, 255), (255, 255, 255)), ((255, 255, 255, 255), (128, 128, 128))):
            half = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
            half.paste(ink, (0, 0, 20, 20))
            seen = adapter.open_picture(self.save(half))
            self.assertEqual([seen.getpixel((5, 5)), seen.getpixel((30, 5))], [ink[:3], ground])

    def test_white_writing_beside_something_dark_stays_visible(self):
        logo = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
        logo.paste((0, 0, 120, 255), (0, 0, 100, 100))
        logo.paste((255, 255, 255, 255), (120, 40, 180, 50))
        seen = adapter.open_picture(self.save(logo))
        self.assertEqual([seen.getpixel((150, 45)), seen.getpixel((150, 80))], [(255, 255, 255), (128, 128, 128)])

    def test_the_first_picture_of_an_animation(self):
        frames = [Image.new("RGB", (20, 20), colour) for colour in ("red", "blue", "green")]
        path = self.save(frames[0], "moving.gif", save_all=True, append_images=frames[1:])
        self.assertEqual(adapter.open_picture(path).getpixel((5, 5)), (255, 0, 0))

    def test_a_colour_profile_is_used(self):
        lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
        seen = []
        with mock.patch.object(ImageCms, "profileToProfile", side_effect=lambda image, *rest, **more: seen.append(rest) or Image.new("RGB", image.size, "blue")):
            picture = adapter.open_picture(self.save(Image.new("RGB", (9, 9), "red"), icc_profile=lab))
        self.assertEqual((len(seen), picture.getpixel((1, 1))), (1, (0, 0, 255)))
        # a profile that does not fit the picture changes nothing
        self.assertEqual(adapter.open_picture(self.save(Image.new("RGB", (9, 9), "red"), icc_profile=b"damaged")).getpixel((1, 1)), (255, 0, 0))

    def test_deep_greys_are_neither_white_nor_black(self):
        grey = np.tile(np.arange(0, 240, 2, np.uint16), (30, 1))
        for name, values in (("deep.png", grey * 257), ("part.tif", (grey / 255).astype(np.float32))):
            seen = np.asarray(adapter.open_picture(self.save(Image.fromarray(values), name)))[..., 0]
            self.assertLess(abs(seen.astype(int) - grey).max(), 3, name)

    def test_sixteen_bits_keep_their_range_however_dark_they_are(self):
        for value, expected in ((255, 1), (4095, 16), (16383, 64), (32768, 128), (65535, 255)):
            path = self.save(Image.fromarray(np.full((30, 40), value, np.uint16)))
            self.assertEqual(adapter.open_picture(path).getpixel((5, 5)), (expected,) * 3, value)

    def test_thirty_two_bits_with_few_used(self):
        for most in (255, 65535):
            path = self.save(Image.fromarray(np.tile(np.linspace(0, most, 40, dtype=np.int32), (30, 1))), "wide.tif")
            seen = adapter.open_picture(path)
            self.assertEqual([seen.getpixel((0, 5))[0], seen.getpixel((39, 5))[0]], [0, 255], most)

    def test_a_see_through_deep_grey_is_only_that_grey(self):
        for key in (0, 32896, 65535):
            samples = np.array([[key, 10000, 32897, 65534]], np.uint16)
            seen = adapter.open_picture(self.save(Image.fromarray(samples), transparency=key))
            self.assertEqual([seen.getpixel((x, 0))[0] for x in (1, 2, 3)], [39, 128, 255], key)
        blank = Image.fromarray(np.full((8, 8), 32896, np.uint16))
        with self.assertRaisesRegex(adapter.Unsuitable, "fully transparent"):
            adapter.open_picture(self.save(blank, transparency=32896))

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

    def test_what_cannot_be_used(self):
        path = os.path.join(self.dir, "broken.png")
        with open(path, "wb") as handle:
            handle.write(b"not a picture")
        for path, question, message in ((path, "What?", "cannot be read"), (picture("codes.png"), "  ", "question is empty"),
                                        (self.save(Image.new("RGBA", (9, 9), (0, 0, 0, 0))), "What?", "fully transparent")):
            with self.assertRaisesRegex(adapter.Unsuitable, message):
                self.ask(path, question=question)


class Answers(WithFolder):
    def shapes(self):
        image = Image.new("RGB", (600, 400), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((60, 120, 220, 280), fill="red")
        draw.rectangle((380, 120, 540, 280), fill="blue")
        return image

    def test_colour_and_number(self):
        path = self.save(self.shapes())
        self.assertIn("red", self.ask(path, question="What colour is the circle?").lower())
        self.assertRegex(self.ask(path, question="How many shapes are there?").lower(), r"\b(2|two)\b")

    def test_white_is_white(self):
        self.assertIn("white", self.ask(self.save(self.shapes()), question="What colour is the background?").lower())

    def test_what_the_picture_does_not_show_is_not_made_up(self):
        answer = self.ask(self.save(self.shapes()), question="When was this picture taken?").lower()
        self.assertRegex(answer, r"\b(not|no|cannot|can't|unknown)\b")

    def test_a_full_answer_is_longer(self):
        self.assertGreater(self.ask(self.save(self.shapes()), length="full").count("."), 1)

    def test_top_and_bottom_are_not_mixed_up(self):
        image = Image.new("RGB", (400, 600), "white")
        ImageDraw.Draw(image).ellipse((140, 40, 260, 160), fill="green")
        ImageDraw.Draw(image).ellipse((140, 440, 260, 560), fill="orange")
        self.assertIn("green", self.ask(self.save(image), question="What colour is the circle at the top?").lower())

    def test_it_reads_what_is_written(self):
        answer = self.ask(picture("handwriting.png"), question="What does the first sentence under the title say?")
        self.assertIn("one character in each box", answer)

    def test_the_same_answer_every_time(self):
        path = self.save(self.shapes())
        first = self.ask(path)
        self.assertEqual(first, self.ask(path))
        self.assertTrue(first.endswith("\n") and "<" not in first and len(first) < 400, first)


class Protocol(WithFolder):
    def test_a_question_over_the_wire(self):
        bad = {"capability": "image.analyze.ask@1", "inputs": {"image": {"path": "nothing.png"}}, "output_dir": self.dir}
        lines = [{"id": 1, "method": "describe"}, {"id": 2, "method": "invoke", "params": bad},
                 {"id": 3, "method": "invoke", "params": dict(bad, capability="image.other")}, {"id": 4, "method": "shutdown"}]
        run = subprocess.run([sys.executable, os.path.join(SOURCE, "adapter.py")], capture_output=True, text=True, encoding="utf-8",
                             input="".join(json.dumps(line) + "\n" for line in lines), timeout=120)
        replies = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(replies[0]["result"]["bindings"], ["image.analyze.ask@1"])
        self.assertEqual(replies[1]["error"]["data"]["code"], "input.unsuitable")
        self.assertEqual(replies[2]["error"]["data"]["code"], "provider.failed")
        self.assertEqual(replies[3]["result"], {"ok": True})


if __name__ == "__main__":
    unittest.main()
