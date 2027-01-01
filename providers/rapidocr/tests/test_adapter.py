import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import fitz
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestRapidOcrAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img = os.path.join(self.tmp.name, "text.png")
        im = Image.new("RGB", (560, 120), (255, 255, 255))
        d = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=42)
        d.text((28, 34), "HELLO WORKSHOP 2026", fill=(0, 0, 0), font=font)
        im.save(self.img)

        self.pdf = os.path.join(self.tmp.name, "scan.pdf")
        doc = fitz.open()
        page = doc.new_page(width=420, height=120)
        page.insert_image(fitz.Rect(10, 10, 410, 100), filename=self.img)
        doc.save(self.pdf)
        doc.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_image_ocr_and_searchable_pdf(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r1 = adapter.invoke({
            "capability": "image.analyze.text@1",
            "inputs": {"image": {"path": self.img, "format": "png"}},
            "settings": {"format": "json"},
            "output_dir": out_dir,
        })
        with open(r1["outputs"]["result"]["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("HELLO", data["text"].upper())
        self.assertGreaterEqual(data["line_count"], 1)

        r2 = adapter.invoke({
            "capability": "document.ocr.searchable-pdf@1",
            "inputs": {"document": {"path": self.pdf, "format": "pdf"}},
            "settings": {"dpi": 200},
            "output_dir": out_dir,
        })
        out_pdf = r2["outputs"]["document"]["path"]
        self.assertTrue(os.path.isfile(out_pdf))
        doc = fitz.open(out_pdf)
        try:
            extracted = doc[0].get_text()
        finally:
            doc.close()
        self.assertIn("HELLO", extracted.upper())

    def _searchable(self, doc):
        path = os.path.join(self.tmp.name, "in.pdf")
        doc.save(path)
        result = adapter.invoke({
            "capability": "document.ocr.searchable-pdf@1", "inputs": {"document": {"path": path}},
            "settings": {}, "output_dir": self.tmp.name})["outputs"]["document"]
        with open(result["path"], "rb") as f:
            return fitz.open("pdf", f.read()), result["props"]["ocr_lines"]

    @staticmethod
    def _page(real, scanned, rotation=0):
        scan = fitz.open()
        page = scan.new_page(width=400, height=200)
        for x, y, text in scanned:
            page.insert_text((x, y), text, fontsize=20)
        doc = fitz.open()
        page = doc.new_page(width=400, height=200)
        page.insert_image(page.rect, pixmap=scan[0].get_pixmap(dpi=200))
        for x, y, text in real:
            page.insert_text((x, y), text, fontsize=20)
        page.set_rotation(rotation)
        return doc

    def test_only_missing_text_is_added(self):
        invoice, total = (40, 60, "INVOICE 4821"), (40, 130, "Total due 250")
        cases = {
            "text only": ([invoice, total], [], 0, 0),
            "text and scan": ([invoice], [total], 0, 1),
            "one line": ([(40, 60, "Name:")], [(110, 60, "Jonathan Smith")], 0, 1),
            "same word twice": ([(30, 60, "Rent 250")], [(125, 60, "250 paid")], 0, 1),
            "same line elsewhere": ([invoice], [(40, 130, "INVOICE 4821")], 0, 1),
            "sideways": ([(40, 60, "Name:")], [(110, 60, "Jonathan Smith")], 90, 1),
            "upside down": ([invoice], [total], 180, 1),
        }
        for name, (real, scanned, rotation, added) in cases.items():
            with self.subTest(name):
                first, lines = self._searchable(self._page(real, scanned, rotation))
                self.assertEqual(lines, added)
                expected = "".join(text for _, _, text in real + scanned)
                squeeze = lambda text: sorted("".join(text.split()))  # noqa: E731
                self.assertEqual(squeeze(first[0].get_text()), squeeze(expected))
                again, lines = self._searchable(first)
                self.assertEqual(lines, 0)
                self.assertEqual(again[0].get_text(), first[0].get_text())

    def test_text_that_does_not_match_the_page_is_not_trusted(self):
        doc = self._page([], [(40, 60, "INVOICE 4821")])
        doc[0].insert_text((40, 60), "zzqx kkwv", fontsize=20, render_mode=3)
        result, lines = self._searchable(doc)
        self.assertEqual(lines, 1)
        self.assertIn("INVOICE", result[0].get_text())

    def test_wrong_digit_in_hidden_text_does_not_hide_the_visible_number(self):
        doc = self._page([], [(40, 60, "INVOICE 4821")])
        doc[0].insert_text((40, 60), "INVOICE 4820", fontsize=20, render_mode=3)
        result, lines = self._searchable(doc)
        self.assertEqual(lines, 1)
        self.assertIn("4821", result[0].get_text())
        self.assertEqual(result[0].get_text().count("INVOICE"), 1)
        again, lines = self._searchable(result)
        self.assertEqual(lines, 0)
        self.assertEqual(again[0].get_text(), result[0].get_text())

    def test_boxes_of_a_tagged_photo_fit_the_upright_picture(self):
        results = []
        for orientation, stored in ((1, None), (6, Image.Transpose.ROTATE_90), (3, Image.Transpose.ROTATE_180)):
            path = os.path.join(self.tmp.name, f"photo{orientation}.png")
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = orientation
            with Image.open(self.img) as im:
                (im if stored is None else im.transpose(stored)).save(path, exif=exif)
            result = adapter.invoke({
                "capability": "image.analyze.text@1", "inputs": {"image": {"path": path}},
                "settings": {"format": "json"}, "output_dir": self.tmp.name,
            })
            with open(result["outputs"]["result"]["path"], encoding="utf-8") as f:
                results.append(json.load(f)["lines"])
        self.assertTrue(results[0])
        self.assertEqual(results[1], results[0])
        self.assertEqual(results[2], results[0])

    def test_searchable_pdf_text_on_rotated_page(self):
        rotated = os.path.join(self.tmp.name, "rotated.png")
        with Image.open(self.img) as im:
            im.rotate(90, expand=True).save(rotated)
        doc = fitz.open()
        page = doc.new_page(width=120, height=560)
        page.insert_image(page.rect, filename=rotated)
        page.set_rotation(90)
        doc.save(self.pdf)
        doc.close()

        result = adapter.invoke({
            "capability": "document.ocr.searchable-pdf@1",
            "inputs": {"document": {"path": self.pdf, "format": "pdf"}},
            "output_dir": self.tmp.name,
        })
        with fitz.open(result["outputs"]["document"]["path"]) as out:
            self.assertIn("2026", out[0].get_text())

    def test_searchable_pdf_keeps_chinese_text(self):
        items = [{"text": "你好世界", "box": [[30, 30], [300, 30], [300, 90], [30, 90]]}]
        with mock.patch.object(adapter, "_run_ocr", return_value=items):
            result = adapter.invoke({
                "capability": "document.ocr.searchable-pdf@1",
                "inputs": {"document": {"path": self.pdf, "format": "pdf"}},
                "output_dir": self.tmp.name,
            })
        with fitz.open(result["outputs"]["document"]["path"]) as out:
            self.assertIn("你好世界", out[0].get_text())

    def test_cmyk_and_16_bit_images_are_read(self):
        with Image.open(self.img) as im:
            cmyk = os.path.join(self.tmp.name, "cmyk.jpg")
            im.convert("CMYK").save(cmyk)
            grey = os.path.join(self.tmp.name, "grey16.png")
            Image.fromarray(np.asarray(im.convert("L")).astype(np.uint16) * 257).save(grey)
        for path in (cmyk, grey):
            result = adapter.invoke({
                "capability": "image.analyze.text@1",
                "inputs": {"image": {"path": path}},
                "settings": {"format": "txt"},
                "output_dir": self.tmp.name,
            })
            with open(result["outputs"]["result"]["path"], encoding="utf-8") as f:
                self.assertIn("HELLO", f.read().upper(), path)


    def test_32_bit_grey_images_are_read(self):
        with Image.open(self.img) as im:
            grey = np.asarray(im.convert("L"))
        for mode, samples in (("I", grey.astype(np.int32) * 257), ("F", grey.astype(np.float32) / 255)):
            with self.subTest(mode=mode):
                path = os.path.join(self.tmp.name, "grey32.tif")
                Image.fromarray(samples, mode).save(path)
                result = adapter.invoke({
                    "capability": "image.analyze.text@1",
                    "inputs": {"image": {"path": path}},
                    "settings": {"format": "txt"},
                    "output_dir": self.tmp.name,
                })
                with open(result["outputs"]["result"]["path"], encoding="utf-8") as f:
                    self.assertIn("HELLO", f.read().upper())

    def test_32_bit_values_without_a_known_brightness_are_refused(self):
        for mode, value, note in (("I", 70000, "0 to 65535"), ("I", -1, "0 to 65535"),
                                  ("F", 255.0, "0 is black"), ("F", float("nan"), "0 is black")):
            with self.subTest(mode=mode, value=value):
                path = os.path.join(self.tmp.name, "grey32.tif")
                Image.new(mode, (40, 30), value).save(path)
                with self.assertRaisesRegex(ValueError, note):
                    adapter.invoke({"capability": "image.analyze.text@1", "inputs": {"image": {"path": path}},
                                    "settings": {}, "output_dir": self.tmp.name})


class HardcodedCaptionTests(unittest.TestCase):
    """Captions drawn into a video come out with their words and the times they come and go."""
    SAID = [(0.5, 1.5, "Where were you?"), (1.5, 2.5, "Nobody saw you leave\nthe house at 10:30."), (3.0, 4.0, "No.")]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def video(self, captions, seconds=4.5, size=(640, 360), place=0.8, extra=None):
        """Ten frames a second of a moving picture with captions (start, end, text) in it."""
        path = os.path.join(self.tmp.name, "film.mp4")
        out = cv2.VideoWriter(path, cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
        self.assertTrue(out.isOpened())
        font = ImageFont.load_default(size=26)
        across, down = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
        for n in range(round(seconds * 10)):
            tones = [np.sin((across * a + down * b) / 60 + n / 5) * 70 + 110 for a, b in ((1, 0), (0, 1), (1, 1))]
            im = Image.fromarray(np.stack(tones, axis=2).astype(np.uint8))
            draw = ImageDraw.Draw(im)
            for start, end, text in captions:
                if round(start * 10) <= n < round(end * 10):
                    draw.multiline_text((size[0] / 2, size[1] * place), text, font=font, anchor="mm", align="center",
                                        fill="white", stroke_width=2, stroke_fill="black")
            if extra:
                extra(draw, n)
            out.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
        out.release()
        return path

    def read(self, path, **settings):
        result = adapter.invoke({"capability": "video.subtitle.read-from-picture@1", "inputs": {"video": {"path": path}},
                                 "settings": settings, "output_dir": self.tmp.name})["outputs"]["subtitle"]
        with open(result["path"], encoding="utf-8", newline="") as f:
            return f.read(), result["props"]

    def cues(self, path, **settings):
        text, _ = self.read(path, **settings)
        return [tuple(block.split("\n", 2)[1:]) for block in text.strip().split("\n\n")]

    def refused(self, path, **settings):
        with self.assertRaises(adapter.Stop) as stop:
            self.read(path, **settings)
        return stop.exception.code

    def test_words_lines_and_times(self):
        text, props = self.read(self.video(self.SAID))
        self.assertEqual(text, "1\n00:00:00,500 --> 00:00:01,500\nWhere were you?\n\n"
                               "2\n00:00:01,500 --> 00:00:02,500\nNobody saw you leave\nthe house at 10:30.\n\n"
                               "3\n00:00:03,000 --> 00:00:04,000\nNo.\n\n")
        self.assertEqual(props, {"format": "srt", "captions": 3})

    def test_vtt_of_a_tall_video_in_a_folder_with_other_letters(self):
        folder = os.path.join(self.tmp.name, "100% %d \u0641\u0644\u0645")
        os.mkdir(folder)
        path = shutil.move(self.video([(0.5, 2, "Salt & pepper?")], 2.5, (360, 640), 0.5), os.path.join(folder, "a %03d.mp4"))
        self.assertEqual(self.read(path, format="vtt", position="middle")[0],
                         "WEBVTT\n\n00:00:00.500 --> 00:00:02.000\nSalt &amp; pepper?\n\n")

    def test_a_logo_is_left_out_and_named(self):
        font = ImageFont.load_default(size=22)
        path = self.video(self.SAID, extra=lambda draw, n: draw.text((530, 320), "NEWS 24", font=font, fill="white"))
        text, props = self.read(path)
        self.assertNotIn("NEWS", text)
        self.assertEqual(props["captions"], 3)
        self.assertIn("NEWS 24", props["warnings"][-1])

    def test_quick_captions_only_join_when_the_first_words_are_kept(self):
        def line(text, start, end):
            return SimpleNamespace(text=text, start=start, end=end, score=0.98, box=(0, 0, 80, 20))

        for first, second, joined in (("Wait!", "What are you doing?", False), ("No.", "Now go.", False),
                                      ("Where were", "Where were you?", True), ("你好", "你好世界", True)):
            with self.subTest(first=first):
                lines = adapter.captions._joined([line(first, 0, 0.6), line(second, 0.6, 2)])
                self.assertEqual([(s.text, s.start, s.end) for s in lines],
                                 [(second, 0, 2)] if joined else [(first, 0, 0.6), (second, 0.6, 2)])

    def test_words_that_appear_one_after_another_are_one_caption(self):
        words = "Nobody saw you leave".split()
        path = self.video([(0.5 + n * 0.3, 0.8 + n * 0.3 if n < 3 else 2.5, " ".join(words[:n + 1])) for n in range(4)], 3)
        self.assertEqual(self.cues(path), [("00:00:00,500 --> 00:00:02,500", "Nobody saw you leave")])

    def test_a_short_line_under_a_longer_one_is_kept(self):
        def talk(draw, n):
            if 5 <= n < 20:
                draw.multiline_text((168, 270), "- Are you coming with us?\n- No.", font=ImageFont.load_default(size=26),
                                    fill="white", stroke_width=2, stroke_fill="black")
        path = self.video([(2.5, 3.5, "Where were you?"), (4, 5, "Nobody saw you."), (5.5, 6.5, "Of course not.")], 7, extra=talk)
        self.assertEqual(self.cues(path)[0], ("00:00:00,500 --> 00:00:02,000", "- Are you coming with us?\n- No."))

    def test_a_change_of_scene_does_not_split_a_caption(self):
        def flash(draw, n):
            if n % 8 < 4:
                draw.rectangle((0, 0, 640, 262), fill="navy")
                draw.rectangle((0, 262, 150, 360), fill="olive")
        self.assertEqual(self.cues(self.video([(0.5, 2.5, "Where were you?")], 3, extra=flash)),
                         [("00:00:00,500 --> 00:00:02,500", "Where were you?")])

    def test_says_when_there_is_nothing_to_read(self):
        path = self.video(self.SAID[:1], 2)
        self.assertEqual(self.refused(path, position="top"), "video.no-captions")
        self.assertEqual(self.refused(self.video([], 1)), "video.no-captions")
        with mock.patch.object(adapter.captions, "read", return_value=([], ["NEWS 24"], 9)), \
                self.assertRaisesRegex(adapter.Stop, "never changes.*NEWS 24"):
            self.read(path)
        with open(path, "wb") as f:
            f.write(b"not a video")
        self.assertEqual(self.refused(path), "video.missing-picture")

    def test_unclear_captions_are_pointed_out(self):
        def cues(*scores):
            return [{"start": n, "end": n + 1, "text": "word", "score": score} for n, score in enumerate(scores)]
        for scores, note in (((0.99, 0.7, 0.99), "check the words at 00:00:01.000"), ((0.7, 0.8, 0.99), "other alphabets")):
            with self.subTest(scores), mock.patch.object(adapter.captions, "read", return_value=(cues(*scores), [], 9)):
                self.assertIn(note, self.read("film.mp4")[1]["warnings"][0])

    def test_a_longer_line_replaces_its_part_only_with_the_same_words(self):
        def line(text, start, *parts):
            return SimpleNamespace(text=text, start=start, parts=list(parts))
        part = line("Where were", 1)
        for text, kept in (("Where were you?", [("Where were you?", 1)]), ("%# 1l", [("Where were", 1)])):
            with self.subTest(text):
                self.assertEqual([(x.text, x.start) for x in adapter.captions._whole([part, line(text, 2, part)])], kept)


if __name__ == "__main__":
    unittest.main()
