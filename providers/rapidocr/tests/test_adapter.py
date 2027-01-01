import json
import os
import sys
import tempfile
import unittest
from unittest import mock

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

    def test_contrast_is_separate_from_recognition_confidence(self):
        image = Image.new("RGB", (100, 60), "white")
        draw = ImageDraw.Draw(image)
        boxes = []
        for top, shade in ((0, 0), (20, 235), (40, 200)):
            draw.rectangle((5, top + 4, 60, top + 12), fill=(shade,) * 3)
            boxes.append([[0, top], [100, top], [100, top + 20], [0, top + 20]])
        image.save(self.img)
        params = {"capability": "image.analyze.text@1", "inputs": {"image": {"path": self.img}},
                  "settings": {}, "output_dir": self.tmp.name}
        result = [(box, label, 0.99) for box, label in zip(boxes, ("Dark", "Faint", "Grey"))]
        with mock.patch.object(adapter, "_engine") as engine:
            engine.return_value.return_value = (result, None)
            path = adapter.invoke(params)["outputs"]["result"]["path"]
            with open(path, encoding="utf-8") as stream:
                data = json.load(stream)
            self.assertEqual([line["confidence"] for line in data["lines"]], [0.99] * 3)
            self.assertEqual([line["contrast"] for line in data["lines"]], [21.0, 1.19, 1.67])
            params["settings"]["format"] = "txt"
            with open(adapter.invoke(params)["outputs"]["result"]["path"], encoding="utf-8") as stream:
                self.assertEqual(stream.read(), "Dark\nFaint\nGrey\n")

    def test_contrast_uses_the_polygon_and_visible_pixels(self):
        image = Image.new("RGBA", (100, 100), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 20, 20), fill="black")
        draw.rectangle((40, 40, 60, 60), fill=(0, 0, 0, 0))
        box = [[50, 0], [100, 50], [50, 100], [0, 50]]
        self.assertEqual(adapter._contrast(image, box), 1.0)
        draw.rectangle((40, 40, 60, 60), fill="black")
        self.assertEqual(adapter._contrast(image, box), 21.0)
        self.assertIsNone(adapter._contrast(image, [[-10, 0], [-1, 0], [-1, 10], [-10, 10]]))

    def test_contrast_ignores_isolated_noise_and_handles_inverted_text(self):
        image = Image.new("L", (100, 100), 0)
        box = [[-2, 0], [100, 0], [100, 102], [-2, 102]]
        image.putpixel((5, 5), 255)
        self.assertEqual(adapter._contrast(image, box), 1.0)
        ImageDraw.Draw(image).rectangle((20, 20, 80, 80), fill=255)
        self.assertEqual(adapter._contrast(image, box), 21.0)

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
        self.assertGreater(max(line["contrast"] for line in data["lines"]), 10)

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

    def test_words_lie_over_the_words_in_the_picture(self):
        """Blacking out or marking a word goes by its place in the added text."""
        scan = fitz.open()
        page = scan.new_page(width=595, height=300)
        for y, text in ((60, "Invoice for the annual maintenance with one mill"), (120, "Reply to our office before end of June")):
            page.insert_text((50, y), text, fontname="cour", fontsize=14)
        real = {word[4]: fitz.Rect(word[:4]) for word in page.get_text("words")}
        for rotation in (0, 90, 180, 270):
            for sideways in (False, True):      # a table that reads downwards, on an upright page
                with self.subTest(rotation=rotation, sideways=sideways):
                    shown = page.rect if not sideways else fitz.Rect(0, 0, 300, 595)
                    doc = fitz.open()
                    sheet = doc.new_page(width=shown.width, height=shown.height)
                    sheet.insert_image(sheet.rect, pixmap=page.get_pixmap(dpi=200), rotate=270 if sideways else 0)
                    if rotation:                # the same picture, stored turned and shown upright
                        flat, doc = doc, fitz.open()
                        wide, high = (shown.height, shown.width) if rotation % 180 else (shown.width, shown.height)
                        sheet = doc.new_page(width=wide, height=high)
                        sheet.show_pdf_page(sheet.rect, flat, 0, rotate=rotation)
                        sheet.set_rotation(rotation)
                    result, _ = self._searchable(doc)
                    found = {word[4]: fitz.Rect(word[:4]) * result[0].rotation_matrix for word in result[0].get_text("words")}
                    hits = 0
                    for word, place in real.items():
                        if sideways:
                            place = fitz.Rect(300 - place.y1, place.x0, 300 - place.y0, place.x1)
                        if word in found:
                            hits += 1
                            self.assertGreater((found[word].normalize() & place).get_area(), 0.7 * place.get_area(), word)
                    self.assertGreaterEqual(hits, 8)
                    if not sideways:            # the engine finds these word by word
                        self.assertTrue(result[0].search_for("annual maintenance"))

    def test_a_word_ends_where_it_ends_in_the_picture(self):
        """On a widely spaced line the gap after a word is not part of the word."""
        for upright in (False, True):
            for gap in (0.5, 3, 10, 20, 60):
                with self.subTest(upright=upright, gap=gap):
                    edges = [(30, 35), (35, 40), (40, 40 + gap), (40 + gap, 48 + gap), (48 + gap, 53 + gap)]
                    letters = [[[a, 20], [b, 20], [b, 32], [a, 32]] for a, b in edges]
                    box = fitz.Rect(30, 20, 53 + gap, 32)
                    if upright:
                        letters = [[[y, x] for x, y in letter] for letter in letters]
                        box = fitz.Rect(20, 30, 32, 53 + gap)
                        if box.height <= 1.5 * box.width:       # read as a line from left to right
                            continue
                    with fitz.open() as doc:
                        page = doc.new_page(width=200, height=200)
                        shape = page.new_shape()
                        adapter._write_line(shape, {"text": "to me", "letters": letters, "scale": 1}, box, [("to me", 0)], 0)
                        shape.commit()
                        words = {word[4]: word[1:4:2] if upright else word[0:3:2] for word in page.get_text("words")}
                        for word, start, stop in (("to", 30, 40), ("me", 40 + gap, 53 + gap)):
                            self.assertAlmostEqual(words[word][0], start, delta=0.3)
                            self.assertAlmostEqual(words[word][1], stop, delta=0.3)
                        self.assertTrue(page.search_for("to me"))

    def test_words_follow_a_line_that_lies_askew(self):
        text, slope = "first words of a long line on a tilted scan last", 0.035
        wide = 450 / len(text)
        for upright in (False, True):
            with self.subTest(upright=upright), fitz.open() as doc:
                letters = []
                for place in range(len(text)):
                    a, b = 40 + place * wide, 40 + (place + 1) * wide
                    quad = [[a, 40 + slope * (a - 40)], [b, 40 + slope * (b - 40)],
                            [b, 52 + slope * (b - 40)], [a, 52 + slope * (a - 40)]]
                    letters.append([[y, x] for x, y in quad] if upright else quad)
                box = fitz.Rect(40, 40, 490, 52 + slope * 450)
                page = doc.new_page(width=600, height=600)
                shape = page.new_shape()
                adapter._write_line(shape, {"text": text, "letters": letters, "scale": 1},
                                    fitz.Rect(box.y0, box.x0, box.y1, box.x1) if upright else box, [(text, 0)], 0)
                shape.commit()
                words = {word[4]: fitz.Rect(word[:4]) for word in page.get_text("words")}
                for word in ("first", "last"):
                    at = text.index(word)
                    true = 46 + slope * (at + len(word) / 2) * wide
                    low, high = (words[word].x0, words[word].x1) if upright else (words[word].y0, words[word].y1)
                    self.assertAlmostEqual((low + high) / 2, true, delta=1.5)
                    self.assertLess(high - low, 16)
                self.assertTrue(page.search_for("words of a"))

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


if __name__ == "__main__":
    unittest.main()
