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


    def test_thin_pictures_get_a_margin_instead_of_gigabytes(self):
        # The engine scales the short side up to 736 pixels: 1 by 1000 would become 736 by 736,000.
        for size in ((1, 1000), (1000, 1), (5, 400)):
            with self.subTest(size=size):
                path = os.path.join(self.tmp.name, "thin.png")
                Image.new("RGB", size, (30, 60, 90)).save(path)
                fitted = adapter._not_too_thin(path)
                self.assertLessEqual(max(fitted.size), adapter.MOST_STRETCH * min(fitted.size))
                self.assertEqual(fitted.getpixel((0, 0)), (30, 60, 90))            # the picture stays at the top left
                self.assertEqual(fitted.getpixel((fitted.width - 1, fitted.height - 1)), (30, 60, 90))   # its own colour
        pixels = np.zeros((300, 4, 3), np.uint8)
        fitted = adapter._not_too_thin(pixels)
        self.assertIsInstance(fitted, np.ndarray)
        self.assertEqual(fitted.shape, (300, 19, 3))
        with mock.patch.object(adapter, "_engine", return_value=lambda image: (None, None)) as engine:
            adapter._run_ocr(pixels, 0.2)
        self.assertEqual(engine.call_count, 1)

    def test_padding_preserves_light_and_dark_text_on_transparency(self):
        for ink in ("white", "black"):
            with self.subTest(ink=ink):
                strip = Image.new("RGBA", (1000, 50))
                strip.paste(ink, (20, 5, 35, 40))
                fitted = adapter._not_too_thin(strip)
                self.assertEqual(fitted.size, (1000, 63))
                self.assertEqual(fitted.getpixel((20, 5)), strip.getpixel((20, 5)))
                self.assertEqual(fitted.getpixel((20, 60))[-1], 0)

    def test_ordinary_pictures_reach_the_engine_unchanged(self):
        self.assertEqual(adapter._not_too_thin(self.img), self.img)
        tall = os.path.join(self.tmp.name, "receipt.png")
        Image.new("RGB", (300, 3000), "white").save(tall)          # 10 times as long as wide: left alone
        self.assertEqual(adapter._not_too_thin(tall), tall)
        pixels = np.zeros((40, 400, 3), np.uint8)
        self.assertIs(adapter._not_too_thin(pixels), pixels)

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
