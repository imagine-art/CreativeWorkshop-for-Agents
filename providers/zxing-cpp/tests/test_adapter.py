"""Provider tests, run inside the tool's own isolated environment.

    .cw/envs/zxing-cpp/bin/python -I providers/zxing-cpp/tests/test_adapter.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import zxingcpp
from PIL import ExifTags, Image, ImageChops, ImageOps

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
TEXT = "https://example.com/menu?table=4"


def drawn(text, kind, scale=6):
    code = zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, kind))
    return Image.fromarray(zxingcpp.write_barcode_to_image(code, scale=scale, add_quiet_zones=True)).convert("L")


class ReadCodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        cls.qr, cls.bars = drawn(TEXT, "QRCode"), drawn("5901234123457", "EAN13", 3)

    def ask(self, *paths):
        requests = [{"jsonrpc": "2.0", "id": n, "method": "invoke", "params": {
            "capability": "image.analyze.codes@1", "inputs": {"image": {"path": path}}, "settings": {},
            "output_dir": tempfile.mkdtemp(dir=self.dir)}} for n, path in enumerate(paths)]
        lines = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input="\n".join(map(json.dumps, requests)),
                               capture_output=True, text=True, encoding="utf-8", check=True).stdout.splitlines()
        return [json.loads(line) for line in lines]

    def read(self, *pictures, suffix="png", **options):
        paths = []
        for number, picture in enumerate(pictures):
            paths.append(os.path.join(self.dir, f"{self.id()}{number}.{suffix}"))
            picture.save(paths[-1], **options)
        reports = []
        for reply in self.ask(*paths):
            with open(reply["result"]["outputs"]["codes"]["path"], encoding="utf-8") as f:
                reports.append(json.load(f))
        return reports

    def test_codes_in_a_big_photo_at_every_angle(self):
        pictures = []
        for angle in (0, 25, 90, 200):
            photo = Image.new("L", (3000, 2000), 120)
            for code, place in ((self.qr, (500, 300)), (self.bars, (1900, 1300))):
                turned = code.rotate(angle, expand=True)
                photo.paste(turned, place, Image.new("L", code.size, 255).rotate(angle, expand=True))
            pictures.append(photo)
        for report in self.read(*pictures, suffix="jpg", quality=80):
            self.assertEqual([(code["type"], code["text"]) for code in report["codes"]],
                             [("qr-code", TEXT), ("ean-13", "5901234123457")])
            for x, y in report["codes"][0]["corners"]:
                self.assertTrue(500 <= x <= 1100 and 300 <= y <= 900, (x, y))

    def test_two_identical_labels_close_together_are_both_read(self):
        row = self.bars.resize((self.bars.width, 44), Image.Resampling.NEAREST)
        page = Image.new("L", (row.width, 110), 255)
        page.paste(row, (0, 0))
        page.paste(row, (0, 60))
        report, = self.read(page)
        self.assertEqual([item["text"] for item in report["codes"]], ["5901234123457"] * 2)

    def test_many_kinds_of_codes(self):
        kinds = {"QRCode": "qr-code", "DataMatrix": "data-matrix", "Aztec": "aztec", "PDF417": "pdf417", "Code128": "code-128",
                 "Code39": "code-39"}
        reports = self.read(*(drawn("ORDER 1234", kind) for kind in kinds))
        self.assertEqual([[(code["type"], code["text"]) for code in report["codes"]] for report in reports],
                         [[(name, "ORDER 1234")] for name in kinds.values()])

    def test_white_on_black_transparent_and_without_a_white_rim(self):
        bare = self.qr.crop(ImageOps.invert(self.qr).getbbox())
        ink = Image.new("LA", bare.size, 0)
        ink.putalpha(ImageChops.invert(bare))
        for report in self.read(ImageOps.invert(self.qr), bare, ink):
            self.assertEqual([code["text"] for code in report["codes"]], [TEXT])

    def test_a_small_code_from_a_web_page(self):
        screen = Image.new("L", (400, 300), 255)
        screen.paste(drawn(TEXT, "QRCode", 2), (150, 100))
        self.assertEqual(self.read(screen)[0]["count"], 1)

    def test_two_copies_are_both_listed_from_the_left(self):
        wide = Image.new("L", (self.qr.width * 2, self.qr.height), 255)
        wide.paste(self.qr, (0, 0))
        wide.paste(self.qr, (self.qr.width, 0))
        codes = self.read(wide)[0]["codes"]
        self.assertEqual(len(codes), 2)
        self.assertLess(codes[0]["corners"][0][0], codes[1]["corners"][0][0])

    def test_text_in_any_script(self):
        words = "\u0633\u0644\u0627\u0645 \u062f\u0646\u06cc\u0627"
        self.assertEqual(self.read(drawn(words, "QRCode"))[0]["codes"][0]["text"], words)

    def test_corners_follow_a_phone_photo_that_is_stored_sideways(self):
        photo = Image.new("L", (600, 400), 200)
        photo.paste(self.qr.resize((150, 150)), (400, 30))
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        report, = self.read(photo.rotate(90, expand=True), suffix="jpg", exif=exif)
        self.assertEqual((report["width"], report["height"]), (600, 400))
        self.assertTrue(all(400 <= x <= 550 and 30 <= y <= 180 for x, y in report["codes"][0]["corners"]))

    def test_32_bit_grays_in_any_range(self):
        soft = self.qr.point(lambda value: 60 if value < 128 else 220)
        for mode, scale in (("I", 1), ("I", 257), ("F", 1 / 255), ("F", 1)):
            with self.subTest(mode=mode, scale=scale):
                report, = self.read(soft.convert(mode).point(lambda value: value * scale), suffix="tif")
                self.assertEqual([code["text"] for code in report["codes"]], [TEXT])

    def test_adjacent_integer_grays_stay_distinct(self):
        for low, high in ((20_000_000, 20_000_001), (-1_000_000_000, -999_999_999),
                          (-2_147_483_648, 2_147_483_647)):
            with self.subTest(low=low, high=high):
                picture = Image.new("I", self.qr.size)
                picture.putdata([low if value < 128 else high for value in self.qr.tobytes()])
                report, = self.read(picture, suffix="tif")
                self.assertEqual([code["text"] for code in report["codes"]], [TEXT])

    def test_32_bit_grays_without_a_code(self):
        for mode, value in (("I", 40000), ("F", 0.5)):
            with self.subTest(mode=mode):
                self.assertEqual(self.read(Image.new(mode, (60, 40), value), suffix="tif")[0]["count"], 0)
        path = os.path.join(self.dir, "nan.tif")
        picture = self.qr.convert("F")
        picture.putpixel((0, 0), float("nan"))
        picture.save(path)
        self.assertIn("not a number", self.ask(path)[0].get("error", {}).get("message", ""))

    def test_nothing_to_read(self):
        self.assertEqual(self.read(Image.effect_noise((600, 400), 60))[0], {"width": 600, "height": 400, "count": 0, "codes": []})
        path = os.path.join(self.dir, "broken.png")
        with open(path, "wb") as f:
            f.write(b"not a picture")
        self.assertEqual(self.ask(path)[0]["error"]["data"]["code"], "input.unreadable")


class LargePhotoTests(unittest.TestCase):
    def test_a_200_megapixel_phone_photo_is_not_taken_for_a_bomb(self):
        # 16320 x 12240 is what 200 MP phone cameras save; Pillow alone refuses it as a possible decompression bomb
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "phone.png")
            Image.new("1", (16320, 12240)).save(path)
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
            script = ("import sys; sys.path.insert(0, sys.argv[1]); import adapter; from PIL import Image; "
                      "print(*Image.open(sys.argv[2]).size)")
            done = subprocess.run([sys.executable, "-I", "-c", script, src, path], capture_output=True, text=True)
            self.assertEqual(done.stdout.split(), ["16320", "12240"], done.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
