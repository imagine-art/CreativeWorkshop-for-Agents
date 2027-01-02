"""Tests for document.generate.photo-book with photos that they draw themselves."""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

import typst
from PIL import Image, ImageCms

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import photo_book  # noqa: E402

RED, GREEN, BLUE = (220, 30, 30), (30, 160, 30), (30, 30, 220)
NO_LANGUAGE = staticmethod(lambda text: "")


def photo(width, height, color=BLUE, kind="JPEG", turned=1, taken=None, mode="RGB", **more):
    """A photo with a green frame, so that a crop would show."""
    image = Image.new("RGB", (width, height), GREEN)
    edge = max(2, min(width, height) // 20)
    image.paste(color, (edge, edge, width - edge, height - edge))
    if turned == 6:             # saved on its side, as phones do
        image = image.rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = turned
    if taken:
        exif.get_ifd(0x8769)[0x9003] = taken
    data = io.BytesIO()
    image.convert(mode).save(data, kind, exif=exif, **more)
    return data.getvalue()


class PhotoBookTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def zip(self, photos):
        path = os.path.join(self.tmp, "photos.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in photos.items():
                archive.writestr(name, data)
        return path

    def ask(self, photos, captions=None, **settings):
        """The result of the tool, or its message."""
        inputs = {"photos": {"path": self.zip(photos)}}
        if captions is not None:
            inputs["captions"] = {"path": os.path.join(self.tmp, "captions.csv")}
            with open(inputs["captions"]["path"], "w", encoding="utf-8") as f:
                f.write(captions)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.generate.photo-book@1", "settings": settings, "inputs": inputs, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(SRC, "adapter.py")], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        reply = json.loads(done.stdout)
        return reply["error"]["message"] if "error" in reply else reply["result"]["outputs"]["document"]

    def draw(self, photos, captions="", language=lambda text: "", **settings):
        """The pages as pictures with one pixel for each half mm, and the text that was typeset."""
        pages = []

        def compile_(path, real=typst.compile):
            with open(path, encoding="utf-8") as f:
                self.source = f.read()
            made = real(path, format="png", ppi=50.8)
            pages.extend(Image.open(io.BytesIO(page)).convert("RGB") for page in (made if isinstance(made, list) else [made]))
            return b"%PDF"
        with mock.patch.object(photo_book.typst, "compile", compile_):
            self.props = photo_book.write(self.zip(photos), captions, settings, self.tmp, "", language)["document"]["props"]
        return pages

    def frames(self, page, color):
        """The box of the photo of a color, after a check that its green frame is there on all four sides."""
        def near(pixel, wanted):
            return all(abs(a - b) < 45 for a, b in zip(pixel, wanted))
        found = [(x, y) for y in range(page.height) for x in range(page.width) if near(page.getpixel((x, y)), color)]
        left, top, right, bottom = min(x for x, _ in found), min(y for _, y in found), max(x for x, _ in found), max(y for _, y in found)
        middle = (left + right) // 2, (top + bottom) // 2
        for x, y in ((left - 2, middle[1]), (right + 2, middle[1]), (middle[0], top - 2), (middle[0], bottom + 2)):
            self.assertTrue(near(page.getpixel((x, y)), GREEN), f"the edge at {x}, {y} is cut off: {page.getpixel((x, y))} {page.size} {left, top, right, bottom}")
        return left, top, right, bottom

    def test_no_photo_is_cropped_or_squashed(self):
        shapes = {"a.jpg": (RED, photo(900, 600, RED)), "b.jpg": (BLUE, photo(600, 900, BLUE, turned=6)), "c.png": ((200, 200, 30), photo(800, 800, (200, 200, 30), "PNG"))}
        page, = self.draw({name: data for name, (_, data) in shapes.items()}, dpi=72)
        for (color, _), shape in zip(shapes.values(), (1.5, 2 / 3, 1)):
            left, top, right, bottom = self.frames(page, color)
            self.assertAlmostEqual((right - left) / (bottom - top), shape, delta=0.08)

    def test_edges_meet_and_photos_stay_apart_and_on_the_page(self):
        for shapes in ([1.5, 0.67, 1.5], [0.75, 1.33, 1.33, 0.75, 1.78], [1, 1, 1, 1], [3, 0.5]):
            words = [5 if n % 2 else 0 for n in range(len(shapes))]
            _, boxes = photo_book._arrange(shapes, words, 273, 186, 4)
            self.assertEqual(len(boxes), len(shapes))
            high = [(x, y, x + w, y + h + extra) for (x, y, w, h), extra in zip(boxes, words)]
            for (x, y, w, h), shape in zip(boxes, shapes):
                self.assertAlmostEqual(w / h, shape, places=6)
            self.assertGreaterEqual(min(min(box[:2]) for box in high), -1e-6)
            self.assertLessEqual(max(box[2] for box in high), 273 + 1e-6)
            self.assertLessEqual(max(box[3] for box in high), 186 + 1e-6)
            for n, a in enumerate(high):
                for b in high[n + 1:]:
                    apart = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
                    self.assertGreaterEqual(apart, 4 - 1e-6)

    def test_every_photo_is_there_once_and_in_order(self):
        names = [f"IMG_{n}.jpg" for n in range(1, 24)]
        small = {name: photo(60 + 30 * (n % 3), 60 + 30 * (n % 2)) for n, name in enumerate(names)}
        for about in (1, 3, 6):
            pages = self.draw(dict(reversed(small.items())), photos_per_page=about)
            self.assertEqual(re.findall(r'alt: "(.*?)"', self.source), [name[:-4] for name in names])
            self.assertAlmostEqual(len(names) / len(pages), about, delta=about * 0.5)

    def test_folders_are_chapters_and_captions_find_their_photos(self):
        data = photo(300, 200)
        photos = {"Trip/10 days in Rome/b.jpg": data, "Trip/02_Naples/a.jpg": data, "Trip/01 - Home/a.jpg": data, "Trip/__MACOSX/._a.jpg": b"x"}
        captions = 'file;caption\r\n01 - Home/a.jpg;At "home"; #1\r\nB.JPG;Two [x] \\ $y$\r\n'
        pages = self.draw(photos, captions.replace('"home"; #1', "home, #1"))
        self.assertEqual(re.findall(r'heading\("(.*?)"\)', self.source), ["Home", "Naples", "10 days in Rome"])
        self.assertEqual((len(pages), self.props["chapters"]), (3, 3))
        self.assertIn('"At home, #1"', self.source)
        self.assertIn(r'"Two [x] \\ $y$"', self.source)
        self.assertIn("Write the folder too", self.ask(photos, "a.jpg,Me"))
        self.assertIn("row 2 of the captions is for 'x.jpg'", self.ask(photos, "file,caption\nx.jpg,Me"))
        self.assertIn("row 1", self.ask(photos, "x.jpg,Me"))

    def test_captions_keep_every_word(self):
        data = {"a.jpg": photo(900, 600, RED), "b.jpg": photo(600, 900, BLUE)}

        for caption in ("many more words " * 12, "https://example.com/" + "a-long-address/" * 12):
            page, = self.draw(data, f"b.jpg,{caption}", margin=20)
            for color in (RED, BLUE):
                self.frames(page, color)                # no words on a photo
            outside = [page.getpixel((x, y)) for y in range(page.height) for x in (*range(36), *range(page.width - 36, page.width))]
            self.assertEqual(set(outside), {(255, 255, 255)})          # nothing runs off the page
        self.assertIn("do not fit", self.ask(data, "b.jpg," + "many more words " * 900))

    def test_words_from_right_to_left_begin_at_the_right(self):
        import adapter
        for caption, side in (("ہماری پہلی شام", "right"), ("Our first evening", "left")):
            page, = self.draw({"a.jpg": photo(900, 600)}, f"a.jpg,{caption}", adapter._language)
            below = self.frames(page, BLUE)
            strip = page.convert("L").crop((0, below[3] + 20, page.width, page.height))
            dark = strip.point(lambda value: 255 * (value < 160)).getbbox()
            self.assertEqual(side, "right" if (dark[0] + dark[2]) / 2 > page.width / 2 else "left")

    def test_the_cover_and_page_numbers(self):
        photos = {"a.jpg": photo(900, 600, RED), "cover.jpg": photo(900, 600, BLUE), "z.jpg": photo(900, 600, (200, 200, 30))}
        pages = self.draw(photos, title='The "best" #1', subtitle="2026", photos_per_page=1, page_numbers=True)
        self.assertEqual(len(pages), 3)
        self.frames(pages[0], BLUE)
        self.frames(pages[1], RED)
        self.assertEqual(len(self.draw(photos, photos_per_page=1)), 3)       # without a title it is a photo like the others
        self.assertIn("title does not fit", self.ask(photos, title="word " * 700))

    def test_the_date_orders_photos(self):
        photos = {"a.jpg": photo(300, 200, taken="2026:08:02 10:00:00"), "b.jpg": photo(300, 200),
                  "c.jpg": photo(300, 200, taken="2026:08:01 23:00:00"), "d.jpg": photo(300, 200, taken="0000:00:00 00:00:00")}
        self.draw(photos, order="date")
        self.assertEqual(re.findall(r'alt: "(.*?)"', self.source), ["c", "a", "b", "d"])
        self.assertIn("b.jpg, d.jpg", self.props["warnings"][-1])

    def test_large_photos_are_reduced_and_small_ones_named(self):
        photos = {"large.jpg": photo(4000, 3000), "small.jpg": photo(300, 200)}
        made = self.ask(photos, photos_per_page=1)
        self.assertIn("small.jpg", made["props"]["warnings"][0])
        self.assertNotIn("large.jpg", made["props"]["warnings"][0])
        with open(made["path"], "rb") as f:
            widths = sorted(int(width) for width in re.findall(rb"/Width (\d+)", f.read()))
        self.assertEqual(widths[0], 300)                # as it was
        self.assertLess(widths[-1], 3100)               # 248 mm at 300 dots per inch are 2930

    def test_other_kinds_of_pictures_keep_their_colors(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        deep = io.BytesIO()
        Image.new("I;16", (2000, 1500), 128 * 257).save(deep, "TIFF")
        for name, data, color in (("a.tif", deep.getvalue(), (128,) * 3), ("b.webp", photo(2000, 1500, RED, "WEBP", lossless=True), RED),
                                  ("c.jpg", photo(2000, 1500, RED, icc_profile=profile, quality=95), RED), ("d.gif", photo(200, 150, RED, "GIF"), RED)):
            with self.subTest(name):
                page, = self.draw({name: data}, dpi=72)
                for got, wanted in zip(page.getpixel((page.width // 2, page.height // 2)), color):
                    self.assertAlmostEqual(got, wanted, delta=6)

    def test_what_cannot_be_used_is_said(self):
        good = photo(300, 200)
        self.assertIn("IMG_1.HEIC", self.ask({"a.jpg": good, "IMG_1.HEIC": b"x"})["props"]["warnings"][0])
        for photos, words in (({"IMG_1.HEIC": b"x"}, "Save them as JPEG"), ({"notes.txt": b"x"}, "no photos"),
                              ({"a.jpg": good[:200]}, "a.jpg is damaged"), ({"a.jpg": b"hello"}, "a.jpg is damaged")):
            self.assertIn(words, self.ask(photos))
        self.assertIn("background", self.ask({"a.jpg": good}, background="blue"))
        for other in ("%PDF-1.7\n", "PK\x03\x04\0\0"):      # a PDF and a spreadsheet
            self.assertIn("Save the table as CSV", self.ask({"a.jpg": good}, other))

    def test_the_same_photos_give_the_same_book(self):
        photos = {"a.jpg": photo(900, 600), "b.jpg": photo(600, 900)}
        made = []
        for _ in range(2):
            with open(self.ask(photos, title="Us")["path"], "rb") as f:
                made.append(f.read())
        self.assertEqual(*made)


if __name__ == "__main__":
    unittest.main()
