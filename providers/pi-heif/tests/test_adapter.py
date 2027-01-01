"""Provider tests, run inside the tool's own isolated environment.

    .cw/envs/pi-heif/bin/python -I providers/pi-heif/tests/test_adapter.py

The HEIC files beside this one are drawings made for these tests:
turned.heic    lies on its side, with a note to turn it, a Display P3 profile, a date and a place
cutout.heic    a blue disc on nothing
several.heic   two pictures; the second one, blue and wider, is the main one
wide.heic      plain Display P3 green, without a profile; wide-brown.heic is (200, 120, 80) in Display P3
tiles.heic     six tiles of 64 x 64 pixels that make one photo, as iPhones store it
ten-bit.heic   (200, 120, 80) in 10 bits, and nothing on the right half
hdr-pq.heic    nine patches in BT.2020 with the PQ curve: white, two grays, red, green, blue, brown, black, and light
hdr-hlg.heic   of 1,000 nits. The same with the HLG curve
"""
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

from PIL import ExifTags, Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402


class FromHeic(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": n, **request}) + "\n" for n, request in enumerate(requests))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=lines, capture_output=True, text=True, encoding="utf-8",
                              check=True)
        return [json.loads(line) for line in done.stdout.splitlines()]

    def convert(self, name, **settings):
        reply = self.call({"method": "invoke", "params": {
            "capability": "image.format.open-heic@1", "settings": settings, "output_dir": self.tmp,
            "inputs": {"image": {"path": os.path.join(HERE, name)}}}})[0]
        if "error" in reply:
            return None, reply["error"]["data"]
        made = reply["result"]["outputs"]["image"]
        with Image.open(made["path"]) as image:
            image.load()
            self.assertEqual(image.size, (made["props"]["width"], made["props"]["height"]))
            self.assertEqual({"JPEG": "jpg", "PNG": "png"}[image.format], made["format"])
        return image, made["props"]

    def save(self, name, data):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def assert_near(self, found, wanted, delta=6):
        self.assertLessEqual(max(abs(a - b) for a, b in zip(found, wanted)), delta, (found, wanted))

    def test_describe(self):
        self.assertEqual(self.call({"method": "describe"})[0]["result"]["bindings"], ["image.format.open-heic@1"])

    def test_the_photo_is_turned_once(self):
        """Its EXIF block says that it lies on its side. After turning it must not say so any more."""
        for kind in ("jpg", "png"):
            with self.subTest(kind):
                image, _ = self.convert("turned.heic", format=kind)
                self.assertEqual(image.size, (64, 96))
                for place, colour in (((8, 8), (40, 60, 220)), ((56, 8), (230, 40, 40)),
                                      ((8, 88), (240, 220, 60)), ((56, 88), (40, 200, 60))):
                    self.assert_near(image.getpixel(place), colour, 8)
                self.assertEqual(image.getexif().get(ExifTags.Base.Orientation, 1), 1)

    def test_details_are_kept_unless_told_otherwise(self):
        for kind in ("jpg", "png"):
            with self.subTest(kind):
                image, _ = self.convert("turned.heic", format=kind)
                exif = image.getexif()
                self.assertEqual((exif[ExifTags.Base.Make], exif[ExifTags.Base.DateTime]), ("Phone", "2026:12:29 08:30:00"))
                self.assertEqual(exif.get_ifd(ExifTags.IFD.GPSInfo)[2], (24.0, 51.0, 36.0))
                image, _ = self.convert("turned.heic", format=kind, keep_details=False)
                self.assertEqual(dict(image.getexif()), {})
                self.assertIn("icc_profile", image.info)        # says nothing about the person, and the colours need it
                with open(os.path.join(self.tmp, f"photo.{kind}"), "rb") as f:
                    self.assertNotIn(b"Phone", f.read())

    def test_the_profile_stays_with_the_colours_it_describes(self):
        image, _ = self.convert("turned.heic")
        self.assertEqual(len(image.info["icc_profile"]), 588)
        self.assertNotIn("icc_profile", self.convert("wide.heic")[0].info)

    def test_wide_colours_without_a_profile(self):
        """The strongest green of Display P3 is stronger than any on an ordinary screen, which shows its own strongest."""
        self.assert_near(self.convert("wide.heic", format="png")[0].getpixel((16, 16)), (0, 255, 0), 1)
        self.assert_near(self.convert("wide-brown.heic", format="png")[0].getpixel((16, 16)), (213, 115, 70), 1)

    def test_hdr_photos_look_right_on_an_ordinary_screen(self):
        wanted = ((246,) * 3, (128,) * 3, (51,) * 3, (246, 0, 0), (0, 246, 0), (0, 0, 246), (204, 128, 77), (0,) * 3, (255,) * 3)
        for name in ("hdr-pq.heic", "hdr-hlg.heic"):
            with self.subTest(name):
                image, _ = self.convert(name, format="png")
                self.assertEqual(image.mode, "RGB")
                for n, colour in enumerate(wanted):
                    self.assert_near(image.getpixel((16 + 32 * n, 16)), colour, 2)

    def test_see_through_parts(self):
        image, _ = self.convert("cutout.heic", format="png")
        self.assertEqual((image.mode, image.getpixel((2, 2))[3]), ("RGBA", 0))
        self.assert_near(image.getpixel((32, 32)), (20, 160, 220, 255))
        image, _ = self.convert("cutout.heic")
        self.assert_near(image.getpixel((2, 2)), (255, 255, 255))
        self.assert_near(image.getpixel((32, 32)), (20, 160, 220))

    def test_the_main_picture_of_several(self):
        image, props = self.convert("several.heic")
        self.assertEqual((image.size, props["pictures_in_file"]), ((80, 64), 2))
        self.assert_near(image.getpixel((40, 32)), (30, 30, 200), 8)

    def test_quality_changes_the_size_of_the_file(self):
        photo = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "heic", "landscape.heic")
        sizes = []
        for quality in (20, 92):
            self.convert(photo, quality=quality)
            sizes.append(os.path.getsize(os.path.join(self.tmp, "photo.jpg")))
        self.assertGreater(sizes[1], 1.5 * sizes[0])

    def test_a_jpeg_under_the_name_of_a_heic(self):
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        exif[ExifTags.Base.Make] = "Phone"
        photo = Image.new("RGB", (64, 32), "red")
        photo.paste("blue", (0, 0, 32, 32))
        data = io.BytesIO()
        photo.save(data, "JPEG", exif=exif, quality=95)
        image, _ = self.convert(self.save("whatsapp.heic", data.getvalue()))
        self.assertEqual(image.size, (32, 64))
        self.assert_near(image.getpixel((16, 8)), (0, 0, 255))
        self.assertEqual(image.getexif().get(ExifTags.Base.Orientation, 1), 1)
        self.assertEqual(image.getexif()[ExifTags.Base.Make], "Phone")

    def test_damaged_and_foreign_files_get_a_clear_answer(self):
        with open(os.path.join(HERE, "turned.heic"), "rb") as f:
            whole = f.read()
        for name, data in (("empty", b""), ("text", b"hello"), ("cut", whole[:len(whole) * 2 // 3]), ("head", whole[:40])):
            with self.subTest(name):
                image, error = self.convert(self.save(name + ".heic", data))
                self.assertIsNone(image)
                self.assertEqual(error["code"], "input.unreadable")

    def test_a_photo_stored_as_tiles(self):
        """As iPhones do it. The library paints missing tiles green and says nothing, so a cut file has to be refused."""
        path = os.path.join(HERE, "tiles.heic")
        image, _ = self.convert(path, format="png")
        self.assertEqual(image.size, (192, 128))
        for n in range(6):
            self.assert_near(image.getpixel((32 + 64 * (n % 3), 32 + 64 * (n // 3))), (30 + 13 * n, 200 - 10 * n, 90), 9)
        with open(path, "rb") as f:
            whole = f.read()
        for length in (len(whole) - 1, len(whole) * 3 // 4, len(whole) // 2, 2000, 600):
            with self.subTest(length=length):
                image, error = self.convert(self.save("cut.heic", whole[:length]))
                self.assertIsNone(image)
                self.assertEqual(error["code"], "input.unreadable")
        self.assertIsNotNone(self.convert(self.save("longer.heic", whole + b"\n"))[0])      # a stray byte does no harm

    def test_ten_bits(self):
        image, _ = self.convert("ten-bit.heic", format="png")
        self.assert_near(image.getpixel((16, 16)), (200, 120, 80, 255), 1)
        self.assertEqual(image.getpixel((48, 16))[3], 0)

    def test_the_curve_is_right_for_gray_and_for_unnamed_colours(self):
        import numpy as np
        white = np.full((2, 2, 3), 0.5807, np.float32)          # 203 nits in PQ
        for primaries in (adapter.WIDE, adapter.P3, adapter.SRGB):
            made = adapter._to_screen((white * 65535).astype(np.uint16), adapter.PQ, primaries)
            self.assert_near(made[0, 0], (246, 246, 246), 1)
        made = adapter._to_screen((np.full((2, 2, 3), 0.75) * 65535).astype(np.uint16), adapter.HLG, adapter.P3)
        self.assert_near(made[0, 0], (246, 246, 246), 1)        # 75% HLG is the same white

    def test_every_way_a_jpeg_can_lie(self):
        photo = Image.new("RGB", (64, 32), "white")
        photo.paste("blue", (0, 0, 16, 16))                     # in the top left corner once it is turned
        undo = {1: None, 2: 0, 3: 3, 4: 1, 5: 5, 6: 2, 7: 6, 8: 4}
        for turn, how in undo.items():
            with self.subTest(turn):
                exif = Image.Exif()
                exif[ExifTags.Base.Orientation] = turn
                data = io.BytesIO()
                (photo if how is None else photo.transpose(Image.Transpose(how))).save(data, "JPEG", exif=exif, quality=95)
                image, _ = self.convert(self.save("lying.heic", data.getvalue()))
                self.assertEqual(image.size, (64, 32))
                self.assert_near(image.getpixel((4, 4)), (0, 0, 255), 8)

    def test_other_formats_under_the_name_of_a_heic(self):
        photo = Image.new("RGB", (32, 32), (200, 30, 30))
        for kind in ("PNG", "WEBP", "AVIF"):
            with self.subTest(kind):
                data = io.BytesIO()
                photo.save(data, kind, quality=95)
                self.assert_near(self.convert(self.save("other.heic", data.getvalue()))[0].getpixel((16, 16)), (200, 30, 30))
        data = io.BytesIO()
        Image.new("I;16", (32, 32), 128 * 257).save(data, "PNG")
        self.assert_near(self.convert(self.save("gray.heic", data.getvalue()))[0].convert("RGB").getpixel((9, 9)), (128,) * 3, 2)
        data = io.BytesIO()
        Image.new("CMYK", (32, 32), (0, 255, 255, 0)).save(data, "JPEG", icc_profile=bytes(16) + b"CMYK" + bytes(200))
        for kind in ("jpg", "png"):
            image, _ = self.convert(self.save("ink.heic", data.getvalue()), format=kind)
            self.assertEqual((image.mode, image.info.get("icc_profile")), ("RGB", None))

    def test_a_png_that_names_its_see_through_colour(self):
        """Such a PNG has no transparency of its own: one gray or colour, given with the bits of the file, is clear."""
        def part(name, data):
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        for bits, colours, row, key, kept in (
                (8, 2, bytes((1, 2, 3, 200, 25, 10)), (200, 25, 10), (1, 2, 3)),
                (16, 2, struct.pack(">6H", 0x4000, 0, 0, 0x8034, 1, 2), (0x8034, 1, 2), (64, 0, 0)),
                (1, 0, b"\x40", (1,), (0, 0, 0)),
                (2, 0, b"\x60", (2,), (85, 85, 85)),
                (4, 0, b"\x5a", (10,), (85, 85, 85)),
                (8, 0, b"\x05\x0a", (10,), (5, 5, 5)),
                (16, 0, struct.pack(">2H", 0x8080, 0x8081), (0x8081,), (128, 128, 128))):
            data = (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 2, 1, bits, colours, 0, 0, 0))
                    + part(b"tRNS", struct.pack(f">{len(key)}H", *key)) + part(b"IDAT", zlib.compress(b"\0" + row))
                    + part(b"IEND", b""))
            with self.subTest(bits=bits, colours=len(key)):
                path = self.save("key.heic", data)
                image = self.convert(path, format="png")[0].convert("RGBA")
                self.assertEqual(image.getpixel((0, 0)), (*kept, 255))
                self.assertEqual(image.getpixel((1, 0))[3], 0)
                paper = self.convert(path, format="jpg", quality=100)[0]
                self.assertEqual(paper.mode, "RGB" if colours or bits == 1 else "L")
                self.assert_near(paper.convert("RGB").getpixel((1, 0)), (255,) * 3, 60)     # two pixels of one JPEG block
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 3         # and it is turned together with the picture
        photo = Image.new("RGB", (32, 16), (200, 25, 10))
        photo.paste("blue", (0, 0, 16, 16))
        data = io.BytesIO()
        photo.save(data, "PNG", transparency=(200, 25, 10), exif=exif)
        path = self.save("turned-key.heic", data.getvalue())
        image, _ = self.convert(path, format="png")
        self.assertEqual((image.getpixel((4, 8))[3], image.getpixel((24, 8))), (0, (0, 0, 255, 255)))
        self.assert_near(self.convert(path)[0].getpixel((4, 8)), (255, 255, 255))

    def test_no_text_is_left_when_details_are_not_wanted(self):
        photo = Image.new("RGB", (32, 32), "red")
        for kind, texts in {"JPEG": {"comment": b"SECRET", "xmp": b"<x>SECRET</x>"}, "WEBP": {"xmp": b"<x>SECRET</x>"}}.items():
            data = io.BytesIO()
            photo.save(data, kind, **texts)
            self.assertIn(b"SECRET", data.getvalue())
            for made in ("jpg", "png"):
                with self.subTest(kind, made=made):
                    self.convert(self.save("secret.heic", data.getvalue()), format=made, keep_details=False)
                    with open(os.path.join(self.tmp, "photo." + made), "rb") as f:
                        self.assertNotIn(b"SECRET", f.read())

    def test_details_a_jpeg_has_no_room_for(self):
        """A JPEG holds 64 KB of them. If there are more, the date, the camera and the place are what counts."""
        exif = Image.Exif()
        exif[ExifTags.Base.Make] = "Phone"
        exif[ExifTags.Base.ImageDescription] = "x" * 40000
        exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.MakerNote] = bytes(40000)
        exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = "2026:12:29 08:30:00"
        exif.get_ifd(ExifTags.IFD.GPSInfo)[2] = (24.0, 51.0, 36.0)
        data = io.BytesIO()
        Image.new("RGB", (32, 32), "red").save(data, "PNG", exif=exif)
        kept = self.convert(self.save("long.heic", data.getvalue()))[0].getexif()
        self.assertEqual(kept[ExifTags.Base.Make], "Phone")
        self.assertEqual(kept.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal], "2026:12:29 08:30:00")
        self.assertEqual(kept.get_ifd(ExifTags.IFD.GPSInfo)[2], (24.0, 51.0, 36.0))
        self.assertIsNone(adapter._exif_for_jpeg(b"no details at all" * 5000))
        self.assertEqual(adapter._exif_for_jpeg(b"MM\0*"), b"Exif\0\0MM\0*")        # some phones leave the name out


if __name__ == "__main__":
    unittest.main()
