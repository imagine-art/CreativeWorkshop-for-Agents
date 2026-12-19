import json
import os
import sys
import tempfile
import unittest
import wave

from mutagen.wave import RiffFile
from PIL import Image, PngImagePlugin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestPiexifAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jpg = os.path.join(self.tmp.name, "photo.jpg")
        Image.new("RGB", (64, 48), (120, 80, 40)).save(self.jpg, format="JPEG")

    def tearDown(self):
        self.tmp.cleanup()

    def test_png_edits_keep_palette_transparency_and_unrelated_text(self):
        src = os.path.join(self.tmp.name, "indexed.png")
        im = Image.new("P", (2, 1))
        im.putpalette([255, 0, 0, 0, 255, 0])
        im.putpixel((1, 0), 1)
        tags = PngImagePlugin.PngInfo()
        tags.add_text("Author", "Alice")
        im.save(src, transparency=1, pnginfo=tags)
        tagged, _, _ = adapter._write_metadata(src, self.tmp.name, {"title": "Test"})
        with Image.open(tagged) as result:
            self.assertEqual(result.text, {"Author": "Alice", "Title": "Test"})
        for orient in (True, False):
            stripped, _, _ = adapter._strip_metadata(tagged, self.tmp.name, True, orient)
            with Image.open(stripped) as result, Image.open(src) as original:
                self.assertEqual(result.text, {})
                self.assertEqual(result.convert("RGBA").tobytes(), original.convert("RGBA").tobytes())

    def test_metadata_edits_cannot_silently_drop_frames_or_pass_through(self):
        path = os.path.join(self.tmp.name, "animated.png")
        Image.new("RGB", (2, 2)).save(path, save_all=True, append_images=[Image.new("RGB", (2, 2), "red")])
        for src in (path, os.path.join(self.tmp.name, "unknown.bin")):
            if src != path:
                with open(src, "wb") as f:
                    f.write(b"private")
            with self.assertRaises(ValueError):
                adapter._strip_metadata(src, self.tmp.name, True, True)
            with self.assertRaises(ValueError):
                adapter._write_metadata(src, self.tmp.name, {"author": "Alice"})

    def test_wave_tags_round_trip(self):
        src = os.path.join(self.tmp.name, "clip.wav")
        with wave.open(src, "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", ""))
            f.writeframes(bytes(range(256)))
        with open(src, "r+b") as f:
            riff = RiffFile(f)
            riff.insert_chunk("LIST", b"adtl")
            f.seek(0)
            original = f.read()
            riff.insert_chunk("LIST", b"INFO").insert_chunk("IART", b"Alice\0")
            riff.insert_chunk("LIST", b"INFO").insert_chunk("INAM", b"Private\0")
        tagged, _, _ = adapter._write_metadata(src, self.tmp.name, {"title": "Music", "description": "Test"})
        self.assertCountEqual(adapter._read_metadata(tagged)["tags"].values(), ["Music", "Test"])
        stripped, _, _ = adapter._strip_metadata(tagged, self.tmp.name, True, True)
        self.assertEqual(adapter._read_metadata(stripped)["tags"], {})
        with open(stripped, "rb") as f:
            self.assertEqual(f.read(), original)

    def test_write_read_strip(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        rw = adapter.invoke({
            "capability": "media.metadata.write@1",
            "inputs": {"file": {"path": self.jpg, "format": "jpg"}},
            "settings": {"author": "Alice", "copyright": "CC0", "description": "Test shot"},
            "output_dir": out_dir,
        })
        tagged = rw["outputs"]["file"]["path"]

        rr = adapter.invoke({
            "capability": "media.metadata.read@1",
            "inputs": {"file": {"path": tagged, "format": "jpg"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(rr["outputs"]["metadata"]["path"], encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["tags"]["exif"]["0th.Artist"], "Alice")

        rs = adapter.invoke({
            "capability": "media.metadata.strip@1",
            "inputs": {"file": {"path": tagged, "format": "jpg"}},
            "settings": {"keep_icc": True},
            "output_dir": out_dir,
        })
        stripped = rs["outputs"]["file"]["path"]
        rr2 = adapter.invoke({
            "capability": "media.metadata.read@1",
            "inputs": {"file": {"path": stripped, "format": "jpg"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(rr2["outputs"]["metadata"]["path"], encoding="utf-8") as f:
            meta2 = json.load(f)
        self.assertNotIn("exif", meta2["tags"])


if __name__ == "__main__":
    unittest.main()
