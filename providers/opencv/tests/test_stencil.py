"""The stencil utility, run inside the opencv environment."""
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import stencil  # noqa: E402


def ring():
    """A black letter O on white: its middle would fall out of the sheet."""
    picture = np.full((200, 200), 255, np.uint8)
    cv2.circle(picture, (100, 100), 70, 0, -1)
    cv2.circle(picture, (100, 100), 35, 255, -1)
    return picture


def noted(picture, turn, kind):
    """The bytes of a picture file with a note that says how to turn it."""
    note = b"II*\0" + struct.pack("<IHHHIHHI", 8, 1, 0x0112, 3, 1, turn, 0, 0)
    data = cv2.imencode(kind, picture, [cv2.IMWRITE_JPEG_QUALITY, 100] if kind == ".jpg" else [])[1].tobytes()
    if kind == ".jpg":
        note = b"Exif\0\0" + note
        return data[:2] + b"\xff\xe1" + struct.pack(">H", len(note) + 2) + note + data[2:]
    if kind == ".png":
        chunk = struct.pack(">I", len(note)) + b"eXIf" + note + struct.pack(">I", zlib.crc32(b"eXIf" + note))
        return data[:33] + chunk + data[33:]
    body = data[12:] + b"EXIF" + struct.pack("<I", len(note)) + note
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body


class Stencil(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def run_on(self, picture, **settings):
        path = os.path.join(self.dir, "in.png")
        cv2.imwrite(path, picture)
        out = stencil.convert_stencil(path, settings, self.dir)["archive"]["path"]
        with zipfile.ZipFile(out) as z:
            files = {name: z.read(name) for name in z.namelist()}
        preview = cv2.imdecode(np.frombuffer(files["preview.png"], np.uint8), cv2.IMREAD_GRAYSCALE)
        return files, preview, json.loads(files["report.json"])

    def loose(self, preview):
        kept = (preview > 128).astype(np.uint8)
        return cv2.connectedComponents(kept, connectivity=4)[0] - 2      # holes and the sheet itself

    def test_island_is_tied_to_the_sheet(self):
        files, preview, report = self.run_on(ring(), width=100)
        self.assertEqual(self.loose(preview), 0)
        self.assertEqual((report["islands_tied"], report["bridges"]), (1, 2))
        self.assertEqual(report["sheet_mm"], [140.0, 140.0])
        self.assertIn(b'width="140.00mm"', files["stencil.svg"])

    def test_bridge_count_and_width(self):
        _, preview, report = self.run_on(ring(), width=100, bridges=4, bridge=4)
        self.assertEqual(report["bridges"], 4)
        self.assertEqual(self.loose(preview), 0)

    def test_islands_inside_islands(self):
        picture = np.full((300, 300), 255, np.uint8)
        for radius, tone in ((130, 0), (100, 255), (70, 0), (40, 255)):
            cv2.circle(picture, (150, 150), radius, tone, -1)
        _, preview, report = self.run_on(picture, width=150)
        self.assertEqual(self.loose(preview), 0)
        self.assertEqual(report["islands_tied"], 2)

    def test_transparent_parts_are_not_cut(self):
        picture = np.zeros((100, 100, 4), np.uint8)
        picture[20:80, 20:80] = (255, 255, 255, 255)
        picture[35:65, 35:65] = (0, 0, 0, 255)
        _, preview, _ = self.run_on(picture, width=100, margin=10)
        self.assertLess((preview < 128).mean(), 0.1)

    def test_small_specks_are_dropped(self):
        picture = ring()
        picture[5:7, 5:7] = 0
        _, _, report = self.run_on(picture, width=100)
        self.assertLessEqual(report["cut_lines"], 4)

    def test_same_bytes_every_time(self):
        first = self.run_on(ring(), width=60)[0]["stencil.svg"]
        self.assertEqual(first, self.run_on(ring(), width=60)[0]["stencil.svg"])

    def test_float_scans_keep_the_same_cut_lines(self):
        for low, high in ((0.1, 0.9), (1000.0, 10000.0)):
            with self.subTest(low=low, high=high):
                path = os.path.join(self.dir, "scan.tif")
                self.assertTrue(cv2.imwrite(path, np.where(ring() > 0, high, low).astype(np.float32)))
                actual, _ = stencil._ink(path, "dark")
                np.testing.assert_array_equal(actual, ring())
        scan = ring().astype(np.float32)
        scan[0, 0] = np.nan
        self.assertTrue(cv2.imwrite(path, scan))
        with self.assertRaisesRegex(ValueError, "finite"):
            stencil._ink(path, "dark")

    def test_a_picture_stored_on_its_side_is_cut_upright(self):
        stored = np.full((80, 120), 255, np.uint8)
        stored[8:24, 8:56] = 0                              # a bar near one corner tells all eight turns apart
        clear = np.zeros((80, 120, 4), np.uint8)            # all black, so only the transparency holds the bar
        clear[..., 3] = 255 - stored
        turns = [stored, stored[:, ::-1], stored[::-1, ::-1], stored[::-1], stored.T, np.rot90(stored, -1),
                 stored[::-1, ::-1].T, np.rot90(stored)]
        for kind, picture in ((".jpg", stored), (".png", stored), (".png", clear), (".webp", clear)):
            for turn, upright in enumerate(turns, 1):
                with self.subTest(kind=kind, turn=turn, clear=picture is clear):
                    path = os.path.join(self.dir, "turned" + kind)
                    with open(path, "wb") as f:
                        f.write(noted(picture, turn, kind))
                    grey, solid = stencil._ink(path, "dark")
                    np.testing.assert_array_equal(grey < 128, upright < 128)
                    if picture is clear:
                        np.testing.assert_array_equal(solid, upright < 128)

    def test_a_tall_picture_gets_the_width_that_was_asked_for(self):
        picture = np.full((120, 80), 255, np.uint8)
        picture[30:90, 20:60] = 0
        for width, margin in ((600, 20), (600, 100), (2000, 100)):
            with self.subTest(width=width, margin=margin):
                _, preview, report = self.run_on(picture, width=width, margin=margin)
                for found, wanted in zip(report["sheet_mm"], (width + 2 * margin, 1.5 * width + 2 * margin)):
                    self.assertAlmostEqual(found, wanted, delta=1)
                self.assertLessEqual(max(preview.shape), stencil.LONGEST + 2)
        with self.assertRaisesRegex(ValueError, "metres high; lower the width"):
            self.run_on(np.tile(picture, (4, 1)), width=2000)

    def test_flat_picture_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_on(np.full((50, 50), 255, np.uint8))


if __name__ == "__main__":
    unittest.main()
