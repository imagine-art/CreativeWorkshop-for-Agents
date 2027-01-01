"""Tests for checking and preparing reference images."""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image, ImageCms, ImageFilter, ImageOps

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import reference_image as ref  # noqa: E402


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


def png16(path, array, filters=(0,), interlaced=False, transparent=None):
    """Write a 16-bit PNG using a forward implementation of each PNG filter."""
    a = np.asarray(array, dtype=np.uint16)
    if a.ndim == 2:
        a = a[..., None]
    h, w, c = a.shape
    kind = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    passes = ([(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
               (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] if interlaced else [(0, 0, 1, 1)])
    raw = bytearray()
    bpp = 2 * c
    for x, y, dx, dy in passes:
        part = a[y::dy, x::dx]
        if not part.size:
            continue
        previous = bytes(part.shape[1] * bpp)
        for row, values in enumerate(part):
            current = values.astype(">u2").tobytes()
            f = filters[row % len(filters)]
            raw.append(f)
            for i, value in enumerate(current):
                left = current[i - bpp] if i >= bpp else 0
                up = previous[i]
                corner = previous[i - bpp] if i >= bpp else 0
                if f == 0:
                    predictor = 0
                elif f == 1:
                    predictor = left
                elif f == 2:
                    predictor = up
                elif f == 3:
                    predictor = (left + up) // 2
                else:
                    p = left + up - corner
                    distances = [abs(p - left), abs(p - up), abs(p - corner)]
                    predictor = (left, up, corner)[distances.index(min(distances))]
                raw.append((value - predictor) & 255)
            previous = current
        assert row == len(part) - 1
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, kind, 0, 0, int(interlaced)))
    if transparent is not None:
        data += chunk(b"tRNS", struct.pack(">" + "H" * len(transparent), *transparent))
    data += chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
    Path(path).write_bytes(data)


class ReferenceImageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.counter = 0

    def path(self, name):
        return os.path.join(self.tmp, name)

    def picture(self, size=(320, 288)):
        w, h = size
        y, x = np.indices((h, w))
        a = np.empty((h, w, 3), dtype=np.uint8)
        checker = ((x // 4 + y // 4) % 2).astype(np.uint8)
        a[..., 0] = 30 + checker * 180
        a[..., 1] = 50 + (x * 120 // max(1, w - 1))
        a[..., 2] = 40 + (y * 150 // max(1, h - 1))
        return a

    def save(self, name="input.png", array=None, size=(320, 288), **kwargs):
        a = self.picture(size) if array is None else array
        p = self.path(name)
        Image.fromarray(a).save(p, **kwargs)
        return p

    def run_tool(self, p, **settings):
        self.counter += 1
        out = self.path(f"out-{self.counter}")
        os.mkdir(out)
        result = ref.run(p, settings, out)
        with zipfile.ZipFile(result["package"]["path"]) as z:
            report = json.loads(z.read("report.json"))
            names = [n for n in z.namelist() if n != "report.json"]
            self.assertLessEqual(len(names), 1)
            media = None
            if names:
                media = os.path.join(out, names[0])
                Path(media).write_bytes(z.read(names[0]))
        self.assertFalse([n for n in os.listdir(out) if n.startswith("reference-")])
        return report, media

    def codes(self, report):
        return {i["code"] for i in report["issues"]}

    def test_default_check_writes_only_report_and_leaves_source(self):
        p = self.save()
        before = Path(p).read_bytes()
        report, media = self.run_tool(p)
        self.assertTrue(report["ready"])
        self.assertIsNone(media)
        self.assertEqual(report["action"], "check")
        self.assertEqual(Path(p).read_bytes(), before)
        self.assertNotIn("blur", self.codes(report))

    def test_compliant_file_is_copied_byte_for_byte(self):
        for name in ("a.png", "a.jpg", "a.jpeg", "a.webp"):
            with self.subTest(name=name):
                p = self.save(name)
                report, media = self.run_tool(p, action="prepare")
                self.assertTrue(report["output"]["unchanged"])
                self.assertEqual(Path(p).read_bytes(), Path(media).read_bytes())

    def test_documented_presets_and_file_size_boundaries(self):
        p = self.save()
        size = os.path.getsize(p)
        with open(p, "rb") as f:
            self.assertEqual(len(f.read()), size)
        for preset, limit in (("generic", None), ("imagineart-image-to-video", 80000000),
                              ("imagineart-reference", 80000000), ("imagineart-motion-control", 80000000),
                              ("imagineart-api", 100000000)):
            with self.subTest(preset=preset):
                report, _ = self.run_tool(p, preset=preset)
                self.assertEqual(report["limits"]["max_file_bytes"], limit)
                if limit:
                    self.assertTrue(report["limits"]["source"].startswith("https://docs.imagine.art/"))

        original = Path(p).read_bytes()
        # Trailing bytes do not change a PNG picture and let us test exact byte boundaries.
        exact = self.path("boundary.png")
        for delta, fails in ((-1, False), (0, False), (1, True)):
            length = max(200000, len(original) + 2) + delta
            Path(exact).write_bytes(original + b"\0" * (length - len(original)))
            limit = max(200000, len(original) + 2)
            report, _ = self.run_tool(exact, max_file_mb=limit / 1000000)
            self.assertEqual("file_size" in self.codes(report), fails, delta)

    def test_resolution_boundaries_and_upscaling(self):
        p = self.save(size=(320, 288))
        report, media = self.run_tool(p, action="prepare", min_side=288, max_side=320)
        self.assertTrue(report["output"]["unchanged"])
        report, _ = self.run_tool(p, min_side=289, max_side=319)
        self.assertTrue({"low_resolution", "high_resolution"} <= self.codes(report))
        with self.assertRaisesRegex(ValueError, "upscale"):
            self.run_tool(p, action="prepare", min_side=289)
        report, media = self.run_tool(p, action="prepare", min_side=289, upscale=True)
        with Image.open(media) as im:
            self.assertEqual(min(im.size), 289)
        with self.assertRaisesRegex(ValueError, "min_side and max_side"):
            self.run_tool(p, action="prepare", min_side=300, max_side=310, upscale=True)
        small = self.save("small.png", size=(255, 300))
        report, _ = self.run_tool(small)
        self.assertTrue(report["ready"])
        self.assertIn("low_resolution", self.codes(report))
        report, _ = self.run_tool(small, min_side=255)
        self.assertNotIn("low_resolution", self.codes(report))

    def test_padding_and_cropping_keep_exact_corners(self):
        a = self.picture((300, 200))
        colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        corners = [(0, 0), (199, 0), (0, 299), (199, 299)]
        for (y, x), c in zip(corners, colours):
            a[y, x] = c
        p = self.save(array=a)
        report, media = self.run_tool(p, action="prepare", aspect="1:1", background="#102030")
        with Image.open(media) as im:
            b = np.asarray(im.convert("RGB"))
        self.assertEqual(b.shape[:2], (300, 300))
        for (y, x), c in zip(corners, colours):
            self.assertEqual(tuple(b[y + 50, x]), c)
        for y, x in ((0, 0), (0, 299), (299, 0), (299, 299)):
            self.assertEqual(tuple(b[y, x]), (16, 32, 48))

        report, media = self.run_tool(p, action="prepare", aspect="1:1", fit="crop")
        with Image.open(media) as im:
            b = np.asarray(im.convert("RGB"))
        np.testing.assert_array_equal(b, a[:, 50:250])

    def test_common_sizes_and_allowed_aspect_lists(self):
        cases = [(1920, 1080), (1080, 1920), (512, 512), (401, 301)]
        for w, h in cases:
            with self.subTest(size=(w, h)):
                p = self.save(size=(w, h))
                report, media = self.run_tool(p, action="prepare", aspect="1:1,16:9,9:16", max_side=640)
                out = report["output"]
                ow, oh = out["width"], out["height"]
                self.assertLessEqual(max(ow, oh), 640)
                self.assertTrue(any(abs((ow / oh) / r - 1) <= .01 for r in (1, 16 / 9, 9 / 16)))
                with Image.open(media) as im:
                    self.assertEqual(im.mode, "RGB")
                    for point in ((0, 0), (ow - 1, 0), (0, oh - 1), (ow - 1, oh - 1)):
                        self.assertIsNotNone(im.getpixel(point))

    def test_4000_by_3000_image_is_reduced_without_losing_corners(self):
        a = np.empty((3000, 4000, 3), dtype=np.uint8)
        a[:] = (80, 90, 100)
        a[:100, :100] = (255, 0, 0)
        a[:100, -100:] = (0, 255, 0)
        a[-100:, :100] = (0, 0, 255)
        a[-100:, -100:] = (255, 255, 255)
        p = self.save(array=a)
        report, media = self.run_tool(p, action="prepare", max_side=800, aspect="16:9")
        with Image.open(media) as im:
            b = np.asarray(im.convert("RGB"))
            self.assertEqual(im.size, (800, 450))
        report, media = self.run_tool(p, action="prepare", max_side=800)
        with Image.open(media) as im:
            b = np.asarray(im.convert("RGB"))
            self.assertEqual(im.size, (800, 600))
            for point, colour in (((0, 0), (255, 0, 0)), ((799, 0), (0, 255, 0)),
                                  ((0, 599), (0, 0, 255)), ((799, 599), (255, 255, 255))):
                self.assertEqual(tuple(b[point[1], point[0]]), colour)

    def test_all_exif_orientations(self):
        a = self.picture((31, 23))
        for orientation in range(1, 9):
            for suffix in (".png", ".jpg", ".webp", ".tiff"):
                with self.subTest(orientation=orientation, suffix=suffix):
                    p = self.path("oriented" + suffix)
                    exif = Image.Exif()
                    exif[274] = orientation
                    exif[272] = "Test camera"
                    Image.fromarray(a).save(p, exif=exif)
                    with Image.open(p) as source:
                        if suffix == ".tiff":
                            source.load()
                        expected = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
                    report, media = self.run_tool(p, action="prepare", output_format="png", strip_metadata=True)
                    with Image.open(media) as result:
                        actual = np.asarray(result.convert("RGB"))
                        self.assertNotIn(274, result.getexif())
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(report["input"]["orientation"], orientation)

    def test_invalid_orientation_is_reported(self):
        exif = Image.Exif()
        exif[274] = 9
        p = self.save(exif=exif)
        report, _ = self.run_tool(p)
        self.assertIn("orientation", self.codes(report))
        self.assertFalse(report["ready"])
        with self.assertRaisesRegex(ValueError, "orientation"):
            self.run_tool(p, action="prepare")

    def test_transparency_flattening_and_preservation(self):
        a = np.zeros((280, 280, 4), dtype=np.uint8)
        a[:] = (0, 255, 0, 0)
        a[20:260, 20:260] = (200, 40, 80, 255)
        a[0, 0] = (255, 0, 0, 128)
        a[-1, -1] = (0, 0, 255, 128)
        p = self.save(array=a)
        report, media = self.run_tool(p, action="prepare", background="#ffffff")
        with Image.open(media) as im:
            b = np.asarray(im.convert("RGB"))
        np.testing.assert_allclose(b[10, 10], (255, 255, 255), atol=1)
        np.testing.assert_allclose(b[0, 0], (255, 127, 127), atol=1)
        np.testing.assert_allclose(b[-1, -1], (127, 127, 255), atol=1)
        self.assertFalse(report["output"]["has_transparency"])

        report, media = self.run_tool(p, action="prepare", transparency="preserve", aspect="16:9")
        with Image.open(media) as im:
            self.assertEqual(im.mode, "RGBA")
            b = np.asarray(im)
            self.assertEqual(int(b[0, 0, 3]), 0)
        self.assertTrue(report["output"]["has_transparency"])

        report, media = self.run_tool(p, action="prepare", max_side=140, transparency="preserve")
        with Image.open(media) as im:
            b = np.asarray(im).astype(int)
        edge = b[(b[..., 3] > 0) & (b[..., 3] < 255)]
        # Hidden green in fully transparent pixels must not appear in the resized edges.
        middle = b[70, 9:12]
        visible = middle[middle[:, 3] > 0]
        self.assertTrue(len(edge))
        self.assertTrue(np.all(visible[:, 1] < 100))

        with self.assertRaisesRegex(ValueError, "JPEG"):
            self.run_tool(p, action="prepare", transparency="preserve", output_format="jpeg")

        palette = Image.fromarray(np.zeros((280, 280), dtype=np.uint8), "P")
        palette.putpalette([255, 0, 0, 0, 0, 255] + [0] * 762)
        palette.putpixel((279, 279), 1)
        palette_path = self.path("palette.png")
        palette.save(palette_path, transparency=0)
        report, media = self.run_tool(palette_path, action="prepare", background="#000000")
        with Image.open(media) as im:
            self.assertEqual(im.getpixel((0, 0)), (0, 0, 0))
            self.assertEqual(im.getpixel((279, 279)), (0, 0, 255))

    def test_fully_transparent_and_opaque_alpha(self):
        p = self.save(array=np.zeros((280, 280, 4), dtype=np.uint8))
        report, _ = self.run_tool(p)
        self.assertIn("empty_image", self.codes(report))
        with self.assertRaisesRegex(ValueError, "completely transparent"):
            self.run_tool(p, action="prepare")
        a = np.dstack([self.picture((280, 280)), np.full((280, 280), 255, dtype=np.uint8)])
        p = self.save(array=a)
        report, _ = self.run_tool(p, action="prepare")
        self.assertTrue(report["output"]["unchanged"])

    def test_16_bit_png_filters_and_interlacing(self):
        rng = np.random.default_rng(4)
        for channels in (1, 2, 3, 4):
            for interlaced in (False, True):
                with self.subTest(channels=channels, interlaced=interlaced):
                    a = rng.integers(1000, 64000, (9, 11, channels), dtype=np.uint16)
                    p = self.path("deep.png")
                    png16(p, a, filters=(0, 1, 2, 3, 4), interlaced=interlaced)
                    decoded, info, _ = ref.read_image(p)
                    self.assertEqual(info["bits"], 16)
                    expected = a[..., 0] if channels <= 2 else a[..., 0]
                    np.testing.assert_array_equal(ref.to_u16(decoded[..., 0]), expected)
                    if channels in (2, 4):
                        np.testing.assert_array_equal(ref.to_u16(decoded[..., 3]), a[..., -1])
                    report, media = self.run_tool(p, action="prepare", max_side=8)
                    with Image.open(media) as im:
                        self.assertEqual(im.size, (8, max(1, round(9 * 8 / 11))))
                    self.assertEqual(report["output"]["bits"], 16)
                    if channels == 1:
                        # Repadding verifies that exact 16-bit values survive a lossless rewrite.
                        report, media = self.run_tool(p, action="prepare", aspect="1:1")
                        written, _, _ = ref.read_image(media)
                        np.testing.assert_array_equal(ref.to_u16(written[1:10, :, 0]), a[..., 0])

    def test_16_bit_transparent_colour_key(self):
        gray = np.full((280, 280), 32000, dtype=np.uint16)
        gray[0, 0] = 1234
        p = self.path("key.png")
        png16(p, gray, transparent=(1234,))
        report, media = self.run_tool(p, action="prepare", background="#000000")
        arr, info, _ = ref.read_image(media)
        self.assertEqual(float(arr[0, 0, 0]), 0)
        self.assertEqual(int(ref.to_u16(arr[1, 1, 0])), 32000)

        rgb = np.full((5, 5, 3), (1000, 2000, 3000), dtype=np.uint16)
        rgb[4, 4] = (4, 5, 6)
        png16(p, rgb, transparent=(1000, 2000, 3000))
        arr, _, _ = ref.read_image(p)
        self.assertEqual(float(arr[0, 0, 3]), 0)
        self.assertEqual(float(arr[4, 4, 3]), 1)

    def test_tiff_depths_and_colour_conversion(self):
        p = self.path("input.tiff")
        a = np.zeros((280, 300, 4), dtype=np.uint16)
        a[..., 0] = 12345
        a[..., 1] = 23456
        a[..., 2] = 34567
        a[..., 3] = 65535
        tifffile.imwrite(p, a, photometric="rgb", extratags=[(274, "H", 1, 6, False)])
        report, media = self.run_tool(p, action="prepare")
        arr, info, _ = ref.read_image(media)
        self.assertEqual((info["width"], info["height"], info["bits"]), (280, 300, 16))
        np.testing.assert_array_equal(ref.to_u16(arr[0, 0, :3]), (12345, 23456, 34567))

        report, media = self.run_tool(p, action="prepare", output_format="jpeg")
        self.assertEqual(report["output"]["bits"], 8)
        self.assertTrue(any("16-bit" in c for c in report["changes"]))

        g = np.full((280, 280), 1024, dtype=np.uint16)
        tifffile.imwrite(p, g, photometric="minisblack")
        report, media = self.run_tool(p, action="prepare")
        arr, _, _ = ref.read_image(media)
        self.assertEqual(int(ref.to_u16(arr[0, 0, 0])), 1024)

        f = np.zeros((5, 5), dtype=np.float32)
        f[0, 0] = np.nan
        tifffile.imwrite(p, f)
        report, _ = self.run_tool(p)
        self.assertIn("unreadable", self.codes(report))

    def test_cmyk_and_colour_profile(self):
        p = self.path("cmyk.jpg")
        Image.new("CMYK", (280, 280), (0, 255, 255, 0)).save(p)
        report, media = self.run_tool(p, action="prepare")
        with Image.open(media) as im:
            r, g, b = im.convert("RGB").getpixel((0, 0))
        self.assertGreater(r, 200)
        self.assertLess(g, 60)

        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        p = self.save(icc_profile=icc)
        report, media = self.run_tool(p, action="prepare", strip_metadata=True, aspect="1:1")
        arr, _, _ = ref.read_image(media)
        source, _, _ = ref.read_image(p)
        np.testing.assert_allclose(arr[16:16 + 288, :, :3], source[..., :3], atol=2 / 255)

    def test_compression_and_impossible_size(self):
        rng = np.random.default_rng(8)
        a = rng.integers(0, 256, (300, 320, 3), dtype=np.uint8)
        p = self.save(array=a)
        report, media = self.run_tool(p, action="prepare", max_file_mb=.03)
        self.assertLessEqual(os.path.getsize(media), 30000)
        self.assertFalse(report["output"]["unchanged"])
        with self.assertRaisesRegex(ValueError, "max_file_mb"):
            self.run_tool(p, action="prepare", max_file_mb=.00001, output_format="png", min_side=300)

    def test_blur_is_reported_and_not_silently_changed(self):
        a = self.picture()
        sharp = self.save("sharp.png", array=a)
        blurred = self.path("blurred.png")
        Image.fromarray(a).filter(ImageFilter.GaussianBlur(8)).save(blurred)
        report, _ = self.run_tool(sharp)
        self.assertNotIn("blur", self.codes(report))
        report, media = self.run_tool(blurred, action="prepare")
        self.assertIn("blur", self.codes(report))
        self.assertTrue(report["output"]["unchanged"])
        report, _ = self.run_tool(blurred, blur_threshold=0)
        self.assertNotIn("blur", self.codes(report))

    def test_mismatched_extension_and_converted_formats(self):
        p = self.save("wrong.jpg")
        # The helper saves according to the extension, so replace it with PNG bytes.
        source = self.save("right.png")
        shutil.copyfile(source, p)
        report, media = self.run_tool(p, action="prepare")
        self.assertIn("extension", self.codes(report))
        self.assertTrue(media.endswith(".png"))
        for suffix in (".bmp", ".gif", ".tiff", ".avif"):
            with self.subTest(suffix=suffix):
                p = self.save("other" + suffix)
                report, media = self.run_tool(p, action="prepare", output_format="webp")
                self.assertIn("format", self.codes(report))
                self.assertEqual(report["output"]["format"], "webp")

    def test_animation_requires_explicit_choice(self):
        p = self.path("animated.gif")
        frames = [Image.fromarray(self.picture((280, 280))), Image.new("RGB", (280, 280), "red")]
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=100, loop=0)
        report, _ = self.run_tool(p)
        self.assertIn("multiple_frames", self.codes(report))
        with self.assertRaisesRegex(ValueError, "frames or pages"):
            self.run_tool(p, action="prepare")
        report, _ = self.run_tool(p, action="prepare", animation="first-frame")
        self.assertTrue(report["ready"])
        self.assertTrue(any("first frame" in c for c in report["changes"]))

        p = self.path("pages.tiff")
        frames[0].save(p, save_all=True, append_images=frames[1:])
        report, _ = self.run_tool(p)
        self.assertEqual(report["input"]["frames"], 2)

    def test_corrupt_empty_and_truncated_files(self):
        good = self.save()
        data = Path(good).read_bytes()
        cases = {
            "empty.png": b"",
            "garbage.png": b"not an image",
            "truncated.png": data[:len(data) // 2],
            "damaged.png": data[:40] + bytes([data[40] ^ 255]) + data[41:],
        }
        jpg = self.save("good.jpg", size=(320, 288))
        jd = Path(jpg).read_bytes()
        cases["truncated.jpg"] = jd[:len(jd) // 2]
        for name, content in cases.items():
            with self.subTest(name=name):
                p = self.path(name)
                Path(p).write_bytes(content)
                report, media = self.run_tool(p)
                self.assertFalse(report["ready"])
                self.assertIn("unreadable", self.codes(report))
                self.assertIsNone(media)
                with self.assertRaisesRegex(ValueError, "Cannot read the image"):
                    self.run_tool(p, action="prepare")
                with self.assertRaisesRegex(ValueError, "Cannot read the image"):
                    self.run_tool(p, on_fail="stop")

    def test_invalid_settings(self):
        p = self.save()
        cases = [
            {"unknown": 1}, {"action": "fix"}, {"preset": "other"}, {"max_file_mb": -2},
            {"max_file_mb": float("nan")}, {"max_file_mb": True}, {"min_side": 3.5},
            {"min_side": 500, "max_side": 400}, {"aspect": ""}, {"aspect": "0:1"},
            {"aspect": "16x9"}, {"aspect": "1:1,"}, {"fit": "stretch"},
            {"background": "transparent"}, {"output_format": "gif"}, {"upscale": "yes"},
            {"blur_threshold": -1}, {"on_fail": "ignore"},
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    self.run_tool(p, **case)
        bmp = self.save("stop.bmp")
        with self.assertRaisesRegex(ValueError, "not ready"):
            self.run_tool(bmp, on_fail="stop")

    def test_tiny_images_and_protocol(self):
        for size in ((1, 1), (1, 9), (9, 1), (2, 2)):
            with self.subTest(size=size):
                p = self.save(size=size)
                report, _ = self.run_tool(p)
                self.assertIn("blur_unavailable" if min(size) < 3 else "low_resolution", self.codes(report))
        p = self.save(size=(260, 260))
        out = self.path("protocol")
        os.mkdir(out)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.format.reference@1", "inputs": {"image": {"path": p, "format": "png"}},
            "settings": {"action": "prepare"}, "output_dir": out}}
        process = subprocess.run([sys.executable, "-I", os.path.join(SRC, "adapter.py")],
                                 input=json.dumps(request) + "\n", capture_output=True, text=True, encoding="utf-8")
        response = json.loads(process.stdout)
        self.assertIn("result", response, response)
        self.assertTrue(zipfile.is_zipfile(response["result"]["outputs"]["package"]["path"]))


    def test_crop_to_wider_and_narrower_ratios(self):
        p = self.save("crop.png", size=(320, 240))
        for aspect, expected in [("16:9", (320, 180)), ("1:1", (240, 240)), ("9:16", (135, 240))]:
            with self.subTest(aspect=aspect):
                report, media = self.run_tool(p, action="prepare", fit="crop", aspect=aspect, min_side=0)
                with Image.open(media) as im:
                    self.assertEqual(im.size, expected)
                    x, y = (320 - expected[0]) // 2, (240 - expected[1]) // 2
                    np.testing.assert_array_equal(np.asarray(im.convert("RGB")),
                                                  self.picture((320, 240))[y:y + expected[1], x:x + expected[0]])


    def test_image_deprecation_warnings_do_not_reject_valid_images(self):
        pixels = self.picture()
        paths = [
            self.save("warning.png", pixels),
            self.save("warning.jpg", pixels, subsampling=0),
            self.save("warning.webp", pixels, lossless=True),
        ]
        tiff = self.path("warning.tiff")
        tifffile.imwrite(tiff, pixels)
        paths.append(tiff)
        categories = [DeprecationWarning, PendingDeprecationWarning]
        for p in paths:
            baseline, base_info, _ = ref.read_image(p)
            real = ref.normalize

            for category in categories:
                with self.subTest(file=os.path.basename(p), warning=category.__name__):
                    def emit():
                        warnings.warn("deprecated image conversion", category)

                    original_convert = Image.Image.convert

                    def convert(im, *args, **kwargs):
                        emit()
                        return original_convert(im, *args, **kwargs)

                    def normalize(*args, **kwargs):
                        emit()
                        return real(*args, **kwargs)

                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        with patch.object(Image.Image, "convert", convert), patch.object(ref, "normalize", normalize):
                            arr, info, _ = ref.read_image(p)
                            report, _ = self.run_tool(p) if p.endswith(".tiff") else self.run_tool(p, on_fail="stop")
                            prepared, media = self.run_tool(p, action="prepare", output_format="png", strip_metadata=True)
                        # The caller's warning settings are restored afterwards.
                        with self.assertRaises(category):
                            warnings.warn("outside the image reader", category)
                    np.testing.assert_array_equal(arr, baseline)
                    self.assertEqual(info["mode"], base_info["mode"])
                    self.assertNotIn("unreadable", self.codes(report))
                    if p.endswith(".tiff"):
                        self.assertEqual(self.codes(report) & {"format"}, {"format"})
                    else:
                        self.assertTrue(report["ready"], report["issues"])
                    self.assertTrue(prepared["ready"], prepared["issues"])
                    self.assertIsNotNone(media)

    def test_palette_conversion_warning_keeps_transparency(self):
        p = self.path("palette.png")
        im = Image.new("P", (32, 32))
        im.putpalette([0, 0, 255, 255, 255, 255] + [0] * (256 * 3 - 6))
        im.putdata([0 if x < 16 else 1 for y in range(32) for x in range(32)])
        im.save(p, transparency=bytes([100, 255]))
        baseline, _, _ = ref.read_image(p)
        real = Image.Image.convert

        def convert(image, *args, **kwargs):
            warnings.warn("Palette images with Transparency expressed in bytes should be "
                          "converted to RGBA images", UserWarning)
            return real(image, *args, **kwargs)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with patch.object(Image.Image, "convert", convert):
                arr, _, _ = ref.read_image(p)
                report, _ = self.run_tool(p, on_fail="stop")
        np.testing.assert_array_equal(arr, baseline)
        self.assertTrue(report["ready"], report["issues"])
        self.assertAlmostEqual(float(arr[0, 0, 3]), 100 / 255, places=5)
        self.assertEqual(float(arr[0, -1, 3]), 1.0)

    def test_truncated_images_still_fail_with_deprecation_warnings(self):
        for fmt, ext in [("PNG", "png"), ("JPEG", "jpg"), ("WEBP", "webp"), ("TIFF", "tiff")]:
            with self.subTest(format=fmt):
                p = self.path("truncated." + ext)
                Image.fromarray(self.picture()).save(p, fmt)
                data = Path(p).read_bytes()
                Path(p).write_bytes(data[:len(data) // 2])
                real_open = Image.open

                def open_image(*args, **kwargs):
                    warnings.warn("deprecated image conversion", DeprecationWarning)
                    return real_open(*args, **kwargs)

                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    with patch.object(Image, "open", open_image):
                        report, media = self.run_tool(p)
                        self.assertFalse(report["ready"])
                        self.assertIsNone(media)
                        self.assertIn("unreadable", self.codes(report))
                        with self.assertRaises(ValueError):
                            self.run_tool(p, action="prepare")

    def test_image_decompression_warning_remains_an_error(self):
        p = self.save("bomb.png")
        with patch.object(Image, "MAX_IMAGE_PIXELS", 320 * 288 - 100):
            report, _ = self.run_tool(p)
        self.assertFalse(report["ready"])
        self.assertIn("unreadable", self.codes(report))


if __name__ == "__main__":
    unittest.main()
