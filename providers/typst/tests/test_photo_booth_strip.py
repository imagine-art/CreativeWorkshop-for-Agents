"""Tests for document.generate.photo-booth-strip."""
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib

from PIL import Image, ImageCms, ImageDraw, ImageStat

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FIXTURE_FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "windows-names.ttf")
sys.path.insert(0, os.path.dirname(ADAPTER))
import photo_booth_strip  # noqa: E402

PT_TO_MM = 25.4 / 72.0


def _pdf_info(path):
    """Portably read PDF page size (mm) and placed image rectangles (mm) directly from PDF streams."""
    with open(path, "rb") as f:
        pdf = f.read()
    boxes = re.findall(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
    pages = [(float(w) * PT_TO_MM, float(h) * PT_TO_MM) for _, _, w, h in boxes]
    images = []
    for stream in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.S):
        try:
            content = zlib.decompress(stream)
        except zlib.error:
            continue
        # Typst places images via a CTM scaling matrix followed by /Im... Do
        for m in re.finditer(rb"([\d.]+)\s+0\s+0\s+([\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+cm\s*/\S+\s+Do", content):
            w, h = float(m.group(1)) * PT_TO_MM, float(m.group(2)) * PT_TO_MM
            if w > 5 and h > 5:
                images.append((w, h))
    return {"pages": pages, "images": images, "raw": pdf}


def _make_zip(folder, name, items):
    """Write a ZIP of (filename, PIL.Image | bytes) entries."""
    path = os.path.join(folder, name)
    with zipfile.ZipFile(path, "w") as zf:
        for fname, content in items:
            if isinstance(content, (bytes, bytearray)):
                zf.writestr(fname, content)
            else:
                buf = io.BytesIO()
                fmt = "JPEG" if fname.lower().endswith((".jpg", ".jpeg")) else "PNG"
                content.save(buf, format=fmt)
                zf.writestr(fname, buf.getvalue())
    return path


def _make_mpo(primary_img, extra_img):
    """Build a valid MPO JPEG using Pillow's native MPO writer."""
    buf = io.BytesIO()
    primary_img.save(buf, format="MPO", save_all=True, append_images=[extra_img])
    return buf.getvalue()


class PhotoBoothStripTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        colours = [(220, 60, 60), (60, 170, 80), (55, 110, 220), (235, 190, 50)]
        self.four_zip = _make_zip(
            self.tmp, "four.zip",
            [(f"shot_{i + 1}.png", Image.new("RGB", (800, 600), c)) for i, c in enumerate(colours)],
        )
        self.three_zip = _make_zip(
            self.tmp, "three.zip",
            [(f"shot_{i + 1}.png", Image.new("RGB", (800, 600), c)) for i, c in enumerate(colours[:3])],
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_tool(self, photos=None, font=None, **settings):
        inputs = {"photos": {"path": photos or self.four_zip}}
        if font:
            inputs["font"] = {"path": font}
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "document.generate.photo-booth-strip@1",
                "settings": settings,
                "inputs": inputs,
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            },
        }
        done = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(request) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        reply = json.loads(done.stdout)
        if "error" in reply:
            return reply["error"]
        return reply["result"]["outputs"]

    def test_exact_physical_sizes_and_300dpi_png(self):
        for orientation, expected_mm, expected_px in (
            ("vertical", (101.6, 152.4), (1200, 1800)),
            ("horizontal", (152.4, 101.6), (1800, 1200)),
        ):
            with self.subTest(orientation=orientation):
                out = self.run_tool(orientation=orientation, caption="Party 2027")
                self.assertIn("document", out, out)
                self.assertIn("sheet", out, out)
                doc_props = out["document"]["props"]
                self.assertEqual(doc_props["sheet_mm"], list(expected_mm))
                self.assertEqual(doc_props["strips_per_sheet"], 2)
                self.assertEqual(doc_props["dpi"], 300)

                info = _pdf_info(out["document"]["path"])
                self.assertEqual(len(info["pages"]), 1)
                self.assertAlmostEqual(info["pages"][0][0], expected_mm[0], places=1)
                self.assertAlmostEqual(info["pages"][0][1], expected_mm[1], places=1)
                # 2 identical strips x 4 frames = 8 placed images
                self.assertEqual(len(info["images"]), 8)
                for iw, ih in info["images"]:
                    self.assertAlmostEqual(iw, doc_props["frame_mm"][0], places=1)
                    self.assertAlmostEqual(ih, doc_props["frame_mm"][1], places=1)

                with Image.open(out["sheet"]["path"]) as png:
                    self.assertEqual(png.size, expected_px)
                    dpi = png.info.get("dpi")
                    self.assertIsNotNone(dpi)
                    self.assertAlmostEqual(dpi[0], 300, delta=1)
                    self.assertAlmostEqual(dpi[1], 300, delta=1)
                    self.assertTrue(png.info.get("icc_profile"))

    def test_defaults_explicit_and_implicit_are_byte_identical(self):
        implicit = self.run_tool()
        explicit = self.run_tool(
            frames=4, orientation="vertical", border_mm=3.5, gap_mm=2.5,
            strip_color="white", color_mode="color", caption="", cut_marks=True,
        )
        self.assertIn("document", implicit, implicit)
        self.assertIn("document", explicit, explicit)
        for port in ("document", "sheet"):
            with open(implicit[port]["path"], "rb") as a, open(explicit[port]["path"], "rb") as b:
                self.assertEqual(a.read(), b.read())

    def test_three_frames_and_distinct_border_gap_settings(self):
        a = self.run_tool(photos=self.three_zip, frames=3, border_mm=2.0, gap_mm=1.0)
        b = self.run_tool(photos=self.three_zip, frames=3, border_mm=6.0, gap_mm=5.0)
        self.assertIn("document", a, a)
        self.assertIn("document", b, b)
        self.assertEqual(len(_pdf_info(a["document"]["path"])["images"]), 6)
        self.assertNotEqual(a["document"]["props"]["frame_mm"], b["document"]["props"]["frame_mm"])
        with open(a["sheet"]["path"], "rb") as fa, open(b["sheet"]["path"], "rb") as fb:
            self.assertNotEqual(fa.read(), fb.read())

    def test_natural_ordering_and_centre_smart_crop(self):
        # Put a bright green centre stripe and red outer wings to verify smart centre-crop
        wide = Image.new("RGB", (1200, 400), (220, 20, 20))
        ImageDraw.Draw(wide).rectangle([400, 0, 800, 400], fill=(20, 200, 40))
        z = _make_zip(self.tmp, "order.zip", [
            ("10.png", Image.new("RGB", (600, 600), (20, 20, 220))),
            ("2.png", wide),
            ("3.png", Image.new("RGB", (600, 600), (230, 200, 20))),
        ])
        out = self.run_tool(photos=z, frames=3, cut_marks=False)
        self.assertIn("sheet", out, out)
        # First frame (2.png) should be green at its centre, last frame (10.png) should be blue
        with Image.open(out["sheet"]["path"]) as img:
            top_px = img.getpixel((300, 260))
            bot_px = img.getpixel((300, 1450))
            self.assertGreater(top_px[1], top_px[0] + 100)
            self.assertGreater(bot_px[2], bot_px[0] + 100)

    def test_bw_uses_bt709_luma_and_sepia_is_warm(self):
        # Half saturated blue, half white (maintainer lesson: white minus blue > 100, neutral R == B)
        split = Image.new("RGB", (600, 400), (0, 0, 255))
        ImageDraw.Draw(split).rectangle([300, 0, 600, 400], fill=(255, 255, 255))
        z = _make_zip(self.tmp, "split.zip", [(f"{i}.png", split) for i in range(3)])

        bw = self.run_tool(photos=z, frames=3, color_mode="bw", cut_marks=False)
        self.assertIn("sheet", bw, bw)
        with Image.open(bw["sheet"]["path"]) as img:
            blue_side = img.getpixel((150, 260))
            white_side = img.getpixel((450, 260))
            self.assertEqual(blue_side[0], blue_side[2])
            self.assertEqual(white_side[0], white_side[2])
            self.assertGreater(white_side[0] - blue_side[0], 100)

        sepia = self.run_tool(photos=z, frames=3, color_mode="sepia", cut_marks=False)
        self.assertIn("sheet", sepia, sepia)
        with Image.open(sepia["sheet"]["path"]) as img:
            mid = img.getpixel((150, 260))
            bright = img.getpixel((450, 260))
            self.assertGreater(mid[0], mid[1])
            self.assertGreater(mid[1], mid[2])
            self.assertGreater(bright[0] - mid[0], 100)

    def test_cut_marks_toggle_and_dark_strip_color(self):
        with_marks = self.run_tool(strip_color="black", cut_marks=True)
        no_marks = self.run_tool(strip_color="black", cut_marks=False)
        self.assertIn("sheet", with_marks, with_marks)
        self.assertIn("sheet", no_marks, no_marks)
        with Image.open(with_marks["sheet"]["path"]) as a, Image.open(no_marks["sheet"]["path"]) as b:
            # Top centre tick at x=600, y=20 should be light grey with marks, dark (#181818) without
            self.assertGreater(a.getpixel((600, 20))[0], 100)
            self.assertLess(b.getpixel((600, 20))[0], 40)

    def test_edge_case_images_tiny_huge_thin_alpha_16bit_cmyk_exif_icc(self):
        # Translucent 0.4 alpha half-red / half-blue (maintainer lesson: visible difference kept)
        trans = Image.new("RGBA", (400, 400), (220, 20, 20, 102))
        ImageDraw.Draw(trans).rectangle([200, 0, 400, 400], fill=(20, 20, 220, 102))

        # 16-bit greyscale image (value 32768 -> mid-grey ~128, not clipped to 255)
        img16 = Image.new("I;16", (400, 400), 32768)

        # EXIF rotated image (Orientation=6: top half red, bottom half blue -> after rotate, left/right)
        exif_img = Image.new("RGB", (600, 400), (220, 30, 30))
        ImageDraw.Draw(exif_img).rectangle([0, 200, 600, 400], fill=(30, 30, 220))
        exif = exif_img.getexif()
        exif[274] = 6  # Rotate 90 CW
        exif_buf = io.BytesIO()
        exif_img.save(exif_buf, format="JPEG", exif=exif)

        # CMYK JPEG
        cmyk = Image.new("CMYK", (500, 500), (0, 200, 200, 0))
        cmyk_buf = io.BytesIO()
        cmyk.save(cmyk_buf, format="JPEG")

        z1 = _make_zip(self.tmp, "edges1.zip", [
            ("1_trans.png", trans),
            ("2_16bit.png", img16),
            ("3_exif.jpg", exif_buf.getvalue()),
            ("4_cmyk.jpg", cmyk_buf.getvalue()),
        ])
        out1 = self.run_tool(photos=z1, frames=4, cut_marks=False)
        self.assertIn("sheet", out1, out1)
        with Image.open(out1["sheet"]["path"]) as sheet:
            # Frame 1 (translucent red/blue on white): left side redder than right side
            left_px = sheet.getpixel((150, 220))
            right_px = sheet.getpixel((450, 220))
            self.assertGreater(left_px[0] - left_px[2], 40)
            self.assertGreater(right_px[2] - right_px[0], 40)
            # Frame 2 (16-bit mid-grey): around 128, not 255
            g16 = sheet.getpixel((300, 620))
            self.assertTrue(100 <= g16[0] <= 155, g16)

        # Tiny (2x2), very wide (1000x2), very tall (2x1000), huge (4000x3000) + bad ICC profile
        bad_icc = io.BytesIO()
        Image.new("RGB", (600, 600), (80, 140, 200)).save(bad_icc, format="PNG", icc_profile=b"not-a-valid-icc")
        z2 = _make_zip(self.tmp, "edges2.zip", [
            ("1_tiny.png", Image.new("RGB", (2, 2), (100, 150, 200))),
            ("2_thin_w.png", Image.new("RGB", (1000, 2), (150, 100, 200))),
            ("3_thin_h.png", Image.new("RGB", (2, 1000), (200, 150, 100))),
            ("4_badicc.png", bad_icc.getvalue()),
        ])
        out2 = self.run_tool(photos=z2, frames=4)
        self.assertIn("document", out2, out2)
        warns = " ".join(out2["document"]["props"]["warnings"])
        self.assertIn("dpi", warns.lower())
        self.assertIn("colour profile", warns.lower())

        # Huge 4000x3000 downsampled to 300 DPI
        z3 = _make_zip(self.tmp, "huge.zip", [
            ("1.jpg", Image.new("RGB", (4000, 3000), (90, 120, 150))),
            ("2.jpg", Image.new("L", (800, 600), 180)),
            ("3.png", Image.new("P", (800, 600), 0)),
        ])
        out3 = self.run_tool(photos=z3, frames=3)
        self.assertIn("document", out3, out3)
        self.assertEqual(out3["document"]["props"]["photo_dpi"]["1.jpg"], 300)

    def test_refuses_animations_multipage_and_stereo_mpo_but_accepts_preview_mpo(self):
        # Animated GIF
        gif_buf = io.BytesIO()
        Image.new("RGB", (200, 200), "red").save(
            gif_buf, format="GIF", save_all=True, append_images=[Image.new("RGB", (200, 200), "blue")]
        )
        z_gif = _make_zip(self.tmp, "gif.zip", [
            ("1.gif", gif_buf.getvalue()),
            ("2.png", Image.new("RGB", (400, 400), "green")),
            ("3.png", Image.new("RGB", (400, 400), "blue")),
        ])
        err_gif = self.run_tool(photos=z_gif, frames=3)
        self.assertIn("message", err_gif)
        self.assertIn("animation", err_gif["message"].lower())

        # Multi-page TIFF
        tif_buf = io.BytesIO()
        Image.new("RGB", (200, 200), "red").save(
            tif_buf, format="TIFF", save_all=True, append_images=[Image.new("RGB", (200, 200), "blue")]
        )
        z_tif = _make_zip(self.tmp, "tif.zip", [
            ("1.tif", tif_buf.getvalue()),
            ("2.png", Image.new("RGB", (400, 400), "green")),
            ("3.png", Image.new("RGB", (400, 400), "blue")),
        ])
        err_tif = self.run_tool(photos=z_tif, frames=3)
        self.assertIn("message", err_tif)
        self.assertIn("several pictures", err_tif["message"].lower())

        # Stereo MPO refused
        stereo = _make_mpo(Image.new("RGB", (400, 300), "red"), Image.new("RGB", (400, 300), "blue"))
        z_stereo = _make_zip(self.tmp, "stereo.zip", [
            ("1.mpo", stereo),
            ("2.png", Image.new("RGB", (400, 400), "green")),
            ("3.png", Image.new("RGB", (400, 400), "blue")),
        ])
        err_stereo = self.run_tool(photos=z_stereo, frames=3)
        self.assertIn("message", err_stereo)
        self.assertIn("several pictures", err_stereo["message"].lower())

        # Preview-only MPO accepted with warning
        preview = _make_mpo(Image.new("RGB", (600, 450), "red"), Image.new("RGB", (160, 120), "blue"))
        z_prev = _make_zip(self.tmp, "prev.zip", [
            ("1.mpo", preview),
            ("2.png", Image.new("RGB", (600, 450), "green")),
            ("3.png", Image.new("RGB", (600, 450), "blue")),
        ])
        ok_prev = self.run_tool(photos=z_prev, frames=3)
        self.assertIn("document", ok_prev, ok_prev)
        self.assertTrue(any("previews" in w for w in ok_prev["document"]["props"]["warnings"]))

    def test_photo_count_and_input_errors_are_clear(self):
        # 3 photos with default frames=4 suggests --frames 3
        err3 = self.run_tool(photos=self.three_zip, frames=4)
        self.assertIn("--frames 3", err3["message"])

        # 4 photos with frames=3 suggests --frames 4
        err4 = self.run_tool(photos=self.four_zip, frames=3)
        self.assertIn("--frames 4", err4["message"])

        # 2 photos (too few)
        z2 = _make_zip(self.tmp, "two.zip", [("1.png", Image.new("RGB", (200, 200), "red")),
                                             ("2.png", Image.new("RGB", (200, 200), "blue"))])
        self.assertIn("needs 3 photos", self.run_tool(photos=z2, frames=3)["message"])

        # 5 photos (too many)
        z5 = _make_zip(self.tmp, "five.zip", [(f"{i}.png", Image.new("RGB", (200, 200), "red")) for i in range(5)])
        self.assertIn("holds exactly 4", self.run_tool(photos=z5, frames=4)["message"])

        # Empty ZIP
        z0 = _make_zip(self.tmp, "empty.zip", [("readme.txt", b"hello")])
        self.assertIn("no photos", self.run_tool(photos=z0)["message"])

        # Non-ZIP file
        not_zip = os.path.join(self.tmp, "single.png")
        Image.new("RGB", (200, 200), "red").save(not_zip)
        self.assertIn("ZIP archive", self.run_tool(photos=not_zip)["message"])

    def test_captions_unicode_persian_long_custom_font_and_missing_glyph_warning(self):
        # Literal markup characters + two lines
        lit = self.run_tool(caption="#1 @party\n2027-01-02", font=FIXTURE_FONT)
        self.assertIn("document", lit, lit)

        # Persian RTL caption
        fa = self.run_tool(caption="جشن تابستانی ۱۴۰۵")
        self.assertIn("document", fa, fa)

        # Long caption shrinks cleanly to fit
        long_cap = self.run_tool(caption="Summer Rooftop Reunion — Tehran, January 2, 2027")
        self.assertIn("document", long_cap, long_cap)

        # Missing glyph (Private Use Area char) produces output + clear warning instead of crashing
        missing = self.run_tool(caption="Party \U00013000 2027")
        self.assertIn("document", missing, missing)
        self.assertTrue(
            any("no font on this computer has these letters" in w for w in missing["document"]["props"]["warnings"]),
            missing["document"]["props"]["warnings"],
        )

        # Impossibly huge caption returns a clear error
        huge_cap = self.run_tool(caption=" ".join(["celebration"] * 80))
        self.assertIn("does not fit", huge_cap["message"])


if __name__ == "__main__":
    unittest.main()
