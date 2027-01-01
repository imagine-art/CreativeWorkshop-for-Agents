import sys
import tempfile
import unittest
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import adapter  # noqa: E402

PT = 72 / 25.4
FIXTURE = Path(__file__).resolve().parents[3] / "conformance/fixtures/document/cover.pdf"


class BookCover(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def run_cover(self, path=FIXTURE, **settings):
        return adapter.invoke({"capability": "document.generate.book-cover@1",
                               "inputs": {"document": {"path": str(path)}},
                               "settings": settings, "output_dir": str(self.root)})["outputs"]["document"]

    def test_dimensions_and_determinism(self):
        result = self.run_cover()
        data = Path(result["path"]).read_bytes()
        self.assertEqual(result["props"]["spine_source"], "estimate")
        self.assertEqual(result["props"]["spine_mm"], 10)
        with fitz.open(result["path"]) as pdf:
            self.assertEqual(len(pdf), 1)
            page = pdf[0]
            for box in (page.mediabox, page.bleedbox, page.trimbox):
                margin = 3 if box == page.trimbox else 0
                for point, mm in zip(box, (margin, margin, 320 - margin, 235 - margin)):
                    self.assertAlmostEqual(point / PT, mm, delta=0.001)
            self.assertEqual(page.get_pixmap().pixel(453, 100), (255, 255, 255))
        self.assertEqual(data, Path(self.run_cover()["path"]).read_bytes())
        self.assertAlmostEqual(self.run_cover(pages=201)["props"]["spine_mm"], 10.1)

    def test_rotation_binding_and_cropped_source(self):
        for angle in (0, 90, 180, 270):
            with fitz.open() as src:
                for name, width in (("Front", 155), ("Back", 155), ("Spine", 12)):
                    w, h = (235, width) if angle % 180 else (width, 235)
                    page = src.new_page(width=w * PT + 20, height=h * PT + 20)
                    page.set_cropbox(fitz.Rect(10, 10, w * PT + 10, h * PT + 10))
                    page.draw_rect(page.rect, fill=(0, 1, 0))
                    page.insert_text((3, 15), name, fontsize=7)
                    page.set_rotation(angle)
                path = self.root / f"{angle}.pdf"
                src.save(path)
            for binding in ("left", "right"):
                result = self.run_cover(path, binding=binding, spine_mm=12)
                self.assertEqual(result["props"]["spine_source"], "printer")
                with fitz.open(result["path"]) as pdf:
                    page = pdf[0]
                    words = sorted(page.get_text("words"))
                    self.assertEqual([w[4] for w in words], ["Back", "Spine", "Front"]
                                     if binding == "left" else ["Front", "Spine", "Back"])
                    self.assertEqual(len(page.get_drawings()), 3)

    def test_crop_stays_inside_panels(self):
        result = self.run_cover(width_mm=65, bleed_mm=0, placement="crop")
        with fitz.open(result["path"]) as pdf:
            pix = pdf[0].get_pixmap()
            self.assertEqual(pix.pixel(int(70 * PT), 100), (255, 255, 255))
            for x in (30, 110):
                self.assertNotEqual(pix.pixel(int(x * PT), 100), (255, 255, 255))

    def test_invalid_input_preserves_existing_output(self):
        out = self.root / "book-cover.pdf"
        out.write_bytes(b"previous")
        for settings in ({"pages": True}, {"pages": 1.5}, {"width_mm": 5}, {"binding": "top"},
                         {"bleed_mm": -1}, {"thickness_mm": float("nan")}, {"placement": "stretch"}):
            with self.assertRaises(ValueError):
                self.run_cover(**settings)
        for count in (1, 4):
            with fitz.open() as src:
                for _ in range(count):
                    src.new_page()
                path = self.root / f"{count}.pdf"
                src.save(path)
            with self.assertRaises(ValueError):
                self.run_cover(path)
        self.assertEqual(out.read_bytes(), b"previous")
