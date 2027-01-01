import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw


ADAPTER = Path(__file__).resolve().parents[1] / "src" / "adapter.py"
SETTINGS = {
    "rows": 0, "columns": 0, "tolerance": 8, "minimum_gutter": 3,
    "order": "left-to-right",
}


def invoke(path, directory, **overrides):
    request = {
        "jsonrpc": "2.0", "id": 1, "method": "invoke",
        "params": {
            "capability": "image.segment.sheet-panels@1",
            "inputs": {"image": {"path": str(path)}},
            "settings": {**SETTINGS, **overrides},
            "output_dir": str(directory),
        },
    }
    response = subprocess.run(
        [sys.executable, "-I", str(ADAPTER)], input=json.dumps(request) + "\n",
        capture_output=True, text=True, check=True,
    )
    return json.loads(response.stdout)


class SheetPanelsTest(unittest.TestCase):
    def test_twenty_uneven_grids_cross_protocol_boundary(self):
        for index in range(20):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                path = root / "input.png"
                dark = index % 2 == 0
                transparent = index % 4 == 0
                background = (11, 42, 91, 0) if transparent else (
                    (9, 9, 9, 255) if dark else (245, 245, 245, 255)
                )
                sheet = Image.new("RGBA", (144, 96), background)
                draw = ImageDraw.Draw(sheet)
                rows = [(6, 28), (45, 80 + index % 6)]
                columns = [(7, 37), (42 + index % 8, 77), (91, 130 + index % 4)]
                bounds = []
                for y1, y2 in rows:
                    for x1, x2 in columns:
                        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=(127, 70, 145, 255))
                        draw.point((x1 + 3, y1 + 3), fill=(81, 110, 97, 255))
                        bounds.append((x1, y1, x2, y2))
                sheet.save(path)
                order = "right-to-left" if index % 3 == 0 else "left-to-right"
                if order == "right-to-left":
                    bounds = bounds[:3][::-1] + bounds[3:][::-1]
                result = invoke(path, root, order=order)
                archive_path = result["result"]["outputs"]["archive"]["path"]
                with zipfile.ZipFile(archive_path) as archive:
                    manifest = json.loads(archive.read("manifest.json"))
                    self.assertEqual(len(manifest["panels"]), 6)
                    for number, (panel, box) in enumerate(zip(manifest["panels"], bounds)):
                        x1, y1, x2, y2 = box
                        self.assertEqual(panel["file"], f"panel-{number // 3 + 1:02d}-{number % 3 + 1:02d}.png")
                        self.assertEqual((panel["x"], panel["y"], panel["width"], panel["height"]),
                                         (x1, y1, x2 - x1, y2 - y1))
                        with Image.open(io.BytesIO(archive.read(panel["file"]))) as decoded:
                            self.assertEqual(decoded.convert("RGBA").tobytes(), sheet.crop(box).tobytes())

    def test_rejects_mismatched_counts_and_incomplete_grid(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "input.png"
            sheet = Image.new("RGB", (42, 36), "white")
            draw = ImageDraw.Draw(sheet)
            for box in ((4, 4, 13, 12), (23, 4, 31, 12), (4, 23, 13, 31)):
                draw.rectangle(box, fill="black")
            sheet.save(path)
            self.assertIn("Detected 2 rows and 2 columns", invoke(path, root, columns=3)["error"]["message"])
            self.assertIn("Missing panel at row 2", invoke(path, root)["error"]["message"])
            self.assertFalse((root / "panels.zip").exists())

    def test_rejects_images_with_no_visible_gutter(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "input.png"
            sheet = Image.new("RGB", (42, 36), "white")
            ImageDraw.Draw(sheet).rectangle((4, 4, 35, 30), fill="black")
            sheet.save(path)
            self.assertIn("visible gutters", invoke(path, root)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
