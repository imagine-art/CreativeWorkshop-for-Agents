"""Tests for font.inspect.glyph-sheet in the fonttools provider."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE_FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")
SVG_NS = "{http://www.w3.org/2000/svg}"


class GlyphSheetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, settings, font_path=SAMPLE_FONT):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "font.inspect.glyph-sheet@1",
                "settings": settings,
                "inputs": {"font": {"path": font_path, "format": "ttf"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_renders_valid_svg_contact_sheet(self):
        resp = self.invoke({"columns": 8, "cell_size": 80, "theme": "dark", "show_metrics": True})
        out = resp["result"]["outputs"]["vector"]
        self.assertGreater(out["props"]["glyphs_rendered"], 0)
        self.assertEqual(out["props"]["theme"], "dark")
        root = ET.parse(out["path"]).getroot()
        cells = root.findall(f".//{SVG_NS}g[@data-codepoint]")
        self.assertEqual(len(cells), out["props"]["glyphs_rendered"])
        # Metric guides draw 3 lines per cell.
        lines = root.findall(f".//{SVG_NS}line")
        self.assertEqual(len(lines), len(cells) * 3)

    def test_unicode_range_filter_and_max_glyphs(self):
        resp = self.invoke({"unicodes": "U+0041-005A", "max_glyphs": 10})
        out = resp["result"]["outputs"]["vector"]
        self.assertLessEqual(out["props"]["glyphs_rendered"], 10)
        root = ET.parse(out["path"]).getroot()
        cps = [g.get("data-codepoint") for g in root.findall(f".//{SVG_NS}g[@data-codepoint]")]
        self.assertTrue(all("U+0041" <= cp <= "U+005A" for cp in cps))

    def test_deterministic_svg_output(self):
        a = self.invoke({"columns": 8, "max_glyphs": 32})["result"]["outputs"]["vector"]["path"]
        b = self.invoke({"columns": 8, "max_glyphs": 32})["result"]["outputs"]["vector"]["path"]
        with open(a, "rb") as fa, open(b, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())

    def test_rejects_invalid_unicode_filter_or_empty_match(self):
        bad = self.invoke({"unicodes": "not-a-range"})
        self.assertIn("error", bad)
        empty = self.invoke({"unicodes": "U+1F900-1F9FF"})
        self.assertIn("error", empty)


if __name__ == "__main__":
    unittest.main()
