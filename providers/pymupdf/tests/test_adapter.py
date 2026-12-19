"""Provider tests for PyMuPDF redaction adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import fitz

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")


class PyMuPdfTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_redacts_matching_text_permanently(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1",
            "settings": {"terms": "CreativeWorkshop", "box": "", "page": 0, "fill": "#000000"},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertGreater(res["props"]["redactions"], 0)
        with fitz.open(res["path"]) as doc:
            text = "\n".join(p.get_text() for p in doc)
        self.assertNotIn("CreativeWorkshop", text)

    def test_box_must_intersect_the_selected_page(self):
        valid, *invalid = self.call(*({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1",
            "settings": {"terms": "", "box": box, "page": page},
            "inputs": {"document": {"path": PDF}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }} for page, box in [(2, "0,0,20,20"), (3, "0,0,20,20"), (1, "20,0,10,20"),
                            (1, "3000,3000,3050,3050"), (1, "0,0,inf,10")]))
        self.assertEqual(valid["result"]["outputs"]["document"]["props"]["redactions"], 1)
        for response in invalid:
            self.assertIn("error", response)

    def test_compress_and_to_svg(self):
        comp = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.compress@1",
            "settings": {"dpi": 120, "jpeg_quality": 70, "deflate": True},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertTrue(os.path.isfile(comp["path"]))
        self.assertGreaterEqual(comp["props"]["pages"], 1)

        svg = self.call({"method": "invoke", "params": {
            "capability": "vector.convert.to-svg@1",
            "settings": {"page": 1, "text_as_path": True},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["vector"]
        with open(svg["path"], encoding="utf-8") as f:
            self.assertIn("<svg", f.read())


if __name__ == "__main__":
    unittest.main()
