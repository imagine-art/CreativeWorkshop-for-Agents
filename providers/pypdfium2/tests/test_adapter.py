"""Provider tests for pypdfium2 adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE_PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")


class Pypdfium2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_invalid_page_selection_never_extracts_the_entire_document(self):
        for pages in ("3", "2-1", "0", "1,3", "1-3", ",", "-"):
            with self.subTest(pages=pages):
                response = self.call({"method": "invoke", "params": {
                    "capability": "document.extract.text@1", "settings": {"pages": pages},
                    "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
                }})[0]
                self.assertEqual(response["error"]["data"]["code"], "provider.failed")

    def test_extract_text_and_render_pages(self):
        txt = self.call({"method": "invoke", "params": {
            "capability": "document.extract.text@1", "settings": {"pages": ""},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["text"]
        with open(txt["path"], encoding="utf-8") as f:
            content = f.read()
        self.assertIn("CreativeWorkshop", content)

        img = self.call({"method": "invoke", "params": {
            "capability": "document.render.pages@1", "settings": {"page": 1, "dpi": 100, "format": "png"},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertGreater(img["props"]["width"], 100)
        self.assertGreater(img["props"]["height"], 100)


if __name__ == "__main__":
    unittest.main()
