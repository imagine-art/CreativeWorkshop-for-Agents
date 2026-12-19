"""Provider tests for python-barcode adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class BarcodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.txt = os.path.join(self.tmp, "sku.txt")
        with open(self.txt, "w", encoding="utf-8") as f:
            f.write("CW-2026-001\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_generates_code128_svg(self):
        vec = self.call({"method": "invoke", "params": {
            "capability": "design.code.barcode@1",
            "settings": {"symbology": "code128", "write_text": True, "foreground": "#000000", "background": "#ffffff"},
            "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["vector"]
        with open(vec["path"], encoding="utf-8") as f:
            self.assertIn("<svg", f.read())
        self.assertEqual(vec["props"]["symbology"], "code128")


if __name__ == "__main__":
    unittest.main()
