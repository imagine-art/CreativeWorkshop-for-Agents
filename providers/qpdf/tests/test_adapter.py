"""Provider tests for qpdf adapter."""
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


class QpdfTests(unittest.TestCase):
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

    def test_repair_and_flatten(self):
        rep = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.repair@1", "settings": {"linearize": True},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(rep["props"]["pages"], 2)

        flt = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.flatten@1", "settings": {},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(flt["props"]["pages"], 2)


if __name__ == "__main__":
    unittest.main()
