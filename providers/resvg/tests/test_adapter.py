"""Provider tests for resvg adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SVG = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")


class ResvgTests(unittest.TestCase):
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

    def test_render_svg_at_custom_width(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {"width": 256, "height": 0, "zoom": 1.0},
            "inputs": {"vector": {"path": SVG, "format": "svg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((res["props"]["width"], res["props"]["height"]), (256, 256))
        with open(res["path"], "rb") as f:
            self.assertTrue(f.read(8) == b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
