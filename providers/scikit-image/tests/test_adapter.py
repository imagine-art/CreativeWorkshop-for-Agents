"""Provider tests for scikit-image adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMG = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


class ScikitImageTests(unittest.TestCase):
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

    def invoke(self, cap, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": out_dir,
        }})[0]

    def test_sharpness_denoise_edges_perspective(self):
        sh = self.invoke("image.analyze.sharpness@1")["result"]["outputs"]["report"]
        self.assertGreaterEqual(sh["props"]["sharpness_score"], 0.0)
        self.assertLessEqual(sh["props"]["sharpness_score"], 1.0)

        dn = self.invoke("image.filter.denoise@1", {"method": "tv", "strength": 0.1})["result"]["outputs"]["image"]
        self.assertGreater(dn["props"]["width"], 0)

        ed = self.invoke("image.filter.edge-detect@1", {"method": "sobel", "sigma": 1.5})["result"]["outputs"]["image"]
        self.assertGreater(ed["props"]["width"], 0)

        pw = self.invoke("image.geometry.perspective@1", {"corners": "", "width": 120, "height": 80})["result"]["outputs"]["image"]
        self.assertEqual((pw["props"]["width"], pw["props"]["height"]), (120, 80))


if __name__ == "__main__":
    unittest.main()
