"""Provider tests for scikit-image adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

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

    def invoke(self, cap, settings=None, path=IMG):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": out_dir,
        }})[0]

    def test_sharpness_denoise_edges_perspective(self):
        sh = self.invoke("image.analyze.sharpness@1")["result"]["outputs"]["report"]
        self.assertGreaterEqual(sh["props"]["sharpness_score"], 0.0)
        self.assertLessEqual(sh["props"]["sharpness_score"], 1.0)

        for method in ("tv", "bilateral", "wavelet", "nl-means"):
            with self.subTest(method=method):
                dn = self.invoke("image.filter.denoise@1", {"method": method, "strength": 0.1})
                self.assertGreater(dn["result"]["outputs"]["image"]["props"]["width"], 0)

        ed = self.invoke("image.filter.edge-detect@1", {"method": "sobel", "sigma": 1.5})["result"]["outputs"]["image"]
        self.assertGreater(ed["props"]["width"], 0)

        pw = self.invoke("image.geometry.perspective@1", {"corners": "", "width": 120, "height": 80})["result"]["outputs"]["image"]
        self.assertEqual((pw["props"]["width"], pw["props"]["height"]), (120, 80))

    def test_flat_image_reports_finite_blur_score(self):
        path = os.path.join(self.tmp, "flat.png")
        Image.new("RGB", (32, 32)).save(path)
        report = self.invoke("image.analyze.sharpness@1", path=path)["result"]["outputs"]["report"]
        json.dumps(report["props"], allow_nan=False)
        self.assertEqual(report["props"]["assessment"], "blurry")

    def test_perspective_warps_alpha_with_image(self):
        path = os.path.join(self.tmp, "gray.png")
        Image.new("LA", (16, 16), (200, 128)).save(path)
        out = self.invoke("image.geometry.perspective@1", {"width": 10}, path)["result"]["outputs"]["image"]
        with Image.open(out["path"]) as image:
            self.assertEqual(image.getpixel((4, 4)), (200, 200, 200, 128))


if __name__ == "__main__":
    unittest.main()
