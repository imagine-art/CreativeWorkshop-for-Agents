"""Provider tests for caesium-clt adapter."""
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
GIF = os.path.join(ROOT, "conformance", "fixtures", "image", "anim.gif")


class CaesiumTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        bin_dir = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
        env = {**os.environ, "CW_BIN_DIR": bin_dir, "PYTHONUTF8": "1"}
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_lossy_lossless_and_gif(self):
        lossy = self.call({"method": "invoke", "params": {
            "capability": "image.compress.lossy@1", "settings": {"quality": 70, "max_size": 0, "keep_metadata": False},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["image"]
        self.assertTrue(os.path.isfile(lossy["path"]))
        self.assertGreater(lossy["props"]["bytes_after"], 0)

        opt = self.call({"method": "invoke", "params": {
            "capability": "image.compress.optimize@1", "settings": {"keep_metadata": False},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["image"]
        self.assertTrue(os.path.isfile(opt["path"]))

        gif = self.call({"method": "invoke", "params": {
            "capability": "image.animated.optimize@1", "settings": {"quality": 80, "lossless": False},
            "inputs": {"image": {"path": GIF, "format": "gif"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual(gif["format"], "gif")
        self.assertTrue(os.path.isfile(gif["path"]))


if __name__ == "__main__":
    unittest.main()
