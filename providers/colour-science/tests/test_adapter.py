"""Provider tests for colour-science LUT adapter."""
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
SPEC = os.path.join(ROOT, "conformance", "fixtures", "data", "sample.json")


class ColourScienceTests(unittest.TestCase):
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

    def test_create_convert_and_apply_lut(self):
        lut = self.call({"method": "invoke", "params": {
            "capability": "color.lut.create@1", "settings": {"preset": "warm", "size": 9, "strength": 1.0},
            "inputs": {"spec": {"path": SPEC, "format": "json"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["lut"]
        self.assertEqual(lut["format"], "cube")
        self.assertEqual(lut["props"]["size"], 9)

        conv = self.call({"method": "invoke", "params": {
            "capability": "color.lut.convert@1", "settings": {"format": "spi3d", "size": 5},
            "inputs": {"lut": {"path": lut["path"], "format": "cube"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["lut"]
        self.assertEqual(conv["format"], "spi3d")
        self.assertEqual(conv["props"]["size"], 5)

        img = self.call({"method": "invoke", "params": {
            "capability": "image.adjust.apply-lut@1",
            "settings": {"lut_path": lut["path"], "preset": "warm", "strength": 0.8},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((img["props"]["width"], img["props"]["height"]), (480, 320))

    def test_invalid_spec_cannot_silently_produce_a_lut(self):
        requests = []
        for i, sample in enumerate(("{", "[]", '{"preset":"wram"}', '{"size":66}', '{"strength":-1}')):
            spec = os.path.join(self.tmp, f"look-{i}.json")
            with open(spec, "w", encoding="utf-8") as f:
                f.write(sample)
            requests.append({"method": "invoke", "params": {
                "capability": "color.lut.create@1", "inputs": {"spec": {"path": spec, "format": "json"}},
                "output_dir": self.tmp,
            }})
        responses = self.call(*requests)
        self.assertEqual(len(responses), len(requests))
        for response in responses:
            self.assertIn("error", response)
        self.assertFalse(any(name.endswith(".cube") for name in os.listdir(self.tmp)))


if __name__ == "__main__":
    unittest.main()
