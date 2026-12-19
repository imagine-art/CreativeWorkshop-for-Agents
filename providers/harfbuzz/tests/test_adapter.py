"""Provider tests for HarfBuzz adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")


class HarfBuzzTests(unittest.TestCase):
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

    def test_measure_and_shape(self):
        m = self.call({"method": "invoke", "params": {
            "capability": "font.shape.measure@1",
            "settings": {"text": "ABC", "font_size": 48, "direction": "ltr"},
            "inputs": {"font": {"path": FONT, "format": "ttf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["metrics"]
        self.assertGreater(m["props"]["width"], 0)
        self.assertEqual(m["props"]["glyph_count"], 3)

        sh = self.call({"method": "invoke", "params": {
            "capability": "font.shape.text@1",
            "settings": {"text": "AB", "font_size": 32, "direction": "ltr"},
            "inputs": {"font": {"path": FONT, "format": "ttf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["glyphs"]
        with open(sh["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(len(data["glyphs"]), 2)

    def test_empty_text_and_unreadable_font(self):
        empty, invalid = self.call(*({"method": "invoke", "params": {
            "capability": "font.shape.measure@1", "settings": {"text": text},
            "inputs": {"font": {"path": path}}, "output_dir": self.tmp,
        }} for path, text in [(FONT, ""), (__file__, "ABC")]))
        props = empty["result"]["outputs"]["metrics"]["props"]
        self.assertEqual(props["width"], 0)
        self.assertEqual(props["glyph_count"], 0)
        self.assertIn("no readable glyphs", invalid["error"]["message"])


if __name__ == "__main__":
    unittest.main()
