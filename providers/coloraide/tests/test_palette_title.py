"""A GIMP palette takes its name from the file, but not from the store's copy of it."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class PaletteTitleTests(unittest.TestCase):
    def title(self, stem):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, stem + ".palette")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump({"colors": [{"name": "Sky", "hex": "#88ccee"}]}, stream)
            request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
                "capability": "color.palette.convert-format@1", "settings": {"format": "gpl", "prefix": ""},
                "inputs": {"palette": {"path": path}}, "output_dir": folder}}
            reply = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                   capture_output=True, text=True, encoding="utf-8").stdout
            with open(json.loads(reply)["result"]["outputs"]["palette"]["path"], encoding="utf-8") as stream:
                return stream.read().splitlines()[1]

    def test_the_stores_copy_does_not_name_the_palette(self):
        self.assertEqual(self.title("a1" * 32), "Name: Palette")

    def test_a_file_keeps_naming_its_palette(self):
        self.assertEqual(self.title("Brand colours"), "Name: Brand colours")


if __name__ == "__main__":
    unittest.main()
