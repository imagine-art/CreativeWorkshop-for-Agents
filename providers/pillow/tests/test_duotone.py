"""Unit tests for image.adjust.duotone."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class DuotoneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img_path = os.path.join(self.tmp.name, "grad.png")
        im = Image.new("RGBA", (64, 16))
        for x in range(64):
            v = int(round(x * 255 / 63))
            for y in range(16):
                a = 0 if (x == 0 and y == 0) else 255
                im.putpixel((x, y), (v, v, v, a))
        im.save(self.img_path)

    def tearDown(self):
        self.tmp.cleanup()

    def _invoke(self, settings):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "image.adjust.duotone@1",
                "inputs": {"image": {"path": self.img_path, "format": "png"}},
                "settings": settings,
                "output_dir": self.tmp.name,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_custom_duotone_maps_endpoints_and_preserves_alpha(self):
        resp = self._invoke({
            "preset": "custom",
            "shadow_color": "#102030",
            "highlight_color": "#f0c080",
            "contrast": 1.0,
            "strength": 1.0,
        })
        out_path = resp["result"]["outputs"]["image"]["path"]
        with Image.open(out_path) as out:
            self.assertEqual(out.mode, "RGBA")
            self.assertEqual(out.getpixel((0, 0))[3], 0)
            self.assertEqual(out.getpixel((0, 8))[:3], (0x10, 0x20, 0x30))
            self.assertEqual(out.getpixel((63, 8))[:3], (0xF0, 0xC0, 0x80))

    def test_tritone_preset_hits_midtone(self):
        resp = self._invoke({"preset": "cyber-cobalt", "contrast": 1.0})
        out_path = resp["result"]["outputs"]["image"]["path"]
        with Image.open(out_path) as out:
            mid_px = out.getpixel((32, 8))[:3]
            # Midtone for cyber-cobalt is #1d4ed8 -> strong blue channel
            self.assertGreater(mid_px[2], 180)
            self.assertLess(mid_px[0], 60)

    def test_strength_zero_returns_original(self):
        resp = self._invoke({"preset": "spotify-green", "strength": 0.0})
        out_path = resp["result"]["outputs"]["image"]["path"]
        with Image.open(out_path) as out:
            self.assertEqual(out.getpixel((63, 8))[:3], (255, 255, 255))

    def test_invalid_hex_returns_error(self):
        resp = self._invoke({"preset": "custom", "shadow_color": "not-a-color"})
        self.assertIn("error", resp)


if __name__ == "__main__":
    unittest.main()
