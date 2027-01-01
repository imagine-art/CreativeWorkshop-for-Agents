"""Unit tests for color.palette.gradient."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class PaletteGradientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pal_path = os.path.join(self.tmp.name, "stops.palette")
        with open(self.pal_path, "w", encoding="utf-8") as f:
            json.dump({"colors": [{"hex": "#07090f"}, {"hex": "#1d4ed8"}, {"hex": "#93c5fd"}]}, f)

    def tearDown(self):
        self.tmp.cleanup()

    def _invoke(self, path, settings=None):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "color.palette.gradient@1",
                "inputs": {"palette": {"path": path, "format": "palette"}},
                "settings": settings or {},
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

    def test_generates_oklch_gradient_with_css(self):
        resp = self._invoke(self.pal_path, {"steps": 7, "space": "oklch", "easing": "ease-in-out"})
        out = resp["result"]["outputs"]["palette"]
        self.assertEqual(out["props"]["count"], 7)
        with open(out["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["colors"][0]["hex"], "#07090f")
        self.assertEqual(data["colors"][-1]["hex"], "#93c5fd")
        self.assertTrue(data["css"].startswith("linear-gradient(90deg, "))

    def test_last_stop_survives_long_and_mixed_palettes(self):
        for colors in (["#ff0000"] * 16 + ["#0000ff"], ["#ff0000", {"rgb": [0, 0, 255]}]):
            with self.subTest(length=len(colors)):
                with open(self.pal_path, "w", encoding="utf-8") as f:
                    json.dump({"colors": colors}, f)
                result = self._invoke(self.pal_path)
                with open(result["result"]["outputs"]["palette"]["path"], encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["colors"][-1]["hex"], "#0000ff")

    def test_unreadable_ink_in_a_swatch_file_cannot_disappear(self):
        import struct

        path = os.path.join(self.tmp.name, "inks.aco")
        with open(path, "wb") as f:
            f.write(struct.pack(">HH", 1, 3))
            f.write(struct.pack(">5H", 0, 65535, 0, 0, 0))
            f.write(struct.pack(">5H", 4, 0, 0, 0, 0))  # Focoltone ink
            f.write(struct.pack(">5H", 0, 0, 0, 65535, 0))
        reply = self._invoke(path)
        self.assertIn("error", reply)
        self.assertIn("Focoltone", reply["error"]["message"])

    def test_invalid_middle_stop_is_not_silently_skipped(self):
        with open(self.pal_path, "w", encoding="utf-8") as f:
            json.dump(["#ff0000", {}, "#0000ff"], f)
        self.assertIn("error", self._invoke(self.pal_path))

    def test_rejects_single_color_palette(self):
        one = os.path.join(self.tmp.name, "one.palette")
        with open(one, "w", encoding="utf-8") as f:
            json.dump({"colors": [{"hex": "#1d4ed8"}]}, f)
        resp = self._invoke(one)
        self.assertIn("error", resp)


if __name__ == "__main__":
    unittest.main()
