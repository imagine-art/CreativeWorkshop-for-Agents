"""Tests for color.palette.dark-mode."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from coloraide import Color

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")


class DarkModePaletteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_cap(self, colors, settings=None):
        src = os.path.join(self.tmp, "in.palette")
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        with open(src, "w", encoding="utf-8") as f:
            json.dump({"colors": colors, "count": len(colors)}, f)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "color.palette.dark-mode@1",
                "settings": settings or {},
                "inputs": {"palette": {"path": src, "format": "palette"}},
                "output_dir": out_dir,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        reply = json.loads(proc.stdout.splitlines()[0])
        return reply

    def test_light_to_dark_inverts_neutrals_and_keeps_contrast(self):
        colors = [
            {"hex": "#ffffff", "name": "bg"},
            {"hex": "#111827", "name": "ink"},
            {"hex": "#1d4ed8", "name": "brand"},
        ]
        reply = self.run_cap(colors, {"min_contrast": 4.5})
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["palette"]
        with open(out["path"], encoding="utf-8") as f:
            data = json.load(f)
        by_name = {c["name"]: c for c in data["colors"]}
        self.assertEqual(by_name["bg"]["role"], "surface")
        self.assertLess(Color(by_name["bg"]["hex"]).convert("oklch")["lightness"], 0.35)
        self.assertGreater(Color(by_name["ink"]["hex"]).convert("oklch")["lightness"], 0.70)
        self.assertGreaterEqual(by_name["ink"]["contrast"], 4.5)
        self.assertGreaterEqual(by_name["brand"]["contrast"], 4.5)

    def test_saved_hex_codes_reach_the_contrast(self):
        colors = [{"hex": c} for c in ("#e8e87d", "#99ffcc", "#ccff33", "#2e6b3d", "#21570f", "#336600")]
        for direction in ("to-dark", "to-light"):
            for wanted in (4.5, 7.0):
                reply = self.run_cap(colors, {"direction": direction, "min_contrast": wanted})
                out = reply["result"]["outputs"]["palette"]
                with open(out["path"], encoding="utf-8") as f:
                    swatches = json.load(f)["colors"]
                for swatch in swatches:
                    with self.subTest(direction=direction, wanted=wanted, source=swatch["source_hex"]):
                        self.assertGreaterEqual(Color(swatch["hex"]).contrast(Color(out["props"]["surface"])), wanted)

    def test_see_through_colours_are_judged_as_displayed(self):
        for direction, color, reachable in (("to-dark", "#2e6b3d80", True), ("to-light", "#2e6b3dc0", True),
                                            ("to-dark", "#2e6b3d40", False), ("to-light", "#2e6b3d80", False)):
            with self.subTest(direction=direction, color=color):
                reply = self.run_cap([{"hex": color}], {"direction": direction, "min_contrast": 4.5})
                out = reply["result"]["outputs"]["palette"]
                with open(out["path"], encoding="utf-8") as f:
                    swatch = json.load(f)["colors"][0]
                surface = Color(out["props"]["surface"])
                shown = Color(Color.layer([Color(swatch["hex"]), surface]).to_string(hex=True)).contrast(surface)
                self.assertEqual(shown >= 4.5, reachable)
                self.assertAlmostEqual(swatch["contrast"], shown, delta=0.0101)
                self.assertAlmostEqual(swatch["alpha"], Color(color).alpha(), places=3)
                warnings = out["props"].get("warnings", [])
                self.assertEqual(len(warnings), 0 if reachable else 1)
                if not reachable:
                    self.assertIn(swatch["hex"], warnings[0])

    def test_hue_is_preserved_for_accents(self):
        colors = [{"hex": "#0066ff", "name": "blue"}, {"hex": "#ff6600", "name": "orange"}]
        reply = self.run_cap(colors)
        with open(reply["result"]["outputs"]["palette"]["path"], encoding="utf-8") as f:
            data = json.load(f)
        for src, dst in zip(colors, data["colors"]):
            h1 = Color(src["hex"]).convert("oklch")["hue"]
            h2 = Color(dst["hex"]).convert("oklch")["hue"]
            diff = abs((h1 - h2 + 180) % 360 - 180)
            self.assertLess(diff, 15.0)

    def test_desaturate_softens_chroma(self):
        colors = [{"hex": "#ff3300"}]
        r0 = self.run_cap(colors, {"desaturate": 0.0, "min_contrast": 3.0})
        r1 = self.run_cap(colors, {"desaturate": 0.5, "min_contrast": 3.0})
        with open(r0["result"]["outputs"]["palette"]["path"], encoding="utf-8") as f:
            c0 = Color(json.load(f)["colors"][0]["hex"]).convert("oklch")["chroma"]
        with open(r1["result"]["outputs"]["palette"]["path"], encoding="utf-8") as f:
            c1 = Color(json.load(f)["colors"][0]["hex"]).convert("oklch")["chroma"]
        self.assertLess(c1, c0)

    def test_to_light_converts_dark_palette(self):
        colors = [
            {"hex": "#0f172a", "name": "surface"},
            {"hex": "#e2e8f0", "name": "text"},
            {"hex": "#93c5fd", "name": "accent"},
        ]
        reply = self.run_cap(colors, {"direction": "to-light", "min_contrast": 4.5})
        self.assertIn("result", reply, reply)
        with open(reply["result"]["outputs"]["palette"]["path"], encoding="utf-8") as f:
            data = json.load(f)
        by_name = {c["name"]: c for c in data["colors"]}
        self.assertGreater(Color(by_name["surface"]["hex"]).convert("oklch")["lightness"], 0.80)
        self.assertLess(Color(by_name["text"]["hex"]).convert("oklch")["lightness"], 0.55)
        self.assertGreaterEqual(by_name["accent"]["contrast"], 4.5)

    def test_preserve_names_false_omits_names(self):
        colors = [{"hex": "#ff6600", "name": "primary", "share": 0.7}]
        reply = self.run_cap(colors, {"preserve_names": False})
        with open(reply["result"]["outputs"]["palette"]["path"], encoding="utf-8") as f:
            sw = json.load(f)["colors"][0]
        self.assertNotIn("name", sw)
        self.assertNotIn("share", sw)

    def test_invalid_direction_returns_error(self):
        reply = self.run_cap([{"hex": "#ff6600"}], {"direction": "sideways"})
        self.assertIn("error", reply)
