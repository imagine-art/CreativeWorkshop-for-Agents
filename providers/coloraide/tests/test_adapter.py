"""Provider tests: run inside the provider's own environment, against the protocol only.

    .cw/envs/coloraide/bin/python -I providers/coloraide/tests/test_adapter.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class Adapter(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    # ------------------------------------------------------------ helpers

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines,
                             capture_output=True, text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def write(self, name, payload):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path

    def invoke(self, capability, settings, input_path, port):
        output_dir = tempfile.mkdtemp(dir=self.dir)
        return self.call({"method": "invoke", "params": {
            "capability": capability, "settings": settings,
            "inputs": {port: {"path": input_path, "format": "json"}},
            "output_dir": output_dir}})[0]

    def output(self, capability, settings, input_path, port, name):
        response = self.invoke(capability, settings, input_path, port)
        self.assertNotIn("error", response, response.get("error"))
        return response["result"]["outputs"][name]

    def read(self, ref):
        with open(ref["path"], encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------------------------ protocol

    def test_describe_lists_bindings(self):
        result = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(result["provider"], "coloraide")
        self.assertEqual(result["upstream_version"], "8.17.2")
        for binding in ("color.convert.values@1", "color.accessibility.contrast@1",
                        "color.accessibility.simulate-cvd@1", "color.palette.harmony@1",
                        "color.palette.scale@1"):
            self.assertIn(binding, result["bindings"])

    def test_unsupported_capability_is_an_error_not_a_crash(self):
        path = self.write("color.json", {"color": "#ff6600"})
        response = self.invoke("image.adjust.invert@1", {}, path, "color")
        self.assertEqual(response["error"]["data"]["code"], "provider.unsupported")

    # ------------------------------------------------------------ convert.values

    def test_convert_values_to_oklch(self):
        path = self.write("color.json", {"color": "#ff6600"})
        ref = self.output("color.convert.values@1",
                          {"space": "oklch", "mapping": "oklch-chroma"}, path, "color", "converted")
        self.assertEqual(ref["format"], "json")
        self.assertEqual(ref["props"], {"space": "oklch", "hex": "#ff6600"})
        report = self.read(ref)
        self.assertEqual(report["input"], "#ff6600")
        self.assertEqual(report["space"], "oklch")
        self.assertAlmostEqual(report["values"]["l"], 0.69579, places=4)
        self.assertAlmostEqual(report["values"]["c"], 0.20426, places=4)
        self.assertAlmostEqual(report["values"]["h"], 43.491, places=2)
        self.assertEqual(report["values"]["alpha"], 1.0)
        self.assertEqual(report["hex"], "#ff6600")
        self.assertEqual(report["rgb"], [255, 102, 0])
        self.assertTrue(report["in_srgb_gamut"])
        self.assertIn("oklch(", report["css"])

    def test_convert_values_reports_srgb_channels_and_alpha(self):
        path = self.write("color.json", {"color": "#ff660080"})
        ref = self.output("color.convert.values@1",
                          {"space": "srgb", "mapping": "oklch-chroma"}, path, "color", "converted")
        report = self.read(ref)
        self.assertEqual(set(report["values"]), {"r", "g", "b", "alpha"})
        self.assertAlmostEqual(report["values"]["r"], 1.0)
        self.assertAlmostEqual(report["values"]["g"], 0.4)
        self.assertAlmostEqual(report["values"]["b"], 0.0)
        self.assertAlmostEqual(report["values"]["alpha"], 0.502, places=3)
        self.assertEqual(report["hex"], "#ff6600")

    def test_convert_values_accepts_bare_string_and_other_spaces(self):
        path = self.write("color.json", "#0066ff")
        ref = self.output("color.convert.values@1",
                          {"space": "hsl", "mapping": "oklch-chroma"}, path, "color", "converted")
        report = self.read(ref)
        self.assertEqual(set(report["values"]), {"h", "s", "l", "alpha"})
        self.assertAlmostEqual(report["values"]["h"], 216.0, places=1)
        self.assertAlmostEqual(report["values"]["s"], 1.0, places=3)
        self.assertAlmostEqual(report["values"]["l"], 0.5, places=3)
        self.assertIn("hsl(", report["css"])

    def test_achromatic_hue_is_valid_json(self):
        path = self.write("gray.json", "#555")
        report = self.read(self.output("color.convert.values@1", {"space": "oklch", "mapping": "clip"},
                                       path, "color", "converted"))
        self.assertEqual(report["values"]["h"], 0.0)

    def test_convert_values_maps_out_of_gamut_colour(self):
        path = self.write("wide.json", {"color": "color(display-p3 1 0 0)"})
        mapped = self.read(self.output("color.convert.values@1",
                                       {"space": "srgb", "mapping": "oklch-chroma"},
                                       path, "color", "converted"))
        clipped = self.read(self.output("color.convert.values@1",
                                        {"space": "srgb", "mapping": "clip"},
                                        path, "color", "converted"))
        self.assertFalse(mapped["in_srgb_gamut"])
        self.assertEqual(mapped["hex"], "#ff0b0c")
        self.assertEqual(clipped["hex"], "#ff0000")

    def test_convert_values_rejects_bad_colour_without_crashing(self):
        path = self.write("bad.json", {"color": "not-a-colour"})
        response = self.invoke("color.convert.values@1",
                               {"space": "oklch", "mapping": "oklch-chroma"}, path, "color")
        self.assertEqual(response["error"]["data"]["code"], "provider.failed")
        self.assertIn("not a valid color", response["error"]["message"])

    # ------------------------------------------------------------ accessibility.contrast

    def test_contrast_reports_ratio_and_wcag_passes(self):
        path = self.write("pair.json", {"foreground": "#1a1a1a", "background": "#fafafa"})
        ref = self.output("color.accessibility.contrast@1", {}, path, "colors", "report")
        report = self.read(ref)
        self.assertEqual(report["foreground"], "#1a1a1a")
        self.assertEqual(report["background"], "#fafafa")
        self.assertAlmostEqual(report["ratio"], 16.67, places=2)
        self.assertTrue(all(report["passes"].values()))
        self.assertEqual(ref["props"]["ratio"], report["ratio"])
        self.assertTrue(ref["props"]["aa_normal"])

    def test_contrast_flags_failed_thresholds(self):
        path = self.write("pair.json", {"foreground": "#767676", "background": "#ffffff"})
        report = self.read(self.output("color.accessibility.contrast@1", {}, path, "colors", "report"))
        self.assertAlmostEqual(report["ratio"], 4.54, places=2)
        self.assertTrue(report["passes"]["aa_normal"])
        self.assertTrue(report["passes"]["aa_large"])
        self.assertFalse(report["passes"]["aaa_normal"])
        self.assertTrue(report["passes"]["aaa_large"])

    def test_contrast_blends_foreground_against_background(self):
        path = self.write("pair.json", {"foreground": "#00000080", "background": "#fff"})
        report = self.read(self.output("color.accessibility.contrast@1", {}, path, "colors", "report"))
        self.assertEqual(report["ratio"], 4.0)
        self.assertFalse(report["passes"]["aa_normal"])

    def test_contrast_requires_two_colours(self):
        path = self.write("bad.json", {"foreground": "#000000"})
        response = self.invoke("color.accessibility.contrast@1", {}, path, "colors")
        self.assertEqual(response["error"]["data"]["code"], "provider.failed")
        self.assertIn("background", response["error"]["message"])

    # ------------------------------------------------------------ palette.harmony

    def test_harmony_triad(self):
        path = self.write("color.json", {"color": "#ff6600"})
        ref = self.output("color.palette.harmony@1",
                          {"harmony": "triad", "space": "oklch", "count": 5}, path, "color", "palette")
        self.assertEqual(ref["format"], "palette")
        self.assertTrue(ref["path"].endswith(".palette"))
        payload = self.read(ref)
        self.assertEqual(payload["count"], 3)
        self.assertEqual([c["hex"] for c in payload["colors"]], ["#ff6600", "#00bd7e", "#9188ff"])
        self.assertEqual(payload["colors"][0]["rgb"], [255, 102, 0])
        self.assertEqual(ref["props"]["harmony"], "triad")
        self.assertEqual(ref["props"]["colors"], ["#ff6600", "#00bd7e", "#9188ff"])

    def test_every_harmony_returns_expected_size(self):
        path = self.write("color.json", {"color": "#ff6600"})
        expected = {"complement": 2, "split": 3, "triad": 3, "square": 4,
                    "rectangle": 4, "analogous": 3, "mono": 5}
        for name, size in expected.items():
            with self.subTest(harmony=name):
                ref = self.output("color.palette.harmony@1",
                                  {"harmony": name, "space": "oklch", "count": 5},
                                  path, "color", "palette")
                payload = self.read(ref)
                self.assertEqual(payload["count"], size)
                self.assertEqual(len(payload["colors"]), size)
                for swatch in payload["colors"]:
                    self.assertRegex(swatch["hex"], r"^#[0-9a-f]{6}$")

    def test_harmony_mono_uses_count_and_space(self):
        path = self.write("color.json", {"color": "#ff6600"})
        ref = self.output("color.palette.harmony@1",
                          {"harmony": "mono", "space": "hsl", "count": 7}, path, "color", "palette")
        payload = self.read(ref)
        self.assertEqual(payload["count"], 7)
        self.assertEqual([c["hex"] for c in payload["colors"]],
                         ["#1f1814", "#472f1f", "#7a431f", "#b85614", "#ff6600", "#f19c63", "#f1cfb8"])

    # ------------------------------------------------------------ palette.scale

    def palette_file(self, colors):
        return self.write("in.palette", {"colors": colors, "count": len(colors)})

    def test_scale_interpolates_between_colors(self):
        path = self.palette_file([{"hex": "#ff6600"}, {"hex": "#0066ff"}])
        ref = self.output("color.palette.scale@1", {"steps": 5, "space": "oklch"}, path, "palette", "palette")
        self.assertEqual(ref["format"], "palette")
        payload = self.read(ref)
        self.assertEqual(payload["count"], 5)
        self.assertEqual([c["hex"] for c in payload["colors"]],
                         ["#ff6600", "#f7477a", "#d144c3", "#9151f5", "#0066ff"])
        self.assertEqual(ref["props"]["count"], 5)
        self.assertEqual(ref["props"]["space"], "oklch")

    def test_scale_accepts_three_colors_rgb_swatches_and_bare_strings(self):
        path = self.palette_file(["#ff0000", {"rgb": [0, 255, 0]}, "#0000ff"])
        ref = self.output("color.palette.scale@1", {"steps": 9, "space": "srgb"}, path, "palette", "palette")
        payload = self.read(ref)
        self.assertEqual(payload["count"], 9)
        self.assertEqual(payload["colors"][0]["hex"], "#ff0000")
        self.assertEqual(payload["colors"][-1]["hex"], "#0000ff")

    def test_scale_needs_at_least_two_colors(self):
        path = self.palette_file([{"hex": "#ff6600"}])
        response = self.invoke("color.palette.scale@1", {"steps": 5, "space": "oklch"}, path, "palette")
        self.assertEqual(response["error"]["data"]["code"], "provider.failed")
        self.assertIn("at least two", response["error"]["message"])

    # ------------------------------------------------------------ accessibility.simulate-cvd

    def cvd_palette(self):
        return self.write("in.palette", {
            "colors": [
                {"hex": "#ff6600", "rgb": [255, 102, 0], "share": 0.6},
                {"hex": "#0066ff", "rgb": [0, 102, 255], "share": 0.4},
            ], "count": 2})

    def test_simulate_cvd_transforms_palette_and_keeps_shares(self):
        path = self.cvd_palette()
        ref = self.output("color.accessibility.simulate-cvd@1",
                          {"condition": "deutan", "amount": 1.0, "method": "vienot"},
                          path, "palette", "palette")
        payload = self.read(ref)
        self.assertEqual(payload["count"], 2)
        self.assertEqual([c["hex"] for c in payload["colors"]], ["#a7a700", "#5656ff"])
        self.assertEqual([c["share"] for c in payload["colors"]], [0.6, 0.4])
        self.assertEqual(ref["props"]["condition"], "deutan")
        self.assertEqual(ref["props"]["colors"], ["#a7a700", "#5656ff"])

    def test_simulate_cvd_amount_zero_leaves_colours_unchanged(self):
        path = self.cvd_palette()
        ref = self.output("color.accessibility.simulate-cvd@1",
                          {"condition": "deutan", "amount": 0.0, "method": "vienot"},
                          path, "palette", "palette")
        payload = self.read(ref)
        self.assertEqual([c["hex"] for c in payload["colors"]], ["#ff6600", "#0066ff"])

    def test_simulate_cvd_conditions_and_methods_all_work(self):
        path = self.cvd_palette()
        results = {}
        for condition in ("protan", "deutan", "tritan"):
            for method in ("vienot", "brettel", "machado"):
                with self.subTest(condition=condition, method=method):
                    ref = self.output("color.accessibility.simulate-cvd@1",
                                      {"condition": condition, "amount": 1.0, "method": method},
                                      path, "palette", "palette")
                    payload = self.read(ref)
                    self.assertEqual(payload["count"], 2)
                    self.assertNotEqual([c["hex"] for c in payload["colors"]], ["#ff6600", "#0066ff"])
                    results[(condition, method)] = tuple(c["hex"] for c in payload["colors"])
        self.assertNotEqual(results[("protan", "vienot")], results[("deutan", "vienot")])
        self.assertNotEqual(results[("deutan", "vienot")], results[("deutan", "brettel")])


if __name__ == "__main__":
    unittest.main()
