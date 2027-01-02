"""Provider tests: run inside the provider's own environment, against the protocol only.

    .cw/envs/coloraide/bin/python -I providers/coloraide/tests/test_adapter.py
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_palettes import PaletteTests  # noqa: E402,F401
from test_palette_title import PaletteTitleTests  # noqa: E402,F401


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

    def test_css_follows_the_gamut_mapping(self):
        path = self.write("color.json", {"color": "oklch(70% 0.4 150)"})
        for mapping, green in (("clip", "213.86"), ("oklch-chroma", "193.")):
            with self.subTest(mapping=mapping):
                out = self.output("color.convert.values@1", {"space": "srgb", "mapping": mapping},
                                  path, "color", "converted")
                self.assertIn(f"rgb(0 {green}", self.read(out)["css"])

    def test_describe_lists_bindings(self):
        result = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(result["provider"], "coloraide")
        self.assertEqual(result["upstream_version"], "8.17.2")
        for binding in ("color.convert.values@1", "color.accessibility.contrast@1",
                        "color.accessibility.simulate-cvd@1", "color.palette.harmony@1",
                        "color.palette.scale@1", "color.palette.swatches@1", "color.palette.export-tokens@1"):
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

    def test_json_with_a_byte_order_mark_is_read(self):
        path = os.path.join(self.dir, "marked.json")
        with open(path, "w", encoding="utf-8-sig") as f:
            json.dump({"foreground": "#000000", "background": "#ffffff"}, f)
        ref = self.output("color.accessibility.contrast@1", {}, path, "colors", "report")
        self.assertEqual(self.read(ref)["ratio"], 21)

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
                         ["#1f1814", "#472f1f", "#7a431f", "#b85614", "#ff6600", "#ff9955", "#ffccaa"])

    def mono(self, color, space, count=5):
        path = self.write("color.json", {"color": color})
        ref = self.output("color.palette.harmony@1", {"harmony": "mono", "space": space, "count": count},
                          path, "color", "palette")
        return self.read(ref)["colors"]

    def test_a_grey_has_only_greys_beside_it(self):
        # In HSL the tints of a grey came out pink, and in HSV and HWB one channel of a grey could round apart.
        for space in ("oklch", "lch", "hsl", "hsv", "hwb"):
            for color in ("#808080", "#000000", "#ffffff", "#d3d3d3", "rgb(128 128 128 / 0.5)"):
                with self.subTest(space=space, color=color):
                    swatches = self.mono(color, space)
                    self.assertEqual([swatch["hex"] for swatch in swatches if len(set(swatch["rgb"])) > 1], [])
                    levels = [swatch["rgb"][0] for swatch in swatches]
                    self.assertEqual(levels, sorted(set(levels)))           # five greys, from dark to light
                    self.assertEqual((len(levels), levels[0]), (5, 0))
        self.assertEqual([swatch["hex"] for swatch in self.mono("#808080", "hsl", 7)],
                         ["#000000", "#2b2b2b", "#555555", "#808080", "#aaaaaa", "#d5d5d5", "#ffffff"])
        self.assertEqual([swatch["hex"] for swatch in self.mono("000", "hsl")],
                         ["#000000", "#404040", "#7f7f7f", "#bfbfbf", "#ffffff"])
        self.assertEqual([swatch.get("alpha") for swatch in self.mono("rgb(128 128 128 / 0.5)", "hsl", 3)], [0.5] * 3)

    def test_an_hsl_tint_is_its_colour_mixed_with_white(self):
        # The tints drifted towards a saturation of one half: a pale or nearly grey colour got strong tints.
        for color, own in (("#3366cc", [51, 102, 204]), ("#ff6600", [255, 102, 0]), ("#7f8080", [127, 128, 128]),
                           ("#d8e4f0", [216, 228, 240]), ("#e8e0d0", [232, 224, 208])):
            swatches = self.mono(color, "hsl", 7)
            at = [swatch["hex"] for swatch in swatches].index(color)
            self.assertLess(at, 6, color)
            for tint in swatches[at + 1:]:
                with self.subTest(color=color, tint=tint["hex"]):
                    left = [255 - value for value in tint["rgb"]]           # how far each channel is from white
                    share = max(left) / max(255 - value for value in own)
                    self.assertTrue(0 < share < 1, share)
                    for still, was in zip(left, own):
                        self.assertAlmostEqual(still, share * (255 - was), delta=1.01)
        self.assertEqual([swatch["hex"] for swatch in self.mono("#3366cc", "hsl")],
                         ["#222833", "#334a77", "#3366cc", "#7799dd", "#bbccee"])
        # The other spaces had no such fault and give what they gave.
        self.assertEqual([swatch["hex"] for swatch in self.mono("#3366cc", "oklch")],
                         ["#040f29", "#193875", "#3366cc", "#759ae0", "#b8cdf1"])
        self.assertEqual([swatch["hex"] for swatch in self.mono("#3366cc", "hsv")],
                         ["#333944", "#445b88", "#3366cc", "#6e93dd", "#b2c6ee"])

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

    def swatches(self, colors, columns=6, size=200):
        ref = self.output("color.palette.swatches@1", {"columns": columns, "size": size},
                          self.palette_file(colors), "palette", "vector")
        self.assertEqual(ref["format"], "svg")
        svg = ET.parse(ref["path"]).getroot()
        self.assertEqual(svg.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertEqual(int(svg.get("width")), ref["props"]["width"])
        self.assertEqual(int(svg.get("height")), ref["props"]["height"])
        tiles = svg.findall("{*}g")
        self.assertEqual(len(tiles), len(colors))
        return ref["props"], tiles

    def test_swatches_wrap_in_order_and_map_colours_to_srgb(self):
        colors = ["#fff", {"rgb": [0, 102, 255]}, {"hex": "#123"}, "hsl(120 100% 50%)",
                  "color(display-p3 1 0 0)"]
        props, tiles = self.swatches(colors, columns=3, size=240)
        self.assertEqual(props, {"width": 720, "height": 480, "count": 5, "columns": 3, "rows": 2})
        self.assertIn("translate(0 240)", tiles[3].get("transform"))
        expected = ["#ffffff", "#0066ff", "#112233", "#00ff00", "#ff0b0c"]
        self.assertEqual([t.find("{*}rect").get("fill") for t in tiles], expected)
        for tile, code in zip(tiles, expected):
            self.assertIn(code.upper(), [t.text for t in tile.findall("{*}text")])

    def test_swatches_choose_text_contrast_against_the_visible_colour(self):
        props, tiles = self.swatches(["white", "#000", {"hex": "#000", "alpha": 0.2}])
        self.assertEqual((props["width"], props["height"]), (600, 200))
        self.assertEqual([t.get("fill") for t in tiles], ["#000000", "#ffffff", "#000000"])
        self.assertEqual(float(tiles[2].find("{*}rect").get("fill-opacity")), 0.2)
        self.assertIn("#00000033", [t.text for t in tiles[2].findall("{*}text")])

    def test_single_swatch_shows_coverage_without_inserting_input_markup(self):
        props, tiles = self.swatches([{"hex": "#abc", "name": "<script>bad()</script>", "share": 0.375}])
        self.assertEqual((props["width"], props["height"]), (200, 200))
        self.assertIn("37.5%", [t.text for t in tiles[0].findall("{*}text")])
        self.assertNotIn("script", ET.tostring(tiles[0], encoding="unicode"))

    def test_swatches_ignore_boolean_coverage(self):
        _, tiles = self.swatches([{"hex": "#abc", "share": True}])
        self.assertNotIn("%", "".join(tiles[0].itertext()))

    def test_swatches_reject_empty_and_malformed_palettes(self):
        for colors in ([], ["not-a-colour"], [{"rgb": [1, 2]}], [{"rgb": [True, 0, 0]}],
                       [{"rgb": ["Infinity", "NaN", "-Infinity"]}], [{"hex": "#123", "alpha": "NaN"}],
                       [{"hex": "#123", "alpha": False}]):
            with self.subTest(colors=colors):
                response = self.invoke("color.palette.swatches@1", {"columns": 2, "size": 200},
                                       self.palette_file(colors), "palette")
                self.assertEqual(response["error"]["data"]["code"], "provider.failed")

    def test_tokens_preserve_order_duplicates_names_and_alpha(self):
        path = self.palette_file([{"hex": "#f60", "name": "Sunset"}, {"rgb": [255, 102, 0], "alpha": 0.25},
                                  "#ff660080", "hsl(120 100% 50%)"])
        ref = self.output("color.palette.export-tokens@1", {"prefix": "brand"}, path, "palette", "tokens")
        self.assertEqual(ref["format"], "json")
        self.assertEqual(ref["props"]["count"], 4)
        tokens = self.read(ref)
        self.assertEqual(list(tokens), ["brand-1", "brand-2", "brand-3", "brand-4"])
        self.assertEqual(tokens["brand-1"], {"$type": "color", "$description": "Sunset",
                                             "$value": {"colorSpace": "srgb", "components": [1, 0.4, 0],
                                                        "alpha": 1, "hex": "#ff6600"}})
        self.assertNotIn("$description", tokens["brand-2"])
        self.assertEqual(tokens["brand-2"]["$value"]["alpha"], 0.25)
        self.assertAlmostEqual(tokens["brand-3"]["$value"]["alpha"], 128 / 255)
        self.assertEqual(tokens["brand-4"]["$value"]["hex"], "#00ff00")

    def test_tokens_match_swatch_card_after_gamut_mapping(self):
        colors = ["color(display-p3 1 0 0)", "oklch(65% 0.15 240)", "#123"]
        _, tiles = self.swatches(colors)
        ref = self.output("color.palette.export-tokens@1", {"prefix": "color"},
                          self.palette_file(colors), "palette", "tokens")
        for tile, token in zip(tiles, self.read(ref).values()):
            value = token["$value"]
            self.assertEqual(value["hex"], tile.find("{*}rect").get("fill"))
            self.assertTrue(all(0 <= channel <= 1 for channel in value["components"]))

    def test_tokens_reject_reserved_names_and_empty_palettes(self):
        for prefix, colors in [("", ["red"]), ("$type", ["red"]), ("a.b", ["red"]),
                               ("{ref}", ["red"]), ("accent", [])]:
            with self.subTest(prefix=prefix):
                response = self.invoke("color.palette.export-tokens@1", {"prefix": prefix},
                                       self.palette_file(colors), "palette")
                self.assertEqual(response["error"]["data"]["code"], "provider.failed")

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


    def test_reads_a_gimp_palette(self):
        path = os.path.join(self.dir, "brand.gpl")
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write("GIMP Palette\nName: Brand\nColumns: 2\n# made by hand\n255 102   0\tDeep Orange\n  0 102 255\n")
        payload = self.read(self.output("color.accessibility.simulate-cvd@1",
                                        {"condition": "protan", "amount": 0.0, "method": "brettel"},
                                        path, "palette", "palette"))
        self.assertEqual([c["hex"] for c in payload["colors"]], ["#ff6600", "#0066ff"])

    def test_palettes_saved_by_windows_programs(self):
        gimp = "GIMP Palette\nName: Marque\n255 102   0\tOrang\u00e9\n"
        for encoding in ("utf-16", "cp1252"):
            for name, text in (("brand.gpl", gimp), ("brand.json", '{"colors": [{"hex": "#ff6600", "name": "Orang\u00e9"}]}')):
                with self.subTest(encoding=encoding, name=name):
                    path = os.path.join(self.dir, name)
                    with open(path, "w", encoding=encoding) as f:
                        f.write(text)
                    tokens = self.read(self.output("color.palette.export-tokens@1", {"prefix": "color"}, path, "palette", "tokens"))
                    self.assertEqual(tokens["color-1"]["$description"], "Orang\u00e9")
                    self.assertEqual(tokens["color-1"]["$value"]["hex"], "#ff6600")

    def test_contrast_needs_a_solid_background(self):
        for background in ("transparent", "#ffffff80"):
            error = self.invoke("color.accessibility.contrast@1", {},
                                self.write("pair.json", {"foreground": "#000", "background": background}), "colors")["error"]
            self.assertIn("see-through", error["message"])

    def test_contrast_is_never_rounded_up_to_a_pass(self):
        ref = self.output("color.accessibility.contrast@1", {},
                          self.write("pair.json", {"foreground": "#0078D7", "background": "white"}), "colors", "report")
        report = self.read(ref)
        self.assertFalse(report["passes"]["aa_normal"])
        self.assertLess(report["ratio"], 4.5)

    def test_accepts_colours_as_people_paste_them(self):
        for text in ("FF6600", " #ff6600 ", "f60"):
            with self.subTest(text=text):
                ref = self.output("color.convert.values@1", {"space": "srgb", "mapping": "clip"},
                                  self.write("color.json", {"color": text}), "color", "converted")
                self.assertEqual(self.read(ref)["hex"], "#ff6600")

    def readable(self, colors, **settings):
        path = self.write("brand.json", {"colors": colors})
        settings = {"background": "#ffffff", "level": "text", **settings}
        reply = self.invoke("color.accessibility.fix-contrast@1", settings, path, "palette")
        if "error" in reply:
            return reply["error"]["message"], None
        files = reply["result"]["outputs"]
        with open(files["palette"]["path"], encoding="utf-8") as p, open(files["report"]["path"], encoding="utf-8") as r:
            return json.load(p)["colors"], json.load(r)

    def test_fix_contrast_makes_every_colour_readable_and_keeps_its_hue(self):
        brand = ["#ff6600", "#ffd400", "#2ec4b6", "#8a2be2", "#e0e0e0"]
        for background, level, wanted in (("#ffffff", "text", 4.5), ("#ffffff", "large-text", 3), ("#101820", "strict", 7),
                                          ("#5a5a5a", "text", 4.5)):
            with self.subTest(background=background, level=level):
                fixed, report = self.readable(brand, background=background, level=level)
                back = adapter.Color(background)
                self.assertEqual((len(fixed), report["wanted_ratio"]), (5, wanted))
                for old, new, row in zip(brand, fixed, report["colors"]):
                    new, old = adapter.Color(new["hex"]), adapter.Color(old)
                    self.assertGreaterEqual(new.contrast(back), wanted)
                    self.assertEqual(row["changed"], old.contrast(back) < wanted)
                    if not row["changed"]:
                        self.assertEqual(new.to_string(hex=True), old.to_string(hex=True))
                    elif min(new.convert("oklch")["chroma"], old.convert("oklch")["chroma"]) > 0.04:
                        turn = abs(new.convert("oklch")["hue"] - old.convert("oklch")["hue"])
                        self.assertLess(min(turn, 360 - turn), 6)

    def test_fix_contrast_changes_no_more_than_needed(self):
        fixed, report = self.readable(["#ff6600"])
        ratio = adapter.Color(fixed[0]["hex"]).contrast(adapter.Color("white"))
        self.assertTrue(4.5 <= ratio < 4.6, ratio)
        self.assertLess(report["colors"][0]["ratio_before"], 3)
        # On a middle gray both ways lead somewhere: a light colour gets lighter instead of black.
        fixed, _ = self.readable(["#f0c8a0"], background="#6a6a6a")
        self.assertGreater(adapter.Color(fixed[0]["hex"]).luminance(), 0.6)

    def test_fix_contrast_keeps_names_and_refuses_what_cannot_work(self):
        fixed, report = self.readable([{"hex": "#ffd400", "name": "Sun", "share": 0.4}, {"hex": "#111111", "name": "Ink"}])
        self.assertEqual([(color["name"], color.get("share")) for color in fixed], [("Sun", 0.4), ("Ink", None)])
        self.assertEqual([row["name"] for row in report["colors"]], ["Sun", "Ink"])
        self.assertEqual(report["changed"], 1)
        self.assertIn("at most", self.readable(["#ff6600"], background="#808080", level="strict")[0])
        self.assertIn("see-through", self.readable(["#ff6600"], background="#ffffff80")[0])

    def test_fix_contrast_judges_a_see_through_colour_as_it_looks(self):
        fixed, report = self.readable(["#00000040", "#000000e0"])
        self.assertEqual(report["colors"][0]["before"], "#bfbfbf")
        self.assertNotIn("alpha", fixed[0])
        self.assertEqual((fixed[1]["hex"], report["colors"][1]["changed"]), ("#000000", False))
        self.assertAlmostEqual(fixed[1]["alpha"], 224 / 255, places=6)
        kept = report["colors"][1]
        self.assertEqual(kept["before"], kept["after"])
        self.assertEqual(kept["ratio_before"], kept["ratio_after"])

    def test_fix_contrast_agrees_with_the_checker_for_translucent_text(self):
        # Rounding the blend to a solid hex code first puts these on the wrong side of the threshold.
        for ink, paper, level, flag in (("#0053cccc", "white", "text", "aa_normal"),
                                        ("#00dd9999", "black", "text", "aa_normal"),
                                        ("rgb(0 0 0 / 65%)", "white", "strict", "aaa_normal")):
            with self.subTest(ink=ink, paper=paper):
                def measure(foreground):
                    pair = self.write("pair.json", {"foreground": foreground, "background": paper})
                    return self.read(self.output("color.accessibility.contrast@1", {}, pair, "colors", "report"))

                before = measure(ink)
                self.assertFalse(before["passes"][flag])
                fixed, report = self.readable([ink], background=paper, level=level)
                row = report["colors"][0]
                self.assertEqual(row["ratio_before"], before["ratio"])
                self.assertTrue(row["changed"])
                self.assertNotIn("alpha", fixed[0])
                after = measure(fixed[0]["hex"])
                self.assertTrue(after["passes"][flag])
                self.assertEqual(row["ratio_after"], after["ratio"])

    def test_fix_contrast_keeps_passing_text_even_if_its_hex_preview_fails(self):
        fixed, report = self.readable([{"hex": "#000000", "alpha": 0.535}])
        row = report["colors"][0]
        self.assertFalse(row["changed"])
        self.assertEqual((fixed[0]["hex"], fixed[0]["alpha"]), ("#000000", 0.535))
        self.assertEqual((row["ratio_before"], row["ratio_after"]), (4.5, 4.5))

    def grid(self, colors, **settings):
        path = self.write("brand.json", {"colors": colors})
        reply = self.invoke("color.accessibility.contrast-grid@1", settings, path, "palette")
        if "error" in reply:
            return reply["error"]["message"], None
        files = reply["result"]["outputs"]
        return ET.parse(files["vector"]["path"]).getroot(), self.read(files["report"])

    def test_contrast_grid_judges_every_pair_both_ways(self):
        svg, report = self.grid([{"hex": "#0b3954", "name": "Navy"}, "#ff6663", "#767676", "#777777"])
        self.assertEqual([color["hex"] for color in report["colors"]],
                         ["#0b3954", "#ff6663", "#767676", "#777777", "#ffffff", "#000000"])
        self.assertEqual(len(report["pairs"]), 6 * 5)
        found = {(pair["text"], pair["background"]): pair for pair in report["pairs"]}
        # The two grays on either side of the limit for text on white.
        self.assertEqual([found[gray, "#ffffff"]["use"] for gray in ("#767676", "#777777")], ["text", "large-text"])
        self.assertEqual(found["#777777", "#ffffff"]["ratio"], 4.47)
        self.assertEqual((found["#000000", "#ffffff"]["ratio"], found["#000000", "#ffffff"]["use"]), (21, "strict"))
        for (front, back), pair in found.items():
            self.assertEqual(pair["ratio"], found[back, front]["ratio"])
        self.assertEqual({row["background"]: row["text"] for row in report["best_text"]}["#0b3954"], "#ffffff")
        tiles = [group for group in svg.iter("{http://www.w3.org/2000/svg}g")]
        self.assertEqual(len(tiles), 30)
        self.assertIn("Navy", [text.text for text in svg.iter("{http://www.w3.org/2000/svg}text")])

    def test_contrast_grid_blends_see_through_text_with_each_background(self):
        svg, report = self.grid(["#ffffff1a", "#000000"])
        found = {(pair["text"], pair["background"]): pair for pair in report["pairs"]}
        faint = found["#ffffff1a", "#000000"]
        self.assertEqual((faint["ratio"], faint["use"]), (1.2, "none"))
        self.assertEqual(found["#ffffff1a", "#ffffff"]["ratio"], 1.0)
        tile = next(group for group in svg.iter("{http://www.w3.org/2000/svg}g") if group.get("id") == "pair-1-2")
        self.assertEqual((tile[1].get("fill"), tile[0].get("fill")), ("#1a1a1a", "#000000"))

    def test_contrast_verdict_does_not_depend_on_which_duplicate_came_first(self):
        # Both swatches round to the same eight-bit alpha. Using the original
        # fraction for blending would put the two scores on opposite sides of 4.5.
        fractional = {"hex": "#000000", "alpha": 136.5 / 255}
        for palette in ([fractional, "#00000088"], ["#00000088", fractional]):
            with self.subTest(palette=palette):
                _, report = self.grid(palette + [{"hex": "#000000", "alpha": 0.999}, "#000000"])
                pair = next(p for p in report["pairs"]
                            if p["text"] == "#00000088" and p["background"] == "#ffffff")
                self.assertEqual((pair["ratio"], pair["use"]), (4.47, "large-text"))
                self.assertEqual([color["hex"] for color in report["colors"]], ["#00000088", "#000000", "#ffffff"])

    def test_contrast_grid_grades_the_rounded_colours_drawn_in_the_tile(self):
        svg, report = self.grid(["#444444ba", "#777777"])
        pairs = {(pair["text"], pair["background"]): pair for pair in report["pairs"]}
        # The blend on white is just above 4.5 before it is painted as #777777.
        for code in ("#444444ba", "#777777"):
            pair = pairs[code, "#ffffff"]
            self.assertEqual((pair["ratio"], pair["use"]), (4.47, "large-text"))
        tile = next(group for group in svg.iter("{http://www.w3.org/2000/svg}g") if group.get("id") == "pair-1-3")
        self.assertEqual((tile[1].get("fill"), tile[0].get("fill")), ("#777777", "#ffffff"))

    def test_contrast_grid_samples_use_the_right_colours(self):
        svg, _ = self.grid(["#123456", "#fedcba"], add_black_and_white=False)
        legend = [node for node in svg if node.tag.endswith("text") and float(node.get("y")) > 288]
        self.assertEqual(len({node.get("y") for node in legend}), 2)
        tile = next(group for group in svg.iter("{http://www.w3.org/2000/svg}g") if group.get("id") == "pair-1-2")
        self.assertEqual((tile[1].get("fill"), tile[0].get("fill")), ("#123456", "#fedcba"))      # row is text, column behind
        self.assertGreater(float(tile[0].get("x")), 190 + 96)

    def test_contrast_grid_with_doubles_see_through_and_too_many_colours(self):
        _, report = self.grid(["#fff", "#FFFFFF", "#000000", "#00000080"])
        self.assertEqual([color["hex"] for color in report["colors"]], ["#ffffff", "#000000", "#00000080"])
        self.assertIn("2 to 40", self.grid(["#123456"], add_black_and_white=False)[0])
        self.assertIn("this palette has 41", self.grid([f"#0000{n:02x}" for n in range(1, 40)])[0])
        svg, _ = self.grid([{"hex": "#123456", "name": "A <very> long & unusual name for one colour"}])
        self.assertIn("A <very> long & unu\u2026", [text.text for text in svg.iter("{http://www.w3.org/2000/svg}text")])


class Patterns(unittest.TestCase):
    STYLES = ("dots", "blobs", "stripes", "waves", "triangles", "hexagons")
    DEFAULTS = {"style": "triangles", "seed": 1, "size": 512, "cells": 8, "shade": 0.06,
                "background": "palette", "repeat": 1}
    SVG = "{http://www.w3.org/2000/svg}"

    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def make(self, colors=("#112233", "#ff6600", "#0066ff"), **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        source = os.path.join(out, "in.palette")
        with open(source, "w", encoding="utf-8") as f:
            json.dump({"colors": list(colors)}, f)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "color.generate.pattern@1", "settings": {**self.DEFAULTS, **settings},
            "inputs": {"palette": {"path": source}}, "output_dir": out}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, check=True)
        reply = json.loads(done.stdout)
        if "error" in reply:
            return reply["error"]
        with open(reply["result"]["outputs"]["vector"]["path"], "rb") as f:
            return f.read()

    def shapes(self, data):
        return [e for e in ET.fromstring(data).iter() if e.tag in (self.SVG + "path", self.SVG + "circle")]

    def test_the_same_seed_gives_the_same_file_and_another_seed_does_not(self):
        for style in self.STYLES:
            with self.subTest(style):
                self.assertEqual(self.make(style=style, seed=7), self.make(style=style, seed=7))
                self.assertNotEqual(self.make(style=style, seed=7), self.make(style=style, seed=8))

    def test_every_style_is_seamless_at_every_density(self):
        for style in self.STYLES:
            for cells in (2, 3, 9, 32):
                with self.subTest(style=style, cells=cells):
                    shapes, _ = adapter._pattern_layout(style, 3, 512, cells)
                    height = adapter._pattern_height(style, 512, cells)
                    drawn = [c for shape in shapes for c in adapter._pattern_wrap(shape, 512, 1, height)]
                    corners = {tuple(round(v, 3) for v in adapter._pattern_bounds(c)) for c in drawn}
                    # whatever shows at one edge must also arrive from the opposite side
                    for copy in drawn:
                        for dx, dy in ((512, 0), (-512, 0), (0, height), (0, -height)):
                            left, top, right, bottom = adapter._pattern_bounds(adapter._pattern_shifted(copy, dx, dy))
                            if right > 0.01 and bottom > 0.01 and left < 511.99 and top < height - 0.01:
                                self.assertIn(tuple(round(v, 3) for v in (left, top, right, bottom)), corners)

    def test_only_palette_colours_are_used_when_shade_is_off(self):
        for style in self.STYLES:
            with self.subTest(style):
                data = self.make(style=style, shade=0)
                self.assertLessEqual({e.get("fill") for e in self.shapes(data)}, {"#112233", "#ff6600", "#0066ff"})

    def test_bands_that_touch_never_share_a_colour(self):
        for style in ("stripes", "waves"):
            for seed in range(8):
                fills = []
                for e in self.shapes(self.make(style=style, seed=seed, shade=0, cells=7)):
                    if not fills or fills[-1] != e.get("fill"):
                        fills.append(e.get("fill"))
                self.assertGreaterEqual(len(fills), 7, (style, seed))

    def test_one_colour_still_shows_a_pattern(self):
        data = self.make(colors=["#336699"], style="dots", shade=0)
        self.assertNotIn("#336699", {e.get("fill") for e in self.shapes(data)})

    def test_one_colour_has_contrast_in_every_tiled_style(self):
        for style in ("stripes", "waves", "triangles", "hexagons"):
            with self.subTest(style=style):
                shapes = self.shapes(self.make(colors=["#336699"], style=style, shade=0))
                self.assertGreater(len({e.get("fill") for e in shapes}), 1)

    def test_transparency_background_and_repeat(self):
        data = self.make(colors=["#00000000", "#ff000080"], style="dots", shade=0)
        self.assertEqual({e.get("fill-opacity") for e in self.shapes(data)}, {"0.502"})
        self.assertIsNone(ET.fromstring(self.make(style="dots", background="none")).find(f".//{self.SVG}rect"))
        root = ET.fromstring(self.make(repeat=3, size=100))
        self.assertEqual(root.get("width"), "300")
        self.assertGreater(len(self.shapes(self.make(repeat=3))), 6 * len(self.shapes(self.make())))

    def test_hexagons_stay_regular(self):
        for cells in (2, 3, 8, 32):
            with self.subTest(cells=cells):
                shape = adapter._pattern_layout("hexagons", 1, 512, cells)[0][0][1]
                sides = [math.dist(shape[i - 1], shape[i]) for i in range(6)]
                # the height is a whole number of pixels, which is the only unevenness left
                self.assertLess(max(sides) - min(sides), 0.5)

    def test_nothing_reaches_past_the_picture(self):
        for style in self.STYLES:
            with self.subTest(style):
                height = adapter._pattern_height(style, 512, 8)
                for shape in adapter._pattern_layout(style, 1, 512, 8)[0]:
                    for copy in adapter._pattern_wrap(shape, 512, 1, height):
                        cut = adapter._pattern_clip(copy, 512, height)
                        if cut:
                            left, top, right, bottom = adapter._pattern_bounds(cut)
                            # curves wholly inside keep their generous bounds
                            self.assertTrue(left > -0.01 and top > -0.01 and right < 512.01 and bottom < height + 0.01)

    def test_a_bad_palette_says_so(self):
        self.assertEqual(self.make(colors=[])["data"]["code"], "provider.failed")


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_dark_mode import DarkModePaletteTests  # noqa: E402, F401

if __name__ == "__main__":
    unittest.main()
