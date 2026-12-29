"""Provider tests for Shapely SVG vector boolean adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
MARK_SVG = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")


class ShapelyBooleanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cw-shapely-")
        self.overlap_svg = os.path.join(self.tmp, "overlap.svg")
        with open(self.overlap_svg, "w", encoding="utf-8") as fh:
            fh.write(
                '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">'
                '<rect x="0" y="0" width="100" height="100" fill="#ff5500"/>'
                '<rect x="50" y="0" width="100" height="100" fill="#0055ff"/>'
                '</svg>'
            )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _call(self, path, other=None, **settings):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        inputs = {"vector": {"path": path, "format": "svg"}}
        if other:
            inputs["other"] = {"path": other, "format": "svg"}
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "vector.path.boolean@1",
                "inputs": inputs,
                "settings": settings,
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
        return json.loads(proc.stdout.splitlines()[0])

    def test_all_five_boolean_operations_match_exact_geometry_areas(self):
        expected = {
            "union": (15000.0, 1),
            "difference": (5000.0, 1),
            "intersection": (5000.0, 1),
            "exclusion": (10000.0, 1),
            "division": (10000.0, 2),
        }
        for op, (area, path_count) in expected.items():
            with self.subTest(op=op):
                resp = self._call(self.overlap_svg, operation=op)
                self.assertIn("result", resp)
                out = resp["result"]["outputs"]["vector"]
                self.assertEqual(out["props"]["operation"], op)
                self.assertEqual(out["props"]["output_paths"], path_count)
                self.assertAlmostEqual(out["props"]["area"], area, delta=1.0)
                root = ET.parse(out["path"]).getroot()
                self.assertEqual(root.attrib.get("viewBox"), "0 0 200 200")

    def test_handles_transforms_curves_circles_and_ignores_defs(self):
        svg_path = os.path.join(self.tmp, "complex.svg")
        with open(svg_path, "w", encoding="utf-8") as fh:
            fh.write(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300">'
                '<defs><rect x="0" y="0" width="999" height="999"/></defs>'
                '<g transform="translate(50 50)">'
                '<circle cx="50" cy="50" r="40" fill="#22aa66"/>'
                '<path d="M 50 10 C 90 10 90 90 50 90 L 110 90 L 110 10 Z" fill="#114488"/>'
                '</g>'
                '</svg>'
            )
        resp = self._call(svg_path, operation="union", tolerance=0.25)
        self.assertIn("result", resp)
        props = resp["result"]["outputs"]["vector"]["props"]
        self.assertEqual(props["input_shapes"], 2)
        self.assertGreater(props["area"], 5000.0)

    def test_conformance_fixture_and_determinism(self):
        r1 = self._call(MARK_SVG, operation="union")
        r2 = self._call(MARK_SVG, operation="union")
        self.assertIn("result", r1)
        p1 = r1["result"]["outputs"]["vector"]["path"]
        p2 = r2["result"]["outputs"]["vector"]["path"]
        with open(p1, "rb") as f1, open(p2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_rejects_empty_svg_and_invalid_settings(self):
        empty_svg = os.path.join(self.tmp, "empty.svg")
        with open(empty_svg, "w", encoding="utf-8") as fh:
            fh.write('<svg xmlns="http://www.w3.org/2000/svg"></svg>')
        self.assertIn("error", self._call(empty_svg))
        self.assertIn("error", self._call(self.overlap_svg, operation="xor"))
        self.assertIn("error", self._call(self.overlap_svg, tolerance=0.001))
        self.assertIn("error", self._call(self.overlap_svg, precision=9))

    def _nested_svg(self, fill_rule):
        path = os.path.join(self.tmp, f"nested-{fill_rule}.svg")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
                f'<path fill="#000000" fill-rule="{fill_rule}" '
                'd="M 0 0 H 100 V 100 H 0 Z M 25 25 H 75 V 75 H 25 Z"/>'
                "</svg>"
            )
        return path

    def test_nonzero_and_evenodd_nested_rings_keep_their_filled_area(self):
        nonzero = self._call(self._nested_svg("nonzero"), operation="union")
        evenodd = self._call(self._nested_svg("evenodd"), operation="union")
        self.assertIn("result", nonzero)
        self.assertIn("result", evenodd)
        self.assertAlmostEqual(nonzero["result"]["outputs"]["vector"]["props"]["area"], 10000.0, delta=1.0)
        self.assertAlmostEqual(evenodd["result"]["outputs"]["vector"]["props"]["area"], 7500.0, delta=1.0)

    def test_second_drawing_and_subtract_alias_match_two_input_contract(self):
        first = os.path.join(self.tmp, "first.svg")
        second = os.path.join(self.tmp, "second.svg")
        with open(first, "w", encoding="utf-8") as fh:
            fh.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><rect width="100" height="100"/></svg>')
        with open(second, "w", encoding="utf-8") as fh:
            fh.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><rect x="50" width="100" height="100"/></svg>')
        resp = self._call(first, other=second, operation="subtract")
        self.assertIn("result", resp)
        self.assertAlmostEqual(resp["result"]["outputs"]["vector"]["props"]["area"], 5000.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
