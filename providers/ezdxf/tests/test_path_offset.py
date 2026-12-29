"""Tests for vector.path.offset in the ezdxf provider."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SVG_NS = "{http://www.w3.org/2000/svg}"


class PathOffsetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, svg_body, settings):
        svg_path = os.path.join(self.tmp, "in.svg")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(
                '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
                f"{svg_body}</svg>"
            )
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "vector.path.offset@1",
                "settings": settings,
                "inputs": {"vector": {"path": svg_path, "format": "svg"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_positive_outset_increases_area_and_supports_joins(self):
        # 20x20 square = area 400. Outset by 5 with miter -> 30x30 = area 900.
        resp = self.invoke('<rect x="40" y="40" width="20" height="20" fill="#2563eb"/>', {
            "distance": 5.0,
            "join": "miter",
            "miter_limit": 4.0,
        })
        out = resp["result"]["outputs"]["vector"]
        self.assertAlmostEqual(out["props"]["input_area"], 400.0, delta=2.0)
        self.assertAlmostEqual(out["props"]["output_area"], 900.0, delta=5.0)
        root = ET.parse(out["path"]).getroot()
        paths = root.findall(f".//{SVG_NS}path")
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0].get("fill"), "#2563eb")

    def test_negative_inset_shrinks_area(self):
        # 40x40 square = area 1600. Inset by -5 -> 30x30 = area 900.
        resp = self.invoke('<rect x="30" y="30" width="40" height="40" fill="#111111"/>', {
            "distance": -5.0,
            "join": "miter",
        })
        out = resp["result"]["outputs"]["vector"]
        self.assertAlmostEqual(out["props"]["input_area"], 1600.0, delta=2.0)
        self.assertAlmostEqual(out["props"]["output_area"], 900.0, delta=5.0)

    def test_holes_follow_the_fill_rule(self):
        # A 40x40 square with a 20x20 inner square. Outset by 2: 44x44 minus 16x16 = 1680 when the inner one is a hole.
        outer, against, along = "M20 20H60V60H20Z", "M30 30V50H50V30Z", "M30 30H50V50H30Z"
        for rule, inner, before, after in (
            ("nonzero", against, 1200.0, 1680.0),
            ("nonzero", along, 1600.0, 1936.0),
            ("evenodd", against, 1200.0, 1680.0),
            ("evenodd", along, 1200.0, 1680.0),
        ):
            with self.subTest(rule=rule, inner=inner):
                resp = self.invoke(f'<path fill-rule="{rule}" d="{outer}{inner}"/>', {"distance": 2.0, "join": "miter"})
                props = resp["result"]["outputs"]["vector"]["props"]
                self.assertAlmostEqual(props["input_area"], before, delta=1.0)
                self.assertAlmostEqual(props["output_area"], after, delta=1.0)

    def test_merge_and_keep_original(self):
        body = (
            '<rect x="20" y="35" width="25" height="30" fill="#e11d48"/>'
            '<rect x="50" y="35" width="25" height="30" fill="#0ea5e9"/>'
        )
        resp = self.invoke(body, {
            "distance": 6.0,
            "join": "round",
            "merge": True,
            "keep_original": True,
        })
        out = resp["result"]["outputs"]["vector"]
        self.assertEqual(out["props"]["input_shapes"], 2)
        self.assertEqual(out["props"]["output_shapes"], 1)
        root = ET.parse(out["path"]).getroot()
        groups = {g.get("id"): g for g in root.findall(f"{SVG_NS}g")}
        self.assertIn("offset-paths", groups)
        self.assertIn("original-paths", groups)
        self.assertEqual(len(groups["original-paths"].findall(f"{SVG_NS}path")), 2)

    def test_expand_viewbox_on_overflow(self):
        resp = self.invoke('<rect x="0" y="0" width="100" height="100" fill="#000000"/>', {
            "distance": 10.0,
            "join": "bevel",
            "expand_viewbox": True,
        })
        out = resp["result"]["outputs"]["vector"]
        self.assertGreater(out["props"]["width"], 115.0)
        self.assertGreater(out["props"]["height"], 115.0)

    def test_complete_erosion_returns_clear_error(self):
        resp = self.invoke('<rect x="45" y="45" width="10" height="10" fill="#000000"/>', {
            "distance": -20.0,
        })
        self.assertIn("error", resp)
        self.assertIn("eroded", resp["error"]["message"])


if __name__ == "__main__":
    unittest.main()
