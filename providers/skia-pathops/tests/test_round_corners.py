"""Tests for vector.path.round-corners."""
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import resvg_py
from PIL import Image

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import round_corners  # noqa: E402

ADAPTER = os.path.join(SRC, "adapter.py")
S = "{http://www.w3.org/2000/svg}"


def rounded(d, radius=2, least=5, chamfer=False):
    return round_corners.round_path(d, radius, math.radians(least), chamfer)


class PathTests(unittest.TestCase):
    def test_square_corner(self):
        self.assertEqual(rounded("M0 0H10V10H0Z"), ("M2 0L8 0A2 2 0 0 1 10 2L10 8A2 2 0 0 1 8 10L2 10A2 2 0 0 1 0 8L0 2A2 2 0 0 1 2 0Z", 4))

    def test_other_direction_turns_the_arcs(self):
        d, count = rounded("M0 0V10H10V0Z")
        self.assertEqual(count, 4)
        self.assertEqual(d.count("A2 2 0 0 0 "), 4)

    def test_inside_corner(self):
        d, count = rounded("M0 0H20V20H10V10H0Z")
        self.assertEqual(count, 6)
        self.assertEqual((d.count("0 0 1 "), d.count("0 0 0 ")), (5, 1))

    def test_radius_is_kept_at_every_angle(self):
        # equal sides of 100, so that there is room: the arc begins r * tan(turn / 2) before the corner
        for turn in (20, 60, 120, 150):
            a = math.radians(turn)
            d, _ = rounded(f"M0 0L100 0L{100 + 100 * math.cos(a)} {100 * math.sin(a)}", 5)
            begin, bend = re.search(r"L([\d.]+) 0A([\d.]+) ", d).groups()
            self.assertAlmostEqual(float(begin), 100 - 5 * math.tan(a / 2), 4)
            self.assertAlmostEqual(float(bend), 5, 4)

    def test_short_sides_limit_the_radius(self):
        d, _ = rounded("M0 0H10V4H0Z", 50)
        self.assertEqual(d, "M2 0L8 0A2 2 0 0 1 10 2A2 2 0 0 1 8 4L2 4A2 2 0 0 1 0 2A2 2 0 0 1 2 0Z")

    def test_curves_and_small_turns_stay(self):
        for d in ("M0 0C1 2 3 4 5 5S9 9 12 5", "M0 0Q5 5 10 0T20 0", "M0 0A5 5 0 0110 0", "M0 0L10 0L20 .5", "M0 0L10 0L0 0", "M0 0L10 0"):
            with self.subTest(d=d):
                self.assertEqual(rounded(d), (d, 0))
        self.assertEqual(rounded("M0 0H10V10", least=90)[1], 0)
        self.assertEqual(rounded("M0 0H10V10", least=89)[1], 1)

    def test_mixed_path_keeps_its_curves(self):
        self.assertEqual(rounded("m10 10h20v20c0 5-5 5-5 5l-15 0z"),
                         ("M12 10L28 10A2 2 0 0 1 30 12L30 30C30 35 25 35 25 35L12 35A2 2 0 0 1 10 33L10 12A2 2 0 0 1 12 10Z", 3))

    def test_open_ends_are_not_corners(self):
        self.assertEqual(rounded("M0 0H10V10H0V0")[1], 3)
        self.assertEqual(rounded("M0 0H10V10H0V0Z")[1], 4)

    def test_pieces_after_a_close(self):
        d, count = rounded("M0 0h10v10h-10zm20 0h10v10h-10zl-5 -5")
        self.assertEqual(count, 8)
        self.assertEqual(re.findall(r"M[\d. ]+", d), ["M2 0", "M22 0", "M20 0"])
        self.assertTrue(d.endswith("M20 0L15 -5"))

    def test_chamfer(self):
        self.assertEqual(rounded("M0 0H10V10H0Z", chamfer=True), ("M2 0L8 0L10 2L10 8L8 10L2 10L0 8L0 2L2 0Z", 4))

    def test_broken_data(self):
        for d in ("L5 5", "M0 0L5", "M0 0 X", "M0 0Z5 5", "M0 0L#"):
            with self.subTest(d=d), self.assertRaises(ValueError):
                round_corners.read_path(d)


class RoundCornersTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def invoke(self, svg, **settings):
        path = os.path.join(self.tmp, "in.svg")
        with open(path, "wb") as f:
            f.write(svg if isinstance(svg, bytes) else svg.encode("utf-8"))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "vector.path.round-corners@1", "settings": settings,
            "inputs": {"vector": {"path": path, "format": "svg"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def round(self, body, **settings):
        svg = body if body.startswith("<?") else f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{body}</svg>'
        response = self.invoke(svg, **settings)
        self.assertIn("result", response, response)
        out = response["result"]["outputs"]["vector"]
        self.props = out["props"]
        with open(out["path"], encoding="utf-8") as f:
            self.text = f.read()
        return ET.fromstring(self.text)

    def test_rectangles(self):
        root = self.round('<rect width="50" height="6"/><rect width="50" height="50" rx="1"/><rect width="50%" height="9"/>')
        self.assertEqual([(rect.get("rx"), rect.get("ry")) for rect in root], [("3", "3"), ("1", None), ("4", "4")])
        self.assertEqual(self.round('<rect x="1" width="50" height="50" fill="red"/>', style="chamfer")[0].attrib,
                         {"fill": "red", "d": "M5 0L47 0L51 4L51 46L47 50L5 50L1 46L1 4L5 0Z"})

    def test_polygons_become_paths_and_keep_the_rest(self):
        root = self.round('<style>polygon{fill:red} .k{stroke:blue}</style><polygon id="p" class="k" fill="green" points="0,0 50,0 50,50"><title>Tip</title></polygon>'
                          '<polyline points="0 0 50 0 100 0"/>')
        path = root[1]
        self.assertEqual((path.tag, path.get("id"), path.get("class"), path.get("fill"), path[0].text), (f"{S}path", "p", "k", "red", "Tip"))
        self.assertEqual(root[2].tag, f"{S}polyline")
        self.assertEqual(self.props, {"corners": 3, "shapes": 1, "warnings": []})

    def test_a_rule_for_the_replacement_path_keeps_the_polygon(self):
        root = self.round('<style>path{fill:none}</style><polygon id="p" fill="red" points="0,0 20,0 20,20"/>', radius=8)
        self.assertEqual(root[1].tag, f"{S}polygon")
        self.assertEqual(root[1].get("fill"), "red")
        self.assertIn("#p", self.props["warnings"][0])

    def test_a_rule_for_the_points_attribute_keeps_the_polygon(self):
        root = self.round('<style>[points]{fill:red}</style><polygon id="p" fill="green" points="0,0 50,0 50,50"/>', radius=8)
        self.assertEqual(root[1].tag, f"{S}polygon")
        self.assertIn("#p", self.props["warnings"][0])

    def test_a_rule_that_needs_the_polygon_keeps_it(self):
        root = self.round('<style>g > polygon{fill:red}</style><g><polygon id="p" points="0,0 50,0 50,50"/></g>')
        self.assertEqual(root[1][0].tag, f"{S}polygon")
        self.assertIn("#p", self.props["warnings"][0])

    def test_radius_is_the_same_in_scaled_groups(self):
        root = self.round('<g transform="scale(2)"><g transform="translate(5 5) rotate(30)"><path d="M0 0H40V40"/></g></g>', radius=4)
        self.assertIn("A2 2 ", root[0][0][0].get("d"))

    def test_clip_paths_and_markers_are_left_alone(self):
        body = '<clipPath id="c"><path d="M0 0H40V40Z"/></clipPath><marker id="m"><polygon points="0,0 5,0 5,5"/></marker>'
        root = self.round(body + '<path d="M0 0H40V40Z"/>')
        self.assertEqual((root[0][0].get("d"), root[1][0].tag), ("M0 0H40V40Z", f"{S}polygon"))
        self.assertEqual(self.props["corners"], 3)

    def test_keeps_comments_prefixes_and_encoding(self):
        self.round('<?xml version="1.0"?><!-- made by hand --><s:svg xmlns:s="http://www.w3.org/2000/svg" xmlns:ink="urn:ink" viewBox="0 0 9 9">'
                   '<!-- in --><s:polygon ink:label="é" points="0,0 9,0 9,9"/></s:svg>')
        for part in ("<!-- made by hand -->", "<!-- in -->", '<s:path ink:label="é"', "</s:svg>"):
            self.assertIn(part, self.text)
        old = '<?xml version="1.0" encoding="iso-8859-1"?><svg xmlns="http://www.w3.org/2000/svg"><path id="é" d="M0 0H9V9"/></svg>'.encode("latin-1")
        with open(self.invoke(old)["result"]["outputs"]["vector"]["path"], encoding="utf-8") as f:
            self.assertIn('id="é"', f.read())

    def test_nothing_to_round_gives_the_same_file(self):
        self.round('<circle  r="5"/><path d="m0,0 l 5,5"/>')
        self.assertIn('<circle  r="5"/><path d="m0,0 l 5,5"/>', self.text)
        self.assertEqual((self.props["corners"], len(self.props["warnings"])), (0, 1))
        self.round('<path d="M0 0H9V9"/>', radius=0)
        self.assertIn('d="M0 0H9V9"', self.text)

    def test_a_broken_path_does_not_stop_the_others(self):
        root = self.round('<path id="bad" d="M0 0L5"/><path d="M0 0H40V40"/>')
        self.assertEqual(root[0].get("d"), "M0 0L5")
        self.assertEqual(self.props["corners"], 1)
        self.assertIn("#bad", self.props["warnings"][0])

    def test_picture_loses_only_the_tips(self):
        def ink(text):
            picture = Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=text, width=400)))).convert("RGBA")
            return lambda x, y: picture.getpixel((x * 4, y * 4))[3]
        self.round('<path d="M10 10H90V90H10ZM30 30V70H70V30Z"/>', radius=10)
        at = ink(self.text)
        for x, y, seen in ((11, 11, 0), (88, 88, 0), (31, 31, 255), (68, 68, 255), (14, 14, 255), (50, 12, 255), (50, 50, 0), (35, 35, 0)):
            self.assertEqual(at(x, y), seen, (x, y))

    def test_same_input_same_file(self):
        digests = set()
        for _ in range(2):
            self.round('<polygon points="0,0 33.3,1 50,50"/>', radius=3.3)
            digests.add(hashlib.sha256(self.text.encode()).hexdigest())
        self.assertEqual(len(digests), 1)

    def test_refusals(self):
        self.assertEqual(self.invoke("<svg><g></svg>")["error"]["data"]["code"], "vector.unreadable")
        self.assertEqual(self.invoke("<html/>")["error"]["data"]["code"], "vector.unreadable")
        for bad in ({"radius": -1}, {"min_angle": 200}, {"style": "wavy"}):
            with self.subTest(bad=bad):
                self.assertEqual(self.invoke("<svg/>", **bad)["error"]["data"]["code"], "vector.bad-setting")


if __name__ == "__main__":
    unittest.main()
