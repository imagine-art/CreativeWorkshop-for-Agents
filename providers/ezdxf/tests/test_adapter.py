"""Provider tests for the ezdxf adapter, run inside its own isolated environment.

    .cw/envs/ezdxf/bin/python -I providers/ezdxf/tests/test_adapter.py
"""
import base64
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import ezdxf
import numpy as np
from ezdxf import path as dxf_path
from shapely.geometry import LineString, Point, Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))       # tests run isolated: name our own folder
from test_embroidery import EmbroideryTests  # noqa: E402,F401

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
MARK = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")
RED = 'fill="none" stroke="#ff0000" stroke-width="0.1"'
BLUE = 'fill="none" stroke="#0000ff" stroke-width="0.1"'


class Read:
    """One cut of a DXF, as a cutting machine would follow it."""

    def __init__(self, entity):
        self.kind, self.layer = entity.dxftype(), entity.dxf.layer
        self.closed = self.kind == "CIRCLE" or entity.closed
        self.pieces = 1 if self.kind == "CIRCLE" else len(entity)
        self.arcs = 1 if self.kind == "CIRCLE" else sum(bulge != 0 for *_, bulge in entity.get_points("xyb"))
        self.points = np.array([(p.x, p.y) for p in dxf_path.make_path(entity).flattening(0.0005)])
        self.low, self.high = self.points.min(axis=0), self.points.max(axis=0)
        self.size = self.high - self.low
        self.line = LineString(self.points)
        self.area = Polygon(self.points).area if self.closed else 0


class DxfTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8").stdout
        return [json.loads(line) for line in out.splitlines()]

    def ask(self, drawing, **settings):
        """drawing is the inside of a 100 x 100 mm SVG, or the path of a whole one."""
        path = drawing
        if not os.path.isabs(drawing):
            path = os.path.join(self.tmp, "drawing.svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write('<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
                        f'width="100mm" height="100mm" viewBox="0 0 100 100">{drawing}</svg>')
        return self.call({"method": "invoke", "params": {
            "capability": "vector.convert.dxf", "settings": settings,
            "inputs": {"vector": {"path": path, "format": "svg"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def make(self, drawing, **settings):
        """(cuts in file order, props, document)"""
        reply = self.ask(drawing, **settings)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["drawing"]
        doc = ezdxf.readfile(out["path"])
        self.assertFalse(doc.audit().errors)
        cuts = [Read(entity) for entity in doc.modelspace()]
        self.assertEqual(len(cuts), out["props"]["closed_cuts"] + out["props"]["open_cuts"])
        return cuts, out["props"], doc

    def cuts(self, drawing, **settings):
        return self.make(drawing, **settings)[0]

    def warnings(self, drawing, **settings):
        return " ".join(self.make(drawing, **settings)[1].get("warnings", []))

    # size and place

    def test_the_drawing_keeps_its_real_size_and_starts_at_the_corner(self):
        (cut,), props, doc = self.make(f'<rect x="20" y="30" width="50" height="25" {RED}/>')
        np.testing.assert_allclose([cut.low, cut.high], [[0, 0], [50, 25]], atol=1e-4)
        self.assertEqual((props["width_mm"], props["height_mm"], doc.header["$INSUNITS"]), (50, 25, 4))
        np.testing.assert_allclose(doc.header["$EXTMAX"], (50, 25, 0), atol=1e-4)

    def test_pixels_are_read_as_96_to_the_inch(self):
        props = self.make(MARK)[1]
        self.assertAlmostEqual(props["width_mm"], 128 / 96 * 25.4, places=3)

    def test_width_sets_the_size_of_the_artwork_and_not_of_the_page(self):
        for wanted in (3, 250, 4000):
            cut, = self.cuts(f'<ellipse cx="40" cy="50" rx="20" ry="10" {RED}/>', width=wanted)
            np.testing.assert_allclose(cut.size, [wanted, wanted / 2], atol=0.02)

    def test_inches_change_the_numbers_and_not_the_size(self):
        (cut,), props, doc = self.make(f'<rect width="50.8" height="25.4" {RED}/>', units="inch")
        np.testing.assert_allclose(cut.size, [2, 1], atol=1e-5)
        self.assertEqual((props["width_mm"], doc.header["$INSUNITS"], doc.header["$MEASUREMENT"]), (50.8, 1, 0))

    def test_the_drawing_is_neither_mirrored_nor_upside_down(self):
        cut, = self.cuts(f'<path d="M0 0V40H30" {RED}/>')           # an L: its corner is at the lower left
        self.assertLess(cut.line.distance(Point(0, 0)), 1e-4)
        self.assertGreater(cut.line.distance(Point(30, 40)), 10)

    # curves

    def test_a_circle_is_a_true_circle(self):
        cut, = self.cuts(f'<circle cx="50" cy="50" r="12.5" {RED}/>')
        self.assertEqual(cut.kind, "CIRCLE")
        self.assertAlmostEqual(cut.size[0], 25, delta=0.01)

    def test_a_rounded_rectangle_has_four_edges_and_four_arcs(self):
        cut, = self.cuts(f'<rect x="10" y="10" width="60" height="40" rx="5" {RED}/>')
        self.assertEqual((cut.pieces, cut.arcs), (8, 4))
        self.assertAlmostEqual(cut.area, 60 * 40 - (4 - math.pi) * 25, delta=0.1)

    def test_an_octagon_stays_an_octagon(self):
        corners = " ".join(f"{50 + 20 * math.cos(k * math.pi / 4)},{50 + 20 * math.sin(k * math.pi / 4)}" for k in range(8))
        cut, = self.cuts(f'<polygon points="{corners}" {RED}/>')
        self.assertEqual((cut.kind, cut.pieces, cut.arcs), ("LWPOLYLINE", 8, 0))

    def test_every_cut_stays_within_the_accuracy(self):
        t = np.linspace(0, 1, 4001)[:, None]
        p = np.array([[10, 90], [120, 10], [-40, 5], [90, 80]], dtype=float)
        curve = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3]
        curve = curve * (1, -1)
        curve -= curve.min(axis=0)
        used = {}
        for accuracy in (0.005, 0.02, 0.3):
            for curves in ("arcs", "lines"):
                cut, = self.cuts(f'<path d="M10 90C120 10 -40 5 90 80" {RED}/>', accuracy=accuracy, curves=curves)
                self.assertLessEqual(cut.line.hausdorff_distance(LineString(curve)), accuracy + 0.002)
                self.assertEqual(cut.arcs > 0, curves == "arcs")
                used[accuracy, curves] = cut.pieces
        self.assertLess(used[0.02, "arcs"], used[0.02, "lines"] / 2)
        self.assertLess(used[0.3, "arcs"], used[0.005, "arcs"])

    # following lines

    def test_a_thick_line_is_followed_once_along_its_middle(self):
        cut, = self.cuts('<path d="M10 10H60" stroke="#ff0000" stroke-width="8"/>')
        self.assertFalse(cut.closed)
        np.testing.assert_allclose(cut.size, [50, 0], atol=1e-4)

    def test_a_shape_with_a_fill_and_an_outline_is_cut_once(self):
        cut, = self.cuts('<rect width="30" height="20" fill="#00ff00" stroke="#ff0000"/>')
        self.assertEqual((cut.layer, cut.closed), ("#ff0000", True))

    def test_separate_lines_that_meet_become_one_closed_cut(self):
        cut, = self.cuts(f'<path d="M10 10H50" {RED}/><path d="M50.02 50V10.01" {RED}/><path d="M50 50H10" {RED}/>'
                         f'<path d="M10 10V50" {RED}/>')
        self.assertTrue(cut.closed)
        self.assertAlmostEqual(cut.area, 1600, delta=3)

    def test_outlines_that_share_corners_can_still_have_different_edges(self):
        cuts = self.cuts(f'<path d="M10 10H60V60H10Z" {RED}/><path d="M10 10L60 60V10L10 60Z" {RED}/>')
        self.assertEqual(len(cuts), 2)

    def test_a_stroked_path_keeps_a_separate_open_score_line(self):
        cuts = self.cuts('<path d="M10 10H40V40H10Z M50 20H80" fill="red" stroke="red"/>')
        self.assertEqual(sorted(c.closed for c in cuts), [False, True])

    def test_pale_yellow_is_a_colour(self):
        cuts = self.cuts('<rect width="20" height="20"/><rect x="40" width="20" height="20" fill="#ffff80"/>',
                         cut="around-shapes")
        self.assertEqual(len(cuts), 2)

    def test_a_line_drawn_twice_is_cut_once(self):
        drawing = f'<circle cx="50" cy="50" r="10" {RED}/><rect width="9" height="9" {RED}/><path d="M9 9H0V0H9Z" {RED}/>'
        cuts, props, _ = self.make(drawing + f'<circle cx="50" cy="50" r="10" {RED}/>')
        self.assertEqual(len(cuts), 2)
        self.assertIn("2 lines were drawn twice", props["warnings"][0])

    def test_a_loose_line_drawn_twice_or_there_and_back_is_kept(self):
        cuts = self.cuts(f'<path d="M10 10L60 30" {RED}/><path d="M60 30L10 10" {RED}/><path d="M10 50H60Z" {RED}/>')
        self.assertEqual(sorted(round(cut.line.length, 1) for cut in cuts), [50, 53.9])

    def test_a_filled_shape_thinner_than_the_accuracy_is_kept(self):
        self.assertEqual(len(self.cuts('<rect width="60" height="0.03"/>', accuracy=0.1)), 1)

    def test_dashes_stay_separate_for_perforating(self):
        cuts = self.cuts(f'<path d="M10 10H60" stroke-dasharray="6 4" {RED}/>')
        self.assertEqual([round(float(cut.size[0]), 3) for cut in cuts], [6] * 5)

    def test_a_clipped_line_ends_at_the_clip(self):
        cut, = self.cuts('<clipPath id="c"><rect x="20" y="0" width="30" height="50"/></clipPath>'
                         f'<g clip-path="url(#c)"><path d="M10 10H90" {RED}/></g>')
        self.assertAlmostEqual(cut.size[0], 30, places=3)

    def test_dots_without_length_are_reported(self):
        self.assertIn("1 dot", self.warnings(
            f'<path d="M5 5H9" {RED}/><path d="M20 20h0" stroke="#ff0000" stroke-width="3" stroke-linecap="round"/>'))

    # cutting out what the picture shows

    def test_overlapping_shapes_are_joined(self):
        cut, = self.cuts('<rect width="30" height="20"/><rect x="20" width="30" height="20"/>', cut="around-shapes")
        self.assertEqual(cut.pieces, 4)
        np.testing.assert_allclose(cut.size, [50, 20], atol=0.01)

    def test_a_line_keeps_its_thickness_and_its_pointed_corners(self):
        cut, = self.cuts('<path d="M10 10H60V40" fill="none" stroke="#000" stroke-width="6"/>', cut="around-shapes")
        self.assertAlmostEqual(cut.area, 53 * 6 + 27 * 6, delta=0.05)
        self.assertEqual(cut.pieces, 6)

    def test_white_on_a_colour_is_a_hole_and_white_alone_is_a_shape(self):
        hole, plate = self.cuts('<rect width="40" height="40"/><circle cx="20" cy="20" r="8" fill="#fff"/>', cut="around-shapes")
        self.assertEqual((hole.kind, plate.pieces), ("CIRCLE", 4))
        self.assertEqual(len(self.cuts('<circle cx="20" cy="20" r="8" fill="#fff"/>', cut="around-shapes")), 1)

    def test_each_colour_is_cut_where_it_can_be_seen(self):
        cuts = self.cuts('<rect width="40" height="40" fill="#ff0000"/><rect x="20" width="40" height="40" fill="#0000ff"/>',
                         cut="around-shapes")
        self.assertEqual({cut.layer: round(cut.area) for cut in cuts}, {"#ff0000": 800, "#0000ff": 1600})

    def test_fill_rules_decide_what_is_a_hole(self):
        star = '<path fill-rule="{}" d="M50 5L79 95L3 40H97L21 95Z"/>'
        whole, = self.cuts(star.format("nonzero"), cut="around-shapes")
        self.assertEqual(whole.pieces, 10)
        self.assertEqual(len(self.cuts(star.format("evenodd"), cut="around-shapes")), 5)

    # beam width

    def test_kerf_moves_outlines_out_and_holes_in(self):
        for mode in ("along-lines", "around-shapes"):
            hole, plate = self.cuts('<path fill-rule="evenodd" d="M0 0H60V40H0ZM20 10H40V30H20Z"/>', cut=mode, kerf=0.4)
            np.testing.assert_allclose(plate.size, [60.4, 40.4], atol=0.01)
            np.testing.assert_allclose(hole.size, [19.6, 19.6], atol=0.01)
            np.testing.assert_allclose(plate.low, [0, 0], atol=1e-6)

    def test_a_part_inside_a_hole_grows_again(self):
        part, hole, plate = self.cuts(f'<rect width="60" height="60" {RED}/><circle cx="30" cy="30" r="20" {BLUE}/>'
                                      f'<circle cx="30" cy="30" r="10" {RED}/>', kerf=1)
        self.assertEqual([round(float(cut.size[0]), 1) for cut in (part, hole, plate)], [21, 39, 61])

    def test_holes_smaller_than_the_kerf_are_reported(self):
        drawing = f'<rect width="60" height="60" {RED}/><circle cx="30" cy="30" r="0.2" {RED}/>'
        cuts, props, _ = self.make(drawing, kerf=0.5)
        self.assertEqual(len(cuts), 1)
        self.assertIn("1 hole is narrower", props["warnings"][0])

    # order and layers

    def test_inner_cuts_come_before_the_outline_around_them(self):
        cuts = self.cuts(f'<rect width="90" height="90" {RED}/><rect x="10" y="10" width="40" height="40" {RED}/>'
                         f'<circle cx="30" cy="30" r="5" {BLUE}/><path d="M60 60H80" {BLUE}/>')
        self.assertEqual([round(float(cut.size[0])) for cut in cuts], [10, 40, 20, 90])

    def test_layers_by_colour_have_their_own_palette_numbers(self):
        shades = ["#000000", "#ff0000", "#fe0000", "#fd0101", "#0000ff"]
        _, props, doc = self.make("".join(f'<circle cx="{10 + 15 * k}" cy="10" r="5" fill="{c}"/>' for k, c in enumerate(shades)))
        self.assertEqual([layer["name"] for layer in props["layers"]], shades)
        numbers = [doc.layers.get(name).color for name in shades]
        self.assertEqual((numbers[0], numbers[1], numbers[4], len(set(numbers))), (7, 1, 5, 5))

    def test_layers_by_group_take_the_names_from_the_design_app(self):
        drawing = (f'<g id="page"><g id="layer1" inkscape:label="Cut: outside"><circle cx="50" cy="50" r="40" {RED}/></g>'
                   f'<g id="engrave"><g id="deep"><path d="M40 50H60" {BLUE}/></g></g></g>')
        cuts = self.cuts(drawing, layers="group")
        self.assertEqual([cut.layer for cut in cuts], ["engrave", "Cut_ outside"])
        self.assertEqual({cut.layer for cut in self.cuts(drawing, layers="single")}, {"cut"})

    # the rest

    def test_the_same_drawing_gives_the_same_file(self):
        files = []
        for _ in range(2):
            with open(self.ask(MARK)["result"]["outputs"]["drawing"]["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(*files)

    def test_drawings_saved_in_utf_16(self):
        drawing = ('<?xml version="1.0" encoding="{}"?>\n<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
                   'width="100mm" height="100mm" viewBox="0 0 100 100"><g id="layer1" inkscape:label="Cut 45\u00b0"><circle cx="50" cy="50" r="9"/></g></svg>')
        path = os.path.join(self.tmp, "saved.svg")

        def save(data):
            with open(path, "wb") as f:
                f.write(data)

        # PowerShell makes the first one: UTF-16 under a line that says UTF-8. An editor that saves UTF-16 again as UTF-8 makes the last one.
        for said, encoding in (("UTF-8", "utf-16-le"), ("UTF-16", "utf-16-be"), ("UTF-16", "utf-8")):
            with self.subTest(said=said, encoding=encoding):
                save(("\ufeff" + drawing.format(said)).encode(encoding))
                self.assertEqual([(cut.kind, cut.layer) for cut in self.cuts(path, layers="group")], [("CIRCLE", "Cut 45\u00b0")])
        save(drawing.format("UTF-8").replace("<circle", '<text x="5" y="50" font-family="No Such Font">Hi</text><circle').encode("utf-16"))
        self.assertIn("outlines", self.ask(path)["error"]["message"])
        save(drawing.format("UTF-16").encode("utf-16")[:-1])
        self.assertIn("cannot read this SVG", self.ask(path)["error"]["message"])
        save(gzip.compress(drawing.format("UTF-8").encode()))
        self.assertEqual([cut.layer for cut in self.cuts(path, layers="group")], ["layer1"])          # the names stay unread, as before
        self.assertEqual([name for *_, names in os.walk(self.tmp) for name in names if name.endswith(".svg")], ["saved.svg"])

    def test_what_cannot_be_cut_is_reported(self):
        pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        with open(os.path.join(self.tmp, "pixel.png"), "wb") as f:          # next to the drawing
            f.write(base64.b64decode(pixel))
        for link in ("data:image/png;base64," + pixel, "pixel.png"):
            self.assertIn("photo", self.warnings(f'<rect width="9" height="9" {RED}/><image width="20" height="20" href="{link}"/>'))
        self.assertIn("outside the page", self.warnings(f'<rect x="80" width="50" height="9" {RED}/>'))

    def test_lettering_without_its_font_is_refused(self):
        error = self.ask('<text x="5" y="50" font-family="No Such Font">Hi</text>')["error"]
        self.assertIn("outlines", error["message"])

    def test_a_drawing_with_nothing_to_cut_is_refused(self):
        self.assertIn("no shapes", self.ask('<rect width="20" height="20" fill="none"/>')["error"]["message"])
        self.assertIn("large enough", self.ask('<rect width="0.00000001" height="0.00000001"/>')["error"]["message"])

    def test_protocol(self):
        described, unknown, missing = self.call(
            {"method": "describe"}, {"method": "dance"},
            {"method": "invoke", "params": {"capability": "vector.convert.nothing", "inputs": {}, "output_dir": self.tmp}})
        self.assertEqual(described["result"]["bindings"], ["drawing.convert.svg@1", "vector.convert.dxf@1", "vector.convert.embroidery@1"])
        self.assertEqual(unknown["error"]["data"]["code"], "protocol.unknown-method")
        self.assertEqual(missing["error"]["data"]["code"], "provider.unsupported")



class DxfToSvgTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cw-ezdxf-svg-")
        self.counter = 0

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _next_dir(self):
        self.counter += 1
        out = os.path.join(self.tmp, f"out-{self.counter}")
        os.makedirs(out, exist_ok=True)
        return out

    def _save_dxf(self, doc, name="input.dxf"):
        path = os.path.join(self.tmp, f"{self.counter}-{name}")
        self.counter += 1
        doc.saveas(path)
        return path

    def _call(self, dxf_path, **settings):
        out_dir = self._next_dir()
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "drawing.convert.svg@1",
                "inputs": {"drawing": {"path": dxf_path}},
                "settings": settings,
                "output_dir": out_dir,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(proc.stdout.strip())

    def _parse_svg(self, resp):
        import xml.etree.ElementTree as ET
        self.assertIn("result", resp, resp)
        vec = resp["result"]["outputs"]["vector"]
        root = ET.parse(vec["path"]).getroot()
        return root, vec["props"], vec["path"]

    def test_fixture_converts_with_layers_and_real_size(self):
        fixture = os.path.join(ROOT, "conformance", "fixtures", "drawing", "part.dxf")
        root, props, _ = self._parse_svg(self._call(fixture))
        self.assertEqual(props["units"], "mm")
        self.assertEqual(props["source_units"], "mm")
        self.assertAlmostEqual(props["width"], 80.0, delta=0.5)
        self.assertAlmostEqual(props["height"], 50.0, delta=0.5)
        layer_names = [l["name"] for l in props["layers"]]
        self.assertEqual(layer_names, ["CUT", "ENGRAVE"])
        ns = {"s": "http://www.w3.org/2000/svg"}
        groups = root.findall("s:g", ns)
        self.assertEqual([g.attrib.get("data-layer") for g in groups], ["CUT", "ENGRAVE"])
        self.assertTrue(root.attrib["width"].endswith("mm"))
        self.assertTrue(root.attrib["height"].endswith("mm"))

    def test_single_layer_mode_flattens_groups(self):
        fixture = os.path.join(ROOT, "conformance", "fixtures", "drawing", "part.dxf")
        root, props, _ = self._parse_svg(self._call(fixture, layers="single"))
        ns = {"s": "http://www.w3.org/2000/svg"}
        groups = root.findall("s:g", ns)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].attrib["id"], "drawing")
        self.assertEqual(len(props["layers"]), 1)

    def test_units_conversion_inch_and_px(self):
        doc = ezdxf.new("R2000", units=ezdxf.units.MM)
        doc.modelspace().add_lwpolyline([(0, 0), (25.4, 0), (25.4, 50.8), (0, 50.8)], close=True)
        path = self._save_dxf(doc)

        root_in, props_in, _ = self._parse_svg(self._call(path, units="inch"))
        self.assertAlmostEqual(props_in["width"], 1.0, places=3)
        self.assertAlmostEqual(props_in["height"], 2.0, places=3)
        self.assertEqual(root_in.attrib["width"], "1in")
        self.assertEqual(root_in.attrib["height"], "2in")

        root_px, props_px, _ = self._parse_svg(self._call(path, units="px"))
        self.assertAlmostEqual(props_px["width"], 96.0, places=2)
        self.assertAlmostEqual(props_px["height"], 192.0, places=2)
        self.assertEqual(root_px.attrib["width"], "96px")

    def test_unitless_dxf_uses_default_units_and_warns(self):
        doc = ezdxf.new("R2000")
        doc.header["$INSUNITS"] = 0
        doc.modelspace().add_line((0, 0), (2, 1))
        path = self._save_dxf(doc)
        _, props, _ = self._parse_svg(self._call(path, default_units="inch", units="mm"))
        self.assertAlmostEqual(props["width"], 50.8, places=2)
        self.assertAlmostEqual(props["height"], 25.4, places=2)
        self.assertTrue(any("$INSUNITS" in w for w in props.get("warnings", [])))

    def test_hidden_and_frozen_layers_skipped_unless_included(self):
        doc = ezdxf.new("R2000", units=ezdxf.units.MM)
        doc.layers.add("VISIBLE", color=1)
        off_layer = doc.layers.add("OFF_LAYER", color=3)
        off_layer.off()
        frozen_layer = doc.layers.add("FROZEN_LAYER", color=5)
        frozen_layer.freeze()
        msp = doc.modelspace()
        msp.add_line((0, 0), (10, 0), dxfattribs={"layer": "VISIBLE"})
        msp.add_line((0, 10), (10, 10), dxfattribs={"layer": "OFF_LAYER"})
        msp.add_line((0, 20), (10, 20), dxfattribs={"layer": "FROZEN_LAYER"})
        path = self._save_dxf(doc)

        _, props_default, _ = self._parse_svg(self._call(path))
        self.assertEqual([l["name"] for l in props_default["layers"]], ["VISIBLE"])

        _, props_all, _ = self._parse_svg(self._call(path, include_hidden=True))
        self.assertEqual([l["name"] for l in props_all["layers"]], ["VISIBLE", "OFF_LAYER", "FROZEN_LAYER"])

    def test_rich_entities_blocks_hatch_spline_ellipse_text(self):
        doc = ezdxf.new("R2000", units=ezdxf.units.MM)
        doc.layers.add("SHAPES", color=1)
        blk = doc.blocks.new(name="HOLE_BLOCK")
        blk.add_circle((0, 0), 3, dxfattribs={"color": 0})  # BYBLOCK

        msp = doc.modelspace()
        msp.add_arc((20, 20), 10, 0, 180, dxfattribs={"layer": "SHAPES"})
        msp.add_ellipse((40, 20), major_axis=(8, 0), ratio=0.5, dxfattribs={"layer": "SHAPES"})
        msp.add_spline([(0, 0), (10, 15), (20, 5), (30, 20)], dxfattribs={"layer": "SHAPES"})
        hatch = msp.add_hatch(color=2, dxfattribs={"layer": "SHAPES"})
        hatch.paths.add_polyline_path([(50, 0), (60, 0), (60, 10), (50, 10)], is_closed=True)
        msp.add_blockref("HOLE_BLOCK", (10, 10), dxfattribs={"layer": "SHAPES", "color": 5})
        msp.add_mtext(r"Line 1\PLine 2", dxfattribs={"layer": "SHAPES", "char_height": 3.0, "insert": (5, 35)})
        path = self._save_dxf(doc)

        root, props, _ = self._parse_svg(self._call(path, include_text=True))
        ns = {"s": "http://www.w3.org/2000/svg"}
        self.assertGreaterEqual(props["entity_count"], 6)
        self.assertTrue(len(root.findall(".//s:circle", ns)) >= 1)
        self.assertTrue(len(root.findall(".//s:path", ns)) >= 4)
        self.assertEqual(len(root.findall(".//s:text", ns)), 1)
        self.assertEqual(len(root.findall(".//s:tspan", ns)), 2)

        root_no_text, _, _ = self._parse_svg(self._call(path, include_text=False))
        self.assertEqual(len(root_no_text.findall(".//s:text", ns)), 0)

    def test_aci7_adapts_to_background_and_padding_applies(self):
        doc = ezdxf.new("R2000", units=ezdxf.units.MM)
        doc.modelspace().add_line((0, 0), (20, 10), dxfattribs={"color": 7})
        path = self._save_dxf(doc)
        ns = {"s": "http://www.w3.org/2000/svg"}

        root_white, props_white, _ = self._parse_svg(self._call(path, background="white", padding=5))
        self.assertAlmostEqual(props_white["width"], 30.0, places=2)
        self.assertAlmostEqual(props_white["height"], 20.0, places=2)
        self.assertEqual(root_white.find("s:rect", ns).attrib["fill"], "#ffffff")
        self.assertEqual(root_white.find(".//s:line", ns).attrib["stroke"], "#000000")

        root_black, _, _ = self._parse_svg(self._call(path, background="black"))
        self.assertEqual(root_black.find("s:rect", ns).attrib["fill"], "#000000")
        self.assertEqual(root_black.find(".//s:line", ns).attrib["stroke"], "#ffffff")

    def test_roundtrip_from_vector_convert_dxf_and_determinism(self):
        # Convert conformance mark.svg -> DXF -> SVG and verify deterministic output
        out1 = self._next_dir()
        dxf_req = {
            "jsonrpc": "2.0", "id": 1, "method": "invoke",
            "params": {"capability": "vector.convert.dxf@1",
                       "inputs": {"vector": {"path": MARK}}, "settings": {}, "output_dir": out1},
        }
        proc = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER],
                              input=json.dumps(dxf_req) + "\n", text=True, capture_output=True, check=True)
        dxf_path = json.loads(proc.stdout.strip())["result"]["outputs"]["drawing"]["path"]

        _, props1, svg1 = self._parse_svg(self._call(dxf_path))
        _, _, svg2 = self._parse_svg(self._call(dxf_path))
        self.assertGreater(props1["entity_count"], 0)
        with open(svg1, "rb") as f1, open(svg2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_empty_and_invalid_dxf_return_errors(self):
        empty_doc = ezdxf.new("R2000", units=ezdxf.units.MM)
        empty_path = self._save_dxf(empty_doc, "empty.dxf")
        resp_empty = self._call(empty_path)
        self.assertIn("error", resp_empty)
        self.assertIn("no visible 2D geometry", resp_empty["error"]["message"])

        bad_path = os.path.join(self.tmp, "corrupt.dxf")
        with open(bad_path, "w", encoding="utf-8") as f:
            f.write("NOT A VALID DXF FILE\n")
        resp_bad = self._call(bad_path)
        self.assertIn("error", resp_bad)
        self.assertIn("could not read DXF", resp_bad["error"]["message"])


    # --- Review follow-ups for drawing.convert.svg (fixtures in conformance/fixtures/drawing) ---

    @staticmethod
    def _segments_cross(a, b, c, d):
        def orient(p, q, r):
            v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
            return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)
        return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0

    @classmethod
    def _is_simple_polygon(cls, pts):
        n = len(pts)
        for i in range(n):
            for j in range(i + 1, n):
                if j == i or (j + 1) % n == i or (i + 1) % n == j:
                    continue
                if cls._segments_cross(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                    return False
        return True

    @staticmethod
    def _polygon_area(pts):
        return abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                       for i in range(len(pts)))) / 2.0

    def test_solid_and_trace_quads_keep_perimeter_order(self):
        fixture = os.path.join(ROOT, "conformance", "fixtures", "drawing", "solid-quads.dxf")
        root, props, _ = self._parse_svg(self._call(fixture))
        ns = {"s": "http://www.w3.org/2000/svg"}
        polygons = []
        for poly in root.findall(".//s:polygon", ns):
            polygons.append([tuple(float(v) for v in pair.split(",")) for pair in poly.attrib["points"].split()])
        self.assertEqual(len(polygons), 3)
        quads = [p for p in polygons if len(p) == 4]
        self.assertEqual(len(quads), 2)
        for pts in polygons:
            self.assertTrue(self._is_simple_polygon(pts), f"self-crossing polygon: {pts}")
        for pts in quads:
            # A 20 x 10 rectangle covers 200 mm^2; a bowtie would cancel out to far less.
            self.assertAlmostEqual(self._polygon_area(pts), 200.0, places=3)
            xs = sorted({round(x, 6) for x, _ in pts})
            ys = sorted({round(y, 6) for _, y in pts})
            self.assertEqual(len(xs), 2)
            self.assertEqual(len(ys), 2)
            self.assertAlmostEqual(xs[1] - xs[0], 20.0, places=3)
            self.assertAlmostEqual(ys[1] - ys[0], 10.0, places=3)
        triangle = [p for p in polygons if len(p) == 3]
        self.assertEqual(len(triangle), 1)
        self.assertAlmostEqual(self._polygon_area(triangle[0]), 100.0, places=3)
        self.assertAlmostEqual(props["width"], 80.0, places=3)
        self.assertAlmostEqual(props["height"], 10.0, places=3)

    def test_mirrored_block_keeps_a_circle_at_the_line_endpoint(self):
        doc = ezdxf.new()
        block = doc.blocks.new(name="hub")
        block.add_line((0, 0), (10, 0))
        block.add_circle((10, 0), 2)
        doc.modelspace().add_blockref("hub", (0, 0), dxfattribs={"xscale": -1})

        root, _, _ = self._parse_svg(self._call(self._save_dxf(doc)))
        line = root.find(".//{*}line")
        circle = root.find(".//{*}circle")
        self.assertLess(float(line.get("x2")), float(line.get("x1")))
        for axis in ("x", "y"):
            self.assertAlmostEqual(float(circle.get("c" + axis)), float(line.get(axis + "2")))

    def test_array_inserts_export_every_grid_instance(self):
        fixture = os.path.join(ROOT, "conformance", "fixtures", "drawing", "array-insert.dxf")
        root, props, _ = self._parse_svg(self._call(fixture))
        ns = {"s": "http://www.w3.org/2000/svg"}
        circles = root.findall(".//s:circle", ns)
        # 3x2 array (6) + rotated 1x3 array (3) + 2x2 array nested in a block (4)
        self.assertEqual(len(circles), 13)
        self.assertEqual(props["entity_count"], 13)
        centres = sorted((round(float(c.attrib["cx"]), 3), round(float(c.attrib["cy"]), 3)) for c in circles)
        self.assertEqual(len(set(centres)), 13, "array instances must land at distinct positions")
        for c in circles:
            self.assertAlmostEqual(float(c.attrib["r"]), 2.0, places=3)
        # Grid spacing and the 90-degree rotation survive.
        expected = [(2 + 10 * c, 53 - 10 * r) for c in range(2) for r in range(3)]
        expected += [(57, 53 - 8 * c) for c in range(3)]
        expected += [(2 + 6 * c, 8 - 6 * r) for c in range(2) for r in range(2)]
        self.assertEqual(centres, sorted((float(x), float(y)) for x, y in expected))
        self.assertAlmostEqual(props["width"], 59.0, delta=0.01)
        self.assertAlmostEqual(props["height"], 55.0, delta=0.01)

    def test_aligned_text_stays_inside_the_canvas(self):
        fixture = os.path.join(ROOT, "conformance", "fixtures", "drawing", "aligned-text.dxf")
        root, props, _ = self._parse_svg(self._call(fixture))
        ns = {"s": "http://www.w3.org/2000/svg"}
        texts = root.findall(".//s:text", ns)
        self.assertEqual(len(texts), 5)
        by_content = {"".join(t.itertext()): t for t in texts}
        right = by_content["RIGHT TEXT"]
        self.assertEqual(right.attrib["text-anchor"], "end")
        # The right-aligned text is anchored on its align point (100, 45), i.e. the right edge of the frame.
        self.assertAlmostEqual(float(right.attrib["x"]), 100.0, places=3)
        self.assertAlmostEqual(float(right.attrib["y"]), 15.0, places=3)
        self.assertEqual(by_content["CENTRE"].attrib["text-anchor"], "middle")
        self.assertAlmostEqual(float(by_content["ALIGNED"].attrib["x"]), 27.5, places=3)
        self.assertEqual(by_content["ALIGNED"].attrib["text-anchor"], "middle")
        fit = by_content["FIT"]
        self.assertEqual(fit.attrib["text-anchor"], "middle")
        self.assertAlmostEqual(float(fit.attrib["x"]), 75.0, places=3)
        self.assertNotIn("rotate(-180", fit.attrib.get("transform", ""), "fit text picked right-to-left must stay upright")
        self.assertEqual(by_content["NOTE"].attrib["text-anchor"], "end")

        # Export each text alone, so no surrounding frame hides a wrong text box.
        source = ezdxf.readfile(fixture)
        count = len(source.modelspace())
        for index in range(count):
            entity = source.modelspace()[index]
            if entity.dxftype() not in ("TEXT", "MTEXT"):
                continue
            doc = ezdxf.readfile(fixture)
            msp = doc.modelspace()
            for i, e in enumerate(list(msp)):
                if i != index:
                    msp.delete_entity(e)
            for rotation in (None, 0, 60):
                if rotation is not None:
                    e = doc.modelspace()[0]
                    if e.dxftype() == "TEXT" and e.dxf.halign in (3, 5):
                        continue
                    if e.dxftype() == "MTEXT":
                        e.set_rotation(rotation)
                    else:
                        e.dxf.rotation = rotation
                only = self._save_dxf(doc)
                out, _, _ = self._parse_svg(self._call(only))
                t = out.find(".//s:text", ns)
                _, _, w, h = [float(v) for v in out.attrib["viewBox"].split()]
                x, y = float(t.attrib["x"]), float(t.attrib["y"])
                size = float(t.attrib["font-size"])
                content = "".join(t.itertext())
                # Conservative estimate of the drawn text, based on 0.55 em per character.
                width = size * 0.55 * len(content)
                if t.attrib["text-anchor"] == "end":
                    left, right_edge = -width, 0.0
                elif t.attrib["text-anchor"] == "middle":
                    left, right_edge = -width / 2.0, width / 2.0
                else:
                    left, right_edge = 0.0, width
                angle = 0.0
                if "transform" in t.attrib:
                    angle = math.radians(float(t.attrib["transform"].split("(")[1].split()[0]))
                for lx, ly in ((left, -0.7 * size), (right_edge, -0.7 * size), (right_edge, 0.0), (left, 0.0)):
                    px = x + lx * math.cos(angle) - ly * math.sin(angle)
                    py = y + lx * math.sin(angle) + ly * math.cos(angle)
                    msg = f"{content!r} rotation={rotation} corner=({px}, {py}) canvas=({w}, {h})"
                    self.assertTrue(-1e-6 <= px <= w + 1e-6 and -1e-6 <= py <= h + 1e-6, msg)

    def test_strokes_stay_positive_at_low_precision(self):
        fixture = os.path.join(ROOT, "conformance", "fixtures", "drawing", "thin-strokes.dxf")
        ns = {"s": "http://www.w3.org/2000/svg"}
        for settings in ({"units": "inch", "precision": 1}, {"units": "inch", "precision": 2},
                         {"units": "mm", "precision": 1, "stroke_width": 0.01},
                         {"units": "inch", "precision": 1, "stroke_width": 0.01, "uniform_stroke": True}):
            root, _, _ = self._parse_svg(self._call(fixture, **settings))
            widths = [el.attrib["stroke-width"] for el in root.iter() if "stroke-width" in el.attrib]
            self.assertEqual(len(widths), 3, settings)
            for w in widths:
                self.assertGreater(float(w), 0.0, f"zero-width stroke with {settings}")
            dots = [el for el in root.findall(".//s:circle", ns) if el.attrib.get("stroke") == "none"]
            self.assertEqual(len(dots), 1)
            self.assertGreater(float(dots[0].attrib["r"]), 0.0)
        # Normal precision keeps the usual rounded value.
        root, _, _ = self._parse_svg(self._call(fixture))
        self.assertEqual(root.find(".//s:line", ns).attrib["stroke-width"], "0.25")


if __name__ == "__main__":
    unittest.main()
