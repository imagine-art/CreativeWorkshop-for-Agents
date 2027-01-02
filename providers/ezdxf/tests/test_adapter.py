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
from unittest import mock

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

    def test_lettering_in_any_font_of_a_kind_gets_one(self):
        for look in ("", 'font-family="sans-serif"', 'font-family="No Such Font, monospace"', 'font-family="cursive"'):
            text = f'<text x="5" y="50" font-size="30" {look}>Hi</text>'
            self.assertTrue(self.make(text)[0], look)

    def test_lettering_without_its_font_is_refused(self):
        named = '<text x="5" y="50" font-family="No Such Font">Hi</text>'
        for drawing in (named, named + '<text x="5" y="90" font-family="sans-serif">Hi</text>'):
            self.assertIn("outlines", self.ask(drawing)["error"]["message"])

    def test_a_missing_font_is_noticed_in_a_compressed_svg_too(self):
        page = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">%s</svg>'
        text = '<text x="5" y="50" font-size="30" font-family="%s">Hi</text>'
        missing, spare = text % "No Such Font", text % "No Such Font, sans-serif"
        for kind, pack in (("plain", bytes), ("compressed", gzip.compress)):
            for drawing, fine in ((missing, False), (missing + spare, False), (spare, True)):
                with self.subTest(kind=kind, drawing=drawing):
                    path = os.path.join(self.tmp, "packed.svg")
                    with open(path, "wb") as f:
                        f.write(pack((page % drawing).encode()))
                    reply = self.ask(path)
                    self.assertEqual("result" in reply, fine, reply)
                    if not fine:
                        self.assertIn("outlines", reply["error"]["message"])

    def test_the_spare_font_does_not_depend_on_the_order_of_the_list(self):
        sys.path.insert(0, os.path.dirname(ADAPTER))
        self.addCleanup(sys.path.remove, os.path.dirname(ADAPTER))
        import artwork
        names = ["Wingdings", "Noto Color Emoji", "Zapfino", "Blackadder", "Courier New"]
        for order in (names, names[::-1]):
            listed = "\n".join(f"/fonts/{n}.ttf: '{name} (English, United States)', 0, Normal, 400, Normal" for n, name in enumerate(order))
            with mock.patch.object(artwork, "_usvg", return_value="usvg"), \
                    mock.patch.object(artwork.subprocess, "run", return_value=mock.Mock(stdout=listed)):
                kinds = artwork._any_of_a_kind("a.svg", "b.svg")
            self.assertEqual((kinds["--sans-serif-family"], kinds["--monospace-family"]), ("Blackadder", "Courier New"))

    def test_a_drawing_with_nothing_to_cut_is_refused(self):
        self.assertIn("no shapes", self.ask('<rect width="20" height="20" fill="none"/>')["error"]["message"])
        self.assertIn("large enough", self.ask('<rect width="0.00000001" height="0.00000001"/>')["error"]["message"])

    def test_protocol(self):
        described, unknown, missing = self.call(
            {"method": "describe"}, {"method": "dance"},
            {"method": "invoke", "params": {"capability": "vector.convert.nothing", "inputs": {}, "output_dir": self.tmp}})
        self.assertEqual(described["result"]["bindings"], ["vector.convert.dxf@1", "vector.convert.embroidery@1"])
        self.assertEqual(unknown["error"]["data"]["code"], "protocol.unknown-method")
        self.assertEqual(missing["error"]["data"]["code"], "provider.unsupported")


if __name__ == "__main__":
    unittest.main()
