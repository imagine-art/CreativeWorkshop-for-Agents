import json
import math
import os
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
import zipfile
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestScourAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svg = os.path.join(self.tmp.name, "icon.svg")
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write(
                '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">'
                '<!-- editor comment -->'
                '<rect x="40" y="50" width="60" height="40" fill="#ff0000" stroke="#0000ff"/>'
                '</svg>'
            )

    def tearDown(self):
        self.tmp.cleanup()

    def test_crop_follows_transforms(self):
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg"><g transform="translate(100 50)">'
                    '<rect width="10" height="20" transform="scale(2)"/></g></svg>')
        result = adapter.invoke({
            "capability": "vector.svg.crop-to-content@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {},
            "output_dir": self.tmp.name,
        })
        self.assertEqual(result["outputs"]["vector"]["props"]["viewBox"], "100 50 20 40")

    def test_crop_ignores_defs_and_other_non_rendered_containers(self):
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">'
                    '<defs><rect x="500" y="500" width="100" height="100"/>'
                    '<clipPath id="clip"><rect x="-50" y="-50" width="10" height="10"/></clipPath></defs>'
                    '<symbol id="s"><circle cx="900" cy="900" r="10"/></symbol>'
                    '<rect x="10" y="10" width="20" height="20"/></svg>')
        result = adapter.invoke({
            "capability": "vector.svg.crop-to-content@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {},
            "output_dir": self.tmp.name,
        })
        self.assertEqual(result["outputs"]["vector"]["props"]["viewBox"], "10 10 20 20")

    def test_crop_keeps_artwork_drawn_by_use(self):
        dot = '<defs><circle id="c" cx="100" cy="100" r="50"/></defs>'
        square = '<rect x="10" y="10" width="20" height="20"/>'
        icon = '<symbol id="s" viewBox="0 0 24 24"><rect x="2" y="2" width="20" height="20"/></symbol>'
        for body, expected in (
                (f'{dot}{square}<use href="#c"/>', "10 10 140 140"),
                (f'{dot}{square}<use xlink:href="#c" x="200" y="100"/>', "10 10 340 240"),
                (f'{icon}<use href="#s" x="10" width="240" height="240"/>', "30 20 200 200"),
                (f'{icon}<use href="#s" width="480" height="240"/>', "140 20 200 200"),
                (f'{icon}<use href="#s"/>', "66.6667 66.6667 666.667 666.667"),
                (f'<g id="g">{square}<use href="#g" x="5"/></g>', "10 10 20 20")):
            with self.subTest(body=body):
                with open(self.svg, "w", encoding="utf-8") as f:
                    f.write('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                            f'viewBox="0 0 800 800">{body}</svg>')
                result = adapter.invoke({
                    "capability": "vector.svg.crop-to-content@1",
                    "inputs": {"vector": {"path": self.svg, "format": "svg"}},
                    "settings": {},
                    "output_dir": self.tmp.name,
                })
                self.assertEqual(result["outputs"]["vector"]["props"]["viewBox"], expected)

    def test_crop_keeps_embedded_pictures(self):
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect x="10" y="10" width="10" height="10"/>'
                    '<image x="30" y="30" width="50" height="50" href="photo.png"/></svg>')
        result = adapter.invoke({
            "capability": "vector.svg.crop-to-content@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {},
            "output_dir": self.tmp.name,
        })
        self.assertEqual(result["outputs"]["vector"]["props"]["viewBox"], "10 10 70 70")

    def test_crop_stops_at_runaway_use(self):
        levels = "".join(f'<g id="l{i}"><use href="#l{i - 1}"/><use href="#l{i - 1}"/></g>' for i in range(1, 40))
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg"><defs><rect id="l0" width="1" height="1"/>'
                    f'{levels}</defs><use href="#l39"/></svg>')
        with self.assertRaisesRegex(ValueError, "too many"):
            adapter.invoke({"capability": "vector.svg.crop-to-content@1", "settings": {}, "output_dir": self.tmp.name,
                            "inputs": {"vector": {"path": self.svg, "format": "svg"}}})

    def assertCrops(self, body, expected, root='viewBox="0 0 100 100"'):
        with self.subTest(body=body):
            with open(self.svg, "w", encoding="utf-8") as f:
                f.write(f'<svg xmlns="http://www.w3.org/2000/svg" {root}>{body}</svg>')
            vector = adapter.invoke({"capability": "vector.svg.crop-to-content@1", "settings": {}, "output_dir": self.tmp.name,
                                     "inputs": {"vector": {"path": self.svg, "format": "svg"}}})["outputs"]["vector"]
            self.assertEqual(vector["props"]["viewBox"], expected)
            with open(vector["path"], encoding="utf-8") as f:
                return f.read()

    def test_crop_keeps_the_whole_stroke(self):
        rect = '<rect x="40" y="50" width="60" height="40" {}/>'
        for body, expected in (
                ('<circle cx="50" cy="50" r="20" fill="none" stroke="#000" stroke-width="10"/>', "25 25 50 50"),
                (rect.format('stroke="#000" stroke-width="10"'), "35 45 70 50"),
                (rect.format('rx="8" stroke="#000" stroke-width="10"'), "35 45 70 50"),
                (rect.format('stroke="currentColor"'), "39.5 49.5 61 41"),
                (rect.format(""), "40 50 60 40"),
                (rect.format('stroke-width="10"'), "40 50 60 40"),
                (rect.format('stroke="none" stroke-width="10"'), "40 50 60 40"),
                (rect.format('stroke="transparent" stroke-width="10"'), "40 50 60 40"),
                (rect.format('stroke="#000" stroke-width="0"'), "40 50 60 40"),
                ('<ellipse cx="50" cy="50" rx="30" ry="10" stroke="#000" stroke-width="4"/>', "18 38 64 24")):
            self.assertCrops(body, expected)

    def test_crop_keeps_the_area_a_filter_paints_in(self):
        rect = '<rect x="40" y="40" width="20" height="20" filter="url(#f)"/>'
        for defs, body, expected in (
                # The default region reaches 10% of the box beyond it on every side.
                ('<filter id="f"><feGaussianBlur stdDeviation="3"/></filter>', rect, "38 38 24 24"),
                ('<filter id="f" x="-50%" y="-50%" width="200%" height="200%"/>', rect, "30 30 40 40"),
                ('<filter id="f" x="-0.5" y="-0.5" width="2" height="2"/>', rect, "30 30 40 40"),
                ('<filter id="f" filterUnits="userSpaceOnUse" x="10" y="20" width="60" height="50"/>', rect, "10 20 60 50"),
                ('<filter id="g" x="-50%" y="-50%" width="200%" height="200%"/><filter id="f" href="#g"/>', rect, "30 30 40 40"),
                ('<filter id="f"/>', '<g filter="url(#f)"><rect x="0" y="0" width="10" height="10"/>'
                                     '<rect x="90" y="90" width="10" height="10"/></g>', "-10 -10 120 120"),
                ('<filter id="f"/>', '<rect x="40" y="40" width="20" height="20" style="filter:url(#f)"/>', "38 38 24 24"),
                # No such filter, or none at all: the shapes alone
                ('', rect, "40 40 20 20"),
                ('<filter id="f"/>', '<rect x="40" y="40" width="20" height="20"/>', "40 40 20 20")):
            self.assertCrops(f"<defs>{defs}</defs>{body}", expected)

    def test_crop_measures_filters_in_local_coordinates(self):
        wide = '<filter id="f" x="0" y="0" width="2" height="1"><feFlood/></filter>'
        box = '<rect width="20" height="10" filter="url(#f)"/>'
        self.assertCrops(wide + '<g transform="translate(60 10) rotate(90)">' + box + '</g>', "50 10 10 40")
        self.assertCrops(wide + '<g transform="translate(80 0) scale(-2 3)">' + box + '</g>', "0 0 80 30")
        self.assertCrops(wide + '<g filter="url(#f)" transform="translate(50 0) rotate(90)">'
                         '<rect width="10" height="10" transform="translate(5) scale(2 1)"/></g>', "40 5 10 40")

    def test_crop_resolves_filter_units_before_applying_transforms(self):
        base = '<filter id="base" filterUnits="userSpaceOnUse" x="-5" y="0" width="40" height="12"/>'
        self.assertCrops(base + '<filter id="f" href="#base"/><rect x="0" y="0" width="20" height="10"'
                         ' transform="translate(30 20)" filter="url(#f)"/>', "25 20 40 12")
        rect = '<rect width="20" height="10" filter="url(#f)"/>'
        self.assertCrops('<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="1in" height="12pt"/>'
                         + rect, "0 0 96 16")
        self.assertCrops('<filter id="f" filterUnits="userSpaceOnUse"/>' + rect, "-10 -10 120 120")

    def test_crop_preserves_the_original_percentage_filter_region(self):
        body = ('<filter id="f" filterUnits="userSpaceOnUse" x="10%" y="20%" width="60%" height="40%"><feFlood/></filter>'
                '<rect x="40" y="40" width="20" height="20" filter="url(#f)"/>')
        result = self.assertCrops(body, "20 20 120 40", 'viewBox="0 0 200 100"')
        self.assertNotIn("%", result)
        self.assertEqual(adapter._crop_svg(result, 0)[1], "20 20 120 40")

    def test_crop_measures_each_filtered_use_separately(self):
        defs = '<defs><filter id="f"/><rect id="r" width="20" height="10"/></defs>'
        self.assertCrops(defs + '<use x="20" y="10" href="#r" filter="url(#f)"/>', "18 9 24 12")
        self.assertCrops(defs + '<g filter="url(#f)"><use x="20" y="10" href="#r"/></g>', "18 9 24 12")
        self.assertCrops(defs.replace('id="r"', 'id="r" filter="url(#f)"') +
                         '<use x="10" href="#r"/><use x="70" href="#r"/>', "8 -1 84 12")
        self.assertCrops('<defs><filter id="f"/><symbol id="s" viewBox="0 0 20 10" filter="url(#f)">'
                         '<rect width="20" height="10"/></symbol></defs>'
                         '<use href="#s" x="50" y="20" width="40" height="20"/>', "46 18 48 24")

    def test_crop_reads_css_filters_without_inheriting_them(self):
        defs = '<defs><filter id="Glow"/></defs><style>.fx { filter: url("#Glow") }</style>'
        self.assertCrops(defs + '<rect width="20" height="10" class="fx"/>', "-2 -1 24 12")
        self.assertCrops(defs + '<rect width="20" height="10" class="fx" style="filter:none"/>', "0 0 20 10")
        self.assertCrops(defs + '<g class="fx"><rect width="20" height="10" transform="rotate(90)"/></g>', "-11 -2 12 24")
        self.assertCrops('<filter id="f" href="#g"/><filter id="g" href="#f"/>'
                         '<rect width="20" height="10" filter="url(#f)"/>', "-2 -1 24 12")

    def test_crop_fits_stroke_and_filter_independently(self):
        self.assertCrops('<filter id="f"><feGaussianBlur stdDeviation="1.5"/></filter>'
                         '<rect x="40" y="40" width="60" height="40" filter="url(#f)"'
                         ' fill="blue" stroke="red" stroke-width="20"/>', "30 30 80 60")

    def test_crop_finds_the_stroke_where_it_is_set(self):
        rect = '<rect class="a b" id="r" x="40" y="50" width="60" height="40" {}/>'
        group = '<g stroke="#000" stroke-width="10">{}</g>'
        plain, by4, by10 = "40 50 60 40", "38 48 64 44", "35 45 70 50"
        for body, expected in (
                (rect.format('style="stroke: #000; stroke-width: 10px"'), by10),
                (group.format("<g>" + rect.format("") + "</g>"), by10),
                (group.format(rect.format('stroke-width="4"')), by4),
                (group.format(rect.format('stroke="none"')), plain),
                (group.format(rect.format('stroke-width="inherit"')), by10),
                ('<style>rect{stroke:#000}.b{stroke-width:10}</style>' + rect.format(""), by10),
                ('<style>/* .a{stroke-width:2} */ .x, #r { STROKE: #000; stroke-width: 10 }</style>' + rect.format(""), by10),
                ('<style>&lt;!-- rect{stroke:#000;stroke-width:10} --></style>' + rect.format(""), by10),
                # A comment that is never closed runs to the end.
                ('<style>rect{stroke:#000;stroke-width:4}/* x, rect{stroke-width:10}</style>' + rect.format(""), by4),
                ('<style>g > rect.a{stroke:#000}svg .b{stroke-width:10}</style><g>' + rect.format("") + "</g>", by10),
                ('<style>g rect{stroke:#000}</style>' + rect.format(""), plain),
                ('<style>.a{stroke:#000;stroke-width:10}</style>' + rect.format('stroke-width="2"'), by10),
                ('<style>.a{stroke:#000;stroke-width:2}</style>' + rect.format('style="stroke-width:10"'), by10),
                ('<style>.a{stroke:#000;stroke-width:10!important}</style>' + rect.format('style="stroke-width:2"'), by10),
                ('<style>#r{stroke:#000;stroke-width:10}.a{stroke-width:2}rect{stroke-width:4}</style>' + rect.format(""), by10),
                ('<style>.a{stroke:#000;stroke-width:2}.b{stroke-width:10}</style>' + rect.format(""), by10),
                ('<style>.a{stroke:none}</style>' + rect.format('stroke="#000"'), plain),
                # Whether a media query applies depends on the viewer, so the crop fits both.
                ('<style>.a{stroke:#000;stroke-width:10}@media print{.a{stroke:none}}</style>' + rect.format(""), by10),
                ('<style>.a{stroke:#000}@media (min-width:9px){.a{stroke-width:10}}</style>' + rect.format(""), by10)):
            self.assertCrops(body, expected)
        self.assertCrops(rect.format(""), by10, 'stroke="#000" stroke-width="10"')

    def test_crop_reads_stroke_width_units(self):
        rect = '<rect x="40" y="50" width="60" height="40" stroke="#000" {}/>'
        for width, expected in (
                ("7.5pt", "35 45 70 50"), ("10PX", "35 45 70 50"), ("1e1", "35 45 70 50"), ("2.5mm", "35.2756 45.2756 69.4488 49.4488"),
                ("wide", "39.5 49.5 61 41"), ("", "39.5 49.5 61 41"), ("-4", "39.5 49.5 61 41"), ("4 px 3", "39.5 49.5 61 41")):
            self.assertCrops(rect.format(f'stroke-width="{width}"'), expected)
        self.assertCrops('<g font-size="20">' + rect.format('font-size="50%" stroke-width="1em"') + "</g>", "35 45 70 50")

    def test_crop_keeps_a_percentage_stroke_as_thick_as_it_was(self):
        rect = '<rect x="40" y="50" width="60" height="40" stroke="#000" {}/>'
        for body in (rect.format('stroke-width="10%"'), rect.format('style="fill:red; stroke-width:10%;"'),
                     "<style>rect{stroke-width:10%}</style>" + rect.format("")):
            self.assertIn('stroke-width:10"', self.assertCrops(body, "35 45 70 50"))

    def test_crop_scales_the_stroke_with_the_shape(self):
        rect = '<g transform="{}"><rect x="10" y="10" width="20" height="10" stroke="#000" stroke-width="2" {}/></g>'
        for body, expected in (
                (rect.format("scale(2 3)", ""), "18 27 44 36"),
                (f'<g transform="scale(2)">{rect.format("translate(5) scale(2)", "")}</g>', "46 36 88 48"),
                ('<rect x="-10" y="-10" width="20" height="20" stroke="#000" stroke-width="4" '
                 'transform="translate(50 50) rotate(45)"/>', "33.0294 33.0294 33.9411 33.9411"),
                ('<circle r="10" stroke="#000" stroke-width="4" transform="translate(50 50) rotate(45)"/>', "38 38 24 24"),
                ('<path d="M-10 0a10 10 0 0 0 20 0a10 10 0 0 0-20 0z" stroke="#000" stroke-width="4" '
                 'transform="translate(50 50) rotate(45)"/>', "38 38 24 24"),
                ('<circle r="10" stroke="#000" stroke-width="4" transform="translate(50 50) scale(1 2) rotate(45)"/>', "38 26 24 48"),
                # Some viewers scale a non-scaling stroke all the same, so the crop fits both.
                (rect.format("scale(2)", 'vector-effect="non-scaling-stroke"'), "18 18 44 24"),
                (rect.format("scale(.5)", 'style="vector-effect:non-scaling-stroke"'), "4 4 12 7")):
            self.assertCrops(body, expected)

    def test_crop_passes_the_stroke_through_use(self):
        dot = '<circle id="c" cx="50" cy="50" r="20"/>'
        icon = '<symbol id="s" viewBox="0 0 24 24" stroke-width="2"><rect x="2" y="2" width="20" height="20"/></symbol>'
        for body, expected in (
                (f'<defs>{dot}</defs><use href="#c" stroke="#000" stroke-width="10"/>', "25 25 50 50"),
                (f'<defs><g stroke="#000" stroke-width="10">{dot}</g></defs><use href="#c"/>', "30 30 40 40"),
                (f'<style>defs circle{{stroke:#000}}</style><defs>{dot}</defs><use href="#c" stroke-width="10"/>', "25 25 50 50"),
                (f'{icon}<use href="#s" stroke="#000" width="48" height="48"/>', "2 2 44 44")):
            self.assertCrops(body, expected)

    def test_crop_follows_joins_and_caps(self):
        right, sharp = 'd="M10 10L50 50L90 10"', 'd="M30 10L50 90L70 10"'
        line, dot = 'd="M20 50H80"', 'd="M50 50h0"'
        square = '<rect x="20" y="20" width="60" height="60" stroke="#000" stroke-width="10" stroke-linejoin="{}"/>'
        for attrs, expected in (
                (right, "6.46447 6.46447 87.0711 50.6066"),
                (f'{right} stroke-linejoin="bevel"', "6.46447 6.46447 87.0711 47.0711"),
                (f'{right} stroke-linejoin="round"', "6.46447 6.46447 87.0711 48.5355"),
                (f'{right} stroke-miterlimit="1"', "6.46447 6.46447 87.0711 47.0711"),
                (f'{right} stroke-miterlimit="0"', "6.46447 6.46447 87.0711 50.6066"),
                (sharp, "25.1493 8.78732 49.7014 82.4254"),
                (f'{sharp} stroke-miterlimit="10"', "25.1493 8.78732 49.7014 101.828"),
                (f'{sharp} stroke-linejoin="miter-clip"', "25.1493 8.78732 49.7014 101.213"),
                (line, "20 45 60 10"),
                (f'{line} stroke-linecap="square"', "15 45 70 10"),
                (f'{line} stroke-linecap="round"', "15 45 70 10"),
                ('d="M20 20L80 80" stroke-linecap="round"', "15 15 70 70"),
                ('d="M20 20L80 80" stroke-linecap="square"', "12.9289 12.9289 74.1421 74.1421"),
                (f'{dot} stroke-linecap="round"', "45 45 10 10"),
                (f'{dot} stroke-linecap="square"', "45 45 10 10"),
                ('d="M50 20 20 80H80z"', "11.9098 8.81966 76.1803 76.1803")):
            self.assertCrops(f'<path {attrs} fill="none" stroke="#000" stroke-width="10"/>', expected)
        for join in ("miter", "round", "bevel"):
            self.assertCrops(square.format(join), "15 15 70 70")
        self.assertCrops('<polygon points="50,20 20,80 80,80" stroke="#000" stroke-width="10"/>', "11.9098 8.81966 76.1803 76.1803")
        self.assertCrops('<line x1="20" y1="50" x2="80" y2="50" stroke="#000" stroke-width="10"/>', "20 45 60 10")
        self.assertCrops('<rect width="80" height="80"/><path d="M20 20H60V77" fill="none" stroke="#000" stroke-width="10" '
                         'stroke-linecap="square"/>', "0 0 80 82")

    def test_crop_follows_stroked_curves(self):
        for d, expected in (
                ("M10 50C10 20 90 20 90 50", "5 22.5 90 27.5"),
                ("M10 50Q50 10 90 50", "6.46447 25 87.0711 28.5355"),
                ("M10 50Q20 30 30 50T50 50", "5.52786 35 48.9443 30"),
                ("M10 50C10 40 30 40 30 50S50 60 50 50", "5 37.5 50 25"),
                ("M50 50L50 50L80 50", "50 45 30 10"),
                ("M10 50Q10 20 30 50zT50 50", "5 30 45 25"),  # nothing to mirror after a z, so the last piece is straight
                ("M50 50l-5.7 25.7-16.7 7.8 18.5 29.4 3.9-62.9z", "20.3506 48.9174 34.6398 79.7759")):  # no spike where the sums miss the start by 1e-15
            self.assertCrops(f'<path d="{d}" fill="none" stroke="#000" stroke-width="10"/>', expected)

    def test_crop_keeps_thick_strokes_on_tight_curves(self):
        # Inside a bend tighter than the line, the edge swings out past both ends and every turning point, here to x = 35.987.
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg"><path d="M10 10C30 30 30 30 31 30" fill="none" stroke="#000" '
                    'stroke-width="20"/></svg>')
        result = adapter.invoke({
            "capability": "vector.svg.crop-to-content@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {},
            "output_dir": self.tmp.name,
        })
        x, y, width, height = map(float, result["outputs"]["vector"]["props"]["viewBox"].split())
        self.assertAlmostEqual(x, 2.92893, 4)
        for edge, painted in ((x + width, 35.98669), (y + height, 40)):
            self.assertGreaterEqual(edge, painted)
            self.assertLess(edge, painted + 0.5)

    def test_crop_fits_every_dash(self):
        for attrs, expected in (
                ('d="M20 50H80"', "20 45 60 10"),
                ('d="M20 50H80" stroke-linecap="square"', "15 45 70 10"),
                ('d="M20 50H80" stroke-linecap="round"', "15 45 70 10"),
                # A round cap can end at the corner and reach further than the flat join.
                ('d="M10 10L50 50L90 10" stroke-linejoin="bevel" stroke-linecap="round"', "5 5 90 50")):
            self.assertCrops(f'<path {attrs} stroke-dasharray="5 8" fill="none" stroke="#000" stroke-width="10"/>', expected)

    def test_crop_keeps_markers(self):
        arrow = ('<defs><marker id="a" viewBox="0 0 10 10" refY="5" markerWidth="4" markerHeight="4" {}>'
                 '<path d="M0 0L10 5L0 10z"/></marker></defs>')
        line = '<path d="M20 50H60" stroke="#000" stroke-width="4" {}/>'
        end = line.format('marker-end="url(#a)"')
        both = line.format('marker-start="url(#a)" marker-end="url(#a)"')
        for body, expected in (
                (arrow.format("") + end, "20 42 56 16"),
                (arrow.format('orient="auto-start-reverse"') + both, "4 42 72 16"),
                (arrow.format('markerUnits="userSpaceOnUse"') + end, "20 48 44 4"),
                (arrow.format("") + '<g transform="translate(100 50)">' + end + "</g>", "120 92 56 16"),
                (arrow.format("") + f'<g marker-end="url(#a)">{line.format("")}</g>', "20 42 56 16"),
                (arrow.format("") + "<style>path{marker:url(#a)}</style>" + line.format(""), "20 42 56 16"),
                (arrow.format("") + line.format('marker="url(#a)"'), "20 48 40 4"),  # not an SVG attribute
                (arrow.format("") + line.format('style="stroke:"'), "20 48 40 4")):
            self.assertCrops(body, expected)

    def test_crop_places_mid_markers_on_the_bisector(self):
        body = ('<defs><marker id="a" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">'
                '<rect width="10" height="10"/></marker></defs><path d="M20 50H60V80" marker-mid="url(#a)"/>')
        self.assertCrops(body, "20 50 47.0711 30")

    def test_markers_look_past_repeated_points_for_the_nearest_directions(self):
        vertices = adapter._vertices("M20 50H60" + "h0" * 4096 + "V80")
        self.assertEqual(len(vertices), 4099)
        self.assertEqual(vertices[0], ("start", 20, 50, 0))
        self.assertEqual(vertices[-1], ("end", 60, 80, math.pi / 2))
        self.assertTrue(all(v == ("mid", 60, 50, math.pi / 4) for v in vertices[1:-1]))

    def test_crop_fits_either_angle_where_a_closed_path_joins(self):
        body = ('<defs><marker id="a" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="2" orient="auto">'
                '<rect width="10" height="2"/></marker></defs><path d="M20 20H60V60Z" marker-start="url(#a)"/>')
        self.assertCrops(body, "20 10.7612 40 49.2388")

    def test_crop_keeps_marker_paint_outside_its_viewport(self):
        body = ('<defs><marker id="a" markerUnits="userSpaceOnUse" markerWidth="2" markerHeight="2" {}>'
                '<rect x="-5" y="-5" width="10" height="10"/></marker></defs>'
                '<path d="M20 50H60" marker-end="url(#a)"/>')
        self.assertCrops(body.format(""), "20 50 42 2")
        self.assertCrops(body.format('overflow="visible"'), "20 45 45 10")
        self.assertCrops(body.format('style="overflow:visible"'), "20 45 45 10")
        self.assertCrops(body.format('overflow="auto"'), "20 45 45 10")

    def test_marker_overflow_does_not_inherit_from_ancestor(self):
        body = ('<defs><marker id="a" markerUnits="userSpaceOnUse" markerWidth="2" markerHeight="2">'
                '<rect x="-5" y="-5" width="10" height="10"/></marker></defs>'
                '<path d="M20 50H60" marker-end="url(#a)"/>')
        for root in ('viewBox="0 0 100 100" overflow="visible"',
                     'viewBox="0 0 100 100" style="overflow:visible"'):
            self.assertCrops(body, "20 50 42 2", root=root)
        inherited = body.replace('markerHeight="2">', 'markerHeight="2" overflow="inherit">')
        initial = body.replace('markerHeight="2">', 'markerHeight="2" overflow="initial">')
        root = 'viewBox="0 0 100 100" overflow="visible"'
        self.assertCrops(inherited, "20 45 45 10", root=root)
        self.assertCrops(initial, "20 45 45 10", root=root)

    def test_crop_keeps_markers_on_basic_shapes(self):
        marker = ('<defs><marker id="a" markerUnits="userSpaceOnUse" markerWidth="2" markerHeight="2" refX="2">'
                  '<rect x="-5" y="-5" width="10" height="10"/></marker></defs>')
        for shape, expected in (
                ('<rect x="20" y="20" width="10" height="10" marker-start="url(#a)"/>', "18 20 12 10"),
                ('<circle cx="30" cy="30" r="5" marker-start="url(#a)"/>', "23 25 12 10"),
                ('<ellipse cx="30" cy="30" rx="5" ry="3" marker-start="url(#a)"/>', "23 27 12 6")):
            self.assertCrops(marker + shape, expected)

    CLIP = '<clipPath id="c"><rect x="20" y="20" width="50" height="50"/></clipPath>'
    DOT = '<rect x="50" y="50" width="10" height="10"/>'

    def test_crop_stops_at_a_clip_path_or_mask(self):
        # Every box here and below is where Chrome paints.
        big, clip = '<rect x="-500" y="-500" width="2000" height="2000"/>', self.CLIP
        for body, expected in (
                (f'{clip}<g clip-path="url(#c)">{big}</g>', "20 20 50 50"),
                (f"{clip}<g style=\"clip-path: url('#c')\">{big}</g>", "20 20 50 50"),
                (f'{clip}<style>.k{{clip-path:url(#c)}}</style><g class="k">{big}</g>', "20 20 50 50"),
                (f'{clip}<g transform="translate(5 5) scale(2)" clip-path="url(#c)">{big}</g>', "45 45 100 100"),
                (f'{clip}<g clip-path="url(#c)"><path d="M0 0L200 200" stroke="red" stroke-width="30"/></g>', "20 20 50 50"),
                (f'{clip}<g clip-path="url(#c)">{self.DOT}</g>', "50 50 10 10"),
                (f'{clip}<clipPath id="d"><rect x="40" y="40" width="50" height="50"/></clipPath><g clip-path="url(#c)"><g clip-path="url(#d)">{big}</g></g>', "40 40 30 30"),
                (f'{clip}<clipPath id="d" clip-path="url(#c)"><circle cx="70" cy="70" r="30"/></clipPath><g clip-path="url(#d)">{big}</g>', "40 40 30 30"),
                (f'<defs><rect id="r" width="20" height="20"/></defs><clipPath id="c" transform="translate(5 0)"><use href="#r" x="40" y="40"/></clipPath><g clip-path="url(#c)">{big}</g>', "45 40 20 20"),
                (f'<clipPath id="c"><rect width="9" height="9"/><rect width="90" height="90" display="none"/></clipPath><g clip-path="url(#c)">{big}</g>', "0 0 9 9"),
                (f'{self.DOT}<clipPath id="c"/><g clip-path="url(#c)">{big}</g>', "50 50 10 10"),
                (f'<mask id="m" maskUnits="userSpaceOnUse" x="20" y="20" width="50" height="50">{big}</mask><g mask="url(#m)">{big}</g>', "20 20 50 50"),
                ('<clipPath id="c"><rect width="20" height="20"/></clipPath><defs><rect id="r" width="90" height="90"/></defs><use href="#r" x="50" y="50" clip-path="url(#c)"/>', "50 50 20 20"),
                # not measured, so the whole shape stays
                (f'<clipPath id="c" clipPathUnits="objectBoundingBox"><rect width=".5" height=".5"/></clipPath><g clip-path="url(#c)">{self.DOT}</g>', "50 50 10 10"),
                (f'<clipPath id="c"><text>Hi</text></clipPath><g clip-path="url(#c)">{self.DOT}</g>', "50 50 10 10"),
                (f'<g clip-path="url(#gone)">{self.DOT}</g>', "50 50 10 10"),
                ('<clipPath id="c" clip-path="url(#c)"><rect width="20" height="20"/></clipPath><rect clip-path="url(#c)" width="90" height="90"/>', "0 0 20 20")):
            self.assertCrops(body, expected)

    def test_crop_leaves_out_what_cannot_be_seen(self):
        for hidden in ('<path d="M0 0h90v90H0z" fill="none"/>', '<g fill="none"><path d="M0 0h90v90H0z"/></g>', '<style>.n{fill:none}</style><path class="n" d="M0 0h90v90H0z"/>',
                       '<rect width="90" height="90" fill-opacity="0"/>', '<rect width="90" height="90" fill="transparent"/>', '<rect width="90" height="90" fill="rgba(1, 2, 3, 0)"/>',
                       '<rect width="90" height="90" fill="rgb(1 2 3 / 0%)"/>', '<rect width="90" height="90" fill="#1230"/>', '<rect width="90" height="90" display="none"/>',
                       '<g style="display:none"><rect width="90" height="90" display="inline"/></g>', '<rect width="90" height="90" visibility="hidden"/>',
                       '<g opacity="0"><rect width="90" height="90" opacity="1"/></g>', '<line x2="90" y2="90"/>', '<text y="20" fill="none">Hi</text>',
                       '<path d="M0 0h90" fill="none" stroke="red" stroke-opacity="0"/>', '<defs><path id="p" d="M0 0h90v9" display="none"/></defs><use href="#p"/>'):
            self.assertCrops(self.DOT + hidden, "50 50 10 10")
        for seen in ('<rect width="90" height="90" fill="rgba(1, 2, 3, 0.1)"/>', '<rect width="90" height="90" fill="rgb(1,2,0)"/>', '<rect width="90" height="90" fill="#112200"/>',
                     '<g visibility="hidden"><rect width="90" height="90" visibility="visible"/></g>', '<foreignObject width="90" height="90"/>',
                     '<style>@media print{.a{display:none}}</style><rect class="a" width="90" height="90"/>'):
            self.assertCrops(self.DOT + seen, "0 0 90 90")
        self.assertCrops('<path d="M20 20h50v50H20z" fill="none"/>', "20 20 50 50")  # nothing to see at all, so go by what is there

    def test_crop_retains_css_drop_shadows_without_the_invisible_guide(self):
        guide = '<path d="M0 0h100v100H0z" fill="none"/>'
        shape = '<rect x="20" y="20" width="15" height="10"/>'
        self.assertCrops(guide + '<g style="filter:drop-shadow(20px 10px 0 red)">' + shape + '</g>', '20 20 35 20')
        self.assertCrops(guide + '<style>.s{filter:drop-shadow(20px 10px rgb(255,0,0))}</style>'
                         '<g class="s" transform="scale(2)">' + shape + '</g>', '40 40 70 40')
        stroke = '<rect x="20" y="20" width="15" height="10" fill="none" stroke="red" stroke-width="4" '
        self.assertCrops(guide + stroke + 'style="filter:drop-shadow(-10px -5px blue)"/>', '8 13 29 19')

    def test_crop_keeps_what_may_show_up_later(self):
        for lively in ('<rect width="90" height="90" opacity="0"><animate attributeName="opacity" to="1" dur="1s"/></rect>',
                       '<style>.a{opacity:0} .a:hover{opacity:1}</style><rect class="a" width="90" height="90"/>',
                       '<style>@keyframes x{to{opacity:1}}</style><rect opacity="0" width="90" height="90"/>', '<script/><rect display="none" width="90" height="90"/>'):
            self.assertCrops(self.DOT + lively, "0 0 90 90")

    def test_crop_follows_css_transforms(self):
        box, bar = '<rect width="10" height="10" {}/>', '<rect x="50" y="50" width="40" height="10" {}/>'
        for shape, css, expected in (
                (box, "transform:translate(50px,50px)", "50 50 10 10"), (box, "transform:translateX(1in) scale(200%, 1)", "96 0 20 10"),
                (box, "transform:translate3d(50px,40px,0) scaleX(2)", "50 40 20 10"), (box, "transform:matrix(2,0,0,2,50,40)", "50 40 20 20"),
                (bar, "transform:rotate(.25turn);transform-origin:50px 50px", "40 50 10 40"), (bar, "transform:rotate(90deg);transform-box:fill-box;transform-origin:center", "65 35 10 40"),
                (bar, "transform:translate(100%,200%);transform-box:fill-box", "90 70 40 10"), (box, "translate:50px 60px;rotate:90deg;scale:2", "30 60 20 20"),
                # browsers skip these two, so the attribute counts
                (box.replace("/>", ' transform="translate(5 5)"/>'), "transform:translate(50 50)", "5 5 10 10"), (box.replace("/>", ' transform="translate(5 5)"/>'), "transform:wobble(1px)", "5 5 10 10"),
                (box.replace("/>", ' transform="translate(5 5)"/>'), "transform:none", "0 0 10 10")):
            self.assertCrops(shape.format(f'style="{css}"'), expected)
        self.assertCrops("<style>.a{transform:translate(50px,50px)}</style>" + box.format('class="a"'), "50 50 10 10")
        self.assertCrops(bar.format('transform="rotate(90)" transform-origin="50 50"'), "40 50 10 40")
        self.assertCrops(box.format('style="transform:none"').replace("<rect", '<clipPath id="c"><rect style="transform:translate(5px,5px)" width="9" height="9"/></clipPath><rect clip-path="url(#c)"'), "5 5 5 5")
        # shares of the canvas are written down, because the crop changes the canvas
        for css, expected, matrix in (("transform:translate(50%,25%)", "50 25 10 10", "1,0,0,1,50,25"), ("transform:scale(2);transform-origin:right", "-100 -50 20 20", "2,0,0,2,-100,-50")):
            out = self.assertCrops(box.format(f'style="{css}"'), expected)
            self.assertIn(f"transform:matrix({matrix})!important;transform-origin:0 0!important", out)
        for css, reason in (("transform:rotateX(9deg)", "cannot be measured"), ("transform:translate(var(--x),0)", "cannot be measured"), ("transform:scale(2);transform-origin:calc(1px + 1%)", "transform-origin"),
                            ("transform:scale(2);transform-box:stroke-box", "transform-box")):
            body = box.format(f'style="{css}"')
            with self.subTest(css=css), self.assertRaisesRegex(ValueError, reason):
                adapter._crop_svg(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>', 0)

    def test_crop_places_nested_drawings(self):
        big = '<rect width="500" height="500"/>'
        for body, expected in (
                (f'<svg x="70" y="10" width="20" height="20">{big}</svg>', "70 10 20 20"),
                ('<svg x="50" y="10" width="40" height="20" viewBox="0 0 10 10"><circle cx="5" cy="5" r="5"/></svg>', "60 10 20 20"),
                ('<svg x="50" y="10" width="20" height="20" overflow="visible"><rect width="40" height="30"/></svg>', "50 10 40 30"),
                ('<svg x="50%" width="25%" height="25%"><rect width="100%" height="100%"/></svg>', "50 0 25 25"),
                (f'<symbol id="s" viewBox="0 0 10 10">{big}</symbol><use href="#s" x="50" y="50" width="20" height="20"/>', "50 50 20 20"),
                ('<defs><svg id="s" width="10" height="10" viewBox="0 0 1 1"><rect width="1" height="1"/></svg></defs><use href="#s" x="50" y="50"/>', "50 50 10 10")):
            self.assertCrops(body, expected)
        # without a size it fills the canvas, which the crop changes
        out = self.assertCrops('<symbol id="s" viewBox="0 0 10 10"><rect x="5" y="5" width="2" height="2"/></symbol><use href="#s"/>', "50 50 20 20")
        self.assertIn('<use href="#s" width="100" height="100" />', out)

    def test_crop_reads_units_percentages_and_css_sizes(self):
        for body, expected, kept in (
                ('<rect x="1in" y="1pc" width="2em" height="10"/>', "96 16 32 10", 'x="1in"'), ('<rect width="100%" height="100%"/>', "0 0 100 50", 'width="100" height="50"'),
                ('<circle cx="50%" cy="50%" r="10%"/>', "42.0943 17.0943 15.8114 15.8114", 'cx="50" cy="25" r="7.90569415042"'),
                ('<line x1="10%" y1="10%" x2="50%" y2="50%" stroke="red" stroke-linecap="round"/>', "9.5 4.5 41 21", 'x1="10" y1="5" x2="50" y2="25"'),
                ('<rect style="x:50px;y:20px;width:20px;height:20px"/>', "50 20 20 20", "x:50px"), ('<rect style="width:50%;height:50%"/>', "0 0 50 25", "width:50px!important;height:25px!important"),
                ("<path style=\"d:path('M50 20H70V30')\"/>", "50 20 20 10", "M50"), ('<ellipse cx="50" cy="20" rx="5"/>', "45 15 10 10", 'rx="5"'),
                ('<linearGradient id="g" gradientUnits="userSpaceOnUse"/><rect x="50" width="9" height="9" fill="url(#g)"/>', "50 0 9 9", 'x1="0" y1="0" x2="100" y2="0"')):
            self.assertIn(kept, self.assertCrops(body, expected, root='viewBox="0 0 100 50"'))

    def test_crop_never_cuts_what_chrome_paints(self):
        """Every one of these came out too small, too large or changed at some point. Chrome paints inside each box."""
        for body, expected in (
                ('<rect x="50" y="50" width="10" height="10"/><style>.a{fill:none}.a[data-on]{fill:red}</style><rect class="a" data-on="1" width="90" height="90"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style>.a{opacity:0}.a:not(.off){opacity:1}</style><rect class="a" data-on="1" width="90" height="90"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style>.b rect{display:none}.b rect:first-child{display:block}</style><g class="b"><rect class="a" data-on="1" width="90" height="90"/></g>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style>.a{fill:none}rect+.a{fill:red}</style><rect x="50" y="50" width="10" height="10"/><rect class="a" data-on="1" width="90" height="90"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style>.a{fill:none}:root .a{fill:red}</style><rect class="a" data-on="1" width="90" height="90"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style>.h{display:none}.md\\:b{display:inline}</style><rect class="h md:b" width="90" height="90"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style>@layer b,a;@layer a{.a{fill:red}}@layer b{.a{fill:none}}</style><rect class="a" data-on="1" width="90" height="90"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style>@supports not (display:grid){.a{display:none}}</style><rect class="a" data-on="1" width="90" height="90"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style media="print">.a{display:none}</style><rect class="a" data-on="1" width="90" height="90"/>', "0 0 90 90"),
                ('<style>.a,.b{display:none}@media(min-width:1px){.a{display:inline}}@media(min-width:5000px){.a{display:none}.b{display:inline}}</style><rect class="a" width="90" height="90"/><rect class="b" width="20" height="20"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style>.a{display:none}@media screen{.a{display:inline}}@media print{.a{display:none}}</style><rect class="a" data-on="1" width="90" height="90"/>', "0 0 90 90"),
                ('<style>@media print{.a{width:50%}}</style><rect class="a" x="50" y="50" width="20" height="20"/>', "50 50 100 20"),
                ('<style>@media print{.a{transform:translate(25%,0)}}</style><rect class="a" x="50" y="50" width="20" height="20"/>', "50 50 70 20"),
                ('<clipPath id="a"><rect width="80" height="80"/></clipPath><rect width="60" height="60" clip-path="url(#a)"/><clipPath id="a"><rect width="20" height="20"/></clipPath>', "0 0 60 60"),
                ('<style>.w rect{display:none}</style><defs><g class="w"><rect id="r" width="90" height="90"/></g></defs><rect x="50" y="50" width="10" height="10"/><use href="#r"/>', "0 0 90 90"),
                ('<clipPath id="c"><rect width="5" height="5"/></clipPath><symbol id="s" clip-path="url(#c)" viewBox="0 0 10 10"><rect width="10" height="10"/></symbol><use href="#s" x="50" y="50" width="100" height="100"/>', "50 50 100 100"),
                ('<rect width="9" height="9" style="transform:none;transform-origin:var(--x)"/>', "0 0 9 9"),
                ('<rect x="5" y="5" width="9" height="9" transform="scale(2)" transform-origin="5,5"/>', "10 10 18 18"),
                ('<rect x="5" y="5" width="9" height="9" style="transform:scale(2);transform-origin:foo"/>', "10 10 18 18"),
                ('<rect x="5" y="5" width="9" height="9" style="transform:scale(2);transform-origin:initial"/>', "-90 -90 18 18"),
                ('<g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"><rect x="50" y="50" width="40" height="10"/><text/></g>', "65 35 10 40"),
                ('<clipPath id="c" display="none"><rect width="9" height="9"/></clipPath><rect clip-path="url(#c)" width="90" height="90"/>', "0 0 90 90"),
                ('<mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="100" height="100" style="x:0;width:20px"><rect width="100" height="100" fill="#fff"/></mask><rect mask="url(#m)" width="90" height="90"/>', "0 0 90 90"),
                ('<mask id="m"><rect width="100%" height="100%" fill="#fff"/><circle cx="150" cy="150" r="10" fill="#000"/></mask><circle cx="150" cy="150" r="30" mask="url(#m)" fill="red"/>', "120 120 60 60"),
                ('<pattern id="p" patternUnits="userSpaceOnUse" width="40" height="40"><rect width="10%" height="10%" fill="red"/></pattern><rect x="100" y="100" width="80" height="80" fill="url(#p)"/>', "100 100 80 80"),
                ('<filter id="f" x="0" y="0" width="1" height="1"><feFlood x="55%" y="55%" width="10%" height="10%" flood-color="red"/></filter><rect filter="url(#f)" x="100" y="100" width="80" height="80"/>', "100 100 80 80"),
                ('<style>@keyframes z{to{fill:red}}</style><rect style="transform-origin:center;transform:rotate(90deg)" x="110" y="110" width="40" height="20"/>', "70 110 20 40"),
                ('<style>@keyframes z{to{fill:red}}.s{transform-origin:50% 50%;transform:rotate(90deg);animation:z 1s infinite paused}</style><rect class="s" x="110" y="110" width="40" height="20"/>', "70 110 20 40"),
                ('<path d="M50 100C50 0 150 0 150 100" style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"/>', "62.5 12.5 100 100"),
                ('<g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"><path d="M50 50h80v80H50z" fill="none"/><path d="M50 50h20v10H50z"/></g>', "120 50 10 20"),
                ('<g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"><path d="M50 50h80v80H50z" opacity="0"/><path d="M50 50h20v10H50z"/></g>', "120 50 10 20"),
                ('<g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"><path d="M50 50h80v80H50z" visibility="hidden"/><path d="M50 50h20v10H50z"/></g>', "120 50 10 20"),
                ('<g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"><path d="M50 50h80v80H50z" display="none"/><path d="M50 50h20v10H50z"/></g>', "55 45 10 20"),
                ('<defs><rect id="r" width="40" height="10"/></defs><use href="#r" x="50" y="50" style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"/>', "-35 35 10 40"),
                ('<defs><rect id="r" width="40" height="10"/></defs><g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"><use href="#r" x="50" y="50"/></g>', "65 35 10 40"),
                ('<g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"><rect x="50" y="50" width="40" height="10" transform="rotate(30)"/><path d="M50 100C50 0 150 0 150 100" transform="scale(.5)"/></g>', "1.91987 23.8814 96.9615 61.6987"),
                ('<path d="M50 80A30 10 45 0 1 100 90z" style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"/>', "49.6447 39.6447 40.3553 60.3553"),
                ('<clipPath id="c"><rect width="100%" height="100%"/></clipPath><svg x="20" y="20" width="100" height="100" viewBox="0 0 20 20" overflow="visible"><rect width="30" height="30" clip-path="url(#c)"/></svg>', "20 20 150 150"),
                ('<g font-size="40"><rect x="2rem" y="2rem" width="9" height="9"/></g>', "32 32 9 9"),
                ("<linearGradient id='a' gradientUnits='userSpaceOnUse'><stop stop-color='red'/><stop offset='1' stop-color='blue'/></linearGradient><linearGradient id='b' href='#a' x1='40%' x2='60%'/><rect x='50' y='50' width='100' height='20' fill='url(#b)'/>", "50 50 100 20"),
                ("<linearGradient id='a' gradientUnits='userSpaceOnUse'><stop stop-color='red'/><stop offset='1' stop-color='blue'/></linearGradient><linearGradient id='b' href='#a'/><rect x='50' y='50' width='100' height='20' fill='url(#b)'/>", "50 50 100 20"),
                ('<defs><rect id="r" width="10" height="10"/></defs><use href="#r" style="x:50px;y:50px"/>', "50 50 10 10"),
                ('<rect width="9" height="9" style="translate:50px 50px 0px"/>', "50 50 9 9"),
                ('<rect x="50" width="9" height="20" style="rotate:z 90deg"/>', "-20 50 20 9"),
                ('<rect x="5" y="5" width="9" height="9" style="scale:2 2 1"/>', "10 10 18 18"),
                ('<rect x="50" y="50" width="9" height="9" style="transform:scale(2);transform-origin:50 50"/>', "100 100 18 18"),
                ('<rect width="9" height="9" transform="translate(50 50)" style="transform:initial"/>', "0 0 9 9"),
                ('<symbol id="s" width="20" height="20"><circle cx="10" cy="10" r="20"/></symbol><use href="#s" x="10" y="50"/>', "10 50 20 20"),
                ('<symbol id="s" viewBox="0 0 10 10" overflow="visible"><circle cx="10" cy="10" r="5"/></symbol><use href="#s" x="50" y="50" width="20" height="20"/>', "60 60 20 20"),
                ('<symbol id="s"><circle cx="70" cy="70" r="20"/></symbol><use href="#s" x="10"/>', "60 50 40 40"),
                ('<svg x="20" y="20" width="100" height="100" viewBox="0 0 50 50"><svg x="10" y="10" width="50%" height="50%" viewBox="0 0 1 1"><rect width="100%" height="100%"/></svg></svg>', "40 40 50 50"),
                ('<svg x="20" y="20" width="100" height="50" viewBox="0 0 10 10" preserveAspectRatio="xMidYMid slice"><rect width="10" height="10"/></svg>', "20 20 100 50"),
                ('<clipPath id="c"><rect x="50" y="50" width="10" height="10"/></clipPath><svg x="50" y="50" width="30" height="30" clip-path="url(#c)"><rect width="100" height="100"/></svg>', "50 50 100 100"),
                ('<rect width="5" height="5" x="9" y="9"/><svg opacity="0"><rect width="100" height="100"/></svg>', "9 9 5 5"),
                ('<clipPath id="c"><rect width="20" height="20"/></clipPath><defs><g id="r"><rect clip-path="url(#c)" width="100" height="100"/></g></defs><use href="#r" x="50" y="50"/><use href="#r" x="150" y="50" transform="scale(.5)"/>', "50 25 35 45"),
                ('<clipPath id="c"><rect x="20" y="20" width="10" height="10"/><rect x="90" y="90" width="10" height="10"/></clipPath><rect clip-path="url(#c)" width="200" height="200"/>', "20 20 80 80"),
                ('<clipPath id="c"><rect width="60" height="60"/></clipPath><marker id="a" markerWidth="10" markerHeight="10"><rect width="10" height="10" fill="red"/></marker><path clip-path="url(#c)" d="M20 20L100 100" stroke="#000" marker-end="url(#a)"/>', "19.6464 19.6464 40.3536 40.3536"),
                ('<filter id="f" x="0" y="0" width="1" height="1"><feFlood flood-color="red"/></filter><g filter="url(#f)"><rect x="50" y="50" width="40" height="40" fill="none"/></g>', "50 50 40 40"),
                ('<filter id="f" x="0" y="0" width="1" height="1"><feFlood flood-color="red"/></filter><g filter="url(#f)"><rect x="50" y="50" width="10" height="10"/><rect x="50" y="50" width="40" height="40" opacity="0"/></g>', "50 50 40 40"),
                ('<text x="50" y="50" fill="none">aa<tspan fill="red">Hello</tspan></text>', "46.8 32.4 84 23.2"),
                ('<text x="50" y="50" visibility="hidden">aa<tspan visibility="visible">Hello</tspan></text>', "46.8 32.4 84 23.2"),
                ('<rect x="50" y="50" width="40" height="10" style="transform:scale(2);transform-origin:left"/>', "100 0 80 20"),
                ('<rect x="50" y="50" width="40" height="10" style="transform:scale(2);transform-origin:bottom right"/>', "-100 -100 80 20"),
                ('<rect x="50" y="50" width="40" height="10" style="transform:scale(.5);transform-origin:100% 25%"/>', "125 50 20 5"),
                ('<g style="transform:rotate(90deg);transform-box:fill-box;transform-origin:50% 50%"><rect x="50" y="50" width="40" height="10"/><circle cx="100" cy="60" r="10"/></g>', "70 30 20 60"),
                ('<path d="M0 0h20" stroke="red" stroke-width="10" style="transform:translate(50px,50px) scale(2,1)"/>', "50 45 40 10"),
                ('<circle cx="100" cy="100" r="25%"/><rect x="10" y="10" width="50" height="50" rx="50%"/>', "10 10 140 140"),
                ('<g font-size="20"><rect x="2em" y="2em" width="1em" height="1em"/></g>', "40 40 20 20"),
                ('<circle cx="36pt" cy="36pt" r="10pt"/><line x1="1cm" y1="1cm" x2="2cm" y2="1cm" stroke="red"/>', "34.6667 34.6667 40.9239 26.6667"),
                ('<style>a:hover{fill:red}.b{width:25%}</style><rect class="b" x="50" y="50" height="20"/>', "50 50 50 20"),
                ('<style>a:hover{fill:red}</style><rect x="110" y="110" width="40" height="20" style="transform-origin:center;transform:rotate(90deg)"/>', "70 110 20 40"),
                ('<style>@media (prefers-color-scheme:dark){.q{fill:#fff}}</style><rect x="110" y="110" width="40" height="20" style="transform-origin:center;transform:rotate(90deg)"/>', "70 110 20 40"),
                ('<g id="a"/><g id="a"/><rect x="50" y="50" width="20" height="20" style="transform:translate(25%,25%)"/>', "100 100 20 20"),
                ('<style>a:hover{fill:red}</style><rect x="50%" y="50%" width="10%" height="10%"/>', "100 100 20 20"),
                ('<symbol id="s" viewBox="0 0 24 24"><rect width="24" height="24"/></symbol><g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)"><use href="#s" x="40" y="40" width="24" height="24"/><rect x="40" y="40" width="60" height="4"/></g>', "58 22 24 60"),
                ('<symbol id="s" viewBox="0 0 24 24"><rect width="24" height="24"/></symbol><use style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)" href="#s" x="40" y="40" width="24" height="30"/>', "-40 43 24 24"),
                ('<defs><rect id="r" width="50%" height="50%"/></defs><svg x="50" y="50" width="100" height="100"><use href="#r"/></svg>', "50 50 50 50"),
                ('<symbol id="s" viewBox="0 0 10 10"><rect width="50%" height="50%"/></symbol><use href="#s" x="50" y="50" width="100" height="100"/>', "50 50 50 50"),
                ('<rect x="50" y="50" width="10" height="10"/><rect width="90" height="90" style="opacity:1;opacity:0px"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><rect width="90" height="90" opacity="0em"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><rect width="90" height="90" fill-opacity="0px"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><rect width="90" height="90" style="visibility:visible;visibility:hide"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style type="text/x">.b{fill:none}</style><rect width="90" height="90" class="b"/>', "0 0 90 90"),
                ('<rect x="50" y="50" width="10" height="10"/><style xmlns="urn:x">.b{fill:none}</style><rect width="90" height="90" class="b"/>', "0 0 90 90"),
                ('<text x="20" y="50" style="transform-box:fill-box;transform:translate(10px,0)">Hi</text>', "26.8 32.4 28.8 23.2"),
                ('<symbol id="s"><rect width="60" height="60"/></symbol><symbol id="s"><rect width="9" height="9"/></symbol><use href="#s"/>', "0 0 60 60"),
                ('<rect x="50" y="50" width="20" height="20" style="transform:scale(2);transform-origin:bottom 10px"/>', "100 100 40 40"),
                ('<rect x="50" y="50" width="20" height="20" style="transform:scale(2);transform-origin:20px top"/>', "80 100 40 40"),
                ('<text x="50" y="50" visibility="hidden" fill="none">aa<tspan visibility="visible" fill="red">Hi</tspan></text>', "46.8 32.4 52.8 23.2"),
                ('<clipPath id="c"><rect width="50" height="50"/></clipPath><path clip-path="url(#c)" d="M10 10L99 99" stroke="red" stroke-width="9" vector-effect="non-scaling-stroke"/>', "6.81802 6.81802 43.182 43.182"),
                ('<svg x="50" y="50" width="100" height="100"><clipPath id="c"><rect width="50%" height="50%"/></clipPath><rect width="100" height="100" clip-path="url(#c)"/></svg>', "50 50 50 50"),
                ('<rect x="50" y="50" width="60" height="20" transform="rotate(90)" style="transform-box:fill-box;transform-origin:center;translate:10px"/>', "80 30 20 60"),
        ):
            self.assertCrops(body, expected, root='viewBox="0 0 200 200"')

    def test_crop_writes_down_shares_of_the_canvas(self):
        square, linked = '<rect x="50" y="50" width="20" height="20" fill="url(#g)"/>', '<linearGradient id="a" gradientUnits="userSpaceOnUse"/>'
        for body, kept in (
                ('<radialGradient id="g" gradientUnits="userSpaceOnUse"/>', 'cx="50" cy="50" r="50"'), ('<linearGradient id="g" gradientUnits="userSpaceOnUse" x1="10%" x2="9"/>', 'x1="10" x2="9" y1="0" y2="0"'),
                (linked + '<linearGradient id="g" href="#a" x1="40%"/>', 'href="#a" x1="40" y1="0" x2="100" y2="0"'), ('<linearGradient id="g" x1="10%"/>', 'id="g" x1="10%" />'),
                ('<pattern id="g" patternUnits="userSpaceOnUse" width="10%" height="5%"><rect width="4%" height="9"/></pattern>', 'width="10" height="5"><rect width="4" height="9"'),
                ('<mask id="m" maskUnits="userSpaceOnUse"><rect width="100%" height="100%"/></mask>', 'x="-10" y="-10" width="120" height="120"><rect width="100" height="100"'),
                ('<mask id="m" maskContentUnits="objectBoundingBox"><rect width="50%" height="1"/></mask>', '<rect width="50%" height="1"'),
                ('<filter id="f"><feFlood x="45%"/></filter>', '<feFlood x="45"'), ('<symbol id="s"><rect width="50%" height="9"/></symbol>', '<rect width="50%" height="9"')):
            self.assertIn(kept, self.assertCrops(body + square, "50 50 20 20"))
        spin = '<style>@keyframes z{to{fill:red}}</style><rect x="50" y="50" width="20" height="20" style="transform-origin:center"/>'
        self.assertIn("transform-origin:50px 50px!important", self.assertCrops(spin, "50 50 20 20"))
        self.assertIn("width:25px!important", self.assertCrops('<style>a:hover{fill:red}.b{width:25%}</style><rect class="b" height="9"/>', "0 0 25 9"))
        self.assertNotIn("important", self.assertCrops('<style>@media print{.b{width:25%}}</style><rect class="b" width="9" height="9"/>', "0 0 25 9"))
        self.assertIn('width="50%"', self.assertCrops('<defs><rect id="r" width="50%" height="9"/></defs><svg width="50" height="50"><use href="#r"/></svg>', "0 0 25 9"))
        # nobody knows how large this canvas is, so its shares stay
        self.assertIn('width="100%" height="100%"', self.assertCrops('<rect width="100%" height="100%"/><circle cx="150" cy="150" r="9"/>', "0 0 159 159", root='width="100%" height="100%"'))
        self.assertCrops('<rect x="1234567" width="5" height="5"/>', "1234567 0 5 5")

    def test_crop_reads_every_transform_function(self):
        for css, expected in (("scale3d(2,3,1)", "0 0 20 30"), ("skewX(45deg)", "0 0 20 10"), ("skewY(50grad)", "0 0 10 20"), ("skew(45deg,45deg)", "0 0 20 20"), ("translateY(5px) translateZ(9px)", "0 5 10 10"),
                              ("rotate(100grad)", "-10 0 10 10"), ("rotateZ(1.5707963267949rad)", "-10 0 10 10"), ("rotate(1e999deg)", "0 0 10 10")):
            self.assertCrops(f'<rect width="10" height="10" style="transform:{css}"/>', expected)
        for body in (f'<rect width="{size}" height="9"/>' for size in ("calc(1px + 1%)", "10ex", "5vw")):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "size that cannot be measured"):
                adapter._crop_svg(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>', 0)
        with self.assertRaisesRegex(ValueError, "depends on the font"):
            adapter._crop_svg('<svg xmlns="http://www.w3.org/2000/svg"><text style="transform:scale(2);transform-box:fill-box">Hi</text></svg>', 0)

    def test_crop_is_quick_on_repeated_work(self):
        clip = '<clipPath id="c"><path d="M0 0' + "l1 1 2 -1" * 2500 + 'z"/></clipPath>' + '<rect width="9" height="9" clip-path="url(#c)"/>' * 2000
        boxes = '<g style="transform:rotate(1deg);transform-box:fill-box">' * 40 + '<rect width="9" height="9"/>' + "</g>" * 40
        for body in clip, boxes, f"<style>{'@font-face ' * 20000}</style>", f"<style>{'@keyframes x{' * 20000}</style>":
            started = time.monotonic()
            adapter._crop_svg(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>', 0)
            self.assertLess(time.monotonic() - started, 5)

    def test_colors_in_a_style_block(self):
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg"><style>.a{fill:#f00}'
                    '.b{fill:none; stroke: #FF0000 !important;stroke-width:2}.c{fill:#00f}</style>'
                    '<path class="a" d="M0 0h9v9z"/><path class="b" d="M0 0h9v9z"/><path class="c" d="M0 0h9v9z"/></svg>')
        for source, replaced, expected in (
            ("#ff0000", 2, ".a{fill:#00aa88}.b{fill:none; stroke: #00aa88 !important;stroke-width:2}.c{fill:#00f}"),
            ("", 3, ".a{fill:#00aa88}.b{fill:none; stroke: #00aa88 !important;stroke-width:2}.c{fill:#00aa88}"),
        ):
            with self.subTest(source=source):
                out = adapter.invoke({
                    "capability": "vector.svg.recolor@1",
                    "inputs": {"vector": {"path": self.svg, "format": "svg"}},
                    "settings": {"from_color": source, "to_color": "#00aa88"},
                    "output_dir": self.tmp.name,
                })["outputs"]["vector"]
                self.assertEqual(out["props"]["replaced"], replaced)
                with open(out["path"], encoding="utf-8") as f:
                    self.assertIn(f"<style>{expected}</style>", f.read())
        with open(self.svg, encoding="utf-8") as f:
            self.assertEqual(adapter._properties(f.read())["colors"], 2)

    def test_colors_count_css_values_and_leave_comments_and_strings_alone(self):
        body = ('<style>/* fill:magenta */ .a{fill:red;stroke:blue;color:yellow}'
                '.b{fill:rgb(255 0 0);stroke:green} .d{content:"fill:orange"}</style>'
                '<path class="a" style="--label:&apos;fill:pink;stroke:yellow&apos;;fill:red"/>')
        self.assertEqual(adapter._properties(f'<svg>{body}</svg>')["colors"], 3)
        count, svg = self.recolor(body, {"to_color": "#0000ff"})
        self.assertEqual(count, 5)
        for written in ('/* fill:magenta */', 'color:yellow', 'fill:orange', 'fill:pink;stroke:yellow'):
            self.assertIn(written, svg)

    def recolor(self, body, settings):
        src = os.path.join(self.tmp.name, "spelled.svg")
        with open(src, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9">{body}</svg>')
        vector = adapter.invoke({"capability": "vector.svg.recolor@1", "inputs": {"vector": {"path": src}},
                                 "settings": settings, "output_dir": self.tmp.name})["outputs"]["vector"]
        with open(vector["path"], encoding="utf-8") as f:
            return vector["props"]["replaced"], f.read()

    def optimize(self, body, root="", **settings):
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" {root} viewBox="0 0 9 9">{body}</svg>')
        out = adapter.invoke({"capability": "vector.svg.optimize@1", "inputs": {"vector": {"path": self.svg}},
                              "settings": settings, "output_dir": self.tmp.name})["outputs"]["vector"]["path"]
        with open(out, encoding="utf-8") as f:
            return f.read()

    def test_optimize_keeps_the_colours_of_a_shape_that_is_used_elsewhere(self):
        # Black is the colour a shape has anyway, but here it holds off the red that the use hands down.
        for body, kept in (
                ('<defs><g id="icon"><rect width="5" height="5" fill="#000"/><circle r="2"/></g></defs><use href="#icon" fill="red"/>',
                 ('fill="#000"',)),
                ('<defs><symbol id="icon"><rect width="5" height="5" fill="black" stroke="none"/></symbol></defs>'
                 '<use href="#icon" fill="red" stroke="blue" stroke-width="2"/>', ('fill="#000"', 'stroke="none"')),
                ('<defs><path id="icon" d="M0 0h5v5z" style="fill:#000;opacity:1"/></defs><g fill="red" opacity=".5"><use href="#icon"/></g>',
                 ("#000",)),
                ('<path id="icon" d="M0 0h5v5z" fill-opacity="1" stroke-linecap="butt"/><use href="#icon" x="3" fill-opacity=".3" stroke-linecap="round"/>',
                 ('fill-opacity="1"', 'stroke-linecap="butt"'))):
            with self.subTest(body=body):
                out = self.optimize(body)
                for text in kept:
                    self.assertIn(text, out.split("<use")[0])

    def test_optimize_keeps_the_look_that_a_style_sheet_decides(self):
        # A style attribute wins over the sheet. Turned into fill="red", it would lose to it.
        out = self.optimize('<style>rect{fill:blue}</style><rect width="5" height="5" style="fill:red"/>')
        self.assertIn('style="fill:red"', out)
        out = self.optimize('<style>#r{opacity:.2}</style><rect id="r" width="5" height="5" style="opacity:1;fill:#f00"/>')
        self.assertIn("opacity:1", out)
        # Rules that name a group need the group to be there.
        out = self.optimize('<style>g{fill:red}</style><g><rect width="5" height="5"/></g>')
        self.assertIn("<g><rect", out)
        out = self.optimize('<style>g > circle{fill:orange}</style><g><circle r="3"/></g>')
        self.assertIn("<g><circle", out)
        # Black and no outline hold off what the class would give.
        out = self.optimize('<style>.a{fill:red;stroke:blue}</style><g class="a"><rect width="5" height="5" fill="#000" stroke="none"/></g>')
        self.assertIn('fill="#000"', out)
        self.assertIn('stroke="none"', out)

    def test_optimize_still_drops_what_says_nothing_in_a_plain_drawing(self):
        out = self.optimize('<g><rect width="5" height="5" fill="#000" stroke="none" style="opacity:1"/></g><style> </style>')
        self.assertEqual(out.count("<rect"), 1)
        for text in ("fill=", "stroke=", "opacity", "<g>", "style="):
            self.assertNotIn(text, out)

    def test_optimize_keeps_what_a_plain_href_points_to(self):
        stops = '<stop stop-color="red"/><stop offset="1"/>'
        xlink = 'xmlns:xlink="http://www.w3.org/1999/xlink"'
        for body in ('<defs><circle id="target" r="3"/></defs><use href="#target"/>', '<defs><circle id="target" r="3"/></defs><use href=" #target "/>',
                     '<defs><symbol id="target"><path d="M0 0h3v3"/></symbol></defs><use href="#target"/>',
                     '<defs><path id="target" d="M0 5h9"/></defs><text><textPath href="#target">Hi</textPath></text>',
                     f'<linearGradient id="target">{stops}</linearGradient><linearGradient id="other" href="#target" x2="0"/><path d="M0 0h3v3" fill="url(#other)"/>',
                     f'<defs><linearGradient id="first">{stops}</linearGradient><linearGradient id="target">{stops}</linearGradient>'
                     '<linearGradient id="other" href="#target" x2="0"/></defs><path d="M0 0h3v3" fill="url(#first)"/><path d="M4 0h3v3" fill="url(#other)"/>'):
            for root in ("", xlink):
                for shorten in (False, True):
                    with self.subTest(body=body, root=root, shorten=shorten):
                        root_elem = ET.fromstring(self.optimize(body, root, shorten_ids=shorten).encode())
                        ids = {elem.get("id") for elem in root_elem.iter()}
                        links = [elem.get("href") for elem in root_elem.iter() if elem.get("href")]
                        # A gradient that is used once may be merged into the one that needs it.
                        self.assertTrue(links or body.count("<stop") == sum(elem.tag.endswith("stop") for elem in root_elem.iter()))
                        self.assertLessEqual({link[1:] for link in links}, ids)
                        self.assertNotIn("xlink", ET.tostring(root_elem, encoding="unicode"))
        both = '<defs><circle id="a" r="3"/><circle id="b" r="4"/></defs><use href="#a" xlink:href="#b"/>'
        out = self.optimize(both, xlink)
        self.assertIn('<use xlink:href="#a"/>', out)
        self.assertNotIn('id="b"', out)
        text = '<defs><circle id="a" r="3"/></defs><use href="#a"/><text>write xlink:href="#a" or href="#a"</text><a href="https://example.com"><path d="M0 0h3v3"/></a>'
        self.assertIn('write xlink:href="#a" or href="#a"', self.optimize(text))
        self.assertIn("https://example.com", self.optimize(text))
        ET.fromstring(self.optimize(text).encode())

    def run_on(self, capability, svg, settings=None):
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write(svg)
        out = adapter.invoke({"capability": capability, "inputs": {"vector": {"path": self.svg}},
                              "settings": settings or {}, "output_dir": self.tmp.name})["outputs"]["vector"]["path"]
        return ET.parse(out).getroot()

    def test_optimize_keeps_the_size_of_the_drawing(self):
        body = '<rect x="10" width="50" height="40" fill="red"/>'
        for size, shown, box in (
                ('width="100" height="80"', ("100", "80"), "0 0 100 80"),
                ('width="100px" height="80.5px"', ("100", "80.5"), "0 0 100 80.5"),
                ('width="24" height="24" viewBox="0 0 24 24"', ("24", "24"), "0 0 24 24"),
                ('width="48" height="48" viewBox="0 0 24 24"', ("48", "48"), "0 0 24 24"),
                ('width="20mm" height="10mm" viewBox="0 0 200 100"', ("20mm", "10mm"), "0 0 200 100"),
                ('viewBox="0 0 24 24"', (None, None), "0 0 24 24"),
                ('width="100%" height="80"', (None, "80"), None),
                ('width="0" height="80"', ("0", "80"), None),
                ("", (None, None), None)):
            for content in (body, f'<g id="a">{body}</g><use href="#a" y="20"/>'):
                with self.subTest(size=size, content=content):
                    root = self.run_on("vector.svg.optimize@1", f'<svg xmlns="http://www.w3.org/2000/svg" {size}>{content}</svg>')
                    self.assertEqual(tuple((root.get(name) or "").removesuffix("px") or None for name in ("width", "height")), shown)
                    self.assertEqual(root.get("viewBox"), box)

    def test_optimize_keeps_the_shape_of_a_drawing_far_from_zero(self):
        shape = ((20.5, 30.5), (120.25, 37), (60, 150.75))

        def spots(root):
            """The corners of the path and the middle of the circle, where they show in the viewBox."""
            found, box = [], [float(n) for n in root.get("viewBox").split()]

            def walk(elem, matrix):
                matrix = adapter._compose(matrix, adapter._transform(elem.get("transform")))
                points = [(float(elem.get("cx")), float(elem.get("cy")))] if elem.tag.endswith("circle") else []
                if elem.tag.endswith("path"):
                    points = adapter._path_points(elem.get("d"))[0]
                a, b, c, d, e, f = matrix
                found.extend((a * x + c * y + e - box[0], b * x + d * y + f - box[1]) for x, y in points)
                for child in elem:
                    walk(child, matrix)
            walk(root, adapter._IDENTITY)
            return found

        for name, x, y, box, group in (
                ("near", 0, 0, "0 0 200 200", ""),
                ("a little away", 1000, 700, "1000 700 200 200", ""),
                ("a map", 500000, 4649776, "500000 4649776 200 200", ""),
                ("left and above", -80000, -90000, "-80000 -90000 200 200", ""),
                ("a layer", 0, 10360, "0 0 200 200", "translate(0,-10360)"),
                ("a scaled layer", 500000, 700, "0 0 20 20", "scale(.1) translate(-500000 -700)")):
            with self.subTest(name):
                path = "M" + "L".join(f"{x + px} {y + py}" for px, py in shape) + "z"
                svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="{box}"><g transform="{group}">'
                       f'<path d="{path}"/><circle cx="{x + 150.5}" cy="{y + 150}" r="9"/></g></svg>')
                before, after = spots(ET.fromstring(svg)), spots(self.run_on("vector.svg.optimize@1", svg))
                self.assertEqual(len(before), 4)
                self.assertEqual(len(before), len(after))
                size = float(box.split()[2])
                for old, new in zip(before, after):
                    self.assertLess(math.dist(old, new), size / 1000)

    def test_optimize_keeps_detail_that_only_one_direction_has(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="{}">{}</svg>'
        line = '<path fill="none" stroke="red" d="M20000 {0}.66L40000 {0}.32"/>'
        for box, body, expected in (
                ("0 0 800 200", '<g transform="matrix(.01 0 0 -10 0 10250)">' + line.format(1015) + "</g>", "1015.66"),     # a pressure chart
                ("0 5000 60000 40", line.format(5015), "5015.66"),
                ("0 0 60000 40", line.format(15), "15.66"),
                ("0 0 200 200", '<svg x="-500000" width="500200" height="200"><path d="M500020.5 9h9v9"/></svg>', "500020.5"),
                ("0 0 200 200", '<defs><path id="a" d="M500020.5 9h9v9"/></defs><use href="#a" x="-500000"/>', "500020.5")):
            with self.subTest(box=box):
                self.assertIn(expected, ET.tostring(self.run_on("vector.svg.optimize@1", svg.format(box, body)), encoding="unicode"))

    def test_optimize_accepts_an_entity_from_a_dtd_outside_the_file(self):
        root = self.run_on("vector.svg.optimize@1", '<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">'
                           '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><title>A&nbsp;B</title><path d="M1 1h5v5"/></svg>')
        self.assertEqual(len(root.findall("{http://www.w3.org/2000/svg}path")), 1)

    def test_optimize_spends_no_digits_on_a_drawing_near_zero(self):
        for box, group in (("0 0 200 200", ""), ("-100 -100 200 200", ""), ("0 0 200 200", "translate(0,-150)"),
                           ("0 0 200 200", "rotate(30 100 100)"), ("0 0 200 200", "scale(.001)"), ("0 0 90000 90000", ""),
                           ("0 0 200 200", "scale(0)"), ("0 0 40 40", "translate(0,-60)")):
            with self.subTest(box=box, group=group):
                svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}"><g transform="{group}"><path d="M12.34567 1h5"/></g></svg>'
                self.assertIn("12.35", ET.tostring(self.run_on("vector.svg.optimize@1", svg), encoding="unicode"))
    def test_crop_counts_only_the_part_of_a_switch_that_shows(self):
        art = '<rect x="60" y="70" width="30" height="20"/>'
        all_of_it = '<rect width="200" height="200"/>'
        placeholder = '<foreignObject requiredExtensions="http://ns.adobe.com/AdobeIllustrator/10.0/" x="0" y="0" width="1" height="1"/>'
        for body, expected in (
                (f"<switch>{placeholder}<g>{art}</g></switch>", "60 70 30 20"),             # as Illustrator saves it
                (f"<switch><!-- a note -->{placeholder}{art}{all_of_it}</switch>", "60 70 30 20"),
                (f"<switch>{art}{all_of_it}</switch>", "60 70 30 20"),
                (f'<switch><rect systemLanguage="de" x="50" y="70" width="9" height="9"/>{art}{all_of_it}</switch>', "50 70 40 20"),
                (f'<switch><g requiredExtensions="">{all_of_it}</g>{art}{all_of_it}</switch>', "60 70 30 20"),
                (f"{placeholder}{art}", "60 70 30 20"),
                (f'<switch><g display="none">{all_of_it}</g>{all_of_it}</switch>{art}', "60 70 30 20"),
                (f'<foreignObject requiredExtensions="http://www.w3.org/1999/xhtml" x="10" y="70" width="9" height="20"/>{art}', "10 70 80 20"),
                (f"<g>{art}{all_of_it}</g>", "0 0 200 200")):
            with self.subTest(body=body):
                root = self.run_on("vector.svg.crop-to-content@1", f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">{body}</svg>')
                self.assertEqual([float(n) for n in root.get("viewBox").split()], [float(n) for n in expected.split()])

    def test_crop_keeps_every_part_of_a_switch_that_some_viewer_shows(self):
        fallback = '<rect x="150" y="150" width="40" height="40"/>'
        for first in ('<x:g xmlns:x="http://ns.adobe.com/AdobeIllustrator/10.0/"/>', '<p xmlns="http://www.w3.org/1999/xhtml"/>',
                      "<title>Art</title>", "<metadata/>", "<style/>", "<unknown/>", '<rect width="9" height="9" requiredExtensions=" "/>',
                      '<rect x="60" y="70" width="9" height="9" requiredFeatures="any"/>',
                      '<foreignObject x="60" y="70" width="1" height="1" style="overflow:visible"/>',
                      '<g requiredExtensions="http://www.w3.org/1999/xhtml"/>'):
            with self.subTest(first=first):
                root = self.run_on("vector.svg.crop-to-content@1", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
                                   f'<circle cx="65" cy="75" r="5"/><switch>{first}{fallback}</switch></svg>')
                self.assertEqual([float(n) for n in root.get("viewBox").split()], [60, 70, 130, 120])

    def test_crop_turns_a_switch_around_the_middle_of_what_shows(self):
        art = '<rect x="60" y="90" width="100" height="20"/>'
        hidden = '<rect width="1" height="1" requiredExtensions="http://ns.adobe.com/AdobeIllustrator/10.0/"/>'
        for body in (f'<switch>{art}<rect width="200" height="9"/></switch>', f"<switch>{hidden}{art}</switch>", hidden + art):
            with self.subTest(body=body):
                root = self.run_on("vector.svg.crop-to-content@1", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
                                   f'<g style="transform-box:fill-box;transform-origin:center;transform:rotate(90deg)">{body}</g></svg>')
                for got, wanted in zip(map(float, root.get("viewBox").split()), (100, 50, 20, 100)):
                    self.assertAlmostEqual(got, wanted, places=3)

    def test_crop_keeps_the_scale_of_the_drawing(self):
        body = '<rect x="20" y="30" width="100" height="50"/>'
        for root, expected in (
                ('width="20mm" height="10mm" viewBox="0 0 200 100"', (37.7953, 18.8976)),       # 10 by 5 mm
                ('width="400" height="200" viewBox="0 0 200 100"', (200, 100)),
                ('width="50px" height="25px" viewBox="0 0 200 100"', (25, 12.5)),
                ('width="1in" viewBox="0 0 200 100"', (48, 24)),
                ('height="200" viewBox="0 0 200 100"', (200, 100)),
                ('width="400" height="100" viewBox="0 0 200 100"', (100, 50)),                  # the smaller scale fits
                ('width="400" height="100" viewBox="0 0 200 100" preserveAspectRatio="xMidYMid slice"', (200, 100)),
                ('width="400" height="100" viewBox="0 0 200 100" preserveAspectRatio="none"', (200, 50)),
                ('width="100%" height="100%" viewBox="0 0 200 100"', (100, 50)),
                ('viewBox="0 0 200 100"', (100, 50)), ('width="200" height="100"', (100, 50)), ("", (100, 50))):
            with self.subTest(root=root):
                out = self.run_on("vector.svg.crop-to-content@1", f'<svg xmlns="http://www.w3.org/2000/svg" {root}>{body}</svg>')
                self.assertEqual(out.get("viewBox"), "20 30 100 50")
                for name, size in zip(("width", "height"), expected):
                    self.assertAlmostEqual(float(out.get(name)), size, places=3)

    def test_crop_fits_small_and_thin_artwork(self):
        # The canvas was never smaller than one unit each way, so small artwork sat in a corner of it.
        for root, body, padding, box, size in (
                ('viewBox="0 0 1 1"', '<rect x="0.2" y="0.3" width="0.4" height="0.2"/>', 0, "0.2 0.3 0.4 0.2", (0.4, 0.2)),
                ('viewBox="0 0 1 1"', '<rect x="0.2" y="0.3" width="0.4" height="0.2"/>', 0.05, "0.15 0.25 0.5 0.3", (0.5, 0.3)),
                # A page in inches with a small mark on it: half an inch is 48 pixels.
                ('width="8.5in" height="11in" viewBox="0 0 8.5 11"', '<circle cx="4" cy="5" r="0.25"/>', 0,
                 "3.75 4.75 0.5 0.5", (48, 48)),
                ('viewBox="0 0 100 100"', '<rect x="20" y="30" width="60" height="0.5"/>', 0, "20 30 60 0.5", (60, 0.5)),
                ('viewBox="0 0 100 100"', '<path d="M20 30H80" stroke="black" stroke-width="0.2"/>', 0,
                 "20 29.9 60 0.2", (60, 0.2)),
                ('viewBox="0 0 11000 100"', '<rect x="20" y="30" width="10000" height="2"/>', 0,
                 "20 30 10000 2", (10000, 2)),
                ('viewBox="0 0 100 11000"', '<rect x="20" y="30" width="2" height="10000"/>', 0,
                 "20 30 2 10000", (2, 10000)),
                # A map in degrees: the numbers keep the digits that artwork of this size needs.
                ('viewBox="-180 -90 360 180"', '<path d="M12.345678 45.678901l0.004 0 0 0.003z"/>', 0,
                 "12.345678 45.678901 0.004 0.003", (0.004, 0.003)),
                ('viewBox="0 0 2000 2000"', '<rect x="333.33333" y="100.123456" width="700.5" height="300.25"/>', 0,
                 "333.333 100.123 700.5 300.25", (700.5, 300.25))):
            with self.subTest(root=root, body=body, padding=padding):
                out = self.run_on("vector.svg.crop-to-content@1", f'<svg xmlns="http://www.w3.org/2000/svg" {root}>{body}</svg>',
                                  {"padding": padding})
                self.assertEqual(out.get("viewBox"), box)
                for name, wanted in zip(("width", "height"), size):
                    self.assertAlmostEqual(float(out.get(name)), wanted, places=6)

    def test_crop_gives_artwork_without_a_size_a_canvas_around_it(self):
        # A canvas with no width or no height shows nothing, so a line with no width gets a little room on both
        # sides of it, and a single point gets one unit around it.
        for body, padding, box in (('<path d="M20 30H80"/>', 0, (20, 29.97, 60, 0.06)),
                                   ('<path d="M20 30V130"/>', 0, (19.95, 30, 0.1, 100)),
                                   ('<path d="M20 30H80"/>', 2, (18, 28, 64, 4)),
                                   ('<path d="M20 30z"/>', 0, (19.5, 29.5, 1, 1)),
                                   ('<path d="M20 30z"/>', 0.25, (19.75, 29.75, 0.5, 0.5))):
            with self.subTest(body=body, padding=padding):
                out = self.run_on("vector.svg.crop-to-content@1",
                                  f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">{body}</svg>', {"padding": padding})
                made = [float(number) for number in out.get("viewBox").split()]
                for number, wanted in zip(made, box):
                    self.assertAlmostEqual(number, wanted, places=6)
                self.assertTrue(made[2] > 0 and made[3] > 0)

    def test_optimize_opens_no_other_file(self):
        photo = os.path.join(self.tmp.name, "photo.png")
        with open(photo, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
        with mock.patch("urllib.request.urlopen") as opened:
            for link in (photo, "photo.png", "https://example.com/photo.png"):
                for name in ("href", "xlink:href"):
                    with self.subTest(link=link, name=name):
                        self.assertIn(f'href="{link}"', self.optimize(f'<image {name}="{link}"/>', 'xmlns:xlink="http://www.w3.org/1999/xlink"'))
        opened.assert_not_called()

    def test_optimize_accepts_any_prefix_for_xlink(self):
        out = self.optimize('<defs><circle id="target" r="3"/></defs><use xl:href="#target"/>', 'xmlns:xl="http://www.w3.org/1999/xlink"', shorten_ids=True)
        self.assertEqual(ET.fromstring(out.encode())[-1].get("{http://www.w3.org/1999/xlink}href"), "#a")
        ET.fromstring(self.optimize('<circle id="target" r="3"/><use href="#target" xl:href="#target"/>', 'xmlns:xl="http://www.w3.org/1999/xlink"',
                                    shorten_ids=True).encode())

    def test_shortened_ids_leave_names_that_a_style_sheet_uses(self):
        square = '<rect id="square" width="5" height="5"/>'
        for body in (f"<style>#square{{fill:red}}</style>{square}", f'{square}<circle r="2"><set attributeName="r" to="3" begin="square.click"/></circle>',
                     f'<g aria-labelledby="square">{square}</g>',
                     '<style>.a{fill:url("#square")}</style><defs><linearGradient id="square"><stop/></linearGradient></defs><path class="a" d="M0 0h3v3"/>'):
            with self.subTest(body=body):
                self.assertIn('id="square"', self.optimize(body, shorten_ids=True))
        self.assertIn('id="a"', self.optimize('<style>.a{fill:url(#square)}</style><defs><linearGradient id="square"><stop/></linearGradient></defs>'
                                              '<path class="a" d="M0 0h3v3"/>', shorten_ids=True))

    def test_recolor_icons_that_follow_the_text_colour(self):
        icon = '<g fill="none" stroke="currentColor"><path d="M1 1h7v7"/></g>'
        for settings, count, expected in (({"to_color": "#0000ff"}, 1, '<g fill="none" stroke="#0000ff">'),
                                          ({"from_color": "#ff0000", "to_color": "#0000ff"}, 0, '<g fill="none" stroke="currentColor">'),
                                          ({"from_color": "black", "to_color": "#0000ff"}, 1, 'viewBox="0 0 9 9" color="#0000ff">')):
            with self.subTest(settings=settings):
                replaced, svg = self.recolor(icon, settings)
                self.assertEqual(replaced, count)
                self.assertIn(expected, svg)
        for body in ('<g color="red"><path fill="currentColor"/></g>', '<g style="color: red"><path fill="currentColor"/></g>',
                     "<style>g{color:red}</style><g><path fill='currentColor'/></g>"):
            with self.subTest(body=body):
                replaced, svg = self.recolor(body, {"from_color": "#f00", "to_color": "#0000ff"})
                self.assertEqual((replaced, "red" in svg, svg.count("#0000ff")), (1, False, 1))

    def test_recolor_shapes_that_are_black_by_default(self):
        root = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"'
        for body in ('<path d="M0 0h9"/>', '<g><text>Hi</text></g>', '<path stroke="none" fill-rule="evenodd"/>',
                     '<style>.a{fill:none}.b{fill-opacity:1}</style><path class="b"/>', '<style>path.a, #x .b{fill:none}/* .c{fill:blue} */</style><path class="c"/>',
                     "<style>g .x{fill:none;stroke:none}</style><g class='x'><path/></g>",
                     "<style>g > .x{fill:none}</style><g><a><path class='x'/></a></g>",
                     "<style>.a + .x{fill:none}</style><path class='x'/>",
                     '<defs><path id="p"/></defs><use href="#p"/>', '<symbol id="s"><path/></symbol><use href="#s"/>'):
            for source in ("", "#000", "black"):
                with self.subTest(body=body, source=source):
                    self.assertTrue(self.recolor(body, {"from_color": source, "to_color": "#0000ff"})[1].startswith(f'{root} fill="#0000ff">'))
            self.assertEqual(self.recolor(body, {"from_color": "#f00", "to_color": "#0000ff"})[0], 0)
        for body in ('<path fill="none"/>', '<g style="fill: none"><path/></g>', "<style>.a{fill:none}</style><path class='x a'/>", "<g/>",
                     "<style>g .x{fill:none;stroke:none}</style><g><path class='x'/></g>", "<style>svg{fill:none}</style><path/>",
                     "<style>.a + .x{fill:none}</style><g class='a'/><path class='x'/>",
                     '<text><tspan fill="none">x</tspan></text>', '<defs><path id="p"/></defs><use href="#p" fill="none"/>', '<use id="u" href="#u"/>',
                     '<clipPath id="c"><path/></clipPath>', '<path fill="url(#a)"/>'):
            with self.subTest(body=body):
                count, svg = self.recolor(body, {"to_color": "#0000ff"})
                self.assertEqual(count, 0)
                self.assertTrue(svg.startswith(root + ">"))

    def test_recolor_leaves_masks_alone(self):
        mask = '<mask id="m"{}><rect width="9" height="9" fill="#fff" /><circle r="3" /></mask>'
        for source in ("", "#fff", "#000"):
            _, svg = self.recolor(mask.format("") + '<path mask="url(#m)" />', {"from_color": source, "to_color": "#0000ff"})
            self.assertIn(mask.format("" if source == "#fff" else ' fill="#000000"'), svg)
        _, svg = self.recolor('<g fill="#fff"><mask id="m"><rect /></mask></g><path mask="url(#m)" />', {"from_color": "#000", "to_color": "#0000ff"})
        self.assertIn('<mask id="m">', svg)
        _, svg = self.recolor('<style>.a{fill:#FFF;}</style><mask id="m"><rect class="a" /></mask><path class="a" />', {"to_color": "#0000ff"})
        self.assertIn('.a{fill:#0000ff;}', svg)
        self.assertIn('<rect class="a" style="fill:#FFF" />', svg)

        for sheet in ("@media print{.a{fill:#000}}", ".a:hover{fill:#000}", ".dark rect{fill:#000}", "rect{fill:#000}", ":root{fill:#000}"):
            with self.subTest(sheet=sheet):
                _, svg = self.recolor(f'<style>.a{{fill:#fff}}{sheet}</style><mask id="m"><rect class="a" /></mask><path fill="red" />',
                                      {"from_color": "red", "to_color": "#0000ff"})
                self.assertIn('<rect class="a" />', svg)

    def test_recolor_counts_only_colours_that_paint(self):
        self.assertEqual(self.recolor('<path style="color:#000;fill:red"/>', {"from_color": "#000", "to_color": "#0000ff"})[0], 0)

    def test_recolor_is_quick_on_a_long_style_sheet(self):
        for sheet in ("a" * 200_000, "@import url(data:text/css;base64," + "A" * 200_000 + ");.a{fill:red}", "/*" * 100_000, "{" * 200_000):
            started = time.monotonic()
            self.recolor(f"<style>{sheet}</style><path/>", {"to_color": "#0000ff"})
            self.assertLess(time.monotonic() - started, 5)

    def test_recolor_matches_every_spelling_of_a_colour(self):
        spellings = ("#f00", "#F00F", "#ff0000", "#FF0000ff", "red", "Red", "rgb(255,0,0)", "rgb( 255 , 0 , 0 )",
                     "rgb(255 0 0)", "rgb(100%, 0%, 0%)", "rgba(255, 0, 0, 1)", "rgb(255 0 0 / 100%)", "hsl(0, 100%, 50%)", "HSL(360deg 100% 50%)",
                     "hsla(-1turn, 100%, 50%, 1)", "hsl(400grad 100% 50% / 1)")
        for wanted in spellings:
            for written in spellings:
                with self.subTest(wanted=wanted, written=written):
                    body = f'<style>.a{{fill:{written}}}</style><path fill="{written}" style="stroke: {written}"/>'
                    count, svg = self.recolor(body, {"from_color": wanted, "to_color": "#0000ff"})
                    self.assertEqual((count, svg.count("#0000ff")), (3, 3))

    def test_recolor_leaves_other_colours_as_written(self):
        others = ("none", "currentColor", "inherit", "url(#red)", "rgba(255, 0, 0, 0.5)", "#ff000080", "#f008",
                  "rgb(255/0/0)", "rgb(255,,0,0)", "rgb(255, 0 0)", "rgba(255, 0, 0, NaN)",
                  "rgb(255 0 0 1)", "rgb(255 0 0 / 1 /)", "rgb(254, 0, 0)", "darkred", "rgb(var(--r))", "rgb()", "rgb(255, 0)", "rgb(a, b, c)", "#ff00", "#ff00000",
                  "hsl(0, 100%, 50%, .5)", "hsl(1 100% 50%)", "hsl(red 100% 50%)", "hsl(0deg)", "hsl(0 100%x 50%)", "hsl(var(--h) 100% 50%)")
        for other in others:
            with self.subTest(other=other):
                count, svg = self.recolor(f'<path fill="{other}"/>', {"from_color": "#ff0000", "to_color": "#0000ff"})
                self.assertEqual(count, 0)
                self.assertIn(f'fill="{other}"', svg)

    def test_optimize_recolor_crop(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r1 = adapter.invoke({
            "capability": "vector.svg.optimize@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {"precision": 3, "strip_comments": True},
            "output_dir": out_dir,
        })
        with open(r1["outputs"]["vector"]["path"], encoding="utf-8") as f:
            opt = f.read()
        self.assertNotIn("editor comment", opt)

        r2 = adapter.invoke({
            "capability": "vector.svg.recolor@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {"from_color": "#ff0000", "to_color": "#00aa88"},
            "output_dir": out_dir,
        })
        with open(r2["outputs"]["vector"]["path"], encoding="utf-8") as f:
            rec = f.read()
        self.assertIn("#00aa88", rec)

        r3 = adapter.invoke({
            "capability": "vector.svg.crop-to-content@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {"padding": 5},
            "output_dir": out_dir,
        })
        self.assertEqual(r3["outputs"]["vector"]["props"]["viewBox"], "34.5 44.5 71 51")

    def test_declared_encoding_is_honoured(self):
        body = ('<svg xmlns="http://www.w3.org/2000/svg"><title>Caf\u00e9\\new</title>'
                '<rect width="5" height="5"/></svg>')
        for name, codec in (
            ("ISO-8859-1", "latin-1"), ("windows-1252", "cp1252"),
            ("UTF-16", "utf-16"), ("UTF-16LE", "utf-16-le"), ("UTF-16BE", "utf-16-be"),
            # The byte order mark wins over an incorrect declaration.
            ("ISO-8859-1", "utf-8-sig"), ("ISO-8859-1", "utf-16"),
            # Python transforms are not XML character encodings.
            ("unicode_escape", "utf-8"), ("base64", "utf-8"),
        ):
            gap = " " * 220 if codec == "cp1252" else " "
            data = f'<?xml version="1.0"{gap}encoding="{name}"?>{body}'.encode(codec)
            with open(self.svg, "wb") as f:
                f.write(data)
            for op in ("optimize", "recolor", "crop-to-content"):
                with self.subTest(name=name, codec=codec, op=op):
                    result = adapter.invoke({
                        "capability": f"vector.svg.{op}@1",
                        "inputs": {"vector": {"path": self.svg, "format": "svg"}},
                        "settings": {},
                        "output_dir": self.tmp.name,
                    })["outputs"]["vector"]
                    with open(result["path"], encoding="utf-8") as f:
                        out = f.read()
                    self.assertIn("Caf\u00e9\\new", out)
                    self.assertNotIn(name, out)
                    if op == "optimize":
                        self.assertEqual(result["props"]["bytes_in"], len(data))

    def assertHolds(self, body, left, top, right, bottom, room=60):
        """The crop holds this box, which a browser reported for the text, and is not much larger."""
        x, y, width, height = map(float, adapter._crop_svg(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">{body}</svg>', 0)[1].split())
        for gap in (left - x, top - y, x + width - right, y + height - bottom):
            with self.subTest(body=body, crop=(x, y, x + width, y + height)):
                self.assertGreaterEqual(gap, -0.01)
                self.assertLess(gap, room)

    def test_crop_keeps_text(self):
        self.assertHolds('<rect x="40" y="40" width="20" height="20"/><text x="40" y="80" font-size="16">Hello</text>',
                         39, 40, 75.5, 83, room=24)
        text = '<text x="50" y="50" font-size="20" font-family="Verdana" text-anchor="{}">Hello World</text>'
        for anchor, left in ("start", 50), ("middle", -7.25), ("end", -64.5):
            self.assertHolds(text.format(anchor), left, 30, left + 114.5, 54)
        self.assertHolds('<text x="50" y="50" text-anchor="end">\n   some\n   text   \n  </text>', -11.8, 36, 50.6, 53)
        self.assertHolds('<text x="50" y="50">\u65e5\u672c\u8a9e</text>', 50, 36, 99, 53)

    def test_crop_does_not_widen_right_to_left_letters_to_the_other_side(self):
        # A browser draws these to the right of x = 100, or to the left of it when anchored at the end.
        svg = ('<svg xmlns="http://www.w3.org/2000/svg"><text x="100" y="50" font-size="20" text-anchor="{}">'
               '\u0633\u0644\u0627\u0645</text></svg>')
        for anchor, left, right in ("start", 100, 128), ("end", 72, 100):
            x, _, width, _ = map(float, adapter._crop_svg(svg.format(anchor), 0)[1].split())
            self.assertLessEqual(x, left)
            self.assertGreaterEqual(x + width, right)
            if anchor == "start":
                self.assertGreaterEqual(x, left - 10, "nothing is drawn to the left of the start")
            else:
                self.assertLessEqual(x + width, right + 10, "nothing is drawn to the right of the end")

    def test_crop_respects_direction_on_a_positioned_span(self):
        for attr in ('direction="rtl"', 'style="direction:rtl"'):
            with self.subTest(attr=attr):
                svg = ('<svg xmlns="http://www.w3.org/2000/svg" font-size="20"><text>'
                       f'<tspan x="100" y="50" {attr}>\u0633\u0644\u0627\u0645</tspan></text></svg>')
                x, _, width, _ = map(float, adapter._crop_svg(svg, 0)[1].split())
                self.assertLessEqual(x, 72)
                self.assertGreaterEqual(x + width, 100)

    def test_crop_reads_the_size_of_text_wherever_it_is_set(self):
        for body in ('<text x="5" y="50" font-size="48">Wide</text>', '<g font-size="48"><text x="5" y="50">Wide</text></g>',
                     '<text x="5" y="50" style="font: bold 48px/1.2 Arial">Wide</text>',
                     '<style>.t{font-size:3rem}</style><text class="t" x="5" y="50">Wide</text>',
                     '<text x="5" y="50" font-size="xxx-large">Wide</text>',
                     '<text transform="translate(5 50) scale(3)">Wide</text>'):
            self.assertHolds(body, 5, 7, 107, 60, room=70)

    def test_crop_keeps_comma_separated_letter_rotations(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><text x="50" y="70" font-size="40" rotate="{}">AW</text></svg>'
        self.assertEqual(adapter._crop_svg(svg.format("0,90"), 0)[1], adapter._crop_svg(svg.format("0 90"), 0)[1])

    def test_crop_follows_the_parts_of_a_text(self):
        self.assertHolds('<text x="10" y="20">One<tspan x="10" dy="20">Second line</tspan> tail</text>', 10, 6, 110.1, 43, room=70)
        self.assertHolds('<text x="10 60 120" y="20 40 60">ABC</text>', 9, 6, 131, 63, room=12)
        # Browsers start the leftmost letter at x = 50, other viewers the first one.
        self.assertHolds('<text x="50" y="50">Hello<tspan dx="-60" dy="20">back</tspan></text>', 26, 36, 110, 73)
        self.assertHolds('<text x="5" y="50" textLength="180">abc</text>', 5, 36, 185, 53, room=10)
        self.assertHolds('<text x="50" y="50" direction="rtl">hello there</text>', -19, 36, 50, 53, room=130)
        self.assertHolds('<text x="50" y="10" writing-mode="tb">Down</text>', 41.5, 9, 58.5, 50.1)
        self.assertHolds('<defs><path id="p" d="M10 80Q95 10 180 80"/></defs><text><textPath href="#p">Along the curve</textPath></text>',
                         0.6, 30.9, 105.1, 82.9, room=100)

    def test_crop_leaves_room_for_baselines_and_strokes(self):
        text = '<text x="5" y="50" font-size="30" {}>Agj</text>'
        self.assertHolds(text.format('dominant-baseline="hanging"'), 4, 44.6, 50, 77.6)
        self.assertHolds(text.format('dominant-baseline="text-before-edge"'), 4, 50, 50, 83)
        self.assertHolds(text.format('stroke="red" stroke-width="6"'), 4, 23, 50, 56)

    def test_crop_does_not_move_text_placed_in_percent(self):
        body = '<text x="50%" y="50%" text-anchor="middle">Centre</text>'
        self.assertIn('x="100" y="50"', adapter._crop_svg(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">{body}</svg>', 0)[0])
        self.assertHolds(body, 78.7, 36, 121.3, 53)

    def test_text_that_draws_nothing_does_not_change_the_crop(self):
        for text in "<text/>", "<text x='90'> </text>", "<defs><text x='90'>unused</text></defs>":
            self.assertCrops('<rect x="10" y="10" width="20" height="20"/>' + text, "10 10 20 20")

    def test_crop_covers_the_whole_arc(self):
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg"><path d="M10 50a40 40 0 1080 0a40 40 0 10-80 0z"/></svg>')
        result = adapter.invoke({
            "capability": "vector.svg.crop-to-content@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {},
            "output_dir": self.tmp.name,
        })
        self.assertEqual(result["outputs"]["vector"]["props"]["viewBox"], "10 10 80 80")

    def test_properties(self):
        result = adapter.invoke({
            "capability": "vector.analyze.properties@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {},
            "output_dir": self.tmp.name,
        })
        props = result["outputs"]["properties"]["props"]
        self.assertEqual((props["width"], props["elements"], props["colors"]), ("200", 2, 2))


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_svg_validate import SvgValidateTests  # noqa: E402, F401

class TestReactComponent(unittest.TestCase):
    SVG = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!-- drawn in an editor -->\n'
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="24" height="24" viewBox="0 0 24 24">\n'
        '  <defs><clipPath id="c"><rect width="10" height="10"/></clipPath></defs>\n'
        '  <g class="icon" clip-path="url(#c)" fill-rule="evenodd">\n'
        '    <path d="M1 1 L2 2" stroke-width="2" stroke-linecap="round" style="fill: red; stroke-width: 3px; -webkit-foo: 1"'
        ' data-id="x" aria-hidden="true" tabindex="0"/>\n'
        '    <use xlink:href="#c"/>\n'
        '    <text xml:space="preserve" font-size="12">a  b {x} &amp; y</text>\n'
        '  </g>\n'
        '  <style>.a{fill:blue}</style>\n'
        '</svg>\n'
    )

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svg = self.write("arrow-left.svg", self.SVG)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def run_convert(self, path=None, **settings):
        out = tempfile.mkdtemp(dir=self.tmp.name)
        result = adapter.invoke({
            "capability": "vector.convert.react-component@1",
            "inputs": {"vector": {"path": path or self.svg, "format": "svg"}},
            "settings": settings,
            "output_dir": out,
        })
        archive = result["outputs"]["archive"]
        with open(archive["path"], "rb") as f:
            data = f.read()
        with zipfile.ZipFile(archive["path"]) as z:
            names = z.namelist()
            code = z.read(names[0]).decode("utf-8")
            infos = z.infolist()
        return archive, data, names, code, infos

    def fails(self, path, text):
        with self.assertRaises(ValueError) as caught:
            self.run_convert(path)
        self.assertIn(text, str(caught.exception))
        self.assertTrue(getattr(caught.exception, "fix", ""), "the error should say how to fix it")

    def test_typescript_component_from_the_file_name(self):
        archive, _, names, code, _ = self.run_convert()
        self.assertEqual(archive["format"], "zip")
        self.assertEqual(names, ["ArrowLeft.tsx"])
        self.assertEqual(archive["props"]["component"], "ArrowLeft")
        self.assertIn('import * as React from "react";', code)
        self.assertIn("export function ArrowLeft(props: React.SVGProps<SVGSVGElement>) {", code)
        self.assertIn("export default ArrowLeft;", code)
        self.assertIn("{...props}", code)
        self.assertNotIn("<!--", code)
        self.assertNotIn("<?xml", code)

    def test_javascript_component(self):
        _, _, names, code, _ = self.run_convert(typescript=False)
        self.assertEqual(names, ["ArrowLeft.jsx"])
        self.assertIn("export function ArrowLeft(props) {", code)
        self.assertNotIn("SVGProps", code)

    def test_attributes_get_their_react_spelling(self):
        _, _, _, code, _ = self.run_convert()
        for expected in ('className="icon"', 'clipPath="url(#c)"', 'fillRule="evenodd"', 'strokeLinecap="round"',
                         'strokeWidth="2"', 'fontSize="12"', 'xmlSpace="preserve"', 'xlinkHref="#c"',
                         'tabIndex="0"', 'viewBox="0 0 24 24"'):
            self.assertIn(expected, code)
        for leftover in (" class=", "clip-path=", "stroke-linecap=", "xlink:href=", "xml:space=", "fill-rule="):
            self.assertNotIn(leftover, code)

    def test_data_and_aria_attributes_stay_as_written(self):
        _, _, _, code, _ = self.run_convert()
        self.assertIn('data-id="x"', code)
        self.assertIn('aria-hidden="true"', code)

    def test_label_for_becomes_html_for(self):
        path = self.write("form.svg", '<svg xmlns="http://www.w3.org/2000/svg"><foreignObject>'
                          '<label xmlns="http://www.w3.org/1999/xhtml" for="a">Name</label></foreignObject></svg>')
        _, _, _, code, _ = self.run_convert(path)
        self.assertIn('htmlFor="a">Name</label>', code)
        self.assertNotIn(" for=", code)

    def test_inline_style_becomes_a_style_object(self):
        _, _, _, code, _ = self.run_convert()
        self.assertRegex(code, r'style=\{\{\s*WebkitFoo: "1", fill: "red", strokeWidth: "3px"\} as React\.CSSProperties}')
        self.assertNotIn('style="', code)

    def test_typescript_casts_inline_styles_and_javascript_does_not(self):
        path = self.write("typed.svg", '<svg xmlns="http://www.w3.org/2000/svg" style="--brand: #fff; -webkit-foo: 1">'
                          '<rect width="1" height="1" style="fill: red; unknown-property: 2"/></svg>')
        root_style = '{"--brand": "#fff", WebkitFoo: "1"}'
        child_style = '{fill: "red", unknownProperty: "2"}'
        _, _, ts_names, tsx, _ = self.run_convert(path, typescript=True)
        self.assertEqual(ts_names, ["Typed.tsx"])
        self.assertIn("style={" + root_style + " as React.CSSProperties}", tsx)
        self.assertIn("style={" + child_style + " as React.CSSProperties}", tsx)
        _, _, js_names, jsx, _ = self.run_convert(path, typescript=False)
        self.assertEqual(js_names, ["Typed.jsx"])
        self.assertIn("style={" + root_style + "}", jsx)
        self.assertIn("style={" + child_style + "}", jsx)
        self.assertNotIn("as React.CSSProperties", jsx)

    def test_style_keeps_important_custom_properties_and_fonts(self):
        path = self.write("styled.svg", "<svg xmlns=\"http://www.w3.org/2000/svg\"><text style=\"font-family: 'A B'; "
                          "fill: red !important; --brand: #fff\">Hi</text></svg>")
        _, _, _, code, _ = self.run_convert(path)
        self.assertIn('fontFamily: "' + json.dumps('"A B"')[1:-1] + '"', code)
        self.assertIn('fill: "red !important"', code)
        self.assertIn('"--brand": "#fff"', code)

    def test_text_with_braces_and_spaces_is_kept(self):
        _, _, _, code, _ = self.run_convert()
        self.assertIn('{"a  b {x} & y"}', code)
        path = self.write("words.svg", '<svg xmlns="http://www.w3.org/2000/svg"><text>Hello <tspan>big</tspan> world</text>'
                          '<text>a<tspan>b</tspan> <tspan>c</tspan></text><text>&lt;tag&gt;</text></svg>')
        _, _, _, code, _ = self.run_convert(path)
        self.assertIn('<text>{"Hello "}<tspan>big</tspan>{" world"}</text>', code)
        self.assertIn('<text>a<tspan>b</tspan>{" "}<tspan>c</tspan></text>', code)
        self.assertIn('<text>{"<tag>"}</text>', code)

    def test_style_sheet_is_kept_as_text(self):
        _, _, _, code, _ = self.run_convert()
        self.assertIn('<style>{".a{fill:blue}"}</style>', code)

    def test_stored_input_named_by_its_hash_gives_icon(self):
        stored = self.write("fb014ef54b4c27d96c82b862b0a6ad66d80eacfe9d2ccb3374018ec3ad47a8e1.svg", self.SVG)
        _, _, names, code, _ = self.run_convert(stored)
        self.assertEqual(names, ["Icon.tsx"])
        self.assertIn("export default Icon;", code)
        _, _, names, _, _ = self.run_convert(stored, component_name="arrow left")
        self.assertEqual(names, ["ArrowLeft.tsx"])

    def test_component_names_are_made_safe(self):
        import react_component
        cases = {"arrow-left": "ArrowLeft", "3d cube": "Svg3dCube", "class": "ClassIcon", "switch": "SwitchIcon",
                 "foo.bar baz": "FooBarBaz", "React": "ReactIcon", "myIcon": "MyIcon", "über-cool": "UberCool",
                 "XMLHttpRequest": "XMLHttpRequest"}
        for given, want in cases.items():
            self.assertEqual(react_component.component_name(given, "x.svg"), want, given)
        self.assertEqual(react_component.component_name("", "/tmp/123.svg"), "Svg123")
        with self.assertRaises(ValueError):
            react_component.component_name("___", "x.svg")
        _, _, names, code, _ = self.run_convert(component_name="home icon")
        self.assertEqual(names, ["HomeIcon.tsx"])
        self.assertIn("export default HomeIcon;", code)

    def test_current_color_paints_the_drawing_in_the_text_colour(self):
        path = self.write("paint.svg", '<svg xmlns="http://www.w3.org/2000/svg"><style>.a{fill:blue;stroke:none}</style>'
                          '<rect width="1" height="1" fill="#f00" stroke="none" style="stroke: blue"/>'
                          '<circle r="1" fill="url(#g)"/></svg>')
        _, _, _, plain, _ = self.run_convert(path)
        self.assertIn('fill="#f00"', plain)
        _, _, _, code, _ = self.run_convert(path, current_color=True)
        self.assertIn('fill="currentColor"', code)
        self.assertNotIn('stroke="currentColor"', code)
        self.assertIn('fill="url(#g)"', code)
        self.assertIn('stroke: "currentColor"', code)
        self.assertIn(".a{fill:currentColor;stroke:none}", code)

    def test_current_color_covers_implicit_black_fill_without_overriding_none(self):
        bare = self.write("bare.svg", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><path d="M0 0h9v9z"/></svg>')
        _, _, _, code, _ = self.run_convert(bare, current_color=True)
        self.assertIn('fill="currentColor"', code)

        # Without current_color, no root fill is injected.
        _, _, _, plain, _ = self.run_convert(bare, current_color=False)
        self.assertNotIn("fill=", plain)

        # Inherited fill="none" on the root or a group is preserved.
        outline_root = self.write(
            "outline_root.svg",
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9" fill="none" stroke="#111"><path d="M0 0h9v9z"/></svg>',
        )
        _, _, _, outline_code, _ = self.run_convert(outline_root, current_color=True)
        self.assertIn('fill="none"', outline_code)
        self.assertNotIn('fill="currentColor"', outline_code)
        self.assertIn('stroke="currentColor"', outline_code)

        # Explicit fill="none" on a child overrides root currentColor.
        outline_child = self.write(
            "outline_child.svg",
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><path d="M0 0h9v9z" fill="none" stroke="#111"/></svg>',
        )
        _, _, _, child_code, _ = self.run_convert(outline_child, current_color=True)
        self.assertIn('fill="none"', child_code)
        self.assertIn('stroke="currentColor"', child_code)

    def test_size_sets_width_and_height(self):
        _, _, _, code, _ = self.run_convert(size=32)
        self.assertIn('width="32" height="32"', code)
        path = self.write("nosize.svg", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8"><rect width="8" height="8"/></svg>')
        _, _, _, code, _ = self.run_convert(path, size=16.5)
        self.assertIn('width="16.5"', code)
        self.assertIn('height="16.5"', code)

    def test_zip_is_the_same_on_every_run(self):
        _, first, _, _, infos = self.run_convert()
        _, second, _, _, _ = self.run_convert()
        self.assertEqual(first, second)
        self.assertEqual(infos[0].date_time, (1980, 1, 1, 0, 0, 0))
        self.assertEqual(infos[0].create_system, 3)

    def test_optimizer_cleans_the_svg(self):
        path = self.write("messy.svg", '<svg xmlns="http://www.w3.org/2000/svg"><metadata>editor data</metadata>'
                          '<!-- comment --><rect width="1.00000" height="1" fill="#ff0000"/></svg>')
        _, _, _, code, _ = self.run_convert(path)
        self.assertNotIn("editor data", code)
        self.assertNotIn("comment", code)
        self.assertIn('fill="#f00"', code)
        self.assertIn('width="1"', code)

    def test_bad_input_is_reported_with_a_fix(self):
        ns = 'xmlns="http://www.w3.org/2000/svg"'
        self.fails(self.write("broken.svg", f"<svg {ns}><rect></svg>"), "not a readable SVG")
        self.fails(self.write("page.svg", "<html><body/></html>"), "not an SVG")
        self.fails(self.write("empty.svg", ""), "not a readable SVG")
        self.fails(self.write("notes.svg", "just text"), "not a readable SVG")
        self.fails(self.write("entity.svg", f'<!DOCTYPE svg [<!ENTITY a "b">]><svg {ns}><text>&a;</text></svg>'), "entities")
        self.fails(self.write("script.svg", f"<svg {ns}><script>alert(1)</script></svg>"), "script")
        self.fails(self.write("load.svg", f'<svg {ns} onload="alert(1)"/>'), "event handler")
        self.fails(self.write("link.svg", f'<svg {ns}><a href="javascript:alert(1)"><rect width="1" height="1"/></a></svg>'),
                   "javascript:")

    def test_errors_carry_their_fix_in_the_protocol(self):
        path = self.write("script.svg", '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>')
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "vector.convert.react-component@1",
            "inputs": {"vector": {"path": path, "format": "svg"}},
            "settings": {}, "output_dir": self.tmp.name}}
        import subprocess
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", adapter.__file__], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        reply = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertIn("script", reply["error"]["message"])
        self.assertIn("remove the <script>", reply["error"]["data"]["fix"])


if __name__ == "__main__":
    unittest.main()
