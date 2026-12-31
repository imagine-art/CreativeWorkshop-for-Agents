"""Provider tests for nesting, run inside the tool's own environment.

    .cw/envs/spyrrow/bin/python -I providers/spyrrow/tests/test_adapter.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import nest  # noqa: E402
import parts  # noqa: E402
import sheets  # noqa: E402
from stop import Stop  # noqa: E402

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="200mm" height="100mm" viewBox="0 0 200 100">'
THREE = HEAD + ('<rect id="plate" x="5" y="5" width="60" height="30"/><path id="hook" d="M80 5H120V15H90V60H80Z"/>'
                '<g inkscape:label="ring" id="g7"><circle cx="160" cy="40" r="20" fill="#f00"/><circle cx="160" cy="40" r="8" fill="#fff"/></g></svg>')


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, text):
        path = os.path.join(self.folder, "parts.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def drawing(self, body, way="auto"):
        return parts.Drawing(self.file(body if body.startswith("<svg") else HEAD + body + "</svg>"), self.folder, way)

    def write(self, text=THREE, **settings):
        return sheets.write(self.file(text), {"effort": "fast", **settings}, self.folder)

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)


class Parts(Files):
    def sizes(self, drawing):
        return [(p.name, *(round(b - a, 1) for a, b in zip(p.outline.bounds[:2], p.outline.bounds[2:]))) for p in drawing.parts]

    def test_parts_names_and_sizes(self):
        self.assertEqual(self.sizes(self.drawing(THREE)), [("plate", 60, 30), ("hook", 40, 55), ("ring", 40, 40)])

    def test_what_touches_is_one_part(self):
        self.assertEqual(self.sizes(self.drawing('<rect width="10" height="10"/><rect x="10" width="10" height="10"/><rect x="40" width="5" height="5"/>')), [("part-1", 20, 10), ("part-2", 5, 5)])
        cut = '<circle cx="50" cy="50" r="30" fill="none" stroke="red" stroke-width="0.1"/><path d="M40 50H60" stroke="blue" fill="none" stroke-width="0.1"/>'
        self.assertEqual(self.sizes(self.drawing(cut)), [("part-1", 60.1, 60.1)])       # an engraving inside of a cut line

    def test_groups_and_whole(self):
        loose = '<g id="i"><rect width="10" height="10"/><rect y="20" width="10" height="10"/></g><rect id="b" x="50" width="5" height="5"/>'
        self.assertEqual(self.sizes(self.drawing(loose)), [("part-1", 10, 10), ("part-2", 10, 10), ("b", 5, 5)])
        self.assertEqual(self.sizes(self.drawing(loose, "groups")), [("i", 10, 30), ("b", 5, 5)])
        self.assertEqual(self.sizes(self.drawing(f'<g transform="scale(2)">{loose}</g>', "groups")), [("i", 20, 60), ("b", 10, 10)])
        self.assertEqual(self.sizes(self.drawing(loose, "whole"))[0][1:], (55, 30))

    def test_lines_clips_pictures_and_turned_groups(self):
        self.assertEqual(self.sizes(self.drawing('<path id="l" d="M20 50H60" stroke="#000" stroke-width="10"/>'))[0][2], 10)
        self.assertEqual(self.sizes(self.drawing('<path id="t" d="M20 50 40 10 60 50Z" stroke="#000" stroke-width="4"/>'))[0][2], 46.5)
        self.assertEqual(self.sizes(self.drawing('<clipPath id="c"><rect width="12" height="9"/></clipPath><circle clip-path="url(#c)" r="50"/>'))[0][1:], (12, 9))
        self.assertEqual(self.sizes(self.drawing('<g transform="translate(50 50) rotate(90)"><rect width="30" height="10"/></g>'))[0][1:], (10, 30))

    def test_background_is_no_part(self):
        drawing = self.drawing('<rect width="200" height="100" fill="#fff"/><rect x="10" y="10" width="9" height="9"/>')
        self.assertEqual((len(drawing.parts), drawing.notes), (1, ["background"]))
        self.assertEqual(self.sizes(self.drawing('<rect width="200" height="100"/>')), [("part-1", 200, 100)])

    def test_what_cannot_be_read(self):
        self.stops("drawing.empty", self.drawing, "<g/>")
        self.stops("drawing.unreadable", self.drawing, "<svg")


class Layout(Files):
    def check(self, found, count, sheet, gap, margin):
        """Measure the layout again, without the code of the tool that checks it."""
        self.assertEqual(sum(len(s) for s in found.sheets), count)
        for sheet_ in found.sheets:
            shapes = [found.outline(item) for item in sheet_]
            x0, y0, x1, y1 = shapely.total_bounds(shapes)
            self.assertGreaterEqual(min(x0, y0), margin - 0.01)
            self.assertLessEqual(max(x1 - sheet[0], y1 - sheet[1]), 0.01 - margin)
            for i, a in enumerate(shapes):
                for b in shapes[:i]:
                    self.assertGreaterEqual(a.distance(b), gap - 0.01)
                    self.assertLess((a & b).area, 0.01)

    def test_gap_margin_and_number(self):
        drawing = self.drawing(THREE)
        for sheet, counts, gap, margin, turning in (((200, 150), [3, 4, 2], 2, 5, "quarter"), ((300, 80), [2, 2, 2], 0, 0, "quarter"), ((150, 150), [2, 3, 2], 6, 1, "free"), ((210, 297), [1, 9, 0], 1, 10, "half")):
            found = nest.Nest(drawing.parts, counts, sheet, gap, margin, turning, "fast")
            self.check(found, sum(counts), sheet, gap, margin)
            for sheet_ in found.sheets:
                self.assertLessEqual({round(item[1]) % 360 for item in sheet_}, set(nest.TURNS[turning]))

    def test_parts_go_into_each_other(self):
        drawing = self.drawing('<path d="M0 0H60V10H10V60H0Z"/>')
        found = nest.Nest(drawing.parts, [8], (300, 80), 1, 1, "quarter", "normal")
        self.assertEqual(len(found.sheets), 1)
        self.assertLess(found.lengths()[0], 0.75 * 8 * 61)

    def test_small_parts_fill_the_rest(self):
        drawing = self.drawing('<rect width="90" height="90"/><rect x="100" width="20" height="20"/>')
        found = nest.Nest(drawing.parts, [2, 8], (125, 100), 1, 2, "none", "fast")
        self.assertEqual([len(sheet) for sheet in found.sheets], [5, 5])

    def test_a_part_that_only_fits_turned(self):
        drawing = self.drawing('<rect width="150" height="20"/>')
        found = nest.Nest(drawing.parts, [2], (60, 160), 2, 2, "quarter", "fast")
        self.assertEqual({round(item[1]) % 180 for item in found.sheets[0]}, {90})
        self.assertIn("150.0 x 20.0", self.stops("sheet.too-small", nest.Nest, drawing.parts, [1], (60, 160), 2, 2, "half"))

    def test_the_limits(self):
        drawing = self.drawing('<rect width="9" height="9"/>')
        self.stops("parts.too-many", nest.Nest, drawing.parts, [1001], (600, 400), 2, 5)
        self.stops("setting.invalid", nest.Nest, drawing.parts, [1], (600, 400), 2, 200)


class Writing(Files):
    def test_copies(self):
        drawing = self.drawing(THREE)
        for text, wanted in (("1", [1, 1, 1]), ("", [1, 1, 1]), ("5", [5, 5, 5]), ("2, ring=7", [2, 2, 7]), ("plate=0", [0, 1, 1])):
            self.assertEqual(sheets.counts(text, drawing.parts), wanted)
        self.assertIn("plate, hook, ring", str(self.assertRaisesStop("parts.unknown-name", "rnig=2", drawing)))
        for text in ("many", "ring=x", "0", "-3"):
            self.assertRaisesStop("setting.invalid", text, drawing)

    def assertRaisesStop(self, code, text, drawing):
        with self.assertRaises(Stop) as caught:
            sheets.counts(text, drawing.parts)
        self.assertEqual(caught.exception.code, code)
        return caught.exception.fix

    def test_the_written_sheets_show_the_layout(self):
        """Read the files back as drawings: the parts are where they should be, at their real size."""
        result = self.write(copies="3", sheet="a4", gap=3)
        props = result["vector"]["props"]
        self.assertEqual((props["parts"], props["sheet_mm"]), (9, [297.0, 210.0]))
        areas, folder = [], tempfile.mkdtemp(dir=self.folder)
        with zipfile.ZipFile(result["archive"]["path"]) as archive:
            self.assertEqual(archive.namelist(), [f"sheet-{n + 1:02d}.svg" for n in range(props["sheets"])])
            for name in archive.namelist():
                drawing = parts.Drawing(archive.extract(name, folder), folder)
                self.assertEqual([round(v) for v in drawing.page], [297, 210])
                areas += [part.outline.area for part in drawing.parts]
                outlines = [part.outline for part in drawing.parts]
                self.assertGreaterEqual(min([a.distance(b) for i, a in enumerate(outlines) for b in outlines[:i]], default=9), 2.9)
        self.assertEqual(sorted(round(a, -1) for a in areas), sorted([1800, 1800, 1800, 850, 850, 850, 1260, 1260, 1260]))

    def test_the_picture_of_all_sheets(self):
        root = ET.parse(self.write(copies="12", width=150, height=100)["vector"]["path"]).getroot()
        groups = root.findall(f"{parts.SVG}g")
        self.assertEqual([g.get("id") for g in groups], [f"sheet-{n + 1}" for n in range(len(groups))])
        self.assertEqual(float(root.get("height")[:-2]), len(groups) * 110 - 10)
        self.assertEqual(len(root.findall(f"{parts.SVG}g/{parts.SVG}rect")), len(groups))
        self.assertFalse(ET.parse(self.write(edge=False)["vector"]["path"]).getroot().findall(f"{parts.SVG}g/{parts.SVG}rect"))

    def test_colours_and_groups_stay(self):
        body = '<defs><linearGradient id="g"><stop stop-color="#f00"/><stop offset="1" stop-color="#00f"/></linearGradient></defs><g opacity="0.5"><rect id="a" width="20" height="20" fill="url(#g)"/><rect id="b" x="50" width="9" height="9"/></g>'
        with open(self.write(HEAD + body + "</svg>", copies="a=3")["vector"]["path"], encoding="utf-8") as f:
            text = f.read()
        self.assertEqual((text.count('opacity="0.5"'), text.count("<linearGradient"), text.count("url(#g)")), (4, 1, 3))


class Protocol(Files):
    def test_the_same_input_gives_the_same_files(self):
        path, requests = self.file(THREE), []
        for n in (1, 2):
            out = os.path.join(self.folder, str(n))
            os.mkdir(out)
            requests.append({"id": n, "method": "invoke", "params": {"capability": "vector.layout.nest@1", "inputs": {"vector": {"path": path}}, "settings": {"copies": "5", "effort": "fast"}, "output_dir": out}})
        requests.append({"id": 3, "method": "invoke", "params": {**requests[0]["params"], "settings": {"width": 30}}})
        requests.append({"id": 4, "method": "describe", "params": {}})
        result = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(map(json.dumps, requests)) + "\n", capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        one, two, wrong, described = (json.loads(line) for line in result.stdout.splitlines())
        for name in ("vector", "archive"):
            first, second = (open(answer["result"]["outputs"][name]["path"], "rb").read() for answer in (one, two))
            self.assertEqual(first, second)
        self.assertEqual(wrong["error"]["data"]["code"], "sheet.too-small")
        self.assertEqual(described["result"]["bindings"], ["vector.layout.nest@1"])


if __name__ == "__main__":
    unittest.main()
