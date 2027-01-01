"""Tests of the EPS and EMF files, which are read here record by record, without another program.

    .cw/envs/resvg/bin/python -I providers/resvg/tests/test_artwork.py
"""
import base64
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
MARK = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")
FILL, STROKE, PICTURE, CLIP, CROP = 62, 64, 81, 67, 30


def records(data):
    found, at = [], 0
    while at < len(data):
        kind, size = struct.unpack_from("<2I", data, at)
        found.append((kind, data[at + 8:at + size]))
        at += size
    return found


def eps_pictures(text):
    """[(width, height, pixels)]"""
    found = []
    for wide, high, data in re.findall(r"/Width (\d+) /Height (\d+).*?exec\n(.*?)~>", text, re.S):
        pixels = zlib.decompress(base64.a85decode(data))
        assert len(pixels) == int(wide) * int(high) * 3
        found.append((int(wide), int(high), pixels))
    return found


class ArtworkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_file(self, kind, path, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": f"vector.convert.{kind}@1", "settings": {"width": 0, "picture_dpi": 300, **settings},
            "inputs": {"vector": {"path": path}}, "output_dir": self.tmp}}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8").stdout
        reply = json.loads(out)
        self.assertIn("result", reply, reply)
        self.assertEqual(os.listdir(self.tmp).count("plain.svg"), 0)
        output = reply["result"]["outputs"]["artwork"]
        with open(output["path"], "rb") as f:
            data = f.read()
        return data.decode("ascii") if kind == "eps" else data, output["props"]

    def draw(self, kind, body, size=(100, 50), **settings):
        path = os.path.join(self.tmp, "drawing.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}">{body}</svg>')
        return self.run_file(kind, path, **settings)

    def kinds(self, data):
        return [kind for kind, _ in records(data)]

    def test_eps_size_and_shapes(self):
        text, props = self.run_file("eps", MARK)
        self.assertTrue(text.startswith("%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 96 96\n"))
        self.assertEqual(text.count("\nf\n"), 3)
        self.assertIn("0.4863 0.3608 1 rg", text)
        self.assertEqual((props["width_mm"], props["pictures"]), (33.87, 0))
        self.assertNotIn("warnings", props)

    def test_emf_header_and_shapes(self):
        data, props = self.run_file("emf", MARK)
        header = struct.unpack_from("<2I4i4i4s3I2H3I2i2i", data)
        self.assertEqual(header[:2] + header[10:12], (1, 108, b" EMF", 0x10000))
        self.assertEqual(header[6:10], (0, 0, 3387, 3387))                  # hundredths of a millimetre
        found = records(data)
        self.assertEqual((header[12], header[13]), (len(data), len(found)))
        self.assertEqual((found[-1][0], self.kinds(data).count(FILL)), (14, 3))
        self.assertEqual(props["pictures"], 0)

    def test_width_scales_the_page(self):
        text, props = self.run_file("eps", MARK, width=80)
        self.assertIn("%%HiResBoundingBox: 0 0 226.7717 226.7717", text)
        self.assertEqual((props["width_mm"], props["height_mm"]), (80, 80))
        data, _ = self.run_file("emf", MARK, width=80)
        self.assertEqual(struct.unpack_from("<4i", data, 24), (0, 0, 8000, 8000))

    def test_same_input_gives_the_same_file(self):
        for kind in ("eps", "emf"):
            self.assertEqual(self.run_file(kind, MARK)[0], self.run_file(kind, MARK)[0])

    def test_gradient_stays_a_gradient_in_eps_and_has_a_sharp_edge_in_emf(self):
        body = ('<linearGradient id="g"><stop stop-color="#f00"/><stop offset=".5" stop-color="#0f0"/><stop offset="1" '
                'stop-color="#00f"/></linearGradient><circle cx="50" cy="25" r="20" fill="url(#g)"/>')
        text, props = self.draw("eps", body)
        self.assertIn("/ShadingType 2", text)
        self.assertIn("/Bounds [0.500000]", text)
        self.assertEqual(props["pictures"], 0)
        data, props = self.draw("emf", body)
        self.assertEqual([k for k in self.kinds(data) if k in (CLIP, PICTURE)], [CLIP, PICTURE])
        self.assertIn("1 part is a picture", props["warnings"][0])

    def test_see_through_colour_on_paper_is_mixed_with_white(self):
        body = '<rect x="10" y="10" width="20" height="20" fill="#f00" fill-opacity=".5"/>'
        text, props = self.draw("eps", body)
        self.assertIn("1 0.502 0.502 rg", text)
        self.assertEqual(props["pictures"], 0)

    def test_see_through_colour_on_another_shows_both(self):
        body = '<rect width="60" height="50" fill="#00f"/><rect x="40" width="60" height="50" fill="#f00" fill-opacity=".5"/>'
        text, props = self.draw("eps", body)
        (wide, high, pixels), = eps_pictures(text)
        self.assertEqual(high, 157)                                         # 50/96 inch at 300 dots, rounded up
        middle = pixels[(high // 2) * wide * 3:][:wide * 3]
        self.assertEqual((tuple(middle[30:33]), tuple(middle[-33:-30])), ((128, 0, 127), (255, 127, 127)))
        self.assertEqual(props["pictures"], 1)

    def test_gaps_in_a_group_are_still_paper(self):
        corners = '<rect width="10" height="10"/><rect x="80" y="80" width="10" height="10"/>'
        half = '<rect x="{0}" y="{0}" width="10" height="10" fill="#f00" fill-opacity=".5"/>'
        groups = {"ordinary": f'<g transform="translate(1 0)">{corners}</g>',
                  "nested": f'<g transform="translate(1 0)"><g transform="scale(1)">{corners}</g></g>',
                  "clipped": f'<clipPath id="c"><path d="M0 0H95V95H0Z"/></clipPath><g clip-path="url(#c)">{corners}</g>'}
        for kind in ("eps", "emf"):
            for name, group in groups.items():
                with self.subTest(kind=kind, group=name):
                    _, props = self.draw(kind, group + half.format(40), (100, 100))
                    self.assertEqual(props["pictures"], 0)              # the red one touches nothing
                    _, props = self.draw(kind, group + half.format(75), (100, 100))
                    self.assertEqual(props["pictures"], 1)
        text, _ = self.draw("eps", groups["ordinary"] + half.format(75), (100, 100))
        (wide, high, pixels), = eps_pictures(text)
        last = (high - 3) * wide * 3
        self.assertEqual((tuple(pixels[6:9]), tuple(pixels[last:][(wide - 3) * 3:][:3])), ((255, 127, 127), (128, 0, 0)))

    def test_a_group_that_is_a_picture_covers_its_whole_box(self):
        body = ('<filter id="b"><feGaussianBlur stdDeviation="1"/></filter><g filter="url(#b)"><rect width="10" height="10"/>'
                '<rect x="80" y="80" width="10" height="10"/></g><rect x="40" y="40" width="10" height="10" fill="#f00" fill-opacity=".5"/>')
        for kind in ("eps", "emf"):
            with self.subTest(kind):
                self.assertEqual(self.draw(kind, body, (100, 100))[1]["pictures"], 2)

    def test_what_lies_above_a_picture_is_not_in_it(self):
        body = ('<filter id="b"><feGaussianBlur stdDeviation="2"/></filter><circle cx="50" cy="25" r="12" filter="url(#b)"/>'
                '<rect x="40" y="15" width="20" height="20" fill="#0f0"/>')
        text, _ = self.draw("eps", body)
        (wide, high, pixels), = eps_pictures(text)
        at = (high // 2 * wide + wide // 2) * 3
        self.assertLess(max(pixels[at:at + 3]), 30)
        self.assertLess(text.index("/ImageType"), text.index("0 1 0 rg"))

    def test_picture_dpi(self):
        body = '<rect width="96" height="48"/><rect width="96" height="48" fill="#fff" opacity=".5"/>'
        text, _ = self.draw("eps", body, (96, 48), picture_dpi=100)
        self.assertEqual(eps_pictures(text)[0][:2], (100, 50))

    def test_pattern_becomes_shapes(self):
        body = ('<pattern id="p" x="5" width="10" height="10" patternUnits="userSpaceOnUse"><rect width="4" height="4"/></pattern>'
                '<rect width="100" height="50" fill="url(#p)"/>')
        text, props = self.draw("eps", body)
        self.assertEqual(props["pictures"], 0)
        self.assertEqual(text.count("\nf\n"), 50)
        self.assertIn("\n5 0 m\n9 0 l\n9 4 l", text)

    def test_clip_that_hides_nothing_is_left_out(self):
        for width, clips in ((100, 0), (30, 1)):
            body = (f'<clipPath id="c"><rect width="{width}" height="50"/></clipPath>'
                    '<g clip-path="url(#c)"><rect x="10" y="10" width="50" height="20"/></g>')
            self.assertEqual(self.kinds(self.draw("emf", body)[0]).count(CLIP), clips)

    def test_star_clip_has_no_hole(self):
        # Most programs that read EMF would cut a hole into this clip.
        body = ('<clipPath id="c"><path d="M50 2L65 48 28 19H72L35 48z"/></clipPath>'
                '<rect width="100" height="50" fill="#080" clip-path="url(#c)"/>')
        found = dict(records(self.draw("emf", body)[0]))
        self.assertIn(PICTURE, found)
        self.assertNotIn(CLIP, found)
        text, props = self.draw("eps", body)
        self.assertIn("\nW\n", text)
        self.assertEqual(props["pictures"], 0)

    def test_only_artwork_beyond_the_page_is_cropped(self):
        for x, crops in ((10, 0), (90, 1)):
            data, _ = self.draw("emf", f'<rect x="{x}" y="10" width="20" height="20"/>')
            self.assertEqual(self.kinds(data).count(CROP), crops)

    def test_dots(self):
        # Three dots, the first at the start, in a line with round ends and dashes without length.
        body = '<path d="M10 25H70" stroke="#000" stroke-width="6" stroke-linecap="round" stroke-dasharray="0 20"/>'
        data, _ = self.draw("emf", body)
        self.assertEqual(self.kinds(data).count(27), 3)
        # A square dot without any length, which PostScript alone would not show.
        text, _ = self.draw("eps", '<path d="M50 25h0" stroke="#000" stroke-width="10" stroke-linecap="square"/>')
        self.assertIn("50 25 m\n50.01 25 l", text)

    def test_pointed_corners(self):
        # A sharp corner within the limit gets its point as a shape of its own, a right angle does not need it.
        line = '<path d="{}" fill="none" stroke="#000" stroke-width="4" stroke-miterlimit="20"/>'
        for path, points in (("M20 45L25 20 30 45", 1), ("M20 45V20H50", 0)):
            kinds = self.kinds(self.draw("emf", line.format(path))[0])
            self.assertEqual((kinds.count(STROKE), kinds.count(FILL)), (1, points))
            self.assertNotIn(58, kinds)

    def test_stretched_line(self):
        body = '<circle r="10" transform="translate(50 25) scale(3 1)" fill="none" stroke="#000" stroke-width="2"/>'
        text, props = self.draw("eps", body)
        self.assertIn("[3 0 0 1 50 25] concat", text)
        self.assertEqual(props["pictures"], 0)
        self.assertEqual(self.draw("emf", body)[1]["pictures"], 1)          # a pen has one width in all directions

    def test_too_many_pictures_become_one(self):
        dots = "".join(f'<rect x="{i % 50}" y="{i // 50}" width="3" height="3" fill="#f00" fill-opacity=".5"/>' for i in range(300))
        self.assertEqual(self.draw("eps", dots)[1]["pictures"], 1)

    def test_empty_drawing(self):
        for kind in ("eps", "emf"):
            self.assertEqual(self.draw(kind, "")[1]["pictures"], 0)


if __name__ == "__main__":
    unittest.main()
