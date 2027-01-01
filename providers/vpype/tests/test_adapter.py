"""Provider tests for G-code, run inside the tool's own environment.

    .cw/envs/vpype/bin/python -I providers/vpype/tests/test_adapter.py

They run the G-code in a small simulation of a machine, and look at what it draws.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import shapely
from shapely.geometry import LineString

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import gcode  # noqa: E402
from stop import Stop  # noqa: E402

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="60mm" viewBox="0 0 100 60">'
TWO = '<rect x="10" y="10" width="30" height="20" fill="#ff0000"/><circle cx="70" cy="30" r="10" fill="none" stroke="#0000ff"/>'


class Machine:
    """What a machine with this G-code does. lines: [(points, colour, power, speed)]; on_the_way: any move with the tool on."""

    def __init__(self, text):
        self.lines, self.pauses, self.ways, colour = [], 0, [], None
        self.laser = "\nM4" in text
        at, power, speed, height, beam, last = np.zeros(2), 0.0, 0.0, 0.0, False, None
        self.on_the_way = False
        for line in text.splitlines():
            if line.startswith(";"):
                found = re.match(r"; Colour \d+ of \d+: (#\w{6})", line)
                colour = found[1] if found else colour
                continue
            words = {name: float(value) for name, value in re.findall(r"([A-Z])(-?\d+(?:\.\d+)?)", line)}
            assert re.fullmatch(r"([A-Z]-?\d+(\.\d+)? ?)+", line), line
            power, speed, height = words.get("S", power), words.get("F", speed), words.get("Z", height)
            if "M" in words:
                beam = {3: True, 4: True, 5: False}.get(words["M"], beam)
                self.pauses += words["M"] == 0
                last = None
            to = np.array([words.get("X", at[0]), words.get("Y", at[1])])
            if (to == at).all():
                continue
            on = (beam and power > 0) if self.laser else height <= 0
            if line.startswith("G0"):
                self.on_the_way |= on
                self.ways.append(float(np.linalg.norm(to - at)))
                last = None
            else:
                assert on, line
                if last is None:
                    self.lines.append(([at], colour, power, speed))
                self.lines[-1][0].append(to)
                last = line
            at = to
        self.end, self.beam = at, beam

    def drawn(self, colour=None):
        return shapely.union_all([LineString(points) for points, other, *_ in self.lines if colour in (None, other)])


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, body):
        path = os.path.join(self.folder, "drawing.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body if body.startswith("<svg") else HEAD + body + "</svg>")
        return path

    def run_on(self, body, **settings):
        self.result = gcode.write(self.file(body), settings, self.folder)["toolpath"]
        with open(self.result["path"], encoding="ascii") as f:
            self.text = f.read()
        machine = Machine(self.text)
        self.assertFalse(machine.on_the_way)
        self.assertEqual(tuple(machine.end), (0, 0))
        return machine

    def stops(self, code, *args, **settings):
        with self.assertRaises(Stop) as caught:
            self.run_on(*args, **settings)
        self.assertEqual(caught.exception.code, code)
        return f"{caught.exception} {caught.exception.fix}"

    def near(self, shape, wanted, distance=0.05):
        self.assertLess(shapely.hausdorff_distance(shapely.segmentize(shape, 0.2), shapely.segmentize(wanted, 0.2)), distance)


class Drawing(Files):
    def test_size_place_and_direction(self):
        machine = self.run_on(TWO)
        self.near(machine.drawn("#ff0000"), shapely.box(10, 30, 40, 50).exterior)       # y goes up
        self.near(machine.drawn("#0000ff"), shapely.Point(70, 30).buffer(10, 64).exterior)
        self.assertEqual(self.result["props"]["size_mm"], [70.0, 30.0])
        self.near(self.run_on(TWO, width=50).drawn("#ff0000"), shapely.box(5, 15, 20, 25).exterior)
        self.near(self.run_on(TWO, place="corner", x=3, y=2).drawn("#ff0000"), shapely.box(3, 12, 33, 32).exterior)

    def test_what_is_covered_is_left_out(self):
        body = '<path d="M0 30H100" stroke="#000"/><rect x="40" y="20" width="20" height="20" fill="#ff0000"/>'
        self.near(self.run_on(body).drawn("#000000"), LineString([(0, 30), (40, 30)]).union(LineString([(60, 30), (100, 30)])))
        self.near(self.run_on(body, hide_covered=False).drawn("#000000"), LineString([(0, 30), (100, 30)]))

    def test_white_is_paper_and_makes_holes(self):
        ring = '<rect width="100" height="60" fill="#fff"/><circle cx="50" cy="30" r="20" fill="#008000"/><circle cx="50" cy="30" r="10" fill="#fff"/>'
        machine = self.run_on(ring, machine="laser")
        self.near(machine.drawn(), shapely.Point(50, 30).buffer(20, 64).difference(shapely.Point(50, 30).buffer(10, 64)).boundary)
        self.assertLess(np.ptp(machine.lines[0][0], axis=0)[0], 21)        # the hole first, then the part falls out
        half = self.run_on('<rect x="10" y="10" width="40" height="40" fill="#008000"/><rect x="30" y="20" width="40" height="10" fill="#fff"/>')
        self.assertLess(half.drawn().bounds[2], 50.1)                       # not beside the green one
        self.near(half.drawn(), shapely.box(10, 10, 50, 50).difference(shapely.box(30, 30, 70, 40)).boundary)
        self.near(self.run_on('<rect x="10" y="10" width="10" height="10" fill="#fff"/>').drawn(), shapely.box(10, 40, 20, 50).exterior)

    def test_white_outlines_on_dark_shapes(self):
        body = '<rect x="10" y="10" width="40" height="40" fill="#000" stroke="{}" stroke-width="4"/><circle cx="80" cy="30" r="10" fill="#ff0000"/>'
        machine = self.run_on(body.format("#fff"))
        self.near(machine.drawn("#000000"), shapely.box(12, 12, 48, 48).exterior)      # the outline hides its own half of the edge
        self.near(machine.drawn("#ff0000"), shapely.Point(80, 30).buffer(10, 64).exterior)
        self.assertNotIn("notes", self.result["props"])
        self.near(self.run_on(body.format("#000")).drawn("#000000"), shapely.box(10, 10, 50, 50).exterior)
        filled = self.run_on(body.format("#fff"), fill="lines", spacing=1).drawn("#000000")
        self.assertTrue(shapely.box(11.9, 11.9, 48.1, 48.1).covers(filled))
        self.run_on('<path d="M10 10H90" stroke="#fff"/><path d="M10 20H90" stroke="#000"/>')
        self.assertEqual(self.result["props"]["notes"], ["1 white line was left out"])

    def test_the_page_cuts_off(self):
        self.near(self.run_on('<path d="M-50 30H150" stroke="#000"/>').drawn(), LineString([(0, 30), (100, 30)]))

    def test_filling(self):
        body = '<rect x="10" y="10" width="40" height="40" fill="#ff0000"/><circle cx="30" cy="30" r="10" fill="#0000ff"/>'
        area = shapely.box(10, 10, 50, 50).difference(shapely.Point(30, 30).buffer(10, 64))
        for fill, times in (("lines", 1), ("cross", 2)):
            red = self.run_on(body, fill=fill, spacing=1, angle=30).drawn("#ff0000")
            self.assertAlmostEqual(red.length / (area.buffer(-0.5).area * times + 160), 1, delta=0.03)      # the edge of the circle is blue
            self.assertLess(red.difference(area.buffer(0.05)).length, 0.1)
        gaps = shapely.box(10, 10, 50, 50).difference(self.run_on(body, fill="lines", spacing=1, hide_covered=False).drawn("#ff0000").buffer(0.8))
        self.assertLess(gaps.area, 1)

    def test_short_ways(self):
        dots = "".join(f'<rect x="{(n * 37) % 90}" y="{(n * 23) % 50}" width="2" height="2" fill="#000"/>' for n in range(60))
        self.assertLess(sum(self.run_on(dots).ways), 60 * 15)

    def test_pieces_are_joined(self):
        machine = self.run_on('<path d="M10 10H20M20 10H30M40 10H30" stroke="#000"/>')
        self.assertEqual(len(machine.lines), 1)

    def test_what_cannot_be_drawn(self):
        self.stops("drawing.empty", "<g/>")
        self.stops("drawing.empty", '<rect x="200" width="9" height="9"/>')
        self.stops("drawing.unreadable", "<svg")
        self.assertIn("40.0 mm", self.stops("bed.too-small", '<rect x="10" y="10" width="30" height="9"/>', bed_width=39))
        self.run_on('<rect x="10" y="10" width="30" height="9"/>', bed_width=40, bed_height=50)


class Tools(Files):
    def test_the_laser_is_off_on_the_way_and_at_the_end(self):
        machine = self.run_on(TWO, machine="laser", power="10,#ff0000=80", speed="2000,#ff0000=300", full_power=255)
        self.assertEqual([(colour, power, speed) for _, colour, power, speed in machine.lines], [("#0000ff", 25.5, 2000), ("#ff0000", 204, 300)])
        self.assertFalse(machine.beam)
        ways = [line for line in self.text.splitlines() if line.startswith("G0")]
        self.assertTrue(all(" S0" in line for line in ways))
        self.assertEqual(self.text.splitlines()[-3:], ["M5", "G0 X0 Y0 S0 F3000", "M2"])
        self.assertNotIn("M0\n", self.text)

    def test_holes_inside_of_holes(self):
        rings = "".join(f'<circle cx="50" cy="30" r="{r}" fill="none" stroke="#000"/>' for r in (25, 5, 15, 10, 20))
        machine = self.run_on(rings, machine="laser")
        self.assertEqual([round(np.ptp(points, axis=0)[0]) for points, *_ in machine.lines], [10, 20, 30, 40, 50])

    def test_the_pen(self):
        machine = self.run_on(TWO, passes=2)
        self.assertEqual((machine.pauses, len(machine.lines), self.text.count("G1 Z0")), (1, 2, 2))       # it stays down for the second pass
        self.assertAlmostEqual(self.result["props"]["drawn_mm"], 2 * (100 + 62.8), delta=0.2)
        two = '<path d="M10 10H20M30 10H40" stroke="#000"/>'
        self.assertEqual((len(self.run_on(two, passes=3).lines), len(self.run_on(two, passes=3, machine="laser").lines)), (6, 6))
        self.run_on_servo()

    def run_on_servo(self):
        gcode.write(self.file(TWO), {"pen_up": "M3 S30; G4 P0.2", "pen_down": "m3 s70;g4 p0.2"}, self.folder)
        with open(os.path.join(self.folder, "drawing.gcode"), encoding="ascii") as f:
            text = f.read()
        self.assertEqual((text.count("M3 S70\nG4 P0.2\nG1 "), text.count("M3 S30\nG4 P0.2\n")), (2, 3))

    def test_colours_and_their_order(self):
        self.assertEqual([line[1] for line in self.run_on(TWO, colors="#00f, #FF0000").lines], ["#0000ff", "#ff0000"])
        self.assertEqual({line[1] for line in self.run_on(TWO, colors="#ff0000").lines}, {"#ff0000"})
        self.assertIn("#ff0000, #0000ff", self.stops("drawing.unknown-colour", TWO, colors="#00ff00"))
        self.stops("drawing.unknown-colour", TWO, machine="laser", power="#00ff00=5")

    def test_settings_that_make_no_sense(self):
        for settings in ({"speed": "fast"}, {"speed": "0"}, {"power": "120"}, {"power": "red=5"}, {"colors": "red"}, {"pen_up": ""}, {"pen_down": "$H"}, {"pen_up": "M3 S30\nM3"}, {"speed": "nan"}):
            self.stops("setting.invalid", TWO, **settings)

    def test_numbers(self):
        self.assertEqual([gcode._n(v) for v in (0, -0.0001, 100, 12.3456, -0.5, 20)], ["0", "0", "100", "12.346", "-0.5", "20"])
        props = (self.run_on('<path d="M0 60H100" stroke="#000"/>', speed="100"), self.result["props"])[1]
        self.assertEqual((props["drawn_mm"], props["minutes_at_least"], props["lines"]), (100.0, 1.0, 1))


class Protocol(Files):
    def test_the_same_input_gives_the_same_file(self):
        path, requests = self.file(TWO), []
        for n in (1, 2):
            out = os.path.join(self.folder, str(n))
            os.mkdir(out)
            requests.append({"id": n, "method": "invoke", "params": {"capability": "vector.convert.gcode@1", "inputs": {"vector": {"path": path}}, "settings": {"fill": "cross"}, "output_dir": out}})
        requests.append({"id": 3, "method": "invoke", "params": {**requests[0]["params"], "settings": {"power": "x"}}})
        requests.append({"id": 4, "method": "describe", "params": {}})
        result = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(map(json.dumps, requests)) + "\n", capture_output=True, text=True, encoding="utf-8", timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        one, two, wrong, described = (json.loads(line) for line in result.stdout.splitlines())
        first, second = (open(answer["result"]["outputs"]["toolpath"]["path"], "rb").read() for answer in (one, two))
        self.assertEqual(first, second)
        self.assertEqual(wrong["error"]["data"]["code"], "setting.invalid")
        self.assertEqual(described["result"]["bindings"], ["vector.convert.gcode@1"])


if __name__ == "__main__":
    unittest.main()
