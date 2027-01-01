import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zoneinfo
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import night  # noqa: E402
import poster  # noqa: E402
import sky  # noqa: E402
from stop import Stop  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"
# Heights and compass directions from PyEphem 4.2.1, without the bending of light by the air.
KNOWN = [
    (datetime(2019, 6, 21, 20, 30), 48.8667, 2.3333, 0.814, False,
     {"Sun": (-4.78, 314.63), "Moon": (-23.54, 90.41), "Venus": (-12.52, 327.16), "Jupiter": (11.32, 144.95), "Saturn": (-4.31, 118.71)}),
    (datetime(1900, 1, 5, 3, 0), -33.9, 18.4, 0.171, True,
     {"Sun": (-8.27, 124.54), "Moon": (-48.69, 158.06), "Venus": (-28.39, 143.95), "Jupiter": (25.17, 97.71), "Saturn": (4.27, 114.26)}),
]


def run(text, folder, font=None, **settings):
    path = os.path.join(folder, "night.txt")
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)
    inputs = {"night": {"path": path}}
    if font:
        inputs["font"] = {"path": font}
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke",
               "params": {"capability": "design.chart.star-map@1", "inputs": inputs, "settings": settings, "output_dir": folder}}
    done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True, encoding="utf-8", timeout=120)
    return json.loads(done.stdout)


def made(text, folder, **settings):
    answer = run(text, folder, **settings)
    if "error" in answer:
        raise AssertionError(answer["error"])
    outputs = answer["result"]["outputs"]
    with open(outputs["vector"]["path"], encoding="utf-8") as file:
        drawing = file.read()
    with open(outputs["report"]["path"], encoding="utf-8") as file:
        return drawing, json.load(file)


class SkyTest(unittest.TestCase):
    def near(self, v, height, compass, degrees):
        h, c = math.radians(height), math.radians(compass)
        there = (math.cos(h) * math.sin(c), math.cos(h) * math.cos(c), math.sin(h))
        self.assertLess(math.degrees(math.acos(min(1.0, sum(a * b for a, b in zip(v, there))))), degrees)

    def test_the_moon_and_the_planets_stand_where_an_almanac_puts_them(self):
        for utc, north, east, share, growing, places in KNOWN:
            bodies, lit, waxing = sky.Sky(utc, north, east).bodies()
            self.assertAlmostEqual(lit, share, delta=0.01)
            self.assertEqual(waxing, growing)
            for name, (height, compass) in places.items():
                with self.subTest(name):
                    self.near(bodies[name], height, compass, 0.2)

    def test_the_pole_star_stands_as_high_as_the_latitude(self):
        v = sky.Sky(datetime(2019, 6, 21, 20, 30), 48.8667, 2.3333).star(37.9545, 89.2641)
        self.near(v, 48.8667, 0, 0.8)

    def test_the_map_has_north_at_the_top_and_east_on_the_left(self):
        for v, spot in (((0, 0, 1), (0, 0)), ((0, 1, 0), (0, -1)), ((1, 0, 0), (-1, 0))):
            x, y = sky.on_map(v)
            self.assertAlmostEqual(x, spot[0])
            self.assertAlmostEqual(y, spot[1])

    def test_the_milky_way_is_right_side_out_everywhere(self):
        centre, pole = (266.4, -29.0), (192.859, 27.128)
        for north in (-80, -35, 0, 35, 80):
            for hour in (0, 6, 12, 18):
                above = sky.Sky(datetime(2024, 3, 1, hour), north, 0)
                widest = next(poster.milky_way(above))
                for point, inside in ((centre, 1), (pole, 0), ((pole[0] - 180, -pole[1]), 0)):
                    v = above.star(*point)
                    if v[2] > 0.05:
                        with self.subTest(north=north, hour=hour, point=point):
                            self.assertEqual(sum(poster._inside(sky.on_map(v), ring) for ring in widest) % 2, inside)


class TextTest(unittest.TestCase):
    def test_ways_to_write_the_moment(self):
        for text in ("2019-06-21 22:30", "2019-06-21T22:30", "21 June 2019 22:30", "June 21, 2019 10:30 pm", "21 Jun 2019, 10:30 PM"):
            self.assertEqual(night.moment(text), datetime(2019, 6, 21, 22, 30))
        for text in ("21/06/2019 22:30", "2019-06-21", "2019-02-30 10:00", "1700-01-01 10:00"):
            with self.assertRaises(Stop):
                night.moment(text)

    def test_places(self):
        self.assertEqual(night.place("Paris")[3], "Europe/Paris")
        self.assertEqual(night.place("London, Canada")[3], "America/Toronto")
        self.assertEqual(night.place("sao paulo")[3], "America/Sao_Paulo")
        self.assertIn("Illinois", night.place("Springfield, Illinois")[4])
        name, north, east, zone, city = night.place("Our cabin @ 61.2, 8.5")
        self.assertEqual((name, north, east, zone, city), ("Our cabin", 61.2, 8.5, "Europe/Oslo", None))
        for text in ("Atlantis", "Paris, Japan", "X @ 95, 10"):
            with self.assertRaises(Stop):
                night.place(text)

    def test_every_time_zone_in_the_list_is_known(self):
        for zone in {town["TIMEZONE"] for town in night.cities() if town["TIMEZONE"]}:
            zoneinfo.ZoneInfo(zone)

    def test_summer_time_and_hours_given_by_hand(self):
        self.assertEqual(night.to_utc(datetime(2019, 6, 21, 22), "Europe/Paris", "auto"), (datetime(2019, 6, 21, 20), 2))
        self.assertEqual(night.to_utc(datetime(2019, 1, 21, 22), "Europe/Paris", "auto")[1], 1)
        self.assertEqual(night.to_utc(datetime(2019, 6, 21, 22), "Europe/Paris", "+5:30")[1], 5.5)
        self.assertEqual(night.to_utc(datetime(2019, 6, 21, 22), "Europe/Paris", "-4")[1], -4)
        with self.assertRaises(Stop):
            night.to_utc(datetime(2019, 6, 21, 22), "Europe/Paris", "east")


class PosterTest(unittest.TestCase):
    NIGHT = "Cape Town\n2024-01-20 22:00\nHello, little one\nborn at 3.2 kg\n"

    def test_poster_and_report(self):
        with tempfile.TemporaryDirectory() as folder:
            drawing, report = made(self.NIGHT, folder)
            root = ET.fromstring(drawing)
            self.assertEqual((root.get("width"), root.get("height")), ("210mm", "297mm"))
            self.assertFalse(root.findall(f".//{SVG}text"))
            self.assertEqual(report["utc_time"], "2024-01-20T20:00:00Z")
            self.assertEqual(report["moon"]["phase"], "waxing gibbous")
            self.assertEqual(report["sky"], "night")
            self.assertIn("Orion", report["constellations"])
            self.assertNotIn("Ursa Minor", report["constellations"])
            again, _ = made(self.NIGHT, folder)
            self.assertEqual(drawing, again)

    def test_stars_stay_inside_the_circle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = ET.fromstring(made(self.NIGHT, folder, planets=False)[0])
            ring = root.find(f".//{SVG}clipPath/{SVG}circle")
            x, y, radius = (float(ring.get(key)) for key in ("cx", "cy", "r"))
            stars = root.findall(f".//{SVG}g/{SVG}g/{SVG}circle")
            self.assertGreater(len(stars), 1000)
            for star in stars:
                self.assertLessEqual(math.hypot(float(star.get("cx")) - x, float(star.get("cy")) - y), radius + 0.2)

    def test_settings_change_the_drawing(self):
        with tempfile.TemporaryDirectory() as folder:
            full, _ = made(self.NIGHT, folder, names="both")
            bare, report = made(self.NIGHT, folder, names="none", lines=False, milky_way=False, planets=False, details=False, faintest=3)
            self.assertLess(len(bare), len(full) / 4)
            self.assertLess(report["stars_drawn"], 200)
            for size in poster.SIZES:
                for style in ("paper", "wine"):
                    drawing, _ = made(self.NIGHT, folder, size=size, style=style, names="none")
                    self.assertIn(poster.STYLES[style][0], drawing)
                    ring = re.search(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="([\d.]+)"/></clipPath>', drawing)
                    self.assertGreater(float(ring[1]), float(ring[3]))
                    self.assertGreater(float(ring[2]), float(ring[3]))

    def test_a_long_line_fits(self):
        with tempfile.TemporaryDirectory() as folder:
            made("Paris\n2019-06-21 22:30\n" + "The night we met under the stars " * 8, folder)

    def test_clear_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            for text, code in (("Paris", "input.invalid"), ("Atlantis\n2019-06-21 22:30", "input.unknown-place"),
                               ("Paris\nyesterday", "input.invalid"), ("Paris\n2019-06-21 22:30\n\u661f\u7a7a", "font.missing-letter"),
                               ("Paris\n2019-06-21 22:30\na\nb\nc\nd\ne", "input.invalid")):
                with self.subTest(text):
                    answer = run(text, folder)
                    self.assertEqual(answer["error"]["data"]["code"], code)
                    self.assertTrue(answer["error"]["data"]["fix"])


if __name__ == "__main__":
    unittest.main()
