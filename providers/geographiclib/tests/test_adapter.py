"""Provider tests for travel maps, run inside the tool's own environment.

    .cw/envs/geographiclib/bin/python -I providers/geographiclib/tests/test_adapter.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import imageio_ffmpeg
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import film  # noqa: E402
import world  # noqa: E402
from stop import Stop  # noqa: E402
from stops import Place, read  # noqa: E402

SMALL = {"width": 480, "height": 270, "fps": 10, "seconds_per_leg": 1, "pause": 0.3, "hold": 0.5}
WATER, LAND, RED = (0xbc, 0xdc, 0xec), (0xf7, 0xf4, 0xec), (0xe4, 0x57, 0x2e)


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def list(self, text, encoding="utf-8"):
        path = os.path.join(self.folder, "stops.txt")
        with open(path, "wb") as f:
            f.write(text.encode(encoding))
        return path

    def read(self, text, usual="plane"):
        return read(self.list(text), usual)

    def film(self, text, **settings):
        return film.Film(self.read(text), None, {**SMALL, **settings})

    def stops(self, code, text, **settings):
        with self.assertRaises(Stop) as caught:
            self.film(text, **settings)
        self.assertEqual(caught.exception.code, code)
        return f"{caught.exception} | {caught.exception.fix}"


class Lists(Files):
    def test_ways_names_and_positions(self):
        found = self.read("# trip\nKarachi\n\nTrain: SAO PAULO\nferry: Camp @ -35.88, 76.51\nLahore = Home: at last\nwalk: @ 10, 20", "car")
        self.assertEqual([(stop.way, stop.label) for stop in found], [("car", "Karachi"), ("train", "SAO PAULO"), ("ship", "Camp"), ("car", "Home: at last"), ("walk", "")])
        self.assertEqual(found[1].where, "São Paulo, Brazil")
        self.assertEqual(found[2].spot, (76.51, -35.88))
        self.assertAlmostEqual(found[0].longitude, 67.0, delta=0.2)
        self.assertAlmostEqual(found[0].latitude, 24.9, delta=0.2)

    def test_cities_of_the_same_name(self):
        self.assertIn("Pakistan", self.stops("stop.ambiguous", "Hyderabad\nLahore"))
        places = {"Hyderabad, Pakistan": "Hyderabad, Pakistan", "London": "London, United Kingdom", "London, Ontario": "London, Canada", "London, canada": "London, Canada",
                  "Birmingham, UK": "Birmingham, United Kingdom", "Birmingham, USA": "Birmingham, United States of America", "Valencia, ES": "Valencia, Spain"}
        for name, place in places.items():
            found = self.read(f"{name}\nTokyo")[0]
            self.assertEqual((found.where, found.label), (place, name.split(",")[0]))

    def test_the_hint_for_a_shared_name_works(self):
        for name in ("Hyderabad", "Birmingham", "Valencia", "Santiago"):
            with self.assertRaises(Stop) as caught:
                self.read(f"{name}\nTokyo")
            self.assertEqual(self.read(caught.exception.fix.split("such as: ")[1] + "\nTokyo")[0].label, name)

    def test_mistakes_name_the_line(self):
        self.assertIn("Karachi", self.stops("stop.unknown", "Lahore\nKarachii"))
        self.assertIn("France", self.stops("stop.unknown", "Paris, Italy\nLahore"))
        self.assertIn("line 2", self.stops("stop.way", "Lahore\nrocket: Paris"))
        self.stops("stop.way", "plane: Lahore\nParis")
        for wrong in ("91, 0", "0, 181", "north, 3", "nan, 3", "5", "1, 2, 3"):
            self.assertIn("line 2", self.stops("stop.position", f"Lahore\nCamp @ {wrong}"))
        self.assertIn("line 3", self.stops("stop.twice", "Lahore\nParis\nParis"))
        self.stops("stop.empty", "Lahore\ntrain:")
        self.stops("stops.too-few", "Lahore")
        self.stops("stops.too-few", "")
        self.stops("stops.too-many", "Lahore\nParis\n" * 31)
        with self.assertRaises(Stop):
            read(self.list("Málaga\nParis", "latin-1"), "plane")
        self.assertEqual(read(self.list("Málaga\nParis", "utf-16"), "plane")[0].label, "Málaga")


class Ways(unittest.TestCase):
    def place(self, longitude, latitude):
        return Place("plane", "", "", longitude, latitude)

    def test_distance_and_direction(self):
        way = world.Way(self.place(67.01, 24.86), self.place(28.98, 41.01))
        self.assertAlmostEqual(way.metres / 1000, 3950, delta=30)
        x, y = world.project(28.98, 41.01)
        np.testing.assert_allclose(way.at(1), (x, y), atol=1e-9)
        flight = world.Way(self.place(-74, 40.7), self.place(139.7, 35.7))     # New York to Tokyo passes far to the north
        self.assertLess(flight.points[:, 1].min(), world.project(0, 65)[1])

    def test_no_jump_at_the_date_line(self):
        spots = [self.place(*spot) for spot in ((139.7, 35.7), (-118.2, 34), (174.8, -36.9), (139.7, 35.7), (0, 51), (-118.2, 34), (139.7, 35.7))]
        points = np.vstack([way.points for way in world.ways(spots)])
        self.assertLess(np.abs(np.diff(points[:, 0])).max(), 0.03)


class Pictures(Files):
    def frames(self, movie):
        for plan in movie.plans():
            yield plan, lambda: Image.frombytes("RGB", movie.out, movie.draw(plan))

    def last(self, movie):
        for plan, draw in self.frames(movie):
            pass
        return plan, draw()

    def test_the_vehicle_is_always_seen(self):
        for settings in ({}, {"width": 270, "height": 480}, {"camera": "still"}):
            movie = self.film("Reykjavík\nTokyo\nLos Angeles\nUshuaia\nCape Town\nLondon", **settings)
            for t, n, share, view, _ in movie.plans():
                if not movie.journey.there(t):
                    break
                x, y = view.place(movie.journey.ways[n].at(share))
                self.assertTrue(0 <= x < view.size[0] and 0 <= y < view.size[1], (settings, t))

    def test_the_whole_journey_is_seen_at_the_end(self):
        for size in ((480, 270), (270, 480)):
            movie = self.film("Karachi\nIstanbul\nParis\nNew York\nTokyo", width=size[0], height=size[1])
            (_, _, _, view, _), image = self.last(movie)
            for way in movie.journey.ways:
                spots = view.pixels(way.points)
                self.assertTrue((spots >= 0).all() and (spots < view.size).all(), size)
            for x, y in (view.pixels(way.at(1)) / film.FINE for way in movie.journey.ways):
                near = np.asarray(image.crop((int(x) - 2, int(y) - 2, int(x) + 3, int(y) + 3))).reshape(-1, 3)
                self.assertTrue((np.abs(near.astype(int) - RED).max(1) < 60).any(), (size, x, y))

    def test_land_and_water(self):
        movie = self.film("Lisbon\nNew York", countries=False, distance="off", camera="still", width=960, height=540)
        plan, image = self.last(movie)
        for (longitude, latitude), colour in (((-40, 30), WATER), ((-4, 40), LAND), ((-72, 46), LAND)):
            x, y = plan[3].pixels(world.project(longitude, latitude)) / film.FINE
            self.assertEqual(image.getpixel((round(float(x)), round(float(y)))), colour)

    def test_nothing_is_lost_outside_of_the_view(self):
        earth, whole = world.World(), world._inside
        self.addCleanup(setattr, world, "_inside", whole)
        for longitude, latitude, wide in ((2, 49, 0.05), (-100, 50, 0.3), (179, -17, 0.1), (100, 65, 0.4)):
            pictures = []
            for inside in (whole, lambda points, low, high: points):
                world._inside = inside
                image = Image.new("RGB", (640, 360))
                earth.draw(image, world.View(world.project(longitude, latitude), wide, image.size), film.STYLES["light"], 1)
                pictures.append(np.asarray(image).astype(int))
            wrong = (np.abs(pictures[0] - pictures[1]).max(2) > 50).mean()
            self.assertLess(wrong, 0.001, (longitude, latitude))

    def test_names_do_not_touch(self):
        movie = self.film("Lahore\nIslamabad\nPeshawar\nKabul\nKarachi\nDubai", title="Trip")
        for *_, names in movie.plans():
            boxes = [(left, top, left + picture.width, top + picture.height) for picture, left, top, strength in names if strength == 1.0]
            for n, one in enumerate(boxes):
                for other in boxes[n + 1:]:
                    self.assertTrue(one[2] <= other[0] or other[2] <= one[0] or one[3] <= other[1] or other[3] <= one[1])

    def test_names_without_room_are_told(self):
        movie = self.film("Lahore\nA @ 31.6, 74.4\nB @ 31.5, 74.4\nC @ 31.6, 74.3\nD @ 31.4, 74.3\nE @ 31.5, 74.2\nNew York")
        list(movie.plans())
        self.assertTrue(movie.hidden)
        self.assertNotIn("New York", movie.hidden)

    def test_the_route_grows(self):
        movie = self.film("Lahore\nLondon", camera="still", countries=False)
        counts = []
        for number, (_, draw) in enumerate(self.frames(movie)):
            if number in (5, 12, 18):
                counts.append(int((np.abs(np.asarray(draw()).astype(int) - RED).max(2) < 40).sum()))
        self.assertTrue(counts[0] < counts[1] < counts[2], counts)

    def test_every_vehicle_is_drawn(self):
        import signs
        seen = {signs.vehicle(way, 80, 60, 60, 30, "#e4572e")[0].tobytes() for way in ("plane", "car", "bus", "train", "ship", "bike", "walk")}
        self.assertEqual(len(seen), 7)

    def test_it_stops_with_a_reason(self):
        self.stops("setting.invalid", "Lahore\nParis", color="reddish")
        self.stops("video.too-long", "Lahore\nParis\n" * 25, seconds_per_leg=30)
        self.stops("font.missing-letter", "Lahore = 漢字\nParis")


class Whole(Files):
    def ask(self, settings):
        params = {"capability": "video.generate.travel-map@1", "inputs": {"stops": {"path": self.list("کراچی @ 24.86, 67.01\ntrain: Lahore")}}, "settings": settings, "output_dir": self.folder}
        asked = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": given}) + "\n" for n, (method, given) in enumerate((("describe", {}), ("invoke", params)), 1))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=asked, capture_output=True, text=True, encoding="utf-8", timeout=300)
        answers = {answer["id"]: answer for answer in map(json.loads, done.stdout.splitlines())}
        self.assertEqual(answers[1]["result"]["bindings"], ["video.generate.travel-map@1"])
        return answers[2]["result"]["outputs"]["video"]

    def test_the_video(self):
        video = self.ask({**SMALL, "width": 481})
        props = video["props"]
        self.assertEqual((props["width"], props["height"], props["fps"], props["duration_s"]), (480, 270, 10, 4.4))
        self.assertEqual(props["stops"][1], {"name": "Lahore", "place": "Lahore, Pakistan"})
        self.assertAlmostEqual(props["distance_km"], 1030, delta=30)
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(video["path"])
        self.assertEqual(frames, 44)
        self.assertAlmostEqual(seconds, 4.4, delta=0.05)
        with open(video["path"], "rb") as f:
            first = f.read()
        self.assertEqual(sorted(os.listdir(self.folder)), ["stops.txt", "travel-map.mp4"])
        with open(self.ask({**SMALL, "width": 481})["path"], "rb") as f:
            self.assertEqual(f.read(), first)

    def test_it_says_why_the_video_was_not_written(self):
        start = subprocess.Popen

        def stopped(command, **more):
            if more.get("stdin") != subprocess.PIPE:
                return start(command, **more)
            process = start([sys.executable, "-c", "raise SystemExit('no room on the disk')"], **more)
            process.wait()
            return process

        with mock.patch.object(subprocess, "Popen", stopped), self.assertRaises(Stop) as caught:
            film.make(self.list("Lahore\nParis"), None, SMALL, self.folder)
        self.assertEqual(caught.exception.code, "video.not-written")
        self.assertIn("no room on the disk", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
