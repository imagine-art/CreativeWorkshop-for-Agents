"""Tests for video.analyze.track-area. The pictures are drawn here, so where the thing really was is known."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import imageio_ffmpeg
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
HIDE = os.path.join(HERE, "..", "..", "ffmpeg", "src", "adapter.py")
# video.effects.hide-areas runs in the ffmpeg provider's own environment, which sits beside this one.
HIDE_PYTHON = os.path.join(os.path.dirname(sys.prefix), "ffmpeg",
                           *(("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")))
WIDTH, HEIGHT, FPS = 480, 270, 30
PLATE_W, PLATE_H = 90, 40


def _noise(height, width, seed, blur):
    picture = np.random.default_rng(seed).integers(0, 256, (height, width)).astype(np.uint8)
    return cv2.normalize(cv2.GaussianBlur(picture, (0, 0), blur), None, 40, 210, cv2.NORM_MINMAX)


STREET = cv2.cvtColor(_noise(HEIGHT, WIDTH, 1, 3), cv2.COLOR_GRAY2BGR)
PLATE = np.full((PLATE_H, PLATE_W, 3), 235, np.uint8)
cv2.rectangle(PLATE, (2, 2), (PLATE_W - 3, PLATE_H - 3), (20, 20, 20), 2)
cv2.putText(PLATE, "BOO 42", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2, cv2.LINE_AA)


def scene(place):
    """The street with the plate's top left corner at 'place'; None leaves the plate out."""
    picture = STREET.copy()
    if place is not None:
        x, y = place
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(x + PLATE_W, WIDTH), min(y + PLATE_H, HEIGHT)
        if left < right and top < bottom:
            picture[top:bottom, left:right] = PLATE[top - y:bottom - y, left - x:right - x]
    return picture


def film(path, pictures):
    height, width = pictures[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (width, height))
    for picture in pictures:
        writer.write(picture)
    writer.release()
    return path


def ffmpeg(*args):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", *args], check=True)


def box_of(x, y):
    return f"{x},{y} {x + PLATE_W},{y + PLATE_H}"


def call(adapter, capability, inputs, settings, out, python=sys.executable):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": capability, "inputs": {name: {"path": path} for name, path in inputs.items()},
        "settings": settings, "output_dir": out}}
    reply = subprocess.run([python, "-I", adapter], input=json.dumps(request) + "\n",
                           capture_output=True, text=True, check=True).stdout
    return json.loads(reply)


class TrackArea(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def path(self, name):
        return os.path.join(self.folder.name, name)

    def track(self, video, **settings):
        with tempfile.TemporaryDirectory() as out:
            reply = call(ADAPTER, "video.analyze.track-area@1", {"video": video}, settings, out)
            if "error" in reply:
                return reply["error"]["data"]
            self.assertEqual(os.listdir(out), ["areas.json"])     # nothing left over
            with open(reply["result"]["outputs"]["areas"]["path"], encoding="utf-8") as f:
                return json.load(f)

    def assert_on_plate(self, data, places, within=3, width=WIDTH, height=HEIGHT):
        """Every box written sits on the plate where it really was."""
        for area in data["areas"]:
            for now, x, y, w, h in area["boxes"]:
                true = places[round(now * FPS)]
                self.assertIsNotNone(true, f"a box was made up at {now} s")
                found = np.array([x * width, y * height, w * width, h * height])
                self.assertLess(np.abs(found - [*true, PLATE_W, PLATE_H]).max(), within, f"at {now} s")

    def test_follows_forwards_and_backwards_from_the_marked_time(self):
        places = [(30 + 4 * n, 60 + n) for n in range(60)]
        video = film(self.path("moving.mp4"), [scene(p) for p in places])
        data = self.track(video, box=box_of(*places[30]), at=1.0)
        self.assertEqual((data["count"], data["lost"], data["width"], data["height"]), (1, [], WIDTH, HEIGHT))
        boxes = data["areas"][0]["boxes"]
        self.assertEqual(len(boxes), 60)
        self.assertEqual((data["areas"][0]["from"], data["areas"][0]["to"]), (boxes[0][0], boxes[-1][0]))
        self.assert_on_plate(data, places)

    def test_shares_of_the_picture_mark_the_same_area(self):
        places = [(100 + 2 * n, 100) for n in range(20)]
        video = film(self.path("shares.mp4"), [scene(p) for p in places])
        shares = f"{100 / WIDTH},{100 / HEIGHT} {190 / WIDTH},{140 / HEIGHT}"
        self.assert_on_plate(self.track(video, box=shares), places)

    def test_follows_a_thing_that_grows(self):
        pictures, widths = [], []
        for n in range(45):
            grown = 1 + n * 0.015
            move = np.float32([[grown, 0, 200 - 30 * grown], [0, grown, 120 - 10 * grown]])
            plate = cv2.warpAffine(PLATE, move, (WIDTH, HEIGHT))
            cover = cv2.warpAffine(np.full(PLATE.shape[:2], 255, np.uint8), move, (WIDTH, HEIGHT))
            pictures.append(np.where(cover[..., None] > 127, plate, STREET))
            widths.append(PLATE_W * grown)
        data = self.track(film(self.path("closer.mp4"), pictures), box=box_of(170, 110))
        self.assertEqual(data["lost"], [])
        for now, _, _, w, _ in data["areas"][0]["boxes"]:
            self.assertLess(abs(w * WIDTH - widths[round(now * FPS)]), 6)

    def test_leaving_the_picture_is_reported_and_no_box_is_made_up(self):
        places = [(300 + 6 * n, 100) for n in range(60)]           # gone past the right edge for good
        video = film(self.path("leaving.mp4"), [scene(p) for p in places])
        data = self.track(video, box=box_of(*places[0]))
        self.assertEqual(data["count"], 1)
        self.assertEqual(len(data["lost"]), 1)
        self.assertEqual(data["lost"][0]["why"], "left the picture")
        self.assertEqual(data["lost"][0]["to"], round(59 / FPS, 3))
        self.assertLess(data["areas"][0]["to"], (WIDTH - 300) / 6 / FPS)

    def test_takes_up_a_thing_that_comes_back_as_a_second_area(self):
        places = [(100 + 2 * n, 100) for n in range(20)] + [None] * 20 + [(250 + n, 150) for n in range(20)]
        video = film(self.path("back.mp4"), [scene(p) for p in places])
        data = self.track(video, box=box_of(*places[0]))
        self.assertEqual(data["count"], 2)
        self.assert_on_plate(data, places)
        self.assertAlmostEqual(data["lost"][0]["from"], 20 / FPS, delta=0.04)
        self.assertLess(data["areas"][1]["from"] - 40 / FPS, 0.11)

    def test_a_cut_to_another_view_is_not_followed(self):
        other = cv2.cvtColor(_noise(HEIGHT, WIDTH, 9, 3), cv2.COLOR_GRAY2BGR)
        video = film(self.path("cut.mp4"), [scene((100, 100))] * 20 + [other] * 20)
        data = self.track(video, box=box_of(100, 100))
        self.assertAlmostEqual(data["areas"][0]["to"], 19 / FPS, delta=0.04)
        self.assertEqual(data["lost"][0]["to"], round(39 / FPS, 3))

    def test_two_lookalikes_are_not_guessed_between(self):
        twins = scene((60, 40))
        twins[180:180 + PLATE_H, 300:300 + PLATE_W] = PLATE
        video = film(self.path("twins.mp4"), [scene((100, 100))] * 10 + [STREET] * 10 + [twins] * 10)
        data = self.track(video, box=box_of(100, 100))
        self.assertEqual(data["count"], 1)

    def test_variable_frame_rate_keeps_the_real_times(self):
        places = [(100 + 3 * n, 100) for n in range(40)]
        even = film(self.path("even.mp4"), [scene(p) for p in places])
        video = self.path("uneven.mp4")
        ffmpeg("-i", even, "-vf", "setpts='if(lt(N,20),N/30,20/30+(N-20)/10)/TB'", "-fps_mode", "vfr", video)
        data = self.track(video, box=box_of(*places[30]), at=20 / 30 + 10 / 10)
        boxes = data["areas"][0]["boxes"]
        self.assertEqual(len(boxes), 40)
        self.assertAlmostEqual(boxes[-1][0], 20 / 30 + 19 / 10, delta=0.02)
        for n, (_, x, _, _, _) in enumerate(boxes):
            self.assertLess(abs(x * WIDTH - places[n][0]), 3)

    def test_a_phone_video_held_upright_is_read_upright(self):
        places = [(60 + 3 * n, 100) for n in range(30)]
        sideways = [cv2.rotate(scene(p), cv2.ROTATE_90_COUNTERCLOCKWISE) for p in places]
        stored = film(self.path("sideways.mp4"), sideways)
        video = self.path("phone.mp4")
        ffmpeg("-display_rotation", "-90", "-i", stored, "-c", "copy", video)
        data = self.track(video, box=box_of(*places[0]))
        self.assertEqual((data["width"], data["height"]), (WIDTH, HEIGHT))
        self.assert_on_plate(data, places)

    def test_marks_that_cannot_work_are_explained(self):
        video = film(self.path("short.mp4"), [scene((100, 100))] * 10)
        self.assertEqual(self.track(video, box="900,900 990,990")["code"], "input.invalid")
        late = self.track(video, box=box_of(100, 100), at=5)
        self.assertEqual(late["code"], "input.invalid")
        self.assertIn("ends at", late["message"])
        flat = film(self.path("flat.mp4"), [np.full((HEIGHT, WIDTH, 3), 90, np.uint8)] * 5)
        self.assertEqual(self.track(flat, box=box_of(100, 100))["code"], "input.unsuitable")
        with open(self.path("broken.mp4"), "w") as f:
            f.write("not a video")
        self.assertEqual(self.track(self.path("broken.mp4"), box=box_of(1, 1))["code"], "input.unreadable")

    @unittest.skipUnless(os.path.isfile(HIDE_PYTHON), "needs the ffmpeg environment: bin/cw add ffmpeg")
    def test_the_areas_go_straight_into_hide_areas(self):
        places = [(60 + 4 * n, 100) for n in range(45)]
        video = film(self.path("street.mp4"), [scene(p) for p in places])
        with tempfile.TemporaryDirectory() as out:
            nested = os.path.join(out, "a", "b c")
            os.makedirs(nested)
            found = call(ADAPTER, "video.analyze.track-area@1", {"video": video},
                         {"box": box_of(*places[0])}, nested)["result"]["outputs"]["areas"]["path"]
            reply = call(HIDE, "video.effects.hide-areas@1", {"video": video, "areas": found},
                         {"style": "cover", "grow": 0.05}, nested, HIDE_PYTHON)
            hidden = cv2.VideoCapture(reply["result"]["outputs"]["video"]["path"])
            for x, y in places:
                ok, picture = hidden.read()
                self.assertTrue(ok)
                self.assertLess(picture[y + 2:y + PLATE_H - 2, x + 2:x + PLATE_W - 2].max(), 40)
            hidden.release()

    def test_a_plate_moving_across_busy_scenery_is_followed_and_not_the_scenery(self):
        busy = cv2.cvtColor(_noise(HEIGHT, 400, 7, 1), cv2.COLOR_GRAY2BGR)
        pictures = []
        for n in range(30):
            picture = busy.copy()
            picture[100:100 + PLATE_H, 80 + 2 * n:80 + 2 * n + PLATE_W] = PLATE
            pictures.append(picture)
        found = self.track(film(self.path("busy.mp4"), pictures), box=box_of(80, 100))
        boxes = [box for area in found["areas"] for box in area["boxes"]]
        self.assertEqual(len(boxes), 30)
        for n, (_, x, *_) in enumerate(boxes):
            self.assertAlmostEqual(x * 400, 80 + 2 * n, delta=2.5)


if __name__ == "__main__":
    unittest.main()
