"""Provider tests, run inside the tool's own isolated environment.

    .cw/envs/opencv/bin/python -I providers/opencv/tests/test_adapter.py
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from unittest.mock import patch

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
import global_motion as motion  # noqa: E402
sys.path.insert(0, HERE)
from test_continuation import JoinContinuation  # noqa: E402,F401
from test_motion_blur import MotionBlur  # noqa: E402,F401
from test_texture_shimmer import TextureShimmer  # noqa: E402,F401
from test_twin_takes import TwinTakes  # noqa: E402,F401
from test_lens_look import LensLook  # noqa: E402,F401

SIZE = (1000, 1000)


def ask(path, **settings):
    with tempfile.TemporaryDirectory() as out:
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.analyze.track-faces@1", "inputs": {"video": {"path": path}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        with open(reply["result"]["outputs"]["faces"]["path"], encoding="utf-8") as f:
            return json.load(f)


def pictures(path):
    """Every frame, with the colours it was saved with. OpenCV's own reader darkens them, by more on ARM processors."""
    import cv2
    import numpy as np
    import surface
    video = cv2.VideoCapture(path)
    width, height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video.release()
    raw = subprocess.run([surface.ffmpeg(), "-v", "error", "-i", path, *surface.EXACT, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, check=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3))


class ActionPhoto(unittest.TestCase):
    """A red ball thrown across a textured wall: quick at the start, slow at the end, with a still camera."""
    SIZE, COUNT, FPS = (640, 360), 40, 20

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        random = np.random.default_rng(3)
        small = random.integers(90, 140, (36, 64, 3), np.uint8)
        cls.wall = cv2.resize(small, cls.SIZE, interpolation=cv2.INTER_CUBIC)
        cls.path = os.path.join(cls.dir, "throw.avi")
        cls.write(cls.path, [(40 + int(560 * (1 - (1 - n / 39) ** 2)), 180) for n in range(cls.COUNT)])
        cls.still = os.path.join(cls.dir, "still.avi")
        cls.write(cls.still, [None] * 10)

    @classmethod
    def write(cls, path, places):
        video = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), cls.FPS, cls.SIZE)
        for place in places:
            picture = cls.wall.copy()
            if place:
                cv2.circle(picture, place, 22, (20, 20, 230), -1)
            video.write(picture)
        video.release()

    def make(self, path=None, **settings):
        with tempfile.TemporaryDirectory() as out:
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "video.frames.action-photo@1", "inputs": {"video": {"path": path or self.path}},
                "settings": settings, "output_dir": out}}
            reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                              capture_output=True, text=True, check=True).stdout)
            if "error" in reply:
                return reply["error"]["data"]
            image = reply["result"]["outputs"]["image"]
            return cv2.imdecode(np.fromfile(image["path"], np.uint8), cv2.IMREAD_COLOR), image["props"]

    @staticmethod
    def balls(picture):
        red = ((picture[..., 2] > 170) & (picture[..., 1] < 80)).astype(np.uint8)
        _, _, stats, centres = cv2.connectedComponentsWithStats(red)
        return sorted(float(centres[i][0]) for i in range(1, len(stats)) if stats[i][4] > 200)

    def test_shows_the_subject_at_each_moment_on_a_clean_background(self):
        picture, props = self.make(moments=4)
        self.assertEqual(props, {"width": 640, "height": 360, "moments": 4})
        self.assertEqual(len(self.balls(picture)), 4)
        self.assertLess(np.abs(picture[:100].astype(int) - self.wall[:100]).mean(), 4)

    def test_distance_spacing_is_more_even_than_time_spacing(self):
        by_distance = np.diff(self.balls(self.make(moments=5)[0]))
        by_time = np.diff(self.balls(self.make(moments=5, spacing="time")[0]))
        self.assertLess(by_distance.std(), by_time.std() / 2)

    def test_fade_makes_earlier_moments_see_through(self):
        solid = self.make(moments=4)[0]
        faded = self.make(moments=4, fade=0.9)[0]
        redness = [int(faded[180, round(x), 2]) - int(faded[180, round(x), 1]) for x in self.balls(solid)]
        self.assertEqual(redness, sorted(redness))                        # each moment stronger than the one before
        self.assertLess(redness[0], redness[-1] / 3)

    def test_start_and_end_choose_the_part(self):
        picture, _ = self.make(moments=3, start=1.0, end=1.95)
        self.assertGreater(min(self.balls(picture)), 400)

    def test_refuses_a_video_where_nothing_moves(self):
        self.assertEqual(self.make(self.still)["code"], "input.unsuitable")

    def test_refuses_a_file_that_is_not_a_video(self):
        self.assertEqual(self.make(os.path.join(self.dir, "missing.mp4"))["code"], "input.unreadable")

class ReplaceSurface(unittest.TestCase):
    """A sign whose wrong lettering keeps changing, on a wall seen by a moving camera, with someone walking past."""
    SIZE, COUNT, FPS = (480, 270), 30, 15
    PAPER, INK, COAT = (215, 228, 235), (40, 35, 30), (120, 70, 20)

    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        import surface
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        random = np.random.default_rng(5)
        width, height = cls.SIZE
        bricks = random.integers(40, 170, (90, 150), np.uint8)
        wall = cv2.cvtColor(cv2.resize(bricks, (900, 540), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        sign = np.float32([[330, 190], [570, 190], [570, 350], [330, 350]])
        cls.truth, cls.people = [], []
        silent = os.path.join(cls.dir, "silent.avi")
        writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"FFV1"), cls.FPS, cls.SIZE)
        for i in range(cls.COUNT):
            u = i / (cls.COUNT - 1)
            scene = wall.copy()
            cv2.rectangle(scene, (324, 184), (576, 356), (20, 20, 20), -1)
            scene[190:350, 330:570] = cls.PAPER
            for row in range(3):
                x, y = 350 + int(5 * np.sin(i * .9 + row)), 235 + row * 45 + int(4 * np.cos(i * .7 + row))
                cv2.putText(scene, "WRNOG", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, cls.INK, 4, cv2.LINE_AA)
            seen = np.float32([[90 + 60 * u, 60 + 20 * u], [800 - 20 * u, 40 + 50 * u],
                               [810 - 60 * u, 500 - 10 * u], [100 + 20 * u, 480 - 40 * u]])
            camera = cv2.getPerspectiveTransform(seen, np.float32([[0, 0], [width, 0], [width, height], [0, height]]))
            frame = cv2.warpPerspective(scene, camera, cls.SIZE, flags=cv2.INTER_AREA)
            frame = np.clip(frame * (1 - 0.35 * u), 0, 255).astype(np.uint8)
            person = np.zeros((height, width), np.uint8)
            cv2.rectangle(person, (int(-60 + 560 * u), 90), (int(-10 + 560 * u), height), 1, -1)
            frame[person > 0] = cls.COAT
            writer.write(frame)
            cls.truth.append(cv2.perspectiveTransform(sign[None], camera)[0])
            cls.people.append(person > 0)
        writer.release()
        cls.video = os.path.join(cls.dir, "shot.mkv")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-i", silent, "-f", "lavfi", "-i", "sine=440:d=2", "-c:v", "copy",
                        "-c:a", "aac", cls.video], check=True)
        cls.silent = silent
        cls.art = os.path.join(cls.dir, "art.png")
        cv2.imwrite(cls.art, np.full((160, 240, 3), (60, 200, 60), np.uint8))

    def run_on(self, video=None, frame=0, **settings):
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        settings = {"corners": " ".join(f"{x:.2f},{y:.2f}" for x, y in self.truth[frame]), "at": frame / self.FPS,
                    "surroundings": 0.35, "match_light": True, "keep_in_front": True, **settings}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.composite.replace-surface@1", "settings": settings, "output_dir": out.name,
            "inputs": {"video": {"path": video or self.video}, "artwork": {"path": self.art}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            self.assertEqual(os.listdir(out.name), [])
            return reply["error"]["data"], None
        video = reply["result"]["outputs"]["video"]
        return video, pictures(video["path"])

    def test_artwork_covers_the_sign_and_stays_behind_people(self):
        import cv2
        import numpy as np
        for marked in (0, 15):
            video, frames = self.run_on(frame=marked)
            self.assertEqual(len(frames), self.COUNT)
            self.assertTrue(video["props"]["has_audio"])
            for i, (frame, quad, person) in enumerate(zip(frames, self.truth, self.people)):
                with self.subTest(marked=marked, frame=i):
                    sign = np.zeros(person.shape, np.uint8)
                    cv2.fillConvexPoly(sign, np.int32(np.rint(quad)), 1)
                    core = cv2.erode(sign, np.ones((7, 7))) > 0
                    clear = core & (cv2.dilate(person.astype(np.uint8), np.ones((9, 9))) == 0)
                    walker = core & (cv2.erode(person.astype(np.uint8), np.ones((7, 7))) > 0)
                    pixels = frame.astype(int)
                    green = pixels[..., 1] - pixels[..., [0, 2]].max(2) > 40
                    around = (cv2.dilate(sign, np.ones((11, 11))) == 0) & ~person
                    if clear.sum() > 200:
                        self.assertGreater(green[clear].mean(), 0.97)
                    if walker.sum() > 200:
                        self.assertLess(green[walker].mean(), 0.03)
                    self.assertEqual(green[around].sum(), 0)

    def test_light_follows_the_scene(self):
        import numpy as np

        def level(frame, quad):
            x, y = np.rint(quad.mean(0)).astype(int)
            return frame[y - 5:y + 5, x + 25:x + 35, 1].mean()

        _, lit = self.run_on(frame=15)
        _, flat = self.run_on(frame=15, match_light=False)
        self.assertLess(level(lit[-1], self.truth[-1]) / level(lit[0], self.truth[0]), 0.8)
        self.assertAlmostEqual(level(flat[-1], self.truth[-1]) / level(flat[0], self.truth[0]), 1, delta=0.05)

    def test_lasting_shade_keeps_its_depth_and_tint(self):
        import cv2
        import numpy as np
        import surface
        view = np.full((180, 480, 3), (150, 180, 200), np.uint8)
        view[:, 300:] = (108, 110, 108)                        # cool shade over the right side
        cv2.putText(view, "WRNOG", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (30, 30, 30), 4, cv2.LINE_AA)
        still = surface.Surface([view] * 3).still
        np.testing.assert_allclose(still[20:160, 20:260], 1, atol=0.04)
        np.testing.assert_allclose(still[90, 420], np.divide((108, 110, 108), (150, 180, 200)), atol=0.04)

    def test_a_person_half_past_the_edge_stays_in_front(self):
        import numpy as np
        import surface
        paper = np.full((180, 480, 3), (150, 180, 200), np.uint8)
        look = surface.Surface([paper] * 3)
        leaving, inside = paper.copy(), paper.copy()
        leaving[130:, 470:] = self.COAT
        inside[100:, 440:470] = self.COAT
        self.assertGreater(look.read(leaving)[1][140:, 472:].mean(), 0.95)
        front = look.read(inside)[1]
        self.assertGreater(front[110:, 445:465].mean(), 0.95)
        self.assertEqual(front[110:, 474:].max(), 0)           # the sign is visible again between them and the edge

    def test_the_rest_of_the_picture_keeps_its_colours(self):
        import cv2
        import numpy as np
        source = cv2.VideoCapture(self.silent)
        _, frames = self.run_on(self.silent)
        for i, frame in enumerate(frames):
            before = source.read()[1]
            sign = np.zeros(before.shape[:2], np.uint8)
            cv2.fillConvexPoly(sign, np.int32(np.rint(self.truth[i])), 1)
            rest = cv2.dilate(sign, np.ones((11, 11))) == 0
            self.assertLess(abs((frame.astype(float) - before)[rest].mean()), 0.7)
        source.release()

    def test_shares_and_silent_video(self):
        shares = " ".join(f"{x / self.SIZE[0]:.5f},{y / self.SIZE[1]:.5f}" for x, y in self.truth[0])
        video, frames = self.run_on(self.silent, corners=shares)
        self.assertFalse(video["props"]["has_audio"])
        self.assertEqual(len(frames), self.COUNT)

    def test_truncated_shot_never_publishes_a_shorter_video(self):
        import surface
        path = os.path.join(self.dir, "truncated.mp4")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-i", self.silent, "-c:v", "libx264",
                        "-g", "1", "-movflags", "+faststart", path], check=True)
        os.truncate(path, os.path.getsize(path) // 2)
        problem, _ = self.run_on(path)
        self.assertEqual(problem["code"], "input.unreadable")

    def test_mp4_cut_between_complete_frames_is_still_incomplete(self):
        import surface
        path = os.path.join(self.dir, "missing-packets.mp4")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-i", self.silent, "-frames:v", "8", "-c:v", "libx264",
                        "-g", "1", "-movflags", "+faststart", path], check=True)
        packets = subprocess.check_output([surface.ffmpeg(), "-v", "error", "-i", path, "-c:v", "copy",
                                           "-f", "framecrc", "-"], text=True)
        sizes = [int(line.split(",")[4]) for line in packets.splitlines() if not line.startswith("#")]
        os.truncate(path, os.path.getsize(path) - sum(sizes[-4:]))
        problem, _ = self.run_on(path)
        self.assertEqual(problem.get("code"), "input.unreadable")

    def test_tracking_failure_closes_frame_file_even_if_tracker_retains_it(self):
        import surface
        settings = {"corners": " ".join(f"{x},{y}" for x, y in self.truth[0]), "at": 0, "surroundings": 0.35}
        with tempfile.TemporaryDirectory() as out:
            # Retain the tracker's argument just as a traceback would. Windows
            # cannot remove the temporary directory while the file is in use.
            with patch.object(surface, "follow", side_effect=surface.Lost("cut")) as tracker:
                with self.assertRaisesRegex(surface.Lost, "cut"):
                    surface.replace(self.silent, self.art, settings, out)
            frames = tracker.call_args.args[0]
            self.assertTrue(frames.closed)
            self.assertEqual(os.listdir(out), [])

    def test_paint_failure_closes_encoder_and_preserves_previous_output(self):
        import surface
        settings = {"corners": " ".join(f"{x},{y}" for x, y in self.truth[0]),
                    "at": 0, "surroundings": 0.35, "match_light": False, "keep_in_front": False}
        with tempfile.TemporaryDirectory() as out:
            previous = os.path.join(out, "video.mp4")
            with open(previous, "wb") as f:
                f.write(b"previous")
            with patch.object(surface, "paint", side_effect=RuntimeError("paint failed")):
                with self.assertRaisesRegex(RuntimeError, "paint failed"):
                    surface.replace(self.silent, self.art, settings, out)
            self.assertEqual(os.listdir(out), ["video.mp4"])
            with open(previous, "rb") as f:
                self.assertEqual(f.read(), b"previous")

    def test_non_square_pixels_keep_their_shape_even_when_rotated(self):
        import surface
        wide = os.path.join(self.dir, "wide.mp4")
        rotated = os.path.join(self.dir, "rotated.mp4")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-i", self.silent, "-frames:v", "4",
                        "-vf", "setsar=4/3", "-c:v", "libx264", wide], check=True)
        subprocess.run([surface.ffmpeg(), "-v", "error", "-display_rotation", "90", "-i", wide,
                        "-c", "copy", rotated], check=True)
        for path, size, sar in ((wide, self.SIZE, "4:3"), (rotated, self.SIZE[::-1], "3:4")):
            with self.subTest(path=path):
                result, frames = self.run_on(path, corners="0.3,0.3 0.7,0.3 0.7,0.7 0.3,0.7")
                self.assertEqual(len(frames), 4)
                self.assertEqual(frames[0].shape[:2], size[::-1])
                info = subprocess.run([surface.ffmpeg(), "-hide_banner", "-i", result["path"]],
                                      capture_output=True, text=True).stderr
                self.assertIn("SAR " + sar, info)

    def test_artwork_respects_jpeg_orientation(self):
        import cv2
        import numpy as np
        import surface
        artwork = np.zeros((20, 40, 3), np.uint8)
        artwork[:, :20, 2] = 255
        jpeg = cv2.imencode(".jpg", artwork)[1].tobytes()
        # EXIF orientation 6 displays the red left half at the top.
        exif = bytes.fromhex("ffe1 0022 457869660000 49492a00 08000000 0100 1201 0300 01000000 06000000 00000000")
        path = os.path.join(self.dir, "upright.jpg")
        with open(path, "wb") as f:
            f.write(jpeg[:2] + exif + jpeg[2:])
        upright = surface.artwork(path)
        self.assertEqual(upright.shape, (40, 20, 4))
        self.assertGreater(upright[5, 10, 2], 245)
        self.assertLess(upright[35, 10, 2], 10)

    def test_bad_requests_are_explained(self):
        for settings in ({"corners": "0.1,0.1 0.9,0.1"}, {"corners": "0.1,0.1 0.1,0.9 0.9,0.9 0.9,0.1"},
                         {"corners": "0.1,0.1 0.9,0.9 0.9,0.1 0.1,0.9"}, {"at": 9}):
            with self.subTest(settings=settings):
                self.assertEqual(self.run_on(**settings)[0]["code"], "input.invalid")

    def test_a_cut_is_reported_with_its_time(self):
        import cv2
        import numpy as np
        path = os.path.join(self.dir, "cut.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), self.FPS, self.SIZE)
        capture = cv2.VideoCapture(self.silent)
        for i in range(20):
            frame = capture.read()[1]
            writer.write(frame if i < 10 else np.full_like(frame, 90))
        capture.release()
        writer.release()
        problem, _ = self.run_on(path)
        self.assertEqual(problem["code"], "input.unsuitable")
        self.assertIn("0.67 s", problem["message"])


class RemoveObject(unittest.TestCase):
    """A walker in front of a detailed wall with lettering, seen by a moving camera, next to the same shot without them."""
    SIZE, COUNT, FPS = (480, 270), 36, 15

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        random = np.random.default_rng(7)
        wall = cv2.resize(random.integers(60, 190, (34, 57, 3), np.uint8), (900, 540), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(wall, (230, 150), (670, 330), (205, 215, 220), -1)
        for row, text in enumerate(("OPEN DAILY", "FRESH BREAD")):
            cv2.putText(wall, text, (250, 220 + 70 * row), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (40, 30, 30), 4, cv2.LINE_AA)
        cls.wall = wall

    def shot(self, name, path=lambda u: 60 + 360 * u, other=None, codec="FFV1", shape=None):
        """Writes the shot; returns its path, the frames without anyone, where they are, and a box at the start."""
        width, height = self.SIZE
        file = os.path.join(self.dir, name)
        writer = cv2.VideoWriter(file, cv2.VideoWriter_fourcc(*codec), self.FPS, self.SIZE)
        empty, where = [], []
        for i in range(self.COUNT):
            u = i / (self.COUNT - 1)
            seen = np.float32([[120 + 60 * u, 60 + 10 * u], [760 + 40 * u, 60 + 10 * u],
                               [760 + 40 * u, 420 + 10 * u], [120 + 60 * u, 420 + 10 * u]])
            camera = cv2.getPerspectiveTransform(seen, np.float32([[0, 0], [width, 0], [width, height], [0, height]]))
            frame = cv2.warpPerspective(self.wall, camera, self.SIZE, flags=cv2.INTER_AREA)
            frame = np.clip(frame * (1 - 0.2 * u), 0, 255).astype(np.uint8)          # the light fades
            empty.append(frame.copy())
            person = np.zeros((height, width), np.uint8)
            x = int(path(u))
            cv2.circle(person, (x, 90), 13, 1, -1)
            cv2.rectangle(person, (x - 17, 100), (x + 17, 190), 1, -1)
            for side in (-1, 1):
                foot = x + int(side * 16 * np.sin(i * 0.8))
                cv2.line(person, (x, 185), (foot, 245), 1, 11)
            frame[person > 0] = (110, 60, 25)
            if other:
                x = int(other(u))
                cv2.rectangle(frame, (x - 16, 80), (x + 16, 245), (30, 30, 170), -1)
            writer.write(frame)
            where.append(person > 0)
        writer.release()
        x = path(0)
        return file, empty, where, f"{x - 30},70 {x + 30},255"

    def run_on(self, video, **settings):
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.restore.remove-object@1", "settings": {"at": 0, "margin": 0, **settings},
            "output_dir": out.name, "inputs": {"video": {"path": video}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            self.assertEqual(os.listdir(out.name), [])
            return reply["error"]["data"], []
        self.assertEqual(os.listdir(out.name), ["video.mp4"])
        result = reply["result"]["outputs"]["video"]
        return result, pictures(result["path"])

    def test_the_real_background_comes_back(self):
        video, empty, where, box = self.shot("walk.avi")
        result, frames = self.run_on(video, box=box)
        self.assertNotIn("code", result)
        self.assertEqual(len(frames), self.COUNT)
        self.assertFalse(result["props"]["has_audio"])
        source = cv2.VideoCapture(video)
        for i, frame in enumerate(frames):
            before = source.read()[1].astype(float)
            with self.subTest(frame=i):
                hole = where[i]
                wrong = np.abs(frame.astype(float) - empty[i])[hole].mean()
                self.assertLess(wrong, 9)
                self.assertLess(wrong, 0.15 * np.abs(before - empty[i])[hole].mean())
                rest = cv2.dilate(hole.astype(np.uint8), np.ones((61, 61))) == 0
                self.assertLess(np.abs(frame.astype(float) - before)[rest].mean(), 4)
        source.release()

    def test_remove_uses_the_box_on_a_full_size_thumbnail(self):
        import surface
        source, empty, where, _ = self.shot("squeezed.avi")
        video = os.path.join(self.dir, "wide.mkv")
        still = os.path.join(self.dir, "still.png")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-i", source, "-vf", "setsar=2/1",
                        "-c:v", "ffv1", video], check=True)
        # Read the walker's box from a still rendered at the video's displayed width.
        subprocess.run([surface.ffmpeg(), "-v", "error", "-i", video, "-vf", "scale=iw*sar:ih,setsar=1",
                        "-frames:v", "1", still], check=True)
        image = cv2.imread(still)
        self.assertEqual(image.shape[:2], (270, 960))
        y, x = np.nonzero(np.all(image == (110, 60, 25), axis=2))
        box = f"{x.min() - 6},{y.min() - 5} {x.max() + 7},{y.max() + 6}"
        result, frames = self.run_on(video, box=box)
        self.assertNotIn("code", result)
        self.assertEqual(len(frames), self.COUNT)
        self.assertEqual(surface.Clip(result["path"]).sar, "2/1")
        for i in (0, 18, 35):
            self.assertLess(np.abs(frames[i].astype(float) - empty[i])[where[i]].mean(), 9)

    def test_it_can_be_marked_in_any_frame_and_keeps_the_sound(self):
        import surface
        silent, empty, where, _ = self.shot("middle.avi")
        video = os.path.join(self.dir, "middle.mkv")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-i", silent, "-f", "lavfi", "-i", "sine=440:d=2.4",
                        "-c:v", "copy", "-c:a", "aac", video], check=True)
        y, x = np.nonzero(where[18])
        shares = f"{(x.min() - 5) / 480:.4f},{(y.min() - 5) / 270:.4f} {(x.max() + 5) / 480:.4f},{(y.max() + 5) / 270:.4f}"
        result, frames = self.run_on(video, box=shares, at=18 / self.FPS)
        self.assertNotIn("code", result)
        self.assertTrue(result["props"]["has_audio"])
        wrong = [np.abs(frame.astype(float) - behind)[hole].mean() for frame, behind, hole in zip(frames, empty, where, strict=True)]
        self.assertLess(np.mean(wrong), 9)
        self.assertLess(max(wrong), 14)

    def test_someone_else_in_the_shot_stays(self):
        video, _, _, box = self.shot("two.avi", path=lambda u: 60 + 130 * u, other=lambda u: 300 + 130 * u)
        _, frames = self.run_on(video, box=box)
        for i, frame in enumerate(frames):
            x = int(300 + 130 * i / (self.COUNT - 1))
            blue, _, red = frame[100:230, x - 10:x + 10].reshape(-1, 3).mean(0)
            self.assertGreater(red - blue, 90)

    def test_a_lone_walker_can_enter_and_leave_the_frame(self):
        video, empty, where, _ = self.shot("across-frame.avi", path=lambda u: -26 + 550 * u)
        y, x = np.nonzero(where[18])
        box = f"{x.min() - 10},{y.min() - 7} {x.max() + 11},{y.max() + 8}"
        result, frames = self.run_on(video, box=box, at=18 / self.FPS)
        self.assertNotIn("code", result)
        self.assertEqual(len(frames), self.COUNT)
        for i in (3, 9, 18, 29, 32):
            with self.subTest(frame=i):
                self.assertLess(np.abs(frames[i].astype(float) - empty[i])[where[i]].mean(), 12)

    def test_crossing_someone_else_is_refused(self):
        video, _, _, box = self.shot("cross.avi", other=lambda u: 420 - 360 * u)
        problem, _ = self.run_on(video, box=box)
        self.assertEqual(problem.get("code"), "input.unsuitable")
        self.assertIn("something else that moves", problem["message"])

    def test_standing_still_is_refused_instead_of_guessed(self):
        # with the camera, so that the wall behind is never seen
        video, _, _, box = self.shot("still.avi", path=lambda u: 240 - 45 * u)
        problem, _ = self.run_on(video, box=box)
        self.assertEqual(problem.get("code"), "input.unsuitable")

    def test_an_empty_box_and_bad_requests_are_explained(self):
        video, _, _, box = self.shot("bad.avi")
        self.assertEqual(self.run_on(video, box="400,20 470,120")[0]["code"], "input.unsuitable")
        for settings in ({"box": "0.1,0.1"}, {"box": "5000,5000 6000,6000"}, {"box": box, "at": 9}):
            with self.subTest(settings=settings):
                self.assertEqual(self.run_on(video, **settings)[0]["code"], "input.invalid")

    def test_a_shot_that_is_cut_short_is_never_published(self):
        import surface
        video, _, _, box = self.shot("whole.avi")
        for ending, options in ((".mkv", []), (".mp4", ["-movflags", "+faststart"])):
            with self.subTest(ending=ending):
                path = os.path.join(self.dir, "short" + ending)
                subprocess.run([surface.ffmpeg(), "-v", "error", "-i", video, "-g", "1", *options, path], check=True)
                os.truncate(path, os.path.getsize(path) // 2)
                self.assertEqual(self.run_on(path, box=box)[0]["code"], "input.unreadable")

    def test_a_cut_is_reported_with_its_time(self):
        source, _, _, box = self.shot("before-cut.avi")
        path = os.path.join(self.dir, "cut.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), self.FPS, self.SIZE)
        capture = cv2.VideoCapture(source)
        for i in range(20):
            frame = capture.read()[1]
            writer.write(frame if i < 10 else np.full_like(frame, 90))
        capture.release()
        writer.release()
        problem, _ = self.run_on(path, box=box)
        self.assertEqual(problem["code"], "input.unsuitable")
        self.assertIn("0.67 s", problem["message"])


class Blocking(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = tmp.name

    def preview(self, plan, **settings):
        path = os.path.join(self.out, "plan.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(plan, f)
        settings = {"fps": 24, "portrait": False, "vertical_fov": 42, **settings}
        params = {"capability": "video.generate.blocking@1", "inputs": {"plan": {"path": path}},
                  "settings": settings, "output_dir": self.out}
        request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": params})
        return json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=request + "\n",
                                         text=True, capture_output=True, check=True).stdout)

    def test_decoded_portrait_crossing(self):
        import cv2
        import numpy as np
        result = self.preview({"duration": 1, "actors": [[[-0.5, 0, 0], [0.5, 0, 0]]]}, fps=10, portrait=True)
        video = result["result"]["outputs"]["video"]
        self.assertEqual(video["props"]["duration"], 1)
        capture = cv2.VideoCapture(video["path"])
        try:
            self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 10)
            centres = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                self.assertEqual(frame.shape[:2], (640, 360))
                centres.append(np.where(frame[:, :, 2] > 200)[1].mean())
            self.assertEqual(len(centres), 10)
            self.assertLess(centres[0], 150)
            self.assertGreater(centres[-1], 210)
        finally:
            capture.release()

    def test_tilt_keeps_feet_on_target(self):
        import blocking
        import numpy as np
        camera = np.array([[0, 1, 6], [0, 6, 2]])
        origin = np.zeros((2, 3))
        for t in (0, 0.5, 1):
            with self.subTest(t=t):
                frame = blocking.frame((640, 360), 469, camera, origin, [origin], t)
                # The camera aims at the feet, so they stay at the frame centre.
                self.assertEqual(np.flatnonzero(frame[:, 320, 2] > 200)[-1], 180)

    def test_bad_camera_never_publishes_a_partial_clip(self):
        for fps in (9, 24):
            for move in ({"camera": [[0, 1, 2], [0, 1, -2]]},
                         {"camera": [[0, 6, 0]] * 2, "target": [[-1, 0, 0], [2, 0, 0]]}):
                with self.subTest(fps=fps, move=move):
                    reply = self.preview({"duration": 1, **move}, fps=fps)
                    self.assertEqual(reply["error"]["data"]["code"], "input.invalid")
                    self.assertEqual(os.listdir(self.out), ["plan.json"])

    def test_camera_can_pass_beside_target(self):
        reply = self.preview({"duration": 1, "camera": [[0.5, 1, 2], [0.5, 1, -2]]})
        self.assertIn("video", reply["result"]["outputs"])

    def test_bad_shot_plans(self):
        for plan in [{"duration": 3600}, {"duration": 1, "actors": []},
                     {"duration": 1, "camera": [[0, 1], [0, 0, 0]]},
                     {"duration": 1, "camera": [[0, 6, 0]] * 2},
                     {"duration": 1, "target": [[101, 0, 0]] * 2},
                     {"duration": 1, "padding": " " * 65536}]:
            with self.subTest(keys=list(plan)):
                self.assertEqual(self.preview(plan)["error"]["data"]["code"], "input.invalid")

    def test_encoder_failure_preserves_previous_output(self):
        path = os.path.join(self.out, "plan.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"duration": 1}, f)
        output = os.path.join(self.out, "blocking.mp4")
        with open(output, "wb") as f:
            f.write(b"previous")
        with patch("cv2.VideoWriter") as writer, self.assertRaises(adapter.ProviderError) as raised:
            writer.return_value.isOpened.return_value = False
            adapter.preview(path, {"fps": 24, "portrait": False, "vertical_fov": 42}, self.out)
        self.assertIn("MP4", raised.exception.fix)
        with open(output, "rb") as f:
            self.assertEqual(f.read(), b"previous")
        self.assertEqual(sorted(os.listdir(self.out)), ["blocking.mp4", "plan.json"])

    def test_front_marker_occludes_rear(self):
        import blocking
        import numpy as np
        eye = np.array([[0, 1, 6]] * 2)
        target = np.array([[0, 1, 0]] * 2)
        near = np.array([[0, 0, 1]] * 2)
        far = np.array([[0, 0, 0]] * 2)
        front = blocking.frame((640, 360), 400, eye, target, [near, far], 0)
        reverse = blocking.frame((640, 360), 400, eye, target, [far, near], 0)
        self.assertGreater(front[165, 320, 2], reverse[165, 320, 2])


class Faces(unittest.TestCase):
    def test_one_moving_face_is_one_track_that_follows_it(self):
        found = ask(os.path.join(FIXTURES, "video", "face.mp4"))
        self.assertEqual((found["count"], found["width"], found["height"]), (1, 480, 270))
        boxes = found["faces"][0]["boxes"]
        self.assertGreater(len(boxes), 20)
        for time, x, _y, _w, _h in boxes:                      # the test face moves 100 pixels a second
            self.assertAlmostEqual((x - boxes[0][1]) * 480, 100 * time, delta=5)

    def test_faces_are_found_from_a_folder_with_letters_outside_english(self):
        # On Windows the home folder carries the person's name, and the face model is installed inside it.
        video = os.path.join(FIXTURES, "video", "face.mp4")
        expected = ask(video)
        files = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
        for name in ("Jos\u00e9", "\u0645\u062d\u0645\u062f \u0639\u0644\u06cc"):
            with self.subTest(folder=name), tempfile.TemporaryDirectory() as folder:
                home = os.path.join(folder, name)
                os.mkdir(home)
                shutil.copy(os.path.join(files, "yunet.onnx"), home)
                with patch.dict(os.environ, {"CW_FILES_DIR": home}):
                    self.assertEqual(ask(video), expected)

    def test_the_same_video_gives_the_same_answer(self):
        path = os.path.join(FIXTURES, "video", "face.mp4")
        self.assertEqual(ask(path), ask(path))

    def test_a_phone_held_upright_is_seen_upright(self):
        import struct
        with open(os.path.join(FIXTURES, "video", "face.mp4"), "rb") as f:
            data = f.read()
        flat = struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
        track = data.index(flat, data.index(b"tkhd"))                      # the picture's own turn, not the movie's
        turned = struct.pack(">9i", 0, 65536, 0, -65536, 0, 0, 270 << 16, 0, 1 << 30)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "turned.mp4")
            with open(path, "wb") as f:
                f.write(data[:track] + turned + data[track + 36:])
            found = ask(path)
        self.assertEqual((found["width"], found["height"]), (270, 480))

    def test_no_faces_is_an_answer_not_an_error(self):
        self.assertEqual(ask(os.path.join(FIXTURES, "video", "clip.mp4"))["faces"], [])

    def test_a_file_that_is_not_a_video_says_so(self):
        self.assertEqual(ask(os.path.join(FIXTURES, "text", "sample.txt"))["code"], "input.unreadable")


class Joining(unittest.TestCase):
    def test_brief_sightings_are_available_without_changing_the_camera_tracks(self):
        steady, brief = (0.1, 0.2, 0.1, 0.2), (0.7, 0.2, 0.1, 0.2)
        seen = [(0, [steady]), (0.1, [steady, brief]), (0.2, [steady, brief]), (0.3, [steady])]
        with tempfile.TemporaryDirectory() as folder, patch.object(adapter, "look", return_value=(seen, SIZE, 0.4)):
            output = adapter.track_faces("input.mp4", {}, folder)["faces"]
            with open(output["path"], encoding="utf-8") as f:
                data = json.load(f)
        self.assertEqual(data["count"], 1)
        self.assertEqual(len(data["faces"][0]["boxes"]), 4)
        self.assertEqual(data["brief"][0]["boxes"], [[0.1, *brief], [0.2, *brief]])

    def test_a_fast_mover_stays_one_face(self):
        seen = [(n / 8, [(0.05 + 0.08 * n, 0.4, 0.05, 0.07)]) for n in range(11)]
        self.assertEqual([len(t) for t in adapter.join(seen, SIZE)], [11])

    def test_two_people_side_by_side_do_not_swap(self):
        seen = [(n / 8, sorted([(0.3 + 0.002 * n, 0.4, 0.08, 0.1), (0.5 - 0.002 * n, 0.4, 0.08, 0.1)])) for n in range(20)]
        for track in adapter.join(seen, SIZE):
            self.assertLess(max(abs(a[1] - b[1]) for a, b in zip(track, track[1:])), 0.01)

    def test_a_turned_head_is_the_same_face_and_a_glimpse_is_nothing(self):
        face = (0.4, 0.4, 0.08, 0.1)
        seen = [(n / 8, [face] if not 5 < n < 10 else []) for n in range(20)] + [(2.5, [face, (0.9, 0.9, 0.02, 0.03)])]
        self.assertEqual(len(adapter.join(seen, SIZE)), 1)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.wall = self.rng.integers(10, 230, (240, 320), np.uint8)

    def test_translation_in_picture_fractions(self):
        result = motion.measure(self.wall, np.roll(self.wall, (-4, 8), axis=(0, 1)))
        self.assertAlmostEqual(result["dx"], 8/320, delta=.002)
        self.assertAlmostEqual(result["dy"], -4/240, delta=.002)
        self.assertAlmostEqual(result["scale"], 1, delta=.002)

    def test_scale_and_clockwise_rotation_about_picture_center(self):
        wall = cv2.GaussianBlur(self.wall, (5, 5), 1)
        transform = cv2.getRotationMatrix2D((159.5, 119.5), -2, 1.03)
        result = motion.measure(wall, cv2.warpAffine(wall, transform, (320, 240)))
        self.assertAlmostEqual(result["clockwise_degrees"], 2, delta=.15)
        self.assertAlmostEqual(result["scale"], 1.03, delta=.003)
        self.assertAlmostEqual(result["dx"], 0, delta=.002)

    def test_foreground_motion_on_stationary_background(self):
        a, b = self.wall.copy(), self.wall.copy()
        actor = self.rng.integers(0, 255, (100, 70), np.uint8)
        a[75:175, 70:140] = actor
        b[75:175, 90:160] = actor
        result = motion.measure(a, b)
        self.assertAlmostEqual(result["dx"], 0, delta=.002)
        self.assertGreater(result["coverage"], .5)

    def test_unknown_for_blank_frames_cuts_and_isolated_motion(self):
        blank = np.zeros_like(self.wall)
        self.assertEqual(motion.measure(blank, blank)["unknown"], "too_few_details")
        self.assertIn("unknown", motion.measure(self.wall, self.rng.integers(0, 255, self.wall.shape, np.uint8)))
        blank[80:160, 120:200] = self.wall[80:160, 120:200]
        self.assertEqual(motion.measure(blank, np.roll(blank, 2, axis=1))["unknown"], "localized_tracks")

    def test_provider_samples_timestamps_and_resumes_after_a_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "motion.avi")
            writer = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
            self.assertTrue(writer.isOpened())
            for i in range(11):
                frame = np.zeros_like(self.wall) if i == 4 else np.roll(self.wall, i, axis=1)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
            writer.release()
            request = {"jsonrpc":"2.0", "id":1, "method":"invoke", "params":{
                "capability":"video.analyze.global-motion@1", "inputs":{"video":{"path":src}},
                "settings":{"rate":5}, "output_dir":tmp}}
            reply = json.loads(subprocess.check_output([sys.executable, "-I", ADAPTER],
                                                       text=True, input=json.dumps(request)+"\n"))
            self.assertIn("result", reply, reply)
            with open(reply["result"]["outputs"]["motion"]["path"], encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["measured"], 3)
            self.assertEqual([p["to"] for p in data["intervals"]], [.2, .4, .6, .8, 1])
            self.assertIn("unknown", data["intervals"][2])
            self.assertAlmostEqual(data["intervals"][3]["dx"], 2/320, delta=.002)


class Panorama(unittest.TestCase):
    """A wall of shapes, photographed by a camera that turns on one spot."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir, random = tmp.name, np.random.default_rng(3)
        cls.scene = cv2.resize(random.integers(60, 200, (30, 80, 3), np.uint8), (2400, 900), interpolation=cv2.INTER_CUBIC)
        for x, y, size, *color in random.integers(0, (2400, 900, 40, 255, 255, 255), (900, 6)).tolist():
            cv2.rectangle(cls.scene, (x, y), (x + size + 6, y + size // 2 + 6), color, -1)
        cls.left, cls.middle, cls.right = (cls.view(angle, f"view{angle}.png") for angle in (-28, 0, 28))
        cls.other = cls.save("other.png", random.integers(0, 255, (300, 400, 3), np.uint8))

    @classmethod
    def save(cls, name, picture):
        path = os.path.join(cls.dir, name)
        cv2.imwrite(path, picture)
        return path

    @classmethod
    def view(cls, degrees, name):
        cos, sin = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        lens = np.array([[350, 0, 200], [0, 350, 150], [0, 0, 1.0]])
        wall = np.array([[600, 0, 1200], [0, 600, 450], [0, 0, 1.0]])
        turn = np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]])
        return cls.save(name, cv2.warpPerspective(cls.scene, lens @ np.linalg.inv(turn) @ np.linalg.inv(wall),
                                                  (400, 300), flags=cv2.INTER_AREA))

    def call(self, capability, path, settings=None, **others):
        out = tempfile.mkdtemp(dir=self.dir)
        inputs = {"image": {"path": path}, **{name: {"path": other} for name, other in others.items()}}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": capability, "inputs": inputs, "settings": settings or {}, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        return reply["result"]["outputs"] if "result" in reply else reply["error"]["data"]

    def join(self, path, following, *more, **settings):
        return self.call("image.composite.panorama@1", path, {"extra_images": ",".join(more), **settings},
                         following=following)

    def test_photos_in_any_order_become_one_wide_picture(self):
        for order in ((self.left, self.middle, self.right), (self.right, self.left, self.middle)):
            image = self.join(*order)["image"]
            self.assertGreater(image["props"]["width"], 680)
            self.assertEqual(cv2.imread(image["path"]).shape[:2], (image["props"]["height"], image["props"]["width"]))

    def test_the_same_photos_give_the_same_file(self):
        first, second = (self.join(self.left, self.middle)["image"]["path"] for _ in range(2))
        with open(first, "rb") as one, open(second, "rb") as two:
            self.assertEqual(one.read(), two.read())

    def test_edges(self):
        kept = cv2.imread(self.join(self.left, self.middle, self.right, edges="transparent")["image"]["path"], -1)
        self.assertEqual(kept.shape[2], 4)
        self.assertTrue(0 < (kept[..., 3] == 0).mean() < 0.3)
        cut = cv2.imread(self.join(self.left, self.middle, self.right)["image"]["path"])
        self.assertLess(cut.shape[0], kept.shape[0])
        self.assertGreater(cut.max(axis=2)[[0, -1]].min(), 5)        # no empty corner is left

    def test_a_flat_poster_scanned_in_parts(self):
        parts = [self.save(f"part{x}.png", self.scene[100:700, x:x + 600]) for x in (0, 350)]
        image = self.join(*parts, kind="flat", edges="black")["image"]
        self.assertAlmostEqual(image["props"]["width"], 950, delta=12)

    def test_a_photo_of_something_else_is_named_instead_of_dropped(self):
        self.assertIn("other.png", self.join(self.left, self.middle, self.other)["message"])
        self.assertIn("do not share enough", self.join(self.left, self.other)["message"])

    def test_crop_keeps_a_one_pixel_strip(self):
        import panorama
        picture = np.ones((4, 1400, 3), np.uint8)
        mask = np.ones((4, 1400), bool)
        mask[:, 0] = False
        self.assertEqual(panorama._crop(picture, mask).shape, (4, 1399, 3))

    def test_no_overlap_names_both_inputs(self):
        message = self.join(self.left, self.other)["message"]
        for path in (self.left, self.other):
            self.assertIn(os.path.basename(path), message)

    def test_a_missing_photo_is_named(self):
        reply = self.join(self.left, self.middle, os.path.join(self.dir, "gone.png"))
        self.assertEqual(reply["code"], "input.unreadable")
        self.assertIn("gone.png", reply["message"])

    def test_a_comma_in_a_file_name(self):
        path = self.save("right, evening.png", cv2.imread(self.right))
        self.assertEqual(self.join(self.left, self.middle, path)["image"]["props"]["photos"], 3)

    def test_the_colour_profile_stays(self):
        import photos
        icc = b"\0" * 16 + b"RGB " + b"\0" * 108
        tagged = []
        for path in (self.left, self.middle):
            tagged.append(path[:-4] + "-icc.png")
            photos.write(tagged[-1], cv2.imread(path), icc)
        with open(self.join(*tagged)["image"]["path"], "rb") as f:
            self.assertEqual(photos.profile(f.read()), icc)


class LongScreenshot(unittest.TestCase):
    """A page of lines seen through a phone: a bar with a clock on top, a bar at the bottom and a round button over the page."""
    WIDE, HIGH, TOP, BOTTOM = 300, 500, 50, 40

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir, random = tmp.name, np.random.default_rng(8)
        cls.page = np.full((1600, cls.WIDE, 3), 240, np.uint8)
        for y in range(20, 1590, 26):
            words = "".join(chr(97 + n) for n in random.integers(0, 26, int(random.integers(4, 22))))
            cv2.putText(cls.page, words, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        cls.screens = [cls.screen(y, n) for n, y in enumerate((0, 270, 560, 850))]

    @classmethod
    def save(cls, name, picture):
        path = os.path.join(cls.dir, name)
        cv2.imwrite(path, picture)
        return path

    @classmethod
    def screen(cls, y, minute, kind="png", bars=True, page=None):
        page = cls.page if page is None else page
        if not bars:
            return cls.save(f"plain{y}.{kind}", page[y:y + cls.HIGH])
        view = np.full((cls.HIGH, cls.WIDE, 3), 90, np.uint8)
        view[cls.TOP:-cls.BOTTOM] = page[y:y + cls.HIGH - cls.TOP - cls.BOTTOM]
        cv2.putText(view, f"9:4{minute}", (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(view, "Title", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(view, "Message", (8, cls.HIGH - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.circle(view, (cls.WIDE - 40, cls.HIGH - 80), 18, (60, 160, 60), -1)
        return cls.save(f"screen{y}-{minute}.{kind}", view)

    def join(self, first, following, *more, **settings):
        return Panorama.call(self, "image.composite.long-screenshot@1", first, {"extra_images": ",".join(more), **settings},
                             following=following)

    def picture(self, reply):
        self.assertIn("image", reply, reply)
        page = cv2.imread(reply["image"]["path"])
        self.assertEqual(page.shape[:2], (reply["image"]["props"]["height"], reply["image"]["props"]["width"]))
        return page

    def test_every_line_is_there_once(self):
        made = self.picture(self.join(*self.screens))
        end = 850 + self.HIGH - self.TOP - self.BOTTOM
        self.assertEqual(made.shape[0], self.TOP + end + self.BOTTOM)
        body, true = made[self.TOP:-self.BOTTOM], self.page[:end]
        self.assertTrue(np.array_equal(body[:end - 70], true[:end - 70]))         # the button is left only at the very end
        self.assertTrue(np.array_equal(made[:self.TOP], cv2.imread(self.screens[0])[:self.TOP]))
        self.assertTrue(np.array_equal(made[-self.BOTTOM:], cv2.imread(self.screens[-1])[-self.BOTTOM:]))

    def test_bars_can_be_left_out_without_losing_a_line(self):
        for screens in (self.screens, self.screens[:2]):
            made = self.picture(self.join(*screens, bars="remove"))
            end = {4: 850, 2: 270}[len(screens)] + self.HIGH - self.TOP - self.BOTTOM
            lines = np.flatnonzero((self.page[:end - 70] < 200).any(axis=(1, 2)))
            above = end - made.shape[0]             # only empty rows may go with the bar
            self.assertTrue(0 <= above <= lines[0], above)
            self.assertTrue(np.array_equal(made[:-70], self.page[above:end - 70]))

    def test_last_screen_first(self):
        there, back = self.join(*self.screens), self.join(*self.screens[::-1])
        self.assertTrue(np.array_equal(self.picture(there), self.picture(back)))

    def test_jpeg_screenshots_without_bars(self):
        made = self.picture(self.join(*(self.screen(y, 0, "jpg", bars=False) for y in (0, 333, 700))))
        self.assertEqual(made.shape[0], 700 + self.HIGH)
        self.assertLess(np.abs(made.astype(int) - self.page[:len(made)]).mean(), 3)

    def test_the_same_screen_twice_adds_nothing(self):
        again = self.screen(270, 7)
        reply = self.join(self.screens[0], self.screens[1], again, self.screens[2])
        self.assertEqual((reply["image"]["props"]["used"], reply["image"]["props"]["screenshots"]), (3, 4))
        self.assertEqual(self.picture(reply).shape, self.picture(self.join(*self.screens[:3])).shape)
        self.assertIn("same part", self.join(self.screens[1], again)["message"])

    def test_what_does_not_fit_is_explained(self):
        gap = self.join(self.screens[0], self.screens[1], self.screens[3])
        self.assertEqual(gap["code"], "input.unsuitable")
        self.assertIn("screen270-1.png and screen850-3.png", gap["message"])
        narrow = self.save("narrow.png", self.page[:400, :200])
        self.assertIn("narrow.png 200", self.join(self.screens[0], narrow)["message"])
        same = np.tile(self.page[:52], (20, 1, 1))
        repeats = [self.screen(y, n, page=same) for n, y in enumerate((0, 110))]
        self.assertIn("more than one way", self.join(*repeats)["message"])


class MergeExposures(unittest.TestCase):
    """A room and a window: the left half is far darker than the right, so no single photo shows both."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir, random = tmp.name, np.random.default_rng(3)
        scene = cv2.resize(random.integers(60, 200, (20, 30, 3), np.uint8), (900, 600), interpolation=cv2.INTER_CUBIC)
        for x, y, size, *color in random.integers((0, 0, 8, 20, 20, 20), (900, 600, 45, 235, 235, 235), (400, 6)).tolist():
            cv2.rectangle(scene, (x, y), (x + size, y + size // 2 + 5), color, -1)
        cls.light = (scene / 255.0) * np.where(np.arange(900) < 450, 0.06, 4.0)[None, :, None]
        cls.dark, cls.normal, cls.bright = cls.shot(0.25, "dark.png"), cls.shot(2, "normal.png"), cls.shot(14, "bright.png")

    @classmethod
    def shot(cls, exposure, name, turn=0.0, x=0, y=0):
        picture = (np.clip(cls.light * exposure, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        move = cv2.getRotationMatrix2D((450, 300), turn, 1)
        move[:, 2] += x, y
        path = os.path.join(cls.dir, name)
        cv2.imwrite(path, cv2.warpAffine(picture, move, (900, 600), flags=cv2.INTER_CUBIC)[50:550, 50:850])
        return path

    def call(self, capability, path, settings=None, **others):
        out = tempfile.mkdtemp(dir=self.dir)
        inputs = {"image": {"path": path}, **{name: {"path": other} for name, other in others.items()}}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": capability, "inputs": inputs, "settings": settings or {}, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        return reply["result"]["outputs"] if "result" in reply else reply["error"]["data"]

    def merge(self, path, following, *more, **settings):
        return self.call("image.composite.merge-exposures@1", path, {"extra_images": ",".join(more), **settings},
                         following=following)

    @staticmethod
    def detail(path):
        """How much there is to see in the dark room and in the bright window."""
        picture = cv2.imread(path)
        third = picture.shape[1] // 3
        return picture[:, :third].std(), picture[:, -third:].std()

    def test_both_the_room_and_the_window_show(self):
        image = self.merge(self.dark, self.normal, self.bright)["image"]
        self.assertGreaterEqual(image["props"]["width"], 795)        # photos from a tripod lose next to nothing
        steady = self.merge(self.dark, self.normal, self.bright, align=False)["image"]["props"]
        self.assertEqual((steady["width"], steady["height"]), (800, 500))
        self.assertGreater(min(self.detail(image["path"])), 18)
        for path in (self.dark, self.normal, self.bright):
            self.assertLess(min(self.detail(path)), 15)

    def test_photos_taken_by_hand_are_lined_up(self):
        shaken = (self.shot(0.25, "dark2.png", 0.6, 9, -6), self.normal, self.shot(14, "bright2.png", -0.5, -12, 5))
        image = self.merge(*shaken)["image"]
        self.assertTrue(750 < image["props"]["width"] < 800)         # the edges they do not share are gone

        def closeness(path):
            """How well the result matches the steady one, at the best offset."""
            steady = cv2.imread(self.merge(self.dark, self.normal, self.bright)["image"]["path"])
            return cv2.matchTemplate(steady, cv2.imread(path)[60:-60, 60:-60], cv2.TM_CCOEFF_NORMED).max()

        self.assertGreater(closeness(image["path"]), 0.98)
        self.assertLess(closeness(self.merge(*shaken, align=False)["image"]["path"]), 0.97)

    def test_the_same_photos_give_the_same_file(self):
        first, second = (self.merge(self.dark, self.normal, self.bright)["image"]["path"] for _ in range(2))
        with open(first, "rb") as one, open(second, "rb") as two:
            self.assertEqual(one.read(), two.read())

    def test_photos_that_cannot_be_merged_are_refused(self):
        small = os.path.join(self.dir, "small.png")
        cv2.imwrite(small, cv2.imread(self.normal)[:200, :300])
        self.assertIn("300x200", self.merge(self.dark, small)["message"])
        missing = self.merge(self.dark, self.normal, os.path.join(self.dir, "gone.png"))
        self.assertEqual(missing["code"], "input.unreadable")

    def test_the_colour_profile_stays(self):
        import photos
        icc = b"\0" * 16 + b"RGB " + b"\0" * 108
        tagged = []
        for path in (self.dark, self.bright):
            tagged.append(path[:-4] + "-icc.png")
            photos.write(tagged[-1], cv2.imread(path), icc)
        self.assertIn("same colour profile", self.merge(tagged[0], self.bright)["message"])
        with open(self.merge(*tagged)["image"]["path"], "rb") as f:
            self.assertEqual(photos.profile(f.read()), icc)


class ColorDrift(unittest.TestCase):
    @staticmethod
    def scene(seed, height=120, width=200):
        rng = np.random.default_rng(seed)
        coarse = rng.integers(40, 190, (height // 12, width // 12, 3), dtype=np.uint8)
        return cv2.GaussianBlur(cv2.resize(coarse, (width, height), interpolation=cv2.INTER_NEAREST), (5, 5), 0)

    def test_known_drift_is_removed_while_the_camera_and_a_person_move(self):
        import color_drift

        for seed, pan, anchor in ((1, 0, 0), (2, 0, 15), (3, 2, 0), (4, 2, 47), (5, 3, 24)):
            with self.subTest(seed=seed, pan=pan, anchor=anchor):
                wide = self.scene(seed, width=400)
                clean = np.stack([wide[:, pan * i:pan * i + 200] for i in range(48)]).copy()
                for i, frame in enumerate(clean):
                    frame[40:100, 20 + 2 * i:50 + 2 * i] = (45, 60, 185)
                rng = np.random.default_rng(seed)
                gain, offset = rng.uniform(-0.15, 0.15, 3), rng.uniform(-9, 9, 3)
                time = (np.arange(48) - anchor)[:, None, None, None] / 47
                drifted = np.clip(np.rint(clean * (1 + time * gain) + time * offset), 0, 255).astype(np.uint8)
                gains, offsets, agreement = color_drift.estimate(iter(drifted), anchor, 24)
                fixed = np.array(list(color_drift.render((f for f in drifted), gains, offsets, anchor, 1)))
                before, after = (np.abs(v.astype(float) - clean).mean() for v in (drifted, fixed))
                self.assertLess(after, 0.25 * before)
                self.assertGreater(agreement, 0.5)
                np.testing.assert_array_equal(fixed[anchor], clean[anchor])

    def test_a_shot_without_drift_is_left_as_it_is(self):
        import color_drift

        still = self.scene(6)
        frames = [still.copy() for _ in range(30)]
        for i, frame in enumerate(frames):
            frame[30:90, 4 * i:4 * i + 50] = (30, 200, 230)          # something bright passing by is not drift
        gains, offsets, _ = color_drift.estimate(iter(frames), 0, 24)
        fixed = np.array(list(color_drift.render((f for f in frames), gains, offsets, 0, 1)))
        self.assertLess(np.abs(fixed.astype(int) - np.array(frames)).mean(), 0.3)

    def test_refuses_a_cut_and_an_abrupt_light_change(self):
        import color_drift

        first, other = self.scene(7), self.scene(8)
        with self.assertRaisesRegex(color_drift.Unsuitable, "frame 12 .*as after a cut"):
            color_drift.estimate([first] * 12 + [other] * 12, 0, 24)
        with self.assertRaisesRegex(color_drift.Unsuitable, "frame 12 .*abruptly"):
            color_drift.estimate([first] * 12 + [first + 30] * 12, 0, 24)

    def test_provider_keeps_frame_count_and_audio(self):
        from surface import ffmpeg

        path = os.path.join(FIXTURES, "video", "color-drift.mkv")
        with tempfile.TemporaryDirectory() as output:
            source = os.path.join(output, "with-audio.mkv")
            subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-f", "lavfi", "-i",
                            "sine=frequency=440:duration=6", "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "copy", "-c:a", "pcm_s16le", source], check=True)
            settings = {"anchor": 1.0, "strength": 1}
            params = {"capability": "video.restore.color-drift@1", "inputs": {"video": {"path": source}},
                      "settings": settings, "output_dir": output}
            result = adapter.invoke(params)["outputs"]
            with open(result["report"]["path"], encoding="utf-8") as file:
                report = json.load(file)
            self.assertEqual(report["anchor_frame"], 12)
            self.assertEqual(report["frame_count"], 72)
            self.assertTrue(result["video"]["props"]["has_audio"])

            def background_change(filename):
                video = cv2.VideoCapture(filename)
                try:
                    self.assertAlmostEqual(video.get(cv2.CAP_PROP_FPS), 12, places=2)
                    patches = []
                    while True:
                        ok, frame = video.read()
                        if not ok:
                            break
                        # The moving square never enters these rows.
                        patches.append(frame[:24].astype(np.int16))
                    self.assertEqual(len(patches), 72)
                    return np.abs(np.array(patches) - patches[12]).mean()
                finally:
                    video.release()

            corrected_drift = background_change(result["video"]["path"])
            input_drift = background_change(source)
            self.assertLess(corrected_drift, input_drift * 0.5)
            settings["anchor"] = 20
            with self.assertRaisesRegex(adapter.ProviderError, "anchor time"):
                adapter.invoke(params)


class BackgroundLock(unittest.TestCase):
    def test_builds_exact_plate_and_preserves_every_masked_pixel(self):
        from background_lock import build_plate, composite
        from removal import Stack

        with tempfile.TemporaryDirectory() as work:
            path = os.path.join(work, "frames")
            for seed in range(20):
                with self.subTest(seed=seed):
                    rng = np.random.default_rng(seed)
                    original = rng.integers(30, 200, (24, 48, 3), dtype=np.uint8)
                    with Stack(path, (24, 48, 4)) as stack:
                        for index in range(9):
                            picture = (original.astype(np.int16) + (index % 3 - 1) * 5).astype(np.uint8)
                            mask = np.zeros((24, 48), dtype=np.uint8)
                            mask[9:15, 4 * index:4 * index + 4] = 255
                            picture[mask != 0] = (220, 30, 75)
                            stack.add(np.dstack((picture, mask)))
                        plate, locked, report = build_plate(stack, 3)
                        self.assertTrue(locked.all())
                        # The background outside the foreground's path has balanced observations.
                        np.testing.assert_array_equal(plate[:9], original[:9])
                        self.assertEqual(report["minimum_visible_frames"], 8)
                        for index in range(stack.count):
                            data = stack[index]
                            picture, mask = data[..., :3], data[..., 3]
                            locked = composite(picture, mask, plate, 0)
                            np.testing.assert_array_equal(locked[mask != 0], picture[mask != 0])
                            np.testing.assert_array_equal(locked[mask == 0], plate[mask == 0])
                            soft = composite(picture, mask, plate, 3)
                            np.testing.assert_array_equal(soft[mask != 0], picture[mask != 0])

    def test_leaves_rarely_visible_background_out_of_the_plate(self):
        from background_lock import build_plate
        from removal import Stack

        with tempfile.TemporaryDirectory() as work:
            with Stack(os.path.join(work, "frames"), (12, 12, 4)) as stack:
                for index in range(6):
                    data = np.full((12, 12, 4), 90, dtype=np.uint8)
                    data[..., 3] = 0
                    data[2:4, 2:4, 3] = 255                        # never uncovered
                    data[6:8, 6:8, 3] = 255 if index < 4 else 0    # uncovered twice
                    data[9, 9, 3] = 255 if index < 3 else 0        # uncovered three times
                    stack.add(data)
                _, locked, report = build_plate(stack, 3)
        self.assertFalse(locked[2:4, 2:4].any())
        self.assertFalse(locked[6:8, 6:8].any())
        self.assertTrue(locked[9, 9])
        self.assertEqual(report, {"background_pixels": 136, "always_protected_pixels": 4,
                                  "rarely_visible_pixels": 4, "minimum_visible_frames": 3})

    def test_refuses_insufficient_visibility(self):
        from background_lock import Unsuitable, build_plate
        from removal import Stack

        with tempfile.TemporaryDirectory() as work:
            with Stack(os.path.join(work, "frames"), (9, 9, 4)) as stack:
                for index in range(5):
                    data = np.zeros((9, 9, 4), dtype=np.uint8)
                    data[..., 3] = 255 if index < 4 else 0
                    stack.add(data)
                with self.assertRaisesRegex(Unsuitable, "too little of the background"):
                    build_plate(stack, 3)

    def test_camera_check_rejects_pan_and_cut(self):
        from background_lock import CameraCheck, Unsuitable

        rng = np.random.default_rng(16)
        first = rng.integers(0, 100, (120, 160, 3), dtype=np.uint8)
        mask = np.zeros(first.shape[:2], dtype=np.uint8)
        motion = CameraCheck(first, mask)
        motion.check(first, mask)
        self.assertEqual(motion.checked, 1)
        shifted = cv2.warpAffine(first, np.float32([[1, 0, 7], [0, 1, 0]]), (160, 120))
        with self.assertRaisesRegex(Unsuitable, "camera appears to move"):
            motion.check(shifted, mask)
        with self.assertRaisesRegex(Unsuitable, "background changes too much"):
            motion.check(first + 120, mask)

    def test_encodes_video_with_sound_and_reports_plate_visibility(self):
        from surface import Clip, ffmpeg

        source = os.path.join(FIXTURES, "video", "background-wobble.mkv")
        mask = os.path.join(FIXTURES, "video", "background-mask.mkv")
        with tempfile.TemporaryDirectory() as output:
            with_audio = os.path.join(output, "with-audio.mkv")
            subprocess.run([ffmpeg(), "-v", "error", "-i", source, "-f", "lavfi", "-i",
                            "sine=frequency=440:duration=1.75", "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "copy", "-c:a", "pcm_s16le", with_audio], check=True)
            settings = {"minimum_observations": 3, "edge_softness": 0}
            params = {"capability": "video.restore.lock-background@1",
                      "inputs": {"video": {"path": with_audio}, "mask": {"path": mask}},
                      "settings": settings, "output_dir": output}
            result = adapter.invoke(params)["outputs"]
            with open(result["report"]["path"], encoding="utf-8") as file:
                report = json.load(file)
            self.assertEqual(report["frame_count"], 21)
            self.assertEqual(report["background_pixels"], 80 * 48)
            self.assertEqual(report["minimum_visible_frames"], 18)
            self.assertTrue(result["video"]["props"]["has_audio"])
            video = Clip(result["video"]["path"])
            self.assertAlmostEqual(video.fps, 12, places=2)
            corrected = np.array(list(video), dtype=np.int16)
            original = np.array(list(Clip(source)), dtype=np.int16)
            self.assertEqual(corrected.shape, original.shape)
            # Rows above the mask path show how much background is still moving.
            after = np.abs(np.diff(corrected[:, :12], axis=0)).mean()
            before = np.abs(np.diff(original[:, :12], axis=0)).mean()
            self.assertLess(after, before * 0.3)
            mismatch = os.path.join(output, "short-mask.mkv")
            subprocess.run([ffmpeg(), "-v", "error", "-i", mask, "-t", "1",
                            "-c:v", "copy", mismatch], check=True)
            params["inputs"]["mask"]["path"] = mismatch
            with self.assertRaisesRegex(adapter.ProviderError, "different frame counts"):
                adapter.invoke(params)


class BrightenFaces(unittest.TestCase):
    """Portraits built from the CC0 face fixture: single face, shadowed face, two-face group, and no-face scene."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        cap = cv2.VideoCapture(os.path.join(FIXTURES, "video", "face.mp4"))
        ok, frame = cap.read()
        cap.release()
        assert ok and frame is not None
        # Crop tightly around the face and scale up so landmarks and skin regions have plenty of pixels.
        crop = frame[50:140, 45:135]
        face_big = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_CUBIC)
        face_small = cv2.resize(crop, (110, 110), interpolation=cv2.INTER_CUBIC)

        canvas = np.full((320, 420, 3), (70, 80, 90), np.uint8)
        canvas[70:250, 120:300] = face_big
        cls.portrait = cls._save("portrait.png", canvas)

        dark = np.clip(canvas.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
        cls.dark_portrait = cls._save("dark.png", dark)

        group = np.full((320, 560, 3), (70, 80, 90), np.uint8)
        group[105:215, 50:160] = face_small
        group[70:250, 320:500] = face_big
        cls.group = cls._save("group.png", group)
        cls.landscape = os.path.join(FIXTURES, "image", "landscape.png")

        import portrait
        single_faces = portrait._detect_faces(canvas, 0.65, adapter._detector)
        group_faces = portrait._detect_faces(group, 0.65, adapter._detector)
        assert len(single_faces) == 1 and len(group_faces) == 2
        cls.face_box = cls._bbox(single_faces[0])
        cls.left_box = cls._bbox(group_faces[0])
        cls.right_box = cls._bbox(group_faces[1])

    @staticmethod
    def _bbox(face):
        x, y, w, h = int(round(face["x"])), int(round(face["y"])), int(round(face["w"])), int(round(face["h"]))
        return (slice(y, y + h), slice(x, x + w))

    @classmethod
    def _save(cls, name, picture):
        path = os.path.join(cls.dir, name)
        cv2.imwrite(path, picture)
        return path

    def run_brighten(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.adjust.brighten-faces@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER],
                                          input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        return reply["result"]["outputs"] if "result" in reply else reply["error"]["data"]

    @staticmethod
    def mean_l(picture, region):
        rgb = picture[region][..., :3]
        if rgb.dtype == np.uint8:
            return float(cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0].mean())
        return float(cv2.cvtColor(rgb.astype(np.float32) / np.iinfo(rgb.dtype).max, cv2.COLOR_BGR2LAB)[..., 0].mean() * 2.55)

    def test_face_gets_brighter_while_background_stays_unchanged(self):
        before = cv2.imread(self.portrait)
        out = self.run_brighten(self.portrait)["image"]
        after = cv2.imread(out["path"])
        self.assertEqual(out["props"]["faces"], 1)
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (before.shape[1], before.shape[0]))
        self.assertGreater(self.mean_l(after, self.face_box) - self.mean_l(before, self.face_box), 6.0)
        np.testing.assert_array_equal(after[:30, :30], before[:30, :30])

    def test_amount_controls_strength_and_zero_leaves_photo_unchanged(self):
        before = cv2.imread(self.portrait)
        zero = cv2.imread(self.run_brighten(self.portrait, amount=0.0)["image"]["path"])
        mild = cv2.imread(self.run_brighten(self.portrait, amount=0.3)["image"]["path"])
        strong = cv2.imread(self.run_brighten(self.portrait, amount=0.85)["image"]["path"])
        np.testing.assert_array_equal(zero, before)
        self.assertLess(self.mean_l(before, self.face_box), self.mean_l(mild, self.face_box))
        self.assertLess(self.mean_l(mild, self.face_box), self.mean_l(strong, self.face_box))

    def test_protect_features_keeps_eyes_and_lips_less_lifted(self):
        import portrait
        before = cv2.imread(self.portrait)
        faces = portrait._detect_faces(before, 0.65, adapter._detector)
        self.assertEqual(len(faces), 1)
        ex, ey = map(lambda v: int(round(v)), faces[0]["right_eye"])
        eye_patch = (slice(ey - 4, ey + 5), slice(ex - 4, ex + 5))
        protected = cv2.imread(self.run_brighten(self.portrait, amount=0.85, protect_features=True)["image"]["path"])
        unprotected = cv2.imread(self.run_brighten(self.portrait, amount=0.85, protect_features=False)["image"]["path"])
        self.assertLess(self.mean_l(protected, eye_patch), self.mean_l(unprotected, eye_patch))

    def test_warmth_shifts_face_tone_without_tinting_background(self):
        before = cv2.imread(self.portrait)
        warm = cv2.imread(self.run_brighten(self.portrait, amount=0.45, warmth=0.8)["image"]["path"])
        cool = cv2.imread(self.run_brighten(self.portrait, amount=0.45, warmth=-0.8)["image"]["path"])
        warm_b = float(cv2.cvtColor(warm[self.face_box], cv2.COLOR_BGR2LAB)[..., 2].mean())
        cool_b = float(cv2.cvtColor(cool[self.face_box], cv2.COLOR_BGR2LAB)[..., 2].mean())
        self.assertGreater(warm_b, cool_b + 2.0)
        np.testing.assert_array_equal(warm[:30, :30], before[:30, :30])

    def test_face_selector_picks_all_largest_or_left_to_right_index(self):
        before = cv2.imread(self.group)
        all_out = self.run_brighten(self.group, amount=0.6, face="all")["image"]
        all_img = cv2.imread(all_out["path"])
        self.assertEqual(all_out["props"]["faces"], 2)
        self.assertGreater(self.mean_l(all_img, self.left_box), self.mean_l(before, self.left_box) + 5.0)
        self.assertGreater(self.mean_l(all_img, self.right_box), self.mean_l(before, self.right_box) + 5.0)

        largest_out = self.run_brighten(self.group, amount=0.6, face="largest")["image"]
        largest_img = cv2.imread(largest_out["path"])
        self.assertEqual(largest_out["props"]["faces"], 1)
        self.assertGreater(self.mean_l(largest_img, self.right_box), self.mean_l(before, self.right_box) + 5.0)
        np.testing.assert_array_equal(largest_img[self.left_box], before[self.left_box])

        first_out = self.run_brighten(self.group, amount=0.6, face="1")["image"]
        first_img = cv2.imread(first_out["path"])
        self.assertEqual(first_out["props"]["faces"], 1)
        self.assertGreater(self.mean_l(first_img, self.left_box), self.mean_l(before, self.left_box) + 5.0)
        np.testing.assert_array_equal(first_img[self.right_box], before[self.right_box])

        second_out = self.run_brighten(self.group, amount=0.6, face="2")["image"]
        second_img = cv2.imread(second_out["path"])
        self.assertEqual(second_out["props"]["faces"], 1)
        self.assertGreater(self.mean_l(second_img, self.right_box), self.mean_l(before, self.right_box) + 5.0)
        np.testing.assert_array_equal(second_img[self.left_box], before[self.left_box])

        for bad in ("0", "3", "middle"):
            self.assertEqual(self.run_brighten(self.group, face=bad)["code"], "input.invalid")

    def test_shadowed_portrait_is_still_found_and_brightened(self):
        before = cv2.imread(self.dark_portrait)
        out = self.run_brighten(self.dark_portrait, amount=0.6)["image"]
        after = cv2.imread(out["path"])
        self.assertEqual(out["props"]["faces"], 1)
        self.assertGreater(self.mean_l(after, self.face_box), self.mean_l(before, self.face_box) + 5.0)

    def test_no_faces_is_an_answer_not_an_error(self):
        before = cv2.imread(self.landscape)
        out = self.run_brighten(self.landscape)["image"]
        after = cv2.imread(out["path"])
        self.assertEqual(out["props"]["faces"], 0)
        np.testing.assert_array_equal(after, before)

    def test_the_same_photo_gives_the_same_file(self):
        first = self.run_brighten(self.portrait)["image"]["path"]
        second = self.run_brighten(self.portrait)["image"]["path"]
        with open(first, "rb") as one, open(second, "rb") as two:
            self.assertEqual(one.read(), two.read())

    def test_colour_profile_and_alpha_channel_stay(self):
        import photos
        icc = b"\0" * 16 + b"RGB " + b"\0" * 108
        tagged = os.path.join(self.dir, "portrait-icc.png")
        photos.write(tagged, cv2.imread(self.portrait), icc)
        with open(self.run_brighten(tagged)["image"]["path"], "rb") as f:
            self.assertEqual(photos.profile(f.read()), icc)

        rgba = np.dstack([cv2.imread(self.portrait), np.zeros((320, 420), np.uint8)])
        rgba[60:260, 110:310, 3] = 255
        cutout = self._save("cutout.png", rgba)
        out = cv2.imread(self.run_brighten(cutout)["image"]["path"], cv2.IMREAD_UNCHANGED)
        self.assertEqual(out.shape, rgba.shape)
        np.testing.assert_array_equal(out[..., 3], rgba[..., 3])
        np.testing.assert_array_equal(out[:40, :40], rgba[:40, :40])

    def test_sixteen_bit_png_without_faces_stays_unchanged(self):
        cases = (
            ("solid-rgba16.png", np.full((64, 64, 4), (32768, 32768, 32768, 65535), np.uint16)),
            ("partial-rgba16.png", np.full((64, 64, 4), (32768, 24576, 40960, 32768), np.uint16)),
            ("solid-rgb16.png", np.full((64, 64, 3), (32768, 24576, 40960), np.uint16)),
        )
        for name, before in cases:
            with self.subTest(name=name):
                path = self._save(name, before)
                out = self.run_brighten(path)["image"]
                after = cv2.imread(out["path"], cv2.IMREAD_UNCHANGED)
                self.assertEqual(out["props"]["faces"], 0)
                self.assertEqual(after.dtype, np.uint16)
                self.assertEqual(after.shape, before.shape)
                np.testing.assert_array_equal(after, before)

    def test_sixteen_bit_portrait_and_partial_transparency(self):
        bgr8 = cv2.imread(self.portrait)
        bgr16 = bgr8.astype(np.uint16) * 257

        alpha8_full = np.zeros((320, 420), np.uint8)
        alpha8_full[60:260, 110:310] = 255
        alpha8_half = np.zeros((320, 420), np.uint8)
        alpha8_half[60:260, 110:310] = 128

        alpha16_full = np.zeros((320, 420), np.uint16)
        alpha16_full[60:260, 110:310] = 65535
        alpha16_half = np.zeros((320, 420), np.uint16)
        alpha16_half[60:260, 110:310] = 32768

        rgba8_full = np.dstack([bgr8, alpha8_full])
        rgba8_half = np.dstack([bgr8, alpha8_half])
        rgba16_full = np.dstack([bgr16, alpha16_full])
        rgba16_half = np.dstack([bgr16, alpha16_half])

        out8_full = cv2.imread(self.run_brighten(self._save("p8-full.png", rgba8_full), amount=0.6)["image"]["path"],
                               cv2.IMREAD_UNCHANGED)
        out8_half = cv2.imread(self.run_brighten(self._save("p8-half.png", rgba8_half), amount=0.6)["image"]["path"],
                               cv2.IMREAD_UNCHANGED)
        res16_full = self.run_brighten(self._save("p16-full.png", rgba16_full), amount=0.6)["image"]
        res16_half = self.run_brighten(self._save("p16-half.png", rgba16_half), amount=0.6)["image"]
        out16_full = cv2.imread(res16_full["path"], cv2.IMREAD_UNCHANGED)
        out16_half = cv2.imread(res16_half["path"], cv2.IMREAD_UNCHANGED)

        for res, before, after in ((res16_full, rgba16_full, out16_full), (res16_half, rgba16_half, out16_half)):
            self.assertEqual(res["props"]["faces"], 1)
            self.assertEqual(after.dtype, np.uint16)
            self.assertEqual(after.shape, before.shape)
            np.testing.assert_array_equal(after[..., 3], before[..., 3])
            np.testing.assert_array_equal(after[:40, :40], before[:40, :40])
        np.testing.assert_array_equal(out8_half[..., 3], rgba8_half[..., 3])
        np.testing.assert_array_equal(out8_half[:40, :40], rgba8_half[:40, :40])

        base_l = self.mean_l(bgr16, self.face_box)
        l8_full = self.mean_l(out8_full, self.face_box)
        l8_half = self.mean_l(out8_half, self.face_box)
        l16_full = self.mean_l(out16_full, self.face_box)
        l16_half = self.mean_l(out16_half, self.face_box)

        self.assertGreater(l16_half, base_l + 2.0)
        self.assertLess(l16_half, l16_full - 2.0)
        self.assertGreater(l8_half, base_l + 2.0)
        self.assertLess(l8_half, l8_full - 2.0)
        self.assertAlmostEqual(l16_full, l8_full, delta=1.0)
        self.assertAlmostEqual(l16_half, l8_half, delta=1.0)

    def test_unsupported_bit_depth_is_rejected(self):
        hdr = self._save("float32.tiff", np.full((64, 64, 3), 0.5, np.float32))
        self.assertEqual(self.run_brighten(hdr)["code"], "input.unsuitable")

    def test_missing_or_unreadable_file_is_reported(self):
        self.assertEqual(self.run_brighten(os.path.join(self.dir, "gone.png"))["code"], "input.unreadable")
        self.assertEqual(self.run_brighten(os.path.join(FIXTURES, "text", "sample.txt"))["code"], "input.unreadable")

    def test_highlights_roll_off_so_bright_skin_does_not_clip(self):
        import portrait
        # Flat midtone vs bright specular patch under full mask: specular lifts far less and stays under 255.
        img = np.full((32, 64, 3), (110, 120, 140), np.uint8)
        img[:, 32:] = (242, 244, 248)
        mask = np.ones((32, 64), np.float32)
        out = portrait._apply_fill_light(img, mask, amount=0.85, warmth=0.0)
        mid_lift = self.mean_l(out, (slice(None), slice(0, 32))) - self.mean_l(img, (slice(None), slice(0, 32)))
        hi_lift = self.mean_l(out, (slice(None), slice(32, 64))) - self.mean_l(img, (slice(None), slice(32, 64)))
        self.assertGreater(mid_lift, 15.0)
        self.assertLess(hi_lift, mid_lift * 0.25)
        self.assertLess(int(out[:, 32:].max()), 255)


class LongExposure(unittest.TestCase):
    """A detailed wall behind running water, a lamp that blinks, a light crossing and someone walking past."""
    SIZE, COUNT, FPS = (320, 200), 24, 12
    WATER, LAMP, PATH, WALK = (slice(110, 140), slice(0, 320)), (slice(20, 40), slice(20, 40)), 70, slice(150, 200)

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir, random = tmp.name, np.random.default_rng(11)
        wall = cv2.resize(random.integers(40, 150, (24, 36, 3), np.uint8), (360, 240), interpolation=cv2.INTER_CUBIC)
        for x, y, size, *color in random.integers((0, 0, 8, 20, 20, 20), (360, 240, 30, 170, 170, 170), (160, 6)).tolist():
            cv2.rectangle(wall, (x, y), (x + size, y + size // 2 + 4), color, -1)
        cls.wall = wall
        cls.still, cls.shaky = cls.shot("still.avi"), cls.shot("shaky.avi", shake=1)

    @classmethod
    def scene(cls, i, random):
        """One picture of the scene, 20 pixels larger on every side than the camera sees."""
        scene = cls.wall.copy()
        rows, columns = cls.WATER
        water = scene[rows.start + 20:rows.stop + 20]
        water[:] = random.integers(40, 220, water.shape[:2] + (1,), np.uint8)
        if i % 2:
            scene[cls.LAMP[0].start + 20:cls.LAMP[0].stop + 20, cls.LAMP[1].start + 20:cls.LAMP[1].stop + 20] = 255
        else:
            scene[cls.LAMP[0].start + 20:cls.LAMP[0].stop + 20, cls.LAMP[1].start + 20:cls.LAMP[1].stop + 20] = 0
        cv2.circle(scene, (60 + 6 * i + 20, cls.PATH + 20), 4, (255, 255, 255), -1)
        cv2.rectangle(scene, (30 + 11 * i, cls.WALK.start + 20), (50 + 11 * i, 240), (30, 30, 170), -1)
        return scene

    @classmethod
    def shot(cls, name, shake=0.0, pan=0.0, blank=False):
        path, random = os.path.join(cls.dir, name), np.random.default_rng(5)
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), cls.FPS, cls.SIZE)
        for i in range(cls.COUNT):
            move = cv2.getRotationMatrix2D((180, 120), shake * 0.5 * np.sin(i * 0.4), 1)
            move[:, 2] += shake * 5 * np.sin(i * 0.9) + pan * i - 20, shake * 4 * np.cos(i * 0.6) - 20
            frame = cv2.warpAffine(cls.scene(i, random), move, cls.SIZE, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            writer.write(np.full_like(frame, 90) if blank else frame)
        writer.release()
        return path

    def expose(self, video, **settings):
        """The photo's properties and its pixels, or the error."""
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.frames.long-exposure@1", "inputs": {"video": {"path": video}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        if "error" in reply:
            self.assertEqual(os.listdir(out), [])
            return reply["error"]["data"], None
        self.assertEqual(os.listdir(out), ["long-exposure.png"])
        image = reply["result"]["outputs"]["image"]
        photo = cv2.imread(image["path"])
        self.assertEqual((image["props"]["width"], image["props"]["height"]), photo.shape[1::-1])
        return image["props"], photo.astype(float)

    @staticmethod
    def detail(photo):
        """How crisp the wall above the water is."""
        return cv2.Laplacian(cv2.cvtColor(photo.astype(np.uint8), cv2.COLOR_BGR2GRAY)[45:105, 30:-30], cv2.CV_64F).std()

    def test_running_water_turns_smooth_and_what_stands_still_stays_sharp(self):
        props, photo = self.expose(self.still)
        self.assertEqual(props, {"width": 320, "height": 200, "format": "png", "pictures": 24, "seconds": 2.0,
                                 "steadied": False})
        one = self.scene(0, np.random.default_rng(5))[20:-20, 20:-20].astype(float)
        self.assertGreater(one[self.WATER].std(), 40)
        self.assertLess(photo[self.WATER].std(), 15)
        self.assertLess(np.abs(photo - self.wall[20:-20, 20:-20])[45:105].mean(), 2)

    def test_light_adds_up_as_it_does_in_a_camera(self):
        # A lamp lit half of the time gives half of its light, which a screen shows as 188 and not as 128.
        _, photo = self.expose(self.still)
        self.assertAlmostEqual(photo[self.LAMP].mean(), 188, delta=3)

    def test_trails_keeps_the_whole_path_of_a_light(self):
        _, smooth = self.expose(self.still)
        _, trails = self.expose(self.still, look="trails")
        path = (self.PATH, slice(60, 199))
        self.assertGreater(trails[path].min(), 240)
        self.assertLess(smooth[path].mean(), 150)
        self.assertEqual(trails[self.LAMP].min(), 255)

    def test_empty_takes_out_whoever_walks_past(self):
        clear = self.wall[20:-20, 20:-20][self.WALK]
        _, smooth = self.expose(self.still)
        _, empty = self.expose(self.still, look="empty")
        self.assertGreater(np.abs(smooth[self.WALK] - clear)[:, 20:270].mean(), 4)        # a ghost is left
        self.assertLess(np.abs(empty[self.WALK] - clear).mean(), 1)

    def test_a_video_held_by_hand_is_lined_up(self):
        for look in ("smooth", "trails", "empty"):
            with self.subTest(look=look):
                props, photo = self.expose(self.shaky, look=look)
                loose, blurred = self.expose(self.shaky, look=look, steady=False)
                self.assertTrue(props["steadied"] and not loose["steadied"])
                self.assertTrue(290 < props["width"] < 320 and 175 < props["height"] < 200)     # shared part only
                self.assertEqual((loose["width"], loose["height"]), (320, 200))
                if look != "trails":                # every bright edge leaves its mark in trails, lined up or not
                    self.assertGreater(self.detail(photo), 1.2 * self.detail(blurred))
        props, photo = self.expose(self.shaky, look="empty")
        still = self.expose(self.still, look="empty")[1]
        found = cv2.matchTemplate(still.astype(np.uint8), photo.astype(np.uint8)[10:-10, 10:-10], cv2.TM_CCOEFF_NORMED)
        self.assertGreater(found.max(), 0.97)

    def test_part_of_a_video_and_the_same_file_every_time(self):
        props, photo = self.expose(self.shaky, start=0.5, end=1.5)
        self.assertEqual((props["pictures"], props["seconds"]), (12, 1.0))
        self.assertTrue(np.array_equal(photo, self.expose(self.shaky, start=0.5, end=1.5)[1]))
        self.assertEqual(self.expose(self.still, start=1.5, end=30)[0]["pictures"], 6)

    def test_pixels_that_are_not_square_give_a_photo_with_the_shape_shown(self):
        import surface
        wide = os.path.join(self.dir, "wide.mkv")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-i", self.still, "-vf", "setsar=2/1", "-c:v", "ffv1", wide],
                       check=True)
        props, _ = self.expose(wide)
        self.assertEqual((props["width"], props["height"]), (640, 200))

    def test_requests_that_cannot_work_are_explained(self):
        late, _ = self.expose(self.still, start=5)
        self.assertEqual(late["code"], "input.invalid")
        self.assertIn("2.0 seconds long", late["message"])
        self.assertEqual(self.expose(self.still, start=1, end=0.5)[0]["code"], "input.invalid")
        self.assertEqual(self.expose(self.still, start=1, end=1.01)[0]["code"], "input.invalid")
        panned, _ = self.expose(self.shot("pan.avi", pan=4))
        self.assertEqual(panned["code"], "input.unsuitable")
        self.assertIn("another view", panned["message"])
        blank = self.shot("blank.avi", blank=True)
        self.assertIn("holds still", self.expose(blank)[0]["message"])
        self.assertEqual(self.expose(blank, steady=False)[0]["pictures"], 24)
        self.assertEqual(self.expose(ADAPTER)[0]["code"], "input.unreadable")


class FocusStack(unittest.TestCase):
    """A detailed scene. Its left side is near, its right side far, and each photo is sharp in one zone."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir, random = tmp.name, np.random.default_rng(5)
        scene = cv2.resize(random.integers(60, 200, (12, 18, 3), np.uint8), (720, 480), interpolation=cv2.INTER_CUBIC)
        for x, y, size, *color in random.integers(0, (720, 480, 30, 255, 255, 255), (700, 6)).tolist():
            cv2.rectangle(scene, (x, y), (x + size + 4, y + size // 2 + 4), color, -1)
        cls.scene = cv2.GaussianBlur(scene, (0, 0), 0.6)
        cls.series = [cls.focused(at) for at in (0.15, 0.5, 0.85)]

    @classmethod
    def focused(cls, at):
        """Sharp around one place across the picture, softer with the distance from it."""
        distance, result = np.abs(np.linspace(0, 1, 720) - at), cls.scene.astype(np.float32)
        for level in range(1, 9):
            soft = cv2.GaussianBlur(cls.scene, (0, 0), level * 0.9).astype(np.float32)
            weight = np.clip((distance - 0.17) * 14 - (level - 1), 0, 1)[None, :, None]
            result = result * (1 - weight) + soft * weight
        return np.rint(result).astype(np.uint8)

    def stack(self, pictures, icc=None, **settings):
        import photos
        paths = []
        for n, picture in enumerate(pictures):
            paths.append(os.path.join(self.dir, f"{self._testMethodName}{n}.png"))
            photos.write(paths[-1], picture, icc)
        out = tempfile.mkdtemp(dir=self.dir)
        if len(paths) > 2:
            settings["extra_images"] = ", ".join(paths[2:])
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.composite.focus-stack@1", "settings": settings, "output_dir": out,
            "inputs": {"image": {"path": paths[0]}, "following": {"path": paths[1]}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        image = reply["result"]["outputs"]["image"]
        return cv2.imread(image["path"]), image["props"]

    @staticmethod
    def off(one, two):
        return float(np.sqrt(np.mean((one.astype(float) - two) ** 2)))

    def test_every_zone_is_as_sharp_as_the_scene(self):
        result, props = self.stack(self.series)
        self.assertEqual(result.shape, self.scene.shape)           # a tripod, so nothing is trimmed
        best = min(self.off(photo, self.scene) for photo in self.series)
        self.assertLess(self.off(result, self.scene), best / 4)
        for left in range(0, 720, 120):
            zone = np.s_[:, left:left + 120]
            self.assertLess(self.off(result[zone], self.scene[zone]), 6, left)
        self.assertEqual(props["photos"], 3)
        self.assertTrue(all(share > 0.2 for share in props["sharpest_share"]), props)

    def test_the_zoom_of_the_lens_and_a_moved_hand_are_undone(self):
        moved = []
        for photo, scale, shift in zip(self.series, (1.012, 1.0, 0.99), ((5, -3), (0, 0), (-4, 6))):
            turn = cv2.getRotationMatrix2D((360, 240), 0.2 * shift[0], scale)
            turn[:, 2] += shift
            moved.append(cv2.warpAffine(photo, turn, (720, 480), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT))
        result, props = self.stack(moved)
        self.assertLess(props["width"], 720)
        self.assertGreater(props["width"], 660)
        # Trimmed, so find the place in the scene first.
        place = cv2.minMaxLoc(cv2.matchTemplate(self.scene, result, cv2.TM_CCOEFF_NORMED))
        self.assertGreater(place[1], 0.985)
        unsteady, _ = self.stack(moved, align=False)
        self.assertLess(self.off(result, self.scene[place[3][1]:, place[3][0]:][:result.shape[0], :result.shape[1]]),
                        self.off(unsteady, self.scene))

    def test_no_halos_and_the_colour_profile_stays(self):
        white = np.full((200, 300, 3), 250, np.uint8)
        cv2.circle(white, (150, 100), 50, (20, 20, 20), -1)
        soft = cv2.GaussianBlur(white, (0, 0), 6)
        result, _ = self.stack([soft, white], align=False)
        self.assertLessEqual(int(result.max()), 250)
        self.assertGreaterEqual(int(result.min()), 20)
        self.assertLess(self.off(result, white), 8)

    def test_photos_that_do_not_belong_together(self):
        other = np.random.default_rng(9).integers(0, 255, (480, 720, 3), np.uint8)
        self.assertIn("photo 1 does not show the same view", self.stack([other, self.series[1]])[0])
        self.assertIn("different sizes: photo 1 is 720x480, others are 720x479", self.stack([self.series[0], self.series[1][:-1]])[0])

    def many(self, count, size=64):
        """A long series in which only the last photo is sharp."""
        import photos
        random = np.random.default_rng(3)
        sharp = random.integers(0, 255, (size, size, 3), np.uint8)
        paths = [os.path.join(self.dir, f"{self._testMethodName}{name}.png") for name in ("soft", "sharp")]
        photos.write(paths[0], cv2.GaussianBlur(sharp, (0, 0), 4))
        photos.write(paths[1], sharp)
        return [paths[0]] * (count - 1) + [paths[1]], sharp

    def test_the_longest_series_counts_every_photo(self):
        import focus
        paths, sharp = self.many(focus.MOST_PHOTOS)
        out = focus.stack(paths, {"align": False}, tempfile.mkdtemp(dir=self.dir))
        shares = out["props"]["sharpest_share"]
        self.assertEqual((len(shares), out["props"]["photos"]), (focus.MOST_PHOTOS, focus.MOST_PHOTOS))
        self.assertGreater(shares[-1], 0.99)                # number 299, beyond what one byte can count
        self.assertLess(self.off(cv2.imread(out["path"]), sharp), 12)
        with self.assertRaisesRegex(focus.Unsuitable, "300 is the most"):
            focus.stack([*paths, paths[0]], {"align": False}, self.dir)

    def test_a_long_series_needs_no_more_memory_than_a_short_one(self):
        import focus
        import tracemalloc
        used = []
        for count in (3, 12):
            paths, _ = self.many(count, 512)
            tracemalloc.start()
            focus.stack(paths, {"align": False}, tempfile.mkdtemp(dir=self.dir))
            used.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        self.assertLess(used[1], used[0] * 1.05)
        with mock.patch.object(focus, "MOST_PIXELS", 512 * 512 - 1), self.assertRaisesRegex(focus.Unsuitable, "megapixels"):
            focus.stack(paths, {}, self.dir)


def written(wide=900, high=600, fine=4):
    """How much of each pixel a looping signature covers, from 0 to 1: four arches, a dot over an i and an underline,
    drawn four times larger and shrunk, so the edges are soft as a pen's are."""
    big = np.zeros((high * fine, wide * fine), np.uint8)
    turn = np.linspace(0, 7 * np.pi, 700)
    path = np.stack([190 + 84 * turn / np.pi - 28 * np.sin(turn), 300 - 45 * np.cos(turn) + 18 * np.sin(turn / 3)], 1)
    cv2.polylines(big, [np.round(path * fine).astype(np.int32)], False, 255, 4 * fine, cv2.LINE_AA)
    cv2.circle(big, (232 * fine, 228 * fine), 3 * fine, 255, -1, cv2.LINE_AA)
    cv2.line(big, (175 * fine, 352 * fine), (500 * fine, 344 * fine), 255, 3 * fine, cv2.LINE_AA)
    return cv2.resize(big, (wide, high), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def on_paper(cover, ink=(150, 60, 25), paper=(232, 238, 241), shade=True, specks=0, rules=(), seed=1):
    """A phone photo of the signature: ink and pale blue rules multiply the paper, a shadow darkens its left half to
    half, the sensor adds noise and the camera saves a JPEG."""
    high, wide = cover.shape
    picture = np.empty((high, wide, 3), np.float32)
    picture[:] = paper
    if rules:
        ruled = np.zeros((high * 4, wide * 4), np.uint8)
        drop = wide * np.tan(np.radians(1.5))              # tilted one and a half degrees: a page never lies straight
        for y in rules:
            cv2.line(ruled, (0, y * 4), (wide * 4, round((y + drop) * 4)), 255, 8, cv2.LINE_AA)
        ruled = cv2.resize(ruled, (wide, high), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        picture *= 1 - ruled[..., None] * (1 - np.array([200, 170, 150], np.float32) / 255)
    picture *= 1 - cover[..., None] * (1 - np.array(ink, np.float32) / 255)
    rng = np.random.default_rng(seed)
    for _ in range(specks):
        cv2.circle(picture, (int(rng.integers(0, wide)), int(rng.integers(0, high))), 1, (60, 60, 60), -1)
    if shade:
        across = np.linspace(0.5, 1.0, wide)[None, :]
        ys, xs = np.mgrid[0:high, 0:wide]
        picture *= (across * (1 - 0.25 * np.exp(-(((xs - 680) / 200) ** 2 + ((ys - 150) / 150) ** 2))))[..., None]
    picture += rng.normal(0, 3, picture.shape)
    return cv2.imdecode(cv2.imencode(".jpg", np.clip(picture, 0, 255).astype(np.uint8),
                                     [cv2.IMWRITE_JPEG_QUALITY, 88])[1], cv2.IMREAD_COLOR)


class LiftSignature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.cover = written()
        cls.truth = cls.cover > 0.5
        cls.near = cv2.dilate(cls.truth.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        cls.photo = cls.save("signature.jpg", on_paper(cls.cover))

    @classmethod
    def save(cls, name, picture):
        path = os.path.join(cls.dir, name)
        cv2.imwrite(path, picture, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return path

    def lift(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.background.signature@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        image = reply["result"]["outputs"]["image"]
        image["pixels"] = cv2.imread(image["path"], cv2.IMREAD_UNCHANGED)
        return image

    def assertBox(self, box, left, top):
        """The picture is cut 16 pixels around the strokes, give or take their soft edge."""
        ys, xs = np.nonzero(self.truth)
        x, y, w, h = box
        wanted = (left + xs.min() - 16, top + ys.min() - 16, left + xs.max() + 17, top + ys.max() + 17)
        self.assertTrue(all(abs(a - b) <= 3 for a, b in zip((x, y, x + w, y + h), wanted)), (box, wanted))

    def placed(self, image):
        """The truth and the area near it, cut to where the lifted picture came from."""
        x, y, w, h = image["props"]["box"]
        return self.truth[y:y + h, x:x + w], self.near[y:y + h, x:x + w]

    def test_the_ink_comes_off_the_paper_and_out_of_the_shadow(self):
        image = self.lift(self.photo)
        pixels, props = image["pixels"], image["props"]
        self.assertEqual(pixels.shape, (props["height"], props["width"], 4))
        truth, near = self.placed(image)
        alpha = pixels[..., 3]
        drawn = alpha > 127
        self.assertGreater((drawn & truth).sum() / (drawn | truth).sum(), 0.9)       # the strokes, no more, no less
        self.assertEqual(((alpha > 0) & ~near).sum(), 0)                              # nothing of the paper or shadow
        x, y, w, h = props["box"]
        self.assertBox(props["box"], 0, 0)
        core = cv2.erode(truth.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        middle = w // 2
        shaded, lit = alpha[:, :middle][core[:, :middle]].mean(), alpha[:, middle:][core[:, middle:]].mean()
        self.assertGreater(min(shaded, lit), 240)                    # as solid in the shadow as in the light
        blue, green, red = pixels[..., :3][core].astype(int).mean(axis=0)
        self.assertGreater(blue, red + 80)                           # the ballpoint stays blue, neither grey nor pale
        self.assertTrue(90 < blue < 200 and red < 60, (blue, green, red))
        self.assertRegex(props["ink"], r"^#[0-9a-f]{6}$")

    def test_specks_go_and_the_dot_on_the_i_stays(self):
        image = self.lift(self.save("specks.jpg", on_paper(self.cover, specks=300)))
        truth, near = self.placed(image)
        alpha = image["pixels"][..., 3]
        self.assertLess(((alpha > 0) & ~near).sum(), 5)
        x, y, _, _ = image["props"]["box"]
        self.assertGreater(alpha[228 - y, 232 - x], 200)

    def test_ruled_lines_go_and_the_strokes_that_cross_them_stay(self):
        # the line at 340 runs along the underline for half its length
        ruled = self.save("ruled.jpg", on_paper(self.cover, rules=(100, 180, 260, 340, 420, 500)))
        kept = self.lift(ruled)
        self.assertEqual(kept["props"]["width"], 900)                # lines stay unless asked: they run edge to edge
        self.assertEqual(kept["props"]["lines_removed"], 0)
        image = self.lift(ruled, lines=True)
        self.assertEqual(image["props"]["lines_removed"], 6)
        truth, near = self.placed(image)
        alpha = image["pixels"][..., 3]
        self.assertLess(((alpha > 0) & ~near).sum(), 30)
        drawn = alpha > 127
        self.assertGreater((drawn & truth).sum() / (drawn | truth).sum(), 0.9)
        pieces = cv2.connectedComponents(drawn.astype(np.uint8))[0]
        self.assertEqual(pieces, cv2.connectedComponents(self.truth.astype(np.uint8))[0])    # no stroke cut through

    def test_paper_on_a_table_gives_only_the_ink(self):
        page = cv2.imread(self.photo)
        rng = np.random.default_rng(3)
        dark = np.clip(np.array([40, 70, 110]) + rng.integers(0, 25, (900, 1300, 3)), 0, 255).astype(np.uint8)
        light = np.empty((900, 1300, 3), np.float32)
        light[:] = (150, 185, 215)
        grain = cv2.resize(cv2.GaussianBlur(rng.normal(0, 1, (900, 40)).astype(np.float32), (0, 0), 1.5), (1300, 900),
                           interpolation=cv2.INTER_CUBIC)
        light = np.clip(light * (1 + 0.08 * grain)[..., None], 0, 255).astype(np.uint8)
        for name, table, (top, left) in (("dark", dark, (150, 200)), ("wood", light, (150, 200)),
                                         ("edge", dark.copy(), (20, 20))):
            with self.subTest(table=name):
                table[top:top + 600, left:left + 900] = page
                self.assertBox(self.lift(self.save(f"table-{name}.jpg", table))["props"]["box"], left, top)

    def test_one_clean_colour_or_the_whole_photo(self):
        for asked, wanted in (("black", (0, 0, 0)), ("blue", (0x93, 0x3a, 0x1f)), ("#C81E1E", (0x1e, 0x1e, 0xc8))):
            with self.subTest(color=asked):
                pixels = self.lift(self.photo, color=asked)["pixels"]
                painted = pixels[pixels[..., 3] > 0][:, :3]
                self.assertTrue((painted == wanted).all())
        whole = self.lift(self.photo, crop=False, margin=0)
        self.assertEqual(whole["props"]["box"], [0, 0, 900, 600])
        self.assertEqual(whole["pixels"].shape, (600, 900, 4))
        core = cv2.erode(self.truth.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        self.assertGreater(whole["pixels"][..., 3][core].mean(), 240)                 # the ink where it was

    def test_faint_pencil_and_red_ink(self):
        for name, ink in (("pencil", (150, 150, 150)), ("red", (40, 40, 190))):
            with self.subTest(ink=name):
                image = self.lift(self.save(f"{name}.jpg", on_paper(self.cover, ink=ink)))
                truth, near = self.placed(image)
                drawn = image["pixels"][..., 3] > 127
                self.assertGreater((drawn & truth).sum() / (drawn | truth).sum(), 0.85)
                self.assertEqual(((image["pixels"][..., 3] > 0) & ~near).sum(), 0)
        blue, green, red = (int(image["props"]["ink"][at:at + 2], 16) for at in (5, 3, 1))
        self.assertGreater(red, blue + 80)

    def test_a_photo_taken_sideways_comes_out_upright(self):
        sideways = cv2.imencode(".jpg", cv2.rotate(cv2.imread(self.photo), cv2.ROTATE_90_COUNTERCLOCKWISE))[1].tobytes()
        tag = b"MM\x00\x2a" + struct.pack(">IHHHII", 8, 1, 0x0112, 3, 1, 6 << 16) + b"\0" * 4   # turn right to view
        app1 = b"Exif\0\0" + tag
        path = os.path.join(self.dir, "sideways.jpg")
        with open(path, "wb") as f:
            f.write(sideways[:2] + b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1 + sideways[2:])
        upright, sideways_lift = self.lift(self.photo), self.lift(path)
        self.assertEqual(sideways_lift["props"]["box"], upright["props"]["box"])

    def test_the_colour_profile_stays(self):
        import photos
        icc = b"\0" * 16 + b"RGB " + b"\0" * 108
        path = os.path.join(self.dir, "profiled.png")
        photos.write(path, cv2.imread(self.photo), icc)
        with open(self.lift(path)["path"], "rb") as f:
            self.assertEqual(photos.profile(f.read()), icc)

    def test_the_same_photo_gives_the_same_png(self):
        first, second = (self.lift(self.photo, lines=True)["path"] for _ in range(2))
        with open(first, "rb") as one, open(second, "rb") as two:
            self.assertEqual(one.read(), two.read())

    def test_what_cannot_be_lifted_is_explained(self):
        blank = self.save("blank.jpg", on_paper(np.zeros_like(self.cover)))
        reply = self.lift(blank)
        self.assertEqual(reply["code"], "input.unsuitable")
        self.assertIn("no ink was found in blank.jpg", reply["message"])
        text = os.path.join(self.dir, "notes.jpg")
        with open(text, "w") as f:
            f.write("not a photo")
        self.assertEqual(self.lift(text)["code"], "input.unreadable")
        self.assertIn("purple", self.lift(self.photo, color="purple")["message"])
        self.assertIn("sensitivity", self.lift(self.photo, sensitivity=2)["message"])
        self.assertIn("margin", self.lift(self.photo, margin=-1)["message"])



class KeyframeInterpolate(unittest.TestCase):
    """Tests for animation.keyframe.interpolate on transparent RGBA and opaque 2D key drawings."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name

    def _invoke(self, archive_path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.keyframe.interpolate@1",
            "inputs": {"frames": {"path": archive_path}},
            "settings": settings,
            "output_dir": out,
        }}
        reply = json.loads(subprocess.run(
            [sys.executable, "-I", ADAPTER],
            input=json.dumps(request) + "\n",
            capture_output=True, text=True, check=True,
        ).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        return reply["result"]["outputs"]

    @staticmethod
    def _read_json(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _read_bytes(path):
        with open(path, "rb") as handle:
            return handle.read()

    def _pack_zip(self, filename, members):
        import zipfile
        path = os.path.join(self.dir, filename)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, payload in members:
                if isinstance(payload, np.ndarray):
                    ok, enc = cv2.imencode(".png", payload)
                    self.assertTrue(ok)
                    zf.writestr(name, enc.tobytes())
                else:
                    zf.writestr(name, payload)
        return path

    @staticmethod
    def _rgba_ball(cx, cy, w=120, h=96, r=16):
        img = np.zeros((h, w, 4), dtype=np.uint8)
        cv2.circle(img, (cx, cy), r, (60, 150, 240, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, (20, 20, 30, 255), 2, cv2.LINE_AA)
        return img

    @staticmethod
    def _opaque_ball(cx, cy, bg=(30, 45, 70), w=120, h=96, r=16):
        img = np.full((h, w, 3), bg, dtype=np.uint8)
        cv2.circle(img, (cx, cy), r, (240, 200, 70), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    @staticmethod
    def _alpha_centroid_x(bgra):
        a = bgra[:, :, 3].astype(np.float32)
        total = float(a.sum())
        if total < 1e-3:
            return -1.0
        xs = np.arange(bgra.shape[1], dtype=np.float32)[None, :]
        return float((xs * a).sum() / total)

    def test_rgba_inbetweens_move_smoothly_and_preserve_alpha(self):
        import zipfile
        zpath = self._pack_zip("rgba_keys.zip", [
            ("key_01.png", self._rgba_ball(30, 48)),
            ("key_02.png", self._rgba_ball(78, 48)),
        ])
        outputs = self._invoke(zpath, inbetweens=3, easing="linear", quality="balanced", fps=12.0)
        self.assertIn("frames", outputs)
        self.assertIn("report", outputs)
        self.assertIn("preview", outputs)
        self.assertTrue(os.path.isfile(outputs["preview"]["path"]))
        self.assertGreater(os.path.getsize(outputs["preview"]["path"]), 500)

        with open(outputs["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["keyframe_count"], 2)
        self.assertEqual(report["output_frame_count"], 5)
        self.assertTrue(report["has_alpha"])
        self.assertGreater(report["overall_confidence"], 0.6)

        with zipfile.ZipFile(outputs["frames"]["path"]) as zf:
            self.assertIn("report.json", zf.namelist())
            xs = []
            for entry in report["frames"]:
                raw = np.frombuffer(zf.read(entry["filename"]), np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
                self.assertEqual(img.shape, (96, 120, 4))
                self.assertEqual(int(img[0, 0, 3]), 0)
                xs.append(self._alpha_centroid_x(img))
        for a, b in zip(xs, xs[1:]):
            self.assertLess(a + 4.0, b)

    def test_opaque_dark_background_outputs_rgb_without_border_artifacts(self):
        import zipfile
        bg = (30, 45, 70)
        zpath = self._pack_zip("opaque_keys.zip", [
            ("a.png", self._opaque_ball(34, 48, bg=bg)),
            ("b.png", self._opaque_ball(74, 48, bg=bg)),
        ])
        outputs = self._invoke(zpath, inbetweens=2, easing="linear", quality="fast")
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertFalse(report["has_alpha"])
        self.assertEqual(report["output_frame_count"], 4)
        with zipfile.ZipFile(outputs["frames"]["path"]) as zf:
            mid = cv2.imdecode(np.frombuffer(zf.read("frame_0002.png"), np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(mid.shape, (96, 120, 3))
            # Corner pixel stays on the solid background color rather than turning black
            self.assertTrue(np.allclose(mid[0, 0], bg, atol=3))

    def test_easing_curves_and_custom_bezier(self):
        zpath = self._pack_zip("easing_keys.zip", [
            ("k1.png", self._rgba_ball(30, 48)),
            ("k2.png", self._rgba_ball(60, 48)),
        ])
        rep_lin = self._read_json(self._invoke(zpath, inbetweens=3, easing="linear")["report"]["path"])
        rep_in = self._read_json(self._invoke(zpath, inbetweens=3, easing="ease-in")["report"]["path"])
        rep_out = self._read_json(self._invoke(zpath, inbetweens=3, easing="ease-out")["report"]["path"])
        rep_io = self._read_json(self._invoke(zpath, inbetweens=3, easing="ease-in-out")["report"]["path"])
        rep_cus = self._read_json(
            self._invoke(zpath, inbetweens=3, easing="custom", custom_bezier="0.2,0.8,0.8,0.95")["report"]["path"]
        )

        t_lin = [f["t"] for f in rep_lin["frames"] if f["kind"] == "inbetween"]
        t_in = [f["t"] for f in rep_in["frames"] if f["kind"] == "inbetween"]
        t_out = [f["t"] for f in rep_out["frames"] if f["kind"] == "inbetween"]
        t_io = [f["t"] for f in rep_io["frames"] if f["kind"] == "inbetween"]
        t_cus = [f["t"] for f in rep_cus["frames"] if f["kind"] == "inbetween"]

        self.assertEqual(t_lin, [0.25, 0.5, 0.75])
        self.assertLess(t_in[0], t_lin[0])
        self.assertGreater(t_out[0], t_lin[0])
        self.assertAlmostEqual(t_io[1], 0.5, delta=0.01)
        self.assertAlmostEqual(t_io[0] + t_io[2], 1.0, delta=0.01)
        self.assertGreater(t_cus[0], t_lin[0])
        self.assertEqual(rep_cus["custom_bezier"], "0.2,0.8,0.8,0.95")

    def test_loop_and_exclude_keys(self):
        zpath = self._pack_zip("three_keys.zip", [
            ("k1.png", self._rgba_ball(28, 48)),
            ("k2.png", self._rgba_ball(58, 34)),
            ("k3.png", self._rgba_ball(88, 48)),
        ])
        rep_loop = self._read_json(self._invoke(zpath, inbetweens=2, loop=True, include_keys=True)["report"]["path"])
        # 3 keys + 3 pairs * 2 inbetweens = 9 frames (no duplicate key 1 at the end)
        self.assertEqual(rep_loop["output_frame_count"], 9)
        self.assertEqual(len(rep_loop["pairs"]), 3)
        self.assertEqual(rep_loop["pairs"][-1]["to_key"], 1)

        rep_no_keys = self._read_json(self._invoke(zpath, inbetweens=2, loop=False, include_keys=False)["report"]["path"])
        self.assertEqual(rep_no_keys["output_frame_count"], 4)
        self.assertTrue(all(f["kind"] == "inbetween" for f in rep_no_keys["frames"]))

    def test_identical_keys_and_large_motion_warning(self):
        same = self._rgba_ball(50, 48)
        z_same = self._pack_zip("same.zip", [("k1.png", same), ("k2.png", same)])
        rep_same = self._read_json(self._invoke(z_same, inbetweens=2)["report"]["path"])
        self.assertEqual(rep_same["overall_confidence"], 1.0)
        self.assertEqual(rep_same["pairs"][0]["mean_motion_px"], 0.0)
        self.assertEqual(rep_same["warnings"], [])

        # Jump from far left to far right (> 60% of frame width) should emit a breakdown-key warning
        z_far = self._pack_zip("far.zip", [
            ("k1.png", self._rgba_ball(18, 48, w=120, h=96, r=10)),
            ("k2.png", self._rgba_ball(102, 48, w=120, h=96, r=10)),
        ])
        rep_far = self._read_json(self._invoke(z_far, inbetweens=2)["report"]["path"])
        self.assertTrue(any("breakdown" in w.lower() or "intermediate key" in w.lower() for w in rep_far["warnings"]))

    def test_natural_sort_metadata_skip_odd_size_and_tiny_fallback(self):
        # Odd dimensions (65x49) + natural sort (key_2 before key_10) + ignored macOS/metadata entries
        zpath = self._pack_zip("natural_odd.zip", [
            ("key_10.png", self._rgba_ball(46, 24, w=65, h=49, r=8)),
            ("key_2.png", self._rgba_ball(20, 24, w=65, h=49, r=8)),
            ("alignment.json", b'{"note":"chained"}'),
            ("__MACOSX/._key_2.png", b"junk"),
            (".DS_Store", b"junk"),
        ])
        outputs = self._invoke(zpath, inbetweens=1, quality="accurate")
        rep = self._read_json(outputs["report"]["path"])
        self.assertEqual(rep["pairs"][0]["from_file"], "key_2.png")
        self.assertEqual(rep["pairs"][0]["to_file"], "key_10.png")
        self.assertTrue(os.path.isfile(outputs["preview"]["path"]))

        # Tiny 12x12 frames exercise the Farneback fallback cleanly
        tiny = self._pack_zip("tiny.zip", [
            ("a.png", self._rgba_ball(4, 6, w=12, h=12, r=2)),
            ("b.png", self._rgba_ball(8, 6, w=12, h=12, r=2)),
        ])
        tiny_out = self._invoke(tiny, inbetweens=1)
        self.assertIn("frames", tiny_out)

    def test_deterministic_outputs(self):
        zpath = self._pack_zip("det.zip", [
            ("k1.png", self._rgba_ball(32, 48)),
            ("k2.png", self._rgba_ball(64, 48)),
        ])
        o1 = self._invoke(zpath, inbetweens=2, easing="ease-in-out")
        o2 = self._invoke(zpath, inbetweens=2, easing="ease-in-out")
        self.assertEqual(self._read_bytes(o1["frames"]["path"]), self._read_bytes(o2["frames"]["path"]))
        self.assertEqual(self._read_bytes(o1["report"]["path"]), self._read_bytes(o2["report"]["path"]))

    def test_error_handling_and_validation(self):
        # Not a ZIP
        bad_zip = os.path.join(self.dir, "not_a_zip.zip")
        with open(bad_zip, "wb") as f:
            f.write(b"hello world")
        self.assertEqual(self._invoke(bad_zip)["code"], "input.unreadable")

        # Fewer than 2 images
        one_img = self._pack_zip("one.zip", [("only.png", self._rgba_ball(40, 40))])
        self.assertEqual(self._invoke(one_img)["code"], "input.unsuitable")

        # Corrupt PNG inside ZIP
        corrupt = self._pack_zip("corrupt.zip", [("k1.png", self._rgba_ball(40, 40)), ("k2.png", b"not-a-png")])
        self.assertEqual(self._invoke(corrupt)["code"], "input.unreadable")

        # Mismatched dimensions
        mismatch = self._pack_zip("mismatch.zip", [
            ("k1.png", self._rgba_ball(30, 30, w=80, h=80)),
            ("k2.png", self._rgba_ball(30, 30, w=100, h=80)),
        ])
        err_mis = self._invoke(mismatch)
        self.assertEqual(err_mis["code"], "input.unsuitable")
        self.assertIn("align", err_mis["fix"].lower())

        # Unsafe path traversal member
        unsafe = self._pack_zip("unsafe.zip", [
            ("../escape.png", self._rgba_ball(30, 30)),
            ("k2.png", self._rgba_ball(50, 30)),
        ])
        self.assertEqual(self._invoke(unsafe)["code"], "input.unsuitable")

        # Too small (< 8x8)
        too_small = self._pack_zip("small.zip", [
            ("k1.png", np.zeros((4, 4, 4), np.uint8)),
            ("k2.png", np.zeros((4, 4, 4), np.uint8)),
        ])
        self.assertEqual(self._invoke(too_small)["code"], "input.unsuitable")

        # Invalid custom_bezier
        valid = self._pack_zip("valid_err.zip", [
            ("k1.png", self._rgba_ball(30, 48)),
            ("k2.png", self._rgba_ball(60, 48)),
        ])
        self.assertEqual(self._invoke(valid, easing="custom", custom_bezier="0.2,0.5")["code"], "input.invalid")
        self.assertEqual(self._invoke(valid, easing="custom", custom_bezier="0.2,1.5,0.5,0.5")["code"], "input.invalid")
        self.assertEqual(self._invoke(valid, easing="custom", custom_bezier="a,b,c,d")["code"], "input.invalid")

    def test_memory_stays_flat_for_long_sequences(self):
        # Identical 640x360 keys, default settings: peak memory must not grow with the key count.
        child = (
            "import sys, json, resource\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import inbetween\n"
            "inbetween.interpolate(sys.argv[2], {}, sys.argv[3])\n"
            "peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
            "peak = peak if sys.platform == 'darwin' else peak * 1024\n"
            "print(json.dumps({'peak': peak}))\n"
        )
        if sys.platform == "win32":
            import textwrap
            child = (
                "import sys, json, ctypes\n"
                "from ctypes import wintypes\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import inbetween\n"
                "inbetween.interpolate(sys.argv[2], {}, sys.argv[3])\n"
            ) + textwrap.dedent("""\
                class PMC(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                result = {"peak": 0, "reason": ""}
                try:
                    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    get_memory = getattr(kernel32, "K32GetProcessMemoryInfo", None)
                    if get_memory is None:
                        get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
                    current = kernel32.GetCurrentProcess
                    current.argtypes = []
                    current.restype = wintypes.HANDLE
                    # The current-process pseudo handle is (HANDLE)-1. Without argtypes, ctypes
                    # tries to pass it as a 32-bit C long on Windows and raises OverflowError.
                    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
                    get_memory.restype = wintypes.BOOL
                    pmc = PMC()
                    pmc.cb = ctypes.sizeof(PMC)
                    if get_memory(current(), ctypes.byref(pmc), pmc.cb):
                        result["peak"] = int(pmc.PeakWorkingSetSize)
                        if not result["peak"]:
                            result["reason"] = "Windows returned a zero peak working set"
                    else:
                        result["reason"] = "Windows GetProcessMemoryInfo failed: " + ctypes.FormatError(ctypes.get_last_error())
                except (AttributeError, OSError) as exc:
                    result["reason"] = "Windows memory measurement API is unavailable: " + str(exc)
                print(json.dumps(result))
                """)
        solid = np.full((360, 640, 3), (90, 140, 200), np.uint8)

        def peak_for(count):
            zpath = self._pack_zip(f"mem_{count}.zip", [(f"key_{i + 1:03d}.png", solid) for i in range(count)])
            out = tempfile.mkdtemp(dir=self.dir)
            proc = subprocess.run(
                [sys.executable, "-c", child, os.path.dirname(ADAPTER), zpath, out],
                capture_output=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertEqual(
                proc.returncode, 0,
                f"memory measurement subprocess failed for {count} keys:\n{proc.stdout}\n{proc.stderr}",
            )
            self.assertTrue(os.path.isfile(os.path.join(out, "frames.zip")))
            result = json.loads(proc.stdout.strip().splitlines()[-1])
            if not result["peak"] and result.get("reason"):
                self.skipTest(result["reason"])
            return result["peak"]

        peak_small = peak_for(2)
        peak_long = peak_for(50)
        if not peak_small or not peak_long:
            self.fail("peak memory measurement returned no value")
        mib = 1024 * 1024
        # Before streaming, 50 keys peaked around 418 MiB versus 72 MiB for 2 keys.
        self.assertLess(
            peak_long, peak_small + 64 * mib,
            f"peak memory grew with the sequence: {peak_small / mib:.0f} MiB for 2 keys, "
            f"{peak_long / mib:.0f} MiB for 50 keys",
        )

    def test_opaque_odd_preview_replicates_edge_without_white_stripe(self):
        black = np.zeros((97, 121, 3), dtype=np.uint8)
        zpath = self._pack_zip("black_odd.zip", [("k1.png", black), ("k2.png", black)])
        outputs = self._invoke(zpath, inbetweens=1)
        cap = cv2.VideoCapture(outputs["preview"]["path"])
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        self.assertTrue(ok)
        self.assertEqual(frame.shape[:2], (98, 122))
        self.assertLess(float(frame[:, -1].mean()), 16.0, "right padded column should stay dark, not matte white")
        self.assertLess(float(frame[-1, :].mean()), 16.0, "bottom padded row should stay dark, not matte white")

    def test_total_decoded_size_is_checked_from_headers(self):
        import struct
        import zipfile
        import zlib

        def png_header_only(width, height):
            ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
            chunk = b"IHDR" + ihdr
            return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + chunk + struct.pack(">I", zlib.crc32(chunk))

        # 40 headers of 4000x4000 declare about 2.4 GiB of decoded pixels; none of them is a decodable image.
        path = os.path.join(self.dir, "huge_total.zip")
        with zipfile.ZipFile(path, "w") as zf:
            for i in range(40):
                zf.writestr(f"key_{i + 1:03d}.png", png_header_only(4000, 4000))
        err = self._invoke(path)
        self.assertEqual(err["code"], "input.unsuitable")
        self.assertIn("decode to about", err["message"])

if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from test_repair_frames import RepairFrames  # noqa: F401

    unittest.main()
