"""The printable animation disc: run by test_adapter.py inside the tool's own environment."""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import animation_disc  # noqa: E402


def colour(n):
    """A different, easily told apart colour for every frame (BGR)."""
    return (40 + n % 4 * 60, 40 + n // 4 % 4 * 60, 40 + n // 16 * 60)


def ask(path, **settings):
    """(picture, bytes) on success, or the error."""
    with tempfile.TemporaryDirectory() as out:
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.frames.to-animation-disc@1", "inputs": {"video": {"path": path}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        with open(reply["result"]["outputs"]["image"]["path"], "rb") as f:
            data = f.read()
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), data


def at(disc, share, turn):
    """The pixel at a share of the radius, `turn` degrees clockwise from the top."""
    middle = (len(disc) - 1) / 2
    x = middle + share * middle * math.sin(math.radians(turn))
    y = middle - share * middle * math.cos(math.radians(turn))
    return disc[round(y), round(x)].astype(int)


class AnimationDisc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        cls.clip = cls.write("steps.avi", [np.full((96, 96, 3), colour(n), np.uint8) for n in range(24)])
        halves = np.zeros((96, 96, 3), np.uint8)
        halves[:, :48] = (0, 0, 220)
        halves[:, 48:] = (220, 0, 0)
        cls.sided = cls.write("sided.avi", [halves] * 24)

    @classmethod
    def write(cls, name, frames):
        path = os.path.join(cls.dir, name)
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 12, (width, height))
        for frame in frames:
            writer.write(frame)
        writer.release()
        return path

    def assertColour(self, pixel, expected):
        self.assertLess(np.abs(pixel - np.array(expected)).max(), 8, f"{pixel} is not {expected}")

    def test_square_png_at_print_size(self):
        disc, data = ask(self.clip, diameter=150, dpi=150)
        self.assertEqual(disc.shape, (886, 886, 3))
        where = data.index(b"pHYs")
        x, y, unit = struct.unpack(">IIB", data[where + 4:where + 13])
        self.assertEqual((x, y, unit), (5906, 5906, 1))        # 150 dots per inch

    def test_pictures_go_clockwise_in_time_order_across_the_movement(self):
        disc, _ = ask(self.clip, dpi=150, pictures=12)
        for n in range(12):
            self.assertColour(at(disc, 0.55, n * 30), colour(n * 2))

    def test_one_slit_beside_each_picture(self):
        for count in (8, 12, 20):
            disc, _ = ask(self.clip, dpi=150, pictures=count)
            for n in range(count):
                self.assertLess(at(disc, 0.85, n * 360 / count).max(), 30)
                self.assertGreater(at(disc, 0.85, (n + 0.5) * 360 / count).min(), 225)

    def test_start_and_duration_choose_the_movement(self):
        disc, _ = ask(self.clip, dpi=150, pictures=8, start=1, duration=0.67)
        for n in range(8):
            self.assertColour(at(disc, 0.55, n * 45), colour(12 + n))

    def test_pictures_are_flipped_for_the_mirror(self):
        flipped, _ = ask(self.sided, dpi=150)
        plain, _ = ask(self.sided, dpi=150, for_mirror=False)
        self.assertColour(at(flipped, 0.55, -4), (220, 0, 0))
        self.assertColour(at(plain, 0.55, -4), (0, 0, 220))

    def test_wide_pictures_stay_inside_their_own_slice(self):
        wide = self.write("wide.avi", [np.full((90, 320, 3), colour(n), np.uint8) for n in range(20)])
        disc, _ = ask(wide, dpi=150, pictures=20)
        for n in range(20):
            self.assertGreater(at(disc, 0.6, (n + 0.5) * 18).min(), 225)

    def test_a_movement_of_exactly_enough_frames_is_accepted_from_any_start(self):
        for fps, count, start, duration in ((10, 8, 0.35, 0.8), (30, 12, 0.05, 0.4)):
            self.assertEqual(len(set(animation_disc.choose(100, fps, count, start, duration))), count)

    def test_large_videos_are_shrunk_as_they_are_read(self):
        large = self.write("large.avi", [np.full((1200, 2400, 3), colour(n), np.uint8) for n in range(8)])
        frames = animation_disc.pictures(large, 8, 0.0, 0.0)
        self.assertEqual(frames[0].shape, (800, 1600, 3))

    def test_too_few_different_frames_are_refused(self):
        error = ask(self.clip, pictures=12, duration=0.5)
        self.assertEqual(error["code"], "input.unsuitable")

    def test_a_start_past_the_end_is_refused(self):
        self.assertEqual(ask(self.clip, start=5)["code"], "input.invalid")

    def test_a_file_that_is_not_a_video_is_explained(self):
        path = os.path.join(self.dir, "not.mp4")
        with open(path, "wb") as f:
            f.write(b"not a video")
        self.assertEqual(ask(path)["code"], "input.unreadable")
