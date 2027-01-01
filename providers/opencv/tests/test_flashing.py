"""Flashing with a known rate, size, brightness and colour, measured against the limits of WCAG 2.2."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import av
import cv2
import numpy as np

import flashing

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SIZE, FPS = (320, 240), 30
FIELD = (round(320 * 341 / 1024), round(240 * 256 / 768))      # 10 degrees of view in these pictures


def grey(luminance):
    """The sRGB grey, in BGR, with this relative luminance."""
    value = luminance * 12.92 if luminance <= 0.0031308 else 1.055 * luminance ** (1 / 2.4) - 0.055
    return (round(value * 255),) * 3


class FlashingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "clip.avi")

    def write(self, frames, fps=FPS, size=SIZE):
        video = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        self.assertTrue(video.isOpened())
        for frame in frames:
            video.write(frame)
        video.release()

    def strobe(self, every, light=(255, 255, 255), dark=(0, 0, 0), area=SIZE, seconds=2, still=0):
        """The colour changes each `every` pictures, in a rectangle in the middle, after `still` seconds of dark."""
        left, top = (SIZE[0] - area[0]) // 2, (SIZE[1] - area[1]) // 2
        for n in range(round((still + seconds) * FPS)):
            frame = np.full((SIZE[1], SIZE[0], 3), dark, np.uint8)
            if n >= still * FPS and (n - round(still * FPS)) // every % 2 == 0:
                frame[top:top + area[1], left:left + area[0]] = light
            yield frame

    def report(self, frames, **options):
        self.write(frames, **options)
        return flashing.analyze(self.path)

    def test_a_strobe_fails_and_is_found_in_time(self):
        report = self.report([*self.strobe(3, still=2, seconds=2), *self.strobe(200, dark=(255,) * 3, seconds=2)])
        self.assertFalse(report["passes"])
        self.assertEqual(report["most_flashes_per_second"]["brightness"], 5)
        self.assertEqual([i["kind"] for i in report["intervals"]], ["brightness"])
        self.assertAlmostEqual(report["intervals"][0]["start_seconds"], 2, delta=0.1)
        self.assertAlmostEqual(report["intervals"][0]["end_seconds"], 4, delta=0.1)
        self.assertEqual(report["pictures"], 180)

    def test_three_flashes_in_a_second_are_allowed_and_more_are_not(self):
        three = self.report(self.strobe(5, seconds=4))
        self.assertEqual((three["passes"], three["most_flashes_per_second"]["brightness"]), (True, 3))
        more = self.report(self.strobe(4, seconds=4))
        self.assertFalse(more["passes"])
        self.assertGreater(more["most_flashes_per_second"]["brightness"], 3)

    def test_only_a_large_part_of_the_field_of_view_counts(self):
        def part(share):
            return round(FIELD[0] * share ** 0.5), round(FIELD[1] * share ** 0.5)
        self.assertTrue(self.report(self.strobe(3, area=part(0.18)))["passes"])
        self.assertFalse(self.report(self.strobe(3, area=part(0.34)))["passes"])

    def test_the_change_has_to_be_a_tenth_and_the_dark_picture_below_80_percent(self):
        for low, high, passes in ((0.30, 0.37, True), (0.30, 0.44, False), (0.84, 1.0, True), (0.70, 0.90, False)):
            with self.subTest(low=low, high=high):
                report = self.report(self.strobe(3, light=grey(high), dark=grey(low)))
                self.assertEqual(report["passes"], passes)

    def test_red_flashes_are_found_without_a_change_in_brightness(self):
        red, same = (0, 0, 200), grey(0.2126 * 0.578)
        report = self.report(self.strobe(3, light=red, dark=same))
        self.assertEqual([i["kind"] for i in report["intervals"]], ["red"])
        self.assertEqual(report["most_flashes_per_second"]["brightness"], 0)
        blue = self.report(self.strobe(3, light=(200, 60, 60), dark=(60, 110, 60)))
        self.assertEqual(blue["most_flashes_per_second"]["red"], 0)

    def test_flashes_in_different_places_add_up(self):
        def moving():
            """Five flashes a second, each in the next of three strips side by side."""
            for n in range(60):
                frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
                if n % 6 < 3:
                    left = 105 + n // 6 % 3 * 36
                    frame[80:160, left:left + 36] = 255
                yield frame
        self.assertFalse(self.report(moving())["passes"])

    def test_soft_pulses_count_and_a_slow_fade_does_not(self):
        def pulse(hertz):
            for n in range(90):
                level = 0.5 - 0.5 * np.cos(2 * np.pi * hertz * n / FPS)
                yield np.full((SIZE[1], SIZE[0], 3), round(255 * level), np.uint8)
        self.assertFalse(self.report(pulse(5))["passes"])
        slow = self.report(pulse(1))
        self.assertEqual((slow["passes"], slow["most_flashes_per_second"]["brightness"]), (True, 1))

    def test_noise_a_fine_checkerboard_and_ordinary_movement_pass(self):
        random = np.random.default_rng(4)
        noise = (random.integers(0, 256, (SIZE[1], SIZE[0], 3), np.uint8) for _ in range(45))
        self.assertTrue(self.report(noise)["passes"])
        board = np.indices((SIZE[1], SIZE[0])).sum(0) % 2 * 255
        self.assertTrue(self.report(np.repeat(np.uint8(board if n % 2 else 255 - board)[..., None], 3, 2)
                                    for n in range(45))["passes"])

        def pan():
            for n in range(60):
                frame = np.full((SIZE[1], SIZE[0], 3), 40, np.uint8)
                cv2.circle(frame, (30 + 4 * n, 120), 30, (230, 230, 230), -1)
                yield frame
        self.assertTrue(self.report(pan())["passes"])

    def test_portrait_and_other_frame_rates_are_measured_by_time(self):
        def flicker(every, count):
            for n in range(count):
                yield np.full((320, 180, 3), 255 * (n // every % 2), np.uint8)
        self.assertFalse(self.report(flicker(6, 120), fps=60, size=(180, 320))["passes"])
        self.assertTrue(self.report(flicker(6, 60), fps=15, size=(180, 320))["passes"])

    def encode(self, name, frames, faststart=True):
        """A H.264 file whose index stands at the start, so that it opens after its end is cut off."""
        path = os.path.join(os.path.dirname(self.path), name)
        with av.open(path, "w", options={"movflags": "+faststart"} if faststart else {}) as file:
            stream = file.add_stream("libx264", rate=25, options={"crf": "18", "bf": "2"})
            stream.width, stream.height, stream.pix_fmt = *SIZE, "yuv420p"
            for frame in frames:
                file.mux(stream.encode(av.VideoFrame.from_ndarray(frame, "bgr24")))
            file.mux(stream.encode())
        return path

    def test_a_video_that_is_cut_off_is_no_pass(self):
        random = np.random.default_rng(5)

        def late():
            for _ in range(50):
                yield random.integers(0, 40, (SIZE[1], SIZE[0], 3), np.uint8)
            for n in range(50):
                yield np.full((SIZE[1], SIZE[0], 3), 255 * (n // 2 % 2), np.uint8)
        for name, options in (("late.mp4", {}), ("late.mkv", {"faststart": False})):
            path = self.encode(name, late(), **options)
            self.assertFalse(flashing.analyze(path)["passes"])
            with open(path, "rb") as f:
                data = f.read()
            with open(path, "wb") as f:
                f.write(data[:len(data) // 2])
            with self.subTest(name), self.assertRaisesRegex(ValueError, "incomplete"):
                flashing.analyze(path)

    def test_the_tool_writes_the_report_and_refuses_other_files(self):
        def ask(path):
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "video.analyze.flashing@1", "inputs": {"video": {"path": path}},
                "settings": {}, "output_dir": os.path.dirname(self.path)}}
            return json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                             capture_output=True, text=True, check=True).stdout)
        self.write(self.strobe(3))
        output = ask(self.path)["result"]["outputs"]["report"]
        self.assertEqual(output["props"], {"passes": False})
        with open(output["path"], encoding="utf-8") as f:
            self.assertFalse(json.load(f)["passes"])
        with open(self.path, "wb") as f:
            f.write(b"not a video")
        self.assertEqual(ask(self.path)["error"]["data"]["code"], "input.unreadable")


if __name__ == "__main__":
    unittest.main()
