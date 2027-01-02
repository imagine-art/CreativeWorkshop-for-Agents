"""Tests for video.frames.time-slice in the ffmpeg provider."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def _make_color_progression_video(path, width=120, height=80):
    """Create a 2-second MP4: first second pure red, second second pure blue."""
    cmd = [
        FFMPEG, "-hide_banner", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=red:s={width}x{height}:d=1:r=10",
        "-f", "lavfi", "-i", f"color=c=blue:s={width}x{height}:d=1:r=10",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _read_png_rgb(path, width, height):
    cmd = [
        FFMPEG, "-hide_banner", "-v", "error",
        "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    assert len(raw) == width * height * 3
    return raw


class FeatherTests(unittest.TestCase):
    def test_wide_feather_cannot_overlap_the_next_transition(self):
        src = os.path.dirname(ADAPTER)
        sys.path.insert(0, src)
        try:
            import time_slice
        finally:
            sys.path.pop(0)

        side = 12
        frames = [bytes([v]) * (side * side * 3) for v in (0, 255, 0)]
        for compose in (time_slice._compose_vertical, time_slice._compose_horizontal):
            for reverse in (False, True):
                wide = compose(frames, side, side, 64, reverse)
                self.assertEqual(wide, compose(frames, side, side, 4, reverse))
                self.assertEqual(wide, wide[::-1])
        diagonal = time_slice._compose_diagonal(frames, side, side, 64)
        self.assertEqual(diagonal[0], 0)
        self.assertEqual(diagonal[-1], 0)
        self.assertEqual(diagonal[(side - 1) * 3], 255)


class TimeSliceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.vid = os.path.join(self.tmp, "red_to_blue.mp4")
        _make_color_progression_video(self.vid)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, settings, path=None):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "video.frames.time-slice@1",
                "settings": settings,
                "inputs": {"video": {"path": path or self.vid, "format": "mp4"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_left_to_right_and_right_to_left_color_order(self):
        ltr = self.invoke({"slices": 8, "direction": "left-to-right"})["result"]["outputs"]["image"]
        self.assertEqual((ltr["props"]["width"], ltr["props"]["height"]), (120, 80))
        raw = _read_png_rgb(ltr["path"], 120, 80)
        left = raw[(40 * 120 + 10) * 3:(40 * 120 + 10) * 3 + 3]
        right = raw[(40 * 120 + 110) * 3:(40 * 120 + 110) * 3 + 3]
        self.assertGreater(left[0], left[2] + 100)
        self.assertGreater(right[2], right[0] + 100)

        rtl = self.invoke({"slices": 8, "direction": "right-to-left"})["result"]["outputs"]["image"]
        raw_r = _read_png_rgb(rtl["path"], 120, 80)
        left_r = raw_r[(40 * 120 + 10) * 3:(40 * 120 + 10) * 3 + 3]
        right_r = raw_r[(40 * 120 + 110) * 3:(40 * 120 + 110) * 3 + 3]
        self.assertGreater(left_r[2], left_r[0] + 100)
        self.assertGreater(right_r[0], right_r[2] + 100)

    def test_top_to_bottom_diagonal_and_feather(self):
        for direction in ("top-to-bottom", "bottom-to-top", "diagonal"):
            with self.subTest(direction=direction):
                resp = self.invoke({"slices": 6, "direction": direction, "feather": 8, "max_width": 96})
                out = resp["result"]["outputs"]["image"]
                self.assertEqual(out["props"]["width"], 96)
                self.assertTrue(os.path.isfile(out["path"]))

    def test_rejects_audio_only_and_invalid_fractions(self):
        wav = os.path.join(self.tmp, "tone.wav")
        subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=0.5", wav],
                       check=True, capture_output=True)
        resp = self.invoke({}, path=wav)
        self.assertIn("error", resp)

        bad_frac = self.invoke({"start_fraction": 0.7, "end_fraction": 0.3})
        self.assertIn("error", bad_frac)


class TimeSliceShape(unittest.TestCase):
    def test_footage_with_wide_pixels_is_not_squashed(self):
        import json, os, subprocess, sys, tempfile
        from imageio_ffmpeg import get_ffmpeg_exe
        adapter = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter.py")
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "wide.mp4")
            subprocess.run([get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=10:d=1",
                            "-vf", "setsar=2", "-pix_fmt", "yuv420p", video], check=True)
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "video.frames.time-slice@1", "settings": {},
                "inputs": {"video": {"path": video}}, "output_dir": tmp}}
            reply = subprocess.run([sys.executable, "-I", "-X", "utf8", adapter], input=json.dumps(request) + "\n",
                                   capture_output=True, text=True, encoding="utf-8").stdout
            props = json.loads(reply)["result"]["outputs"]["image"]["props"]
            self.assertEqual((props["width"], props["height"]), (320, 120))


if __name__ == "__main__":
    unittest.main()
