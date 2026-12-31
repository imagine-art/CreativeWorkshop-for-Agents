"""Tests for video.effects.pixel-sort in the ffmpeg provider."""
import colorsys
import hashlib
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
sys.path.insert(0, os.path.dirname(ADAPTER))
import pixel_sort  # noqa: E402

WIDTH, HEIGHT = 160, 96


def ffmpeg(*args):
    return subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


def grey_frame(rows):
    """Rows of brightness as the frame that the decoder gives."""
    return b"".join(bytes([v, v, v, v]) for row in rows for v in row)


class SortTests(unittest.TestCase):
    def run_rows(self, rows, low=50, high=200, reverse=False, lines=None):
        width, height = len(rows[0]), len(rows)
        out = pixel_sort.sort_picture(grey_frame(rows), width, height, range(height) if lines is None else lines, low, high, reverse)
        return [list(out[y * width * 4:(y + 1) * width * 4:4]) for y in range(height)]

    def test_sorts_only_inside_the_limits(self):
        self.assertEqual(self.run_rows([[10, 90, 70, 80, 250, 199, 60, 50, 0, 90]]), [[10, 70, 80, 90, 250, 50, 60, 199, 0, 90]])

    def test_reverse_and_the_limits_themselves(self):
        self.assertEqual(self.run_rows([[50, 200, 100, 201, 49]], reverse=True), [[200, 100, 50, 201, 49]])

    def test_runs_end_with_the_row(self):
        self.assertEqual(self.run_rows([[90, 80, 70], [65, 64, 63]]), [[70, 80, 90], [63, 64, 65]])

    def test_only_chosen_rows_change(self):
        self.assertEqual(self.run_rows([[90, 80], [90, 80]], lines=[1]), [[90, 80], [80, 90]])
        self.assertEqual(len(pixel_sort.lines_to_sort(200, 0.25)), 50)
        self.assertEqual(pixel_sort.lines_to_sort(200, 0.25), pixel_sort.lines_to_sort(200, 0.25))
        self.assertEqual((pixel_sort.lines_to_sort(9, 0), pixel_sort.lines_to_sort(9, 1)), ([], list(range(9))))

    def test_colours_travel_with_their_key(self):
        # the key says 3, 1, 2, and the brightness plane below leaves out the last pixel
        frame = bytes([1, 2, 3, 30, 4, 5, 6, 10, 7, 8, 9, 20]) + bytes([0, 0, 0, 100, 0, 0, 0, 100, 0, 0, 0, 255])
        out = pixel_sort.sort_picture(frame, 3, 1, [0], 50, 200, False)
        self.assertEqual(out, bytes([4, 5, 6, 10, 1, 2, 3, 30, 7, 8, 9, 20]))

    def test_flow_moves_the_limits_and_stable_does_not(self):
        self.assertEqual(pixel_sort.limits(0.2, 0.8, "stable", 1), (51, 204))
        self.assertEqual(pixel_sort.limits(0.2, 0.8, "flow", 0), (51, 204))
        self.assertGreater(pixel_sort.limits(0.2, 0.8, "flow", 1)[0], 90)
        self.assertEqual(pixel_sort.limits(0, 1, "flow", 3)[0], 0)


class PixelSortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.video = os.path.join(cls.tmp, "test.mp4")
        # stripes of many colours across, a black band and a white band
        look = "geq=r='128+90*sin(X/5+Y/9)':g='128+90*sin(X/7-Y/5)':b='128+90*sin(X/3+Y/4)',drawbox=0:0:160:16:black:fill,drawbox=0:80:160:16:white:fill"
        ffmpeg("-f", "lavfi", "-i", f"nullsrc=s={WIDTH}x{HEIGHT}:r=25:d=0.32,format=gbrp,{look}", "-f", "lavfi", "-i", "sine=d=0.32",
               "-pix_fmt", "yuv420p", "-crf", "6", cls.video)

    def invoke(self, video=None, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.effects.pixel-sort@1", "settings": settings,
            "inputs": {"video": {"path": video or self.video, "format": "mp4"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def sort(self, video=None, **settings):
        response = self.invoke(video, **settings)
        self.assertIn("result", response, response)
        return response["result"]["outputs"]["video"]

    def picture(self, path, width=WIDTH, frame=0):
        raw = ffmpeg("-i", path, "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        return lambda x, y: tuple(raw[(y * width + x) * 3:(y * width + x) * 3 + 3])

    def light(self, colour):
        return 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2]

    def test_columns_run_from_dark_to_bright(self):
        at = self.picture(self.sort(low=0.05, high=0.95)["path"])
        for x in range(5, 160, 17):
            levels = [self.light(at(x, y)) for y in range(20, 78, 6)]
            self.assertTrue(all(b > a - 12 for a, b in zip(levels, levels[1:])), levels)
            self.assertGreater(levels[-1], levels[0] + 40)
            self.assertLess(self.light(at(x, 6)), 12)        # the bands lie outside the limits
            self.assertGreater(self.light(at(x, 90)), 240)

    def test_rows_and_reverse(self):
        at = self.picture(self.sort(direction="horizontal", low=0.05, high=0.95, reverse=True)["path"])
        for y in range(22, 76, 9):
            levels = [self.light(at(x, y)) for x in range(4, 158, 16)]
            self.assertTrue(all(b < a + 12 for a, b in zip(levels, levels[1:])), levels)
            self.assertGreater(levels[0], levels[-1] + 40)

    def test_hue_and_saturation_make_other_orders(self):
        at = self.picture(self.sort(direction="horizontal", sort_by="hue", low=0.05, high=0.95)["path"])
        hues = [colorsys.rgb_to_hsv(*(v / 255 for v in at(x, 50)))[0] for x in range(4, 158, 16)]
        self.assertGreater(sum(b > a - 0.03 for a, b in zip(hues, hues[1:])), 7, hues)
        at = self.picture(self.sort(direction="horizontal", sort_by="saturation", low=0.05, high=0.95)["path"])
        vivid = [colorsys.rgb_to_hsv(*(v / 255 for v in at(x, 50)))[1] for x in range(4, 158, 16)]
        self.assertGreater(vivid[-1], vivid[0] + 0.2)

    def test_nothing_sorted_leaves_the_picture_alone(self):
        before, after = self.picture(self.video), self.picture(self.sort(amount=0)["path"])
        apart = [abs(a - b) for x in range(2, 160, 7) for y in range(2, 96, 7) for a, b in zip(before(x, y), after(x, y))]
        self.assertLess(sum(apart) / len(apart), 5)

    def test_flow_changes_a_still_picture_over_time(self):
        def moved(motion):
            path = self.sort(motion=motion, direction="horizontal", low=0.4, high=0.6)["path"]
            first, last = self.picture(path), self.picture(path, frame=7)
            apart = [abs(self.light(first(x, y)) - self.light(last(x, y))) for x in range(2, 160, 5) for y in range(18, 78, 5)]
            return sum(apart) / len(apart)
        self.assertGreater(moved("flow"), 3 * moved("stable") + 2)

    def test_keeps_size_length_and_sound(self):
        out = self.sort()
        self.assertEqual([out["props"][name] for name in ("width", "height", "has_audio", "frames")], [WIDTH, HEIGHT, True, 8])
        self.assertAlmostEqual(out["props"]["duration"], 0.32, delta=0.05)
        sounds = [ffmpeg("-i", path, "-map", "0:a", "-c", "copy", "-f", "adts", "-") for path in (self.video, out["path"])]
        self.assertEqual(*sounds)

    def test_stretched_and_upright_video(self):
        wide, turned = os.path.join(self.tmp, "wide.mp4"), os.path.join(self.tmp, "turned.mp4")
        ffmpeg("-i", self.video, "-vf", "setsar=2", "-an", wide)
        self.assertEqual([self.sort(wide)["props"][side] for side in ("width", "height")], [320, 96])
        ffmpeg("-display_rotation", "90", "-i", self.video, "-c", "copy", turned)
        out = self.sort(turned, amount=0)
        self.assertEqual([out["props"][side] for side in ("width", "height")], [96, 160])
        before, after = self.picture(turned, 96), self.picture(out["path"], 96)
        self.assertLess(max(abs(a - b) for y in range(5, 155, 13) for a, b in zip(before(8, y), after(8, y))), 40)

    def test_same_settings_same_file(self):
        digests = set()
        for _ in range(2):
            with open(self.sort(amount=0.5)["path"], "rb") as f:
                digests.add(hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(len(digests), 1)

    def test_refusals(self):
        tone, large = os.path.join(self.tmp, "tone.wav"), os.path.join(self.tmp, "large.mp4")
        ffmpeg("-f", "lavfi", "-i", "sine=d=0.3", tone)
        ffmpeg("-f", "lavfi", "-i", "color=red:s=4200x64:r=5:d=0.2", "-pix_fmt", "yuv420p", large)
        self.assertEqual(self.invoke(tone)["error"]["data"]["code"], "video.no-picture")
        self.assertEqual(self.invoke(large)["error"]["data"]["code"], "video.picture-too-large")
        for bad in ({"low": 0.8, "high": 0.3}, {"sort_by": "size"}, {"direction": "up"}, {"amount": 2}):
            with self.subTest(bad=bad):
                self.assertIn("error", self.invoke(**bad))


if __name__ == "__main__":
    unittest.main()
