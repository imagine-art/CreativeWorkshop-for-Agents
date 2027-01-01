"""Tests for video.composite.timecode in the ffmpeg provider."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

import imageio_ffmpeg

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, os.path.dirname(ADAPTER))
import timecode_burn as tc  # noqa: E402

SIZE = (320, 180)


def ffmpeg(*args):
    return subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


class CountTests(unittest.TestCase):
    def test_counts_every_frame_at_25(self):
        self.assertEqual([tc.to_timecode(n, 25, False) for n in (0, 24, 25, 1500, 90000)],
                         ["00:00:00:00", "00:00:00:24", "00:00:01:00", "00:01:00:00", "01:00:00:00"])
        self.assertEqual(tc.to_timecode(86400 * 25 + 3, 25, False), "00:00:00:03")

    def test_drop_frame_leaves_out_two_numbers_a_minute_but_not_every_tenth(self):
        self.assertEqual([tc.to_timecode(n, 30, True) for n in (1799, 1800, 3597, 3598, 17981, 17982, 17983)],
                         ["00:00:59;29", "00:01:00;02", "00:01:59;29", "00:02:00;02", "00:09:59;29", "00:10:00;00", "00:10:00;01"])
        self.assertEqual(tc.to_timecode(107892, 30, True), "01:00:00;00")       # an hour of 29.97 takes an hour
        self.assertEqual([tc.to_timecode(n, 60, True) for n in (3599, 3600)], ["00:00:59;59", "00:01:00;04"])

    def test_reading_a_timecode_undoes_writing_it(self):
        for base, drop in ((25, False), (30, True), (60, True), (24, False)):
            for count in (0, 1, 1799, 1800, 17981, 17982, 107892, 999999):
                self.assertEqual(tc.read_start(tc.to_timecode(count, base, drop), base, drop), (count, drop))

    def test_refuses_numbers_that_do_not_exist(self):
        for text, drop in (("00:00:00:25", False), ("1:2:3", False), ("24:00:00:00", False), ("00:01:00;01", True), ("00:60:00:00", False)):
            with self.subTest(text=text), self.assertRaises(ValueError):
                tc.read_start(text, 25 if not drop else 30, drop)

    def test_names_the_rate_a_file_means(self):
        self.assertEqual(tc.exact_rate(Fraction(2997, 100)), Fraction(30000, 1001))
        self.assertEqual(tc.exact_rate(Fraction(24000, 1001)), Fraction(24000, 1001))
        self.assertEqual(tc.exact_rate(Fraction(25)), 25)
        self.assertEqual(tc.exact_rate(Fraction(15)), 15)


class TimecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.grey = cls.plain("grey", 25, 0.4)

    @classmethod
    def plain(cls, name, rate, seconds, size=SIZE, extra=()):
        path = os.path.join(cls.tmp, name + ".mp4")
        ffmpeg("-f", "lavfi", "-i", f"color=0x606060:s={size[0]}x{size[1]}:r={rate}:d={seconds}", "-f", "lavfi", "-i", f"sine=d={seconds}",
               *extra, "-pix_fmt", "yuv420p", path)
        return path

    def invoke(self, video=None, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.composite.timecode@1", "settings": settings,
            "inputs": {"video": {"path": video or self.grey, "format": "mp4"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def burn(self, video=None, frame=SIZE, **settings):
        """The result, and every frame of it as grey pixels."""
        response = self.invoke(video, **settings)
        self.assertIn("result", response, response)
        out = response["result"]["outputs"]["video"]
        self.assertEqual((out["props"]["width"], out["props"]["height"]), frame)
        raw, one = ffmpeg("-i", out["path"], "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"), frame[0] * frame[1]
        return out, [raw[at:at + one] for at in range(0, len(raw), one)]

    def differ(self, a, b):
        """How many pixels clearly differ between two pictures."""
        return sum(abs(x - y) > 60 for x, y in zip(a, b))

    def test_high_rates_have_room_for_every_frame_number(self):
        video = self.plain("fast", 120, 1)
        out, frames = self.burn(video)
        self.assertEqual(len(frames), 120)
        self.assertEqual(tc.read_start(out["props"]["last_timecode"], 120, False), (119, False))
        self.assertEqual(len(tc.digits("n", 120)[-1]), 3)
        self.assertEqual(out["props"]["first_timecode"], "00:00:00:000")
        self.assertEqual(tc.to_timecode(120, 120, False), "00:00:01:000")

    def test_timecode_moves_with_every_frame(self):
        out, frames = self.burn(start="00:00:01:20", box=False)
        self.assertEqual((out["props"]["first_timecode"], out["props"]["last_timecode"]), ("00:00:01:20", "00:00:02:04"))
        self.assertEqual(len(frames), 10)
        for before, after in zip(frames, frames[1:]):
            self.assertGreater(self.differ(before, after), 3)
        # frame 7 says what the first frame says when the video starts there
        for n, text in ((3, "00:00:01:23"), (7, "00:00:02:02")):
            same = self.burn(start=text, box=False)[1][0]
            self.assertLess(self.differ(frames[n], same), 4, text)
            self.assertGreater(self.differ(frames[n - 1], same), 3, text)

    def test_drop_frame_is_burned_the_way_it_is_counted(self):
        video = self.plain("ntsc", "30000/1001", 0.2)
        out, frames = self.burn(video, start="00:00:59;28")
        self.assertTrue(out["props"]["drop_frame"])
        self.assertEqual(out["props"]["last_timecode"], "00:01:00;05")
        same = self.burn(video, start="00:01:00;02", drop_frame=True)[1][0]
        self.assertLess(self.differ(frames[2], same), 4)
        ten = self.burn(video, start="00:09:59;29")[1]
        self.assertLess(self.differ(ten[1], self.burn(video, start="00:10:00;00")[1][0]), 4)

    def test_uneven_frame_times_keep_the_right_number(self):
        video = os.path.join(self.tmp, "uneven.mp4")
        ffmpeg("-i", self.grey, "-vf", "select='not(between(n,2,5))'", "-fps_mode", "vfr", "-an", "-video_track_timescale", "12800", video)
        frames = self.burn(video)[1]
        self.assertLess(self.differ(frames[2], self.burn()[1][6]), 4)

    def test_each_corner(self):
        clean = bytes([96]) * (SIZE[0] * SIZE[1])
        for position in tc.CORNERS:
            with self.subTest(position=position):
                picture = self.burn(position=position)[1][0]
                spots = [n for n, (a, b) in enumerate(zip(picture, clean)) if abs(a - b) > 25]
                x, y = sum(n % 320 for n in spots) / len(spots), sum(n // 320 for n in spots) / len(spots)
                self.assertEqual((y < 90, x < 160), (position.startswith("top"), position.endswith("left")))
                self.assertGreaterEqual(min(n // 320 for n in spots), 8)
                self.assertLess(max(n % 320 for n in spots), 306)

    def test_name_and_frame_number_make_the_block_taller(self):
        def height(**settings):
            picture = self.burn(**settings)[1][0]
            return sum(picture[y * 320 + 18] < 70 for y in range(180))
        plain = height()
        self.assertGreater(height(label="Scene 4: it's 50%"), plain + 3)
        self.assertGreater(height(show_frames=True), plain + 3)
        frames = self.burn(show_frames=True, start="10:00:00:00")[1]
        self.assertGreater(self.differ(frames[0], frames[1]), 6)

    def test_guides_stand_at_ninety_and_eighty_percent(self):
        picture = self.burn(guides="both", size=0.02)[1][0]
        row, column = picture[70 * 320:71 * 320], picture[100::320]
        for x in (16, 303, 32, 287):
            self.assertGreater(max(row[x - 1:x + 2]), 130, x)
        for y in (9, 170, 18, 161):
            self.assertGreater(max(column[y - 1:y + 2]), 130, y)
        self.assertGreater(picture[90 * 320 + 160], 150)
        self.assertLess(max(self.burn(guides="none", size=0.02)[1][0][70 * 320:71 * 320]), 110)

    def test_large_text_shrinks_to_fit(self):
        upright = self.plain("upright", 25, 0.08, (90, 160))
        picture = self.burn(upright, (90, 160), size=0.2, box=False)[1][0]
        lit = [n % 90 for n, v in enumerate(picture) if v > 170]
        self.assertTrue(4 <= min(lit) and max(lit) <= 86, (min(lit), max(lit)))

    def test_sound_is_copied_and_turned_video_stays_upright(self):
        out, frames = self.burn()
        sounds = [ffmpeg("-i", path, "-map", "0:a", "-c", "copy", "-f", "adts", "-") for path in (self.grey, out["path"])]
        self.assertEqual(*sounds)
        turned = os.path.join(self.tmp, "turned.mp4")
        ffmpeg("-display_rotation", "90", "-i", self.grey, "-c", "copy", turned)
        self.assertEqual(len(self.burn(turned, (180, 320))[1]), len(frames))

    def test_refusals(self):
        self.assertEqual(self.invoke(drop_frame=True)["error"]["data"]["code"], "video.no-drop-frame")
        for bad in ({"start": "00:00:00:25"}, {"size": 0.5}, {"position": "middle"}, {"color": "white:x=1"}, {"guides": "all"}):
            with self.subTest(bad=bad):
                self.assertIn("error", self.invoke(**bad))
        tone = os.path.join(self.tmp, "tone.wav")
        ffmpeg("-f", "lavfi", "-i", "sine=d=0.3", tone)
        self.assertEqual(self.invoke(tone)["error"]["data"]["code"], "video.no-picture")


if __name__ == "__main__":
    unittest.main()
