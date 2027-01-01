"""Tests for video.effects.light-leak in the ffmpeg provider."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, os.path.dirname(ADAPTER))
import light_leak  # noqa: E402


def ffmpeg(*args):
    return subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


def average(pixels):
    return [sum(pixels[k::3]) / (len(pixels) // 3) for k in range(3)]


class LightLeakTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.grey = os.path.join(cls.tmp, "grey.mp4")
        ffmpeg("-f", "lavfi", "-i", "color=0x404040:s=160x90:r=25:d=2", "-f", "lavfi", "-i", "sine=d=2", "-pix_fmt", "yuv420p", cls.grey)

    def invoke(self, video=None, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.effects.light-leak@1", "settings": settings,
            "inputs": {"video": {"path": video or self.grey, "format": "mp4"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def leak(self, video=None, **settings):
        response = self.invoke(video, **settings)
        self.assertIn("result", response, response)
        return response["result"]["outputs"]["video"]

    def frames(self, path, size=(160, 90)):
        raw, one = ffmpeg("-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), size[0] * size[1] * 3
        return [raw[at:at + one] for at in range(0, len(raw), one)]

    def brightest(self, out, size=(160, 90)):
        return max(self.frames(out["path"], size), key=sum)

    def test_a_long_first_frame_does_not_extend_the_video(self):
        held = os.path.join(self.tmp, "held.mp4")
        ffmpeg("-f", "lavfi", "-i", "color=red:s=320x180:r=25:d=3",
               "-f", "lavfi", "-i", "sine=d=3", "-vf", "select='eq(n,0)+gte(t,2)'",
               "-fps_mode", "vfr", "-c:v", "libx264", held)
        out = self.leak(held)
        self.assertAlmostEqual(out["props"]["duration"], 3, delta=0.05)
        self.assertTrue(out["props"]["has_audio"])

    def test_keeps_size_length_frames_and_sound(self):
        out = self.leak()
        self.assertEqual((out["props"]["width"], out["props"]["height"], out["props"]["has_audio"]), (160, 90, True))
        self.assertAlmostEqual(out["props"]["duration"], 2, delta=0.05)
        self.assertEqual(len(self.frames(out["path"])), 50)
        sounds = [ffmpeg("-i", path, "-map", "0:a", "-c", "copy", "-f", "adts", "-") for path in (self.grey, out["path"])]
        self.assertEqual(*sounds)

    def test_light_comes_and_goes_with_the_planned_leaks(self):
        out = self.leak(strength=1, frequency=0.5, side="left")
        first = out["props"]["first_leaks"][0]
        frames = self.frames(out["path"])
        before, peak = average(frames[0]), average(frames[round((first["start"] + first["end"]) / 2 * 25)])
        for value in before:
            self.assertAlmostEqual(value, 64, delta=4)
        self.assertGreater(peak[0], before[0] + 30)
        self.assertGreater(peak[0], peak[2] + 25)       # amber is warm

    def test_light_is_strongest_at_the_chosen_side(self):
        for side in light_leak.SIDES:
            with self.subTest(side=side):
                picture = self.brightest(self.leak(side=side, strength=1, frequency=1))
                rows = [picture[y * 480:(y + 1) * 480] for y in range(90)]
                parts = {"left": b"".join(row[:120] for row in rows), "right": b"".join(row[360:] for row in rows),
                         "top": b"".join(rows[:22]), "bottom": b"".join(rows[68:])}
                self.assertEqual(max(parts, key=lambda name: average(parts[name])[0]), side)

    def test_no_strength_changes_next_to_nothing(self):
        out = self.leak(strength=0)
        log = subprocess.run([FFMPEG, "-hide_banner", "-i", out["path"], "-i", self.grey, "-lavfi", "psnr", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
        found = re.search(r"average:(\S+)", log)[1]
        self.assertTrue(found == "inf" or float(found) > 40, found)

    def test_styles_have_their_own_colours(self):
        looks = {style: average(self.brightest(self.leak(style=style, strength=1, frequency=1, side="left"))) for style in light_leak.STYLES}
        self.assertGreater(looks["blue-violet"][2], looks["blue-violet"][0])
        self.assertGreater(looks["amber"][1], looks["red-orange"][1] + 5)
        self.assertGreater(looks["red-orange"][0], looks["red-orange"][2] + 25)
        self.assertGreater(min(looks["rainbow"]), 66)

    def test_seed_repeats_and_changes_the_leaks(self):
        def digest(seed):
            with open(self.leak(seed=seed, frequency=1)["path"], "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(digest(3), digest(3))
        self.assertNotEqual(digest(3), digest(4))

    def test_even_a_very_short_video_gets_a_leak(self):
        for length in (0.2, 1, 30):
            leaks = light_leak.plan(length, 0.05, "random", 9)
            self.assertLess(leaks[0]["start"], length * 0.31)
        self.assertAlmostEqual(len(light_leak.plan(100, 0.5, "random", 9)), 50, delta=6)

    def test_softness_widens_the_edge(self):
        leaks = light_leak.plan(2, 0.5, "left", 1)
        middle = (leaks[0]["start"] + leaks[0]["end"]) / 2
        hard, soft = (light_leak.paint(leaks, middle, 48, 27, "amber", 0.5, softness) for softness in (0, 1))

        def steepest(picture):
            column = [picture[(y * 48 + 3) * 6 + 1] for y in range(27)]
            return max(abs(a - b) for a, b in zip(column, column[1:]))
        self.assertGreater(steepest(hard), 1.5 * steepest(soft))
        self.assertIsNone(light_leak.paint(leaks, 0, 48, 27, "amber", 0.5, 0.5))

    def test_upright_stretched_and_uneven_frame_times(self):
        turned = os.path.join(self.tmp, "turned.mp4")
        ffmpeg("-display_rotation", "90", "-i", self.grey, "-c", "copy", turned)
        out = self.leak(turned)
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (90, 160))
        wide = os.path.join(self.tmp, "wide.mp4")
        ffmpeg("-i", self.grey, "-vf", "setsar=2,select='not(eq(mod(n,3),1))'", "-fps_mode", "vfr", "-an", wide)
        out = self.leak(wide)
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (320, 90))
        self.assertEqual(len(self.frames(out["path"], (320, 90))), len(self.frames(wide)))

    def test_refuses_sound_and_bad_settings(self):
        tone = os.path.join(self.tmp, "tone.wav")
        ffmpeg("-f", "lavfi", "-i", "sine=d=0.3", tone)
        self.assertEqual(self.invoke(tone)["error"]["data"]["code"], "video.no-picture")
        for bad in ({"style": "green"}, {"strength": 2}, {"side": "middle"}, {"frequency": 0}):
            with self.subTest(bad=bad):
                self.assertIn("error", self.invoke(**bad))


if __name__ == "__main__":
    unittest.main()
