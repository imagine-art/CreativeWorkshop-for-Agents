"""Tests for video.composite.grid in the ffmpeg provider."""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import imageio_ffmpeg

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, os.path.dirname(ADAPTER))
import video_grid  # noqa: E402

RED, GREEN, BLUE, WHITE, BLACK = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)


def ffmpeg(*args):
    return subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


class VideoGridTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def clip(self, name, colour, seconds=0.4, size="160x90", tone=None, rate=25, look="null"):
        path = os.path.join(self.tmp, name + ".mp4")
        sound = ["-f", "lavfi", "-i", f"sine=frequency={tone}:sample_rate=48000:d={seconds}"] if tone else []
        ffmpeg("-f", "lavfi", "-i", f"color={colour}:s={size}:r={rate}:d={seconds}", *sound, "-vf", look, "-pix_fmt", "yuv420p", path)
        return path

    def invoke(self, first, *others, **settings):
        settings = {"extra_videos": ",".join(others), "cell_width": 160, **settings}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.composite.grid@1", "settings": settings,
            "inputs": {"video": {"path": first, "format": "mp4"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def grid(self, first, *others, **settings):
        response = self.invoke(first, *others, **settings)
        self.assertIn("result", response, response)
        return response["result"]["outputs"]["video"]

    def picture(self, out, time=0.0):
        width, height = out["props"]["width"], out["props"]["height"]
        raw = ffmpeg("-i", out["path"], "-ss", str(time), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        self.assertEqual(len(raw), width * height * 3)
        return lambda x, y: tuple(raw[(y * width + x) * 3:(y * width + x) * 3 + 3])

    def loudness(self, out, tone):
        """How strongly one pitch sounds, from 0 to about 1 for a full sine of the source level."""
        raw = ffmpeg("-i", out["path"], "-ac", "1", "-ar", "8000", "-f", "s16le", "-")
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)[800:2400]
        parts = [sum(v * wave(math.tau * tone * n / 8000) for n, v in enumerate(samples)) for wave in (math.sin, math.cos)]
        return math.hypot(*parts) * 2 / len(samples) / 4096

    def near(self, pixel, colour):
        self.assertLess(max(abs(a - b) for a, b in zip(pixel, colour)), 30, (pixel, colour))

    def test_four_clips_stand_in_reading_order(self):
        clips = [self.clip(name, name) for name in ("red", "lime", "blue", "white")]
        out = self.grid(*clips, gap=8)
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (328, 188))
        self.assertEqual((out["props"]["columns"], out["props"]["rows"]), (2, 2))
        at = self.picture(out)
        for x, y, colour in ((80, 45, RED), (248, 45, GREEN), (80, 143, BLUE), (248, 143, WHITE), (164, 45, BLACK), (80, 94, BLACK)):
            self.near(at(x, y), colour)

    def test_an_empty_cell_and_the_gaps_take_the_background(self):
        out = self.grid(*(self.clip(name, name) for name in ("red", "lime", "blue")), gap=10, background="#ffa000")
        at = self.picture(out)
        for x, y in ((165, 45), (250, 145), (80, 95)):
            self.near(at(x, y), (255, 160, 0))
        self.near(at(80, 145), BLUE)

    def test_shapes_and_odd_sizes(self):
        self.assertEqual(video_grid.cell_size(640, "16:9"), (640, 360))
        self.assertEqual(video_grid.cell_size(121, "9:16"), (120, 214))
        self.assertEqual(video_grid.grid(2, 3), (2, 1))
        self.assertEqual(video_grid.grid(7, 3), (3, 3))
        red, blue = self.clip("red", "red"), self.clip("blue", "blue")
        out = self.grid(red, blue, gap=7, cell_aspect="1:1")
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (328, 160))
        out = self.grid(red, blue, columns=1, gap=0, cell_aspect="4:5")
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (160, 400))

    def test_cover_crops_and_contain_shows_all(self):
        wide = self.clip("wide", "red", size="320x90", look="drawbox=0:0:40:90:blue:fill")
        at = self.picture(self.grid(wide, wide, gap=0, fit="cover"))
        self.near(at(3, 45), RED)
        at = self.picture(self.grid(wide, wide, gap=0, fit="contain", background="white"))
        self.near(at(8, 45), BLUE)
        self.near(at(80, 8), WHITE)

    def test_labels_with_different_fonts_keep_both_copies(self):
        own = os.path.join(self.tmp, "Poppins-Medium.ttf")
        fallback = os.path.join(self.tmp, "other.ttf")
        for font, data in ((own, b"bundled"), (fallback, b"fallback")):
            with open(font, "wb") as f:
                f.write(data)

        def check(text, font):
            if not text.isascii() and font == own:
                raise ValueError("missing character")

        kit = SimpleNamespace(FILES=self.tmp, _system_font=lambda: fallback, _require_font_chars=check)
        for labels in (("Model A", "Модель Б"), ("Модель Б", "Model A")):
            with tempfile.TemporaryDirectory() as folder:
                copies = [video_grid._label_font(kit, label, folder) for label in labels]
                for original, name in copies:
                    with open(original, "rb") as source, open(os.path.join(folder, name), "rb") as copy:
                        self.assertEqual(copy.read(), source.read())

    def test_labels_are_written_where_they_are_asked(self):
        red, blue = self.clip("red", "red"), self.clip("blue", "blue")
        at = self.picture(self.grid(red, blue, gap=0, labels=",Take 2: it's 50%"))
        self.assertGreater(max(min(at(x, y)) for x in range(160, 320) for y in range(70, 90)), 150)
        self.near(at(20, 80), RED)
        self.assertIn("error", self.invoke(red, blue, labels="a,b,c"))

    def test_sound_of_one_of_all_or_none(self):
        low, high = self.clip("red", "red", tone=440), self.clip("blue", "blue", tone=1000)
        for settings, wanted in (({}, (1, 0)), ({"audio_cell": 2}, (0, 1)), ({"audio": "mix"}, (0.7, 0.7))):
            with self.subTest(settings=settings):
                out = self.grid(low, high, **settings)
                for tone, level in zip((440, 1000), wanted):
                    self.assertAlmostEqual(self.loudness(out, tone), level, delta=0.15)
        self.assertFalse(self.grid(low, high, audio="none")["props"]["has_audio"])
        mute = self.clip("mute", "white")
        out = self.grid(mute, high)
        self.assertFalse(out["props"]["has_audio"])
        self.assertIn("no sound", out["props"]["warnings"][0])
        self.assertGreater(self.loudness(self.grid(mute, high, audio="mix"), 1000), 0.8)

    def test_short_clips_hold_or_loop(self):
        long = self.clip("long", "white", 1.6)
        short = self.clip("short", "red", 0.8, look="drawbox=c=blue:t=fill:enable='gte(t,0.4)'")
        held, looped = (self.grid(long, short, gap=0, short_clips=way) for way in ("hold", "loop"))
        for out in (held, looped):
            self.assertAlmostEqual(out["props"]["duration"], 1.6, delta=0.05)
            self.near(self.picture(out, 0.6)(240, 45), BLUE)
        self.near(self.picture(held, 1.0)(240, 45), BLUE)
        self.near(self.picture(looped, 1.0)(240, 45), RED)
        self.assertAlmostEqual(self.grid(long, short, length="shortest")["props"]["duration"], 0.8, delta=0.05)

    def test_frame_rates_and_upright_clips_go_together(self):
        flat = self.clip("flat", "red", size="160x90", look="drawbox=0:0:80:90:lime:fill")
        turned = os.path.join(self.tmp, "turned.mp4")
        ffmpeg("-display_rotation", "180", "-i", flat, "-c", "copy", turned)
        slow = self.clip("slow", "blue", rate=10)
        out = self.grid(flat, turned, slow, columns=3, gap=0)
        at = self.picture(out)
        for x, colour in ((40, GREEN), (120, RED), (200, RED), (280, GREEN), (400, BLUE)):
            self.near(at(x, 45), colour)
        self.assertAlmostEqual(out["props"]["duration"], 0.4, delta=0.05)

    def test_one_video_alone_is_shown_twice(self):
        out = self.grid(self.clip("red", "red"))
        self.assertEqual(out["props"]["clips"], 2)

    def test_refuses_too_many_missing_and_soundless_choices(self):
        red = self.clip("red", "red")
        self.assertEqual(self.invoke(red, *[red] * 9)["error"]["data"]["code"], "video.too-many-clips")
        self.assertEqual(self.invoke(red, os.path.join(self.tmp, "gone.mp4"))["error"]["data"]["code"], "video.missing-clip")
        self.assertIn("audio_cell", self.invoke(red, red, audio_cell=3)["error"]["message"])
        tone = os.path.join(self.tmp, "tone.wav")
        ffmpeg("-f", "lavfi", "-i", "sine=d=0.3", tone)
        self.assertEqual(self.invoke(red, tone)["error"]["data"]["code"], "video.no-picture")


if __name__ == "__main__":
    unittest.main()
