"""Tests for video.effects.kaleidoscope in the ffmpeg provider."""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
WIDTH, HEIGHT = 240, 160


def ffmpeg(*args):
    return subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


class KaleidoscopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.still = os.path.join(cls.tmp, "still.mp4")       # one soft picture without any symmetry, held for ten frames
        look = "geq=r='128+100*sin(X/23+Y/61)':g='128+100*sin(X/47-Y/19)':b='X*255/240'"
        ffmpeg("-f", "lavfi", "-i", f"nullsrc=s={WIDTH}x{HEIGHT}:r=25:d=0.4,format=gbrp,{look}", "-f", "lavfi", "-i", "sine=d=0.4",
               "-pix_fmt", "yuv420p", "-crf", "8", cls.still)

    def invoke(self, video=None, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.effects.kaleidoscope@1", "settings": settings,
            "inputs": {"video": {"path": video or self.still, "format": "mp4"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def look(self, video=None, **settings):
        response = self.invoke(video, **settings)
        self.assertIn("result", response, response)
        return response["result"]["outputs"]["video"]

    def frames(self, path, size=(WIDTH, HEIGHT)):
        """Every frame as a function that gives the colour at a place."""
        raw, one = ffmpeg("-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), size[0] * size[1] * 3
        return [lambda x, y, at=at: tuple(raw[at + (y * size[0] + x) * 3:at + (y * size[0] + x) * 3 + 3]) for at in range(0, len(raw), one)]

    def distance(self, pairs):
        """The average difference between pairs of colours."""
        pairs = list(pairs)
        return sum(abs(a - b) for one, other in pairs for a, b in zip(one, other)) / len(pairs) / 3

    def places(self, step=7):
        return [(x, y) for x in range(4, WIDTH // 2 - 2, step) for y in range(4, HEIGHT // 2 - 2, step)]

    def test_mirrors_show_one_side_twice(self):
        source = self.frames(self.still)[0]
        for mode, kept, twin in (("mirror-left", lambda x, y: (x, y), lambda x, y: (WIDTH - 1 - x, y)),
                                 ("mirror-right", lambda x, y: (WIDTH - 1 - x, y), lambda x, y: (x, y)),
                                 ("mirror-top", lambda x, y: (x, y), lambda x, y: (x, HEIGHT - 1 - y)),
                                 ("mirror-bottom", lambda x, y: (x, HEIGHT - 1 - y), lambda x, y: (x, y))):
            with self.subTest(mode=mode):
                at = self.frames(self.look(mode=mode)["path"])[0]
                self.assertLess(self.distance((at(*kept(x, y)), source(*kept(x, y))) for x, y in self.places()), 4)
                self.assertLess(self.distance((at(*kept(x, y)), at(*twin(x, y))) for x, y in self.places()), 3)
                self.assertGreater(self.distance((source(*kept(x, y)), source(*twin(x, y))) for x, y in self.places()), 20)

    def test_quad_is_the_same_in_four_corners(self):
        source, at = self.frames(self.still)[0], self.frames(self.look(mode="quad")["path"])[0]
        for turn in (lambda x, y: (WIDTH - 1 - x, y), lambda x, y: (x, HEIGHT - 1 - y), lambda x, y: (WIDTH - 1 - x, HEIGHT - 1 - y)):
            self.assertLess(self.distance((at(*turn(x, y)), source(x, y)) for x, y in self.places()), 4)

    def test_diagonal_swaps_across_the_centre(self):
        at = self.frames(self.look(mode="diagonal")["path"])[0]
        near = [(a, b) for a in range(-70, 70, 9) for b in range(-70, 70, 9)]
        self.assertLess(self.distance((at(120 + a, 80 + b), at(120 + b, 80 + a)) for a, b in near), 4)

    def ring(self, at, turn, centre=(WIDTH / 2, HEIGHT / 2)):
        """Pairs of places that are `turn` apart on circles around the centre."""
        for radius in (20, 35, 50, 70):
            for step in range(24):
                here = math.tau * step / 24 + 0.05
                yield tuple(at(round(centre[0] - 0.5 + radius * math.cos(a)), round(centre[1] - 0.5 + radius * math.sin(a))) for a in (here, here + turn))

    def test_kaleidoscope_repeats_for_every_number_of_segments(self):
        for segments in (3, 5, 8, 12):
            with self.subTest(segments=segments):
                at = self.frames(self.look(segments=segments)["path"])[0]
                self.assertLess(self.distance(self.ring(at, math.tau / segments)), 9)
        at = self.frames(self.look(segments=3)["path"])[0]
        self.assertGreater(self.distance(self.ring(at, math.tau / 6)), 15)

    def test_kaleidoscope_shows_the_slice_right_of_the_centre(self):
        source = self.frames(self.still)[0]
        at = self.frames(self.look(segments=8)["path"])[0]
        self.assertLess(self.distance((at(120 + r, 80), source(120 + r, 80)) for r in range(8, 110, 6)), 8)
        self.assertLess(self.distance((at(120, 80 - r), source(120 + r, 80)) for r in range(8, 75, 6)), 8)

    def test_angle_brings_in_another_part(self):
        source = self.frames(self.still)[0]
        at = self.frames(self.look(segments=8, angle=90)["path"])[0]
        self.assertLess(self.distance((at(120 + r, 80), source(120, 80 - r)) for r in range(8, 75, 6)), 8)

    def test_spin_moves_and_starts_at_the_angle(self):
        still = self.frames(self.look(segments=6, angle=30)["path"])
        spun = self.frames(self.look(segments=6, angle=30, spin=300)["path"])
        self.assertEqual(len(spun), len(still))
        everywhere = [(x, y) for x in range(5, WIDTH, 9) for y in range(5, HEIGHT, 9)]
        self.assertLess(self.distance((still[0](x, y), spun[0](x, y)) for x, y in everywhere), 6)
        self.assertGreater(self.distance((spun[0](x, y), spun[8](x, y)) for x, y in everywhere), 12)
        self.assertLess(self.distance((still[0](x, y), still[8](x, y)) for x, y in everywhere), 4)
        # after 0.2 s at 300 degrees per second it has turned 60
        turned = self.frames(self.look(segments=6, angle=90)["path"])[0]
        self.assertLess(self.distance((turned(x, y), spun[5](x, y)) for x, y in everywhere), 7)

    def test_centre_moves_the_mirror_and_never_leaves_a_hole(self):
        at = self.frames(self.look(mode="mirror-left", center_x=0.25)["path"])[0]
        self.assertLess(self.distance((at(x, y), at(119 - x, y)) for x in range(4, 56, 5) for y in range(4, 150, 11)), 3)
        bright = os.path.join(self.tmp, "bright.mp4")
        ffmpeg("-f", "lavfi", "-i", f"color=0xe0e0e0:s={WIDTH}x{HEIGHT}:r=25:d=0.2", "-pix_fmt", "yuv420p", bright)
        for settings in ({"center_x": 0, "center_y": 1}, {"center_x": 1, "center_y": 0, "spin": 200, "angle": 20}):
            with self.subTest(settings=settings):
                at = self.frames(self.look(bright, **settings)["path"])[-1]
                self.assertGreater(min(min(at(x, y)) for x in range(0, WIDTH, 5) for y in range(0, HEIGHT, 5)), 200)

    def test_a_long_first_frame_does_not_extend_the_video(self):
        held = os.path.join(self.tmp, "held.mp4")
        ffmpeg("-f", "lavfi", "-i", "color=red:s=320x180:r=25:d=3",
               "-f", "lavfi", "-i", "sine=d=3", "-vf", "select='eq(n,0)+gte(t,2)'",
               "-fps_mode", "vfr", "-c:v", "libx264", held)
        out = self.look(held)
        self.assertAlmostEqual(out["props"]["duration"], 3, delta=0.05)
        self.assertTrue(out["props"]["has_audio"])

    def test_keeps_size_length_and_sound(self):
        out = self.look()
        self.assertEqual((out["props"]["width"], out["props"]["height"], out["props"]["has_audio"]), (WIDTH, HEIGHT, True))
        self.assertAlmostEqual(out["props"]["duration"], 0.4, delta=0.05)
        sounds = [ffmpeg("-i", path, "-map", "0:a", "-c", "copy", "-f", "adts", "-") for path in (self.still, out["path"])]
        self.assertEqual(*sounds)

    def test_stretched_and_upright_video(self):
        wide, turned = os.path.join(self.tmp, "wide.mp4"), os.path.join(self.tmp, "turned.mp4")
        ffmpeg("-i", self.still, "-vf", "scale=120:160,setsar=2", "-an", wide)
        out = self.look(wide, segments=4)
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (WIDTH, HEIGHT))
        self.assertLess(self.distance(self.ring(self.frames(out["path"])[0], math.tau / 4)), 9)
        ffmpeg("-display_rotation", "90", "-i", self.still, "-c", "copy", turned)
        out = self.look(turned)
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (HEIGHT, WIDTH))

    def test_same_settings_same_file(self):
        digests = set()
        for _ in range(2):
            with open(self.look(spin=90)["path"], "rb") as f:
                digests.add(hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(len(digests), 1)

    def test_refusals(self):
        tone = os.path.join(self.tmp, "tone.wav")
        ffmpeg("-f", "lavfi", "-i", "sine=d=0.3", tone)
        self.assertEqual(self.invoke(tone)["error"]["data"]["code"], "video.no-picture")
        for bad in ({"mode": "star"}, {"segments": 1}, {"center_x": 2}, {"spin": 500}):
            with self.subTest(bad=bad):
                self.assertIn("error", self.invoke(**bad))


if __name__ == "__main__":
    unittest.main()
