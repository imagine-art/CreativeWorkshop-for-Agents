"""Tests for video.analyze.color-script in the ffmpeg provider."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import imageio_ffmpeg

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, os.path.dirname(ADAPTER))
import color_script  # noqa: E402


def ffmpeg(*args):
    return subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


def rgb(text):
    return tuple(int(text[n:n + 2], 16) for n in (1, 3, 5))


class ColorScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def invoke(self, video, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.analyze.color-script@1", "settings": settings,
            "inputs": {"video": {"path": video, "format": "mp4"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def script(self, video, **settings):
        response = self.invoke(video, **settings)
        self.assertIn("result", response, response)
        out = response["result"]["outputs"]["script"]
        folder = tempfile.mkdtemp(dir=self.tmp)
        with zipfile.ZipFile(out["path"]) as pack:
            self.assertEqual(sorted(pack.namelist()), ["color-script.json", "color-script.png"])
            pack.extractall(folder)
        with open(os.path.join(folder, "color-script.json"), encoding="utf-8") as f:
            report = json.load(f)
        width, height = out["props"]["width"], out["props"]["height"]
        pixels = ffmpeg("-i", os.path.join(folder, "color-script.png"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        self.assertEqual(len(pixels), width * height * 3)
        return report["blocks"], lambda x, y: tuple(pixels[(y * width + x) * 3:(y * width + x) * 3 + 3]), out

    def shots(self, *looks, name="shots.mp4"):
        """A video of plain shots: (colour, seconds) each."""
        args = [arg for colour, seconds in looks for arg in ("-f", "lavfi", "-i", f"color={colour}:s=160x90:r=25:d={seconds}")]
        ffmpeg(*args, "-filter_complex", f"concat=n={len(looks)}", "-pix_fmt", "yuv420p", self.path(name))
        return self.path(name)

    def near(self, pixel, colour):
        self.assertLess(max(abs(a - b) for a, b in zip(pixel, colour)), 12, (pixel, colour))

    def test_blocks_follow_the_shots_and_their_lengths(self):
        blocks, at, out = self.script(self.shots(("red", 1), ("blue", 3)), width=800, height=100, labels=False)
        self.assertEqual([(b["start"], b["end"]) for b in blocks], [(0, 1), (1, 4)])
        self.near(rgb(blocks[0]["colors"][0]["hex"]), (255, 0, 0))
        self.near(rgb(blocks[1]["colors"][0]["hex"]), (0, 0, 255))
        for x, colour in ((2, (255, 0, 0)), (197, (255, 0, 0)), (203, (0, 0, 255)), (797, (0, 0, 255))):
            self.near(at(x, 50), colour)
        self.assertEqual(at(200, 50), color_script.LINE)
        self.assertEqual(out["props"]["blocks"], 2)

    def test_shares_match_the_picture(self):
        video = self.path("split.mp4")
        ffmpeg("-f", "lavfi", "-i", "color=white:s=160x80:r=25:d=1", "-vf", "drawbox=0:0:40:80:0x202020:fill", "-pix_fmt", "yuv420p", video)
        blocks, at, _ = self.script(video, colors_per_shot=2, height=100, labels=False)
        shares = [c["share"] for c in blocks[0]["colors"]]
        self.assertAlmostEqual(sum(shares), 1, delta=0.01)
        self.assertAlmostEqual(shares[0], 0.75, delta=0.03)
        self.near(at(400, 65), (255, 255, 255))       # light on top, for three quarters of the height
        self.near(at(400, 85), (32, 32, 32))

    def test_a_plain_shot_has_one_colour(self):
        blocks, _, _ = self.script(self.shots(("0x408060", 1)), colors_per_shot=6)
        self.assertEqual(len(blocks[0]["colors"]), 1)
        self.assertEqual(blocks[0]["colors"][0]["share"], 1)

    def test_brightness_saturation_and_warmth(self):
        dark, light, warm, cold = self.script(self.shots(("0x202020", 1), ("0xe0e0e0", 1), ("0xe08030", 1), ("0x3080e0", 1)))[0]
        self.assertLess(dark["brightness"], light["brightness"] - 0.5)
        self.assertLess(light["saturation"], 0.05)
        self.assertGreater(warm["saturation"], 0.6)
        self.assertGreater(warm["warmth"], 0.5)
        self.assertLess(cold["warmth"], -0.5)

    def test_interval_makes_equal_blocks(self):
        blocks, _, _ = self.script(self.shots(("red", 1), ("blue", 1.5)), by="interval", interval=0.5)
        self.assertEqual([b["start"] for b in blocks], [0, 0.5, 1, 1.5, 2])
        self.assertEqual([rgb(b["colors"][0]["hex"])[0] > 128 for b in blocks], [True, True, False, False, False])

    def test_a_very_short_shot_keeps_its_own_colour(self):
        blocks, _, _ = self.script(self.shots(("red", 1), ("lime", 0.04), ("blue", 1)))
        self.assertEqual(len(blocks), 3)
        self.near(rgb(blocks[1]["colors"][0]["hex"]), (0, 255, 0))

    def test_labels_toggle(self):
        video = self.shots(("red", 1), ("blue", 1))
        _, at, _ = self.script(video, height=100)
        self.assertGreater(max(max(at(x, y)) for x in range(60) for y in range(82, 100)), 150)
        self.assertEqual(at(400, 95), color_script.PAPER)
        self.near(self.script(video, height=100, labels=False)[1](400, 95), (255, 0, 0))

    def test_every_block_keeps_a_pixel(self):
        self.assertEqual(color_script.edges([0, 0.001, 0.002, 10], 100), [0, 1, 2, 100])
        self.assertEqual(color_script.edges([0, 9.998, 9.999, 10], 100), [0, 98, 99, 100])

    def test_same_video_same_result(self):
        video = self.path("test.mp4")
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=1", "-pix_fmt", "yuv420p", video)
        digests = set()
        for _ in range(2):
            with open(self.script(video)[2]["path"], "rb") as f:
                digests.add(hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(len(digests), 1)

    def test_refuses_sound_and_too_many_blocks(self):
        ffmpeg("-f", "lavfi", "-i", "sine=d=0.5", self.path("tone.wav"))
        self.assertEqual(self.invoke(self.path("tone.wav"))["error"]["data"]["code"], "video.no-picture")
        long = self.shots(("red", 30))
        self.assertEqual(self.invoke(long, by="interval", interval=0.1, width=480)["error"]["data"]["code"], "video.too-many-blocks")
        self.assertIn("colors_per_shot", self.invoke(long, colors_per_shot=7)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
