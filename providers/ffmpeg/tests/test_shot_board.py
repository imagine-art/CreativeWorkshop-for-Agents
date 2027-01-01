"""Tests for video.frames.shot-board in the ffmpeg provider."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
SCENES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "video", "scenes.mp4")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, os.path.dirname(ADAPTER))
import shot_board  # noqa: E402


def ffmpeg(*args):
    return subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


class ShotBoardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def invoke(self, video, capability="video.frames.shot-board", **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": f"{capability}@1", "settings": settings,
            "inputs": {"video": {"path": video, "format": "mp4"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def board(self, video, **settings):
        response = self.invoke(video, **settings)
        self.assertIn("result", response, response)
        out = response["result"]["outputs"]["archive"]
        with zipfile.ZipFile(out["path"]) as pack:
            self.assertEqual(sorted(pack.namelist()), ["shot-board.png", "shots.json"])
            folder = tempfile.mkdtemp(dir=self.tmp)
            pack.extractall(folder)
        with open(os.path.join(folder, "shots.json"), encoding="utf-8") as f:
            report = json.load(f)
        width, height = out["props"]["sheet_width"], out["props"]["sheet_height"]
        pixels = ffmpeg("-i", os.path.join(folder, "shot-board.png"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        self.assertEqual(len(pixels), width * height * 3)
        return report, (width, lambda x, y: tuple(pixels[(y * width + x) * 3:(y * width + x) * 3 + 3]), pixels), out["props"]

    def colours(self, *looks, size="160x90", extra=()):
        """A video of plain shots: (colour, seconds) each."""
        path = self.path("colours.mp4")
        args = [arg for colour, seconds in looks for arg in ("-f", "lavfi", "-i", f"color={colour}:s={size}:r=25:d={seconds}")]
        ffmpeg(*args, "-filter_complex", f"concat=n={len(looks)}", *extra, "-pix_fmt", "yuv420p", path)
        return path

    def near(self, pixel, colour):
        self.assertLess(max(abs(a - b) for a, b in zip(pixel, colour)), 40, (pixel, colour))

    def test_finds_the_same_shots_as_scene_detection(self):
        cuts = self.invoke(SCENES, "video.analyze.detect-scenes", threshold=10)["result"]["outputs"]["cuts"]["props"]["count"]
        report, _, props = self.board(SCENES, min_shot=0)
        self.assertGreater(cuts, 0)
        self.assertEqual((report["shots_found"], props["shots"]), (cuts + 1, cuts + 1))

    def test_each_shot_stands_in_its_own_place_with_its_times(self):
        video = self.colours(("red", 1), ("lime", 0.8), ("blue", 1.2))
        report, (_, at, _), props = self.board(video, columns=2, tile_width=200)
        self.assertEqual([s["start"] for s in report["shots"]], [0, 1, 1.8])
        self.assertEqual([s["duration"] for s in report["shots"]], [1, 0.8, 1.2])
        self.assertEqual(report["shots"][2]["timecode"], "00:00:01.80")
        for shot in report["shots"]:
            self.assertTrue(shot["start"] < shot["frame_time"] < shot["end"] <= report["duration"])
        self.assertEqual(props["sheet_width"], 10 + 2 * 210)
        below = props["sheet_height"] - 60
        self.near(at(100, 60), (255, 0, 0))
        self.near(at(320, 60), (0, 255, 0))
        self.near(at(100, below - 30), (0, 0, 255))
        self.near(at(320, below - 30), shot_board.PAPER)

    def test_labels_are_drawn_and_can_be_left_out(self):
        video = self.colours(("red", 1), ("blue", 1))
        _, (width, _, pixels), props = self.board(video, tile_width=200)
        band = pixels[(10 + 113) * width * 3:]
        self.assertGreater(max(band), 220)
        _, (_, _, plain), bare = self.board(video, tile_width=200, labels=False)
        self.assertLess(bare["sheet_height"], props["sheet_height"])
        self.assertLess(max(plain[(10 + 114) * bare["sheet_width"] * 3:]), 40)

    def test_takes_a_sharp_frame_and_not_a_blurred_one(self):
        # sharp for one third of the shot only, blurred before and after
        video = self.path("focus.mp4")
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=3", "-vf", "gblur=sigma=12:enable='not(between(t,1.3,1.9))'",
               "-pix_fmt", "yuv420p", video)
        report, _, _ = self.board(video, threshold=60, sample_per_shot=9)
        self.assertEqual(len(report["shots"]), 1)
        self.assertTrue(1.28 <= report["shots"][0]["frame_time"] <= 1.92, report)

    def test_held_frame_belongs_to_the_shot_before_the_cut(self):
        import adapter
        path = self.path("held.mkv")
        ffmpeg("-f", "lavfi", "-i", "color=red:s=160x90:r=25:d=2", "-f", "lavfi", "-i",
               "color=blue:s=160x90:r=25:d=1", "-filter_complex",
               "concat=n=2,select='eq(n,0)+gte(n,50)'", "-fps_mode", "vfr", "-c:v", "ffv1", path)
        info = adapter._edit_video_info(path)
        for shot, colour in [((1, 0, 2), (255, 0, 0)), ((2, 2, 3), (0, 0, 255))]:
            tile, at, _ = shot_board._best_picture(adapter, path, info, shot, 3, (160, 90), (160, 90), self.tmp)
            self.assertTrue(shot[1] <= at < shot[2])
            self.near(tile[:3], colour)

    def test_sharpness_and_frame_choice(self):
        flat, lines = bytes([90] * 400), bytes([0, 255] * 200)
        self.assertEqual(shot_board.sharpness(flat, 20, 20), 0)
        self.assertGreater(shot_board.sharpness(bytes((x + x // 20) % 2 * 255 for x in range(400)), 20, 20), 1000)
        self.assertGreater(shot_board.sharpness(lines, 20, 20), -1)
        self.assertEqual(shot_board.frame_choices(2, 2.04, 25, 5), [50])
        chosen = shot_board.frame_choices(0, 4, 25, 5)
        self.assertEqual(len(chosen), 5)
        self.assertTrue(8 <= chosen[0] and chosen[-1] <= 91)
        self.assertEqual(shot_board.sharpest([5, 5, 5]), 1)

    def test_max_shots_keeps_the_longest_with_their_numbers(self):
        video = self.colours(("red", 1), ("lime", 0.5), ("blue", 1.2), ("white", 0.6))
        report, _, props = self.board(video, max_shots=2)
        self.assertEqual([s["shot"] for s in report["shots"]], [1, 3])
        self.assertEqual((props["shots"], props["shots_found"]), (2, 4))

    def test_one_shot_gives_one_picture(self):
        report, _, props = self.board(self.colours(("orange", 1)), columns=4, tile_width=200)
        self.assertEqual((len(report["shots"]), props["sheet_width"]), (1, 220))

    def test_longer_sound_does_not_stretch_the_last_shot(self):
        video = self.path("sound.mp4")
        ffmpeg("-f", "lavfi", "-i", "color=red:s=160x90:r=25:d=1", "-f", "lavfi", "-i", "sine=d=3", "-pix_fmt", "yuv420p", video)
        report, _, _ = self.board(video)
        self.assertEqual((report["duration"], report["shots"][-1]["end"]), (1, 1))

    def test_upright_and_stretched_video_keep_their_shape(self):
        flat, turned = self.colours(("red", 1)), self.path("turned.mp4")
        ffmpeg("-display_rotation", "90", "-i", flat, "-c", "copy", turned)
        self.assertGreater(self.board(turned, tile_width=120, labels=False)[2]["sheet_height"], 200)
        wide = self.colours(("red", 1), size="120x120", extra=("-aspect", "2:1"))
        self.assertEqual(self.board(wide, tile_width=200, labels=False)[2]["sheet_height"], 120)

    def test_refuses_sound_and_settings_out_of_range(self):
        sound = self.path("tone.wav")
        ffmpeg("-f", "lavfi", "-i", "sine=d=0.5", sound)
        self.assertEqual(self.invoke(sound)["error"]["data"]["code"], "video.no-picture")
        self.assertIn("columns", self.invoke(SCENES, columns=9)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
