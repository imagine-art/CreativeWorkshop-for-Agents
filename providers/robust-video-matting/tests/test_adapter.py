"""robust-video-matting provider tests. Run: .cw/envs/robust-video-matting/bin/python -I providers/robust-video-matting/tests/test_adapter.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import imageio_ffmpeg
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures")
FACE = os.path.join(FIXTURES, "video", "face.mp4")           # a portrait drifting over a plain grey ground
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SIZE = 240, 270
SUIT, GROUND = (slice(145, 160), slice(40, 55)), (slice(20, 250), slice(225, 238))


def make(*args):
    subprocess.run([FFMPEG, "-y", "-v", "error", *args], check=True)


def pictures(path, pixels="rgb24", size=SIZE):
    decoder = ["-c:v", "libvpx-vp9"] if path.endswith(".webm") else []       # the default one drops the transparency
    raw = subprocess.run([FFMPEG, "-v", "error", *decoder, "-i", path, "-f", "rawvideo", "-pix_fmt", pixels, "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], len(pixels.rstrip("24")))


class RemoveBackground(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        cls.video = cls.path("person.mp4")
        make("-i", FACE, "-f", "lavfi", "-i", "sine=440:d=0.8", "-t", "0.8", "-vf", "crop=240:270:0:0,trim=end_frame=1,loop=11:1,setpts=N/15/TB", "-c:v", "libx264",
             "-crf", "12", "-g", "1", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", cls.video)

    @classmethod
    def path(cls, name):
        return os.path.join(cls.dir, name)

    def cut_out(self, video=None, picture=None, **settings):
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        inputs = {"video": {"path": video or self.video}, **({"picture": {"path": picture}} if picture else {})}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.segment.remove-background@1", "inputs": inputs, "output_dir": out.name,
            "settings": {"color": "", "transparent": "webm", **settings}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            self.assertEqual(os.listdir(out.name), [])          # nothing half finished is left behind
            return reply["error"]["data"]
        result = reply["result"]["outputs"]["video"]
        self.assertEqual(os.listdir(out.name), [os.path.basename(result["path"])])
        return result

    def check_audio(self, path):
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1",
                              "-ar", "16000", "-f", "f32le", "-"], check=True, capture_output=True).stdout
        samples = np.frombuffer(raw, "<f4")
        self.assertAlmostEqual(len(samples) / 16000, 0.8, delta=0.05)
        self.assertGreater(float(np.abs(samples).max()), 0.05)
        peak = np.argmax(np.abs(np.fft.rfft(samples))) * 16000 / len(samples)
        self.assertAlmostEqual(peak, 440, delta=2)

    def test_webm_is_repeatable_with_audio(self):
        with open(self.cut_out()["path"], "rb") as first, open(self.cut_out()["path"], "rb") as second:
            self.assertEqual(first.read(), second.read())

    def test_bad_input_does_not_break_the_next_request(self):
        requests = 'bad json\n[]\n{"method":"describe","id":42}\n'
        output = subprocess.run([sys.executable, "-I", ADAPTER], input=requests,
                                capture_output=True, text=True, check=True).stdout
        invalid, array, valid = map(json.loads, output.splitlines())
        for reply in (invalid, array):
            self.assertEqual(reply["error"]["data"]["code"], "protocol.invalid-request")
        self.assertEqual(valid["id"], 42)
        self.assertEqual(valid["result"]["provider"], "robust-video-matting")

    def test_the_person_stays_and_the_rest_is_transparent(self):
        for kind in ("webm", "mov"):
            with self.subTest(kind=kind):
                result = self.cut_out(transparent=kind)
                self.assertEqual(result["format"], kind)
                self.assertTrue(result["props"]["transparent"])
                self.assertTrue(result["props"]["has_audio"])
                self.check_audio(result["path"])
                before, after = pictures(self.video), pictures(result["path"], "rgba")
                self.assertEqual(len(after), len(before))
                for old, new in zip(before, after, strict=True):
                    self.assertGreater(new[SUIT][..., 3].mean(), 240)
                    self.assertLess(new[GROUND][..., 3].mean(), 5)
                    self.assertLess(np.abs(new[SUIT][..., :3].astype(int) - old[SUIT]).mean(), 12)
                    # the old background is not hiding under the transparent parts either
                    self.assertLess(new[GROUND][..., :3].mean(), 12)

    def test_a_plain_colour_goes_behind_the_person(self):
        result = self.cut_out(color="#00B140")
        self.assertEqual(result["format"], "mp4")
        self.assertFalse(result["props"]["transparent"])
        self.check_audio(result["path"])
        for frame in pictures(result["path"]):
            self.assertLess(np.abs(frame[GROUND].reshape(-1, 3).mean(0) - (0, 177, 64)).max(), 6)
            red, _, blue = frame[SUIT].reshape(-1, 3).mean(0)
            self.assertGreater(red - blue, 90)

    def test_a_picture_fills_the_frame_without_being_stretched(self):
        picture = self.path("wide.png")            # red, blue, red: only the blue middle fits in an upright frame
        make("-f", "lavfi", "-i", "color=red:s=900x270", "-vf", "drawbox=300:0:300:270:blue:fill", "-frames:v", "1", picture)
        result = self.cut_out(picture=picture)
        self.assertEqual(result["format"], "mp4")
        for frame in pictures(result["path"]):
            red, _, blue = frame[GROUND].reshape(-1, 3).mean(0)
            self.assertGreater(blue, 220)
            self.assertLess(red, 25)

    def test_a_moving_picture_is_refused_as_the_background(self):
        moving = self.path("moving.gif")
        make("-f", "lavfi", "-i", "color=red:s=90x60:d=0.5:r=10", "-vf", "drawbox=t=fill:c=blue:enable='gt(t,0.2)'", moving)
        self.assertIn("several frames", self.cut_out(picture=moving)["message"])

    def test_two_fast_frames_are_not_one_still_picture(self):
        moving = self.path("short.mp4")
        make("-f", "lavfi", "-i", "testsrc2=s=80x60:r=100:d=1", "-frames:v", "2", moving)
        self.assertIn("several frames", self.cut_out(picture=moving)["message"])

    def test_the_first_frame_is_as_good_as_the_later_ones(self):
        there = pictures(self.cut_out()["path"], "rgba")[..., 3].astype(int)
        self.assertLess(np.abs(there[0] - there[-1]).mean(), 0.8)

    def test_phone_and_wide_pixel_videos_come_out_upright_and_square(self):
        turned = self.path("turned.mp4")
        make("-display_rotation", "90", "-i", self.video, "-c", "copy", turned)
        wide = self.path("wide.mp4")
        make("-i", self.video, "-vf", "scale=120:270,setsar=2", "-c:v", "libx264", "-an", wide)
        for path, size in ((turned, SIZE[::-1]), (wide, SIZE)):
            with self.subTest(path=os.path.basename(path)):
                result = self.cut_out(path, color="#fff")
                self.assertEqual((result["props"]["width"], result["props"]["height"]), size)
                self.assertGreater(len(pictures(result["path"], size=size)), 10)

    def test_a_video_without_people_is_refused(self):
        empty = self.path("empty.mp4")
        make("-f", "lavfi", "-i", "testsrc=s=320x180:d=0.4", "-pix_fmt", "yuv420p", empty)
        problem = self.cut_out(empty)
        self.assertEqual(problem.get("code"), "input.unsuitable")
        self.assertIn("no person", problem["message"])

    def test_a_video_that_is_cut_short_is_never_published(self):
        for ending in (".mp4", ".mkv"):
            with self.subTest(ending=ending):
                path = self.path("short" + ending)
                make("-i", self.video, "-c", "copy", "-movflags", "+faststart", path)
                os.truncate(path, os.path.getsize(path) // 2)
                self.assertEqual(self.cut_out(path).get("code"), "input.unreadable")

    def test_bad_requests_are_explained(self):
        text = self.path("notes.png")
        with open(text, "w", encoding="utf-8") as f:
            f.write("not a picture")
        self.assertEqual(self.cut_out(color="blue")["code"], "input.invalid")
        self.assertEqual(self.cut_out(picture=text)["code"], "input.invalid")
        self.assertEqual(self.cut_out(text)["code"], "input.unreadable")


class Encoder(unittest.TestCase):
    def test_a_stopped_encoder_is_named(self):
        sys.path.insert(0, os.path.dirname(ADAPTER))
        import matting
        shown = np.ones((SIZE[1], SIZE[0], 3), np.float32), np.ones((SIZE[1], SIZE[0], 1), np.float32)
        start = subprocess.Popen

        def stopped(command, **more):
            if more.get("stdin") != subprocess.PIPE:
                return start(command, **more)
            process = start([sys.executable, "-c", ""], **more)
            process.wait()
            return process

        with (tempfile.TemporaryDirectory() as out, mock.patch.object(subprocess, "Popen", stopped),
              mock.patch.object(matting, "people", lambda clip: (pair for pair in [shown] * 3)),
              self.assertRaisesRegex(RuntimeError, "encoder stopped")):
            matting.cut_out(FACE, {"color": "", "transparent": "webm"}, out)


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from test_text_behind import TextBehind

    unittest.main()
