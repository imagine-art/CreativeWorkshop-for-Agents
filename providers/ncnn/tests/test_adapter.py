"""ncnn provider tests. Run: .cw/envs/ncnn/bin/python -I providers/ncnn/tests/test_adapter.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import imageio_ffmpeg
import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
ADAPTER = os.path.join(SRC, "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, SRC)
import cuts  # noqa: E402
import rife  # noqa: E402
import smooth  # noqa: E402

WIDE, HIGH = 160, 96
SPEED = 4                      # pixels that the ball moves from picture to picture, at 24 a second


def ground(seed):
    """Soft, dark and unlike itself anywhere else."""
    spots = np.random.default_rng(seed).random((HIGH // 16 + 2, WIDE // 16 + 2, 3)) * 110
    y, x = np.arange(HIGH) / 16, np.arange(WIDE) / 16
    row, column, down, right = y.astype(int), x.astype(int), (y % 1)[:, None, None], (x % 1)[None, :, None]
    rows = [spots[row + n][:, column] * (1 - right) + spots[row + n][:, column + 1] * right for n in (0, 1)]
    return rows[0] * (1 - down) + rows[1] * down


def picture(moment, seed=1):
    """A bright ball rolling to the right; moment counts pictures of a 24 fps video and can be a fraction."""
    y, x = np.mgrid[0:HIGH, 0:WIDE]
    ball = np.clip(14.5 - np.hypot(x - 30 - SPEED * moment, y - 48), 0, 1)[..., None]
    return np.rint(ground(seed) * (1 - ball) + 235 * ball).astype(np.uint8)


def ball_at(frame):
    light = np.clip(frame.astype(float).min(2) - 150, 0, None)
    return float((light.sum(0) * np.arange(frame.shape[1])).sum() / light.sum())


def read(path, size=(WIDE, HIGH)):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:V:0", "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3)


def sound(path):
    return subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:a:0", "-f", "s16le", "-"],
                          capture_output=True, check=True).stdout


def apart(a, b):
    return float(np.abs(a.astype(float) - b).mean())


class Interpolate(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def path(self, name):
        return os.path.join(self.dir, name)

    def make(self, *args):
        subprocess.run([FFMPEG, "-y", "-v", "error", *args], check=True, stdin=subprocess.DEVNULL)

    def film(self, name, pictures, *before_output, rate=24, tone=True):
        height, width, _ = pictures[0].shape
        extra = ["-f", "lavfi", "-i", f"sine=440:d={len(pictures) / rate}", "-c:a", "aac"] if tone else []
        subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                        "-r", str(rate), "-i", "-", *extra, "-c:v", "libx264", "-crf", "8", "-preset", "veryfast",
                        "-pix_fmt", "yuv444p" if width % 2 else "yuv420p", *before_output, self.path(name)],
                       input=np.stack(pictures).tobytes(), check=True)
        return self.path(name)

    def ask(self, video, **settings):
        with tempfile.TemporaryDirectory(dir=self.dir) as out:
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "video.enhance.interpolate@1", "inputs": {"video": {"path": video}},
                "output_dir": out, "settings": {"fps": 0, **settings}}}
            reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                              capture_output=True, text=True, check=True).stdout)
            if "error" in reply:
                self.assertEqual(os.listdir(out), [])          # nothing half finished is left behind
                return reply["error"]["data"]
            result = reply["result"]["outputs"]["video"]
            self.assertEqual(os.listdir(out), ["video.mp4"])
            kept = self.path(f"result{len(os.listdir(self.dir))}.mp4")
            os.replace(result["path"], kept)
            return {**result, "path": kept}

    def test_integer_rates_and_broadcast_rates_are_distinct(self):
        for fps in range(1, 7):
            self.assertEqual(smooth.exact(float(fps)), fps)
        for fps, frames in ((23.976, 24000), (29.97, 30000), (59.94, 60000)):
            self.assertEqual(smooth.exact(fps), Fraction(frames, 1001))
        source = self.film("slow.mp4", [picture(n) for n in range(6)], rate=3)
        for fps in (5, 6):
            result = self.ask(source, fps=fps)
            self.assertEqual(smooth.Clip(result["path"]).named_rate, fps)
            self.assertEqual(len(read(result["path"])), 2 * fps)
            self.assertEqual(result["props"]["duration"], 2)
            self.assertEqual(sound(result["path"]), sound(source))

    def test_twice_the_pictures_same_length_and_sound(self):
        source = self.film("ball.mp4", [picture(n) for n in range(8)])
        result = self.ask(source)
        before, after = read(source), read(result["path"])
        self.assertEqual((len(after), result["props"]["fps"], result["props"]["new_pictures"]), (16, 48, 7))
        self.assertAlmostEqual(result["props"]["duration"], 8 / 24, places=3)
        self.assertEqual(sound(result["path"]), sound(source))
        for n, original in enumerate(before):
            self.assertLess(apart(after[2 * n], original), 2.5)      # the pictures it had are still there
        for n in range(7):
            true, blend = picture(n + 0.5), (before[n].astype(float) + before[n + 1]) / 2
            self.assertLess(apart(after[2 * n + 1], true), 0.8 * apart(blend, true))
            self.assertAlmostEqual(ball_at(after[2 * n + 1]), 30 + SPEED * (n + 0.5), delta=0.7)

    def test_24_to_60_puts_movement_in_the_right_place(self):
        result = self.ask(self.film("ball.mp4", [picture(n) for n in range(6)], tone=False), fps=60)
        after = read(result["path"])
        self.assertEqual((len(after), result["props"]["has_audio"]), (15, False))
        for n, frame in enumerate(after):
            self.assertAlmostEqual(ball_at(frame), 30 + SPEED * min(n * 24 / 60, 5), delta=0.8, msg=f"picture {n}")

    def test_a_cut_is_not_blended(self):
        scenes = [picture(n) for n in range(4)] + [255 - picture(n, seed=2) for n in range(4)]
        result = self.ask(self.film("cut.mp4", scenes, tone=False), fps=60)
        self.assertEqual(result["props"]["cuts"], 1)
        for n, frame in enumerate(read(result["path"])):
            moment = min(n * 24 / 60, 7)
            old, new = apart(frame, picture(min(moment, 3))), apart(frame, 255 - picture(max(moment - 4, 0), seed=2))
            self.assertLess(old if moment < 3.5 else new, 4, f"picture {n}")

    def test_fast_movement_is_not_a_cut_but_a_cut_between_moving_shots_is(self):
        def shot(seed, step, count):
            size = cuts.HEIGHT, 64 * 12, 3
            wide = np.kron(np.random.default_rng(seed).integers(0, 256, (size[0] // 4, size[1] // 4, 3), np.uint8),
                           np.ones((4, 4, 1), np.uint8))
            return [wide[:, step * n:step * n + cuts.WIDTH] for n in range(count)]

        def found(pictures):
            finder = cuts.CutFinder()
            for small in pictures:
                finder.add(small)
            return finder.finish()

        for step in (2, 9, 20):        # up to a third of the width from one picture to the next
            self.assertEqual(found(shot(1, step, 7)), set())
            self.assertEqual(found(shot(1, 0, 4) + shot(1, step, 5)[1:]), set())      # a sudden start
            self.assertEqual(found(shot(1, step, 5) + shot(2, step, 5)), {4})

    def test_uneven_times_and_long_stills(self):
        times = [Fraction(n, 30) for n in (0, 1, 3, 4, 40, 41)]
        plan = list(smooth.schedule(times, Fraction(42, 30), Fraction(60), set()))
        self.assertEqual(len(plan), 84)
        self.assertEqual([(at, round(far, 3)) for at, far in plan[:7]],
                         [(0, 0), (0, 0.5), (1, 0), (1, 0.25), (1, 0.5), (1, 0.75), (2, 0)])
        self.assertEqual(set(plan[8:80]), {(3, 0)})      # shown for more than a second, so it stands still

    def test_changing_rate_odd_size_and_rotation(self):
        source = self.film("odd.mkv", [picture(n)[:95, :159] for n in range(7)], "-vf", "setpts=if(gte(N\\,3)\\,N+1\\,N)/24/TB",
                           "-fps_mode", "passthrough", tone=False)
        upright = self.path("upright.mp4")
        self.make("-display_rotation", "90", "-i", source, "-c", "copy", upright)
        for path, size in ((source, (160, 96)), (upright, (96, 160))):
            result = self.ask(path, fps=48)
            self.assertEqual((result["props"]["width"], result["props"]["height"]), size)
            after = read(result["path"], size)
            self.assertEqual(len(after), 16)
            if size == (160, 96):
                # picture 3 comes one twenty-fourth late, so the ball rolls slower there
                self.assertAlmostEqual(ball_at(after[5]), 30 + SPEED * 2.25, delta=0.9)

    def test_sides_that_the_model_has_to_pad(self):
        first, true, second = (picture(moment)[:90, :150] for moment in (0, 0.5, 1))
        model = rife.Rife()
        self.addCleanup(model.close)
        made = model.between(first, second, 0.5)
        self.assertEqual(made.shape, true.shape)
        self.assertLess(apart(made, true), 2)
        self.assertAlmostEqual(ball_at(made), ball_at(true), delta=0.7)

    def test_hdr_that_names_only_its_brightness_curve(self):
        for curve in ("arib-std-b67", "smpte2084"):
            with self.subTest(curve=curve):
                path = self.film(f"{curve}.mp4", [picture(n) for n in range(2)], "-vf",
                                 f"format=yuv420p10le,setparams=color_trc={curve}", "-pix_fmt", "yuv420p10le", tone=False)
                result = self.ask(path)
                self.assertEqual((result.get("format"), len(read(result["path"]))), ("mp4", 4))

    def test_the_warp_moves_pixels_as_the_flow_says(self):
        rng = np.random.default_rng(3)
        image, flow = rng.random((2, 40, 50), np.float32), (rng.random((2, 40, 50), np.float32) - 0.5) * 30
        with ThreadPoolExecutor(2) as pool:
            made = rife.warp(image, flow, pool)
        for y, x in ((0, 0), (7, 31), (20, 25), (39, 49)):
            across, down = np.float32(x) + flow[0, y, x], np.float32(y) + flow[1, y, x]
            left, top = int(np.floor(across)), int(np.floor(down))
            value = 0
            for row, column, share in ((top, left, (1 - across + left) * (1 - down + top)), (top, left + 1, (across - left) * (1 - down + top)),
                                       (top + 1, left, (1 - across + left) * (down - top)), (top + 1, left + 1, (across - left) * (down - top))):
                value = value + image[:, min(max(row, 0), 39), min(max(column, 0), 49)] * share
            np.testing.assert_allclose(made[:, y, x], value, atol=1e-5)

    def test_the_rate_is_measured_and_not_taken_from_the_header(self):
        for name, spread in (("named-120.mkv", 5), ("true-120.mkv", 1)):       # five ticks of 1/120 are about 42 ms
            self.make("-f", "lavfi", "-i", "testsrc2=s=160x96:r=120", "-vf", f"setpts={spread}*N", "-frames:v", "8",
                      "-fps_mode", "passthrough", "-c:v", "ffv1", self.path(name))
            self.assertEqual(smooth.Clip(self.path(name)).named_rate, 120)
        props = self.ask(self.path("named-120.mkv")).get("props", {})
        self.assertEqual((props.get("original_fps"), props.get("fps")), (23.976, 47.952))
        self.assertEqual(self.ask(self.path("true-120.mkv")).get("code"), "video.already-smooth")

    def test_what_cannot_be_done_is_explained(self):
        ball = self.film("ball.mp4", [picture(n) for n in range(8)])
        tone, text, cut_off = self.path("tone.m4a"), self.path("text.mp4"), self.path("cut-off.mp4")
        self.make("-i", ball, "-vn", "-c", "copy", tone)
        with open(text, "wb") as f:
            f.write(b"not a video " * 99)
        with open(ball, "rb") as whole, open(cut_off, "wb") as f:
            self.make("-i", ball, "-c", "copy", "-movflags", "+faststart", self.path("fast.mp4"))
            with open(self.path("fast.mp4"), "rb") as fast:
                data = fast.read()
            f.write(data[:len(data) * 2 // 3])
        parts = []
        for kind, share in (("mkv", 0.66), ("ts", 0.6)):       # the .ts breaks off in its sound, not its pictures
            whole, part = self.path(f"whole.{kind}"), self.path(f"cut-off.{kind}")
            self.make("-i", ball, "-c", "copy", whole)
            with open(whole, "rb") as source, open(part, "wb") as f:
                f.write(source.read()[:int(os.path.getsize(whole) * share)])
            parts.append(part)
        self.assertIsInstance(smooth.Clip(ball).encoder_stopped("disk full"), RuntimeError)      # not blamed on the video
        still, large, long = self.film("still.mp4", [picture(0)], tone=False), self.path("large.mp4"), self.path("long.mp4")
        self.make("-f", "lavfi", "-i", "color=s=2560x1440:r=10:d=0.3", "-preset", "ultrafast", large)
        self.make("-f", "lavfi", "-i", "color=s=1280x720:r=2:d=120", "-preset", "ultrafast", long)
        for path, fps, code, words in ((tone, 0, "video.no-picture", "no moving picture"), (text, 0, "input.unreadable", "no video"),
                                       (cut_off, 0, "input.unreadable", "damaged"),
                                       *((part, 0, "input.unreadable", "damaged") for part in parts),
                                       (still, 0, "input.unsuitable", "single picture"),
                                       (ball, 24, "video.already-smooth", "already has 24"), (ball, 12, "video.already-smooth", "already has 24"),
                                       (large, 0, "video.too-large", "2560x1440"), (long, 60, "video.too-long", "hours")):
            with self.subTest(file=os.path.basename(path), fps=fps):
                problem = self.ask(path, fps=fps)
                self.assertEqual(problem.get("code"), code, problem)
                self.assertIn(words, problem["message"])
                self.assertTrue(problem["fix"])

    def test_bad_requests_do_not_break_the_next_one(self):
        requests = 'bad json\n[]\n{"method":"describe","id":42}\n'
        output = subprocess.run([sys.executable, "-I", ADAPTER], input=requests, capture_output=True, text=True, check=True).stdout
        *invalid, valid = map(json.loads, output.splitlines())
        self.assertEqual([reply["error"]["data"]["code"] for reply in invalid], ["protocol.invalid-request"] * 2)
        self.assertEqual((valid["id"], valid["result"]["bindings"]), (42, ["video.enhance.interpolate@1"]))


if __name__ == "__main__":
    unittest.main()
