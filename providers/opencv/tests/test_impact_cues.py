"""Tests for video.analyze.impact-cues on small synthetic clips with known action frames."""
import gc
import json
import os
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from fractions import Fraction
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
W, H, FPS = 320, 240, 24


def background(seed):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 190, (H // 4 + 2, W // 4 + 2, 3), dtype=np.uint8)
    return cv2.resize(base, (2 * W, 2 * H), interpolation=cv2.INTER_CUBIC)


def view(bg, ox=0):
    return bg[H // 2:H // 2 + H, W // 2 + ox:W // 2 + ox + W].copy()


def ball(img, x, y):
    cv2.circle(img, (int(round(x)), int(round(y))), 12, (30, 30, 220), -1, cv2.LINE_AA)


def save(path, frames, fps=FPS):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for f in frames:
        writer.write(np.clip(f, 0, 255).astype(np.uint8))
    writer.release()
    return path


def bouncing(path, hits=(30, 52), n=72):
    bg, frames, ys = background(1), [], []
    ends = [0] + list(hits) + [n]
    for k in range(len(ends) - 1):
        a, e = ends[k], ends[k + 1]
        for i in range(a, e):
            t = (i - a) / (e - a)
            ys.append(30 + 160 * t * t if k == 0 else 190 - 110 * 4 * t * (1 - t))
    for y in ys:
        f = view(bg)
        ball(f, 160, y)
        frames.append(f)
    return save(path, frames)


def stopping(path, stop=36, n=64):
    bg, frames = background(2), []
    for i in range(n):
        f = view(bg)
        x = 30 + 6 * min(i, stop)
        cv2.rectangle(f, (x, 100), (x + 40, 140), (220, 60, 30), -1)
        frames.append(f)
    return save(path, frames)


def whip(path, start=30, n=64):
    bg, frames = background(3), []
    for i in range(n):
        frames.append(view(bg, 0 if i < start else min(i - start + 1, 4) * 14))
    return save(path, frames)


def cut(path, at=30, n=60):
    a, b, frames = background(4), background(9), []
    for i in range(n):
        if i < at:
            f = view(a)
            ball(f, 60 + 2 * i, 120)
        else:
            f = view(b, 4)
            cv2.rectangle(f, (200 - 2 * (i - at), 60), (240 - 2 * (i - at), 100), (20, 200, 200), -1)
        frames.append(f)
    return save(path, frames)


def flash(path, at=24, n=48):
    bg = background(6)
    return save(path, [view(bg).astype(np.int16) + (120 if i == at else 0) for i in range(n)])


def static(path, n=48):
    bg, rng, frames = background(5), np.random.default_rng(15), []
    for _ in range(n):
        frames.append(view(bg).astype(np.int16) + rng.integers(-2, 3, (H, W, 3)))
    return save(path, frames)


def run(path, out, settings=None):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "video.analyze.impact-cues@1", "inputs": {"video": {"path": path}},
        "settings": settings or {}, "output_dir": out}}
    reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                      capture_output=True, text=True, check=True).stdout)
    if "result" not in reply:
        return reply
    with open(reply["result"]["outputs"]["cues"]["path"], encoding="utf-8") as f:
        report = json.load(f)
    with open(reply["result"]["outputs"]["labels"]["path"], encoding="utf-8") as f:
        return report, f.read()


class ImpactCues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        cls.clips = {"bounce": bouncing(os.path.join(d, "bounce.avi")), "stop": stopping(os.path.join(d, "stop.avi")),
                     "whip": whip(os.path.join(d, "whip.avi")), "cut": cut(os.path.join(d, "cut.avi")),
                     "flash": flash(os.path.join(d, "flash.avi")), "static": static(os.path.join(d, "static.avi"))}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cues(self, name, settings=None):
        with tempfile.TemporaryDirectory() as out:
            result = run(self.clips[name], out, settings)
        self.assertIsInstance(result, tuple, result)
        return result

    def test_bouncing_ball_impacts(self):
        report, labels = self.cues("bounce")
        impacts = [c["frame"] for c in report["cues"] if c["kind"] == "impact"]
        self.assertEqual(len(impacts), 2, report["cues"])
        self.assertLessEqual(abs(impacts[0] - 30), 2)
        self.assertLessEqual(abs(impacts[1] - 52), 2)
        self.assertAlmostEqual(report["cues"][0]["time"], impacts[0] / FPS, places=2)
        self.assertEqual(len(labels.strip().splitlines()), len(report["cues"]))
        start, end, kind = labels.splitlines()[0].split("\t")
        self.assertEqual(start, end)
        self.assertEqual(kind, report["cues"][0]["kind"])
        for c in report["cues"]:
            self.assertTrue(0 <= c["intensity"] <= 1)
            self.assertEqual(len(c["region"]), 4)

    def test_sudden_stop(self):
        report, _ = self.cues("stop")
        stops = [c["frame"] for c in report["cues"] if c["kind"] == "sudden-stop"]
        self.assertEqual(len(stops), 1, report["cues"])
        self.assertLessEqual(abs(stops[0] - 36), 2)

    def test_whip_pan(self):
        report, _ = self.cues("whip")
        self.assertEqual([c["kind"] for c in report["cues"]], ["whip-pan"], report["cues"])
        self.assertLessEqual(abs(report["cues"][0]["frame"] - 30), 2)

    def test_scene_cut_is_not_a_cue(self):
        report, _ = self.cues("cut")
        self.assertEqual(report["cues"], [])
        self.assertEqual(report["scene_cuts"], [30])

    def test_flash_and_its_return(self):
        report, _ = self.cues("flash")
        self.assertEqual([(c["frame"], c["kind"]) for c in report["cues"]], [(24, "flash")])
        self.assertEqual(report["scene_cuts"], [])

    def test_static_clip_has_no_cues(self):
        report, labels = self.cues("static")
        self.assertEqual(report["cues"], [])
        self.assertEqual(labels, "")
        self.assertTrue(any("hardly changes" in w for w in report["warnings"]))

    def test_kinds_gap_region_and_determinism(self):
        report, _ = self.cues("bounce", {"kinds": "whip-pan"})
        self.assertEqual(report["cues"], [])
        report, _ = self.cues("bounce", {"region": "0.3,0,0.4,1"})
        self.assertEqual(len([c for c in report["cues"] if c["kind"] == "impact"]), 2)
        again, _ = self.cues("bounce", {"region": "0.3,0,0.4,1"})
        self.assertEqual(report, again)

    def impact_module(self):
        src = os.path.dirname(ADAPTER)
        if src not in sys.path:
            sys.path.insert(0, src)
        import impact_cues
        return impact_cues

    def test_double_frame_flash_and_exact_gap(self):
        ic = self.impact_module()
        bg = background(6)
        with tempfile.TemporaryDirectory() as folder:
            for fps, bright, expected in [(24, (24, 25), [24]), (25, (20, 25), [20, 25]), (30, (24, 30), [24, 30])]:
                with self.subTest(fps=fps):
                    path = save(os.path.join(folder, "timing.avi"),
                                [view(bg).astype(np.int16) + (120 if i in bright else 0) for i in range(50)], fps=fps)
                    report, _ = ic.analyze(path, minimum_gap=0.2, kinds=["flash"])
                    self.assertEqual(report["scene_cuts"], [])
                    self.assertEqual([cue["frame"] for cue in report["cues"]], expected)

    def test_flash_ends_at_the_return_to_the_shot(self):
        ic = self.impact_module()
        with tempfile.TemporaryDirectory() as folder:
            for levels, flashes, cuts in [
                ([200, 130, 60], [10], []),       # fade back over two frames
                ([200, 95, 60], [10], []),        # partial return within the threshold
                ([200, 60, 200, 60], [10, 12], []),
                ([200, 60, 150], [10], [12]),     # a real cut just after the flash
            ]:
                with self.subTest(levels=levels):
                    values = [60] * 10 + levels + [levels[-1]] * 8
                    path = save(os.path.join(folder, "flash.avi"),
                                [np.full((H, W, 3), v, dtype=np.uint8) for v in values])
                    report, _ = ic.analyze(path, minimum_gap=0, kinds=["flash"])
                    self.assertEqual(report["scene_cuts"], cuts)
                    self.assertEqual([cue["frame"] for cue in report["cues"]], flashes)

    def test_new_scene_after_a_partial_flash_return_is_a_cut(self):
        for fade, contrast in [(95, 20), (115, 35)]:
            with self.subTest(fade=fade), tempfile.TemporaryDirectory() as folder:
                scene = np.full((H, W, 3), 60 + contrast, dtype=np.uint8)
                scene[:, :3 * W // 4] = 60 - contrast
                frames = [np.full_like(scene, v) for v in [60] * 10 + [200, fade]]
                path = save(os.path.join(folder, "cut.avi"), frames + [scene] * 7)
                report, _ = self.impact_module().analyze(path, minimum_gap=0, kinds=["flash"])
                self.assertEqual(report["scene_cuts"], [12])
                self.assertEqual([cue["frame"] for cue in report["cues"]], [10])

    def test_minimum_gap_uses_actual_seconds(self):
        with tempfile.TemporaryDirectory() as d:
            bg = background(6)
            path = save(os.path.join(d, "flashes.avi"),
                        [view(bg).astype(np.int16) + (120 if i in (15, 20) else 0) for i in range(48)])
            # At 24 fps the flashes are at 0.625 s and 0.8333 s, only 0.2083 s apart.
            for gap, expected in ((0.22, [15]), (0.20, [15, 20]), (0.208, [15, 20])):
                out = os.path.join(d, str(gap))
                os.mkdir(out)
                result = run(path, out, {"minimum_gap": gap})
                self.assertIsInstance(result, tuple, result)
                report, _ = result
                self.assertEqual([(c["frame"], c["kind"]) for c in report["cues"]],
                                 [(f, "flash") for f in expected], (gap, report))

    def test_minimum_gap_with_variable_frame_rate(self):
        import av

        ic = self.impact_module()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "variable.mkv")
            now = 0
            with av.open(path, "w") as container:
                stream = container.add_stream("ffv1", rate=24)
                stream.width, stream.height, stream.pix_fmt = 64, 64, "bgr0"
                stream.time_base = Fraction(1, 1000)
                stream.codec_context.time_base = Fraction(1, 1000)
                for i in range(36):
                    image = np.full((64, 64, 3), 200 if i in (5, 10, 25, 30) else 60, np.uint8)
                    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                    frame.pts, frame.time_base = now, Fraction(1, 1000)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    now += 10 if 5 <= i < 10 else 100
                for packet in stream.encode():
                    container.mux(packet)
            # Frames 5 and 10 are 0.05 s apart; frames 25 and 30 are 0.5 s apart.
            report, _ = ic.analyze(path, minimum_gap=0.2, kinds=("flash",))
            self.assertEqual([c["time"] for c in report["cues"]], [0.5, 2.05, 2.55], report)
            report, _ = ic.analyze(path, minimum_gap=0.04, kinds=("flash",))
            self.assertEqual([c["frame"] for c in report["cues"]], [5, 10, 25, 30], report)

    def test_memory_stays_bounded_while_decoding(self):
        ic = self.impact_module()
        peaks = []
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "long.avi")
            side = 256
            base = np.random.default_rng(8).integers(60, 180, (side, side, 3), dtype=np.uint8)
            bright = base + 70
            for n in (8, 48):
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (side, side))
                self.assertTrue(writer.isOpened())
                try:
                    for i in range(n):
                        writer.write(bright if i == n - 3 else base)
                finally:
                    writer.release()
                report, _ = ic.analyze(path)   # warm up
                self.assertEqual(report["frames"], n)
                self.assertEqual([(c["frame"], c["kind"]) for c in report["cues"]], [(n - 3, "flash")], report)
                gc.collect()
                already = tracemalloc.is_tracing()
                if not already:
                    tracemalloc.start()
                try:
                    tracemalloc.reset_peak()
                    before = tracemalloc.get_traced_memory()[0]
                    ic.analyze(path)
                    peaks.append(tracemalloc.get_traced_memory()[1] - before)
                finally:
                    if not already:
                        tracemalloc.stop()
            # Forty more 256 x 256 float32 pictures would retain 10 MiB.
            self.assertLess(peaks[1] - peaks[0], 3 * 1024 * 1024, peaks)
            self.assertLess(peaks[1], 12 * 1024 * 1024, peaks)
            with mock.patch.object(ic, "MAX_FRAMES", 10):
                with self.assertRaisesRegex(ic.Unreadable, "too long"):
                    ic.analyze(path)

    def test_cropped_high_contrast_bounce_stays_impact_without_false_cuts_or_flash(self):
        with tempfile.TemporaryDirectory() as out:
            frames = []
            for i in range(28):
                img = np.full((480, 960, 3), 40, dtype=np.uint8)
                y = 388 - 36 * min(8, abs(13 - i))
                cv2.circle(img, (720, y), 50, (230, 230, 230), -1)
                frames.append(img)
            path = os.path.join(out, "cropped_bounce.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (960, 480))
            for f in frames:
                writer.write(f)
            writer.release()

            for settings in ({}, {"region": "0.5,0,0.5,1"}):
                report, _ = run(path, out, settings)
                self.assertEqual(report["scene_cuts"], [], settings)
                flashes = [c for c in report["cues"] if c["kind"] == "flash"]
                self.assertEqual(flashes, [], (settings, report["cues"]))
                impacts = [c["frame"] for c in report["cues"] if c["kind"] == "impact"]
                self.assertTrue(any(abs(frame - 13) <= 1 for frame in impacts), (settings, report["cues"]))

    def test_bad_settings_and_unreadable_input(self):
        with tempfile.TemporaryDirectory() as out:
            for settings in ({"kinds": "boom"}, {"region": "0.5,0.5,0.8,0.2"}, {"region": "a,b"}):
                reply = run(self.clips["bounce"], out, settings)
                self.assertEqual(reply["error"]["data"]["code"], "setting.invalid", reply)
            junk = os.path.join(out, "junk.mp4")
            with open(junk, "wb") as f:
                f.write(b"not a video")
            reply = run(junk, out)
            self.assertEqual(reply["error"]["data"]["code"], "input.unreadable", reply)
            short = os.path.join(out, "short.avi")
            save(short, [view(background(7))] * 2)
            report, _ = run(short, out)
            self.assertEqual(report["cues"], [])
            self.assertTrue(any("fewer than 4" in w for w in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
