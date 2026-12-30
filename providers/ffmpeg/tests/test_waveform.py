"""Waveform overlay provider tests.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_waveform.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


class WaveformOverlayTests(unittest.TestCase):
    WIDTH = 320
    HEIGHT = 240
    FPS = 12
    SECONDS = 1.0

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cw-waveform-")
        self.video = self.make_video("talk.mp4", sound="sine")
        self.silent = self.make_video("silent.mp4", sound="silent")
        self.mute = self.make_video("mute.mp4", sound=None)
        self.tone = self.make_tone("voice.wav", 660)
        self.hush = self.make_tone("hush.wav", None)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_video(self, name, sound="sine"):
        path = os.path.join(self.tmp, name)
        command = [
            FFMPEG, "-hide_banner", "-y", "-nostdin",
            "-f", "lavfi", "-i", f"color=c=0x224466:size={self.WIDTH}x{self.HEIGHT}:rate={self.FPS}:duration={self.SECONDS}",
        ]
        if sound == "sine":
            command += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={self.SECONDS}"]
        elif sound == "silent":
            command += ["-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono:d={self.SECONDS}"]
        command += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
        if sound:
            command += ["-c:a", "aac", "-shortest"]
        else:
            command += ["-an"]
        command.append(path)
        subprocess.run(command, check=True, capture_output=True)
        return path

    def make_tone(self, name, frequency):
        path = os.path.join(self.tmp, name)
        source = (f"sine=frequency={frequency}:sample_rate=16000:duration={self.SECONDS}"
                  if frequency else f"anullsrc=r=16000:cl=mono:d={self.SECONDS}")
        subprocess.run([
            FFMPEG, "-hide_banner", "-y", "-nostdin", "-f", "lavfi", "-i", source, path,
        ], check=True, capture_output=True)
        return path

    def invoke(self, settings=None, path=None, audio=None):
        out = tempfile.mkdtemp(dir=self.tmp)
        inputs = {"video": {"path": path or self.video}}
        if audio:
            inputs["audio"] = {"path": audio}
        return adapter.invoke({
            "capability": "video.composite.waveform@1",
            "inputs": inputs,
            "settings": settings or {},
            "output_dir": out,
        })

    def video_out(self, result):
        return result["outputs"]["video"]

    def probe(self, path):
        return adapter._probe(path)

    def frame_rgb(self, path, at=0.4):
        raw = subprocess.check_output([
            FFMPEG, "-v", "error", "-ss", str(at), "-i", path,
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        self.assertEqual(len(raw), self.WIDTH * self.HEIGHT * 3)
        return raw

    def band_delta(self, before, after, y0, y1):
        total = 0
        count = 0
        row = self.WIDTH * 3
        for y in range(y0, y1):
            start = y * row
            for i in range(start, start + row):
                total += abs(before[i] - after[i])
                count += 1
        return total / max(1, count)

    def changed_pixels(self, before, after, y0, y1, x0=0, x1=None, threshold=30):
        x1 = self.WIDTH if x1 is None else x1
        changed = 0
        for y in range(max(0, y0), min(self.HEIGHT, y1)):
            for x in range(max(0, x0), min(self.WIDTH, x1)):
                i = (y * self.WIDTH + x) * 3
                delta = abs(before[i] - after[i]) + abs(before[i + 1] - after[i + 1]) + abs(before[i + 2] - after[i + 2])
                if delta > threshold:
                    changed += 1
        return changed

    def test_default_run_keeps_length_picture_and_sound(self):
        source = self.probe(self.video)
        out = self.video_out(self.invoke())
        props = out["props"]
        self.assertTrue(os.path.exists(out["path"]))
        self.assertEqual((props["width"], props["height"]), (self.WIDTH, self.HEIGHT))
        self.assertTrue(props["has_audio"])
        self.assertAlmostEqual(props["duration"], source["duration"], delta=0.12)
        self.assertEqual(props["style"], "mirrored")
        self.assertEqual(props["sound_source"], "video")

    def test_rendered_frames_change_where_the_waveform_is_drawn(self):
        settings = {"position": "bottom", "height": 48, "margin": 8, "style": "mirrored"}
        out = self.video_out(self.invoke(settings))
        before = self.frame_rgb(self.video)
        after = self.frame_rgb(out["path"])
        y = out["props"]["y"]
        height = out["props"]["waveform_height"]
        drawn = self.changed_pixels(before, after, y, y + height)
        untouched = self.changed_pixels(before, after, 0, max(1, y - 8))
        self.assertGreater(drawn, 400)
        self.assertLess(untouched, 40)

    def test_top_and_bottom_move_the_changed_band(self):
        bottom = self.video_out(self.invoke({"position": "bottom", "height": 48, "margin": 0}))
        top = self.video_out(self.invoke({"position": "top", "height": 48, "margin": 0}))
        source = self.frame_rgb(self.video)
        bottom_frame = self.frame_rgb(bottom["path"])
        top_frame = self.frame_rgb(top["path"])
        self.assertGreater(self.changed_pixels(source, bottom_frame, self.HEIGHT - 48, self.HEIGHT), 400)
        self.assertGreater(self.changed_pixels(source, top_frame, 0, 48), 400)
        self.assertLess(self.changed_pixels(source, bottom_frame, 0, 40), 40)
        self.assertLess(self.changed_pixels(source, top_frame, self.HEIGHT - 40, self.HEIGHT), 40)

    def test_styles_and_colour_leave_visible_marks(self):
        source = self.frame_rgb(self.video)
        frames = {}
        for style in ("line", "bars", "mirrored", "dots"):
            out = self.video_out(self.invoke({
                "style": style, "color": "#FF3300", "height": 56, "margin": 4, "opacity": 1,
            }))
            frames[style] = self.frame_rgb(out["path"])
            y = out["props"]["y"]
            self.assertGreater(self.changed_pixels(source, frames[style], y, y + 56), 200, style)
        self.assertGreater(self.changed_pixels(frames["line"], frames["bars"], 0, self.HEIGHT), 80)

    def test_background_plate_darkens_the_strip(self):
        plain = self.video_out(self.invoke({"background": "", "height": 48, "margin": 0, "opacity": 0.2}))
        plated = self.video_out(self.invoke({
            "background": "#000000", "height": 48, "margin": 0, "opacity": 0.2,
        }))
        plain_frame = self.frame_rgb(plain["path"])
        plated_frame = self.frame_rgb(plated["path"])
        y = plated["props"]["y"]
        self.assertGreater(self.band_delta(plain_frame, plated_frame, y, y + 48), 4)

    def test_narrow_strip_stays_centred(self):
        out = self.video_out(self.invoke({"width": 160, "height": 48, "position": "center", "margin": 0}))
        self.assertEqual(out["props"]["waveform_width"], 160)
        self.assertEqual(out["props"]["x"], 80)
        source = self.frame_rgb(self.video)
        after = self.frame_rgb(out["path"])
        y = out["props"]["y"]
        middle = self.changed_pixels(source, after, y, y + 48, 120, 200)
        edge = self.changed_pixels(source, after, y, y + 48, 0, 40)
        self.assertGreater(middle, 80)
        self.assertLess(edge, middle / 3)

    def test_separate_audio_draws_on_a_mute_video_and_keeps_that_sound(self):
        out = self.video_out(self.invoke({"style": "line", "height": 48}, path=self.mute, audio=self.tone))
        props = out["props"]
        self.assertEqual(props["sound_source"], "audio")
        self.assertTrue(props["has_audio"])
        self.assertAlmostEqual(props["duration"], self.SECONDS, delta=0.12)
        before = self.frame_rgb(self.mute)
        after = self.frame_rgb(out["path"])
        self.assertGreater(self.changed_pixels(before, after, props["y"], props["y"] + 48), 200)

    def test_separate_audio_is_used_even_when_the_video_already_has_sound(self):
        out = self.video_out(self.invoke({"style": "bars"}, audio=self.tone))
        self.assertEqual(out["props"]["sound_source"], "audio")
        self.assertTrue(out["props"]["has_audio"])
        kept = self.probe(out["path"])
        source = self.probe(self.video)
        self.assertAlmostEqual(kept["duration"], source["duration"], delta=0.12)

    def test_audio_less_and_silent_inputs_fail_clearly(self):
        with self.assertRaisesRegex(adapter.Stop, "no audio track"):
            self.invoke(path=self.mute)
        with self.assertRaisesRegex(adapter.Stop, "silent"):
            self.invoke(path=self.silent)
        with self.assertRaisesRegex(adapter.Stop, "silent"):
            self.invoke(path=self.mute, audio=self.hush)

    def test_bad_settings_are_rejected(self):
        cases = [
            {"height": 4},
            {"opacity": 0.01},
            {"style": "spiral"},
            {"position": "left"},
            {"color": "purple"},
            {"margin": 400},
            {"height": 200, "margin": 80},
            {"position": "custom", "y": 220, "height": 48},
        ]
        for settings in cases:
            with self.subTest(settings=settings):
                with self.assertRaises(adapter.Stop):
                    self.invoke(settings)

    def test_is_deterministic(self):
        first = self.video_out(self.invoke({"style": "dots", "color": "#22AAFF"}))["path"]
        second = self.video_out(self.invoke({"style": "dots", "color": "#22AAFF"}))["path"]
        with open(first, "rb") as fa, open(second, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


if __name__ == "__main__":
    unittest.main()
