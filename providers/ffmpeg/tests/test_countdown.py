"""Countdown provider tests.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_countdown.py
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

import imageio_ffmpeg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


class CountdownTests(unittest.TestCase):
    BASE = {
        "start": 3, "width": 320, "height": 180, "fps": 10, "hold": 0.5,
        "font_size": 72, "progress": True,
    }

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cw-count-")
        self.spec = os.path.join(self.tmp, "count.json")
        with open(self.spec, "w", encoding="utf-8") as fh:
            json.dump({"title": "slate"}, fh)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, settings=None):
        merged = dict(self.BASE)
        merged.update(settings or {})
        out = tempfile.mkdtemp(dir=self.tmp)
        return adapter.invoke({
            "capability": "video.generate.countdown@1",
            "inputs": {"spec": {"path": self.spec}},
            "settings": merged,
            "output_dir": out,
        })

    def video(self, settings=None):
        return self.invoke(settings)["outputs"]["video"]

    def frame(self, path, at, width=320, height=180):
        raw = subprocess.check_output([
            FFMPEG, "-v", "error", "-ss", str(at), "-i", path,
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        self.assertEqual(len(raw), width * height * 3)
        return raw

    def center_delta(self, first, second, width=320, height=180):
        total = 0
        count = 0
        for y in range(height // 3, 2 * height // 3):
            for x in range(width // 3, 2 * width // 3):
                i = (y * width + x) * 3
                total += abs(first[i] - second[i]) + abs(first[i + 1] - second[i + 1]) + abs(first[i + 2] - second[i + 2])
                count += 1
        return total / max(1, count)

    def audio_samples(self, path):
        wav = os.path.join(self.tmp, "count.wav")
        subprocess.run([
            FFMPEG, "-hide_banner", "-y", "-nostdin", "-i", path, "-vn", "-ac", "1", "-ar", "16000", wav,
        ], check=True, capture_output=True)
        with wave.open(wav, "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            data = wf.readframes(frames)
        return rate, struct.unpack("<" + "h" * frames, data)

    def beep_onsets(self, path, threshold=800):
        rate, values = self.audio_samples(path)
        hits = []
        index = 0
        hop = int(rate * 0.28)
        while index < len(values):
            if abs(values[index]) >= threshold:
                hits.append(index / rate)
                index += hop
            else:
                index += 1
        return hits

    def test_size_fps_duration_and_sound_are_kept(self):
        out = self.video()
        props = out["props"]
        self.assertEqual((props["width"], props["height"]), (320, 180))
        self.assertTrue(props["has_audio"])
        self.assertAlmostEqual(props["duration"], 1.5, delta=0.15)
        self.assertEqual(props["start"], 3)
        self.assertEqual(props["fps"], 10)

    def test_digits_change_from_one_second_card_to_the_next(self):
        path = self.video()["path"]
        first = self.frame(path, 0.2)
        second = self.frame(path, 0.7)
        third = self.frame(path, 1.2)
        self.assertGreater(self.center_delta(first, second), 4)
        self.assertGreater(self.center_delta(second, third), 4)

    def test_beeps_land_at_the_start_of_each_card(self):
        hits = self.beep_onsets(self.video()["path"])
        self.assertGreaterEqual(len(hits), 3)
        self.assertAlmostEqual(hits[0], 0.0, delta=0.08)
        self.assertAlmostEqual(hits[1], 0.5, delta=0.1)
        self.assertAlmostEqual(hits[2], 1.0, delta=0.1)

    def test_background_colour_fills_the_corners(self):
        path = self.video({"background": "#112233", "color": "#FFEEDD", "progress": False})["path"]
        frame = self.frame(path, 0.2)
        self.assertLess(frame[0], 40)
        self.assertLess(abs(frame[1] - 34), 20)
        self.assertLess(abs(frame[2] - 51), 20)

    def test_custom_size_and_font_are_honoured(self):
        out = self.video({"width": 240, "height": 160, "font_size": 48, "start": 2})
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (240, 160))
        self.assertEqual(out["props"]["font_size"], 48)
        self.assertAlmostEqual(out["props"]["duration"], 1.0, delta=0.15)

    def test_end_card_adds_a_last_hold(self):
        out = self.video({"end_text": "GO", "start": 2})
        self.assertAlmostEqual(out["props"]["duration"], 1.5, delta=0.15)
        self.assertEqual(out["props"]["end_text"], "GO")
        last = self.frame(out["path"], 1.2)
        earlier = self.frame(out["path"], 0.2)
        self.assertGreater(self.center_delta(earlier, last), 4)

    def test_progress_bar_grows_across_the_count(self):
        path = self.video({"progress": True, "color": "white", "background": "black"})["path"]
        first = self.frame(path, 0.2)
        last = self.frame(path, 1.2)
        y = 180 - max(6, 180 // 40) - max(8, 180 // 30) + 2
        def lit(frame, x):
            i = (y * 320 + x) * 3
            return frame[i] + frame[i + 1] + frame[i + 2]
        self.assertGreater(lit(last, 280), lit(first, 280) + 80)

    def test_final_tone_setting_is_reported(self):
        out = self.video({"beep_hz": 660, "final_hz": 990, "start": 2})
        self.assertEqual(out["props"]["beep_hz"], 660)
        self.assertEqual(out["props"]["final_hz"], 990)
        hits = self.beep_onsets(out["path"])
        self.assertGreaterEqual(len(hits), 2)

    def test_rejects_bad_settings(self):
        for settings in ({"start": 99}, {"fps": 2}, {"beep_hz": 20}, {"background": "not-a-colour"}):
            with self.subTest(settings=settings):
                with self.assertRaises(Exception):
                    self.invoke(settings)

    def test_is_deterministic(self):
        first = self.video({"start": 2, "progress": False})["path"]
        second = self.video({"start": 2, "progress": False})["path"]
        with open(first, "rb") as fa, open(second, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


if __name__ == "__main__":
    unittest.main()
