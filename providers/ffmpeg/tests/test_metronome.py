"""Metronome provider tests.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_metronome.py
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402


class MetronomeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cw-metro-")
        self.spec = os.path.join(self.tmp, "metro.json")
        with open(self.spec, "w", encoding="utf-8") as fh:
            json.dump({"title": "click track"}, fh)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, settings=None):
        out = tempfile.mkdtemp(dir=self.tmp)
        return adapter.invoke({
            "capability": "audio.generate.metronome@1",
            "inputs": {"spec": {"path": self.spec}},
            "settings": settings or {},
            "output_dir": out,
        })

    def audio(self, settings=None):
        result = self.invoke(settings)
        return result["outputs"]["audio"]

    def samples(self, path):
        with wave.open(path, "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            data = wf.readframes(frames)
        values = struct.unpack("<" + "h" * frames, data)
        return rate, values

    def onsets(self, path, threshold=1800, skip=0.04):
        rate, values = self.samples(path)
        hits = []
        index = 0
        hop = max(1, int(rate * skip))
        while index < len(values):
            if abs(values[index]) >= threshold:
                hits.append(index / rate)
                index += hop
            else:
                index += 1
        return hits

    def peak_near(self, path, at, window=0.03):
        rate, values = self.samples(path)
        start = max(0, int((at - 0.002) * rate))
        end = min(len(values), int((at + window) * rate))
        return max(abs(v) for v in values[start:end])

    def test_default_accent_follows_the_signature(self):
        for signature, beats in (("3/4", 3), ("7/8", 7)):
            with self.subTest(signature=signature):
                out = self.audio({"signature": signature, "bars": 2, "accent_every": 0, "sound": "beep"})
                self.assertGreater(self.peak_near(out["path"], beats / 2), self.peak_near(out["path"], 2))

    def test_default_track_has_eight_clicks_at_120_bpm(self):
        out = self.audio()
        hits = self.onsets(out["path"])
        self.assertEqual(len(hits), 8)
        self.assertAlmostEqual(hits[0], 0.0, delta=0.01)
        for earlier, later in zip(hits, hits[1:]):
            self.assertAlmostEqual(later - earlier, 0.5, delta=0.02)
        self.assertAlmostEqual(out["props"]["duration"], 4.0, delta=0.05)
        self.assertEqual(out["props"]["sample_rate"], 44100)

    def test_accents_are_louder_than_the_other_beats(self):
        out = self.audio({"beats": 4, "accent_every": 4, "sound": "beep"})
        hits = self.onsets(out["path"])
        self.assertEqual(len(hits), 4)
        self.assertGreater(self.peak_near(out["path"], hits[0]), self.peak_near(out["path"], hits[1]) + 2000)

    def test_three_four_accents_follow_the_bar(self):
        out = self.audio({"signature": "3/4", "bars": 2, "accent_every": 3, "beats": 0})
        hits = self.onsets(out["path"])
        self.assertEqual(len(hits), 6)
        self.assertGreater(self.peak_near(out["path"], hits[0]), self.peak_near(out["path"], hits[1]) + 1500)
        self.assertGreater(self.peak_near(out["path"], hits[3]), self.peak_near(out["path"], hits[4]) + 1500)

    def test_subdivision_adds_quieter_inner_clicks(self):
        out = self.audio({"beats": 4, "subdivision": 2, "sound": "digital"})
        hits = self.onsets(out["path"])
        self.assertEqual(len(hits), 8)
        self.assertAlmostEqual(hits[1] - hits[0], 0.25, delta=0.02)
        self.assertGreater(self.peak_near(out["path"], hits[0]), self.peak_near(out["path"], hits[1]))

    def test_count_in_adds_clicks_before_the_main_pattern(self):
        out = self.audio({"beats": 4, "count_in": 1, "signature": "4/4"})
        hits = self.onsets(out["path"])
        self.assertEqual(len(hits), 8)
        self.assertAlmostEqual(out["props"]["duration"], 4.0, delta=0.05)
        self.assertEqual(out["props"]["count_in"], 1)

    def test_tempo_ramp_spaces_later_beats_farther_apart(self):
        out = self.audio({"beats": 5, "bpm": 120, "end_bpm": 60})
        hits = self.onsets(out["path"])
        self.assertEqual(len(hits), 5)
        first = hits[1] - hits[0]
        last = hits[-1] - hits[-2]
        self.assertGreater(last, first + 0.15)

    def test_click_sounds_all_write_audible_onsets(self):
        for sound in ("wood", "beep", "stick", "digital"):
            with self.subTest(sound=sound):
                out = self.audio({"beats": 3, "sound": sound})
                hits = self.onsets(out["path"], threshold=1200)
                self.assertEqual(len(hits), 3, sound)
                self.assertGreater(self.peak_near(out["path"], hits[0]), 4000)

    def test_accent_pattern_marks_the_chosen_beats(self):
        out = self.audio({"signature": "4/4", "beats": 4, "accent_pattern": "1,0,1,0", "sound": "beep"})
        hits = self.onsets(out["path"])
        self.assertGreater(self.peak_near(out["path"], hits[0]), self.peak_near(out["path"], hits[1]) + 1500)
        self.assertGreater(self.peak_near(out["path"], hits[2]), self.peak_near(out["path"], hits[3]) + 1500)

    def test_longest_bar_track_writes_every_beat(self):
        out = self.audio({"signature": "7/8", "bars": 64, "bpm": 240, "sample_rate": 22050})
        self.assertEqual(out["props"]["beats"], 448)
        rate, values = self.samples(out["path"])
        self.assertEqual(rate, 22050)
        self.assertGreater(len(values), 22050)
        hits = self.onsets(out["path"])
        self.assertEqual(len(hits), 448)

    def test_rejects_bad_settings(self):
        for settings in ({"bpm": 10}, {"signature": "9/8"}, {"sound": "clap"}, {"subdivision": 9}, {"beats": 257}):
            with self.subTest(settings=settings):
                with self.assertRaises(Exception):
                    self.invoke(settings)

    def test_is_deterministic(self):
        first = self.audio({"sound": "stick", "subdivision": 3})["path"]
        second = self.audio({"sound": "stick", "subdivision": 3})["path"]
        with open(first, "rb") as fa, open(second, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


if __name__ == "__main__":
    unittest.main()
