"""Tests for audio.analyze.segments."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")


class AudioSegmentsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_wav(self, name, samples, sr=22050):
        path = os.path.join(self.tmp, name)
        soundfile.write(path, samples.astype(np.float32), sr)
        return path

    def test_silence_has_no_sections(self):
        path = self._write_wav("silent.wav", np.zeros(22050 * 3))
        self.assertEqual(self.invoke(path)["error"]["data"]["code"], "audio.silent")

    def invoke(self, wav_path, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "audio.analyze.segments@1",
                "settings": settings or {},
                "inputs": {"audio": {"path": wav_path, "format": "wav"}},
                "output_dir": out_dir,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_aba_structure_detects_boundaries_and_repeating_label(self):
        sr = 22050
        t = np.linspace(0, 4.0, sr * 4, endpoint=False)
        # Section A: warm low chord (220 + 330 Hz)
        sec_a = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 330 * t)
        # Section B: bright high chord + distinct timbre (880 + 1320 + 1760 Hz)
        sec_b = 0.5 * np.sin(2 * np.pi * 554.37 * t) + 0.3 * np.sin(2 * np.pi * 698.46 * t) + 0.2 * np.sin(2 * np.pi * 987.77 * t)
        wav = self._write_wav("aba.wav", np.concatenate([sec_a, sec_b, sec_a]), sr)

        reply = self.invoke(wav, {"max_segments": 3, "min_segment_seconds": 2.0, "similarity_threshold": 0.85})
        self.assertIn("result", reply, reply)
        with open(reply["result"]["outputs"]["data"]["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["segment_count"], 3)
        segs = data["segments"]
        self.assertAlmostEqual(segs[0]["end"], 4.0, delta=0.6)
        self.assertAlmostEqual(segs[1]["end"], 8.0, delta=0.6)
        # First and third sections repeat and should share label A, middle should differ
        self.assertEqual(segs[0]["label"], segs[2]["label"])
        self.assertNotEqual(segs[0]["label"], segs[1]["label"])
        self.assertEqual(data["unique_labels"], 2)

    def test_short_clip_returns_single_segment(self):
        sr = 22050
        t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
        wav = self._write_wav("short.wav", 0.5 * np.sin(2 * np.pi * 440 * t), sr)
        reply = self.invoke(wav, {"min_segment_seconds": 2.0})
        self.assertIn("result", reply, reply)
        with open(reply["result"]["outputs"]["data"]["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["segment_count"], 1)
        self.assertEqual(data["segments"][0]["label"], "A")
        self.assertAlmostEqual(data["segments"][0]["duration"], 0.8, delta=0.05)

    def test_max_segments_and_min_duration_are_respected(self):
        sr = 22050
        t = np.linspace(0, 10.0, sr * 10, endpoint=False)
        wav = self._write_wav("long.wav", 0.4 * np.sin(2 * np.pi * (220 + 40 * t) * t), sr)
        reply = self.invoke(wav, {"max_segments": 4, "min_segment_seconds": 2.0})
        self.assertIn("result", reply, reply)
        with open(reply["result"]["outputs"]["data"]["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertLessEqual(data["segment_count"], 4)
        for seg in data["segments"]:
            self.assertGreaterEqual(seg["duration"], 1.95)

    def test_invalid_settings_return_error(self):
        sr = 22050
        wav = self._write_wav("one.wav", np.zeros(sr), sr)
        self.assertIn("error", self.invoke(wav, {"max_segments": 1}))
        self.assertIn("error", self.invoke(wav, {"similarity_threshold": 1.2}))
