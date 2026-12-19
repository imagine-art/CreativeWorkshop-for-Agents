"""Provider tests for librosa adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
WAV = os.path.join(ROOT, "conformance", "fixtures", "audio", "tone.wav")


class LibrosaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        proc = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                              text=True, encoding="utf-8", env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def invoke(self, cap, settings=None, path=WAV):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"audio": {"path": path, "format": "wav"}}, "output_dir": out_dir,
        }})[0]

    def test_beats_tempo_and_pitch(self):
        beats = self.invoke("audio.analyze.beats@1")["result"]["outputs"]["beats"]
        self.assertIn("tempo_bpm", beats["props"])
        repeated = self.invoke("audio.analyze.beats@1")["result"]["outputs"]["beats"]
        self.assertEqual(repeated["props"], beats["props"])

        tempo = self.invoke("audio.analyze.tempo@1")["result"]["outputs"]["tempo"]
        self.assertIn("bpm", tempo["props"])

        pitch = self.invoke("audio.analyze.pitch@1", {"min_hz": 100, "max_hz": 1000})["result"]["outputs"]["pitch"]
        self.assertGreater(pitch["props"]["voiced_frames"], 0)
        self.assertGreater(pitch["props"]["median_hz"], 400)

    def test_pitch_includes_all_frames(self):
        path = os.path.join(self.tmp, "long.wav")
        with wave.open(WAV) as src, wave.open(path, "wb") as dst:
            dst.setparams(src.getparams())
            dst.writeframes(src.readframes(src.getnframes()) * 9)
        res = self.invoke("audio.analyze.pitch@1", {"min_hz": 200, "max_hz": 800}, path)
        with open(res["result"]["outputs"]["pitch"]["path"]) as f:
            report = json.load(f)
        self.assertGreater(report["total_frames"], 500)
        self.assertEqual(len(report["frames"]), report["total_frames"])


if __name__ == "__main__":
    unittest.main()
