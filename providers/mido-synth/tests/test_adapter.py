"""Provider tests for Mido-synth MIDI to WAV synthesis adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import mido
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
MELODY_JSON = os.path.join(ROOT, "conformance", "fixtures", "data", "melody.json")
MELODY_MID = os.path.join(ROOT, "conformance", "fixtures", "midi", "melody.mid")
CW = os.path.join(ROOT, "bin", "cw")


class MidoSynthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cw-mido-synth-")
        self.mid_path = os.path.join(self.tmp, "song.mid")
        mid = mido.MidiFile(ticks_per_beat=480)

        t_mel = mido.MidiTrack()
        t_mel.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
        t_mel.append(mido.Message("program_change", channel=0, program=0, time=0))
        t_mel.append(mido.Message("control_change", channel=0, control=10, value=20, time=0))
        for note in (60, 64, 67, 72):
            t_mel.append(mido.Message("note_on", channel=0, note=note, velocity=100, time=0))
            t_mel.append(mido.Message("note_off", channel=0, note=note, velocity=0, time=240))
        mid.tracks.append(t_mel)

        t_drums = mido.MidiTrack()
        t_drums.append(mido.Message("note_on", channel=9, note=36, velocity=110, time=0))
        t_drums.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=240))
        t_drums.append(mido.Message("note_on", channel=9, note=38, velocity=100, time=240))
        t_drums.append(mido.Message("note_off", channel=9, note=38, velocity=0, time=240))
        mid.tracks.append(t_drums)
        mid.save(self.mid_path)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _call(self, path, port="midi", **settings):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        fmt = os.path.splitext(path)[1].lstrip(".").lower() or "mid"
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "audio.synthesize.midi@1",
                "inputs": {port: {"path": path, "format": fmt}},
                "settings": settings,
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

    def test_synthesizes_smf_midi_with_audio_energy_and_determinism(self):
        r1 = self._call(self.mid_path, sample_rate=44100)
        r2 = self._call(self.mid_path, sample_rate=44100)
        self.assertIn("result", r1)
        out1 = r1["result"]["outputs"]["audio"]
        out2 = r2["result"]["outputs"]["audio"]
        self.assertEqual(out1["props"]["source_kind"], "midi")
        self.assertEqual(out1["props"]["note_count"], 6)
        with wave.open(out1["path"], "rb") as wf:
            self.assertEqual(wf.getnchannels(), 2)
            self.assertEqual(wf.getframerate(), 44100)
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2)
            rms = float(np.sqrt(np.mean((samples / 32768.0) ** 2)))
            self.assertGreater(rms, 0.02)
        with open(out1["path"], "rb") as f1, open(out2["path"], "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_tempo_scale_and_instrument_override_affect_output(self):
        normal = self._call(self.mid_path, sample_rate=22050, tempo_scale=1.0, instrument="piano")["result"]["outputs"]["audio"]
        fast = self._call(self.mid_path, sample_rate=22050, tempo_scale=2.0, instrument="strings")["result"]["outputs"]["audio"]
        self.assertLess(fast["props"]["duration"], normal["props"]["duration"])

    def test_synthesizes_json_melody_fixture(self):
        resp = self._call(MELODY_JSON, port="score", sample_rate=48000, reverb=0.2)
        self.assertIn("result", resp)
        props = resp["result"]["outputs"]["audio"]["props"]
        self.assertEqual(props["source_kind"], "json")
        self.assertEqual(props["sample_rate"], 48000)
        self.assertEqual(props["note_count"], 8)

    def test_cli_synthesizes_midi_file_from_disk(self):
        out = os.path.join(self.tmp, "from-cli.wav")
        env = os.environ.copy()
        env["PATH"] = os.path.join(ROOT, ".cw", "bin") + os.pathsep + env.get("PATH", "")
        proc = subprocess.run(
            [CW, "run", "audio.synthesize.midi", MELODY_MID, "-o", out],
            capture_output=True, text=True, encoding="utf-8", env=env, cwd=self.tmp,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertTrue(os.path.isfile(out))
        with wave.open(out, "rb") as wf:
            self.assertEqual(wf.getnchannels(), 2)
            self.assertGreater(wf.getnframes(), 0)

    def test_rejects_empty_score_and_invalid_settings(self):
        empty = os.path.join(self.tmp, "empty.json")
        with open(empty, "w", encoding="utf-8") as fh:
            json.dump({"notes": []}, fh)
        self.assertIn("error", self._call(empty, port="score"))
        self.assertIn("error", self._call(self.mid_path, sample_rate=12345))
        self.assertIn("error", self._call(self.mid_path, instrument="kazoo"))
        self.assertIn("error", self._call(self.mid_path, tempo_scale=10.0))


if __name__ == "__main__":
    unittest.main()
