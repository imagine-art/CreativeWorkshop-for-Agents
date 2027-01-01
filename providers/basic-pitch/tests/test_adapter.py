"""Runs inside the provider's own environment:  .cw/envs/basic-pitch/bin/python -I providers/basic-pitch/tests/test_adapter.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np
import soundfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(ROOT, "providers", "basic-pitch", "src", "adapter.py")
SONG = os.path.join(ROOT, "conformance", "fixtures", "audio", "music.ogg")
DEFAULTS = {"sensitivity": 0.5, "shortest_note": 0.13, "min_hz": 27.5, "max_hz": 4187}
RATE = 44100
MELODY = [(60, 0.25, 0.45), (62, 0.75, 0.45), (64, 1.25, 0.45), (67, 1.75, 0.9)]        # MIDI note, start, length
CHORDS = [(60, 0.25, 1.2), (64, 0.25, 1.2), (67, 0.25, 1.2), (57, 1.75, 1.2), (60, 1.75, 1.2), (65, 1.75, 1.2)]


def play(score, seconds=3.2):
    """The notes on something like a plucked string, with overtones."""
    sound = np.zeros(int(RATE * seconds))
    for note, start, length in score:
        t = np.arange(int(RATE * length)) / RATE
        hz = 440 * 2 ** ((note - 69) / 12)
        tone = 0.25 * np.exp(-2.5 * t) * sum(np.sin(2 * np.pi * hz * k * t) / k ** 1.5
                                             for k in range(1, 8) if hz * k < RATE / 2)
        tone[:200] *= np.linspace(0, 1, 200)
        tone[-400:] *= np.linspace(1, 0, 400)
        first = int(start * RATE)
        sound[first:first + len(tone)] += tone
    return sound


class BasicPitchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        proc = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                              text=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # Like the engine, skip what a library prints between the replies.
        return [json.loads(line) for line in proc.stdout.splitlines() if line.startswith('{"jsonrpc"')]

    def invoke(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "audio.transcribe.notes@1", "settings": {**DEFAULTS, **settings},
            "inputs": {"audio": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def recording(self, sound, name="take.wav"):
        path = os.path.join(self.tmp, name)
        soundfile.write(path, sound, RATE, subtype="FLOAT")
        return path

    def report(self, path, **settings):
        output = self.invoke(path, **settings)["result"]["outputs"]["notes"]
        with open(output["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(output["props"]["note_count"], report["note_count"])
        self.assertEqual(report["note_count"], len(report["notes"]))
        self.assertEqual("warnings" in output["props"], not report["notes"])
        self.assertEqual(os.listdir(os.path.dirname(output["path"])), ["notes.json"])
        return report

    def assertPlayed(self, report, score):
        heard = sorted((n["note"], n["start"], n["duration"]) for n in report["notes"])
        self.assertEqual([n[0] for n in heard], [n[0] for n in sorted(score)])
        for (_, start, length), (_, true_start, true_length) in zip(heard, sorted(score)):
            self.assertAlmostEqual(start, true_start, delta=0.05)
            self.assertAlmostEqual(length, true_length, delta=0.1)

    def test_describe(self):
        self.assertEqual(self.call({"method": "describe"})[0]["result"]["bindings"], ["audio.transcribe.notes@1"])

    def test_a_melody_is_written_down_in_order(self):
        report = self.report(self.recording(play(MELODY)))
        self.assertPlayed(report, MELODY)
        self.assertEqual([n["name"] for n in report["notes"]], ["C4", "D4", "E4", "G4"])
        self.assertAlmostEqual(report["duration_sec"], 3.2, places=2)
        for note in report["notes"]:
            self.assertTrue(1 <= note["velocity"] <= 127)

    def test_chords_in_every_kind_of_file(self):
        chords = play(CHORDS)
        self.assertPlayed(self.report(self.recording(np.column_stack([chords, -chords]))), CHORDS)      # mirrored stereo
        self.assertPlayed(self.report(self.recording(chords * 0.003)), CHORDS)                          # very quiet
        m4a = os.path.join(self.tmp, "take.m4a")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", self.recording(chords), m4a], check=True)
        self.assertPlayed(self.report(m4a), CHORDS)

    def test_notes_stay_in_time_in_a_long_recording(self):
        report = self.report(self.recording(np.tile(play(CHORDS), 20)))
        last = [n for n in report["notes"] if n["start"] > 19 * 3.2 + 1]
        self.assertPlayed({"notes": last}, [(note, start + 19 * 3.2, length) for note, start, length in CHORDS[3:]])

    def test_the_range_includes_both_of_its_ends(self):
        take = self.recording(play(MELODY))
        kept = self.report(take, min_hz=293.66, max_hz=329.63)["notes"]
        self.assertEqual([n["name"] for n in kept], ["D4", "E4"])
        ends = self.report(self.recording(play([(21, 0.2, 1), (108, 1.5, 1)])))["notes"]
        self.assertEqual({n["name"] for n in ends}, {"A0", "C8"})

    def test_notes_just_outside_the_range_are_left_out(self):
        take = self.recording(play([(69, 0.25, 0.9), (70, 1.25, 0.9), (71, 2.25, 0.9)]))         # 440, 466.16 and 493.88 Hz
        self.assertEqual([n["name"] for n in self.report(take)["notes"]], ["A4", "A#4", "B4"])
        self.assertEqual([n["name"] for n in self.report(take, min_hz=450, max_hz=490)["notes"]], ["A#4"])

    def test_an_empty_range_is_explained(self):
        take = self.recording(play(MELODY))
        for low, high in ((1000, 100), (450, 460)):
            error = self.invoke(take, min_hz=low, max_hz=high)["error"]
            self.assertEqual(error["data"]["code"], "setting.invalid")

    def test_short_notes_and_unclear_notes_can_be_left_out(self):
        take = self.recording(play(MELODY))
        self.assertEqual([n["name"] for n in self.report(take, shortest_note=0.7)["notes"]], ["G4"])
        few, some, many = (self.report(SONG, sensitivity=s)["note_count"] for s in (0.2, 0.5, 0.8))
        self.assertLess(few, some)
        self.assertLess(some, many)

    def test_silence_and_very_short_sounds_have_no_notes(self):
        tick = 0.3 * np.sin(np.arange(3000) * 0.06)
        for sound in (np.zeros(RATE), tick[:1], tick[:700], tick[:1800], tick):
            self.assertEqual(self.report(self.recording(sound))["notes"], [])

    def test_a_file_without_sound_is_refused(self):
        path = os.path.join(self.tmp, "notes.wav")
        with open(path, "w", encoding="utf-8") as f:
            f.write("not a recording")
        self.assertIn("no sound could be read", self.invoke(path)["error"]["message"])

    def test_unknown_requests_get_an_error(self):
        unknown, other = self.call({"method": "sing"}, {"method": "invoke", "params": {
            "capability": "audio.analyze.pitch@1", "inputs": {}, "settings": {}, "output_dir": self.tmp}})
        self.assertEqual(unknown["error"]["data"]["code"], "protocol.unknown-method")
        self.assertEqual(other["error"]["data"]["code"], "provider.unsupported")


if __name__ == "__main__":
    unittest.main()
