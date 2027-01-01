"""Tests for audio.edit.fit-length. The music is made here, so where its parts return is known exactly."""
import functools
import json
import os
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np
import soundfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import fit_music  # noqa: E402

BEAT = 0.5                                                  # seconds: 120 beats per minute
BAR = 4 * BEAT
CHORDS = {"A": [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)],
          "B": [(50, 53, 57), (57, 60, 64), (52, 56, 59), (57, 60, 64)],
          "C": [(49, 53, 56), (51, 55, 58), (54, 58, 61), (56, 60, 63)]}


@functools.lru_cache
def song(parts, rate=22050):
    """Four bars per letter with drums, bass and chords, then a last chord that rings out. Stereo."""
    noise = np.random.default_rng(7).uniform(-1, 1, rate)
    sound = np.zeros((round((len(parts) * 4 * BAR + 3) * rate), 2))

    def add(at, notes, side):
        first = round(at * rate)
        sound[first:first + len(notes)] += notes[:, None] * np.array(side)

    def tone(note, seconds, fall):
        t = np.arange(round(seconds * rate)) / rate
        hz = 440 * 2 ** ((note - 69) / 12)
        rise = np.minimum(t / 0.005, 1) * np.minimum((seconds - t) / 0.02, 1)
        return rise * np.exp(-t * fall) * sum(np.sin(2 * np.pi * hz * n * t) / n ** 2 for n in (1, 2, 3))

    kick_t = np.arange(round(0.2 * rate)) / rate
    kick = np.sin(2 * np.pi * (50 * kick_t + 5 * (1 - np.exp(-30 * kick_t)))) * np.exp(-15 * kick_t)
    snare = noise[:round(0.15 * rate)] * np.exp(-np.arange(round(0.15 * rate)) / rate * 25)
    hat = np.diff(noise[:round(0.04 * rate)], prepend=0) * np.exp(-np.arange(round(0.04 * rate)) / rate * 80)
    for n, part in enumerate(parts):
        for bar, chord in enumerate(CHORDS[part]):
            begin = (4 * n + bar) * BAR
            for note in chord:
                add(begin, 0.09 * tone(note, BAR, 0.8), (1, 0.6))
            for beat in range(4):
                at = begin + beat * BEAT
                add(at, 0.18 * tone(chord[0] - 12, BEAT, 3), (0.8, 0.8))
                add(at, 0.35 * kick if beat % 2 == 0 else 0.2 * snare, (0.7, 0.7))
                add(at, 0.1 * hat, (0.3, 0.8))
                add(at + BEAT / 2, 0.1 * hat, (0.3, 0.8))
    for note in (45, 57, 60, 64):
        add(len(parts) * 4 * BAR, 0.15 * tone(note, 2.5, 1.5), (0.8, 0.8))
    return sound.astype(np.float32)


class FitMusicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.music = cls.save("song.wav", song("ABCABAB"))      # 59 seconds

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    @classmethod
    def save(cls, name, sound, rate=22050):
        path = os.path.join(cls.folder.name, name)
        soundfile.write(path, sound, rate)
        return path

    def fit(self, length, path=None, **settings):
        with tempfile.TemporaryDirectory() as out:
            made = fit_music.fit(path or self.music, {"length": length, "ending": "song", "keep_start": 0, "keep_end": 0,
                                                      **settings}, out)
            sound, rate = soundfile.read(made["audio"]["path"], always_2d=True)
            with open(made["report"]["path"], encoding="utf-8") as f:
                report = json.load(f)
        self.assertEqual(made["audio"]["props"], {"duration": round(len(sound) / rate, 3), "sample_rate": rate,
                                                  "channels": sound.shape[1]})
        return sound, rate, report

    def stopped(self, length, path=None, **settings):
        with self.assertRaises(fit_music.Stop) as caught:
            self.fit(length, path, **settings)
        self.assertTrue(caught.exception.fix)
        return caught.exception

    def assert_on_the_bar(self, report):
        for join in report["joins"]:
            bars = (join["continues_original_at"] - join["leaves_original_at"]) / BAR
            self.assertAlmostEqual(bars, round(bars), delta=0.002, msg=join)

    def test_shorter_and_longer_are_exact_and_stay_on_the_bar(self):
        for length in (27, 43, 75, 150):
            with self.subTest(length=length):
                sound, rate, report = self.fit(length)
                self.assertEqual(len(sound), length * rate)
                self.assertTrue(report["joins"])
                self.assert_on_the_bar(report)
                self.assertLessEqual(abs(report["speed_change_percent"]), 1)

    def test_joins_lead_to_the_same_music(self):
        """Eight bars of the song are gone without a trace: what is left is the song without them."""
        whole = song("ABCABAB")
        sound, rate, report = self.fit(43)
        self.assertEqual(report["speed_change_percent"], 0)
        gone = 0
        for join in report["joins"]:
            gone += join["continues_original_at"] - join["leaves_original_at"]
            at, there = round((join["at"] + 0.1) * rate), round((join["continues_original_at"] + 0.1) * rate)
            np.testing.assert_allclose(sound[at:at + rate], whole[there:there + rate], atol=0.02)
        self.assertAlmostEqual(gone, 16, delta=0.01)

    def test_start_and_ending_are_the_songs_own(self):
        whole = song("ABCABAB")
        sound, rate, _ = self.fit(27)
        np.testing.assert_allclose(sound[:3 * rate], whole[:3 * rate], atol=1e-3)
        np.testing.assert_allclose(sound[-3 * rate:-rate], whole[-3 * rate:-rate], atol=0.02)

    def test_joins_do_not_click(self):
        whole = song("ABCABAB")
        usual = np.abs(np.diff(whole, 2, axis=0)).max()
        sound, _, _ = self.fit(75)
        self.assertLessEqual(np.abs(np.diff(sound, 2, axis=0)).max(), 1.1 * usual)

    def test_parts_to_keep_are_kept(self):
        _, _, report = self.fit(43, keep_start=20, keep_end=12)
        first = report["joins"][0]
        self.assertGreaterEqual(first["leaves_original_at"], 20 - BEAT)
        self.assertLessEqual(report["joins"][-1]["continues_original_at"], 59 - 12)

    def test_length_between_two_bars(self):
        """A fraction of a beat is made up by speed, and the rest by quiet after the ending."""
        sound, rate, report = self.fit(43.3)
        self.assertEqual(len(sound), round(43.3 * rate))
        self.assertTrue(report["speed_change_percent"])
        self.assertLessEqual(abs(report["speed_change_percent"]), 1)
        self.assertLessEqual(report["silence_at_end_seconds"], 1.5)

    def test_same_length_stays_as_it_is(self):
        whole = song("ABCABAB")
        sound, rate, report = self.fit(59)
        self.assertEqual(report["joins"], [])
        np.testing.assert_allclose(sound[:58 * rate], whole[:58 * rate], atol=1e-3)

    def test_fade_cannot_discard_a_protected_ending(self):
        self.assertEqual(self.stopped(30, ending="fade", keep_end=12).code, "setting.invalid")

    def test_fade_works_at_any_length_and_falls_silent(self):
        for length in (13.7, 90.2):
            sound, rate, report = self.fit(length, ending="fade")
            self.assertEqual(len(sound), round(length * rate))
            self.assertEqual(report["speed_change_percent"], 0)
            self.assert_on_the_bar(report)
            self.assertGreater(np.abs(sound[-4 * rate:-3 * rate]).max(), 10 * np.abs(sound[-rate // 20:]).max())

    def test_fade_near_the_songs_own_length(self):
        for length in (57, 58.5, 60):
            sound, rate, report = self.fit(length, ending="fade")
            self.assertEqual((len(sound), report["joins"]), (length * rate, []))

    def test_music_that_never_returns_is_refused_with_lengths_that_work(self):
        rng, rate = np.random.default_rng(3), 22050
        steps = []                                          # every beat has other notes and another colour
        for n in range(80):
            t = np.arange(rate // 2) / rate
            shape = np.exp(-t * rng.uniform(1, 12)) * np.minimum(t / 0.005, 1)
            steps.append(shape * sum(np.sin(2 * np.pi * hz * t) for hz in rng.uniform(80, 5000, 3)) * rng.uniform(0.02, 0.3))
        path = self.save("other.wav", np.concatenate(steps))
        stop = self.stopped(25, path)
        self.assertEqual(stop.code, "audio.no-smooth-join")
        self.assertIn("about 40 seconds would work", str(stop))
        self.assertIn("fade", stop.fix)
        self.assertEqual(len(self.fit(25, path, ending="fade")[0]), 25 * rate)

    def test_unusable_input_is_refused(self):
        rate = 22050
        self.assertEqual(self.stopped(30, self.save("silent.wav", np.zeros(rate * 40))).code, "audio.silent")
        self.assertEqual(self.stopped(30, self.save("short.wav", song("A")[:4 * rate])).code, "audio.no-beat")
        self.assertEqual(self.stopped(30, keep_start=20, keep_end=10).code, "setting.invalid")
        text = os.path.join(self.folder.name, "words.mp3")
        with open(text, "w") as f:
            f.write("not a sound")
        self.assertEqual(self.stopped(30, text).code, "audio.no-sound")

    def test_a_zero_frame_recording_is_silent_not_a_crash(self):
        from unittest.mock import patch
        # A structurally valid WAV with no frames decodes to an empty array, in either channel shape.
        for empty in (np.zeros((0, 2), dtype="float32"), np.zeros((0,), dtype="float32")):
            self.assertEqual(fit_music._without_silence(empty, 22050).shape[0], 0)
        empty = np.zeros((0, 2), dtype="float32")
        with patch.object(fit_music, "_read", return_value=(empty, 22050)):
            self.assertEqual(self.stopped(30, "empty.wav").code, "audio.silent")

    def test_opposite_channels_and_other_rates(self):
        left = song("ABAB", 44100)[:, 0]
        path = self.save("mirrored.flac", np.stack([left, -left], axis=1), 44100)
        sound, rate, report = self.fit(19, path)
        self.assertEqual((rate, len(sound), sound.shape[1]), (44100, 19 * 44100, 2))
        self.assert_on_the_bar(report)
        np.testing.assert_allclose(sound[:, 0], -sound[:, 1], atol=1e-5)

    def test_m4a_through_the_adapter(self):
        path = os.path.join(self.folder.name, "song.m4a")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", self.music, "-c:a", "aac", path], check=True)
        settings = {"length": 43, "ending": "song", "keep_start": 0, "keep_end": 0}
        with tempfile.TemporaryDirectory() as out:
            lines = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": "invoke", "params": {
                "capability": "audio.edit.fit-length@1", "inputs": {"audio": {"path": path, "format": "m4a"}},
                "settings": {**settings, **change}, "output_dir": out}}) + "\n" for n, change in enumerate([{}, {"keep_end": 50}]))
            done = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(os.path.dirname(HERE), "src", "adapter.py")],
                                  input=lines, capture_output=True, text=True, encoding="utf-8")
            good, bad = (json.loads(line) for line in done.stdout.splitlines())
            self.assertEqual(list(good["result"]["outputs"]), ["audio", "report"])
            self.assertEqual(soundfile.info(good["result"]["outputs"]["audio"]["path"]).duration, 43)
        self.assertEqual(bad["error"]["data"]["code"], "setting.invalid")


if __name__ == "__main__":
    unittest.main()
