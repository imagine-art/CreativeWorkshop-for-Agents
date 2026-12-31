"""Tests for audio.restore.declip. A clean sound is cut here, so the missing peaks are known."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import soundfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import declip  # noqa: E402

FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "audio")
STEP = 1 / 32768


def notes(rate=44100, seconds=1.5):
    time = np.arange(round(rate * seconds)) / rate
    sound = sum(np.sin(2 * np.pi * f * time + p) / (k + 1) for k, (f, p) in enumerate(((220, 0), (277.2, 1), (659.3, 2), (1318, 4))))
    return 0.9 * sound / np.abs(sound).max()


def cut(sound, level, low=None):
    return np.round(np.clip(sound, -(low or level), level) / STEP) * STEP


def closeness(true, other, where):
    return 10 * np.log10((true[where] ** 2).sum() / ((other[where] - true[where]) ** 2).sum())


class DeclipTests(unittest.TestCase):
    def run_on(self, sound, rate=44100, **settings):
        with tempfile.TemporaryDirectory() as folder:
            result = declip.declip(np.atleast_2d(sound), rate, settings, folder)
            with open(result["report"]["path"], encoding="utf-8") as file:
                report = json.load(file)
            return soundfile.read(result["audio"]["path"], always_2d=True)[0].T, report

    def test_peaks_come_back_and_the_rest_is_untouched(self):
        speech, rate = soundfile.read(os.path.join(FIXTURES, "speech.flac"))
        for name, true, rate, gain in (("notes", notes(), 44100, 20), ("speech", speech[:rate * 4], rate, 10)):
            with self.subTest(name):
                true = 0.9 * true / np.abs(true).max()
                clipped = cut(true, np.quantile(np.abs(true), 0.96))
                new, mark = declip.repair(clipped[None], rate)
                new, mark = new[0], mark[0]
                self.assertGreater(mark.mean(), 0.03)
                np.testing.assert_array_equal(new[~mark], clipped[~mark])
                self.assertTrue((np.abs(new[mark]) >= np.abs(clipped[mark])).all())
                self.assertGreater(closeness(true, new, mark), closeness(true, clipped, mark) + gain)

    def test_each_side_and_channel_has_its_own_limit(self):
        true = notes()
        left, right = cut(true, 0.5, 0.7), np.round(true / STEP) * STEP
        new, mark = declip.repair(np.stack([left, right]), 44100)
        self.assertTrue(mark[0][(true > 0.5) | (true < -0.7)].all())                   # everything that was cut
        self.assertFalse(mark[0][(true < 0.4998) & (true > -0.6998)].any())            # and nothing else
        self.assertFalse(mark[1].any())
        np.testing.assert_array_equal(new[1], right)

    def test_one_gain_makes_room_and_the_report_says_so(self):
        true = notes() / 0.9 * 1.6                          # louder than a file can hold
        clipped = cut(true, 1 - STEP)
        out, report = self.run_on(np.stack([clipped, 0.25 * notes()]))
        self.assertLessEqual(np.abs(out).max(), 0.981)
        self.assertLess(report["gain_db"], -2)
        kept = np.abs(clipped) < 0.99
        np.testing.assert_allclose(out[0][kept], clipped[kept] * 10 ** (report["gain_db"] / 20), atol=6e-4)
        np.testing.assert_allclose(out[1], 0.25 * notes() * 10 ** (report["gain_db"] / 20), atol=2e-4)
        self.assertGreater(report["cut_peaks"], 100)

    def test_sound_that_was_not_cut_stays_the_same(self):
        time = np.arange(44100) / 44100
        for name, sound in (("notes", notes()), ("low", 0.8 * np.sin(2 * np.pi * 40 * time)), ("silence", np.zeros(44100))):
            with self.subTest(name):
                sound = np.round(sound / STEP) * STEP
                out, report = self.run_on(sound)
                np.testing.assert_array_equal(out[0], sound)
                self.assertEqual((report["rebuilt_samples"], report["gain_db"], report["first_seconds"]), (0, 0, None))

    def test_a_loud_recording_that_was_not_cut_is_turned_down_and_not_cut_here(self):
        loud = notes() / np.abs(notes()).max() * 1.6        # a float file can hold this, the new file cannot
        out, report = self.run_on(loud)
        self.assertEqual(report["rebuilt_samples"], 0)
        self.assertLess(report["gain_db"], -4)
        np.testing.assert_allclose(out[0], loud * 10 ** (report["gain_db"] / 20), atol=2e-3)

    def test_a_limit_can_be_named_when_the_flat_tops_are_blurred(self):
        true = notes()
        blurred = np.clip(true, -0.5, 0.5) + np.random.default_rng(2).normal(0, 0.002, true.size)
        self.assertEqual(self.run_on(blurred)[1]["rebuilt_samples"], 0)
        new, mark = declip.repair(blurred[None], 44100, 0.49)
        self.assertGreater(closeness(true, new[0], mark[0]), closeness(true, blurred, mark[0]) + 10)

    def test_what_cannot_be_repaired_is_refused(self):
        with self.assertRaises(declip.Stop) as stop:
            self.run_on(cut(notes(), 0.1))
        self.assertEqual(stop.exception.code, "audio.too-damaged")
        with self.assertRaises(declip.Stop) as stop:
            self.run_on(np.zeros(100))
        self.assertEqual(stop.exception.code, "audio.too-short")


if __name__ == "__main__":
    unittest.main()
