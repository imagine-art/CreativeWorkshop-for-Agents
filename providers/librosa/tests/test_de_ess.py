"""Tests for audio.restore.de-ess. Voice and hiss are made here, so what should change is known exactly."""
import os
import sys
import tempfile
import time
import unittest

import numpy as np
import soundfile
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import de_ess  # noqa: E402

RATE = 44100
HISSES = [(1.0, 1.12), (2.0, 2.1), (3.0, 3.15)]


def db(sound):
    return 10 * np.log10(np.mean(np.square(sound)) + 1e-20)


def between(sound, start, end, rate=RATE):
    return sound[round(start * rate):round(end * rate)]


def voice(rate=RATE):
    """Four seconds of a tone with overtones that pauses for every hiss."""
    at = np.arange(4 * rate) / rate
    sound = 0.1 * sum(np.sin(2 * np.pi * 150 * n * at) / n for n in range(1, 20))
    for start, end in HISSES:
        sound[(at >= start - 0.02) & (at < end + 0.02)] = 0
    return sound


def hiss(level, rate=RATE):
    """Noise above 5.5 kHz during every hiss, at a level in dB."""
    noise = signal.sosfilt(signal.butter(8, 5500, "highpass", fs=rate, output="sos"), np.random.default_rng(3).normal(size=4 * rate))
    noise *= 10 ** ((level - db(noise)) / 20)
    at, on = np.arange(4 * rate) / rate, np.zeros(4 * rate)
    for start, end in HISSES:
        on[(at >= start) & (at < end)] = 1
    return noise * on


class DeEssTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.voice = voice()
        self.level = db(self.voice[np.abs(self.voice) > 0])

    def soften(self, sound, rate=RATE, **settings):
        path = os.path.join(self.folder, "in.wav")
        soundfile.write(path, sound, rate, subtype="FLOAT")
        result = de_ess.soften(path, settings, self.folder)["audio"]
        made, made_rate = soundfile.read(result["path"])
        self.assertEqual((made.shape, made_rate), (sound.shape, rate))
        return made, result["props"]

    def test_turns_a_sharp_s_down_to_the_limit(self):
        sharp = self.voice + hiss(self.level)
        for limit in (-6, -9, -14):
            made, props = self.soften(sharp, limit=limit, max_reduction=30)
            self.assertEqual(props["sounds_softened"], 3)
            for start, end in HISSES:
                self.assertAlmostEqual(db(between(made, start + 0.02, end - 0.02)), self.level + limit, delta=2)

    def test_leaves_the_voice_as_it_is(self):
        made, _ = self.soften(self.voice + hiss(self.level))
        for start, end in ((0, 0.95), (1.2, 1.95), (2.2, 2.95), (3.25, 4)):
            np.testing.assert_allclose(between(made, start, end), between(self.voice, start, end), atol=1e-6)

    def test_leaves_a_recording_above_full_scale_as_it_is(self):
        loud = self.voice * (1.5 / np.abs(self.voice).max())        # a 32-bit float recorder keeps peaks above 1
        made, props = self.soften(loud)
        self.assertEqual(props["sounds_softened"], 0)
        np.testing.assert_allclose(made, loud, atol=1e-6)

    def test_peaks_stay_float_after_softening_a_stereo_voice(self):
        loud = (self.voice + hiss(self.level)) * (1.8 / np.abs(self.voice).max())
        source = np.column_stack((loud, loud / 2))
        made, props = self.soften(source)
        self.assertEqual(props["sounds_softened"], len(HISSES))
        path = os.path.join(self.folder, "softened.wav")
        self.assertEqual(soundfile.info(path).subtype, "FLOAT")
        np.testing.assert_allclose(made[:RATE // 2], source[:RATE // 2], atol=1e-6)
        self.soften(self.voice / np.abs(self.voice).max())
        self.assertEqual(soundfile.info(path).subtype, "PCM_24")

    def test_float_output_does_not_record_the_time_of_export(self):
        loud = self.voice * (1.5 / np.abs(self.voice).max())

        def export():
            self.soften(loud)
            with open(os.path.join(self.folder, "softened.wav"), "rb") as f:
                return f.read()

        first = export()
        time.sleep(1.1)
        self.assertTrue(first == export(), "two exports of the same samples must be identical")

    def test_leaves_a_soft_s_alone(self):
        sound = self.voice + hiss(self.level - 15)
        made, props = self.soften(sound)
        self.assertEqual((props["sounds_softened"], props["most_reduction_db"]), (0, 0))
        np.testing.assert_allclose(made, sound, atol=1e-6)

    def test_never_takes_away_more_than_allowed(self):
        sharp = self.voice + hiss(self.level + 6)
        made, props = self.soften(sharp, limit=-30, max_reduction=5)
        self.assertAlmostEqual(db(between(sharp, 2.02, 2.08)) - db(between(made, 2.02, 2.08)), 5, delta=0.5)
        self.assertLessEqual(props["most_reduction_db"], 5)

    def test_does_not_depend_on_how_loud_the_recording_is(self):
        sharp = self.voice + hiss(self.level)
        made, _ = self.soften(sharp)
        quiet, _ = self.soften(sharp * 0.05)
        np.testing.assert_allclose(quiet / 0.05, made, atol=1e-4)

    def test_a_second_time_changes_little(self):
        made, _ = self.soften(self.voice + hiss(self.level), max_reduction=30)
        again, _ = self.soften(made, max_reduction=30)
        self.assertLess(db(again - made), db(made) - 25)

    def test_only_the_hiss_of_a_mixed_sound_is_turned_down(self):
        at = np.arange(4 * RATE) / RATE
        low = 0.01 * np.sin(2 * np.pi * 1000 * at)
        made, _ = self.soften(self.voice + hiss(self.level) + low)
        kept = np.abs(np.fft.rfft(between(made, 3.02, 3.12) * np.hanning(4410)))[100]
        self.assertAlmostEqual(kept / (0.01 * np.hanning(4410).sum() / 2), 1, delta=0.05)

    def test_both_channels_change_together(self):
        sharp = self.voice + hiss(self.level)
        made, props = self.soften(np.stack([sharp, 0.5 * sharp], axis=1))
        self.assertEqual(props["channels"], 2)
        np.testing.assert_allclose(made[:, 1], 0.5 * made[:, 0], atol=1e-6)

    def test_the_seams_of_long_recordings_are_not_heard(self):
        shift = 10 * round(RATE / de_ess.STEPS)         # whole measuring steps; every hiss now has a full second in it
        sharp = np.roll(self.voice + hiss(self.level), -shift)
        whole, props = self.soften(sharp)
        self.assertEqual(props["sounds_softened"], 3)
        self.addCleanup(setattr, de_ess, "BLOCK", de_ess.BLOCK)
        de_ess.BLOCK = 1
        parts, _ = self.soften(sharp)
        np.testing.assert_allclose(parts, whole, atol=1e-6)

    def test_says_what_is_wrong(self):
        for code, sound, rate in (("audio.no-highs", voice(8000), 8000), ("audio.silent", np.zeros(RATE), RATE)):
            with self.subTest(code), self.assertRaises(de_ess.Stop) as caught:
                self.soften(sound, rate)
            self.assertEqual(caught.exception.code, code)


if __name__ == "__main__":
    unittest.main()
