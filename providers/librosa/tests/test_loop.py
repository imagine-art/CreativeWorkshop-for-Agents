"""Tests for audio.edit.loop. The sounds are made here, so what a perfect loop is, is known exactly."""
import os
import sys
import tempfile
import unittest

import numpy as np
import soundfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
import loop  # noqa: E402
from test_fit_music import BAR, song  # noqa: E402

RATE = 22050


def rain(seconds, seed=1):
    """Steady stereo noise with no two moments alike."""
    noise = np.random.default_rng(seed).normal(0, 0.1, (round(seconds * RATE), 2))
    return ((noise + np.roll(noise, 1, axis=0) + np.roll(noise, 2, axis=0)) / 2).astype(np.float32)


def level(sound):
    return 20 * np.log10(np.sqrt((sound ** 2).mean()))


class LoopTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def loop(self, sound, rate=RATE, **settings):
        path = os.path.join(self.folder, "in.wav")
        soundfile.write(path, sound, rate, subtype="FLOAT")
        with tempfile.TemporaryDirectory() as out:
            made = loop.make(path, settings, out)["audio"]
            result, result_rate = soundfile.read(made["path"], always_2d=True)
        self.assertEqual(result_rate, rate)
        self.assertEqual(made["props"]["duration"], round(len(result) / rate, 3))
        return result, made["props"]

    def stopped(self, sound, **settings):
        with self.assertRaises(loop.Stop) as caught:
            self.loop(sound, **settings)
        self.assertTrue(caught.exception.fix)
        return caught.exception.code

    def test_the_last_sample_leads_to_the_first(self):
        """Where the loop starts again, the recording simply goes on."""
        source = rain(10)
        made, props = self.loop(source, overlap=2)
        seam = len(made)
        np.testing.assert_allclose(made[-RATE:], source[seam - RATE:seam], atol=1e-4)
        np.testing.assert_allclose(made[:20], source[seam:seam + 20], atol=0.002)
        self.assertAlmostEqual(props["duration"], 8, delta=0.06)
        self.assertEqual(props["fade_seconds"], 2)

    def test_the_middle_is_untouched(self):
        source = rain(10)
        made, _ = self.loop(source, overlap=2)
        np.testing.assert_allclose(made[2 * RATE:], source[2 * RATE:len(made)], atol=1e-4)

    def test_noise_stays_as_loud_during_the_fade(self):
        made, _ = self.loop(rain(12), overlap=4)
        for second in range(4):
            self.assertAlmostEqual(level(made[second * RATE:(second + 1) * RATE]), level(made[5 * RATE:]), delta=0.5)

    def test_a_steady_tone_does_not_cancel_itself(self):
        """The end is out of step with the beginning by half a wave, which a plain fade would turn into a hole."""
        for hz in (55, 440):
            t = np.arange(round((6 + 0.5 / hz) * RATE)) / RATE
            made, _ = self.loop(0.3 * np.sin(2 * np.pi * hz * t), overlap=1)
            twice = np.concatenate([made, made])[:, 0]
            blocks = twice[:len(twice) // 2205 * 2205].reshape(-1, 2205)
            levels = np.sqrt((blocks ** 2).mean(axis=1))
            self.assertLess(20 * np.log10(levels.max() / levels.min()), 0.6)

    def test_silence_and_fades_at_the_ends_are_left_out(self):
        source = rain(12)
        ramp = np.linspace(0, 1, RATE)[:, None]
        source[:RATE] *= ramp
        source[-RATE:] *= ramp[::-1]
        source = np.concatenate([np.zeros((RATE // 2, 2)), source, np.zeros((RATE // 2, 2))])
        made, _ = self.loop(source, overlap=1)
        twice = np.concatenate([made, made])
        around = twice[len(made) - RATE // 4:len(made) + RATE // 4]
        self.assertAlmostEqual(level(around), level(made[3 * RATE:6 * RATE]), delta=2)

    def test_quiet_moments_are_not_mistaken_for_fades(self):
        source = 0.01 * rain(10)
        source[4 * RATE:5 * RATE] *= 60                     # one loud wave in a quiet recording
        made, _ = self.loop(source, overlap=1)
        self.assertGreater(len(made), 8.8 * RATE)

    def test_a_long_overlap_becomes_a_third_of_the_sound(self):
        made, props = self.loop(rain(3), overlap=30)
        self.assertAlmostEqual(props["fade_seconds"], 1, delta=0.01)
        self.assertAlmostEqual(len(made) / RATE, 2, delta=0.06)

    def test_repeats_are_the_same_round(self):
        once, _ = self.loop(rain(4), overlap=1)
        made, props = self.loop(rain(4), overlap=1, repeats=3)
        np.testing.assert_array_equal(made, np.concatenate([once] * 3))
        self.assertEqual(props["round_seconds"], round(len(once) / RATE, 3))

    def test_music_loops_on_whole_bars_into_the_same_music(self):
        for parts, rate in (("ABCAB", RATE), ("ABAB", 44100)):
            with self.subTest(parts=parts):
                source = song(parts, rate)
                made, _ = self.loop(source, rate, style="music")
                bars = len(made) / rate / BAR
                self.assertAlmostEqual(bars, round(bars), delta=0.002)
                self.assertGreaterEqual(round(bars), 4)
                usual = np.abs(np.diff(source, 2, axis=0)).max()
                self.assertLessEqual(np.abs(np.diff(np.concatenate([made, made]), 2, axis=0)).max(), 1.1 * usual)
                # the first beats of the next round are the ones that followed in the song
                piece = source[:, 0]
                start = loop.fit_music._likeness(made[rate // 4:rate // 2, 0], piece[:len(piece) - len(made)]).argmax() - rate // 4
                follows = source[start + len(made):][rate // 4:rate]
                np.testing.assert_allclose(made[rate // 4:rate], follows, atol=0.02)

    def test_music_as_long_as_asked(self):
        made, _ = self.loop(song("ABCABAB"), style="music", shortest=30)
        self.assertGreaterEqual(len(made) / RATE, 29.8)

    def test_unusable_input_is_refused(self):
        self.assertEqual(self.stopped(np.zeros(RATE)), "audio.silent")
        self.assertEqual(self.stopped(rain(0.05)), "audio.too-short")
        self.assertEqual(self.stopped(song("AB"), style="music", shortest=600), "audio.no-smooth-join")
        self.assertEqual(self.stopped(rain(10), repeats=1000), "setting.invalid")


if __name__ == "__main__":
    unittest.main()
