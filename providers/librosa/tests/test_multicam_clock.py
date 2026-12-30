"""Known-answer tests for camera clocks, with no estimator-derived truth."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mic_sync
from multicam_clock import ClipEvidence, fit_camera, measure_clip


RATE = mic_sync.RATE


def source(seconds, seed):
    rng = np.random.default_rng(seed)
    samples = seconds * RATE
    positions = np.arange(samples)
    envelope_times = np.arange(0, samples + RATE, RATE // 11)
    sound = np.zeros(samples, dtype=np.float32)
    for low, high in ((180, 450), (500, 1100), (1200, 2600), (2700, 5000)):
        noise = rng.standard_normal(samples, dtype=np.float32)
        bands = signal.butter(2, [low, high], btype="bandpass", fs=RATE, output="sos")
        gain = np.interp(positions, envelope_times, rng.random(len(envelope_times)) ** 3)
        sound += (0.15 * gain * signal.sosfilt(bands, noise)).astype(np.float32)
    return sound


def record(master, seconds, offset, speed, seed, noise=0.003):
    locations = offset * RATE + speed * np.arange(seconds * RATE)
    recorded = np.interp(locations, np.arange(len(master)), master, left=0, right=0)
    recorded += noise * np.random.default_rng(seed).standard_normal(len(recorded))
    return recorded.astype(np.float32)


def room(turns, distances, seed, echo=0.4):
    """What one microphone hears of two people who take turns in a room with an echo."""
    heard = np.zeros(len(turns[0]), dtype=np.float64)
    for person, (voice, metres) in enumerate(zip(turns, distances)):
        rng = np.random.default_rng(seed + person)
        delay = metres / 343 * RATE
        whole, part = int(delay), delay % 1
        path = np.zeros(int(echo * RATE) + 800)
        path[whole:whole + 2] = (1 - part) / metres, part / metres
        tail = np.arange(len(path) - whole - 40)
        path[whole + 40:] += 0.025 * rng.standard_normal(len(tail)) * 10 ** (-3 * tail / (echo * RATE))
        heard += signal.fftconvolve(voice, path)[:len(heard)]
    return heard.astype(np.float32)


class MulticamClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master = source(300, 172)

    def assert_clock(self, label, clock, length, offset, speed):
        times = np.linspace(0, length, 41)
        errors_ms = 1000 * np.abs(clock.picture_time(times) - (offset + speed * times))
        error_ms = float(errors_ms.max())
        print(f"{label}: start {errors_ms[0]:.3f}, middle {errors_ms[20]:.3f}, "
              f"end {errors_ms[-1]:.3f}, worst {error_ms:.3f} ms "
              f"at {times[int(errors_ms.argmax())]:.3f} s", flush=True)
        self.assertLessEqual(error_ms, 10.0)

    def test_three_angles_over_a_300_second_take(self):
        for name, offset, speed, seed in (
            ("first", 0, 1, 14),
            ("second", 0.437, 1.000400, 18),
            ("third", -0.281, 0.999350, 23),
        ):
            with self.subTest(angle=name):
                waveform = record(self.master, 300, offset, speed, seed)
                evidence = measure_clip(name, waveform, self.master)
                clock = fit_camera([evidence])[name]
                self.assert_clock(f"300 s {name}", clock, 300, offset, speed)

    def test_split_camera_shares_rate_between_short_clips(self):
        speed = 0.999350
        segments = [("third-01", 47, -0.281), ("third-02", 67, 53.0)]
        evidence = [
            measure_clip(name, record(self.master, length, offset, speed, number), self.master)
            for number, (name, length, offset) in enumerate(segments)
        ]
        clocks = fit_camera(evidence)
        self.assertEqual(clocks["third-01"].speed, clocks["third-02"].speed)
        for name, length, offset in segments:
            self.assert_clock(f"split {name} ({length} s)", clocks[name], length, offset, speed)

    def test_one_short_clip_estimates_drift(self):
        speed, offset = 1.000650, 21.123
        evidence = measure_clip("short", record(self.master, 37, offset, speed, 8), self.master)
        self.assert_clock("single short clip (37 s)", fit_camera([evidence])["short"], 37, offset, speed)

    def test_acoustic_delay_requires_positive_picture_nudge(self):
        true_picture_offset, delay = 12.0, 0.029
        recorded = record(self.master, 35, true_picture_offset - delay, 1.0, 3)
        evidence = measure_clip("distant", recorded, self.master)
        corrected = fit_camera([evidence], nudge=delay)["distant"]
        self.assert_clock("acoustic delay with positive nudge", corrected, 35, true_picture_offset, 1.0)
        wrong = fit_camera([evidence], nudge=-delay)["distant"]
        self.assertGreater(abs(wrong.picture_time(17) - (true_picture_offset + 17)), 0.050)

    def test_two_people_each_close_to_their_own_camera_in_a_room(self):
        # The sound path between the cameras changes with every turn, which is not a clock error.
        seconds, offset, speed = 90, 1.7, 1.00004
        turn = (np.arange(seconds * RATE) // (5 * RATE)) % 2
        voices = [source(seconds, 31 + person) * (turn == person) for person in (0, 1)]
        for far in (2.5, 4):
            with self.subTest(metres=far):
                reference = room(voices, (1, far), 100)
                camera = record(room(voices, (far, 1), 200), seconds - 4, offset, speed, 9)
                clock = fit_camera([measure_clip("guest", camera, reference)])["guest"]
                self.assert_clock(f"interview, {far} m", clock, seconds - 4, offset, speed)
                self.assertGreater(clock.sound_spread, 0.003)
                self.assertGreater(clock.uncertainty, 0.001)

    def test_an_echo_is_not_a_second_place(self):
        # Two rough guesses lead to the same place here; that is one answer, not two.
        seconds = 90
        turn = (np.arange(seconds * RATE) // (5 * RATE)) % 2
        voices = [source(seconds, 31 + person) * (turn == person) for person in (0, 1)]
        near = room(voices, (1, 2.5), 100)
        wide = record(room(voices, (4, 4.3), 200), seconds - 4, 1.7, 1.00004, 9)
        start, _, _, _ = mic_sync.locate(wide, near)
        self.assertAlmostEqual(start, 1.7, delta=0.012)

    def test_unrelated_recording_is_refused(self):
        with self.assertRaises(mic_sync.Stop):
            measure_clip("wrong-take", source(37, 180), self.master)

    def test_small_shared_region_cannot_certify_long_extrapolation(self):
        times = np.arange(1.0, 12.0, 2.0)
        jitter = np.array([0, 0.001, -0.001, 0.001, -0.001, 0])
        evidence = ClipEvidence("long", 180, times, times + 5 + jitter)
        with self.assertRaisesRegex(mic_sync.Stop, "estimated error"):
            fit_camera([evidence])


if __name__ == "__main__":
    unittest.main()
