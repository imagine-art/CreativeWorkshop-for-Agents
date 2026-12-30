"""Offline synthetic tests for bounded mono compatibility analysis."""
import json
import math
import os
import struct
import sys
import tempfile
import unittest
import wave
from unittest.mock import patch

import imageio_ffmpeg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))
import mono_compat  # noqa: E402


class SplitStream:
    def __init__(self, payload, sizes, interrupt=False):
        self.payload = payload
        self.sizes = sizes
        self.position = self.reads = 0
        self.interrupt = interrupt
        self.closed = False

    def read(self, size):
        if self.interrupt and self.reads == 1:
            raise KeyboardInterrupt
        limit = self.sizes[self.reads % len(self.sizes)]
        self.reads += 1
        part = self.payload[self.position:self.position + min(size, limit)]
        self.position += len(part)
        return part

    def close(self):
        self.closed = True


class FakeDecoder:
    def __init__(self, payload, sizes=(8192,), returncode=0, interrupt=False):
        self.stdout = SplitStream(payload, sizes, interrupt)
        self.returncode = returncode
        self.killed = False
        self.waited = 0

    def wait(self):
        self.waited += 1
        return self.returncode

    def poll(self):
        return self.returncode if self.waited else None

    def kill(self):
        self.killed = True
        self.returncode = -9


class MonoCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, "audio.wav")

    def write(self, frames, channels=2, rate=1000):
        with wave.open(self.path, "wb") as output:
            output.setnchannels(channels)
            output.setsampwidth(2)
            output.setframerate(rate)
            for values in frames:
                output.writeframesraw(struct.pack("<" + "h" * channels, *values))

    def run_analysis(self, channels=2, rate=1000, **settings):
        report = mono_compat.analyze(imageio_ffmpeg.get_ffmpeg_exe(), self.path,
                                     channels, rate, settings)
        json.dumps(report, allow_nan=False)
        return report

    def fake_analysis(self, decoder, channels=2, rate=10, **settings):
        with patch.object(mono_compat.subprocess, "Popen", return_value=decoder):
            return mono_compat.analyze("fake-ffmpeg", "fake.wav", channels, rate,
                                       {"window_seconds": 0.1, **settings})

    def test_partial_reads_preserve_samples_and_window_boundaries(self):
        frames = [(0.5, 0.5), (0.5, -0.5), (0.25, -0.25)]
        payload = b"".join(struct.pack("<dd", *pair) for pair in frames)
        expected = self.fake_analysis(FakeDecoder(payload))
        for sizes in ((1,), (7, 3, 2), (8,), (15, 1, 17)):
            with self.subTest(sizes=sizes):
                decoder = FakeDecoder(payload, sizes)
                self.assertEqual(self.fake_analysis(decoder), expected)
                self.assertTrue(decoder.stdout.closed)
                self.assertGreater(decoder.waited, 0)
        self.assertEqual(expected["summary"]["windows"], 3)
        self.assertEqual(expected["duration_seconds"], 0.3)

    def test_incomplete_frame_empty_output_and_decoder_failure(self):
        payload = struct.pack("<dd", 0.5, 0.5)
        for decoder, code in ((FakeDecoder(payload + b"x", (1,)), "audio.invalid-sample"),
                              (FakeDecoder(b""), "audio.decode-failed"),
                              (FakeDecoder(payload, (3,), returncode=1), "audio.decode-failed")):
            with self.subTest(code=code), self.assertRaises(mono_compat.AnalysisError) as caught:
                self.fake_analysis(decoder)
            self.assertEqual(caught.exception.code, code)
            self.assertTrue(decoder.stdout.closed)
            self.assertGreater(decoder.waited, 0)

    def test_interrupt_and_invalid_sample_release_decoder(self):
        payload = struct.pack("<dd", 0.5, 0.5) * 2
        interrupted = FakeDecoder(payload, (1,), interrupt=True)
        with self.assertRaises(KeyboardInterrupt):
            self.fake_analysis(interrupted)
        self.assertTrue(interrupted.killed)
        self.assertTrue(interrupted.stdout.closed)
        invalid = FakeDecoder(struct.pack("<dd", math.nan, 0.5))
        with self.assertRaises(mono_compat.AnalysisError):
            self.fake_analysis(invalid)
        self.assertTrue(invalid.stdout.closed)
        overflow = FakeDecoder(struct.pack("<dd", 1e200, 1e200))
        with self.assertRaises(mono_compat.AnalysisError) as caught:
            self.fake_analysis(overflow)
        self.assertEqual(caught.exception.code, "audio.invalid-sample")
        self.assertTrue(overflow.stdout.closed)

    def test_interval_bound_and_aggregate_counts(self):
        warning = struct.pack("<dd", 0.5, -0.5)
        healthy = struct.pack("<dd", 0.5, 0.5)
        for count in (999, 1000, 1001):
            with self.subTest(count=count):
                payload = (warning + healthy) * (count - 1) + warning
                report = self.fake_analysis(FakeDecoder(payload, (5, 19)))
                self.assertEqual(report["summary"]["warning_intervals"], count)
                self.assertEqual(report["summary"]["warning_windows"], count)
                self.assertEqual(report["summary"]["fully_cancelled_windows"], count)
                self.assertEqual(report["summary"]["windows"], 2 * count - 1)
                self.assertEqual(len(report["intervals"]), min(count, 1000))
                self.assertEqual(report["intervals_truncated"], count > 1000)
                self.assertEqual(report["omitted_intervals"], max(0, count - 1000))
                self.assertEqual(report["intervals"][-1]["start_seconds"],
                                 (2 * min(count, 1000) - 2) / 10)

    def test_adjacent_warning_windows_merge_through_end_of_stream(self):
        warning = struct.pack("<dd", 0.5, -0.5)
        healthy = struct.pack("<dd", 0.5, 0.5)
        report = self.fake_analysis(FakeDecoder(warning * 2 + healthy + warning * 2))
        self.assertEqual(report["summary"]["warning_intervals"], 2)
        self.assertEqual([item["windows"] for item in report["intervals"]], [2, 2])
        self.assertEqual(report["intervals"][-1]["end_seconds"], 0.5)

    def test_in_phase_and_anti_phase_intervals(self):
        healthy = [(12000, 12000)] * 100
        cancelled = [(12000, -12000)] * 100
        self.write(healthy + cancelled + healthy)
        report = self.run_analysis(window_seconds=0.1)
        self.assertEqual(report["summary"]["warning_windows"], 1)
        self.assertEqual(report["intervals"][0]["start_seconds"], 0.1)
        self.assertEqual(report["intervals"][0]["end_seconds"], 0.2)
        self.assertIsNone(report["intervals"][0]["minimum_loss_db"])
        self.assertEqual(report["summary"]["minimum_finite_loss_db"], 0)
        self.assertEqual(report["summary"]["minimum_correlation"], -1)

    def test_imbalance_and_single_channel_do_not_warn(self):
        for frame in ((12000, 0), (12000, 3000)):
            with self.subTest(frame=frame):
                self.write([frame] * 100)
                report = self.run_analysis(window_seconds=0.1)
                self.assertEqual(report["summary"]["warning_windows"], 0)
                if frame[1] == 0:
                    self.assertAlmostEqual(report["summary"]["minimum_finite_loss_db"],
                                           10 * math.log10(0.5), places=4)
                    self.assertIsNone(report["summary"]["minimum_correlation"])

    def test_uncorrelated_and_near_silent_audio(self):
        self.write([(12000 if i % 2 else -12000,
                     12000 if i % 4 < 2 else -12000) for i in range(100)])
        report = self.run_analysis(window_seconds=0.1)
        self.assertEqual(report["summary"]["warning_windows"], 0)
        self.assertAlmostEqual(report["summary"]["minimum_finite_loss_db"],
                               10 * math.log10(0.5), places=4)
        self.write([(1, -1)] * 100)
        report = self.run_analysis(window_seconds=0.1)
        self.assertEqual(report["summary"]["silent_windows"], 1)
        self.assertEqual(report["summary"]["warning_windows"], 0)

    def test_silence_mono_short_and_partial_window(self):
        self.write([(0, 0)] * 110)
        report = self.run_analysis(window_seconds=0.1)
        self.assertEqual((report["summary"]["silent_windows"], report["summary"]["windows"]), (2, 2))
        self.write([(12000,)] * 30, channels=1)
        report = self.run_analysis(channels=1, window_seconds=0.1)
        self.assertEqual(report["summary"]["warning_windows"], 0)
        self.assertEqual(report["summary"]["minimum_finite_loss_db"], 0)
        self.assertIsNone(report["summary"]["minimum_correlation"])
        self.assertAlmostEqual(report["duration_seconds"], 0.03)

    def test_multiple_intervals_and_sample_rates(self):
        for rate in (1000, 8000):
            count = rate // 10
            self.write(([(12000, -12000)] * count + [(12000, 12000)] * count) * 2,
                       rate=rate)
            report = self.run_analysis(rate=rate, window_seconds=0.1)
            self.assertEqual(report["summary"]["warning_intervals"], 2)
            self.assertEqual([item["start_seconds"] for item in report["intervals"]], [0, 0.2])

    def test_rejects_layout_and_settings(self):
        with self.assertRaises(mono_compat.AnalysisError):
            mono_compat.analyze("unused", self.path, 6, 1000, {})
        for value in (float("nan"), True, 0, 10):
            with self.subTest(value=value), self.assertRaises(mono_compat.AnalysisError):
                mono_compat.analyze("unused", self.path, 2, 1000, {"window_seconds": value})
        for name, value in (("warning_loss_db", -3), ("silence_db", -120)):
            with self.subTest(name=name), self.assertRaises(mono_compat.AnalysisError):
                mono_compat.analyze("unused", self.path, 2, 1000, {name: value})

    def test_decoder_failure_is_reported(self):
        with open(self.path, "wb") as stream:
            stream.write(b"not audio")
        with self.assertRaises(mono_compat.AnalysisError) as caught:
            self.run_analysis()
        self.assertEqual(caught.exception.code, "audio.decode-failed")

    def test_deterministic_report(self):
        self.write([(12000, -12000)] * 110)
        first = self.run_analysis(window_seconds=0.1)
        second = self.run_analysis(window_seconds=0.1)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True, allow_nan=False),
                         json.dumps(second, sort_keys=True, allow_nan=False))
        self.assertEqual(first["summary"]["fully_cancelled_windows"], 2)


if __name__ == "__main__":
    unittest.main()
