"""Delivery checks on recordings made here, with known levels.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_delivery_check.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import delivery  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


class DeliveryCheckTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def sound(self, expression, rate=44100, name="in.wav"):
        path = os.path.join(self.folder, name)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc={expression}:s={rate}:d=6", path],
                       check=True)
        return path

    def voice(self, amplitude, noise=0.0, rate=44100):
        """Three seconds of tone, then a pause that holds only the background noise."""
        return self.sound(f"'if(lt(t,3),{amplitude}*sin(2*PI*997*t),{noise}*sin(2*PI*200*t))'", rate)

    def call(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "audio.analyze.delivery-check@1", "settings": settings,
            "inputs": {"audio": {"path": path}}, "output_dir": self.folder}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)

    def report(self, path, **settings):
        output = self.call(path, **settings)["result"]["outputs"]["report"]
        with open(output["path"], encoding="utf-8") as stream:
            return json.load(stream)

    def failed(self, report):
        return [check["check"] for check in report["checks"] if not check["ok"]]

    def test_an_audiobook_chapter_at_the_right_levels_is_ready(self):
        report = self.report(self.voice(0.2, noise=0.0002), destination="audiobook")
        self.assertEqual(self.failed(report), [])
        self.assertTrue(report["ready"])
        self.assertAlmostEqual(report["measured"]["peak_db"], -14, delta=0.2)
        self.assertAlmostEqual(report["measured"]["rms_db"], -20, delta=0.3)
        self.assertAlmostEqual(report["measured"]["noise_floor_db"], -77, delta=0.5)

    def test_a_noisy_room_and_high_peaks_fail_an_audiobook(self):
        report = self.report(self.voice(0.9, noise=0.01), destination="audiobook")
        self.assertEqual(self.failed(report), ["rms_db", "peak_db", "noise_floor_db"])
        self.assertFalse(report["ready"])
        self.assertTrue(all(check["fix"] for check in report["checks"] if not check["ok"]))

    def test_digital_silence_between_words_is_quiet_enough(self):
        report = self.report(self.voice(0.2), destination="audiobook")
        self.assertIsNone(report["measured"]["noise_floor_db"])
        self.assertTrue(report["ready"])

    def test_a_silent_file_is_never_loud_enough(self):
        report = self.report(self.sound("0"), destination="audiobook")
        self.assertEqual(self.failed(report), ["rms_db"])

    def test_podcast_loudness_peak_and_sample_rate(self):
        loud = self.report(self.voice(0.99, rate=22050))
        self.assertEqual(loud["destination"], "apple-podcasts")
        self.assertIn("sample_rate", self.failed(loud))
        self.assertIn("true_peak_dbtp", self.failed(loud))
        quiet = self.report(self.voice(0.01))
        self.assertEqual(self.failed(quiet), ["integrated_lufs"])
        self.assertIn("target_lufs -16", quiet["checks"][0]["fix"])

    def test_broadcast_accepts_only_close_to_minus_23(self):
        report = self.report(self.voice(0.1), destination="broadcast")
        self.assertEqual(self.failed(report), [], report["measured"])
        self.assertEqual(self.failed(self.report(self.voice(0.2), destination="broadcast")), ["integrated_lufs"])

    def test_stop_ends_the_run_and_says_why(self):
        reply = self.call(self.voice(0.01), on_fail="stop")
        self.assertEqual(reply["error"]["data"]["code"], "audio.not-ready")
        self.assertIn("integrated_lufs", reply["error"]["message"])

    def test_limits_include_their_ends(self):
        measured = {"rms_db": -23.0, "peak_db": -3.0, "noise_floor_db": -60.0}
        self.assertTrue(all(check["ok"] for check in delivery.checks("audiobook", measured)))


if __name__ == "__main__":
    unittest.main()
