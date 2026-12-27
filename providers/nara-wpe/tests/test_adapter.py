"""Provider tests, run inside the tool's own isolated environment.

    .cw/envs/nara-wpe/bin/python -I providers/nara-wpe/tests/test_adapter.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import imageio_ffmpeg
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
VOICE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "audio", "speech.flac")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 16000


def ffmpeg(*args):
    subprocess.run([FFMPEG, "-v", "error", "-y", "-nostdin", *args], check=True, capture_output=True)


def room(seed, seconds=0.5, late_only=False):
    """The sound of a clap in a room: the clap, then noise that fades by 60 dB."""
    time = np.arange(int(seconds * RATE)) / RATE
    tail = np.random.default_rng(seed).normal(0, 0.05, len(time)) * 10 ** (-3 * time / seconds)
    tail[0] = 1
    if late_only:
        tail[:int(0.05 * RATE)] = 0
    return tail


def convolve(sound, response):
    size = len(sound) + len(response)
    return np.fft.irfft(np.fft.rfft(sound, size) * np.fft.rfft(response, size), size)[:len(sound)]


class DereverbTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """One adapter answers every request, as in a real run, so the library loads only once."""
        cls.adapter = subprocess.Popen([sys.executable, "-I", "-X", "utf8", ADAPTER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       text=True, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.adapter.communicate()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.voice = self.read(VOICE, RATE)[:, 0]

    def read(self, path, rate=None, channels=1):
        raw = os.path.join(self.tmp, "read.raw")
        ffmpeg("-i", path, "-ac", str(channels), *(["-ar", str(rate)] if rate else []), "-f", "f32le", raw)
        return np.fromfile(raw, "<f4").reshape(-1, channels).astype(float)

    def write(self, name, sound, *args):
        sound = np.asarray(sound, "<f4").reshape(len(sound), -1)
        raw, path = os.path.join(self.tmp, "write.raw"), os.path.join(self.tmp, name)
        sound.tofile(raw)
        ffmpeg("-f", "f32le", "-ar", str(RATE), "-ac", str(sound.shape[1]), "-i", raw, *args, path)
        return path

    def run_adapter(self, path, tail=0.5):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "audio.restore.dereverb@1", "settings": {"tail_seconds": tail},
            "inputs": {"audio": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        self.adapter.stdin.write(json.dumps(request) + "\n")
        self.adapter.stdin.flush()
        return json.loads(self.adapter.stdout.readline())

    def clean(self, path, channels=1, tail=0.5):
        audio = self.run_adapter(path, tail)["result"]["outputs"]["audio"]
        self.assertEqual(audio["props"]["channels"], channels)
        return self.read(audio["path"], channels=channels)

    def echo_left(self, sound, seed):
        """How much of the late echo is still in the sound: 1 is all of it."""
        late = convolve(self.voice, room(seed, late_only=True))
        early = convolve(self.voice, room(seed) - room(seed, late_only=True))
        parts = np.linalg.lstsq(np.stack([early, late], 1), sound, rcond=None)[0]
        return parts[1] / parts[0]

    def test_takes_echo_out_and_two_microphones_help(self):
        both = np.stack([convolve(self.voice, room(seed)) for seed in (1, 2)], 1) * 0.5
        self.assertAlmostEqual(self.echo_left(both[:, 0], 1), 1, delta=0.01)
        mono = self.echo_left(self.clean(self.write("mono.wav", both[:, :1], "-c:a", "pcm_f32le"))[:, 0], 1)
        stereo = self.echo_left(self.clean(self.write("stereo.wav", both, "-c:a", "pcm_f32le"), 2)[:, 0], 1)
        self.assertLess(mono, 0.8)
        self.assertLess(stereo, mono - 0.1)

    def test_leaves_a_dry_voice_alone(self):
        dry = self.write("dry.wav", self.voice, "-c:a", "pcm_f32le")
        change = self.clean(dry)[:, 0] - self.voice
        self.assertLess(10 * np.log10(np.mean(change ** 2) / np.mean(self.voice ** 2)), -15)

    def test_one_microphone_twice_stays_the_same_twice(self):
        wet = convolve(self.voice, room(1)) * 0.5
        mono = self.clean(self.write("mono.wav", wet, "-c:a", "pcm_f32le"))
        twice = self.clean(self.write("twice.wav", np.stack([wet, wet], 1), "-c:a", "pcm_f32le"), 2)
        np.testing.assert_allclose(twice, np.repeat(mono, 2, 1), atol=1e-6)

    def test_long_recordings_keep_their_length_and_have_no_seams(self):
        wet = np.resize(convolve(self.voice, room(1)) * 0.5, 65 * RATE)
        out = self.clean(self.write("long.wav", wet, "-c:a", "pcm_f32le"), tail=0.2)[:, 0]
        self.assertEqual(len(out), len(wet))
        for seam in (30 * RATE, 32 * RATE, 60 * RATE):
            jump = np.abs(np.diff(out[seam - 5:seam + 5])).max()
            self.assertLessEqual(jump, np.abs(np.diff(wet[seam - 800:seam + 800])).max() * 1.5 + 1e-3)

    def test_silence_short_clips_and_other_formats(self):
        self.assertFalse(self.clean(self.write("silent.wav", np.zeros(RATE))).any())
        short = self.write("short.wav", self.voice[RATE:RATE + 400], "-c:a", "pcm_f32le")
        np.testing.assert_allclose(self.clean(short)[:, 0], self.voice[RATE:RATE + 400], atol=1e-6)
        phone = self.run_adapter(self.write("phone.m4a", self.voice[:4 * RATE], "-ar", "44100"))["result"]["outputs"]["audio"]
        self.assertEqual(phone["props"]["sample_rate"], 44100)

    def test_a_file_without_sound_says_what_to_do(self):
        path = os.path.join(self.tmp, "notes.wav")
        with open(path, "w", encoding="utf-8") as f:
            f.write("not a recording")
        error = self.run_adapter(path)["error"]["data"]
        self.assertEqual(error["code"], "audio.no-sound")
        self.assertTrue(error["fix"])

    def test_a_truncated_wav_is_unreadable(self):
        path = os.path.join(self.tmp, "cut.wav")
        with wave.open(path, "wb") as recording:
            recording.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            recording.writeframes(b"\0\0" * (2 * RATE))
        with open(path, "r+b") as f:
            f.seek(-2 * RATE, os.SEEK_END)
            f.truncate()

        error = self.run_adapter(path)["error"]["data"]
        self.assertEqual(error["code"], "audio.unreadable")
        self.assertTrue(error["fix"])


if __name__ == "__main__":
    unittest.main()
