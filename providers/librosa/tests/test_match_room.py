"""Tests for audio.mix.match-room. The rooms are made here, so their echo is known exactly."""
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
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import match_room  # noqa: E402

FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "audio")


@functools.lru_cache
def speech():
    """The fixture without its own room: where it is quiet, an expander makes every fall three times as steep."""
    sound, rate = soundfile.read(os.path.join(FIXTURES, "speech.flac"))
    level = np.convolve(np.abs(sound), np.hanning(162)[1:-1] / 80.5, "same")
    sound = sound * np.minimum(level / (0.25 * level.max()), 1) ** 2
    return sound / np.abs(sound).max() * 0.5, rate


def line():
    """Another passage in another voice: the first 5 seconds of the fixture, spoken 12 percent higher."""
    sound, rate = speech()
    return signal.resample_poly(sound[:5 * rate], 25, 28), rate


def room(seconds, direct_db, rate, seed=5):
    """A room written from its definition: echo that loses 60 dB in `seconds`, direct sound so far above it."""
    t = np.arange(int(1.2 * seconds * rate)) / rate
    tail = np.random.default_rng(seed).normal(size=len(t)) * 10 ** (-3 * t / seconds)
    tail[:int(0.004 * rate)] = 0
    tail *= (10 ** (-direct_db / 10) / (tail ** 2).sum()) ** 0.5
    tail[0] = 1
    return tail


@functools.lru_cache
def scene(seconds, direct_db=-3, noise_db=40, tilt=False):
    """The fixture as heard in such a room, with steady noise so far under the speech."""
    sound, rate = speech()
    wet = signal.fftconvolve(sound, room(seconds, direct_db, rate))[:len(sound)]
    if tilt:
        wet = signal.sosfilt(signal.butter(1, 900, "low", fs=rate, output="sos"), wet)
    _, level = match_room.speaking(wet, rate)
    return wet + np.random.default_rng(3).normal(size=len(wet)) * (level * 10 ** (-noise_db / 10)) ** 0.5, rate


@functools.lru_cache
def matched(seconds, direct_db=-3, noise_db=40, tilt=False, **settings):
    made, report = match_room.match(line()[0][None], line()[1], *lifted(scene(seconds, direct_db, noise_db, tilt)),
                                    **settings)
    return made[0], report


def lifted(recording):
    return recording[0][None], recording[1]


def level_db(sound):
    return 10 * np.log10(match_room.speaking(sound, 16000)[1])


def fading(seconds, **settings):
    """How long a click rings on in the matched room, from 5 to 25 dB down, as seconds to lose 60 dB."""
    click = np.zeros(16000)
    click[100] = 0.5
    made, _ = match_room.match(click[None], 16000, *lifted(scene(seconds, noise_db=70)),
                               room_noise=0.0, tone=0.0, **settings)
    ring = made[0][101:] ** 2
    left = 10 * np.log10(np.cumsum(ring[::-1])[::-1] / ring.sum() + 1e-12)
    return 3 * (np.argmax(left < -25) - np.argmax(left < -5)) / 16000


class MatchRoomTests(unittest.TestCase):
    def test_finds_the_echo_time_of_known_rooms(self):
        for seconds in (0.6, 0.9, 1.4):
            _, report = matched(seconds)
            self.assertLess(abs(report["room"]["echo_seconds"] / seconds - 1), 0.2, (seconds, report["room"]))

    def test_the_line_rings_on_as_long_as_the_room(self):
        for seconds in (0.6, 1.4):
            self.assertLess(abs(fading(seconds) / seconds - 1), 0.3, (seconds, fading(seconds)))

    def test_a_far_microphone_gets_more_echo_than_a_near_one(self):
        # Once the echo is as strong as the voice, falls no longer tell how far away it is.
        near = matched(0.9, direct_db=12)[1]["room"]["direct_over_echo_db"]
        far = matched(0.9, direct_db=-4)[1]["room"]["direct_over_echo_db"]
        self.assertGreater(near, far + 3)

    def test_distance_and_echo_settings_do_what_they_say(self):
        self.assertAlmostEqual(fading(0.9, echo=0.5) / fading(0.9), 0.5, delta=0.12)
        def tail(**settings):
            made, _ = matched(0.9, room_noise=0.0, tone=0.0, **settings)
            made = made / made[:3000].std()
            return made[len(line()[0]):].std()
        self.assertGreater(tail(distance=2.0), 1.2 * tail(distance=0.5))
        dry, _ = matched(0.9, echo=0.0, tone=0.0, room_noise=0.0)
        np.testing.assert_allclose(dry, line()[0], atol=1e-9)

    def test_moves_the_tone_toward_the_recording(self):
        recording = scene(0.6, tilt=True)
        _, wanted = match_room.balance(*recording)

        def off(sound):
            _, have = match_room.balance(sound, 16000)
            gap = have - wanted
            return float((gap - gap.mean()).std())
        kept = off(matched(0.6, tilt=True, tone=0.0)[0])
        moved = off(matched(0.6, tilt=True)[0])
        self.assertLess(moved, 0.5 * kept)

    def test_background_noise_is_as_far_under_the_speech_as_in_the_recording(self):
        quiet, report = matched(0.6, noise_db=20, tone=0.0, room_noise=0.0)
        noisy, _ = matched(0.6, noise_db=20, tone=0.0)
        added = noisy - quiet
        self.assertAlmostEqual(level_db(quiet) - 10 * np.log10((added ** 2).mean()), 20, delta=2.5)
        self.assertAlmostEqual(report["room"]["noise_under_speech_db"], 20, delta=2.5)

    def test_keeps_the_loudness_or_takes_the_one_of_the_recording(self):
        self.assertAlmostEqual(level_db(matched(0.6)[0]), level_db(line()[0]), delta=0.3)
        self.assertAlmostEqual(level_db(matched(0.6, loudness="reference")[0]), level_db(scene(0.6)[0]), delta=0.3)

    def test_a_dry_recording_adds_no_echo(self):
        made, report = match_room.match(line()[0][None], 16000, *lifted(speech()))
        self.assertIsNone(report["room"]["echo_seconds"])
        self.assertEqual(made.shape[1], len(line()[0]))

    def test_length_channels_and_repeatability(self):
        stereo = np.array([line()[0], line()[0] * 0.5])
        first, _ = match_room.match(stereo, 16000, *lifted(scene(0.6)), ring_out=False, room_noise=0)
        again, _ = match_room.match(stereo, 16000, *lifted(scene(0.6)), ring_out=False, room_noise=0)
        self.assertEqual(first.shape, stereo.shape)
        np.testing.assert_array_equal(first, again)
        np.testing.assert_allclose(first[1], first[0] * 0.5, atol=1e-9)
        self.assertGreater(len(matched(0.6)[0]), len(line()[0]) + 0.4 * 16000)

    def test_never_clips(self):
        loud = line()[0][None] / np.abs(line()[0]).max()
        made, report = match_room.match(loud, 16000, *lifted(scene(0.6)))
        self.assertLessEqual(np.abs(made).max(), 0.98 + 1e-9)
        self.assertIn("turned_down_db", report)

    def test_works_across_sample_rates(self):
        high = signal.resample_poly(line()[0], 3, 1)
        made, report = match_room.match(high[None], 48000, *lifted(scene(0.6)))
        self.assertLess(abs(report["room"]["echo_seconds"] / 0.6 - 1), 0.2)
        self.assertGreater(made.shape[1], high.shape[0])

    def test_refuses_what_it_cannot_measure(self):
        music, rate = soundfile.read(os.path.join(FIXTURES, "music.ogg"), always_2d=True)
        steady = np.random.default_rng(1).normal(size=5 * 16000) * 0.1
        for code, reference, reference_rate in (
                ("reference.music", music.T[:, :12 * rate], rate), ("reference.silent", np.zeros((1, 80000)), 16000),
                ("reference.too_short", scene(0.6)[0][None, :32000], 16000),
                ("reference.no_pauses", steady[None], 16000)):
            with self.assertRaises(match_room.Stop) as stop:
                match_room.match(line()[0][None], 16000, reference, reference_rate)
            self.assertEqual(stop.exception.code, code)
        with self.assertRaises(match_room.Stop) as stop:
            match_room.match(np.zeros((1, 16000)), 16000, *lifted(scene(0.6)))
        self.assertEqual(stop.exception.code, "audio.silent")

    def ask(self, folder, reference, spoken=None, **settings):
        """The answer of the adapter itself."""
        if spoken is None:
            spoken = os.path.join(folder, "line.wav")
            soundfile.write(spoken, line()[0], 16000)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "audio.mix.match-room@1", "settings": settings, "output_dir": folder,
            "inputs": {"audio": {"path": spoken}, "reference": {"path": reference}}}}
        proc = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(HERE, "..", "src", "adapter.py")],
                              input=json.dumps(request) + "\n", capture_output=True, text=True, encoding="utf-8")
        return json.loads(proc.stdout)

    def test_a_video_as_reference_and_only_a_part_of_it(self):
        with tempfile.TemporaryDirectory() as folder:
            wav, video = os.path.join(folder, "scene.wav"), os.path.join(folder, "scene.mp4")
            soundfile.write(wav, scene(0.9)[0], 16000)
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i",
                            "color=gray:s=64x64:r=10", "-i", wav, "-shortest", "-c:a", "aac", video], check=True)
            answer = self.ask(folder, video, reference_start=1, reference_length=8)
            outputs = answer["result"]["outputs"]
            sound, rate = soundfile.read(outputs["audio"]["path"])
            self.assertEqual((rate, sound.ndim), (16000, 1))
            self.assertAlmostEqual(outputs["audio"]["props"]["duration"], len(sound) / rate, places=2)
            with open(outputs["report"]["path"], encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["listened_to_seconds"], [1.0, 9.0])
            self.assertLess(abs(report["room"]["echo_seconds"] / 0.9 - 1), 0.3)

    def test_the_adapter_says_what_is_wrong(self):
        with tempfile.TemporaryDirectory() as folder:
            video = os.path.join(folder, "mute.mp4")
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i",
                            "color=gray:s=64x64:r=10:d=1", video], check=True)
            self.assertEqual(self.ask(folder, video)["error"]["data"]["code"], "reference.unreadable")
            self.assertEqual(self.ask(folder, video, spoken=video)["error"]["data"]["code"], "audio.unreadable")
            late = self.ask(folder, os.path.join(FIXTURES, "speech.flac"), reference_start=99)
            self.assertEqual(late["error"]["data"]["code"], "setting.invalid")


if __name__ == "__main__":
    unittest.main()
