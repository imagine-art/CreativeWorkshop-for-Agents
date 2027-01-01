"""Provider tests for sound around the listener, run inside the tool's own environment.

    .cw/envs/pyroomacoustics/bin/python -I providers/pyroomacoustics/tests/test_adapter.py
"""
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
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import path as places  # noqa: E402
import spatial  # noqa: E402
from ears import Ears  # noqa: E402
from stop import Stop  # noqa: E402

RATE = 48000
STILL = {"motion": "still", "room": 0}


def noise(seconds, seed=1):
    return np.random.default_rng(seed).standard_normal(int(seconds * RATE)) * 0.1


def tone(seconds, hertz):
    return np.sin(2 * np.pi * hertz * np.arange(int(seconds * RATE)) / RATE) * 0.2


def decibels(sound):
    return 10 * np.log10(np.mean(np.square(sound)) + 1e-20)


def band(sound, low, high):
    spectrum = np.fft.rfft(sound)
    steps = np.fft.rfftfreq(len(sound), 1 / RATE)
    spectrum[(steps < low) | (steps > high)] = 0
    return np.fft.irfft(spectrum, len(sound))


def later(left, right):
    """Milliseconds that the left ear hears it later."""
    size = 2 * len(left)
    match = np.fft.irfft(np.fft.rfft(band(left, 100, 3000), size) * np.conj(np.fft.rfft(band(right, 100, 3000), size)))
    at = int(np.argmax(match))
    return (at if at < size // 2 else at - size) / RATE * 1000


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, *channels, rate=RATE):
        path = os.path.join(self.folder, "in.wav")
        soundfile.write(path, np.stack(channels, 1), rate, subtype="FLOAT")
        return path

    def list(self, text):
        path = os.path.join(self.folder, "moves.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def make(self, *channels, moves=None, rate=RATE, **settings):
        out = spatial.make(self.file(*channels, rate=rate), self.list(moves) if moves else None, settings, self.folder)["audio"]
        sound, self.rate = soundfile.read(out["path"], always_2d=True)
        return sound.T, out["props"]

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)


class Directions(Files):
    def test_the_near_ear_hears_it_first_and_louder(self):
        (left, right), _ = self.make(noise(1), angle=90, **STILL)
        self.assertTrue(0.55 < later(left, right) < 0.8, later(left, right))        # a head is about 0.66 ms wide
        self.assertGreater(decibels(band(right, 5000, 14000)) - decibels(band(left, 5000, 14000)), 10)
        self.assertLess(abs(decibels(band(right, 40, 110)) - decibels(band(left, 40, 110))), 0.5)

    def test_left_is_the_mirror_of_right(self):
        (left, right), _ = self.make(noise(1), angle=60, **STILL)
        (mirrored_left, mirrored_right), _ = self.make(noise(1), angle=-60, **STILL)
        np.testing.assert_allclose(left, mirrored_right, atol=2e-3)
        np.testing.assert_allclose(right, mirrored_left, atol=2e-3)

    def test_in_front_both_ears_hear_the_same(self):
        for angle in (0, 180):
            (left, right), _ = self.make(noise(1), angle=angle, **STILL)
            np.testing.assert_allclose(left, right, atol=2e-3)

    def test_front_behind_and_above_sound_different(self):
        found = [self.make(noise(1), angle=angle, height=height, **STILL)[0][0] for angle, height in ((0, 0), (180, 0), (0, 90))]
        shape = [np.array([decibels(band(sound, low, low * 1.3)) for low in (1000, 2000, 4000, 6000, 8000, 10000)]) for sound in found]
        for one, other in ((0, 1), (0, 2), (1, 2)):
            self.assertGreater(np.abs(shape[one] - shape[other]).max(), 5)

    def test_measured_directions_are_met(self):
        ears = Ears(RATE)
        corners, shares = ears.around(np.array([0.0, 90.0, -90.0, 37.0, 12.0]), np.array([0.0, 0.0, 0.0, 90.0, -60.0]))
        np.testing.assert_allclose(shares.sum(1), 1)
        best = ears.points[corners[np.arange(5), shares.argmax(1)]]
        np.testing.assert_allclose(best[:4], [(1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)], atol=1e-6)
        self.assertAlmostEqual(best[4][2], np.sin(np.radians(-40)), places=5)


class Moving(Files):
    def difference(self, sound, second):
        part = slice(int((second - 0.15) * RATE), int((second + 0.15) * RATE))
        return decibels(band(sound[1][part], 3000, 14000)) - decibels(band(sound[0][part], 3000, 14000))

    def test_the_circle(self):
        for direction, sign in (("clockwise", 1), ("counterclockwise", -1)):
            sound, props = self.make(noise(8), turn_seconds=8, direction=direction, room=0)
            self.assertEqual(props["motion"], "circle")
            self.assertGreater(self.difference(sound, 2) * sign, 8)
            self.assertLess(abs(self.difference(sound, 4)), 3)
            self.assertLess(self.difference(sound, 6) * sign, -8)

    def test_moving_makes_no_clicks(self):
        sound, _ = self.make(tone(4, 1000), turn_seconds=2, room=0)
        for ear in sound[:, RATE // 2:-RATE // 2]:
            ear = ear * np.hanning(len(ear))
            self.assertLess(decibels(band(ear, 1200, 20000)) - decibels(ear), -65)

    def test_the_path(self):
        sound, props = self.make(noise(6), moves="0:01 left\n0:03 right, 1.5 m\n0:05 right, 6 m\n", room=0)
        self.assertEqual(props["motion"], "path")
        self.assertLess(self.difference(sound, 0.5), -8)
        self.assertGreater(self.difference(sound, 3), 8)
        near, far = (decibels(sound[:, int(at * RATE):int((at + 0.4) * RATE)]) for at in (2.8, 5.4))
        self.assertAlmostEqual(near - far, 12, delta=1.5)

    def test_places(self):
        def read(text):
            return places.read(self.list(text), 1.5, 100)
        self.assertEqual(read("# x\n0:00 front\n0:01.5 Front-Left, up 30, 2 m\n1:02 120\n0:01:03 above\n0:01:04 -20, down 10"),
                         [(0, 0, 0, 1.5), (1.5, -45, 30, 2), (62, 120, 30, 2), (63, 120, 90, 2), (64, -20, -10, 2)])
        angle, _, away = places.along([(0, 170, 0, 1), (2, -170, 0, 4), (4, 0, 0, 4)], np.array([1.0, 3.0]))
        np.testing.assert_allclose(angle % 360, [180, 275])
        self.assertAlmostEqual(away[0], 2)
        self.assertAlmostEqual(places.along([(0, 0, 0, 1), (2, 180, 0, 1)], np.array([1.0]))[0][0], 90)

    def test_mistakes_name_the_line(self):
        def read(text):
            return places.read(self.list(text), 1.5, 10)
        for wrong in ("nowhere", "400", "down 60", "0.1 m", "50 m", "left,", "up"):
            self.assertIn("line 2", self.stops("path.spot", read, f"0:00 left\n0:01 {wrong}"))
        self.assertIn("line 1", self.stops("path.line", read, "left"))
        self.stops("path.line", read, "0:75 left")
        self.assertIn("line 2", self.stops("path.order", read, "0:02 left\n0:02 right"))
        self.assertIn("line 1", self.stops("path.after-end", read, "0:11 left"))
        self.stops("path.empty", read, "# nothing\n")


class Sounds(Files):
    def test_length_and_loudness_stay(self):
        for channels in ([noise(2)], [noise(2, 1), noise(2, 2)], [noise(2, 1), noise(2, 1)]):
            sound, props = self.make(*channels)
            self.assertEqual(sound.shape, (2, 2 * RATE))
            self.assertAlmostEqual(decibels(sound), decibels(np.stack(channels)), delta=0.1)
            self.assertEqual(props["turned_down_db"], 0)

    def test_a_loud_sound_is_not_cut_off(self):
        sound, props = self.make(np.sign(tone(2, 300)) * 0.99, angle=90, **STILL)
        self.assertLessEqual(np.abs(sound).max(), 0.892)
        self.assertGreater(props["turned_down_db"], 0)

    def test_bass_stays(self):
        plain = tone(2, 60) + noise(2) * 0.5
        sound, _ = self.make(plain, angle=45, **STILL)
        self.assertLess(abs(decibels(band(sound[1], 50, 70)) - decibels(band(plain, 50, 70))), 4)

    def test_stereo_keeps_its_sides(self):
        silence = np.zeros(RATE)
        (left, right), _ = self.make(noise(1), silence, spread=90, **STILL)
        self.assertLess(later(left, right), -0.2)
        (left, right), _ = self.make(noise(1), silence, spread=0, **STILL)
        np.testing.assert_allclose(left, right, atol=2e-3)

    def test_surround_bass_follows_distance(self):
        silence = np.zeros(2 * RATE)
        channels = (silence, silence, tone(2, 440), tone(2, 60), silence, silence)

        def balance(sound):
            return decibels(band(sound, 50, 70)) - decibels(band(sound, 430, 450))

        near, _ = self.make(*channels, distance=1, **STILL)
        far, _ = self.make(*channels, distance=10, **STILL)
        self.assertAlmostEqual(balance(near[0]), balance(far[0]), delta=0.2)
        path = "0:00 front, 1 m\n0:00.75 front, 1 m\n0:01.25 front, 10 m\n0:02 front, 10 m"
        moving, _ = self.make(*channels, moves=path, room=0)
        start, end = RATE // 10, 14 * RATE // 10
        self.assertAlmostEqual(balance(moving[0, start:start + RATE // 2]),
                               balance(moving[0, end:end + RATE // 2]), delta=0.2)

    def test_surround_sound(self):
        silence, sides = np.zeros(RATE), []
        for channel in range(6):
            (left, right), props = self.make(*[noise(1) if n == channel else silence for n in range(6)], **STILL)
            sides.append(later(left, right))
        self.assertEqual(props["input_layout"], "5.1")
        self.assertTrue(sides[0] < -0.1 and sides[1] > 0.1 and sides[4] < -0.4 and sides[5] > 0.4, sides)
        self.assertEqual((sides[2], sides[3]), (0, 0))
        self.stops("audio.layout", self.make, *[silence] * 5 + [silence] * 5)

    def test_the_room(self):
        click = np.zeros(RATE)
        click[RATE // 10] = 0.5
        dry, _ = self.make(click, **STILL)
        wet, _ = self.make(click, motion="still", room=50)
        after = slice(RATE // 10 + 2000, RATE // 10 + 8000)
        self.assertGreater(decibels(wet[:, after]), decibels(dry[:, after]) + 20)
        far, _ = self.make(click, motion="still", room=50, distance=6)
        share = [decibels(sound[:, after]) - decibels(sound) for sound in (wet, far)]
        self.assertGreater(share[1], share[0] + 3)
        self.assertLess(abs(np.corrcoef(band(wet[0], 2000, 12000)[after], band(wet[1], 2000, 12000)[after])[0, 1]), 0.2)

    def test_rates(self):
        for rate, wanted in ((44100, 44100), (22050, 44100), (16000, 48000), (96000, 48000)):
            sound, props = self.make(noise(1)[:rate // 2], rate=rate, **STILL)
            self.assertEqual((self.rate, props["sample_rate"], sound.shape[1]), (wanted, wanted, round(min(rate // 2, RATE) * wanted / rate)))

    def test_silence_and_broken_files(self):
        sound, _ = self.make(np.zeros(RATE))
        self.assertFalse(sound.any())
        path = os.path.join(self.folder, "broken.wav")
        with open(path, "wb") as f:
            f.write(b"this is no sound")
        self.stops("audio.none", spatial.make, path, None, {}, self.folder)

    def test_the_protocol_and_the_same_twice(self):
        song = os.path.join(self.folder, "song.mp3")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", self.file(noise(1, 1), noise(1, 2)), song], check=True)
        params = {"capability": "audio.effects.spatial@1", "inputs": {"audio": {"path": song}, "path": {"path": self.list("0:00 left\n0:01 behind")}}, "settings": {}, "output_dir": self.folder}
        asked = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": given}) + "\n" for n, (method, given) in enumerate((("describe", {}), ("invoke", params)), 1))
        files = []
        for _ in range(2):
            done = subprocess.run([sys.executable, "-I", ADAPTER], input=asked, capture_output=True, text=True, encoding="utf-8", timeout=300)
            answers = {answer["id"]: answer for answer in map(json.loads, done.stdout.splitlines())}
            self.assertEqual(answers[1]["result"]["bindings"], ["audio.effects.spatial@1"])
            with open(answers[2]["result"]["outputs"]["audio"]["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])


if __name__ == "__main__":
    unittest.main()
