"""Provider tests, run inside the tool's own isolated environment.

    .cw/envs/chromaprint/bin/python -I providers/chromaprint/tests/test_adapter.py

melody.mp3 is melody(1) below, encoded at 48 kbit/s.
"""
import array
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
AUDIO = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "audio")
RATE = 22050


def melody(seed, seconds=12):
    """Three-note chords of changing length, the same for a seed on every computer."""
    pick, sound = random.Random(seed).random, []
    while len(sound) < seconds * RATE:
        notes = [220 * 2 ** (int(pick() * 24) / 12) for _ in range(3)]
        for i in range(int(RATE * (1 + int(pick() * 3)) / 4)):
            sound.append(3000 * min(1, i / 400) * sum(math.sin(2 * math.pi * note * i / RATE) for note in notes))
    return sound[:seconds * RATE]


class FingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.song = melody(1)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def wav(self, name, sound):
        path = os.path.join(self.tmp, name)
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            samples = array.array("h", [round(v) for v in sound])
            if sys.byteorder == "big":
                samples.byteswap()
            f.writeframes(samples.tobytes())
        return path

    def call(self, request):
        bin_dir = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env={**os.environ, "CW_BIN_DIR": bin_dir})
        return json.loads(out.stdout)

    def run_on(self, audio, other=None, **settings):
        inputs = {"audio": {"path": audio}, **({"other": {"path": other}} if other else {})}
        return self.call({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "audio.analyze.fingerprint@1", "inputs": inputs, "settings": settings, "output_dir": self.tmp}})

    def data(self, *args, **settings):
        reply = self.run_on(*args, **settings)
        self.assertIn("result", reply, reply)
        with open(reply["result"]["outputs"]["fingerprint"]["path"], encoding="utf-8") as f:
            return json.load(f)

    def test_describe_names_the_pinned_version(self):
        result = self.call({"jsonrpc": "2.0", "id": 1, "method": "describe"})["result"]
        self.assertEqual((result["upstream_version"], result["bindings"]), ("1.6.2", ["audio.analyze.fingerprint@1"]))

    def test_one_recording_gives_a_fingerprint_without_a_comparison(self):
        data = self.data(self.wav("song é.wav", self.song))
        self.assertEqual(data["duration"], 12)
        self.assertGreater(len(set(data["fingerprint"])), 20)
        self.assertNotIn("comparison", data)

    def test_wav_and_mp3_of_the_same_sound_match(self):
        match = self.data(self.wav("song.wav", self.song), os.path.join(HERE, "melody.mp3"))["comparison"]
        self.assertGreater(match["similarity"], 0.95)
        self.assertAlmostEqual(match["offset_seconds"], 0, delta=0.13)

    def test_a_quieter_copy_matches(self):
        quiet = self.wav("quiet.wav", [v / 10 for v in self.song])
        self.assertGreater(self.data(self.wav("song.wav", self.song), quiet)["comparison"]["similarity"], 0.95)

    def test_a_copy_that_starts_later_matches_in_both_directions(self):
        song = self.wav("song.wav", self.song)
        for seconds in (3, 20):
            late = self.wav("late.wav", [0] * (seconds * RATE) + self.song)
            for pair, offset in (((song, late), seconds), ((late, song), -seconds)):
                with self.subTest(offset=offset):
                    match = self.data(*pair)["comparison"]
                    self.assertGreater(match["similarity"], 0.9)
                    self.assertAlmostEqual(match["offset_seconds"], offset, delta=0.13)

    def test_a_copy_with_its_start_cut_off_needs_enough_seconds(self):
        sound = melody(1, 200)
        song = self.wav("song.wav", sound)
        cut_20, cut_70 = (self.wav(f"cut-{seconds}.wav", sound[seconds * RATE:]) for seconds in (20, 70))
        for cut, settings, offset in ((cut_20, {}, -20), (cut_70, {"seconds": 200}, -70)):
            with self.subTest(offset=offset):
                match = self.data(song, cut, **settings)["comparison"]
                self.assertGreater(match["similarity"], 0.9)
                self.assertAlmostEqual(match["offset_seconds"], offset, delta=0.13)
        # The documented limit: less than half of the 120 seconds analysed overlaps, so the copy is missed.
        self.assertLess(self.data(song, cut_70)["comparison"]["similarity"], 0.7)

    def test_a_repeated_section_does_not_win_over_the_whole_recording(self):
        music = os.path.join(AUDIO, "music.ogg")
        raw = self.data(music)["fingerprint"]
        sys.path.insert(0, os.path.dirname(ADAPTER))
        import adapter
        looped = raw[:60] * 3
        nearly = [value ^ 1 for value in looped]        # one bit off everywhere, but over its whole length
        nearly[60:120] = looped[60:120]                 # an exact copy of a third
        self.assertEqual(adapter._compare(looped, nearly)["offset_seconds"], 0)

    def test_different_sound_does_not_match(self):
        song = self.wav("song.wav", self.song)
        for other in (self.wav("other.wav", melody(2)), os.path.join(AUDIO, "speech.flac"), os.path.join(AUDIO, "music.ogg")):
            with self.subTest(other=os.path.basename(other)):
                similarity = self.data(song, other)["comparison"]["similarity"]
                self.assertGreater(similarity, 0.4)
                self.assertLess(similarity, 0.7)

    def test_silence_in_both_files_does_not_make_them_similar(self):
        first = self.wav("first.wav", [0] * (15 * RATE) + self.song)
        second = self.wav("second.wav", [0] * (15 * RATE) + melody(2))
        self.assertLess(self.data(first, second)["comparison"]["similarity"], 0.7)

    def test_seconds_limits_the_part_analysed(self):
        song = self.wav("song.wav", self.song)
        part, whole = self.data(song, seconds=10), self.data(song, seconds=120)
        self.assertLess(len(part["fingerprint"]), len(whole["fingerprint"]))
        self.assertEqual(part["duration"], whole["duration"])

    def test_silent_short_and_unreadable_files_are_explained(self):
        song = self.wav("song.wav", self.song)
        broken = os.path.join(self.tmp, "broken.mp3")
        with open(broken, "wb") as f:
            f.write(b"not sound at all " * 50)
        for path, reason in ((self.wav("silent.wav", [0] * (5 * RATE)), "is silent"),
                             (self.wav("short.wav", self.song[:2 * RATE]), "is too short"),
                             (self.wav("empty.wav", []), "is too short"),
                             (broken, "cannot read"), (os.path.join(self.tmp, "missing.wav"), "cannot read")):
            with self.subTest(file=os.path.basename(path)):
                message = self.run_on(path)["error"]["data"]["message"]
                self.assertIn(reason, message)
                self.assertIn("the recording", message)
                message = self.run_on(song, path)["error"]["data"]["message"]
                self.assertIn(reason, message)
                self.assertIn("the second recording", message)

    def test_two_runs_give_the_same_file(self):
        song, other = self.wav("song.wav", self.song), os.path.join(HERE, "melody.mp3")
        results = []
        for _ in range(2):
            with open(self.run_on(song, other)["result"]["outputs"]["fingerprint"]["path"], "rb") as f:
                results.append(f.read())
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
