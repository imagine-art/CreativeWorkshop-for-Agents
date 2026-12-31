"""Tests for audio.synthesize.sound-effect in the ffmpeg provider."""
import array
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import sound_effect  # noqa: E402


def level(samples):
    return math.sqrt(sum(v * v for v in samples) / max(1, len(samples)))


def crossings(samples):
    """How often the wave passes zero per sample: higher for brighter sound."""
    return sum((a < 0) != (b < 0) for a, b in zip(samples, samples[1:])) / len(samples)


class SoundEffectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.spec = os.path.join(self.tmp, "spec.json")
        with open(self.spec, "w", encoding="utf-8") as f:
            json.dump(["any", "content"], f)

    def invoke(self, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "audio.synthesize.sound-effect@1", "settings": settings,
            "inputs": {"spec": {"path": self.spec, "format": "json"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def sound(self, **settings):
        response = self.invoke(**settings)
        self.assertIn("result", response, response)
        out = response["result"]["outputs"]["audio"]
        with wave.open(out["path"], "rb") as f:
            self.assertEqual((f.getnchannels(), f.getsampwidth()), (2, 2))
            samples = array.array("h", f.readframes(f.getnframes()))
            return samples[0::2], samples[1::2], f.getframerate(), out

    def test_every_kind_has_the_asked_length_and_never_clips(self):
        for kind in sound_effect.KINDS:
            with self.subTest(kind=kind):
                left, right, rate, out = self.sound(kind=kind, duration=0.4, intensity=1, stereo_width=1)
                self.assertEqual((len(left), rate), (19200, 48000))
                peak = 20 * math.log10(max(max(map(abs, left)), max(map(abs, right))) / 32767)
                self.assertLessEqual(peak, -1.0)
                self.assertGreater(peak, -1.5)
                self.assertAlmostEqual(out["props"]["peak_db"], peak, places=1)
                self.assertAlmostEqual(out["props"]["duration"], 0.4, places=2)

    def test_sample_rate_and_shortest_length(self):
        left, _, rate, _ = self.sound(kind="click", duration=0.05, sample_rate=44100)
        self.assertEqual((len(left), rate), (2205, 44100))

    def test_riser_and_reverse_cymbal_grow_to_the_end(self):
        for kind in ("riser", "reverse-cymbal"):
            with self.subTest(kind=kind):
                left = self.sound(kind=kind, duration=1, fade_out=0)[0]
                quarters = [level(left[n:n + 12000]) for n in range(0, 48000, 12000)]
                self.assertEqual(quarters, sorted(quarters))
                self.assertGreater(quarters[3], 4 * quarters[0])

    def test_impact_hits_at_once_and_dies_away(self):
        left = self.sound(kind="impact", duration=1)[0]
        loudest = max(range(len(left)), key=lambda n: abs(left[n]))
        self.assertLess(loudest, 0.03 * 48000)
        self.assertGreater(level(left[:4800]), 5 * level(left[-9600:]))

    def test_whoosh_brightens_and_darkens_again(self):
        left = self.sound(kind="whoosh", duration=1, fade_out=0)[0]
        first, middle, last = (crossings(left[a:a + 4800]) for a in (2000, 19200, 41000))
        self.assertGreater(middle, 1.5 * first)
        self.assertGreater(middle, 1.5 * last)

    def test_sub_drop_slides_down(self):
        left = self.sound(kind="sub-drop", duration=2, stereo_width=0, fade_out=0)[0]
        self.assertGreater(crossings(left[:24000]), 1.4 * crossings(left[-30000:-6000]))
        self.assertLess(crossings(left) * 48000 / 2, 150)

    def test_tone_makes_it_brighter(self):
        for kind in sound_effect.KINDS:
            with self.subTest(kind=kind):
                dark, bright = (sound_effect.synthesize(kind, 0.3, tone=tone)[0] for tone in (0, 1))
                self.assertGreater(crossings(bright), crossings(dark))

    def test_width_zero_is_the_same_in_both_speakers(self):
        left, right, _, _ = self.sound(kind="whoosh", duration=0.2, stereo_width=0)
        self.assertEqual(left, right)
        left, right, _, _ = self.sound(kind="whoosh", duration=0.2, stereo_width=1)
        self.assertNotEqual(left, right)

    def test_intensity_sets_the_level(self):
        soft, loud = (self.sound(kind="swell", duration=0.2, intensity=v)[3]["props"]["peak_db"] for v in (0, 1))
        self.assertAlmostEqual(loud - soft, 24, delta=0.2)

    def test_fade_out_ends_in_silence(self):
        plain, faded = (self.sound(kind="riser", duration=0.5, fade_out=v)[0] for v in (0, 0.3))
        self.assertLess(level(faded[-480:]) / max(map(abs, faded)), 0.15 * level(plain[-480:]) / max(map(abs, plain)))
        self.assertLessEqual(abs(faded[-1]), 1)

    def test_same_seed_same_file_other_seed_other_take(self):
        def digest(seed):
            with open(self.sound(kind="whoosh", duration=0.2, seed=seed)[3]["path"], "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(digest(4), digest(4))
        self.assertNotEqual(digest(4), digest(5))

    def test_refuses_what_it_cannot_make(self):
        self.assertEqual(self.invoke(kind="laser")["error"]["data"]["code"], "audio.unknown-effect")
        for bad in ({"duration": 0}, {"duration": 21}, {"tone": 2}, {"sample_rate": 45000}, {"intensity": "loud"}):
            with self.subTest(bad=bad):
                self.assertIn("error", self.invoke(**bad))


if __name__ == "__main__":
    unittest.main()
