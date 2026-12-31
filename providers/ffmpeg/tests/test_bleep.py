"""Hiding words in a recording: which words are found, and that nothing else changes.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_bleep.py
"""
import array
import filecmp
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402
import bleep  # noqa: E402


def found(said, wanted):
    words = said.split("|")
    hidden, missing = bleep.find(words, bleep.terms(wanted))
    return [words[i] for i in hidden], missing


class BleepWordTests(unittest.TestCase):
    def test_capitals_and_punctuation_do_not_matter(self):
        self.assertEqual(found("Oh,|DAMN!|\u201cDamn\u201d|damned", "damn"), (["DAMN!", "\u201cDamn\u201d"], []))

    def test_whole_words_only(self):
        self.assertEqual(found("class|pass|as|s|ass-kicking|dumb-ass", "ass"), (["ass-kicking", "dumb-ass"], []))
        self.assertEqual(found("the|rapist", "therapist"), ([], ["therapist"]))

    def test_an_apostrophe_makes_another_word_except_for_a_possessive(self):
        self.assertEqual(found("he'll|hell|Hell's|he\u2019ll", "hell"), (["hell", "Hell's"], []))
        self.assertEqual(found("can|can't|can\u2019t", "can't"), (["can't", "can\u2019t"], []))
        self.assertEqual(found("can't|won't", "can"), ([], ["can"]))

    def test_a_star_stands_for_any_letters(self):
        self.assertEqual(found("damn|damned|goddamn|dam", "damn*"), (["damn", "damned"], []))
        self.assertEqual(found("damn|goddamned|dam", "*damn*"), (["damn", "goddamned"], []))

    def test_phrases_follow_each_other(self):
        self.assertEqual(found("bloody|good|Bloody|hell,|hell", "bloody hell"), (["Bloody", "hell,"], []))
        self.assertEqual(found("no|no|no", "no no"), (["no", "no"], []))

    def test_hyphens_may_be_left_out_or_added(self):
        for said in ("mother-in-law", "motherinlaw"):
            for wanted in ("mother-in-law", "motherinlaw"):
                self.assertEqual(found(said, wanted), ([said], []), (said, wanted))
        self.assertEqual(found("mother|in|law", "mother-in-law"), (["mother", "in", "law"], []))

    def test_starred_words_are_always_hidden(self):
        self.assertEqual(found("f***|sh*t|****|***ing,|fine", ""), (["f***", "sh*t", "****", "***ing,"], []))
        self.assertEqual(found("*laughs*|2*3|*|5*", ""), ([], []))

    def test_other_scripts(self):
        self.assertEqual(found("\u4f60|\u4ed6\u5988|\u7684|\u597d", "\u4ed6\u5988\u7684"), (["\u4ed6\u5988", "\u7684"], []))
        # Arabic with and without vowel signs, Urdu with a hidden joiner, Hindi with vowel marks
        self.assertEqual(found("\u0643\u064e\u0644\u0652\u0628|\u0628", "\u0643\u0644\u0628"), (["\u0643\u064e\u0644\u0652\u0628"], []))
        self.assertEqual(found("\u0628\u06d2\u200c\u0648\u0642\u0648\u0641", "\u0628\u06d2\u0648\u0642\u0648\u0641")[1], [])
        self.assertEqual(found("\u0915\u0941\u0924\u094d\u0924\u093e|\u0915\u0941\u0924\u094d\u0924\u0947", "\u0915\u0941\u0924\u094d\u0924\u093e"),
                         (["\u0915\u0941\u0924\u094d\u0924\u093e"], []))
        self.assertEqual(found("Stra\u00dfe|cafe\u0301", "STRASSE, caf\u00e9")[1], [])

    def test_words_that_were_not_said_are_named(self):
        self.assertEqual(found("one|two", "two, three , , four five"), (["two"], ["three", "four five"]))


class BleepTimeTests(unittest.TestCase):
    def test_times(self):
        self.assertEqual(bleep.moments("12.5-13.2, 1:04 \u2013 1:05.5,,1:00:00-1:00:01"), [(12.5, 13.2), (64, 65.5), (3600, 3601)])
        for wrong in ("5", "5-", "5-4", "5-5", "a-b", "-1-2", "nan-3", "1-2-3"):
            with self.assertRaises(ValueError, msg=wrong):
                bleep.moments(wrong)

    def test_moments_that_nearly_touch_become_one(self):
        self.assertEqual(bleep.merge([(3, 4, ["c"]), (1, 1.5, ["a"]), (1.55, 2, ["b"]), (3.2, 3.5, [])]),
                         [(1, 2, ["a", "b"]), (3, 4, ["c"])])


class BleepTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def path(self, name):
        return os.path.join(self.folder, name)

    def sound(self, name, source, *args):
        subprocess.run([adapter.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", source, *args, self.path(name)], check=True)
        return self.path(name)

    def decode(self, path, form="f64le"):
        """The samples as FFmpeg reads them, independently of the code under test."""
        raw = subprocess.check_output([adapter.FFMPEG, "-v", "error", "-i", path, "-map", "0:a:0", "-f", form, "-"])
        return array.array("d", raw) if form == "f64le" else raw

    def transcript(self, *words, **more):
        path = self.path("transcript.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"segments": [{"words": [{"text": t, "start": a, "end": b} for t, a, b in words]}], **more}, f)
        return path

    def bleep(self, source, transcript=None, **settings):
        out = tempfile.mkdtemp(dir=self.folder)
        result = adapter.audio_edit_bleep(source, settings, out, transcript)
        with open(result["report"]["path"], encoding="utf-8") as f:
            return result["audio"]["path"], json.load(f)

    def refuses(self, code, source, transcript=None, **settings):
        out = tempfile.mkdtemp(dir=self.folder)
        with self.assertRaises(adapter.Stop) as caught:
            adapter.audio_edit_bleep(source, settings, out, transcript)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(os.listdir(out), [])

    def test_every_other_sample_stays_in_every_format(self):
        for codec, rate, layout, channels in (
                ("pcm_s16le", 44100, "stereo", 2), ("pcm_s24le", 48000, "5.1", 6), ("pcm_s32le", 96000, "mono", 1),
                ("pcm_f32le", 192000, "stereo", 2), ("pcm_f64le", 8000, "7.1", 8), ("pcm_s24le", 22050, "mono", 1)):
            for kind in ("beep", "silence"):
                with self.subTest(codec=codec, sound=kind):
                    source = self.sound("in.wav", f"anoisesrc=r={rate}:d=2:a=0.7:seed=3", "-af",
                                        f"aformat=channel_layouts=mono,pan={layout}|" + "|".join(f"c{n}=c0" for n in range(channels)),
                                        "-c:a", codec)
                    out, _ = self.bleep(source, times="0.5-0.75, 1.2-1.3", sound=kind)
                    before, after = self.decode(source), self.decode(out)
                    self.assertEqual(len(before), len(after))
                    self.assertEqual(adapter._probe(out)["wav_codec"], codec)
                    self.assertEqual(adapter._probe(out)["channel_layout"], adapter._probe(source)["channel_layout"])
                    spans = [(round(a * rate) * channels, round(b * rate) * channels) for a, b in ((0.5, 0.75), (1.2, 1.3))]
                    kept = [(0, spans[0][0]), (spans[0][1], spans[1][0]), (spans[1][1], len(before))]
                    for a, b in kept:
                        self.assertEqual(before[a:b], after[a:b])
                    # and inside, nothing of the voice is left once the short ramp is over
                    ramp = math.ceil(0.005 * rate) * channels
                    for a, b in spans:
                        inside = after[a + ramp:b - ramp]
                        if kind == "silence":
                            self.assertEqual(max(map(abs, inside)), 0)
                        else:
                            voice = before[a + ramp:b - ramp]
                            alike = sum(x * y for x, y in zip(inside, voice))
                            size = math.sqrt(sum(x * x for x in inside) * sum(y * y for y in voice))
                            self.assertLess(abs(alike) / size, 0.1)

    def test_compressed_recordings_keep_their_other_samples_and_length(self):
        for name, *codec in (("a.mp3", "-c:a", "libmp3lame"), ("a.m4a", "-c:a", "aac"), ("a.ogg", "-c:a", "libvorbis"),
                             ("a.flac", "-c:a", "flac")):
            with self.subTest(name):
                source = self.sound(name, "sine=300:r=44100:d=1.5", *codec)
                out, _ = self.bleep(source, times="0.5-0.6")
                before, after = self.decode(source, "s16le"), self.decode(out, "s16le")
                self.assertEqual(len(before), len(after))
                self.assertEqual(before[:22050 * 2], after[:22050 * 2])
                self.assertEqual(before[26460 * 2:], after[26460 * 2:])

    def test_the_beep_has_the_pitch_and_the_loudness_that_were_asked(self):
        source = self.sound("in.wav", "sine=200:r=48000:d=3", "-af", "volume=0.8", "-c:a", "pcm_f32le")
        rms = lambda values: math.sqrt(sum(v * v for v in values) / len(values))  # noqa: E731
        for volume, pitch in ((0, 1000), (-6, 440), (6, 3000)):
            out, _ = self.bleep(source, times="1-2.5", volume=volume, pitch=pitch)
            before, after = self.decode(source)[52800:115200], self.decode(out)[52800:115200]
            self.assertAlmostEqual(20 * math.log10(rms(after) / rms(before)), volume, delta=0.1)
            crossings = sum(a < 0 <= b for a, b in zip(after, after[1:]))
            self.assertAlmostEqual(crossings / 1.3, pitch, delta=1)

    def test_a_loud_beep_never_distorts(self):
        for codec in ("pcm_s16le", "pcm_f32le"):
            source = self.sound("in.wav", "sine=200:r=48000:d=1", "-af", "volume=8", "-c:a", codec)
            out, _ = self.bleep(source, times="0.2-0.8", volume=12)
            self.assertAlmostEqual(max(self.decode(out)[14400:33600]), 0.95, delta=0.001)

    def test_the_beep_comes_from_the_side_of_the_voice(self):
        source = self.sound("in.wav", "sine=200:r=48000:d=2", "-af", "pan=stereo|c1=c0")
        after = self.decode(self.bleep(source, times="0.5-1")[0])
        self.assertEqual(max(map(abs, after[::2])), 0)
        self.assertGreater(max(after[2 * 36000 + 1:2 * 40000 + 1:2]), 0.05)

    def test_a_beep_over_silence_is_heard(self):
        source = self.sound("in.wav", "anullsrc=r=44100:cl=mono:d=1")
        self.assertGreater(max(self.decode(self.bleep(source, times="0.3-0.6")[0])), 0.05)

    def test_no_click_at_the_edges(self):
        source = self.sound("in.wav", "sine=200:r=48000:d=2", "-c:a", "pcm_f32le")
        for kind in ("beep", "silence"):
            after = self.decode(self.bleep(source, times="0.50125-1.00125", sound=kind, volume=0, pitch=970)[0])
            step = max(abs(a - b) for a, b in zip(after, after[1:]))
            self.assertLess(step, 0.125 * 2 * math.pi * 970 / 48000 * 1.1)

    def test_the_first_and_the_last_sample_can_be_hidden(self):
        source = self.sound("in.wav", "aevalsrc=0.5:s=1000:d=1", "-c:a", "pcm_f32le")
        after = self.decode(self.bleep(source, times="0-9", sound="silence")[0])
        self.assertEqual(len(after), 1000)
        self.assertEqual(max(after[5:995]), 0)
        _, report = self.bleep(source, times="0.9999-5")
        self.assertEqual(report["hidden"], [{"start": 0.999, "end": 1.0, "words": ""}])
        after = self.decode(self.bleep(source, times="0.5-0.5001", sound="silence")[0])
        self.assertEqual([n for n, v in enumerate(after) if v != 0.5], [500])

    def test_words_are_hidden_with_a_margin_and_reported(self):
        source = self.sound("in.wav", "sine=200:r=48000:d=4")
        words = self.transcript(("Well,", 0.02, 0.5), ("Sarah", 1, 1.4), ("said", 1.5, 1.8), ("sh*t.", 3.5, 3.99), duration=4)
        out, report = self.bleep(source, words, words="sarah, well, bob", margin=0.05, sound="silence")
        self.assertEqual(report, {"count": 3, "seconds": 1.6, "hidden": [
            {"start": 0.0, "end": 0.55, "words": "Well,"}, {"start": 0.95, "end": 1.45, "words": "Sarah"},
            {"start": 3.45, "end": 4.0, "words": "sh*t."}], "not_found": ["bob"]})
        before, after = self.decode(source), self.decode(out)
        self.assertEqual(before[26400:45600], after[26400:45600])
        self.assertEqual(before[69600:165600], after[69600:165600])
        self.assertEqual(max(map(abs, after[48000:67200])), 0)

    def test_sound_in_a_video_and_a_cover_picture(self):
        clip = self.sound("clip.mp4", "color=red:s=64x64:d=1", "-f", "lavfi", "-i", "sine=200:d=1", "-c:a", "aac")
        out, _ = self.bleep(clip, times="0.2-0.4")
        self.assertFalse(adapter._probe(out)["has_video"])
        self.assertEqual(len(self.decode(out)), len(self.decode(clip)))

    def test_the_same_request_gives_the_same_file(self):
        source = self.sound("in.wav", "sine=200:r=48000:d=2")
        first, second = (self.bleep(source, times="0.5-1.7")[0] for _ in range(2))
        self.assertTrue(filecmp.cmp(first, second, shallow=False))

    def test_refusals_say_why_and_leave_nothing_behind(self):
        source = self.sound("in.wav", "sine=200:d=2")
        words = self.transcript(("one", 0, 0.5), ("two", 0.5, 1))
        self.refuses("audio.nothing-to-hide", source, words, words="three")
        self.refuses("audio.nothing-to-hide", source, words)
        self.refuses("audio.no-transcript", source, words="one")
        self.refuses("audio.no-transcript", source)
        self.refuses("audio.unclear-words", source, words, words="one, *")
        self.refuses("audio.unclear-times", source, times="1")
        self.refuses("audio.unclear-times", source, times="0.5-1, 2-3")
        silent = self.sound("silent.mp4", "color=red:s=64x64:d=0.2")
        self.refuses("audio.no-sound", silent, times="0-1")

    def test_a_transcript_of_another_recording_is_refused(self):
        source = self.sound("in.wav", "sine=200:d=2")
        self.refuses("audio.other-transcript", source, self.transcript(("one", 0, 0.5), duration=9), words="one")
        self.refuses("audio.other-transcript", source, self.transcript(("one", 5, 5.5)), words="one")

    def test_a_file_that_is_no_transcript_is_refused(self):
        source = self.sound("in.wav", "sine=200:d=2")
        for text in ("", "[]", "{}", '{"segments": [{"text": "one"}]}', '{"segments": [{"words": [{"text": "one", "start": null, "end": 1}]}]}',
                     '{"segments": [{"words": [{"text": "one", "start": 2, "end": 1}]}]}',
                     '{"segments": [{"words": [{"text": "one", "start": NaN, "end": 1}]}]}'):
            with self.subTest(text), open(self.path("other.json"), "w") as f:
                f.write(text)
            self.refuses("audio.no-transcript", source, self.path("other.json"), words="one")


if __name__ == "__main__":
    unittest.main()
