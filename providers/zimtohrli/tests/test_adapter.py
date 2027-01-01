"""Run with the provider's own Python: .cw/envs/zimtohrli/bin/python -I providers/zimtohrli/tests/test_adapter.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave

import imageio_ffmpeg
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
SOUNDS = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "audio")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 48000


def decode(name):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", os.path.join(SOUNDS, name), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, "<f4") * 0.8


class CompareQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.music, cls.speech = decode("music.ogg"), decode("speech.flac")
        cls.process = subprocess.Popen([sys.executable, "-I", ADAPTER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL, text=True, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.process.stdin.close()
        cls.process.wait()
        cls.process.stdout.close()
        cls.folder.cleanup()

    def path(self, name):
        return os.path.join(self.folder.name, name)

    def write(self, name, *channels):
        with wave.open(self.path(name), "wb") as file:
            file.setnchannels(len(channels))
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(np.round(np.stack(channels, 1) * 32767).astype("<i2").tobytes())
        return self.path(name)

    def ffmpeg(self, name, *arguments):
        subprocess.run([FFMPEG, "-y", "-v", "error", *arguments, self.path(name)], check=True, stdin=subprocess.DEVNULL)
        return self.path(name)

    def ask(self, method, params):
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        self.assertTrue(line, "the provider died")
        return json.loads(line)

    def invoke(self, copy, original, **settings):
        inputs = {"audio": {"path": copy}}
        if original:
            inputs["original"] = {"path": original}
        return self.ask("invoke", {"capability": "audio.analyze.compare-quality@1", "inputs": inputs, "settings": settings,
                                   "output_dir": self.folder.name})

    def compare(self, copy, original, **settings):
        answer = self.invoke(copy, original, **settings)
        self.assertIn("result", answer, answer)
        with open(answer["result"]["outputs"]["report"]["path"], encoding="utf-8") as file:
            return json.load(file)

    def refused(self, copy, original, code, words):
        data = self.invoke(copy, original)["error"]["data"]
        self.assertEqual(data["code"], code, data)
        self.assertIn(words, data["message"])
        self.assertTrue(data["fix"])

    def noted(self, report, words):
        self.assertTrue(any(words in note for note in report["notes"]), report["notes"])

    def not_noted(self, report, words):
        self.assertFalse(any(words in note for note in report["notes"]), report["notes"])

    def test_describe(self):
        self.assertEqual(self.ask("describe", {})["result"]["bindings"], ["audio.analyze.compare-quality@1"])

    # scores

    def test_the_same_file_scores_5(self):
        song = self.write("same.wav", self.music[:3 * RATE])
        report = self.compare(song, song)
        self.assertEqual((report["score"], report["worst_score"], report["worst_moments"], report["shift_seconds"],
                          report["loudness_difference_db"], report["seconds_compared"], report["seconds_missing"]), (5, 5, [], 0, 0, 3, 0))
        self.assertEqual(len(report["notes"]), 1)
        self.noted(report, "not a listening test")

    def test_mp3_rates_are_in_the_right_order(self):
        song = self.write("song.wav", *self.sides())
        scores = [self.compare(self.ffmpeg(f"{rate}.mp3", "-i", song, "-b:a", rate), song, worst_moments=0)["score"]
                  for rate in ("32k", "64k", "128k")]
        self.assertLess(scores[0] + 0.1, scores[1])
        self.assertLess(scores[1] + 0.02, scores[2])
        self.assertLess(scores[2], 5)

    def test_two_runs_give_the_same_report(self):
        song = self.write("twice.wav", self.speech[:3 * RATE])
        copy = self.ffmpeg("twice.mp3", "-i", song, "-b:a", "32k")
        self.assertEqual(self.compare(copy, song), self.compare(copy, song))

    def test_a_damaged_moment_is_found(self):
        damaged = self.music[:22 * RATE].copy()
        damaged[int(13.2 * RATE):int(13.7 * RATE)] = np.random.default_rng(0).uniform(-0.3, 0.3, RATE // 2)
        report = self.compare(self.write("damaged.wav", damaged), self.write("whole.wav", self.music[:22 * RATE]))
        self.assertEqual([(part["start"], part["end"]) for part in report["parts"]], [(0, 10), (10, 20), (20, 22)])
        self.assertEqual([part["score"] == 5 for part in report["parts"]], [True, False, True])
        self.assertEqual(report["worst_score"], report["parts"][1]["score"])
        self.assertEqual([(moment["start"], moment["end"]) for moment in report["worst_moments"]], [(13, 14)])
        self.assertLess(report["worst_moments"][0]["score"], report["worst_score"])
        self.assertGreater(report["score"], report["worst_score"])

    def test_the_number_of_worst_moments(self):
        song = self.write("moments.wav", self.music[:12 * RATE])
        copy = self.ffmpeg("moments.mp3", "-i", song, "-b:a", "32k")
        self.assertEqual(len(self.compare(copy, song, worst_moments=1)["worst_moments"]), 1)

    # time shift

    def test_a_late_copy(self):
        late = np.concatenate([np.zeros(int(0.3 * RATE), np.float32), self.speech[:5 * RATE]])
        report = self.compare(self.write("late.wav", late), self.write("intime.wav", self.speech[:5 * RATE]))
        self.assertGreater(report["score"], 4.99)
        self.assertAlmostEqual(report["shift_seconds"], 0.3, 3)
        self.assertEqual((report["seconds_missing"], report["seconds_extra"]), (0, 0.3))

    def test_an_early_copy(self):
        early = self.write("early.wav", self.speech[int(0.3 * RATE):5 * RATE])
        report = self.compare(early, self.write("intime.wav", self.speech[:5 * RATE]))
        self.assertGreater(report["score"], 4.99)
        self.assertAlmostEqual(report["shift_seconds"], -0.3, 3)
        self.assertEqual((report["seconds_missing"], report["seconds_compared"], report["parts"][0]["start"]), (0.3, 4.7, 0.3))

    def test_a_shift_after_a_silent_beginning(self):
        quiet = np.zeros(11 * RATE, np.float32)
        original = self.write("intro.wav", np.concatenate([quiet, self.speech[:4 * RATE]]))
        copy = self.write("intro-late.wav", np.concatenate([quiet, np.zeros(RATE // 2, np.float32), self.speech[:4 * RATE]]))
        report = self.compare(copy, original)
        self.assertGreater(report["score"], 4.99)
        self.assertAlmostEqual(report["shift_seconds"], 0.5, 3)
        self.assertEqual((report["seconds_extra"], report["seconds_compared"]), (0.5, 15))

    def test_an_upside_down_copy_is_lined_up(self):
        report = self.compare(self.write("flipped.wav", -self.speech[:4 * RATE]), self.write("upright.wav", self.speech[:4 * RATE]))
        self.assertEqual(report["shift_seconds"], 0)
        self.assertGreater(report["score"], 4.99)

    # left and right

    def sides(self, seconds=3):
        return self.music[:seconds * RATE], self.speech[:seconds * RATE]

    def test_a_missing_side(self):
        left, right = self.sides()
        report = self.compare(self.write("half.wav", left, right * 0), self.write("stereo.wav", left, right))
        self.assertLess(report["score"], 3)
        self.noted(report, "right side of the copy is silent")
        self.not_noted(report, "left side")

    def test_damage_on_one_side_counts(self):
        left, right = self.sides()
        whole = self.write("stereo.wav", left, right)
        noise = np.random.default_rng(0).uniform(-0.2, 0.2, len(left)).astype(np.float32)
        for name, sides in (("left", (left * 0.5 + noise, right)), ("right", (left, right * 0.5 + noise))):
            with self.subTest(name):
                self.assertLess(self.compare(self.write("one-side.wav", *sides), whole, worst_moments=0)["score"], 4)

    def test_stereo_made_into_mono(self):
        left, right = self.sides()
        report = self.compare(self.write("mono.wav", (left + right) / 2), self.write("stereo.wav", left, right))
        self.assertLess(report["score"], 4)
        self.noted(report, "same sound on both sides")

    def test_mono_against_the_same_sound_on_both_sides(self):
        left, _ = self.sides()
        report = self.compare(self.write("mono.wav", left), self.write("both.wav", left, left))
        self.assertEqual((report["score"], report["loudness_difference_db"]), (5, 0))
        self.not_noted(report, "same sound on both sides")

    def test_sides_that_hardly_differ_are_not_called_stereo(self):
        left, _ = self.sides()
        report = self.compare(self.write("mono.wav", left), self.write("nearly.wav", left, left * 0.999))
        self.not_noted(report, "same sound on both sides")

    def one_side_note(self, copy, original):
        report = self.compare(self.write("flipped-side.wav", *copy), self.write("unflipped.wav", *original))
        self.assertGreater(report["score"], 4.99)
        return any("One side of the copy is upside down against the other. " in note and "played in mono" in note for note in report["notes"])

    def test_the_left_side_upside_down(self):
        left, right = self.sides()
        self.assertTrue(self.one_side_note((-left, right), (left, right)))

    def test_the_right_side_upside_down(self):
        left, right = self.sides()
        self.assertTrue(self.one_side_note((left, -right), (left, right)))

    def test_one_side_upside_down_from_a_mono_original(self):
        left, _ = self.sides()
        self.assertTrue(self.one_side_note((left, -left), (left,)))

    def test_both_sides_upside_down_give_no_note(self):
        left, right = self.sides()
        self.assertFalse(self.one_side_note((-left, -right), (left, right)))

    def test_a_copy_that_puts_a_side_right_gives_no_note(self):
        left, _ = self.sides()
        self.assertFalse(self.one_side_note((left, left), (left, -left)))

    def test_a_silent_or_unlike_side_gives_no_upside_down_note(self):
        left, right = self.sides()
        original = self.write("stereo.wav", left, right)
        other = np.random.default_rng(0).uniform(-0.1, 0.1, len(left)) - right * 0.05
        for name, side in (("silent", -right * 1e-4), ("unlike", other)):
            with self.subTest(name):
                self.not_noted(self.compare(self.write("one-sided.wav", left, side), original, worst_moments=0), "upside down")

    def flipped_in(self, seconds, *stretches, mp3=None):
        """The note about a copy whose right side is upside down in these stretches."""
        left = self.music[:seconds * RATE]
        right = np.roll(self.music, 3 * RATE)[:seconds * RATE] * 0.7 + left * 0.2
        flipped = right.copy()
        for start, end in stretches:
            flipped[start * RATE:end * RATE] *= -1
        copy = self.write("partly.wav", left, flipped)
        if mp3:
            copy = self.ffmpeg("partly.mp3", "-i", copy, "-b:a", mp3)
        report = self.compare(copy, self.write("unflipped.wav", left, right), worst_moments=0)
        return next((note for note in report["notes"] if "upside down" in note), None)

    def test_a_side_upside_down_in_the_second_half(self):
        self.assertIn("against the other from 6 to 12 seconds. The score", self.flipped_in(12, (6, 12)) or "")

    def test_a_side_upside_down_in_the_middle(self):
        self.assertIn("against the other from 3 to 6 seconds. The score", self.flipped_in(8, (3, 6)) or "")

    def test_two_stretches_upside_down(self):
        self.assertIn("against the other from 5 to 8 and from 1 to 3 seconds. The score", self.flipped_in(9, (1, 3), (5, 8)) or "")

    def test_many_stretches_upside_down(self):
        note = self.flipped_in(10, (0, 1), (2, 3), (4, 6), (7, 8), (9, 10)) or ""
        self.assertIn("against the other from 4 to 6, from 0 to 1 and from 2 to 3 seconds, and in 2 more places. The score", note)

    def test_a_stretch_upside_down_after_an_mp3(self):
        self.assertIn("against the other from 3 to 6 seconds. The score", self.flipped_in(8, (3, 6), mp3="64k") or "")

    def test_a_normal_mp3_gives_no_upside_down_note(self):
        self.assertIsNone(self.flipped_in(8, mp3="32k"))

    def test_a_pause_does_not_split_a_stretch(self):
        left = self.music[:9 * RATE].copy()
        left[4 * RATE:5 * RATE] = 0
        report = self.compare(self.write("pause-flipped.wav", left, np.concatenate([left[:2 * RATE], -left[2 * RATE:7 * RATE], left[7 * RATE:]])),
                              self.write("pause.wav", left), worst_moments=0)
        self.noted(report, "against the other from 2 to 7 seconds. The score")

    def test_surround_sound_is_mixed_to_stereo(self):
        left, right = self.sides()
        silent = left * 0
        wide = self.write("plain6.wav", left, right, silent, silent, silent, silent)
        report = self.compare(wide, wide)
        self.assertEqual(report["score"], 5)
        self.noted(report, "Surround sound was mixed to stereo")

    # lengths

    def test_lengths_near_the_limits(self):
        for seconds, ends in ((1, [1]), (10.01, [10.01]), (10.5, [10.5]), (20, [10, 20])):
            with self.subTest(seconds):
                sound = self.music[:int(seconds * RATE)]
                noisy = sound * 0.98 + np.random.default_rng(0).uniform(-0.01, 0.01, len(sound))
                report = self.compare(self.write("noisy.wav", noisy), self.write("clean.wav", sound), worst_moments=0)
                self.assertEqual([part["end"] for part in report["parts"]], ends)

    def test_half_a_second_is_refused(self):
        half, whole = self.write("half-second.wav", self.music[:RATE // 2]), self.write("long.wav", self.music[:3 * RATE])
        self.refused(half, half, "audio.too-short", "the original lasts 0.50 seconds")
        self.refused(half, whole, "audio.too-short", "the copy lasts 0.50 seconds")

    def test_sharing_less_than_a_second_is_refused(self):
        original = self.write("short.wav", self.speech[:int(1.2 * RATE)])
        self.refused(self.write("short-early.wav", self.speech[int(0.4 * RATE):int(1.6 * RATE)]), original, "audio.too-short", "share less than")

    def test_an_empty_recording_is_refused(self):
        self.refused(self.write("empty.wav", self.music[:0]), self.write("long.wav", self.music[:3 * RATE]), "audio.too-short", "the copy")

    def test_a_shorter_copy(self):
        report = self.compare(self.write("shorter.wav", self.music[:3 * RATE]), self.write("longer.wav", self.music[:5 * RATE]))
        self.assertEqual((report["score"], report["seconds_compared"], report["seconds_missing"], report["seconds_extra"]), (5, 3, 2, 0))
        self.noted(report, "2.0 seconds of the original are missing")

    def test_a_longer_copy(self):
        report = self.compare(self.write("longer.wav", self.music[:5 * RATE]), self.write("shorter.wav", self.music[:3 * RATE]))
        self.assertEqual((report["score"], report["seconds_compared"], report["seconds_missing"], report["seconds_extra"]), (5, 3, 0, 2))
        self.noted(report, "2.0 seconds that the original does not have")

    def test_too_long_is_refused(self):
        song = self.write("long.wav", self.music[:3 * RATE])
        hours = self.ffmpeg("hours.flac", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", "3700")
        self.refused(hours, song, "audio.too-long", "the copy is longer than 60 minutes")

    def test_too_long_without_a_stated_length_is_refused(self):
        song = self.write("long.wav", self.music[:3 * RATE])
        hours = self.ffmpeg("hours.aac", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", "3700", "-b:a", "8k")
        os.replace(hours, self.path("hours.bin"))
        self.refused(self.path("hours.bin"), song, "audio.too-long", "the copy is longer than 60 minutes")

    # silence and loudness

    def test_silence_in_both(self):
        silence = self.write("silence.wav", self.music[:3 * RATE] * 0)
        report = self.compare(silence, silence)
        self.assertEqual((report["score"], report["parts"][0]["silent"], report["loudness_difference_db"]), (5, True, None))
        self.noted(report, "Both recordings are silent")

    def test_silence_in_one(self):
        song, silence = self.write("long.wav", self.music[:3 * RATE]), self.write("silence.wav", self.music[:3 * RATE] * 0)
        for copy, original, words in ((silence, song, "The copy is silent"), (song, silence, "The original is silent")):
            with self.subTest(words):
                report = self.compare(copy, original)
                self.assertLess(report["score"], 2)
                self.noted(report, words)

    def test_shared_silence_does_not_raise_the_score(self):
        quiet = np.zeros(10 * RATE, np.float32)
        song = np.concatenate([self.speech[:9 * RATE], np.zeros(RATE, np.float32), quiet])
        original = self.write("pause.wav", song)
        report = self.compare(self.ffmpeg("pause.wav.mp3", "-i", original, "-b:a", "32k"), original)
        self.assertEqual([part["silent"] for part in report["parts"]], [False, True])
        self.assertEqual(report["parts"][1]["score"], 5)
        self.assertEqual(report["score"], report["parts"][0]["score"])
        self.assertLess(report["score"], 4.9)

    def test_a_quieter_copy(self):
        report = self.compare(self.write("quiet.wav", self.music[:3 * RATE] / 2), self.write("long.wav", self.music[:3 * RATE]))
        self.assertEqual(report["loudness_difference_db"], -6)
        self.noted(report, "6.0 dB quieter")

    def test_a_small_change_of_volume_hardly_counts(self):
        report = self.compare(self.write("minus3.wav", self.music[:3 * RATE] * 10 ** (-3 / 20)), self.write("long.wav", self.music[:3 * RATE]))
        self.assertGreater(report["score"], 4.9)
        self.noted(report, "3.0 dB quieter. The score hardly counts that.")

    def test_a_big_change_of_volume_lowers_the_score(self):
        song, scores = self.write("long.wav", self.music[:3 * RATE]), [4.9]
        for change in (12, 30):
            with self.subTest(change):
                report = self.compare(self.write("minus.wav", self.music[:3 * RATE] * 10 ** (-change / 20)), song)
                self.assertLess(report["score"], scores[-1])
                scores.append(report["score"])
                self.noted(report, "dB quieter. A change of volume this big lowers the score by itself.")
                self.not_noted(report, "hardly")

    # sound that starts late or has a gap

    def test_late_sound_in_a_film_keeps_its_time(self):
        song = self.write("film-sound.wav", self.speech[:4 * RATE])
        late = self.ffmpeg("late.mkv", "-itsoffset", "0.5", "-i", song, "-c:a", "pcm_s16le")
        video = self.ffmpeg("film.mkv", "-f", "lavfi", "-i", "color=s=16x16:r=10:d=5", "-i", late, "-map", "0:v", "-map", "1:a",
                            "-c:v", "ffv1", "-c:a", "copy", "-copyts")
        report = self.compare(video, song)
        self.assertAlmostEqual(report["shift_seconds"], 0.5, 2)
        self.assertGreater(report["score"], 4.9)

    def test_a_gap_keeps_its_time(self):
        sound = self.speech[:8 * RATE].copy()
        song = self.write("gap-source.wav", sound)
        gap = self.ffmpeg("gap.mkv", "-i", song, "-af", "aselect='not(between(t,3,5))'", "-c:a", "pcm_s16le")
        sound[3 * RATE:5 * RATE] = 0
        report = self.compare(gap, self.write("gap-filled.wav", sound))
        self.assertAlmostEqual(report["seconds_compared"], 8, 1)
        self.assertGreater(report["score"], 4.9)

    # recordings that do not belong together

    def test_different_recordings_are_refused(self):
        self.refused(self.write("one.wav", self.speech[:6 * RATE]), self.write("two.wav", self.music[:6 * RATE]),
                     "audio.different-recordings", "do not seem to be the same recording")

    def test_high_sounds_are_not_called_loose(self):
        tone = self.write("high.wav", 0.3 * np.sin(2 * np.pi * 15000 * np.arange(3 * RATE) / RATE))
        for name, copy in (("itself", tone), ("its MP3", self.ffmpeg("high.mp3", "-i", tone, "-b:a", "128k"))):
            with self.subTest(name):
                self.not_noted(self.compare(copy, tone), "only loosely")

    def test_a_telephone_like_copy_is_called_loose(self):
        song = self.write("long.wav", self.music[:3 * RATE])
        phone = self.ffmpeg("phone.wav", "-i", song, "-af", "highpass=400,highpass=400,lowpass=3000,lowpass=3000", "-ar", "8000")
        self.noted(self.compare(phone, song), "only loosely")

    def at_speed(self, ratio, seconds=10):
        sound = self.speech[:seconds * RATE]
        return np.interp(np.arange(int(len(sound) / ratio)) * ratio, np.arange(len(sound)), sound)

    def test_another_speed_is_refused(self):
        original = self.write("speed.wav", self.speech[:10 * RATE])
        for ratio, words in ((1.001, "0.1% faster"), (1.005, "0.5% faster"), (25 / 24, "4.2% faster"), (0.98, "2.0% slower")):
            with self.subTest(words):
                self.refused(self.write("sped.wav", self.at_speed(ratio)), original, "audio.different-speed", words)

    def test_another_tempo_is_refused(self):
        original = self.write("speed.wav", self.speech[:10 * RATE])
        self.refused(self.ffmpeg("tempo.wav", "-i", original, "-af", "atempo=1.04"), original, "audio.different-speed", "faster")

    def test_a_slow_drift_is_noted(self):
        report = self.compare(self.write("drift.wav", self.at_speed(1.0002)), self.write("speed.wav", self.speech[:10 * RATE]))
        self.noted(report, "12 thousandths of a second earlier every minute")

    def test_a_jump_in_time_is_followed(self):
        original = self.speech[:10 * RATE]
        both = np.concatenate([original, self.music[:10 * RATE]])
        jump = np.concatenate([original, np.zeros(RATE // 5, np.float32), self.music[:10 * RATE]])
        report = self.compare(self.write("jump.wav", jump), self.write("nojump.wav", both))
        self.assertGreater(report["worst_score"], 4.9)
        self.noted(report, "between 0.000 and 0.200 seconds")

    # files that cannot be used

    def test_a_missing_original_is_refused(self):
        self.refused(self.write("long.wav", self.music[:3 * RATE]), None, "input.missing", "no original")

    def test_no_sound_is_refused(self):
        song = self.write("long.wav", self.music[:3 * RATE])
        picture = self.ffmpeg("picture.png", "-f", "lavfi", "-i", "color=s=16x16", "-frames:v", "1")
        self.refused(song, picture, "audio.no-sound", "the original has no sound")

    def test_an_unreadable_file_is_refused(self):
        with open(self.path("text.mp3"), "w", encoding="utf-8") as file:
            file.write("this is not a recording\n" * 50)
        self.refused(self.path("text.mp3"), self.write("long.wav", self.music[:3 * RATE]), "audio.unreadable", "the copy is not a sound file")

    def test_cut_off_files_are_refused(self):
        song = self.write("long.wav", self.music[:6 * RATE])
        for name, arguments in (("cut.wav", ()), ("cut.ogg", ("-c:a", "libvorbis")), ("cut.mp3", ()), ("cut.flac", ()), ("cut.mka", ("-c:a", "flac"))):
            with self.subTest(name):
                with open(self.ffmpeg(name, "-i", song, *arguments), "r+b") as file:
                    file.truncate(os.path.getsize(self.path(name)) * 6 // 10)
                self.refused(self.path(name), song, "audio.incomplete", "the copy is damaged, or was cut off")

    def test_a_cut_off_film_is_refused(self):
        song = self.write("long.wav", self.music[:6 * RATE])
        film = self.ffmpeg("cut-film.mkv", "-f", "lavfi", "-i", "color=s=16x16:r=10:d=6", "-i", song, "-c:v", "ffv1", "-c:a", "flac")
        with open(film, "r+b") as file:
            file.truncate(os.path.getsize(film) * 6 // 10)
        self.refused(film, song, "audio.incomplete", "the copy is damaged, or was cut off")

    def test_a_file_damaged_in_the_middle_is_refused(self):
        song = self.write("long.wav", self.music[:6 * RATE])
        film = self.ffmpeg("scratched.mkv", "-f", "lavfi", "-i", "color=s=16x16:r=10:d=6", "-i", song, "-c:v", "ffv1", "-c:a", "flac")
        with open(film, "r+b") as file:
            file.seek(os.path.getsize(film) // 2)
            file.write(bytes(3000))
        self.refused(film, song, "audio.incomplete", "the copy is damaged, or was cut off")


if __name__ == "__main__":
    unittest.main()
