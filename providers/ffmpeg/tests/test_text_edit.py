"""Editing a video by its transcript. Every word of the test video has a colour and a tone of its own."""
import array
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest

import imageio_ffmpeg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402
import text_edit  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def spoken(text, gaps=(), length=0.4):
    """[(word, start, end)], with extra silence before the word numbers in `gaps`."""
    out, now = [], 0.0
    for n, word in enumerate(text.split()):
        now += dict(gaps).get(n, 0)
        out.append((word, round(now, 3), round(now + length, 3)))
        now += length
    return out


class ReadingAnEdit(unittest.TestCase):
    def kept(self, before, after, gaps=()):
        words = spoken(before, gaps)
        keep, added = text_edit.kept_words(words, after)
        return " ".join(words[n][0] for n in keep), added, keep

    def test_deleted_words_and_sentences(self):
        self.assertEqual(self.kept("so um I think we uh should go", "so I think we should go")[:2], ("so I think we should go", []))
        self.assertEqual(self.kept("Hello all. This is dull. Goodbye.", "Hello all.\n\nGoodbye.")[:2], ("Hello all. Goodbye.", []))

    def test_case_punctuation_and_accents_are_no_change(self):
        text = "Well, the café's well-known; it's 9.30 already."
        self.assertEqual(self.kept(text, "well the CAFE\u2019S well known its 9 30 already!")[0], text)

    def test_a_corrected_spelling_cuts_nothing(self):
        text = "I am Annalis Kowalksik from Lauds today"
        self.assertEqual(self.kept(text, "I am Anneliese Kowalczyk from Łódź today")[:2], (text, []))

    def test_a_correction_beside_a_deletion_does_not_bring_the_deleted_word_back(self):
        for before, alone, both, left in (
                ("hello um Kowalchik today", "hello um Kowalczyk today", "hello Kowalczyk today", "hello Kowalchik today"),
                ("hello Kowalchik um today", "hello Kowalczyk um today", "hello Kowalczyk today", "hello Kowalchik today"),
                ("um Kowalchik", "um Kowalczyk", "Kowalczyk", "Kowalchik"),
                ("hello um Umer today", "hello um Umar today", "hello Umar today", "hello Umer today"),
                ("from um Kasim abad uh today", "from um Qasimabad uh today", "from Qasimabad today", "from Kasim abad today"),
                ("I am uh Annalis um Kowalksik today", "I am uh Anneliese um Kowalczyk today",
                 "I am Anneliese Kowalczyk today", "I am Annalis Kowalksik today")):
            with self.subTest(both=both):
                self.assertEqual(self.kept(before, alone)[:2], (before, []))
                self.assertEqual(self.kept(before, both)[:2], (left, []))

    def test_a_correction_too_different_to_recognise_beside_a_deletion_is_reported(self):
        self.assertEqual(self.kept("from um Lauds today", "from um Łódź today")[:2], ("from um Lauds today", []))
        self.assertEqual(self.kept("from um Lauds today", "from Łódź today")[:2], ("from today", ["łodz"]))

    def test_a_word_added_in_place_of_a_long_deletion_keeps_nothing_by_chance(self):
        before = "we go there and every time it rains we say never again but then home"
        self.assertEqual(self.kept(before, "we go over home")[:2], ("we go home", ["over"]))

    def test_a_second_take_is_kept_whole_and_not_mixed_from_both(self):
        _, _, keep = self.kept("we start on Monday we start on Monday morning", "we start on Monday morning")
        self.assertEqual(keep, [4, 5, 6, 7, 8])
        _, _, keep = self.kept("we start on Monday we start on Monday", "we start on Monday")
        self.assertIn(keep, ([0, 1, 2, 3], [4, 5, 6, 7]))

    def test_between_equal_ways_the_cut_goes_where_the_pause_is(self):
        # "the" twice: only the second one stands behind a pause, so the cut that uses it is cheaper
        _, _, keep = self.kept("go the bad the end", "go the end", gaps=[(3, 1.0)])
        self.assertEqual(keep, [0, 3, 4])

    def test_words_nobody_says_are_reported(self):
        kept, added, _ = self.kept("we paint the wall today", "we paint the extremely wall today")
        self.assertEqual((kept, added), ("we paint the wall today", ["extremely"]))

    def test_a_sentence_moved_elsewhere_is_reported(self):
        _, added, _ = self.kept("One thing first. Then another matter follows here.", "Then another matter follows here. One thing first.")
        self.assertEqual(added, ["one", "thing", "first"])

    def test_writing_without_spaces_and_joined_scripts(self):
        words = [("今日は", 0, .4), ("とても", .4, .8), ("いい", .8, 1.2), ("天気", 1.2, 1.6)]
        self.assertEqual(text_edit.kept_words(words, "今日はいい天気"), ([0, 2, 3], []))
        for before, after in (("یہ میری نئی کتاب ہے۔", "یہ میری کتاب ہے"), ("यह मेरी नई किताब है।", "यह मेरी किताब है")):
            self.assertEqual(self.kept(before, after)[2], [0, 1, 3, 4])

    def test_a_sound_without_letters_follows_its_neighbour(self):
        self.assertEqual(self.kept("yes … no no maybe", "yes maybe")[0], "yes … maybe")

    def test_random_deletions_always_give_the_text_back(self):
        pick = random.Random(5)
        for _ in range(200):
            words = spoken(" ".join(pick.choice("a b c the of to and go we it".split()) for _ in range(pick.randint(2, 40))))
            left = [w[0] for w in words if pick.random() < 0.7] or [words[0][0]]
            keep, added = text_edit.kept_words(words, " ".join(left))
            self.assertEqual(([words[n][0] for n in keep], added), (left, []))

    def test_an_hour_of_speech_is_read_quickly(self):
        pick = random.Random(7)
        common = "the a of to and in is that it you".split()
        words = [pick.choice(common) if pick.random() < .35 else f"w{pick.randint(0, 900)}" for _ in range(9000)]
        left = [w for n, w in enumerate(words) if n // 30 % 4]
        begin = time.monotonic()
        keep, added = text_edit.kept_words(spoken(" ".join(words)), " ".join(left))
        self.assertLess(time.monotonic() - begin, 60)
        self.assertEqual(([words[n] for n in keep], added), (left, []))


class PlacingCuts(unittest.TestCase):
    def test_a_pause_is_shortened_to_the_breath_and_kept_pauses_stay(self):
        words = spoken("a b c d", gaps=[(1, 2), (2, 2), (3, 2)])
        loud = [0] * 1000
        found = text_edit.spans(words, [0, 2, 3], 8.0, 0.15, loud, 0)
        self.assertEqual([(round(a, 3), round(b, 3)) for a, b in found], [(0.0, 0.55), (4.65, 8.0)])

    def test_words_without_a_pause_are_cut_at_the_quietest_place(self):
        words = spoken("a b c")
        loud = [100] * 120
        loud[42:45] = [0, 0, 0]              # 0.42 to 0.45 s, a little after the time the word was heard to end
        found = text_edit.spans(words, [0, 2], 1.2, 0.15, loud, 0)
        self.assertAlmostEqual(found[0][1], 0.435, places=3)

    def test_cuts_fall_between_whole_pictures(self):
        for a, b in text_edit.spans(spoken("a b c d e"), [0, 2, 4], 2.0, 0.1, [0] * 200, 25):
            self.assertAlmostEqual(a * 25, round(a * 25))
            self.assertAlmostEqual(b * 25, round(b * 25))


class CuttingTheVideo(unittest.TestCase):
    COLOURS = {"red": (255, 0, 0), "lime": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0), "white": (255, 255, 255)}
    TONES = {"red": 400, "lime": 600, "blue": 900, "yellow": 1300, "white": 1900}

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = cls.tmp.name
        inputs, joined = [], ""
        for n, name in enumerate(cls.COLOURS):       # one second for each word, spoken from .2 to .8
            inputs += ["-f", "lavfi", "-i", f"color={name}:s=65x48:r=25:d=1",
                       "-f", "lavfi", "-i", f"aevalsrc='between(t,.2,.8)*.4*sin(2*PI*{cls.TONES[name]}*t)':s=16000:d=1"]
            joined += f"[{2 * n}:v][{2 * n + 1}:a]"
        cls.video = os.path.join(cls.dir, "talk.mkv")
        subprocess.run([FFMPEG, "-v", "error", "-y", *inputs, "-filter_complex", f"{joined}concat=n=5:v=1:a=1[v][a]", "-map", "[v]",
                        "-map", "[a]", "-c:v", "ffv1", "-c:a", "pcm_s16le", cls.video], check=True)
        cls.words = [{"text": name, "start": n + .2, "end": n + .8} for n, name in enumerate(cls.COLOURS)]
        cls.transcript = cls.write("words.json", json.dumps({"segments": [{"words": cls.words}]}))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def write(cls, name, text, encoding="utf-8"):
        path = os.path.join(cls.dir, name)
        with open(path, "w", encoding=encoding) as f:
            f.write(text)
        return path

    def edit(self, text, video=None, transcript=None, encoding="utf-8", **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        made = adapter.invoke({"capability": "video.timeline.edit-by-text@1", "settings": settings, "output_dir": out, "inputs": {
            "video": {"path": video or self.video}, "transcript": {"path": transcript or self.transcript},
            "text": {"path": self.write("text.txt", text, encoding)}}})["outputs"]["video"]
        self.assertEqual(os.listdir(out), ["video.mp4"])
        return made

    def seen(self, path):
        """The colour of every picture."""
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vf", "scale=1:1:flags=area,format=rgb24", "-f", "rawvideo", "-"],
                             capture_output=True, check=True).stdout
        return [min(self.COLOURS, key=lambda c: sum((a - b) ** 2 for a, b in zip(self.COLOURS[c], raw[n:n + 3])))
                for n in range(0, len(raw), 3)]

    def heard(self, path):
        """The tone of every 40 ms, or None where it is quiet."""
        sound = array.array("h", subprocess.run([FFMPEG, "-v", "error", "-i", path, "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                                                capture_output=True, check=True).stdout)
        out = []
        for at in range(0, len(sound) - 319, 320):
            part = sound[at:at + 320]
            power = {name: math.hypot(sum(v * math.cos(2 * math.pi * hz * n / 8000) for n, v in enumerate(part)),
                                      sum(v * math.sin(2 * math.pi * hz * n / 8000) for n, v in enumerate(part))) / 320
                     for name, hz in self.TONES.items()}
            best = max(power, key=power.get)
            out.append(best if power[best] > 1000 else None)
        return out

    @staticmethod
    def order(names):
        out = []
        for name in names:
            if name and (not out or out[-1] != name):
                out.append(name)
        return out

    def test_picture_and_sound_of_a_deleted_word_go_together(self):
        made = self.edit("Red, blue, white.")
        seen, heard = self.seen(made["path"]), self.heard(made["path"])
        self.assertEqual(self.order(seen), ["red", "blue", "white"])
        self.assertEqual(self.order(heard), ["red", "blue", "white"])
        for at, tone in enumerate(heard):               # at every moment the sound belongs to the picture
            if tone and at < len(seen):
                self.assertIn(tone, seen[max(0, at - 1):at + 2], at)
        for name in ("red", "blue", "white"):           # 0.6 s of each word, all of it
            self.assertGreaterEqual(heard.count(name), 14)
        self.assertEqual((made["props"]["cuts"], made["props"]["words_removed"]), (2, 2))
        self.assertAlmostEqual(made["props"]["duration"], 5 - made["props"]["seconds_removed"], delta=0.1)
        self.assertEqual((made["props"]["width"], made["props"]["height"]), (64, 48))
        self.assertNotIn("warnings", made["props"])

    def test_the_start_and_the_end_can_go(self):
        made = self.edit("lime blue yellow")
        self.assertEqual(self.order(self.heard(made["path"])), ["lime", "blue", "yellow"])
        self.assertAlmostEqual(made["props"]["duration"], 2.6 + 2 * 0.15, delta=0.1)

    def test_breath_sets_the_silence_around_a_cut(self):
        tight, loose = (self.edit("red white", breath=b)["props"]["duration"] for b in (0, 0.2))
        self.assertAlmostEqual(loose - tight, 0.4, delta=0.09)

    def test_an_unchanged_text_cuts_nothing_and_says_so(self):
        made = self.edit("red lime blue yellow white", encoding="utf-16")
        self.assertAlmostEqual(made["props"]["duration"], 5, delta=0.05)
        self.assertEqual(made["props"]["cuts"], 0)
        self.assertIn("nothing was cut", made["props"]["warnings"][0])

    def test_sound_that_starts_late_stays_with_its_picture(self):
        late = os.path.join(self.dir, "late.mkv")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", self.video, "-ss", "1", "-i", self.video, "-map", "0:v", "-map", "1:a",
                        "-af", "asetpts=PTS+1/TB", "-c:v", "copy", "-c:a", "pcm_s16le", late], check=True)
        made = self.edit("lime blue white", video=late, transcript=self.write("late.json", json.dumps(
            {"segments": [{"words": self.words[1:]}]})))
        self.assertEqual(self.order(self.heard(made["path"])), ["lime", "blue", "white"])
        self.assertEqual(self.order(self.seen(made["path"]))[-3:], ["lime", "blue", "white"])

    def test_hundreds_of_cuts_stay_in_sync(self):
        video = os.path.join(self.dir, "long.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-stream_loop", "59", "-i", self.video, "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", "-vf", "scale=64:48", "-c:a", "aac", video], check=True)
        words = [{"text": f"{w['text']}{lap}", "start": w["start"] + 5 * lap, "end": w["end"] + 5 * lap}
                 for lap in range(60) for w in self.words]
        left = [w["text"] for n, w in enumerate(words) if n % 2 == 0]
        made = self.edit(" ".join(left), video=video, transcript=self.write("long.json", json.dumps({"segments": [{"words": words}]})))
        self.assertGreaterEqual(made["props"]["cuts"], 149)
        seen, heard = self.seen(made["path"]), self.heard(made["path"])
        self.assertEqual(self.order(heard), [w.rstrip("0123456789") for w in left])
        apart = [at for at, tone in enumerate(heard) if tone and tone not in seen[max(0, at - 2):at + 3]]
        self.assertEqual(apart, [])

    def test_what_cannot_work_says_why(self):
        silent = os.path.join(self.dir, "silent.mkv")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", self.video, "-an", "-c", "copy", silent], check=True)
        past = self.write("past.json", json.dumps({"segments": [{"words": [{"text": "red", "start": 90, "end": 91}]}]}))
        for code, text, more in (
                ("video.text", " \n-- ", {}), ("video.other-words", "completely different sentences here", {}),
                ("video.no-tracks", "red", {"video": silent}), ("video.past-end", "red", {"transcript": past}),
                ("video.transcript", "red", {"transcript": self.write("list.json", "[1, 2]")}),
                ("video.transcript", "red", {"transcript": self.write("bad.json", "{")}),
                ("video.no-speech", "red", {"transcript": self.write("none.json", '{"segments": []}')})):
            with self.subTest(code=code, text=text), self.assertRaises(adapter.Stop) as caught:
                self.edit(text, **more)
            self.assertEqual(caught.exception.code, code)
            self.assertTrue(caught.exception.fix)


if __name__ == "__main__":
    unittest.main()
