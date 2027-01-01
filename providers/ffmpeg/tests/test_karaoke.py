"""Karaoke videos: what is read from the lyrics, where lines stand, and what is really drawn at which moment."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import adapter  # noqa: E402
import karaoke  # noqa: E402

SUNG, WAITING = (255, 0, 0), (0, 0, 255)
LOOK = {"color": "#0000FF", "sung_color": "#FF0000", "background_color": "#000000", "width": 640, "countdown": False}
WORDS = "[00:03.00]<00:03.00>Little <00:04.00>river <00:05.00>runs<00:06.00>\n[00:06.50]<00:06.50>over <00:07.00>stones<00:08.00>\n"


def words(line):
    return [(word, round(start, 2), round(end, 2)) for word, start, end in line]


class Lyrics(unittest.TestCase):
    def test_lrc_with_the_time_of_every_word(self):
        lines, facts, timed = karaoke.read_lrc("[ti: Song ]\n[ar:Singer]\n" + WORDS)
        self.assertEqual(words(lines[0]), [("Little ", 3, 4), ("river ", 4, 5), ("runs", 5, 6)])
        self.assertEqual((facts["ti"], facts["ar"], timed), ("Song", "Singer", True))

    def test_syllables_stay_in_one_word(self):
        for line in ("[00:01.00]<00:01.00>Ha<00:01.50>ppy <00:02.00>day<00:03.00>", "[00:01.00]Ha[00:01.50]ppy [00:02.00]day[00:03.00]",
                     "[00:01.00] <00:01.00> Ha<00:01.50>ppy  <00:02.00>  day <00:03.00>"):
            lines, _, _ = karaoke.read_lrc(line)
            self.assertEqual(words(lines[0]), [("Ha", 1, 1.5), ("ppy ", 1.5, 2), ("day", 2, 3)], line)

    def test_plain_lrc_shares_the_time_out_and_ends_with_the_next_line(self):
        lines, _, timed = karaoke.read_lrc("[00:10.00]aa bbbb\n[00:12]\n[00:20.0]ccc\n")
        self.assertFalse(timed)
        self.assertEqual(words(lines[0])[0][:2], ("aa ", 10))
        self.assertAlmostEqual(lines[0][0][2], 10 + 2 / 3)
        self.assertAlmostEqual(lines[0][1][2], 12)
        self.assertLess(lines[1][0][2], 23)             # nobody sings three letters until the end of the song

    def test_a_chorus_with_several_times_and_an_offset(self):
        lines, _, _ = karaoke.read_lrc("[offset:+500]\n[00:10.00][00:30.00]la la\n[00:20.00]verse\n")
        self.assertEqual([(karaoke.text_of(line), line[0][1]) for line in lines], [("la la", 9.5), ("verse", 19.5), ("la la", 29.5)])

    def test_times_that_run_backwards_do_not_break_a_line(self):
        lines, _, _ = karaoke.read_lrc("[00:05.00]<00:05.00>one <00:04.00>two <00:06.00>three<00:05.00>\n[00:03.00]zero")
        times = [t for _, start, end in lines[1] for t in (start, end)]
        self.assertEqual(times, sorted(times))
        self.assertEqual(karaoke.text_of(lines[0]), "zero")

    def test_captions_with_and_without_word_times(self):
        lines, timed = karaoke.read_cues([(5, 7, "\u266a <i>Tom &amp; <00:00:06.000>me</i> \u266a"), (1, 2, "\u266a"), (2, 3, "hey")])
        self.assertEqual(words(lines[1])[0], ("Tom ", 5, words(lines[1])[0][2]))
        self.assertEqual(karaoke.text_of(lines[1]), "Tom & me")
        self.assertEqual(words(lines[1])[-1], ("me", 6, 7))
        self.assertEqual(len(lines), 2)
        self.assertFalse(timed)

    def test_a_word_left_alone_joins_the_line_it_begins(self):
        lines, _ = karaoke.read_cues([(1, 1.1, "We"), (2, 4, "praise you"), (5, 6, "Yeah!"), (6, 7, "yeah"), (7, 8, "Yeah"), (12, 13, "late")])
        self.assertEqual([karaoke.text_of(line) for line in lines], ["We praise you", "Yeah!", "yeah", "Yeah", "late"])
        self.assertEqual(words(lines[0])[0], ("We ", 1, 1.1))

    def test_the_syllables_of_a_karaoke_editor(self):
        head = "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        lines, timed = karaoke.read_ass(head + "\n".join([
            "Comment: 0,0:00:01.00,0:00:05.00,Default,,0,0,0,karaoke,{\\k50}not {\\k50}this",
            "Dialogue: 0,0:00:02.00,0:00:06.00,Default,,0,0,0,karaoke,{\\an8\\k100}{\\k50}Hel{\\kf50}lo, {\\i1}{\\K25}you\\N{\\ko75}there",
            "Dialogue: 0,0:00:02.00,0:00:06.00,Default,,0,0,0,fx,{\\move(1,2,3,4)}Hel",
            "Dialogue: 0,0:00:07.00,0:00:08.00,Default,,0,0,0,,{\\p1}m 0 0 l 9 9{\\p0}"]))
        self.assertEqual([words(line) for line in lines],
                         [[("Hel", 3, 3.5), ("lo, ", 3.5, 4), ("you ", 4, 4.25), ("there", 4.25, 5)]])
        self.assertTrue(timed)

    def test_clocks(self):
        self.assertEqual([karaoke.seconds(c) for c in ("01:02.50", "1:02", "01:02:50", "1:01:02.500", "00:01,5")], [62.5, 62, 62.5, 3662.5, 1.5])

    def test_long_lines_are_broken_and_a_long_word_gets_smaller(self):
        line = karaoke.spread("one two three four five six", 0, 6)
        def widths(texts): return [10 * len(text) for text in texts]
        broken = karaoke.fit([line, karaoke.spread("w" * 40, 6, 7)], widths, 150)
        self.assertEqual("".join(karaoke.text_of(words) for words, _ in broken[:-1]), "one two three four five six")
        self.assertTrue(all(widths([karaoke.text_of(words).strip()])[0] <= 150 for words, _ in broken[:-1]))
        self.assertAlmostEqual(broken[-1][1], 150 / 400)
        self.assertEqual(len(karaoke.fit([karaoke.spread("\u541b\u306e\u540d\u306f\u5922\u306e\u4e2d", 0, 7)], widths, 40)), 2)

    def test_a_line_is_broken_between_words_and_not_between_syllables(self):
        head = "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        (line,), _ = karaoke.read_ass(head + "Dialogue: 0,0:00:01.00,0:00:06.00,Default,,0,0,0,,"
                                      "{\\k100}sing {\\k50}won{\\k50}der{\\k100}ful {\\k100}day")
        self.assertEqual([karaoke.text_of(part) for part in karaoke.cut(line, 2)], ["sing ", "wonderful day"])
        self.assertEqual([word for part in karaoke.cut(line, 2) for word in part], line)      # every syllable keeps its time
        def widths(texts): return [10 * len(text) for text in texts]
        for room, expected in ((180, ["sing wonderful day"]), (140, ["sing ", "wonderful day"]), (90, ["sing ", "wonderful ", "day"]),
                               (60, ["sing ", "wonderful ", "day"])):
            broken = karaoke.fit([line], widths, room)
            self.assertEqual([karaoke.text_of(part) for part, _ in broken], expected, room)
            self.assertEqual([word for part, _ in broken for word in part], line)
        self.assertAlmostEqual(broken[1][1], 60 / 90)           # a word too wide for the line gets smaller

    def test_syllables_of_writing_without_spaces_can_still_be_broken(self):
        for text in ("\u541b\u306e\u540d\u306f", "\u0e23\u0e31\u0e01\u0e40\u0e18\u0e2d"):
            line = [(char, n, n + 1) for n, char in enumerate(text)]
            self.assertEqual(len(karaoke.cut(line, 2)), 2, text)

    def test_the_next_line_is_shown_before_it_is_sung_and_no_place_is_used_twice(self):
        lines = [[(f"line{n}", 10 + 2 * n, 11.8 + 2 * n)] for n in range(7)] + [[("late", 40, 41)]]
        for rows in (1, 2, 3, 6):
            shown, entries = karaoke.schedule(lines, rows, 60)
            self.assertEqual([start for start, _ in entries], [10, 40])
            for n, (row, show, hide) in enumerate(shown):
                self.assertLessEqual(show, lines[n][0][1])
                self.assertGreaterEqual(hide, lines[n][-1][2])
                if rows > 1:
                    self.assertLessEqual(show, lines[n][0][1] - 1.9)
                for other, begin, end in shown[:n]:
                    self.assertTrue(other != row or end <= show or begin >= hide)


class Karaoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.song = os.path.join(cls.tmp.name, "song.wav")
        subprocess.run([adapter.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "sine=f=300:d=10", cls.song], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make(self, text, ending="lrc", audio=None, inputs=None, **settings):
        folder = tempfile.mkdtemp(dir=self.tmp.name)
        lyrics = os.path.join(folder, f"it's 100% [mine].{ending}")
        with open(lyrics, "w", encoding="utf-8") as f:
            f.write(text)
        return adapter.invoke({"capability": "video.generate.karaoke@1", "output_dir": folder, "settings": {**LOOK, **settings},
                               "inputs": {"audio": {"path": audio or self.song}, "lyrics": {"path": lyrics}, **(inputs or {})}})["outputs"]["video"]

    def look(self, video, at):
        """({places of sung ink}, {places of waiting ink}) as (x, y) at a time."""
        wide, high = video["props"]["width"], video["props"]["height"]
        data = subprocess.run([adapter.FFMPEG, "-v", "error", "-ss", str(at), "-i", video["path"], "-frames:v", "1", "-f", "rawvideo",
                               "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        self.assertEqual(len(data), wide * high * 3)
        found = {"sung": [], "waiting": []}
        for n in range(0, len(data), 3):
            red, green, blue = data[n:n + 3]
            if green < 100 and max(red, blue) > 180 and min(red, blue) < 80:
                found["sung" if red > blue else "waiting"].append((n // 3 % wide, n // 3 // wide))
        return found["sung"], found["waiting"]

    def test_words_fill_from_left_to_right_as_they_are_sung(self):
        video = self.make(WORDS, lines=1)
        self.assertEqual(self.look(video, 2.5)[0], [])
        share = []
        for at in (3.5, 4.5, 5.5):
            sung, waiting = self.look(video, at)
            self.assertLessEqual(max(x for x, _ in sung), min(x for x, _ in waiting) + 3)
            share.append(len(sung) / (len(sung) + len(waiting)))
        self.assertEqual(share, sorted(share))
        self.assertLess(share[0], 0.35)
        self.assertGreater(share[2], 0.6)
        self.assertEqual(self.look(video, 5.98)[1][5:], [])
        self.assertAlmostEqual(video["props"]["duration"], 10, delta=0.1)
        self.assertNotIn("warnings", video["props"])

    def test_words_read_from_the_right_light_up_from_the_right(self):
        video = self.make("[00:03.00]<00:03.00>\u06cc\u06c1 <00:04.00>\u0632\u0646\u062f\u06af\u06cc <00:05.00>\u062e\u0648\u0628\u0635\u0648\u0631\u062a<00:06.00>", lines=1)
        sung, waiting = self.look(video, 4.5)
        self.assertGreaterEqual(min(x for x, _ in sung), max(x for x, _ in waiting) - 3)

    def test_a_countdown_and_the_title_come_before_the_singing(self):
        text = "[ti:Song]\n[00:07.00]hello there\n"
        with_dots, without = (self.look(self.make(text, countdown=on), 4.5) for on in (True, False))
        self.assertTrue(with_dots[0])
        self.assertEqual(without[0], [])
        video = self.make(text)
        self.assertTrue(self.look(video, 1.5)[1])           # the title, long before the words come at 3 seconds
        self.assertEqual(self.look(self.make(text.split("\n", 1)[1]), 1.5)[1], [])

    def test_delay_moves_the_words(self):
        self.assertTrue(self.look(self.make(WORDS, delay=-2), 1.8)[0])
        self.assertEqual(self.look(self.make(WORDS, delay=2), 4.5)[0], [])

    def test_captions_from_every_subtitle_format(self):
        srt = "1\n00:00:02,000 --> 00:00:04,000\nhello there\n"
        ass = ("[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize\nStyle: Default,Arial,20\n\n[Events]\n"
               "Format: Layer, Start, End, Style, Text\nDialogue: 0,0:00:02.00,0:00:04.00,Default,hello there\n")
        for ending, text in (("srt", srt), ("ass", ass), ("vtt", "WEBVTT\n\n00:02.000 --> 00:04.000\nhello <00:00:03.000>there\n")):
            video = self.make(text, ending)
            self.assertEqual(video["props"]["lines"], 1)
            self.assertEqual("warnings" in video["props"], ending != "vtt")
            sung, waiting = self.look(video, 3)
            self.assertTrue(sung and waiting, ending)

    def test_a_picture_behind_the_words_and_other_shapes(self):
        picture = os.path.join(self.tmp.name, "back.png")
        subprocess.run([adapter.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=0x00FF00:s=301x200", "-frames:v", "1", picture], check=True)
        video = self.make(WORDS, inputs={"background": {"path": picture}}, aspect="9:16", width=360, lines=6, size=2)
        self.assertEqual((video["props"]["width"], video["props"]["height"]), (360, 640))
        sung, waiting = self.look(video, 4.5)
        self.assertTrue(sung and waiting)
        corner = subprocess.run([adapter.FFMPEG, "-v", "error", "-i", video["path"], "-frames:v", "1", "-vf", "crop=2:2:0:0", "-f", "rawvideo",
                                 "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout[:3]
        self.assertTrue(90 < corner[1] < 140 and max(corner[0], corner[2]) < 20, tuple(corner))

    def test_words_stay_inside_the_picture(self):
        long = "[00:01.00]" + "A very long line that nobody could ever read in one go on a small screen " * 2
        for text, aspect in ((long, "16:9"), (long, "9:16"), ("[00:01.00]" + "W" * 25, "16:9"), ("[00:01.00]" + "W" * 100, "16:9")):
            video = self.make(text, aspect=aspect, width=640, size=2, lines=2)
            for at in (1.5, 5, 7):
                sung, waiting = self.look(video, at)
                places = [x for x, _ in sung + waiting]
                self.assertTrue(places and min(places) > 6 and max(places) < 634, (text, aspect, at))

    def test_what_looks_like_a_command_is_only_a_word(self):
        plain, tricky = (self.make(f"[00:02.00]a {text} b", lines=1) for text in ("x", "{\\pos(9,9)}\\N"))
        self.assertGreater(len(self.look(tricky, 1)[1]), 2 * len(self.look(plain, 1)[1]))

    def test_lines_after_the_song_are_reported(self):
        video = self.make(WORDS + "[00:30.00]<00:30.00>too <00:31.00>late")
        self.assertIn("1 line ", video["props"]["warnings"][0])

    def test_lyrics_that_cannot_be_used_say_why(self):
        for text, code in (("just words\n", "video.bad-lyrics"), ("", "video.bad-lyrics"), ("[01:00.00]too late", "video.bad-lyrics")):
            with self.assertRaises(adapter.Stop) as caught:
                self.make(text)
            self.assertEqual(caught.exception.code, code)
        with self.assertRaises(ValueError):
            self.make(WORDS, color="red;x")

    def test_works_in_its_own_process(self):
        folder = tempfile.mkdtemp(dir=self.tmp.name)
        lyrics = os.path.join(folder, "words.lrc")
        with open(lyrics, "w", encoding="utf-16") as f:
            f.write(WORDS)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.generate.karaoke@1", "inputs": {"audio": {"path": self.song}, "lyrics": {"path": lyrics}},
            "settings": LOOK, "output_dir": folder}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", adapter.__file__], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(json.loads(done.stdout)["result"]["outputs"]["video"]["props"]["lines"], 2, done.stdout)


if __name__ == "__main__":
    unittest.main()
