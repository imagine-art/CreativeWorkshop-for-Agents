"""Subtitles that are too long, too quick or overlap become readable, and every word stays.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_subtitle_readable.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
import subtitle_readable as readable  # noqa: E402


def srt(*cues):
    return "\n".join(f"{n}\n{readable.clock(start, False)} --> {readable.clock(end, False)}\n{text}\n"
                     for n, (start, end, text) in enumerate(cues, 1))


def improve(text, vtt=False, longest=42, most=2, speed=17, shortest=1):
    made, report = readable.make_readable(text, vtt, longest, most, speed, shortest)
    cues = [item for item in readable.parse(made, vtt) if isinstance(item, readable.Cue)]
    return made, cues, report


def words(cues):
    return " ".join(readable.TAG.sub("", line) for cue in cues for line in cue.lines).split()


class SubtitleReadableTests(unittest.TestCase):
    def test_a_long_caption_is_split_between_sentences(self):
        text = ("Welcome to our tour of the old harbour, where boats still land their catch. "
                "Our first stop is the lighthouse, which has guided ships for a long time.")
        _, cues, report = improve(srt((1, 11, text)))
        self.assertEqual(len(cues), 2)
        self.assertTrue(cues[0].lines[-1].endswith("catch."))
        self.assertEqual(words(cues), text.split())
        self.assertTrue(all(len(line) <= 42 for cue in cues for line in cue.lines))
        self.assertEqual((cues[0].start, cues[1].end), (1, 11))
        self.assertAlmostEqual(cues[1].start - cues[0].end, 0.08, places=3)
        self.assertEqual((report["split"], report["still_hard_to_read"]), (1, []))

    def test_lines_are_balanced_and_break_after_punctuation(self):
        _, cues, report = improve(srt((0, 5, "When the storm is over, we will go down to the beach together")))
        self.assertEqual(cues[0].lines, ["When the storm is over,", "we will go down to the beach together"])
        self.assertEqual(report["new_line_breaks"], 1)

    def test_captions_that_are_fine_stay_exactly_the_same(self):
        text = srt((0, 2, "Good\nmorning"), (3, 5, "<i>How are you?</i>"))
        made, _, report = improve(text)
        self.assertEqual(made, text)
        self.assertFalse(any(report[name] for name in
                             ("joined", "split", "new_line_breaks", "shown_longer", "overlaps_removed")))

    def test_quick_captions_stay_longer_but_never_reach_into_the_next(self):
        _, cues, report = improve(srt((0, 0.3, "Look at that!"), (3, 3.2, "Over there!"), (3.6, 6, "I can see it now.")))
        self.assertEqual([(cue.start, cue.end) for cue in cues], [(0, 1), (3, 3.52), (3.6, 6)])
        self.assertEqual(report["still_hard_to_read"], [{
            "caption": 2, "start_seconds": 3, "characters_per_second": 21.2, "reasons": ["too fast", "too short"]}])

    def test_scraps_of_one_sentence_are_joined(self):
        _, cues, report = improve(srt((0, 0.4, "and then"), (0.4, 2, "we go home."), (2, 2.4, "Yes."), (2.4, 4, "Good night.")))
        self.assertEqual([cue.lines for cue in cues], [["and then we go home."], ["Yes."], ["Good night."]])
        self.assertEqual(report["joined"], 1)

    def test_an_accidental_overlap_goes_and_a_deliberate_one_stays(self):
        _, cues, report = improve(srt((0, 5, "Come here."), (4, 7, "I am coming.")))
        self.assertEqual((cues[0].end, report["overlaps_removed"]), (3.92, 1))
        _, cues, report = improve(srt((0, 5, "Come here."), (4, 7, "{\\an8}I am coming.")))
        self.assertEqual((cues[0].end, report["overlaps_removed"], report["still_hard_to_read"]), (5, 0, []))

    def test_overlap_that_leaves_no_time_to_read_is_reported(self):
        _, cues, report = improve(srt((0, 3, "Two people are talking"), (0.5, 3, "at the same time")))
        self.assertEqual(cues[0].end, 3)
        self.assertEqual(report["still_hard_to_read"][0]["reasons"], ["overlaps the next caption"])

    def test_formatting_runs_on_in_every_part(self):
        text = "{\\an8}<i>" + "The narrator keeps on speaking in a calm voice, " * 3 + "</i>and stops."
        _, cues, _ = improve(srt((0, 12, text)))
        self.assertGreater(len(cues), 1)
        for cue in cues:
            self.assertTrue(cue.text.startswith("{\\an8}<i>"))
            self.assertEqual(cue.text.count("<i>"), cue.text.count("</i>"))

    def test_speakers_keep_their_own_lines(self):
        talk = "- Are you coming?\n- No."
        self.assertEqual(improve(srt((0, 3, talk)))[1][0].text, talk)
        _, cues, _ = improve(srt((0, 9, "- Are you coming with us to the old harbour tonight?\n- No, I have to work.")))
        self.assertEqual([cue.lines[0][0] for cue in cues], ["-", "-"])

    def test_webvtt_keeps_header_notes_names_and_places(self):
        text = ("WEBVTT - Tour\nKind: captions\n\nSTYLE\n::cue { color: lime }\n\nNOTE 00:01 --> not a caption\n\n"
                "intro\n00:01.000 --> 00:09.000 line:0 align:left\n"
                "<v Ann>Bread &amp; butter for everybody who came down to the harbour this morning, and fresh coffee too\n")
        made, cues, _ = improve(text, vtt=True)
        self.assertTrue(made.startswith("WEBVTT - Tour\nKind: captions\n\nSTYLE\n::cue { color: lime }\n\nNOTE 00:01 --> not"))
        self.assertEqual(len(cues), 2)
        self.assertEqual([cue.head for cue in cues], ["intro", ""])
        for cue in cues:
            self.assertEqual(cue.settings, " line:0 align:left")
            self.assertTrue(cue.text.startswith("<v Ann>"))
        self.assertIn("Bread &amp; butter", made)

    def test_style_and_region_prefixes_can_name_cues(self):
        for name in ("STYLE guide", "REGION 2"):
            with self.subTest(name=name):
                text = f"WEBVTT\n\n{name}\n00:01.000 --> 00:01.100\nHello there\n"
                made, cues, _ = improve(text, vtt=True)
                self.assertEqual([(cue.head, cue.text) for cue in cues], [(name, "Hello there")])
                self.assertGreaterEqual(cues[0].end - cues[0].start, 1)
                self.assertIn(name + "\n", made)

    def test_word_times_are_never_divided_over_captions(self):
        text = "WEBVTT\n\n00:00.000 --> 00:09.000\n" + " ".join(f"<00:00:0{n}.000>singing along" for n in range(9)) + "\n"
        _, cues, report = improve(text, vtt=True)
        self.assertEqual(len(cues), 1)
        self.assertEqual(report["still_hard_to_read"][0]["reasons"], ["too long"])

    def test_scripts_without_spaces(self):
        text = "昨日の夜、私たちは古い港まで歩いて行って、月の光の下で漁船が帰ってくるのをずっと見ていました。"
        _, cues, _ = improve(srt((0, 12, text)))
        self.assertEqual("".join(line for cue in cues for line in cue.lines), text)
        for line in (line for cue in cues for line in cue.lines):
            self.assertLessEqual(readable.width(line), 42)
            self.assertNotIn(line[0], "、。")

    def test_reading_the_result_again_loses_nothing(self):
        text = "One, two & three <3 four https://example.org/" + "a" * 60 + " five six seven eight nine ten eleven twelve"
        made, first, _ = improve(srt((0, 8, text)))
        self.assertEqual(words(first), text.split())
        self.assertEqual(words(improve(made)[1]), text.split())

    def test_unusable_files_are_explained(self):
        for text, reason in (("", "no captions"), (srt((3, 2, "Back")), "ends before it starts"),
                             ("1\n00:00:01,000 --> soon\nHi\n", "could not read the caption times")):
            with self.assertRaisesRegex(ValueError, reason):
                improve(text)

    def invoke(self, name, data, **settings):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, name)
            with open(path, "wb") as f:
                f.write(data)
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "video.subtitle.make-readable@1", "settings": settings, "output_dir": folder,
                "inputs": {"subtitle": {"path": path, "format": name.split(".")[-1]}}}}
            reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(SRC, "adapter.py")],
                                              input=json.dumps(request) + "\n", capture_output=True, text=True,
                                              encoding="utf-8").stdout.splitlines()[0])
            if "error" in reply:
                return reply["error"]
            files = {}
            for port, made in reply["result"]["outputs"].items():
                with open(made["path"], encoding="utf-8") as f:
                    files[port] = made["format"], f.read()
            return files

    def test_the_tool_reads_utf16_and_obeys_its_settings(self):
        text = srt((0, 8, "Every line of this caption has to be short enough for a phone"))
        made = self.invoke("talk.srt", text.encode("utf-16"), max_line_length=20, max_lines=1)
        fmt, result = made["subtitle"]
        self.assertEqual(fmt, "srt")
        lines = [line for line in result.split("\n") if line and not re.match(r"\d+$|.*-->", line)]
        self.assertGreater(len(lines), 2)
        self.assertTrue(all(len(line) <= 20 for line in lines))
        self.assertEqual(json.loads(made["report"][1])["captions_after"], len(lines))

    def test_ass_subtitles_are_refused_with_advice(self):
        error = self.invoke("talk.ass", b"[Script Info]\nTitle: Talk\n")
        self.assertIn("video.subtitle.convert", json.dumps(error))


if __name__ == "__main__":
    unittest.main()
