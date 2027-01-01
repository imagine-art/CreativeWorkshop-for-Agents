"""Transcripts of subtitle files written here.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_subtitle_transcript.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def srt(*cues):
    return "".join(f"{n}\n00:00:{a:06.3f} --> 00:00:{b:06.3f}\n{text}\n\n".replace(".", ",", 2)
                   for n, (a, b, text) in enumerate(cues, 1))


class TranscriptTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def call(self, content, name="in.srt", **settings):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(content)
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "video.subtitle.to-transcript@1", "settings": settings,
            "inputs": {"subtitle": {"path": path}}, "output_dir": self.folder}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)

    def text(self, content, name="in.srt", **settings):
        with open(self.call(content, name, **settings)["result"]["outputs"]["transcript"]["path"], encoding="utf-8") as stream:
            return stream.read()

    def test_lines_join_and_pauses_make_paragraphs(self):
        content = srt((1, 2, "<i>Hello</i> and\nwelcome."), (2.5, 3, "Let us begin."), (9, 10, "Part two &amp; more."))
        self.assertEqual(self.text(content), "Hello and welcome. Let us begin.\n\nPart two & more.\n")
        self.assertEqual(self.text(content, paragraph_pause=0), "Hello and welcome. Let us begin. Part two & more.\n")
        self.assertEqual(self.text(content, timestamps=True),
                         "[00:01] Hello and welcome. Let us begin.\n\n[00:09] Part two & more.\n")

    def test_zero_pause_keeps_a_long_speech_together_until_the_speaker_changes(self):
        words = [f"Here is sentence number {i}." for i in range(50)]
        vtt = "WEBVTT\n\n" + "".join(
            f"00:{i:02d}.000 --> 00:{i+1:02d}.000\n<v Mira>{line}\n\n" for i, line in enumerate(words))
        vtt += "00:55.000 --> 00:56.000\n<v Mira>Done.\n\n00:56.000 --> 00:57.000\n<v Ali>Thanks.\n"
        found = self.text(vtt, "in.vtt", paragraph_pause=0)
        self.assertEqual(found, "Mira: " + " ".join(words) + " Done.\n\nAli: Thanks.\n")
        self.assertIn("\n\nMira: Here is sentence", self.text(vtt, "in.vtt"))

    def test_rolling_captions_are_said_once(self):
        vtt = ("WEBVTT\n\n00:00.000 --> 00:02.000\nthe first line\n\n"
               "00:02.000 --> 00:04.000\nthe first line\nthen<00:00:02.500><c> the second</c>\n\n"
               "00:04.000 --> 00:06.000\nthen the second\nand the third\n")
        self.assertEqual(self.text(vtt, "in.vtt"), "the first line then the second and the third\n")

    def test_a_thing_said_twice_stays(self):
        content = srt((1, 2, "No."), (2, 3, "No."), (3, 4, "Why not?"), (4, 5, "Because."), (5, 6, "Fine."))
        self.assertEqual(self.text(content), "No. No. Why not? Because. Fine.\n")

    def test_speakers_and_sound_notes(self):
        vtt = ("WEBVTT\n\n00:01.000 --> 00:02.000\n<v Sana>Ready?\n\n00:02.000 --> 00:03.000\n<v Ali>Yes. [door slams]\n\n"
               "00:03.000 --> 00:04.000\n♪ la la ♪\n")
        self.assertEqual(self.text(vtt, "in.vtt", sound_notes="remove"), "Sana: Ready?\n\nAli: Yes.\n")
        self.assertIn("[door slams]", self.text(vtt, "in.vtt"))
        self.assertNotIn("Sana", self.text(vtt, "in.vtt", speakers=False))

    def test_ass_styles_drawings_and_order(self):
        ass = ("[Events]\nDialogue: 0,0:00:05.00,0:00:06.00,Default,,0,0,0,,Second, with a comma.\n"
               "Dialogue: 0,0:00:01.00,0:00:02.00,Default,Mira,0,0,0,,{\\i1}First{\\i0}\\Nline\n"
               "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,{\\p1}m 0 0 l 9 9{\\p0}\n")
        self.assertEqual(self.text(ass, "in.ass"), "Mira: First line\n\nSecond, with a comma.\n")

    def test_urdu_and_nothing_to_say(self):
        self.assertEqual(self.text(srt((1, 2, "آپ کیسے ہیں؟"))), "آپ کیسے ہیں؟\n")
        self.assertIn("no spoken words", self.call(srt((1, 2, "[music]")), sound_notes="remove")["error"]["message"])


if __name__ == "__main__":
    unittest.main()
