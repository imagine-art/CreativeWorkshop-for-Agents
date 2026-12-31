"""Subtitle files written here, cut to a part of their time.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_subtitle_cut.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SRT = ("1\n00:00:01,000 --> 00:00:03,000\nbefore\n\n2\n00:00:09,000 --> 00:00:11,000\nacross the start\n\n"
       "3\n00:00:12,500 --> 00:00:14,000\n<i>inside</i>\ntwo lines\n\n4\n00:01:00,000 --> 00:01:02,000\nafter\n")


class CutTests(unittest.TestCase):
    def call(self, content, name="in.srt", **settings):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, name)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(content)
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "video.subtitle.cut@1", "settings": settings,
            "inputs": {"subtitle": {"path": path}}, "output_dir": folder.name}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        response = json.loads(done.stdout)
        if "error" in response:
            return response["error"]["message"]
        with open(response["result"]["outputs"]["subtitle"]["path"], encoding="utf-8") as stream:
            return stream.read()

    def test_a_part_is_kept_clipped_renumbered_and_timed_from_zero(self):
        self.assertEqual(self.call(SRT, start=10, end=20),
                         "1\n00:00:00,000 --> 00:00:01,000\nacross the start\n\n"
                         "2\n00:00:02,500 --> 00:00:04,000\n<i>inside</i>\ntwo lines\n")

    def test_old_times_can_stay_and_no_end_keeps_the_rest(self):
        found = self.call(SRT, start=10, from_zero=False)
        self.assertIn("00:00:10,000 --> 00:00:11,000", found)
        self.assertIn("00:01:00,000 --> 00:01:02,000\nafter", found)
        self.assertNotIn("before", found)

    def test_webvtt_keeps_its_styles_settings_names_and_word_times(self):
        vtt = ("WEBVTT\n\nSTYLE\n::cue { color: red }\n\nNOTE about the first\n\nintro\n00:05.000 --> 00:08.000 line:0 align:start\n"
               "one <00:06.500>two\n")
        self.assertEqual(self.call(vtt, "in.vtt", start=6),
                         "WEBVTT\n\nSTYLE\n::cue { color: red }\n\nintro\n00:00:00.000 --> 00:00:02.000 line:0 align:start\n"
                         "one <00:00:00.500>two\n")

    def test_ass_keeps_its_header_and_looks(self):
        ass = ("[Script Info]\nTitle: x\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
               "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,gone\n"
               "Dialogue: 0,0:01:05.50,0:01:07.00,Top,Mira,0,0,0,,{\\i1}kept, with a comma\n")
        found = self.call(ass, "in.ass", start=60)
        self.assertIn("Title: x", found)
        self.assertIn("Dialogue: 0,0:00:05.50,0:00:07.00,Top,Mira,0,0,0,,{\\i1}kept, with a comma", found)
        self.assertNotIn("gone", found)

    def test_what_cannot_be_done_is_said(self):
        self.assertIn("after its start", self.call(SRT, start=5, end=5))
        self.assertIn("no caption", self.call(SRT, start=100))
        self.assertIn("could not read", self.call("1\n00:0x:01 --> 00:00:02,000\nhi\n"))


if __name__ == "__main__":
    unittest.main()
