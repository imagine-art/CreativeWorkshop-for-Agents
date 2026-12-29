from fractions import Fraction as F
from types import SimpleNamespace
import unittest

from edit_inputs import pick_rate, read_edit, source_map
from edit_time import EditError


def media(seconds=3700, fps=F(24), sample_rate=48000):
    return SimpleNamespace(fps=fps, sample_rate=sample_rate, start=F(0), stray=F(0), picture=(F(0), F(seconds)),
                           sound=(F(0), F(seconds)), audio_parts=((F(0), F(seconds)),))


class InputTests(unittest.TestCase):
    def test_multicam_hour_uses_external_without_clock_entry(self):
        doc = {
            "version": 1, "timebase": "microseconds", "fps": "24", "layout": "cut", "frames": 86400,
            "output_range_seconds": [0, 3600], "main_sound": "external",
            "clocks": {"a": [{"file": "دوربین ۱.mov", "offset_seconds": 0,
                              "speed": "1.00005", "picture_seconds": [0, 3700]}]},
            "cuts": [{"angle": "a", "frame": 0, "start": 0, "sources": [
                {"angle": "a", "file": "دوربین ۱.mov", "frame": 0, "time_seconds": 0}]}],
        }
        with self.assertRaisesRegex(EditError, "external"):
            source_map(doc, None)
        paths = source_map(doc, {"version": 1, "files": {"external": "Room sound.wav"}})
        self.assertEqual(paths, {"external": "Room sound.wav", "دوربین ۱.mov": "دوربین ۱.mov"})
        sources = {"دوربین ۱.mov": media(), "external": media(fps=None)}
        edit = read_edit(doc, sources, F(24))
        self.assertGreater(len(edit.tracks[0].clips), 1)
        self.assertEqual(len(edit.tracks[1].clips), 1)
        self.assertEqual(edit.tracks[1].clips[0].start, 0)
        self.assertEqual(edit.audio_error, 0)
        doc["main_sound_channels_mixed_to_both_ears"] = True
        self.assertIn("mono", read_edit(doc, sources, F(24)).warnings[0])
        doc["main_sound"] = "a"
        camera = read_edit(doc, sources, F(24))
        self.assertGreater(len(camera.tracks[1].clips), 1)
        self.assertLess(camera.audio_error, F(1, 100))
        for track in camera.tracks:
            self.assertTrue(all(clip.speed == 1 for clip in track.clips))
            self.assertEqual(track.clips[-1].at + track.clips[-1].duration, 3600)
            for previous, current in zip(track.clips, track.clips[1:]):
                self.assertEqual(previous.at + previous.duration, current.at)

    def test_find_clips_and_blueprint_need_one_named_source(self):
        mapping = {"version": 1, "files": {"source": "Camera A/گفت‌وگو.mov"}}
        found = {"kind": "clips", "version": 1, "source_duration": 10,
                 "silence": {"silence_ratio": 0.2},
                 "clips": [{"rank": 1, "start": 6, "end": 8}, {"rank": 2, "start": 1, "end": 2}]}
        self.assertEqual(source_map(found, mapping), mapping["files"])
        edit = read_edit(found, {"source": media()}, F(24))
        self.assertEqual([(c.at, c.start, c.duration) for c in edit.tracks[0].clips], [(0, 6, 2), (2, 1, 1)])
        blueprint = {"version": 1, "cuts_seconds": [2, 4], "duration_seconds": 6,
                     "video": {"fps": {"numerator": 24, "denominator": 1}}}
        self.assertEqual(source_map(blueprint, mapping), mapping["files"])
        edit = read_edit(blueprint, {"source": media()}, F(24))
        self.assertEqual([c.start for c in edit.tracks[0].clips], [0, 2, 4])
        with self.assertRaisesRegex(EditError, "source"):
            source_map(found, None)
        found["cllips"] = []
        with self.assertRaisesRegex(EditError, "cllips"):
            source_map(found, mapping)

    def test_nested_misspelling_mixed_rate_and_missing_source(self):
        with self.assertRaisesRegex(EditError, "Mixed"):
            pick_rate({}, {"a": media(), "b": media(fps=F(30000, 1001))}, "auto")
        self.assertEqual(pick_rate({"fps": "25"}, {"a": media(), "b": media(fps=F(30))}, "auto"), F(25))
        self.assertEqual(pick_rate({}, {"a": media(), "b": media(fps=F(25))}, "23.976"), F(24000, 1001))
        doc = {"kind": "edit-cut-list", "frame_rate": "24",
               "tracks": [{"kind": "video", "name": "Picture",
                           "clips": [{"media": "lost", "at": 0, "in": 0, "out": 24}]}]}
        with self.assertRaisesRegex(EditError, "lost"):
            read_edit(doc, {}, F(24))
        doc["tracks"][0]["clips"][0]["speeed"] = 1
        with self.assertRaisesRegex(EditError, "speeed"):
            read_edit(doc, {}, F(24))
