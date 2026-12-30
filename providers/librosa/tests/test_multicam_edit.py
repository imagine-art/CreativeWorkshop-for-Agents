from fractions import Fraction as F
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mic_sync import Stop
from multicam_media import CUT_LIST_LIMIT, check_cut_count, json_object, json_text
from multicam_edit import Coverage, edit_mode, frame_rate, output_range, plan_cuts, select_sound


class MulticamEditTests(unittest.TestCase):
    def setUp(self):
        self.angles = ["a", "b", "c"]
        self.pictures = [Coverage("a", F(1), F(4)), Coverage("b", F(4), F(17, 4)),
                         Coverage("c", F(17, 4), F(10))]
        self.bounds = output_range(self.pictures, [(F(0), F(12))])

    def test_default_replay_keeps_forced_short_shot_with_trimmed_ends(self):
        fps = F(30000, 1001)
        self.assertEqual(self.bounds, (F(1), F(10)))
        count, original = plan_cuts("fixed-times", self.angles, self.pictures, self.bounds, fps, 3)
        self.assertEqual(count, 269)
        self.assertEqual([(cut["frame"], cut["angle"]) for cut in original],
                         [(0, "a"), (90, "b"), (98, "c")])
        edit = {"version": 1, "timebase": "microseconds", "fps": str(fps), "cuts": original}
        mode = edit_mode("auto", "cut", edit, True)
        self.assertEqual(mode, "list")
        self.assertEqual(plan_cuts(mode, self.angles, self.pictures, self.bounds, fps, 3, edit),
                         (count, original))

    def test_the_longest_accepted_cut_list_can_be_replayed(self):
        """An hour at half a second per shot is 7,200 cuts and about 1.7 MB."""
        fps, bounds = F(30), (F(0), F(3600))
        pictures = [Coverage(name, *bounds) for name in ("a.mp4", "b.mp4")]
        angles = [picture.angle for picture in pictures]
        groups = {name: [SimpleNamespace(name=name)] for name in angles}
        count, cuts = plan_cuts("fixed-times", angles, pictures, bounds, fps, 0.5)
        self.assertEqual((count, len(cuts)), (108_000, 7200))
        check_cut_count(cuts, groups)
        for cut in cuts:
            cut["sources"] = [{"angle": cut["angle"], "file": cut["angle"], "frame": cut["frame"],
                               "time_seconds": cut["frame"] / 30}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary, "cut-list.json")
            path.write_text(json_text({"version": 1, "timebase": "microseconds", "fps": "30", "cuts": cuts}),
                            encoding="utf-8")
            self.assertGreater(path.stat().st_size, 1_500_000)
            edit = json_object(path, CUT_LIST_LIMIT)
            _, again = plan_cuts("list", angles, pictures, bounds, fps, 0.5, edit)
            self.assertEqual([(cut["frame"], cut["angle"]) for cut in again],
                             [(cut["frame"], cut["angle"]) for cut in cuts])
            path.write_bytes(b" " * (CUT_LIST_LIMIT + 1))
            with self.assertRaisesRegex(Stop, "exceeds 8 MB"):
                json_object(path, CUT_LIST_LIMIT)
        with self.assertRaisesRegex(Stop, "too long to replay"):
            check_cut_count(cuts * 6, groups)

    def test_explicit_short_cuts_bypass_minimum_and_report_missing_angle(self):
        pictures = [Coverage("a", F(0), F(9)), Coverage("b", F(0), F(2))]
        edit = {"version": 1, "timebase": "microseconds", "cuts": [
            {"start": 0, "angle": "a"}, {"start": 100_000, "angle": "b"},
            {"start": 200_000, "angle": "a"},
        ]}
        _, cuts = plan_cuts("list", self.angles, pictures, (F(0), F(9)), F(30), 3, edit)
        self.assertEqual([cut["frame"] for cut in cuts], [0, 3, 6])
        edit["cuts"][2]["start"] = 3_000_000
        with self.assertRaisesRegex(Stop, "'b'.*2.000000"):
            plan_cuts("list", self.angles, pictures, (F(0), F(9)), F(30), 3, edit)

    def test_automatic_mode_uses_supplied_times_even_when_speakers_are_available(self):
        edit = {"version": 1, "timebase": "microseconds", "cuts": [{"start": 100_000}]}
        self.assertEqual(edit_mode("auto", "cut", edit, True), "fixed-times")
        pictures = [Coverage(angle, F(0), F(8)) for angle in self.angles]
        _, cuts = plan_cuts("fixed-times", self.angles, pictures, (F(0), F(8)), F(30), 3, edit)
        self.assertEqual([(cut["frame"], cut["angle"]) for cut in cuts], [(0, "a"), (3, "b")])
        edit["cuts"].append({"start": 200_000, "angle": "c"})
        with self.assertRaises(Stop):
            edit_mode("auto", "cut", edit, True)

    def test_fixed_sides_and_wide_fallback(self):
        _, cuts = plan_cuts("side-by-side", self.angles, self.pictures, self.bounds, F(24), 3)
        self.assertEqual([cut["angle"] for cut in cuts], [["a", None], [None, "b"], "c"])
        for switch in ("fixed-times", "speaker", "list"):
            with self.assertRaisesRegex(Stop, "side-by-side"):
                edit_mode(switch, "side-by-side", None, False)
        with self.assertRaisesRegex(Stop, "side-by-side"):
            edit_mode("auto", "side-by-side", {}, False)
        with self.assertRaisesRegex(Stop, "cannot be replayed"):
            edit_mode("auto", "cut", {"version": 1, "timebase": "microseconds",
                                     "replayable": False, "cuts": []}, False)

    def test_sound_selection_skips_an_angle_with_an_interior_gap(self):
        sounds = {"a": [(F(0), F(3)), (F(4), F(10))], "b": [(F(2), F(9))],
                  "external": [(F(0), F(12))]}
        self.assertEqual(select_sound("auto", False, self.angles[:2], sounds, self.pictures),
                         ("b", (F(2), F(9))))
        self.assertEqual(select_sound("auto", True, self.angles[:2], sounds, self.pictures),
                         ("external", self.bounds))
        with self.assertRaisesRegex(Stop, "3.000000 to 4.000000"):
            select_sound("a", False, self.angles[:2], sounds, self.pictures)
        with self.assertRaisesRegex(Stop, "no camera has continuous sound"):
            select_sound("auto", False, ["a"], sounds, self.pictures)

    def test_exact_frame_rates(self):
        for specified, exact in ((23.976, F(24000, 1001)), (29.97, F(30000, 1001)),
                                 (59.94, F(60000, 1001)), (119.88, F(120000, 1001))):
            self.assertEqual(frame_rate(specified, "25/1"), exact)
        self.assertEqual(frame_rate(0, "24000/1001"), F(24000, 1001))
        with self.assertRaises(Stop):
            frame_rate(0.5, "25/1")

    def test_a_short_remark_does_not_leave_the_camera_on_the_wrong_person(self):
        both = [Coverage("host", F(0), F(60)), Coverage("guest", F(0), F(60))]
        _, cuts = plan_cuts("speaker", ["host", "guest"], both, (F(0), F(60)), F(25), 3,
                            proposals=[(0, "host"), (250, "guest"), (275, "host")])
        self.assertEqual([(cut["frame"], cut["angle"]) for cut in cuts], [(0, "host"), (250, "guest"), (325, "host")])

    def test_the_camera_of_the_speaker_returns_after_it_was_restarted(self):
        pictures = [Coverage("host", F(0), F(60)), Coverage("guest", F(0), F(20)),
                    Coverage("guest", F(25), F(60))]
        _, cuts = plan_cuts("speaker", ["host", "guest"], pictures, (F(0), F(60)), F(25), 3,
                            proposals=[(0, "host"), (250, "guest")])
        self.assertEqual([(cut["frame"], cut["angle"]) for cut in cuts],
                         [(0, "host"), (250, "guest"), (500, "host"), (625, "guest")])


if __name__ == "__main__":
    unittest.main()
