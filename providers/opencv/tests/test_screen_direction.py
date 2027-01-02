"""Tests for video.analyze.screen-direction. Clips are drawn here."""
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import screen_direction as direction  # noqa: E402

WIDTH, HEIGHT = 320, 180


def texture(height, width, seed, size):
    small = np.random.default_rng(seed).integers(30, 220, (height // size + 1, width // size + 1, 3), np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


def shot(subject=0, camera=0, frames=14, seed=1, start=140, backdrop=None):
    """A subject and a camera that each move this many pixels a frame in the world."""
    world = texture(HEIGHT, 1400, seed, 20) if backdrop is None else np.full((HEIGHT, 1400, 3), backdrop, np.uint8)
    person = texture(80, 50, seed + 50, 8)
    made = []
    for index in range(frames):
        left = 500 + camera * index
        frame = world[:, left:left + WIDTH].copy()
        x = start + (subject - camera) * index
        frame[50:130, x:x + 50] = person
        made.append(frame)
    return made


def pan(camera, frames=14, seed=1):
    world = texture(HEIGHT, 1400, seed, 20)
    return [world[:, 500 + camera * index:500 + camera * index + WIDTH].copy() for index in range(frames)]


class ScreenDirection(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def write(self, frames, name="clip.mkv", rate=15):
        path = os.path.join(self.tmp, name)
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), rate, frames[0].shape[1::-1])
        self.assertTrue(writer.isOpened())
        for frame in frames:
            writer.write(frame)
        writer.release()
        return path

    def report(self, frames, rate=15, **settings):
        result = direction.apply(self.write(frames, rate=rate), settings, self.tmp)
        with open(result["report"]["path"], encoding="utf-8") as handle:
            return json.load(handle)

    def moves(self, report):
        return [item["movement"] for item in report["shots"]]

    def test_a_reversal_after_a_cut_is_warned(self):
        report = self.report(shot(6) + shot(-6, seed=2))
        self.assertEqual(self.moves(report), ["right", "left"])
        self.assertEqual(len(report["warnings"]), 1)
        self.assertEqual((report["warnings"][0]["from_shot"], report["warnings"][0]["to_shot"]), (1, 2))
        self.assertAlmostEqual(report["warnings"][0]["at"], 14 / 15, places=2)

    def test_the_same_direction_is_not_warned(self):
        report = self.report(shot(6) + shot(5, seed=2))
        self.assertEqual(self.moves(report), ["right", "right"])
        self.assertEqual(report["warnings"], [])

    def test_a_pan_alone_is_one_shot_with_no_direction(self):
        report = self.report(pan(12))
        self.assertEqual(self.moves(report), [None])

    def test_pans_that_reverse_are_not_warned(self):
        report = self.report(pan(8) + pan(-8, seed=2))
        self.assertEqual(self.moves(report), [None, None])
        self.assertEqual(report["warnings"], [])

    def test_a_subject_the_camera_follows_keeps_its_own_direction(self):
        # It stays in the middle of the frame while the background slides left.
        report = self.report(shot(7, camera=7) + shot(6, seed=2))
        self.assertEqual(self.moves(report), ["right", "right"])

    def test_following_shots_that_reverse_are_warned(self):
        report = self.report(shot(7, camera=7) + shot(-7, camera=-7, seed=2))
        self.assertEqual(self.moves(report), ["right", "left"])
        self.assertEqual(len(report["warnings"]), 1)

    def test_an_unclear_shot_between_two_others_is_skipped(self):
        report = self.report(shot(6) + pan(0, seed=3) + shot(-6, seed=2))
        self.assertEqual(self.moves(report), ["right", None, "left"])
        self.assertEqual((report["warnings"][0]["from_shot"], report["warnings"][0]["to_shot"]), (1, 3))

    def test_moving_back_and_forth_has_no_direction(self):
        there = shot(6, frames=12)
        report = self.report(there + there[::-1])
        self.assertEqual(self.moves(report), [None])

    def test_a_small_shift_has_no_direction(self):
        report = self.report(shot(3, frames=7))
        self.assertEqual(self.moves(report), [None])

    def test_a_still_shot_has_no_direction(self):
        report = self.report(shot(0))
        self.assertEqual(report["shots"][0]["status"], "not measured")

    def test_a_high_frame_rate_reads_the_same(self):
        report = self.report(shot(1, frames=56) + shot(-1, frames=56, seed=2), rate=60)
        self.assertEqual(self.moves(report), ["right", "left"])

    def test_a_short_shot_is_not_measured(self):
        report = self.report(shot(6, frames=5), minimum_shot=6)
        self.assertEqual(self.moves(report), [None])

    def test_the_sheet_frames_the_warned_shot_in_red(self):
        path = self.write(shot(6) + shot(-6, seed=2))
        sheet = direction.apply(path, {}, self.tmp)["sheet"]
        picture = cv2.imread(sheet["path"])
        self.assertEqual(picture.shape[:2], (sheet["props"]["height"], sheet["props"]["width"]))
        self.assertLess(picture[80, 2].max(), 60)
        self.assertGreater(picture[80, 242, 2], 200)
        self.assertLess(picture[80, 242, 0], 90)

    def test_two_runs_match(self):
        frames = shot(7, camera=7) + shot(-6, seed=2)
        self.assertEqual(self.report(frames), self.report(frames))

    def test_a_folder_with_other_letters_and_one_frame(self):
        os.makedirs(os.path.join(self.tmp, "prise été"))
        path = self.write(shot(0, frames=1), name=os.path.join("prise été", "plan été.mkv"))
        result = direction.apply(path, {}, os.path.dirname(path))
        self.assertTrue(os.path.isfile(result["report"]["path"]))
        self.assertTrue(os.path.isfile(result["sheet"]["path"]))

    def test_an_odd_size_is_read(self):
        frames = [frame[:61, :95].copy() for frame in shot(0, frames=3)]
        self.assertEqual(len(self.report(frames)["shots"]), 1)

    def test_bad_input_is_refused(self):
        path = self.write(shot(0, frames=3))
        for settings in ({"sensitivity": 2}, {"minimum_shot": 1}):
            with self.assertRaises(direction.Unsuitable):
                direction.apply(path, settings, self.tmp)
        broken = os.path.join(self.tmp, "broken.mp4")
        with open(broken, "wb") as handle:
            handle.write(b"not a video")
        with self.assertRaises(direction.Unreadable):
            direction.apply(broken, {}, self.tmp)


if __name__ == "__main__":
    unittest.main()
