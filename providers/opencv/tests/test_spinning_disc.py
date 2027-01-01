"""The spinning-disc utility, run inside the opencv environment."""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import spinning_disc  # noqa: E402


class SpinningDisc(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def video(self, frames=24):
        path = os.path.join(self.dir, "in.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 64))
        for i in range(frames):
            writer.write(np.full((64, 64, 3), (0, 0, 10 * i), np.uint8))   # redder with time
        writer.release()
        return path

    def test_frames_go_clockwise_from_the_top(self):
        out = spinning_disc.make(self.video(), {"frames": 8, "diameter": 100}, self.dir)["image"]
        disc = cv2.imread(out["path"])
        self.assertEqual(disc.shape[:2], (out["props"]["height"], out["props"]["width"]))
        radius, middle, _ = spinning_disc.layout(100, 8)
        centre = disc.shape[0] / 2
        reds = [int(disc[int(centre - middle * np.cos(a)), int(centre + middle * np.sin(a))][2])
                for a in np.arange(8) * np.pi / 4]
        self.assertEqual(reds, sorted(reds))
        self.assertGreater(reds[-1] - reds[0], 150)

    def test_short_decode_does_not_repeat_the_last_picture(self):
        with patch.object(cv2, "VideoCapture") as capture:
            video = capture.return_value
            video.get.side_effect = lambda key: 12 if key == cv2.CAP_PROP_FPS else 8
            video.read.side_effect = [(True, np.zeros((4, 4, 3), np.uint8))] + [(False, None)] * 7
            with self.assertRaisesRegex(ValueError, "frame"):
                spinning_disc._frames("short.avi", {}, 8)
            video.release.assert_called_once()

    def test_print_size_is_stated(self):
        out = spinning_disc.make(self.video(), {}, self.dir)["image"]
        with open(out["path"], "rb") as f:
            self.assertIn(b"pHYs", f.read(64))

    def test_slits_can_be_left_out(self):
        picture = [np.full((40, 40, 3), 200, np.uint8)] * 12
        with_slits = spinning_disc.draw_disc(picture, 100, True)
        without = spinning_disc.draw_disc(picture, 100, False)
        self.assertLess(with_slits.mean(), without.mean())

    def test_sampling_leaves_the_loop_end_out(self):
        self.assertEqual(spinning_disc.sample_times(4, 0, 0, 8), [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5])
        with self.assertRaises(ValueError):
            spinning_disc.sample_times(4, 5, 0, 8)


if __name__ == "__main__":
    unittest.main()
