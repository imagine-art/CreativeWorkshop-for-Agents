import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dolly_zoom import projection, check_shot


class DollyTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.zeros((200, 320), np.float32)
        self.depth[30:170, 125:195] = 1
        self.frame = np.full((200, 320, 3), 60, np.uint8)
        self.frame[self.depth == 1] = (220, 0, 0)
        self.frame[:, [80, 240]] = (0, 255, 0)

    def test_locked_subject_and_background_scale(self):
        for amount in np.linspace(0, .35, 21):
            out, _ = projection(self.frame, self.depth, amount)
            np.testing.assert_array_equal(out[:,:,0] == 220, self.depth == 1)
            self.assertTrue(out.max(axis=2).min() > 0)
            peaks = np.where(out[100,:,1] > 145)[0]
            self.assertAlmostEqual(peaks[peaks > 160].mean(), 160+80*(1+amount), delta=.51)

    def test_no_move(self):
        np.testing.assert_array_equal(projection(self.frame, self.depth, 0)[0], self.frame)

    def test_refusals(self):
        for depth, strength in [(self.depth, .4), (self.depth, -.1),
                                (self.depth*0, .2), (self.depth*np.nan, .1)]:
            with self.assertRaises(ValueError):
                projection(self.frame, depth, strength)

    def test_vertical_line_next_to_subject(self):
        self.frame[:, 109] = (0, 0, 255)
        out, _ = projection(self.frame, self.depth, .22)
        column = out[:, :, 2].argmax(axis=1)
        self.assertEqual(np.ptp(column), 0)
        self.assertAlmostEqual(column.mean(), 160 - 51*1.22, delta=.5)

    def test_preflight(self):
        check_shot([self.depth])
        for bad in [[], [self.depth*0], [np.linspace(0, 1, 200*320).reshape(200, 320)],
                    [1-self.depth]]:
            with self.assertRaises(ValueError):
                check_shot(bad)

    def test_off_center(self):
        out, _ = projection(self.frame, self.depth, .15, (130, 100))
        self.assertAlmostEqual(out[100, :120, 1].argmax(), 72.5, delta=.51)

    def test_selected_subject_ignores_near_edges(self):
        depth = self.depth.copy()
        depth[:, :12] = depth[:, -12:] = 1
        box = (.3, 0, .7, 1)
        check_shot([depth], subject=box)
        out, _ = projection(self.frame, depth, .12, subject=box)
        np.testing.assert_array_equal(out[:,:,0] == 220, self.depth == 1)
        with self.assertRaises(ValueError):
            projection(self.frame, depth, .12, subject=(.1, 0, .25, 1))

    def test_stream(self):
        from dolly_zoom import render_shot
        pair = self.frame, self.depth
        frames = list(render_shot([pair]*3, 3))
        np.testing.assert_array_equal(frames[0], self.frame)
        np.testing.assert_array_equal(frames[-1], projection(*pair, .12)[0])
        for invalid in (-.01, .36, float("nan"), float("inf")):
            with self.subTest(amount=invalid), self.assertRaisesRegex(ValueError, "up to 35%"):
                next(render_shot([pair]*3, 3, amount=invalid))
        with self.assertRaisesRegex(ValueError, "ended early"):
            list(render_shot([pair], 2))
        with self.assertRaisesRegex(ValueError, "lost the subject"):
            list(render_shot([pair, (self.frame, np.roll(self.depth, 85, axis=1))], 2))

    def test_video_through_adapter(self):
        import adapter
        import focus_video

        with tempfile.TemporaryDirectory() as root:
            video = str(Path(root) / "input.mp4")
            focus_video.write((self.frame for _ in range(4)), (320, 200), "24", video)
            with patch.object(adapter, "_estimate", return_value=self.depth) as estimate:
                result = adapter.invoke({"capability": adapter.DOLLY_ZOOM,
                                         "inputs": {"video": {"path": video}},
                                         "output_dir": str(Path(root) / "out")})
            output = result["outputs"]["video"]
            self.assertEqual(estimate.call_count, 4)
            self.assertAlmostEqual(output["props"]["duration"], 4/24)
            frames = list(focus_video.Clip(output["path"]))
            self.assertEqual(len(frames), 4)
            self.assertGreater(np.abs(frames[0].astype(int) - frames[-1]).mean(), 1)
            subjects = [(frame[..., 0] > 160) & (frame[..., 1] < 100) for frame in frames]
            for found in subjects:          # the subject keeps its place and size in the finished file
                self.assertAlmostEqual(found.sum() / subjects[0].sum(), 1, delta=.005)
                rows, columns = np.nonzero(found)
                for edge, wanted in zip((rows.min(), rows.max(), columns.min(), columns.max()), (30, 169, 125, 194)):
                    self.assertAlmostEqual(edge, wanted, delta=1)
