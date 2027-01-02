"""Screen recordings hold no new pictures while nothing moves, and their sound must still fit the picture."""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import motion_blur  # noqa: E402
import surface  # noqa: E402


class ScreenRecording(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def record(self, name, *filters, rate="30"):
        """Ten seconds of a dark picture with a moving bar, and a white flash at 8 s."""
        path = os.path.join(self.tmp.name, name)
        subprocess.run([surface.ffmpeg(), "-v", "error", "-f", "lavfi", "-i", f"color=0x202020:s=96x64:r={rate}:d=10",
                        "-f", "lavfi", "-i", f"color=0x808080:s=6x64:r={rate}:d=10", "-filter_complex",
                        ";".join(["[0][1]overlay=x='mod(n*2,90)':shortest=1,drawbox=c=white:t=fill:enable='between(t,7.99,8.3)'[a]",
                                  "[a]" + ",".join(filters or ("null",)) + "[v]"]),
                        "-map", "[v]", "-fps_mode", "vfr", "-c:v", "libx264", "-crf", "10", path], check=True, capture_output=True)
        return path

    def flash(self, pictures, fps):
        return next(index for index, picture in enumerate(pictures) if picture.mean() > 200) / fps

    def test_goes_on_after_a_picture_that_stood_still(self):
        clip = surface.Clip(self.record("screen.mp4", "select='not(between(t,2.01,5.99))'"))
        pictures = list(clip)
        self.assertEqual((clip.fps, len(pictures)), (30, 300))
        self.assertAlmostEqual(self.flash(pictures, clip.fps), 8, delta=0.04)
        still, moving = pictures[70:170], pictures[185:235]
        self.assertTrue(all(np.array_equal(still[0], picture) for picture in still))
        self.assertFalse(any(np.array_equal(a, b) for a, b in zip(moving, moving[1:])))

    def test_an_effect_keeps_the_time_of_the_recording(self):
        out = tempfile.mkdtemp(dir=self.tmp.name)
        video = motion_blur.add(self.record("screen.mp4", "select='not(between(t,2.01,5.99))'"), {"shutter": 180}, out)
        self.assertAlmostEqual(video["props"]["duration"], 10, delta=0.04)
        self.assertAlmostEqual(self.flash(surface.Clip(video["path"]), 30), 8, delta=0.04)

    def test_an_even_recording_keeps_its_rate_and_pictures(self):
        for name, rate, fps in (("even.mp4", "25", 25), ("tv.mkv", "30000/1001", 30000 / 1001)):
            with self.subTest(name=name):
                clip = surface.Clip(self.record(name, rate=rate))
                self.assertAlmostEqual(clip.fps, fps, delta=0.01)
                self.assertAlmostEqual(sum(1 for _ in clip), 10 * fps, delta=1)


if __name__ == "__main__":
    unittest.main()
