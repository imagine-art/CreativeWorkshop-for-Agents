"""Recordings hold no new pictures while nothing moves. The pictures after such a pause must stay, and fit the sound."""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import matting  # noqa: E402


class ScreenRecording(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def read(self, rate, *filters):
        """Ten seconds of a bar that moves over a dark picture, with a white flash at 8 s."""
        path = os.path.join(self.tmp.name, "recording.mp4")
        subprocess.run([matting.ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", f"color=0x202020:s=96x64:r={rate}:d=10",
                        "-f", "lavfi", "-i", f"color=0x808080:s=6x64:r={rate}:d=10", "-filter_complex",
                        "[0][1]overlay=x='mod(n*2,90)':shortest=1,drawbox=c=white:t=fill:enable='between(t,7.99,8.3)',"
                        + ",".join(filters or ("null",)) + "[v]", "-map", "[v]", "-fps_mode", "vfr",
                        "-c:v", "libx264", "-crf", "10", path], check=True, capture_output=True)
        clip = matting.Clip(path)
        return clip, list(clip)

    def test_goes_on_after_a_picture_that_stood_still(self):
        clip, pictures = self.read(30, "select='not(between(t,2.01,5.99))'")
        self.assertEqual((clip.fps, len(pictures)), (30, 300))
        flash = next(index for index, picture in enumerate(pictures) if picture.mean() > 200)
        self.assertAlmostEqual(flash / clip.fps, 8, delta=0.04)
        still, moving = pictures[70:170], pictures[185:235]
        self.assertTrue(all(np.array_equal(still[0], picture) for picture in still))
        self.assertFalse(any(np.array_equal(a, b) for a, b in zip(moving, moving[1:])))

    def test_an_even_recording_keeps_its_rate_and_pictures(self):
        for rate, expected in (("25", "25/1"), ("30000/1001", "30000/1001")):
            with self.subTest(rate=rate):
                clip, pictures = self.read(rate)
                self.assertEqual(clip.rate, expected)
                self.assertAlmostEqual(len(pictures), 10 * clip.fps, delta=1)


if __name__ == "__main__":
    unittest.main()
