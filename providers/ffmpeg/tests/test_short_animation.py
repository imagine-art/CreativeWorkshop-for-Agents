import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))
import adapter  # noqa: E402


class AVeryShortClipStillHasAPicture(unittest.TestCase):
    def test_one_frame_video_in_every_animation_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "one.mp4")
            adapter._run(["-f", "lavfi", "-i", "testsrc=s=96x64:r=25", "-frames:v", "1",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", video])
            for fmt in ("gif", "webp", "apng"):
                made = adapter.video_format_to_animation(video, {"format": fmt}, tmp)["image"]
                self.assertGreater(os.path.getsize(made["path"]), 0, fmt)


if __name__ == "__main__":
    unittest.main()
