"""Tests for video.composite.progress-bar."""
import os
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402
import progress_bar  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


class LayoutTests(unittest.TestCase):
    def test_parts_are_as_wide_as_their_chapters_are_long(self):
        first, second = progress_bar.layout(1000, 500, [0, 25], 100, 0.02, "bottom")
        self.assertEqual((first["start"], first["end"], second["end"]), (0, 25, 100))
        self.assertAlmostEqual((second["right"] - second["left"]) / (first["right"] - first["left"]), 3, places=1)
        self.assertGreater(second["left"], first["right"])
        self.assertLessEqual(second["right"], 1000 - first["left"])

    def test_too_many_chapters_and_bad_colours_are_refused(self):
        with self.assertRaises(ValueError):
            progress_bar.layout(64, 64, list(range(40)), 50, 0.02, "bottom")
        with self.assertRaises(ValueError):
            progress_bar.colour("red")
        self.assertEqual(progress_bar.colour("#FF8000"), "&H0080FF&")


class PictureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.video = os.path.join(cls.temp.name, "base.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=0x204060:s=640x360:r=25:d=8",
                        "-f", "lavfi", "-i", "sine=d=8", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        cls.video], check=True)

    def draw(self, chapters=None, **settings):
        folder = tempfile.mkdtemp(dir=self.temp.name)
        inputs = {"video": {"path": self.video}}
        if chapters is not None:
            inputs["chapters"] = {"path": os.path.join(folder, "chapters.txt")}
            with open(inputs["chapters"]["path"], "w", encoding="utf-8") as f:
                f.write(chapters)
        return adapter.invoke({"capability": "video.composite.progress-bar@1", "inputs": inputs,
                               "settings": settings, "output_dir": folder})["outputs"]["video"]

    def red(self, path, at, x, y):
        raw = subprocess.run([FFMPEG, "-v", "error", "-ss", str(at), "-i", path, "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        r, g, b = raw[(y * 640 + x) * 3:(y * 640 + x) * 3 + 3]
        return r > 180 and g < 90 and b < 110

    def test_bar_keeps_a_late_picture_in_sync_with_the_sound(self):
        late = os.path.join(self.temp.name, "late.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", self.video, "-vf", "setpts=PTS+0.48/TB",
                        "-fps_mode", "passthrough", "-c:v", "libx264", "-c:a", "copy", late],
                       check=True, capture_output=True)
        made = adapter.invoke({"capability": "video.composite.progress-bar@1",
                               "inputs": {"video": {"path": late}}, "settings": {},
                               "output_dir": tempfile.mkdtemp(dir=self.temp.name)})["outputs"]["video"]
        self.assertTrue(made["props"]["has_audio"])
        self.assertAlmostEqual(float(adapter._edit_video_info(made["path"])["start"]), 0.48, delta=0.02)

    def test_the_bar_fills_as_the_video_plays(self):
        made = self.draw(show_titles=False, thickness=0.05)
        self.assertEqual((made["props"]["has_audio"], made["props"]["parts"]), (True, 1))
        y = 360 - 11 - 9
        self.assertEqual([self.red(made["path"], 2, x, y) for x in (100, 500)], [True, False])
        self.assertEqual([self.red(made["path"], 6, x, y) for x in (400, 600)], [True, False])

    def test_each_chapter_is_a_part_and_the_bar_can_be_on_top(self):
        made = self.draw("0:04 Second half", position="top", thickness=0.05)
        self.assertEqual(made["props"]["parts"], 2)
        y = 11 + 9
        self.assertEqual([self.red(made["path"], 7, x, y) for x in (100, 400, 610)], [True, True, False])

    def test_bad_settings_are_explained(self):
        for settings in ({"position": "left"}, {"color": "red"}):
            with self.assertRaises(Exception):
                self.draw(**settings)


if __name__ == "__main__":
    unittest.main()
