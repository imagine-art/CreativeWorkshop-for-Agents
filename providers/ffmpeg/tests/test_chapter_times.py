import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))
import adapter  # noqa: E402


class ChaptersFollowTheNewTiming(unittest.TestCase):
    """Chapters at 0-4 s (Intro) and 4-8 s (Demo) of an 8 second video."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        notes = os.path.join(cls.tmp.name, "chapters.txt")
        with open(notes, "w", encoding="utf-8") as f:
            f.write(";FFMETADATA1\n")
            for start, title in ((0, "Intro"), (4, "Demo")):
                f.write(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start * 1000}\nEND={start * 1000 + 4000}\ntitle={title}\n")
        cls.video = os.path.join(cls.tmp.name, "talk.mp4")
        adapter._run(["-f", "lavfi", "-i", "testsrc=d=8:s=96x64:r=10", "-f", "ffmetadata", "-i", notes,
                      "-map_chapters", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", cls.video])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def chapters(self, function, **settings):
        with tempfile.TemporaryDirectory(dir=self.tmp.name) as out_dir:
            path = function(self.video, settings, out_dir)["video"]["path"]
            notes = os.path.join(out_dir, "read.ffmeta")
            adapter._run(["-i", path, "-f", "ffmetadata", notes])
            with open(notes, encoding="utf-8") as f:
                blocks = f.read().split("[CHAPTER]")[1:]
        found = []
        for block in blocks:
            fields = dict(line.split("=", 1) for line in block.split("\n") if "=" in line)
            top, bottom = map(int, fields["TIMEBASE"].split("/"))
            found.append((fields["title"], *(round(int(fields[k]) * top / bottom, 1) for k in ("START", "END"))))
        return found

    def test_change_speed(self):
        self.assertEqual(self.chapters(adapter.video_timeline_change_speed, factor=2),
                         [("Intro", 0, 2), ("Demo", 2, 4)])

    def test_slow_motion(self):
        self.assertEqual(self.chapters(adapter.video_timeline_slow_motion, speed=0.5, method="repeat"),
                         [("Intro", 0, 8), ("Demo", 8, 16)])

    def test_cut_out(self):
        self.assertEqual(self.chapters(adapter.video_timeline_cut_out, start=1, end=3),
                         [("Intro", 0, 2), ("Demo", 2, 6)])
        self.assertEqual(self.chapters(adapter.video_timeline_cut_out, start=0, end=5), [("Demo", 0, 3)])

    def test_freeze_frame(self):
        self.assertEqual(self.chapters(adapter.video_timeline_freeze_frame, at=2, hold=3),
                         [("Intro", 0, 7), ("Demo", 7, 11)])

    def test_speed_ramp(self):
        found = self.chapters(adapter.video_timeline_speed_ramp, preset="custom",
                              keyframes=[{"t": 0, "speed": 2}, {"t": 8, "speed": 2}])
        self.assertEqual(found, [("Intro", 0, 2), ("Demo", 2, 4)])


if __name__ == "__main__":
    unittest.main()
