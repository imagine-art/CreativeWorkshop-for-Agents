"""Cuts inside the pauses of a screen recording, which holds no new pictures while nothing moves."""
import os
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import adapter  # noqa: E402


def setUpModule():
    """Gray that gets lighter every second. Nothing new from 2 to 6 s. At 8 s a white flash and a beep, together."""
    global folder, recording, silent, broadcast
    folder = tempfile.TemporaryDirectory()
    recording, silent, broadcast = (os.path.join(folder.name, name) for name in ("screen.mp4", "silent.mp4", "screen.ts"))
    subprocess.run([
        adapter.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x48:r=30:d=10",
        "-f", "lavfi", "-i", "aevalsrc='if(between(t,8,8.3),0.8*sin(2*PI*880*t),0)':s=48000:d=10", "-vf",
        "geq=lum='if(between(T,8,8.3),235,40+10*floor(T+0.001))':cb=128:cr=128,select='not(between(t,2.01,5.99))'",
        "-fps_mode", "vfr", "-c:v", "libx264", "-crf", "10", "-c:a", "aac", recording], check=True, capture_output=True)
    for path, extra in ((silent, ["-an"]), (broadcast, [])):
        subprocess.run([adapter.FFMPEG, "-v", "error", "-i", recording, "-c", "copy", *extra, path],
                       check=True, capture_output=True)


def tearDownModule():
    folder.cleanup()


def pictures(path):
    """[(seconds, brightness)] of every picture."""
    told = subprocess.run([adapter.FFMPEG, "-hide_banner", "-i", path, "-an", "-vf", "signalstats,metadata=print",
                           "-fps_mode", "passthrough", "-f", "null", "-"], capture_output=True, text=True).stderr
    times = [float(t) for t in re.findall(r"pts_time:([\d.]+)", told)]
    return list(zip(times, (float(y) for y in re.findall(r"signalstats\.YAVG=([\d.]+)", told))))


def beep(path):
    told = subprocess.run([adapter.FFMPEG, "-hide_banner", "-i", path, "-vn", "-af", "silencedetect=n=-30dB:d=0.3",
                           "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.search(r"silence_end: ([\d.]+)", told)[1])


class HeldPictureTest(unittest.TestCase):
    def make(self, action, source, settings, *more):
        out = tempfile.mkdtemp(dir=folder.name)
        return action(source, settings, out, *more)["video"]["path"]

    def flash(self, path):
        return next(t for t, light in pictures(path) if light > 200)

    def shown(self, path, at):
        return [light for t, light in pictures(path) if t <= at + 1e-3][-1]

    def test_cut_out_keeps_picture_and_sound_together(self):
        for start, end in ((1, 4), (3, 5), (3, 7)):
            for source in (recording, broadcast):
                with self.subTest(start=start, end=end, source=source):
                    path = self.make(adapter.video_timeline_cut_out, source, {"start": start, "end": end})
                    self.assertAlmostEqual(self.flash(path), 8 - (end - start), delta=0.07)
                    self.assertAlmostEqual(beep(path), self.flash(path), delta=0.07)

    def test_cut_out_of_a_silent_recording_takes_out_only_what_was_asked(self):
        path = self.make(adapter.video_timeline_cut_out, silent, {"start": 1, "end": 4})
        self.assertAlmostEqual(self.flash(path), 5, delta=0.05)

    def test_trim_starts_with_the_picture_on_screen(self):
        for source in (recording, broadcast, silent):
            for start, end in ((3, 9), (3, 0), (3, 5), (1.1, 4)):
                with self.subTest(source=source, start=start, end=end):
                    path = self.make(adapter.video_timeline_trim, source, {"start": start, "end": end})
                    seen = pictures(path)
                    self.assertLess(seen[0][0], 0.05)
                    self.assertAlmostEqual(seen[0][1], 50 if start == 1.1 else 60, delta=3)
                    self.assertAlmostEqual(seen[-1][0], (end or 10) - start, delta=0.1)
                    if end in (0, 9):
                        self.assertAlmostEqual(self.flash(path), 5, delta=0.07)
                        if source != silent:
                            self.assertAlmostEqual(beep(path), 5, delta=0.07)

    def test_auto_clip_keeps_picture_and_sound_together(self):
        settings = {"start": 3, "end": 10, "remove_silence": False, "punch_in": False, "normalize_audio": False}
        path = self.make(adapter.video_timeline_auto_clip, recording, settings)
        self.assertAlmostEqual(self.flash(path), 5, delta=0.07)
        self.assertAlmostEqual(beep(path), 5, delta=0.07)

    def test_replace_range_covers_a_standing_picture(self):
        path = self.make(adapter.video_timeline_replace_range, recording, {"start": 3, "end": 5}, silent)
        for at, light in ((2.9, 60), (3.1, 40), (4.5, 50), (5.1, 60)):
            with self.subTest(at=at):
                self.assertAlmostEqual(self.shown(path, at), light, delta=3)
        self.assertAlmostEqual(self.flash(path), 8, delta=0.05)

    def test_other_recordings_keep_their_own_pictures(self):
        info = adapter._probe(recording)
        self.assertEqual(adapter._hold_pictures(recording, info, (0, 1, 7, 9.5)), "")
        self.assertTrue(adapter._hold_pictures(recording, info, (1, 4)))


if __name__ == "__main__":
    unittest.main()
