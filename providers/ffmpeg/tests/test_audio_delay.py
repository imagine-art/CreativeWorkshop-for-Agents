"""video.audio.delay: the sound moves, the picture and length stay."""
import os
import subprocess
import sys
import tempfile
import unittest
from array import array

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402

RATE = 48000


class AudioDelayTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def path(self, name):
        return os.path.join(self.folder, name)

    def video(self, name="in.mp4", codec="libx264", sound=True):
        """Three seconds of picture with a beep from second 1.0 to 1.2."""
        args = ["-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=3"]
        if sound:
            args += ["-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*440*t)*between(t,1,1.2)':s=48000:d=3",
                     "-c:a", "libopus" if name.endswith("webm") else "aac"]
        subprocess.run([adapter.FFMPEG, "-v", "error", "-y", *args, "-c:v", codec, "-pix_fmt", "yuv420p",
                        self.path(name)], check=True)
        return self.path(name)

    def move(self, source, seconds):
        out = tempfile.mkdtemp(dir=self.folder)
        return adapter.video_audio_delay(source, {"seconds": seconds}, out)["video"]["path"]

    def beep(self, path):
        """The second at which the beep starts."""
        raw = subprocess.run([adapter.FFMPEG, "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1",
                              "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        samples = array("f", raw)
        return next(n for n, value in enumerate(samples) if abs(value) > 0.1) / RATE

    def picture(self, path):
        return subprocess.run([adapter.FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0", "-c", "copy",
                               "-f", "md5", "-"], capture_output=True, check=True).stdout

    def test_later_and_earlier(self):
        source = self.video()
        for seconds in (0.5, -0.4, 0):
            out = self.move(source, seconds)
            self.assertAlmostEqual(self.beep(out), 1.0 + seconds, delta=0.04)
            self.assertAlmostEqual(adapter._probe(out)["duration"], 3.0, delta=0.08)

    def test_picture_is_not_encoded_again(self):
        source = self.video()
        self.assertEqual(self.picture(self.move(source, 0.3)), self.picture(source))

    def test_vp8_stays_webm(self):
        out = self.move(self.video("in.webm", "libvpx"), 0.5)
        self.assertTrue(out.endswith(".webm"))
        self.assertAlmostEqual(self.beep(out), 1.5, delta=0.04)

    def test_refuses_silent_video_and_too_large_move(self):
        with self.assertRaises(adapter.Stop):
            self.move(self.video("silent.mp4", sound=False), 0.5)
        with self.assertRaises(adapter.Stop):
            self.move(self.video(), -5)


if __name__ == "__main__":
    unittest.main()
