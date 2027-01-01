"""What a video effect gives back must still hold everything the source had."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from imageio_ffmpeg import get_ffmpeg_exe

ADAPTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter.py")
FFMPEG = get_ffmpeg_exe()


class KeptTracks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def make(self, name, *args):
        path = os.path.join(self.folder, name)
        subprocess.run([FFMPEG, "-y", "-v", "error", *args, path], check=True)
        return path

    def streams(self, path):
        about = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
        return [line for line in about.splitlines() if "Stream #" in line]

    def blur(self, video):
        out = tempfile.mkdtemp(dir=self.folder)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.effects.motion-blur@1", "settings": {"shutter": 180},
            "inputs": {"video": {"path": video}}, "output_dir": out}}
        reply = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                               capture_output=True, text=True, check=True).stdout
        return self.streams(json.loads(reply)["result"]["outputs"]["video"]["path"])

    def test_every_sound_track_is_kept(self):
        video = self.make("two.mp4", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=10:d=1", "-f", "lavfi", "-i",
                          "sine=d=1", "-f", "lavfi", "-i", "sine=f=880:d=1", "-map", "0", "-map", "1", "-map", "2",
                          "-pix_fmt", "yuv420p", "-metadata:s:a:1", "language=urd")
        sound = [line for line in self.blur(video) if "Audio:" in line]
        self.assertEqual(len(sound), 2)
        self.assertIn("(urd)", sound[1])

    def test_subtitle_tracks_are_kept(self):
        words = os.path.join(self.folder, "words.srt")
        with open(words, "w", encoding="utf-8") as file:
            file.write("1\n00:00:00,100 --> 00:00:00,900\nHello\n")
        for name, codec in (("sub.mp4", "mov_text"), ("sub.mkv", "srt")):
            with self.subTest(name):
                video = self.make(name, "-f", "lavfi", "-i", "testsrc2=s=160x120:r=10:d=1", "-i", words,
                                  "-pix_fmt", "yuv420p", "-c:s", codec)
                self.assertEqual(len([line for line in self.blur(video) if "Subtitle:" in line]), 1)


if __name__ == "__main__":
    unittest.main()
