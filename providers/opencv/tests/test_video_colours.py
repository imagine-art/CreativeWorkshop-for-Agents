"""A video that goes through a tool must be shown in the colours it had, whatever kind of camera made it."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest.mock import patch

import av
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import surface  # noqa: E402

WEIGHTS = {1: (.2126, .0722), 5: (.299, .114), 6: (.299, .114), 7: (.212, .087), 9: (.2627, .0593), 10: (.2627, .0593)}


class VideoColours(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def film(self, name, matrix="bt709", notes="", form="yuv420p", full=False, size="1280x720", codec=("libx264",)):
        """Four flat colours, stored with a matrix, and with notes such as colorspace=bt709:color_trc=bt709."""
        path = os.path.join(self.dir, name)
        width, height = (int(side) // 2 for side in size.split("x"))
        parts = [part for colour in ("C83C28", "28A03C", "3C50C8", "B4A08C")
                 for part in ("-f", "lavfi", "-i", f"color=0x{colour}:s={width}x{height}:r=5:d=0.6,format=gbrp")]
        area = "pc" if full else "tv"
        look = f"[0][1]hstack[a];[2][3]hstack[b];[a][b]vstack,scale=out_color_matrix={matrix}:out_range={area},format={form}"
        look += f",setparams=range={area}" + (f":{notes}" if notes else "")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-y", *parts, "-filter_complex", look, "-c:v", *codec,
                        *(() if codec[0] == "ffv1" else ("-crf", "4")), path], check=True)
        return path

    @staticmethod
    def shown(path):
        """What a player shows in the middle of each quarter, and the notes it went by."""
        with av.open(path, metadata_errors="replace") as file:
            context, frame = file.streams.video[0].codec_context, next(file.decode(video=0))
            notes = int(context.colorspace), int(context.color_primaries), int(context.color_trc)
            full = int(context.color_range) == 2 or frame.format.name.startswith("yuvj")
        deep = frame.format.components[0].bits > 8
        # a player that finds no note goes by the size of the picture
        red_part, blue_part = WEIGHTS[notes[0] if notes[0] in WEIGHTS else 1 if frame.height >= 720 else 6]
        colours = []
        for down in (1, 3):
            for right in (1, 3):
                y, u, v = (float(np.frombuffer(p, "<u2" if deep else np.uint8).reshape(p.height, -1)
                                 [p.height * down // 4, p.width * right // 4]) / (4 if deep else 1) for p in frame.planes)
                y, u, v = ((y, u - 128, v - 128) if full else
                           ((y - 16) * 255 / 219, (u - 128) * 255 / 224, (v - 128) * 255 / 224))
                red, blue = y + 2 * (1 - red_part) * v, y + 2 * (1 - blue_part) * u
                colours.append((red, (y - red_part * red - blue_part * blue) / (1 - red_part - blue_part), blue))
        return np.array(colours), notes

    def through(self, path):
        """The video after the reader and the writer that the tools share, with nothing done to its pictures."""
        clip = surface.Clip(path)
        out = tempfile.mkdtemp(dir=self.dir)
        with tempfile.TemporaryDirectory(dir=self.dir) as work:
            return surface.encode(clip, path, (picture for picture in clip), 3, work, out)["path"]

    def assertSame(self, before, after, notes=None):
        (one, old), (two, new) = self.shown(before), self.shown(after)
        self.assertLess(np.abs(one - two).max(), 4, (one.round(), two.round()))
        self.assertEqual(new, old if notes is None else notes)

    def test_every_kind_of_camera(self):
        def notes(matrix, primaries, light):
            return f"colorspace={matrix}:color_primaries={primaries}:color_trc={light}"

        hevc = "libx265", "-x265-params", "log-level=error", "-tag:v", "hvc1"
        cameras = {
            "hd": dict(notes=notes("bt709", "bt709", "bt709")),
            "android": dict(matrix="bt601", notes=notes("smpte170m", "smpte170m", "smpte170m")),
            "android-full": dict(matrix="bt601", notes=notes("bt470bg", "bt470bg", "smpte170m"), full=True),
            "mixed": dict(matrix="bt601", notes=notes("bt470bg", "bt709", "bt709")),
            "iphone-hdr": dict(matrix="bt2020", notes=notes("bt2020nc", "bt2020", "arib-std-b67"), form="yuv420p10le", codec=hevc),
            "hdr10": dict(matrix="bt2020", notes=notes("bt2020nc", "bt2020", "smpte2084"), form="yuv420p10le", codec=hevc),
            "old-hd": dict(matrix="smpte240m", notes=notes("smpte240m", "smpte240m", "smpte240m")),
            "small": dict(notes=notes("bt709", "bt709", "bt709"), size="320x240"),
        }
        for name, camera in cameras.items():
            with self.subTest(name):
                path = self.film(name + ".mp4", **camera)
                self.assertNotIn(2, self.shown(path)[1])            # the film has the notes the test is about
                self.assertSame(path, self.through(path))

    def test_a_video_without_notes_stays_without(self):
        for size, matrix in (("1280x720", "bt709"), ("320x240", "bt601")):
            with self.subTest(size):
                path = self.film(f"plain{size}.mp4", matrix, "colorspace=unknown", size=size)
                self.assertSame(path, self.through(path), (2, 2, 2))

    def test_notes_about_only_a_part_do_not_change_the_rest(self):
        path = self.film("part.mp4", notes="colorspace=unknown:color_primaries=bt709:color_trc=bt709")
        self.assertSame(path, self.through(path), (2, 1, 1))

    def test_a_screen_recording_stored_as_rgb(self):
        path = self.film("screen.mkv", form="bgr0", codec=("ffv1",), notes="colorspace=gbr", full=True)
        made, notes = self.shown(self.through(path))
        self.assertEqual(notes[0], 1)
        wanted = [[0xC8, 0x3C, 0x28], [0x28, 0xA0, 0x3C], [0x3C, 0x50, 0xC8], [0xB4, 0xA0, 0x8C]]
        self.assertLess(np.abs(made - wanted).max(), 4, made.round())

    def test_notes_that_mean_nothing_never_stop_a_video(self):
        path = self.film("odd.mp4", size="64x64")

        class Context:
            format = None
            colorspace, color_primaries, color_trc = 3, 257, 0

        class File:
            streams = type("Streams", (), {"video": [type("Stream", (), {"codec_context": Context})]})

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        with patch.object(av, "open", return_value=File()):
            self.assertEqual(set(surface.Clip(path).colours.values()), {2})
        with patch.object(av, "open", side_effect=av.error.InvalidDataError(1, "no")):
            clip = surface.Clip(path)
        self.assertEqual(set(clip.colours.values()), {2})
        for name, known in surface.COLOURS.items():
            for value in (min(known), max(known)):
                with self.subTest(name, value=value):
                    clip.colours = {**clip.colours, name: value}
                    with tempfile.TemporaryDirectory(dir=self.dir) as work:
                        surface.encode(clip, path, (picture for picture in clip), 3, work, self.dir)

    def test_a_title_in_an_old_alphabet_does_not_stop_a_video(self):
        for kind in ("mp4", "mkv", "avi"):
            with self.subTest(kind):
                path = self.film("titled." + kind, size="320x240")
                named = os.path.join(self.dir, "named." + kind)
                subprocess.run([surface.ffmpeg(), "-v", "error", "-y", "-i", path, "-c", "copy", "-metadata",
                                "title=Cafe holiday", named], check=True)
                with open(named, "rb") as file:
                    data = file.read()
                self.assertIn(b"Cafe holiday", data)
                with open(named, "wb") as file:
                    file.write(data.replace(b"Cafe holiday", b"Caf\xe9 holiday"))
                self.assertSame(named, self.through(named))

    def test_turned_odd_and_stretched_videos(self):
        notes = "colorspace=smpte170m:color_primaries=smpte170m:color_trc=smpte170m"
        path = self.film("wide.mp4", "bt601", notes)
        changes = {"turned": (["-display_rotation", "90"], ["-c", "copy"], (720, 1280)),
                   "odd": ([], ["-vf", "format=yuv444p,crop=1279:719", "-crf", "4"], (1280, 720)),
                   "stretched": ([], ["-vf", "setsar=4/3", "-crf", "4"], (1280, 720))}
        for name, (before, after, size) in changes.items():
            with self.subTest(name):
                changed = os.path.join(self.dir, name + ".mp4")
                subprocess.run([surface.ffmpeg(), "-v", "error", "-y", *before, "-i", path, *after, changed], check=True)
                made = self.through(changed)
                with av.open(made) as file:
                    stream = file.streams.video[0]
                    self.assertEqual((stream.width, stream.height, stream.frames), (*size, 3))
                    self.assertEqual(stream.sample_aspect_ratio, Fraction(4, 3) if name == "stretched" else 1)
                (old, one), (new, two) = self.shown(changed), self.shown(made)
                self.assertEqual((one, two), ((6, 6, 6), (6, 6, 6)))
                old, new = (sorted(colours.round().tolist()) for colours in (old, new))      # turning moves the quarters
                self.assertLess(np.abs(np.subtract(old, new)).max(), 5)

    def test_a_tool_keeps_them(self):
        path = self.film("android.mp4", "bt601", "colorspace=smpte170m:color_primaries=smpte170m:color_trc=smpte170m")
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.effects.motion-blur@1", "inputs": {"video": {"path": path}}, "settings": {"shutter": 180},
            "output_dir": tempfile.mkdtemp(dir=self.dir)}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        self.assertIn("result", reply, reply)
        self.assertSame(path, reply["result"]["outputs"]["video"]["path"])


if __name__ == "__main__":
    unittest.main()
