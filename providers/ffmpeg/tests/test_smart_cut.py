"""Tests for video.timeline.smart-cut in the ffmpeg provider."""
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import adapter  # noqa: E402
import smart_cut  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
PICTURE = ["-f", "lavfi", "-i", "testsrc2=s=160x120:r=30:d=6"]
SOUND = ["-f", "lavfi", "-i", "aevalsrc=0.5*sin(2*PI*(200+120*t)*t):d=6:s=48000"]
H264 = ["-c:v", "libx264", "-g", "30", "-bf", "3", "-pix_fmt", "yuv420p"]


def ffmpeg(*args):
    return subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


def frames(path):
    """(seconds, checksum) of every decoded frame, and nothing may complain while decoding."""
    proc = subprocess.run([FFMPEG, "-v", "error", "-noautorotate", "-i", path, "-map", "0:v:0",
                           "-fps_mode", "passthrough", "-f", "framemd5", "-"], capture_output=True, text=True)
    assert not proc.stderr.strip(), proc.stderr
    top, bottom = next(line for line in proc.stdout.splitlines() if line.startswith("#tb")).split()[-1].split("/")
    rows = [line.split(",") for line in proc.stdout.splitlines() if line.startswith("0,")]
    return [(int(row[2]) * int(top) / int(bottom), row[-1].strip()) for row in rows]


class SmartCutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def make(self, name, *args):
        path = os.path.join(self.tmp, name)
        if not os.path.exists(path):
            ffmpeg(*args, path)
        return path

    def cut(self, path, start, end=0):
        out = tempfile.mkdtemp(dir=self.tmp)
        return adapter.video_timeline_smart_cut(path, {"start": start, "end": end}, out)["video"]

    def assert_same_times(self, got, expected):
        self.assertEqual(len(got), len(expected))
        for (a, _), (b, _) in zip(got, expected):
            self.assertAlmostEqual(a - got[0][0], b - expected[0][0], delta=0.001)

    def assert_copied(self, source, start, end, copied, reencoded):
        result = self.cut(source, start, end)
        before, after = frames(source), frames(result["path"])
        expected = [f for f in before if f[0] - before[0][0] >= start - 0.0005
                    and (not end or f[0] - before[0][0] < end - 0.0005)]
        self.assert_same_times(after, expected)
        self.assertEqual(result["props"]["copied_frames"], copied)
        self.assertEqual(result["props"]["reencoded_frames"], reencoded)
        identical = sum(a[1] == b[1] for a, b in zip(after, expected))
        self.assertEqual(identical, copied, "the copied frames must be the source's, to the pixel")
        return result

    def test_h264_copies_whole_groups(self):
        source = self.make("a.mp4", *PICTURE, *H264)
        # frames 15..149: encode 15..29, copy 30..149
        result = self.assert_copied(source, 0.5, 5.0, 120, 15)
        self.assertNotIn("warnings", result["props"])

    def test_a_cut_ending_at_the_next_keyframe_keeps_the_entire_group(self):
        source = self.make("a.mp4", *PICTURE, *H264)
        self.assert_copied(source, 1, 2, 30, 0)
        self.assert_copied(source, 1, 2 - 1 / 30, 0, 29)
        self.assert_copied(source, 1, 2 + 1 / 30, 30, 1)

    def test_cut_to_the_end_copies_to_the_end(self):
        self.assert_copied(self.make("a.mp4", *PICTURE, *H264), 1.5, 0, 120, 15)

    def test_hevc_with_open_groups(self):
        source = self.make("h.mp4", *PICTURE, "-c:v", "libx265", "-pix_fmt", "yuv420p",
                           "-x265-params", "log-level=error:keyint=30:min-keyint=30:open-gop=1")
        result = self.cut(source, 0.5, 5.0)
        before, after = frames(source), frames(result["path"])
        self.assert_same_times(after, before[15:150])
        self.assertGreaterEqual(result["props"]["copied_frames"], 60)
        same = sum(a[1] == b[1] for a, b in zip(after, before[15:150]))
        self.assertEqual(same, result["props"]["copied_frames"])

    def test_cut_inside_one_group_compresses_everything_and_says_so(self):
        result = self.cut(self.make("a.mp4", *PICTURE, *H264), 1.2, 1.7)
        self.assertEqual(len(frames(result["path"])), 15)
        self.assertEqual(result["props"]["copied_frames"], 0)
        self.assertIn("compressed again", result["props"]["warnings"][0])

    def test_h264_open_groups_fall_back(self):
        source = self.make("o.mp4", *PICTURE, *H264, "-x264-params", "open-gop=1")
        result = self.cut(source, 0.5, 5.0)
        self.assertEqual(len(frames(result["path"])), 135)
        self.assertEqual(result["props"]["copied_frames"], 0)
        self.assertTrue(result["props"]["warnings"])

    def test_other_codecs_are_compressed_again(self):
        source = self.make("v.webm", *PICTURE, "-c:v", "libvpx-vp9", "-cpu-used", "8")
        result = self.cut(source, 1, 3)
        self.assertEqual(len(frames(result["path"])), 60)
        self.assertIn("vp9", result["props"]["warnings"][0])

    def test_uneven_frame_times_are_kept(self):
        source = self.make("vfr.mp4", *PICTURE, "-vf", "select='lt(n,40)+not(mod(n,3))'",
                           "-fps_mode", "passthrough", *H264)
        result = self.cut(source, 0.5, 0)
        before = frames(source)
        self.assert_same_times(frames(result["path"]), [f for f in before if f[0] >= 0.4995])

    def test_rotation_is_kept(self):
        upright = self.make("a.mp4", *PICTURE, *H264)
        source = self.make("turned.mp4", "-display_rotation", "90", "-i", upright, "-c", "copy")
        result = self.assert_copied(source, 0.5, 5.0, 120, 15)
        self.assertEqual((result["props"]["width"], result["props"]["height"]), (120, 160))

    def test_every_sound_and_subtitle_track_stays_in_step(self):
        words = os.path.join(self.tmp, "w.srt")
        with open(words, "w", encoding="utf-8") as f:
            f.write("1\n00:00:02,000 --> 00:00:03,000\nhello\n\n")
        source = self.make("many.mkv", *PICTURE, *SOUND, "-i", words, "-map", "0", "-map", "1", "-map", "1",
                           "-map", "2", *H264, "-c:a", "pcm_s16le", "-c:s", "srt",
                           "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=deu")
        result = self.cut(source, 1.0, 5.0)
        tracks = adapter._tracks(result["path"])
        self.assertEqual([t["language"] for t in tracks["sound"]], ["eng", "deu"])
        self.assertEqual(len(tracks["subtitles"]), 1)
        shown = ffmpeg("-i", result["path"], "-map", "0:s:0", "-f", "srt", "-").decode()
        self.assertIn("00:00:01,000 --> 00:00:02,000", shown)
        raw = ["-map", "0:a:0", "-f", "s16le", "-"]
        before, after = ffmpeg("-i", source, *raw), ffmpeg("-i", result["path"], *raw)
        # whole packets of sound are copied, so each end is right to within one packet
        self.assertAlmostEqual(len(after) / 2, 4 * 48000, delta=1024)
        self.assertAlmostEqual(before.find(after[:4000]) / 2, 48000, delta=1024)

    def test_late_sound_stays_late(self):
        plain = self.make("aac.mp4", *PICTURE, *SOUND, *H264, "-c:a", "aac")
        source = self.make("late.mp4", "-i", plain, "-itsoffset", "2", "-i", plain,
                           "-map", "0:v", "-map", "1:a", "-c", "copy")
        result = self.cut(source, 1.0, 5.0)
        heard = ffmpeg("-i", result["path"], "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0",
                       "-ac", "1", "-f", "s16le", "-")
        loud = next(i for i in range(0, len(heard), 2) if abs(int.from_bytes(heard[i:i + 2], "little",
                                                                            signed=True)) > 2000)
        self.assertAlmostEqual(loud / 2 / 48000, 1.0, delta=0.05)

    def test_sound_that_ended_before_the_cut_is_left_out(self):
        source = self.make("short.mp4", *PICTURE, "-f", "lavfi", "-i", "sine=d=0.5", *H264, "-c:a", "aac")
        result = self.cut(source, 3, 5)
        self.assertEqual(len(frames(result["path"])), 60)
        self.assertFalse(result["props"]["has_audio"])
        self.assertIn("No sound", result["props"]["warnings"][0])

    def test_transport_stream_input(self):
        source = self.make("t.ts", *PICTURE, *SOUND, *H264, "-c:a", "aac")
        result = self.cut(source, 0.5, 5.0)
        after = frames(result["path"])
        self.assertEqual(len(after), 135)
        self.assertGreaterEqual(result["props"]["copied_frames"], 90)
        known = {checksum for _, checksum in frames(source)}
        self.assertEqual(sum(c in known for _, c in after), result["props"]["copied_frames"])

    def test_clear_errors(self):
        source = self.make("a.mp4", *PICTURE, *H264)
        with self.assertRaises(ValueError):
            self.cut(source, 100)
        with self.assertRaises(ValueError):
            self.cut(source, 3, 2)
        with self.assertRaises(adapter.Stop):
            self.cut(source, 1.002, 1.02)       # no frame is shown in there
        with self.assertRaises(adapter.Stop):
            self.cut(self.make("s.wav", *SOUND), 0, 1)


class JoiningPartsTests(unittest.TestCase):
    def test_decode_times_never_fall_and_never_pass_the_display_time(self):
        shown = [0, 40, 20, 10, 30, 50]
        times, delay = smart_cut.decode_times(shown)
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(d <= p for d, p in zip(times, shown)))
        self.assertEqual(delay, max(sorted(shown)[i] - p for i, p in enumerate(shown)))

    def test_open_group_frames_belong_to_the_join_after_them(self):
        packets = [smart_cut.Packet(i, pts, 1, flags) for i, (pts, flags) in enumerate(
            [(0, 1), (2, 0), (1, 0), (5, 1), (3, 0), (4, 0), (6, 0)])]
        self.assertEqual(smart_cut.joins(packets)[3], (frozenset({4, 5}), 3))

    def test_splice_turns_only_a_cra_into_a_bla(self):
        cra, other = b"\0\0\x01" + bytes([21 << 1, 1]) + b"data", b"\0\0\x01" + bytes([1 << 1, 1]) + b"more"
        self.assertEqual(smart_cut.splice(cra + other), b"\0\0\x01" + bytes([16 << 1, 1]) + b"data" + other)

    def test_transport_packets_are_all_188_bytes(self):
        out = io.BytesIO()
        stream = smart_cut.TransportStream(out, smart_cut.H264)
        for size in (1, 150, 160, 165, 170, 184, 5000):
            stream.frame(b"\0\0\x01\x65" + b"x" * size, 900, 900, True)
        data = out.getvalue()
        self.assertEqual(len(data) % 188, 0)
        self.assertTrue(all(data[i] == 0x47 for i in range(0, len(data), 188)))


if __name__ == "__main__":
    unittest.main()
