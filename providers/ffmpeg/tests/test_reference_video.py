"""Tests for checking and preparing reference and motion control videos."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference_video as ref  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RED, GREEN, BLUE, YELLOW = (230, 20, 20), (20, 220, 20), (20, 20, 230), (230, 230, 20)


def ff(*args, data=None):
    p = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *map(str, args)],
                       input=data, capture_output=True)
    if p.returncode:
        raise AssertionError(p.stderr.decode("utf-8", "replace"))
    return p.stdout


class ReferenceVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.shared, True)
        cls.base = os.path.join(cls.shared, "base.mp4")
        cls.make(cls.base)
        cls.audio = os.path.join(cls.shared, "audio.mov")
        ff("-i", cls.base, "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
           "-f", "lavfi", "-i", "sine=frequency=880:duration=1",
           "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "copy", "-c:a", "pcm_s16le", cls.audio)

    @staticmethod
    def make(path, size=(64, 48), frames=10, fps=10, codec=None, alpha=False, plain=False,
             noise=False, middle=False):
        w, h = size
        raw = bytearray()
        seed = 12345
        for n in range(frames):
            for y in range(h):
                for x in range(w):
                    color = (RED, GREEN, BLUE, YELLOW)[(2 if y >= h // 2 else 0) + (1 if x >= w // 2 else 0)]
                    if n == frames - 1 and frames > 1:
                        color = tuple(c // 2 for c in color)
                    if plain or (middle and n == frames // 2):
                        color = (120, 120, 120)
                    if noise:
                        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
                        color = ((seed >> 8) & 255, (seed >> 16) & 255, (seed >> 23) & 255)
                    a = 255
                    if alpha:
                        a = 0 if x < w // 2 else (128 if y < h // 2 else 255)
                    raw.extend((*color, a) if alpha else color)
        args = ["-f", "rawvideo", "-pix_fmt", "rgba" if alpha else "rgb24", "-s", f"{w}x{h}",
                "-r", str(fps), "-i", "pipe:0"]
        if codec is None:
            codec = ["-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p"]
        ff(*args, *codec, path, data=bytes(raw))
        return path

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.counter = 0

    def path(self, name):
        return os.path.join(self.tmp, name)

    def run_tool(self, p=None, **settings):
        self.counter += 1
        out = self.path(f"out-{self.counter}")
        os.mkdir(out)
        settings.setdefault("min_side", 0)
        settings.setdefault("blur_threshold", 0)
        result = ref.run(FFMPEG, p or self.base, settings, out)
        with zipfile.ZipFile(result["package"]["path"]) as z:
            self.assertIsNone(z.testzip())
            report = json.loads(z.read("report.json"))
            names = [n for n in z.namelist() if n != "report.json"]
            self.assertLessEqual(len(names), 1)
            media = None
            if names:
                media = os.path.join(out, names[0])
                Path(media).write_bytes(z.read(names[0]))
        self.assertFalse([n for n in os.listdir(out) if n.startswith("reference-")])
        return report, media

    def codes(self, report):
        return {i["code"] for i in report["issues"]}

    def frames(self, media):
        info = ref.probe(FFMPEG, media)
        w, h = info["width"], info["height"]
        data = ff("-i", media, "-map", f"0:{info['video_index']}", "-fps_mode", "passthrough",
                  "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        n = w * h * 3
        frames = [data[i:i + n] for i in range(0, len(data), n)]
        self.assertTrue(frames)
        return w, h, frames

    def pixel(self, frame, w, x, y):
        i = (y * w + x) * 3
        return tuple(frame[i:i + 3])

    def assertColor(self, actual, expected, tolerance=30):
        self.assertTrue(all(abs(a - b) <= tolerance for a, b in zip(actual, expected)),
                        f"{actual} is not close to {expected}")

    def refused(self, p=None, **settings):
        if "action" in settings and settings["action"] != "prepare":
            with self.assertRaises(ValueError):
                ref.settings(settings)
            return
        settings["action"] = "prepare"
        out = self.path("failed")
        os.makedirs(out, exist_ok=True)
        settings.setdefault("min_side", 0)
        with self.assertRaises(ValueError):
            ref.run(FFMPEG, p or self.base, settings, out)
        self.assertEqual(os.listdir(out), [])

    def test_check_and_compliant_copy_preserve_original(self):
        before = Path(self.base).read_bytes()
        report, media = self.run_tool()
        self.assertTrue(report["ready"])
        self.assertIsNone(media)
        self.assertEqual(report["input"]["frame_count"], 10)
        self.assertEqual(report["input"]["duration_seconds"], 1)
        self.assertEqual(report["input"]["video_codec"], "h264")
        report, media = self.run_tool(action="prepare")
        self.assertEqual(Path(media).read_bytes(), before)
        self.assertTrue(report["output"]["unchanged"])
        self.assertEqual(report["output"]["sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(Path(self.base).read_bytes(), before)

    def test_documented_presets_distinguish_generic_rules(self):
        for preset, limit, documented in [
            ("generic", None, []),
            ("imagineart-reference", 80_000_000, ["formats", "max_file_mb"]),
            ("imagineart-motion-control", 100_000_000, ["max_file_mb"]),
            ("imagineart-api", 100_000_000, ["max_file_mb"]),
        ]:
            with self.subTest(preset=preset):
                report, _ = self.run_tool(preset=preset)
                limits = report["limits"]
                self.assertEqual(limits["max_file_bytes"], limit)
                self.assertEqual(limits["documented_by_imagineart"], documented)
                self.assertIsNone(limits["max_seconds"])
                self.assertEqual(bool(limits["source"]), preset != "generic")
        report, _ = self.run_tool(preset="imagineart-reference", max_file_mb=0)
        self.assertIsNone(report["limits"]["max_file_bytes"])
        self.assertEqual(report["limits"]["documented_by_imagineart"], ["formats"])
        self.assertIn("max_file_mb", report["limits"]["overridden"])

    def test_exact_file_size_resolution_duration_and_rate_boundaries(self):
        size = os.path.getsize(self.base)
        exact = size / 1_000_000
        report, _ = self.run_tool(max_file_mb=exact, min_side=48, max_side=64,
                                  min_seconds=1, max_seconds=1, min_fps=10, max_fps=10,
                                  aspect="4:3")
        self.assertTrue(report["ready"], report["issues"])
        report, _ = self.run_tool(max_file_mb=(size - 1) / 1_000_000)
        self.assertIn("file_size", self.codes(report))
        for settings, code in [
            ({"min_side": 49}, "low_resolution"),
            ({"max_side": 63}, "high_resolution"),
            ({"min_seconds": 1.001}, "duration"),
            ({"max_seconds": .999}, "duration"),
            ({"min_fps": 11}, "frame_rate"),
            ({"max_fps": 9}, "frame_rate"),
        ]:
            with self.subTest(settings=settings):
                report, _ = self.run_tool(**settings)
                self.assertFalse(report["ready"])
                self.assertIn(code, self.codes(report))
        with self.assertRaises(ValueError):
            self.run_tool(max_seconds=.5, on_fail="stop")

    def test_rotation_and_mirroring_keep_every_corner(self):
        w, h, original = self.frames(self.base)
        corners = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
        for name, options in [
            ("90", ["-display_rotation", "90"]),
            ("180", ["-display_rotation", "180"]),
            ("270", ["-display_rotation", "270"]),
            ("minus90", ["-display_rotation", "-90"]),
            ("hflip", ["-display_hflip"]),
            ("vflip", ["-display_vflip"]),
        ]:
            with self.subTest(name=name):
                p = self.path(name + ".mp4")
                ff(*options, "-i", self.base, "-c", "copy", p)
                # The independent full decode uses FFmpeg's own display orientation.
                dw, dh, displayed = self.frames(p)
                report, media = self.run_tool(p, action="prepare")
                self.assertIn("orientation", self.codes(report))
                self.assertEqual(report["output"]["rotation"], 0)
                self.assertFalse(report["output"]["mirrored"])
                ow, oh, out = self.frames(media)
                self.assertEqual((ow, oh), (dw, dh))
                raw = ff("-noautorotate", "-i", p, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
                source = raw
                mapping = {
                    # Stored picture positions expected to appear at top left, top right, bottom right, bottom left.
                    "90": ((w - 1, 0), (w - 1, h - 1), (0, h - 1), (0, 0)),
                    "180": ((w - 1, h - 1), (0, h - 1), (0, 0), (w - 1, 0)),
                    "270": ((0, h - 1), (0, 0), (w - 1, 0), (w - 1, h - 1)),
                    "minus90": ((0, h - 1), (0, 0), (w - 1, 0), (w - 1, h - 1)),
                    "hflip": ((w - 1, 0), (0, 0), (0, h - 1), (w - 1, h - 1)),
                    "vflip": ((0, h - 1), (w - 1, h - 1), (w - 1, 0), (0, 0)),
                }[name]
                out_corners = [(0, 0), (ow - 1, 0), (ow - 1, oh - 1), (0, oh - 1)]
                for (x, y), (sx, sy) in zip(out_corners, mapping):
                    self.assertColor(self.pixel(out[0], ow, x, y), self.pixel(source, w, sx, sy))
                    self.assertColor(self.pixel(displayed[0], dw, x, y), self.pixel(source, w, sx, sy))

    def test_unsupported_rotation_is_reported(self):
        p = self.path("angle.mp4")
        ff("-display_rotation", "45", "-i", self.base, "-c", "copy", p)
        report, media = self.run_tool(p)
        self.assertFalse(report["ready"])
        self.assertIsNone(media)
        self.refused(p)

    def test_padding_and_cropping_aspect_ratios(self):
        report, media = self.run_tool(action="prepare", aspect="1:1", background="#102030")
        w, h, frames = self.frames(media)
        self.assertEqual((w, h), (64, 64))
        for x, y in [(0, 0), (63, 0), (0, 63), (63, 63)]:
            self.assertColor(self.pixel(frames[0], w, x, y), (16, 32, 48))
        self.assertColor(self.pixel(frames[0], w, 2, 10), RED)
        self.assertColor(self.pixel(frames[0], w, 61, 53), YELLOW)
        report, media = self.run_tool(action="prepare", aspect="16:9,9:16", fit="crop")
        self.assertEqual((report["output"]["width"], report["output"]["height"]), (64, 36))
        report, media = self.run_tool(action="prepare", aspect="16:9", fit="pad")
        self.assertAlmostEqual(report["output"]["width"] / report["output"]["height"], 16 / 9, delta=.04)

    def test_resizing_odd_and_tiny_dimensions(self):
        report, _ = self.run_tool(action="prepare", max_side=40)
        self.assertEqual((report["output"]["width"], report["output"]["height"]), (40, 30))
        self.refused(min_side=65)
        report, _ = self.run_tool(action="prepare", min_side=65, upscale=True)
        self.assertGreaterEqual(min(report["output"]["width"], report["output"]["height"]), 65)
        self.refused(min_side=40, max_side=40)
        report, _ = self.run_tool(min_side=-1)
        self.assertTrue(report["ready"])
        self.assertIn("low_resolution", self.codes(report))
        for size in [(63, 47), (1, 1), (2, 2), (3, 5)]:
            with self.subTest(size=size):
                p = self.path(f"odd-{size[0]}x{size[1]}.mkv")
                self.make(p, size=size, frames=2, codec=["-c:v", "ffv1", "-pix_fmt", "yuv444p"])
                report, media = self.run_tool(p, action="prepare")
                w, h = report["output"]["width"], report["output"]["height"]
                self.assertEqual((w % 2, h % 2), (0, 0))
                self.assertGreaterEqual(w, size[0])
                self.assertGreaterEqual(h, size[1])

    def test_non_square_pixels(self):
        p = self.path("wide.mp4")
        ff("-i", self.base, "-vf", "setsar=2/1", "-c:v", "libx264", "-pix_fmt", "yuv420p", p)
        report, media = self.run_tool(p, action="prepare")
        self.assertEqual((report["input"]["width"], report["input"]["height"]), (128, 48))
        self.assertEqual((report["output"]["width"], report["output"]["height"]), (128, 48))
        self.assertEqual(report["output"]["sample_aspect_ratio"], "1:1")
        r = self.path("wide-rotated.mp4")
        ff("-display_rotation", "90", "-i", p, "-c", "copy", r)
        report, media = self.run_tool(r, action="prepare")
        self.assertEqual((report["input"]["width"], report["input"]["height"]), (48, 128))
        self.assertEqual((report["output"]["width"], report["output"]["height"]), (48, 128))

    def test_alpha_in_prores_and_webm(self):
        variants = [
            ("alpha.mov", ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"]),
            ("alpha.webm", ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-lossless", "1"]),
        ]
        for name, codec in variants:
            with self.subTest(name=name):
                p = self.make(self.path(name), frames=3, codec=codec, alpha=True)
                report, _ = self.run_tool(p)
                self.assertTrue(report["input"]["alpha_channel"])
                self.assertTrue(report["input"]["samples"][0]["transparent"])
                self.refused(p, transparency="stop")
                report, media = self.run_tool(p, action="prepare", background="#204060")
                w, h, frames = self.frames(media)
                self.assertFalse(report["output"]["alpha_channel"])
                self.assertColor(self.pixel(frames[0], w, 0, 0), (32, 64, 96))
                self.assertColor(self.pixel(frames[0], w, 0, h - 1), (32, 64, 96))
                half = tuple((a + b) // 2 for a, b in zip(GREEN, (32, 64, 96)))
                self.assertColor(self.pixel(frames[0], w, w - 1, 0), half)
                self.assertColor(self.pixel(frames[0], w, w - 1, h - 1), YELLOW)

    def test_ten_bit_and_hdr_conversion(self):
        p = self.path("ten.mov")
        ff("-i", self.base, "-c:v", "libx264", "-pix_fmt", "yuv420p10le", p)
        report, _ = self.run_tool(p, action="prepare")
        self.assertEqual(report["input"]["bit_depth"], 10)
        self.assertEqual(report["output"]["bit_depth"], 8)
        self.assertEqual(report["output"]["format"], "mp4")
        hdr = self.path("hdr.mov")
        ff("-i", self.base, "-vf",
           "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc,format=yuv420p10le",
           "-c:v", "libx265", "-x265-params", "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
           "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", hdr)
        report, _ = self.run_tool(hdr, action="prepare")
        self.assertTrue(report["input"]["hdr"])
        self.assertFalse(report["output"]["hdr"])

    def test_duration_trimming_keeps_requested_end(self):
        self.refused(max_seconds=.5)
        self.refused(min_seconds=1.1)
        report, media = self.run_tool(action="prepare", max_seconds=.55, trim="start")
        self.assertEqual(report["output"]["duration_seconds"], .5)
        w, h, frames = self.frames(media)
        self.assertEqual(len(frames), 5)
        self.assertColor(self.pixel(frames[0], w, 2, 2), RED)
        report, media = self.run_tool(action="prepare", max_seconds=.3, trim="end")
        w, h, frames = self.frames(media)
        self.assertEqual(len(frames), 3)
        self.assertColor(self.pixel(frames[-1], w, 2, 2), tuple(c // 2 for c in RED))
        self.assertLessEqual(report["output"]["duration_seconds"], .3)
        self.refused(max_seconds=.01, trim="start")
        self.refused(min_seconds=.6, max_seconds=.6, trim="end", max_fps=7)
        report, media = self.run_tool(self.audio, action="prepare", max_seconds=.5, trim="start")
        self.assertEqual(len(report["output"]["audio"]), 2)

    def test_frame_rates_and_single_frame(self):
        report, _ = self.run_tool(action="prepare", max_fps=5)
        self.assertEqual(report["output"]["fps"], 5)
        self.assertEqual(report["output"]["frame_count"], 5)
        report, _ = self.run_tool(action="prepare", min_fps=20)
        self.assertEqual(report["output"]["fps"], 20)
        self.assertEqual(report["output"]["frame_count"], 20)
        p = self.make(self.path("single.mp4"), frames=1)
        report, _ = self.run_tool(p, action="prepare", output_format="mov")
        self.assertEqual(report["output"]["frame_count"], 1)
        self.assertEqual(report["output"]["duration_seconds"], .1)
        self.assertEqual(report["output"]["format"], "mov")
        fractional = self.make(self.path("fractional.avi"), frames=6, fps="30000/1001",
                               codec=["-c:v", "mpeg4", "-q:v", "2"])
        report, _ = self.run_tool(fractional, action="prepare")
        self.assertAlmostEqual(report["output"]["fps"], 29.97, places=2)
        self.assertEqual(report["output"]["frame_count"], 6)

    def test_blur_sampling_includes_endpoints(self):
        p = self.make(self.path("middle.mp4"), frames=5, middle=True)
        report, _ = self.run_tool(p, blur_threshold=1, samples=2)
        self.assertEqual([f["frame"] for f in report["input"]["samples"]], [0, 4])
        self.assertNotIn("blur", self.codes(report))
        report, _ = self.run_tool(p, blur_threshold=1, samples=5)
        self.assertEqual([f["frame"] for f in report["input"]["samples"]], [0, 1, 2, 3, 4])
        self.assertIn("blur", self.codes(report))
        plain = self.make(self.path("plain.mp4"), frames=2, plain=True)
        report, _ = self.run_tool(plain, action="prepare", blur_threshold=30)
        self.assertIn("blur", {i["code"] for i in report["remaining"]})
        self.assertTrue(report["ready"])

    def test_audio_preservation_removal_and_metadata(self):
        report, media = self.run_tool(self.audio, action="prepare")
        self.assertEqual([a["codec"] for a in report["output"]["audio"]], ["aac", "aac"])
        report, media = self.run_tool(self.audio, action="prepare", sound="remove")
        self.assertEqual(report["output"]["audio"], [])
        p = self.path("tagged.mp4")
        ff("-i", self.base, "-c", "copy", "-metadata", "title=Private title",
           "-metadata", "location=+35.7+051.4/", p)
        report, _ = self.run_tool(p, strip_metadata=True)
        self.assertTrue(report["input"]["has_location"])
        report, media = self.run_tool(p, action="prepare", strip_metadata=True)
        self.assertFalse(report["output"]["has_location"])
        self.assertNotIn("title", report["output"]["metadata_keys"])

    def test_delayed_audio_stays_synchronized(self):
        p = self.path("delayed.mov")
        ff("-i", self.base, "-itsoffset", "0.4", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6",
           "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "pcm_s16le", p)
        report, media = self.run_tool(p, action="prepare")
        import array
        samples = array.array("h")
        samples.frombytes(ff("-i", media, "-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"))
        if sys.byteorder != "little":
            samples.byteswap()
        self.assertLess(max(abs(v) for v in samples[:2400]), 500)
        self.assertGreater(max(abs(v) for v in samples[4000:6400]), 500)

    def test_extra_streams_are_not_silently_removed(self):
        sub = self.path("sub.srt")
        Path(sub).write_text("1\n00:00:00,000 --> 00:00:00,900\nHello\n", encoding="utf-8")
        p = self.path("sub.mkv")
        ff("-i", self.base, "-i", sub, "-map", "0", "-map", "1", "-c:v", "copy", "-c:s", "srt", p)
        report, _ = self.run_tool(p)
        self.assertIn("extra_streams", self.codes(report))
        self.refused(p)
        report, _ = self.run_tool(p, action="prepare", extra_streams="remove")
        self.assertEqual(report["output"]["extra_streams"], [])

    def test_containers_and_wrong_extension(self):
        for ext in ["avi", "mov", "mkv", "webm", "flv", "ts"]:
            with self.subTest(ext=ext):
                p = self.path("sample." + ext)
                codec = (["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8"]
                         if ext == "webm" else ["-c:v", "libx264", "-pix_fmt", "yuv420p"])
                ff("-i", self.base, *codec, p)
                report, _ = self.run_tool(p, action="prepare")
                self.assertEqual(report["input"]["format"], ext)
                self.assertEqual(report["input"]["frame_count"], 10)
                self.assertEqual(report["output"]["frame_count"], 10)
                self.assertEqual(report["output"]["duration_seconds"], 1)
                self.assertTrue(report["ready"])
        wrong = self.path("wrong.mov")
        shutil.copyfile(self.base, wrong)
        report, media = self.run_tool(wrong, action="prepare")
        self.assertIn("extension", self.codes(report))
        self.assertTrue(media.endswith(".mp4"))

    def test_compression_and_impossible_size(self):
        p = self.make(self.path("noise.mp4"), size=(128, 96), frames=10, noise=True,
                      codec=["-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p"])
        report, media = self.run_tool(p, action="prepare", max_file_mb=.03)
        self.assertLessEqual(os.path.getsize(media), 30_000)
        self.assertTrue(report["ready"])
        self.refused(max_file_mb=.000001)

    def test_corrupt_files(self):
        data = Path(self.base).read_bytes()
        fast = self.path("fast.mp4")
        ff("-i", self.base, "-c", "copy", "-movflags", "+faststart", fast)
        fast_data = Path(fast).read_bytes()
        variants = {
            "empty.mp4": b"",
            "garbage.mp4": b"this is not a video",
            "truncated.mp4": data[:len(data) // 2],
            "fast-cut.mp4": fast_data[:len(fast_data) // 2],
        }
        for name, content in variants.items():
            with self.subTest(name=name):
                p = self.path(name)
                Path(p).write_bytes(content)
                report, media = self.run_tool(p)
                self.assertFalse(report["ready"])
                self.assertIsNone(media)
                self.assertIn("unreadable", self.codes(report))
                with self.assertRaises(ValueError):
                    self.run_tool(p, on_fail="stop")
                self.refused(p)
        sound = self.path("sound.mov")
        ff("-f", "lavfi", "-i", "sine=duration=0.2", "-c:a", "pcm_s16le", sound)
        report, _ = self.run_tool(sound)
        self.assertFalse(report["ready"])

    def test_invalid_settings(self):
        invalid = [
            {"unknown": 1}, {"action": "fix"}, {"preset": "other"}, {"upscale": 1},
            {"max_file_mb": -2}, {"max_file_mb": -.5}, {"max_file_mb": .0000001},
            {"max_seconds": float("nan")}, {"min_seconds": float("inf")},
            {"min_side": 2.5}, {"samples": 1}, {"samples": 31}, {"samples": True},
            {"min_seconds": 2, "max_seconds": 1}, {"min_fps": .5}, {"min_fps": 30, "max_fps": 20},
            {"min_side": 100, "max_side": 99}, {"max_side": 1},
            {"aspect": ""}, {"aspect": "0:1"}, {"aspect": "16x9"}, {"aspect": "100:1"},
            {"background": "white"}, {"background": "#12345678"}, {"transparency": "preserve"},
        ]
        for s in invalid:
            with self.subTest(settings=s):
                self.refused(**s)
        for s in [[], "check", 3]:
            with self.assertRaises(ValueError):
                ref.settings(s if s != [] else ["check"])

    def test_deterministic_output(self):
        paths = []
        for _ in range(2):
            out = self.path(f"repeat-{len(paths)}")
            result = ref.run(FFMPEG, self.base, {"action": "prepare", "output_format": "mov"}, out)
            paths.append(Path(result["package"]["path"]).read_bytes())
        self.assertEqual(paths[0], paths[1])


    def range_clip(self, name, pixel="yuvj420p", colour=None):
        p = self.path(name)
        args = ["-f", "lavfi", "-i", "testsrc2=size=640x480:rate=25:duration=2"]
        if colour:
            args += ["-vf", "setparams=range=" + colour + ":colorspace=bt709:color_primaries=bt709:color_trc=bt709"]
        args += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-pix_fmt", pixel]
        ff(*args, "-movflags", "+faststart", p)
        return p

    def test_full_range_yuvj420p_passes_and_reports_full_range(self):
        full = self.range_clip("full.mp4")
        limited = self.range_clip("limited.mp4", "yuv420p", "tv")
        info = ref.probe(FFMPEG, full)
        self.assertEqual(info["pixel_format"], "yuvj420p")
        original = Path(full).read_bytes()
        report, media = self.run_tool(full, on_fail="stop")
        self.assertTrue(report["ready"], report["issues"])
        self.assertIsNone(media)
        self.assertNotIn("unreadable", self.codes(report))
        self.assertEqual(report["input"]["pixel_format"], "yuvj420p")
        self.assertEqual(report["input"]["colour_range"], "full")
        self.assertEqual(report["input"]["frame_count"], 50)
        self.assertEqual(report["input"]["duration_seconds"], 2)

        report, _ = self.run_tool(limited, on_fail="stop")
        self.assertTrue(report["ready"], report["issues"])
        self.assertEqual(report["input"]["colour_range"], "limited")
        report, _ = self.run_tool(self.base)
        self.assertEqual(report["input"]["colour_range"], "unspecified")

        report, media = self.run_tool(full, action="prepare")
        self.assertTrue(report["output"]["unchanged"])
        self.assertEqual(Path(media).read_bytes(), original)
        self.assertEqual(report["output"]["colour_range"], "full")
        self.assertEqual(Path(full).read_bytes(), original)

    def test_other_full_range_formats_and_colour_descriptions(self):
        for pixel in ("yuvj422p", "yuvj444p"):
            with self.subTest(pixel=pixel):
                p = self.range_clip(pixel + ".mov", pixel)
                report, _ = self.run_tool(p, on_fail="stop")
                self.assertTrue(report["ready"], report["issues"])
                self.assertEqual(report["input"]["colour_range"], "full")
        p = self.range_clip("full10.mp4", "yuv420p10le", "full")
        report, _ = self.run_tool(p, on_fail="stop")
        self.assertTrue(report["ready"], report["issues"])
        self.assertEqual(report["input"]["colour_range"], "full")
        self.assertEqual(ref.colour_range("yuv420p", "h264 (High), yuv420p(tv, bt709, progressive), 64x48"), "limited")
        self.assertEqual(ref.colour_range("yuv420p", "h264 (High), yuv420p(pc, progressive), 64x48"), "full")
        self.assertEqual(ref.colour_range("yuv420p", "h264 (High), yuv420p(top first), 64x48"), "unspecified")

    def test_preparing_full_and_limited_range_preserves_brightness(self):
        w, h = 64, 48
        for name, levels, colour in [
            ("full", [0, 64, 128, 192, 255], "full"),
            ("limited", [16, 64, 128, 192, 235], "tv"),
        ]:
            with self.subTest(range=name):
                y = bytes(levels[x * len(levels) // w] for _ in range(h) for x in range(w))
                frame = y + bytes([128]) * (w * h // 2)
                p = self.path(name + "-levels.mov")
                ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "10", "-i", "pipe:0",
                   "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
                   "-vf", "setparams=range=" + colour + ":colorspace=bt709:color_primaries=bt709:color_trc=bt709",
                   "-c:v", "libx264", "-crf", "0",
                   "-pix_fmt", "yuvj420p" if name == "full" else "yuv420p", "-c:a", "pcm_s16le",
                   "-shortest", p, data=frame * 4)
                report, media = self.run_tool(p, action="prepare", output_format="mp4")
                self.assertTrue(report["ready"], report["issues"])
                self.assertEqual(report["input"]["colour_range"], name)
                self.assertFalse(report["output"]["unchanged"])
                self.assertEqual(report["output"]["pixel_format"], "yuv420p")
                self.assertEqual(report["output"]["colour_range"], "limited")
                self.assertEqual(len(report["output"]["audio"]), 1)
                data = ff("-i", media, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-")
                rgb = ff("-i", media, "-frames:v", "1", "-vf", "scale=in_range=tv:out_range=pc,format=rgb24",
                         "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
                for k, level in enumerate(levels):
                    x = int((k + .5) * w / len(levels))
                    i = 24 * w + x
                    expected = level if name == "full" else (level - 16) * 255 / 219
                    expected_y = 16 + expected * 219 / 255
                    self.assertAlmostEqual(data[i], expected_y, delta=8, msg=f"{name} level {level}")
                    self.assertColor(tuple(rgb[i * 3:i * 3 + 3]), (expected,) * 3, tolerance=10)

                info = ref.probe(FFMPEG, p)
                # The analysis samples must use the same interpretation of the source range.
                calls = []
                real = ref.run_ff
                def record(ffmpeg, args, **kwargs):
                    result = real(ffmpeg, args, **kwargs)
                    calls.append((args, result))
                    return result
                with patch.object(ref, "run_ff", side_effect=record):
                    times = ref.scan(FFMPEG, p, info)
                    ref.samples(FFMPEG, p, info, times, ref.settings({"samples": 2}))
                sampled = calls[-1][1][1]
                expected_input = "pc" if name == "full" else "tv"
                for args, _result in calls:
                    vf = args[args.index("-vf") + 1]
                    self.assertIn(f"in_range={expected_input}", vf)
                    self.assertIn("out_range=pc", vf)
                for k, level in enumerate(levels):
                    x = int((k + .5) * w / len(levels))
                    i = (24 * w + x) * 4
                    expected = level if name == "full" else (level - 16) * 255 / 219
                    self.assertColor(tuple(sampled[i:i + 3]), (expected,) * 3, tolerance=8)

    def test_full_range_truncated_and_damaged_videos_are_rejected(self):
        full = self.range_clip("full.mp4")
        data = Path(full).read_bytes()
        mkv = self.path("full.mkv")
        ff("-i", full, "-c", "copy", mkv)
        mkv_data = Path(mkv).read_bytes()
        report, _ = self.run_tool(mkv)
        self.assertEqual(report["input"]["colour_range"], "full")
        self.assertNotIn("unreadable", self.codes(report))

        variants = {
            "truncated-full.mp4": data[:len(data) // 2],
            "one-byte-missing.mp4": data[:-1],
            "truncated-full.mkv": mkv_data[:len(mkv_data) // 2],
            "end-missing.mkv": mkv_data[:-100],
        }
        for name, content in variants.items():
            with self.subTest(name=name):
                p = self.path(name)
                Path(p).write_bytes(content)
                report, media = self.run_tool(p)
                self.assertFalse(report["ready"])
                self.assertIsNone(media)
                self.assertIn("unreadable", self.codes(report))
                with self.assertRaises(ValueError):
                    self.run_tool(p, on_fail="stop")
                self.refused(p)
                if name.endswith(".mkv"):
                    info = ref.probe(FFMPEG, mkv)
                    with self.assertRaisesRegex(ValueError, "damaged or truncated"):
                        ref.scan(FFMPEG, p, info)

    def test_only_exact_conversion_deprecation_warning_is_ignored(self):
        p = self.range_clip("full-warning.mp4")
        info = ref.probe(FFMPEG, p)
        real = ref.run_ff
        warning = "[swscaler @ 0x1234] deprecated pixel format used, make sure you did set range correctly"

        def with_log(code, log):
            def fake(ffmpeg, args, **kwargs):
                actual, out, err = real(ffmpeg, args, **kwargs)
                return code if code is not None else actual, out, err + log
            return patch.object(ref, "run_ff", side_effect=fake)

        with with_log(None, warning + "\n    Last message repeated 2 times\n"):
            self.assertEqual(len(ref.scan(FFMPEG, p, info)), 50)
        with self.assertRaisesRegex(ValueError, "damaged or truncated"):
            with with_log(1, warning + "\n"):
                ref.scan(FFMPEG, p, info)
        for error in [
            "[h264 @ 0x1234] corrupt decoded frame",
            "[swscaler @ 0x1234] impossible to convert between the formats",
            "[h264 @ 0x1234] deprecated pixel format used, make sure you did set range correctly",
            warning + " corrupt decoded frame",
        ]:
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, "damaged or truncated"):
                    with with_log(None, warning + "\n" + error + "\n"):
                        ref.scan(FFMPEG, p, info)


if __name__ == "__main__":
    unittest.main()
