"""Provider tests for FFmpeg adapter, run inside its own isolated environment.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_adapter.py
"""
import array
import cmath
import filecmp
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile

import imageio_ffmpeg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import areas  # noqa: E402
import camera  # noqa: E402
import edit_blueprint as edits  # noqa: E402

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def face(path, start=0.0, end=4.0, size=60):
    """A face whose middle is at path(t), seen eight times a second."""
    times = [start + n / 8 for n in range(int((end - start) * 8) + 1)]
    return [(t, path(t) - size / 2, path(t) + size / 2) for t in times]


class CameraTests(unittest.TestCase):
    """The picture is 1000 wide and the crop 300, so its left edge runs from 0 to 700."""

    def plan(self, faces, shots=((0, 4),)):
        return camera.plan(faces, list(shots), 1000, 300)

    def at(self, path, t):
        return next(a + (b - a) * (t - t0) / (t1 - t0) for (t0, a), (t1, b) in zip(path, path[1:]) if t0 <= t <= t1)

    def test_a_person_who_sits_still_gets_a_still_camera(self):
        path, = self.plan([face(lambda t: 500 + 8 * (-1) ** int(t * 8))])
        self.assertEqual(len(path), 2)
        self.assertEqual(path[0][1], path[1][1])
        self.assertAlmostEqual(path[0][1], 350, delta=10)

    def test_a_walker_stays_in_frame_and_the_camera_never_jerks(self):
        path, = self.plan([face(lambda t: 200 + 150 * t)])
        for n in range(1, 40):
            left = self.at(path, n / 10)
            self.assertTrue(left <= 200 + 15 * n - 30 and left + 300 >= 200 + 15 * n + 30, n / 10)
            self.assertLess(abs(left - self.at(path, n / 10 - 0.1)), 25)

    def test_the_camera_never_leaves_the_picture(self):
        path, = self.plan([face(lambda t: 20 + 240 * t)])
        self.assertTrue(all(0 <= x <= 700 for _, x in path))

    def test_it_cuts_when_the_video_cuts(self):
        first, second = self.plan([face(lambda t: 200, 0, 1.9), face(lambda t: 800, 2, 4)], [(0, 2), (2, 4)])
        self.assertAlmostEqual(first[-1][1], 50, delta=1)
        self.assertAlmostEqual(second[0][1], 650, delta=1)

    def test_a_cut_that_changes_nothing_does_not_nudge_the_framing(self):
        first, second = self.plan([face(lambda t: 500 if t < 2 else 510)], [(0, 2), (2, 4)])
        self.assertEqual(first[-1][1], second[0][1])

    def test_people_who_fit_share_the_frame(self):
        path, = self.plan([face(lambda t: 420), face(lambda t: 580)])
        self.assertAlmostEqual(path[0][1], 350, delta=1)

    def test_people_who_do_not_fit_or_nobody_shows_the_whole_picture(self):
        self.assertEqual(self.plan([face(lambda t: 100), face(lambda t: 900)]), [None])
        self.assertEqual(self.plan([]), [None])

    def test_someone_small_in_the_background_is_ignored(self):
        path, = self.plan([face(lambda t: 300), face(lambda t: 900, size=20)])
        self.assertAlmostEqual(path[0][1], 150, delta=1)


class FFmpegAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.video = os.path.join(cls.tmp, "clip.mp4")
        cls.audio = os.path.join(cls.tmp, "tone.wav")
        cls.srt = os.path.join(cls.tmp, "sub.srt")
        cls.spec = os.path.join(cls.tmp, "tone.json")

        subprocess.run([
            FFMPEG, "-hide_banner", "-y", "-nostdin",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", cls.video,
        ], check=True, capture_output=True)

        subprocess.run([
            FFMPEG, "-hide_banner", "-y", "-nostdin",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=0.7",
            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.6",
            "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=16000:duration=0.7",
            "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]",
            "-map", "[a]", "-c:a", "pcm_s16le", cls.audio,
        ], check=True, capture_output=True)

        with open(cls.srt, "w", encoding="utf-8") as f:
            f.write("1\n00:00:00,100 --> 00:00:01,500\nHello world\n")
        with open(cls.spec, "w", encoding="utf-8") as f:
            json.dump({"waveform": "sine", "frequency": 523.25, "duration": 0.5}, f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def invoke(self, cap, port, path, settings=None, *, extra_inputs=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        fmt = os.path.splitext(path)[1].lstrip(".")
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {port: {"path": path, "format": fmt}, **(extra_inputs or {})},
            "output_dir": out_dir,
        }})[0]

    def test_describe_reports_bindings(self):
        res = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(res["provider"], "ffmpeg")
        # Compare actual names so that adding another binding cannot mask a missing one.
        manifest = os.path.join(os.path.dirname(os.path.dirname(ADAPTER)), "machine.yaml")
        with open(manifest, encoding="utf-8") as f:
            bindings = [line[4:].strip() for line in f if line.startswith("  - ") and "@" in line]
        self.assertCountEqual(res["bindings"], bindings)
        self.assertIn("video.analyze.detect-scenes@1", res["bindings"])

    def quality_report(self, video, **settings):
        reply = self.invoke("video.analyze.compare-quality@1", "video", video, settings)
        self.assertIn("result", reply, reply)
        report = reply["result"]["outputs"]["report"]
        with open(report["path"], encoding="utf-8") as stream:
            return json.load(stream)

    def quality_encode(self, name, *flags):
        path = os.path.join(self.tmp, name)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", self.video, "-an",
                        *flags, path], check=True, capture_output=True)
        return path

    def test_compare_quality_self(self):
        report = self.quality_report(self.video)
        self.assertEqual(report["frame_count"], 30)
        self.assertGreater(report["vmaf"], 95)
        self.assertLessEqual(report["vmaf"], 100)
        self.assertIsNone(report["psnr"])
        self.assertEqual(report["ssim"], 1)
        self.assertNotIn("per_frame", report)

    def test_compare_quality_compressed_and_per_frame(self):
        compressed = self.quality_encode("quality-compressed.mp4", "-c:v", "libx264", "-crf", "40")
        report = self.quality_report(compressed, reference=self.video, include_per_frame=True)
        self.assertTrue(0 < report["vmaf"] < 95, report["vmaf"])
        self.assertTrue(15 < report["psnr"] < 40, report["psnr"])
        self.assertTrue(0.5 < report["ssim"] < 1, report["ssim"])
        frames = report.pop("per_frame")
        self.assertEqual(report["frame_count"], 30)
        self.assertEqual([frame["frame"] for frame in frames], list(range(30)))
        self.assertAlmostEqual(sum(frame["vmaf"] for frame in frames) / 30, report["vmaf"], places=5)
        self.assertAlmostEqual(sum(frame["ssim"] for frame in frames) / 30, report["ssim"], places=5)
        self.assertTrue(all(math.isfinite(frame["psnr"]) for frame in frames))
        self.assertEqual(report, self.quality_report(compressed, reference=self.video))

    def test_compare_quality_resizes_and_aligns_overlapping_frames(self):
        smaller = self.quality_encode("quality-smaller.mkv", "-vf", "scale=128:96,format=yuv444p",
                                      "-c:v", "ffv1", "-t", "1", "-output_ts_offset", "7")
        report = self.quality_report(self.video, reference=smaller, include_per_frame=True)
        # The container rounds timestamps to milliseconds, including at the overlap boundary.
        self.assertIn(report["frame_count"], (14, 15))
        self.assertEqual(len(report["per_frame"]), report["frame_count"])
        self.assertGreater(report["ssim"], 0.9)
        self.assertTrue(math.isfinite(report["psnr"]))

    def test_compare_quality_rejects_invalid_and_audio_only_files_on_either_side(self):
        invalid = os.path.join(self.tmp, "invalid.mp4")
        with open(invalid, "wb") as stream:
            stream.write(b"invalid video")
        for path in (invalid, self.audio, os.path.join(self.tmp, "missing.mp4")):
            for label, video, reference in (("Input", path, self.video), ("Reference", self.video, path)):
                with self.subTest(path=path, label=label):
                    error = self.invoke("video.analyze.compare-quality@1", "video", video,
                                        {"reference": reference})["error"]
                    self.assertIn(f"{label} has no readable video stream", error["message"])

    def test_compare_quality_requires_a_32_pixel_reference_on_each_axis(self):
        for width, height in ((16, 32), (32, 16)):
            with self.subTest(width=width, height=height):
                tiny = self.quality_encode(f"quality-{width}x{height}.mkv",
                                           "-vf", f"scale={width}:{height}", "-c:v", "ffv1")
                for video, reference in ((tiny, ""), (self.video, tiny)):
                    error = self.invoke("video.analyze.compare-quality@1", "video", video,
                                        {"reference": reference})["error"]
                    self.assertIn("The reference must be at least 32 by 32 pixels", error["message"])
                self.assertGreater(self.quality_report(tiny, reference=self.video)["frame_count"], 0)
        minimum = self.quality_encode("quality-32x32.mkv", "-vf", "scale=32:32", "-c:v", "ffv1")
        self.assertGreater(self.quality_report(minimum)["frame_count"], 0)

    def test_frames_in_different_formats_all_reach_the_video(self):
        archive = os.path.join(self.tmp, "mixed.zip")
        with zipfile.ZipFile(archive, "w") as zf:
            for n, (color, ext) in enumerate((("black", "png"), ("white", "jpg"), ("black", "jpeg"), ("white", "png")), 1):
                frame = os.path.join(self.tmp, f"mixed-{n}.{ext}")
                subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=64x64", "-frames:v", "1",
                                frame], check=True, capture_output=True)
                zf.write(frame, f"{n}.{ext}")
        video = self.invoke("video.frames.assemble@1", "frames", archive, {"fps": 4})["result"]["outputs"]["video"]
        pixels = subprocess.run([FFMPEG, "-v", "error", "-i", video["path"], "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                check=True, capture_output=True).stdout
        self.assertEqual([pixels[at] > 128 for at in range(0, len(pixels), 64 * 64)], [False, True, False, True])

    def test_mac_zip_of_mixed_formats_skips_finder_data(self):
        archive = os.path.join(self.tmp, "mac.zip")
        with zipfile.ZipFile(archive, "w") as zf:
            for name in ("1.png", "2.jpg"):
                path = os.path.join(self.tmp, name)
                subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=red:s=64x64", "-frames:v", "1", path],
                               check=True, capture_output=True)
                zf.write(path, f"shots/{name}")
                zf.writestr(f"__MACOSX/shots/._{name}", b"\0\5\x16\7" + b"\0" * 116)
        res = self.invoke("video.frames.assemble@1", "frames", archive, {"fps": 2})
        self.assertEqual(res["result"]["outputs"]["video"]["props"]["duration"], 1.0)

    def test_every_split_clip_has_the_length_asked_for(self):
        for rate in ("24", "30", "30000/1001"):
            with self.subTest(rate=rate):
                clip = os.path.join(self.tmp, "steady.mp4")
                subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", f"testsrc=s=64x64:r={rate}:d=3",
                                "-pix_fmt", "yuv420p", clip], check=True, capture_output=True)
                res = self.invoke("video.timeline.split@1", "video", clip, {"segment_seconds": 1})
                self.assertEqual(res["result"]["outputs"]["archive"]["props"]["count"], 3)

    def test_scene_cuts_stay_relative_to_first_frame_across_resolution_changes(self):
        clip = os.path.join(self.tmp, "changing resolution.mp4")
        for width, background, flash in ((64, "black", "white"), (128, "black", "white"), (96, "white", "black")):
            subprocess.run([
                FFMPEG, "-f", "lavfi", "-i",
                f"color={background}:s={width}x48:r=10:d=2,drawbox=color={flash}:t=fill:enable='between(n,5,14)'",
                "-c:v", "libx264", "-bf", "0", "-muxdelay", "0", f"{width}.ts",
            ], cwd=self.tmp, check=True, capture_output=True)
        subprocess.run([
            FFMPEG, "-f", "lavfi", "-i", "anullsrc=d=8", "-itsoffset", "2",
            "-i", "concat:64.ts|128.ts|96.ts", "-c:v", "copy", "-c:a", "aac", clip,
        ], cwd=self.tmp, check=True, capture_output=True)
        for settings, times in (({}, [0.5, 1.5, 2.5, 3.5, 4.0, 4.5, 5.5]), ({"threshold": 100}, [])):
            with self.subTest(settings=settings):
                res = self.invoke("video.analyze.detect-scenes@1", "video", clip, settings)
                self.assertIn("result", res)
                cuts = res["result"]["outputs"]["cuts"]
                self.assertEqual(cuts["props"]["count"], len(times))
                with open(cuts["path"], encoding="utf-8") as f:
                    self.assertEqual(json.load(f), {"count": len(times), "cuts_seconds": times})

    def test_still_video_has_no_cuts(self):
        clip = os.path.join(self.tmp, "still.mp4")
        subprocess.run([FFMPEG, "-f", "lavfi", "-i", "color=black:s=64x48:d=1", clip],
                       check=True, capture_output=True)
        res = self.invoke("video.analyze.detect-scenes@1", "video", clip)
        with open(res["result"]["outputs"]["cuts"]["path"], encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"count": 0, "cuts_seconds": []})

    def test_scene_detection_requires_video(self):
        res = self.invoke("video.analyze.detect-scenes@1", "video", self.audio)
        self.assertEqual(res["error"]["data"]["code"], "provider.failed")

    def make_edit_clip(self, name, picture, *, audio=None):
        path = os.path.join(tempfile.mkdtemp(dir=self.tmp), name + ".mp4")
        args = [FFMPEG, "-v", "error", "-f", "lavfi", "-i", picture]
        if audio:
            args += ["-f", "lavfi", "-i", audio, "-c:a", "aac"]
        subprocess.run(args + ["-c:v", "libx264", "-pix_fmt", "yuv420p", path],
                       check=True, capture_output=True)
        return path

    def extract_edit(self, path, settings=None):
        reply = self.invoke("video.analyze.edit-blueprint@1", "video", path, settings)
        self.assertIn("result", reply, reply)
        blueprint = reply["result"]["outputs"]["blueprint"]
        with open(blueprint["path"], encoding="utf-8") as stream:
            return blueprint, json.load(stream)

    def apply_edit(self, path, blueprint, extras=""):
        return self.invoke("video.timeline.apply-edit-blueprint@1", "video", path,
                           {"extra_videos": extras}, extra_inputs={"blueprint": blueprint})

    def overlap_report(self, first, second, **settings):
        reply = self.run_with("video.analyze.shot-overlap@1", {"video": first, "following": second}, settings)
        self.assertIn("result", reply, reply)
        with open(reply["result"]["outputs"]["report"]["path"], encoding="utf-8") as stream:
            return json.load(stream)

    def test_overlap_finds_a_moving_sequence_after_reencoding(self):
        pattern = "testsrc2=s=192x108:r=10:d=2"
        first = self.make_edit_clip("before", pattern + ",trim=end_frame=12", audio="sine=d=2")
        second = self.make_edit_clip("after", pattern + ",trim=start_frame=7,setpts=PTS-STARTPTS")
        report = self.overlap_report(first, second, tolerance=6)
        self.assertEqual(report["status"], "candidate", report)
        match, = report["candidates"]
        self.assertEqual((match["frames"], match["outgoing_start_frame"]), (5, 7))
        self.assertAlmostEqual(match["outgoing_start_seconds"], 0.7)
        self.assertAlmostEqual(match["incoming_last_seconds"], 0.4)
        self.assertAlmostEqual(report["outgoing_last_seconds"], 1.1)

    def test_overlap_single_shared_frame_and_clean_continuation(self):
        pattern = "testsrc2=s=192x108:r=10:d=2"
        first = self.make_edit_clip("before", pattern + ",trim=end_frame=12")
        for start, expected in [(11, "candidate"), (12, "none")]:
            with self.subTest(start=start):
                second = self.make_edit_clip("after", pattern + f",trim=start_frame={start},setpts=PTS-STARTPTS")
                report = self.overlap_report(first, second)
                self.assertEqual(report["status"], expected, report)
                self.assertEqual([m["frames"] for m in report["candidates"]], [1] if start == 11 else [])

    def test_overlap_marks_static_and_single_frame_clips_for_review(self):
        hold = self.make_edit_clip("hold", "color=black:s=96x54:r=10:d=2")
        still = self.make_edit_clip("still", "color=black:s=96x54:r=10:d=0.1")
        for other in (hold, still):
            report = self.overlap_report(hold, other, window=3)
            self.assertEqual(report["status"], "ambiguous")
            self.assertIn("flat_boundary", report["review_reasons"])
            self.assertLessEqual(len(report["candidates"]), 3)

    def test_overlap_not_fooled_by_a_small_moving_object(self):
        base = "color=black:s=192x108:r=10:d=1,drawbox=y=40:w=12:h=12:color=white:t=fill:x="
        left = self.make_edit_clip("left", base + "20")
        right = self.make_edit_clip("right", base + "100")
        self.assertEqual(self.overlap_report(left, right)["status"], "none")

    def test_overlap_flags_different_timing(self):
        pattern = "testsrc2=s=192x108:r=10:d=2"
        first = self.make_edit_clip("before", pattern + ",trim=end_frame=12")
        slower = self.make_edit_clip("after", pattern + ",trim=start_frame=7,setpts=2*(PTS-STARTPTS),fps=5")
        report = self.overlap_report(first, slower, tolerance=6)
        self.assertIn("different_timing", report["review_reasons"], report)
        self.assertAlmostEqual(report["candidates"][0]["incoming_last_seconds"], 0.8)

    def test_overlap_uses_presentation_times_across_an_irregular_gap(self):
        pattern = "testsrc2=s=192x108:r=10:d=2"
        first = self.make_edit_clip("before", pattern + ",trim=end_frame=12")
        path = os.path.join(self.tmp, "variable.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", pattern,
                        "-vf", "trim=start_frame=7,setpts='PTS-STARTPTS+if(gte(N,2),3,0)'",
                        "-fps_mode", "vfr", "-c:v", "libx264", path], check=True, capture_output=True)
        report = self.overlap_report(first, path, tolerance=6)
        self.assertIn("different_timing", report["review_reasons"], report)
        self.assertAlmostEqual(report["candidates"][0]["incoming_last_seconds"], 0.7)

    def test_overlap_uses_one_clock_across_a_resolution_change(self):
        parts = []
        for width, offset in ((64, 0), (96, 2)):
            part = os.path.join(self.tmp, f"shot-{width}.ts")
            subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={width}x64:r=10:d=2",
                            "-c:v", "libx264", "-bf", "0", "-muxdelay", "0", "-output_ts_offset", str(offset), part],
                           check=True, capture_output=True)
            with open(part, "rb") as stream:
                parts.append(stream.read())
        mixed = os.path.join(self.tmp, "shot-resolution-change.ts")
        with open(mixed, "wb") as stream:
            stream.write(b"".join(parts))
        following = self.make_edit_clip("next", "testsrc2=s=96x64:r=10:d=2,trim=start_frame=14,setpts=PTS-STARTPTS")
        report = self.overlap_report(mixed, following, window=8, tolerance=6)
        match, = report["candidates"]
        self.assertEqual((match["frames"], match["outgoing_start_frame"]), (6, 34))
        self.assertAlmostEqual(match["outgoing_start_seconds"], 3.4)
        self.assertAlmostEqual(report["outgoing_last_seconds"], 3.9)

    def test_edit_blueprint_measures_reference_cuts_color_and_audio(self):
        reference = self.make_edit_clip(
            "reference",
            "color=black:s=96x64:r=10:d=2,geq=lum='if(lt(N,6),45,170)+30*X/W':cb=128:cr=145,setsar=4/3",
            audio="aevalsrc='0.7*sin(2*PI*440*t)*(between(t,0.2,0.29)+between(t,1.15,1.24))':s=16000:d=3",
        )
        blueprint, data = self.extract_edit(reference)
        self.assertEqual(blueprint["props"]["shot_count"], 2)
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["video"]["aspect_ratio"], {"numerator": 2, "denominator": 1})
        self.assertEqual(data["video"]["fps"], {"numerator": 10, "denominator": 1})
        self.assertEqual(data["cuts_seconds"], [0.6])
        self.assertEqual(data["shot_durations_seconds"], [0.6, 1.4])
        self.assertGreater(data["color"]["contrast"], 50)
        self.assertGreater(data["color"]["mean_rgb"][0], data["color"]["mean_rgb"][2])
        self.assertGreater(data["color"]["dominant_colors"][0]["share"], 0.1)
        self.assertEqual(len(data["audio"]["energy_dbfs"]), 40)
        self.assertIsNone(data["audio"]["energy_dbfs"][0])
        self.assertEqual(len(data["audio"]["onset_peaks_seconds"]), 2)
        for onset, expected in zip(data["audio"]["onset_peaks_seconds"], (0.2, 1.15)):
            self.assertAlmostEqual(onset, expected, delta=0.05)
        _, high_threshold = self.extract_edit(reference, {"threshold": 100})
        self.assertEqual(high_threshold["cuts_seconds"], [])

    def test_apply_blueprint_matches_clip_boundaries_and_keeps_target_audio(self):
        reference = self.make_edit_clip(
            "timing", "color=black:s=96x64:r=10:d=2,drawbox=color=white:t=fill:enable='gte(n,6)'",
        )
        first = self.make_edit_clip(
            "first", "color=0x404040:s=80x64:r=20:d=1",
            audio="aevalsrc='0.6*sin(2*PI*440*t)*between(t,0.45,0.7)':s=16000:d=1",
        )
        second = self.make_edit_clip("second, silent", "color=0xa0a0a0:s=64x80:r=15:d=1")
        blueprint, reference_data = self.extract_edit(reference)
        self.assertEqual(reference_data["audio"]["energy_dbfs"], [])
        self.assertEqual(reference_data["audio"]["onset_peaks_seconds"], [])
        reply = self.apply_edit(first, blueprint, second)
        self.assertIn("result", reply, reply)
        video = reply["result"]["outputs"]["video"]
        self.assertEqual((video["props"]["width"], video["props"]["height"]), (96, 64))
        frames = subprocess.run(
            [FFMPEG, "-v", "error", "-i", video["path"], "-map", "0:v",
             "-vf", "crop=16:16,scale=1:1,format=gray", "-f", "rawvideo", "-"],
            check=True, capture_output=True,
        ).stdout
        self.assertEqual(len(frames), 20)
        self.assertLess(max(frames[:6]) + 96, min(frames[6:]))
        _, data = self.extract_edit(video["path"])
        self.assertEqual(data["video"]["fps"], {"numerator": 10, "denominator": 1})
        self.assertEqual(data["cuts_seconds"], [0.6])
        self.assertAlmostEqual(data["audio"]["onset_peaks_seconds"][0], 0.27, delta=0.06)
        self.assertTrue(all(level is None or level < -65 for level in data["audio"]["energy_dbfs"][14:]))

    def test_apply_blueprint_retimes_a_single_silent_clip_at_fractional_rate(self):
        reference = self.make_edit_clip(
            "fractional",
            "color=black:s=64x64:r=24000/1001:d=1,drawbox=color=white:t=fill:enable='between(n,5,13)'",
        )
        target = self.make_edit_clip(
            "one target",
            "color=gray:s=64x64:r=24:d=1.5,geq=lum='40+60*floor(N/12)':cb=128:cr=128",
        )
        blueprint, data = self.extract_edit(reference)
        self.assertEqual(blueprint["props"]["shot_count"], 3)
        self.assertEqual(data["video"]["fps"], {"numerator": 24000, "denominator": 1001})
        reply = self.apply_edit(target, blueprint)
        self.assertIn("result", reply, reply)
        result = reply["result"]["outputs"]["video"]
        self.assertFalse(result["props"]["has_audio"])
        frames = subprocess.run(
            [FFMPEG, "-v", "error", "-i", result["path"], "-vf", "scale=1:1,format=gray", "-f", "rawvideo", "-"],
            check=True, capture_output=True,
        ).stdout
        self.assertEqual(len(frames), 24)
        self.assertLess(max(frames[:5]), min(frames[5:14]))
        self.assertLess(max(frames[5:14]), min(frames[14:]))

    def test_edit_blueprint_coalesces_a_vfr_cut_before_the_first_output_frame(self):
        reference = os.path.join(self.tmp, "two milliseconds.mp4")
        picture = ("color=black:s=96x64:r=30:d=1,"
                   "drawbox=color=white:t=fill:enable='eq(n,1)+gte(n,15)',"
                   "settb=1/16000,setpts='if(eq(N,1),32,PTS)'")
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", picture, "-c:v", "libx264", "-bf", "0",
                        "-enc_time_base:v", "filter", "-fps_mode", "passthrough", reference],
                       check=True, capture_output=True)
        blueprint, data = self.extract_edit(reference)
        target = self.make_edit_clip("different footage", "color=red:s=96x64:r=24:d=1")
        reply = self.apply_edit(target, blueprint)
        self.assertIn("result", reply, reply)
        self.assertEqual(data["video"]["fps"], {"numerator": 30, "denominator": 1})
        self.assertEqual(data["measured_cuts_seconds"], [0.002, 0.5])
        self.assertEqual(data["cuts_seconds"], [0.5])
        self.assertEqual(data["shot_durations_seconds"], [0.5, 0.5])
        self.assertEqual(blueprint["props"]["shot_count"], 2)
        output = reply["result"]["outputs"]["video"]
        self.assertAlmostEqual(output["props"]["duration"], 1, places=3)

    def test_edit_blueprint_refuses_references_outside_renderer_limits(self):
        for name, picture, message in (
            ("fast", "color=black:s=64x64:r=300:d=0.1", "frame rate"),
            ("wide", "color=black:s=200x200:r=10:d=0.2,setsar=100/1", "frame size"),
            ("busy", f"color=black:s=64x64:r=30:d={2 * (edits.MAX_SHOTS + 1) / 30 + 0.01},"
                     "drawbox=color=white:t=fill:enable='mod(floor(n/2),2)'", "shots"),
        ):
            with self.subTest(name=name):
                reference = self.make_edit_clip(name, picture)
                reply = self.invoke("video.analyze.edit-blueprint@1", "video", reference)
                error = reply["error"]["data"]
                self.assertEqual(error["code"], "video.edit-reference-limit")
                self.assertIn(message, error["message"])

    def test_apply_blueprint_reports_invalid_timing_and_incompatible_clip_counts(self):
        blueprint, data = self.extract_edit(self.video, {"threshold": 100})
        reply = self.apply_edit(self.video, blueprint, self.video)
        self.assertEqual(reply["error"]["data"]["code"], "video.edit-clip-count")
        too_many = {**data, "duration_seconds": edits.MAX_SHOTS + 1, "cuts_seconds": list(range(1, edits.MAX_SHOTS + 1)),
                    "shot_durations_seconds": [1] * (edits.MAX_SHOTS + 1)}
        too_wide = {**data, "video": {**data["video"], "height": 200, "aspect_ratio": {"numerator": 100, "denominator": 1}}}
        too_fast = {**data, "video": {**data["video"], "fps": {"numerator": 300, "denominator": 1}}}
        for malformed in ({"version": 9}, {**data, "cuts_seconds": [0.01], "shot_durations_seconds": [0.01, 1.99]},
                          too_many, too_wide, too_fast):
            with self.subTest(data=malformed):
                with open(blueprint["path"], "w", encoding="utf-8") as stream:
                    json.dump(malformed, stream)
                error = self.apply_edit(self.video, blueprint)["error"]["data"]
                self.assertEqual(error["code"], "video.invalid-blueprint")
                self.assertIn("Extract a fresh", error["fix"])

    def test_video_to_gif_and_thumbnail_and_audio_extract(self):
        gif = self.invoke("video.format.to-animation@1", "video", self.video, {"format": "gif", "fps": 8, "width": 120})
        self.assertIn("result", gif)
        self.assertTrue(os.path.getsize(gif["result"]["outputs"]["image"]["path"]) > 100)

        thumb = self.invoke("video.frames.thumbnail@1", "video", self.video, {"time": 0.5, "width": 80})
        self.assertEqual(thumb["result"]["outputs"]["image"]["props"]["width"], 80)

        wav = self.invoke("video.audio.extract@1", "video", self.video, {"format": "mp3"})
        self.assertEqual(wav["result"]["outputs"]["audio"]["format"], "mp3")

        muted = self.invoke("video.audio.mute@1", "video", self.video)
        self.assertFalse(muted["result"]["outputs"]["video"]["props"]["has_audio"])

    def test_lut_path_with_apostrophe(self):
        lut = os.path.join(self.tmp, "Sam's look, v2.cube")
        with open(lut, "w", encoding="utf-8") as f:
            f.write("LUT_3D_SIZE 2\n" + "".join(f"{r} {g} {b}\n" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
        for intensity in (1.0, 0.5):
            res = self.invoke("video.color.apply-lut@1", "video", self.video, {"lut_path": lut, "intensity": intensity})
            self.assertIn("result", res)

    def test_video_crop_keeps_odd_offsets_on_subsampled_frames(self):
        # The white region starts at (5, 7), also the centered origin for 32x32.
        clip = self.make_edit_clip("border", "color=black:s=42x46:r=5:d=1,format=yuv444p,"
                                   "drawbox=x=5:y=7:w=32:h=32:color=white:t=fill")
        for offsets in ({"x": 5, "y": 7}, {}, {"x": 4, "y": 6}):
            with self.subTest(offsets=offsets):
                reply = self.invoke("video.transform.crop@1", "video", clip,
                                    {"width": 32, "height": 32, **offsets})
                self.assertIn("result", reply, reply)
                path = reply["result"]["outputs"]["video"]["path"]
                pixels = subprocess.run(
                    [FFMPEG, "-v", "error", "-i", path, "-frames:v", "1",
                     "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                    check=True, capture_output=True).stdout
                self.assertEqual(len(pixels), 32 * 32)
                # The even origin deliberately includes a black row and column.
                border = offsets.get("x") == 4
                self.assertEqual(pixels[16] < 128, border)
                self.assertEqual(pixels[16 * 32] < 128, border)
                self.assertGreater(pixels[33], 128)

    def test_video_reframe_and_trim_and_rotate(self):
        reframed = self.invoke("video.transform.reframe@1", "video", self.video,
                               {"aspect": "9:16", "mode": "blur", "width": 180})
        props = reframed["result"]["outputs"]["video"]["props"]
        self.assertEqual((props["width"], props["height"]), (180, 320))

        trimmed = self.invoke("video.timeline.trim@1", "video", self.video, {"start": 0.0, "end": 0.8})
        self.assertLess(trimmed["result"]["outputs"]["video"]["props"]["duration"], 1.3)

        rot = self.invoke("video.transform.rotate@1", "video", self.video, {"mode": "cw90"})
        rprops = rot["result"]["outputs"]["video"]["props"]
        self.assertEqual((rprops["width"], rprops["height"]), (120, 160))

    def test_contact_sheet_samples_the_whole_video(self):
        video = os.path.join(self.tmp, "long.mp4")
        subprocess.run([FFMPEG, "-f", "lavfi", "-i", "color=black:s=32x32:r=1:d=60",
                        "-vf", "negate=enable='gte(t,30)'", video], check=True, capture_output=True)
        res = self.invoke("video.frames.contact-sheet@1", "video", video, {"columns": 2, "rows": 1, "tile_width": 32})
        image = res["result"]["outputs"]["image"]["path"]
        pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", image, "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        self.assertLess(pixels[0], 10)
        self.assertGreater(pixels[-1], 245)

    def test_review_flags_find_black_and_frozen_intervals(self):
        video = os.path.join(self.tmp, "review-flags.mp4")
        subprocess.run([FFMPEG, "-y",
                        "-f", "lavfi", "-i", "testsrc2=s=96x64:r=10:d=1",
                        "-f", "lavfi", "-i", "color=black:s=96x64:r=10:d=1",
                        "-f", "lavfi", "-i", "testsrc2=s=96x64:r=10:d=1",
                        "-f", "lavfi", "-i", "color=white:s=96x64:r=10:d=2",
                        "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0",
                        "-c:v", "libx264", video], check=True, capture_output=True)
        result = self.invoke("video.analyze.review-flags@1", "video", video,
                             {"minimum_black_seconds": 0.3, "minimum_frozen_seconds": 0.5})
        with open(result["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        intervals = report["intervals"]
        self.assertEqual(report["count"], 3)
        self.assertEqual([item["kind"] for item in intervals], ["black", "frozen", "frozen"])
        for interval in intervals[:2]:
            self.assertAlmostEqual(interval["start_seconds"], 1, delta=0.1)
            self.assertAlmostEqual(interval["end_seconds"], 2, delta=0.1)
        self.assertAlmostEqual(intervals[-1]["start_seconds"], 3, delta=0.1)
        self.assertIsNone(intervals[-1]["end_seconds"])
        self.assertGreater(intervals[-1]["observed_seconds"], 1.5)

    def test_review_flags_ignore_audio_tail_and_report_no_transition(self):
        video = os.path.join(self.tmp, "review-audio-tail.mp4")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=black:s=32x32:r=10:d=1",
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=5",
                        "-c:v", "libx264", "-c:a", "aac", video], check=True, capture_output=True)
        result = self.invoke("video.analyze.review-flags@1", "video", video,
                             {"minimum_black_seconds": 0.3, "minimum_frozen_seconds": 0.3})
        with open(result["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["count"], 2)
        self.assertLessEqual(report["observed_until_seconds"], 1.01)
        for interval in report["intervals"]:
            self.assertAlmostEqual(interval["start_seconds"], 0, delta=0.01)
            self.assertIsNone(interval["end_seconds"])
            self.assertGreater(interval["observed_seconds"], 0.8)

    def test_review_flags_leave_a_moving_picture_alone(self):
        video = os.path.join(self.tmp, "review-moving.mp4")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=10:d=2",
                        "-c:v", "libx264", video], check=True, capture_output=True)
        result = self.invoke("video.analyze.review-flags@1", "video", video)
        with open(result["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            self.assertEqual(json.load(f)["intervals"], [])

    def test_review_flags_counts_the_display_time_of_the_last_frozen_frame(self):
        video = os.path.join(self.tmp, "review-low-rate-freeze.mp4")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=blue:s=64x64:r=1:d=2",
                        "-c:v", "libx264", video], check=True, capture_output=True)
        result = self.invoke("video.analyze.review-flags@1", "video", video,
                             {"minimum_frozen_seconds": 1.5})
        with open(result["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["intervals"], [{"kind": "frozen", "start_seconds": 0,
                                               "end_seconds": None, "observed_seconds": 2}])

    def test_contact_sheet_uses_picture_duration_not_longer_audio(self):
        video = os.path.join(self.tmp, "long-audio.mp4")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=white:s=32x32:r=24:d=1",
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=5",
                        "-c:v", "libx264", "-c:a", "aac", video], check=True, capture_output=True)
        res = self.invoke("video.frames.contact-sheet@1", "video", video,
                          {"columns": 3, "rows": 2, "tile_width": 32})
        image = res["result"]["outputs"]["image"]["path"]
        pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", image,
                                          "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        width = 96
        self.assertEqual(len(pixels), width * 64)
        centers = [pixels[(y * 32 + 16) * width + x * 32 + 16]
                   for y in range(2) for x in range(3)]
        self.assertTrue(all(value > 245 for value in centers), centers)

    def test_contact_sheet_can_fill_grid_from_a_single_frame(self):
        video = os.path.join(self.tmp, "single-frame.mp4")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=white:s=32x32:r=24",
                        "-frames:v", "1", "-c:v", "libx264", video], check=True, capture_output=True)
        res = self.invoke("video.frames.contact-sheet@1", "video", video,
                          {"columns": 3, "rows": 2, "tile_width": 32})
        image = res["result"]["outputs"]["image"]["path"]
        pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", image,
                                          "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        self.assertEqual(len(pixels), 96 * 64)
        self.assertGreater(min(pixels), 245)

    def test_short_clip_still_produces_a_preview_frame(self):
        res = self.invoke("video.frames.extract@1", "video", self.video, {"fps": 0.1})
        self.assertEqual(res["result"]["outputs"]["archive"]["props"]["count"], 1)

    def test_image_overlay_keeps_all_video_frames(self):
        thumb = self.invoke("video.frames.thumbnail@1", "video", self.video, {"time": 0.5, "width": 80})
        still = thumb["result"]["outputs"]["image"]["path"]
        res = self.invoke("video.composite.overlay@1", "video", self.video, {"overlay_path": still})
        video = res["result"]["outputs"]["video"]["path"]
        pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", video, "-an", "-f", "rawvideo",
                                          "-pix_fmt", "gray", "-"])
        self.assertEqual(len(pixels), 160 * 120 * 30)

    def test_a_mono_clip_does_not_turn_the_others_mono(self):
        def sound(name, source, rate):
            path = os.path.join(self.tmp, name)
            subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", f"aevalsrc={source}:s={rate}:d=1", path],
                           check=True, capture_output=True)
            return path

        def clip(name, audio):
            path = os.path.join(self.tmp, name)
            subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=s=160x120:r=15:d=1", "-i", audio, "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", path], check=True, capture_output=True)
            return path

        voice = sound("voice.wav", "0.2*sin(2*PI*300*t)", 22050)
        music = sound("music.wav", "0.2*sin(2*PI*300*t)|0.2*sin(2*PI*15000*t)", 48000)
        for cap, first, key, second in (
                ("audio.mix.tracks@1", voice, "extra_audio", music),
                ("audio.edit.concat@1", voice, "extra_audio", music),
                ("video.timeline.concat@1", clip("voice.mp4", voice), "extra_videos", clip("music.mp4", music))):
            for more in ({}, {"crossfade": 0.2}) if cap == "audio.edit.concat@1" else ({},):
                res = self.run_with(cap, {cap.split(".")[0]: first}, {key: second, **more})
                out = next(iter(res["result"]["outputs"].values()))["path"]
                facts = subprocess.run([FFMPEG, "-i", out], capture_output=True, text=True).stderr
                self.assertRegex(facts, r"48000 Hz, stereo")
                right = subprocess.check_output([FFMPEG, "-v", "error", "-sseof", "-0.5", "-i", out, "-af",
                                                 "pan=mono|c0=c1,highpass=f=12000:p=2", "-f", "u8", "-"])
                self.assertGreater(max(right) - min(right), 20, cap)  # its bright right channel is still there

    def test_mix_and_join_preserve_the_surround_layout_and_rear_channel(self):
        voice = os.path.join(self.tmp, "speech.wav")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "sine=r=22050:d=0.4", voice],
                       check=True, capture_output=True)
        for layout, count in (("quad", 4), ("3.0", 3), ("5.1(side)", 6)):
            music = os.path.join(self.tmp, "surround.wav")
            source = "|".join(["0"] * (count - 1) + ["0.4*sin(2*PI*1100*t)"])
            subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", f"aevalsrc={source}:s=48000:d=1:c={layout}", music],
                           check=True, capture_output=True)
            for cap in ("audio.edit.concat@1", "audio.mix.tracks@1"):
                with self.subTest(layout=layout, cap=cap):
                    res = self.run_with(cap, {"audio": voice}, {"extra_audio": music})
                    out = res["result"]["outputs"]["audio"]["path"]
                    facts = subprocess.run([FFMPEG, "-i", out], capture_output=True, text=True).stderr
                    self.assertIn(f"48000 Hz, {layout},", facts)
                    rear = subprocess.check_output([FFMPEG, "-v", "error", "-sseof", "-0.3", "-i", out,
                                                    "-af", f"pan=mono|c0=c{count-1}", "-f", "u8", "-"])
                    self.assertGreater(max(rear) - min(rear), 30)

    def test_split_low_rate_audio_to_ogg(self):
        speech = os.path.join(self.tmp, "speech.wav")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "sine=r=22050:d=2", speech], check=True, capture_output=True)
        res = self.invoke("audio.edit.split@1", "audio", speech, {"format": "ogg"})
        self.assertGreaterEqual(res["result"]["outputs"]["archive"]["props"]["count"], 2)

    def spotlight_frames(self, **settings):
        src = self.make_edit_clip("even-gray", "color=gray:s=160x96:r=10:d=2")
        reply = self.invoke("video.color.spotlight@1", "video", src, settings)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["video"]
        self.assertFalse(out["props"]["has_audio"])
        pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", out["path"], "-pix_fmt", "gray",
                                          "-f", "rawvideo", "-"])
        self.assertEqual(len(pixels), 20 * 160 * 96)
        return lambda frame, x=80, y=48: pixels[(frame*96 + y)*160 + x]

    def test_spotlight_moves_only_inside_selected_time_and_area(self):
        sample = self.spotlight_frames(start=.5, end=1.5, x=.25, to_x=.75, radius_x=.12, strength=.65)
        self.assertAlmostEqual(sample(4, 40), 128, delta=6)
        self.assertGreater(sample(5, 40), 195)
        self.assertAlmostEqual(sample(5, 80), 128, delta=6)
        self.assertGreater(sample(10), 195)
        self.assertAlmostEqual(sample(10, 40), 128, delta=6)
        self.assertGreater(sample(14, 112), 195)
        self.assertAlmostEqual(sample(15, 120), 128, delta=6)

    def test_spotlight_softness_darkening_and_axis_radii(self):
        sample = self.spotlight_frames(strength=-.75, softness=1, radius_x=.25, radius_y=.125)
        self.assertLess(sample(3), 45)
        self.assertTrue(55 < sample(3, 100) < 110)
        self.assertAlmostEqual(sample(3, 80, 68), 128, delta=6)
        self.assertAlmostEqual(sample(3, 130), 128, delta=6)

    def test_spotlight_fades_and_hard_edge(self):
        sample = self.spotlight_frames(start=0, end=1, fade=2, softness=0, strength=.8)
        self.assertAlmostEqual(sample(0), 128, delta=6)
        self.assertLess(sample(2), sample(5))
        self.assertAlmostEqual(sample(2), sample(8), delta=6)
        self.assertAlmostEqual(sample(5), sample(5, 100), delta=6)
        self.assertAlmostEqual(sample(5, 122), 128, delta=6)

    def test_spotlight_keeps_original_audio_and_rejects_bad_times(self):
        reply = self.invoke("video.color.spotlight@1", "video", self.video)
        self.assertIn("result", reply, reply)
        def audio(path):
            return subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-map", "0:a:0",
                                            "-c:a", "copy", "-f", "adts", "-"])
        self.assertEqual(audio(reply["result"]["outputs"]["video"]["path"]), audio(self.video))
        for start, end in [(1, 1), (2, 1)]:
            reply = self.invoke("video.color.spotlight@1", "video", self.video, {"start": start, "end": end})
            self.assertEqual(reply["error"]["data"]["code"], "video.invalid-range")

    def test_spotlight_requires_a_picture_in_the_half_open_interval(self):
        source = self.make_edit_clip("short-picture", "color=gray:s=64x64:r=10:d=0.5", audio="sine=d=3")
        for start, end in ((0.31, 0.4), (1, 2), (10, 12)):
            with self.subTest(start=start, end=end):
                reply = self.invoke("video.color.spotlight@1", "video", source, {"start": start, "end": end})
                self.assertEqual(reply["error"]["data"]["code"], "video.empty-range")
        reply = self.invoke("video.color.spotlight@1", "video", source, {"start": 0.4, "end": 0.5})
        self.assertIn("result", reply, reply)

    def test_concat_preserves_sound_after_a_silent_clip(self):
        muted = self.invoke("video.audio.mute@1", "video", self.video)["result"]["outputs"]["video"]["path"]
        res = self.invoke("video.timeline.concat@1", "video", muted, {"extra_videos": self.video})
        video = res["result"]["outputs"]["video"]["path"]
        samples = subprocess.check_output([FFMPEG, "-v", "error", "-i", video, "-vn", "-f", "u8",
                                           "-ar", "8000", "-ac", "1", "-"])
        self.assertEqual(max(samples[:8000]), 128)
        self.assertGreater(max(samples[20000:]), 130)

    def test_stack_ends_with_the_picture_when_sound_is_longer_or_shorter(self):
        short = os.path.join(self.tmp, "stack-short.mp4")
        subprocess.run([
            FFMPEG, "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=1",
            "-c:v", "libx264", short,
        ], check=True, capture_output=True)
        for seconds, layout in ((2, "horizontal"), (0.5, "vertical")):
            with self.subTest(seconds=seconds, layout=layout):
                primary = os.path.join(self.tmp, f"stack-primary-{seconds}.mp4")
                subprocess.run([
                    FFMPEG, "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=2",
                    "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={seconds}",
                    "-c:v", "libx264", "-c:a", "aac", primary,
                ], check=True, capture_output=True)
                res = self.invoke("video.composite.stack@1", "video", primary,
                                  {"second_video": short, "layout": layout})
                video = res["result"]["outputs"]["video"]["path"]
                frames = subprocess.check_output([FFMPEG, "-v", "error", "-i", video, "-an",
                                                  "-f", "rawvideo", "-pix_fmt", "gray", "-"])
                self.assertEqual(len(frames), 15 * 2 * 160 * 120)
                samples = subprocess.check_output([FFMPEG, "-v", "error", "-i", video, "-vn",
                                                   "-ar", "8000", "-ac", "1", "-f", "u8", "-"])
                self.assertAlmostEqual(len(samples) / 8000, 1, delta=0.08)
                self.assertGreater(max(samples[:2000]), 135)
                if seconds < 1:
                    self.assertLessEqual(max(samples[6000:]), 129)

    def test_stack_keeps_only_the_primary_clips_audio_tracks(self):
        dual = os.path.join(self.tmp, "stack-dual.mp4")
        silent = os.path.join(self.tmp, "stack-silent.mp4")
        subprocess.run([FFMPEG, "-i", self.video, "-map", "0:v", "-map", "0:a", "-map", "0:a", "-c", "copy", dual],
                       check=True, capture_output=True)
        subprocess.run([FFMPEG, "-i", self.video, "-an", "-c", "copy", "-t", "1", silent],
                       check=True, capture_output=True)
        result = self.invoke("video.composite.stack@1", "video", dual, {"second_video": silent})
        video = result["result"]["outputs"]["video"]["path"]
        for track in ("0:a:0", "0:a:1"):
            samples = subprocess.check_output([FFMPEG, "-v", "error", "-i", video, "-map", track,
                                               "-ar", "8000", "-ac", "1", "-f", "u8", "-"])
            self.assertAlmostEqual(len(samples) / 8000, 1, delta=0.08)
        result = self.invoke("video.composite.stack@1", "video", silent, {"second_video": dual})
        self.assertFalse(result["result"]["outputs"]["video"]["props"]["has_audio"])

    def test_crossfade_cannot_exceed_a_clip(self):
        bad = self.invoke("audio.edit.concat@1", "audio", self.audio, {"crossfade": 3})
        self.assertIn("crossfade", bad["error"]["message"])
        good = self.invoke("audio.edit.concat@1", "audio", self.audio, {"crossfade": 0.5})
        self.assertAlmostEqual(good["result"]["outputs"]["audio"]["props"]["duration"], 3.5, delta=0.02)

    def test_crossfade_uses_decoded_samples(self):
        clip = os.path.join(self.tmp, "short.wav")
        with wave.open(clip, "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", ""))
            f.writeframes(bytes(5952 * 2))
        for seconds, overlap in ((0.122, 5856), (0.124, 5952), (0.0001, 5)):
            with self.subTest(seconds=seconds):
                result = self.invoke("audio.edit.concat@1", "audio", clip, {"crossfade": seconds})
                self.assertIn("result", result)
                with wave.open(result["result"]["outputs"]["audio"]["path"]) as f:
                    self.assertEqual(f.getnframes(), 2 * 5952 - overlap)

    def test_crossfade_rejects_a_shorter_second_clip(self):
        clip = os.path.join(self.tmp, "second.wav")
        with wave.open(clip, "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", ""))
            f.writeframes(bytes(6192 * 2))
        bad = self.invoke("audio.edit.concat@1", "audio", self.audio, {"crossfade": 0.13, "extra_audio": clip})
        self.assertIn("error", bad)
        self.assertIn("crossfade", bad["error"]["message"])

    def color_clip(self, name, color, seconds=2, size="160x120", rate=15, tone=None, tone_seconds=None):
        path = os.path.join(self.tmp, 'crossfade-' + name)
        if os.path.isfile(path):
            return path
        sound = ["-f", "lavfi", "-i", f"sine=frequency={tone}:sample_rate=16000:duration={tone_seconds or seconds}",
                 "-c:a", "aac"] if tone else []
        subprocess.run([FFMPEG, "-v", "error", "-y",
                        "-f", "lavfi", "-i", f"color={color}:size={size}:rate={rate}:duration={seconds}",
                        *sound, "-c:v", "libx264", "-pix_fmt", "yuv420p", path], check=True, capture_output=True)
        return path

    def join(self, first, *others, **settings):
        res = self.invoke("video.transition.crossfade@1", "video", first,
                          {"extra_videos": ",".join(others), **settings})
        self.assertNotIn("error", res)
        return res["result"]["outputs"]["video"]

    def pixels(self, path, seconds, *points):
        """The colours at some points of a 160x120 frame."""
        frame = subprocess.check_output([FFMPEG, "-v", "error", "-ss", str(seconds), "-i", path, "-frames:v", "1",
                                         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        return [tuple(frame[(y * 160 + x) * 3:][:3]) for x, y in points]

    def transition_pixel(self, path, seconds, x=80, y=60):
        return self.pixels(path, seconds, (x, y))[0]

    def loudness(self, path, start, end):
        samples = subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-vn", "-f", "u8",
                                           "-ar", "8000", "-ac", "1", "-"])
        return max(abs(n - 128) for n in samples[int(start * 8000):int(end * 8000)])

    def assertColor(self, pixel, wanted):
        for got, want in zip(pixel, wanted):
            self.assertAlmostEqual(got, want, delta=30, msg=f"{pixel} is not {wanted}")

    def test_video_crossfade_rejects_an_audio_only_clip(self):
        res = self.invoke("video.transition.crossfade@1", "video", self.video,
                          {"extra_videos": self.audio, "duration": 0.5})
        self.assertIn("clip 2", res["error"]["message"])
        self.assertIn("video", res["error"]["data"]["fix"])

    def test_video_crossfade_keeps_the_rear_channel_after_a_silent_clip(self):
        silent = self.color_clip("silent.mp4", "red")
        quad = os.path.join(self.tmp, "crossfade-quad.mkv")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=blue:s=160x120:r=15:d=2",
                        "-f", "lavfi", "-i", "aevalsrc=0|0|0|0.4*sin(2*PI*900*t):s=44100:d=2:c=quad",
                        "-c:v", "libx264", "-c:a", "flac", quad], check=True, capture_output=True)
        path = self.join(silent, quad)["path"]
        facts = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True).stderr
        self.assertIn("44100 Hz, quad,", facts)
        rear = subprocess.check_output([FFMPEG, "-v", "error", "-sseof", "-0.3", "-i", path,
                                        "-af", "pan=mono|c0=c3", "-f", "u8", "-"])
        self.assertGreater(max(rear) - min(rear), 30)

    def test_video_crossfade_blends_the_overlap(self):
        red, blue = self.color_clip("red.mp4", "red"), self.color_clip("blue.mp4", "blue")
        video = self.join(red, blue, duration=1)
        self.assertAlmostEqual(video["props"]["duration"], 3, delta=0.05)
        self.assertFalse(video["props"]["has_audio"])
        self.assertColor(self.transition_pixel(video["path"], 0.8), (255, 0, 0))
        self.assertColor(self.transition_pixel(video["path"], 1.5), (128, 0, 128))
        self.assertColor(self.transition_pixel(video["path"], 2.2), (0, 0, 255))

    def test_video_crossfade_joins_every_clip_in_order(self):
        clips = [self.color_clip(f"{c}.mp4", c) for c in ("red", "lime", "blue")]
        video = self.join(*clips, duration=0.4)     # 6 whole frames
        self.assertAlmostEqual(video["props"]["duration"], 5.2, delta=0.05)
        for seconds, color in ((1, (255, 0, 0)), (2.5, (0, 255, 0)), (4, (0, 0, 255))):
            self.assertColor(self.transition_pixel(video["path"], seconds), color)

    def test_video_crossfade_stays_smooth_after_a_mostly_still_recording(self):
        clips = [os.path.join(self.tmp, name) for name in ("screen.mp4", "moving.mp4")]
        kept = ["-vf", "select='lt(n,30)+not(mod(n,20))'", "-fps_mode", "vfr"]      # 60 fps with most frames unwritten
        for clip, look in zip(clips, (kept, [])):
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=60:duration=2",
                            *look, "-pix_fmt", "yuv420p", clip], check=True, capture_output=True)
        path = self.join(*clips, duration=0.5)["path"]
        about = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True).stderr
        self.assertRegex(about, r"\b60 fps")

    def test_video_crossfade_transitions_move_the_way_they_say(self):
        red, blue = self.color_clip("red.mp4", "red"), self.color_clip("blue.mp4", "blue")
        left, right, top, bottom = (10, 60), (150, 60), (80, 10), (80, 110)
        for transition, new, old in (("wipe-left", right, left), ("wipe-right", left, right),
                                     ("wipe-up", bottom, top), ("wipe-down", top, bottom),
                                     ("slide-left", right, left), ("slide-right", left, right),
                                     ("slide-up", bottom, top), ("slide-down", top, bottom)):
            with self.subTest(transition=transition):
                path = self.join(red, blue, transition=transition)["path"]
                arrived, leaving = self.pixels(path, 1.5, new, old)
                self.assertColor(arrived, (0, 0, 255))
                self.assertColor(leaving, (255, 0, 0))

    def test_video_crossfade_through_a_colour(self):
        red, blue = self.color_clip("red.mp4", "red"), self.color_clip("blue.mp4", "blue")
        for transition, color in (("fade-through-black", (0, 0, 0)), ("fade-through-white", (255, 255, 255))):
            with self.subTest(transition=transition):
                self.assertColor(self.transition_pixel(self.join(red, blue, transition=transition)["path"], 1.2), color)

    def test_video_crossfade_dissolves_pixel_by_pixel(self):
        red, blue = self.color_clip("red.mp4", "red"), self.color_clip("blue.mp4", "blue")
        path = self.join(red, blue, transition="dissolve")["path"]
        frame = subprocess.check_output([FFMPEG, "-v", "error", "-ss", "1.5", "-i", path, "-frames:v", "1",
                                         "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        self.assertGreater(max(frame) - min(frame), 30)

    def test_video_crossfade_fits_clips_of_another_size_and_frame_rate(self):
        red = self.color_clip("red.mp4", "red")
        tall = self.color_clip("tall.mp4", "blue", size="90x160", rate=30)
        video = self.join(red, tall)
        self.assertEqual((video["props"]["width"], video["props"]["height"]), (160, 120))
        self.assertAlmostEqual(video["props"]["duration"], 3, delta=0.05)
        self.assertColor(self.transition_pixel(video["path"], 2.5), (0, 0, 255))
        self.assertColor(self.transition_pixel(video["path"], 2.5, x=5), (0, 0, 0))

    def test_video_crossfade_keeps_sound_with_its_own_clip(self):
        silent = self.color_clip("red.mp4", "red")
        loud = self.color_clip("loud.mp4", "blue", tone=440)
        brief = self.color_clip("brief.mp4", "lime", tone=440, tone_seconds=0.5)
        first = self.join(silent, loud)["path"]
        self.assertLess(self.loudness(first, 0, 0.9), 3)
        self.assertGreater(self.loudness(first, 2.1, 2.9), 8)
        last = self.join(loud, silent)["path"]
        self.assertGreater(self.loudness(last, 0.1, 0.9), 8)
        self.assertLess(self.loudness(last, 2.1, 2.9), 3)
        late = self.join(brief, loud)["path"]
        self.assertLess(self.loudness(late, 0.7, 0.95), 3)
        self.assertGreater(self.loudness(late, 2.1, 2.9), 8)

    def test_video_crossfade_needs_clips_long_enough_to_overlap(self):
        long, short = self.color_clip("red.mp4", "red"), self.color_clip("short.mp4", "blue", seconds=0.8)
        for clips, duration in (((long, short), 1), ((short, long), 1), ((long, short, long), 0.5)):
            with self.subTest(clips=clips):
                res = self.invoke("video.transition.crossfade@1", "video", clips[0],
                                  {"extra_videos": ",".join(clips[1:]), "duration": duration})
                self.assertIn("too short", res["error"]["message"])
                self.assertIn("duration", res["error"]["data"]["fix"])

    def test_titles_and_late_subtitle_cues_render_literal_text(self):
        blank = os.path.join(self.tmp, "black.mp4")
        subprocess.run([FFMPEG, "-f", "lavfi", "-i", "color=black:s=160x120:d=2", blank],
                       check=True, capture_output=True)
        text = "It's: 100%"
        subtitles = os.path.join(self.tmp, "late.srt")
        with open(subtitles, "w", encoding="utf-8") as f:
            for i in range(80):
                f.write(f"{i+1}\n00:00:00,000 --> 00:00:00,050\nEarly\n\n")
            f.write(f"81\n00:00:01,000 --> 00:00:01,950\n{text}\n")
        for cap, settings in (("video.composite.text-overlay@1", {"text": text}),
                              ("video.subtitle.burn-in@1", {"subtitles_path": subtitles})):
            with self.subTest(cap=cap):
                res = self.invoke(cap, "video", blank, settings)
                video = res["result"]["outputs"]["video"]["path"]
                pixels = subprocess.check_output([FFMPEG, "-v", "error", "-ss", "1.5", "-i", video,
                                                  "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
                self.assertGreater(max(pixels), 200)

    def captions(self, text, ext="srt"):
        """The words burnt into a video for this subtitle file, as [(start, end, words)]."""
        path = os.path.join(self.tmp, f"captions.{ext}")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import adapter; "
                "print(json.dumps([[s, e, ' '.join(w for w, _, _ in adapter._timed_words(s, e, t))] "
                "for s, e, t in adapter._parse_subtitles(sys.argv[2], keep_tags=True)]))")
        return json.loads(subprocess.check_output([sys.executable, "-X", "utf8", "-c", code, os.path.dirname(ADAPTER), path]))

    def test_captions_start_at_their_times_however_they_are_separated(self):
        first, second = "00:00:01,000 --> 00:00:02,000", "00:00:03,000 --> 00:00:04,000"
        want = [[1.0, 2.0, "Hello"], [3.0, 4.0, "World"]]
        for name, text in (
            ("blank line", f"1\n{first}\nHello\n\n2\n{second}\nWorld\n"),
            ("line of spaces", f"1\r\n{first}\r\nHello\r\n \r\n2\r\n{second}\r\nWorld\r\n"),
            ("nothing between", f"1\n{first}\nHello\n2\n{second}\nWorld\n"),
            ("no numbers", f"{first}\nHello\n{second}\nWorld"),
            ("header right above", f"WEBVTT\n{first}\nHello\n\n{second}\nWorld\n"),
            ("times in a note", f"WEBVTT\n\nNOTE was {first}\nold\n\n{first}\nHello\n\n{second} align:start\nWorld\n"),
            ("multiline note", f"WEBVTT\n\nNOTE\n{first}\nold\n\n{first}\nHello\n\n{second}\nWorld\n"),
        ):
            with self.subTest(name):
                self.assertEqual(self.captions(text), want)
        self.assertEqual(self.captions(f"1\n{first}\n1984\n\n2\n{second}\n2 + 2\n"),
                         [[1.0, 2.0, "1984"], [3.0, 4.0, "2 + 2"]])       # numbers that are the caption stay

        self.assertEqual(self.captions(f"{first}\n2026\n{second}\nWorld"), [[1.0, 2.0, "2026"], [3.0, 4.0, "World"]])

    def test_captions_lose_their_styling_but_not_their_words(self):
        for written, shown in (("{\\an8}Up <i>here</i>", "Up here"), ("I <3 you and 5 > 4", "I <3 you and 5 > 4"),
                               ("<v Bob><b>Hi</b> {all}", "Hi {all}"), ("Now <00:00:01.500><c>then</c>", "Now then")):
            with self.subTest(written):
                self.assertEqual(self.captions(f"1\n00:00:01,000 --> 00:00:02,000\n{written}\n"), [[1.0, 2.0, shown]])

    def test_a_broken_caption_time_is_named(self):
        path = os.path.join(self.tmp, "broken.srt")
        for timing in ("00:00:01,000 -->", "00:00:01,000 --> 00:broken"):
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"1\n{timing}\nHello\n")
            res = self.run_with("video.subtitle.burn-in@1", {"video": self.video, "subtitle": path})
            self.assertIn(f"could not read the caption times '{timing}'", res["error"]["message"])

    def test_ass_captions_can_be_burnt_in(self):
        blank, ass = os.path.join(self.tmp, "night.mp4"), os.path.join(self.tmp, "lines.ass")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=black:s=160x120:d=3", blank], check=True, capture_output=True)
        with open(ass, "w", encoding="utf-8") as f:
            f.write("[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize\n"
                    "Style: Default,Arial,20\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
                    "Effect, Text\nDialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\an8}Hello, you\n"
                    "Dialogue: 0,0:00:02.40,0:00:02.90,Default,,0,0,0,,{\\p1}m 0 0 l 10 10{\\p0}\n")
        res = self.run_with("video.subtitle.burn-in@1", {"video": blank, "subtitle": ass})
        video = res["result"]["outputs"]["video"]["path"]
        self.assertLess(max(map(max, self.frame(video, 0.4))), 60)
        self.assertGreater(max(map(max, self.frame(video, 1.5))), 200)
        self.assertLess(max(map(max, self.frame(video, 2.6))), 60)       # a drawing is not read out as letters

    def test_frames_of_another_shape_are_not_stretched(self):
        archive = os.path.join(self.tmp, "shapes.zip")
        with zipfile.ZipFile(archive, "w") as zf:
            for name, size in (("1.png", "120x60"), ("2.png", "60x120"), ("3.png", "120x60")):
                path = os.path.join(self.tmp, name)
                subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", f"color=white:s={size}", "-frames:v", "1", path],
                               check=True, capture_output=True)
                zf.write(path, name)
        video = self.invoke("video.frames.assemble@1", "frames", archive, {"fps": 1})["result"]["outputs"]["video"]
        self.assertEqual((video["props"]["width"], video["props"]["height"], video["props"]["duration"]), (120, 60, 3.0))
        for at, edge in ((0, 255), (1, 0), (2, 255)):       # the tall one stands in the middle, 30 wide
            row = self.frame(video["path"], at)[30 * 120:31 * 120]
            self.assertAlmostEqual(row[10][0], edge, delta=8)
            self.assertAlmostEqual(row[60][0], 255, delta=8)

    def test_text_overlay_refuses_characters_the_font_lacks(self):
        res = self.invoke("video.composite.text-overlay@1", "video", self.video, {"text": "Caf\u00e9\n\u00a35 \U000f0000"})
        self.assertIn("cannot draw these characters: '\\U000f0000'", res["error"]["message"])
        res = self.invoke("video.composite.text-overlay@1", "video", self.video, {"text": "Caf\u00e9\n\u00a35\u200d"})
        self.assertIn("result", res)

    def test_add_subtitle_track(self):
        srt = os.path.join(self.tmp, "track.srt")
        with open(srt, "w", encoding="utf-8") as f:
            f.write("1\n00:00:00,000 --> 00:00:01,000\nHello\n")
        for fmt, codec in (("mp4", "mov_text"), ("mkv", "subrip")):
            with self.subTest(fmt=fmt):
                res = self.run_with("video.subtitle.add-track@1", {"video": self.video, "subtitle": srt},
                                    {"language": "eng", "format": fmt})
                out = res["result"]["outputs"]["video"]["path"]
                info = subprocess.run([FFMPEG, "-hide_banner", "-i", out], capture_output=True, text=True).stderr
                self.assertRegex(info, rf"\(eng\).*Subtitle: {codec}")

    def test_add_subtitle_track_preserves_mkv_subtitles_and_fonts(self):
        source = os.path.join(self.tmp, "styled.mkv")
        files = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
        font = os.path.join(files, "Poppins-ExtraBold.ttf")
        subprocess.run([FFMPEG, "-i", self.video, "-i", self.srt, "-map", "0", "-map", "1:s",
                        "-c", "copy", "-c:s", "ass", "-metadata:s:s:0", "language=fra",
                        "-attach", font, "-metadata:s:t:0", "mimetype=application/x-truetype-font", source],
                       check=True, capture_output=True)

        res = self.run_with("video.subtitle.add-track@1", {"video": source, "subtitle": self.srt},
                            {"language": "eng", "format": "mkv"})
        out = res["result"]["outputs"]["video"]["path"]
        info = subprocess.run([FFMPEG, "-hide_banner", "-i", out], capture_output=True, text=True).stderr
        self.assertRegex(info, r"\(eng\).*Subtitle: subrip")
        self.assertRegex(info, r"\(fra\).*Subtitle: ass")
        self.assertIn("Attachment: ttf", info)
        self.assertIn("Poppins-ExtraBold.ttf", info)

    def run_with(self, cap, inputs, settings=None):
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {port: {"path": path} for port, path in inputs.items()}}})[0]

    def repair(self, first, second, **settings):
        reply = self.run_with("video.timeline.replace-range@1", {"video": first, "replacement": second}, settings)
        self.assertIn("result", reply, reply)
        return reply["result"]["outputs"]["video"]["path"]

    def white_frames(self, path):
        pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-vf", "scale=1:1",
                                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        return [i for i, value in enumerate(pixels) if value > 128], len(pixels)

    def presentation_times(self, path):
        result = subprocess.run([FFMPEG, "-nostats", "-i", path, "-map", "0:V:0", "-vf", "showinfo=checksum=0",
                                 "-fps_mode:v", "passthrough", "-f", "null", "-"], check=True, capture_output=True)
        return re.findall(rb"pts_time:(\S+)", result.stderr)

    def test_repair_preserves_fractional_source_cadence(self):
        base = self.make_edit_clip("base", "color=black:s=96x54:r=30000/1001:d=1")
        patch = self.make_edit_clip("patch", "color=white:s=64x64:r=10:d=1")
        output = self.repair(base, patch, start=0.1001, end=0.3003)
        self.assertEqual(self.white_frames(output), (list(range(3, 9)), 30))

    def test_repair_starts_at_first_selected_picture(self):
        base = self.make_edit_clip("base", "color=black:s=96x54:r=5:d=2")
        patch = self.make_edit_clip("patch", "color=white:s=64x64:r=25:d=0.04")
        output = self.repair(base, patch, start=0.01, end=0.5, short="reveal")
        self.assertEqual(self.white_frames(output), ([1], 10))

    def test_repair_exact_boundaries_and_original_audio(self):
        base = self.make_edit_clip("base", "color=black:s=96x54:r=10:d=2", audio="sine=f=440:d=2")
        patch = self.make_edit_clip("patch", "color=white:s=64x64:r=7:d=3", audio="sine=f=880:d=3")
        output = self.repair(base, patch, start=0.4, end=1.2)
        self.assertEqual(self.white_frames(output), (list(range(4, 12)), 20))

        def packets(path):
            return subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-map", "0:a:0",
                                            "-c:a", "copy", "-f", "adts", "-"])
        self.assertTrue(packets(base))
        self.assertEqual(packets(output), packets(base))

    def test_repair_short_take_either_holds_or_reveals_original(self):
        base = self.make_edit_clip("base", "color=black:s=96x54:r=10:d=2")
        patch = self.make_edit_clip("patch", "color=white:s=64x64:r=10:d=0.3", audio="sine=d=1")
        for mode, stop in (("hold", 10), ("reveal", 5)):
            with self.subTest(mode=mode):
                output = self.repair(base, patch, start=0.2, end=1.0, short=mode)
                self.assertEqual(self.white_frames(output), (list(range(2, stop)), 20))
                info = subprocess.run([FFMPEG, "-i", output], capture_output=True)
                self.assertNotIn(b"Audio:", info.stderr)

    def test_repair_contain_pads_instead_of_stretching(self):
        base = self.make_edit_clip("base", "color=red:s=96x54:r=10:d=1")
        patch = self.make_edit_clip("patch", "color=white:s=64x64:r=10:d=2")
        path = self.repair(base, patch, start=0, end=2, fit="contain")
        frame = self.frame(path, 0)
        self.assertEqual(len(frame), 96 * 54)
        self.assertLess(max(frame[0]), 20)
        self.assertGreater(min(frame[48]), 230)
        self.assertEqual(self.white_frames(path)[1], 10)

    def test_repair_rejects_empty_interval_even_if_sound_continues(self):
        base = self.make_edit_clip("short", "color=black:s=64x64:r=10:d=1", audio="sine=d=2")
        for start, end, reason in ((1, 0, "invalid"), (1.2, 1.8, "empty"), (0.01, 0.02, "empty")):
            reply = self.run_with("video.timeline.replace-range@1", {"video": base, "replacement": self.video},
                                  {"start": start, "end": end})
            self.assertEqual(reply["error"]["data"]["code"], f"video.{reason}-range")

    def test_repair_preserves_irregular_frame_timing(self):
        base = os.path.join(self.tmp, "gap.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=10:d=1",
                        "-vf", "setpts='PTS+if(gte(N,4),3,0)'", "-fps_mode", "vfr", "-c:v", "libx264", base],
                       check=True, capture_output=True)
        patch = self.make_edit_clip("patch", "color=white:s=64x64:r=12:d=1")
        output = self.repair(base, patch, start=0.45, end=0.9)
        self.assertEqual(self.white_frames(output), ([4, 5], 10))
        self.assertEqual(self.presentation_times(output), self.presentation_times(base))

    def test_picture_edits_preserve_submillisecond_spacing(self):
        source = os.path.join(self.tmp, "closely-spaced-frames.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=30:d=1",
                        "-vf", "settb=1/16000,setpts='if(eq(N,1),8,PTS)'", "-enc_time_base:v", "filter",
                        "-fps_mode:v", "passthrough", "-c:v", "libx264", "-bf", "0", source],
                       check=True, capture_output=True)
        stamps = self.presentation_times(source)
        self.assertEqual(stamps[:2], [b"0", b"0.0005"])
        patch = self.make_edit_clip("bright-patch", "color=white:s=64x64:r=30:d=1")
        repaired = self.repair(source, patch, start=0.0005, end=0.002)
        self.assertEqual(self.presentation_times(repaired), stamps)
        self.assertEqual(self.white_frames(repaired), ([1], len(stamps)))

        reply = self.invoke("video.color.spotlight@1", "video", source, {"start": 0.0005, "end": 0.002, "strength": 1})
        self.assertIn("result", reply, reply)
        spotlight = reply["result"]["outputs"]["video"]["path"]
        self.assertEqual(self.presentation_times(spotlight), stamps)
        center = subprocess.check_output([FFMPEG, "-v", "error", "-i", spotlight, "-vf", "crop=2:2:32:32,scale=1:1",
                                          "-fps_mode:v", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"])
        self.assertEqual([i for i, value in enumerate(center) if value > 128], [1])

    def frame(self, video, at):
        """One frame as (r, g, b) values."""
        raw = subprocess.check_output([FFMPEG, "-v", "error", "-ss", str(at), "-i", video, "-frames:v", "1",
                                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        return list(zip(raw[0::3], raw[1::3], raw[2::3]))

    def test_the_word_being_said_lights_up(self):
        blank, vtt = os.path.join(self.tmp, "dark.mp4"), os.path.join(self.tmp, "words.vtt")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "color=black:s=640x360:d=3", blank], check=True, capture_output=True)
        with open(vtt, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n00:00:00.500 --> 00:00:02.500\nRed &amp; <00:00:01.500>{blue}\n")
        res = self.run_with("video.subtitle.burn-in@1", {"video": blank, "subtitle": vtt},
                            {"style": "highlight", "font_size": 60, "highlight_color": "#FF0000"})
        video = res["result"]["outputs"]["video"]["path"]
        self.assertLess(max(max(p) for p in self.frame(video, 0.2)), 40)            # before the words: nothing
        halves = []
        for at in (1.0, 2.0):
            lit = [i % 640 for i, (r, g, b) in enumerate(self.frame(video, at)) if r > 180 and g < 70 and b < 70]
            self.assertTrue(lit)
            halves.append(sum(lit) / len(lit))
        self.assertLess(halves[0], halves[1])                                       # the colour moves along the line
        self.assertLess(max(max(p) for p in self.frame(video, 2.8)), 40)

    def test_no_speech_leaves_the_video_alone(self):
        empty = os.path.join(self.tmp, "empty.vtt")
        with open(empty, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n")
        res = self.run_with("video.subtitle.burn-in@1", {"video": self.video, "subtitle": empty})
        self.assertAlmostEqual(res["result"]["outputs"]["video"]["props"]["duration"], 2, delta=0.1)

    def test_following_needs_to_know_where_the_faces_are(self):
        for given in ({}, {"faces": self.srt}):
            error = self.run_with("video.transform.reframe@1", {"video": self.video, **given}, {"mode": "follow"})
            self.assertEqual(error["error"]["data"]["code"], "video.no-faces-given")

    def test_following_points_the_crop_at_the_face_shot_by_shot(self):
        """Left, then right, then nobody: a white square stands in for the face."""
        clip, faces = os.path.join(self.tmp, "cuts.mp4"), os.path.join(self.tmp, "faces.json")
        shot = "color={}:s=320x180:r=10:d=1,drawbox=x={}:y=80:w=20:h=20:c=white:t=fill"
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", shot.format("red", 40), "-f", "lavfi", "-i",
                        shot.format("blue", 260), "-f", "lavfi", "-i", "color=green:s=320x180:r=10:d=1",
                        "-filter_complex", "concat=n=3", "-pix_fmt", "yuv420p", clip], check=True, capture_output=True)
        with open(faces, "w", encoding="utf-8") as f:
            json.dump({"width": 320, "height": 180, "duration": 3.0, "faces": [
                {"boxes": [[n / 10, 40 / 320, 80 / 180, 20 / 320, 20 / 180] for n in range(10)]},
                {"boxes": [[1 + n / 10, 260 / 320, 80 / 180, 20 / 320, 20 / 180] for n in range(10)]}]}, f)
        out = self.run_with("video.transform.reframe@1", {"video": clip, "faces": faces},
                            {"mode": "follow", "width": 180})["result"]["outputs"]["video"]["path"]
        raw = subprocess.run([FFMPEG, "-i", out, "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True,
                             capture_output=True).stdout
        frame = 180 * 320
        self.assertEqual(len(raw), 30 * frame)
        for n in list(range(20)):                                             # every frame, cuts included
            row = raw[n * frame + 160 * 180:n * frame + 161 * 180]
            lit = [x for x, v in enumerate(row) if v > 200]
            self.assertAlmostEqual((lit[0] + lit[-1]) / 2, 89, delta=4, msg=f"frame {n}")
        self.assertLess(max(raw[25 * frame:26 * frame]), 200)                 # nobody there: whole picture

    def test_a_silent_clip_gets_a_useful_answer(self):
        silent = os.path.join(self.tmp, "silent.mp4")
        subprocess.run([FFMPEG, "-y", "-i", self.video, "-an", "-c", "copy", silent], check=True, capture_output=True)
        error = self.run_with("video.audio.extract@1", {"video": silent})["error"]["data"]
        self.assertEqual(error["code"], "video.no-sound")
        self.assertIn("vertical-reel", error["fix"])

    def test_new_sound_never_changes_the_length_of_the_picture(self):
        res = self.run_with("video.audio.replace@1", {"video": self.video, "audio": self.audio})
        self.assertAlmostEqual(res["result"]["outputs"]["video"]["props"]["duration"], 2, delta=0.1)
        self.assertTrue(res["result"]["outputs"]["video"]["props"]["has_audio"])

    def test_audiogram_has_the_asked_shape_with_and_without_a_cover(self):
        cover = os.path.join(self.tmp, "cover.png")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "testsrc2=s=300x200", "-frames:v", "1", cover], check=True, capture_output=True)
        for inputs in ({"audio": self.audio}, {"audio": self.audio, "cover": cover}):
            props = self.run_with("video.generate.audiogram@1", inputs, {"aspect": "4:5", "width": 400})["result"]["outputs"]["video"]["props"]
            self.assertEqual((props["width"], props["height"], props["has_audio"]), (400, 500, True))
            self.assertAlmostEqual(props["duration"], 2, delta=0.1)

    def test_an_audiogram_is_the_same_file_every_time(self):
        made = []
        for _ in range(2):
            path = self.run_with("video.generate.audiogram@1", {"audio": self.audio})["result"]["outputs"]["video"]["path"]
            with open(path, "rb") as f:
                made.append(f.read())
        self.assertEqual(made[0], made[1])

    def test_social_check_says_what_fails_and_how_to_fix_it(self):
        res = self.run_with("video.analyze.social-ready@1", {"video": self.video})
        with open(res["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertFalse(report["ready"])
        problems = {p["check"]: p for p in report["platforms"]["youtube-shorts"]["problems"]}
        self.assertIn("reframe", problems["max_aspect"]["fix"])
        self.assertIn("min_seconds", [p["check"] for p in report["platforms"]["instagram-reels"]["problems"]])
        self.assertIn("min_side", [p["check"] for p in report["platforms"]["tiktok"]["problems"]])
        stopped = self.run_with("video.analyze.social-ready@1", {"video": self.video}, {"platform": "tiktok", "on_fail": "stop"})
        self.assertEqual(stopped["error"]["data"]["code"], "video.not-ready")
        good = os.path.join(self.tmp, "good.mp4")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "testsrc2=s=720x1280:r=30:d=4", "-f", "lavfi", "-i", "sine=d=4:r=48000",
                        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", good],
                       check=True, capture_output=True)
        fine = self.run_with("video.analyze.social-ready@1", {"video": good}, {"on_fail": "stop"})
        self.assertTrue(fine["result"]["outputs"]["report"]["props"]["ready"])

    def test_phone_clips_keep_their_shape_and_colour(self):
        upright, hdr = os.path.join(self.tmp, "upright.mp4"), os.path.join(self.tmp, "hdr.mp4")
        subprocess.run([FFMPEG, "-y", "-display_rotation", "90", "-i", self.video, "-c", "copy", upright], check=True, capture_output=True)
        res = self.run_with("video.subtitle.burn-in@1", {"video": upright}, {"text": "Hi"})
        props = res["result"]["outputs"]["video"]["props"]
        self.assertEqual((props["width"], props["height"]), (120, 160))
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p10le",
                        "-color_trc", "arib-std-b67", "-color_primaries", "bt2020", "-colorspace", "bt2020nc",
                        "-vf", "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc", hdr],
                       check=True, capture_output=True)
        out = self.run_with("video.transform.reframe@1", {"video": hdr}, {"mode": "blur"})["result"]["outputs"]["video"]["path"]
        facts = subprocess.run([FFMPEG, "-i", out], capture_output=True, text=True).stderr
        self.assertIn("yuv420p", facts)
        self.assertNotIn("arib-std-b67", facts)

    def make(self, name, source, *options):
        path = os.path.join(self.tmp, name)
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", source, *options, path], check=True, capture_output=True)
        return path

    def wide_clip(self, name="wide.mp4", size="180x144", aspect="64/45", box="70:100"):
        """A white square in the middle of a black picture, as a DV or DVD file stores it: squeezed."""
        w, h = box.split(":")
        return self.make(name, f"color=black:s={size}:r=10:d=1.5",
                         "-vf", f"drawbox=x=(iw-{w})/2:y=(ih-{h})/2:w={w}:h={h}:c=white:t=fill,setsar={aspect}",
                         "-pix_fmt", "yuv420p")

    def white_box(self, path, left=0, width=None, at="0.5", *, top=0, height=None):
        """The width and height of the white area in part of one frame. The file must have square pixels."""
        facts = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
        self.assertRegex(facts, r"SAR 1:1\b")
        found = subprocess.run([FFMPEG, "-hide_banner", "-ss", at, "-i", path, "-frames:v", "1", "-vf",
                                f"crop={width or 'iw'}:{height or 'ih'}:{left}:{top},format=gray,bbox=min_val=128", "-f", "null", "-"],
                               capture_output=True, text=True).stderr
        return tuple(int(v) for v in re.search(r" w:(\d+) h:(\d+)", found).groups())

    def assertSquare(self, box):
        self.assertGreater(box[1], 20)
        self.assertAlmostEqual(box[0] / box[1], 1, delta=0.05)

    def test_joined_clips_keep_the_shape_of_non_square_pixels(self):
        wide = self.wide_clip()
        plain = self.wide_clip("plain.mp4", "256x144", "1", "100:100")
        for cap, settings in (("video.timeline.concat@1", {}), ("video.transition.crossfade@1", {"duration": 0.2})):
            for first, second in ((wide, plain), (plain, wide)):
                with self.subTest(cap=cap, first=os.path.basename(first)):
                    res = self.invoke(cap, "video", first, {**settings, "extra_videos": second})
                    out = res["result"]["outputs"]["video"]
                    self.assertEqual((out["props"]["width"], out["props"]["height"]), (256, 144))
                    self.assertSquare(self.white_box(out["path"]))
                    self.assertSquare(self.white_box(out["path"], at="2.2"))

    def test_stacked_clips_keep_the_shape_of_non_square_pixels(self):
        wide = self.wide_clip()
        plain = self.wide_clip("plain.mp4", "256x144", "1", "100:100")
        for first, second in ((wide, plain), (plain, wide)):
            with self.subTest(first=os.path.basename(first)):
                res = self.invoke("video.composite.stack@1", "video", first, {"second_video": second})
                out = res["result"]["outputs"]["video"]
                self.assertEqual((out["props"]["width"], out["props"]["height"]), (512, 144))
                self.assertSquare(self.white_box(out["path"], 0, 256))
                self.assertSquare(self.white_box(out["path"], 256, 256))

    def test_stack_fits_different_display_aspects_in_the_first_clips_cells(self):
        wide = self.wide_clip()  # 180x144 stored, 256x144 displayed
        plain = self.wide_clip("plain.mp4", "180x144", "1", "100:100")
        for first, second, width in ((wide, plain, 256), (plain, wide, 180)):
            for layout in ("horizontal", "vertical"):
                with self.subTest(first=os.path.basename(first), layout=layout):
                    settings = {"second_video": second, "layout": layout}
                    res = self.invoke("video.composite.stack@1", "video", first, settings)
                    out = res["result"]["outputs"]["video"]
                    dx, dy = (width, 0) if layout == "horizontal" else (0, 144)
                    self.assertEqual((out["props"]["width"], out["props"]["height"]), (width + dx, 144 + dy))
                    self.assertSquare(self.white_box(out["path"], width=width, height=144))
                    box = self.white_box(out["path"], left=dx, top=dy, width=width, height=144)
                    self.assertSquare(box)
                    self.assertAlmostEqual(box[1], 70 if second == wide else 100, delta=2)

    def test_reframed_clips_keep_the_shape_of_non_square_pixels(self):
        wide = self.wide_clip()
        for mode in ("crop", "pad", "blur"):
            with self.subTest(mode=mode):
                res = self.invoke("video.transform.reframe@1", "video", wide, {"mode": mode, "aspect": "16:9", "width": 256})
                self.assertSquare(self.white_box(res["result"]["outputs"]["video"]["path"]))
        faces = os.path.join(self.tmp, "wide-faces.json")
        with open(faces, "w", encoding="utf-8") as f:
            json.dump({"duration": 1.5, "faces": [{"boxes": [[n / 10, 0.4, 0.3, 0.2, 0.3] for n in range(15)]}]}, f)
        out = self.run_with("video.transform.reframe@1", {"video": wide, "faces": faces},
                            {"mode": "follow", "aspect": "1:1", "width": 144})["result"]["outputs"]["video"]["path"]
        self.assertSquare(self.white_box(out))

    def test_a_turned_clip_with_non_square_pixels_keeps_its_shape(self):
        stored = self.wide_clip()
        turned = os.path.join(self.tmp, "turned.mp4")
        subprocess.run([FFMPEG, "-y", "-display_rotation", "90", "-i", stored, "-c", "copy", turned],
                       check=True, capture_output=True)
        out = self.invoke("video.timeline.concat@1", "video", turned)["result"]["outputs"]["video"]
        self.assertGreater(out["props"]["height"], out["props"]["width"])
        self.assertSquare(self.white_box(out["path"]))

    def test_a_pixel_shape_that_is_only_rounding_changes_nothing(self):
        clip = self.wide_clip("almost.mp4", "160x120", "1279/1280", "60:60")
        out = self.invoke("video.timeline.concat@1", "video", clip)["result"]["outputs"]["video"]
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (160, 120))

    def pixel(self, path, x, y, decoder=()):
        """One (r, g, b, a) pixel of the first frame."""
        return tuple(subprocess.check_output([FFMPEG, "-v", "error", *decoder, "-i", path, "-vf",
                                              f"format=rgba,crop=1:1:{x}:{y}", "-frames:v", "1", "-f", "rawvideo", "-"]))

    def assertColour(self, pixel, expected):
        self.assertTrue(all(abs(a - b) <= 12 for a, b in zip(pixel, expected)), f"{pixel} is not {expected}")

    def test_hdr_clips_keep_their_colours_in_stills_and_beside_other_clips(self):
        hdr = self.make("hdr-red.mp4", "color=0xD07D4D:s=160x120:r=15:d=1,setparams=color_primaries=bt2020:"
                        "color_trc=arib-std-b67:colorspace=bt2020nc", "-c:v", "libx264", "-pix_fmt", "yuv420p10le")
        plain = self.make("plain.mp4", "color=black:s=160x120:r=15:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p")

        def output(cap, inp, settings=None):
            return next(iter(self.run_with(cap, {"video": inp}, settings)["result"]["outputs"].values()))["path"]

        want = self.pixel(output("video.transform.reframe@1", hdr), 80, 60)
        self.assertGreater(abs(want[1] - self.pixel(hdr, 80, 60)[1]), 40)  # the raw picture is visibly washed out
        for settings in ({"time": 0}, {"time": -1}):
            self.assertColour(self.pixel(output("video.frames.thumbnail@1", hdr, settings), 80, 60), want)
        for fmt in ("gif", "apng"):
            self.assertColour(self.pixel(output("video.format.to-animation@1", hdr, {"format": fmt}), 80, 60), want)
        self.assertColour(self.pixel(output("video.frames.contact-sheet@1", hdr), 80, 60), want)
        with zipfile.ZipFile(output("video.frames.extract@1", hdr)) as archive:
            frame = archive.extract("frame_0001.png", tempfile.mkdtemp(dir=self.tmp))
        self.assertColour(self.pixel(frame, 80, 60), want)
        self.assertColour(self.pixel(output("video.timeline.concat@1", hdr, {"extra_videos": plain}), 80, 60), want)
        self.assertColour(self.pixel(output("video.composite.stack@1", plain, {"second_video": hdr}), 240, 60), want)
        overlaid = output("video.composite.overlay@1", plain, {"overlay_path": hdr, "position": "center"})
        self.assertColour(self.pixel(overlaid, 80, 60), want)
        under = output("video.composite.overlay@1", hdr, {"overlay_path": plain, "position": "center"})
        self.assertColour(self.pixel(under, 10, 10), want)

    def test_transparent_webm_stays_transparent(self):
        plain = self.make("blue.mp4", "color=blue:s=160x120:r=15:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p")
        for codec in ("libvpx", "libvpx-vp9"):
            sticker = self.make(f"{codec}.webm", "color=red@0:s=80x80:r=15:d=1,format=rgba,"
                                "drawbox=20:20:40:40:lime@1:fill:replace=1", "-c:v", codec, "-pix_fmt", "yuva420p",
                                "-auto-alt-ref", "0")
            res = self.run_with("video.composite.overlay@1", {"video": plain},
                                {"overlay_path": sticker, "position": "center", "scale": 0.5})
            video = res["result"]["outputs"]["video"]["path"]
            self.assertColour(self.pixel(video, 44, 24), (0, 0, 255))
            self.assertColour(self.pixel(video, 80, 60), (0, 255, 0))
            for cap, settings, decoder in (("video.format.to-animation@1", {"width": 80}, ()),
                                           ("video.frames.thumbnail@1", {}, ()),
                                           ("video.format.convert@1", {"format": "webm"}, ("-c:v", "libvpx-vp9"))):
                made = next(iter(self.run_with(cap, {"video": sticker}, settings)["result"]["outputs"].values()))["path"]
                self.assertEqual([self.pixel(made, x, x, decoder)[3] for x in (4, 40)], [0, 255], (codec, cap))

    def test_a_longer_overlay_does_not_stretch_the_video(self):
        longer = self.make("longer.mp4", "testsrc2=s=160x120:r=15:d=5", "-c:v", "libx264", "-pix_fmt", "yuv420p")
        res = self.run_with("video.composite.overlay@1", {"video": self.video}, {"overlay_path": longer})
        self.assertAlmostEqual(res["result"]["outputs"]["video"]["props"]["duration"], 2, delta=0.1)

    def test_audio_analysis_and_processing(self):
        loud = self.invoke("audio.analyze.loudness@1", "audio", self.audio)
        self.assertIsInstance(loud["result"]["outputs"]["loudness"]["props"]["integrated_lufs"], float)
        quiet = os.path.join(self.tmp, "quiet.wav")
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "anullsrc", "-t", "1", quiet],
                       check=True, capture_output=True)
        quiet = self.invoke("audio.analyze.loudness@1", "audio", quiet)["result"]["outputs"]["loudness"]["props"]
        self.assertIsNone(quiet["integrated_lufs"])

        sil = self.invoke("audio.analyze.silence@1", "audio", self.audio, {"threshold_db": -40, "min_duration": 0.25})
        with open(sil["result"]["outputs"]["silences"]["path"], encoding="utf-8") as f:
            sdata = json.load(f)
        self.assertGreaterEqual(sdata["count"], 1)

        wf = self.invoke("audio.analyze.waveform@1", "audio", self.audio, {"width": 320, "height": 120, "color": "#7C5CFF"})
        self.assertEqual((wf["result"]["outputs"]["image"]["props"]["width"],
                          wf["result"]["outputs"]["image"]["props"]["height"]), (320, 120))

        mp3 = self.invoke("audio.format.convert@1", "audio", self.audio, {"format": "mp3", "bitrate": "128k"})
        self.assertEqual(mp3["result"]["outputs"]["audio"]["format"], "mp3")

        tone = self.invoke("audio.synthesize.tone@1", "spec", self.spec,
                           {"waveform": "sine", "frequency": 440, "duration": 0.5, "sample_rate": 16000})
        self.assertTrue(os.path.getsize(tone["result"]["outputs"]["audio"]["path"]) > 1000)

    def test_tone_rejects_out_of_range_spec_and_repeats_noise(self):
        spec = os.path.join(self.tmp, "noise.json")
        with open(spec, "w") as f:
            json.dump({"duration": 0.01}, f)
        bad = self.invoke("audio.synthesize.tone@1", "spec", spec)
        self.assertIn("duration", bad["error"]["message"])
        with open(spec, "w") as f:
            json.dump({"waveform": "pink", "duration": 0.1}, f)
        first, second = [self.invoke("audio.synthesize.tone@1", "spec", spec)["result"]["outputs"]["audio"]["path"]
                         for _ in range(2)]
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def clipping_report(self, frames, **settings):
        path = os.path.join(self.tmp, "peaks.wav")
        with wave.open(path, "wb") as stream:
            stream.setparams((len(frames[0]), 2, 8000, 0, "NONE", ""))
            samples = array.array("h", (v for frame in frames for v in frame))
            if sys.byteorder == "big":
                samples.byteswap()
            stream.writeframes(samples.tobytes())
        reply = self.invoke("audio.analyze.clipping@1", "audio", path, settings)
        self.assertIn("result", reply, reply)
        output = reply["result"]["outputs"]["report"]
        with open(output["path"], encoding="utf-8") as stream:
            report = json.load(stream)
        self.assertEqual(output["props"]["count"], report["count"])
        return report

    def test_clipping_at_digital_ceiling_handles_both_pcm_rails(self):
        frames = [(32767,)] * 4 + [(32766,)] * 5 + [(-32768,)] * 3
        report = self.clipping_report(frames, threshold_db=0)
        self.assertEqual([(e["start_sample"], e["samples"]) for e in report["events"]], [(0, 4), (9, 3)])
        self.assertEqual(report["channel_stats"][0]["samples"], 7)

    def test_clipping_distinguishes_adjacent_32_bit_codes(self):
        path = os.path.join(self.tmp, "rails.wav")
        with wave.open(path, "wb") as stream:
            stream.setparams((1, 4, 8000, 0, "NONE", ""))
            stream.writeframes(b"".join(v.to_bytes(4, "little", signed=True)
                                      for v in [2147483646] * 4 + [2147483647] * 4))
        reply = self.invoke("audio.analyze.clipping@1", "audio", path, {"threshold_db": 0})
        with open(reply["result"]["outputs"]["report"]["path"], encoding="utf-8") as stream:
            event, = json.load(stream)["events"]
        self.assertEqual((event["start_sample"], event["samples"]), (4, 4))

    def test_clipping_tracks_channels_across_buffers_and_at_eof(self):
        frames = [(0, 0)] * 8191 + [(32767, 0)] * 2 + [(32767, -32768)] * 3
        report = self.clipping_report(frames)
        self.assertEqual(report["count"], 2)
        self.assertFalse(report["truncated"])
        left, right = report["events"]
        self.assertEqual((left["channel"], left["start_sample"], left["samples"]), (1, 8191, 5))
        self.assertEqual((right["channel"], right["start_sample"], right["samples"]), (2, 8193, 3))
        self.assertEqual((left["polarity"], right["polarity"]), ("positive", "negative"))
        self.assertEqual([stats["longest_run"] for stats in report["channel_stats"]], [5, 3])
        self.assertEqual(right["start"], 8193 / 8000)
        self.assertEqual(right["end"], len(frames) / 8000)

    def test_clipping_rejects_short_peaks_and_sign_changes(self):
        frames = [(32767,), (-32768,), (32767,), (0,), (30000,), (30000,)]
        self.assertEqual(self.clipping_report(frames)["events"], [])
        report = self.clipping_report(frames, threshold_db=-1, min_samples=2)
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["events"][0]["start_sample"], 4)

    def test_clipping_bounds_the_report_but_counts_every_run(self):
        report = self.clipping_report([(32767,), (0,)] * 10001, min_samples=1)
        self.assertTrue(report["truncated"])
        self.assertEqual(report["channel_stats"][0],
                         {"channel": 1, "runs": 10001, "samples": 10001, "longest_run": 1})
        self.assertEqual(report["count"], 10001)
        self.assertEqual(len(report["events"]), 10000)

    def test_silence_removal_preserves_short_sounds(self):
        res = self.invoke("audio.edit.remove-silence@1", "audio", self.audio, {"min_duration": 1})
        self.assertAlmostEqual(res["result"]["outputs"]["audio"]["props"]["duration"], 2, delta=0.02)

    def test_scopes_luma_keeps_horizontal_position_and_channel_levels(self):
        import color_scopes as scopes
        pixels = bytes([0, 0, 0, 255, 255, 255, 255, 0, 0] * 2)
        red, green, blue, luma, chroma = scopes.distributions(pixels, 3)
        self.assertEqual(luma, {(0, 255): 2, (1, 0): 2, (2, 201): 2})
        self.assertEqual(red[2, 0], 2)
        self.assertEqual(green[2, 255], 2)
        self.assertEqual(blue[2, 255], 2)
        self.assertEqual(chroma[128, 127], 4)
        self.assertEqual(sum(chroma.values()), 6)

    def test_scopes_opposing_chroma_and_neutral_axis(self):
        import color_scopes as scopes
        for level in range(256):
            self.assertEqual(scopes.components(level, level, level), (level, 128, 128))
        self.assertEqual(scopes.components(255, 0, 0)[2], 255)
        self.assertEqual(scopes.components(0, 255, 255)[2], 0)
        self.assertEqual(scopes.components(0, 0, 255)[1], 255)
        self.assertEqual(scopes.components(255, 255, 0)[1], 0)

    def test_scopes_sample_portrait_frame_without_counting_padding(self):
        clip = self.make_edit_clip("levels", "color=black:s=64x128:r=10:d=1,"
                                   "drawbox=color=white:t=fill:enable='gte(t,0.5)'")
        for at, level in [(0, 0), (0.5, 255)]:
            reply = self.invoke("video.analyze.color-scopes@1", "video", clip, {"time": at})
            self.assertIn("result", reply, reply)
            image = reply["result"]["outputs"]["image"]
            self.assertEqual((image["props"]["width"], image["props"]["height"]), (1472, 800))
            pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", image["path"],
                                              "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            def sample(x, y):
                return pixels[(1472*y+x)*3]
            self.assertAlmostEqual(sample(256, 200), level, delta=3)
            self.assertGreater(max(sample(518, 92+y) for y in range(256) if abs(y-(255-level)) <= 3), 160)
            self.assertLess(sample(518, 92+level), 60)

    def test_scopes_time_past_picture_reports_a_fix(self):
        reply = self.invoke("video.analyze.color-scopes@1", "video", self.video, {"time": 30})
        self.assertEqual(reply["error"]["data"]["code"], "video.no-frame")

    def test_spectrogram_size_includes_legend(self):
        res = self.invoke("audio.analyze.spectrogram@1", "audio", self.audio, {"width": 320, "height": 120})
        props = res["result"]["outputs"]["image"]["props"]
        self.assertEqual((props["width"], props["height"]), (320, 120))

    def test_trim_rejects_reversed_times_but_zero_keeps_remainder(self):
        for cap, port, path in (("audio.edit.trim@1", "audio", self.audio), ("video.timeline.trim@1", "video", self.video)):
            bad = self.invoke(cap, port, path, {"start": 1, "end": 0.5})
            self.assertIn("end", bad["error"]["message"])
            good = self.invoke(cap, port, path, {"start": 1, "end": 0})
            self.assertAlmostEqual(good["result"]["outputs"][port]["props"]["duration"], 1, delta=0.1)

    def test_normalize_keeps_the_input_sample_rate(self):
        res = self.invoke("audio.master.normalize@1", "audio", self.audio)
        self.assertEqual(res["result"]["outputs"]["audio"]["props"]["sample_rate"], 16000)

    def test_extra_clips_may_have_commas_in_their_names(self):
        folder = os.path.join(self.tmp, "Rome, Italy")
        os.mkdir(folder)
        for capability, port, setting, source in (
            ("video.timeline.concat@1", "video", "extra_videos", self.video),
            ("video.transition.crossfade@1", "video", "extra_videos", self.video),
            ("audio.edit.concat@1", "audio", "extra_audio", self.audio),
            ("audio.mix.tracks@1", "audio", "extra_audio", self.audio),
        ):
            with self.subTest(capability=capability):
                ext = os.path.splitext(source)[1]
                clips = [shutil.copy(source, os.path.join(folder, name + ext)) for name in ("one", "two, three")]
                self.assertIn("result", self.invoke(capability, port, source, {setting: ", ".join(clips)}))

    def test_layered_audio_offset_delays_all_surround_channels(self):
        bed = os.path.join(self.tmp, "surround-bed.wav")
        layer = os.path.join(self.tmp, "surround-layer.wav")
        for source, path in (
            ("anullsrc=r=48000:cl=5.1:d=1.5", bed),
            ("aevalsrc=0.25*sin(2*PI*440*t)|0|0.25*sin(2*PI*440*t)|0|0|0:s=48000:d=0.25:c=5.1", layer),
        ):
            subprocess.run([FFMPEG, "-f", "lavfi", "-i", source, "-c:a", "pcm_s16le", path],
                           check=True, capture_output=True)
        result = self.invoke("audio.mix.tracks@1", "audio", bed,
                             {"extra_audio": layer, "offset_sec": 0.5, "mix_volume": 1})
        out = result["result"]["outputs"]["audio"]["path"]
        for channel in ("FL", "FC"):
            with self.subTest(channel=channel):
                samples = subprocess.check_output([
                    FFMPEG, "-v", "error", "-i", out, "-af", f"pan=mono|c0={channel}",
                    "-ar", "8000", "-f", "u8", "-",
                ])
                self.assertEqual(set(samples[:3900]), {128})
                self.assertGreater(max(samples[4100:5900]), 150)

    def recording(self, name, source, codec):
        path = os.path.join(self.tmp, name)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='{source}':s=48000:d=1",
                        "-c:a", codec, path], check=True, capture_output=True)
        return path

    def stored(self, path):
        """How a file stores its samples, and the samples themselves."""
        text = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
        samples = array.array("d", subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-f", "f64le", "-"]))
        return re.search(r"Audio: (\w+)", text).group(1), samples

    def test_every_audio_edit_keeps_the_stored_precision(self):
        extra = {"audio.edit.concat": {"crossfade": 0.1}, "audio.edit.trim": {"start": 0, "end": 0.5},
                 "audio.format.convert": {"format": "wav"}, "audio.mix.volume": {"pan": 0.2}}
        names = ["audio.edit.concat", "audio.edit.fade", "audio.edit.pitch-shift", "audio.edit.remove-silence",
                 "audio.edit.tempo", "audio.edit.trim", "audio.effects.distort", "audio.effects.echo",
                 "audio.effects.modulate", "audio.effects.reverb", "audio.format.channels", "audio.format.convert",
                 "audio.format.resample", "audio.master.compress", "audio.master.eq", "audio.master.limit",
                 "audio.master.normalize", "audio.mix.tracks", "audio.mix.volume", "audio.restore.declick",
                 "audio.restore.dehum", "audio.restore.denoise"]
        for codec in ("pcm_s16le", "pcm_s24le", "pcm_f32le"):
            source = self.recording(f"stored-{codec}.wav", "0.2*sin(2*PI*440*t)", codec)
            # one adapter for all of them: starting it again for each would take most of the time
            results = self.call(*({"method": "invoke", "params": {
                "capability": f"{name}@1", "settings": extra.get(name, {}), "output_dir": tempfile.mkdtemp(dir=self.tmp),
                "inputs": {"audio": {"path": source, "format": "wav"}}}} for name in names))
            for name, res in zip(names, results, strict=True):
                with self.subTest(utility=name, codec=codec):
                    kept, samples = self.stored(res["result"]["outputs"]["audio"]["path"])
                    self.assertEqual(kept, codec)
                    # detail that 16 bits cannot hold shows that no filter rounded it away on the way
                    self.assertEqual(any((v * 32768) % 1 for v in samples), codec != "pcm_s16le")

    def test_joining_and_mixing_keep_every_digit_of_a_32_bit_integer(self):
        def constant(name, codec, value):
            path = os.path.join(self.tmp, name)
            form = {"pcm_s32le": "i", "pcm_f32le": "f"}[codec]
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", codec[4:], "-ar", "48000", "-ac", "1", "-i", "-",
                            "-c:a", codec, path], input=array.array(form, [value] * 4800).tobytes(), check=True)
            return path
        exact = 1073741825 / 2 ** 31        # just above a half, which a 32-bit float rounds to a half
        whole, silent = constant("whole.wav", "pcm_s32le", 1073741825), constant("silent.wav", "pcm_s32le", 0)
        loud = constant("over.wav", "pcm_f32le", 1.25)
        for capability, first, settings, expected in (
            ("audio.edit.concat", whole, {"extra_audio": loud}, ("pcm_f64le", exact, 1.25)),
            ("audio.mix.tracks", whole, {"extra_audio": silent}, ("pcm_s32le", exact, exact)),
            ("audio.mix.tracks", silent, {"extra_audio": whole, "mix_volume": 1}, ("pcm_s32le", exact, exact)),
            ("audio.mix.volume", whole, {"gain_db": 0}, ("pcm_s32le", exact, exact)),
        ):
            with self.subTest(capability=capability, first=first):
                res = self.invoke(f"{capability}@1", "audio", first, settings)
                kept, samples = self.stored(res["result"]["outputs"]["audio"]["path"])
                self.assertEqual((kept, samples[0], max(samples)), expected)
        res = self.invoke("audio.mix.duck@1", "audio", whole, {"music_volume": 0},
                          extra_inputs={"music": {"path": silent, "format": "wav"}})
        kept, samples = self.stored(res["result"]["outputs"]["audio"]["path"])
        self.assertEqual((kept, samples[0]), ("pcm_s32le", exact))

    def test_a_trim_changes_no_sample_of_a_24_bit_or_float_recording(self):
        for source, codec in (("0.0001*sin(2*PI*440*t)", "pcm_s24le"), ("0.0001*sin(2*PI*440*t)", "pcm_s32le"),
                              ("2*sin(2*PI*440*t)", "pcm_f32le"), ("2*sin(2*PI*440*t)", "pcm_f64le")):
            with self.subTest(codec=codec):
                path = self.recording(f"exact-{codec}.wav", source, codec)
                res = self.invoke("audio.edit.trim@1", "audio", path, {"start": 0, "end": 0.5})
                kept, samples = self.stored(res["result"]["outputs"]["audio"]["path"])
                self.assertEqual(kept, codec)
                self.assertEqual(samples, self.stored(path)[1][:24000])

    def test_lossless_files_become_a_wav_as_precise_as_they_are(self):
        source = self.recording("precise.wav", "0.0001*sin(2*PI*440*t)", "pcm_s24le")
        for name, codec, expected in (("deep.flac", "flac", "pcm_s24le"), ("deep.m4a", "alac", "pcm_s24le"),
                                      ("small.mp3", "libmp3lame", "pcm_s16le"), ("small.ogg", "libvorbis", "pcm_s16le")):
            with self.subTest(name=name):
                path = os.path.join(self.tmp, name)
                subprocess.run([FFMPEG, "-v", "error", "-y", "-i", source, "-c:a", codec, path], check=True)
                res = self.invoke("audio.format.convert@1", "audio", path, {"format": "wav"})
                self.assertEqual(self.stored(res["result"]["outputs"]["audio"]["path"])[0], expected)

    def test_a_mix_is_as_precise_as_its_most_precise_part(self):
        plain = self.recording("mix-16.wav", "0.2*sin(2*PI*300*t)", "pcm_s16le")
        deep = self.recording("mix-24.wav", "0.2*sin(2*PI*1000*t)", "pcm_s24le")
        for name in ("audio.edit.concat", "audio.mix.tracks"):
            for first, second in ((plain, deep), (deep, plain)):
                with self.subTest(utility=name, first=first):
                    res = self.invoke(f"{name}@1", "audio", first, {"extra_audio": second})
                    self.assertEqual(self.stored(res["result"]["outputs"]["audio"]["path"])[0], "pcm_s24le")
        res = self.call({"method": "invoke", "params": {
            "capability": "audio.mix.duck@1", "settings": {}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"audio": {"path": plain, "format": "wav"}, "music": {"path": deep, "format": "wav"}}}})[0]
        self.assertEqual(self.stored(res["result"]["outputs"]["audio"]["path"])[0], "pcm_s24le")

    def test_camera_sound_and_split_parts_keep_their_precision(self):
        source = self.recording("camera.wav", "0.0001*sin(2*PI*440*t)", "pcm_s24le")
        clip = os.path.join(self.tmp, "camera.mov")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=red:size=64x64:rate=10:duration=1",
                        "-i", source, "-c:v", "prores_ks", "-c:a", "pcm_s24le", clip], check=True)
        res = self.invoke("video.audio.extract@1", "video", clip, {"format": "wav"})
        self.assertEqual(self.stored(res["result"]["outputs"]["audio"]["path"])[0], "pcm_s24le")
        res = self.invoke("audio.edit.split@1", "audio", source, {"segment_seconds": 0.5, "format": "wav"})
        parts = tempfile.mkdtemp(dir=self.tmp)
        with zipfile.ZipFile(res["result"]["outputs"]["archive"]["path"]) as zf:
            zf.extractall(parts)
        self.assertEqual(self.stored(os.path.join(parts, "part_0000.wav"))[0], "pcm_s24le")

    def sound(self, name, source, seconds, rate=16000):
        path = os.path.join(self.tmp, name)
        if not os.path.isfile(path):
            subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", f"aevalsrc='{source}':s={rate}:d={seconds}",
                            "-c:a", "pcm_s16le", path], check=True, capture_output=True)
        return path

    def duck(self, voice, music, **settings):
        """A 300 Hz voice over 1000 Hz music, so each can be measured on its own in the mix."""
        res = self.call({"method": "invoke", "params": {
            "capability": "audio.mix.duck@1", "settings": settings, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"audio": {"path": voice, "format": "wav"}, "music": {"path": music, "format": "wav"}}}})[0]
        self.assertNotIn("error", res)
        with wave.open(res["result"]["outputs"]["audio"]["path"]) as f:
            samples = array.array("h", f.readframes(f.getnframes()))
            return [samples[c::f.getnchannels()] for c in range(f.getnchannels())], f.getframerate()

    def level(self, mix, frequency, start, end, channel=0):
        """Decibels of one frequency between two times."""
        samples, rate = mix[0][channel], mix[1]
        part = samples[int(start * rate):int(end * rate)]
        turn = 2j * math.pi * frequency / rate
        found = abs(sum(v * cmath.exp(-turn * n) for n, v in enumerate(part))) * 2 / len(part) / 32768
        return 20 * math.log10(max(found, 1e-6))

    VOICE = "0.3*sin(2*PI*300*t)*between(t,1,2)"
    MUSIC = "0.2*sin(2*PI*1000*t)"          # -14 dB

    def test_duck_needs_sound_in_both_tracks(self):
        silent = os.path.join(self.tmp, "duck-empty.wav")
        with open(silent, "wb") as f:
            f.write(b"")
        for audio, music in ((silent, self.audio), (self.audio, silent)):
            with self.subTest(audio=audio):
                response = self.run_with("audio.mix.duck@1", {"audio": audio, "music": music})
                self.assertIn("both tracks", response["error"]["message"])
                self.assertIn("audio", response["error"]["data"]["fix"])

    def test_duck_keeps_the_rear_music_channel_under_a_mono_voice(self):
        voice = self.sound("duck-voice.wav", self.VOICE, 3)
        quad = os.path.join(self.tmp, "duck-quad.wav")
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i",
                        "aevalsrc=0|0|0|0.2*sin(2*PI*1000*t):s=44100:d=4:c=quad", quad],
                       check=True, capture_output=True)
        mix = self.duck(voice, quad)
        self.assertEqual(len(mix[0]), 4)
        self.assertEqual(mix[1], 44100)
        self.assertAlmostEqual(self.level(mix, 1000, 0.5, 0.9, 3), -14, delta=1)
        self.assertAlmostEqual(self.level(mix, 1000, 1.3, 1.9, 3), -26, delta=1)
        self.assertLess(self.level(mix, 1000, 0.5, 0.9, 0), -70)

    def test_duck_lowers_the_music_by_the_asked_amount_only_under_the_voice(self):
        voice, music = self.sound("duck-voice.wav", self.VOICE, 3), self.sound("duck-music.wav", self.MUSIC, 4)
        for reduction in (6, 12, 24):
            with self.subTest(reduction=reduction):
                mix = self.duck(voice, music, reduction=reduction)
                self.assertAlmostEqual(self.level(mix, 1000, 0.5, 0.9), -14, delta=0.5)
                self.assertAlmostEqual(self.level(mix, 1000, 1.3, 1.9), -14 - reduction, delta=1)
                self.assertAlmostEqual(self.level(mix, 1000, 3.2, 3.8), -14, delta=0.5)
                self.assertAlmostEqual(self.level(mix, 300, 1.3, 1.9), -10.5, delta=0.5)

    def test_duck_works_the_same_for_a_quiet_recording(self):
        voice = self.sound("duck-quiet.wav", f"0.02*{self.VOICE}", 3)
        mix = self.duck(voice, self.sound("duck-music.wav", self.MUSIC, 4))
        self.assertAlmostEqual(self.level(mix, 1000, 1.3, 1.9), -26, delta=1)

    def test_duck_ignores_background_noise_between_words(self):
        voice = self.sound("duck-noisy.wav", f"{self.VOICE}+0.006*sin(2*PI*200*t)", 3)
        mix = self.duck(voice, self.sound("duck-music.wav", self.MUSIC, 4))
        self.assertAlmostEqual(self.level(mix, 1000, 0.5, 0.9), -14, delta=0.5)

    def test_duck_leaves_the_music_alone_when_nobody_speaks(self):
        mix = self.duck(self.sound("duck-silence.wav", "0", 3), self.sound("duck-music.wav", self.MUSIC, 4))
        self.assertAlmostEqual(self.level(mix, 1000, 1.3, 1.9), -14, delta=0.5)

    def test_duck_brings_the_music_back_at_the_asked_pace(self):
        voice, music = self.sound("duck-voice.wav", self.VOICE, 3), self.sound("duck-long.wav", self.MUSIC, 6)
        for seconds in (0.5, 2):
            with self.subTest(fade_back=seconds):
                mix = self.duck(voice, music, fade_back=seconds)
                early, late = 2 + seconds * 0.3, 2 + seconds * 1.3
                self.assertLess(self.level(mix, 1000, early, early + 0.05), -17)
                self.assertGreater(self.level(mix, 1000, late, late + 0.05), -15)

    def test_duck_stays_down_in_a_short_pause_between_sentences(self):
        voice = self.sound("duck-pause.wav", "0.3*sin(2*PI*300*t)*(between(t,0.5,1.5)+between(t,2,3))", 3)
        mix = self.duck(voice, self.sound("duck-music.wav", self.MUSIC, 4))
        self.assertLess(self.level(mix, 1000, 1.9, 2), -22)

    def test_duck_length_and_music_volume(self):
        voice, music = self.sound("duck-voice.wav", self.VOICE, 3), self.sound("duck-music.wav", self.MUSIC, 4)
        short = self.sound("duck-short.wav", self.MUSIC, 0.5)
        for track, length, seconds in ((music, "longest", 4), (music, "voice", 3), (short, "longest", 3), (short, "voice", 3)):
            with self.subTest(length=length, seconds=seconds):
                samples, rate = self.duck(voice, track, length=length, music_volume=0.5)
                self.assertAlmostEqual(len(samples[0]) / rate, seconds, delta=0.01)
                self.assertAlmostEqual(self.level((samples, rate), 1000, 0.1, 0.4), -20, delta=0.5)

    def test_duck_keeps_stereo_music_and_its_sample_rate_under_a_mono_voice(self):
        music = self.sound("duck-stereo.wav", f"{self.MUSIC}|0", 4, rate=44100)
        mix = self.duck(self.sound("duck-voice.wav", self.VOICE, 3), music)
        self.assertEqual((len(mix[0]), mix[1]), (2, 44100))
        self.assertAlmostEqual(self.level(mix, 1000, 0.5, 0.9, channel=0), -14, delta=0.5)
        self.assertLess(self.level(mix, 1000, 0.5, 0.9, channel=1), -60)
        for channel in (0, 1):
            self.assertAlmostEqual(self.level(mix, 300, 1.3, 1.9, channel), -10.5, delta=0.5)

    def test_duck_does_not_clip_loud_tracks(self):
        voice = self.sound("duck-loud-voice.wav", "0.95*sin(2*PI*300*t)", 2)
        music = self.sound("duck-loud-music.wav", "0.95*sin(2*PI*1000*t)", 2)
        samples = self.duck(voice, music, reduction=1)[0][0]
        clipped = sum(abs(a) >= 32767 and a == b == c for a, b, c in zip(samples, samples[1:], samples[2:]))
        self.assertEqual(clipped, 0)

    def video_with_narration(self):
        clip = os.path.join(self.tmp, "voiceover.mp4")
        if not os.path.isfile(clip):
            voice = self.sound("video-narration.wav", self.VOICE, 4)
            subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=160x120:rate=15:duration=4",
                            "-i", voice, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-shortest", clip], check=True, capture_output=True)
        return clip

    def video_samples(self, path):
        raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-vn",
                                       "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
        return [array.array("h", raw)], 16000

    def test_video_mix_in_ducks_music_and_keeps_the_original_picture(self):
        clip = self.video_with_narration()
        music = self.sound("video-music-long.wav", self.MUSIC, 6)
        for reduction in (0, 12):
            with self.subTest(reduction=reduction):
                res = self.run_with("video.audio.mix-in@1", {"video": clip, "audio": music},
                                    {"normalize": False, "mix_volume": 0.5, "reduction": reduction})
                self.assertNotIn("error", res)
                out = res["result"]["outputs"]["video"]
                self.assertAlmostEqual(out["props"]["duration"], 4, delta=0.12)
                self.assertTrue(out["props"]["has_audio"])
                self.assertEqual(self.frame(clip, 1), self.frame(out["path"], 1))
                mix = self.video_samples(out["path"])
                before = self.level(mix, 1000, 0.5, 0.9)
                during = self.level(mix, 1000, 1.3, 1.9)
                after = self.level(mix, 1000, 3.3, 3.8)
                self.assertAlmostEqual(before - during, reduction, delta=1.5)
                self.assertAlmostEqual(before, after, delta=1)
                self.assertGreater(self.level(mix, 300, 1.3, 1.9), -20)

    def test_video_mix_in_can_lower_the_original_under_a_voice_over(self):
        clip = self.video_with_narration()
        track = self.sound("voice-over.wav", self.MUSIC, 4)
        levels = []
        for volume in (1, 0.25):
            res = self.run_with("video.audio.mix-in@1", {"video": clip, "audio": track},
                                {"normalize": False, "original_volume": volume, "reduction": 0})
            mix = self.video_samples(res["result"]["outputs"]["video"]["path"])
            levels.append([self.level(mix, hz, 1.3, 1.9) for hz in (300, 1000)])
        self.assertAlmostEqual(levels[0][0] - levels[1][0], 12, delta=1)
        self.assertAlmostEqual(levels[0][1], levels[1][1], delta=1)

    def test_video_mix_in_keeps_the_original_sound_when_music_ends(self):
        clip = self.video_with_narration()
        music = self.sound("video-music-short.wav", self.MUSIC, 0.6)
        res = self.run_with("video.audio.mix-in@1", {"video": clip, "audio": music})
        self.assertNotIn("error", res)
        out = res["result"]["outputs"]["video"]
        self.assertAlmostEqual(out["props"]["duration"], 4, delta=0.12)
        mix = self.video_samples(out["path"])
        self.assertGreater(self.level(mix, 1000, 0.1, 0.4), -45)
        self.assertLess(self.level(mix, 1000, 1.3, 1.9), -45)
        self.assertGreater(self.level(mix, 300, 1.3, 1.9), -30)

    def picture_hash(self, path):
        return subprocess.check_output([
            FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0", "-c:v", "copy", "-f", "hash", "-",
        ])

    def test_video_mix_in_keeps_the_delay_before_the_first_word(self):
        clip = os.path.join(self.tmp, "delayed.mp4")
        voice = self.sound("late-word.wav", "0.3*sin(2*PI*300*t)", 0.8, rate=48000)
        subprocess.run([FFMPEG, "-v", "error", "-i", self.video, "-itsoffset", "1", "-i", voice,
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", clip],
                       check=True, capture_output=True)
        res = self.run_with("video.audio.mix-in@1", {"video": clip, "audio": self.audio},
                            {"normalize": False, "mix_volume": 0})
        mix = self.video_samples(res["result"]["outputs"]["video"]["path"])
        self.assertLess(self.level(mix, 300, 0.2, 0.6), -50)
        self.assertGreater(self.level(mix, 300, 1.2, 1.6), -20)

    def test_video_mix_in_normalizes_only_the_sound_under_the_picture(self):
        clip = os.path.join(self.tmp, "long-soundtrack.mp4")
        # The picture lasts two seconds. A much louder tail must not turn down the audible mix.
        voice = self.sound("loud-tail.wav", "(0.002+0.7*gt(t,2))*sin(2*PI*700*t)", 9, rate=48000)
        subprocess.run([FFMPEG, "-v", "error", "-i", self.video, "-i", voice, "-map", "0:v:0",
                        "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", clip], check=True, capture_output=True)
        res = self.run_with("video.audio.mix-in@1", {"video": clip, "audio": self.audio},
                            {"target_lufs": -19, "mix_volume": 0})
        video = res["result"]["outputs"]["video"]
        self.assertAlmostEqual(video["props"]["duration"], 2, delta=0.1)
        measured = self.invoke("audio.analyze.loudness@1", "audio", video["path"])
        loudness = measured["result"]["outputs"]["loudness"]["props"]
        self.assertAlmostEqual(loudness["integrated_lufs"], -19, delta=1)

    def test_video_mix_in_keeps_the_rear_channel(self):
        clip = os.path.join(self.tmp, "surround.mp4")
        source = "aevalsrc=0|0|0|0|0|0.3*sin(2*PI*480*t):s=48000:d=2:c=5.1"
        subprocess.run([FFMPEG, "-v", "error", "-i", self.video, "-f", "lavfi", "-i", source,
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", clip],
                       check=True, capture_output=True)
        res = self.run_with("video.audio.mix-in@1", {"video": clip, "audio": self.audio})
        out = res["result"]["outputs"]["video"]["path"]
        self.assertIn("48000 Hz, 5.1,", subprocess.run([FFMPEG, "-i", out], capture_output=True, text=True).stderr)
        rear = subprocess.check_output([FFMPEG, "-v", "error", "-i", out, "-vn", "-af", "pan=mono|c0=c5",
                                        "-ar", "16000", "-f", "s16le", "-"])
        self.assertGreater(self.level(([array.array("h", rear)], 16000), 480, 0.2, 0.6), -30)

    def test_video_mix_in_copies_webm_and_prores_pictures(self):
        for fmt, video, audio in (("webm", "libvpx-vp9", "libopus"), ("mov", "prores_ks", "pcm_s16le")):
            with self.subTest(fmt=fmt):
                clip = os.path.join(self.tmp, "mix-source." + fmt)
                subprocess.run([FFMPEG, "-v", "error", "-i", self.video, "-c:v", video, "-c:a", audio, clip],
                               check=True, capture_output=True)
                inputs = {"video": clip, "audio": self.audio}
                res = self.run_with("video.audio.mix-in@1", inputs)
                output = res["result"]["outputs"]["video"]
                self.assertEqual(output["format"], fmt)
                self.assertEqual(self.picture_hash(output["path"]), self.picture_hash(clip))
                again = self.run_with("video.audio.mix-in@1", inputs)["result"]["outputs"]["video"]
                self.assertTrue(filecmp.cmp(output["path"], again["path"], shallow=False))

    def test_video_mix_in_needs_a_picture(self):
        res = self.run_with("video.audio.mix-in@1", {"video": self.audio, "audio": self.audio})
        self.assertEqual(res["error"]["data"]["code"], "video.no-picture")

    def test_video_mix_in_does_not_treat_album_art_as_a_video(self):
        cover = os.path.join(self.tmp, "album.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-i", self.audio, "-i", self.video, "-map", "0:a", "-map", "1:v",
                        "-c:a", "aac", "-c:v", "png", "-frames:v", "1", "-disposition:v:0", "attached_pic", cover],
                       check=True, capture_output=True)
        res = self.run_with("video.audio.mix-in@1", {"video": cover, "audio": self.audio})
        self.assertEqual(res["error"]["data"]["code"], "video.no-picture")

    def test_video_mix_in_requires_an_original_soundtrack(self):
        silent = os.path.join(self.tmp, "no-sound-for-mix.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-i", self.video, "-c:v", "copy", "-an", silent],
                       check=True, capture_output=True)
        res = self.run_with("video.audio.mix-in@1", {"video": silent, "audio": self.audio})
        self.assertEqual(res["error"]["data"]["code"], "video.no-sound")
        self.assertIn("video.audio.replace", res["error"]["data"]["fix"])
        res = self.run_with("video.audio.mix-in@1", {"video": self.video, "audio": silent})
        self.assertEqual(res["error"]["data"]["code"], "audio.no-sound")

    def test_ogg_from_low_sample_rate_audio(self):
        for cap, port, path in (("audio.format.convert@1", "audio", self.audio),
                                ("video.audio.extract@1", "video", self.video)):
            res = self.invoke(cap, port, path, {"format": "ogg"})
            props = res["result"]["outputs"]["audio"]["props"]
            self.assertEqual(props["sample_rate"], 16000)
            self.assertAlmostEqual(props["duration"], 2, delta=0.1)

    def test_opus_from_mono_audio_at_a_high_bitrate(self):
        mono = os.path.join(self.tmp, "mono.wav")
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "sine=duration=1", "-ac", "1", mono],
                       check=True, capture_output=True)
        res = self.invoke("audio.format.convert@1", "audio", mono, {"format": "opus", "bitrate": "320k"})
        self.assertAlmostEqual(res["result"]["outputs"]["audio"]["props"]["duration"], 1, delta=0.1)

    def test_tone_spec_with_a_byte_order_mark_is_read(self):
        spec = os.path.join(self.tmp, "marked.json")
        with open(spec, "w", encoding="utf-8-sig") as f:
            json.dump({"duration": 0.5}, f)
        audio = self.invoke("audio.synthesize.tone@1", "spec", spec)["result"]["outputs"]["audio"]
        self.assertAlmostEqual(audio["props"]["duration"], 0.5, delta=0.05)

    def test_times_past_the_end_are_rejected(self):
        for cap, port, path, settings in (
                ("audio.edit.trim@1", "audio", self.audio, {"start": 5, "end": 0}),
                ("video.timeline.trim@1", "video", self.video, {"start": 5, "end": 0}),
                ("video.frames.thumbnail@1", "video", self.video, {"time": 5})):
            with self.subTest(cap=cap):
                res = self.invoke(cap, port, path, settings)
                self.assertRegex(res["error"]["message"], r"ValueError: .*2\.0")

    def test_recordings_without_a_stored_duration(self):
        clip = os.path.join(self.tmp, "recording.webm")
        voice = os.path.join(self.tmp, "voice.webm")
        sound = ["-f", "lavfi", "-i", "sine=duration=3", "-c:a", "libopus"]
        picture = ["-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=10", "-c:v", "libvpx"]
        for path, args in ((clip, picture[:4] + sound + picture[4:]), (voice, sound)):
            # -live writes the file the way a browser recorder does, with no duration
            subprocess.run([FFMPEG, "-v", "error", *args, "-f", "webm", "-live", "1", path],
                           check=True, capture_output=True)

        def loudness(path):
            log = subprocess.run([FFMPEG, "-hide_banner", "-ss", "1", "-t", "1", "-i", path, "-vn",
                                  "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
            return float(log.split("mean_volume:")[1].split()[0])

        audio = self.invoke("audio.edit.fade@1", "audio", voice)["result"]["outputs"]["audio"]
        self.assertGreater(loudness(audio["path"]), -40)
        video = self.invoke("video.effects.fade@1", "video", clip)["result"]["outputs"]["video"]
        self.assertGreater(loudness(video["path"]), -40)
        frame = subprocess.run([FFMPEG, "-v", "error", "-ss", "1.5", "-i", video["path"], "-frames:v", "1",
                                "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
        self.assertGreater(sum(frame) / len(frame), 60)
        self.assertIn("result", self.invoke("video.generate.audiogram@1", "audio", voice))

    def test_subtitle_convert_and_unsupported_error(self):
        vtt = self.invoke("video.subtitle.convert@1", "subtitle", self.srt, {"format": "vtt"})
        with open(vtt["result"]["outputs"]["subtitle"]["path"], encoding="utf-8") as f:
            self.assertIn("WEBVTT", f.read())

        bad = self.invoke("video.nope@1", "video", self.video)
        self.assertEqual(bad["error"]["data"]["code"], "provider.unsupported")

    def test_subtitle_encodings(self):
        cues = "1\n00:00:00,000 --> 00:00:01,000\nCaf\u00e9\n\n2\n00:00:01,000 --> 00:00:02,000\nplain\n"
        ass = ("[Script Info]\nScriptType: v4.00+\n\n[Events]\n"
               "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
               "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Caf\u00e9\n"
               "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,plain\n")
        files = {"srt": cues, "vtt": "WEBVTT\n\n" + cues.replace(",", "."), "ass": ass}
        cases = []
        for encoding, mark in (("utf-8", ""), ("utf-8", "\ufeff"), ("utf-16-le", "\ufeff"), ("utf-16-be", "\ufeff"),
                               ("utf-16-le", ""), ("utf-16-be", ""), ("cp1252", "")):
            for ext, text in files.items():
                path = os.path.join(self.tmp, f"captions{len(cases)}.{ext}")
                with open(path, "wb") as f:
                    f.write((mark + text).replace("\n", "\r\n").encode(encoding))
                cases.append((encoding, mark, "video.subtitle.convert@1", {"subtitle": path}, {"format": "srt"}))
                both = {"video": self.video, "subtitle": path}
                cases.append((encoding, mark, "video.subtitle.add-track@1", both, {"format": "mkv"}))
                if ext != "ass":
                    cases.append((encoding, mark, "video.subtitle.burn-in@1", both, {}))
        responses = self.call(*({"method": "invoke", "params": {
            "capability": cap, "settings": settings, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {port: {"path": path} for port, path in inputs.items()},
        }} for _, _, cap, inputs, settings in cases))
        frames = set()
        for (encoding, mark, cap, inputs, _), res in zip(cases, responses):
            with self.subTest(encoding=encoding, mark=bool(mark), cap=cap, file=os.path.basename(inputs["subtitle"])):
                if encoding == "cp1252":
                    self.assertIn("save the file as UTF-8", res["error"]["message"])
                    continue
                out, = res["result"]["outputs"].values()
                if cap == "video.subtitle.burn-in@1":
                    frames.add(tuple(self.frame(out["path"], 0.5)))
                    continue
                shown = subprocess.check_output([FFMPEG, "-v", "error", "-i", out["path"], "-map", "0:s:0",
                                                 "-f", "srt", "-"]).decode("utf-8")
                self.assertIn("Caf\u00e9", shown)
                self.assertIn("plain", shown)
        self.assertEqual(len(frames), 1)  # the same words are drawn whatever the encoding

    def test_numbered_zip_frames_keep_numeric_order(self):
        frames = os.path.join(self.tmp, "numbered.zip")
        colors = {1: "red", 2: "lime", 10: "blue"}
        with zipfile.ZipFile(frames, "w") as archive:
            for number, color in colors.items():
                frame = os.path.join(self.tmp, f"frame_{number}.png")
                subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                                f"color=c={color}:s=8x8", "-frames:v", "1", frame], check=True)
                archive.write(frame, f"frame_{number}.png")

        res = self.invoke("video.frames.assemble@1", "frames", frames, {"fps": 1})
        self.assertIn("result", res)
        raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", res["result"]["outputs"]["video"]["path"],
                                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        frame_size = 8 * 8 * 3
        self.assertEqual(len(raw), len(colors) * frame_size)
        for index, dominant in enumerate(range(3)):
            offset = index * frame_size + (4 * 8 + 4) * 3
            pixel = tuple(raw[offset:offset + 3])
            self.assertGreater(pixel[dominant], 200, pixel)
            self.assertLess(sum(pixel) - pixel[dominant], 80, pixel)

    def test_mute_vp8_webm_copies_video_without_audio(self):
        clip = os.path.join(self.tmp, "with audio.webm")
        subprocess.run([
            FFMPEG, "-v", "error", "-i", self.video, "-c:v", "libvpx", "-c:a", "libopus", clip,
        ], check=True, capture_output=True)

        res = self.invoke("video.audio.mute@1", "video", clip)
        self.assertIn("result", res)
        video = res["result"]["outputs"]["video"]
        self.assertEqual(video["format"], "webm")
        self.assertTrue(video["path"].endswith(".webm"))
        self.assertFalse(video["props"]["has_audio"])

        self.assertEqual(self.picture_hash(video["path"]), self.picture_hash(clip))

    def test_odd_sized_video_re_encodes_to_h264(self):
        clip = os.path.join(self.tmp, "odd.webm")
        subprocess.run([
            FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=1",
            "-f", "lavfi", "-i", "sine=duration=1", "-vf", "scale=161:121",  # testsrc2 itself rounds to even sizes
            "-c:v", "libvpx-vp9", "-c:a", "libopus", clip,
        ], check=True, capture_output=True)

        for cap, settings in (("video.format.convert@1", {}), ("video.color.adjust@1", {}),
                              ("video.timeline.cut-out@1", {"start": 0.2, "end": 0.4})):
            res = self.invoke(cap, "video", clip, settings)
            self.assertIn("result", res, cap)
            props = res["result"]["outputs"]["video"]["props"]
            self.assertEqual((props["width"], props["height"]), (160, 120), cap)

    def test_cut_out_past_the_end_is_an_error(self):
        res = self.invoke("video.timeline.cut-out@1", "video", self.video, {"start": 5, "end": 6})
        self.assertIn("past the end", res["error"]["message"])

    def test_mute_prores_stays_in_mov(self):
        clip = os.path.join(self.tmp, "edit.mov")
        subprocess.run([FFMPEG, "-v", "error", "-i", self.video, "-c:v", "prores_ks", "-c:a", "pcm_s16le", clip],
                       check=True, capture_output=True)

        video = self.invoke("video.audio.mute@1", "video", clip)["result"]["outputs"]["video"]
        self.assertEqual(video["format"], "mov")
        self.assertFalse(video["props"]["has_audio"])


class HideAreasTests(unittest.TestCase):
    """The picture is a fine checkerboard, so any part of it that can still be seen has strong contrast."""
    WIDTH, HEIGHT, RATE = 320, 180, 10

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.video = os.path.join(cls.tmp, "checks.mp4")
        cls.make(cls.video)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def make(cls, path, *extra):
        checks = f"color=gray:s={cls.WIDTH}x{cls.HEIGHT}:r={cls.RATE}:d=2,format=gray,geq=lum='255*mod(floor(X/4)+floor(Y/4),2)'"
        subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", checks, "-f", "lavfi", "-i", "sine=d=2", "-crf", "10",
                        "-pix_fmt", "yuv420p", *extra, path], check=True, capture_output=True)

    def hide(self, tracks, settings=None, video=None, key="faces", brief=None):
        self.output_dir = tempfile.mkdtemp(dir=self.tmp)
        areas = os.path.join(self.output_dir, "areas.json")
        with open(areas, "w", encoding="utf-8") as f:
            data = {key: [{"boxes": boxes} for boxes in tracks]}
            if brief:
                data["brief"] = [{"boxes": brief}]
            json.dump(data, f)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.effects.hide-areas@1", "settings": settings or {}, "output_dir": os.path.dirname(areas),
            "inputs": {"video": {"path": video or self.video}, "areas": {"path": areas}}}}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8").stdout
        return json.loads(out)

    def frames(self, tracks, settings=None, **more):
        result = self.hide(tracks, settings, **more)
        self.assertNotIn("error", result)
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", result["result"]["outputs"]["video"]["path"], "-f", "rawvideo",
                              "-pix_fmt", "gray", "-fps_mode", "passthrough", "-"], check=True, capture_output=True).stdout
        size = self.WIDTH * self.HEIGHT
        self.assertEqual(len(raw), 2 * self.RATE * size)
        return [raw[n:n + size] for n in range(0, len(raw), size)]

    def contrast(self, frame, x, y, width, height):
        """Difference between the lightest and darkest pixel in a part of the picture, given as fractions."""
        x0, x1 = round(x * self.WIDTH), round((x + width) * self.WIDTH)
        y0, y1 = round(y * self.HEIGHT), round((y + height) * self.HEIGHT)
        part = b"".join(frame[row * self.WIDTH + x0:row * self.WIDTH + x1] for row in range(y0, y1))
        return max(part) - min(part)

    def moving(self, t):
        return 0.1 + 0.3 * t, 0.4, 0.12, 0.2

    def test_every_style_hides_a_moving_area_and_leaves_the_rest(self):
        track = [[n / 10, *self.moving(n / 10)] for n in range(20)]
        for style in ("blur", "pixelate", "cover"):
            for shape in ("box", "oval"):
                with self.subTest(style=style, shape=shape):
                    for n, frame in enumerate(self.frames([track], {"style": style, "shape": shape})):
                        self.assertLess(self.contrast(frame, *self.moving(n / 10)), 70, n)
                        self.assertGreater(self.contrast(frame, 0, 0, 1, 0.2), 180, n)
                        self.assertGreater(self.contrast(frame, 0, 0.8, 1, 0.2), 180, n)
                        self.assertGreater(self.contrast(frame, 0.85, 0.4, 0.1, 0.2), 180, n)

    def test_an_area_stays_hidden_between_two_sightings(self):
        track = [[t, *self.moving(t)] for t in (0, 0.5, 1.0, 1.5, 1.9)]
        for n, frame in enumerate(self.frames([track], {"grow": 0.1})):
            self.assertLess(self.contrast(frame, *self.moving(n / 10)), 70, n)

    def test_hiding_starts_early_ends_late_and_follows_the_movement(self):
        track = [[t / 10, *self.moving(t / 10)] for t in range(8, 13)]
        frames = self.frames([track], {"grow": 0.1, "linger": 0.3})
        for n in range(5, 16):
            self.assertLess(self.contrast(frames[n], *self.moving(n / 10)), 70, n)
        for n in (0, 3, 17, 19):
            self.assertGreater(self.contrast(frames[n], *self.moving(n / 10)), 180, n)

    def test_areas_of_very_different_sizes_are_all_hidden(self):
        small, large = (0.05, 0.05, 0.05, 0.08), (0.4, 0.2, 0.45, 0.7)
        for style in ("blur", "pixelate"):
            frames = self.frames([[[0, *small], [1.9, *small]], [[0, *large], [1.9, *large]]], {"style": style})
            for box in (small, large):
                self.assertLess(self.contrast(frames[9], *box), 70)

    def test_masks_cover_turns_inside_a_single_mask_interval(self):
        track = [(t, x, 0.4, 0.1, 0.1) for t, x in [(0, 0.05), (0.02, 0.8), (0.04, 0.05)]]
        first = next(areas.masks([track], (320, 180), 30, 0, 0, False))
        for x in (0.1, 0.55, 0.85):
            self.assertEqual(first[81 * 320 + round(x * 320)], 255)
        self.assertEqual(first[10], 0)

    def test_linger_covers_growth_before_and_after_sightings(self):
        growing = [(0, 0.45, 0.45, 0.10, 0.10), (2/30, 0.415, 0.415, 0.17, 0.17)]
        shrinking = [(2/3 - t, x, y, w, h) for t, x, y, w, h in reversed(growing)]
        for track in (growing, shrinking):
            with self.subTest(track=track):
                masks = areas.masks([track], (320, 180), 30, 0.3, 0.3, True, 1/30)
                for _ in range(11):
                    mask = next(masks)
                # At 1/3 s the projected face spans x=88..232 across the centre row.
                for x in (95, 160, 220):
                    self.assertEqual(mask[90 * 320 + x], 255)

    def test_brief_second_face_is_hidden_alongside_a_steady_face(self):
        steady, brief = (0.1, 0.2, 0.1, 0.2), (0.7, 0.2, 0.1, 0.2)
        frames = self.frames([[[0, *steady], [1.9, *steady]]], {"style": "cover"}, brief=[[1, *brief]])
        for box in (steady, brief):
            self.assertLess(self.contrast(frames[10], *box), 70)
        self.assertGreater(self.contrast(frames[0], *brief), 180)

    def test_a_valid_area_does_not_hide_an_empty_second_track(self):
        valid = [[0, 0.1, 0.2, 0.1, 0.2]]
        result = self.hide([valid, []])
        self.assertEqual(result["error"]["data"]["code"], "video.no-areas-given")

    def test_invalid_or_unusable_tracks_do_not_export_a_clean_copy(self):
        for box in ((0, 0, 0, 0, 0.2), (0, 0, 0, 0.2, -0.1), (-1, 0, 0, 0.1, 0.1),
                    (0, 1.2, 0.3, 0.1, 0.1), (0, 0.4, -0.6, 0.2, 0.2), (5, 0.1, 0.1, 0.2, 0.2)):
            with self.subTest(box=box):
                self.assertIn("error", self.hide([[box]]))

    def test_a_time_in_the_audio_tail_cannot_hide_a_picture(self):
        source = os.path.join(self.tmp, "long-audio.mp4")
        self.make(source, "-vf", "trim=duration=0.5")
        result = self.hide([[[1.4, 0.1, 0.2, 0.1, 0.2]]], video=source)
        self.assertEqual(result["error"]["data"]["code"], "video.nothing-to-hide")
        self.assertEqual(os.listdir(self.output_dir), ["areas.json"])

    def test_a_valid_mask_cannot_hide_a_second_track_in_the_audio_tail(self):
        source = os.path.join(self.tmp, "two-tracks.mp4")
        self.make(source, "-vf", "trim=duration=0.5")
        result = self.hide([[[0, 0.1, 0.2, 0.1, 0.2]], [[1.4, 0.5, 0.2, 0.1, 0.2]]], video=source)
        self.assertEqual(result.get("error", {}).get("data", {}).get("code"), "video.nothing-to-hide")
        self.assertEqual(os.listdir(self.output_dir), ["areas.json"])

    def test_hiding_a_single_moment_covers_the_picture_on_screen(self):
        area = (0.4, 0.3, 0.15, 0.2)
        frames = self.frames([[[0.58, *area]]], {"style": "cover", "linger": 0})
        self.assertLess(self.contrast(frames[5], *area), 70)
        self.assertGreater(self.contrast(frames[8], *area), 180)

    def test_non_square_pixels_keep_their_display_shape(self):
        source = os.path.join(self.tmp, "wide.mp4")
        self.make(source, "-vf", "setsar=16/15")
        result = self.hide([[[0, 0.1, 0.1, 0.2, 0.2]]], video=source)
        out = result["result"]["outputs"]["video"]["path"]
        info = subprocess.run([FFMPEG, "-hide_banner", "-i", out], capture_output=True, text=True).stderr
        self.assertIn("SAR 16:15", info)

    def test_an_area_at_the_edge_of_the_picture(self):
        for box in ((-0.05, -0.05, 0.2, 0.2), (0.9, 0.9, 0.2, 0.2)):
            frame = self.frames([[[0, *box], [1.9, *box]]])[9]
            x, y = max(0, box[0]), max(0, box[1])
            self.assertLess(self.contrast(frame, x, y, min(1, box[0] + 0.2) - x, min(1, box[1] + 0.2) - y), 70)

    def test_a_file_whose_clock_does_not_start_at_zero(self):
        late = os.path.join(self.tmp, "late.mkv")
        self.make(late, "-output_ts_offset", "1.5")
        track = [[n / 10, *self.moving(n / 10)] for n in range(20)]
        for n, frame in enumerate(self.frames([track], {"linger": 0, "grow": 0.1}, video=late)):
            self.assertLess(self.contrast(frame, *self.moving(n / 10)), 70, n)

    def test_sound_and_length_are_kept(self):
        props = self.hide([[[0, 0.1, 0.1, 0.2, 0.2]]], key="areas")["result"]["outputs"]["video"]["props"]
        self.assertTrue(props["has_audio"])
        self.assertEqual((props["width"], props["height"]), (self.WIDTH, self.HEIGHT))
        self.assertAlmostEqual(props["duration"], 2, delta=0.1)

    def test_nothing_to_hide_is_an_error_not_an_untouched_copy(self):
        for tracks in ([], [[]]):
            self.assertEqual(self.hide(tracks)["error"]["data"]["code"], "video.nothing-to-hide")
        for tracks in ([[[0, 0.1]]], [[["x", 0, 0, 1, 1]]]):
            self.assertEqual(self.hide(tracks)["error"]["data"]["code"], "video.no-areas-given")
        self.assertEqual(self.hide([], key="other")["error"]["data"]["code"], "video.no-areas-given")


if __name__ == "__main__":
    unittest.main()
