"""Known geometry, glyph order, pixel protection and actual MP4 runs."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import av
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import adapter
import matting
import title
from behind import Camera, Shot, composite, preview

FACE = HERE.parents[2] / "conformance" / "fixtures" / "video" / "face.mp4"


class TextBehind(unittest.TestCase):
    def test_motion(self):
        rng = np.random.default_rng(42)
        scene = rng.integers(0, 256, (200, 320, 3), dtype=np.uint8)
        scene = cv2.GaussianBlur(scene, (3, 3), .8)
        camera = Camera()
        corners = np.float32([[[35, 65], [285, 65], [35, 135], [285, 135]]])
        drift = []
        for n in range(31):
            matrix = cv2.getRotationMatrix2D((160, 100), n * .2, 1 + .003 * n)
            matrix[:, 2] += [n * .8, n * .3]
            frame = cv2.warpAffine(scene, matrix, (320, 200))
            alpha = np.zeros((200, 320, 1), np.float32)
            alpha[50:, 70 + n:135 + n] = 1
            frame[alpha[:, :, 0] > 0] = 255
            measured = camera.follow(frame, alpha, n / 30)
            delta = cv2.transform(corners, matrix) - cv2.transform(corners, measured)
            drift.append(float(np.linalg.norm(delta, axis=2).max()))
        print(f"31 frames: max title drift {max(drift):.6f} px, last {drift[-1]:.6f} px")
        self.assertLess(max(drift), 2)

    def test_firelight_and_moving_flames(self):
        rng = np.random.default_rng(3)
        scene = cv2.GaussianBlur(rng.integers(0, 256, (240, 400, 3), dtype=np.uint8), (0, 0), 2).astype(np.float32)
        scene = np.clip((scene - 128) * 2.5 + 70, 0, 255)
        flames = cv2.GaussianBlur(rng.integers(0, 256, (600, 130, 3), dtype=np.uint8), (0, 0), 2)
        alpha = np.zeros((240, 400, 1), np.float32)
        alpha[80:, 40:110] = 1
        points = np.float32([[[120, 60], [340, 60], [120, 180], [340, 180]]])
        for pan in (0, 1.5):
            camera = Camera()
            for n in range(24):
                matrix = np.float32([[1, 0, pan * n], [0, 1, -.3 * pan * n]])
                light = 1 + .5 * np.sin(n / 3)
                frame = cv2.warpAffine(scene, matrix, (400, 240), borderMode=cv2.BORDER_REFLECT) * light
                frame += rng.normal(0, 2, frame.shape)
                frame = np.clip(frame, 0, 255).astype(np.uint8)
                frame[60:, 200:330] = flames[300 - 9 * n:480 - 9 * n]
                pose = camera.follow(frame, alpha, n / 24)
                drift = np.linalg.norm(cv2.transform(points, pose) - cv2.transform(points, matrix), axis=2).max()
                self.assertLess(drift, 1)
            self.assertEqual(camera.moving, pan > 0)

    def test_flash_after_a_pan_above_the_tracking_size(self):
        rng = np.random.default_rng(11)
        scene = cv2.GaussianBlur(rng.integers(0, 256, (1080, 2000, 3), dtype=np.uint8), (0, 0), 3)
        scene = np.clip((scene.astype(np.float32) - 128) * 6 + 128, 0, 255).astype(np.uint8)
        alpha = np.zeros((1080, 1920, 1), np.float32)
        alpha[400:, 800:1100] = 1
        camera = Camera()
        for n, pan in enumerate((0, 20, 40)):
            pose = camera.follow(scene[:, 60 - pan:1980 - pan], alpha, n / 24)
        self.assertLess(camera.scale, 1)
        np.testing.assert_allclose(pose[:, 2], [40, 0], atol=.5)
        held = camera.follow(np.full((1080, 1920, 3), 255, np.uint8), alpha, 3 / 24, flash=True)
        np.testing.assert_array_equal(held, pose)
        after = camera.follow(scene[:, 10:1930], alpha, 4 / 24)
        np.testing.assert_allclose(after[:, 2], [50, 0], atol=.5)

    def test_still(self):
        for wall in (True, False):
            camera = Camera()
            bg = np.random.default_rng(7).integers(0, 255, (120, 200, 3), dtype=np.uint8)
            if wall:
                bg[:] = 70
            for x in range(25, 100, 8):
                frame = bg.copy()
                alpha = np.zeros((120, 200, 1), np.float32)
                alpha[30:, x:x + 50] = 1
                frame[alpha[:, :, 0] > 0] = 200
                np.testing.assert_array_equal(camera.follow(frame, alpha, x), np.eye(2, 3))
            self.assertEqual(camera.low_detail, wall)

    def test_lost_background(self):
        camera = Camera()
        alpha = np.zeros((100, 100, 1), np.float32)
        frame = np.zeros((100, 100, 3), np.uint8)
        camera.follow(frame, alpha, 0)
        with self.assertRaisesRegex(ValueError, "1.250s.*follow_camera=false"):
            camera.follow(frame + 100, alpha, 1.25)

    def test_composite(self):
        image = np.full((8, 8, 3), 123, np.uint8)
        alpha = np.zeros((8, 8, 1), np.float32)
        alpha[:, 3:5] = 1
        alpha[:, 2] = .25
        fg = np.zeros_like(image, dtype=np.float32)
        coverage = np.zeros((8, 8), np.float32)
        coverage[2:6] = .5
        for softness in (0, 1, 4):
            result = composite(image, fg, alpha, np.ones(3), coverage, softness)
            np.testing.assert_array_equal(result[:, 3:5], image[:, 3:5])
            np.testing.assert_array_equal(result[coverage == 0], image[coverage == 0])
            np.testing.assert_array_equal(result[2:6, 0], 189)
            if not softness:
                np.testing.assert_array_equal(result[2:6, 2], round(.5 * 123 + .5 * .75 * 255))

    def test_glyph_order(self):
        faces = title.fonts()
        for line, expected in [
            ("TITLE", [55, 44, 55, 47, 40]),
            ("سلام", [718, 1302, 1218]),
            ("हिन्दी", [544, 88, 245, 73, 33]),
            ("سلام World 2026", [58, 82, 85, 79, 71, 3, 21, 19, 21, 25, 592, 718, 1302, 1218]),
        ]:
            actual = [g.codepoint for _, buf in title.runs(line, faces) for g in buf.glyph_infos]
            self.assertEqual(actual, expected)
        mask, used = title.render("می‌خواهم\nTITLE", None, 12, "top-right", (320, 180))
        self.assertGreater(mask.sum(), 0)
        self.assertEqual(len(used), 2)

    def test_invalid_text(self):
        sample = FACE.parents[1] / "font" / "sample.ttf"
        with self.assertRaisesRegex(ValueError, "I .*L .*E "):
            title.render("TITLE", sample, 12, "center", (320, 180))
        for text, reason in [("天空", "天.*空"), ("   ", "Empty"), ("LONG TITLE", "Largest size")]:
            with self.assertRaisesRegex(ValueError, reason):
                title.render(text, None, 80, "center", (180, 180))

    def test_cut_and_flash(self):
        a = np.zeros((64, 64, 3), np.uint8)
        a[:, :32] = 150
        shot = Shot()
        for i, frame in enumerate([a, a + 80, a, np.roll(a, 25, axis=1)]):
            shot.check(preview(frame), i)
        shot.finish()
        shot.check(preview(np.full_like(a, 255)), 3.2)
        shot.check(preview(np.roll(a, 25, axis=1)), 3.4)
        self.assertTrue(shot.flash)
        shot.check(preview(np.full_like(a, [255, 0, 0])), 4)
        with self.assertRaisesRegex(ValueError, "Cut at 4.000s"):
            shot.finish()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()

    def run_title(self, path, **settings):
        return adapter.behind_subject(str(path), settings, str(self.folder))

    def test_face(self):
        outputs = self.run_title(FACE)
        report = json.loads(Path(outputs["report"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(report["camera"], "still")
        self.assertGreater(report["max_hidden"], 0)
        self.assertEqual(report["end"], 3)
        self.assertFalse(outputs["video"]["props"]["has_audio"])

    def test_audio_timing_repeatability(self):
        path = self.folder / "سفر کوتاه.mp4"
        subprocess.run([matting.ffmpeg(), "-v", "error", "-i", str(FACE), "-f", "lavfi", "-i",
                        "sine=440:d=0.4", "-vf", "crop=240:270:0:0", "-t", "0.4", str(path)], check=True)
        files = []
        for _ in range(2):
            out = self.run_title(path, follow_camera=False, start=.05, end=.3)
            files.append(Path(out["video"]["path"]).read_bytes())
            with av.open(out["video"]["path"]) as clip:
                self.assertEqual(len(clip.streams.audio), 1)
                self.assertEqual(clip.streams.video[0].frames, 6)
                self.assertAlmostEqual(clip.duration / av.time_base, .4, places=2)
        self.assertEqual(*files)

    def ffmpeg(self, *args):
        subprocess.run([matting.ffmpeg(), "-y", "-v", "error", *map(str, args)], check=True)

    def picture(self, path):
        raw = subprocess.run([matting.ffmpeg(), "-v", "error", "-i", str(path), "-frames:v", "1", "-sws_flags",
                              "bicubic+accurate_rnd+full_chroma_int+full_chroma_inp", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(270, 480, 3).astype(float)

    def test_colours_stay_the_same_away_from_the_title(self):
        for matrix, reach in (("bt709", "tv"), ("smpte170m", "tv"), ("bt709", "pc")):
            with self.subTest(matrix=matrix, reach=reach):
                path = self.folder / "colour.mp4"
                self.ffmpeg("-i", FACE, "-t", "0.2", "-vf", f"scale=out_color_matrix={matrix}:out_range={reach}",
                            "-c:v", "libx264", "-crf", "12", "-colorspace", matrix, "-color_range", reach, path)
                out = self.run_title(path, text="A", size=5, position="top-left")
                change = self.picture(out["video"]["path"]) - self.picture(path)
                self.assertLess(np.abs(change[60:].mean(axis=(0, 1))).max(), 1)

    def test_late_picture_stays_in_step_with_the_sound(self):
        path = self.folder / "late.mkv"
        self.ffmpeg("-itsoffset", "0.4", "-t", "0.2", "-i", FACE, "-f", "lavfi", "-i", "sine=440:d=0.8",
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-c:a", "aac", path)
        with av.open(self.run_title(path, text="A")["video"]["path"]) as clip:
            first = next(clip.decode(video=0))
            self.assertAlmostEqual(first.time, .4, delta=.05)

    def test_a_clip_cut_without_encoding_is_accepted(self):
        path = self.folder / "cut.mp4"
        self.ffmpeg("-ss", "0.6", "-i", FACE, "-t", "0.4", "-c", "copy", path)
        with av.open(str(path)) as clip:
            count = sum(1 for _ in clip.decode(video=0))
            self.assertLess(count, clip.streams.video[0].frames)       # the file holds pictures that are not shown
        with av.open(self.run_title(path, text="A")["video"]["path"]) as clip:
            self.assertEqual(clip.streams.video[0].frames, count)

    def test_hdr_and_damaged_files_are_refused(self):
        path = self.folder / "hdr.mp4"
        self.ffmpeg("-i", FACE, "-t", "0.2", "-c:v", "libx264", "-bsf:v",
                    "h264_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9", path)
        with self.assertRaisesRegex(adapter.ProviderError, "HDR.*PQ"):
            self.run_title(path)
        path = self.folder / "whole.mkv"
        self.ffmpeg("-i", FACE, "-c", "copy", path)
        path.write_bytes(path.read_bytes()[:-3000])
        with self.assertRaises(adapter.ProviderError):
            self.run_title(path, text="A")
        self.assertFalse((self.folder / "video.mp4").exists())

    def test_no_person_and_times(self):
        path = self.folder / "wall.mp4"
        subprocess.run([matting.ffmpeg(), "-v", "error", "-f", "lavfi", "-i",
                        "color=gray:s=160x96:r=10:d=0.3", str(path)], check=True)
        for settings, reason in [({}, "No person"), (dict(start=1), "Start earlier"),
                                 (dict(start=.2, end=.1), "Invalid times")]:
            with self.assertRaisesRegex(adapter.ProviderError, reason):
                self.run_title(path, **settings)
        path.write_bytes(path.read_bytes()[:50])
        with self.assertRaises(adapter.ProviderError):
            self.run_title(path)

    def test_long_video(self):
        path = self.folder / "long.mp4"
        subprocess.run([matting.ffmpeg(), "-v", "error", "-f", "lavfi", "-i",
                        "color=gray:s=160x96:r=1/10:d=310", str(path)], check=True)
        with self.assertRaisesRegex(adapter.ProviderError, "five minutes"):
            self.run_title(path)


if __name__ == "__main__":
    unittest.main()
