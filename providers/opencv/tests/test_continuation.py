"""Synthetic continuations with a known source frame and audio timeline."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import adapter
import continuation
from continuation_media import Clip, Refused, ffmpeg


def shot(count=42, size=(160, 96), speed=2, dark=False):
    width, height = size
    rng = np.random.default_rng(961)
    base = rng.integers(38, 205, (height + 16, width + count * speed + 16, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (7, 7), 1.4)
    # Texture at two scales keeps motion visible after compression and resizing.
    shapes = rng.integers(35, 195, (height // 8 + 3, base.shape[1] // 8 + 3, 3), dtype=np.uint8)
    base = cv2.addWeighted(base, 0.52, cv2.resize(shapes, base.shape[1::-1]), 0.48, 0)
    if dark:
        base = np.rint(base * 0.33).astype(np.uint8)
    return [np.ascontiguousarray(base[8:height + 8, n * speed:n * speed + width]) for n in range(count)]


def shifted(frames):
    return [np.clip(np.rint(frame * np.array([0.87, 1.08, 0.97]) + [18, -14, 23]), 0, 255).astype(np.uint8)
            for frame in frames]


def ff(*args, data=None):
    return subprocess.run([ffmpeg(), "-y", "-nostdin", "-v", "error", "-filter_threads", "1",
                           *map(str, args)], input=data, capture_output=True, check=True).stdout


def write(path, frames, fps="30", quality="16", extra=(), audio=None):
    height, width = frames[0].shape[:2]
    webm = Path(path).suffix == ".webm"
    codec = ("-c:v", "libvpx-vp9", "-b:v", "0", "-deadline", "realtime", "-cpu-used", "6") if webm else (
        "-c:v", "libx264", "-preset", "ultrafast")
    audio_input = ("-f", "lavfi", "-i", audio, "-map", "0:v", "-map", "1:a",
                   "-c:a", "libopus" if webm else "aac") if audio else ()
    ff("-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", fps, "-i", "-",
       *audio_input, *codec, "-threads", "1", "-crf", quality, "-pix_fmt", "yuv420p", *extra, path,
       data=b"".join(frame.tobytes() for frame in frames))
    return str(path)


def click(seconds, duration):
    return f"aevalsrc=if(between(t\\,{seconds}\\,{seconds + 0.007})\\,0.8*sin(6400*t)\\,0):s=48000:d={duration}"


class JoinContinuation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.source = shot()
        cls.first = write(Path(temporary.name) / "first.mp4", cls.source[:18])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def join(self, second, first=None, **settings):
        outputs = continuation.join(first or self.first, second, settings, self.root)
        return outputs, json.loads(Path(outputs["report"]).read_text(encoding="utf-8"))

    def test_known_overlaps_and_color(self):
        for k in (0, 1, 5):
            for color in (False, True):
                with self.subTest(overlap=k, color=color):
                    frames = self.source[18 - k:]
                    second = write(self.root / "following.mp4", shifted(frames) if color else frames,
                                   quality="23" if color else "16")
                    _, report = self.join(second, sound="none")
                    self.assertEqual(report["frames_repeated"], k, report)
                    self.assertEqual(report["frames_skipped"], 0, report)
                    if color:
                        self.assertLessEqual(report["color_step_after"], 0.2 * report["color_step_before"], report)

    def test_untouched_pictures_before_encoding(self):
        second = write(self.root / "following.mp4", shifted(self.source[13:]))
        first, following = Clip(self.first, 24, True), Clip(second, 36, False)
        size = (first.width, first.height)
        with closing(first.pictures(size)) as pictures:
            original = list(pictures)
        with closing(following.pictures(size)) as pictures:
            incoming = list(pictures)
        actual = list(continuation.edit_pictures(first, following, 5, np.ones(3), np.full(3, 17), 1, 0.2))
        self.assertEqual(len(actual), len(original) + len(incoming) - 5)
        np.testing.assert_array_equal(actual[:18], original)
        self.assertFalse(np.array_equal(actual[18], incoming[5]))
        np.testing.assert_array_equal(actual[24:], incoming[11:])

    def test_a_stopped_encoder_is_named(self):
        second = write(self.root / "following.mp4", self.source[18:])
        start = subprocess.Popen

        def stopped(command, **more):
            if more.get("stdin") != subprocess.PIPE:
                return start(command, **more)
            process = start([sys.executable, "-c", ""], **more)
            process.wait()
            return process

        with patch.object(subprocess, "Popen", stopped), self.assertRaisesRegex(Refused, "could not be encoded"):
            self.join(second, sound="none")

    def test_pause_and_steady_motion(self):
        head = self.source[18:]
        paused = [head[0]] * 4 + head
        before = self.source[12:18]
        skipped, _, _ = continuation.pause_at_join(before, paused, 6)
        self.assertEqual(skipped, 4)
        self.assertEqual(continuation.pause_at_join(before, head, 6)[0], 0)

    def test_refuses_unrelated_and_ambiguous_clips(self):
        other = [255 - frame for frame in self.source]
        path = write(self.root / "other.mp4", other)
        with self.assertRaisesRegex(Refused, "do not appear to continue"):
            self.join(path)
        static = [self.source[0]] * 12
        path = write(self.root / "static.mp4", static)
        with self.assertRaisesRegex(Refused, "nothing moves enough") as err:
            self.join(path, first=path)
        self.assertIn("set overlap", err.exception.fix)
        _, report = self.join(path, first=path, overlap=3, sound="none")
        self.assertEqual(report["frames_repeated"], 3)

    def test_still_shots_need_an_explicit_overlap(self):
        flat = write(self.root / "flat.mp4", [np.full((96, 160, 3), 120, np.uint8)] * 20)
        textured = write(self.root / "textured.mp4", [self.source[0]] * 20)
        for path in (flat, textured):
            for limit in (1, 2, 3, 12):
                with self.subTest(path=path, max_overlap=limit):
                    with self.assertRaisesRegex(Refused, "nothing moves enough") as err:
                        self.join(path, first=path, max_overlap=limit, sound="none")
                    self.assertIn("set overlap", err.exception.fix)
            for overlap in (0, 2):
                with self.subTest(path=path, overlap=overlap):
                    outputs, report = self.join(path, first=path, overlap=overlap, sound="none")
                    self.assertEqual((report["frames_repeated"], report["frames_skipped"]), (overlap, 0))
                    with closing(Clip(outputs["video"], 60, False).pictures((160, 96))) as pictures:
                        self.assertEqual(len(list(pictures)), 40 - overlap)

    def test_a_short_search_still_works_when_the_shot_moves(self):
        for overlap in (1, 2):
            second = write(self.root / "following.mp4", self.source[18 - overlap:])
            _, report = self.join(second, max_overlap=overlap, sound="none")
            self.assertEqual(report["frames_repeated"], overlap)

    def test_refuses_rate_shape_hdr_broken_short_and_vfr(self):
        frames = self.source[13:]
        cases = [
            ("rate.mp4", frames, {"fps": "25"}, "frame rates differ"),
            ("shape.mp4", [frame[:, :100] for frame in frames], {}, "aspect ratios"),
            ("hdr.mp4", frames, {"extra": ("-vf", "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc")}, "HDR"),
            ("short.mp4", frames[:2], {}, "fewer than three"),
            ("vfr.mp4", frames, {"extra": ("-vf", "setpts=PTS+3*floor(N/10)", "-fps_mode", "vfr")}, "variable frame rate"),
        ]
        for name, pictures, options, message in cases:
            with self.subTest(name=name):
                path = write(self.root / name, pictures, **options)
                with self.assertRaisesRegex(Refused, message):
                    self.join(path)
        broken = self.root / "broken.mp4"
        broken.write_bytes(b"broken")
        with self.assertRaisesRegex(Refused, "decoded"):
            self.join(str(broken))
        path = self.root / "alpha.mov"
        frame = cv2.cvtColor(frames[0], cv2.COLOR_BGR2BGRA)
        ff("-f", "rawvideo", "-pix_fmt", "bgra", "-s", "160x96", "-r", 30, "-i", "-",
           "-c:v", "png", "-pix_fmt", "rgba", path, data=frame.tobytes() * 4)
        with self.assertRaisesRegex(Refused, "transparency"):
            self.join(str(path))

    def test_audio_choices_priming_and_lengths(self):
        first = write(self.root / "first-audio.mp4", self.source[:18], audio=click(0.25, 0.49))
        head = self.source[13:]
        second = write(self.root / "second-audio.mp4", head[:6] + [head[5]] * 4 + head[6:],
                       audio=click(0.6, 1.5))
        for sound in ("both", "first", "second", "none"):
            with self.subTest(sound=sound):
                result, report = self.join(second, first=first, sound=sound, overlap=5)
                self.assertEqual(report["frames_skipped"], 4)
                if sound == "none":
                    self.assertFalse(Clip(result["video"], 5, False).audio_present())
                    continue
                audio = ff("-i", result["video"], "-map", "0:a:0", "-ac", 1, "-ar", 48000,
                           "-f", "f32le", "-")
                samples = np.abs(np.frombuffer(audio, np.float32))
                first_peak = np.max(samples[11000:13000])
                if sound == "second":
                    self.assertLess(first_peak, 0.02)
                else:
                    self.assertGreater(first_peak, 0.2)
                later = 0.6 + 0.6 - (5 + report["frames_skipped"]) / 30
                peak = (np.argmax(samples[30000:]) + 30000) / 48000
                if sound in ("both", "second"):
                    self.assertLess(abs(peak - later), 0.020)
                else:
                    self.assertLess(np.max(samples[30000:]), 0.02)
        silent = write(self.root / "silent.mp4", self.source[13:])
        result, _ = self.join(silent)
        self.assertFalse(Clip(result["video"], 5, False).audio_present())

    def test_rotation_time_bases_and_nonzero_start(self):
        expected = self.source[13:]
        for timescale in (600, 90000):
            with self.subTest(timescale=timescale):
                path = self.root / "ادامه نما.mov"
                rotated = [cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) for frame in expected]
                temp = write(self.root / "sideways.mov", rotated)
                ff("-display_rotation", 90, "-i", temp, "-c", "copy", "-video_track_timescale", timescale,
                   "-output_ts_offset", "0.4", path)
                clip = Clip(str(path), 5, False)
                self.assertEqual((clip.width, clip.height), (160, 96))
                self.assertAlmostEqual(float(clip.start), 0.4)
                result, report = self.join(str(path), sound="none")
                self.assertEqual(report["frames_repeated"], 5, report)
                self.assertEqual(Clip(result["video"], 5, False).count, len(self.source))

    def test_determinism(self):
        second = write(self.root / "second.mp4", self.source[13:])
        params = {"capability": "video.timeline.join-continuation@1",
                  "inputs": {"video": {"path": self.first}, "following": {"path": second}},
                  "output_dir": str(self.root)}
        digests = []
        for _ in range(2):
            outputs = adapter.invoke(params)["outputs"]
            self.assertEqual({port: item["format"] for port, item in outputs.items()},
                             {"video": "mp4", "report": "json"})
            digests.append([hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
                            for item in outputs.values()])
        self.assertEqual(*digests)

    def quiet(self, kind, count=30):
        """A still camera with one small moving subject, a gentle zoom, or nothing moving at all."""
        random = np.random.default_rng(3)
        room = cv2.GaussianBlur(random.integers(0, 255, (180, 320, 3), np.uint8), (0, 0), 4)
        room = cv2.normalize(room, None, 40, 210, cv2.NORM_MINMAX)
        face = cv2.GaussianBlur(random.integers(0, 255, (72, 56, 3), np.uint8), (0, 0), 2)
        face = cv2.normalize(face, None, 20, 240, cv2.NORM_MINMAX)
        frames = []
        for index in range(count):
            frame = room.copy()
            if kind == "speaker":
                place = np.float32([[1, 0, 130 + 4 * np.sin(index / 9)], [0, 1, 50 + 3 * np.sin(index / 6)]])
                cv2.warpAffine(face, place, (320, 180), dst=frame, borderMode=cv2.BORDER_TRANSPARENT)
            elif kind == "zoom":
                turn = cv2.getRotationMatrix2D((160, 90), 0, 1.1 + 0.005 * index)
                frame = cv2.warpAffine(room, turn, (320, 180), flags=cv2.INTER_CUBIC)
            frames.append(np.clip(frame + random.normal(0, 1, frame.shape), 0, 255).astype(np.uint8))
        return frames

    def test_quiet_shots_with_small_motion(self):
        for kind in ("speaker", "zoom"):
            frames = self.quiet(kind)
            first = write(self.root / f"{kind}.mp4", frames[:16], fps="24")
            for repeated in (0, 1, 5):
                with self.subTest(kind=kind, repeated=repeated):
                    second = write(self.root / f"{kind}{repeated}.mp4", shifted(frames[16 - repeated:]), fps="24")
                    _, report = self.join(second, first=first, sound="none")
                    self.assertEqual(report["frames_repeated"], repeated, report)

    def test_still_shot_and_backwards_motion_are_refused(self):
        frames = self.quiet("still")
        first = write(self.root / "still.mp4", frames[:16])
        with self.assertRaisesRegex(Refused, "nothing moves enough"):
            self.join(write(self.root / "still-next.mp4", frames[12:]), first=first)
        backwards = write(self.root / "backwards.mp4", self.source[4:17][::-1])
        with self.assertRaisesRegex(Refused, "do not appear to continue"):
            self.join(backwards)

    def test_slightly_uneven_frame_times_become_even(self):
        uneven = write(self.root / "uneven.mp4", self.source[13:], extra=(
            "-vf", "settb=1/90000,setpts='N*3000+400*mod(N,2)'", "-fps_mode", "passthrough",
            "-enc_time_base", "1/90000", "-video_track_timescale", "90000"))
        _, report = self.join(uneven, sound="none")
        self.assertEqual(report["frames_repeated"], 5)
        self.assertIn("uneven", report["warnings"][0])

    def test_no_settle_time_leaves_the_colour_alone(self):
        incoming = shifted(self.source[13:])
        second = Clip(write(self.root / "colour.mp4", incoming), 24, keep_tail=False)
        first = Clip(self.first, 24, keep_tail=True)
        _, report = self.join(second.path, first=first.path, settle=0, sound="none")
        self.assertAlmostEqual(report["color_step_before"], report["color_step_after"], delta=0.5)

    def test_dark_slow_clip_without_repeated_pictures(self):
        source = shot(speed=1, dark=True)
        first = write(self.root / "dark.mov", source[:18], fps="25")
        second = write(self.root / "following.webm", shifted(source[18:]), fps="25")
        _, report = self.join(second, first=first, sound="none")
        self.assertEqual(report["frames_repeated"], 0, report)

    def test_preserves_pixel_shape_and_tags_when_resizing(self):
        tagged = ("-vf", "setsar=4/3,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709")
        first = write(self.root / "tagged.mp4", self.source[:18], extra=tagged)
        larger = [cv2.resize(frame, (200, 120)) for frame in self.source[13:]]
        second = write(self.root / "larger.mp4", larger, extra=tagged)
        outputs, report = self.join(second, first=first, sound="none")
        self.assertEqual(report["frames_repeated"], 5, report)
        source = Clip(first, 5, False)
        actual = Clip(outputs["video"], 5, False)
        self.assertEqual((actual.width, actual.height, actual.sar, actual.fps),
                         (source.width, source.height, source.sar, source.fps))
        self.assertEqual(actual.tags, source.tags)
        self.assertEqual(actual.tags["color_primaries"], "bt709")


if __name__ == "__main__":
    unittest.main()
