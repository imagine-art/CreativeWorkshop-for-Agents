import json
from fractions import Fraction
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_multicam_clock import source
from mic_sync import Stop
from multicam import align_sources, invoke
from multicam_media import FFMPEG, extract_archive, inspect, render_picture


SETTINGS = {"main_sound": "auto", "switch": "auto", "minimum_shot": 3,
            "reaction_shots": 0, "layout": "cut", "fps": 0}


def make_camera(path, audio, size, fps, color, seconds=14, vfr=False):
    timing = ["-vf", r"select=not(eq(mod(n\,7)\,2))", "-fps_mode", "passthrough"] if vfr else []
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"color={color}:s={size}:r={fps}",
         "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", str(audio), "-t", str(seconds),
         *timing, "-c:v", "libx264", "-threads", "2", "-c:a", "aac", str(path)],
        check=True, capture_output=True)


class RenderTests(unittest.TestCase):
    def test_constant_rate_canvas_trimmed_replay_and_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "sound.f32"
            source(14, 650).tofile(audio)
            a, b = root / "a.mp4", root / "b.mp4"
            make_camera(a, audio, "160x120", "30000/1001", "red")
            make_camera(b, audio, "120x160", "24", "blue", vfr=True)
            source_b = inspect("guest", b, 20)
            source_intervals = {right - left for left, right in zip(source_b.stamps, source_b.stamps[1:])}
            self.assertEqual(source_intervals, {Fraction(1, 24), Fraction(1, 12)})
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.write(a, "a.mp4")
                zipped.write(b, "b.mp4")
            first, second, pair = (root / label for label in ("first", "second", "pair"))
            for folder in (first, second, pair):
                folder.mkdir()
            inputs = {"cameras": {"path": archive}}
            original = invoke(inputs, dict(SETTINGS, fps=23.976), first)
            cut_path = Path(original["cut_list"]["path"])
            report = json.loads(cut_path.read_text(encoding="utf-8"))
            self.assertEqual(report["fps"], "24000/1001")
            self.assertGreater(report["picture_timing_error_max_ms"], 0)
            self.assertLess(report["picture_timing_error_max_ms"], 42)
            video = inspect("output", Path(original["video"]["path"]), 20)
            self.assertEqual(video.shape, (160, 120))
            self.assertEqual(len(video.stamps), report["frames"])
            self.assertEqual({b - a for a, b in zip(video.stamps, video.stamps[1:])},
                             {1 / Fraction(report["fps"])})
            self.assertTrue(video.audio)
            replay = invoke(dict(inputs, edit={"path": cut_path}), SETTINGS, second)
            replay_report = json.loads(Path(replay["cut_list"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(replay_report["cuts"], report["cuts"])
            split = invoke(inputs, dict(SETTINGS, layout="side-by-side"), pair)
            split_report = json.loads(Path(split["cut_list"]["path"]).read_text(encoding="utf-8"))
            self.assertFalse(split_report["replayable"])
            self.assertEqual(split_report["fps"], "30000/1001")
            both = next(cut["frame"] for cut in split_report["cuts"] if cut["angle"] == ["a.mp4", "b.mp4"])
            command = [FFMPEG, "-v", "error", "-i", split["video"]["path"],
                       "-vf", f"select=eq(n\\,{both})", "-frames:v", "1",
                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
            rgb = subprocess.run(command, capture_output=True, check=True).stdout
            left, right = (rgb[(60 * 160 + x) * 3:(60 * 160 + x) * 3 + 3] for x in (40, 120))
            self.assertGreater(left[0], 200)
            self.assertGreater(right[2], 200)

            source(14, 1672).tofile(audio)
            make_camera(b, audio, "120x160", "24", "blue")
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.write(a, "a.mp4")
                zipped.write(b, "b.mp4")
            refused = root / "refused"
            refused.mkdir()
            with self.assertRaisesRegex(Stop, "b.mp4"):
                invoke(inputs, SETTINGS, refused)
            self.assertEqual(list(refused.iterdir()), [])

    def test_a_zip_made_on_a_mac_has_only_the_cameras(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with zipfile.ZipFile(root / "mac.zip", "w") as zipped:
                for name in ("take/a.mov", "__MACOSX/take/._a.mov", "take/._b.mov", ".DS_Store"):
                    zipped.writestr(name, b"x")
            self.assertEqual(list(extract_archive(root / "mac.zip", root)), ["take/a.mov"])

    def test_it_says_why_the_picture_was_not_written(self):
        start = subprocess.Popen

        def stopped(command, **more):
            process = start([sys.executable, "-c", "raise SystemExit('no room on the disk')"], **more)
            process.wait()
            return process

        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(subprocess, "Popen", stopped):
            for shape in ((160, 120), (48, 32)):        # small pictures wait in a buffer until the pipe is closed
                with self.subTest(shape), self.assertRaisesRegex(Stop, "no room on the disk"):
                    render_picture(Path(temporary) / "picture.mp4", {}, [{"frame": 0, "angle": [None, None]}], 0, 5,
                                   Fraction(10), shape, ("unknown",) * 4)

    def test_a_restarted_camera_is_never_the_common_clock(self):
        def clip(name, seconds):
            return SimpleNamespace(name=name, end=seconds, audio=[(0, seconds)])
        restarted = {"a": [clip("a1", 50), clip("a2", 40)], "b": [clip("b1", 30), clip("b2", 60)]}
        with self.assertRaisesRegex(Stop, "nothing ties"):
            align_sources(restarted, [], None, None)

    def test_zip_refuses_traversal_duplicate_symlink_and_expansion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "test.zip"
            link = zipfile.ZipInfo("link")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            for entries, limit, message in (
                ([("../outside.mp4", b"x")], 100, "unsafe"),
                ([("A.mp4", b"x"), ("a.mp4", b"x")], 100, "duplicate"),
                ([(link, b"file.mp4")], 100, "unsafe"),
                ([("file.mp4", b"abcd")], 3, "above"),
            ):
                with zipfile.ZipFile(target, "w", allowZip64=True) as zipped:
                    for name, data in entries:
                        zipped.writestr(name, data)
                with self.subTest(message=message), self.assertRaisesRegex(Stop, message):
                    extract_archive(target, root, limit)
            self.assertEqual([p.name for p in root.iterdir()], ["test.zip"])
            with zipfile.ZipFile(target, "w", allowZip64=True) as zipped:
                with zipped.open("camera.mp4", "w", force_zip64=True) as member:
                    member.write(b"ZIP64 entry")
            files = extract_archive(target, root, 100)
            self.assertEqual(files["camera.mp4"].read_bytes(), b"ZIP64 entry")


if __name__ == "__main__":
    unittest.main()
