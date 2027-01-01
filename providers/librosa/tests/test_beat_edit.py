"""Tests for video.timeline.beat-edit. The music is a click track, so where every beat falls is known exactly."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

import imageio_ffmpeg
import numpy as np
import soundfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import beat_edit  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE, FIRST = 44100, 0.5
STILL, LIVELY = (4, 8), 20              # the clips move only from second 4 to 8 of 20


def clicks(seconds, bpm, levels=(0.8,)):
    """A drum on every beat and a bass on every fourth; `levels` are the volumes of equal parts of the song."""
    sound, n = np.zeros(round(seconds * RATE)), round(0.08 * RATE)
    t = np.arange(n) / RATE
    drum = np.random.default_rng(1).normal(size=n) * np.exp(-t / 0.012) * 0.4
    bass = np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.03)
    beat = 0
    while (at := round((FIRST + beat * 60 / bpm) * RATE)) + n < len(sound):
        level = levels[min(len(levels) - 1, at * len(levels) // len(sound))]
        sound[at:at + n] += level * (drum + (bass if beat % 4 == 0 else 0))
        beat += 1
    return sound * 0.9


def video(path, seconds=LIVELY, size=(160, 90), fps=30, frame=None, tone=0, extra=()):
    """A clip of which frame(n, height, width) gives the brightness."""
    width, height = size

    def bar(n, high, wide):             # a bright bar that walks only while the clip is lively
        picture = np.full((high, wide), 60, np.uint8)
        moved = int(np.clip(n / fps, *STILL) * fps) - STILL[0] * fps
        left = moved * 5 % (wide - 30)
        picture[10:high - 10, left:left + 30] = 220
        return picture

    raw = b"".join((frame or bar)(n, height, width).tobytes() for n in range(round(seconds * fps)))
    sound = ["-f", "lavfi", "-i", f"sine={tone}:d={seconds}", "-c:a", "aac"] if tone else []
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "gray", "-video_size", f"{width}x{height}",
                    "-framerate", str(fps), "-i", "-", *sound, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
                    "-pix_fmt", "yuv420p", *extra, path], input=raw, check=True)


def frames(path, width, height):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:v", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width)


def track(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:a", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4")


def level(sound, hz):
    """How loud one tone is."""
    t = np.arange(len(sound)) / RATE
    return 2 * abs(np.mean(sound * np.exp(-2j * np.pi * hz * t)))


class BeatEditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(shared.cleanup)
        cls.shared = shared.name
        video(cls.shared + "/bar.mp4", tone=440)
        cls.bars = cls.pack("bars.zip", {f"{n}.mp4": "bar.mp4" for n in (1, 2, 3, 10)})

    @classmethod
    def pack(cls, name, files):
        path = os.path.join(cls.shared, name)
        with zipfile.ZipFile(path, "w") as archive:
            for inside, file in files.items():
                archive.write(os.path.join(cls.shared, file), inside)
        return path

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def song(self, sound):
        soundfile.write(os.path.join(self.tmp, "song.wav"), sound, RATE)
        return os.path.join(self.tmp, "song.wav")

    def edit(self, sound, clips=None, change=None, **settings):
        inputs = {"clips": {"path": clips or self.bars}, "audio": {"path": self.song(sound)}}
        if change is not None:
            inputs["edit"] = {"path": os.path.join(self.tmp, "changed.json")}
            with open(inputs["edit"]["path"], "w", encoding="utf-8") as f:
                json.dump(change, f)
        out = beat_edit.edit(inputs, settings, self.tmp)
        with open(out["cut_list"]["path"], encoding="utf-8") as f:
            return out["video"]["path"], json.load(f)

    def refused(self, code, *args, **settings):
        with self.assertRaises(beat_edit.Stop) as caught:
            self.edit(*args, **settings)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)

    def off_beat(self, report, bpm):
        """Seconds between every cut and the true beat next to it."""
        beats = (np.array([cut["start"] for cut in report["cuts"][1:]]) - FIRST) * bpm / 60
        return (beats - np.round(beats)) * 60 / bpm

    def test_every_cut_is_within_a_frame_of_a_beat(self):
        for bpm in (84, 120, 143):
            _, report = self.edit(clicks(24, bpm), pace="fast")
            self.assertGreater(len(report["cuts"]), 5)
            self.assertLess(np.abs(self.off_beat(report, bpm)).max(), 1 / 30, bpm)
            self.assertLess(abs(report["tempo"] / bpm - 1), 0.02)

    def test_a_held_bass_note_does_not_move_the_beat(self):
        song = clicks(16, 100, (0.15,)) + 0.4 * np.sin(2 * np.pi * 70 * np.arange(16 * RATE) / RATE)
        _, report = self.edit(song, pace="fast")
        self.assertLess(np.abs(self.off_beat(report, 100)).max(), 1 / 30)

    def test_a_song_that_begins_on_its_first_beat(self):
        _, report = self.edit(clicks(16, 100)[round(FIRST * RATE):], pace="fast")
        off = np.array([cut["start"] for cut in report["cuts"][1:]]) / 0.6
        self.assertLess(np.abs(off - np.round(off)).max() * 0.6, 1 / 30)

    def test_nothing_drifts_in_three_minutes_at_an_uneven_frame_rate(self):
        still = os.path.join(self.shared, "ntsc.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=30000/1001:d=100", "-c:v", "libx264",
                        "-preset", "ultrafast", "-pix_fmt", "yuv420p", still], check=True)
        path, report = self.edit(clicks(190, 97.3), self.pack("ntsc.zip", {"a.mp4": "ntsc.mp4", "b.mp4": "ntsc.mp4"}), beats_per_cut=4)
        off = self.off_beat(report, 97.3)
        self.assertGreater(report["cuts"][-1]["start"], 180)
        self.assertLess(np.abs(off).max(), 1001 / 30000)
        self.assertLess(abs(off[-20:].mean() - off[:20].mean()), 0.01)
        self.assertEqual(report["fps"], "30000/1001")
        self.assertEqual(len(frames(path, 64, 36)), report["frames"])
        self.assertLess(abs(len(track(path)) / RATE - report["frames"] * 1001 / 30000), 0.05)

    def test_strong_music_is_cut_faster_and_no_shot_is_too_short(self):
        _, report = self.edit(clicks(36, 120, (0.05, 0.25, 0.8)))
        lengths = lambda low, high: np.mean([c["end"] - c["start"] for c in report["cuts"][1:-1] if low <= c["start"] < high])
        self.assertGreater(lengths(0, 9), 1.8 * lengths(26, 36))
        _, report = self.edit(clicks(20, 170), pace="fast", beats_per_cut=1, shortest_shot=0.6)
        self.assertGreaterEqual(min(c["end"] - c["start"] for c in report["cuts"]), 0.6 - 1e-3)

    def test_cuts_as_far_apart_as_the_shortest_shot_are_all_made(self):
        """0.4 seconds are 9.6 frames at 24 fps, so the shots take turns at 10 and 9 frames and none is left out."""
        for fps, wanted in ((24, [10, 9, 10, 9, 10]), (25, [10] * 5), (30, [12] * 5)):
            with self.subTest(fps=fps):
                video(f"{self.shared}/even{fps}.mp4", seconds=9, fps=fps)
                pack = self.pack(f"even{fps}.zip", {"a.mp4": f"even{fps}.mp4"})
                _, report = self.edit(clicks(10, 120), pack, seconds_per_cut=0.4, length=2)
                starts = [round(cut["start"] * fps) for cut in report["cuts"]] + [2 * fps]
                self.assertEqual(np.diff(starts).tolist(), wanted)

    def test_the_moving_part_of_a_clip_is_used_and_nothing_twice(self):
        path, report = self.edit(clicks(13, 120), beats_per_cut=4, length=8)
        for cut in report["cuts"]:
            if cut["end"] - cut["start"] > 1:
                self.assertGreater(cut["from"], STILL[0] - 0.3)
                self.assertLess(cut["from"] + cut["end"] - cut["start"], STILL[1] + 0.3)
        _, report = self.edit(clicks(60, 120), beats_per_cut=8)
        for name in {cut["clip"] for cut in report["cuts"]}:
            parts = sorted((c["from"], c["from"] + c["end"] - c["start"]) for c in report["cuts"] if c["clip"] == name)
            self.assertTrue(all(b[0] >= a[1] - 1e-3 for a, b in zip(parts, parts[1:])))
        self.assertTrue(all(a["clip"] != b["clip"] for a, b in zip(report["cuts"], report["cuts"][1:])))

    def test_the_picture_is_the_one_the_cut_list_names(self):
        for n, base in enumerate((40, 150)):
            video(f"{self.shared}/grey{n}.mp4", 12, (64, 36), frame=lambda k, high, wide: np.full((high, wide), base + k // 6, np.uint8))
        path, report = self.edit(clicks(12, 120), self.pack("greys.zip", {"a.mp4": "grey0.mp4", "b.mp4": "grey1.mp4"}), length=9.5)
        shown = frames(path, 64, 36).mean(axis=(1, 2))
        self.assertEqual(len(shown), 285)
        for cut in report["cuts"]:
            base = 40 if cut["clip"] == "a.mp4" else 150
            self.assertAlmostEqual(shown[cut["frame"]], base + round(cut["from"] * 30) // 6, delta=2.5)
            self.assertAlmostEqual(shown[round(cut["end"] * 30) - 1],
                                   base + (round((cut["from"] + cut["end"] - cut["start"]) * 30) - 1) // 6, delta=2.5)

    def test_a_shot_begins_with_the_named_frame_and_shows_it_once(self):
        video(f"{self.shared}/steps.mp4", 6, (64, 36), frame=lambda k, high, wide: np.full((high, wide), 30 + k % 40 * 5, np.uint8))
        clips, sound = self.pack("steps.zip", {"a.mp4": "steps.mp4"}), clicks(12, 120)
        _, report = self.edit(sound, clips, length=4)
        for first, begin in ((20, 0.6667), (23, 0.7434), (23, 0.75), (23, 0.7567)):     # frame 20 begins at 0.66667
            path, _ = self.edit(sound, clips, {**report, "cuts": [{"start": 0, "clip": "a.mp4", "from": begin}]})
            shown = np.round((frames(path, 64, 36)[:4].mean(axis=(1, 2)) - 30) / 5)
            self.assertEqual(shown.tolist(), [first, first + 1, first + 2, first + 3])

    def test_order_of_the_clips(self):
        _, report = self.edit(clicks(20, 120), beats_per_cut=4, length=8)
        self.assertEqual([cut["clip"] for cut in report["cuts"][:4]], ["1.mp4", "2.mp4", "3.mp4", "10.mp4"])
        video(self.shared + "/still.mp4", 20, frame=lambda n, high, wide: np.tile(np.arange(wide, dtype=np.uint8), (high, 1)))
        mixed = self.pack("mixed.zip", {"a.mp4": "bar.mp4", "b.mp4": "still.mp4"})
        _, report = self.edit(clicks(24, 120, (0.05, 0.8)), mixed, order="energy", length=20, beats_per_cut=16)
        self.assertEqual(report["cuts"][0]["clip"], "b.mp4")

    def test_a_changed_cut_list_is_followed(self):
        song = clicks(12, 120)
        first, report = self.edit(song, length=8, beats_per_cut=4)
        before = frames(first, 160, 90).copy()
        again, same = self.edit(song, change=report)
        self.assertEqual([(c["clip"], c["frame"]) for c in same["cuts"]], [(c["clip"], c["frame"]) for c in report["cuts"]])
        np.testing.assert_array_equal(frames(again, 160, 90), before)
        report["cuts"][1].update(clip="10.mp4", start=1.2, **{"from": 12.0})
        _, changed = self.edit(song, change=report)
        self.assertEqual((changed["cuts"][1]["clip"], changed["cuts"][1]["frame"], changed["cuts"][1]["from"]), ("10.mp4", 36, 12.0))
        for change, code in (({"start": 0}, "edit.order"), ({"clip": "9.mp4"}, "edit.unknown-clip"), ({"from": 19.9}, "edit.clip-too-short")):
            broken = json.loads(json.dumps(report))
            broken["cuts"][1].update(change)
            self.refused(code, song, change=broken)
        self.refused("edit.broken", song, change={"cuts": []})

    def test_music_starts_where_asked_and_own_sound_is_kept_on_request(self):
        song = clicks(20, 120)
        path, report = self.edit(song, start_at=5.25, length=6)
        for cut in report["cuts"][1:]:
            beats = (cut["start"] + 5.25 - FIRST) * 2
            self.assertLess(abs(beats - round(beats)) / 2, 1 / 30)
        first = np.argmax(np.abs(track(path)) > 0.05) / RATE
        self.assertAlmostEqual(first, 0.25, delta=0.02)
        self.assertLess(level(track(path), 440), 0.01)
        path, _ = self.edit(song * 0.2, start_at=5.25, length=6, keep_sound=1)
        self.assertGreater(level(track(path), 440), 0.05)

    def test_shapes_and_turned_clips(self):
        path, report = self.edit(clicks(8, 120), aspect="9:16", length=3)
        self.assertEqual((report["width"], report["height"]), (90, 160))
        self.assertGreater(frames(path, 90, 160).max(), 180)
        _, report = self.edit(clicks(8, 120), aspect="1:1", fit="contain", length=3)
        self.assertEqual((report["width"], report["height"]), (90, 90))
        subprocess.run([FFMPEG, "-v", "error", "-y", "-display_rotation", "90", "-i", self.shared + "/bar.mp4", "-c", "copy",
                        self.shared + "/turned.mp4"], check=True)
        _, report = self.edit(clicks(8, 120), self.pack("turned.zip", {"t.mp4": "turned.mp4", "u.mp4": "turned.mp4"}), length=3)
        self.assertEqual((report["width"], report["height"]), (90, 160))

    def test_a_cut_inside_a_clip_is_never_shown(self):
        noise = np.random.default_rng(2).integers(0, 255, (2, 9, 16), np.uint8)
        video(self.shared + "/two.mp4", 10, frame=lambda n, high, wide: np.kron(noise[int(n >= 135)], np.ones((10, 10), np.uint8)))
        _, report = self.edit(clicks(14, 120), self.pack("two.zip", {"a.mp4": "two.mp4", "b.mp4": "two.mp4"}), beats_per_cut=4)
        for cut in report["cuts"]:
            self.assertFalse(cut["from"] < 4.5 - 1 / 60 and cut["from"] + cut["end"] - cut["start"] > 4.5 + 1 / 60, cut)

    def test_refusals(self):
        hiss = np.random.default_rng(3).normal(size=20 * RATE) * 0.1
        self.refused("audio.no-steady-beat", hiss)
        hits, one = np.zeros(20 * RATE), clicks(1, 60)[RATE // 2:RATE // 2 + 4000]
        for at in np.random.default_rng(4).uniform(0, 19, 60):
            hits[int(at * RATE):int(at * RATE) + 4000] += one
        self.refused("audio.no-steady-beat", hits)
        self.refused("audio.no-steady-beat", np.sin(np.arange(20 * RATE) * 0.03) * 0.3)
        _, report = self.edit(hiss, seconds_per_cut=2, length=8)
        self.assertEqual([cut["start"] for cut in report["cuts"]], [0, 2, 4, 6])
        self.assertIn("0.3", self.refused("video.shots-too-short", hiss, seconds_per_cut=0.3, length=6))
        _, report = self.edit(hiss, seconds_per_cut=0.3, shortest_shot=0.3, length=3)
        self.assertEqual(len(report["cuts"]), 10)
        self.assertIn("without showing anything twice", self.refused("video.not-enough-footage", clicks(100, 120), length=95))
        self.refused("audio.too-short", clicks(10, 120), length=30)
        self.refused("audio.start-after-end", clicks(10, 120), start_at=12)
        self.refused("audio.silent", np.zeros(10 * RATE))
        with open(self.shared + "/broken.mp4", "wb") as f:
            f.write(b"no video" * 50)
        self.assertIn("b.mp4", self.refused("video.unreadable", clicks(10, 120), self.pack("b.zip", {"b.mp4": "broken.mp4"})))
        self.refused("archive.no-clips", clicks(10, 120), self.pack("t.zip", {"notes.txt": "broken.mp4"}))
        self.refused("archive.broken", clicks(10, 120), os.path.join(self.shared, "broken.mp4"))


if __name__ == "__main__":
    unittest.main()
