"""Tests for video.transition.object-wipe."""
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import object_wipe


def bar_clip(frames=28, width=160, height=120, step=8, stop=None, vertical=False):
    pictures = []
    truth = []
    for index in range(frames):
        picture = np.zeros((height, width, 3), np.uint8)
        picture[:] = (20, 30, 40)
        travel = -18 + index * step
        if stop is not None:
            travel = min(travel, stop)
        truth.append(travel)
        if vertical:
            y0, y1 = max(0, travel), min(height, travel + 18)
            if y1 > y0:
                cv2.rectangle(picture, (0, y0), (width - 1, y1 - 1), (240, 240, 240), -1)
        else:
            x0, x1 = max(0, travel), min(width, travel + 18)
            if x1 > x0:
                cv2.rectangle(picture, (x0, 0), (x1 - 1, height - 1), (240, 240, 240), -1)
        pictures.append(picture)
    return pictures, truth


def solid_clip(color, frames=28, width=160, height=120):
    picture = np.zeros((height, width, 3), np.uint8)
    picture[:] = color
    return [picture.copy() for _ in range(frames)]


def write_clip(path, frames, fps=12, sound=False):
    height, width = frames[0].shape[:2]
    even = width % 2 == 0 and height % 2 == 0
    pix = "yuv420p" if even else "yuv444p"
    args = [object_wipe.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", pix, path]
    process = subprocess.Popen(args, stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("could not write the test clip")
    if sound:
        sounded = path + ".sound.mp4"
        subprocess.run([object_wipe.ffmpeg(), "-y", "-v", "error", "-i", path, "-f", "lavfi",
                        "-i", "sine=frequency=440:duration=4", "-c:v", "copy", "-c:a", "aac",
                        "-shortest", sounded], check=True)
        os.replace(sounded, path)


def read_frames(path):
    video = object_wipe.open_video(path)
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(frame)
    video.release()
    return frames


def probe(path):
    return subprocess.run([object_wipe.ffmpeg(), "-hide_banner", "-i", path],
                          capture_output=True, text=True).stderr


def from_next(pixel):
    return pixel[2] > 140 and pixel[0] < 80


class ObjectWipe(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def pair(self, first, second, name="a"):
        left = os.path.join(self.folder, name + ".mp4")
        right = os.path.join(self.folder, name + "-next.mp4")
        write_clip(left, first)
        write_clip(right, second)
        return left, right

    def test_no_next_pixel_ahead_of_the_bar(self):
        first, truth = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)))
        out = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": False, "sound": False}, self.folder)
        frames = read_frames(out)
        self.assertEqual(len(frames), len(first))
        for index, travel in enumerate(truth):
            if travel >= 160:
                continue
            edge = max(0, travel)
            row = frames[index][60]
            for column in range(160):
                if column >= edge and not (travel <= column < travel + 18):
                    self.assertFalse(from_next(row[column]), f"frame {index} column {column}")

    def test_the_end_comes_from_the_next_clip(self):
        first, _ = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)))
        out = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": False, "sound": False}, self.folder)
        last = read_frames(out)[-1]
        self.assertTrue(np.all(last[:, :, 2] > 140))
        self.assertTrue(np.all(last[:, :, 0] < 80))

    def test_copying_the_first_clip_would_fail_the_end_check(self):
        first, _ = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)))
        out = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": False, "sound": False}, self.folder)
        last = read_frames(out)[-1]
        source = read_frames(left)[-1]
        self.assertFalse(np.array_equal(last, source))
        self.assertGreater(float(last[:, :, 2].mean()), float(source[:, :, 2].mean()) + 40)

    def test_a_bar_that_stops_halfway_is_refused(self):
        first, _ = bar_clip(stop=40)
        left, right = self.pair(first, solid_clip((0, 0, 220)))
        with self.assertRaises(object_wipe.Unsuitable) as caught:
            object_wipe.apply(left, right, {"blur_match": False}, self.folder)
        self.assertIn("never crossed the whole frame", str(caught.exception))
        self.assertIn("of 160", str(caught.exception))

    def test_a_marked_box_tracks_the_bar(self):
        first, truth = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)))
        # Frame 4 is the first frame where the bar is fully inside: x = -18 + 4*8 = 14.
        out = object_wipe.apply(left, right, {
            "object": "14 0 18 120 at 0.333",
            "edge_softness": 0,
            "blur_match": False,
            "sound": False,
        }, self.folder)
        last = read_frames(out)[-1]
        self.assertTrue(np.all(last[:, :, 2] > 140))

    def test_a_downward_bar_reveals_the_next_clip(self):
        first, _ = bar_clip(vertical=True, width=120, height=160)
        second = solid_clip((0, 0, 220), width=120, height=160)
        left, right = self.pair(first, second, "down")
        out = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": False, "sound": False}, self.folder)
        last = read_frames(out)[-1]
        self.assertEqual(last.shape[0], 160)
        self.assertTrue(np.all(last[:, :, 2] > 140))

    def test_sound_length_matches_the_picture(self):
        first, _ = bar_clip()
        left = os.path.join(self.folder, "sound.mp4")
        right = os.path.join(self.folder, "sound-next.mp4")
        write_clip(left, first, sound=True)
        write_clip(right, solid_clip((0, 0, 220)))
        out = object_wipe.apply(left, right, {"blur_match": False, "sound": True}, self.folder)
        text = probe(out)
        self.assertIn("Audio:", text)
        self.assertEqual(len(read_frames(out)), 28)
        def seconds(blob):
            stamp = blob.split("Duration:")[1].split(",")[0].strip()
            hours, minutes, secs = stamp.split(":")
            return int(hours) * 3600 + int(minutes) * 60 + float(secs)
        self.assertLessEqual(abs(seconds(text) - seconds(probe(left))), 1 / 12 + 0.05)

    def test_sound_can_be_dropped(self):
        first, _ = bar_clip()
        left = os.path.join(self.folder, "drop.mp4")
        right = os.path.join(self.folder, "drop-next.mp4")
        write_clip(left, first, sound=True)
        write_clip(right, solid_clip((0, 0, 220)))
        out = object_wipe.apply(left, right, {"blur_match": False, "sound": False}, self.folder)
        self.assertNotIn("Audio:", probe(out))

    def test_a_short_clip_is_refused(self):
        first, _ = bar_clip(frames=2)
        left, right = self.pair(first, solid_clip((0, 0, 220), frames=2), "short")
        with self.assertRaises(object_wipe.Unsuitable):
            object_wipe.scan_object(left, "auto")

    def test_different_sizes_are_refused(self):
        first, _ = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220), width=80, height=60), "size")
        with self.assertRaises(object_wipe.Unsuitable):
            object_wipe.apply(left, right, {"blur_match": False}, self.folder)

    def test_odd_size_is_kept(self):
        first, _ = bar_clip(width=161, height=121)
        left, right = self.pair(first, solid_clip((0, 0, 220), width=161, height=121), "odd")
        out = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": False, "sound": False}, self.folder)
        frame = read_frames(out)[0]
        self.assertEqual(frame.shape[1], 161)
        self.assertEqual(frame.shape[0], 121)

    def test_small_frames_keep_their_size(self):
        first, _ = bar_clip(width=64, height=48, step=4)
        left, right = self.pair(first, solid_clip((0, 0, 220), width=64, height=48), "small")
        out = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": False, "sound": False}, self.folder)
        frame = read_frames(out)[-1]
        self.assertEqual(frame.shape[1], 64)
        self.assertEqual(frame.shape[0], 48)

    def test_a_unicode_path_with_spaces(self):
        folder = tempfile.mkdtemp(prefix="météo Größe ")
        first, _ = bar_clip()
        left = os.path.join(folder, "prise été.mp4")
        right = os.path.join(folder, "suite été.mp4")
        write_clip(left, first)
        write_clip(right, solid_clip((0, 0, 220)))
        out = object_wipe.apply(left, right, {"blur_match": False, "sound": False}, folder)
        self.assertTrue(os.path.isfile(out))

    def test_a_rotated_phone_clip_is_read_upright(self):
        first, _ = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)), "phone")
        turned = os.path.join(self.folder, "turned.mp4")
        turned_next = os.path.join(self.folder, "turned-next.mp4")
        for source, dest in ((left, turned), (right, turned_next)):
            subprocess.run([object_wipe.ffmpeg(), "-y", "-v", "error", "-display_rotation", "90",
                            "-i", source, "-c", "copy", dest], check=True)
        frames = read_frames(turned)
        self.assertEqual(frames[0].shape[0], 160)
        self.assertEqual(frames[0].shape[1], 120)
        out = object_wipe.apply(turned, turned_next, {"blur_match": False, "sound": False}, self.folder)
        result = read_frames(out)
        self.assertEqual(result[0].shape[0], 160)
        self.assertEqual(result[0].shape[1], 120)

    def test_variable_frame_rate_keeps_the_frame_count(self):
        first, _ = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)), "vfr")
        stamps = [index / 12 for index in range(len(first))]
        for index in range(10, len(stamps)):
            stamps[index] += 0.08
        varied = os.path.join(self.folder, "varied.mp4")
        sink = object_wipe.FrameSink(varied, (160, 120), 12, stamps)
        for frame in first:
            sink.add(frame)
        sink.close()
        self.assertTrue(object_wipe.uneven_rate(object_wipe.frame_times(varied)))
        out = object_wipe.apply(varied, right, {"blur_match": False, "sound": False}, self.folder)
        self.assertEqual(len(read_frames(out)), len(first))
        self.assertTrue(object_wipe.uneven_rate(object_wipe.frame_times(out)))

    def test_only_a_few_frames_are_held(self):
        first, _ = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)), "held")
        object_wipe.apply(left, right, {"blur_match": False, "sound": False}, self.folder)
        self.assertLessEqual(object_wipe.PEAK_HELD, 3)

    def test_a_picture_above_the_limit_is_refused(self):
        with self.assertRaises(object_wipe.Unsuitable):
            object_wipe.check_size(4000, 3000)

    def test_softness_changes_the_edge(self):
        first, _ = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)), "soft")
        hard = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": False, "sound": False},
                                 os.path.join(self.folder, "hard"))
        soft = object_wipe.apply(left, right, {"edge_softness": 12, "blur_match": False, "sound": False},
                                 os.path.join(self.folder, "soft"))
        self.assertFalse(np.array_equal(read_frames(hard)[10], read_frames(soft)[10]))

    def test_blur_match_changes_a_sharp_next_clip(self):
        first, _ = bar_clip()
        sharp = []
        for _ in range(28):
            picture = np.zeros((120, 160, 3), np.uint8)
            picture[::2, ::2] = (0, 0, 220)
            picture[1::2, 1::2] = (0, 0, 40)
            sharp.append(picture)
        left, right = self.pair(first, sharp, "blur")
        plain = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": False, "sound": False},
                                  os.path.join(self.folder, "plain"))
        matched = object_wipe.apply(left, right, {"edge_softness": 0, "blur_match": True, "sound": False},
                                    os.path.join(self.folder, "matched"))
        self.assertFalse(np.array_equal(read_frames(plain)[-1], read_frames(matched)[-1]))

    def test_the_same_clips_give_the_same_frames(self):
        first, _ = bar_clip()
        left, right = self.pair(first, solid_clip((0, 0, 220)), "same")
        one = object_wipe.apply(left, right, {"blur_match": False, "sound": False}, os.path.join(self.folder, "one"))
        two = object_wipe.apply(left, right, {"blur_match": False, "sound": False}, os.path.join(self.folder, "two"))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(read_frames(one), read_frames(two))))

    def test_next_starts_at_shifts_the_next_clip(self):
        first, _ = bar_clip()
        second = []
        for index in range(40):
            picture = np.zeros((120, 160, 3), np.uint8)
            picture[:] = (0, 0, 40 + index * 4)
            second.append(picture)
        left, right = self.pair(first, second, "shift")
        early = object_wipe.apply(left, right, {"next_starts_at": 0, "blur_match": False, "sound": False, "edge_softness": 0},
                                  os.path.join(self.folder, "early"))
        late = object_wipe.apply(left, right, {"next_starts_at": 0.5, "blur_match": False, "sound": False, "edge_softness": 0},
                                 os.path.join(self.folder, "late"))
        self.assertFalse(np.array_equal(read_frames(early)[-1], read_frames(late)[-1]))


if __name__ == "__main__":
    unittest.main()
