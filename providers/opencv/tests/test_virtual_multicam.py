"""Tests for video.timeline.virtual-multicam."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import virtual_multicam as multicam

FACE_CLIP = os.path.join(os.path.dirname(__file__), "..", "..", "..", "conformance", "fixtures", "video", "face.mp4")


def face_crop():
    video = cv2.VideoCapture(FACE_CLIP)
    ok, frame = video.read()
    video.release()
    if not ok:
        raise RuntimeError("the face fixture could not be read")
    crop = frame[39:159, 43:128]
    return cv2.resize(crop, (90, 120), interpolation=cv2.INTER_CUBIC)


def talk_clip(frames=48, switch=24, speakers=2):
    face = face_crop()
    pictures = []
    for index in range(frames):
        canvas = np.zeros((240, 480, 3), np.uint8)
        canvas[:] = (30, 30, 30)
        copies = [face.copy() for _ in range(speakers)]
        mouth = 3 if index % 2 == 0 else 11
        active = 0 if index < switch else min(1, speakers - 1)
        cv2.ellipse(copies[active], (45, 62), (11, mouth), 0, 0, 360, (10, 10, 20), -1)
        places = [40, 350, 200, 120, 280]
        for copy, x in zip(copies, places):
            canvas[60:180, x:x + 90] = copy
        pictures.append(canvas)
    return pictures


def write_clip(path, frames, fps=12, sound=True):
    height, width = frames[0].shape[:2]
    args = [multicam.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]
    process = subprocess.Popen(args, stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("could not write the test clip")
    if sound:
        sounded = path + ".sound.mp4"
        subprocess.run([multicam.ffmpeg(), "-y", "-v", "error", "-i", path, "-f", "lavfi",
                        "-i", "sine=frequency=440:duration=6", "-c:v", "copy", "-c:a", "aac",
                        "-shortest", sounded], check=True)
        os.replace(sounded, path)


def read_frames(path):
    video = multicam.open_video(path)
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(frame)
    video.release()
    return frames


class VirtualMulticam(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.path = os.path.join(self.folder, "talk.mp4")
        write_clip(self.path, talk_clip())

    def test_the_speaker_choice_is_at_least_ninety_percent_right(self):
        info = multicam.scan(self.path)
        right = 0
        for index, speaker in enumerate(info["speakers"]):
            if speaker is None or speaker >= len(info["boxes"][index]):
                continue
            box = info["boxes"][index][speaker]
            if box is None:
                continue
            left = box[0] < 200
            if left == (index < 24):
                right += 1
        self.assertGreaterEqual(right / info["count"], 0.90)

    def test_no_shot_is_under_the_minimum(self):
        video, shots = multicam.apply(self.path, {"minimum_shot": 1.0, "pace": "fast"}, self.folder)
        with open(shots, encoding="utf-8") as handle:
            data = json.load(handle)
        for shot in data["shots"]:
            self.assertGreaterEqual(shot["end"] - shot["start"], 1.0 - 1e-6)
        self.assertTrue(os.path.isfile(video))

    def test_faces_stay_in_the_safe_area(self):
        info = multicam.scan(self.path)
        shots = multicam.plan_shots(info, {"minimum_shot": 1.0, "pace": "fast"})
        aspect = 16 / 9
        checked = 0
        for shot in shots:
            if shot["face"] is None:
                continue
            for index in range(shot["start"], shot["end"]):
                row = info["boxes"][index]
                if shot["face"] >= len(row) or row[shot["face"]] is None:
                    continue
                face = row[shot["face"]]
                x, y, w, h = multicam.crop_box(info, shot, face, aspect, 2.2)
                self.assertGreaterEqual(face[0], x + w * 0.08 - 1)
                self.assertGreaterEqual(face[1], y + h * 0.08 - 1)
                self.assertLessEqual(face[0] + face[2], x + w - w * 0.08 + 1)
                self.assertLessEqual(face[1] + face[3], y + h - h * 0.08 + 1)
                checked += 1
        self.assertGreater(checked, 10)

    def test_copying_the_wide_shot_would_miss_the_speaker_cut(self):
        video, shots = multicam.apply(self.path, {"minimum_shot": 0.8, "pace": "fast"}, self.folder)
        with open(shots, encoding="utf-8") as handle:
            data = json.load(handle)
        kinds = {shot["kind"] for shot in data["shots"]}
        self.assertTrue(kinds & {"medium", "close"})
        frames = read_frames(video)
        source = read_frames(self.path)
        self.assertFalse(np.array_equal(frames[30], source[30]))

    def test_a_person_keeps_one_number_when_another_leaves(self):
        left, right = (40.0, 60.0, 90.0, 120.0), (350.0, 60.0, 90.0, 120.0)
        tracks, seen = multicam.assign([], [left, right], 2, 0)
        for _ in range(4):
            tracks, seen = multicam.assign(tracks, [right], 2, seen)
        self.assertEqual([(track["id"], track["face"]) for track in tracks], [(1, right)])
        tracks, seen = multicam.assign(tracks, [right, left], 2, seen)
        self.assertEqual({track["id"]: track["face"] for track in tracks}, {1: right, 2: left})

    def test_a_moving_head_is_not_a_speaker(self):
        face = face_crop()
        frames = []
        for index in range(36):
            canvas = np.full((240, 480, 3), 30, np.uint8)
            nod = 3 if index % 2 else 0
            canvas[60 + nod:180 + nod, 40:130] = face
            talker = face.copy()
            cv2.ellipse(talker, (45, 62), (11, 11 if index % 2 else 3), 0, 0, 360, (10, 10, 20), -1)
            canvas[60:180, 350:440] = talker
            frames.append(canvas)
        path = os.path.join(self.folder, "nod.mp4")
        write_clip(path, frames)
        info = multicam.scan(path)
        sides = [info["boxes"][index][who][0] > 200 for index, who in enumerate(info["speakers"]) if who is not None]
        self.assertGreaterEqual(len(sides), 30)
        self.assertGreaterEqual(sum(sides) / len(sides), 0.9)

    def test_the_picture_holds_still_inside_a_shot(self):
        rows = [[(100.0 + (index % 3), 60.0 + (index % 2), 40.0, 50.0)] for index in range(20)]
        info = {"width": 480, "height": 270, "boxes": rows}
        shot = {"kind": "close", "face": 0, "start": 0, "end": 20}
        held = multicam.shot_face(info, shot, 16 / 9)
        x, y, w, h = multicam.crop_box(info, shot, held, 16 / 9, 2.2)
        for (face,) in rows:
            self.assertGreaterEqual(face[0], x)
            self.assertGreaterEqual(face[1], y)
            self.assertLessEqual(face[0] + face[2], x + w)
            self.assertLessEqual(face[1] + face[3], y + h)

    def test_a_tall_wide_shot_shows_a_person_not_the_gap(self):
        info = {"width": 480, "height": 240,
                "boxes": [[(40.0, 60.0, 90.0, 120.0), (350.0, 60.0, 80.0, 110.0)]] * 10}
        shot = {"kind": "wide", "face": None, "start": 0, "end": 10}
        held = multicam.shot_face(info, shot, 9 / 16)
        x, _, w, _ = multicam.crop_box(info, shot, held, 9 / 16, 2.2)
        self.assertLessEqual(x, 40)
        self.assertGreaterEqual(x + w, 130)

    def test_no_face_is_refused(self):
        path = os.path.join(self.folder, "empty.mp4")
        blank = np.zeros((240, 480, 3), np.uint8)
        write_clip(path, [blank.copy() for _ in range(12)], sound=False)
        with self.assertRaises(multicam.Unsuitable):
            multicam.scan(path)

    def test_five_faces_are_refused(self):
        path = os.path.join(self.folder, "five.mp4")
        write_clip(path, talk_clip(frames=12, speakers=5), sound=False)
        with self.assertRaises(multicam.Unsuitable):
            multicam.scan(path)

    def test_a_small_source_is_refused(self):
        path = os.path.join(self.folder, "small.mp4")
        tiny = np.zeros((60, 80, 3), np.uint8)
        write_clip(path, [tiny.copy() for _ in range(8)], sound=False)
        with self.assertRaises(multicam.Unsuitable):
            multicam.scan(path)

    def test_follow_off_stays_wide(self):
        video, shots = multicam.apply(self.path, {"follow": False}, self.folder)
        with open(shots, encoding="utf-8") as handle:
            data = json.load(handle)
        self.assertTrue(all(shot["kind"] == "wide" for shot in data["shots"]))
        self.assertEqual(len(read_frames(video)), 48)

    def test_sound_is_kept(self):
        video, _ = multicam.apply(self.path, {}, self.folder)
        text = subprocess.run([multicam.ffmpeg(), "-hide_banner", "-i", video],
                              capture_output=True, text=True).stderr
        self.assertIn("Audio:", text)

    def test_a_unicode_path_with_spaces(self):
        folder = tempfile.mkdtemp(prefix="météo Größe ")
        path = os.path.join(folder, "prise été.mp4")
        write_clip(path, talk_clip(frames=24, switch=12))
        video, shots = multicam.apply(path, {"minimum_shot": 0.6}, folder)
        self.assertTrue(os.path.isfile(video))
        self.assertTrue(os.path.isfile(shots))

    def test_the_same_clip_gives_the_same_shots(self):
        first = multicam.scan(self.path)["speakers"]
        second = multicam.scan(self.path)["speakers"]
        self.assertEqual(first, second)

    def test_a_bad_aspect_is_refused(self):
        with self.assertRaises(multicam.Unsuitable):
            multicam.parse_aspect("wide")

    def test_a_tall_aspect_changes_the_picture_shape(self):
        video, _ = multicam.apply(self.path, {"aspect": "9:16", "follow": False}, self.folder)
        frame = read_frames(video)[0]
        self.assertGreater(frame.shape[0], frame.shape[1])

    def test_a_clip_of_one_or_two_frames_is_refused(self):
        face = face_crop()
        canvas = np.zeros((240, 480, 3), np.uint8)
        canvas[60:180, 40:130] = face
        for count in (1, 2):
            path = os.path.join(self.folder, f"short{count}.mp4")
            write_clip(path, [canvas.copy() for _ in range(count)], sound=False)
            with self.assertRaises(multicam.Unsuitable):
                multicam.apply(path, {}, self.folder)

    def test_a_rotated_phone_clip_is_read_upright(self):
        sideways = os.path.join(self.folder, "sideways.mp4")
        turned = os.path.join(self.folder, "phone.mp4")
        stored = [cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) for frame in talk_clip()]
        write_clip(sideways, stored, sound=False)
        subprocess.run([multicam.ffmpeg(), "-y", "-v", "error", "-display_rotation", "90",
                        "-i", sideways, "-c", "copy", turned], check=True)
        frames = read_frames(turned)
        self.assertEqual(frames[0].shape[0], 240)
        self.assertEqual(frames[0].shape[1], 480)
        info = multicam.scan(turned)
        self.assertEqual(info["faces"], 2)
        self.assertEqual(info["width"], 480)

    def test_only_one_frame_is_held_while_writing(self):
        multicam.apply(self.path, {"follow": False}, self.folder)
        self.assertEqual(multicam.PEAK_HELD, 1)


if __name__ == "__main__":
    unittest.main()
