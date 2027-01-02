"""Tests for video.audio.follow-picture. Clips are made here."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import follow_picture as follow  # noqa: E402


def write_wav(path, samples, rate=48000):
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return path


def write_clip(path, frames, wav, rate=24):
    silent = path + ".silent.mkv"
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"FFV1"), rate, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    command = [follow.ffmpeg(), "-v", "error", "-y", "-i", silent, "-i", wav, "-c:v", "ffv1", "-c:a", "pcm_s16le", path]
    subprocess.run(command, check=True)
    return path


def moving_dot(count=24, width=160):
    frames = []
    xs = []
    for index in range(count):
        frame = np.full((90, width, 3), 16, np.uint8)
        x = int(16 + index * (width - 32) / max(count - 1, 1))
        cv2.circle(frame, (x, 45), 7, (240, 240, 240), -1)
        frames.append(frame)
        xs.append(x)
    return frames, xs


def tone(seconds=1.0):
    count = int(seconds * 48000)
    return (0.4 * np.sin(2 * np.pi * 440 * np.arange(count) / 48000)).astype(np.float32)


# Around the dot on the first frame of moving_dot.
BOX = "4,33,24,24"


def read_report(result):
    with open(result["report"]["path"], encoding="utf-8") as handle:
        return json.load(handle)


def scene_clip(ball, ground, count=48, hide=(), texture=False, still_light=False, seed=3):
    """A striped ball that crosses a room with other things in it. Returns the frames and where the ball is."""
    rng = np.random.default_rng(seed)
    room = np.full((180, 320, 3), ground, np.uint8)
    if texture:
        rough = cv2.resize(rng.integers(0, 80, (23, 40, 3)).astype(np.uint8), (320, 180), interpolation=cv2.INTER_CUBIC)
        room = cv2.add(room, rough)
    if still_light:
        cv2.circle(room, (270, 30), 18, (255, 255, 255), -1)
    frames, xs = [], []
    for index in range(count):
        frame = room.copy()
        x = int(30 + index * 260 / (count - 1))
        if index not in hide:
            cv2.circle(frame, (x, 110), 14, ball, -1, cv2.LINE_AA)
            cv2.line(frame, (x - 8, 110), (x + 8, 110), tuple(255 - value for value in ball), 3)
        frames.append(np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8))
        xs.append(x)
    return frames, xs


class FollowPicture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.wav = write_wav(os.path.join(self.tmp, "tone.wav"), tone(1.0))

    def clip(self, name, frames):
        return write_clip(os.path.join(self.tmp, name), frames, self.wav)

    def stereo(self, path):
        with wave.open(path, "rb") as handle:
            channels = handle.getnchannels()
            rate = handle.getframerate()
            data = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32)
        return data.reshape(-1, channels), rate

    def test_a_moving_dot_pans_within_five_percent(self):
        frames, xs = moving_dot()
        path = self.clip("dot.mkv", frames)
        result = follow.apply(path, {"follow": "box", "box": BOX, "smooth": 0, "width": 1, "distance": 0}, self.tmp)
        audio, rate = self.stereo(result["audio"]["path"] if "audio" in result else os.path.join(self.tmp, "follow.wav"))
        # Compare the measured pan with the known dot position, away from the ends of the tone.
        errors = []
        for index, x in enumerate(xs):
            start = int(index / 24 * rate)
            end = int((index + 1) / 24 * rate)
            piece = audio[start:end]
            left = float(np.mean(piece[:, 0] ** 2))
            right = float(np.mean(piece[:, 1] ** 2))
            share = right / max(left + right, 1e-6)
            expected = float(np.sin((x / 159) * np.pi / 2) ** 2)
            errors.append(abs(share - expected))
        self.assertLess(max(errors), 0.05)

    def test_total_power_stays_constant(self):
        frames, _xs = moving_dot()
        path = self.clip("dot.mkv", frames)
        follow.apply(path, {"follow": "box", "box": BOX, "smooth": 0, "distance": 0}, self.tmp)
        audio, rate = self.stereo(os.path.join(self.tmp, "follow.wav"))
        window = int(rate * 0.04)
        powers = []
        for start in range(0, len(audio) - window, window):
            piece = audio[start:start + window]
            powers.append(float(np.mean(piece[:, 0] ** 2 + piece[:, 1] ** 2)))
        powers = [value for value in powers if value > 1000]
        self.assertLess(max(powers) / min(powers), 1.15)

    def test_mono_playback_is_not_hollow(self):
        frames, _xs = moving_dot()
        path = self.clip("dot.mkv", frames)
        follow.apply(path, {"follow": "box", "box": BOX, "smooth": 0}, self.tmp)
        audio, _rate = self.stereo(os.path.join(self.tmp, "follow.wav"))
        mono = audio[:, 0] + audio[:, 1]
        self.assertGreater(float(np.sqrt(np.mean(mono ** 2))), 1000)
        self.assertGreater(float(np.corrcoef(audio[:, 0], audio[:, 1])[0, 1]), 0.2)

    def test_a_silent_video_is_refused(self):
        frames, _xs = moving_dot(8)
        path = os.path.join(self.tmp, "silent.mkv")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 24, (160, 90))
        for frame in frames:
            writer.write(frame)
        writer.release()
        with self.assertRaises(follow.Unsuitable):
            follow.apply(path, {"follow": "box", "box": BOX}, self.tmp)

    def test_a_lost_dot_is_refused(self):
        frames = [np.full((90, 160, 3), 16, np.uint8) for _ in range(30)]
        path = self.clip("lost.mkv", frames)
        with self.assertRaises(follow.Unsuitable):
            follow.apply(path, {"follow": "box", "box": BOX}, self.tmp)

    def test_keep_leaves_the_sound_centred(self):
        frames, _xs = moving_dot()
        path = self.clip("dot.mkv", frames)
        follow.apply(path, {"follow": "box", "box": BOX, "sound": "keep"}, self.tmp)
        audio, _rate = self.stereo(os.path.join(self.tmp, "follow.wav"))
        self.assertLess(float(np.mean(np.abs(audio[:, 0] - audio[:, 1]))), 2)

    def test_distance_makes_the_sound_quieter(self):
        frames, _xs = moving_dot()
        path = self.clip("dot.mkv", frames)
        follow.apply(path, {"follow": "box", "box": BOX, "distance": 0, "smooth": 0}, self.tmp)
        near, _ = self.stereo(os.path.join(self.tmp, "follow.wav"))
        follow.apply(path, {"follow": "box", "box": BOX, "distance": 1, "smooth": 0}, self.tmp)
        far, _ = self.stereo(os.path.join(self.tmp, "follow.wav"))
        self.assertLess(float(np.sqrt(np.mean(far ** 2))), float(np.sqrt(np.mean(near ** 2))) * 0.7)

    def test_unicode_path_and_odd_size(self):
        folder = os.path.join(self.tmp, "prise été")
        os.makedirs(folder)
        frames, _xs = moving_dot(12, 161)
        frames = [cv2.resize(frame, (161, 91)) for frame in frames]
        path = write_clip(os.path.join(folder, "plan été.mkv"), frames, self.wav)
        result = follow.apply(path, {"follow": "box", "box": BOX}, folder)
        self.assertTrue(os.path.isfile(result["video"]["path"]))

    def test_a_still_dot_does_not_sweep(self):
        frames = []
        for _ in range(16):
            frame = np.full((90, 160, 3), 16, np.uint8)
            cv2.circle(frame, (40, 45), 7, (240, 240, 240), -1)
            frames.append(frame)
        path = self.clip("still.mkv", frames)
        result = follow.apply(path, {"follow": "box", "box": "28,33,24,24", "smooth": 0}, self.tmp)
        report = read_report(result)
        self.assertLess(max(report["x"]) - min(report["x"]), 3)

    def followed(self, frames, box="12,92,36,36"):
        path = self.clip("scene.mkv", frames)
        return follow.track(path, "box", box, 0)[0]

    def test_a_dark_ball_in_a_light_room_is_followed(self):
        frames, xs = scene_clip((40, 30, 30), 205)
        self.assertLess(np.abs(np.array(self.followed(frames)) - xs).max(), 4)

    def test_a_still_bright_lamp_is_not_taken_for_the_ball(self):
        frames, xs = scene_clip((60, 90, 170), 70, texture=True, still_light=True)
        self.assertLess(np.abs(np.array(self.followed(frames)) - xs).max(), 5)

    def test_a_ball_hidden_for_a_moment_is_found_again(self):
        frames, xs = scene_clip((40, 30, 30), 205, hide=range(20, 25))
        found = np.array(self.followed(frames))
        self.assertLess(np.abs(found - xs)[30:].max(), 5)
        self.assertLess(np.ptp(found[20:25]), 1)

    def test_a_ball_that_leaves_for_good_is_refused(self):
        frames, _xs = scene_clip((40, 30, 30), 205, count=60, hide=range(20, 60))
        with self.assertRaises(follow.Unsuitable):
            self.followed(frames)

    def test_a_box_over_the_whole_picture_or_a_flat_wall_is_refused(self):
        frames, _xs = moving_dot(8)
        for box in ("0,0,1,1", "60,5,30,20", "500,500,20,20"):
            with self.assertRaises(follow.Unsuitable):
                self.followed(frames, box)

    def test_the_chosen_face_is_kept_when_another_is_nearer_the_edge(self):
        left, right = (60.0, 50.0, 30.0), (200.0, 52.0, 30.0)
        self.assertEqual(follow.one_face([left, right], (180, 20, 60, 60)), right)
        with self.assertRaises(follow.Unsuitable):
            follow.one_face([left, right], None)
        self.assertIsNone(follow.same_face([left], right, 3))
        self.assertEqual(follow.same_face([left, (210.0, 53.0, 31.0)], right, 0), (210.0, 53.0, 31.0))

    def test_bad_follow_is_refused(self):
        frames, _xs = moving_dot(8)
        path = self.clip("dot.mkv", frames)
        with self.assertRaises(follow.Unsuitable):
            follow.apply(path, {"follow": "colour"}, self.tmp)


if __name__ == "__main__":
    unittest.main()
