"""Tests for video.audio.sync-hits. Clips and sounds are made here."""
import json
import os
import sys
import tempfile
import unittest
import wave
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import sync_hits  # noqa: E402


def write_wav(path, samples, rate=48000):
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return path


def sound_zip(folder):
    wav = os.path.join(folder, "hit.wav")
    tone = 0.6 * np.sin(2 * np.pi * 180 * np.arange(2400) / 48000)
    write_wav(wav, tone.astype(np.float32))
    archive = os.path.join(folder, "hits.zip")
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(wav, "hit.wav")
    return archive


def bounce_frames(count=20, rate_frames=12, shake=0, pan=0):
    frames = []
    contacts = []
    width, height = 160, 120
    period = rate_frames
    for index in range(count * period + 1):
        phase = index % period
        # A triangle bounce: down for half the period, up for the other half.
        half = period // 2
        if phase <= half:
            y = 28 + int(phase * 60 / half)
        else:
            y = 88 - int((phase - half) * 60 / half)
        if phase == half:
            contacts.append(index)
        frame = np.full((height, width, 3), 18, np.uint8)
        shift = int(pan * index)
        jitter = int(shake * ((index % 3) - 1))
        cv2.circle(frame, (80 + shift, y + jitter), 8, (240, 240, 240), -1)
        if pan:
            for x in range(0, width, 16):
                cv2.line(frame, ((x + shift) % width, 0), ((x + shift) % width, height), (40, 40, 40), 1)
        frames.append(frame)
    return frames, contacts


def pan_frames(count=24):
    frames = []
    for index in range(count):
        frame = np.full((120, 160, 3), 18, np.uint8)
        for x in range(0, 160, 16):
            cv2.line(frame, ((x + index * 3) % 160, 0), ((x + index * 3) % 160, 120), (50, 50, 50), 1)
        cv2.circle(frame, (80, 60), 8, (240, 240, 240), -1)
        frames.append(frame)
    return frames


def shake_frames(count=24):
    frames = []
    for index in range(count):
        frame = np.full((120, 160, 3), 18, np.uint8)
        jitter = (index % 3) - 1
        cv2.circle(frame, (80 + jitter, 60 + jitter), 8, (240, 240, 240), -1)
        frames.append(frame)
    return frames


def read_report(result):
    with open(result["report"]["path"], encoding="utf-8") as handle:
        return json.load(handle)


def gravity_ball(ball, ground, rate=24, seconds=3.0, texture=False, pan=0.0):
    """A ball dropped under gravity. It strikes between frames, and each bounce is lower."""
    width, height, floor, radius = 320, 240, 200.0, 11
    rng = np.random.default_rng(4)
    wall = np.full((height, width + 200, 3), ground, np.uint8)
    if texture:
        rough = cv2.resize(rng.integers(0, 90, (30, 65, 3)).astype(np.uint8), (width + 200, height), interpolation=cv2.INTER_CUBIC)
        wall = cv2.add(wall, rough)
    frames, strikes = [], []
    y, speed, step = 40.0, 0.0, 1 / (rate * 50)
    for index in range(int(rate * seconds)):
        left = int(pan * index)
        frame = wall[:, left:left + width].copy()
        cv2.circle(frame, (150 - left, int(round(y))), radius, ball, -1, cv2.LINE_AA)
        noise = rng.normal(0, 2, frame.shape)
        frames.append(np.clip(frame + noise, 0, 255).astype(np.uint8))
        for part in range(50):
            speed += 900 * step
            y += speed * step
            if y > floor:
                y, speed = floor, -speed * 0.72
                strikes.append(index + part / 50)
    return frames, strikes


def write_clip(path, frames, rate=24):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), rate, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


class SyncHits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.sounds = sound_zip(self.tmp)

    def test_bounces_are_found_within_one_frame(self):
        frames, contacts = bounce_frames(20, 12)
        path = write_clip(os.path.join(self.tmp, "bounce.mkv"), frames)
        hits, rate, _frames, _size = sync_hits.find_hits(path, 0.55, 0.12, "")
        found = [item["frame"] for item in hits]
        matched = 0
        for contact in contacts:
            if any(abs(frame - contact) <= 1 for frame in found):
                matched += 1
        self.assertGreaterEqual(matched / len(contacts), 0.95)
        self.assertLessEqual(len(found), len(contacts) + 1)

    def check_strikes(self, frames, strikes):
        path = write_clip(os.path.join(self.tmp, "gravity.mkv"), frames)
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.55, 0.12, "")
        found = [item["frame"] for item in hits]
        for strike in strikes[:3]:
            self.assertTrue(any(abs(frame - strike) <= 1.5 for frame in found), (strike, found))
        for frame in found:
            self.assertTrue(any(abs(frame - strike) <= 1.5 for strike in strikes), (frame, strikes))
        return hits

    def test_a_dark_ball_on_a_light_wall_is_found(self):
        self.check_strikes(*gravity_ball((30, 30, 40), 215))

    def test_more_sensitivity_finds_the_small_last_bounces(self):
        frames, strikes = gravity_ball((30, 30, 40), 215)
        path = write_clip(os.path.join(self.tmp, "small.mkv"), frames)
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.85, 0.12, "")
        self.assertTrue(any(abs(item["frame"] - strikes[3]) <= 1.5 for item in hits))

    def test_a_coloured_ball_on_a_rough_wall_is_found(self):
        hits = self.check_strikes(*gravity_ball((40, 60, 200), 120, texture=True))
        self.assertGreater(hits[0]["force"], hits[2]["force"])

    def test_a_ball_is_found_while_the_camera_pans(self):
        self.check_strikes(*gravity_ball((30, 30, 40), 120, texture=True, pan=0.8))

    def test_a_thing_that_lands_and_stays_is_one_hit(self):
        frames = []
        for index in range(36):
            frame = np.full((240, 320, 3), 210, np.uint8)
            y = min(190, int(20 + 1.7 * index ** 2))
            cv2.rectangle(frame, (140, y - 14), (176, y + 14), (60, 50, 40), -1)
            frames.append(frame)
        path = write_clip(os.path.join(self.tmp, "box.mkv"), frames)
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.55, 0.12, "")
        self.assertEqual(len(hits), 1)
        self.assertLessEqual(abs(hits[0]["frame"] - 10), 1)

    def test_a_ball_that_falls_out_of_the_picture_is_not_a_hit(self):
        frames = []
        for index in range(30):
            frame = np.full((240, 320, 3), 210, np.uint8)
            cv2.circle(frame, (160, int(20 + 1.7 * index ** 2)), 12, (60, 50, 40), -1)
            frames.append(frame)
        path = write_clip(os.path.join(self.tmp, "gone.mkv"), frames)
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.55, 0.12, "")
        self.assertEqual(hits, [])

    def test_a_hand_that_lowers_and_rises_gently_is_not_a_hit(self):
        for period in (24, 72):
            self.check_wave(period)

    def check_wave(self, period):
        frames = []
        for index in range(72):
            frame = np.full((240, 320, 3), 210, np.uint8)
            cv2.circle(frame, (160, int(120 - 50 * np.cos(index / period * 2 * np.pi))), 16, (60, 80, 120), -1)
            frames.append(frame)
        path = write_clip(os.path.join(self.tmp, "wave.mkv"), frames)
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.55, 0.12, "")
        self.assertEqual(hits, [])

    def test_a_smooth_pan_has_no_hit(self):
        path = write_clip(os.path.join(self.tmp, "pan.mkv"), pan_frames())
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.55, 0.12, "")
        self.assertEqual(hits, [])

    def test_camera_shake_is_not_a_hit(self):
        path = write_clip(os.path.join(self.tmp, "shake.mkv"), shake_frames())
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.7, 0.12, "")
        self.assertEqual(hits, [])

    def test_louder_hits_follow_force_and_land_on_the_frame(self):
        frames, contacts = bounce_frames(4, 12)
        path = write_clip(os.path.join(self.tmp, "bounce.mkv"), frames)
        result = sync_hits.apply(path, {"background": "replace", "volume": 1, "variation": 0}, self.tmp, self.sounds)
        report = read_report(result)
        self.assertGreaterEqual(len(report["hits"]), 3)
        with wave.open(result["audio"]["path"], "rb") as handle:
            audio = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32)
            rate = handle.getframerate()
        hit = report["hits"][0]
        start = int(hit["frame"] / report["rate"] * rate)
        window = audio[start:start + 800]
        before = audio[max(0, start - 800):start]
        self.assertGreater(float(np.max(np.abs(window))), 1000)
        self.assertLess(float(np.max(np.abs(before))) if len(before) else 0, float(np.max(np.abs(window))))
        self.assertTrue(os.path.isfile(result["video"]["path"]))

    def test_no_impact_is_refused(self):
        path = write_clip(os.path.join(self.tmp, "pan.mkv"), pan_frames())
        with self.assertRaises(sync_hits.Unsuitable):
            sync_hits.apply(path, {}, self.tmp, self.sounds)

    def test_manual_times_place_a_sound(self):
        path = write_clip(os.path.join(self.tmp, "pan.mkv"), pan_frames())
        result = sync_hits.apply(path, {"times": "0.25", "background": "replace"}, self.tmp, self.sounds)
        report = read_report(result)
        self.assertEqual(len(report["hits"]), 1)
        self.assertAlmostEqual(report["hits"][0]["time"], 0.25, places=2)

    def test_an_archive_without_wav_is_refused(self):
        path = write_clip(os.path.join(self.tmp, "bounce.mkv"), bounce_frames(3, 12)[0])
        empty = os.path.join(self.tmp, "empty.zip")
        with zipfile.ZipFile(empty, "w") as bundle:
            bundle.writestr("readme.txt", "no sound")
        with self.assertRaises(sync_hits.Unsuitable):
            sync_hits.apply(path, {}, self.tmp, empty)

    def test_unicode_odd_size_and_two_frames(self):
        folder = os.path.join(self.tmp, "prise été")
        os.makedirs(folder)
        frames, _contacts = bounce_frames(3, 12)
        odd = [cv2.resize(frame, (161, 121)) for frame in frames]
        path = write_clip(os.path.join(folder, "bond été.mkv"), odd)
        result = sync_hits.apply(path, {"background": "replace"}, folder, self.sounds)
        self.assertTrue(os.path.isfile(result["video"]["path"]))
        short = write_clip(os.path.join(self.tmp, "short.mkv"), odd[:2])
        with self.assertRaises(sync_hits.Unsuitable):
            sync_hits.apply(short, {}, self.tmp, self.sounds)

    def test_a_still_ball_is_not_treated_as_a_bounce(self):
        frames = [np.full((120, 160, 3), 18, np.uint8) for _ in range(16)]
        for frame in frames:
            cv2.circle(frame, (80, 60), 8, (240, 240, 240), -1)
        path = write_clip(os.path.join(self.tmp, "still.mkv"), frames)
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.8, 0.12, "")
        self.assertEqual(hits, [])

    def test_identity_copy_would_miss_the_hit_time(self):
        frames, contacts = bounce_frames(4, 12)
        path = write_clip(os.path.join(self.tmp, "bounce.mkv"), frames)
        hits, _rate, _frames, _size = sync_hits.find_hits(path, 0.55, 0.12, "")
        self.assertTrue(hits)
        self.assertNotEqual(hits[0]["frame"], 0)
        self.assertTrue(any(abs(hits[0]["frame"] - contact) <= 1 for contact in contacts))


if __name__ == "__main__":
    unittest.main()
