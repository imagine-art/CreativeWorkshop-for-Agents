"""Tests for video.effects.motion-blur. The scenes are drawn here, so the true blur is known."""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import motion_blur  # noqa: E402
import surface  # noqa: E402

WIDTH, HEIGHT = 240, 136


def texture(seed, height, width, low, high):
    rng = np.random.default_rng(seed)
    coarse = rng.integers(low, high, (height // 6 + 2, width // 6 + 2, 3), dtype=np.uint8)
    return cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)


BACK, BOX = texture(1, HEIGHT, WIDTH * 2, 20, 120), texture(2, 60, 70, 130, 250)


def scene(time, speed=8, pan=0):
    """A box passes in front of a textured wall. `time` is in frames and may lie between two."""
    shift = np.float32([[1, 0, -pan * time], [0, 1, 0]])
    picture = cv2.warpAffine(BACK, shift, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    move = np.float32([[1, 0, 20 + speed * time], [0, 1, 40]])
    cover = cv2.warpAffine(np.ones(BOX.shape[:2], np.float32), move, (WIDTH, HEIGHT))[..., None]
    return np.uint8(np.rint(picture * (1 - cover) + cv2.warpAffine(BOX, move, (WIDTH, HEIGHT)) * cover))


def truth(time, shutter, **how):
    moments = time + shutter * (np.arange(32) + 0.5) / 32 - shutter / 2
    light = np.mean([motion_blur.LIGHT[scene(t, **how)] for t in moments], axis=0)
    return motion_blur.CODES[np.rint(light * 65535).astype(np.uint16)]


def miss(a, b):
    return np.abs(a.astype(float) - b).mean()


class MotionBlur(unittest.TestCase):
    def test_blur_is_close_to_that_of_a_real_shutter(self):
        for shutter, how in ((0.5, {}), (1, {}), (0.5, {"pan": 5}), (0.5, {"speed": -6})):
            with self.subTest(shutter=shutter, **how):
                times = range(-6, 2) if how.get("speed", 1) < 0 else range(8)
                frames = [scene(t, **how) for t in times]
                blurred = list(motion_blur.render(iter(frames), shutter))
                self.assertEqual(len(blurred), 8)
                for i in range(1, 7):
                    real = truth(times[i], shutter, **how)
                    self.assertLess(miss(blurred[i], real), 0.45 * miss(frames[i], real))

    def test_what_stands_still_is_untouched(self):
        frames = [scene(t) for t in range(5)]
        blurred = list(motion_blur.render(iter(frames), 0.5))
        for before, after in zip(frames, blurred):
            np.testing.assert_array_equal(after[:, 200:], before[:, 200:])
        still = [scene(3)] * 4
        np.testing.assert_array_equal(list(motion_blur.render(iter(still), 1)), still)

    def test_first_and_last_frame_are_blurred_too(self):
        frames = [scene(t) for t in range(4)]
        blurred = list(motion_blur.render(iter(frames), 0.5))
        for i in (0, 3):
            self.assertLess(miss(blurred[i], truth(i, 0.5)), 0.6 * miss(frames[i], truth(i, 0.5)))

    def test_nothing_is_blurred_across_a_cut(self):
        other = cv2.flip(255 - texture(9, HEIGHT, WIDTH, 0, 200), 1)
        frames = [scene(3)] * 3 + [other] * 3
        np.testing.assert_array_equal(list(motion_blur.render(iter(frames), 1)), frames)

    def test_the_file_keeps_its_size_length_and_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "source.mp4")
            writer = cv2.VideoWriter(source, cv2.VideoWriter_fourcc(*"mp4v"), 12, (WIDTH, HEIGHT))
            for t in range(9):
                writer.write(scene(t))
            writer.release()
            out = os.path.join(folder, "out")
            os.mkdir(out)
            video = motion_blur.add(source, {"shutter": 180}, out)
            clip = surface.Clip(video["path"])
            self.assertEqual((clip.size, round(clip.fps), len(list(clip))), ((WIDTH, HEIGHT), 12, 9))
            self.assertEqual(video["props"]["duration"], 0.75)
            self.assertEqual(os.listdir(out), ["video.mp4"])


if __name__ == "__main__":
    unittest.main()
