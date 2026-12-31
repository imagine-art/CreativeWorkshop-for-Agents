"""Shimmer is added to pictures whose clean version and movement are known, so what is left can be measured."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "providers", "opencv", "src"))
import adapter  # noqa: E402
import texture_shimmer  # noqa: E402

FIXTURE = os.path.join(ROOT, "conformance", "fixtures", "video", "shimmer-texture.mkv")
DEFAULTS = {"strength": 1, "nearby_frames": 2, "largest_change": 16}


def texture(rng, height, width, spread=22):
    """Fine grain on larger patches, like a wall or cloth."""
    fine = cv2.GaussianBlur(rng.normal(0, 1, (height, width, 3)).astype(np.float32), (0, 0), 1.0)
    broad = cv2.GaussianBlur(rng.normal(0, 1, (height, width, 3)).astype(np.float32), (0, 0), 6)
    return 125 + fine / fine.std() * spread * 0.5 + broad / broad.std() * spread


def scene(seed, count=8, height=120, width=180):
    """A wall that slides left while a patch of cloth crosses it to the right. Returns the clean and shimmering frames."""
    rng = np.random.default_rng(seed)
    wall, cloth = texture(rng, height, width + 40), texture(rng, 50, 50) + 30
    clean, dirty, masks = [], [], []
    for i in range(count):
        frame = wall[:, 2 * i:2 * i + width].copy()
        left = 40 + 3 * i
        frame[35:85, left:left + 50] = cloth
        mask = np.zeros((height, width), bool)
        mask[41:79, left + 6:left + 44] = True
        noise = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 0.7)
        clean.append(np.clip(frame, 0, 255).astype(np.uint8))
        dirty.append(np.clip(frame + (noise / noise.std() * 7)[..., None], 0, 255).astype(np.uint8))
        masks.append(mask)
    return clean, dirty, masks


def run(frames, **settings):
    report = {"frame_count": len(frames), "changed_frames": 0, "poorly_matched_frames": 0, "mean_change": 0.0}
    output = list(texture_shimmer.calmed_frames((f for f in frames), DEFAULTS | settings, report))
    return output, report


def error(frames, clean, masks=None):
    """How far the fine detail is from the clean one. Broad blotches are left alone on purpose, so they do not count."""
    frames, clean = ([texture_shimmer.separate(f)[1] for f in fs] for fs in (frames, clean))
    apart = [np.abs(a - b).mean(2) for a, b in zip(frames, clean)]
    return np.mean([a[m].mean() for a, m in zip(apart, masks)] if masks else apart)


class TextureShimmer(unittest.TestCase):
    def test_shimmer_falls_on_parts_that_move_differently(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                clean, dirty, cloth = scene(seed)
                output, report = run(dirty)
                self.assertEqual(len(output), len(dirty))
                self.assertLess(error(output, clean), error(dirty, clean) * 0.7)
                self.assertLess(error(output, clean, cloth), error(dirty, clean, cloth) * 0.7)
                self.assertEqual(report["changed_frames"], len(dirty))
                self.assertEqual(report["poorly_matched_frames"], 0)

    def test_steady_texture_and_its_sharpness_stay(self):
        clean, _, _ = scene(5)
        output, _ = run(clean)
        self.assertLess(error(output, clean), 2)
        for before, after in zip(clean, output):
            fine = [texture_shimmer.separate(f)[1] for f in (before, after)]
            self.assertGreater((fine[0] * fine[1]).sum() / (fine[0] ** 2).sum(), 0.9)

    def test_nothing_crosses_a_cut(self):
        first, second = scene(6, 5)[1], scene(7, 5)[1]
        joined, report = run(first + second)
        for alone, together in zip(run(first)[0] + run(second)[0], joined):
            np.testing.assert_array_equal(together, alone)
        self.assertEqual(report["poorly_matched_frames"], 4)

    def test_settings_do_what_they_say(self):
        clean, dirty, _ = scene(8)
        same, report = run(dirty, strength=0)
        np.testing.assert_array_equal(same, dirty)
        self.assertEqual((report["changed_frames"], report["mean_change"]), (0, 0))
        limited, _ = run(dirty, largest_change=3)
        self.assertEqual(max(cv2.absdiff(a, b).max() for a, b in zip(limited, dirty)), 3)
        remaining = [error(run(dirty, **s)[0], clean) for s in
                     ({"strength": 0.5}, {"nearby_frames": 1}, {"nearby_frames": 3})]
        self.assertLess(remaining[2], remaining[1])
        self.assertLess(remaining[1], remaining[0])

    def test_large_pictures_are_measured_smaller(self):
        clean, dirty, _ = scene(9, 5)
        big = [[cv2.resize(f, (1260, 840), interpolation=cv2.INTER_CUBIC) for f in frames] for frames in (clean, dirty)]
        rng = np.random.default_rng(9)
        noisy = [np.clip(f + rng.normal(0, 7, f.shape[:2])[..., None], 0, 255).astype(np.uint8) for f in big[0]]
        self.assertLess(max(texture_shimmer.Frame(noisy[0]).grey.shape), 961)
        self.assertLess(error(run(noisy)[0], big[0]), error(noisy, big[0]) * 0.7)

    def test_result_is_repeatable(self):
        _, dirty, _ = scene(10)
        np.testing.assert_array_equal(run(dirty)[0], run(dirty)[0])

    def test_video_keeps_length_rate_and_sound(self):
        from surface import Clip, ffmpeg

        with tempfile.TemporaryDirectory() as output:
            source = os.path.join(output, "with-audio.mkv")
            subprocess.run([ffmpeg(), "-v", "error", "-i", FIXTURE, "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "pcm_s16le", source], check=True)
            result = self.invoke(source, output)
            with open(result["report"]["path"], encoding="utf-8") as file:
                report = json.load(file)
            self.assertEqual((report["frame_count"], report["changed_frames"]), (12, 12))
            self.assertTrue(result["video"]["props"]["has_audio"])
            video = Clip(result["video"]["path"])
            self.assertAlmostEqual(video.fps, 12)
            self.assertEqual(len(list(video)), 12)

    def test_unsuitable_videos_are_refused(self):
        from surface import ffmpeg

        with tempfile.TemporaryDirectory() as output:
            cases = {"at least five frames": ["-frames:v", "4"],
                     "at least 32 pixels": ["-vf", "scale=30:30"],
                     "at most 30 seconds": ["-vf", "setpts=40*PTS", "-r", "2"]}
            for reason, change in cases.items():
                with self.subTest(reason):
                    source = os.path.join(output, "source.mkv")
                    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", FIXTURE, *change, "-c:v", "ffv1", source], check=True)
                    with self.assertRaisesRegex(adapter.ProviderError, reason):
                        self.invoke(source, output)
                    self.assertFalse(os.path.exists(os.path.join(output, "video.mp4")))
            broken = os.path.join(output, "broken.mp4")
            with open(broken, "wb") as file:
                file.write(b"not a video")
            with self.assertRaises(adapter.ProviderError):
                self.invoke(broken, output)

    def invoke(self, source, output):
        return adapter.invoke({"capability": "video.restore.texture-shimmer@1", "inputs": {"video": {"path": source}},
                               "settings": DEFAULTS, "output_dir": output})["outputs"]


if __name__ == "__main__":
    unittest.main()
