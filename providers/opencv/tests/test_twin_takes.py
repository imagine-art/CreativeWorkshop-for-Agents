"""Two takes of a made-up room are drawn, so the true place of each person and of the camera is known."""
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
import surface  # noqa: E402
import twin_takes  # noqa: E402

DEFAULTS = {"sides": "auto", "offset": 0, "join_at": 0, "softness": 1, "match_light": True, "sound": "none"}
WIDTH, HEIGHT, COUNT, FPS = 320, 180, 24, 12
FIRST_COAT, SECOND_COAT = (40, 40, 200), (200, 70, 30)


def room(seed=0, width=WIDTH, height=HEIGHT):
    """A softly lit wall with a floor, pictures and furniture."""
    rng = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (height, width, 3)).astype(np.float32), (0, 0), 1.2)
    wall = 120 + np.linspace(-20, 20, width)[None, :, None] + grain / grain.std() * 5
    wall[int(height * 0.8):] -= 35
    for _ in range(26):
        x, y = int(rng.integers(0, width - 12)), int(rng.integers(0, height - 12))
        w, h = (int(side) for side in rng.integers(6, 30, 2))
        cv2.rectangle(wall, (x, y), (x + w, y + h), rng.integers(60, 200, 3).tolist(), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(wall, (0, 0), 0.7)


def figure(picture, x, coat, height=HEIGHT):
    """A head and a body with its middle at x."""
    cv2.ellipse(picture, (round(x), round(height * 0.75)), (16, round(height * 0.33)), 0, 0, 360, coat, -1, cv2.LINE_AA)
    cv2.circle(picture, (round(x), round(height * 0.35)), 11, (150, 190, 235), -1, cv2.LINE_AA)
    return picture


def take(path, places, coat, seed=0, move=None, gain=1.0, noise=1.0, fps=FPS, tone=None, scene=None):
    """Film a person standing at the given place in each frame. None leaves the room empty."""
    rng = np.random.default_rng(seed + 100)
    scene = room() if scene is None else scene
    height, width = scene.shape[:2]
    args = [surface.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "-"]
    if tone:
        args += ["-f", "lavfi", "-i", f"sine=frequency={tone}:duration={len(places) / fps}", "-c:a", "pcm_s16le"]
    with subprocess.Popen([*args, "-c:v", "ffv1", path], stdin=subprocess.PIPE) as writer:
        for i, x in enumerate(places):
            picture = scene.astype(np.float32).copy()
            if x is not None:
                figure(picture, x, coat, height)
            shift = move(i) if callable(move) else move
            if shift is not None:
                picture = cv2.warpAffine(picture, np.float32(shift), (width, height), flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REPLICATE)
            picture = picture * np.float32(gain) + rng.normal(0, noise, picture.shape)
            writer.stdin.write(np.clip(np.rint(picture), 0, 255).astype(np.uint8).tobytes())
    return path


def frames(path):
    return [frame.copy() for frame in surface.Clip(path)]


def coats(picture):
    """Pixels in the colour of each person's coat."""
    wide = picture.astype(np.int16)
    return [int((np.abs(wide - coat).max(2) < 45).sum()) for coat in (FIRST_COAT, SECOND_COAT)]


def loudness(path, frequency):
    raw = subprocess.run([surface.ffmpeg(), "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "8000", "-"],
                         capture_output=True, check=True).stdout
    sound = np.frombuffer(raw, np.float32)
    spectrum = np.abs(np.fft.rfft(sound)) / len(sound)
    at = round(frequency * len(sound) / 8000)
    return float(spectrum[at - 3:at + 4].max())


class TwinTakes(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def film(self, name, places, coat, **how):
        return take(os.path.join(self.folder, name + ".mkv"), places, coat, **how)

    def run_tool(self, first, second, **settings):
        out = tempfile.mkdtemp(dir=self.folder)
        result = adapter.twin_takes(first, DEFAULTS | settings, out, second)
        with open(result["report"]["path"], encoding="utf-8") as file:
            self.assertEqual(json.load(file), result["report"]["props"])
        return result["video"], result["report"]["props"]

    def refused(self, first, second, words, **settings):
        with self.assertRaises(adapter.ProviderError) as caught:
            self.run_tool(first, second, **settings)
        self.assertEqual(caught.exception.code, "input.unsuitable")
        self.assertIn(words, str(caught.exception))
        return str(caught.exception)

    def assertBothWhole(self, path, count=COUNT):
        """Both coats keep their full area in every frame."""
        alone = coats(figure(room(), 80, FIRST_COAT))[0], coats(figure(room(), 80, SECOND_COAT))[1]
        shown = frames(path)
        self.assertEqual(len(shown), count)
        for index, picture in enumerate(shown):
            for area, whole in zip(coats(picture), alone):
                self.assertGreater(area, whole * 0.9, f"frame {index}")
                self.assertLess(area, whole * 1.1, f"frame {index}")

    def test_both_people_are_whole_in_every_frame(self):
        sway = 6 * np.sin(np.arange(COUNT) / 3)
        first = self.film("a", 80 + sway, FIRST_COAT)
        second = self.film("b", 240 - sway, SECOND_COAT, seed=1)
        video, report = self.run_tool(first, second)
        self.assertBothWhole(video["path"])
        self.assertEqual((report["sides"], report["moving_join"], report["touched_moments"]), ("first-left", False, []))
        self.assertEqual(report["join_range"][0] > 0.3, report["join_range"][1] < 0.7)
        self.assertEqual((video["props"]["width"], video["props"]["height"]), (WIDTH, HEIGHT))

    def test_sides_are_found_the_other_way_round(self):
        first = self.film("a", [240] * COUNT, FIRST_COAT)
        second = self.film("b", [80] * COUNT, SECOND_COAT, seed=1)
        video, report = self.run_tool(first, second)
        self.assertEqual(report["sides"], "first-right")
        self.assertBothWhole(video["path"])

    def test_a_moved_camera_and_other_light_are_matched(self):
        first = self.film("a", [80] * COUNT, FIRST_COAT, noise=0.5)
        shift = [[1, 0, 2.6], [0, 1, -1.7]]
        second = self.film("b", [240] * COUNT, SECOND_COAT, seed=1, move=shift, gain=(0.8, 0.85, 0.9), noise=0.5)
        video, report = self.run_tool(first, second)
        self.assertAlmostEqual(report["camera_shift_pixels"], np.hypot(2.6, 1.7), delta=0.5)
        for found, true in zip(report["light_gain"], (1 / 0.9, 1 / 0.85, 1 / 0.8)):
            self.assertAlmostEqual(found, true, delta=0.04)
        wanted = figure(figure(room(), 80, FIRST_COAT), 240, SECOND_COAT)
        right = np.s_[10:-10, 275:310]                      # wall that only the second take can supply
        shown = np.mean(frames(video["path"]), 0)
        self.assertLess(np.abs(shown - wanted)[right].mean(), 3)
        plain = np.mean(frames(second), 0)
        self.assertGreater(np.abs(plain - wanted)[right].mean(), 12)

        _, report = self.run_tool(first, second, match_light=False)
        self.assertEqual(report["light_gain"], [1, 1, 1])

    def test_the_join_moves_when_no_single_line_is_free(self):
        first = self.film("a", np.linspace(60, 200, COUNT), FIRST_COAT)
        second = self.film("b", np.linspace(140, 280, COUNT), SECOND_COAT, seed=1)
        video, report = self.run_tool(first, second)
        self.assertTrue(report["moving_join"])
        self.assertBothWhole(video["path"])

    def test_people_who_cross_are_refused_with_the_time(self):
        first = self.film("a", np.linspace(60, 260, COUNT), FIRST_COAT)
        second = self.film("b", np.linspace(260, 60, COUNT), SECOND_COAT, seed=1)
        message = self.refused(first, second, "meet or cross at")
        begin, end = (float(part) for part in message.split(" at ")[1].split(" s")[0].split("-"))
        self.assertLess(begin, COUNT / FPS / 2)
        self.assertGreater(end, COUNT / FPS / 2)
        self.assertLess(end - begin, 0.6 * COUNT / FPS + 0.5)

        _, report = self.run_tool(first, second, join_at=0.5)
        self.assertTrue(report["touched_moments"])
        self.assertEqual(report["join_range"], [0.5, 0.5])

    def test_offset_lines_up_other_moments(self):
        walk = np.linspace(60, 260, COUNT)
        first = self.film("a", [*[60] * 12, *walk], FIRST_COAT)
        second = self.film("b", [*walk[::-1], *[60] * 12], SECOND_COAT, seed=1)
        self.refused(first, second, "meet or cross at", offset=1)
        late = self.film("c", [None] * 6 + [240] * COUNT, SECOND_COAT, seed=1)
        still = self.film("d", [80] * COUNT, FIRST_COAT)
        video, report = self.run_tool(still, late, offset=-0.5)
        self.assertEqual(report["frame_count"], COUNT)
        self.assertBothWhole(video["path"])
        self.refused(still, late, "fewer than five frames", offset=30)

    def test_sound_comes_from_the_chosen_takes(self):
        first = self.film("a", [80] * COUNT, FIRST_COAT, tone=440)
        second = self.film("b", [240] * COUNT, SECOND_COAT, seed=1, tone=1000)
        for choice, wanted in {"both": (1, 1), "first": (1, 0), "second": (0, 1)}.items():
            with self.subTest(choice=choice):
                video, _ = self.run_tool(first, second, sound=choice)
                self.assertTrue(video["props"]["has_audio"])
                for tone, heard in zip((440, 1000), wanted):
                    level = loudness(video["path"], tone)
                    (self.assertGreater if heard else self.assertLess)(level, 0.02 if heard else 0.004)
        self.assertFalse(self.run_tool(first, second, sound="none")[0]["props"]["has_audio"])

    def test_unsuitable_takes_are_refused(self):
        good = self.film("a", [80] * COUNT, FIRST_COAT)
        panning = self.film("b", [240] * COUNT, SECOND_COAT, move=lambda i: [[1, 0, i * 0.8], [0, 1, 0]])
        self.refused(good, panning, "camera moves in the second take")
        away = self.film("c", [240] * COUNT, SECOND_COAT, move=[[1, 0, 40], [0, 1, 0]])
        self.refused(good, away, "different place")
        self.refused(good, self.film("d", [None] * COUNT, SECOND_COAT), "nobody was found")
        self.refused(good, self.film("e", [240] * COUNT, SECOND_COAT, scene=room(9)[::-1]), "same place")
        self.refused(good, self.film("f", [60] * COUNT, SECOND_COAT, scene=room(0, 256, 144)), "different picture sizes")
        self.refused(self.film("g", [80] * 4, FIRST_COAT), good, "fewer than five frames")

        broken = os.path.join(self.folder, "broken.mp4")
        with open(broken, "wb") as file:
            file.write(b"not a video")
        with self.assertRaises(adapter.ProviderError) as caught:
            self.run_tool(good, broken)
        self.assertEqual(caught.exception.code, "input.unreadable")

    def test_the_same_takes_give_the_same_file(self):
        first = self.film("a", np.linspace(60, 200, COUNT), FIRST_COAT)
        second = self.film("b", np.linspace(140, 280, COUNT), SECOND_COAT, seed=1)
        written = []
        for _ in range(2):
            with open(self.run_tool(first, second)[0]["path"], "rb") as file:
                written.append(file.read())
        self.assertEqual(*written)


if __name__ == "__main__":
    unittest.main()
