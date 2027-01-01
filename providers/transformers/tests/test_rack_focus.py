"""Tests for video.effects.rack-focus. The scenes are drawn here and their color says how near a thing is, so no model
is needed and what the lens did can be measured."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import adapter  # noqa: E402
import focus_video  # noqa: E402
import rack_focus  # noqa: E402

SIZE = WIDTH, HEIGHT = 320, 180
RATE = 12
SETTINGS = {"points": "0,0.5,0.5", "pull": .5, "ease": "smooth", "amount": 1, "sharp_depth": .1, "blades": 0, "highlights": 0}


def grain(seed, size=SIZE):
    rough = np.random.default_rng(seed).integers(0, 256, (size[1] // 4, size[0] // 4), np.uint8)
    return cv2.resize(rough, size, interpolation=cv2.INTER_NEAREST) // 2 + 60


def scene(left=30, seed=1, size=SIZE):
    """A blue far wall and a red near card, both with texture. The card starts at `left`."""
    wall, card = grain(seed, size), grain(seed + 50, size)
    picture = cv2.merge([wall // 4, wall // 4, wall])
    picture[40:140, left:left + 90] = cv2.merge([card, card // 4, card // 4])[40:140, :90]
    return picture


def by_color(picture):
    values = cv2.GaussianBlur(picture, (0, 0), 1).astype(np.float32)
    return (values[..., 0] > values[..., 2]).astype(np.float32) * 5 + 2


def film(folder, pictures, size=SIZE, name="source.mp4", sound=False):
    path = os.path.join(folder, name)
    extra = ["-f", "lavfi", "-i", "sine=440", "-shortest"] if sound else []
    subprocess.run([focus_video.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % size,
                    "-r", str(RATE), "-i", "-", *extra, "-crf", "8", "-pix_fmt", "yuv420p", path],
                   input=b"".join(p.tobytes() for p in pictures), check=True)
    return path


def fine(picture, where):
    """How much detail is left in a part of the picture."""
    top, bottom, left, right = where
    return float(cv2.Laplacian(picture[top:bottom, left:right].astype(np.float32), cv2.CV_32F).std())


CARD, WALL = (60, 120, 50, 100), (30, 150, 200, 300)


class RackFocus(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def run_it(self, path, **settings):
        out = os.path.join(self.folder, "out")
        os.makedirs(out, exist_ok=True)
        return rack_focus.run(path, {**SETTINGS, **settings}, out, by_color)

    def frames(self, item):
        return list(focus_video.Clip(item["path"]))

    # ---- points ----

    def test_points_are_read_as_second_x_y(self):
        self.assertEqual(rack_focus.read_points(" 0,0.3,0.5  2.5,1,0 "), [(0, .3, .5), (2.5, 1, 0)])

    def test_unusable_points_are_refused_with_their_number(self):
        for text, note in (("", "1 to 32"), ("0,0.5", "point 1"), ("0,a,1", "point 1"), ("0,.5,.5 1,30,.5", "point 2 is outside"),
                           ("0,nan,.5", "outside"), ("nan,.5,.5", "second"), ("inf,.5,.5", "second"), ("-1,.5,.5", "second"),
                           ("1,.5,.5 1,.2,.5", "point 2 must come later"),
                           (" ".join(f"{i},.5,.5" for i in range(33)), "1 to 32")):
            with self.subTest(text=text[:20]), self.assertRaisesRegex(ValueError, note):
                rack_focus.read_points(text)

    # ---- the lens ----

    def test_amount_0_and_things_in_focus_do_not_change(self):
        picture = scene()
        near = by_color(picture) / 5 - .4
        np.testing.assert_array_equal(rack_focus.Lens(SIZE, 0).through(picture, near, 1), picture)
        np.testing.assert_array_equal(rack_focus.Lens(SIZE, 1).through(picture, np.full_like(near, .5), .5), picture)

    def test_a_light_becomes_a_disc_of_the_planned_size_and_keeps_its_light(self):
        picture = np.zeros((360, 640, 3), np.uint8)
        picture[180, 320] = 255
        for amount in (.4, 1):
            with self.subTest(amount=amount):
                lens = rack_focus.Lens((640, 360), amount, highlights=0, sharp_depth=0)
                # One step short of full depth, so the blur is exactly one step of the lens.
                step = len(lens.steps) - 2
                away = float(lens.steps[step] / lens.most)
                seen = rack_focus.LIGHT[lens.through(picture, np.zeros((100, 178), np.float32), away)][..., 1]
                self.assertAlmostEqual(float(seen.sum()), 1, delta=.12)
                spread = np.sqrt((seen * ((np.indices(seen.shape) - [[[180]], [[320]]]) ** 2).sum(0)).sum() / seen.sum())
                self.assertAlmostEqual(float(spread), float(lens.steps[step]) / 2 ** .5, delta=.6)     # that of a disc

    def test_blur_grows_with_distance_from_the_focus(self):
        picture = cv2.merge([grain(3)] * 3)
        lens = rack_focus.Lens(SIZE, 1, highlights=0)
        left = [fine(lens.through(picture, np.full((90, 160), near, np.float32), 1.), (20, 160, 20, 300))
                for near in (1, .8, .6, .3, 0)]
        self.assertEqual(left, sorted(left, reverse=True))
        self.assertLess(left[-1], .1 * left[0])

    def test_a_sharp_card_does_not_smear_into_the_blurred_wall(self):
        picture = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        picture[..., 2] = 90
        picture[40:140, 100:200] = 255, 0, 0
        near = (picture[..., 0] > 0).astype(np.float32)
        seen = rack_focus.Lens(SIZE, 1, highlights=0).through(picture, near, 1.)
        self.assertLess(int(seen[60:120, 206:260, 0].max()), 25)
        self.assertGreater(int(seen[60:120, 104:196, 0].min()), 245)

    def test_an_even_surface_keeps_its_color_up_to_the_edges(self):
        picture = np.full((HEIGHT, WIDTH, 3), (200, 90, 30), np.uint8)
        near = np.tile(np.linspace(0, 1, 160, dtype=np.float32), (90, 1))
        seen = rack_focus.Lens(SIZE, 1).through(picture, near, .5)
        self.assertLessEqual(int(np.abs(seen.astype(int) - picture).max()), 2)

    def test_highlights_brighten_small_lamps_but_not_large_white_walls(self):
        lamp = np.full((HEIGHT, WIDTH, 3), 10, np.uint8)
        cv2.circle(lamp, (160, 90), 3, (255, 255, 255), -1)
        wall = np.full((HEIGHT, WIDTH, 3), 235, np.uint8)
        near = np.zeros((90, 160), np.float32)
        plain, bloom = (rack_focus.Lens(SIZE, 1, highlights=h).through(lamp, near, 1.) for h in (0, 1))
        self.assertGreater(int(bloom[90, 160, 1]), int(plain[90, 160, 1]) + 30)
        seen = rack_focus.Lens(SIZE, 1, highlights=1).through(wall, near, 1.)
        self.assertLessEqual(int(np.abs(seen.astype(int) - wall).max()), 2)

    def test_blades_give_the_lights_sides(self):
        for blades in (5, 6, 7, 8, 9):
            shape, disc = rack_focus.aperture(20, blades), rack_focus.aperture(20, 0)
            self.assertAlmostEqual(float(shape.sum()), 1, places=5)
            self.assertAlmostEqual((shape > 0).sum() / (disc > 0).sum(), 1, delta=.06)
            self.assertGreater(float(np.abs(shape - disc).sum()), .02)

    # ---- whole videos ----

    def test_the_focus_moves_from_the_card_to_the_wall_at_the_stated_time(self):
        source = film(self.folder, [scene()] * 24, sound=True)
        made = self.run_it(source, points="0,0.23,0.5 1.5,0.8,0.5")
        before, after = list(focus_video.Clip(source)), self.frames(made["video"])
        self.assertEqual(len(after), 24)
        props = made["video"]["props"]
        self.assertEqual((props["width"], props["height"], props["fps"], props["duration"], props["has_audio"]),
                         (WIDTH, HEIGHT, RATE, 2.0, True))
        card, wall = ([fine(seen, part) / fine(old, part) for seen, old in zip(after, before)] for part in (CARD, WALL))
        for frame in (0, 6, 11):                 # the pull starts at 1 s
            self.assertGreater(card[frame], .85)
            self.assertLess(wall[frame], .35)
        for frame in (18, 23):
            self.assertGreater(wall[frame], .85)
            self.assertLess(card[frame], .35)
        self.assertTrue(.35 < wall[15] < .98 or .35 < card[15] < .98, (card[15], wall[15]))
        self.assertEqual(len(self.frames(made["preview"])), 24)
        self.assertEqual(sorted(os.listdir(os.path.join(self.folder, "out"))), ["preview.mp4", "video.mp4"])

    def test_the_focus_follows_a_thing_that_moves(self):
        source = film(self.folder, [scene(20 + 6 * i) for i in range(24)])
        made = self.run_it(source, points="0,0.2,0.5")
        before, after = list(focus_video.Clip(source)), self.frames(made["video"])
        for frame in (0, 12, 23):
            left = 20 + 6 * frame
            self.assertGreater(fine(after[frame], (60, 120, left + 15, left + 75))
                               / fine(before[frame], (60, 120, left + 15, left + 75)), .85)

    def test_a_still_shot_does_not_flicker_when_the_model_does(self):
        rough = np.random.default_rng(5)

        def unsure(picture):
            return by_color(picture) * rough.uniform(.8, 1.25) + rough.uniform(-1, 1)
        with tempfile.TemporaryDirectory() as folder:
            clip = focus_video.Clip(film(self.folder, [scene()] * 12))
            survey = rack_focus.Survey(clip, unsure, folder)
            try:
                nears = np.stack([survey.near(i) for i in range(12)])
            finally:
                survey.close()
        self.assertLess(float(np.abs(nears - nears[0]).max()), .05)

    def test_a_cut_is_refused_at_its_time(self):
        other = np.rot90(scene(60, 9, (HEIGHT, WIDTH))).copy()
        source = film(self.folder, [scene()] * 8 + [other] * 8)
        with self.assertRaisesRegex(rack_focus.Unsuitable, r"cuts to another shot at 0\.67 s"):
            self.run_it(source)

    def test_a_flash_and_a_fade_are_not_cuts(self):
        light = [1, 1, 1.5, 1, .8, .6, .4, .2, 0, 0, .3, .7]
        source = film(self.folder, [np.clip(scene() * v, 0, 255).astype(np.uint8) for v in light])
        self.assertEqual(self.run_it(source, points="0,0.23,0.5")["video"]["props"]["duration"], 1.0)

    def test_what_cannot_work_is_refused(self):
        source = film(self.folder, [scene()] * 12)
        for points, kind, note in (("0,0.23,0.5 0.5,0.3,0.6", rack_focus.Unsuitable, "almost equally far"),
                                   ("0,0.5,0.5 0.99,0.2,0.5", ValueError, "ends at 1.00 s; its last frame is at 0.916 s"),
                                   ("5,0.5,0.5", ValueError, "ends at 1.00 s; its last frame is at 0.916 s"),
                                   ("0,0.5,0.5 0.01,0.2,0.5", ValueError, "same frame")):
            with self.subTest(points=points), self.assertRaisesRegex(kind, note):
                self.run_it(source, points=points)
        with self.assertRaisesRegex(rack_focus.Unsuitable, "equally far away"):
            rack_focus.run(source, SETTINGS, self.folder, lambda picture: np.ones(picture.shape[:2], np.float32))
        with mock.patch.object(rack_focus, "LARGEST", 300), self.assertRaisesRegex(ValueError, "320x180"):
            self.run_it(source)
        with mock.patch.object(rack_focus, "LONGEST", .5), self.assertRaisesRegex(ValueError, "longer than"):
            self.run_it(source)

    def test_a_phone_video_stored_sideways_comes_out_upright(self):
        source, turned = film(self.folder, [scene()] * 6), os.path.join(self.folder, "turned.mp4")
        subprocess.run([focus_video.ffmpeg(), "-v", "error", "-display_rotation", "90", "-i", source, "-c", "copy", turned],
                       check=True)
        made = self.run_it(turned, points="0,0.5,0.77")
        self.assertEqual((made["video"]["props"]["width"], made["video"]["props"]["height"]), (HEIGHT, WIDTH))
        upright = np.rot90(self.frames(made["video"])[3], -1)
        self.assertGreater(fine(upright, CARD) / fine(scene(), CARD), .8)
        self.assertLess(fine(upright, WALL) / fine(scene(), WALL), .35)

    def test_a_cut_off_file_is_not_a_shorter_video(self):
        source = film(self.folder, [scene(20 + i) for i in range(24)], name="source.mkv")
        with open(source, "rb") as stream:
            data = stream.read()
        with open(source, "wb") as stream:
            stream.write(data[:len(data) * 2 // 3])
        with self.assertRaises(focus_video.DecodeError):
            self.run_it(source)

    # ---- the provider ----

    def ask(self, path, load=lambda: None, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.effects.rack-focus@1", "inputs": {"video": {"path": path}},
            "settings": {**SETTINGS, **settings}, "output_dir": os.path.join(self.folder, "asked")}}
        out = io.StringIO()
        with mock.patch.object(adapter, "_load_estimator", load), redirect_stdout(out), \
                mock.patch.object(rack_focus, "estimator", lambda load: load() or by_color), \
                mock.patch.object(sys, "stdin", io.StringIO(json.dumps(request) + "\n")):
            adapter.main()
        return json.loads(out.getvalue())

    def test_the_provider_answers_with_results_and_clear_errors(self):
        source = film(self.folder, [scene()] * 6)
        broken = os.path.join(self.folder, "broken.mp4")
        with open(broken, "wb") as stream:
            stream.write(b"not a video")

        def missing():
            raise FileNotFoundError("weights were not found")
        self.assertEqual(set(self.ask(source)["result"]["outputs"]), {"video", "preview"})
        for reply, code in ((self.ask(broken), "input.unreadable"), (self.ask(source, points="x"), "input.invalid"),
                            (self.ask(source, points="0,.2,.5 .4,.25,.5"), "input.unsuitable"),
                            (self.ask(source, load=missing), "provider.missing-model")):
            with self.subTest(code=code):
                self.assertEqual(reply["error"]["data"]["code"], code)
                self.assertTrue(reply["error"]["data"]["fix"])


if __name__ == "__main__":
    unittest.main()
