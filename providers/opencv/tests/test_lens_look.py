"""Tests for video.effects.lens-look. The pictures are drawn here, so what the lens did to them can be measured."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SOURCE)
import lens_look  # noqa: E402
import surface  # noqa: E402

WIDTH, HEIGHT = 320, 180
SIZE = WIDTH, HEIGHT


def flat(level, size=SIZE):
    return np.full((size[1], size[0], 3), level, np.uint8)


def lamp(place=(160, 90), radius=4, color=(255, 255, 255), size=SIZE):
    picture = flat(20, size)
    cv2.circle(picture, place, radius, color, -1)
    return picture


def ask(path, out, **settings):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "video.effects.lens-look@1", "inputs": {"video": {"path": path}},
        "settings": settings, "output_dir": out}}
    return json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True, check=True,
                                     input=json.dumps(request) + "\n", capture_output=True).stdout)


def film(folder, pictures, size=SIZE):
    path = os.path.join(folder, "source.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 12, size)
    for picture in pictures:
        writer.write(picture)
    writer.release()
    return path


class LensLook(unittest.TestCase):
    def test_strength_0_changes_nothing(self):
        picture = np.random.default_rng(1).integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
        for name in lens_look.LENSES:
            np.testing.assert_array_equal(lens_look.Lens(SIZE, lens=name, strength=0).through(picture), picture)

    def test_corners_lose_the_stated_light_and_the_middle_none(self):
        for name, look in lens_look.LENSES.items():
            for strength in (.5, 1):
                with self.subTest(lens=name, strength=strength):
                    seen = lens_look.LIGHT[lens_look.Lens(SIZE, lens=name, strength=strength).through(flat(180))]
                    before = lens_look.LIGHT[180]
                    self.assertAlmostEqual(float(seen[90, 160, 1] / before), 1, delta=.01)
                    for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
                        self.assertAlmostEqual(float(seen[y, x, 1] / before), 1 - strength * look["dark"], delta=.01)

    def test_straight_lines_bulge_outward_by_the_stated_amount(self):
        for name, look in lens_look.LENSES.items():
            with self.subTest(lens=name):
                picture = flat(0)
                picture[:, 40:43] = 200
                lens = lens_look.Lens(SIZE, lens=name, flares=0)
                seen = lens.through(picture)[..., 1].astype(float)[:, :120]
                middle, corner = (row @ np.arange(120) / row.sum() for row in (seen[90], seen[2]))
                across, far = look["bend"][0], np.hypot(159.5, 89.5)
                reach = max(look["fringe"])

                def drawn(y):       # where the line at 41 lands: solve the lens for the place that is drawn from 41
                    x = np.linspace(0, 120, 120001)
                    out = ((x - 159.5) ** 2 + (y - 89.5) ** 2) / far ** 2
                    return x[np.abs(159.5 + (x - 159.5) * (1 + across * out) / (1 + across + reach) - 41).argmin()]

                self.assertAlmostEqual(middle, drawn(90), delta=.3)
                self.assertAlmostEqual(corner, drawn(2), delta=.4)
                self.assertGreater(corner, middle)
                straight = lens_look.Lens(SIZE, lens=name, bend=0, flares=0).through(picture)[..., 1].astype(float)
                middle, corner = (row @ np.arange(WIDTH) / row.sum() for row in (straight[90], straight[2]))
                self.assertAlmostEqual(middle, corner, delta=.35)      # only the coloured fringes are left

    def test_no_empty_edges_at_the_extremes(self):
        for size in (SIZE, (180, 320), (64, 64), (3, 2), (1, 1), (2, 400)):
            for name in lens_look.LENSES:
                with self.subTest(size=size, lens=name):
                    lens = lens_look.Lens(size, lens=name, strength=2, bend=2, flares=2)
                    seen = lens.through(flat(180, size))
                    self.assertEqual(seen.shape, (size[1], size[0], 3))
                    for x, y in lens.maps:
                        self.assertGreaterEqual(min(x.min(), y.min()), -1e-3)
                        self.assertLessEqual(x.max(), size[0] - 1 + 1e-3)
                        self.assertLessEqual(y.max(), size[1] - 1 + 1e-3)

    def test_edges_are_softer_in_the_corner_than_in_the_middle(self):
        size = 1280, 720
        board = np.uint8(np.indices(size[::-1]).sum(0) // 8 % 2 * 120 + 40)
        picture = np.dstack([board] * 3)
        for name in ("anamorphic", "vintage", "wide"):
            seen = lens_look.LIGHT[lens_look.Lens(size, lens=name, bend=0, flares=0).through(picture)][..., 1]
            middle, corner = seen[330:390, 610:670], seen[:60, :60]
            self.assertLess(corner.std() / corner.mean(), .9 * middle.std() / middle.mean())

    def test_an_anamorphic_lamp_streaks_across_and_not_down(self):
        picture = lamp()
        change = lens_look.Lens(SIZE, bend=0).through(picture).astype(int) - \
            lens_look.Lens(SIZE, bend=0, flares=0).through(picture)
        self.assertGreater(change[90, 110, 0], 40)          # 50 pixels to the side
        self.assertGreater(change[90, 210, 0], 40)
        self.assertLess(change[40, 160].max(), 10)          # 50 pixels above
        self.assertGreater(change[90, 110, 0], change[90, 110, 2] + 20)      # blue, as this lens is

    def test_the_flare_takes_the_given_color(self):
        for given in ("#FF0000", "ff0000"):
            lens = lens_look.Lens(SIZE, flare_color=given)
            blue, green, red = lens.flare(lens_look.LIGHT[lamp()])[90, 110]
            self.assertGreater(red, .05)
            self.assertEqual((blue, green), (0, 0))

    def test_a_vintage_lamp_glows_alike_on_all_sides(self):
        flare = lens_look.Lens(SIZE, lens="vintage").flare(lens_look.LIGHT[lamp((160, 90))])[..., 2]
        self.assertGreater(flare[90, 175], .02)
        self.assertAlmostEqual(float(flare[90, 175]), float(flare[105, 160]), delta=.01)

    def test_a_bright_sky_and_grey_things_do_not_flare(self):
        self.assertIsNone(lens_look.Lens(SIZE).flare(lens_look.LIGHT[flat(255)]))
        self.assertIsNone(lens_look.Lens(SIZE).flare(lens_look.LIGHT[lamp(color=(225, 225, 225))]))
        sky = flat(20)
        sky[:90] = 255
        lens = lens_look.Lens(SIZE)
        flare = lens.flare(lens_look.LIGHT[sky])
        self.assertLess(0 if flare is None else flare[30, 160].max(), .02)

    def test_pixels_that_are_not_square_still_give_a_round_glow(self):
        flare = lens_look.Lens((160, 180), 2.0, "vintage").flare(
            lens_look.LIGHT[lamp((80, 90), 2, size=(160, 180))])[..., 2]
        self.assertAlmostEqual(float(flare[90, 80 + 8]), float(flare[90 + 16, 80]), delta=.03)

    def test_the_file_keeps_its_size_length_and_rate_and_does_not_flicker(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = film(folder, [lamp()] * 9), os.path.join(folder, "out")
            os.mkdir(out)
            video = ask(source, out)["result"]["outputs"]["video"]
            clip = surface.Clip(video["path"])
            frames = list(clip)
            self.assertEqual((clip.size, round(clip.fps), len(frames)), (SIZE, 12, 9))
            self.assertEqual(video["props"]["duration"], .75)
            self.assertEqual(os.listdir(out), ["video.mp4"])
            self.assertLess(max(np.abs(f.astype(int) - frames[0]).mean() for f in frames), 1)
            self.assertGreater(int(frames[0][90, 110, 0]), 60)          # the streak is in the file

    def test_every_frame_comes_back_in_its_place(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = film(folder, [flat(20 + 12 * i) for i in range(17)]), os.path.join(folder, "out")
            os.mkdir(out)
            path = ask(source, out, lens="modern")["result"]["outputs"]["video"]["path"]
            levels = [int(frame[90, 160, 1]) for frame in surface.Clip(path)]
            self.assertEqual(len(levels), 17)
            for i, level in enumerate(levels):
                self.assertAlmostEqual(level, 20 + 12 * i, delta=4)

    def test_wrong_colors_and_files_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = film(folder, [lamp()] * 2), os.path.join(folder, "out")
            os.mkdir(out)
            for color in ("blue", "#12345", "#1234567", "#", "12345g"):
                self.assertEqual(ask(source, out, flare_color=color)["error"]["data"]["code"], "input.invalid")
            broken = os.path.join(folder, "broken.mp4")
            with open(broken, "wb") as f:
                f.write(b"not a video")
            self.assertEqual(ask(broken, out)["error"]["data"]["code"], "input.unreadable")
            self.assertEqual(os.listdir(out), [])


if __name__ == "__main__":
    unittest.main()
