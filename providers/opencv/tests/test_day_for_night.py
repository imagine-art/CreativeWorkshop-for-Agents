"""Tests for video.color.day-for-night. The scenes are drawn here, so where the sky ends and a lamp is are known."""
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
import day_for_night as dfn  # noqa: E402
import night_scene as scene  # noqa: E402
import surface  # noqa: E402

WIDTH, HEIGHT = 384, 216
SIZE = WIDTH, HEIGHT
SKY = {"blue": (235, 190, 150), "white": (246, 246, 246), "sunset": (110, 165, 225)}


def street(sky="blue", shift=0, wide=WIDTH):
    """A wall with windows below an open sky, and where the sky is. `shift` moves the wall to the left."""
    rng = np.random.default_rng(3)
    wall = cv2.resize(rng.integers(50, 130, (30, 150, 3), np.uint8), (wide + 200, HEIGHT), interpolation=cv2.INTER_CUBIC)
    for x in range(10, wide + 190, 46):
        cv2.rectangle(wall, (x, 130), (x + 18, 165), (30, 32, 36), -1)
    roof = (80 + 14 * np.sin(np.arange(wide + 200) / 21)).astype(int)
    above = np.arange(HEIGHT)[:, None] < roof
    wall[above] = SKY[sky]
    return wall[:, shift:shift + wide].copy(), above[:, shift:shift + wide]


def ask(path, out, **settings):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "video.color.day-for-night@1", "inputs": {"video": {"path": path}},
        "settings": settings, "output_dir": out}}
    return json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True, check=True,
                                     input=json.dumps(request) + "\n", capture_output=True).stdout)


def film(folder, pictures, fps=12):
    path = os.path.join(folder, "source.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, pictures[0].shape[1::-1])
    for picture in pictures:
        writer.write(picture)
    writer.release()
    return path


def light(picture):
    return dfn.LIGHT[picture] @ dfn.SIGHT


def at_night(picture, time="moonlight", strength=1, lamps="", sky=True):
    """One picture through all the steps, without a file."""
    tiny = scene.small(picture)
    found = scene.Sky([tiny]) if sky else None
    ground, above, horizon = dfn.measure([tiny], found if found and found.colours is not None else None)
    lit = [dfn.Lamp(SIZE, lamp, np.float32([[lamp[0] * WIDTH, lamp[1] * HEIGHT, 1]])) for lamp in dfn.read_lamps(lamps)]
    night = dfn.Night(SIZE, ground, above, horizon, strength, time, lit)
    if above is None:
        return night.through(0, picture, None)
    return night.through(0, picture, *scene.sharpen(found.read(tiny), tiny, picture))


class DayForNight(unittest.TestCase):
    def test_strength_0_changes_nothing(self):
        picture, _ = street()
        for time in dfn.TIMES:
            np.testing.assert_array_equal(at_night(picture, time, 0, "0.5,0.7"), picture)

    def test_a_little_strength_is_a_little_change_in_the_sky_too(self):
        for sky in SKY:
            picture, _ = street(sky)
            for time in dfn.TIMES:
                with self.subTest(sky=sky, time=time):
                    change = np.abs(at_night(picture, time, .01).astype(int) - picture)
                    self.assertLessEqual(change.max(), 9)           # the edge of the sky included

    def test_ground_and_sky_come_to_the_level_of_each_time(self):
        picture, above = street()
        inside = cv2.erode(above.astype(np.uint8), np.ones((13, 13))) > 0, cv2.dilate(above.astype(np.uint8), np.ones((13, 13))) == 0
        before, last = light(picture), None
        for time in ("dusk", "moonlight", "deep-night"):
            seen = light(at_night(picture, time))
            sky, ground = (float(np.median(seen[part])) for part in inside)
            self.assertLess(sky, .2 * np.median(before[inside[0]]))
            self.assertLess(ground, .6 * np.median(before[inside[1]]))
            if last:
                self.assertLess(sky, last[0])
                self.assertLess(ground, last[1])
            last = sky, ground

    def test_more_strength_is_darker_and_nothing_gets_brighter(self):
        picture, _ = street()
        levels = [light(at_night(picture, strength=s)).mean() for s in (0, .25, .5, .75, 1)]
        self.assertEqual(levels, sorted(levels, reverse=True))
        dark = np.full_like(picture, 12)
        self.assertLessEqual(light(at_night(dark, sky=False)).max(), dfn.LIGHT[14])

    def test_moonlight_takes_color_away_and_turns_it_blue(self):
        red = np.full((HEIGHT, WIDTH, 3), (40, 40, 200), np.uint8)
        blue, _, seen_red = at_night(red, sky=False).reshape(-1, 3).mean(0)
        self.assertLess(seen_red / max(blue, 1), 2.5)           # it was 5
        grey = at_night(np.full_like(red, 128), sky=False).reshape(-1, 3).mean(0)
        self.assertGreater(grey[0], grey[2] + 5)

    def test_blue_white_and_sunset_skies_are_found(self):
        for name in SKY:
            with self.subTest(sky=name):
                picture, above = street(name)
                sky = scene.Sky([picture])
                self.assertAlmostEqual(sky.share, above.mean(), delta=.04)
                found = sky.read(picture) > .5
                self.assertGreater((found & above).sum() / (found | above).sum(), .93)

    def test_walls_leaves_and_dark_ceilings_are_no_sky(self):
        rng = np.random.default_rng(5)
        for colour in ((40, 60, 95), (40, 120, 50), (45, 45, 45)):
            noise = cv2.resize(rng.integers(-14, 14, (54, 96, 3)).astype(np.float32), SIZE)
            picture = np.clip(noise + colour, 0, 255).astype(np.uint8)
            picture[150:] = (90, 110, 120)
            self.assertIsNone(scene.Sky([picture]).colours, colour)

    def test_a_bright_wall_whose_colors_go_on_below_is_no_sky(self):
        rng = np.random.default_rng(6)
        wall = 165 + cv2.resize(rng.integers(-18, 18, (27, 48)).astype(np.float32), SIZE, interpolation=cv2.INTER_CUBIC)
        picture = np.dstack([wall * .85, wall * .95, wall]).astype(np.uint8)
        picture[90:98] = (60, 64, 70)       # a ledge across the wall
        self.assertIsNone(scene.Sky([picture]).colours)

    def test_the_box_limits_where_the_sky_is_looked_for(self):
        picture, _ = street()
        found = scene.Sky([picture], [0, 0, .5, 1]).read(picture)
        self.assertGreater(found[:60, :180].min(), .9)
        self.assertEqual(found[:, 192:].max(), 0)

    def test_thin_things_in_front_of_the_sky_get_no_bright_rim(self):
        big = np.full((HEIGHT * 4, WIDTH * 4, 3), SKY["blue"], np.uint8)
        big[600:] = (40, 50, 45)
        for x in range(100, WIDTH * 4, 150):
            cv2.line(big, (x, 620), (x + 90, 200), (35, 40, 40), 14, cv2.LINE_AA)
        picture = cv2.resize(big, SIZE, interpolation=cv2.INTER_AREA)
        seen = light(at_night(picture))[40:150]
        self.assertLess(seen.max(), 2.5 * np.median(seen) + .004)

    def test_a_sky_does_not_flicker(self):
        rng = np.random.default_rng(8)
        frames = [np.clip(street(shift=i)[0] + rng.normal(0, 4, (HEIGHT, WIDTH, 3)), 0, 255).astype(np.uint8) for i in range(12)]
        sky = scene.Sky(frames[::4])
        shares = [float(sky.read(f).mean() - street(shift=i)[1].mean()) for i, f in enumerate(frames)]
        self.assertLess(np.abs(np.diff(shares)).max(), .006)

    def test_a_lamp_lights_what_is_near_it_in_its_own_color(self):
        picture = np.full((HEIGHT, WIDTH, 3), 150, np.uint8)
        dark = at_night(picture, sky=False).astype(int)
        for colour, channel in (("#FF2000", 2), ("#2040FF", 0)):
            added = at_night(picture, lamps=f"0.5,0.5,0.04,{colour}", sky=False).astype(int) - dark
            near, far = added[108, 192 + 25], added[108, 10]
            self.assertGreater(near[channel], 30)
            self.assertEqual(near.argmax(), channel)
            self.assertLess(far.max(), .35 * near[channel])
        black = at_night(np.zeros_like(picture), lamps="0.5,0.5,0.04", sky=False)
        self.assertLess(black[108, 192 + 45].max(), .5 * (dark[108, 237].max() + 40))     # black things stay dark

    def test_a_lit_window_keeps_its_shape(self):
        seen = light(at_night(np.full((HEIGHT, WIDTH, 3), 90, np.uint8), lamps="0.5,0.5,0.1x0.3", sky=False))
        rows, columns = (np.flatnonzero(line > .5 * seen.max()) for line in (seen[:, 192], seen[108]))
        self.assertAlmostEqual(len(columns), .1 * WIDTH, delta=5)
        self.assertAlmostEqual(len(rows), .3 * HEIGHT, delta=5)

    def test_lamps_follow_a_moving_camera_from_any_frame(self):
        frames = [cv2.cvtColor(street(shift=3 * i)[0], cv2.COLOR_BGR2GRAY) for i in range(20)]
        for start in (0, 11, 19):
            path = scene.follow(frames, start, np.float32([200 - 3 * start, 148]), 40)
            truth = np.float32([[200 - 3 * i, 148] for i in range(20)])
            self.assertLess(np.abs(path[:, :2] - truth).max(), 1)
            self.assertLess(np.abs(path[:, 2] - 1).max(), .02)

    def test_a_lamp_can_leave_the_picture_but_not_get_lost_inside_it(self):
        frames = [cv2.cvtColor(street(shift=8 * i)[0], cv2.COLOR_BGR2GRAY) for i in range(20)]
        path = scene.follow(frames, 0, np.float32([60, 148]), 40)
        self.assertLess(path[-1, 0], 0)
        frames[5:] = [np.random.default_rng(i).integers(0, 255, (HEIGHT, WIDTH), np.uint8) for i in range(15)]
        with self.assertRaises(scene.Lost):
            scene.follow(frames, 0, np.float32([200, 148]), 40)
        with self.assertRaises(scene.Lost):
            scene.follow([np.full((HEIGHT, WIDTH), 90, np.uint8)] * 3, 0, np.float32([200, 148]), 40)

    def test_settings_are_read_or_refused(self):
        lamps = dfn.read_lamps("0.2,0.3 0.5,0.5,0.1 0.7,0.4,0.05x0.2,#00FF00")
        self.assertEqual([lamp[:4] for lamp in lamps], [(.2, .3, .03, 0), (.5, .5, .1, 0), (.7, .4, .05, .2)])
        np.testing.assert_allclose(lamps[2][4], [0, 1, 0])
        for wrong in ("0.2", "a,b", "2,0.5", "0.5,0.5,0.9", "0.5,0.5,0", "0.5,0.5,#12", "0.5,0.5,#000000", "0..5,0.5",
                      "0.5,0.5 " * 21):
            with self.assertRaises(ValueError, msg=wrong):
                dfn.read_lamps(wrong)
        self.assertEqual((dfn.read_box("auto"), dfn.read_box("none"), dfn.read_box("0,0,1,0.5")), (None, False, [0, 0, 1, .5]))
        for wrong in ("sky", "0,0,1", "0,0,0,1", "0,0,2,1", "0.5,0,0.2,1", "nan,0,1,1"):
            with self.assertRaises(ValueError, msg=wrong):
                dfn.read_box(wrong)

    def test_the_file_keeps_its_size_length_and_rate_and_is_the_same_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            source = film(folder, [street(shift=2 * i)[0] for i in range(10)])
            taken = []
            for name in ("one", "two"):
                out = os.path.join(folder, name)
                os.mkdir(out)
                video = ask(source, out, lights="0.5,0.68,0.05x0.16", lights_at=.25)["result"]["outputs"]["video"]
                clip = surface.Clip(video["path"])
                taken.append(list(clip))
                self.assertEqual((clip.size, round(clip.fps), len(taken[-1])), (SIZE, 12, 10))
                self.assertEqual(os.listdir(out), ["video.mp4"])
            np.testing.assert_array_equal(*taken)
            for i, frame in enumerate(taken[0]):        # the lamp moved with the wall: it was placed in frame 3
                line = light(frame)[135:160].mean(0)
                columns = np.flatnonzero(line > .6 * line.max())
                self.assertAlmostEqual(columns.mean(), 192 - 2 * (i - 3), delta=3)

    def test_cuts_wrong_settings_and_broken_files_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, "out")
            os.mkdir(out)
            first = street()[0]
            source = film(folder, [first] * 3)
            for settings in ({"lights": "here"}, {"sky": "top"}):
                self.assertEqual(ask(source, out, **settings)["error"]["data"]["code"], "input.invalid")
            self.assertEqual(ask(source, out, lights="0.5,0.7", lights_at=9)["error"]["data"]["code"], "input.unsuitable")
            other = np.random.default_rng(2).integers(0, 90, (6, 8, 3), np.uint8)
            cut = film(folder, [first] * 3 + [cv2.resize(other, SIZE, interpolation=cv2.INTER_NEAREST)] * 3)
            for lights in ("", "0.5,0.7"):
                self.assertEqual(ask(cut, out, lights=lights)["error"]["data"]["code"], "input.unsuitable")
            with open(source, "wb") as f:
                f.write(b"not a video")
            self.assertEqual(ask(source, out)["error"]["data"]["code"], "input.unreadable")
            self.assertEqual(os.listdir(out), [])


if __name__ == "__main__":
    unittest.main()
