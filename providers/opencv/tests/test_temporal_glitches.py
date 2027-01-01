"""Tests for video.analyze.temporal-glitches. Every scene is drawn here, so when and where it breaks is known."""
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
import surface  # noqa: E402
import temporal_glitches as glitches  # noqa: E402

WIDTH, HEIGHT, FPS, COUNT, BREAK = 480, 270, 24, 20, 9
PLACE = 300, 90, 70, 60                      # x, y, width, height


def texture(seed, width, height, grain=20):
    rough = np.random.default_rng(seed).integers(60, 190, (height // grain + 2, width // grain + 2, 3), np.uint8)
    return cv2.resize(rough, (width, height), interpolation=cv2.INTER_CUBIC)


def scene(change=None, pan=2, speed=5, count=COUNT, seed=1):
    """A camera moving over a wall while something crosses it. `change(picture, number, shift)` breaks it."""
    wall, thing = texture(seed, WIDTH + 200, HEIGHT), texture(seed + 50, 60, 50, 9)
    for number in range(count):
        picture = wall[:, pan * number:pan * number + WIDTH].copy()
        left = 20 + speed * number
        part = picture[190:240, left:left + 60]
        part[:] = thing[:, :part.shape[1]]
        if change:
            picture = change(picture, number, pan * (number - BREAK))
        yield picture


def patch(first=BREAK, last=COUNT, color=(30, 30, 230)):
    x, y, width, height = PLACE

    def change(picture, number, shift):
        if first <= number <= last:
            picture[y:y + height, x - shift:x - shift + width] = color
        return picture
    return change


def search(pictures, sensitivity=.5, minimum_area=.003, ignore_cuts=True):
    look = glitches.Search(sensitivity, minimum_area, ignore_cuts)
    for picture in pictures:
        look.add(picture)
    return look.done(1 / FPS)


def overlap(box, place=PLACE):
    left, top, right, bottom = (value * glitches.TILE for value in box)
    x, y, width, height = place
    both = max(0, min(right, x + width) - max(left, x)) * max(0, min(bottom, y + height) - max(top, y))
    return both / ((right - left) * (bottom - top) + width * height - both)


def film(folder, pictures, name="source.mp4", fps=FPS):
    path, writer = os.path.join(folder, name), None
    for picture in pictures:
        writer = writer or cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, picture.shape[1::-1])
        writer.write(picture)
    writer.release()
    return path


def ask(path, out, **settings):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "video.analyze.temporal-glitches@1", "inputs": {"video": {"path": path}},
        "settings": settings, "output_dir": out}}
    return json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True, check=True,
                                     input=json.dumps(request) + "\n", capture_output=True).stdout)


class TemporalGlitches(unittest.TestCase):
    def one(self, change, kinds, first=BREAK, last=None, **settings):
        found, cuts = search(scene(change), **settings)
        self.assertEqual([(f.first, f.last) for f in found], [(first, first if last is None else last)])
        self.assertIn(found[0].kind, kinds)
        self.assertEqual(cuts, [])
        self.assertGreater(overlap(found[0].box), .5)
        return found[0]

    def test_something_that_pops_in_is_found_where_and_when_it_does(self):
        self.assertTrue(self.one(patch(), ["appears"]).stays)

    def test_something_that_vanishes_is_found(self):
        self.assertTrue(self.one(patch(0, BREAK - 1), ["vanishes"]).stays)

    def test_a_flash_is_one_finding_with_its_real_length(self):
        for frames in (1, 3):
            with self.subTest(frames=frames):
                self.assertFalse(self.one(patch(BREAK, BREAK + frames - 1), ["flash"], last=BREAK + frames - 1).stays)

    def test_a_change_in_the_first_or_last_step_is_found(self):
        self.one(patch(COUNT - 1), ["appears"], first=COUNT - 1)
        self.one(patch(0, 0), ["vanishes"], first=1)

    def test_a_flash_next_to_either_end_is_still_a_flash(self):
        for first, last in ((1, 1), (2, 2), (1, 2), (1, 3), (17, 17), (18, 18), (17, 18), (16, 18)):
            with self.subTest(first=first, last=last):
                self.assertFalse(self.one(patch(first, last), ["flash"], first=first, last=last).stays)

    def test_a_flash_next_to_a_cut_is_still_a_flash(self):
        for first in (BREAK + 1, BREAK - 2):
            with self.subTest(first=first):
                flash = patch(first, first)

                def change(picture, number, shift):
                    return flash(picture if number < BREAK else 255 - picture, number, shift)
                found, cuts = search(scene(change))
                self.assertEqual([(f.first, f.last, f.kind) for f in found], [(first, first, "flash")])
                self.assertEqual(cuts, [BREAK])

    def test_a_part_that_moves_at_once_is_found(self):
        def shift(picture, number, _):
            if number >= BREAK:
                picture[60:180, 260:400] = np.roll(picture[60:180, 260:400], 25, axis=0)
            return picture
        found, _ = search(scene(shift, pan=0))
        self.assertEqual({f.first for f in found}, {BREAK})
        self.assertGreater(overlap(found[0].box, (260, 60, 140, 120)), .4)

    def test_steady_movement_is_not_reported(self):
        for pan, speed in ((0, 0), (0, 3), (2, 5), (8, 0), (3, 18)):
            with self.subTest(pan=pan, speed=speed):
                self.assertEqual(search(scene(pan=pan, speed=speed)), ([], []))

    def test_noise_fades_and_slow_light_are_not_reported(self):
        def noise(picture, number, _):
            grain = np.random.default_rng(number).normal(0, 5, picture.shape)
            return np.clip(picture + grain, 0, 255).astype(np.uint8)

        def fade(picture, number, _):
            return (picture * (1 - number / COUNT)).astype(np.uint8)

        def dissolve(picture, number, _):
            part = min(1, max(0, (number - 4) / 12))
            return cv2.addWeighted(picture, 1 - part, texture(9, WIDTH, HEIGHT), part, 0)
        for change in (noise, fade, dissolve):
            with self.subTest(change=change.__name__):
                self.assertEqual(search(scene(change)), ([], []))

    def test_a_cut_is_listed_apart_unless_asked_for(self):
        def cut(picture, number, _):
            return picture if number < BREAK else texture(7, WIDTH, HEIGHT, 33)
        self.assertEqual(search(scene(cut)), ([], [BREAK]))
        found, cuts = search(scene(cut), ignore_cuts=False)
        self.assertEqual(([(f.kind, f.first) for f in found], cuts), ([("cut", BREAK)], [BREAK]))

    def test_one_foreign_frame_is_a_flash_and_not_two_cuts(self):
        def foreign(picture, number, _):
            return picture if number != BREAK else texture(7, WIDTH, HEIGHT, 33)
        found, cuts = search(scene(foreign))
        self.assertEqual(([(f.kind, f.first, f.last, f.area > .9) for f in found], cuts), ([("flash", BREAK, BREAK, True)], []))

    def test_smaller_and_fainter_changes_need_the_settings_for_them(self):
        def faint(picture, number, shift):
            if number >= BREAK:
                part = picture[90:150, 300 - shift:370 - shift]
                part[:] = np.clip(part.astype(int) + 13, 0, 255)
            return picture
        self.assertEqual(search(scene(faint), sensitivity=.2)[0], [])
        self.assertEqual([f.first for f in search(scene(faint), sensitivity=.9)[0]], [BREAK])
        self.assertEqual(search(scene(patch()), minimum_area=.1)[0], [])

    def test_a_larger_and_stronger_change_is_more_severe(self):
        strong = self.one(patch(), ["appears"]).severity
        weak = self.one(patch(color=(120, 120, 165)), ["appears", "changes"]).severity
        self.assertGreater(strong, weak)
        self.assertTrue(1 <= weak < strong <= 100)

    def test_the_report_has_the_time_and_place_and_the_overview_shows_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = film(folder, scene(patch(BREAK, BREAK + 1)))
            answer = ask(path, folder)["result"]["outputs"]
            with open(answer["report"]["path"], encoding="utf-8") as stream:
                report = json.load(stream)
            self.assertEqual((report["frames"], report["found"], report["listed"], report["cuts"]), (COUNT, 1, 1, []))
            self.assertAlmostEqual(report["duration"], COUNT / FPS, delta=.002)
            row = report["findings"][0]
            self.assertEqual((row["kind"], row["frame"], row["last_frame"]), ("flash", BREAK, BREAK + 1))
            self.assertAlmostEqual(row["time"], BREAK / FPS, delta=.002)
            self.assertAlmostEqual(row["until"], (BREAK + 2) / FPS, delta=.002)
            for value, wanted, size in zip(row["box"], PLACE, (WIDTH, HEIGHT) * 2):
                self.assertAlmostEqual(value, wanted / size, delta=.05)
            sheet = cv2.imread(answer["overview"]["path"])
            self.assertEqual(sheet.shape[1::-1], (answer["overview"]["props"]["width"], answer["overview"]["props"]["height"]))
            red = (sheet[:, :, 2] > 180) & (sheet[:, :, 1] < 80)
            before, during, after = (int(red[:, left:left + 170].sum()) for left in (480, 660, 840))
            self.assertGreater(during, 2000)
            self.assertLess(max(before, after), 50)

    def test_max_results_keeps_the_worst_and_still_counts_the_rest(self):
        def two(picture, number, shift):
            picture = patch()(picture, number, shift)
            if number >= BREAK + 5:
                picture[30:60, 60:90] = 250, 250, 250
            return picture
        with tempfile.TemporaryDirectory() as folder:
            path = film(folder, scene(two, pan=0))
            glitches.analyze(path, {"max_results": 1}, folder)
            with open(os.path.join(folder, "glitches.json"), encoding="utf-8") as stream:
                report = json.load(stream)
        self.assertEqual((report["found"], report["listed"], report["findings"][0]["frame"]), (2, 1, BREAK))

    def test_a_clean_upright_clip_gives_an_empty_report_and_an_overview(self):
        with tempfile.TemporaryDirectory() as folder:
            path = film(folder, (np.rot90(picture).copy() for picture in scene()))
            glitches.analyze(path, {}, folder)
            with open(os.path.join(folder, "glitches.json"), encoding="utf-8") as stream:
                report = json.load(stream)
            self.assertEqual((report["width"], report["height"], report["findings"]), (HEIGHT, WIDTH, []))
            self.assertGreater(int(cv2.imread(os.path.join(folder, "glitches.png")).max()), 200)

    def test_times_follow_uneven_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            path, uneven = film(folder, scene(patch())), os.path.join(folder, "uneven.mkv")
            subprocess.run([surface.ffmpeg(), "-v", "error", "-i", path, "-vf", "setpts='(N+gte(N,5)*24)/24/TB'",
                            "-fps_mode", "passthrough", "-c:v", "ffv1", uneven], check=True)
            glitches.analyze(uneven, {}, folder)
            with open(os.path.join(folder, "glitches.json"), encoding="utf-8") as stream:
                report = json.load(stream)
        self.assertEqual((report["frames"], report["findings"][0]["frame"]), (COUNT, BREAK))
        self.assertAlmostEqual(report["findings"][0]["time"], BREAK / FPS + 1, delta=.003)

    def test_the_same_clip_gives_the_same_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path, seen = film(folder, scene(patch())), []
            for name in ("one", "two"):
                out = os.path.join(folder, name)
                os.mkdir(out)
                glitches.analyze(path, {}, out)
                files = []
                for file in ("glitches.json", "glitches.png"):
                    with open(os.path.join(out, file), "rb") as stream:
                        files.append(stream.read())
                seen.append(files)
        self.assertEqual(*seen)

    def test_files_that_cannot_be_checked_say_why(self):
        with tempfile.TemporaryDirectory() as folder:
            words = os.path.join(folder, "words.mp4")
            with open(words, "w", encoding="utf-8") as stream:
                stream.write("not a video")
            self.assertEqual(ask(words, folder)["error"]["data"]["code"], "input.unreadable")
            still = film(folder, scene(count=1), "still.mp4")
            self.assertEqual(ask(still, folder)["error"]["data"]["code"], "input.unsuitable")
            path, cut = film(folder, scene()), os.path.join(folder, "cut.avi")
            subprocess.run([surface.ffmpeg(), "-v", "error", "-i", path, "-c:v", "rawvideo", cut], check=True)
            os.truncate(cut, os.path.getsize(cut) * 2 // 3)
            self.assertIn("error", ask(cut, folder))
            self.assertFalse(os.path.exists(os.path.join(folder, "glitches.json")))


if __name__ == "__main__":
    unittest.main()
