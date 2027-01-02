"""Tests for motion capture. The figure in the two videos was made for them, so the true place of every joint is known."""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile

import av
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
VIDEOS = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "video")
sys.path.insert(0, SRC)
import adapter  # noqa: E402
import capture  # noqa: E402
import capture_follow as follow  # noqa: E402
import capture_look as look  # noqa: E402
import capture_pair as pair  # noqa: E402
import capture_solve as solve  # noqa: E402

FRONT, SIDE = (os.path.join(VIDEOS, f"figure-{name}.mp4") for name in ("front", "side"))
FILMED = {"view_angle": 50, "height": 176}         # as the figure was made
BONES = {"upper arm": ("Arm", "ForeArm", "shoulder", "elbow"), "forearm": ("ForeArm", "Hand", "elbow", "wrist"),
         "thigh": ("UpLeg", "Leg", "hip", "knee"), "shin": ("Leg", "Foot", "knee", "ankle")}
with open(os.path.join(HERE, "figure.json"), encoding="utf-8") as _file:
    TRUE = {name: np.array(places) / 10 for name, places in json.load(_file)["joints"].items()}        # centimetres


def read_bvh(path):
    """{joint: its places} and the seconds of one picture; written apart from the code that it tests."""
    with open(path, encoding="ascii") as file:
        lines = file.read().split("\n")
    names, holders, offsets, channels, open_ones, now, at = [], [], [], [], [], -1, 1
    while lines[at] != "MOTION":
        words = lines[at].split()
        at += 1
        if words[0] in ("ROOT", "JOINT", "End"):
            holders.append(open_ones[-1] if open_ones else -1)
            names.append(words[1] if words[0] != "End" else names[open_ones[-1]] + " end")
            channels.append([])
            now = len(names) - 1
        elif words[0] == "{":
            open_ones.append(now)
        elif words[0] == "}":
            open_ones.pop()
        elif words[0] == "OFFSET":
            offsets.append(np.array(words[1:], float))
        else:
            channels[-1] = words[2:]
    count, step = int(lines[at + 1].split()[1]), float(lines[at + 2].split()[2])
    data = np.array([line.split() for line in lines[at + 3:at + 3 + count]], float)
    places, turns, column = {}, {}, 0
    for name, holder, offset, kinds in zip(names, holders, offsets, channels):
        turn, place = np.tile(np.eye(3), (count, 1, 1)), np.tile(offset, (count, 1))
        for kind in kinds:
            axis, values = "XYZ".index(kind[0]), data[:, column]
            column += 1
            if kind.endswith("position"):
                place[:, axis] += values
            else:
                vector = np.zeros((count, 3))
                vector[:, axis] = np.radians(values)
                turn = turn @ np.stack([cv2.Rodrigues(v)[0] for v in vector])
        if holder >= 0:
            above = names[holder]
            place = places[above] + (turns[above] @ place[..., None])[..., 0]
            turn = turns[above] @ turn
        places[name], turns[name] = place, turn
    assert column == data.shape[1]
    return places, step, data


def degrees(a, b):
    return np.degrees(np.arccos(solve.dot(solve.unit(a), solve.unit(b))[:, 0].clip(-1, 1)))


def errors(places):
    """{(bone, side): by how many degrees it points the wrong way on average}"""
    found = {}
    for bone, (a, b, c, d) in BONES.items():
        for side in solve.SIDES:
            true = TRUE[f"{side.lower()}_{d}"] - TRUE[f"{side.lower()}_{c}"]
            made = places[f"{side}{b}"] - places[f"{side}{a}"]
            count = min(len(true), len(made))
            found[bone, side] = float(degrees(made[:count], true[:count]).mean())
    return found


def write_video(path, pictures, fps=30):
    with av.open(path, "w") as file:
        stream = file.add_stream("h264", rate=fps)
        stream.height, stream.width = pictures[0].shape[:2]
        stream.pix_fmt, stream.options = "yuv420p", {"crf": "20"}
        for picture in pictures:
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                file.mux(packet)
        for packet in stream.encode():
            file.mux(packet)
    return path


def pictures(path):
    return [picture for _, picture in follow.pictures(path, 0, 0)]


class CaptureTests(unittest.TestCase):
    """What comes out of the two videos. Both are looked at only once."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder, cls.original = folder.name, staticmethod(follow.follow)
        cls.films = {}
        files = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
        cls.networks = look.Networks(files)
        cls.one = cls.run_capture("one")
        cls.both = cls.run_capture("both", second=SIDE)

    @classmethod
    def once(cls, path, networks, settings):
        key = path, settings.get("start", 0), settings.get("end", 0), settings.get("people", 1), settings.get("fingers", True)
        if key not in cls.films:
            cls.films[key] = cls.original(path, networks, settings)
        return copy.deepcopy(cls.films[key])

    @classmethod
    def run_capture(cls, name, path=FRONT, second=None, **settings):
        folder = os.path.join(cls.folder, name)
        os.makedirs(folder, exist_ok=True)
        follow.follow = cls.once
        try:
            outputs = capture.capture(path, {**FILMED, **settings}, folder, second)
        finally:
            follow.follow = cls.original
        with open(outputs["report"]["path"], encoding="utf-8") as file:
            return read_bvh(outputs["motion"]["path"])[0], json.load(file), outputs

    def view(self, path=FRONT, **settings):
        follow.follow = self.once
        try:
            return capture.View(path, self.networks, {**FILMED, **settings})
        finally:
            follow.follow = self.original

    def seen(self, path=FRONT):
        view = self.view(path)
        return view.people(np.arange(75) / 30, 30)[0]

    def test_the_bones_point_where_they_do_in_truth(self):
        found = errors(self.one[0])
        self.assertLess(np.mean(list(found.values())), 27, found)
        self.assertLess(found["upper arm", "Left"], 18, found)
        self.assertLess(found["shin", "Left"], 24, found)

    def test_a_second_camera_makes_it_better(self):
        one, both = errors(self.one[0]), errors(self.both[0])
        self.assertLess(np.mean(list(both.values())), 20, both)
        self.assertLess(np.mean(list(both.values())), np.mean(list(one.values())) - 4)
        self.assertLess(both["forearm", "Left"], 0.5 * one["forearm", "Left"])
        told = self.both[1]["second_camera"]
        self.assertAlmostEqual(told["degrees_from_first"], 80, delta=10)
        self.assertAlmostEqual(told["starts_seconds_later"], 0, delta=0.05)
        self.assertTrue(told["placed_precisely"])

    def test_the_second_camera_helps_without_its_exact_place(self):
        before, pair.measure = pair.measure, lambda *given: False
        try:
            places, report, _ = self.run_capture("rough", second=SIDE)
        finally:
            pair.measure = before
        self.assertFalse(report["second_camera"]["placed_precisely"])
        one, rough = errors(self.one[0]), errors(places)
        self.assertLess(rough["forearm", "Left"], 0.7 * one["forearm", "Left"])
        self.assertLess(np.mean(list(rough.values())), np.mean(list(one.values())) - 2)

    def test_the_second_camera_may_start_later(self):
        late = write_video(os.path.join(self.folder, "late.mp4"), pictures(SIDE)[12:])
        places, report, _ = self.run_capture("late", second=late)
        self.assertAlmostEqual(report["second_camera"]["starts_seconds_later"], 0.4, delta=0.07)
        self.assertLess(np.mean(list(errors(places).values())), 23)

    def test_bones_keep_their_length_and_the_size_is_right(self):
        places = self.one[0]
        for a, b in (("LeftArm", "LeftForeArm"), ("RightUpLeg", "RightLeg"), ("LeftLeg", "LeftFoot"), ("Hips", "Spine")):
            self.assertLess(np.ptp(np.linalg.norm(places[a] - places[b], axis=1)), 0.01)
        size = lambda places: np.linalg.norm(places["LeftUpLeg"] - places["LeftFoot"], axis=1).max()
        self.assertAlmostEqual(size(self.run_capture("small", height=88)[0]) / size(places), 0.5, delta=0.02)

    def test_a_standing_foot_does_not_slide(self):
        rest = np.linalg.norm(np.diff(self.one[0]["LeftToeBase"], axis=0), axis=1) * 30       # the left foot stands all the time
        self.assertLess(rest.mean(), 3)
        loose = self.run_capture("loose", steady_feet=False)[0]["LeftToeBase"]
        self.assertGreater(np.linalg.norm(np.diff(loose, axis=0), axis=1).mean() * 30, 2 * rest.mean())
        for name in ("LeftToeBase", "RightToeBase"):
            self.assertGreater(self.one[0][name][:, 1].min(), 0)
            self.assertLess(self.one[0][name][:, 1].min(), 5)

    def test_a_standing_foot_lies_flat(self):
        slope = lambda way: np.degrees(np.arctan2(way[:, 1], np.hypot(way[:, 0], way[:, 2])))
        true = np.median(slope(TRUE["left_toe"] - TRUE["left_ankle"]))
        for places, _, _ in (self.one, self.both):
            self.assertAlmostEqual(np.median(slope(places["LeftToeBase"] - places["LeftFoot"])), true, delta=6)

    def test_without_a_standing_foot_the_body_stays_on_the_floor(self):
        before, solve.STANDS = solve.STANDS, -1
        try:
            places = self.run_capture("floating", steady_feet=False)[0]
        finally:
            solve.STANDS = before
        lowest = np.minimum(places["LeftToeBase"][:, 1], places["RightToeBase"][:, 1])
        self.assertLess(np.abs(lowest - 100 * solve.SOLE).max(), 2)

    def test_the_step_goes_to_the_right_side_and_back(self):
        step = self.one[0]["RightToeBase"][:, 0] - self.one[0]["LeftToeBase"][:, 0]
        true = TRUE["right_toe"][:, 0] - TRUE["left_toe"][:, 0]
        self.assertLess(np.abs(step - true).mean(), 8)
        self.assertLess(step[30:42].mean(), step[:6].mean() - 20)

    def test_it_shakes_less_than_what_the_network_says(self):
        shake = lambda p: np.linalg.norm(np.diff(p, 2, axis=0), axis=-1).mean()
        track = self.view().film["tracks"][0]
        raw = np.array([track.seen_in[n]["world"] for n in sorted(track.seen_in)]) * 100
        for points, name in (((15, 16), "Hand"), ((27, 28), "Foot")):
            made = np.mean([shake(self.one[0][side + name] - self.one[0]["Hips"]) for side in solve.SIDES])
            self.assertLess(made, 0.5 * np.mean([shake(raw[:, point]) for point in points]))

    def test_a_hidden_arm_is_reported_and_stays_calm(self):
        told = [item for item in self.one[1]["people"][0]["guessed"] if item["part"] == "right arm"]
        self.assertTrue(any(item["from"] < 1.4 < item["to"] for item in told), told)
        self.assertFalse(any(item["part"] == "left leg" for item in self.one[1]["people"][0]["guessed"]))
        hand = self.one[0]["RightHand"] - self.one[0]["Hips"]
        self.assertLess(np.linalg.norm(np.diff(hand, axis=0), axis=1).max(), 9)         # centimetres from one picture to the next

    def test_a_camera_that_stands_still_is_not_moving(self):
        self.assertFalse(self.one[1]["camera_moves"])
        self.assertFalse(self.view(SIDE).moving)

    def test_settings_for_games(self):
        places, _, outputs = self.run_capture("spot", travel=False, fps=24, fingers=False)
        self.assertLess(np.ptp(places["Hips"][:, [0, 2]], axis=0).max(), 0.01)
        self.assertEqual(outputs["motion"]["props"]["fps"], 24)
        self.assertAlmostEqual(read_bvh(outputs["motion"]["path"])[1], 1 / 24, places=6)
        self.assertEqual(len(places["Hips"]), 60)
        self.assertFalse(any("Index" in name for name in places))
        self.assertTrue(any("Index" in name for name in self.one[0]))

    def test_the_file_is_what_was_solved(self):
        view = self.view()
        seen = view.people(np.arange(75) / 30, 30)[0]
        movement = solve.Movement(seen, solve.Calm(30, 0.5), solve.upright(seen), 176, True, False)
        path = os.path.join(self.folder, "same.bvh")
        with open(path, "w", encoding="ascii") as file:
            file.write(capture.bvh(movement.skeleton, movement.turns, movement.root, 30))
        places, _, data = read_bvh(path)
        solved = movement.skeleton.places(movement.turns, movement.root) * 100
        for number, name in enumerate(movement.skeleton.names):
            self.assertLess(np.abs(places[name] - solved[:, number]).max(), 0.02, name)
        self.assertLess(np.abs(np.diff(data, axis=0)).max(), 180)           # no jump of a whole turn

    def test_the_same_video_gives_the_same_files(self):
        again = os.path.join(self.folder, "again")
        os.makedirs(again)
        outputs = capture.capture(FRONT, dict(FILMED), again)               # looked at afresh
        for name in ("motion", "everyone", "report"):
            with open(outputs[name]["path"], "rb") as one, open(self.one[2][name]["path"], "rb") as two:
                self.assertTrue(one.read() == two.read(), name)

    def test_two_people_get_a_file_each(self):
        both = [np.hstack([a, np.zeros_like(a[:, :40]), b]) for a, b in zip(pictures(FRONT), pictures(SIDE))][:45]
        path = write_video(os.path.join(self.folder, "two.mp4"), both)
        _, report, outputs = self.run_capture("two", path, people=2, fingers=False)
        self.assertEqual([person["file"] for person in report["people"]], ["person-1.bvh", "person-2.bvh"])
        self.assertTrue(all(person["in_view"] > 0.95 for person in report["people"]))
        with zipfile.ZipFile(outputs["everyone"]["path"]) as file:
            file.extractall(self.folder)
        hips = [read_bvh(os.path.join(self.folder, f"person-{number}.bvh"))[0]["Hips"][:, 0].mean() for number in (1, 2)]
        self.assertGreater(abs(hips[0] - hips[1]), 100)

    def test_a_video_held_upright_by_a_note_in_the_file(self):
        lying = write_video(os.path.join(self.folder, "lying.mp4"), [np.ascontiguousarray(np.rot90(p)) for p in pictures(FRONT)[:20]])
        import imageio_ffmpeg
        path = os.path.join(self.folder, "phone.mp4")
        for turn in ("90", "-90"):
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-display_rotation", turn, "-i", lying, "-c", "copy", path], check=True)
            first = pictures(path)[0]
            if np.abs(first.astype(int) - pictures(FRONT)[0]).mean() < 5:
                break
        else:
            self.fail("the picture is not turned as the file says")
        self.assertEqual(follow.follow(path, self.networks, {"fingers": False})["size"], (360, 480))

    def test_legs_that_were_swapped_are_put_back(self):
        view = self.view()
        wrong = copy.deepcopy(view.film["tracks"][0])
        for number in (20, 21, 33, 50, 51, 52):
            shot = wrong.seen_in[number]
            for name in ("points", "world", "seen"):
                shot[name] = shot[name].copy()
                shot[name][25:33] = shot[name][[solve.OTHER[n] for n in range(25, 33)]]
        make = lambda track: solve.Seen(track, view.film, np.arange(75) / 30, view.focal, view.turns, 30).world
        self.assertLess(np.abs(make(wrong) - make(view.film["tracks"][0])).max(), 1e-6)

    def test_two_different_movements_are_refused(self):
        backwards = write_video(os.path.join(self.folder, "backwards.mp4"), pictures(SIDE)[::-1])
        for second, word in ((backwards, "same movement"), (FRONT, "same line")):
            with self.assertRaises(capture.Unsuitable) as caught:
                self.run_capture("refused", second=second)
            self.assertIn(word, caught.exception.args[0])

    def test_what_cannot_be_used_is_explained(self):
        rng = np.random.default_rng(1)
        empty = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), np.uint8), (0, 0), 6)
        nobody = write_video(os.path.join(self.folder, "nobody.mp4"), [empty] * 12)
        text = os.path.join(self.folder, "text.mp4")
        with open(text, "w") as file:
            file.write("no video")
        for path, settings, code, word in ((nobody, {}, "input.unsuitable", "no person"), (text, {}, "input.unreadable", "cannot be read"),
                                           (FRONT, {"start": 9}, "input.unsuitable", "no pictures"), (FRONT, {"end": 0.1}, "input.unsuitable", "at least 5"),
                                           (FRONT, {"start": 2, "end": 1}, "input.unsuitable", "later than")):
            with self.subTest(word), self.assertRaises(adapter.ProviderError) as caught:
                adapter.invoke({"capability": "animation.capture.from-video@1", "inputs": {"video": {"path": path}}, "settings": settings, "output_dir": self.folder})
            self.assertEqual(caught.exception.code, code)
            self.assertIn(word, str(caught.exception))
            self.assertTrue(caught.exception.fix)


class SolveTests(unittest.TestCase):
    """The arithmetic, with numbers whose answer is known."""

    def test_the_calm_path_is_the_best_one(self):
        rng = np.random.default_rng(0)
        y, w, hold, step = rng.normal(size=(40, 2)), rng.uniform(0, 1, (40, 2)), rng.uniform(0, 2, (39, 1)), rng.normal(size=(39, 2))
        bends, steps = np.diff(np.eye(40), 2, axis=0), np.diff(np.eye(40), axis=0)
        made = solve.settle(y, w, 5.0, step, hold)
        for column in (0, 1):
            square = np.diag(w[:, column] + 1e-9) + 5 * bends.T @ bends + steps.T @ (hold * steps)
            best = np.linalg.solve(square, w[:, column] * y[:, column] + steps.T @ (hold[:, 0] * step[:, column]))
            self.assertLess(np.abs(made[:, column] - best).max(), 1e-9)

    def test_trembling_goes_and_a_punch_stays(self):
        time, rng = np.arange(90) / 30, np.random.default_rng(2)
        angle = 1.6 * np.exp(-((time - 1.5) / 0.12) ** 2)           # out and back in less than half a second
        true = np.stack([np.sin(angle), -np.cos(angle), np.zeros(90)], 1)
        calm = solve.Calm(30, 0.5)(true + rng.normal(0, 0.05, true.shape), np.ones(90))
        still = np.r_[5:30, 60:85]
        self.assertLess(np.linalg.norm(np.diff(calm, 2, axis=0), axis=1)[still].mean(), 0.15 * 0.05 * math.sqrt(18))
        self.assertGreater(calm[:, 0].max(), 0.8 * true[:, 0].max())
        self.assertLessEqual(abs(int(calm[:, 0].argmax()) - int(true[:, 0].argmax())), 1)

    def test_a_gap_is_crossed_calmly_and_a_long_one_comes_to_rest(self):
        time = np.arange(240) / 30
        values, weight = np.stack([np.cos(time), np.sin(time)], 1), np.ones(240)
        weight[60:72] = 0
        values[60:72] = 50
        calm = solve.Calm(30, 0.5)
        self.assertLess(np.abs(calm(values, weight, rest=(0, 0))[55:77] - np.stack([np.cos(time), np.sin(time)], 1)[55:77]).max(), 0.05)
        weight[60:] = 0
        self.assertLess(np.abs(calm(values, weight, rest=(0.2, 0.3))[-1] - (0.2, 0.3)).max(), 0.15)

    def test_the_camera_is_found_from_the_floor_and_from_far_away(self):
        size, focal = (640, 480), 500.0
        k = np.array([[focal, 0, 320], [0, focal, 240], [0, 0, 1]])
        for carried in (0.0, 0.3):
            moves, true = [], []
            for n in range(30):
                turn = cv2.Rodrigues(np.array([0.1 * math.sin(n / 9), 0.02 * n, 0.01 * n]))[0]
                way = np.array([-0.03 * n, 0.002 * n, 0.01 * n]) * (carried > 0)
                move = k @ (turn + np.outer(way, (0, 1, 0)) / 1.4) @ np.linalg.inv(k)        # a floor 1.4 metres below
                moves.append(move / move[2, 2])
                true.append(turn)
            found = solve.camera_turns(np.array(moves), size, focal)
            off = [np.degrees(np.linalg.norm(cv2.Rodrigues(a @ b.T)[0])) for a, b in zip(found, true)]
            self.assertLess(max(off), 1, f"carried {carried}")

    def test_a_momentary_turn_is_a_mistake_and_a_slow_one_is_not(self):
        rng = np.random.default_rng(5)
        body, when = rng.normal(size=(33, 3)), np.arange(90) / 30
        body[[11, 23]], body[[12, 24]] = (0.2, 0, 0), (-0.2, 0, 0)

        def shots(angles):
            made = []
            for angle in angles:
                world = body @ cv2.Rodrigues(np.array([0, float(angle), 0]))[0].T
                made.append({"world": world, "points": world[:, :2].copy(), "seen": np.ones(33), "side": 1.0, "hands": ["left", "right"]})
            return made

        blink = shots(np.zeros(90))
        for shot in blink[40:46]:
            solve._swap(shot, solve.EVERYWHERE, True)
        solve._no_blink(blink, when)
        for shot in blink:
            self.assertTrue(np.array_equal(shot["world"], body))
            self.assertEqual(shot["hands"], ["left", "right"])
        looked = shots(np.zeros(90))            # half a second with the back to the camera
        for shot in looked[40:55]:
            solve._swap(shot, solve.EVERYWHERE, True)
        solve._no_blink(looked, when)
        self.assertEqual([shot["hands"][0] for shot in looked[38:57]], ["left"] * 2 + ["right"] * 15 + ["left"] * 2)
        angles = 2 * math.pi * when             # one turn a second
        turning = shots(angles)
        solve._no_blink(turning, when)
        for shot, untouched in zip(turning, shots(angles)):
            self.assertTrue(np.array_equal(shot["world"], untouched["world"]))

    def test_a_foot_rests_while_the_person_comes_closer(self):
        movement = solve.Movement.__new__(solve.Movement)
        movement.fps, movement.calm, movement.moving = 30, solve.Calm(30, 0.5), True
        movement.seen = types.SimpleNamespace(sure=np.ones((30, 33)), feet=np.tile([0.05, 0.4], (30, 4, 1)))
        depth = np.linspace(6, 4.5, 30)             # one and a half metres in a second
        feet = np.zeros((30, 2, 3))
        self.assertTrue(movement._standing(0, depth, feet, np.zeros((30, 3))).all())
        movement.seen.feet = movement.seen.feet + np.linspace(0, 0.3, 30)[:, None, None]
        self.assertFalse(movement._standing(0, depth, feet, np.zeros((30, 3))).any())

    def test_a_foot_does_not_point_far_aside(self):
        angles = np.radians([0, 10, 80, -120])
        found = solve._ahead(np.stack([np.sin(angles), np.full(4, -0.3), np.cos(angles)], 1))
        turned = np.degrees(np.arctan2(found[:, 0], found[:, 2]))
        self.assertAlmostEqual(turned[0], 0)
        self.assertAlmostEqual(turned[1], 10, delta=1)
        self.assertLessEqual(np.abs(turned).max(), 25.01)
        self.assertTrue(np.all(found[:, 1] == -0.3))

    def test_turns_keep_right_angles(self):
        rng = np.random.default_rng(3)
        a, b = solve.unit(rng.normal(size=(20, 3))), solve.unit(rng.normal(size=(20, 3)))
        self.assertLess(np.abs(solve.turn(solve.least_turn(a, b), a) - b).max(), 1e-9)
        for first, second in ("xy", "yx", "xz", "zx", "yz", "zy"):
            made = solve.axes(**{first: a, second: b})
            self.assertTrue(np.allclose(np.linalg.det(made), 1) and np.allclose(made @ made.transpose(0, 2, 1), np.eye(3)))
            self.assertTrue(np.allclose(made[..., "xyz".index(first)], a))

    def test_depth_comes_back_from_the_length_of_the_bones(self):
        """The true figure, but with arms that reach only a third as far towards the camera or away from it."""
        points = {"shoulder": (11, 12), "elbow": (13, 14), "wrist": (15, 16), "hip": (23, 24), "knee": (25, 26), "ankle": (27, 28), "heel": (29, 30), "toe": (31, 32)}
        true = np.repeat(TRUE["head"][:, None] / 100, 33, axis=1)
        for name, numbers in points.items():
            for side, number in zip(("left", "right"), numbers):
                true[:, number] = TRUE[f"{side}_{name}"] / 100
        true = (true - true[:, [23, 24]].mean(1, keepdims=True)) * (1, -1, -1)
        place = np.array([0, 0, 4.0])
        rays = (true + place) / (true + place)[..., 2:]
        flat = true.copy()
        for shoulder, elbow, wrist in solve.ARMS:
            flat[:, [elbow, wrist], 2] = flat[:, [shoulder], 2] + (true[:, [elbow, wrist], 2] - true[:, [shoulder], 2]) / 3
        found, _ = solve.deepen(flat.copy(), rays, np.ones((len(true), 33)), 30)
        off = lambda world: np.mean([degrees(world[:, b] - world[:, a], true[:, b] - true[:, a]).mean() for arm in solve.ARMS for a, b in zip(arm, arm[1:])])
        self.assertGreater(off(flat), 10)
        self.assertLess(off(found), 0.8 * off(flat))

    def test_a_hand_that_points_at_the_camera_gets_its_depth(self):
        flat = np.zeros((1, 21, 3))
        for finger, base in enumerate((5, 9, 13, 17)):
            for joint in range(4):
                flat[0, base + joint] = (0.02 * (finger - 1.5), -0.09 - 0.03 * joint, 0)
        tilt = cv2.Rodrigues(np.array([math.radians(60), 0, 0]))[0]
        true = flat @ tilt.T
        found = solve._deep_hand(true * (1, 1, 0.25), 0.09)             # the network saw a quarter of the depth
        self.assertLess(degrees(found[:, 9], true[:, 9])[0], 3)
        self.assertLess(degrees(found[:, 12] - found[:, 9], true[:, 12] - true[:, 9])[0], 3)

    def test_the_second_camera_is_placed_by_crossing_lines_of_sight(self):
        rng = np.random.default_rng(4)
        points = rng.normal(size=(400, 3)) * (0.4, 0.6, 0.4) + (0, 0, 3)
        turn = cv2.Rodrigues(np.array([0.05, math.radians(70), 0.02]))[0]
        way = np.array([0, 0, 3.2]) - turn @ np.array([0, 0, 3.0])
        sight = lambda p: p[:, :2] / p[:, 2:] + rng.normal(0, 0.008, (400, 2))
        rough = cv2.Rodrigues(np.array([0.0, math.radians(80), 0]))[0]
        found, ahead = pair._between_cameras(sight(points), sight(points @ turn.T + way), rough, way + (0.3, 0.1, -0.2))
        self.assertLess(np.degrees(np.linalg.norm(cv2.Rodrigues(found @ turn.T)[0])), 4)
        self.assertLess(degrees(ahead[None], way[None])[0], 4)


class HandTests(unittest.TestCase):
    def test_a_finger_bends_as_it_was_seen(self):
        """A flat hand and a fist, put in place of what the network says."""
        view_points = {}
        for name, bend in (("flat", 0.0), ("fist", 1.3)):
            hand = np.zeros((21, 3))
            hand[1:5] = [(0.02, -0.02, 0.03), (0.04, -0.03, 0.05), (0.06, -0.03, 0.06), (0.08, -0.03, 0.07)]
            for finger, base in enumerate((5, 9, 13, 17)):
                place, angle = np.array([0.09, 0, 0.03 - 0.02 * finger]), 0.0
                hand[base] = place
                for joint in range(1, 4):
                    angle += bend
                    place = place + 0.03 * np.array([math.cos(angle), -math.sin(angle), 0])
                    hand[base + joint] = place
            view_points[name] = hand
        for name, wanted in (("flat", 0), ("fist", 1.3)):
            movement = solve.Movement.__new__(solve.Movement)
            sizes = {"trunk": 0.5, "shoulders": 0.36, "hips": 0.2, "upper arm": 0.28, "forearm": 0.25, "thigh": 0.42, "shin": 0.42, "foot": 0.2, "sole": 0.06, "toes": 0.12}
            movement.skeleton, movement.calm = solve.Skeleton(sizes, True), solve.Calm(30, 0.5)
            movement.turns = np.tile(np.eye(3), (30, len(movement.skeleton.names), 1, 1))
            points = np.tile(view_points[name], (30, 1, 1))
            for finger, numbers in solve.FINGERS[1:]:
                movement._finger("Left", 1, finger, numbers, points, np.ones(30))
                places = movement.skeleton.places(movement.turns, np.zeros((30, 3)))
                at = lambda n: places[:, movement.part(f"LeftHand{finger}{n}")]
                self.assertAlmostEqual(math.radians(degrees(at(2) - at(1), at(3) - at(2))[15]), wanted, delta=0.05, msg=(name, finger))


if __name__ == "__main__":
    unittest.main()
