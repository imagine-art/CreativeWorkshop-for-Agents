"""Tests for animation.animate.from-video. A plain figure of points moves here in a known way, and dancer.mp4 is a drawn person."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures")
sys.path[:0] = [SOURCE, HERE]
import animate_drawing  # noqa: E402
import body_motion  # noqa: E402
import figure  # noqa: E402
import moves  # noqa: E402
import puppet  # noqa: E402
import surface  # noqa: E402
from test_animate_drawing import stick  # noqa: E402

DANCER, DRAWING = os.path.join(FIXTURES, "video", "dancer.mp4"), os.path.join(FIXTURES, "image", "drawing.jpg")


def pointing(angle, outward, size):
    return np.array([outward * np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * size


def person(count=60, left=(30, 30), right=(30, 30), squat=0.0, up=0.0, knees="out"):
    """33 points for every frame of somebody 400 pixels tall who faces the camera. Arms are (upper, lower) angles as seen in the
    picture, squat and up are shares of the leg. Everything may change over time. Knees go out to the sides or to the camera."""
    over = lambda value: np.broadcast_to(np.asarray(value, float), (count,))
    points = np.zeros((count, 33, 4))
    points[..., 3] = .99
    for n in range(count):
        sink, rise = over(squat)[n], over(up)[n]
        hips = np.array([200, 400 - 200 * (1 - sink) - 200 * rise])
        chest = hips - (0, 120)
        for side, outward, arm in ((0, 1, left), (1, -1, right)):       # the person's left is at the right of the picture
            place = dict.fromkeys(body_motion.POINTS)
            place["hip"], place["ear"] = hips + (outward * 20, 0), chest + (outward * 15, -50)
            place["shoulder"] = chest + (outward * 40, -12)             # where the model marks it: a little above the joint
            joint = place["shoulder"] + (0, body_motion.TOP * 132)
            place["elbow"] = joint + pointing(over(arm[0])[n], outward, 55)
            place["wrist"] = place["elbow"] + pointing(over(arm[1])[n], outward, 50)
            place["hand"] = place["wrist"] + pointing(over(arm[1])[n], outward, 15)
            place["ankle"] = np.array([200 + outward * 25, 400 - 200 * rise])
            straight = place["ankle"] - place["hip"]
            aside = np.sqrt(max(0, 100 ** 2 - (np.linalg.norm(straight) / 2) ** 2)) * (knees == "out")
            place["knee"] = place["hip"] + straight / 2 + (outward * aside, 0)
            for name, numbers in body_motion.POINTS.items():
                points[n, numbers[side], :2] = place[name]
    return points


def copied(points, mirror=False, found=None):
    found = np.ones(len(points), bool) if found is None else found
    return body_motion.to_poses(points.copy(), found, 30, Copy.actor, mirror)


def ask(out, dance, **settings):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "animation.animate.from-video@1", "settings": settings, "output_dir": out,
        "inputs": {"image": {"path": DRAWING}, "dance": {"path": dance}}}}
    reply = json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True, check=True,
                                      input=json.dumps(request) + "\n", capture_output=True).stdout)
    return reply["result"]["outputs"]["video"] if "result" in reply else reply["error"]["data"]


def limb(pose, side, joint):
    """Which way the thigh or the shin of the drawn character points, in degrees."""
    bones, rest = Copy.actor.bones(pose)[0], Copy.actor.body.rest
    a, b = ("hip", "knee") if joint == "thigh" else ("knee", "foot")
    x, y = puppet.along(bones[f"{side} {joint}"], rest[f"{side}_{b}"]) - puppet.along(bones[f"{side} {joint}"], rest[f"{side}_{a}"])
    return np.degrees(np.arctan2(x, y))


def turn_by(point, angle, middle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return (point - middle) @ np.array([[c, s], [-s, c]]) + middle


class Copy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        picture = stick()
        cv2.line(picture, (255, 520), (220, 640), (60, 60, 210), 16, cv2.LINE_AA)       # one red shin
        cls.character = figure.Figure(picture)
        cls.actor = moves.Actor(puppet.Puppet(cls.character), clear=False)

    def test_arms_point_the_same_way_as_seen(self):
        poses, notes = copied(person(left=(120, 170), right=(60, -20)))
        np.testing.assert_allclose(poses[30]["right_arm"], (120, 170), atol=1.5)        # her left is at the right of the picture
        np.testing.assert_allclose(poses[30]["left_arm"], (60, -20), atol=1.5)
        self.assertEqual(notes, [])

    def test_a_hand_above_the_head_is_above_a_large_drawn_head_too(self):
        def hand(angle):
            pose = copied(person(left=(angle, angle)))[0][30]
            bones, rest = self.actor.bones(pose)[0], self.actor.body.rest
            return puppet.along(bones["right lower arm"], rest["right_hand"])[1] - puppet.along(bones["head"], rest["head"])[1], pose["right_reach"]

        high, longer = hand(170)
        self.assertLess(high, -.8 * self.actor.body.thick["head"])
        self.assertGreater(longer[0], 1)
        self.assertLessEqual(max(longer), 1.1 * body_motion.STRETCH)
        np.testing.assert_allclose(hand(60)[1], (1, 1), atol=.02)        # only a raised arm gets longer

    def test_a_mirror_swaps_the_sides(self):
        poses, _ = copied(person(left=(120, 170), right=(60, -20)), mirror=True)
        np.testing.assert_allclose(poses[30]["left_arm"], (120, 170), atol=1.5)
        np.testing.assert_allclose(poses[30]["right_arm"], (60, -20), atol=1.5)

    def test_somebody_seen_from_behind_keeps_the_side_of_the_picture(self):
        points = person(left=(120, 170), right=(60, -20))
        for left, right in body_motion.POINTS.values():
            points[:, [left, right]] = points[:, [right, left]]
        poses, _ = copied(points)
        np.testing.assert_allclose(poses[30]["right_arm"], (120, 170), atol=1.5)

    def test_a_full_circle_of_an_arm_does_not_jump_back(self):
        angle = np.linspace(20, 380, 90)
        poses, _ = copied(person(90, left=(angle, angle)))
        self.assertLess(np.abs(np.diff([pose["right_arm"][0] for pose in poses])).max(), 8)

    def test_an_arm_that_goes_round_and_round_still_points_the_right_way(self):
        turning = np.linspace(30, 1500, 160)
        poses, _ = copied(person(160, left=(turning, turning)))
        for n in (40, 100, 150):
            bones, rest = self.actor.bones(poses[n])[0]["right upper arm"], self.actor.body.rest
            x, y = puppet.along(bones, rest["right_elbow"]) - puppet.along(bones, rest["right_shoulder"])
            self.assertLess(abs((np.degrees(np.arctan2(x, y)) - turning[n] + 180) % 360 - 180), 6)

    def test_what_is_in_front_is_drawn_in_front(self):
        points = person(80)
        points[:, [25, 27], 2] = np.where(np.arange(80) < 40, -80, 80)[:, None]         # the person's left knee and foot
        poses, _ = copied(points)
        self.assertLess(poses[10]["order"].index("left leg"), poses[10]["order"].index("right leg"))
        self.assertLess(poses[70]["order"].index("right leg"), poses[70]["order"].index("left leg"))
        self.assertEqual(poses[10]["order"][-2:], ("left arm", "right arm"))

        points[..., 0] = 400 - points[..., 0]                                           # from behind, with a hand before the chest
        points[:, 15, 2] = 90
        self.assertEqual(copied(points)[0][10]["order"][0], "left arm")

        crossed = {**moves.REST, **self.actor.drawn, "left_leg": ((-.2, .5), (.2, .95)), "right_leg": ((.2, .5), (-.2, .95))}
        both = [{**crossed, "order": poses[n]["order"]} for n in (10, 70)]
        film = animate_drawing.Film(self.character, self.actor, both, 1, 300, (255, 255, 255), None)
        self.assertGreater(np.abs(film.frame(0).astype(int) - film.frame(1)).max(), 100)

    def test_an_arm_that_passes_the_camera_does_not_flip(self):
        points = person(left=(10, 10))
        far = person(left=(170, 170))
        points[30:] = far[30:]
        for n, share in ((28, .4), (29, .1), (30, .1), (31, .4)):       # it points at the camera, so it is short for a moment
            for index in (13, 15, 19):
                points[n, index, :2] = points[n, 11, :2] + share * (points[n, index, :2] - points[n, 11, :2])
        poses, _ = copied(points)
        angle = [pose["right_arm"][0] for pose in poses]
        self.assertLess(np.abs(np.diff(angle)).max(), 60)
        self.assertAlmostEqual(angle[15], 10, delta=3)
        self.assertAlmostEqual(angle[45], 170, delta=3)

    def test_the_feet_stay_down_in_a_squat_and_leave_the_floor_in_a_jump(self):
        wave = np.r_[np.zeros(30), .5 - .5 * np.cos(np.linspace(0, 2 * np.pi, 30)), np.zeros(30)]
        squat, _ = copied(person(90, squat=.3 * wave))
        jump, _ = copied(person(90, up=.3 * wave))
        self.assertAlmostEqual(squat[45]["dip"] - squat[5]["dip"], .3, delta=.05)
        self.assertLess(max(pose["air"] for pose in squat), .03)
        self.assertGreater(jump[45]["air"], .18)
        self.assertAlmostEqual(jump[45]["dip"], jump[5]["dip"], delta=.05)
        self.assertEqual(jump[5]["air"], 0)

    def test_the_hips_bounce_even_when_the_knees_point_at_the_camera(self):
        bounce = .06 * (1 - np.cos(np.arange(90) / 30 * 2 * np.pi * 1.5))
        poses, _ = copied(person(90, squat=bounce, knees="to the camera"))
        dip = np.array([pose["dip"] for pose in poses])[10:80]
        self.assertGreater(np.ptp(dip), .8 * np.ptp(bounce))
        self.assertGreater(np.corrcoef(dip, bounce[10:80])[0, 1], .97)

    def test_each_half_of_a_leg_points_the_same_way_as_seen(self):
        for knees, squat in (("out", .3), ("to the camera", .3), ("out", 0)):
            points = person(squat=squat, knees=knees)
            points[:, 28, :2] += (-60, -80)                             # one foot is lifted to the side
            poses, _ = copied(points)
            for side, hip in (("right", 23), ("left", 24)):
                for joint, start in (("thigh", hip), ("shin", hip + 2)):
                    x, y = (points[30, start + 2] - points[30, start])[:2]
                    self.assertAlmostEqual(limb(poses[30], side, joint), np.degrees(np.arctan2(x, y)), delta=1)
            self.assertAlmostEqual(self.actor.lowest(poses[30]), 0, delta=.01)

    def test_who_sits_or_lies_has_the_body_on_the_floor(self):
        points = person(90)
        middle = np.array([200, 400])
        for n in range(45, 90):                                         # falls over within half a second, and stays there
            points[n, :, :2] = turn_by(points[n, :, :2], min(90, 6 * (n - 45)), middle)
        poses, _ = copied(points)
        self.assertAlmostEqual(abs(poses[80]["lean"]), 90, delta=3)
        self.assertAlmostEqual(abs(limb(poses[80], "left", "thigh")), 90, delta=8)
        self.assertGreater(poses[80]["dip"], .6)
        for pose in poses:
            self.assertAlmostEqual(self.actor.lowest(pose), 0, delta=.01)
        self.assertLess(max(pose["air"] for pose in poses), .1)

    def test_who_turns_round_changes_arms_and_legs(self):
        points = person(120, left=(120, 170), right=(60, 20))
        points[:, 28, :2] += (-60, -80)
        share = np.interp(np.arange(120), (50, 70), (1, -1))            # the back is seen in the second half
        points[..., 0] = 200 + (points[..., 0] - 200) * share[:, None]
        poses, _ = copied(points)
        for side in ("left_arm", "right_arm"):
            np.testing.assert_allclose(poses[20][side], moves.mirror(poses[100])[side], atol=2)
        self.assertAlmostEqual(limb(poses[20], "left", "shin"), -limb(poses[100], "right", "shin"), delta=2)
        self.assertLess(np.abs(np.diff([pose["left_arm"][0] for pose in poses])).max(), 45)

    def test_who_turns_round_shows_the_other_side_of_the_paper(self):
        points = person(120)
        share = np.interp(np.arange(120), (30, 40, 70, 80), (1, -1, -1, 1))
        points[..., 0] = 200 + (points[..., 0] - 200) * share[:, None]
        poses, _ = copied(points)
        turns = np.array([pose["turn"] for pose in poses])
        self.assertEqual((turns[10], turns[55], turns[110]), (1, -1, 1))
        for moment in (35, 75):                                         # as narrow as paper when the person is seen from the side
            self.assertLess(np.abs(turns[moment - 2:moment + 3]).min(), .3)
        self.assertGreater(np.abs(turns).min(), 0)
        for side in (-.5, 0, .5):                                       # the character turns on the spot, wherever that is
            shapes = [self.actor.corners({**poses[10], "side": side, "turn": turn}) for turn in (1, .1, -.1, -1)]
            middles = [(shape[:, 0].min() + shape[:, 0].max()) / 2 for shape in shapes]
            np.testing.assert_allclose(middles, middles[0], atol=.05 * self.character.tall)

        film = animate_drawing.Film(self.character, self.actor, [poses[10], poses[55]], 1, 400, (255, 255, 255), None)
        front, back = film.frame(0).astype(int), film.frame(1).astype(int)
        red = [np.flatnonzero((frame[..., 2] - frame[..., 0] > 100).any(0)).mean() for frame in (front, back)]
        self.assertGreater(red[1] - red[0], 5)                          # one shin is red, and the legs are close together
        self.assertAlmostEqual(red[0] + red[1], 400, delta=6)
        drawn = [np.argwhere(frame.sum(2) < 300) for frame in (front, back)]
        face = [len(at[(at[:, 0] > at[:, 0].min() + 14) & (at[:, 0] < at[:, 0].min() + 50) & (np.abs(at[:, 1] - 200) < 15)]) for at in drawn]
        self.assertGreater(face[0], 60)
        self.assertLess(face[1], .1 * face[0])

    def test_the_back_of_a_head_is_covered_with_hair(self):
        picture = np.full((740, 600, 3), 250, np.uint8)
        skin, hair, shirt, line = (150, 195, 245), (40, 70, 110), (60, 60, 220), (40, 40, 40)
        for start, end, colour, size in (((250, 330), (130, 400), skin, 34), ((350, 330), (470, 400), skin, 34),
                                         ((275, 500), (250, 690), (200, 110, 60), 44), ((325, 500), (350, 690), (200, 110, 60), 44)):
            cv2.line(picture, start, end, line, size + 10, cv2.LINE_AA)
            cv2.line(picture, start, end, colour, size, cv2.LINE_AA)
        cv2.rectangle(picture, (240, 290), (360, 520), shirt, -1)
        cv2.rectangle(picture, (240, 290), (360, 520), line, 5)
        cv2.circle(picture, (300, 400), 22, (60, 220, 240), -1, cv2.LINE_AA)            # a badge
        cv2.circle(picture, (300, 190), 100, skin, -1, cv2.LINE_AA)
        cv2.ellipse(picture, (300, 190), (100, 100), 0, 200, 340, hair, -1, cv2.LINE_AA)
        cv2.circle(picture, (300, 190), 100, line, 5, cv2.LINE_AA)
        for x in (265, 335):
            cv2.circle(picture, (x, 200), 8, line, -1, cv2.LINE_AA)
        character = figure.Figure(picture)
        back, (left, top) = character.behind(), character.box[:2]
        for (x, y), colour in (((300, 230), hair), ((265, 200), hair), ((300, 400), shirt), ((250, 650), (200, 110, 60))):
            np.testing.assert_allclose(back[y - top, x - left], colour, atol=25)

    def test_without_the_head_only_the_legs_are_copied(self):
        points = person(120, left=(120, 170), squat=.2)
        points[..., 1] -= 215                                           # the head is above the picture
        points[:, :11, :2], points[:, 11:13, 1] = (200, 60), 90        # and the model squeezes the upper body
        self.assertTrue(body_motion.cut_off(points[0], 480))
        self.assertFalse(body_motion.cut_off(person()[0], 480))
        points[:60, :23, 3] = 0
        poses, _ = copied(points)
        self.assertEqual(poses[20]["lean"], 0)
        np.testing.assert_allclose(poses[20]["right_arm"], self.actor.drawn["right_arm"], atol=.5)
        x, y = (points[20, 25] - points[20, 23])[:2]
        self.assertAlmostEqual(limb(poses[20], "right", "thigh"), np.degrees(np.arctan2(x, y)), delta=1)

    def test_walking_away_from_the_camera_is_no_jump_and_no_squat(self):
        points = person(150)
        share = np.interp(np.arange(150), (30, 80, 110, 150), (1, .7, .7, 1.1))[:, None, None]
        points[..., :2] = (200, 150) + (points[..., :2] - (200, 150)) * share           # smaller, and the feet higher up
        poses, _ = copied(points)
        self.assertLess(max(pose["air"] for pose in poses), .02)
        self.assertLess(np.ptp([pose["dip"] for pose in poses]), .08)
        self.assertLess(np.ptp([pose["right_arm"][0] for pose in poses]), 3)

    def test_a_hand_that_comes_to_the_camera_gets_larger(self):
        points = person(80, left=(60, 60))
        for index, depth in ((13, 50), (15, 100), (19, 115)):           # short in the picture for the second half
            points[40:, index, :2] = points[40:, 11, :2] + .3 * (points[40:, index, :2] - points[40:, 11, :2])
            points[40:, index, 2] = -depth
        poses, _ = copied(points)
        self.assertAlmostEqual(poses[10]["right_near"], 1, delta=.05)
        self.assertGreater(poses[70]["right_near"], 1.4)
        self.assertLess(max(poses[70]["right_reach"]), .7)
        points[..., 2] *= -1                                            # the same picture, but the arm goes away
        self.assertAlmostEqual(copied(points)[0][70]["right_near"], 1, delta=.05)

        body, pose = self.actor.body, {**moves.REST, **self.actor.drawn}
        hand = np.linalg.norm(body.at - body.rest["right_hand"], axis=1) < 2 * body.thick["right_hand"]
        small, large = (np.ptp(self.actor.corners({**pose, "right_near": near})[hand], 0).prod() for near in (1, 1.5))
        self.assertGreater(large, 1.5 * small)

    def test_a_front_that_is_taken_for_a_back_for_a_moment_changes_nothing(self):
        clean = person(left=(120, 170), right=(60, 20))
        mixed = clean.copy()
        back = clean[:, body_motion.SWAPPED[:33]]
        mixed[20:26], mixed[40] = back[20:26], back[40]
        for n in (19, 26):
            mixed[n] = (clean[n] + back[n]) / 2                         # halfway, both arms lie on the body
        for before, after in zip(copied(clean)[0], copied(mixed)[0]):
            for side in ("left_arm", "right_arm"):
                np.testing.assert_allclose(before[side], after[side], atol=2)

    def test_a_hidden_arm_stays_calm(self):
        points = person(90, left=(30, 30))
        points[30:60, [13, 15, 19], :2] += np.random.default_rng(1).normal(0, 12, (30, 3, 2))
        shake = lambda: np.std([pose["right_arm"][0] for pose in copied(points)[0][35:55]])
        seen = shake()
        points[30:60, [13, 15, 19], 3] = .1
        self.assertLess(shake(), .5 * seen)

    def test_a_short_sighting_between_two_gaps_is_not_believed(self):
        points, found = person(120, left=(30, 30)), np.ones(120, bool)
        found[40:80] = False
        gap = copied(points, found=found)[0]
        points[55:64], found[55:64] = person(9, left=(170, 170), squat=.5), True
        for before, after in zip(gap, copied(points, found=found)[0]):
            np.testing.assert_allclose(before["right_arm"], after["right_arm"], atol=.01)

    def test_a_glitch_in_one_frame_is_ignored(self):
        clean = person(left=(90, 90))
        broken = clean.copy()
        broken[30, 15, :2] += 150
        a, b = (copied(points)[0][30]["right_arm"][1] for points in (clean, broken))
        self.assertAlmostEqual(a, b, delta=2)

    def test_what_cannot_be_seen_stays_as_drawn_and_is_mentioned(self):
        points = person()
        points[:, [13, 15], 3] = .05
        poses, notes = copied(points)
        self.assertEqual(poses[30]["right_arm"], self.actor.drawn["right_arm"])
        self.assertIn("arm on the right", notes[0])
        points[:, 27:29, 3] = .05
        _, notes = copied(points)
        self.assertTrue(any("feet" in note for note in notes))

    def test_a_moment_without_a_person_is_bridged(self):
        angle = np.linspace(20, 80, 60)
        points, found = person(left=(angle, angle)), np.ones(60, bool)
        points[25:35], found[25:35] = 0, False
        poses, _ = copied(points, found=found)
        self.assertAlmostEqual(poses[30]["right_arm"][0], angle[30], delta=4)
        with self.assertRaises(body_motion.Nobody):
            copied(points, found=np.zeros(60, bool))


class Watch(unittest.TestCase):
    def test_the_drawn_person_is_followed(self):
        frames = list(surface.Clip(DANCER))
        points, found, faces = body_motion.watch(frames)
        self.assertTrue(found.all())
        self.assertGreater(faces.min(), 0)
        # The arms go up and down twice in three seconds.
        lift = points[:, 11, 1] - points[:, 15, 1]
        self.assertGreater(lift[11], 40)
        self.assertLess(lift[22], -40)
        self.assertGreater(lift[34], 40)

    def test_somebody_in_a_mirror_is_read_the_other_way_round(self):
        frame = next(iter(surface.Clip(DANCER)))
        (a,), _, _ = body_motion.watch([frame])
        (b,), _, _ = body_motion.watch([cv2.flip(frame, 1)])
        b = b[body_motion.SWAPPED[:33]]
        self.assertLess(np.abs(frame.shape[1] - b[11:29, 0] - a[11:29, 0]).max(), 10)
        self.assertLess(np.abs(b[11:29, 1] - a[11:29, 1]).max(), 10)

    def test_left_and_right_do_not_change_from_one_picture_to_the_next(self):
        before = np.concatenate([person(1, left=(120, 170), right=(60, 20))[0], np.zeros((6, 4))])
        after = before + (5, 3, 0, 0)
        np.testing.assert_allclose(body_motion.same_sides(after[body_motion.SWAPPED], before), after)
        np.testing.assert_allclose(body_motion.same_sides(after, before), after)

    def test_an_empty_room_has_nobody(self):
        _, found, _ = body_motion.watch([np.full((240, 320, 3), 190, np.uint8)] * 3)
        self.assertFalse(found.any())

    def test_a_shadow_never_shows_its_back(self):
        points = person(1)[0]
        dark = np.full((480, 400, 3), 230, np.uint8)
        cv2.circle(dark, (200, 30), 28, (30, 30, 30), -1)
        cv2.rectangle(dark, (150, 55), (250, 400), (30, 30, 30), -1)
        light = dark.copy()
        cv2.rectangle(light, (150, 100), (250, 130), (200, 200, 200), -1)               # a stripe on the shirt
        self.assertGreater(body_motion.inside(light, points), body_motion.FLAT)
        self.assertEqual(body_motion.inside(dark, points), 0)
        for shade, sign in ((200, -1), (0, 1)):
            reader = mock.Mock(read=lambda picture: points, faces=-40)
            with mock.patch.object(body_motion, "Reader", return_value=reader), mock.patch.object(body_motion, "inside", return_value=shade):
                self.assertEqual(body_motion.watch([light] * 3)[2].tolist(), [sign * 40] * 3)


class Provider(unittest.TestCase):
    def test_a_part_of_the_video_beside_the_character_with_its_sound(self):
        with tempfile.TemporaryDirectory() as out:
            loud = os.path.join(out, "loud.mkv")
            subprocess.run([surface.ffmpeg(), "-v", "error", "-i", DANCER, "-f", "lavfi", "-i", "sine=440:duration=3", "-c:v", "copy", "-shortest", loud], check=True)
            video = ask(out, loud, start=.5, end=2.1, size=240, beside=True)
            props = video["props"]
            self.assertEqual((props["frames"], props["fps"], props["width"], props["height"]), (24, 15, 360, 240))
            about = subprocess.run([surface.ffmpeg(), "-hide_banner", "-i", video["path"]], capture_output=True, text=True).stderr
            self.assertIn("Audio:", about)
            frames, source = list(surface.Clip(video["path"])), list(surface.Clip(DANCER))
            self.assertEqual(len(frames), 24)
            small = cv2.resize(source[8 + 10], (180, 240), interpolation=cv2.INTER_AREA)
            self.assertLess(np.abs(frames[10][:, :180].astype(int) - small).mean(), 4)

    def test_problems_come_with_a_way_out(self):
        with tempfile.TemporaryDirectory() as out:
            empty = os.path.join(out, "empty.mp4")
            subprocess.run([surface.ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=gray:s=160x120:d=1", empty], check=True)
            for dance, settings, code in ((empty, {}, "input.unsuitable"), (DRAWING + "x", {}, "input.unreadable"),
                                          (DANCER, {"start": 60}, "input.invalid"), (DANCER, {"start": 2, "end": 1}, "input.invalid"),
                                          (DANCER, {"beside": True, "background": "transparent"}, "input.invalid")):
                problem = ask(out, dance, size=128, **settings)
                self.assertEqual(problem["code"], code, problem)
                self.assertTrue(problem["fix"])


if __name__ == "__main__":
    unittest.main()
