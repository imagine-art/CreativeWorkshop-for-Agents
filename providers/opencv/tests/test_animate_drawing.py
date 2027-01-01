"""Tests for animation.rig-2d.from-image. The characters are drawn here, so where their joints are is known."""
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
import animate_drawing  # noqa: E402
import figure  # noqa: E402
import moves  # noqa: E402
import puppet  # noqa: E402
import surface  # noqa: E402

PAPER, INK = (238, 246, 250), (45, 40, 40)
STICK = {"head": (300, 130), "neck": (300, 185), "chest": (300, 250), "hips": (300, 420),
         "left_elbow": (215, 290), "left_hand": (140, 240), "right_elbow": (385, 290), "right_hand": (460, 240),
         "left_knee": (255, 520), "left_foot": (220, 640), "right_knee": (345, 520), "right_foot": (380, 640)}


def sheet(width=600, height=740):
    noise = np.random.default_rng(1).normal(0, 1.5, (height, width, 1))
    return np.clip(np.float32(PAPER) + noise, 0, 255).astype(np.uint8)


def stick(picture=None, move=(0, 0), **places):
    """A stick figure with an open mouth and round eyes."""
    picture = sheet() if picture is None else picture
    at = {name: (x + move[0], y + move[1]) for name, (x, y) in {**STICK, **places}.items()}
    for way in (("neck", "chest", "hips"), ("chest", "left_elbow", "left_hand"), ("chest", "right_elbow", "right_hand"),
                ("hips", "left_knee", "left_foot"), ("hips", "right_knee", "right_foot")):
        for a, b in zip(way, way[1:]):
            cv2.line(picture, at[a], at[b], INK, 7, cv2.LINE_AA)
    x, y = at["head"]
    cv2.circle(picture, (x, y), 55, INK, 7, cv2.LINE_AA)
    for side in (-18, 18):
        cv2.circle(picture, (x + side, y - 10), 5, INK, -1, cv2.LINE_AA)
    cv2.ellipse(picture, (x, y + 10), (22, 14), 0, 20, 160, INK, 4, cv2.LINE_AA)
    return picture


def gingerbread(gaps=False):
    """An outline with thick limbs and a coloured belly. With gaps, the pencil was lifted here and there."""
    picture, body = sheet(), np.zeros((740, 600), np.uint8)
    cv2.circle(body, (300, 140), 80, 255, -1)
    cv2.rectangle(body, (240, 200), (360, 450), 255, -1)
    for a, b in (((250, 260), (120, 330)), ((350, 260), (480, 330)), ((270, 440), (230, 660)), ((330, 440), (370, 660))):
        cv2.line(body, a, b, 255, 60)
    lines, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    line = lines[0][:, 0]
    pen = np.ones(len(line), bool)
    if gaps:
        for start in range(150, len(line), 420):
            pen[start:start + 14] = False
    for (a, b), down in zip(zip(line, np.roll(line, -1, 0)), pen):
        if down:
            cv2.line(picture, tuple(map(int, a)), tuple(map(int, b)), INK, 6, cv2.LINE_AA)
    if not gaps:
        cv2.circle(picture, (300, 330), 30, (60, 60, 210), -1, cv2.LINE_AA)
    return picture


def character_of(picture, clear=None, given=None):
    return figure.Figure(picture, clear, given)


def film_of(character, move="groove", seconds=2.0, fps=12.0, still=0.0, shape="square", size=360, background=None, transparent=None):
    actor = moves.Actor(puppet.Puppet(character))
    poses = animate_drawing.dance(actor, move, 120, seconds, fps, still)
    return animate_drawing.Film(character, actor, poses, animate_drawing.SHAPES[shape], size, background, transparent)


def ask(out, picture, **settings):
    joints = settings.pop("joints", None)
    path = os.path.join(out, "drawing.png")
    if isinstance(picture, bytes):
        with open(path, "wb") as f:
            f.write(picture)
    else:
        cv2.imencode(".png", picture)[1].tofile(path)
    inputs = {"image": {"path": path}}
    if joints is not None:
        inputs["joints"] = {"path": os.path.join(out, "given.json")}
        with open(inputs["joints"]["path"], "w", encoding="utf-8") as f:
            f.write(joints if isinstance(joints, str) else json.dumps(joints))
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "animation.rig-2d.from-image@1", "inputs": inputs, "settings": settings, "output_dir": out}}
    reply = json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True, check=True,
                                      input=json.dumps(request) + "\n", capture_output=True).stdout)
    return reply["result"]["outputs"] if "result" in reply else reply["error"]["data"]


class FindTheBody(unittest.TestCase):
    def assert_joints(self, character, move=(0, 0), within=30):
        for name, place in STICK.items():
            if name == "chest":                                 # anywhere between the arms and the neck is fine
                continue
            away = np.linalg.norm(character.joints[name] - np.add(place, move))
            self.assertLess(away, within, f"{name} is {away:.0f} pixels off")

    def test_joints_are_found_where_they_were_drawn(self):
        self.assert_joints(character_of(stick()))

    def test_arms_can_hang_below_the_hips(self):
        hands = {"left_elbow": (235, 350), "left_hand": (185, 490), "right_elbow": (365, 350), "right_hand": (415, 490)}
        character = character_of(stick(**hands))
        self.assertEqual(character.parts(), ["head", "left arm", "right arm", "left leg", "right leg"])
        for name in ("left_hand", "right_hand"):
            self.assertLess(np.linalg.norm(character.joints[name] - hands[name]), 30)

    def test_a_dim_photo_with_lines_on_the_paper_and_a_desk_around_it(self):
        photo = np.full((1000, 900, 3), (45, 75, 120), np.uint8)
        paper = sheet(640, 800)
        paper[60::36] = (225, 200, 170)
        photo[90:890, 130:770] = stick(paper, (20, 30))
        light = np.linspace(1.0, .55, 900)[None, :, None] * np.linspace(1.0, .85, 1000)[:, None, None]
        self.assert_joints(character_of((photo * light).astype(np.uint8)), (150, 120))

    def test_an_outline_with_gaps_is_still_one_whole_body(self):
        whole, broken = character_of(gingerbread()), character_of(gingerbread(gaps=True))
        for character in (whole, broken):
            self.assertEqual(character.parts(), ["head", "left arm", "right arm", "left leg", "right leg"])
        self.assertGreater(broken.mask.sum(), .95 * whole.mask.sum())

    def test_ruled_and_squared_paper_with_lines_as_dark_as_the_pencil(self):
        for down in (False, True):
            picture = sheet()
            picture[25::40] = picture[26::40] = (150, 140, 135)
            if down:
                picture[:, 15::40] = picture[:, 16::40] = (150, 140, 135)
            self.assert_joints(character_of(stick(picture)))

    def test_a_shadow_over_a_hand_and_a_leg_of_a_faint_drawing(self):
        picture = 195 + stick().astype(float) / 4.2
        shadow = np.zeros((740, 600), np.float32)
        cv2.ellipse(shadow, (30, 690), (230, 300), 10, 0, 360, 1, -1)
        picture *= 1 - .4 * cv2.GaussianBlur(shadow, (0, 0), 9)[..., None]
        self.assert_joints(character_of(picture.astype(np.uint8)))

    def test_a_faint_drawing_beside_a_dark_desk(self):
        photo = np.full((740, 760, 3), (30, 35, 60), np.uint8)
        photo[:, :600] = 200 + stick().astype(float) / 5
        self.assert_joints(character_of(photo))

    def test_thin_arms_and_legs_on_a_large_body(self):
        picture = sheet()
        cv2.ellipse(picture, (300, 330), (170, 210), 0, 0, 360, INK, 3, cv2.LINE_AA)
        for side in (-1, 1):
            cv2.line(picture, (300 + side * 165, 300), (300 + side * 285, 200), INK, 3, cv2.LINE_AA)
            cv2.line(picture, (300 + side * 70, 522), (300 + side * 80, 690), INK, 3, cv2.LINE_AA)
        character = character_of(picture)
        self.assertEqual(character.parts(), ["left arm", "right arm", "left leg", "right leg"])
        self.assertLess(np.linalg.norm(character.joints["right_hand"] - (585, 200)), 30)

    def test_arms_straight_out_beside_the_chin(self):
        picture, body = sheet(), np.zeros((740, 600), np.uint8)
        cv2.circle(body, (300, 160), 105, 255, -1)
        cv2.rectangle(body, (90, 235), (510, 320), 255, -1)
        cv2.rectangle(body, (215, 235), (385, 480), 255, -1)
        for side in (-1, 1):
            cv2.line(body, (300 + side * 45, 450), (300 + side * 130, 650), 255, 75)
        lines, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.polylines(picture, lines, True, INK, 4, cv2.LINE_AA)
        character = character_of(picture)
        for side, name in ((-1, "left_hand"), (1, "right_hand")):
            self.assertLess(np.linalg.norm(character.joints[name] - (300 + side * 180, 277)), 45)

    def test_a_desk_all_around_and_hair_over_the_side_of_the_paper(self):
        photo = np.full((1000, 900, 3), (30, 35, 60), np.uint8)
        photo[130:870, 150:750] = stick(move=(0, -40))
        for x in range(-45, 46, 15):
            cv2.line(photo, (450 + x // 2, 170), (450 + x, 110), INK, 7, cv2.LINE_AA)
        self.assert_joints(character_of(photo), (150, 90))

    def test_a_character_beside_a_tree_can_touch_the_side_of_the_photo(self):
        picture = stick(left_elbow=(120, 250), left_hand=(0, 330))
        cv2.line(picture, (530, 420), (530, 640), (60, 90, 130), 20, cv2.LINE_AA)          # a tree
        cv2.circle(picture, (530, 400), 50, (70, 150, 60), -1, cv2.LINE_AA)
        picture[724:] = (30, 35, 60)
        character = character_of(picture)
        self.assertEqual(character.parts(), ["head", "left arm", "right arm", "left leg", "right leg"])
        self.assertLess(np.linalg.norm(character.joints["left_hand"] - (0, 330)), 30)

    def test_a_head_that_floats_above_the_body_and_hair_that_touches_an_arm(self):
        picture = sheet()
        cv2.circle(picture, (300, 120), 65, INK, 7, cv2.LINE_AA)
        cv2.ellipse(picture, (300, 340), (60, 110), 0, 0, 360, INK, 7, cv2.LINE_AA)
        for side in (-1, 1):
            cv2.line(picture, (300 + side * 40, 260), (300 + side * 150, 380), INK, 7, cv2.LINE_AA)
            cv2.line(picture, (300 + side * 30, 435), (300 + side * 60, 660), INK, 7, cv2.LINE_AA)
        everything = ["head", "left arm", "right arm", "left leg", "right leg"]
        self.assertEqual(character_of(picture).parts(), everything)
        cv2.polylines(picture, [np.array([(362, 120), (390, 200), (385, 310)])], False, INK, 7, cv2.LINE_AA)
        self.assertEqual(character_of(picture).parts(), everything)

    def test_hanging_hands_of_someone_in_a_long_dress_are_not_feet(self):
        picture = sheet()
        cv2.fillPoly(picture, [np.array([(270, 190), (330, 190), (380, 560), (220, 560)])], (60, 120, 60), cv2.LINE_AA)
        cv2.circle(picture, (300, 130), 70, INK, 7, cv2.LINE_AA)
        for side in (-1, 1):
            arm = [(300 + side * 35, 260), (300 + side * 130, 290), (300 + side * 170, 480)]
            cv2.polylines(picture, [np.array(arm)], False, INK, 7, cv2.LINE_AA)
        character = character_of(picture)
        self.assertEqual(character.parts(), ["head", "left arm", "right arm"])
        for side, name in ((-1, "left_hand"), (1, "right_hand")):
            self.assertLess(np.linalg.norm(character.joints[name] - (300 + side * 170, 480)), 30)

    def test_other_things_on_the_paper_stay_out(self):
        picture = stick()
        cv2.rectangle(picture, (20, 20), (110, 90), (40, 40, 200), 6)
        character = character_of(picture)
        self.assert_joints(character)
        left, top, _, _ = character.box
        self.assertFalse(character.solid[:max(0, 95 - top), :max(0, 115 - left)].any())

    def test_a_body_without_limbs_still_moves(self):
        picture = sheet()
        cv2.ellipse(picture, (300, 370), (150, 220), 0, 0, 360, (200, 160, 120), -1, cv2.LINE_AA)
        character = character_of(picture)
        self.assertEqual([part for part in character.parts() if part != "head"], [])
        film = film_of(character, "groove")
        self.assertGreater(np.abs(film.frame(0).astype(int) - film.frame(6)).max(), 40)

    def test_a_very_wide_body_gets_no_larger_net_than_others(self):
        picture = sheet(2400, 500)
        cv2.ellipse(picture, (1200, 250), (1100, 90), 0, 0, 360, (90, 170, 90), -1, cv2.LINE_AA)
        self.assertLess(len(puppet.Puppet(character_of(picture)).at), 1200)         # the time grows with its square

    def test_hidden_colours_of_a_cutout_never_show(self):
        solid = np.zeros((740, 600), np.uint8)
        cv2.circle(solid, (300, 140), 80, 255, -1)
        cv2.rectangle(solid, (240, 200), (360, 660), 255, -1)
        solid[:, 300:] //= 2                                    # one half of it is see-through
        frames = []
        for hidden in ((0, 0, 255), (0, 255, 0)):
            picture = np.dstack([np.full((740, 600, 3), (160, 60, 60), np.uint8), solid])
            picture[solid == 0, :3] = hidden
            with tempfile.TemporaryDirectory() as out:
                path = os.path.join(out, "cutout.png")
                cv2.imencode(".png", picture)[1].tofile(path)
                character = character_of(*figure.read(path))
            frames.append(film_of(character, still=.5, shape="drawing", size=740).frame(0))
        np.testing.assert_array_equal(*frames)
        np.testing.assert_array_equal(frames[0][0, 0], (255, 255, 255))             # without paper the background is white
        np.testing.assert_allclose(frames[0][400, 260], (160, 60, 60), atol=3)
        np.testing.assert_allclose(frames[0][400, 340], (207, 158, 158), atol=3)

    def test_blank_paper_is_refused(self):
        with self.assertRaises(figure.Unclear):
            character_of(sheet())

    def test_corrected_joints_win_and_null_leaves_a_part_out(self):
        character = character_of(stick(), given={"left_hand": [.2, .3], "right_hand": None})
        np.testing.assert_allclose(character.joints["left_hand"], (120, 222))
        self.assertNotIn("right arm", character.parts())
        self.assertIn("left arm", character.parts())
        for wrong in ({"nose": [.5, .5]}, {"head": [300, 130]}, {"head": [True, .2]}, {"hips": None}):
            with self.assertRaises(figure.BadJoints):
                character_of(stick(), given=wrong)


class Dance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stick, cls.cookie = character_of(stick()), character_of(gingerbread())

    def test_every_move_starts_over_without_a_jump(self):
        actor = moves.Actor(puppet.Puppet(self.stick))
        for move in (*moves.MOVES, "medley"):
            poses = animate_drawing.dance(actor, move, 120, 4, 24, 0)
            corners = np.array([actor.corners(pose) for pose in poses])
            steps = np.abs(np.roll(corners, -1, 0) - corners).max((1, 2))
            self.assertLessEqual(steps[-1], 1.25 * steps[:-1].max(), move)
            self.assertGreater(steps.max(), .2, move)

    def test_the_moves_follow_the_tempo(self):
        actor = moves.Actor(puppet.Puppet(self.stick))
        self.assertEqual(len(animate_drawing.dance(actor, "march", 120, 4, 30, 0)), 120)
        self.assertEqual(len(animate_drawing.dance(actor, "march", 90, 4, 30, 0)), 120)      # six beats of two thirds of a second
        self.assertEqual(len(animate_drawing.dance(actor, "march", 100, 4, 30, 0)), 108)     # not seven beats: the move has two

    def test_a_still_start_is_the_drawing_itself(self):
        film = film_of(self.cookie, still=.5, shape="drawing", size=740)
        difference = np.abs(film.frame(0).astype(int) - gingerbread())
        self.assertLess(difference.mean(), .6)
        self.assertLess(np.percentile(difference, 99.5), 25)

    def test_the_feet_stay_on_the_floor(self):
        film = film_of(self.cookie, "groove", background=(255, 255, 255))
        lowest = [np.flatnonzero((film.frame(n) < 128).any((1, 2)))[-1] for n in range(0, len(film), 3)]
        self.assertLessEqual(max(lowest) - min(lowest), 3)

    def test_a_jump_leaves_the_floor(self):
        film = film_of(self.cookie, "jump", background=(255, 255, 255))
        lowest = [np.flatnonzero((film.frame(n) < 128).any((1, 2)))[-1] for n in range(len(film))]
        self.assertGreater(max(lowest) - min(lowest), 25)

    def test_a_bent_elbow_has_no_holes(self):
        body = self.cookie
        actor = moves.Actor(puppet.Puppet(body))
        poses = [{**moves.REST, **actor.drawn, "left_arm": (90, lower), "right_arm": (90, lower)} for lower in range(-20, 200, 20)]
        film = animate_drawing.Film(body, actor, poses, None, 740, None, "webm")
        for n, pose in enumerate(poses):
            bones, *_ = actor.bones(pose)
            solid = film.frame(n)[..., 3]
            for side in ("left", "right"):
                x, y = (puppet.along(bones[f"{side} lower arm"], actor.body.rest[f"{side}_elbow"]) + actor.body.offset).round().astype(int)
                self.assertGreater(solid[y - 7:y + 8, x - 7:x + 8].min(), 250, f"{side} elbow at {pose['left_arm'][1]} degrees")

    def test_the_paper_goes_on_where_the_character_was(self):
        paper = sheet()
        paper[40::40] = (225, 190, 160)
        character = character_of(stick(paper.copy()))
        behind = animate_drawing.paper_behind(character, (0, 0, 600, 740))
        self.assertLess(np.abs(cv2.blur(behind, (5, 5)) - cv2.blur(paper, (5, 5)).astype(float)).max(), 28)

    def test_the_window_follows_movement_past_each_edge_of_the_picture(self):
        picture = np.array([1000, 1000])
        for corner in [(600, 200), (-100, 200), (200, 400), (200, -100), (300, 100)]:
            with self.subTest(corner=corner):
                low = np.array(corner)
                high = low + [500, 700]
                start, size = animate_drawing.frame_around(low, high, 1, picture)
                self.assertTrue(np.all(start <= low))
                self.assertTrue(np.all(start + size >= high))
                if corner == (300, 100):
                    self.assertTrue(np.all(start >= 0))
                    self.assertTrue(np.all(start + size <= picture))

    def test_a_frame_beyond_the_photo_shows_more_desk_and_no_second_sheet(self):
        photo = np.full((900, 760, 3), (45, 75, 120), np.uint8)
        photo[60:840, 60:700] = stick(sheet(640, 780), (20, 20))
        behind = animate_drawing.paper_behind(character_of(photo), (-100, -400, 860, 1300))
        for part in (behind[:440], behind[-440:], behind[:, :150], behind[:, -150:]):
            np.testing.assert_allclose(part, np.broadcast_to((45, 75, 120), part.shape), atol=3)

    def test_sides_are_even_and_not_longer_than_asked(self):
        for size in (360, 361):
            for shape in ("square", "portrait", "drawing"):
                film = film_of(self.cookie, size=size, shape=shape, background=(0, 0, 0))
                self.assertEqual((max(film.size), min(film.size) % 2), (360, 0))

    def test_a_colour_can_be_written_in_two_ways(self):
        self.assertEqual(animate_drawing.background_of({"background": "#fD4"}), animate_drawing.background_of({"background": "FFDD44"}))

    def test_a_colour_or_nothing_behind_the_character(self):
        film = film_of(self.cookie, background=(10, 200, 30))
        np.testing.assert_array_equal(film.frame(3)[0, 0], (10, 200, 30))
        clear = film_of(self.cookie, transparent="webm").frame(3)
        self.assertEqual(clear[0, 0, 3], 0)
        self.assertGreater((clear[..., 3] == 255).mean(), .05)
        # Half see-through pixels at the rim are as dark as the outline, not greyish from the paper.
        rim = clear[(clear[..., 3] > 90) & (clear[..., 3] < 160)]
        self.assertLess(np.median(rim[:, :3]), 110)

    def test_raised_arms_stay_beside_the_head(self):
        actor = moves.Actor(puppet.Puppet(self.stick))
        pose = {**moves.REST, **actor.drawn, "left_arm": (175, 175), "right_arm": (175, 175)}
        bones, *_ = actor.bones(pose)
        head = puppet.along(bones["head"], actor.body.rest["head"])
        for side in ("left", "right"):
            hand = puppet.along(bones[f"{side} lower arm"], actor.body.rest[f"{side}_hand"])
            elbow = puppet.along(bones[f"{side} lower arm"], actor.body.rest[f"{side}_elbow"])
            nearest = min(np.linalg.norm(elbow + (hand - elbow) * share - head) for share in np.linspace(0, 1, 30))
            self.assertGreater(nearest, 50)


class Provider(unittest.TestCase):
    def test_the_same_drawing_gives_the_same_video(self):
        settings = {"move": "wave", "duration": 1, "size": 240, "fps": 12, "shape": "portrait"}
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            one, two = ask(first, stick(), **settings), ask(second, stick(), **settings)
            props = one["video"]["props"]
            self.assertEqual((props["width"], props["height"], props["fps"]), (136, 240, 12))
            self.assertEqual(props["frames"], round(props["duration"] * 12))
            with open(one["video"]["path"], "rb") as a, open(two["video"]["path"], "rb") as b:
                stored = a.read()
                self.assertEqual(stored, b.read())
                self.assertIn(b" mbtree=0 ", stored)                    # with it on, files differ too rarely for two runs to show it
            with open(one["joints"]["path"], encoding="utf-8") as f:
                joints = json.load(f)["joints"]
            self.assertEqual(set(joints), set(figure.JOINTS))
            np.testing.assert_allclose(np.multiply(joints["head"], (600, 740)), STICK["head"], atol=30)
            self.assertEqual(len(list(surface.Clip(one["video"]["path"]))), props["frames"])

    def test_missing_parts_are_mentioned(self):
        for joints, words in (({"right_hand": None}, "no right arm could be told apart from the body, so it stays as drawn"),
                              ({"right_hand": None, "left_hand": None, "left_foot": None}, "no arms and no left leg could")):
            with tempfile.TemporaryDirectory() as out:
                result = ask(out, stick(), duration=.5, size=128, joints=joints)
                self.assertIn(words, result["video"]["props"]["warnings"][0])

    def test_problems_come_with_a_way_out(self):
        for picture, settings, code in ((sheet(), {}, "input.unsuitable"), (b"no picture", {}, "input.unsuitable"),
                                        (stick(), {"background": "green-ish"}, "input.invalid"),
                                        (stick(), {"joints": "{"}, "input.invalid"),
                                        (stick(), {"joints": "null"}, "input.invalid"),
                                        (stick(), {"joints": "[" * 100000}, "input.invalid"),
                                        (stick(), {"joints": {"joints": [1]}}, "input.invalid"),
                                        (stick(), {"joints": {"nose": [0, 0]}}, "input.invalid")):
            with tempfile.TemporaryDirectory() as out:
                problem = ask(out, picture, duration=.5, size=128, **settings)
                self.assertEqual(problem["code"], code)
                self.assertTrue(problem["fix"])

    def test_a_transparent_video_keeps_its_transparency(self):
        with tempfile.TemporaryDirectory() as out:
            video = ask(out, gingerbread(), duration=.5, size=160, fps=8, still=0, background="transparent", transparent="mov")["video"]
            self.assertEqual(video["format"], "mov")
            raw = subprocess.run([surface.ffmpeg(), "-v", "error", "-i", video["path"], "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgra", "-"],
                                 capture_output=True, check=True).stdout
            alpha = np.frombuffer(raw, np.uint8).reshape(160, 160, 4)[..., 3]
            self.assertLess(alpha[0, 0], 5)
            self.assertGreater(alpha.max(), 250)


if __name__ == "__main__":
    unittest.main()
