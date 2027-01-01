"""Moving characters with recordings. Every result is played back from its file here, without Blender and without the code that made it.

    .cw/envs/blender/bin/python -I providers/blender/tests/test_retarget.py
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
import adapter  # noqa: E402
import figures  # noqa: E402
import person  # noqa: E402
import retarget  # noqa: E402
from figures import bones, bvh, figure, jump, turn_of, turned, walk  # noqa: E402

LIMBS = (("thigh", "shin"), ("shin", "foot"), ("upper arm", "forearm"), ("forearm", "hand"))
SETTINGS = {"animation": "", "start": 0, "seconds": 0, "travel": True, "fps": 30, "name": ""}
TYPES, WIDTHS = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}, {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Played:
    """A GLB file while one of its animations plays."""

    def __init__(self, path, animation=0):
        with open(path, "rb") as f:
            self.bytes = f.read()
        size = struct.unpack("<I", self.bytes[12:16])[0]
        self.json, self.data = json.loads(self.bytes[20:20 + size]), self.bytes[28 + size:]
        self.nodes = self.json["nodes"]
        self.holders = [-1] * len(self.nodes)
        for number, node in enumerate(self.nodes):
            for child in node.get("children", []):
                self.holders[child] = number
        if animation is not None:
            self.animation = self.json["animations"][animation]
            self.times = max((self.read(sampler["input"])[:, 0] for sampler in self.animation["samplers"]), key=len)
        self.places = self.play(animation)

    def read(self, number):
        accessor = self.json["accessors"][number]
        view = self.json["bufferViews"][accessor["bufferView"]]
        kind, width = np.dtype(TYPES[accessor["componentType"]]), WIDTHS[accessor["type"]]
        start, step = view.get("byteOffset", 0) + accessor.get("byteOffset", 0), view.get("byteStride", kind.itemsize * width)
        rows = [np.frombuffer(self.data, kind, width, start + step * row) for row in range(accessor["count"])]
        return np.array(rows)

    def play(self, animation):
        """The place of every node at each moment."""
        count = 1 if animation is None else len(self.times)
        parts = [{"translation": np.tile(np.array(node.get("translation", [0, 0, 0]), float), (count, 1)),
                  "rotation": np.tile(np.array(node.get("rotation", [0, 0, 0, 1]), float), (count, 1)), "scale": node.get("scale", [1, 1, 1])}
                 for node in self.nodes]
        for channel in self.animation["channels"] if animation is not None else []:
            sampler, target = self.animation["samplers"][channel["sampler"]], channel["target"]
            rows = self.read(sampler["output"]).astype(float)
            assert len(rows) in (1, count) and len(self.read(sampler["input"])) == len(rows)
            parts[target["node"]][target["path"]] = np.tile(rows, (count, 1)) if len(rows) == 1 else rows
        places = [None] * len(self.nodes)

        def place(number):
            if places[number] is None:
                own = np.tile(np.eye(4), (count, 1, 1))
                own[:, :3, :3] = turn_of(parts[number]["rotation"]) * parts[number]["scale"]
                own[:, :3, 3] = parts[number]["translation"]
                if "matrix" in self.nodes[number]:
                    own = np.tile(np.array(self.nodes[number]["matrix"], float).reshape(4, 4).T, (count, 1, 1))
                places[number] = own if self.holders[number] < 0 else place(self.holders[number]) @ own
            return places[number]
        return np.stack([place(number) for number in range(len(self.nodes))], 1)

    def number(self, name):
        return next(number for number, node in enumerate(self.nodes) if node.get("name") == name)

    def way(self, name):
        return self.places[:, self.number(name), :3, 3]

    def limb(self, first, second, name=figures.mixamo):
        """The direction of one part of each limb, for the left and the right side."""
        ways = np.stack([self.way(name(second, side)) - self.way(name(first, side)) for side in figures.SIDES], 1)
        return ways / np.linalg.norm(ways, axis=-1, keepdims=True)

    def surface(self, *names, skin=0):
        """Where the surface around these bones is at each moment."""
        skin = self.json["skins"][skin]
        joints = [skin["joints"].index(self.number(name)) for name in names]
        mesh = next(node["mesh"] for node in self.nodes if node.get("skin") is not None and self.json["skins"][node["skin"]] is skin)
        part = self.json["meshes"][mesh]["primitives"][0]["attributes"]
        points, used = self.read(part["POSITION"]), self.read(part["JOINTS_0"])[:, 0]
        inverse = self.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        found = [np.einsum("tij,pj->tpi", self.places[:, skin["joints"][joint]] @ inverse[joint],
                           np.c_[points[used == joint], np.ones((used == joint).sum())])[..., :3] for joint in joints]
        return np.concatenate(found, 1)

    def sole(self, side, name=figures.mixamo):
        return self.surface(name("foot", side), name("toes", side))


def rigify(part, side):
    return "DEF-" + part.replace(" ", "_").replace("toes", "toe").replace("collar", "shoulder") + (f".{side[0].upper()}" if side else "")


def recorded(movement, first, second, fps=60, each=30, **build):
    """The direction that a limb of the recorded person has, at the moments that the result has."""
    turns, _, _ = movement
    parts, step = bones(**build), fps // each
    ways = np.stack([turns[first, side][::step] @ (parts[second, side][1] - parts[first, side][1]) for side in figures.SIDES], 1)
    return ways / np.linalg.norm(ways, axis=-1, keepdims=True)


def apart(one, two):
    """The largest angle between directions, in degrees."""
    count = min(len(one), len(two))
    return float(np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(one[:count] - two[:count], axis=-1) / 2, 0, 1))).max())


def slides(sole, stands, height):
    """How far the part of a foot that touches the ground moves on it, at most from one moment to the next."""
    low = sole[..., 1] < sole[..., 1].min(1, keepdims=True) + height
    steps = np.linalg.norm(np.diff(sole[..., [0, 2]], axis=0), axis=-1)
    steps[~(low[1:] & low[:-1])] = np.inf
    steps = steps.min(1)
    return float(steps[stands[1:] & stands[:-1] & np.isfinite(steps)].max())


class RetargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.mkdtemp(prefix="{move} #1 ")
        cls.walk, cls.jump = walk(), jump()
        cls.walking, cls.jumping = (bvh(os.path.join(cls.shared, f"{name}.bvh"), movement) for name, movement in (("walk", cls.walk), ("jump", cls.jump)))
        cls.plain = figure(os.path.join(cls.shared, "plain.glb")).number and os.path.join(cls.shared, "plain.glb")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.shared, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="{shot} #1 ")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def file(self, name):
        return os.path.join(self.tmp, name)

    def ask(self, model, movement, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        params = {"capability": "3d.animate.retarget@1", "inputs": {"mesh": {"path": model}, "movement": {"path": movement}},
                  "settings": {**SETTINGS, **settings}, "output_dir": out}
        reply = adapter._reply(json.dumps({"id": 1, "method": "invoke", "params": params}))
        if "result" in reply:
            self.assertEqual(os.listdir(out), ["model.glb"])
        return reply

    def move(self, model, movement, **settings):
        reply = self.ask(model, movement, **settings)
        self.assertIn("result", reply, reply)
        self.props = reply["result"]["outputs"]["mesh"]["props"]
        return Played(reply["result"]["outputs"]["mesh"]["path"])

    def refuse(self, model, movement, code, **settings):
        reply = self.ask(model, movement, **settings)
        self.assertIn("error", reply)
        self.assertEqual(reply["error"]["data"]["code"], code, reply)
        self.assertTrue(reply["error"]["data"]["fix"])
        return reply["error"]["data"]["message"] + " / " + reply["error"]["data"]["fix"]

    # --- the movement

    def test_same_build_does_exactly_the_same(self):
        played = self.move(self.plain, self.walking)
        self.assertEqual([self.props[key] for key in ("seconds", "frames", "fps", "people")], [3.0, 91, 30, 1])
        for first, second in LIMBS:
            self.assertLess(apart(played.limb(first, second), recorded(self.walk, first, second)), 1.2, (first, second))
        hips = played.way("mixamorig:Hips")
        np.testing.assert_allclose(hips - hips[0], self.walk[1][::2] - self.walk[1][0], atol=0.006)

    def test_another_build_keeps_its_feet_still_and_on_the_ground(self):
        for build in ({"legs": 0.6}, {"legs": 1.3}, {"feet": 1.8}, {"hips": 1.9}, {"legs": 0.6, "hips": 1.8, "feet": 1.6}):
            with self.subTest(build):
                figure(self.file("other.glb"), **build)
                played = self.move(self.file("other.glb"), self.walking)
                for first, second in LIMBS[2:]:
                    self.assertLess(apart(played.limb(first, second), recorded(self.walk, first, second)), 0.5)
                for side in figures.SIDES:
                    sole, stands = played.sole(side), self.walk[2][side][::2]
                    self.assertLess(slides(sole, stands, 0.01), 0.004)
                    self.assertGreater(sole[..., 1].min(), -0.006)         # millimetres
                    self.assertLess(sole[stands][..., 1].min(1).max(), 0.012)
                    self.assertGreater(sole[..., 1].min(1).max(), 0.02)     # the other foot is lifted
                hips = played.way("mixamorig:Hips")
                self.assertAlmostEqual(np.ptp(hips[:, 2]) / np.ptp(self.walk[1][:, 2]), build.get("legs", 1), delta=0.03)       # steps fit the legs

    def test_knees_do_not_snap(self):
        figure(self.file("other.glb"), legs=1.2, hips=1.4, feet=1.4)
        knee = lambda one, two: np.degrees(np.arccos((one * two).sum(-1).clip(-1, 1)))  # noqa: E731
        for recording, movement, more in ((self.walking, self.walk, 1.05), (self.jumping, self.jump, 1.7)):
            with self.subTest(os.path.basename(recording)):
                played = self.move(self.file("other.glb"), recording)
                own = knee(*(recorded(movement, *pair) for pair in LIMBS[:2]))
                new = knee(*(played.limb(*pair) for pair in LIMBS[:2]))
                self.assertLess(np.abs(np.diff(new, 2, axis=0)).max(), more * np.abs(np.diff(own, 2, axis=0)).max())
                self.assertLess(np.abs(new - own).max(), 20)

    def test_jump_leaves_the_ground(self):
        figure(self.file("other.glb"), legs=0.7, feet=1.4)
        played = self.move(self.file("other.glb"), self.jumping)
        low = np.min([played.sole(side)[..., 1].min(1) for side in figures.SIDES], 0)
        self.assertAlmostEqual(low.max(), 0.4 * 0.7, delta=0.03)
        self.assertLess(low[:22].max(), 0.01)
        self.assertLess(low[-15:].max(), 0.01)
        self.assertGreater(low.min(), -0.005)

    def test_foot_that_turns_on_its_toes(self):
        """The ankle goes round, the toes stay. On a longer foot, too."""
        times = np.arange(121) / 60
        turns, hips = {}, np.tile([0, 0.93, 0.0], (121, 1))
        for side, sign in figures.SIDES.items():
            parts = bones()
            foot = turned("y", 60 * np.sin(np.pi * times / 2) ** 2 * sign) if side == "left" else turned("y", 0 * times)
            toe = parts["toes", side][1]
            ankle = toe - foot @ (toe - parts["foot", side][1])
            way = ankle - hips - (parts["thigh", side][1] - parts["hips", None][1])
            aside = np.degrees(np.arctan2(way[:, 0], -way[:, 1]))
            flat = np.einsum("tji,tj->ti", turned("z", aside), way)
            thigh, shin = figures.legs_to(np.zeros_like(flat), flat)
            turns.update({("thigh", side): turned("z", aside) @ turned("x", -thigh), ("shin", side): turned("z", aside) @ turned("x", -shin),
                          ("foot", side): foot})
        bvh(self.file("turn.bvh"), (turns, hips, None))
        figure(self.file("other.glb"), feet=1.8)
        played = self.move(self.file("other.glb"), self.file("turn.bvh"))
        toes, ankle = played.way("mixamorig:LeftToeBase"), played.way("mixamorig:LeftFoot")
        self.assertLess(np.ptp(toes[:, [0, 2]], 0).max(), 0.02)
        self.assertGreater(np.ptp(ankle[:, 0]), 0.15)

    def test_staying_on_the_spot(self):
        played, travelling = self.move(self.plain, self.walking, travel=False), self.move(self.plain, self.walking)
        hips = played.way("mixamorig:Hips")
        self.assertLess(np.ptp(hips[:, [0, 2]], 0).max(), 0.03)
        self.assertGreater(np.ptp(travelling.way("mixamorig:Hips")[:, 2]), 2)
        for first, second in LIMBS:
            self.assertLess(apart(played.limb(first, second), travelling.limb(first, second)), 0.1)
        self.assertLess(np.abs(hips[:, 1] - travelling.way("mixamorig:Hips")[:, 1]).max(), 1e-5)

    def test_place_of_the_character_is_kept(self):
        """It starts where it stood, and looks to where it looked."""
        figure(self.file("aside.glb"), place=(3, 0, -2))
        played = self.move(self.file("aside.glb"), self.walking)
        np.testing.assert_allclose(played.way("mixamorig:Hips")[0, [0, 2]], (3, -2), atol=0.02)
        bvh(self.file("aside.bvh"), self.walk, turn=turned("y", 130))
        turned_away = self.move(self.file("aside.glb"), self.file("aside.bvh"))
        np.testing.assert_allclose(turned_away.places[..., :3, 3], played.places[..., :3, 3], atol=0.01)

    # --- the skeletons

    def same(self, played, name=figures.mixamo, near=1.5, expected=None):
        expected = expected or self.move(self.plain, self.walking)
        for first, second in LIMBS:
            self.assertLess(apart(played.limb(first, second, name), expected.limb(first, second)), near, (first, second))

    def test_names_of_many_programs(self):
        short = {"left": "l", "right": "r", None: ""}
        unreal = {"hips": "pelvis", "spine": "spine_01", "chest": "spine_03", "neck": "neck_01", "shin": "calf", "toes": "ball", "collar": "clavicle",
                  "upper arm": "upperarm", "forearm": "lowerarm"}
        vrm = {"thigh": "UpperLeg", "shin": "LowerLeg", "toes": "ToeBase", "collar": "Shoulder", "upper arm": "UpperArm", "forearm": "LowerArm"}
        biped = {"hips": "Pelvis", "shin": "Calf", "toes": "Toe0", "collar": "Clavicle", "upper arm": "UpperArm"}
        poser = {"hips": "hip", "spine": "abdomen", "thigh": "Thigh", "shin": "Shin", "foot": "Foot", "toes": "Toe", "collar": "Collar",
                 "upper arm": "Shldr", "forearm": "ForeArm", "hand": "Hand"}
        vicon = {"thigh": "Hip", "shin": "Knee", "foot": "Ankle", "upper arm": "Shoulder", "forearm": "Elbow", "hand": "Wrist"}
        rigs = {"unreal": lambda part, side: unreal.get(part, part) + (f"_{short[side]}" if side else ""),
                "rigify": rigify,
                "vrm": lambda part, side: f"J_Bip_{(short[side] or 'c').upper()}_" + vrm.get(part, part.title()),
                "biped": lambda part, side: f"Bip01 {short[side].upper()} ".replace("  ", " ") + biped.get(part, part.title()),
                "poser": lambda part, side: short[side] + poser.get(part, part),
                "vicon": lambda part, side: (side or "").title() + vicon.get(part, part.title()),
                "nameless": lambda part, side: f"Bone.{[*bones()].index((part, side)):03d}"}
        for rig, name in rigs.items():
            with self.subTest(rig):
                figure(self.file("rig.glb"), name)
                self.same(self.move(self.file("rig.glb"), self.walking), name)
                bvh(self.file("rig.bvh"), self.walk, lambda part, side: name(part, side).replace(" ", "_"))
                self.same(self.move(self.plain, self.file("rig.bvh")))

    def test_bones_may_be_turned_any_way(self):
        random = np.random.default_rng(3)
        kept = {}
        turns = lambda bone: kept.setdefault(bone, np.linalg.qr(random.normal(size=(3, 3)))[0] * np.array([1, 1, 1]))  # noqa: E731

        def turning(bone):
            turn = turns(bone)
            return turn * np.linalg.det(turn)
        figure(self.file("wild.glb"), turns=turning)
        self.same(self.move(self.file("wild.glb"), self.walking), near=0.1)

    def test_size_and_turn_of_the_whole_skeleton(self):
        figure(self.file("lying.glb"), unit=0.01, lying=True, place=(0, 0, 1))
        played = self.move(self.file("lying.glb"), self.walking)
        self.same(played, near=0.1)
        hips = played.way("mixamorig:Hips")
        np.testing.assert_allclose(hips[-1] - hips[0], (0, 0, self.walk[1][-1, 2]), atol=0.01)

    def test_arms_that_hang_at_rest(self):
        figure(self.file("hanging.glb"), arms_down=50)
        self.same(self.move(self.file("hanging.glb"), self.walking))

    def test_arms_and_legs_in_two_pieces(self):
        figure(self.file("cut.glb"), rigify, split=("upper arm", "thigh", "shin"))
        played = self.move(self.file("cut.glb"), self.walking)
        self.same(played, rigify)
        halves = played.way("DEF-thigh.L.001") * 2 - played.way("DEF-thigh.L") - played.way("DEF-shin.L")
        self.assertLess(np.abs(halves).max(), 1e-4)         # the second half stays in line

    def test_feet_apart_from_the_legs(self):
        file = figure(None)
        nodes, armature = file.json["nodes"], 0
        for side in figures.SIDES:
            foot, shin = file.number["foot", side], file.number["shin", side]
            nodes[shin]["children"].remove(foot)
            nodes[armature]["children"].append(foot)
            nodes[foot]["translation"] = bones()["foot", side][1].tolist()
        file.save(self.file("loose.glb"))
        played, expected = self.move(self.file("loose.glb"), self.walking), self.move(self.plain, self.walking)
        for side in ("Left", "Right"):
            np.testing.assert_allclose(played.way(f"mixamorig:{side}Foot"), expected.way(f"mixamorig:{side}Foot"), atol=0.03)
            shin = played.surface(f"mixamorig:{side}Leg")
            self.assertLess(np.abs(shin[:, 0] - expected.surface(f"mixamorig:{side}Leg")[:, 0]).max(), 0.05)

    def test_fingers(self):
        times = np.zeros(91)
        turns, hips, stands = walk(1.5)
        for side, sign in figures.SIDES.items():
            for number in (1, 2, 3):
                turns[f"index {number}", side] = turns["hand", side] @ turned("z", times - 30 * number * sign)
        figure(self.file("hands.glb"), fingers=True)
        bvh(self.file("hands.bvh"), (turns, hips, stands), fingers=True)
        played = self.move(self.file("hands.glb"), self.file("hands.bvh"))
        self.assertNotIn("warnings", self.props)
        self.assertLess(apart(played.limb("index 1", "index 2"), recorded((turns, hips, stands), "index 1", "index 2", fingers=True)), 2)
        self.assertLess(apart(played.limb("index 2", "index 3"), recorded((turns, hips, stands), "index 2", "index 3", fingers=True)), 2)
        self.move(self.file("hands.glb"), self.walking)
        self.assertIn("fingers", self.props["warnings"][0])

    def test_bone_inside_the_palm(self):
        names = {"mixamo": figures.mixamo,
                 "unreal": lambda part, side: {"index 0": "index_metacarpal"}.get(part, part.replace(" ", "_0")) + (f"_{side[0]}" if side else "")}
        turns, hips, stands = walk(1.5)
        for side, sign in figures.SIDES.items():
            for number, bend in enumerate((5, 30, 60, 90)):
                turns[f"index {number}", side] = turns["hand", side] @ turned("z", np.full(91, -bend * sign))
        for name, call in names.items():
            for one, other in (("palm", "palm"), ("palm", True), (True, "palm")):       # the character and the recorded person
                with self.subTest(name, character=one, recording=other):
                    figure(self.file("hands.glb"), call, fingers=one)
                    bvh(self.file("hands.bvh"), (turns, hips, stands), lambda part, side: call(part, side).split(":")[-1], fingers=other)
                    played = self.move(self.file("hands.glb"), self.file("hands.bvh"))
                    self.assertNotIn("warnings", self.props)
                    for number in (1, 2):
                        way = recorded((turns, hips, stands), f"index {number}", f"index {number + 1}", fingers=other)
                        self.assertLess(apart(played.limb(f"index {number}", f"index {number + 1}", call), way), 1)
                    for side, sign in figures.SIDES.items():        # the last one shows no direction, but it turns
                        last = played.places[:, played.number(call("index 3", side)), :3, 0] * sign
                        self.assertLess(apart(last, turns["index 3", side][::2, :, 0] * sign), 1)

    def test_fingers_told_by_names(self):
        for names, expected in (("LeftInHandIndex LeftHandIndex1 LeftHandIndex2 LeftHandIndex3", [1, 2, 3]),
                                ("index_metacarpal_l index_01_l index_02_l index_03_l", [1, 2, 3]),
                                ("LeftHandIndex1 LeftHandIndex2 LeftHandIndex3 LeftHandIndex4", [0, 1, 2]),
                                ("SkinHandIndex1_L SkinHandIndex2_L SkinHandIndex3_L", [0, 1, 2]), ("LeftInHandIndex", [0]),
                                ("leftThumbMetacarpal leftThumbProximal leftThumbDistal", [0, 1, 2]),
                                ("thumb_metacarpal_l thumb_01_l thumb_02_l thumb_03_l", [1, 2, 3])):
            names = names.split()
            tree = person.Tree(["LeftHand", *names], range(-1, len(names)), np.zeros((len(names) + 1, 3)))
            chain, = person._fingers(tree, 0).values()
            self.assertEqual([bone - 1 for bone in chain], expected, names)

    def test_two_people_in_one_file(self):
        file = figure(None, place=(-1, 0, 0))
        figure(self.file("two.glb"), place=(1, 0, 0), legs=0.7, start=file)
        played = self.move(self.file("two.glb"), self.walking)
        self.assertEqual(self.props["people"], 2)
        both = [number for number, node in enumerate(played.nodes) if node["name"] == "mixamorig:Hips"]
        ways = played.places[:, both][..., :3, 3]
        np.testing.assert_allclose(ways[0, :, 0], (-1, 1), atol=0.02)
        np.testing.assert_allclose((ways[-1] - ways[0])[:, 2] / self.walk[1][-1, 2], (1, 0.7), atol=0.02)

    # --- the recordings

    def test_which_way_is_up_in_a_recording(self):
        for name, turn in (("z up", turned("x", 90)), ("upside down", turned("x", 180)), ("lying aside", turned("z", 90))):
            with self.subTest(name):
                bvh(self.file("up.bvh"), self.walk, turn=turn)
                self.same(self.move(self.plain, self.file("up.bvh")), near=0.5)

    def test_leaning_floor_is_levelled(self):
        for name, turn in (("uphill", turned("x", -2.5)), ("downhill", turned("x", 8)), ("aside", turned("z", 4))):
            with self.subTest(name):
                turns, hips, _ = self.walk
                leaning = {("hips", None): np.tile(turn, (len(hips), 1, 1)), **{bone: turn @ own for bone, own in turns.items()}}
                bvh(self.file("lean.bvh"), (leaning, hips @ turn.T, None))
                played = self.move(self.plain, self.file("lean.bvh"))
                self.same(played, near=2)
                for side in figures.SIDES:
                    stands = self.walk[2][side][::2]
                    self.assertLess(np.abs(played.sole(side)[stands][..., 1].min(1)).max(), 0.012)
                    foot = played.places[stands, played.number(f"mixamorig:{side.title()}Foot"), :3, :3]
                    self.assertLess(np.abs(foot[:, 1, 0]).max(), 0.03)        # it does not stand on its edge

    def test_feet_stand_flat_whatever_the_pose(self):
        """In the pose of many recordings the legs are spread, and the feet with them. Others were saved in the middle of a step."""
        turns, hips, stands = self.walk
        spread = {"left": 20, "right": -20}
        changed = {(part, side): turn @ turned("z", spread[side]).T if part in ("thigh", "shin", "foot", "toes") else turn
                   for (part, side), turn in turns.items()}
        with mock.patch.object(figures, "bones", lambda **build: self.spread(spread)):
            bvh(self.file("spread.bvh"), (changed, hips, stands))
        played = self.move(self.plain, self.file("spread.bvh"))
        self.same(played, near=1.5)
        for side in figures.SIDES:
            foot = played.places[stands[side][::2], played.number(f"mixamorig:{side.title()}Foot"), :3, :3]
            self.assertLess(np.abs(foot[:, 1, 0]).max(), 0.02)
            self.assertLess(played.sole(side)[stands[side][::2]][..., 1].min(1).max(), 0.012)

    @staticmethod
    def spread(angles):
        parts = bones()
        for side, angle in angles.items():
            hip = parts["thigh", side][1]
            for part in ("shin", "foot", "toes"):
                above, place = parts[part, side]
                parts[part, side] = above, hip + turned("z", angle) @ (place - hip)
        return parts

    def test_one_odd_foot_does_not_move_the_floor(self):
        """In this recording one foot sinks into the ground at the end. The other one tells where the ground is."""
        turns, hips, stands = walk(2.0)
        times = np.arange(len(hips)) / 60
        for part in ("thigh", "shin", "foot", "toes"):         # the left leg hangs still, and is longer than the right one
            turns[part, "left"] = turned("x", 0 * times)
            turns[part, "right"] = turned("x", 0 * times)
        ankle = np.tile([-0.1, 0.09, 0], (len(times), 1))
        hips = np.tile([0, 0.96, 0], (len(times), 1))
        hips[:, 1] -= 0.06 * (1 - np.cos(np.pi * ((times - 1) / 0.5).clip(0, 1)))
        bent = figures.legs_to(hips + (bones()["thigh", "right"][1] - bones()["hips", None][1]), ankle)
        for part, angle in zip(("thigh", "shin"), bent):
            turns[part, "right"] = turned("x", -angle)
        bvh(self.file("odd.bvh"), (turns, hips, stands))
        played = self.move(self.plain, self.file("odd.bvh"))
        low = played.sole("right")[..., 1].min(1)
        self.assertLess(np.abs(low).max(), 0.015)
        self.assertGreater(played.sole("left")[..., 1].min(), -0.01)

    def test_a_first_moment_that_is_only_a_pose(self):
        bvh(self.file("still.bvh"), self.walk, still=True)
        self.same(self.move(self.plain, self.file("still.bvh")), near=0.5)
        played = self.move(self.plain, self.file("still.bvh"), start=0.001)
        self.assertGreater(played.limb("upper arm", "forearm")[0, 0, 0], 0.9)       # unless it is asked for

    def test_part_of_a_recording(self):
        whole = self.move(self.plain, self.walking, fps=60)
        played = self.move(self.plain, self.walking, start=1, seconds=1.5, fps=20)
        self.assertEqual((self.props["seconds"], self.props["frames"], self.props["fps"]), (1.5, 31, 20))
        np.testing.assert_allclose(played.times, np.arange(31) / 20, atol=1e-6)
        for first, second in LIMBS[2:]:
            self.assertLess(apart(played.limb(first, second), whole.limb(first, second)[60:151:3]), 1)
        np.testing.assert_allclose(played.way("mixamorig:Hips")[0, [0, 2]], (0, 0), atol=0.02)

    def test_fbx_and_glb_recordings(self):
        adapter._load_blender()
        import bpy
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 60
        for name, path in (("Walk", self.walking), ("Jump", self.jumping)):
            before = set(bpy.data.objects)
            bpy.ops.import_anim.bvh(filepath=path, global_scale=0.01, use_fps_scale=False)
            thing = (set(bpy.data.objects) - before).pop()
            thing.animation_data.action.name = name
            if name == "Jump":          # one skeleton with two movements
                first = before.pop()
                action = thing.animation_data.action
                bpy.data.objects.remove(thing)
                track = first.animation_data.nla_tracks.new()
                track.strips.new("Jump", 1, action).action_slot = action.slots[0]
                track.mute = True
        bpy.context.scene.frame_end = 181
        bpy.ops.export_scene.gltf(filepath=self.file("both.glb"), export_animation_mode="ACTIONS")
        bpy.ops.export_scene.fbx(filepath=self.file("walk.fbx"), bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False, add_leaf_bones=False)
        expected = {"walk": self.move(self.plain, self.walking), "jump": self.move(self.plain, self.jumping)}
        for file, wanted, kind in (("walk.fbx", "", "walk"), ("both.glb", "Walk", "walk"), ("both.glb", "jump", "jump"), ("both.glb", "2", None)):
            with self.subTest(file, wanted=wanted):
                played = self.move(self.plain, self.file(file), animation=wanted)
                if kind:
                    self.same(played, expected=expected[kind], near=2)
        said = self.refuse(self.plain, self.file("both.glb"), "movement.unknown", animation="Swim")
        self.assertIn("Swim", said)
        self.assertIn("Walk", said)

    # --- the file

    def test_everything_else_in_the_file_stays(self):
        file = figure(None)
        times, places = np.array([[0], [1]], "<f4"), np.array([[0, 0, 0], [0, 1, 0]], "<f4")
        file.json["animations"] = [{"name": "wave", "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                                    "samplers": [{"input": file.add(times, "SCALAR", min=[0], max=[1]), "output": file.add(places, "VEC3")}]}]
        file.json.update(extras={"made by": "Ünal"}, cameras=[{"type": "perspective", "perspective": {"yfov": 1, "znear": 0.1}}])
        file.json["nodes"].append({"name": "Eye", "camera": 0, "translation": [0, 1, 4]})
        file.save(self.file("rich.glb"))
        before = Played(self.file("rich.glb"), None)
        played = self.move(self.file("rich.glb"), self.walking, name="Walk to work")
        self.assertEqual([one["name"] for one in played.json["animations"]], ["Walk to work", "wave"])
        for part in ("meshes", "skins", "materials", "cameras", "extras", "scenes", "scene", "asset"):
            self.assertEqual(played.json[part], before.json[part], part)
        self.assertEqual(played.json["accessors"][:len(before.json["accessors"])], before.json["accessors"])
        self.assertEqual([{**node} for node in played.nodes], before.nodes)
        for number in range(len(before.json["accessors"])):
            np.testing.assert_array_equal(played.read(number), before.read(number))
        other = Played(os.path.join(self.tmp, self.file("rich.glb")), 0)
        np.testing.assert_allclose(other.places[1, 0, :3, 3], (0, 1, 0))
        self.assertEqual(self.move(self.plain, self.walking).animation["name"], "movement")

    def test_new_parts_follow_the_format(self):
        played = self.move(self.plain, self.walking)
        self.assertNotIn("null", json.dumps(played.json))
        for sampler in played.animation["samplers"]:
            times = played.json["accessors"][sampler["input"]]
            self.assertEqual((times["min"], times["max"]), (played.read(sampler["input"]).min(0).tolist(), played.read(sampler["input"]).max(0).tolist()))
        for channel in played.animation["channels"]:
            if channel["target"]["path"] == "rotation":
                rows = played.read(played.animation["samplers"][channel["sampler"]]["output"])
                np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-6)
                self.assertGreaterEqual((rows[1:] * rows[:-1]).sum(1).min(initial=1), 0)      # the short way round
        targets = [(channel["target"]["node"], channel["target"]["path"]) for channel in played.animation["channels"]]
        self.assertEqual(len(targets), len(set(targets)))
        self.assertEqual(len(self.move(self.plain, self.walking).bytes), len(played.bytes))
        self.assertEqual(self.move(self.plain, self.walking).bytes, played.bytes)

    def test_places_written_as_a_matrix(self):
        file = figure(None, turns=lambda bone: turned("z", 40))
        for node in file.json["nodes"][:-1]:
            place = np.eye(4)
            place[:3, :3] = turn_of(np.array(node.pop("rotation"), float))
            place[:3, 3] = node.pop("translation")
            node.pop("scale", None)
            node["matrix"] = place.T.ravel().tolist()
        file.save(self.file("matrix.glb"))
        played = self.move(self.file("matrix.glb"), self.walking)
        self.assertFalse([channel for channel in played.animation["channels"] if "matrix" in played.nodes[channel["target"]["node"]]])
        self.same(played, near=0.1)

    def test_packed_surface(self):
        """A surface packed with Draco stays as it is. Packed bones cannot be read."""
        file = figure(None)
        part = file.json["meshes"][0]["primitives"][0]
        part["extensions"] = {"KHR_draco_mesh_compression": {"bufferView": 0, "attributes": {"POSITION": 0}}}
        file.json.update(extensionsUsed=["KHR_draco_mesh_compression"], extensionsRequired=["KHR_draco_mesh_compression"])
        file.save(self.file("packed.glb"))
        self.same(self.move(self.file("packed.glb"), self.walking), near=3)
        file.json["extensionsUsed"] = ["EXT_meshopt_compression"]
        file.save(self.file("packed.glb"))
        self.refuse(self.file("packed.glb"), self.walking, "model.compressed")

    # --- what cannot be done

    def test_models_that_are_no_characters(self):
        file = figure(None)
        for key in ("skins",):
            del file.json[key]
        del file.json["nodes"][-1]["skin"]
        file.save(self.file("stiff.glb"))
        self.refuse(self.file("stiff.glb"), self.walking, "model.no-skeleton")
        with open(self.file("cube.obj"), "w") as f:
            f.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        self.refuse(self.file("cube.obj"), self.walking, "model.unknown-kind")
        with open(self.plain, "rb") as f:
            whole = f.read()
        for name, data in (("cut.glb", whole[:len(whole) // 2]), ("empty.glb", b""), ("text.glb", b"hello")):
            with self.subTest(name), open(self.file(name), "wb") as f:
                f.write(data)
            self.refuse(self.file(name), self.walking, "model.unreadable")

    def test_animals_are_not_people(self):
        names = {"thigh": "HindUpper", "shin": "HindLower", "foot": "HindPaw", "upper arm": "FrontUpper", "forearm": "FrontLower", "hand": "FrontPaw"}

        def dog(part, side):
            return names.get(part, part) + (side or "")

        with mock.patch.dict(figures.MIDDLE, {"spine": ("hips", (0, 0.96, 0.2)), "chest": ("spine", (0, 0.96, 0.6)), "neck": ("chest", (0, 1.1, 0.7)),
                                                       "head": ("neck", (0, 1.2, 0.8))}), \
             mock.patch.dict(figures.SIDE, {"collar": ("chest", (0.05, 0.94, 0.6)), "upper arm": ("collar", (0.1, 0.92, 0.6)),
                                                     "forearm": ("upper arm", (0.1, 0.5, 0.6)), "hand": ("forearm", (0.1, 0.1, 0.6))}):
            figure(self.file("dog.glb"), dog)
        self.refuse(self.file("dog.glb"), self.walking, "model.not-a-person")

    def test_text_of_other_systems(self):
        with open(self.walking, encoding="utf-8") as f:
            text = f.read()
        for name, data in (("windows", text.replace("\n", "\r\n").encode("utf-8-sig")), ("old mac", text.replace("\n", "\r").encode()),
                           ("western europe", text.replace("Head", "T\u00eate").encode("latin-1"))):
            with self.subTest(name):
                with open(self.file("other.bvh"), "wb") as f:
                    f.write(data)
                self.same(self.move(self.plain, self.file("other.bvh")), near=0.01)

    def test_part_of_a_very_long_recording(self):
        with mock.patch.object(retarget, "MOST", 100):
            said = self.refuse(self.plain, self.walking, "movement.too-long")
            self.assertIn("seconds", said)
            self.refuse(self.plain, self.walking, "movement.too-short", start=5)
            played = self.move(self.plain, self.walking, start=1.5, seconds=1)
        self.assertEqual((self.props["seconds"], self.props["frames"]), (1.0, 31))
        for first, second in LIMBS[2:]:
            self.assertLess(apart(played.limb(first, second), recorded(self.walk, first, second)[45:76]), 0.1)

    def test_recordings_that_cannot_be_used(self):
        with open(self.walking) as f:
            text = f.read()
        lines = text.splitlines()
        start = lines.index("MOTION")
        broken = lines[start + 5].replace(" ", " nan ", 1).rsplit(" ", 1)[0]
        cases = {"cut.bvh": ("\n".join(lines[:start + 40]), "movement.unreadable"), "head.bvh": ("\n".join(lines[:20]), "movement.unreadable"),
                 "empty.bvh": ("", "movement.unreadable"), "words.bvh": (text.replace("JOINT", "JOKE", 3), "movement.unreadable"),
                 "nan.bvh": ("\n".join([*lines[:start + 5], broken, *lines[start + 6:]]), "movement.unreadable"),
                 "still.bvh": ("\n".join([*lines[:start + 1], "Frames: 1", *lines[start + 2:start + 4]]), "movement.missing"),
                 "picture.png": ("x", "movement.unknown-kind"), "noise.fbx": ("x" * 100, "movement.unreadable"),
                 "noise.glb": ("x" * 100, "movement.unreadable")}
        for name, (data, code) in cases.items():
            with self.subTest(name):
                with open(self.file(name), "w") as f:
                    f.write(data)
                self.refuse(self.plain, self.file(name), code)
        self.refuse(self.plain, self.plain, "movement.missing")
        self.refuse(self.plain, self.walking, "movement.too-short", start=5)
        self.refuse(self.plain, self.walking, "movement.too-short", seconds=0.01)

    def test_recording_of_something_else(self):
        """A rope of bones moves, but it is nobody."""
        lines = ["HIERARCHY", "ROOT a", "{", "OFFSET 0 0 0", "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"]
        for number in range(6):
            lines += [f"JOINT b{number}", "{", "OFFSET 0 10 0", "CHANNELS 3 Zrotation Xrotation Yrotation"]
        lines += ["End Site", "{", "OFFSET 0 10 0", "}"] + ["}"] * 7
        lines += ["MOTION", "Frames: 5", "Frame Time: 0.033"] + [" ".join([str(row)] * 24) for row in range(5)]
        with open(self.file("rope.bvh"), "w") as f:
            f.write("\n".join(lines))
        self.refuse(self.plain, self.file("rope.bvh"), "movement.not-a-person")

    def test_recording_that_points_outside(self):
        """Nothing is opened that lies outside the folder of the recording."""
        file = figure(None)
        file.json["buffers"] = [{"byteLength": len(file.data), "uri": "../secret.bin"}]
        with open(self.file("sly.gltf"), "w") as f:
            json.dump(file.json, f)
        self.refuse(self.plain, self.file("sly.gltf"), "model.outside-files")

    def test_parts_told_by_names(self):
        for name, expected in {"mixamorig:LeftUpLeg": ("left", "thigh", False), "RightHandThumb1": ("right", "thumb", False),
                               "upperarm_twist_01_l": ("left", "upper arm", True), "Bip01 R Finger0": ("right", "finger", False),
                               "lThighBend": ("left", "thigh", False), "J_Bip_C_Head": (None, "head", False), "HeadTop_End": (None, "head", True),
                               "Armature|shin.R.001": ("right", "shin", False), "Spine2": (None, None, False)}.items():
            self.assertEqual(person._words(name), expected, name)


if __name__ == "__main__":
    unittest.main()
