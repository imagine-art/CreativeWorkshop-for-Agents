"""Giving still figures bones. The joints of the figures are known, and every result is read back from its file, without Blender.

    .cw/envs/blender/bin/python -I providers/blender/tests/test_rig.py
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "src"), HERE]
import adapter  # noqa: E402
import statues  # noqa: E402
from statues import box, figure, joints, save, turned  # noqa: E402

FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "mesh")


def moved(parts, turn=np.eye(3), place=(0, 0, 0)):
    return {name: (points @ np.asarray(turn).T + place, corners) for name, (points, corners) in parts.items()}


class RigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="{shot} #1 ")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def make(self, parts, change=None, turn_around=False):
        """Returns the result as read from its file, and what the adapter says about it."""
        path = parts if isinstance(parts, str) else save(os.path.join(self.tmp, "still.glb"), parts, change)
        out = tempfile.mkdtemp(dir=self.tmp)
        made = adapter.rig_model(path, {"turn_around": turn_around}, out)
        self.assertEqual(sorted(os.listdir(out)), ["bones.png", "model.glb"])
        self.assertEqual({key: made["mesh"][key] for key in ("path", "format")}, {"path": os.path.join(out, "model.glb"), "format": "glb"})
        return statues.Opened(made["mesh"]["path"]), made

    def stopped(self, parts, code, change=None):
        path = parts if isinstance(parts, str) else save(os.path.join(self.tmp, "still.glb"), parts, change)
        out = tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaises(adapter.Stop) as caught:
            adapter.rig_model(path, {"turn_around": False}, out)
        self.assertEqual((caught.exception.code, os.listdir(out)), (code, []), caught.exception)
        return str(caught.exception)

    def near(self, model, places, turn=np.eye(3), most=0.065, usual=0.03):
        """The joints are where they should be, measured in heights of the figure."""
        high = np.ptp(model.points[:, 1])
        off = {name: np.linalg.norm(model.starts[name] - np.asarray(turn) @ places[name]) / high for name in model.names if name in places}
        self.assertLess(max(off.values()), most, off)
        self.assertLess(np.mean(list(off.values())), usual, off)

    def test_joints_are_found_in_different_bodies(self):
        for build in ({}, {"arms_down": 40}, {"legs": 0.5, "arms": 0.7, "head": 1.8}, {"legs": 1.3, "arms": 1.1, "arms_down": 20}):
            with self.subTest(**build):
                places = joints(**build)
                self.near(self.make(figure(places, head=build.get("head", 1)))[0], places)

    def test_the_skeleton_is_one_that_other_programs_know(self):
        model, made = self.make(os.path.join(FIXTURES, "statue.glb"))
        self.assertEqual(made["mesh"]["props"], {"bones": 21, "format": "glb"})
        above = {name: model.json["nodes"][model.above[number]]["name"] if number in model.above else None for name, number in zip(model.names, model.joints)}
        self.assertEqual({name: holder for name, holder in above.items() if not name.startswith("Right")},
                         {"Hips": None, "Spine": "Hips", "Chest": "Spine", "Neck": "Chest", "Head": "Neck", "LeftShoulder": "Chest",
                          "LeftUpperArm": "LeftShoulder", "LeftLowerArm": "LeftUpperArm", "LeftHand": "LeftLowerArm",
                          "LeftUpperLeg": "Hips", "LeftLowerLeg": "LeftUpperLeg",
                          "LeftFoot": "LeftLowerLeg", "LeftToes": "LeftFoot"})
        self.assertEqual({name.replace("Right", "Left") for name in above if name.startswith("Right")}, {name for name in above if name.startswith("Left")})
        for name, number in zip(model.names, model.joints):     # no bone is stretched or mirrored, and each points to the next one
            turn = model.world[number][:3, :3]
            np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-6)
            self.assertGreater(np.linalg.det(turn), 0)
        for name, after in (("LeftUpperArm", "LeftLowerArm"), ("RightUpperLeg", "RightLowerLeg"), ("Spine", "Chest")):
            along = model.starts[after] - model.starts[name]
            np.testing.assert_allclose(model.world[model.joints[model.names.index(name)]][:3, 1], along / np.linalg.norm(along), atol=1e-5)

    def test_the_figure_looks_the_same_until_a_bone_turns(self):
        def coloured(model, blob):
            view = {"buffer": 0, "byteOffset": len(blob), "byteLength": 8}
            model.update(materials=[{"name": "skin", "pbrMetallicRoughness": {"baseColorFactor": [1, 0.5, 0.2, 1]}}], extras={"made": "by hand"})
            model["bufferViews"].append(view)
            model["images"] = [{"mimeType": "image/png", "bufferView": len(model["bufferViews"]) - 1}]
            for mesh in model["meshes"]:
                mesh["primitives"][0]["material"] = 0
                mesh["primitives"][0]["attributes"]["_OWN"] = mesh["primitives"][0]["attributes"]["POSITION"]
            return blob + b"\x89PNG...."
        parts = figure()
        before = statues.joined(parts.values())
        model, _ = self.make(parts, coloured)
        np.testing.assert_allclose(model.points, before[0], atol=1e-6)
        np.testing.assert_array_equal(model.triangles, before[1])
        np.testing.assert_allclose(model.bent(), model.points, atol=1e-5)
        self.assertEqual((model.json["materials"][0]["name"], model.json["extras"]), ("skin", {"made": "by hand"}))
        self.assertTrue(all(mesh["primitives"][0]["material"] == 0 and "_OWN" in mesh["primitives"][0]["attributes"] for mesh in model.json["meshes"]))
        self.assertEqual({node["name"] for node in model.json["nodes"] if "mesh" in node}, set(parts))
        picture = model.json["bufferViews"][model.json["images"][0]["bufferView"]]
        self.assertEqual(model.blob[picture["byteOffset"]:][:8], b"\x89PNG....")

    def test_every_point_follows_bones_near_it(self):
        model, _ = self.make(os.path.join(FIXTURES, "statue.glb"))
        np.testing.assert_allclose(model.weights.sum(1), 1, atol=1e-5)
        self.assertLessEqual((model.weights > 0).sum(1).max(), 4)
        share = {name: model.weights[:, number] for number, name in enumerate(model.names)}
        x, y = model.points[:, 0], model.points[:, 1]
        for name, here in (("LeftHand", x > 0.75), ("RightHand", x < -0.75), ("Head", y > 1.6), ("LeftLowerLeg", (x > 0) & (y > 0.2) & (y < 0.35))):
            self.assertGreater(share[name][here].min(), 0.8, name)
        self.assertLess(model.weights[x > 0.03][:, [name.startswith("Right") for name in model.names]].max(), 0.1)
        self.assertLess(model.weights[x < -0.03][:, [name.startswith("Left") for name in model.names]].max(), 0.1)

    def test_it_bends_like_a_body(self):
        model, _ = self.make(os.path.join(FIXTURES, "statue.glb"))
        x, y = model.points[:, 0], model.points[:, 1]
        edges = np.unique(np.sort(np.concatenate([model.triangles[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])), axis=0)
        long = np.linalg.norm(model.points[edges[:, 0]] - model.points[edges[:, 1]], axis=1)
        poses = {"wave": ({"LeftUpperArm": turned("z", 80)}, x < 0.08, lambda new: new[x > 0.75][:, 1].min() > 1.75),
                 "knee": ({"LeftLowerLeg": turned("x", 90)}, (x < 0) | (y > 0.75), lambda new: new[(x > 0) & (y < 0.1)][:, 2].max() < -0.1),
                 "nod": ({"Head": turned("x", 30)}, y < 1.3, lambda new: new[y > 1.7][:, 2].mean() > 0.04)}
        for name, (turns, still, there) in poses.items():
            with self.subTest(name):
                new = model.bent(turns)
                self.assertLess(np.abs(new - model.points)[still].max(), 0.02)
                self.assertTrue(there(new))
                grown = np.linalg.norm(new[edges[:, 0]] - new[edges[:, 1]], axis=1) - long
                self.assertLess(grown.max(), 0.09)      # of 1.8 metres, in the longest stretch at a bent joint

    def test_which_way_it_looks_and_how_large_it_is_do_not_matter(self):
        places = joints(arms_down=30)
        for angle, size, place in ((40, 1, (0, 0, 0)), (180, 1, (3, 0, -2)), (-100, 90, (0, 500, 0)), (90, 0.01, (0.1, 0, 0))):
            with self.subTest(angle=angle, size=size):
                turn = turned("y", angle) * size
                model, _ = self.make(moved(figure(places), turn, place))
                model.starts = {name: start - place for name, start in model.starts.items()}
                self.near(model, places, turn, most=0.075, usual=0.035)

    def test_turn_around_swaps_the_sides(self):
        first, second = (self.make(figure(), turn_around=value)[0] for value in (False, True))
        self.assertGreater(first.starts["LeftHand"][0], 0.5)
        self.assertLess(second.starts["LeftHand"][0], -0.5)
        self.assertGreater(first.starts["LeftToes"][2], 0.05)
        self.assertLess(second.starts["LeftToes"][2], 0)        # what was its heel is now in front

    def test_a_figure_that_lies_on_its_back_is_stood_up(self):
        places = joints()
        model, made = self.make(moved(figure(places), turned("x", 90)))     # height along z, as some programs save it
        self.assertEqual(made["mesh"]["props"]["warnings"], ["the figure was lying on its back, so it was stood up"])
        self.near(model, places)

    def test_other_kinds_of_files(self):
        places = joints()
        points, corners = statues.joined(figure(places).values())
        obj, stl = os.path.join(self.tmp, "still.obj"), os.path.join(self.tmp, "still.stl")
        with open(obj, "w") as f:
            f.writelines("v {} {} {}\n".format(*point) for point in points)
            f.writelines("f {} {} {}\n".format(*three) for three in corners + 1)
        rows = np.zeros(len(corners), np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("_", "<u2")]))
        rows["points"] = (points @ turned("x", 90).T)[corners]      # printers count height along z
        with open(stl, "wb") as f:
            f.write(b" " * 80 + struct.pack("<I", len(corners)) + rows.tobytes())
        for path in (obj, stl):
            with self.subTest(os.path.splitext(path)[1]):
                model, made = self.make(path)
                self.assertNotIn("warnings", made["mesh"]["props"])
                self.near(model, places)

    def test_things_the_figure_wears_stay_whole(self):
        parts = figure()
        parts["hat"] = statues.tube((0, 1.8, 0), (0, 1.84, 0), 0.24, 0.22)
        parts["belt"] = tuple(part * scale for part, scale in zip(statues.tube((0, 1.03, 0), (0, 1.06, 0), 0.155, 0.155), ((1, 1, 0.8), 1)))
        model, _ = self.make(parts)
        new = model.bent({"LeftUpperArm": turned("z", 85), "LeftUpperLeg": turned("x", -80)})
        for name, most in (("hat", 0.01), ("belt", 0.08)):       # the belt gives way with the body under it
            with self.subTest(name):
                self.assertLess(np.abs(new - model.points)[model.where[name]].max(), most)
        new = model.bent({"Head": turned("x", 30)})
        hat = new[model.where["hat"]]
        np.testing.assert_allclose(np.linalg.norm(hat - hat[0], axis=1), np.linalg.norm(parts["hat"][0] - parts["hat"][0][0], axis=1), atol=0.01)

    def test_something_in_one_hand_does_not_mislead(self):
        places, parts = joints(), figure()
        parts["staff"] = statues.tube((-0.85, 0.5, 0), (-0.85, 1.9, 0), 0.03, 0.03)
        model, made = self.make(parts)
        self.near(model, places, most=0.08, usual=0.035)
        said = made["mesh"]["props"].get("warnings", [""])[0]
        self.assertTrue(not said or said.startswith("the right hand holds something"), said)
        new = model.bent({"RightUpperArm": turned("z", -60)})[model.where["staff"]]
        old = parts["staff"][0]
        np.testing.assert_allclose(np.linalg.norm(new - new[0], axis=1), np.linalg.norm(old - old[0], axis=1), atol=0.02)      # it is not bent

    def test_parts_that_are_moved_mirrored_or_used_twice(self):
        places, parts = joints(), figure()

        def share(model, _):
            names = list(parts)
            for name in names:
                if name.startswith("Right"):        # the right side is the left one in a mirror
                    model["nodes"][names.index(name)].update(mesh=names.index(name.replace("Right", "Left")), scale=[-1, 1, 1])
            model["nodes"].append({"name": "all", "children": list(range(len(names))), "translation": [1, 2, 3], "scale": [2, 2, 2]})
            model["scenes"] = [{"nodes": [len(names)]}]
            model["cameras"] = [{"type": "perspective", "perspective": {"yfov": 1, "znear": 0.1}}]
            model["nodes"].append({"camera": 0})
            model.update(extensionsUsed=["KHR_lights_punctual"], extensions={"KHR_lights_punctual": {"lights": [{"type": "point"}]}})

        model, _ = self.make(parts, share)
        for name in parts:
            old = parts[name.replace("Right", "Left")][0] * ((-1, 1, 1) if name.startswith("Right") else 1)
            np.testing.assert_allclose(model.points[model.where[name]], old * 2 + (1, 2, 3), atol=1e-5)
        model.starts = {name: (start - (1, 2, 3)) / 2 for name, start in model.starts.items()}
        model.points = (model.points - (1, 2, 3)) / 2
        self.near(model, places)
        self.assertFalse({"cameras", "extensions", "extensionsUsed"} & model.json.keys())
        corners = model.points[model.triangles]
        outward = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        here = np.isin(model.triangles[:, 0], model.where["Right thigh"])
        middle = model.points[model.where["Right thigh"]].mean(0)
        self.assertGreater(((corners[here].mean(1) - middle) * outward[here]).sum(1).min(), 0)      # also the mirrored parts show their outside

    def test_parts_that_share_their_points_do_not_make_the_file_larger(self):
        points, corners = statues.joined(figure(around=40).values())

        def split(model, _):        # the same points for 100 parts, as some programs save a model with many materials
            whole = model["meshes"][0]["primitives"][0]
            count = model["accessors"][1]["count"] // 300 * 3
            model["accessors"] = model["accessors"][:1]
            model["meshes"][0]["primitives"] = []
            for number in range(100):
                model["accessors"].append({"bufferView": 1, "byteOffset": number * count * 2, "count": count, "componentType": 5123, "type": "SCALAR"})
                model["meshes"][0]["primitives"].append({**whole, "indices": number + 1})
            model["nodes"][0]["translation"] = [0, 0, 1]

        model, made = self.make({"all": (points, corners)}, split)
        self.assertEqual(len(model.json["meshes"][0]["primitives"]), 100)
        _, whole = self.make({"all": (points, corners)})
        self.assertLess(os.path.getsize(made["mesh"]["path"]), 1.5 * os.path.getsize(whole["mesh"]["path"]))
        np.testing.assert_allclose(model.points[:len(points)], points + (0, 0, 1), atol=1e-6)

    def test_shapes_the_figure_can_take_are_kept(self):
        def smile(model, blob):
            extra = np.zeros((model["accessors"][0]["count"], 3), "<f4")
            extra[:, 2] = 0.01
            model["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": extra.nbytes, "target": 34962})
            model["accessors"].append({"bufferView": len(model["bufferViews"]) - 1, "count": len(extra), "componentType": 5126, "type": "VEC3",
                                       "min": [0, 0, 0], "max": [0, 0, 0.01]})
            model["meshes"][0]["weights"] = [0.5]
            model["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": len(model["accessors"]) - 1}]
            model["nodes"][0]["rotation"] = [0, 1, 0, 0]
            return blob + extra.tobytes()

        model, _ = self.make({"all": statues.joined(figure().values())}, smile)
        mesh = model.json["meshes"][0]
        self.assertEqual(mesh["weights"], [0.5])
        np.testing.assert_allclose(model.values(mesh["primitives"][0]["targets"][0]["POSITION"])[0], (0, 0, -0.01), atol=1e-6)     # it turns with the part

    def test_the_picture_shows_the_joints(self):
        _, made = self.make(figure())
        with Image.open(made["picture"]["path"]) as picture:
            self.assertEqual(made["picture"]["props"], {"width": picture.width, "height": picture.height, "format": "png"})
            self.assertEqual(picture.height, 900)
            pixels = np.asarray(picture.convert("RGB")).astype(int)
        left, right = (np.argwhere(np.abs(pixels - colour).sum(2) < 40) for colour in ((213, 94, 0), (0, 114, 178)))
        side = pixels.shape[1] * 0.65
        self.assertGreater(left[left[:, 1] < side][:, 1].min(), right[:, 1].max())      # seen from the front, its left is on the right
        self.assertLess(right[:, 1].max(), side)        # the view from the left shows only that side
        self.assertGreater((left[:, 1] > side).sum(), 300)
        self.assertGreater(len(left), 3000)

    def test_the_same_figure_gives_the_same_file(self):
        both = [self.make(os.path.join(FIXTURES, "statue.glb"))[1] for _ in range(2)]
        for name in ("mesh", "picture"):
            data = []
            for made in both:
                with open(made[name]["path"], "rb") as f:
                    data.append(f.read())
            self.assertEqual(*data)

    def test_the_file_is_written_by_the_rules(self):
        model, _ = self.make(moved(figure(), np.diag([-2, 2, 2])))
        self.assertNotIn("null", json.dumps(model.json))
        self.assertEqual(model.json["buffers"], [{"byteLength": len(model.blob)}])
        for view in model.json["bufferViews"]:
            self.assertEqual(view["byteOffset"] % 4, 0)
            self.assertLessEqual(view["byteOffset"] + view["byteLength"], len(model.blob))
        for mesh in model.json["meshes"]:
            attributes = mesh["primitives"][0]["attributes"]
            place, values = model.json["accessors"][attributes["POSITION"]], model.values(attributes["POSITION"])
            np.testing.assert_allclose((place["min"], place["max"]), (values.min(0), values.max(0)), atol=1e-6)
            self.assertEqual({model.json["accessors"][attributes[name]]["count"] for name in attributes}, {len(values)})
            self.assertLess(model.values(attributes["JOINTS_0"]).max(), 21)
        self.assertTrue(all("mesh" not in node or node.keys() == {"name", "mesh", "skin"} for node in model.json["nodes"]))

    def test_blender_bends_it_the_same_way(self):
        import bpy
        model, made = self.make(os.path.join(FIXTURES, "statue.glb"))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=made["mesh"]["path"], disable_bone_shape=True)
        bones = next(thing for thing in bpy.data.objects if thing.type == "ARMATURE")
        knee = bones.pose.bones["LeftLowerLeg"]
        knee.rotation_mode, knee.rotation_euler = "XYZ", (np.radians(-70), 0, 0)       # a knee bends around x
        bpy.context.view_layer.update()
        skin = next(thing for thing in bpy.data.objects if thing.type == "MESH").evaluated_get(bpy.context.evaluated_depsgraph_get())
        to_ours = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])      # Blender counts height along z
        seen = np.array([skin.matrix_world @ point.co for point in skin.data.vertices]) @ to_ours.T
        turn = to_ours @ np.array(knee.matrix.to_3x3() @ knee.bone.matrix_local.to_3x3().inverted()) @ to_ours.T
        np.testing.assert_allclose(seen, model.bent({"LeftLowerLeg": turn}), atol=1e-4)
        foot = (model.points[:, 0] > 0) & (model.points[:, 1] < 0.1)
        self.assertLess(seen[foot][:, 2].max(), -0.1)       # the foot went up behind it
        self.assertGreater(seen[foot][:, 1].min(), 0.15)

    def test_many_loose_bits_do_not_take_long(self):
        parts, chance = figure(), np.random.default_rng(1)
        bits = [box(place, place + 0.012) for place in chance.uniform((-0.1, 1.95, -0.1), (0.1, 2.05, 0.1), (400, 3))]       # a cloud above the head
        parts["cloud"] = statues.joined(bits)
        start = time.monotonic()
        model, _ = self.make(parts)
        self.assertLess(time.monotonic() - start, 30)
        self.assertGreater(model.weights[model.where["cloud"]][:, model.names.index("Head")].min(), 0.9)

    def test_what_is_no_standing_figure_is_refused(self):
        parts, legs = figure(), {name: part for name, part in figure().items() if "thigh" in name or "shin" in name or "foot" in name}
        down = figure(joints(arms_down=88, arms=0.8))
        down.update({name: (points - ((0.07, 0, 0) if name.startswith("Left") else (-0.07, 0, 0)), corners) for name, (points, corners) in down.items()
                     if "arm" in name or "hand" in name})
        behind = {f"{name} behind": (points - (0, 0, 0.6), corners) for name, (points, corners) in legs.items()}
        behind["back"] = statues.tube((0, 1, 0), (0, 1, -0.6), 0.14, 0.14)
        table = [box((x, 0, z), (x + 0.1, 1, z + 0.1)) for x in (0, 1.9) for z in (0, 0.9)]
        wide = {f"{name} {n}": (points + (2 * n, 0, 0), corners) for n in range(4) for name, (points, corners) in parts.items()}
        for name, model, code in (
                ("cube", os.path.join(FIXTURES, "cube.obj"), "figure.no-body"), ("arms at its sides", down, "figure.no-arms"),
                ("only legs", legs, "figure.no-body"), ("four legs", {**parts, **behind}, "figure.four-legs"),
                ("table", {"table": statues.joined([box((0, 1, 0), (2, 1.1, 1)), *table])}, "figure.four-legs"),
                ("on a base", {**parts, "base": box((-0.5, -0.1, -0.5), (0.5, 0.01, 0.5))}, "figure.no-legs"),
                ("a row of figures", wide, "figure.not-standing"),
                ("ball", {"ball": statues.tube((0, 0, 0), (0, 0.01, 0), 1, 1, 48)}, "figure.no-body"),
                ("flat", {"flat": (np.zeros((3, 3)), np.array([[0, 1, 2]]))}, "model.nothing-to-draw")):
            with self.subTest(name):
                self.stopped(model, code)

    def test_files_that_do_not_fit_are_refused(self):
        _, made = self.make(figure())
        self.stopped(made["mesh"]["path"], "model.has-bones")
        broken = os.path.join(self.tmp, "broken.glb")
        with open(made["mesh"]["path"], "rb") as f, open(broken, "wb") as g:
            g.write(f.read()[:-5000])
        self.stopped(broken, "model.unreadable")
        self.stopped(figure(), "model.unreadable", lambda model, _: model["nodes"][0].update(mesh=99))
        self.stopped(figure(), "model.unreadable", lambda model, _: [model["nodes"][a].update(children=[b]) for a, b in ((0, 1), (1, 0))] and None)
        self.stopped(figure(), "model.compressed", lambda model, _: model.update(extensionsUsed=["KHR_draco_mesh_compression"]))
        self.stopped(figure(), "model.outside-files", lambda model, _: model.update(images=[{"uri": "../secret.png"}]))
        self.stopped(figure(), "model.nothing-to-draw", lambda model, _: [mesh["primitives"][0].update(mode=0) for mesh in model["meshes"]] and None)
        with mock.patch.object(adapter, "MOST_FACES", 5):
            self.stopped(figure(), "model.too-large")


if __name__ == "__main__":
    unittest.main()
