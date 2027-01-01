"""Tests of the film camera, run inside the tool's own isolated environment.

    .cw/envs/blender/bin/python -I providers/blender/tests/test_animation.py
"""
import base64
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CUBE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "mesh", "cube.obj")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import adapter  # noqa: E402
import glb  # noqa: E402
import movement  # noqa: E402

SIZE = 64
SETTINGS = {"animation": "", "fps": 4.0, "start": 0.0, "seconds": 0.0, "view": "front", "turn": 0.0, "framing": "all",
            "width": SIZE, "height": SIZE, "background": "transparent", "shadow": False}
CORNERS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / 2
FACES = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]


def turned(degrees, axis=1):
    turn = np.zeros(4)
    turn[axis], turn[3] = np.sin(np.radians(degrees) / 2), np.cos(np.radians(degrees) / 2)
    return turn.tolist()


class File:
    """An animated glTF file with a box one unit wide for each node."""

    def __init__(self, *nodes, colours=(), shape=None):
        self.data, self.model = b"", {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "accessors": [], "bufferViews": []}
        points = CORNERS[np.array(FACES)].reshape(-1, 3)
        primitive = {"attributes": {"POSITION": self.rows(points)}}
        if shape is not None:
            primitive["targets"] = [{"POSITION": self.rows(points * shape)}]
        self.model["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": [*colour, 1], "metallicFactor": 0}} for colour in colours or [(0.5, 0.5, 0.5)]]
        self.model["meshes"] = [{"primitives": [{**primitive, "material": number}]} for number in range(len(self.model["materials"]))]
        self.model["nodes"] = [{"mesh": min(number, len(self.model["meshes"]) - 1), **node} for number, node in enumerate(nodes)]

    def rows(self, rows, kind="<f4", **more):
        rows = np.asarray(rows, kind)
        rows = rows.reshape(len(rows), -1)
        self.model["bufferViews"].append({"buffer": 0, "byteOffset": len(self.data), "byteLength": rows.nbytes})
        self.data += rows.tobytes() + b"\0" * (-rows.nbytes % 4)
        self.model["accessors"].append({"bufferView": len(self.model["bufferViews"]) - 1, "componentType": {"<f4": 5126, "<i2": 5122}[kind], "count": len(rows),
                                        "type": ("SCALAR", "VEC2", "VEC3", "VEC4")[rows.shape[1] - 1], "min": rows.min(0).tolist(), "max": rows.max(0).tolist(), **more})
        return len(self.model["accessors"]) - 1

    def move(self, *moves, name=None):
        """Each move names a node, or the address of a value, then a path, the times, the values and how to get from one to the next."""
        clip = {"channels": [], "samplers": [], **({"name": name} if name else {})}
        for node, path, times, values, *way in moves:
            target = {"node": node, "path": path}
            if isinstance(node, str):
                target = {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": node}}}
                self.model["extensionsUsed"] = ["KHR_animation_pointer"]
            clip["channels"].append({"sampler": len(clip["samplers"]), "target": target})
            values = values if isinstance(values, int) else self.rows(values)
            clip["samplers"].append({"input": self.rows(times), "output": values, "interpolation": way[0] if way else "LINEAR"})
        self.model.setdefault("animations", []).append(clip)
        return self

    def save(self, folder, name="model.gltf"):
        path = os.path.join(folder, name)
        data = "data:application/octet-stream;base64," + base64.b64encode(self.data).decode()
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**self.model, "buffers": [{"byteLength": len(self.data), "uri": data}]}, f)
        return path


class AnimationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="{shot} #1 ")       # Blender gives braces and # a meaning of their own
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def film(self, file, **settings):
        """The frames as one block of numbers, and what is said about them."""
        path, out = file if isinstance(file, str) else file.save(self.tmp), tempfile.mkdtemp(dir=self.tmp)
        result = adapter.render_animation(path, {**SETTINGS, **settings}, out)["frames"]
        self.assertEqual(os.listdir(out), ["frames.zip"])       # nothing half-made is left behind
        with zipfile.ZipFile(result["path"]) as archive:
            names = archive.namelist()
            self.assertEqual(names, [f"frame_{number + 1:05d}.png" for number in range(result["props"]["frames"])])
            frames = np.stack([np.array(Image.open(io.BytesIO(archive.read(name))).convert("RGBA")) for name in names]).astype(int)
        self.assertEqual(frames.shape[1:3], (result["props"]["height"], result["props"]["width"]))
        return frames, result["props"]

    def refuse(self, file, code, **settings):
        path, out = file if isinstance(file, str) else file.save(self.tmp), tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaises(adapter.Stop) as caught:
            adapter.render_animation(path, {**SETTINGS, **settings}, out)
        self.assertEqual(caught.exception.code, code, caught.exception)
        self.assertEqual(os.listdir(out), [])
        return f"{caught.exception} {caught.exception.fix}"

    def places(self, frames):
        """The left, right, top and bottom edge of what each frame shows."""
        found = [np.nonzero(frame[..., 3] > 127) for frame in frames]
        return np.array([(columns.min(), columns.max(), rows.min(), rows.max()) for rows, columns in found])

    def slide(self, *more, seconds=2, way=(8, 0, 0), **settings):
        return File({}).move((0, "translation", [0, seconds], [(0, 0, 0), way]), *more, **settings)

    # What moves

    def test_a_box_slides_evenly_through_a_picture_that_holds_all_of_it(self):
        frames, props = self.film(self.slide())
        self.assertEqual(props, {"frames": 8, "width": SIZE, "height": SIZE, "fps": 4.0})
        places = self.places(frames)
        steps = np.diff(places[:, :2].mean(1))
        np.testing.assert_allclose(steps, steps.mean(), atol=0.8)
        self.assertGreater(steps.mean(), 4)
        self.assertGreaterEqual(places[0, 0], 1)
        self.assertLess(places[0, 0], 8)
        self.assertLessEqual(places[:, 1].max(), SIZE - 2)
        self.assertEqual(np.ptp(places[:, 2:], 0).max(), 0)     # the camera stands still

    def test_the_speed_does_not_depend_on_the_frame_rate(self):
        speeds = []
        for fps, count in ((2.0, 4), (6.0, 12)):
            places = self.places(self.film(self.slide(), fps=fps, width=512, height=128)[0])
            self.assertEqual(len(places), count)
            wide = (places[:, 1] - places[:, 0] + 1).mean()
            speeds.append((places[-1, 0] - places[0, 0]) / wide / (count - 1) * fps)        # box widths in a second
        self.assertAlmostEqual(speeds[0], speeds[1], delta=0.1)
        self.assertGreater(speeds[0], 3)

    def test_values_between_the_keys_follow_the_rules_of_gltf(self):
        times, keys = np.linspace(-1, 6, 57), np.array([0.0, 1.0, 1.5, 4.0])
        cubic = np.poly1d([0.3, -1, 0.5, 2])
        rows = np.stack([cubic.deriv()(keys), cubic(keys), cubic.deriv()(keys)], 1).reshape(-1, 1)
        inside = times.clip(0, 4)
        np.testing.assert_allclose(movement._at(times, keys, rows, "CUBICSPLINE", False)[:, 0], cubic(inside), atol=1e-9)
        np.testing.assert_allclose(movement._at(times, keys, keys[:, None] * (2, -1), "LINEAR", False), inside[:, None] * (2, -1), atol=1e-9)
        # A key that a rounded time misses by a hair counts as reached.
        self.assertEqual(movement._at(np.array([0.99, 0.99999, 1.0, 1.49, 9]), keys, np.arange(4.0)[:, None], "STEP", False).ravel().tolist(), [0, 1, 1, 1, 3])
        # A turn goes the shorter way at an even speed, also if the file gives the other sign of the same turn.
        for sign in (1, -1):
            turns = movement._at(np.linspace(0, 1, 11), np.array([0.0, 1.0]), np.array([turned(0), np.multiply(turned(170), sign)]), "LINEAR", True)
            np.testing.assert_allclose(np.degrees(2 * np.arctan(turns[:, 1] / turns[:, 3])), np.linspace(0, 170, 11), atol=1e-9)
        # A turn on a curve stays a turn.
        rows = np.array([[0] * 4, turned(0), [0, 2, 0, 1], [0, -1, 0, 1], turned(120), [0] * 4])
        turns = movement._at(np.linspace(0, 1, 11), np.array([0.0, 1.0]), rows, "CUBICSPLINE", True)
        np.testing.assert_allclose(np.linalg.norm(turns, axis=1), 1, atol=1e-9)
        # Several weights belong to one key.
        np.testing.assert_allclose(movement._at(np.array([0.5]), keys[:2], np.array([[0.0], [2], [1], [6]]), "LINEAR", False), [[0.5, 4]])

    def test_a_turn_given_by_two_keys_stays_even(self):
        """Blender alone is up to four degrees off."""
        file = File({"scale": [4, 1, 1]}).move((0, "rotation", [0, 2], [turned(0, 2), turned(170, 2)]))
        path = os.path.join(self.tmp, "moments.glb")
        adapter._load_blender()
        film = movement.plan(file.save(self.tmp), SETTINGS, path, 100)
        self.assertEqual(film.times.tolist(), np.arange(0, 2, 0.25).tolist())
        adapter.bpy.ops.wm.read_factory_settings(use_empty=True)
        adapter._open(path, "auto")
        for number, time in enumerate(film.times):
            adapter.bpy.context.scene.frame_set(number)
            (_, points), = adapter._surfaces()
            across, up = abs(np.cos(np.radians(85 * time))), np.sin(np.radians(85 * time))
            np.testing.assert_allclose(points[:, [0, 2]].max(0), (2 * across + 0.5 * up, 2 * up + 0.5 * across), atol=1e-5)

    def test_shapes_may_go_beyond_their_full_strength(self):
        file = File({}, shape=(0, 1, 0)).move((0, "weights", [0, 1], [[0], [4]]))
        places = self.places(self.film(file, fps=5.0)[0])
        heights = (places[:, 3] - places[:, 2] + 1) / (places[0, 1] - places[0, 0] + 1)
        np.testing.assert_allclose(heights, 1 + 0.8 * np.arange(5), atol=0.35)

    def test_a_colour_can_change_as_well(self):
        file = File({}).move(("/materials/0/pbrMetallicRoughness/baseColorFactor", None, [0, 1], [(1, 0, 0, 1), (0, 0, 1, 1)]))
        frames, _ = self.film(file, fps=3.0)
        red, _, blue, _ = frames[:, SIZE // 2, SIZE // 2].T
        self.assertTrue((np.diff(red) < -20).all() and (np.diff(blue) > 20).all(), (red, blue))

    # Which animation

    def test_animations_are_found_by_name_and_number(self):
        file = File({}).move((0, "translation", [0, 1], [(0, 0, 0), (3, 0, 0)]), name="Walk")
        file.move((0, "translation", [0, 2], [(0, 0, 0), (0, 3, 0)]), name="Jump").move((0, "translation", [0, 3], [(0, 0, 0), (0, 0, 3)]))
        model = movement.Movement(file.save(self.tmp))
        self.assertEqual(model.names(), ["Walk", "Jump", "3"])
        self.assertEqual([model.choose(name) for name in ("Walk", "jump", "2", "3", "4", "0", "run")], [[0], [1], [1], [2], [], [], []])
        frames, props = self.film(file, fps=2.0)
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(props["warnings"]), 1)
        for word in ("Walk", "Jump", "3"):
            self.assertIn(word, props["warnings"][0])
        frames, props = self.film(file, fps=2.0, animation=" jump ")
        self.assertNotIn("warnings", props)
        places = self.places(frames)
        self.assertEqual(len(places), 4)
        self.assertLess(places[-1, 3], places[0, 2])            # it rises
        said = self.refuse(file, "animation.unknown", animation="Run")
        self.assertIn("Walk, Jump, 3", said)

    def test_animations_of_different_parts_play_together(self):
        file = File({}, {"translation": [0, 5, 0]}, colours=[(1, 0, 0), (0, 0, 1)])
        file.move((0, "translation", [0, 1], [(0, 0, 0), (4, 0, 0)]), name="Low").move((1, "translation", [0, 2], [(0, 5, 0), (4, 5, 0)]), name="High")
        frames, props = self.film(file, fps=2.0)
        self.assertNotIn("warnings", props)
        red, blue = (np.array([np.nonzero((frame[..., 3] > 127) & (frame[..., one] > frame[..., 2 - one] + 40))[1].mean() for frame in frames])
                     for one in (0, 2))
        self.assertEqual(len(frames), 4)
        np.testing.assert_allclose(red - red[0], np.array([0, 2, 4, 4]) * (blue[-1] - blue[0]) / 3, atol=1.5)      # the shorter one waits at its end
        only, props = self.film(file, fps=2.0, animation="Low")
        self.assertEqual((len(only), "warnings" in props), (2, False))

    # Which part of it

    def test_start_and_length_choose_a_part(self):
        whole = movement.plan(self.slide().save(self.tmp), {**SETTINGS, "fps": 10.0}, os.path.join(self.tmp, "a.glb"), 100)
        part = movement.plan(self.slide().save(self.tmp), {**SETTINGS, "fps": 10.0, "start": 0.5, "seconds": 1.0}, os.path.join(self.tmp, "b.glb"), 100)
        np.testing.assert_allclose(part.times, whole.times[5:15])
        self.assertFalse(part.rounds.any())
        rest = movement.plan(self.slide().save(self.tmp), {**SETTINGS, "fps": 10.0, "start": 1.95}, os.path.join(self.tmp, "c.glb"), 100)
        self.assertEqual(rest.times.tolist(), [1.95])           # there is always a frame

    def test_a_longer_film_starts_the_animation_again(self):
        frames, props = self.film(self.slide(seconds=1), seconds=2.25)
        self.assertEqual(props["frames"], 9)
        np.testing.assert_array_equal(frames[:4], frames[4:8])
        np.testing.assert_array_equal(frames[0], frames[8])
        self.assertTrue((frames[0] != frames[1]).any())

    def test_it_starts_again_right_on_time(self):
        """A file holds its times with few digits. 0.1 becomes a little more there and 0.7 a little less."""
        for length, fps in ((0.1, 30.0), (0.7, 30.0), (1 / 3, 60.0), (2.0, 24.0)):
            with self.subTest(length):
                own, path = round(length * fps), os.path.join(self.tmp, "moments.glb")
                film = movement.plan(self.slide(seconds=length).save(self.tmp), {**SETTINGS, "fps": fps, "seconds": 200 / fps}, path, 200)
                self.assertEqual(film.rounds.tolist(), (np.arange(200) // own).tolist())
                np.testing.assert_allclose(film.times, np.arange(200) % own / fps, atol=1e-5)
                model = glb.Model(path)
                sampler, = model.json["animations"][0]["samplers"]
                np.testing.assert_allclose(model.values(sampler["output"])[:, 0], np.arange(200) % own / own * 8, atol=1e-3)
        places = self.places(self.film(self.slide(seconds=0.1), fps=30.0, seconds=0.4)[0])
        self.assertEqual(places.tolist(), places[:3].tolist() * 4)
        self.assertGreater(places[2, 0], places[0, 0] + 10)

    def test_what_is_too_much_or_too_late_is_refused(self):
        self.assertIn("2 seconds", self.refuse(self.slide(), "animation.too-short", start=2.0))
        self.assertIn(str(adapter.MOST_FRAMES), self.refuse(self.slide(), "animation.too-long", seconds=600.0, fps=60.0))

    # The camera

    def test_each_view_and_a_turn_around(self):
        # A small box beside a large one shows from where the camera looks.
        file = File({"scale": [2, 2, 2]}, {"translation": [0, 0, 1.5]}, colours=[(0.5, 0.5, 0.5), (1, 0, 0)])
        file.move((0, "translation", [0, 1], [(0, 0, 0), (0, 0, 0)]))

        def side(spots):
            return int(np.sign(round(spots.mean() / SIZE * 2 - 1, 1)))

        def red(frames):
            spots = [np.nonzero((frame[..., 3] > 127) & (frame[..., 0] > frame[..., 2] + 60)) for frame in frames]
            return [(side(columns), side(rows)) if len(rows) else None for rows, columns in spots]

        for view, place in (("front", (0, 0)), ("back", None), ("left", (1, 0)), ("right", (-1, 0)), ("top", (0, 1))):
            with self.subTest(view=view):
                self.assertEqual(red(self.film(file, fps=1.0, view=view)[0]), [place])
        frames, _ = self.film(file, turn=360.0)
        self.assertEqual(red(frames), [(0, 0), (1, 0), None, (-1, 0)])
        back, _ = self.film(file, turn=-360.0)
        self.assertEqual(red(back), [(0, 0), (-1, 0), None, (1, 0)])
        for places in (self.places(frames), self.places(self.film(file, turn=360.0, view="three-quarter", fps=8.0)[0])):
            self.assertTrue((places[:, [0, 2]] >= 1).all() and (places[:, [1, 3]] <= SIZE - 2).all())

    def test_the_picture_can_hold_the_start_the_end_or_follow(self):
        films = {name: self.film(self.slide(), framing=name, fps=2.0)[0] for name in ("all", "start", "end", "follow")}
        wide = {name: self.places(films[name]) for name in ("all", "follow")}
        sizes = {name: places[:, 1] - places[:, 0] for name, places in wide.items()}
        self.assertLess(sizes["all"].max(), SIZE / 6)
        self.assertGreater(sizes["follow"].min(), SIZE * 0.6)
        self.assertLessEqual(np.ptp(wide["follow"], 0).max(), 1)
        shown = {name: [(frame[..., 3] > 127).mean() for frame in films[name]] for name in ("start", "end")}
        self.assertGreater(shown["start"][0], 0.4)
        self.assertEqual(shown["start"][-1], 0)
        self.assertEqual(shown["end"][0], 0)
        self.assertGreater(shown["end"][-1], 0.4)

    def test_a_large_model_is_followed_as_well(self):
        file = File({"scale": [50, 50, 50]}).move((0, "translation", [0, 2], [(0, 0, 0), (400, 0, 300)]))
        places = self.places(self.film(file, framing="follow", fps=2.0)[0])
        self.assertLessEqual(np.ptp(places, 0).max(), 1)
        self.assertGreater((places[:, 1] - places[:, 0]).min(), SIZE * 0.6)

    def test_a_camera_that_follows_does_not_shake(self):
        time = np.arange(48) / 24
        steps = np.c_[time * 3, time * 0]
        shaking = steps + 0.2 * np.c_[np.sin(time * 25), np.cos(time * 25)]
        calm = movement.calm(shaking, time * 0, 12)
        self.assertLess(np.abs(calm - steps).max(), 0.08)
        np.testing.assert_allclose(movement.calm(steps, time * 0, 12), steps, atol=1e-9)        # and it is not late, also at both ends
        again = movement.calm(np.concatenate([steps, steps, steps[:1]]), np.repeat([0, 1, 2], [48, 48, 1]), 12)
        np.testing.assert_allclose(again, np.concatenate([steps, steps, steps[:1]]), atol=1e-9)

    def test_what_grows_out_of_nothing_is_still_framed(self):
        file = File({}).move((0, "scale", [0, 1], [(0, 0, 0), (1, 1, 1)]))
        for framing in ("all", "start", "end", "follow"):
            with self.subTest(framing=framing):
                frames, _ = self.film(file, framing=framing)
                self.assertFalse(frames[0, ..., 3].any())
                left, right, top, bottom = self.places(frames[-1:])[0]
                self.assertGreater(right - left, SIZE / 2)
                self.assertTrue(min(left, top) >= 1 and max(right, bottom) <= SIZE - 2)
        back = File({}).move((0, "scale", [0, 1], [(1, 1, 1), (0, 0, 0)], "STEP"))
        self.assertGreater(self.film(back)[0][0, ..., 3].mean(), 80)

    def test_the_ground_lies_below_all_of_the_movement(self):
        file = File({}).move((0, "translation", [0, 1], [(0, 3, 0), (0, 0, 0)]))
        frames, _ = self.film(file, shadow=True, view="three-quarter", background="#ffffff", fps=6.0)
        self.assertTrue((frames[..., 3] == 255).all())
        dark = [(frame[SIZE // 2:, :, :3].min(2) < 215).mean() for frame in frames]
        self.assertGreater(dark[-1], dark[0])
        plain, _ = self.film(file, view="three-quarter", background="#ffffff", fps=6.0)
        self.assertEqual(plain[0, -4:].min(), 255)

    def test_no_dots_in_the_corners(self):
        frames, _ = self.film(self.slide(), shadow=True, framing="follow", view="left", width=200, height=200, fps=0.5)
        corners, beside = (frames[:, [at, at, -1 - at, -1 - at], [at, -1 - at, at, -1 - at], 3] for at in (0, 2))
        self.assertLess(np.abs(corners - beside).max(), 16)

    # What cannot be filmed

    def test_models_without_movement_are_refused(self):
        self.assertIn("glb", self.refuse(CUBE, "animation.missing"))
        self.assertIn("3d.render.still", self.refuse(File({}), "animation.missing"))
        self.refuse(File({}).move((0, "translation", [0], [(1, 0, 0)])), "animation.missing")
        self.refuse(File({}).move((0, "scale", [0, 1], [(0, 0, 0), (0, 0, 0)])), "model.unreadable")

    def test_damaged_files_are_refused(self):
        self.refuse(self.slide((0, "scale", [0, 1], [(1, 1, 1)])), "model.unreadable")
        self.refuse(self.slide((0, "scale", [0, np.nan], [(1, 1, 1), (2, 2, 2)])), "model.unreadable")
        self.refuse(self.slide((0, "scale", [1, 0], [(1, 1, 1), (2, 2, 2)])), "model.unreadable")
        for values in ((1, 1, 1), (np.inf, 2, 2)), [(1, 1, 1)] * 3:
            self.assertIn("the values of an animation", self.refuse(self.slide((0, "scale", [0, 1], values)), "model.unreadable"))
        self.refuse(self.slide((0, "scale", [0, 1], 99)), "model.unreadable")
        broken = os.path.join(self.tmp, "broken.glb")
        with open(broken, "wb") as f:
            f.write(b"glTF\2\0\0\0")
        self.refuse(broken, "model.unreadable")
        apart = self.slide()
        apart.model["images"] = [{"uri": "/etc/hostname"}]
        self.refuse(apart, "model.missing-files")

    def test_packed_files(self):
        """Draco packs only the surfaces, and some builds of Blender open them. Meshopt packs the movement as well."""
        self.refuse(self.packed("EXT_meshopt_compression"), "model.compressed")
        path = os.path.join(self.tmp, "moments.glb")
        movement.plan(self.packed("KHR_draco_mesh_compression").save(self.tmp), SETTINGS, path, 100)
        with open(path, "rb") as f:
            data = f.read()
        text = int.from_bytes(data[12:16], "little")
        model = json.loads(data[20:20 + text])
        view = model["bufferViews"][model["meshes"][0]["primitives"][0]["extensions"]["KHR_draco_mesh_compression"]["bufferView"]]
        self.assertEqual(data[28 + text + view["byteOffset"]:][:view["byteLength"]], b"packed corners!!")

    def packed(self, name):
        file = self.slide()
        file.model["bufferViews"].append({"buffer": 0, "byteOffset": len(file.data), "byteLength": 16})
        file.data += b"packed corners!!"
        file.model["meshes"][0]["primitives"][0]["extensions"] = {name: {"bufferView": len(file.model["bufferViews"]) - 1, "attributes": {"POSITION": 0}}}
        file.model["extensionsUsed"] = [name]
        return file

    def test_small_whole_numbers_hold_turns_as_well(self):
        file = File({"scale": [4, 1, 1]})
        turns = file.rows(np.round(np.array([turned(0, 2), turned(90, 2)]) * 32767), "<i2", normalized=True)
        places = self.places(self.film(file.move((0, "rotation", [0, 1], turns)), fps=10.0)[0])
        self.assertGreater(places[0, 1] - places[0, 0], 3 * (places[0, 3] - places[0, 2]))
        self.assertLess(places[-1, 1] - places[-1, 0], places[-1, 3] - places[-1, 2])

    def test_a_model_that_nobody_can_see_is_refused(self):
        file = self.slide()
        file.model["materials"][0].update(alphaMode="BLEND", pbrMetallicRoughness={"baseColorFactor": [1, 1, 1, 0]})
        self.refuse(file, "model.nothing-visible")

    def test_a_failure_keeps_the_film_from_before(self):
        out = tempfile.mkdtemp(dir=self.tmp)
        before = os.path.join(out, "frames.zip")
        with open(before, "w") as f:
            f.write("before")
        with self.assertRaises(adapter.Stop):
            adapter.render_animation(File({}).save(self.tmp), SETTINGS, out)
        with open(before) as f:
            self.assertEqual((os.listdir(out), f.read()), (["frames.zip"], "before"))

    def test_the_same_model_gives_the_same_film(self):
        first, second = (self.film(self.slide(), turn=90.0, shadow=True, background="#336699")[0] for _ in range(2))
        np.testing.assert_array_equal(first, second)

    def test_the_rest_of_the_file_stays(self):
        file = self.slide(name="Go")
        file.model["materials"][0]["name"] = "Paint"
        file.model["nodes"][0]["extras"] = {"bufferView": 7}
        path = os.path.join(self.tmp, "moments.glb")
        movement.plan(file.save(self.tmp), SETTINGS, path, 100)
        model = glb.Model(path)
        self.assertEqual(model.json["nodes"], file.model["nodes"])
        self.assertEqual(model.json["materials"], file.model["materials"])
        np.testing.assert_allclose(model.values(0), CORNERS[np.array(FACES)].reshape(-1, 3))
        self.assertEqual(len(model.json["animations"]), 1)


if __name__ == "__main__":
    unittest.main()
