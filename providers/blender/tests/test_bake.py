"""Baking models into texture maps. The helpers for making and reading models are those of test_adapter.py.

    .cw/envs/blender/bin/python -I providers/blender/tests/test_bake.py
"""
import base64
import collections
import contextlib
import functools
import io
import itertools
import json
import os
import re
import struct
import sys
import tempfile
import unittest
import warnings
import weakref
import zipfile
import zlib
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_adapter  # noqa: E402
from test_adapter import CUBE, PACKED, SIDES, adapter, box, plate, png, read_glb  # noqa: E402


def crate(low, high):
    """The triangles of a box, facing outwards."""
    points = box(low, high)
    return [points[list(t)] for a, b, c, d in SIDES for t in ((a, b, c), (a, c, d))]


def open_sky(high, away, left, right, reach):
    """The share of light that reaches a point at this distance from the foot of a wall (Howell's catalog, B-4).

    Each spot of the wall counts as open by its distance, all of it at the reach. No spot may lie beyond."""
    away = np.maximum(away, 1e-9)
    far = np.hypot(high, away)
    hard = sum(np.arctan(c / away) - away / far * np.arctan(c / far) for c in (left, right)) / (2 * np.pi)
    return 1 - hard + sum(away * (np.arcsinh(c / away) - np.arcsinh(c / far)) for c in (left, right)) / (np.pi * reach)


def ball():
    """The corners of a coarse smooth ball without its poles: points, normals and places in a layout.

    The places count from the bottom left. The layout of the second half is that of the first one mirrored, and meets it
    where the halves meet."""
    up, round_it = np.meshgrid(np.linspace(-1.1, 1.1, 7), np.linspace(0, np.pi, 7), indexing="ij")
    grid = np.arange(49).reshape(7, 7)
    a, b, c, d = (part.ravel() for part in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]))
    corners, halves = np.concatenate((np.c_[a, b, c], np.c_[a, c, d])), []
    for turn, across in ((0, round_it / np.pi), (np.pi, 1 - round_it / np.pi)):
        way = np.cos(up) * np.cos(round_it + turn), np.sin(up), -np.cos(up) * np.sin(round_it + turn)
        # turned, so that it runs along no side of the picture
        places = np.stack((across, 0.5 + up / np.pi), -1) @ [[0.8, 0.6], [-0.6, 0.8]]
        halves.append((np.stack(way, -1).round(12).reshape(-1, 3)[corners], places.reshape(-1, 2)[corners]))
    points, places = (np.concatenate(rows) for rows in zip(*halves))
    return points, points, places


def globe():
    """The corners of a sphere made from a grid of 8 by 12, whose rows at the poles hold triangles without a surface."""
    down, round_it = np.meshgrid(np.linspace(0, np.pi, 9), np.linspace(0, 2 * np.pi, 13), indexing="ij")
    points = np.stack((np.sin(down) * np.cos(round_it), np.cos(down), -np.sin(down) * np.sin(round_it)), -1)
    points = points.round(12).reshape(-1, 3)
    places = np.stack((round_it / (2 * np.pi), 1 - down / np.pi), -1).reshape(-1, 2)
    grid = np.arange(9 * 13).reshape(9, 13)
    a, b, c, d = (part.ravel() for part in (grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:], grid[:-1, :-1]))
    corners = np.concatenate((np.c_[a, b, c], np.c_[a, c, d]))
    return points[corners], points[corners], places[corners]


def numpy_frames(points, normals, places):
    """MikkTSpace, the standard for the frames of a normal map, one corner after the other: tangents and signs.

    A tangent is where the first number of the layout grows. Corners with the same point, normal and place share the
    average of theirs, by the angle that each has there, if their triangles lie the same way round in the layout and
    meet in a side, directly or through others."""
    def across(row, normal):
        row = row - normal * (normal @ row)
        return row / np.linalg.norm(row)
    corners, share, at = [(n, k) for n in range(len(points)) for k in range(3)], {}, {}
    sides = places[:, 1:] - places[:, :1]
    signs = np.sign(np.linalg.det(sides))
    key = {(n, k): (*points[n, k], *normals[n, k], *places[n, k]) for n, k in corners}
    after, before = ({(n, k): key[n, (k + step) % 3] for n, k in corners} for step in (1, 2))
    for n, k in corners:
        at.setdefault(key[n, k], []).append((n, k))
        grows = np.linalg.solve(sides[n], points[n, 1:] - points[n, 0])[0]
        one, two = (across(points[n, (k + step) % 3] - points[n, k], normals[n, k]) for step in (1, 2))
        share[n, k] = across(grows, normals[n, k]) * np.arccos(np.clip(one @ two, -1, 1))
    tangents = np.empty_like(points)
    for corner in corners:
        ring, waiting = {corner}, [corner]
        while waiting:
            last = waiting.pop()
            met = {other for other in at[key[last]] if signs[other[0]] == signs[last[0]]
                   and (after[other] == before[last] or before[other] == after[last])} - ring
            ring, waiting = ring | met, waiting + list(met)
        total = sum(share[other] for other in ring)
        tangents[corner] = total / np.linalg.norm(total)
    return tangents, np.repeat(signs[:, None], 3, 1)


def blender_frames(points, normals, places):
    """The same from Blender's own code, which reckons with fewer digits."""
    import bake
    import unwrap
    mesh = bake._loose("judge", points)
    unwrap._write(mesh.uv_layers.new(name="judge").uv, "vector", places)
    unwrap._write(mesh.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER").data, "vector", normals)
    mesh.calc_tangents(uvmap="judge")
    tangents = unwrap._read(mesh.loops, "tangent", np.float32, 3).reshape(-1, 3, 3).astype(float)
    signs = unwrap._read(mesh.loops, "bitangent_sign", np.float32).reshape(-1, 3)
    bake.bpy.data.meshes.remove(mesh)
    return tangents, signs


def laps(flat):
    """The pairs of these triangles that lie on each other and the area they share: each pair is clipped by itself."""
    def area(spots):
        return sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(spots, spots[1:] + spots[:1])) / 2
    flat, found = [[tuple(spot) for spot in triangle] for triangle in np.asarray(flat, float).tolist()], {}
    turned = {n: spots if area(spots) > 0 else spots[::-1] for n, spots in enumerate(flat) if area(spots)}
    for (one, left), (two, other) in itertools.combinations(turned.items(), 2):
        for a, b in zip(other, other[1:] + other[:1]):          # keep what lies to the left of each side
            inside = [(b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) for x, y in left]
            kept = []
            for p, q, now, then in zip(left, left[1:] + left[:1], inside, inside[1:] + inside[:1]):
                kept += [p] if now >= 0 else []
                if now * then < 0:
                    kept.append(tuple(np.add(p, np.subtract(q, p) * now / (now - then)).tolist()))
            left = kept
        if area(left) > 0:
            found[one, two] = area(left)
    return found


def bent_square(seed):
    """The corners of a bent smooth square: three triangles, and on its diagonal one without room in the layout."""
    spots = np.array([(0, 0), (1, 1), (0, 1), (1, 0), (0.5, 0.5)])
    points = np.c_[spots, np.random.default_rng(seed).uniform(-1, 1, 5)]
    corners = np.array([(0, 1, 2), (0, 3, 4), (3, 1, 4), (0, 4, 1)])
    a, b, c = points[corners].transpose(1, 0, 2)
    normals = np.zeros_like(points)
    np.add.at(normals, corners, np.cross(b - a, c - a)[:, None])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return points[corners], normals[corners], spots[corners]


def one_long(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def ribbon(line, wide=0.1, closed=False):
    """The triangles of a flat strip that faces up and runs along this line, or round it: two for each stretch."""
    line = np.array(line, float)
    ways = one_long(np.diff(line, axis=0, append=line[:1]))[:len(line) - (not closed)]
    sides = np.c_[ways[:, 1], -ways[:, 0]]
    at = (sides + np.roll(sides, 1, 0)) if closed else (np.r_[sides, sides[-1:]] + np.r_[sides[:1], sides])
    at = at / (at ** 2).sum(1)[:, None] * 2 * wide          # where the edges of both stretches meet
    low, high = np.insert(line, 1, 0, 1), np.insert(line + at, 1, 0, 1)
    here = np.arange(len(ways))
    then = (here + 1) % len(line)
    return np.concatenate((np.stack((low[here], high[then], high[here]), 1),
                           np.stack((low[here], low[then], high[then]), 1)))


# Strips of a building, and how many parts each has to be cut into: the corner of a cornice, a window frame, a round rim
# and one of 16 straight sides, an edge that goes round a window and on beside it, and a pipe with several bends.
ROUND = np.c_[np.cos(np.arange(64) * np.pi / 32), np.sin(np.arange(64) * np.pi / 32)]
STRIPS = {"an L": (ribbon([(0, 8), (0, 0), (8, 0)]), 2),
          "a frame": (ribbon([(0, 0), (0, 5), (8, 5), (8, 0)], closed=True), 4),
          "a rim": (ribbon(ROUND * 4, closed=True), 8),
          "sixteen sides": (ribbon(ROUND[::4] * 4, closed=True), 16),
          "a hat": (ribbon([(0, 0), (3, 0), (3, 3), (6, 3), (6, 0), (9, 0)]), 5),
          "several bends": (ribbon([(0, 0), (4, 0), (4, 2.4), (7.2, 2.4), (7.2, 6.4), (2.4, 6.4), (2.4, 9.6)]), 6)}


def coded(*way):
    """A direction as the three bytes of a normal map."""
    return np.floor((one_long(np.array(way, float)) + 1) / 2 * 255 + 0.501).astype(np.uint8)


def waves(size=256):
    """A normal map of round waves, up to 31 degrees steep, whose edges fit each other."""
    right, down = np.meshgrid(*[(np.arange(size) + 0.5) / size] * 2)
    slopes = np.zeros((2, size, size))
    for across, up, high, start in ((3, 1, 0.5, 0.3), (1, -4, 0.4, 1.1), (5, 5, 0.3, 2)):
        wave = high * np.cos(2 * np.pi * (across * right + up * (1 - down)) + start)
        slopes += np.array([across, up])[:, None, None] * wave
    slopes *= 0.6 / np.linalg.norm(slopes, axis=0).max()
    return np.rint((one_long(np.stack((*-slopes, np.ones_like(right)), -1)) + 1) / 2 * 255).astype(np.uint8)


def looked_up(picture, places):
    """The numbers from 0 to 1 of a picture that repeats, at places from the top left, mixed from the four around."""
    near = places * picture.shape[1::-1] - 0.5
    first, found = np.floor(near).astype(int), 0
    for step in itertools.product((0, 1), repeat=2):
        column, row = ((first + step) % picture.shape[1::-1]).T
        found = found + picture[row, column] / 255 * (1 - abs(first + step - near)).prod(1)[:, None]
    return found


def leaning(numbers, shares, normals, tangents, signs, turn=np.eye(3)):
    """Where the bumps point that a normal map holds as numbers from 0 to 1, as three.js reckons it, in space.

    shares tells how near each place is to the three corners of its triangle, whose normals, tangents and signs follow,
    as they are in the file. turn is the 3 by 3 of the node."""
    normals, tangents = one_long(normals @ np.linalg.inv(turn)), one_long(tangents @ turn.T)
    # three.js forgets the mirror here, which is why a mirrored mesh gets no tangents
    sides = one_long(np.cross(normals, tangents)) * signs[:, :, None] * np.sign(np.linalg.det(turn))
    frame = [one_long((rows * shares[:, :, None]).sum(1)) for rows in (tangents, sides, normals)]
    return one_long(sum(way * share[:, None] for way, share in zip(frame, (numbers * 2 - 1).T)))


def middles(corners, size, middle=(0.5, 0.5)):
    """The pixels whose middle lies on this triangle: row, column, and how near each is to the three corners.

    The corners are places from the top left, in pixels. Another middle can be given."""
    # only the pixels of its box: all others lie outside, and to try them takes most of the time
    left, top = (np.floor(corners.min(0)) - 1).clip(0, size).astype(int)
    right, bottom = (np.ceil(corners.max(0)) + 1).clip(0, size).astype(int)
    row, column = (grid.ravel() for grid in np.mgrid[top:bottom, left:right])
    spots = np.c_[column + middle[0], row + middle[1], np.ones(len(row))]
    shares = spots @ np.linalg.inv(np.c_[corners, np.ones(3)])
    inside = shares.min(1) > 1e-6
    return row[inside], column[inside], shares[inside]


def degrees(one, two):
    """The angle between directions of the length one."""
    return np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(one - two, axis=-1) / 2, 0, 1)))


def shaded(test):
    """For a test that looks at the fresh shade, or at how Blender draws a model that has nothing else to draw.

    All others are baked without a shade, since it takes most of the time."""
    @functools.wraps(test)
    def run(self, *more, **named):
        with mock.patch.dict(self.QUICK, occlusion="bake"):
            return test(self, *more, **named)
    return run


class BakeTests(test_adapter.UnwrapTests):
    """Only the helpers of the tests above are used again."""

    QUICK = {"size": 128, "layout": "auto", "gap": 2, "occlusion": "none", "quality": "draft", "reach": 1,
             "near": 0.0001, "materials": "keep"}
    ONE_SPOT = {"TEXCOORD_0": np.zeros((6, 2))}         # a plate whose corners all use one place of a picture
    NARROW = [(0, 0, 0), (1, 0, 0), (0.5, 1e-3, 0)]     # a real triangle, lower than a pixel in every map of 128
    BAKED = {}          # what once has baked, by name

    def setUp(self):
        super().setUp()
        adapter._load_blender()
        import unwrap
        # This grid takes 45 ms for each new layout, also for two triangles. The tests of the unwrap keep its real size.
        fewer = mock.patch.object(unwrap, "CELLS", 40_000)
        fewer.start()
        self.addCleanup(fewer.stop)

    def core(self, **values):
        return {"pbrMetallicRoughness": values}

    def scene(self, *parts, name="scene.gltf", nodes=None, scenes=None, opens=0, **more):
        """One mesh for each part: (triangles, material or None, other lists by attribute)."""
        lists, primitives, materials = {}, [], []
        for n, (triangles, material, *own) in enumerate(parts):
            rows = {"POSITION": np.reshape(triangles, (-1, 3)), **(own[0] if own else {})}
            for key, values in rows.items():
                lists[f"{key}{n}"] = self.packed(values, "u1" if key == "JOINTS_0" else "<f4")
            primitives.append({"attributes": {key: f"{key}{n}" for key in rows},
                               **({} if material is None else {"material": len(materials)})})
            materials += [] if material is None else [material]
        with open(self.assemble(name, lists, primitives, materials=materials, **more), encoding="utf-8") as f:
            model = json.load(f)
        model["meshes"] = [{"primitives": [primitive]} for primitive in model["meshes"][0]["primitives"]]
        model["nodes"] = nodes or [{"mesh": n} for n in range(len(parts))]
        model["scenes"], model["scene"] = scenes or [{"nodes": list(range(len(model["nodes"])))}], opens
        return self.save(name, json.dumps(model))

    def inside(self, picture):
        """The texture lists of a file that holds this one PNG."""
        return {"images": [{"uri": "data:image/png;base64," + base64.b64encode(picture).decode()}],
                "textures": [{"source": 0}]}

    def bake(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        result = adapter.invoke({"capability": "3d.texture.bake@1", "inputs": {"mesh": {"path": path}},
                                 "settings": {**self.QUICK, **settings}, "output_dir": out})["outputs"]
        self.assertEqual(sorted(os.listdir(out)), ["maps.zip", "model.glb"])
        return result

    def maps(self, result):
        with zipfile.ZipFile(result["maps"]["path"]) as archive:
            return {name[:-4]: np.array(Image.open(io.BytesIO(archive.read(name)))).astype(int)
                    for name in archive.namelist()}

    def only(self, maps, *names):
        """The values that occur in these maps."""
        return [np.unique(maps[name]).tolist() for name in names]

    def marked(self, value):
        """Put this value where the empty area begins, which is else filled so that nobody sees where that is."""
        adapter._load_blender()
        import bake

        def fill(rows, there, how="plain"):
            rows[~there] = value
            return rows
        return mock.patch.object(bake, "fill", fill)

    def once(self, name, make, **settings):
        """The maps, pixels and reply of a model that several tests look at. Only the first of them bakes it."""
        if name not in self.BAKED:
            result = self.bake(make(), **settings)
            self.BAKED[name] = SimpleNamespace(maps=self.maps(result), seen=self.texels(result),
                                               props=result["mesh"]["props"])
        return self.BAKED[name]

    def texels(self, result):
        """Each pixel whose middle lies on the surface: its place in the file, where it faces, row, column and mesh."""
        (model, values), found, size = read_glb(result["mesh"]["path"]), [], result["mesh"]["props"]["size"]
        for number, mesh in enumerate(model["meshes"]):
            for part in mesh["primitives"]:
                order = values(part["indices"]).ravel()
                points = values(part["attributes"]["POSITION"])[order].reshape(-1, 3, 3)
                spots = values(part["attributes"]["TEXCOORD_0"])[order].reshape(-1, 3, 2) * size
                for p, s in zip(points, spots):
                    y, x, shares = middles(s, size)
                    facing = one_long(np.cross(p[1] - p[0], p[2] - p[0]))
                    found.append(np.c_[shares @ p, np.tile(facing, (len(x), 1)), y, x, np.full(len(x), number)])
        rows = np.concatenate(found)
        return SimpleNamespace(point=rows[:, :3], facing=rows[:, 3:6], row=rows[:, 6].astype(int),
                               column=rows[:, 7].astype(int), mesh=rows[:, 8].astype(int))

    def refused(self, path, code, said="", **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaisesRegex(adapter.Stop, said) as caught:
            adapter.bake_model(path, {**self.QUICK, **settings}, out)
        self.assertEqual((caught.exception.code, os.listdir(out)), (code, []))
        return caught.exception.fix

    def both_refuse(self, path, said, **settings):
        """The bake and the unwrap refuse this file as damaged, with these words."""
        self.refused(path, "model.unreadable", said, **settings)
        with self.assertRaisesRegex(adapter.Stop, said) as caught:
            adapter.unwrap_model(path, self.CHOICES, tempfile.mkdtemp(dir=self.tmp))
        self.assertEqual(caught.exception.code, "model.unreadable")

    @contextlib.contextmanager
    def strict(self):
        """A warning of numpy is an error here, since it would print a path of this machine.

        On a Mac the usual product of matrices is Apple's, which never warns, but on Linux and Windows it does. So the
        layouts are read as a longer type, which numpy multiplies by itself on every system. Only for places that are
        no number, endless or far from the limit of the usual type: on some systems the longer one holds far more."""
        import glb
        values = glb.Model.values

        def longer(model, number):
            rows = values(model, number)
            return rows.astype(np.longdouble) if rows.shape[1] == 2 else rows
        with mock.patch.object(glb.Model, "values", longer), warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            yield

    def painted(self, path):
        """The colours in the picture of the unwrap, without the black around the pieces."""
        drawn = np.array(self.look(self.unwrap(path)["picture"]["path"])).reshape(-1, 3)
        return np.unique(drawn[drawn.any(1)], axis=0).tolist()

    def test_the_values_of_a_material_are_read(self):
        import glb
        turned = {"index": 0, "texCoord": 1, "extensions": {"KHR_texture_transform": {"offset": [0.5, 0]}}}
        old = {"extensions": {"KHR_materials_pbrSpecularGlossiness": {"glossinessFactor": 0.25}}}
        metal = {"pbrMetallicRoughness": {"metallicFactor": 0.8, "roughnessFactor": 0.37,
                                          "metallicRoughnessTexture": turned},
                 "occlusionTexture": {"index": 0, "strength": 0.5}, "alphaMode": "MASK"}
        spots = {"TEXCOORD_1": [(0, 0), (0.25, 0), (0, 1)]}
        model = glb.Model(self.scene((self.LEFT, metal, spots), (self.LEFT, old), (self.LEFT, None),
                                     **self.inside(png("red"))))
        one, two, three = model.parts
        self.assertEqual(model.matter(one)[:9],
                         (0.37, 0.8, 0.5, turned, metal["occlusionTexture"], False, 0.5, 0, None))
        self.assertEqual(model.matter(two)[:9], (0.25, 0, 1, None, None, True, None, 0, None))
        self.assertEqual(model.matter(three)[:9], (1, 1, 1, None, None, False, None, 0, None))  # what the format says
        np.testing.assert_allclose(model.spots(one, turned), [(0.5, 0), (0.75, 0), (0.5, 1)])
        self.assertIsNone(model.spots(one, {"index": 0}))       # it has no first layout
        self.assertIsNone(model.normals(one))
        self.assertEqual([part.mesh for part in model.parts], [0, 1, 2])

    def test_bumps_and_glow_of_a_material_are_read(self):
        import glb
        bumps, glow, lamp = {"index": 0, "scale": 0.5}, {"index": 0}, "KHR_materials_emissive_strength"
        most = float(np.finfo(np.float32).max)

        def read(material):
            model = glb.Model(self.scene((self.LEFT, material), **self.inside(png("red"))))
            return model.matter(model.parts[0])[9:]
        for factor, own, light, power in (
                ((0.5, 0.25, 1), {}, (0.5, 0.25, 1), None),
                ((-1, 2, 0.5), {}, (0, 1, 0.5), None),
                ((0.5, 0.25, 1), {lamp: None}, (0.5, 0.25, 1), None),
                # a weak colour under a strong lamp: the picture gets all of its steps, and the lamp the rest
                ((0.1, 0.05, 0), {lamp: {"emissiveStrength": 10}}, (1, 0.5, 0), 1),
                ((2, 1, -1), {lamp: {"emissiveStrength": 3}}, (1, 0.5, 0), 6),
                ((0.5, 0, 0), {lamp: {}}, (1, 0, 0), 0.5),          # a lamp that says nothing has the strength 1
                ((0, 0, 0), {lamp: {"emissiveStrength": 5}}, (0, 0, 0), 5),
                ((1, 1, 1), {lamp: {"emissiveStrength": -5}}, (1, 1, 1), 0),
                # other programs read the strength as a number of 32 bits, so it is held to the largest of these
                ((10, 5, 0), {lamp: {"emissiveStrength": 1e308}}, (1, 0.5, 0), most),
                ((10 ** 200, 0, 0), {lamp: {"emissiveStrength": 10 ** 200}}, (1, 0, 0), most),
                ((0, 0, 0), {lamp: {"emissiveStrength": 1e39}}, (0, 0, 0), most)):
            with self.subTest(factor=factor, own=own):
                found = read({"normalTexture": bumps, "emissiveTexture": glow, "emissiveFactor": factor,
                              "extensions": own})
                self.assertEqual(found, (bumps, 0.5, glow, light, power))
                self.assertIsInstance(found[-1], (float, type(None)))
        silent = None, 1, None, (0, 0, 0), None
        self.assertEqual(read({}), silent)
        # nobody reads the scale of a picture that is not there
        for bumps, glow in (({"index": None, "scale": "a"}, {"index": None}), (None, None)):
            self.assertEqual(read({"normalTexture": bumps, "emissiveTexture": glow}), silent)
        for name, count, material in (
                ("scale of its normalTexture", "one finite number", {"normalTexture": {"index": 0, "scale": "a"}}),
                ("emissiveFactor", "3 finite numbers", {"emissiveFactor": [1, 0]}),
                ("emissiveStrength", "one finite number", {"extensions": {lamp: {"emissiveStrength": float("nan")}}})):
            with (self.subTest(name=name), self.assertRaisesRegex(
                    glb.Unreadable, f"^a material of this model has a broken {name}, which should be {count}$")):
                read(material)

    def test_stored_tangents_are_read_only_beside_normals(self):
        import glb
        rows = [(1, 0, 0, 1), (0, 1, 0, -1), (0, 0, 1, 1), (0, 0, -1, -1)]
        lists = {"POSITION": self.packed([(5, 5, 5), *self.LEFT]), "NORMAL": self.packed([(0, 0, 1)] * 4),
                 "TANGENT": self.packed(rows), "three wide": self.packed([(1, 0, 0)] * 4),
                 "whole": self.packed(np.multiply(rows, 32767), "<i2", normalized=True),
                 "order": self.packed([1, 2, 3], "<u2")}

        def part(**more):
            return {"attributes": {"POSITION": "POSITION", **more}, "indices": "order"}
        model = glb.Model(self.assemble("tangents.gltf", lists, [
            part(NORMAL="NORMAL", TANGENT="TANGENT"), part(NORMAL="NORMAL", TANGENT="whole"), part(TANGENT="TANGENT"),
            part(NORMAL="NORMAL", TANGENT="three wide"), part(NORMAL="NORMAL")]))
        both, whole, *others = [model.tangents(one) for one in model.parts]
        np.testing.assert_array_equal(both, rows[1:])           # only the points that the part uses
        np.testing.assert_array_equal(whole, rows[1:])          # stored as whole numbers that stand for -1 to 1
        self.assertEqual(others, [None, None, None])

    def test_every_copy_of_a_mesh_is_found(self):
        import glb
        nodes = [{"mesh": 0, "translation": [1, 0, 0]}, {"mesh": 0, "translation": [2, 0, 0]}, {"mesh": 1, "skin": 0}]
        stands = glb.Model(self.scene((self.LEFT, None), (self.LEFT, None), (self.LEFT, None), nodes=nodes,
                                      skins=[{"joints": [0]}])).stands()
        self.assertEqual([(place[0, 3], *more) for place, *more in stands[0]], [(1, False, 0), (2, False, 1)])
        self.assertEqual([more for _, *more in stands[1]], [[True, 2]])
        self.assertNotIn(2, stands)         # nothing shows this mesh
        apart = glb.Model(self.scene((self.LEFT, None), (self.LEFT, None), name="apart.gltf",
                                     scenes=[{"nodes": [0]}, {"nodes": [1]}], opens=1))
        self.assertEqual((sorted(apart.stands()), sorted(apart.stands(shown=True))), ([0, 1], [1]))

    def reopened(self, path, *without):
        """The model of a file that was saved again without these keys."""
        import glb
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        for key in without:
            del model[key]
        return glb.Model(self.save("again.gltf", json.dumps(model)))

    def test_layouts_and_normals_come_back_as_they_are_stored(self):
        import glb
        spots = np.array([(0.1, 0.7), (0.3, 1.9), (-2, 0.123), (9, 9)], "<f4")
        normals = np.array([(0, 0, 1), (0, 1, 0), (0.6, 0, 0.8), (9, 9, 9)], "<f4")
        loose = [*self.LEFT, (5, 5, 5)]         # no triangle uses the last point, so it is not the part's own
        model = glb.Model(self.scene((loose, None, {"TEXCOORD_0": spots, "NORMAL": normals}), (self.LEFT, None)))
        one, two = model.parts
        np.testing.assert_array_equal(one.own, [0, 1, 2])
        np.testing.assert_array_equal(model.spots(one, {}), spots[:3])
        np.testing.assert_array_equal(model.normals(one), normals[:3])
        self.assertIsNone(model.spots(one, None))
        self.assertIsNone(model.spots(two, {}))

    def test_only_the_scene_that_opens_is_shown(self):
        nodes = [{"children": [1], "translation": [5, 0, 0]}, {"mesh": 0, "translation": [1, 0, 0]}, {"mesh": 1}]
        path = self.scene((self.LEFT, None), (self.LEFT, None), nodes=nodes, opens=1,
                          scenes=[{"nodes": [0]}, {"nodes": [2]}])
        self.assertEqual(sorted(self.reopened(path).stands(shown=True)), [1])
        first = self.reopened(path, "scene").stands(shown=True)         # the first scene opens
        self.assertEqual([(mesh, place[0, 3], node) for mesh, [(place, _, node)] in first.items()],
                         [(0, 6, 1)])       # with its parent
        self.assertEqual(sorted(self.reopened(path, "scene", "scenes").stands(shown=True)), [0, 1])

    def test_nodes_in_a_circle_are_refused_in_the_scene_that_opens(self):
        import glb
        model = glb.Model(self.scene((self.LEFT, None), nodes=[{"children": [1]}, {"children": [2]}, {"mesh": 0}]))
        model.json["nodes"][2]["children"] = [1]        # a file like this would not even open
        with self.assertRaisesRegex(glb.Unreadable, "fastened to each other in a circle") as caught:
            model.stands(shown=True)
        self.assertEqual(caught.exception.code, "model.unreadable")

    def test_a_mesh_held_by_bones_keeps_the_place_of_its_node_apart(self):
        import glb
        model = glb.Model(self.scene((self.LEFT, None), nodes=[{"mesh": 0, "skin": 0, "translation": [3, 0, 0]}],
                                     skins=[{"joints": [0]}]))
        [(place, held, node)] = model.stands()[0]
        self.assertEqual((place[0, 3], held, node), (3, True, 0))
        np.testing.assert_array_equal(model.parts[0].place, np.eye(4))      # bones place it instead

    def moving(self, path, *moves):
        """The scene saved again with a movement: for each (node, path, rows, more) a channel with a key for each row.

        more can hold pointer=True, a componentType or count that the list then claims to have, and what the sampler
        says."""
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        samplers, channels = [], []
        for node, what, rows, *more in moves:
            more = dict(*more)
            target = {"node": node, "path": what}
            if more.pop("pointer", False):
                target = self._pointer(f"/nodes/{node}/{what}")
            claims = {key: more.pop(key) for key in ("componentType", "count") if key in more}
            number = len(model["accessors"])
            for values, claim in ((np.arange(len(rows)), {}), (rows, claims)):
                data, _, accessor = self.packed(values, **claim)
                model["accessors"].append({"bufferView": len(model["bufferViews"]), **accessor})
                model["bufferViews"].append({"buffer": len(model["buffers"]), "byteLength": len(data)})
                uri = "data:application/octet-stream;base64," + base64.b64encode(data).decode()
                model["buffers"].append({"byteLength": len(data), "uri": uri})
            channels.append({"sampler": len(samplers), "target": target})
            samplers.append({"input": number, "output": number + 1, **more})
        model["animations"] = [{"samplers": samplers, "channels": channels}]
        return self.save("moving.gltf", json.dumps(model))

    def test_what_is_so_small_that_nobody_sees_it_is_no_movement(self):
        import glb

        def turn(degrees, way=1):
            return [0, way * np.sin(np.radians(degrees / 2)), 0, way * np.cos(np.radians(degrees / 2))]
        still, up, cubic = [0, 0, 0], [0, 1, 0], {"interpolation": "CUBICSPLINE"}
        # Turned a quarter about z and a tenth as wide, so what moves its child along x is a tenth as well. How the
        # child itself is stretched does not count.
        above = [{"mesh": 0}, {"mesh": 1, "scale": [0.01] * 3},
                 {"children": [1], "rotation": [0, 0, 0.5 ** 0.5, 0.5 ** 0.5], "scale": [0.1, 1, 1]}]
        for name, moves, what, rows, more, *nodes in (
                ("a move", False, "translation", [still, [0, 0.9e-4, 0]], {}),
                ("a move", True, "translation", [still, [0, 1.1e-4, 0]], {}),
                ("a slanted move", True, "translation", [still, [0.8e-4, 0.8e-4, 0]], {}),
                ("a move back", True, "translation", [still, up, still], {}),
                ("a move that begins elsewhere", True, "translation", [up, still, still], {}),
                ("a move by a pointer", True, "translation", [still, up], {"pointer": True}),
                ("held away from its place", True, "translation", [[0.5, 0, 0]] * 2, {}),
                ("held at its place", False, "translation", [[0.5, 0, 0]] * 2, {}, {"translation": [0.5, 0, 0]}),
                ("below another node", False, "translation", [still, [5e-4, 0, 0]], {}, above),
                ("below another node", True, "translation", [still, [2e-3, 0, 0]], {}, above),
                ("a turn", False, "rotation", [turn(0), turn(0.09)], {}),
                ("a turn", True, "rotation", [turn(0), turn(0.11)], {}),
                ("a whole turn", False, "rotation", [turn(0), turn(0, -1)], {}),
                ("held turned", True, "rotation", [turn(30)] * 2, {}),
                ("held as it is turned", False, "rotation", [turn(30)] * 2, {}, {"rotation": turn(30)}),
                ("a turn that is not one long", False, "rotation", [turn(0), [0, 0, 0, 2]], {}),
                ("a turn of nothing", True, "rotation", [turn(0), [0, 0, 0, 0]], {}),
                ("a stretch", False, "scale", [[1, 1, 1], [1, 1.0009, 1]], {}),
                ("a stretch", True, "scale", [[1, 1, 1], [1, 1.0011, 1]], {}),
                ("a shrink", True, "scale", [[1, 1, 1], [1, 0.9989, 1]], {}),
                ("a stretch of a long side", False, "scale", [[20, 1, 1], [20.019, 1, 1]], {}, {"scale": [20, 1, 1]}),
                ("a stretch of a long side", True, "scale", [[20, 1, 1], [20.021, 1, 1]], {}, {"scale": [20, 1, 1]}),
                ("a shrink of a thin side", True, "scale", [[1, 5e-4, 1], [1, 1e-4, 1]], {}, {"scale": [1, 5e-4, 1]}),
                ("a side that stays pressed flat", False, "scale", [[1, 0, 1]] * 2, {}, {"scale": [1, 0, 1]}),
                ("a curve that stays", False, "translation", [still, [0.5, 0, 0], still] * 2, cubic,
                 {"translation": [0.5, 0, 0]}),
                ("a curve with a slope before the first key", False, "translation", [up] + [still] * 5, cubic),
                ("a curve with a slope behind the last key", False, "translation", [still] * 5 + [up], cubic),
                ("a curve that ends elsewhere", True, "translation", [still] * 4 + [up, still], cubic),
                ("a curve that comes steeply", True, "translation", [still] * 3 + [up, still, still], cubic),
                ("a curve that leaves steeply", True, "translation", [still, still, up] + [still] * 3, cubic),
                ("the strength of a shape key", False, "weights", [[0], [1]], {}),
                ("the strength of a shape key, by a pointer", False, "weights", [[0], [1]], {"pointer": True}),
                ("a value of another name", False, "scales", [still, up], {"pointer": True}),
                ("numbers of an unknown kind", True, "translation", [still] * 2, {"componentType": 5130}),
                ("a list that is too short", True, "translation", [still] * 2, {"count": 3}),
                ("a list that is not named", True, "translation", [still] * 2, {"output": None}),
                ("four numbers for a move", True, "translation", [[0, 0, 0, 0]] * 2, {}),
                ("no number", True, "translation", [still, [np.nan, 0, 0]], {}),
                ("a node placed by a matrix", True, "scale", [[1, 1, 1]] * 2, {},
                 {"matrix": np.eye(4).ravel().tolist()}),
                ("a stretch by one number", True, "scale", [[1, 1, 1]] * 2, {}, {"scale": 2})):
            nodes = nodes[0] if nodes else {}
            nodes = nodes if isinstance(nodes, list) else [{"mesh": 0}, {"mesh": 1, **nodes}]
            path = self.moving(self.scene((plate(0), None), (plate(0), None), nodes=nodes), (1, what, rows, more))
            with self.subTest(name=name, moves=moves), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                self.assertEqual(glb.Model(path).groups()[1], 1 if moves else None)

    def test_a_node_goes_with_the_nearest_one_above_that_moves(self):
        import glb
        nodes = [{"children": [1]}, {"children": [2]}, {"mesh": 0}, {"mesh": 0}]
        path = self.scene((self.LEFT, None), nodes=nodes, scenes=[{"nodes": [0, 3]}])
        up, nothing = [[0, 0, 0], [0, 1, 0]], [[0, 0, 0]] * 2
        moves = [(0, "translation", up), (1, "translation", up)]
        more = [(node, "translation", nothing) for node in (0, 1, 3)]
        for some in (moves, moves[::-1], [*moves, *more], [*more, *moves], [*moves, (9, "translation", up)],
                     [(1.0, "translation", up), moves[0]]):         # 1.0 is a whole number here
            self.assertEqual(glb.Model(self.moving(path, *some)).groups(), {0: 0, 1: 1, 2: 1, 3: None})
        model = glb.Model(self.moving(path, *moves))
        model.json["animations"].append({"samplers": [], "channels": []})       # a second one that moves nothing
        self.assertEqual(model.groups(), {0: 0, 1: 1, 2: 1, 3: None})
        for still in (path, self.moving(path, (0, "weights", [[0], [1]]))):
            model = glb.Model(still)
            with mock.patch.object(glb.Model, "stands", side_effect=AssertionError("measured for nothing")):
                self.assertEqual(model.groups(), dict.fromkeys(range(4)))

    def test_a_movement_is_measured_against_what_is_shown(self):
        import glb
        far, quarter = {"mesh": 1, "translation": [99, 0, 0]}, [0, 0, 0.5 ** 0.5, 0.5 ** 0.5]
        apart = [{"nodes": [0]}, {"nodes": [1]}]
        # The first plate is one wide and moves by 1.1e-4. That can be seen unless something makes the model larger.
        for name, moves, other, scenes in (
                ("a far part", False, far, None),
                ("a long part", False, {"mesh": 1, "rotation": quarter, "scale": [99, 1, 1]}, None),
                ("a far part on bones", True, {**far, "skin": 0}, None),
                ("a far part that is pressed flat", True, {**far, "scale": [0, 1, 1]}, None),
                ("a part of another scene", True, far, apart)):
            path = self.scene((plate(0), None), (plate(0), None), nodes=[{"mesh": 0}, other], scenes=scenes,
                              skins=[{"joints": [0]}])
            with self.subTest(name=name):
                model = glb.Model(self.moving(path, (0, "translation", [[0, 0, 0], [0, 1.1e-4, 0]])))
                self.assertEqual(model.groups(), {0: 0 if moves else None, 1: None})
        path = self.scene((self.LEFT, None), nodes=[{"mesh": 0, "skin": 0}, {}], skins=[{"joints": [1]}])
        path = self.moving(path, (1, "translation", [[0, 0, 0], [0, 1, 0]]))
        self.assertEqual(glb.Model(path).groups(), {0: None, 1: 1})         # bones hold everything

    def test_a_movement_that_says_too_little_stops_nothing(self):
        import glb
        node = {"node": 0, "path": "translation"}
        silent = {"path": "pointer", "extensions": {"KHR_animation_pointer": {}}}
        for wants, targets in ((None, ({}, {"node": 0}, {"path": "translation"}, silent)), (0, (node,))):
            path = self.scene((self.LEFT, None), animations=[
                {"samplers": []}, {"samplers": [], "channels": [{}, *({"target": target} for target in targets)]}])
            self.assertEqual(glb.Model(path).groups(), {0: wants})

    def test_the_packed_picture_takes_three_places_and_lines_keep_the_old_one(self):
        import glb
        info = {"index": 0}
        skin = {**self.core(metallicRoughnessTexture=info, metallicFactor=0.5, roughnessFactor=0.5),
                "occlusionTexture": {"index": 0, "strength": 0.5}, "normalTexture": {"index": 0}}
        path = self.scene((self.LEFT, skin, {"TEXCOORD_0": [(0, 0), (1, 0), (0, 1)]}), **self.inside(png("red")))
        with open(path, encoding="utf-8") as f:
            source = json.load(f)
        first = source["meshes"][0]["primitives"][0]
        source["meshes"][0]["primitives"].append({**first, "attributes": dict(first["attributes"]), "mode": 1})
        colour, packed, out = png("blue"), png((1, 2, 3)), os.path.join(self.tmp, "out.glb")
        for used in ([], ["VENDOR_thing"]):
            model = glb.Model(self.save("lines.gltf", json.dumps({**source, "extensionsUsed": used})))
            model.write(out, [np.array([[(0, 0), (1, 0), (0, 1)]])], colour, packed)
            after, _ = read_glb(out)
            shown, wires = (after["materials"][part["material"]] for part in after["meshes"][0]["primitives"])
            core = shown["pbrMetallicRoughness"]
            self.assertEqual(core["metallicRoughnessTexture"], {"index": shown["occlusionTexture"]["index"]})
            self.assertEqual((core["metallicFactor"], core["roughnessFactor"], shown["occlusionTexture"]["strength"]),
                             (1, 1, 1))
            self.assertEqual(shown["normalTexture"]["texCoord"], 1)
            self.assertEqual(len(after["images"]), 3)           # the old one is still in use
            again, old = glb.Model(out), wires["pbrMetallicRoughness"]
            self.assertEqual((old["metallicFactor"], old["roughnessFactor"], wires["occlusionTexture"]["strength"]),
                             (0.5, 0.5, 0.5))
            self.assertEqual(again.picture(old["metallicRoughnessTexture"]["index"])[0], png("red"))
            self.assertEqual(again.picture(core["metallicRoughnessTexture"]["index"])[0], packed)
            self.assertEqual(again.picture(core["baseColorTexture"]["index"])[0], colour)

    def test_replaced_pictures_are_dropped_unless_an_unknown_extension_is_there(self):
        import glb
        skin = {"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}}}
        path, out = self.scene((self.LEFT, skin), **self.inside(png("red"))), os.path.join(self.tmp, "out.glb")
        with open(path, encoding="utf-8") as f:
            source = json.load(f)
        for used, images in (([], 2), (["VENDOR_thing"], 3)):
            model = glb.Model(self.save("used.gltf", json.dumps({**source, "extensionsUsed": used})))
            model.write(out, [np.array([[(0, 0), (1, 0), (0, 1)]])], png("blue"), png("red"))
            self.assertEqual(len(read_glb(out)[0]["images"]), images)

    def test_the_packed_picture_leaves_another_look_alone(self):
        import glb
        name = glb.VARIANTS
        other = {"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}, "roughnessFactor": 0.25}}
        path = self.scene((self.LEFT, {}, {"TEXCOORD_0": [(0, 0), (1, 0), (0, 1)]}), **self.inside(png("red")),
                          extensionsUsed=[name], extensions={name: {"variants": [{"name": "a"}, {"name": "b"}]}})
        with open(path, encoding="utf-8") as f:
            source = json.load(f)
        source["materials"].append(other)
        source["meshes"][0]["primitives"][0]["extensions"] = {
            name: {"mappings": [{"material": n, "variants": [n]} for n in range(2)]}}
        out = os.path.join(self.tmp, "out.glb")
        glb.Model(self.save("looks.gltf", json.dumps(source))).write(
            out, [np.array([[(0, 0), (1, 0), (0, 1)]])], png("blue"), png((1, 2, 3)))
        after, _ = read_glb(out)
        looks = after["meshes"][0]["primitives"][0]["extensions"][name]["mappings"]
        first, second = (after["materials"][look["material"]] for look in looks)
        self.assertEqual(first["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"],
                         first["occlusionTexture"]["index"])
        kept = second["pbrMetallicRoughness"]           # the look it does not open with: its own picture, moved
        self.assertEqual((kept["roughnessFactor"], kept["metallicRoughnessTexture"]["texCoord"]), (0.25, 1))
        self.assertNotIn("occlusionTexture", second)
        self.assertEqual(glb.Model(out).picture(kept["metallicRoughnessTexture"]["index"])[0], png("red"))

    SPOTS, LAMP = [(0, 0), (1, 0), (0, 1)], "KHR_materials_emissive_strength"

    def written(self, model, spots=(), **more):
        """What the writer makes of a model with a blue picture and packed values: the file, its lists and pictures.

        Each triangle gets the whole picture, or the places in spots."""
        import glb
        out = os.path.join(self.tmp, "written.glb")
        places = [np.resize(spots or self.SPOTS, (*part.corners.shape, 2)) for part in model.parts]
        self.left = model.write(out, places, png("blue"), **{"packed": png((1, 2, 3)), **more})
        after, values = read_glb(out)
        return after, values, [glb.Model(out).picture(number)[0] for number in range(len(after["textures"]))]

    def rest(self, material):
        """What a material says besides its name, its colour and the packed values."""
        return {key: value for key, value in material.items()
                if key not in ("name", "pbrMetallicRoughness", "occlusionTexture")}

    def test_the_writer_puts_in_bumps_and_glow(self):
        import glb
        old, white, black = {"index": 0, "texCoord": 0}, (1, 1, 1), (0, 0, 0)

        def lamp(factor, strength, **more):
            return {**more, "emissiveFactor": factor, "extensions": {self.LAMP: {"emissiveStrength": strength}}}
        bumps, weak = {"normalTexture": {**old, "scale": 0.5}}, lamp([0.1, 0.05, 0], 10, emissiveTexture=old)
        new, bright = {"normalTexture": {"index": 2}}, lamp([1, 1, 1], 1.0, emissiveTexture={"index": 3})
        lit, endless = {"emissiveTexture": {"index": 3}}, lamp([10, 0, 0], 1e308, emissiveTexture=old)
        # what a material says, what becomes of it, and how the light is shared out between the map and the material
        cases = {
            "bumps": (bumps, new, (black, None, None)),
            "glow": (weak, bright, ((1, 0.5, 0), white, 1)),
            "both": ({**bumps, **weak}, {**new, **bright}, ((1, 0.5, 0), white, 1)),
            "neither": ({}, {}, (black, None, None)),
            "glow without a picture": ({"emissiveFactor": [0.5, 0, 0]}, {**lit, "emissiveFactor": [1, 1, 1]},
                                       ((0.5, 0, 0), white, None)),
            "a picture that does not glow": ({"emissiveTexture": old}, {}, (black, None, None)),
            "a strength that no file can hold": (endless, lamp([1, 1, 1], glb.MOST_POWER, **lit),
                                                 ((1, 0, 0), white, glb.MOST_POWER)),
            "a moved colour": (weak, {**weak, **lit}, (white, None, None)),
            "a moved strength": (weak, {**weak, **lit}, (white, None, None)),
            "a moved colour that starts dark": ({"emissiveTexture": old}, lit, (white, None, None)),
            "a movement of something else": (weak, bright, ((1, 0.5, 0), white, 1))}
        moves = {"a moved colour": "emissiveFactor", "a moved colour that starts dark": "emissiveFactor",
                 "a moved strength": f"extensions/{self.LAMP}/emissiveStrength",
                 "a movement of something else": "alphaCutoff"}
        names, spots = list(cases), {"TEXCOORD_0": self.SPOTS}
        channels = [{"target": self._pointer(f"/materials/{names.index(name)}/{value}")}
                    for name, value in moves.items()]
        path = self.scene(*((self.LEFT, {"name": name, **cases[name][0]}, spots) for name in names),
                          **self.inside(png("red")), animations=[{"channels": channels, "samplers": []}])
        model = glb.Model(path)
        self.assertEqual({name: model.lamp(part) for name, part in zip(names, model.parts)},
                         {name: light for name, (_, _, light) in cases.items()})
        bump, glow = png((128, 128, 255)), png("yellow")
        after, _, pictures = self.written(model, bumps=bump, glow=glow)
        self.assertEqual(pictures, [png("blue"), png((1, 2, 3)), bump, glow])       # the old one is gone
        for name, material, mesh in zip(names, after["materials"], after["meshes"]):
            with self.subTest(name=name):
                self.assertEqual(self.rest(material), cases[name][1])
                self.assertEqual(sorted(mesh["primitives"][0]["attributes"]), ["POSITION", "TEXCOORD_0"])
        # without the new files all stays, also the picture that does not glow, and moves to the old layout
        after, _, pictures = self.written(glb.Model(path))
        self.assertEqual(pictures, [png("red"), png("blue"), png((1, 2, 3))])
        for name, material in zip(names, after["materials"]):
            with self.subTest(name=name, files="none"):
                self.assertEqual(self.rest(material), {key: {**value, "texCoord": 1} if key.endswith("Texture")
                                                       else value for key, value in cases[name][0].items()})

    def test_a_material_whose_bumps_stay_is_left_alone(self):
        import glb
        looks, coat = glb.VARIANTS, "KHR_materials_clearcoat"

        def skin(picture, factor, strength, **more):
            """The bumps have a scale each, and more says from which layout the pictures are read."""
            return {"normalTexture": {**picture, "scale": 0.5, **more}, "emissiveTexture": {**picture, **more},
                    "emissiveFactor": factor, "extensions": {
                        coat: {"clearcoatNormalTexture": {**picture, "scale": 0.25, **more}},
                        self.LAMP: {"emissiveStrength": strength}}}
        rows = [(1, 0, 0, 1), (0, 1, 0, -1), (0, 0, 1, 1)]
        lists = {"TEXCOORD_0": self.SPOTS, "NORMAL": [(0, 0, 1)] * 3, "TANGENT": rows}
        path = self.scene((self.LEFT, skin({"index": 0}, [0.5, 0, 0], 4), lists), (self.LEFT, None, lists),
                          **self.inside(png("red")), extensions={looks: {"variants": [{"name": "a"}]}})
        with open(path, encoding="utf-8") as f:
            source = json.load(f)
        [first], [second] = (mesh["primitives"] for mesh in source["meshes"])
        lines = {**first, "attributes": dict(first["attributes"]), "mode": 1}
        source["meshes"][0]["primitives"].append(lines)
        source["materials"] *= 2        # the second is another look of the part that names no material
        second["extensions"] = {looks: {"mappings": [{"material": 1, "variants": [0]}]}}
        path = self.save("stays.gltf", json.dumps(source))
        kinds = {png("red"): "old", png("green"): "bumps", png("yellow"): "glow"}
        for stays in (({}, {}), ({0: "why", None: "why"}, {}), ({}, {0: "why"}), ({0: "why", None: "why"}, {0: "why"})):
            with self.subTest(stays=stays):
                after, values, pictures = self.written(glb.Model(path), bumps=png("green"), glow=png("yellow"),
                                                       stays=stays)
                for info in glb._infos(after["materials"]):
                    info["index"] = kinds.get(pictures[info["index"]])
                [shown, lines], [plain] = (mesh["primitives"] for mesh in after["meshes"])
                [other] = plain["extensions"][looks]["mappings"]
                own, wires, new, another = (after["materials"][holder["material"]]
                                            for holder in (shown, lines, plain, other))
                old = {"index": "old"}
                want = skin(old, [0.5, 0, 0], 4, texCoord=1)
                self.assertEqual(self.rest(another), want)
                if 0 not in stays[0]:
                    want["normalTexture"] = {"index": "bumps"}
                if 0 not in stays[1]:
                    want.update(emissiveTexture={"index": "glow"}, emissiveFactor=[1, 1, 1])
                    want["extensions"][self.LAMP] = {"emissiveStrength": 2}
                self.assertEqual(self.rest(own), want)
                self.assertEqual(self.rest(wires), skin(old, [0.5, 0, 0], 4))
                self.assertEqual(sorted(new), ["occlusionTexture", "pbrMetallicRoughness"])     # and nothing else
                for part in (shown, plain):
                    order = values(part["indices"]).ravel()
                    for name, wanted in (("TANGENT", rows), ("TEXCOORD_1", self.SPOTS)):
                        np.testing.assert_array_equal(values(part["attributes"][name])[order], wanted)

    def test_tangents_are_written_and_points_split_where_they_differ(self):
        import glb
        points, order = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [0, 1, 2, 0, 2, 3]
        old, bones = [(0, 1, 0, 1), (0, 1, 0, -1), (0, 0, 1, 1), (0, 0, 1, -1)], [(0, 0, 0, 0), (1, 0, 0, 0)] * 2
        moves, turns = np.array(points) / 4, np.array(points) / 8
        stored = {"POSITION": points, "NORMAL": [(0, 0, 1)] * 4, "TANGENT": old, "JOINTS_0": bones,
                  "WEIGHTS_0": [(1, 0, 0, 0)] * 4, "_NUMBER": np.arange(4)}
        lists = {name: self.packed(rows, "u1" if name == "JOINTS_0" else "<f4") for name, rows in stored.items()}
        lists.update(order=self.packed(order, "<u2"), moves=self.packed(moves), turns=self.packed(turns))
        both, turned = ({name: list(lists).index(key) for name, key in target.items()}
                        for target in ({"POSITION": "moves", "TANGENT": "turns"}, {"TANGENT": "turns"}))
        right, up, back = (1, 0, 0, 1), (0, 1, 0, 1), (1, 0, 0, -1)
        # what each part is given, and how many points it has then: two of the four lie in both of its triangles
        cases = {"none": (None, 4), "they go": (False, 4), "the same": ([[right] * 3] * 2, 4),
                 "the same in the file": ([[right] * 3, [np.multiply(right, 1 + 1e-12)] * 3], 4),
                 "another direction": ([[right] * 3, [up] * 3], 6),
                 "the other way round": ([[right] * 3, [back] * 3], 6)}
        path = self.assemble("tangents.gltf", lists, [
            {"attributes": {name: name for name in stored}, "indices": "order", "targets": [dict(both), dict(turned)]}
            for _ in cases])
        spots = [points[n][:2] for n in order]
        rows = [np.array(given) if isinstance(given, list) else given for given, _ in cases.values()]
        for packed in (png((1, 2, 3)), None):
            after, values, _ = self.written(glb.Model(path), spots, packed=packed, tangents=rows)
            for (name, (given, count)), part in zip(cases.items(), after["meshes"][0]["primitives"]):
                with self.subTest(name=name, packed=packed is not None):
                    corners, named = values(part["indices"]).ravel(), part["attributes"]
                    want = {**stored, "TANGENT": np.reshape(given, (-1, 4)) if given else np.array(old)[order]}
                    if given is False:
                        del want["TANGENT"]
                    self.assertEqual(sorted(named), sorted([*want, "TEXCOORD_0"]))
                    for key, wanted in want.items():
                        found, wanted = values(named[key]), np.reshape(wanted, (len(wanted), -1))
                        self.assertEqual(len(found), count)
                        np.testing.assert_array_equal(found[corners], wanted.astype("<f4") if key == "TANGENT"
                                                      else wanted[order], err_msg=key)
                    first, second = part["targets"]
                    if given is None:
                        self.assertEqual((sorted(first), sorted(second)), (["POSITION", "TANGENT"], ["TANGENT"]))
                        np.testing.assert_array_equal(values(second["TANGENT"])[corners], turns[order])
                    else:
                        self.assertEqual((sorted(first), sorted(second)), (["POSITION"], ["POSITION"]))
                        self.assertEqual((values(second["POSITION"]).shape, values(second["POSITION"]).any()),
                                         ((count, 3), False))
                    self.assertEqual(len(values(first["POSITION"])), count)
                    np.testing.assert_array_equal(values(first["POSITION"])[corners], moves[order])
                    if given:
                        tangents = after["accessors"][named["TANGENT"]]
                        self.assertEqual((tangents["componentType"], tangents["type"]), (5126, "VEC4"))
        with self.assertRaises(ValueError):         # a part that nothing is said of would keep its old layout
            self.written(glb.Model(path), spots, tangents=rows[:-1])
        # with nothing said at all the stored ones are carried
        after, values, _ = self.written(glb.Model(path), spots)
        for part in after["meshes"][0]["primitives"]:
            np.testing.assert_array_equal(values(part["attributes"]["TANGENT"])[values(part["indices"]).ravel()],
                                          np.array(old)[order])

    def test_what_the_writer_reads_is_vetted_as_it_is_written(self):
        import glb
        broken = {"index": 0, "texCoord": "uv1"}
        why, none = {0: "why"}, {}
        bumps, bright = {"normalTexture": broken}, {"emissiveTexture": broken, "emissiveFactor": [1, 0, 0]}
        dark = {"emissiveTexture": broken}      # its picture goes, but only where there is a new one for others
        other = {"normalTexture": {"index": 0, "scale": "a"}, "emissiveFactor": "a"}        # not read without a new one
        for material, files, stays, refused in (
                (bumps, (), (none, none), True), (bumps, ("glow",), (none, none), True),
                (bumps, ("bumps",), (none, none), False), (bumps, ("bumps",), (why, none), True),
                (bumps, ("bumps",), (none, why), False),
                (bright, (), (none, none), True), (bright, ("bumps",), (none, none), True),
                (bright, ("glow",), (none, none), False), (bright, ("glow",), (none, why), True),
                (bright, ("glow",), (why, none), False),
                (dark, (), (none, none), True), (dark, ("glow",), (none, none), False),
                (dark, ("glow",), (none, why), True), (other, (), (none, none), False)):
            with self.subTest(material=material, files=files, stays=stays):
                model = glb.Model(self.scene((self.LEFT, material, {"TEXCOORD_0": self.SPOTS}),
                                             **self.inside(png("red"))))
                before = json.dumps(model.json)
                for run in (lambda: model.vet_moving(baked=True, **dict.fromkeys(files, True), stays=stays),
                            lambda: self.written(model, **dict.fromkeys(files, png("green")), stays=stays)):
                    with (self.assertRaisesRegex(glb.Unreadable, "broken texCoord") if refused
                          else contextlib.nullcontext()):
                        self.assertEqual(json.dumps(model.json), before)        # looked at, and not changed
                        run()

    def merged(self, *skins, moves=(), lists=(), **more):
        """One part for each material, written with bumps, glow and merge. The reply of the writer is in self.left.

        moves says what movements change, such as 1/alphaCutoff in the second material."""
        import glb
        path = self.scene(*((self.LEFT, skin, {"TEXCOORD_0": self.SPOTS, **dict(lists)}) for skin in skins),
                          **self.inside(png("red")), animations=[
                              {"channels": [{"target": self._pointer(f"/materials/{what}")} for what in moves],
                               "samplers": []}])
        return self.written(glb.Model(path), **{"bumps": png((128, 128, 255)), "glow": png("yellow"), "merge": True,
                                                **more})

    def test_materials_that_say_the_same_become_one(self):
        old = {"index": 0}

        def extra(name, **values):
            return {"extensions": {name: values}}
        bumpy, lit = {"normalTexture": {**old, "scale": 0.5}}, {"emissiveTexture": old, "emissiveFactor": [1, 1, 1]}
        dark = extra(self.LAMP, emissiveStrength=4)     # strong, but it has no colour, so nothing glows
        same = [{"name": "red", **self.core(baseColorFactor=[1, 0, 0, 1], metallicFactor=0)},
                {"name": "blue", **self.core(baseColorFactor=[0, 0, 1, 1])},
                {**self.core(metallicRoughnessTexture=old), "occlusionTexture": {**old, "strength": 0.5}},
                bumpy, {"emissiveFactor": [0.5, 0, 0]}, None, dark, {"emissiveTexture": old}]
        after, _, pictures = self.merged(*same)
        [skin] = after["materials"]
        maps = {"normalTexture": {"index": 2}, "emissiveTexture": {"index": 3}, "emissiveFactor": [1, 1, 1]}
        self.assertEqual((self.left, skin["name"], self.rest(skin)), ((1, []), "baked", maps))
        self.assertEqual([mesh["primitives"][0]["material"] for mesh in after["meshes"]], [0] * len(same))
        self.assertEqual(pictures, [png("blue"), png((1, 2, 3)), png((128, 128, 255)), png("yellow")])
        after, *_ = self.merged(dark, {})
        self.assertEqual((self.left, self.rest(after["materials"][0])),
                         ((1, []), {**maps, **extra(self.LAMP, emissiveStrength=1)}))
        after, *_ = self.merged(*same, occlusion=False)         # two of them differ in nothing else
        self.assertEqual((self.left, "occlusionTexture" in after["materials"][0]), ((1, []), False))
        after, *_ = self.merged(*same, merge=False)
        self.assertEqual((self.left, len(after["materials"])), ((8, []), 8))
        after, *_ = self.merged({"name": "alone"})      # nothing was merged into it
        self.assertEqual((self.left, after["materials"][0]["name"]), ((1, []), "alone"))

        coat, look, why = "KHR_materials_clearcoat", "ACME_look", {"stays": ({1: "why"}, {})}
        apart = [       # why two materials stay two, and what else the writer is given
            ("one- or two-sided", {"alphaMode": "OPAQUE"}, {"doubleSided": True}),
            ("KHR_materials_unlit", {}, extra("KHR_materials_unlit")),
            ("the glow", {}, {"emissiveFactor": [1, 0, 0], **extra(self.LAMP, emissiveStrength=4)}),
            ("their values", {}, self.core(extras={"a": 1})),
            ("notes", {"extras": {"a": 1}}, {"extras": {"a": 2}}),
            (coat, extra(coat, clearcoatFactor=1), extra(coat, clearcoatFactor=0.5)),
            (look, extra(look, a=[1]), extra(look, a=[2])),
            ("where a cut-out is cut", {"alphaMode": "MASK"}, {"alphaMode": "MASK", "alphaCutoff": 0.25}),
            ("one- or two-sided", {"alphaMode": None}, {"doubleSided": True}),
            ("bumps that keep their old picture", bumpy, bumpy, why),
            ("the glow", lit, lit, {"stays": ({}, {1: "why"})}),
            ("the glow", lit, {**lit, "emissiveFactor": [1, 0, 0]}, {"stays": ({}, {0: "why", 1: "why"})}),
            ("a movement or a click", {}, {}, {"moves": ["1/alphaCutoff"]}),
            ("a movement or a click", {}, {}, {"moves": ["0/alphaCutoff", "1/alphaCutoff"]})]
        for word, one, other, *more in apart:
            with self.subTest(word=word, other=other, more=more):
                after, *_ = self.merged({"name": "one", **one}, {"name": "other", **other}, **dict(*more))
                self.assertEqual(self.left, (2, [word]))
                self.assertEqual([after["materials"][mesh["primitives"][0]["material"]]["name"]
                                  for mesh in after["meshes"]], ["one", "other"])
        solid = [other for _, _, other in apart[:7]]
        self.merged({}, *solid)
        self.assertEqual(self.left, (8, sorted(word for word, *_ in apart[:7])))
        # nobody expects these to become one, so nothing is said, also not in what else they differ
        glass, sides = extra("KHR_materials_transmission"), {"doubleSided": True}
        kinds = [{}, {"alphaMode": "BLEND", **sides}, {"alphaMode": "MASK", **sides}, {**glass, **sides},
                 {"alphaMode": "BLEND", **glass}]
        self.merged(*kinds, *kinds)
        self.assertEqual(self.left, (5, []))

    def test_what_only_repeats_the_format_sets_no_material_apart(self):
        import glb
        cut, lamp = {"alphaMode": "MASK"}, self.LAMP
        for one, other, same in (
                ({}, {"name": "a"}, True), ({}, {"alphaMode": "OPAQUE"}, True), ({}, {"doubleSided": False}, True),
                ({}, {"extensions": {}}, True), ({}, {"extras": {}}, True), ({}, {"normalTexture": None}, True),
                ({}, {"extras": None}, True), ({}, {"alphaMode": None}, True),
                (cut, {**cut, "alphaCutoff": None}, True),
                ({}, {"emissiveFactor": [0, 0, 0]}, True),
                ({}, {"alphaCutoff": 0.7}, True), (cut, {**cut, "alphaCutoff": 0.5}, True),
                ({}, {"extensions": {lamp: {"emissiveStrength": 1.0}}}, True), ({}, {"extensions": {lamp: {}}}, True),
                ({"extras": {"a": [1], "b": 2}}, {"extras": {"b": 2.0, "a": [1.0]}}, True),
                ({"extras": {"a": 1}}, {"extras": {"a": True}}, False),
                ({"extras": {"a": 1}}, {"extensions": {"extras": {"a": 1}}}, False),
                ({}, {"extensions": {"ACME_look": {}}}, False)):
            with self.subTest(one=one, other=other):
                before = json.dumps(other)
                self.assertEqual(glb._rest(one) == glb._rest(other), same)
                self.assertEqual(json.dumps(other), before)     # looked at, and not changed

    def test_directions_that_nobody_read_go_where_merging_brings_bumps(self):
        rows, bumpy = np.zeros((3, 4)), {"normalTexture": {"index": 0}}
        lists, skins = {"NORMAL": [(0, 0, 1)] * 3, "TANGENT": rows}, ({}, bumpy, {"doubleSided": True}, None)
        fresh, why = np.full((1, 3, 4), 0.5), ({2: "why", None: "why"}, {})
        for more, want in (({}, [None, rows, None, None]), ({"stays": why}, [None, rows, rows, rows]),
                           ({"merge": False}, [rows] * 4), ({"bumps": None}, [rows] * 4),
                           ({"tangents": [fresh, None, False, None]}, [fresh[0], rows, None, None])):
            with self.subTest(more=more):
                after, values, _ = self.merged(*skins, lists=lists, **more)
                for mesh, wanted in zip(after["meshes"], want):
                    [part] = mesh["primitives"]
                    self.assertEqual("TANGENT" in part["attributes"], wanted is not None)
                    if wanted is not None:
                        np.testing.assert_array_equal(
                            values(part["attributes"]["TANGENT"])[values(part["indices"]).ravel()], wanted)

    def test_what_merging_must_not_shift(self):
        import glb
        looks, names = glb.VARIANTS, ["sided", "red", "blue", "unused", "other", "wire"]
        skins = [{"name": name, **self.core(roughnessFactor=n / 8)} for n, name in enumerate(names)]
        skins[0]["doubleSided"] = True

        def choices(*numbers):
            return {"extensions": {looks: {"mappings": [{"material": number, "variants": [n]}
                                                        for n, number in enumerate(numbers)]}}}
        with open(self.scene(*((self.LEFT, skin, {"TEXCOORD_0": self.SPOTS}) for skin in skins[:3])),
                  encoding="utf-8") as f:
            source = json.load(f)
        source["materials"] = skins
        parts = source["meshes"][2]["primitives"]
        bare = {"attributes": dict(parts[0]["attributes"])}
        parts[0].update(choices(2, 4, 1))       # its own look, one that nothing else uses, and that of another part
        parts += [{**bare, "mode": 1, "material": 2, **choices(5)},
                  *({**bare, "mode": 0, "material": None, "extensions": none}
                    for none in (None, {looks: None}, {looks: {"mappings": None}}))]
        source["extensions"] = {looks: {"variants": [{"name": name} for name in "abc"]}}
        still = {"channels": [{"target": self._pointer("/nodes/0/translation")}], "samplers": []}
        moved = {"channels": [{"target": self._pointer("/materials/3/alphaCutoff")}], "samplers": []}
        graph = {"nodes": [{"configuration": {"pointer": {"value": ["/materials/3/alphaCutoff"]}}}]}
        for name, more, shifts in (
                ("all is known", {"animations": [still]}, True),
                ("an extension nobody knows", {"extensionsUsed": ["ACME_thing"]}, False),
                ("a movement of another material", {"animations": [still, moved]}, False),
                ("a graph that names one",
                 {"extensions": {**source["extensions"], "KHR_interactivity": graph}}, False)):
            with self.subTest(name=name):
                after, _, _ = self.written(glb.Model(self.save("shift.gltf", json.dumps({**source, **more}))),
                                           merge=True)
                self.assertEqual(self.left, (2, ["one- or two-sided"]))
                # the last two are the old looks of blue for the lines and of red for the third choice
                want = ["sided", "baked", *([] if shifts else ["blue"]), "unused", "other", "wire", "blue", "red"]
                self.assertEqual([skin["name"] for skin in after["materials"]], want)

                def told(holder):
                    skin = after["materials"][holder["material"]]
                    return skin["name"], skin["pbrMetallicRoughness"]["roughnessFactor"]

                def chosen(primitive):
                    return [told(choice) for choice in primitive["extensions"][looks]["mappings"]]
                [sided], [red], [blue, lines, *points] = (mesh["primitives"] for mesh in after["meshes"])
                self.assertEqual([told(part) for part in (sided, red, blue)],
                                 [("sided", 1), ("baked", 1), ("baked", 1)])
                self.assertEqual(chosen(blue), [("baked", 1), ("other", 4 / 8), ("red", 1 / 8)])
                self.assertEqual((told(lines), chosen(lines)), (("blue", 2 / 8), [("wire", 5 / 8)]))
                self.assertEqual([part["material"] for part in points], [None] * 3)
                self.assertEqual(after["materials"][want.index("unused")], skins[3])

    def test_every_path_to_a_material_counts_as_a_change_of_it(self):
        import glb
        model = glb.Model(self.scene(
            (self.LEFT, {}), nodes=[{"mesh": 0, "extensions": {"ACME_button": {"all": "/materials/2"}}}],
            animations=[{"channels": [{"target": self._pointer("/materials/1/normalTexture/scale")}], "samplers": []}],
            extensions={"KHR_interactivity": {"one": "/materials/1/emissiveFactor", "any": "/materials/{n}/alphaCutoff",
                                              "two": "/materials/3/emissiveFactor /materials/4/normalTexture"}}))
        self.assertEqual([model.changes(number) for number in (None, 0, 1, 2, 3, 4, 12)], [
            set(), {"alphaCutoff"}, {"alphaCutoff", "normalTexture/scale", "emissiveFactor"}, {"alphaCutoff", ""},
            {"alphaCutoff", "emissiveFactor"}, {"alphaCutoff", "normalTexture"}, {"alphaCutoff"}])

    def test_a_lamp_that_a_click_turns_on_shows_its_picture(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        lamp = {"emissiveTexture": {"index": 0}}        # dark, since the format says so of a factor that is not there
        path = self.scene((plate(0), lamp, {"TEXCOORD_0": square}), **self.inside(self.halves("red", "blue")),
                          extensions={"KHR_interactivity": {"path": "/materials/0/emissiveFactor"}})
        result = self.bake(path, layout="keep", materials="merge")
        glow = self.maps(result)["emissive"]
        self.assertEqual([glow[64, 20].tolist(), glow[64, 108].tolist()], [[255, 0, 0], [0, 0, 255]])
        [skin] = read_glb(result["mesh"]["path"])[0]["materials"]
        self.assertEqual(sorted(self.rest(skin)), ["emissiveTexture"])      # the click sets the colour

    def test_a_copied_material_moves_as_well(self):
        import glb
        looks, place = glb.VARIANTS, "emissiveTexture/extensions/KHR_texture_transform/offset"
        skins = [{"name": name, "emissiveTexture": {"index": 0}} for name in ("scrolls", "pulses", "stays")]
        with open(self.scene(*((self.LEFT, skin, {"TEXCOORD_0": self.SPOTS}) for skin in skins),
                             **self.inside(png("red"))), encoding="utf-8") as f:
            source = json.load(f)
        parts = [mesh["primitives"] for mesh in source["meshes"]]
        parts[0][0]["extensions"] = {looks: {"mappings": [{"material": 1, "variants": [0]}]}}
        parts[2].append({"attributes": dict(parts[2][0]["attributes"]), "mode": 1, "material": 1})
        parts[2].append({"attributes": dict(parts[2][0]["attributes"]), "mode": 1, "material": 2})
        source["extensions"] = {looks: {"variants": [{"name": "a"}]}}
        others = [self._pointer(f"/materials/0/{place}"), self._pointer("/materials/12/emissiveFactor"),
                  self._pointer("/nodes/0/scale"), {"node": 0, "path": "scale"}, {"extensions": None}, None]
        targets = [self._pointer("/materials/1/emissiveFactor"), self._pointer(f"/materials/1/{place}"), *others]
        source["animations"] = [{"samplers": [], "channels": [{"sampler": n, "target": target}
                                                              for n, target in enumerate(targets)]}]
        for more in ({}, {"merge": True}, {"packed": None}):
            with self.subTest(more=more):
                after, *_ = self.written(glb.Model(self.save("moves.gltf", json.dumps(source))), **more)
                [part], _, [_, line, still] = (mesh["primitives"] for mesh in after["meshes"])
                [choice] = part["extensions"][looks]["mappings"]
                copied = [holder["material"] for holder in (choice, line)]
                self.assertEqual([after["materials"][number]["name"] for number in (*copied, still["material"])],
                                 ["pulses", "pulses", "stays"])
                self.assertEqual(len({0, 1, 2, *copied}), 5)
                channels = after["animations"][0]["channels"]
                self.assertEqual(channels[:8], source["animations"][0]["channels"])
                self.assertEqual(
                    sorted((channel["target"]["extensions"]["KHR_animation_pointer"]["pointer"], channel["sampler"])
                           for channel in channels[8:]),
                    sorted((f"/materials/{number}/{path}", n) for number in copied
                           for n, path in enumerate(("emissiveFactor", place))))

    def test_what_a_click_or_a_component_changes_is_not_merged(self):
        import glb

        def graph(path):
            return {"extensions": {"KHR_interactivity": {"graphs": [{"nodes": [
                {"configuration": {"pointer": {"value": [path]}}}]}]}}}

        def component(path):
            return {"extensions": {"ACME_button": {"target": path}}}
        colour, dark = "pbrMetallicRoughness/baseColorFactor", {"extensions": {self.LAMP: {"emissiveStrength": 4}}}
        three = [(self.LEFT, {"name": name, **dark}, {"TEXCOORD_0": self.SPOTS}) for name in ("red", "green", "blue")]
        click = "a movement or a click"
        moved, both = (2, [click]), (2, [click, "the glow"])
        for name, more, left, used in (
                ("the first", graph(f"/materials/0/{colour}"), moved, [0, 1, 1]),
                ("the second", graph(f"/materials/1/{colour}"), moved, [0, 1, 0]),
                ("at a node", {"nodes": [{"mesh": 0, **component(f"/materials/1/{colour}")}, {"mesh": 1}, {"mesh": 2}]},
                 moved, [0, 1, 0]),
                ("at a scene, as a whole", {"scenes": [{"nodes": [0, 1, 2], **component("/materials/2")}]},
                 moved, [0, 0, 2]),
                ("one that is not there", graph(f"/materials/12/{colour}"), (1, []), [0, 0, 0]),
                ("any, by a number that comes later", graph(f"/materials/{{which}}/{colour}"),
                 (3, [click]), [0, 1, 2]),
                ("a lamp that a click turns on", graph("/materials/1/emissiveFactor"), both, [0, 1, 0]),
                ("any lamp", graph("/materials/{which}/emissiveFactor"), (3, [click]), [0, 1, 2])):
            with self.subTest(name=name):
                model = glb.Model(self.scene(*three, **more))
                after, *_ = self.written(model, bumps=png((128, 128, 255)), glow=png("yellow"), merge=True)
                self.assertEqual(self.left, left)
                self.assertEqual([mesh["primitives"][0]["material"] for mesh in after["meshes"]], used)
                if "lamp" in name:      # what the click sets is not in the picture, and the strength stays
                    self.assertEqual(self.rest(after["materials"][1]),
                                     {"normalTexture": {"index": 2}, "emissiveTexture": {"index": 3}, **dark})
        for name, holder in (("at a mesh", lambda mesh: mesh), ("at a part", lambda mesh: mesh["primitives"][0])):
            with self.subTest(name=name):
                model = glb.Model(self.scene(*three))
                holder(model.json["meshes"][2]).update(component(f"/materials/1/{colour}"))
                after, *_ = self.written(model, glow=png("yellow"), merge=True)
                self.assertEqual(self.left, moved)
                self.assertEqual([mesh["primitives"][0]["material"] for mesh in after["meshes"]], [0, 1, 0])

    def test_lines_and_points_keep_their_old_look_in_every_variant(self):
        import glb
        looks = glb.VARIANTS
        skins = [{"name": name, **self.core(metallicRoughnessTexture={"index": 0}, roughnessFactor=n / 8)}
                 for n, name in enumerate(("shown", "other", "wire"))]

        def choices(*numbers):
            return {"extensions": {looks: {"mappings": [{"material": number, "variants": [n]}
                                                        for n, number in enumerate(numbers)]}}}
        with open(self.scene((self.LEFT, skins[0], {"TEXCOORD_0": self.SPOTS}), **self.inside(png("red")),
                             extensions={looks: {"variants": [{"name": "a"}, {"name": "b"}]}}), encoding="utf-8") as f:
            source = json.load(f)
        source["materials"] = skins
        parts = source["meshes"][0]["primitives"]
        bare = {"attributes": dict(parts[0]["attributes"])}
        parts[0].update(choices(0, 1))
        parts += [{**bare, "mode": 1, "material": 2, **choices(0, 1)}, {**bare, "mode": 0, **choices(1, 0)}]
        path = self.save("wires.gltf", json.dumps(source))
        for more in ({}, {"merge": True}, {"packed": None}):
            with self.subTest(more=more):
                after, _, pictures = self.written(glb.Model(path), **more)
                for skin in after["materials"]:
                    info = skin["pbrMetallicRoughness"].get("metallicRoughnessTexture", {})
                    if info.get("index") == pictures.index(png("red")):
                        info["index"] = 0

                def chosen(primitive):
                    return [after["materials"][choice["material"]]
                            for choice in primitive["extensions"][looks]["mappings"]]
                shown, lines, points = after["meshes"][0]["primitives"]
                self.assertEqual(chosen(lines), skins[:2])
                self.assertEqual(chosen(points), skins[1::-1])
                self.assertEqual(after["materials"][lines["material"]], skins[2])
                own, other = chosen(shown)
                self.assertEqual(own, after["materials"][shown["material"]])
                self.assertEqual(own["pbrMetallicRoughness"]["baseColorFactor"], [1, 1, 1, 1])
                self.assertEqual(other["pbrMetallicRoughness"],
                                 self.core(metallicRoughnessTexture={"index": 0, "texCoord": 1}, roughnessFactor=1 / 8)
                                 ["pbrMetallicRoughness"])

    def one_mesh(self, *parts, change=None, **more):
        """A file whose parts are all in one mesh: (material, other lists). change may then edit its description."""
        import glb
        triangles = ((np.add(self.LEFT, (n, 0, 0)), skin, {"TEXCOORD_0": self.SPOTS, **lists})
                     for n, (skin, lists) in enumerate(parts))
        with open(self.scene(*triangles, nodes=[{"mesh": 0}], **self.inside(png("red")), **more),
                  encoding="utf-8") as f:
            source = json.load(f)
        source["meshes"] = [{"primitives": [part for mesh in source["meshes"] for part in mesh["primitives"]]}]
        if change:
            change(source, source["meshes"][0]["primitives"])
        return lambda: glb.Model(self.save("one.gltf", json.dumps(source)))

    def drawn(self, after, values):
        """How many parts the meshes have, and what the corners of all their triangles say, in the order of the file."""
        parts, rows = [part for mesh in after["meshes"] for part in mesh["primitives"]], {}
        for part in parts:
            if "mode" not in part:
                order = values(part["indices"]).ravel()
                for name, number in [("material", None), *part["attributes"].items()]:
                    rows.setdefault(name, []).extend(
                        values(number)[order].tolist() if number is not None else [part["material"]] * len(order))
        return len(parts), rows

    def test_parts_that_say_the_same_become_one(self):
        import glb
        red, blue = (self.core(baseColorFactor=[*colour, 1]) for colour in ((1, 0, 0), (0, 0, 1)))
        lists = [{"NORMAL": [(0, n, 1)] * 3, "JOINTS_0": [(n, 0, 1, 0)] * 3, "WEIGHTS_0": [(1, n, 0, 0)] * 3}
                 for n in range(3)]
        model = self.one_mesh((red, lists[0]), (blue, lists[1]), (red, lists[2]))
        more = {"bumps": png("green"), "tangents": [np.full((1, 3, 4), n) for n in range(3)]}
        apart, values, _ = self.written(model(), **more)
        _, want = self.drawn(apart, values)
        after, values, _ = self.written(model(), merge=True, **more)
        self.assertEqual(self.drawn(after, values), (1, {**want, "material": [0] * 9}))
        self.assertEqual(self.left, (1, []))
        [part] = after["meshes"][0]["primitives"]
        places = after["accessors"][part["attributes"]["POSITION"]]
        self.assertEqual((places["count"], places["min"], places["max"]), (9, [0, 0, 0], [3, 1, 0]))
        for name, number in apart["meshes"][0]["primitives"][0]["attributes"].items():
            one, all_three = (file["bufferViews"][file["accessors"][n]["bufferView"]]
                              for file, n in ((apart, number), (after, part["attributes"][name])))
            self.assertEqual((all_three["target"], all_three["byteStride"]), (one["target"], one["byteStride"]))
        # the lists of the single parts are no longer in the file, only their numbers
        self.assertEqual({n for n, one in enumerate(after["accessors"]) if "bufferView" in one},
                         {*part["attributes"].values(), part["indices"]})
        self.assertEqual(len(after["bufferViews"]), len(part["attributes"]) + 1 + len(after["images"]))

    def test_parts_with_flat_bumps_need_no_directions_to_be_joined(self):
        bent, up = {"normalTexture": {"index": 0}}, {"NORMAL": [(0, 0, 1)] * 3}
        rows = np.tile([1.0, 0, 0, 1], (1, 3, 1))
        for tangents, count in ((None, 2), ([False] * 4, 2), ([rows] * 4, 1)):
            with self.subTest(tangents=tangents):
                model = self.one_mesh((bent, up), ({}, up), ({}, up), ({}, up))()
                after, *_ = self.written(model, bumps=png("green"), merge=True, tangents=tangents)
                self.assertEqual(len(after["meshes"][0]["primitives"]), count)
                self.assertEqual(self.left, (1, []))

    def test_joined_parts_count_in_four_bytes_when_they_have_to(self):
        # no corner may have the number 65535 in two bytes, so 65,536 points are too many; mode 5 is a strip
        for counts, mode, kind in (((65532, 3), 4, 5123), ((65532, 4), 5, 5125), ((3, 65538), 4, 5125)):
            with self.subTest(counts=counts):
                points = [np.arange(3.0 * count).reshape(-1, 3) + n for n, count in enumerate(counts)]
                model = self.one_mesh(*(({}, {"POSITION": rows, "TEXCOORD_0": np.zeros((len(rows), 2))})
                                        for rows in points), change=lambda _, parts: parts[1].update(mode=mode))()
                want = np.concatenate([part.points[part.corners].reshape(-1, 3) for part in model.parts])
                after, values, _ = self.written(model, [(0, 0)], merge=True)
                [part] = after["meshes"][0]["primitives"]
                places, corners = (after["accessors"][number]
                                   for number in (part["attributes"]["POSITION"], part["indices"]))
                self.assertEqual((places["count"], corners["componentType"]), (sum(counts), kind))
                np.testing.assert_array_equal(
                    values(part["attributes"]["POSITION"])[values(part["indices"]).ravel()], want)

    def test_parts_that_differ_in_more_than_their_points_stay_apart(self):
        def skins(*skins, **lists):
            return [(skin, lists) for skin in skins]

        def last(**more):       # says more of the last part
            return lambda source, parts: parts[-1].update(more)

        def told(which, *without, **more):      # says more or less of a list of the last part
            def change(source, parts):
                one = source["accessors"][parts[-1]["attributes"][which]]
                one.update(more)
                for key in without:
                    del one[key]
            return change

        def shape(source, parts):
            for part in parts:
                part["targets"] = [{"POSITION": part["attributes"]["POSITION"]}]

        def lines(source, parts):
            parts.insert(1, {"attributes": dict(parts[0]["attributes"]), "mode": 1, "material": 0})

        def two_meshes(source, parts):
            source["meshes"] = [{"primitives": [part]} for part in parts]
            source["nodes"] = [{"mesh": 0}, {"mesh": 1}]

        def empty(source, parts):       # two parts of two corners, which make no triangle
            where = source["accessors"][parts[0]["attributes"]["POSITION"]]["bufferView"]
            source["accessors"].append({"bufferView": where, "componentType": 5123, "type": "SCALAR", "count": 2})
            parts += [{**parts[0], "attributes": dict(parts[0]["attributes"]), "indices": len(source["accessors"]) - 1}
                      for _ in range(2)]
        plain, cut, sides = skins({}, {}), {"alphaMode": "MASK"}, {"doubleSided": True}
        clear, glass = {"alphaMode": "BLEND"}, {"extensions": {"KHR_materials_transmission": {}}}
        number, bones = {"_NUMBER": [1, 2, 3]}, {"JOINTS_0": [(0, 1, 2, 3)] * 3}
        bent, ways = {"normalTexture": {"index": 0}}, {"NORMAL": [(0, 0, 1)] * 3, "TANGENT": [(1, 0, 0, 1)] * 3}
        coat = {"extensions": {"KHR_materials_clearcoat": {"clearcoatNormalTexture": {"index": 0}}}}
        brushed = {"extensions": {"KHR_materials_anisotropy": {"anisotropyStrength": 1}}}
        for name, count, parts, change, more in (
                ("plain", 1, plain, None, {}), ("without materials", 1, skins(None, None), None, {}),
                ("a null for solid", 1, skins({"alphaMode": None}, {}), None, {}),
                ("a list with a name", 1, plain, told("POSITION", name="mine"), {}),
                ("not normalized", 1, skins({}, {}, **bones), told("JOINTS_0", normalized=False), {}),
                ("normalized", 2, skins({}, {}, **bones), told("JOINTS_0", normalized=True), {}),
                ("floats and whole numbers", 2, skins({}, {}, **number), told("_NUMBER", componentType=5125), {}),
                ("one number and two", 2, [({}, number), ({}, {"_NUMBER": self.SPOTS})], None, {}),
                ("without limits", 2, skins({}, {}, **number), told("_NUMBER", "min", "max"), {}),
                ("a list with notes", 2, skins({}, {}, **number), told("_NUMBER", extras={"a": 1}), {}),
                ("a layout on one", 2, [({}, {"TEXCOORD_1": self.SPOTS}), ({}, {})], None, {}),
                ("see-through", 2, skins(clear, clear), None, {}), ("cut out", 2, skins(cut, cut), None, {}),
                ("glass", 2, skins(glass, glass), None, {}), ("two materials", 2, skins({}, sides), None, {}),
                ("another part between", 3, skins({}, sides, {}), None, {}), ("lines between", 3, plain, lines, {}),
                # a viewer makes the directions that are not there, and would mix them across the seam
                ("bumps without directions", 2, skins(bent, bent), None, {}),
                ("bumps with directions", 1, skins(bent, bent, **ways), None, {}),
                ("a clear coat with bumps", 2, skins(coat, coat), None, {}),
                ("brushed metal", 2, skins(brushed, brushed), None, {}),
                ("a shape key", 2, plain, shape, {}), ("notes", 2, plain, last(extras={"a": 1}), {}),
                ("an extension", 2, plain, last(extensions={"KHR_thing": {}}), {}),
                ("an extension of the mesh", 2, plain,
                 lambda source, parts: source["meshes"][0].update(extensions={"KHR_thing": {}}), {}),
                ("an extension nobody knows", 2, plain, None, {"extensionsUsed": ["ACME_thing"]}),
                ("a graph that names a part", 2, plain, None,
                 {"extensions": {"KHR_interactivity": {"path": "/meshes/0/primitives/1/material"}}}),
                ("a graph that names a mesh", 1, plain, None,
                 {"extensions": {"KHR_interactivity": {"path": "/meshes/0/weights/0"}}}),
                ("two meshes", 2, plain, two_meshes, {}), ("parts that are not baked", 3, skins({}), empty, {})):
            with self.subTest(name=name):
                model = self.one_mesh(*parts, change=change, **more)
                before, want = self.drawn(*self.written(model())[:2])
                self.assertEqual(before, max(count, 2))         # never joined without merge
                found, rows = self.drawn(*self.written(model(), merge=True)[:2])
                del rows["material"], want["material"]
                self.assertEqual((found, rows), (count, want))

    def test_a_bake_leaves_the_other_layouts_under_their_numbers(self):
        # A viewer may read a light map, or data of its own, from the second layout by its number: no material names it.
        import glb
        first, second = [(0, 0), (1, 0), (0, 1)], [(0.5, 0.5), (0.75, 0.5), (0.5, 0.75)]
        skin = {"normalTexture": {"index": 0}}
        path = self.scene((self.LEFT, skin, {"TEXCOORD_0": first, "TEXCOORD_1": second}),
                          (self.LEFT, skin, {"TEXCOORD_0": first}),             # this part has no second layout
                          (self.LEFT, {}, {"TEXCOORD_1": second}),              # this one has no first
                          (self.LEFT, skin, {"TEXCOORD_0": first}),             # this one shares a material
                          **self.inside(png("red")))
        with open(path, encoding="utf-8") as f:
            source = json.load(f)
        source["meshes"][3]["primitives"][0]["material"] = source["meshes"][0]["primitives"][0]["material"]
        out = os.path.join(self.tmp, "out.glb")
        glb.Model(self.save("layouts.gltf", json.dumps(source))).write(
            out, [np.array([[(0, 0), (1, 0), (0, 1)]])] * 4, png("blue"), png((1, 2, 3)))
        after, values = read_glb(out)
        one, two, three, four = (mesh["primitives"][0] for mesh in after["meshes"])
        names = [sorted(name for name in part["attributes"] if name.startswith("TEXCOORD"))
                 for part in (one, two, three, four)]
        self.assertEqual(names, [["TEXCOORD_0", "TEXCOORD_1", "TEXCOORD_2"], ["TEXCOORD_0", "TEXCOORD_1"],
                                 ["TEXCOORD_0", "TEXCOORD_1"], ["TEXCOORD_0", "TEXCOORD_1", "TEXCOORD_2"]])
        # the bumps follow the old first layout, to the lowest number that is free in every part of their material
        bumps = [after["materials"][part["material"]]["normalTexture"]["texCoord"] for part in (one, two, four)]
        self.assertEqual(bumps, [2, 1, 2])
        for part, name, want in ((one, "TEXCOORD_1", second), (one, "TEXCOORD_2", first), (two, "TEXCOORD_1", first),
                                 (three, "TEXCOORD_1", second), (four, "TEXCOORD_2", first)):
            order = values(part["indices"]).ravel()
            np.testing.assert_allclose(values(part["attributes"][name])[order], want, atol=1e-6, err_msg=name)
        self.assertEqual(four["attributes"]["TEXCOORD_1"], four["attributes"]["TEXCOORD_2"])    # no number is left out

    HIGH = [[0.5, 0.5], [0.75, 0.5], [0.5, 0.75]]

    def layouts_after_a_bake(self, material, high, first=True):
        """Bake one part that has a first layout and one under a high number: its layouts by name, and its material."""
        import glb
        own = {"TEXCOORD_0": [(0, 0), (1, 0), (0, 1)]} if first else {}
        path = self.scene((self.LEFT, material, {**own, f"TEXCOORD_{high}": self.HIGH}), **self.inside(png("red")))
        out = os.path.join(self.tmp, "out.glb")
        glb.Model(path).write(out, [np.array([[(1, 1), (0, 1), (1, 0)]])], png("blue"), png((1, 2, 3)))
        after, values = read_glb(out)
        part = after["meshes"][0]["primitives"][0]
        order = values(part["indices"]).ravel()
        return ({name: values(number)[order].tolist() for name, number in part["attributes"].items()
                 if name.startswith("TEXCOORD")}, after["materials"][part["material"]])

    def test_a_hole_in_the_numbers_of_a_file_stays(self):
        # Filled, it would look like a second layout that the file never had.
        lists, _ = self.layouts_after_a_bake({}, 2)
        self.assertEqual(lists, {"TEXCOORD_0": [[1, 1], [0, 1], [1, 0]], "TEXCOORD_2": self.HIGH})

    def test_the_old_first_layout_moves_into_a_hole(self):
        lists, material = self.layouts_after_a_bake({"normalTexture": {"index": 0}}, 2)
        self.assertEqual(lists, {"TEXCOORD_0": [[1, 1], [0, 1], [1, 0]], "TEXCOORD_1": [[0, 0], [1, 0], [0, 1]],
                                 "TEXCOORD_2": self.HIGH})
        self.assertEqual(material["normalTexture"]["texCoord"], 1)

    def test_a_picture_on_a_first_layout_that_is_not_there_stops_nothing(self):
        lists, _ = self.layouts_after_a_bake({"normalTexture": {"index": 0}}, 1, first=False)
        self.assertEqual(lists, {"TEXCOORD_0": [[1, 1], [0, 1], [1, 0]], "TEXCOORD_1": self.HIGH})

    def test_a_huge_layout_number_costs_nothing(self):
        high = 1000000000       # filling every number below it would take all memory
        lists, _ = self.layouts_after_a_bake({"normalTexture": {"index": 0}}, high)
        self.assertEqual(lists, {"TEXCOORD_0": [[1, 1], [0, 1], [1, 0]], "TEXCOORD_1": [[0, 0], [1, 0], [0, 1]],
                                 f"TEXCOORD_{high}": self.HIGH})

    def test_a_null_picture_number_stops_nothing(self):
        import glb
        material = {"normalTexture": {"index": None}, "emissiveTexture": {"index": 0, "texCoord": 1}}
        lists = {"TEXCOORD_0": [(0, 0), (1, 0), (0, 1)], "TEXCOORD_1": self.HIGH}
        path = self.scene((self.LEFT, material, lists), **self.inside(png("red")))
        out = os.path.join(self.tmp, "out.glb")
        for name, packed in (("without", ()), ("with", (png((1, 2, 3)),))):
            with self.subTest(packed=name):
                glb.Model(path).write(out, [np.array([[(1, 1), (0, 1), (1, 0)]])], png("blue"), *packed)
                after, _ = read_glb(out)
                [written] = after["materials"]
                # The null names no picture, so it stays as it is and no layout is kept for it.
                self.assertEqual(written["normalTexture"], {"index": None})
                self.assertEqual(written["emissiveTexture"]["texCoord"], 1)
                self.assertEqual(glb.Model(out).picture(written["emissiveTexture"]["index"])[0], png("red"))

    def test_a_part_with_two_looks_keeps_its_old_layout_under_two_numbers(self):
        import glb
        name, first, second = glb.VARIANTS, [(0, 0), (1, 0), (0, 1)], [(0.5, 0.5), (0.75, 0.5), (0.5, 0.75)]
        turn = {"KHR_texture_transform": {"scale": [2, 2], "texCoord": 0}}     # this number counts, not the one outside
        light = {"index": 0, "texCoord": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1}}}
        loose = [*self.LEFT, (5, 5, 5)]         # no triangle uses the last point, so it goes, also from the layouts
        path = self.scene((loose, {"normalTexture": {"index": 0, "texCoord": 1, "extensions": turn}},
                           {"TEXCOORD_0": [*first, (9, 9)]}),
                          (self.LEFT, {"emissiveTexture": light}, {"TEXCOORD_0": first, "TEXCOORD_1": second}),
                          **self.inside(png("red")), extensionsUsed=[name, "KHR_texture_transform"],
                          extensions={name: {"variants": [{"name": "a"}]}})
        with open(path, encoding="utf-8") as f:
            source = json.load(f)
        source["materials"].append(self.core(baseColorTexture={"index": 0}))
        for mesh in source["meshes"]:       # both parts have this look as well
            mesh["primitives"][0]["extensions"] = {name: {"mappings": [{"material": 2, "variants": [0]}]}}
        out = os.path.join(self.tmp, "out.glb")
        glb.Model(self.save("two.gltf", json.dumps(source))).write(
            out, [np.array([[(1, 1), (0, 1), (1, 0)]])] * 2, png("blue"), png((1, 2, 3)))
        after, values = read_glb(out)
        one, two = (mesh["primitives"][0] for mesh in after["meshes"])
        bumps = after["materials"][one["material"]]["normalTexture"]
        self.assertEqual((bumps["texCoord"], bumps["extensions"]), (1, {"KHR_texture_transform": {"scale": [2, 2]}}))
        glow = after["materials"][two["material"]]["emissiveTexture"]
        self.assertEqual((glow["texCoord"], glow["extensions"]), (1, light["extensions"]))  # the number that counts
        self.assertEqual(after["materials"][2]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"], 2)
        for part, wanted in ((one, (first, first)), (two, (second, first))):
            self.assertEqual({len(values(number)) for number in part["attributes"].values()}, {3})
            order = values(part["indices"]).ravel()
            for number, want in enumerate(wanted, 1):
                np.testing.assert_allclose(values(part["attributes"][f"TEXCOORD_{number}"])[order], want, atol=1e-6)

    @shaded
    def test_plain_values_become_exact_maps(self):
        skin = self.core(baseColorFactor=[0.5, 0.5, 0.5, 1], metallicFactor=0.8, roughnessFactor=0.37)
        result = self.bake(self.scene((plate(0), skin)))
        maps, props = self.maps(result), result["mesh"]["props"]
        self.assertEqual(list(maps), ["base_color", "occlusion", "roughness", "metallic", "normal", "emissive"])
        # every pixel, also outside the pieces: there each map holds the average, and the occlusion white
        self.assertEqual(self.only(maps, *maps), [[188], [255], [94], [204], [128, 255], [0]])
        self.assertEqual({rows.shape for rows in maps.values()}, {(128, 128, 3), (128, 128)})
        self.assertEqual((props["size"], props["samples"], props["layout"], props["faces"]), (128, 32, "new", 2))
        self.assertEqual((props["tiny_pieces"], props["tiny_share"]), (0, 0))
        with zipfile.ZipFile(result["maps"]["path"]) as archive:        # nothing twice, nothing squeezed, no clock
            self.assertEqual([(file.filename, file.compress_type, file.date_time) for file in archive.infolist()],
                             [(f"{name}.png", zipfile.ZIP_STORED, (1980, 1, 1, 0, 0, 0)) for name in maps])
        import glb
        model = glb.Model(result["mesh"]["path"])
        packed = model.json["materials"][0]["occlusionTexture"]["index"]
        self.assertEqual(Image.open(io.BytesIO(model.picture(packed)[0])).getcolors(), [(128 * 128, (255, 94, 204))])

    def test_a_plain_colour_in_the_picture_is_not_applied_a_second_time(self):
        path = self.scene((plate(0), self.core(baseColorFactor=[0.5, 0.5, 0.5, 1])))
        for result in (self.unwrap(path), self.bake(path)):
            core = read_glb(result["mesh"]["path"])[0]["materials"][0]["pbrMetallicRoughness"]
            self.assertIn("baseColorTexture", core)
            self.assertEqual(core.get("baseColorFactor", [1, 1, 1, 1]), [1, 1, 1, 1])

    def test_a_colour_below_zero_is_black_and_not_a_pixel_that_was_left_out(self):
        skin = self.core(baseColorFactor=[-1, 0.5, 0.5, 1], baseColorTexture={"index": 0})      # so that it is baked
        maps = self.maps(self.bake(self.scene((plate(0), skin, self.ONE_SPOT), **self.inside(png("white")))))
        self.assertEqual(np.unique(maps["base_color"].reshape(-1, 3), axis=0).tolist(), [[0, 188, 188]])

    def test_a_plain_value_between_two_steps_does_not_become_speckled(self):
        # 0.1 is 25.5 of 255, and what Blender hands back lies now a hair above it and now a hair below
        turned = np.array(crate((0, 0, 0), (1, 2, 3))) @ [(0.6, 0.8, 0), (-0.8, 0.6, 0), (0, 0, 1)]
        skin = {**self.core(roughnessFactor=0.1, metallicFactor=0.3), "occlusionTexture": {"index": 0}}     # is baked
        path = self.scene((turned, skin, {"TEXCOORD_0": np.zeros((36, 2))}), **self.inside(png("white")))
        maps = self.maps(self.bake(path))
        self.assertEqual(self.only(maps, "roughness", "metallic"), [[26], [77]])

    def test_a_colour_picture_reaches_the_same_spots_of_the_model(self):
        # another colour in each quarter, used twice over in each direction, so the layout is always a new one
        colours = np.uint8([[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (255, 255, 0)]])
        data = io.BytesIO()
        Image.fromarray(colours).resize((64, 64), 0).save(data, "PNG")
        spots = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 2
        skin = self.core(baseColorTexture={"index": 0})
        result = self.bake(self.scene((plate(0), skin, {"TEXCOORD_0": spots}), **self.inside(data.getvalue())))
        maps, seen = self.maps(result), self.texels(result)
        u, v = (seen.point[:, [0, 2]] * 2 % 1).T
        apart = np.minimum(abs(np.c_[u, v] - 0.5), np.minimum(np.c_[u, v], 1 - np.c_[u, v])).min(1) > 0.08
        self.assertGreater(apart.sum(), 1000)           # away from where two colours meet
        want = colours[(v > 0.5).astype(int), (u > 0.5).astype(int)]
        np.testing.assert_allclose(maps["base_color"][seen.row, seen.column][apart], want[apart], atol=2)

    def test_a_model_without_material_gets_what_its_format_says(self):
        for path, rough, metal in ((self.gltf(plate(0)), 255, 255), (CUBE, 153, 0)):
            maps = self.maps(self.bake(path))
            self.assertEqual(self.only(maps, "roughness", "metallic"), [[rough], [metal]])

    def test_the_old_kind_keeps_its_extension_and_gets_the_maps_too(self):
        data, old = io.BytesIO(), "KHR_materials_pbrSpecularGlossiness"
        Image.new("RGBA", (4, 4), (9, 9, 9, 102)).save(data, "PNG")         # glossiness 0.4 lies in the alpha
        skin = {"extensions": {old: {"glossinessFactor": 0.5, "specularGlossinessTexture": {"index": 0}}}}
        lists = self.inside(data.getvalue())
        result = self.bake(self.scene((plate(0), skin, self.ONE_SPOT), **lists, extensionsUsed=[old]))
        maps, material = self.maps(result), read_glb(result["mesh"]["path"])[0]["materials"][0]
        core = material["pbrMetallicRoughness"]
        self.assertEqual(self.only(maps, "roughness", "metallic"), [[204], [0]])
        self.assertEqual(material["extensions"][old]["diffuseTexture"], core["baseColorTexture"])
        self.assertIn("metallicRoughnessTexture", core)

    def test_a_turned_picture_on_the_second_layout_and_a_part_without_any(self):
        halves = Image.fromarray(np.uint8([[(0, 40, 100), (0, 200, 240)]])).resize((64, 64), 0)
        data = io.BytesIO()
        halves.save(data, "PNG")
        info = {"index": 0, "texCoord": 1, "extensions": {"KHR_texture_transform": {"offset": [0.5, 0]}}}
        # its own occlusion comes from another picture on the first layout: 153 on the left, 51 on the right
        shades = io.BytesIO()
        Image.fromarray(np.uint8([[(153, 0, 0), (51, 0, 0)]])).resize((64, 64), 0).save(shades, "PNG")
        skin = {**self.core(metallicRoughnessTexture=info, metallicFactor=0.5, roughnessFactor=0.5),
                "occlusionTexture": {"index": 1}}
        lists = self.inside(data.getvalue())
        lists["images"] += self.inside(shades.getvalue())["images"]
        lists["textures"].append({"source": 1})
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        layers = {"TEXCOORD_0": square * 0 + (0.25, 0.5), "TEXCOORD_1": square}     # the first: one spot on the left
        path = self.scene((plate(0), skin, layers), (plate(1), skin), **lists, extensionsUsed=["KHR_texture_transform"])
        result = self.bake(path, occlusion="keep")
        maps, seen = self.maps(result), self.texels(result)
        left, right = ((seen.mesh == 0) & (abs(seen.point[:, 0] - middle) < 0.15) for middle in (0.25, 0.75))
        for own, rough, metal in ((left, 100, 120), (right, 20, 50), (seen.mesh == 1, 128, 128)):
            for name, want in (("roughness", rough), ("metallic", metal)):
                np.testing.assert_allclose(maps[name][seen.row, seen.column][own], want, atol=1)
        # read through the layout of the other picture, the occlusion would change from left to right
        np.testing.assert_allclose(maps["occlusion"][seen.row, seen.column][seen.mesh == 0], 153, atol=1)

    def test_a_picture_of_one_pixel_and_the_models_own_occlusion(self):
        skin = {**self.core(metallicRoughnessTexture={"index": 0}), "occlusionTexture": {"index": 0, "strength": 0.5}}
        path = self.scene((plate(0), skin, self.ONE_SPOT), **self.inside(png((51, 128, 64), (1, 1))))
        maps = self.maps(self.bake(path, occlusion="keep"))
        self.assertEqual(self.only(maps, "roughness", "metallic"), [[128], [64]])
        self.assertEqual(maps["occlusion"].min(), 153)          # 1 + 0.5 * (0.2 - 1)
        # 0.2 in all three at once is an honest value, not a sign that nothing was drawn
        dull = {**self.core(roughnessFactor=0.2, metallicFactor=0.2), "occlusionTexture": {"index": 0}}
        path = self.scene((plate(0), dull, self.ONE_SPOT), **self.inside(png((51, 0, 0), (1, 1))))
        maps = self.maps(self.bake(path, occlusion="keep"))
        self.assertEqual((maps["occlusion"].min(), *self.only(maps, "roughness", "metallic")), (51, [51], [51]))

    def test_hundreds_of_tiny_pieces_are_drawn_without_a_false_alarm(self):
        # large grey pieces and tiny white ones by turns: each keeps its own colour
        loose = [np.array(self.LEFT) * (0.5, 0.05)[(x + y) % 2] + (x, y, 0) for x in range(30) for y in range(30)]
        grey, white = (0.5, 0.5, 0.5, 1), (1, 1, 1, 1)
        tints = [(grey, white)[(x + y) % 2] for x in range(30) for y in range(30) for _ in range(3)]
        result = self.bake(self.gltf(loose, colours=tints, material=self.core(roughnessFactor=0.37)), gap=8)
        maps, seen = self.maps(result), self.texels(result)
        self.assertEqual(result["mesh"]["props"]["pieces"], 900)
        self.assertEqual(self.only(maps, "roughness"), [[94]])
        tiny = np.floor(seen.point[:, :2] + 1e-6).sum(1) % 2 == 1
        self.assertGreater((~tiny).sum(), 450)
        props = result["mesh"]["props"]         # the run says how much of the model got no pixel of its own
        self.assertTrue(0 < props["tiny_pieces"] <= 450 and 0 < props["tiny_share"] < 0.011, props)
        np.testing.assert_allclose(maps["base_color"][seen.row, seen.column][:, 0], np.where(tiny, 255, 188), atol=1)

    def test_each_piece_gets_a_margin(self):
        dull, rough = self.core(roughnessFactor=0.2), self.core(roughnessFactor=1)
        path = self.scene((plate(0), dull), (plate(1, 1, 5), rough))
        values = self.maps(self.bake(path, gap=8))["roughness"]
        self.assertEqual((values.min(), values.max()), (51, 255))       # nothing is left black
        with self.marked(7):
            result = self.bake(path, gap=8)
        values, seen = self.maps(result)["roughness"], self.texels(result)
        counts = dict(zip(*(found.tolist() for found in np.unique(values, return_counts=True))))
        for mesh, value in ((0, 51), (1, 255)):         # four pixels more on each side of a piece about 52 wide
            more = counts[value] - int((seen.mesh == mesh).sum())
            self.assertTrue(400 < more < 1500, more)
        self.assertGreater(counts[7], 3000)

    def test_a_see_through_colour_keeps_its_colour_beside_its_opacity(self):
        # a writer that divides the colour by the opacity, or multiplies it in, would change the 188
        import glb
        for opacity in (0.5, 0):
            skin = {"alphaMode": "BLEND", **self.core(baseColorFactor=[0.5, 0.5, 0.5, opacity])}
            result = self.bake(self.scene((plate(0), skin)))
            want = [188, 188, 188, round(opacity * 255)]
            self.assertEqual(np.unique(self.maps(result)["base_color"].reshape(-1, 4), axis=0).tolist(), [want])
            model = glb.Model(result["mesh"]["path"])       # and the same in the picture inside the GLB
            inside = model.json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            colours = Image.open(io.BytesIO(model.picture(inside)[0])).convert("RGBA").getcolors()
            self.assertEqual(colours, [(128 * 128, tuple(want))])

    def test_a_model_with_nothing_to_draw_on_is_refused(self):
        # one that is a line has no surface, one that is almost a line has no pixel
        self.refused(self.gltf([[(0, 0, 0), (1, 0, 0), (2, 0, 0)]]), "model.nothing-to-draw", "no surfaces")
        self.refused(self.gltf([self.NARROW]), "model.nothing-to-draw", "large enough")

    def test_a_model_without_any_surface_is_refused_before_a_bake(self):
        # its layout is a real one, but the share of the surface without a pixel would be nothing divided by nothing
        spots = [(0.1, 0.1), (0.9, 0.1), (0.1, 0.9)]
        line = np.array([(0, 0, 0), (0.3, 0, 0), (1, 0, 0)])
        turned = line @ np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]     # rounding bends this one
        for name, corners in (("straight", line), ("turned", turned)):
            path = self.gltf([corners], uvs=spots)
            for layout in ("auto", "keep", "new"):
                with self.subTest(name=name, layout=layout):
                    self.assertEqual(self.refused(path, "model.nothing-to-draw", "no surfaces", layout=layout),
                                     "export it again as a mesh")
        path = self.gltf([line, np.array(self.LEFT) + (0, 0, 1)], uvs=np.concatenate((np.full((3, 2), 0.05), spots)))
        for layout in ("auto", "keep"):         # beside a real triangle a line does no harm
            with self.subTest(layout=layout):
                props = self.bake(path, layout=layout)["mesh"]["props"]
                self.assertEqual((props["layout"], props["tiny_pieces"], props["tiny_share"]), ("kept", 0, 0))
                json.dumps(props, allow_nan=False)

    def test_small_triangles_far_apart_are_surfaces(self):
        # each is lower than a millionth of the model, but no line: a stray piece far away makes any model this large
        spots, far = np.array([(0.1, 0.1), (0.4, 0.1), (0.1, 0.4)]), np.array(self.LEFT) + (900_000, 0, 0)
        red, green = (self.core(baseColorFactor=[*colour, 1]) for colour in ((1, 0, 0), (0, 1, 0)))
        path = self.scene(([self.LEFT], red, {"TEXCOORD_0": spots}), ([far], green, {"TEXCOORD_0": spots + 0.5}))
        for layout in ("auto", "keep"):
            with self.subTest(layout=layout):
                result = self.bake(path, layout=layout)
                props, seen = result["mesh"]["props"], self.texels(result)
                self.assertEqual((props["layout"], props["tiny_pieces"], props["tiny_share"]), ("kept", 0, 0))
                json.dumps(props, allow_nan=False)
                np.testing.assert_array_equal(self.maps(result)["base_color"][seen.row, seen.column],
                                              np.array([(255, 0, 0), (0, 255, 0)])[seen.mesh])
        # Blender gives such small triangles no place in a new layout, and the reply says that and not "only lines"
        self.refused(path, "model.nothing-to-draw", "large enough", layout="new")

    @shaded
    def test_a_sheet_cut_into_strips_one_step_wide_is_a_surface(self):
        # each strip alone could be a line that rounding has bent, but a model of nothing else is no reason to refuse it
        strips = [[(0, n, 0), (255, n, 0), (255 * (n % 2), n + 1, 0)] for n in range(255)]
        spots = np.reshape(strips, (-1, 3))[:, :2] / 255
        self.assertIsNone(self.whole(np.reshape(strips, (-1, 3)), spots, "u1"))

    def test_a_null_picture_number_among_the_values_is_refused(self):
        lists = self.inside(png("red"))
        for skin in (self.core(metallicRoughnessTexture={"index": None}), {"occlusionTexture": {"index": None}}):
            with self.subTest(skin=skin):
                path = self.scene((plate(0), skin, self.ONE_SPOT), **lists)
                self.refused(path, "model.unreadable", "damaged", occlusion="keep")

    def test_a_picture_of_values_that_does_not_open_is_named(self):
        skin = {"occlusionTexture": {"index": 0}}
        for content, code, said in ((b"not a picture", "picture.unreadable", "size of picture 1 could not be read"),
                                    (png("red")[:40], "model.missing-files", "missing or damaged")):    # a sound head
            path = self.scene((plate(0), skin, self.ONE_SPOT), **self.inside(content))
            self.refused(path, code, said, occlusion="keep")

    def test_pictures_of_values_go_on_past_their_edges_in_their_own_way(self):
        steps, data = np.uint8([(40, 90), (150, 220)]), io.BytesIO()
        Image.fromarray(np.stack([steps] * 3, 2)).resize((64, 64), 0).save(data, "PNG")
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 3 - 1}
        ways = {10497: lambda v: v % 1, 33071: lambda v: np.clip(v, 0.1, 0.9), 33648: lambda v: 1 - abs(v % 2 - 1)}
        lists = self.inside(data.getvalue())
        lists["textures"][0]["sampler"] = 0
        skin = self.core(metallicRoughnessTexture={"index": 0})
        for across, down in ((10497, 10497), (33071, 33071), (33648, 33648), (10497, 33071), (33071, 33648)):
            with self.subTest(across=across, down=down):
                sampler = {"wrapS": across, "wrapT": down}
                result = self.bake(self.scene((plate(0), skin, spots), **lists, samplers=[sampler]))
                rough, seen = self.maps(result)["roughness"], self.texels(result)
                u, v = (way(places) for way, places in zip((ways[across], ways[down]), seen.point[:, [0, 2]].T * 3 - 1))
                apart = abs(u * 2 - np.round(u * 2)) > 0.1
                apart &= abs(v * 2 - np.round(v * 2)) > 0.1         # away from where two values meet
                self.assertGreater(apart.sum(), 1000)
                want = steps[(v > 0.5).astype(int), (u > 0.5).astype(int)]
                np.testing.assert_allclose(rough[seen.row, seen.column][apart], want[apart], atol=1)

    @shaded
    def test_a_material_that_the_bake_leaves_out_is_an_error(self):
        # Blender says FINISHED when one material was drawn and another was skipped.
        adapter._load_blender()
        import bake
        real, done, which = bake._target, [], 0

        def skip(material, picture):
            real(material, picture)
            done.append(material)
            if len(done) == which:
                material.node_tree.nodes.active.select = False
        info = {"index": 0}             # with a picture nothing is filled in without a bake
        skin = self.core(baseColorTexture=info, metallicRoughnessTexture=info)
        square = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        path = self.scene((plate(0), skin, square), (plate(1), {**skin, "alphaMode": "BLEND"}, square),
                          **self.inside(self.halves((255, 100, 0, 255), (0, 200, 90, 100))))
        with mock.patch.object(bake, "_target", skip):
            self.bake(path)
            calls = len(done)
            self.assertGreaterEqual(calls, 6)           # two materials in each map: colour, values, shade
            for which in range(2, calls + 1, 2):        # the second material of each map in turn
                del done[:]
                out = tempfile.mkdtemp(dir=self.tmp)
                with self.assertRaisesRegex(RuntimeError, "were not drawn"):
                    adapter.bake_model(path, self.QUICK, out)
                self.assertEqual(os.listdir(out), [])

    def test_a_strength_that_no_format_allows_is_held_back(self):
        # twice as strong, black would be -1, which stands for a pixel that was not drawn
        skin = {"occlusionTexture": {"index": 0, "strength": 2}}
        path = self.scene((plate(0), skin, self.ONE_SPOT), **self.inside(png("black")))
        self.assertEqual(self.only(self.maps(self.bake(path, occlusion="keep", gap=8)), "occlusion"), [[0]])

    def test_sharp_values_stay_sharp_also_under_clear_pixels(self):
        data = io.BytesIO()
        Image.fromarray(np.uint8([[(0, 100, 0, 0), (0, 200, 0, 0)]])).save(data, "PNG")
        lists = self.inside(data.getvalue())
        lists["textures"][0]["sampler"] = 0
        square = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.98 + 0.01}
        skin = self.core(metallicRoughnessTexture={"index": 0})
        result = self.bake(self.scene((plate(0), skin, square), **lists, samplers=[{"magFilter": 9728}]))
        seen, rough = self.texels(result), self.maps(result)["roughness"]
        away = abs(seen.point[:, 0] - 0.5) > 0.02           # a pixel where both meet holds some of each
        self.assertEqual(np.unique(rough[seen.row, seen.column][away]).tolist(), [100, 200])

    def test_a_triangle_without_three_corners_shifts_nothing(self):
        lists = {"one": self.packed(np.reshape(plate(0), (-1, 3))), "two": self.packed(np.reshape(plate(1), (-1, 3))),
                 "spots": self.packed(np.zeros((6, 2))), "order": self.packed([0, 0, 1, 0, 1, 2, 3, 4, 5], "<u2")}
        parts = [{"attributes": {"POSITION": "one", "TEXCOORD_0": "spots"}, "indices": "order", "material": 0},
                 {"attributes": {"POSITION": "two"}, "material": 1}]
        skins = [self.core(metallicRoughnessTexture={"index": 0}), self.core()]
        path = self.assemble("left out.gltf", lists, parts, materials=skins, **self.inside(png((0, 51, 0))))
        rough = self.maps(self.bake(path))["roughness"]
        self.assertAlmostEqual((rough == 51).sum() / (rough == 255).sum(), 1, delta=0.1)        # two plates of one size

    def test_plain_materials_share_one_shader(self):
        parts = [(plate(n), {**self.core(roughnessFactor=n / 5), "emissiveFactor": [n / 5, 0, 1]}) for n in range(6)]
        result = self.bake(self.scene(*parts))
        maps, seen = self.maps(result), self.texels(result)
        np.testing.assert_array_equal(maps["roughness"][seen.row, seen.column], seen.mesh * 51)
        glow = np.array([(red, 0, 255) for red in (0, 124, 170, 203, 231, 255)])       # a fifth of the light more each
        np.testing.assert_array_equal(maps["emissive"][seen.row, seen.column], glow[seen.mesh])
        self.assertEqual(len(adapter.bpy.data.materials), 1)

    def test_a_pixel_on_the_side_of_a_triangle_is_not_demanded(self):
        adapter._load_blender()
        import bake
        corners = np.array([[(2.495, 1), (7, 1), (2.495, 7)]]) / 10         # the middles at 2.5 lie 0.005 inside
        loose, firm = bake.covers(corners, 10), bake.covers(corners, 10, inset=0.01)
        self.assertEqual((loose[8, 2], firm[8, 2], loose[8, 3], firm[8, 3]), (1, 0, 1, 1))      # rows from the top
        self.assertEqual(bake.covers(corners / 1000, 10, inset=0.01).sum(), 0)

    @shaded
    def test_a_piece_whose_only_pixel_is_not_demanded_counts_as_tiny(self):
        # the middle of its one pixel lies 0.005 inside: nothing checks that pixel, so the reply has to tell
        small = np.array([(2.495, 2.2), (2.495, 2.8), (2.9, 2.5)]) / 128
        large = np.array([(0.2, 0.2), (0.9, 0.2), (0.2, 0.9)])
        path = self.gltf([self.LEFT, np.array(self.LEFT) + (0, 0, 1)], uvs=np.concatenate((small, large)))
        props = self.bake(path)["mesh"]["props"]
        self.assertEqual((props["layout"], props["tiny_pieces"], props["tiny_share"]), ("kept", 1, 0.5))
        self.refused(self.gltf([self.LEFT], uvs=small), "model.nothing-to-draw", "large enough", layout="keep")

    def test_the_share_without_a_pixel_is_measured_where_the_parts_stand(self):
        # of two equal triangles the first has no pixel; its node makes it larger, or presses it flat or to a point
        small, large = np.array([(2.1, 2.1), (2.3, 2.1), (2.1, 2.3)]) / 128, [(0.2, 0.2), (0.9, 0.2), (0.2, 0.9)]
        parts = [([self.LEFT], {}, {"TEXCOORD_0": small}), ([self.LEFT], {}, {"TEXCOORD_0": large})]
        for scale, share in (([1, 1, 1], 0.5), ([3, 3, 3], 0.9), ([3, 1, 1], 0.75), ([3, 0, 1], 0.5), ([0] * 3, 0.5)):
            with self.subTest(scale=scale):         # one without volume counts as it is stored, as in the layout
                props = self.bake(self.scene(*parts, nodes=[{"mesh": 0, "scale": scale}, {"mesh": 1}]))["mesh"]["props"]
                self.assertEqual((props["layout"], props["tiny_pieces"], props["tiny_share"]), ("kept", 1, share))

    def test_a_clean_layout_is_kept_and_any_other_is_replaced(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        half = square * (0.5, 1)
        info, two = {"index": 0}, {"TEXCOORD_0": square, "TEXCOORD_1": square}
        turned = {**info, "extensions": {"KHR_texture_transform": {"scale": [0.5, 0.5]}}}

        def one(skin, layers):
            return [(plate(0), skin, layers)]
        cases = {
            "clean": (one({}, {"TEXCOORD_0": square}), None),
            "none": (one({}, {}), "no layout"),
            "past the edge": (one({}, {"TEXCOORD_0": square + 0.2}), "outside"),
            "before the edge": (one({}, {"TEXCOORD_0": square - 0.2}), "outside"),
            "both on one place": (one({}, {"TEXCOORD_0": np.tile(square[:3], (2, 1))}), None),
            "a palette": (one({}, {"TEXCOORD_0": np.repeat([(0.25, 0.25), (0.75, 0.75)], 3, 0)}), "no room"),
            "far too small": (one({}, {"TEXCOORD_0": square * 0.001}), "smaller than"),
            "turned colour": (one(self.core(baseColorTexture=turned), {"TEXCOORD_0": square}), None),
            "turned roughness": (one(self.core(metallicRoughnessTexture=turned), {"TEXCOORD_0": square}), None),
            "turned occlusion": (one({"occlusionTexture": turned}, {"TEXCOORD_0": square}), None),
            "second layout": (one({"occlusionTexture": {**info, "texCoord": 1}}, two), None),
            "same layout": (one({"occlusionTexture": info, "normalTexture": {**info, "texCoord": 1}}, two), None),
            "two parts side by side": ([(plate(0), {}, {"TEXCOORD_0": half}),
                                        (plate(1), {}, {"TEXCOORD_0": half + (0.5, 0)})], None),
            "two parts on one place": ([(plate(0), {}, {"TEXCOORD_0": square}),
                                        (plate(1), {}, {"TEXCOORD_0": square})], None),
            "two looks on one place": ([(plate(0), {}, {"TEXCOORD_0": square}),
                                        (plate(1), self.core(roughnessFactor=0.5), {"TEXCOORD_0": square})],
                                       "look different there")}
        for name, (parts, why) in cases.items():
            with self.subTest(name=name):
                result = self.bake(self.scene(*parts, **self.inside(png("white"))))
                props, want = result["mesh"]["props"], "new" if why else "kept"
                self.assertEqual((props["layout"], "gap" in props, "reason" in props), (want, bool(why), bool(why)))
                if why:
                    self.assertRegex(props["reason"], why)          # the run says why a layout was not kept
                else:
                    model, values = read_glb(result["mesh"]["path"])
                    for mesh, (_, _, layers) in zip(model["meshes"], parts):
                        part = mesh["primitives"][0]
                        places = values(part["attributes"]["TEXCOORD_0"])[values(part["indices"]).ravel()]
                        np.testing.assert_allclose(places, layers["TEXCOORD_0"], atol=1e-6)
                    self.assertEqual(props["pieces"], len(parts) + (name == "both on one place"))
        twice = self.bake(self.bake(CUBE)["mesh"]["path"])
        self.assertEqual(twice["mesh"]["props"]["layout"], "kept")          # our own layouts are clean

    def test_a_kept_layout_moves_no_other_picture(self):
        # a bump picture on the first layout, a glow picture on the third, a second one that no material names
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        skin = {**self.core(baseColorTexture={"index": 0}), "normalTexture": {"index": 0},
                "emissiveTexture": {"index": 0, "texCoord": 2}}
        layers = {"TEXCOORD_0": square, "TEXCOORD_1": square * 0, "TEXCOORD_2": square[::-1]}
        result = self.bake(self.scene((plate(0), skin, layers), **self.inside(png("white"))))
        self.assertEqual(result["mesh"]["props"]["layout"], "kept")
        model, values = read_glb(result["mesh"]["path"])
        part, material = model["meshes"][0]["primitives"][0], model["materials"][0]
        bumps, glow = material["normalTexture"], material["emissiveTexture"]
        self.assertEqual((bumps.get("texCoord", 0), glow["texCoord"]), (0, 2))
        order = values(part["indices"]).ravel()
        for name, want in layers.items():       # all three, each under its own number
            np.testing.assert_allclose(values(part["attributes"][name])[order], want, atol=1e-6, err_msg=name)
        self.assertEqual(sum(name.startswith("TEXCOORD") for name in part["attributes"]), 3)
        used = {*part["attributes"].values(), part["indices"]}
        self.assertEqual({n for n, lists in enumerate(model["accessors"]) if "bufferView" in lists}, used)

    def test_a_margin_does_not_come_back_in_on_the_other_side(self):
        # pieces in two corners of the picture: a margin stops at the picture's edge
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.25
        dull, rough = self.core(roughnessFactor=0.2), self.core(roughnessFactor=1)
        path = self.scene((plate(0), dull, {"TEXCOORD_0": square}),
                          (plate(1, 1, 5), rough, {"TEXCOORD_0": square + 0.75}))
        result = self.bake(path, gap=16)
        self.assertEqual(result["mesh"]["props"]["layout"], "kept")
        values = self.maps(result)["roughness"]
        self.assertEqual((values[0, 0], values[-1, -1]), (51, 255))
        for corner, other in ((values[:40, -8:], 51), (values[-8:, :40], 51),
                              (values[-40:, :8], 255), (values[:8, -40:], 255)):
            self.assertNotIn(other, corner)
        for far in ((0, 0.75), (0.75, 0)):          # nor does it run over a piece on the other side
            result = self.bake(self.scene((plate(0), dull, {"TEXCOORD_0": square}),
                                          (plate(1, 1, 5), rough, {"TEXCOORD_0": square + far})), gap=16)
            seen = self.texels(result)
            np.testing.assert_array_equal(self.maps(result)["roughness"][seen.row, seen.column],
                                          np.where(seen.mesh == 0, 51, 255))

    @staticmethod
    def angles(count):
        """The triangles of thin L shapes above each other, each a little smaller than the last.

        Right triangles would do as well, but the smallest rounding decides how full those are packed and how long it
        takes, 0.1 or 7 seconds. These stay the same."""
        corners = [(0, 0), (1, 0), (1, 0.1), (0.1, 0.1), (0.1, 0.7), (0, 0.7)]
        return [[(*np.multiply(corners[n], 1 - 0.1 * k), k) for n in (0, m, m + 1)]
                for k in range(count) for m in range(1, 5)]

    def laid_out(self, triangles, *asked):
        """The surface, its working copy, and the places as unwrap.lay_out sets them in rows."""
        adapter._load_blender()
        import bpy
        import unwrap
        bpy.ops.wm.read_factory_settings(use_empty=True)
        points = np.reshape(triangles, (-1, 3)).astype(float)
        part = SimpleNamespace(place=np.eye(4), points=points, corners=np.arange(len(points)).reshape(-1, 3))
        shape = unwrap.Shape([part])
        return shape, *unwrap.lay_out(shape, "medium", *asked)[:2]

    def slit(self, over):
        """Squares around a hole that rise slowly, as the skin around a slit does. The last ends above the first, by so
        much. All face up, so seen from above they are one piece, and it lies on itself there."""
        triangles = []
        for (left, right), (back, front), heights in (
                ((0, 1), (0, 1), (0, 0, 0, 0)), ((1, 2), (0, 1), (0, 1, 1, 0)), ((2, 3), (0, 1), (1, 1, 1, 1)),
                ((2, 3), (1, 2), (2, 2, 1, 1)), ((2, 3), (2, 3), (2, 2, 2, 2)), ((1, 2), (2, 3), (3, 2, 2, 3)),
                ((0, 1), (2, 3), (3, 3, 3, 3)), ((0, 1), (1 - over, 2), (3, 3, 4, 4))):
            a, b, c, d = ((x, 0.02 * high, z) for (x, z), high in
                          zip(((left, front), (right, front), (right, back), (left, back)), heights))
            triangles += [(a, b, c), (a, c, d)]
        return triangles

    def test_a_new_layout_cuts_a_fold_too_thin_for_the_grid(self):
        # A ten-thousandth of the layout: not even a pixel of a map of 8192. On the chess set of Khronos such folds
        # gave the skin beside a slit the shade of its inside.
        adapter._load_blender()
        import unwrap
        both = np.concatenate((self.slit(0.0003), np.add(self.slit(0.4), (4, 0, 0))))
        with mock.patch.object(unwrap, "CELLS", 4_000_000):         # as it is outside of these tests
            shape, _, folded = self.laid_out(both, 8192, 16)
            _, _, cut = self.laid_out(both, 8192, 16, True)
        # the grid sees the wide fold only, and for the unwrap that is all
        self.assertEqual({one // 2 for pair in laps(folded) for one in pair}, {0, 7})
        self.assertGreater(sum(laps(folded).values()) * 8192 ** 2, 50)
        self.assertEqual(shape.pieces(folded)[0].max() + 1, 3)
        self.assertEqual(laps(cut), {})
        self.assertEqual(shape.pieces(cut)[0].max() + 1, 4)         # a single cut more
        areas = unwrap._areas(cut) / unwrap._areas(folded)
        self.assertLess(np.ptp(areas), 1e-3 * areas.mean())

    @shaded
    def test_a_fold_that_is_cut_keeps_its_shade_and_one_that_is_left_is_told(self):
        adapter._load_blender()
        import unwrap
        path = self.gltf(self.slit(0.4))
        with mock.patch.object(unwrap, "CELLS", 1):         # a grid that sees nothing
            result = self.bake(path, layout="new", reach=0.2)
            with mock.patch.object(unwrap, "MOST_NEAR", 0):
                left = self.bake(path, layout="new", reach=0.2)["mesh"]["props"]
            unwrapped = self.unwrap(path)["mesh"]["props"]
        props, seen, shade = result["mesh"]["props"], self.texels(result), self.maps(result)["occlusion"]
        self.assertEqual((props["layout"], props["pieces"], props["shared_pixels"]), ("new", 2, 0))
        self.assertNotIn("warnings", props)
        model, values = read_glb(result["mesh"]["path"])            # also with the 32 bits of the file
        part = model["meshes"][0]["primitives"][0]
        places = values(part["attributes"]["TEXCOORD_0"])[values(part["indices"]).ravel()].reshape(-1, 3, 2)
        self.assertEqual(laps(np.rint(places * 1e6)), {})
        x, y, z = seen.point.T
        both = (abs(x - 0.5) < 0.4) & (abs(z - 0.8) < 0.1)           # one lies above the other here
        for name, here, low, high in (("above", y > 0.03, 250, 255), ("below", y < 0.03, 0, 150)):
            rows = shade[seen.row, seen.column][both & here]
            self.assertGreater(len(rows), 30, name)
            self.assertTrue(low <= rows.min() and rows.max() <= high, (name, rows.min(), rows.max()))
        self.assertEqual((left["pieces"], unwrapped["pieces"]), (1, 1))         # the unwrap does not ask for it
        self.assertGreater(left["shared_pixels"], 100)
        self.assertEqual(left["warnings"], [
            f"{left['shared_pixels']} pixels of the new layout are used by surfaces that lie on each other, so one can "
            "show the look of another; lay the model out in a 3D program and choose the layout keep"])
        self.assertTrue(adapter._folded({"layout": "new", "shared_pixels": 1}).startswith(
            "1 pixel of the new layout is used by surfaces"))

    def test_folds_are_cut_without_any_grid(self):
        # a spiral ramp lies on itself three times over
        adapter._load_blender()
        import unwrap
        with mock.patch.object(unwrap, "CELLS", 1):
            props = self.bake(self.ramp(), layout="new")["mesh"]["props"]
        self.assertEqual(props["shared_pixels"], 0)
        self.assertIn(props["pieces"], range(3, 7))
        self.assertNotIn("warnings", props)

    def test_every_overlap_of_a_piece_is_found(self):
        adapter._load_blender()
        import unwrap
        random = np.random.default_rng(5)
        count = 150
        # from a hundredth of the layout to all of it, needles among them, in three pieces on one place, and one line
        flat = random.uniform(0, 1, (count, 1, 2)) + (random.uniform(-1, 1, (count, 3, 2))
                                                      * 10 ** random.uniform(-2, 0, (count, 1, 1)))
        flat[::5, 2] = flat[::5, 1] + random.uniform(-1e-4, 1e-4, (30, 2))
        flat[3], flat[4, 2], flat[5, :, 1] = flat[3, 0], flat[4, :2].mean(0), 0.5         # a point and two lines
        flat[7], flat[8] = flat[6], np.array([(1, 1), (1, 1), (9, 8)]) / 10        # one twice, and a doubled corner
        flat[9] = np.array([(300, 300), (301, 300), (300, 301)]) / 1000
        flat[12] = flat[9] + 2e-4
        label = np.arange(count) % 3
        label[5], label[6:8] = 3, 0
        want = {pair: area for pair, area in laps(flat).items() if label[pair[0]] == label[pair[1]]}
        sure = {pair for pair, area in want.items() if area > 3 * unwrap.TOUCH}         # for they are 3 long at most
        sure.add((9, 12))           # both are a thousandth wide
        self.assertGreater(len(sure), 100)
        for turned in (flat, flat[:, :, ::-1] - 5):
            for most in (250_000, 7):
                with mock.patch.object(unwrap, "NEAR_AT_ONCE", most), np.errstate(all="raise"):
                    found = [tuple(sorted(pair)) for pair in unwrap._overlaps(turned, label).tolist()]
                self.assertEqual(len(found), len(set(found)))
                self.assertLessEqual(sure, set(found))
                self.assertLessEqual(set(found), set(want))

    def test_a_row_does_not_reach_into_the_next(self):
        # Steps of a ladder, each as wide as the whole piece: one row ends where the next begins, up to a rounding.
        adapter._load_blender()
        import unwrap
        for wide, high, count in itertools.product((0.1, 0.3, 1 / 3, 0.7), (0.01, 0.003), (20, 100, 300)):
            steps = np.array([[(0, k * high), (wide, k * high), (0, (k + 1) * high)] for k in range(count)])
            self.assertEqual(unwrap._overlaps(steps, np.zeros(count, int)).tolist(), [], (wide, high, count))
        lean = np.array([[(0, 0), (0.1, 0), (0, 0.013)]])
        flat = np.concatenate([lean + (0, 0.01 * k) for k in range(300)])           # each lies on the next, a little
        found = [tuple(sorted(pair)) for pair in unwrap._overlaps(flat, np.zeros(300, int)).tolist()]
        self.assertEqual(sorted(found), [(k, k + 1) for k in range(299)])

    def test_surfaces_that_only_touch_stay_one_piece(self):
        # also where rounding has moved a corner a little
        adapter._load_blender()
        import unwrap
        random, compared, real = np.random.default_rng(5), [], unwrap._reach

        def reach(these, others):
            compared.append(len(these))
            return real(these, others)
        y, x = (grid.ravel()[:, None, None] for grid in np.mgrid[:9, :9])
        halves = np.array([[(0, 0), (1, 0), (0, 1)], [(1, 1), (0, 1), (1, 0)]])
        tiles = np.concatenate([np.concatenate((x, y), 2) + half for half in halves]) @ [[0.08, 0.06], [-0.06, 0.08]]
        for off in (0, 4e-7):
            moved, label = tiles + random.uniform(-off, off, tiles.shape), np.zeros(len(tiles), int)
            with mock.patch.object(unwrap, "_reach", reach):
                self.assertIs(unwrap._unfold(moved, label, np.zeros((0, 2), int)), label)       # so all stays as it was
        self.assertLess(compared[0], 700)           # of 13041 pairs only those whose boxes meet

    def test_needles_that_meet_in_a_point_are_not_all_compared(self):
        adapter._load_blender()
        import unwrap
        turn = np.linspace(0, 2 * np.pi, 3001)
        rim = np.c_[np.cos(turn), np.sin(turn)] * 0.1
        needles = np.stack((0 * rim[1:], rim[:-1], rim[1:]), 1)
        fold = np.array([[(0, 0), (1, 0), (0, 1)], [(0.2, 0.2), (1, 1), (0, 1)]])
        flat, label = np.concatenate((needles, needles, fold)), np.repeat([0, 1, 2], [3000, 3000, 2])
        real, compared = unwrap._reach, []

        def reach(these, others):
            compared.append(len(these))
            return real(these, others)
        with mock.patch.object(unwrap, "_reach", reach):
            self.assertEqual(unwrap._overlaps(flat, label).tolist(), [[6000, 6001]])
            one = sum(compared) // 2
            self.assertGreater(one, 500_000)            # a cap of a few thousand sides is looked at
            self.assertLess(max(compared), 300_000)     # but not all at once, which takes much memory
            del compared[:]
            with mock.patch.object(unwrap, "MOST_NEAR", 4_000_000):         # enough for one of them
                unwrap._overlaps(flat, label)
            self.assertLess(sum(compared), 1.1 * one)
            del compared[:]
            with mock.patch.object(unwrap, "MOST_NEAR", 100_000):
                self.assertEqual(unwrap._overlaps(flat, label).tolist(), [[6000, 6001]])
            self.assertEqual(compared, [1, 1])

    def test_a_dense_piece_is_compared_within_the_limit(self):
        # 20,000 small triangles and two that lie on each other: most of them never meet
        adapter._load_blender()
        import unwrap
        y, x = (grid.ravel()[:, None, None] for grid in np.mgrid[:100, :100])
        halves = np.array([[(0, 0), (1, 0), (0, 1)], [(1, 1), (0, 1), (1, 0)]])
        tiles = np.concatenate([np.concatenate((x, y), 2) + half for half in halves]) / 100
        flat = np.concatenate((tiles, tiles[:1] + (1.5, 0), tiles[:1] + (1.505, 0)))
        with mock.patch.object(unwrap, "MOST_NEAR", 15 * len(flat)):
            self.assertEqual(unwrap._overlaps(flat, np.zeros(len(flat), int)).tolist(), [[20000, 20001]])

    def test_the_longest_border_decides_what_goes_back(self):
        # the long one and the thin one lie on each other, and each is held by one side: one as long as it, one short
        adapter._load_blender()
        import unwrap
        flat = np.array([[(0, 0), (4, 0), (4, -4)], [(-1, 0.3), (-1, 0.8), (-3, 0)],
                         [(0, 0), (4, 0), (4, 1)], [(-1, 0.3), (-1, 0.8), (6, 0.3)]]) / 10
        pairs = np.array([(0, 1), (0, 2), (1, 3)])          # the first two hang together
        for turn in range(3):
            for way in (1, -1):
                rolled = np.roll(flat, turn, 1)
                self.assertEqual(unwrap._unfold(rolled, np.zeros(4, int), pairs[:, ::way]).tolist(), [0, 0, 0, 1])
                self.assertEqual(unwrap._unfold(rolled[::-1], np.zeros(4, int), 3 - pairs[:, ::way]).tolist(),
                                 [0, 1, 1, 1])
        # also where the one beside it is so thin that all its corners lie on the side between them
        flat[:2] = np.array([[(0, 0), (4, 0), (4, -1e-5)], [(-1, 0.3), (-1, 0.8), (-30, 0)]]) / 10
        for turn in range(3):
            label = unwrap._unfold(np.roll(flat, turn, 1), np.zeros(4, int), pairs)
            self.assertEqual(label.tolist(), [0, 0, 0, 1], turn)
        # a border is as long as all of its sides: two of 3 hold the second triangle, and one of 4 the last
        flat = np.array([[(0, 0), (3, 0), (0, -3)], [(0, 0), (3, 0), (0, 3)], [(0, 0), (0, 3), (-3, 0)],
                         [(5, -1), (5, 3), (8, 0)], [(5, -1), (5, 3), (1, 1)]]) / 10
        pairs = np.array([(0, 2), (2, 3), (0, 1), (1, 2), (3, 4)])
        self.assertEqual(unwrap._unfold(flat, np.zeros(5, int), pairs).tolist(), [0, 0, 0, 0, 1])

    def test_the_last_digits_do_not_decide_what_is_cut(self):
        # two that are equal up to a rounding lie on each other: the first one stays, on every system
        adapter._load_blender()
        import unwrap
        large, small = np.array([[(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (0, -0.5)]])
        for flat, want in (((large, large * (1 + 1e-12), small), [0, 1, 0]),
                           ((large, small, small * (1 + 1e-12)), [0, 0, 1])):
            pairs = np.array([(2, 0), (2, 1), (1, 0)])[[0, 1] if want[1] else [0, 2]]
            self.assertEqual(unwrap._unfold(np.array(flat), np.zeros(3, int), pairs).tolist(), want)

    def test_a_strip_under_a_sheet_is_cut_and_not_the_sheet(self):
        # A hole in the sheet would hold the strip, with no gap between them. The sides of the strip are longer, but the
        # hole has more of them. It does not matter which of the two has more triangles.
        adapter._load_blender()
        import unwrap

        def squares(wide, high, side):
            y, x = (grid.ravel()[:, None, None] for grid in np.mgrid[:high, :wide])
            halves = np.array([[(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 1), (0, 1)]])
            return (np.stack([np.concatenate((x, y), 2) + half for half in halves], 1) * side).reshape(-1, 3, 2)
        sheet, strip = squares(16, 8, 0.5), squares(7, 1, 1.0) + (4.3, 1.6)
        fine = squares(112, 16, 1 / 16) + (4.3, 1.6)
        for first, second in ((sheet, strip), (strip, sheet), (sheet, fine), (fine, sheet)):
            flat = np.concatenate((first, second)) / 12
            spots, corners = np.unique(flat.reshape(-1, 2).round(6), axis=0, return_inverse=True)
            pairs = unwrap.Shape.pieces(SimpleNamespace(corners=corners.reshape(-1, 3)), flat)[1]
            over = (np.arange(len(flat)) < len(first)) == (first is sheet)
            # far away from there, the end of the strip and a corner of the sheet hang together
            ends = [np.flatnonzero(over)[0], np.flatnonzero(~over)[-1]]
            label = unwrap._unfold(flat, np.zeros(len(flat), int), np.concatenate((pairs, [ends])))
            self.assertEqual(label.max(), 1)
            self.assertEqual(len(set(label[over])), 1)
            under = flat[~over].min(1)[:, 0] * 12 < 8           # where the sheet ends
            np.testing.assert_array_equal(label[~over] != label[over][0], under)

    def test_a_sliver_across_a_sheet_does_not_shred_it(self):
        # one needle over 400 triangles, and a triangle beside the sheet that is folded back over their common side
        adapter._load_blender()
        import unwrap
        y, x = (grid.ravel()[:, None, None] for grid in np.mgrid[:20, :20])
        halves = np.array([[(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 1), (0, 1)]])
        sheet = np.concatenate([np.concatenate((x, y), 2) + half for half in halves]) / 20
        for odd in ([(0.01, 0.02), (0.99, 0.97), (0.99, 0.98)], [(0.05, 0), (0, 0), (0.05, 0.03)]):
            flat = np.concatenate((sheet, [odd]))
            spots, corners = np.unique(flat.reshape(-1, 2).round(6), axis=0, return_inverse=True)
            pairs = unwrap.Shape.pieces(SimpleNamespace(corners=corners.reshape(-1, 3)), flat)[1]
            label = unwrap._unfold(flat, np.zeros(len(flat), int), np.concatenate((pairs, [(0, len(sheet))])))
            self.assertEqual(label.tolist(), [0] * len(sheet) + [1])

    def test_a_deep_stack_is_cut_only_so_far(self):
        # 300 tiny triangles on one place make 44,850 pairs
        adapter._load_blender()
        import unwrap
        flat = np.tile(np.array([[(0, 0), (1e-4, 0), (0, 1e-4)]]), (300, 1, 1))
        pairs, label = np.c_[:299, 1:300], np.zeros(300, int)
        self.assertEqual(len(np.unique(unwrap._unfold(flat, label, pairs))), 300)
        some = mock.patch.object(unwrap, "MOST_OVER", 1000)
        with some, mock.patch.object(unwrap, "_sheets", wraps=unwrap._sheets) as cut:
            self.assertGreater(len(np.unique(unwrap._unfold(flat, label, pairs))), 1)
        self.assertEqual(len(cut.call_args.args[1]), 1000)

    def test_what_lies_on_a_part_is_gone_through_only_once(self):
        # A needle over 400 triangles, and beside each of the 400 below them. It is turned down, and asked for again by
        # every one of those.
        adapter._load_blender()
        import unwrap
        count, looked, real = 400, [], collections.defaultdict

        class Looked(set):
            def __iter__(self):
                looked.append(len(self))
                return super().__iter__()
        needle = np.array([[(0, 0.5), (count, 0.5), (count, 0.502)]])
        shapes = [[(0, 0), (0.8, 0), (0, 1)], [(0, 0), (0.8, 0), (0, -1)], [(0.1, -0.1), (0.4, -0.1), (0.1, -0.5)]]
        every = np.arange(count)
        above, below, small = (np.array([shape]) + np.c_[every, 0 * every][:, None] for shape in shapes)
        above[0, 2, 1] = 2          # the largest, so it comes first
        flat = np.concatenate((above, below, small, needle)) / count
        pairs = np.concatenate((np.c_[every, every + count], np.c_[every[1:], every[:-1]] + count,
                                np.c_[every + count, 0 * every + 3 * count]))
        with mock.patch.object(unwrap.collections, "defaultdict", lambda kind: real(Looked if kind is set else kind)):
            label = unwrap._unfold(flat, np.zeros(len(flat), int), pairs)
        self.assertEqual(label[:2 * count].tolist(), [0] * 2 * count)
        self.assertEqual(label.max(), count + 1)            # the needle, and the small ones that hang on nothing
        self.assertLessEqual(sum(looked), 4 * count)

    def test_the_sheets_of_a_fold_are_told_apart(self):
        adapter._load_blender()
        import unwrap
        # a row in which each lies on the next, three that all lie on each other, and two that lie on nothing
        pairs = np.array([(0, 1), (3, 2), (1, 2), (6, 5), (7, 6), (5, 7)])
        one, two, again, last, none, *three, other = unwrap._sheets(9, pairs).tolist()
        self.assertEqual((one, two, none, other), (again, last, 0, 0))
        self.assertEqual(len({one, two, none, *three}), 6)

    def test_a_cut_runs_along_the_shortest_sides(self):
        # Ten times as wide as deep: the first square is held by a short side, and the last one by a long one.
        adapter._load_blender()
        import unwrap
        with mock.patch.object(unwrap, "CELLS", 1):
            shape, _, flat = self.laid_out(np.multiply(self.slit(0.1), (10, 1, 1)), 128, 2, True)
        label = shape.pieces(flat)[0]
        self.assertEqual(np.flatnonzero(label == label[0]).tolist(), [0, 1])
        self.assertEqual(label.max(), 1)

    def beside_a_slab(self, *strips):
        """These strips around a slab of 4 by 4, all of them apart."""
        return np.concatenate([plate(0, 4.0, -10), *(np.add(strip, (12 * n, 0, 0)) for n, strip in enumerate(strips))])

    def straightened(self, triangles, size=512, gap=8):
        """The surface, its layout in rows, and the one with its bent pieces cut."""
        import unwrap
        shape, _, rows = self.laid_out(triangles, size, gap, True)
        return shape, rows, unwrap.straighten(shape, rows, size, gap)

    def test_bent_strips_are_cut_so_that_the_map_gets_full(self):
        adapter._load_blender()
        import unwrap
        for name, (strip, parts) in STRIPS.items():
            with self.subTest(name=name), mock.patch.object(unwrap, "_sides", wraps=unwrap._sides) as parted:
                shape, rows, cut = self.straightened(self.beside_a_slab(strip, strip, strip))
                for _, label, pairs, *_ in (call.args for call in parted.call_args_list):
                    np.testing.assert_array_equal(*label[pairs].T)          # what is cut stays so
                self.assertGreater(unwrap.used(cut), 2.3 * unwrap.used(rows))       # 1.5 times as many pixels each way
                before, label = (shape.pieces(flat)[0] for flat in (rows, cut))
                self.assertEqual(before.max() + 1, 4)
                self.assertEqual(label.max() + 1, 1 + 3 * parts)
                self.assertEqual(label[0], label[1])            # the slab stays whole
                self.assertEqual(np.count_nonzero(label == label[0]), 2)
                # all grow alike, and none comes out mirrored
                areas = [np.linalg.det(flat[:, 1:] - flat[:, :1]) for flat in (rows, cut)]
                self.assertLess(np.ptp(areas[1] / areas[0]), 1e-3 * np.mean(areas[1] / areas[0]))
                self.assertEqual(len(unwrap._overlaps(cut, label)), 0)
                wide, tall = np.subtract(*unwrap._boxes(cut, label)[::-1]).T
                self.assertTrue((wide > tall - 1e-6).all())         # each part is turned to lie
                # the boxes keep their gap, from each other and from the edges of the picture
                low, high = (rows * 512 for rows in unwrap._boxes(cut, label))
                self.assertGreater(low.min(), 7.99)
                self.assertLess(high.max(), 504.01)
                for one, two in itertools.combinations(range(len(low)), 2):
                    self.assertGreater(np.maximum(low[one] - high[two], low[two] - high[one]).max(), 7.99)

    def test_the_last_digits_do_not_decide_where_a_strip_is_cut(self):
        # Another system rounds them otherwise. The square in the corner is as near to one arm as to the other, and all
        # parts are equally long.
        adapter._load_blender()
        import unwrap
        corner = np.concatenate([ribbon(line) for line in ([(0.1, 0), (8, 0)], [(0, 0), (0.1, 0)], [(0, 0), (0, 7.9)])])
        shape, rows, cut = self.straightened(self.beside_a_slab(corner, corner, corner))
        spots, own = np.unique(rows.reshape(-1, 2), axis=0, return_inverse=True)
        random = np.random.default_rng(0)
        for _ in range(5):
            moved = (spots + random.uniform(-1e-13, 1e-13, spots.shape))[own.ravel()].reshape(rows.shape)
            np.testing.assert_allclose(unwrap.straighten(shape, moved, 512, 8), cut, atol=1e-7)

    def test_what_is_not_worth_a_seam_is_not_cut(self):
        adapter._load_blender()
        import unwrap
        frame, rim = STRIPS["a frame"][0], STRIPS["a rim"][0]
        for name, triangles in (("a slab", self.beside_a_slab()), ("a box", np.array(crate((0, 0, 0), (1, 1, 1)))),
                                ("bars", self.beside_a_slab(*[ribbon([(0, 0), (8, 0)])] * 3)),
                                ("a wide frame", self.beside_a_slab(ribbon([(0, 0), (0, 5), (5, 5), (5, 0)], 1, True))),
                                ("a small rim", self.beside_a_slab(rim * 0.03)),
                                ("a frame alone, whose longest side stays as long", frame)):
            with self.subTest(name=name), mock.patch.object(unwrap, "_turn", wraps=unwrap._turn) as turned:
                self.assertTrue(self.straightened(triangles)[2] is None)
                self.assertEqual(turned.call_count > 1, name.startswith("a frame"))         # nor is it tried
        shape, _, rows = self.laid_out(self.beside_a_slab(), 512, 8, True)
        with mock.patch.object(unwrap, "_fit", side_effect=AssertionError("packed again")):
            self.assertIsNone(unwrap.straighten(shape, rows, 512, 8))
        shape, _, rows = self.laid_out(self.beside_a_slab(*[frame] * 3), 512, 8, True)
        with mock.patch.object(unwrap, "_fit", return_value=None):          # no room for so many parts and gaps
            self.assertIsNone(unwrap.straighten(shape, rows, 512, 8))
        # where the gap asked for does not fit beside so many parts, it gets no smaller for them
        for name in ("an L", "a rim"):
            path, gaps = self.gltf(self.beside_a_slab(*[STRIPS[name][0]] * 3)), []
            for way in (unwrap.straighten, lambda *asked: None):
                with mock.patch.object(unwrap, "straighten", way):
                    gaps.append(self.bake(path, layout="new", gap=16)["mesh"]["props"]["gap"])
            self.assertEqual(*gaps)

    def test_a_wide_gap_makes_fewer_parts(self):
        adapter._load_blender()
        import unwrap
        shape, _, rows = self.laid_out(self.beside_a_slab(*[STRIPS["a rim"][0]] * 3), 512, 8, True)
        parts = [shape.pieces(unwrap.straighten(shape, rows, 512, gap))[0].max() for gap in (1, 8, 24)]
        self.assertEqual(parts, [48, 24, 24])           # sixteen lines around each rim, or eight
        # the gap around the whole piece is saved as well
        shape, _, rows = self.laid_out(self.beside_a_slab(*[STRIPS["several bends"][0]] * 3), 512, 8, True)
        self.assertEqual(shape.pieces(unwrap.straighten(shape, rows, 512, 24))[0].max(), 18)

    def test_small_pieces_beside_bent_strips_are_left_alone(self):
        # each of them would be worth it, but all together they waste less than a tenth of the surface
        adapter._load_blender()
        import unwrap
        for count, parts in ((12, 1), (16, 2)):
            small = np.concatenate([np.add(STRIPS["an L"][0] * 0.05, (k, 0, 20)) for k in range(count)])
            shape, _, rows = self.laid_out(
                np.concatenate((self.beside_a_slab(*[STRIPS["an L"][0]] * 3), small)), 2048, 1, True)
            cut = unwrap.straighten(shape, rows, 2048, 1)
            self.assertEqual(shape.pieces(cut)[0].max() + 1, 1 + 3 * 2 + count * parts)

    def test_many_bent_pieces_are_all_cut(self):
        # none of them takes much of the map, and equal ones go the same way: in the file they differ by a rounding
        adapter._load_blender()
        import unwrap
        for name, count, size in (("an L", 201, 2048), ("a frame", 160, 1024)):
            strip, parts = STRIPS[name]
            shape, rows, cut = self.straightened(
                np.concatenate([np.add(strip, (k % 15 * 12, 0, k // 15 * 12)) for k in range(count)]), size, 2)
            self.assertEqual(shape.pieces(rows)[0].max() + 1, count)
            self.assertEqual(shape.pieces(cut)[0].max() + 1, count * parts)
            self.assertGreater(unwrap.used(cut), 8 * unwrap.used(rows))

    def test_a_piece_is_looked_at_once(self):
        adapter._load_blender()
        import unwrap
        strips = [STRIPS[name][0] for name in ("sixteen sides", "an L", "a frame")]
        for name, triangles, gap, seen in (
                ("a rim that stays whole", self.beside_a_slab(STRIPS["a rim"][0]), 64, [128] * 3),
                ("parts that are straight", self.beside_a_slab(*strips), 2, [32 + 4 + 8] * 3),
                ("nothing that is bent", self.beside_a_slab(), 2, [])):
            shape, _, rows = self.laid_out(triangles, 512, 2, True)
            with self.subTest(name=name), mock.patch.object(unwrap, "_sides", wraps=unwrap._sides) as parted:
                unwrap.straighten(shape, rows, 512, gap)
                self.assertEqual([len(call.args[0]) for call in parted.call_args_list], seen)

    def test_the_end_of_a_strip_is_no_part(self):
        # An L of four squares across, with one short arm: the squares at its ends are nearer to the line across it than
        # to the one along it.
        adapter._load_blender()
        y, x = (grid.ravel() for grid in np.mgrid[:20, :80])
        here = (x < 4) | (y < 4)
        corner = np.concatenate([np.add(plate(0, 0.1, 0), (0.1 * a, 0, 0.1 * b)) for a, b in zip(x[here], y[here])])
        shape, rows, cut = self.straightened(self.beside_a_slab(corner, corner, corner), gap=2)
        self.assertEqual(shape.pieces(rows)[0].max() + 1, 4)
        label = shape.pieces(cut)[0]
        self.assertEqual(label.max() + 1, 1 + 3 * 2)
        self.assertGreater(np.bincount(label)[1:].min(), 120)           # of the 768 triangles of each

    def test_triangles_that_all_sides_hold_are_cut_too(self):
        # Two lie on each other at the end of an L, as a sheet with a front and a back has. The larger two are a part of
        # their own, in which no triangle has a free side.
        adapter._load_blender()
        import unwrap
        strip = STRIPS["an L"][0][:, :, [0, 2]]
        for tip in ((8.05, -0.05), (9.5, 4)):
            tip = [[(8, 0), tip, (8, -0.1)]] * 2
            slab = [[(20, 0), (24, 0), (24, 4)], [(20, 0), (24, 4), (20, 4)]]
            flat = np.concatenate((strip, slab, tip)) / 24
            corners = np.unique(flat.reshape(-1, 2).round(6), axis=0, return_inverse=True)[1].reshape(-1, 3)
            shape = SimpleNamespace(corners=corners)
            shape.pieces = functools.partial(unwrap.Shape.pieces, shape)
            self.assertEqual(shape.pieces(flat)[0].max(), 1)
            cut = unwrap.straighten(shape, flat, 512, 4)
            low, high = (rows * 512 for rows in unwrap._boxes(cut, shape.pieces(cut)[0]))
            self.assertGreater(low.min(), 3.99)
            self.assertLess(high.max(), 508.01)
            self.assertGreater(unwrap.used(cut), 2 * unwrap.used(flat))

    def test_a_wide_ring_that_wins_nothing_gets_no_seams(self):
        # beside two Ls, whose arms decide how large everything gets
        adapter._load_blender()
        corner, ring = STRIPS["an L"][0], ribbon(ROUND * 4, 1.3, closed=True) / 2
        shape, _, cut = self.straightened(self.beside_a_slab(corner, corner, ring)[2:])
        self.assertEqual(shape.pieces(cut)[0].max() + 1, 2 * 2 + 1)

    def test_a_cut_layout_is_taken_only_where_it_is_fuller_in_the_end(self):
        # Blender's packer may have filled the empty boxes with other pieces
        adapter._load_blender()
        import bake
        import unwrap
        path = self.gltf(self.beside_a_slab(*[STRIPS["an L"][0]] * 3))
        with mock.patch.object(unwrap, "pack", wraps=unwrap.pack) as packed:
            props = self.bake(path, layout="new")["mesh"]["props"]
        self.assertEqual((props["pieces"], props["gap"], props["shared_pixels"], "warnings" in props), (7, 2, 0, False))
        self.assertEqual(packed.call_count, 2)
        real, made = unwrap.straighten, []

        def cut(*asked):
            made.append(real(*asked))
            return made[-1]
        for full, shared, pieces in ((1.22, (0, 0), 7), (1.2, (0, 0), 4), (2, (0, 1), 4), (2, (1, 1), 7),
                                     (2, (3, 1), 7)):
            with (self.subTest(full=full, shared=shared), mock.patch.object(unwrap, "straighten", cut),
                  mock.patch.object(unwrap, "pack", lambda shape, copy, flat, *asked, **more: flat),
                  mock.patch.object(unwrap, "used", lambda flat: full if flat is made[-1] else 1),
                  mock.patch.object(bake, "shared_pixels", side_effect=shared)):
                props = self.bake(path, layout="new")["mesh"]["props"]
                self.assertEqual((props["pieces"], props["shared_pixels"]), (pieces, shared[pieces == 7]))

    def test_no_seam_shows_where_a_rim_is_cut(self):
        # a round rim with a soft run of colours and bumps, as it is and mirrored, seen along the sides of its triangles
        adapter._load_blender()
        import unwrap
        size, lists = np.linspace(0, 1, 128), {"images": [], "textures": [{"source": 0}, {"source": 1}]}
        across, down = np.meshgrid(size, size)
        for rows in (np.rint(np.dstack((across, down, (across + down) / 2)) * 255).astype(np.uint8), waves(128)):
            data = io.BytesIO()
            Image.fromarray(rows).save(data, "PNG")
            lists["images"] += self.inside(data.getvalue())["images"]
        rim = STRIPS["a rim"][0]
        skin = {**self.core(baseColorTexture={"index": 0}, roughnessFactor=0.1), "normalTexture": {"index": 1}}
        strip = self.beside_a_slab(rim)[::-1]           # the rim comes first
        flat = strip.reshape(-1, 3)[:, [0, 2]]
        nodes = {}, {"scale": [-1, 1, 1], "translation": [20, 0, 0]}
        path = self.scene((strip, skin, {"NORMAL": [(0, 1, 0)] * len(flat), "TEXCOORD_0": flat / 10 + 0.5}),
                          nodes=[{"mesh": 0, **node} for node in nodes], **lists)
        own = np.repeat(np.arange(len(rim)), 9)
        shares = [np.roll((part, 1 - part, 0), turn) for turn in range(3) for part in (0.2, 0.5, 0.8)]
        shares = np.tile(shares, (len(rim), 1))
        off, pieces = [], []
        for way in (unwrap.straighten, lambda *asked: None):
            with mock.patch.object(unwrap, "straighten", way):
                result = self.bake(path, layout="new", size=512, gap=8)
            pieces.append(result["mesh"]["props"]["pieces"])
            for turn in (np.eye(3), np.diag([-1, 1, 1])):
                before, after = (self.viewed(file, own, shares, turn) for file in (path, result["mesh"]["path"]))
                off.append((abs(after.step - before.step)[:, :3].max(), degrees(after.way, before.way).max()))
        cut, whole = np.max(off[:2], 0), np.max(off[2:], 0)
        self.assertGreater(pieces[0], pieces[1] + 3)
        self.assertLess(cut[0], 1)          # of 255, and of the degrees that the bumps point elsewhere
        self.assertLess(cut[1], 1)
        self.assertTrue((cut <= whole).all(), (cut, whole))             # since the rim has more pixels now

    def test_pieces_are_packed_fuller_than_in_rows(self):
        size, gap = 128, 2
        shape, copy, rows = self.laid_out(self.angles(4), size, gap)
        import bpy
        import unwrap
        boxes = unwrap.pack(shape, copy, rows, size, gap, outlines=False)
        # whatever is chosen, active or set in the scene by then must not matter
        bpy.context.scene.tool_settings.use_uv_select_sync = False
        copy.data.uv_layers.active = copy.data.uv_layers.new(name="other")
        for parts in (copy.data.vertices, copy.data.edges, copy.data.polygons):
            parts.foreach_set("select", [False] * len(parts))
        other = bpy.data.objects.new("other", bpy.data.meshes.new("other"))
        bpy.context.scene.collection.objects.link(other)
        unwrap._only(other)
        outlines, again = (unwrap.pack(shape, copy, rows, size, gap, outlines=True) for _ in range(2))
        np.testing.assert_array_equal(outlines, again)
        self.assertGreater(unwrap.used(boxes), 1.1 * unwrap.used(rows))         # 1.22 on a Mac
        self.assertGreater(unwrap.used(outlines), 1.2 * unwrap.used(boxes))     # at least 2.0
        for flat in (boxes, outlines):
            self.assertTrue(((flat >= 0) & (flat <= 1)).all())
            label = shape.pieces(flat)[0]
            self.assertEqual(len(np.unique(label)), 4)
            new, old = (np.linalg.det(spots[:, 1:] - spots[:, :1]) for spots in (flat, rows))
            grown = new / old           # with their signs: a piece that comes out mirrored would mirror its bumps
            self.assertGreater(grown.min(), 0)
            self.assertLess(np.ptp(grown), 0.001 * grown.mean())
            owner = np.full((size, size), -1)
            for number, x, y in unwrap._cover(flat * size - 0.5):
                owner[y, x] = label[number]
            for one, two in ((owner[1:], owner[:-1]), (owner[:, 1:], owner[:, :-1])):       # a pixel lies between
                self.assertFalse(((one >= 0) & (two >= 0) & (one != two)).any())

    def test_a_packed_layout_is_taken_only_where_it_is_better(self):
        # Blender's packer is replaced by answers whose worth is known, in a picture of 100 pixels with a gap of 4
        shape, _, rows = self.laid_out(self.angles(4), 100, 4)
        import unwrap
        rows = rows * 0.5
        first, second, best = rows * 1.2, rows * 1.3, rows * 1.4

        def pack(boxes, *outlines, flat=rows, shape=shape):
            """The layout that comes out, and the margins in pixels that the packer was asked for."""
            asked, answers = [], [boxes, *outlines]

            def answer(copy, places, how, method, margin):
                self.assertIs(places, flat)         # each time from the start
                self.assertEqual((how, method), ("CONCAVE", "ADD") if asked else ("AABB", "FRACTION"))
                asked.append(round(margin * 100, 4))
                return answers[len(asked) - 1]
            with mock.patch.object(unwrap, "_repack", answer):
                return unwrap.pack(shape, None, flat, 100, 4, outlines=bool(outlines)), asked
        # a hundredth more has to be won, and all of it has to lie in the picture
        for better, taken in ((rows * 1.004, False), (rows * 1.006, True), (rows * 0.9, False), (best, True),
                              (best - 0.1, False), (best + 0.5, False), (rows * np.nan, False)):
            packed, asked = pack(better)
            self.assertIs(packed, better if taken else rows)
            self.assertEqual(asked, [2])
        # the margin grows with the pieces, so the second is smaller, but a hair larger than this growth asks for
        packed, asked = pack(rows, first, second)
        self.assertIs(packed, second)
        self.assertEqual(asked, [2, 2, 1.675])
        self.assertIs(pack(rows, second, rows * 1.305)[0], second)          # hardly better
        for nothing in (rows * 0, rows * np.nan):           # no area, so there is no second margin to ask for
            packed, asked = pack(rows, nothing, rows)
            self.assertIs(packed, rows)
            self.assertEqual(asked, [2, 2])
        # How far the gap that comes out is from 4. At 0.25 too wide it costs a hundredth of the picture, and a second
        # call may win that; at a hundredth of a pixel too narrow it counts as kept.
        for times, calls in ((1.07, 2), (1.05, 1), (0.9988, 1), (0.98, 2)):
            self.assertEqual(len(pack(rows, rows * times, rows)[1]), 1 + calls, times)
        # the first lies outside, and the second has a gap of 4 * 1.005 * 1.3 / 1.4, which is too narrow
        self.assertIs(pack(rows, best + 0.5, second)[0], rows)
        self.assertIs(pack(best, second, second)[0], best)          # the fuller one of both ways
        self.assertIs(pack(second, best, best)[0], best)
        # how much of their boxes a triangle and a square fill together, by the side of the square
        for side, tries in ((0.95, 2), (1.05, 1)):          # 0.74 and 0.76
            pieces = np.array([[(0, 0), (1, 0), (0, 1)], [(2, 0), (2 + side, 0), (2 + side, side)],
                               [(2, 0), (2 + side, side), (2, side)]]) * 0.1
            part = SimpleNamespace(place=np.eye(4), points=np.pad(pieces.reshape(-1, 2), ((0, 0), (0, 1))),
                                   corners=np.arange(9).reshape(-1, 3))
            asked = pack(pieces, pieces, flat=pieces, shape=unwrap.Shape([part]))[1]
            self.assertEqual(len(asked), tries, side)
        line = rows[:, [0, 1, 1]]
        with np.errstate(all="raise"):          # surfaces that all have lost their room
            self.assertIs(pack(line, line, flat=line)[0], line)

    def test_outlines_are_tried_only_where_they_can_help(self):
        adapter._load_blender()
        import bake
        import unwrap
        angles, tried, both = self.gltf(self.angles(4), name="angles.gltf"), [], ["AABB", "CONCAVE"]

        def note(copy, flat, how, *asked):      # only what is asked for: outlines take their time
            tried.append(how)
            return flat
        for path, quality, most, want in ((CUBE, "finest", 256, ["AABB"]), (angles, "draft", 256, ["AABB"]),
                                          (angles, "fast", 256, ["AABB"]), (angles, "clean", 256, ["AABB"]),
                                          (angles, "finest", 4, both), (angles, "finest", 3, ["AABB"])):
            with (self.subTest(path=os.path.basename(path), quality=quality, most=most),
                  mock.patch.dict(bake.RAYS, dict.fromkeys(bake.RAYS, 1)),
                  mock.patch.object(unwrap, "MOST_OUTLINES", most), mock.patch.object(unwrap, "_repack", note),
                  mock.patch.object(unwrap, "straighten", return_value=None)):          # it would ask a second time
                tried.clear()
                self.bake(path, quality=quality)
                self.assertEqual(tried, want)

    @shaded
    def test_a_packed_layout_that_shares_pixels_is_not_taken(self):
        adapter._load_blender()
        import bake
        import unwrap
        real, results = unwrap.pack, []
        path = self.scene((plate(0), {}), (plate(0.3), {}))         # one shades the other

        def stacked(shape, copy, flat, *asked, **more):
            real(shape, copy, flat, *asked, **more)
            return flat[[0, 1, 0, 1]]

        def apart(shape, copy, flat, *asked, **more):
            return flat * 0.4 + np.reshape([(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)], (4, 1, 2))
        for other, times in ((lambda shape, copy, flat, *asked, **more: flat, 1), (stacked, 2), (apart, 2)):
            with (mock.patch.object(unwrap, "pack", other),
                  mock.patch.object(bake, "shared_pixels", wraps=bake.shared_pixels) as counted):
                results.append(self.bake(path, layout="new"))
            self.assertEqual(counted.call_count, times)         # that takes long for large maps
        plain, stacked, apart = (result["mesh"]["props"] for result in results)
        self.assertEqual((stacked["shared_pixels"], stacked["pieces"]), (0, 2))
        self.assertEqual(stacked, plain)
        for name in ("mesh", "maps"):       # and to have tried it leaves no trace in the bake
            files = []
            for result in results:
                with open(result[name]["path"], "rb") as f:
                    files.append(f.read())
            self.assertEqual(files[0], files[1])
            self.assertNotEqual(files[0], files[2])
        self.assertEqual((apart["shared_pixels"], apart["pieces"]), (0, 4))         # counted again
        with mock.patch.object(unwrap, "pack", other), mock.patch.object(bake, "shared_pixels", side_effect=(7, 3)):
            self.assertEqual(self.bake(path, layout="new")["mesh"]["props"]["shared_pixels"], 3)

    @shaded
    def test_a_skipped_strip_beside_a_drawn_piece_is_caught(self):
        # with a margin in the bake itself, the neighbour's margin covers a thin strip and hides that it is missing
        adapter._load_blender()
        import bake
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        wide, strip = square * (0.5, 1), square * (3 / 128, 1) + (0.5, 0)
        clear = {"alphaMode": "BLEND"}
        path = self.scene((plate(0), {}, {"TEXCOORD_0": wide}), (plate(1), clear, {"TEXCOORD_0": strip}))
        self.assertEqual(self.bake(path, gap=8)["mesh"]["props"]["layout"], "kept")
        real, done, which = bake._target, [], 0

        def skip(material, picture):
            real(material, picture)
            done.append(material)
            if len(done) == which:
                material.node_tree.nodes.active.select = False
        for which in (1, 2):            # whichever of the two materials is the strip's
            del done[:]
            with mock.patch.object(bake, "_target", skip), self.assertRaisesRegex(RuntimeError, "were not drawn"):
                adapter.bake_model(path, {**self.QUICK, "gap": 8}, tempfile.mkdtemp(dir=self.tmp))

    def test_the_layout_can_be_kept_or_made_new_on_request(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        dull, rough = self.core(roughnessFactor=0.2), self.core(roughnessFactor=1)
        fresh = self.bake(self.scene((plate(0), dull, {"TEXCOORD_0": square})), layout="new")["mesh"]["props"]
        self.assertEqual((fresh["layout"], fresh["reason"]), ("new", "a new layout was asked for"))
        self.assertEqual(fresh["shared_pixels"], 0)
        self.assertIn("gap", fresh)
        # two halves of a model laid on one place on purpose, as mirrored parts often are
        path = self.scene((plate(0), dull, {"TEXCOORD_0": square}), (plate(1, 1, 5), rough, {"TEXCOORD_0": square}))
        self.assertEqual(self.bake(path)["mesh"]["props"]["layout"], "new")
        result = self.bake(path, layout="keep")
        props = result["mesh"]["props"]
        self.assertEqual((props["layout"], "reason" in props, "gap" in props), ("kept", False, False))
        self.assertGreater(props["shared_pixels"], 5000)            # the run says how much lies twice
        model, values = read_glb(result["mesh"]["path"])
        for mesh in model["meshes"]:
            part = mesh["primitives"][0]
            places = values(part["attributes"]["TEXCOORD_0"])[values(part["indices"]).ravel()]
            np.testing.assert_allclose(places, square, atol=1e-6)
        seen = self.texels(result)              # on the surface itself one of the two won, whichever was drawn last
        self.assertLessEqual(set(self.maps(result)["roughness"][seen.row, seen.column].tolist()), {51, 255})
        alone = self.bake(self.scene((plate(0), dull, {"TEXCOORD_0": square})))
        self.assertEqual(alone["mesh"]["props"]["shared_pixels"], 0)
        one_place = self.scene((plate(0), dull, {"TEXCOORD_0": square}), (plate(1), rough, self.ONE_SPOT))
        self.assertEqual(self.bake(one_place, layout="keep")["mesh"]["props"]["layout"], "kept")
        for layers, said in (({}, "no layout"), ({"TEXCOORD_0": square + 0.2}, "outside")):
            out = tempfile.mkdtemp(dir=self.tmp)
            with self.assertRaisesRegex(adapter.Stop, said) as caught:
                adapter.bake_model(self.scene((plate(0), dull, layers)), {**self.QUICK, "layout": "keep"}, out)
            self.assertEqual((caught.exception.code, os.listdir(out)), ("model.layout-unusable", []))

    def test_too_many_pieces_for_the_maps_are_refused(self):
        many = [np.array(self.LEFT) * 0.5 + (x, y, 0) for x in range(140) for y in range(140)]
        self.assertEqual(self.refused(self.gltf(many), "model.too-many-pieces", "maps of this size"),
                         "choose a larger size")

    def test_a_replaced_layout_is_told_in_a_warning(self):
        square = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1}
        twice = self.scene((plate(0), {}, square), (plate(1), self.core(roughnessFactor=0.5), square))
        said = "the model's own layout was replaced: "
        mixed = "10404 pixels are used by surfaces that look different there"
        cases = ((twice, "auto", [said + mixed]),
                 (self.scene((plate(0), {}, square), (plate(1), {}), name="half.gltf"), "auto",
                  [said + "a part has no layout"]),
                 (twice, "new", None),                                          # as the user asked
                 (twice, "keep", [mixed + ", so one can show the look of another; choose the layout auto or new"]),
                 (self.scene((plate(0), {}, square), name="clean.gltf"), "auto", None),
                 (self.scene((plate(0), {}), name="bare.gltf"), "auto", None))  # it had none that could be replaced
        for path, layout, want in cases:
            with self.subTest(path=os.path.basename(path), layout=layout):
                result = self.bake(path, layout=layout)
                self.assertEqual(result["mesh"]["props"].get("warnings", "no such key"), want or "no such key")
                self.assertNotIn("warnings", result["maps"]["props"])           # or it would be printed twice

    def test_pieces_without_a_pixel_are_told_in_a_warning(self):
        small, large = np.array([(2.1, 2.1), (2.3, 2.1), (2.1, 2.3)]) / 128, [(0.2, 0.2), (0.9, 0.2), (0.2, 0.9)]
        for count, want in ((1, "1 piece, 50.0% of the surface, is"), (2, "2 pieces, 66.7% of the surface, are")):
            with self.subTest(count=count):
                loose = [np.array(self.LEFT) + (0, 0, n) for n in range(count + 1)]
                spots = np.concatenate([small + (n / 16, 0) for n in range(count)] + [large])
                props = self.bake(self.gltf(loose, uvs=spots))["mesh"]["props"]
                self.assertEqual((props["layout"], props["tiny_pieces"]), ("kept", count))
                self.assertEqual(props["warnings"], [f"{want} too small for a pixel of the maps and may show the "
                                                     "colour around; choose a larger size"])

    def warned(self, path, **settings):
        return self.bake(path, **settings)["mesh"]["props"].get("warnings", [])

    def test_lost_detail_is_told_in_a_warning(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        colour, one = self.core(baseColorTexture={"index": 0}), {"TEXCOORD_0": square}
        said = ("a part of this model gets {} times fewer pixels in the maps than its own pictures have for it, so "
                "fine detail is lost; ")
        choose = said + "choose the size {} to keep most of it"
        never = said + "the size 8192 keeps more of it, but not all"
        other = self.core(baseColorTexture={"index": 0, "texCoord": 1})
        cases = {
            "64 times": ((1024, 1024), colour, one, {}, choose.format("about 64", 2048)),
            "2048 leaves just 2 times": ((4096, 2048), colour, one, {}, choose.format("about 512", 2048)),
            "2048 leaves a hair more": ((4096, 2056), colour, one, {}, choose.format("about 514", 4096)),
            "just 2 times": ((256, 128), colour, one, {}, None),
            "a hair more": ((257, 128), colour, one, {}, choose.format("about 2.0", 2048)),
            "more than that": ((256, 154), colour, one, {}, choose.format("about 2.4", 2048)),
            "a tiny picture": ((4, 4), colour, one, {}, None),
            "larger maps": ((512, 512), colour, one, {"size": 512}, None),      # maps of 128 would lose detail
            # the picture is read through a layout of its own, where the plate has a quarter of the room
            "another layout": ((1024, 1024), other, {**one, "TEXCOORD_1": square / 2}, {"layout": "keep"},
                               choose.format("about 16", 2048))}
        for name, (size, skin, layers, settings, want) in cases.items():
            with self.subTest(name=name):
                path = self.scene((plate(0), skin, layers), **self.inside(png("white", size)))
                self.assertEqual(self.warned(path, **settings), [want] if want else [])
        # a picture that repeats shows its pixels again and again; one that stops at its edge has none beyond it
        tiled = (plate(0), colour, {"TEXCOORD_0": square * 32 - 8})
        for name, sampler, want in (("repeats", {}, never), ("stops", {"wrapS": 33071, "wrapT": 33071}, choose)):
            with self.subTest(name=name):
                inside = {**self.inside(png("white", (1024, 1024))), "samplers": [sampler]}
                inside["textures"][0]["sampler"] = 0
                notes = [note for note in self.warned(self.scene(tiled, **inside)) if "fewer pixels" in note]
                self.assertEqual(len(notes), 1)
                self.assertTrue(notes[0].endswith(want.format(0, 2048).split("; ")[1]), notes)

    def test_every_picture_that_goes_into_the_maps_can_lose_detail(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        pictures = [self.inside(png("white", size))["images"][0] for size in ((1024, 1024), (256, 256))]
        fine, coarse, lit = {"index": 0}, {"index": 1}, [1, 1, 1]
        shine, apart = self.core(metallicRoughnessTexture=fine), {"index": 0, "texCoord": 1}
        small = {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [0.25, 0.25]}}}
        cases = {
            "the bumps alone": ({"normalTexture": fine}, {}, "64"),
            "bumps on a layout of their own": ({"normalTexture": apart}, {}, "16"),
            "bumps through a transform of their own": ({"normalTexture": small}, {}, "4.0"),
            "bumps that stop at their edge": ({"normalTexture": {"index": 2, "texCoord": 2}}, {}, "100"),
            "the bumps have more than the colour": ({"normalTexture": fine, **self.core(baseColorTexture=coarse)}, {},
                                                    "64"),
            "the colour has more than the bumps": ({"normalTexture": coarse, **self.core(baseColorTexture=fine)}, {},
                                                   "64"),
            "a glow": ({"emissiveTexture": fine, "emissiveFactor": lit}, {}, "64"),
            "the shine": (shine, {}, "64"),
            "the shade": ({"occlusionTexture": fine}, {"occlusion": "keep"}, "64"),
            "the shade has more than the shine": ({"occlusionTexture": fine, **self.core(
                metallicRoughnessTexture=coarse)}, {"occlusion": "keep"}, "64"),
            # what is not in the maps loses nothing in them
            "a shade that the setting leaves out": ({"occlusionTexture": fine}, {}, None),
            "a glow without light": ({"emissiveTexture": fine}, {}, None),
            "bumps that stay": ({"normalTexture": fine, "extensions": {"KHR_materials_anisotropy": {}}}, {}, None),
            "a glow that stays": ({"emissiveTexture": {"index": 3}, "emissiveFactor": lit}, {}, None),
            "the picture of glass": ({"extensions": {"KHR_materials_transmission": {
                "transmissionFactor": 1, "transmissionTexture": fine}}}, {}, None),
            "bumps without a layout": ({"normalTexture": {"index": 0, "texCoord": 3}}, {}, None)}
        places = {"TEXCOORD_0": square, "TEXCOORD_1": square / 2, "TEXCOORD_2": (square - 0.1) / 0.8 * 3 - 1}
        for name, (skin, settings, want) in cases.items():
            with self.subTest(name=name):
                path = self.scene((plate(0), skin, places), images=[*pictures, {"uri": "data:image/png;base64,AAAA"}],
                                  samplers=[{"wrapS": 33071, "wrapT": 33071}],
                                  textures=[{"source": 0}, {"source": 1}, {"source": 0, "sampler": 0}, {"source": 2}])
                notes = [note for note in self.warned(path, layout="keep", **settings) if "fewer pixels" in note]
                self.assertEqual([re.search("gets about ([0-9.]+) times", note)[1] for note in notes],
                                 [want] if want else [])

    def test_only_the_part_that_loses_most_is_told(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * (0.4, 0.8) + 0.05
        pictures = [self.inside(png("white", size))["images"][0] for size in ((512, 512), (1024, 1024), (256, 256))]
        parts = [(plate(n), self.core(baseColorTexture={"index": n}), {"TEXCOORD_0": square * (0.7, 1) + (n / 3, 0)})
                 for n in range(3)]
        path = self.scene(*parts, images=pictures, textures=[{"source": n} for n in range(3)])
        notes = self.warned(path)
        self.assertEqual(len(notes), 1)
        self.assertIn("about 64 times", notes[0])

    def test_the_advice_about_detail_fits_the_size(self):
        # pairs of the pixels that a part has now and its share of the maps
        for size, parts, want in ((1024, [], None), (1024, [(0.0, 0.5)], None), (1024, [(2 ** 24, 0.5)], "size 4096"),
                                  (2048, [(2 ** 24, 0.5)], "size 4096"), (4096, [(2 ** 24, 0.5)], None),
                                  (2048, [(2 ** 26, 0.5)], "size 8192"), (4096, [(2 ** 26, 0.5)], "size 8192"),
                                  (4096, [(2 ** 28, 0.5)], "8192 keeps more of it, but not all"),
                                  (8192, [(2 ** 28, 0.5)], "even the largest size loses some of it"),
                                  (1024, [(2 ** 20, 0.5)], None), (1024, [(1.2 * 2 ** 20, 0.5)], "about 2.4 times"),
                                  (1024, [(1.2 * 2 ** 20, 0.5)], "size 2048"), (1024, [(2 ** 22, 0.5)], "size 2048"),
                                  (1024, [(1.1 * 2 ** 22, 0.5)], "size 4096"),      # 2048 would leave 2.2 times
                                  (1024, [(5 * 2 ** 20, 0.5)], "about 10 times"),
                                  # a part without room has one pixel at most, and no size mends that
                                  (1024, [(100.0, 0.0)], "about 100 times"),
                                  (1024, [(100.0, 0.0)], "8192 keeps more of it, but not all"),
                                  (1024, [(1000.0, 0.0)], "about 1000 times"),
                                  (1024, [(1001.0, 0.0)], "more than 1000 times"),
                                  (1024, [(1e60, 0.5)], "more than 1000 times")):
            with self.subTest(size=size, parts=parts):
                note = adapter._blurred(parts, size)
                self.assertEqual(note is None, want is None)
                self.assertIn(want or "", note or "")

    def test_different_materials_on_the_same_pixels_are_told_in_a_warning(self):
        # squares of 64 and 32 pixels around one place
        large = (np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 64 + 8) / 128
        small = (np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 32 + 24) / 128
        dot = np.array([(2, 1.9), (3.4, 2.2), (2.2, 3.4)]) / 128
        dull, rough = self.core(roughnessFactor=0.2), self.core(roughnessFactor=1)
        mixed, said = " used by surfaces that look different there", (", so one can show the look of another; "
                                                                      "choose the layout auto or new")

        def on(height, skin, spots):
            return plate(height), skin, {"TEXCOORD_0": spots}
        above = np.array(self.LEFT) + (0, 0, 1)
        cases = {"two materials": ([on(0, dull, small), on(1, rough, small)], "1024 pixels are"),
                 # the first two share 4,096 pixels, but look the same
                 "a smaller third": ([on(0, dull, large), on(1, dull, large), on(2, rough, small)],
                                     "1024 pixels are"),
                 "one pixel": ([([self.LEFT], dull, {"TEXCOORD_0": dot}), ([above], rough, {"TEXCOORD_0": dot})],
                               "1 pixel is"),
                 "the same but for the name": ([on(n, {**dull, "name": f"{n}"}, large) for n in range(2)], None),
                 "no material and an empty one": ([on(0, None, large), on(1, {}, large)], None),
                 "a line, which is not drawn": ([([self.LINE], rough, {"TEXCOORD_0": large[:3]}), on(0, dull, large),
                                                 on(1, dull, large)], None),
                 "side by side": ([on(0, dull, large), on(1, rough, small + 0.5)], None)}
        for name, (parts, want) in cases.items():
            with self.subTest(name=name):
                path = self.scene(*parts)
                result = self.bake(path, layout="keep")["mesh"]["props"]
                self.assertEqual(result.get("warnings", []), [want + mixed + said] if want else [])
                self.assertEqual(result["shared_pixels"] > 0, name != "side by side")
                self.assertEqual(self.own(path)[1], want + mixed if want else result["shared_pixels"])
        # the advice helps
        path = self.scene(*cases["two materials"][0])
        for layout in ("auto", "new"):
            self.assertFalse([note for note in self.warned(path, layout=layout) if "look of another" in note])
        # a new layout can leave a pixel shared inside one piece, and then this advice would lead nowhere
        import glb
        spots = np.concatenate((small, small)).reshape(-1, 3, 2) * (1, -1) + (0, 1)
        for layout, told in (("keep", True), ("auto", False), ("new", False)):
            note = adapter._mixed(glb.Model(path), np.ones(4, bool), spots, {"size": 128, "layout": layout})
            self.assertEqual(note is not None, told)

    def test_a_corner_without_a_place_in_the_picture_hides_no_lost_detail(self):
        # the first part has a corner that is far away; the second is sound
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        skin, inside = self.core(baseColorTexture={"index": 0}), self.inside(png("white", (1024, 1024)))
        fair = [note for note in self.warned(self.scene((plate(0), skin, {"TEXCOORD_0": square}),
                                                        (plate(1), skin, {"TEXCOORD_0": square}), **inside),
                                             layout="new")
                if "fewer pixels" in note]
        self.assertRegex(fair[0], r"gets about \d\d\d times")
        hurt = square.copy()
        hurt[0, 0] = 1e30
        path = self.scene((plate(0), skin, {"TEXCOORD_0": hurt}), (plate(1), skin, {"TEXCOORD_0": square}), **inside)
        with self.strict():
            notes = [note for note in self.warned(path) if "fewer pixels" in note]
        self.assertEqual(len(notes), 1)
        self.assertIn("gets more than 1000 times fewer", notes[0])

    LOOKS_ALIKE = {
        "both sides": ({}, {"doubleSided": True}),
        "notes of its own": ({}, {"extras": {"a": 1}}),
        "an empty core": ({}, {"pbrMetallicRoughness": {}}),
        "defaults": ({}, {"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 1,
                                                   "roughnessFactor": 1}, "alphaMode": "OPAQUE"}),
        "a whole number": ({"pbrMetallicRoughness": {"roughnessFactor": 1, "baseColorFactor": [1, 0, 0, 1]}},
                           {"pbrMetallicRoughness": {"roughnessFactor": 1.0, "baseColorFactor": [1.0, 0.0, 0, 1]}}),
        "defaults of a picture": ({"occlusionTexture": {"index": 0}},
                                  {"occlusionTexture": {"index": 0, "strength": 1, "texCoord": 0, "extensions": {
                                      "KHR_texture_transform": {"offset": [0, 0], "rotation": 0, "scale": [1, 1]}}}}),
        "two textures of one image": ({"occlusionTexture": {"index": 0}}, {"occlusionTexture": {"index": 1}}),
        "two names of one file": ({"occlusionTexture": {"index": 0}}, {"occlusionTexture": {"index": 2}}),
        "the default filter": ({"occlusionTexture": {"index": 0}}, {"occlusionTexture": {"index": 7}}),
        "a picture without its layout": ({}, {"occlusionTexture": {"index": 3, "texCoord": 5, "strength": 0.5}}),
        "a clear colour that is not see-through": ({}, {"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.5]}}),
        "a cutoff that cuts nothing": ({"alphaMode": "BLEND"}, {"alphaMode": "BLEND", "alphaCutoff": 0.2}),
        "the default cutoff": ({"alphaMode": "MASK"}, {"alphaMode": "MASK", "alphaCutoff": 0.5}),
        "values the old kind hides": tuple(
            {"extensions": {"KHR_materials_pbrSpecularGlossiness": more},
             "pbrMetallicRoughness": {"roughnessFactor": rough}}
            for more, rough in (({}, 0.1), ({"glossinessFactor": 1, "specularFactor": [0, 0, 0]}, 0.9))),
        "glass that lets nothing through": ({}, {"extensions": {"KHR_materials_transmission": {
            "transmissionFactor": 0, "transmissionTexture": {"index": 0}}}}),
        "glass with an empty picture": tuple({"extensions": {"KHR_materials_transmission": {
            "transmissionFactor": 0.5, **more}}} for more in ({}, {"transmissionTexture": {"index": None}})),
        "empty glass": ({}, {"extensions": {"KHR_materials_transmission": None}})}

    def alike(self, one, other):
        """A model whose two parts lie on each other in the layout, each with a material of its own."""
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1}
        spots["TEXCOORD_1"] = spots["TEXCOORD_0"][::-1]
        images = [self.inside(png(colour))["images"][0] for colour in ("white", "red")]
        textures = [{"source": 0}, {"source": 0, "sampler": 0}, {"source": 2}, {"source": 1},
                    *({"source": 0, "sampler": n} for n in (1, 2, 3, 4)), {"sampler": 0}]
        samplers = [{"wrapS": 10497, "wrapT": 10497}, {"wrapS": 33071}, {"wrapT": 33648}, {"magFilter": 9728},
                    {"magFilter": 9729}]
        return self.scene((plate(0), one, spots), (plate(1), other, spots), textures=textures, samplers=samplers,
                          images=[*images, {**images[0], "name": "again"}])

    def tells_apart(self, one, other):
        """What is told of these two materials on the same place, without a bake."""
        adapter._load_blender()
        import bake
        import glb
        import unwrap
        model = glb.Model(self.alike(one, other))
        model.vet()
        shape = unwrap.Shape(model.parts)
        flat = bake.own_layout(model, shape, 128, True)[0]
        return adapter._mixed(model, shape.whole, flat, {"size": 128, "layout": "keep"})

    def test_materials_that_give_the_same_maps_are_not_told_apart(self):
        for name, pair in self.LOOKS_ALIKE.items():
            with self.subTest(name=name):
                self.assertIsNone(self.tells_apart(*pair))

    def test_materials_that_give_other_maps_are_told_apart(self):
        old = "KHR_materials_pbrSpecularGlossiness"

        def core(**one):
            return lambda **other: (self.core(**one), self.core(**other))

        def picture(**more):        # the same picture, read in another way
            return ({"occlusionTexture": {"index": 0}}, {"occlusionTexture": {"index": 0, **more}})

        def turn(**more):
            return picture(extensions={"KHR_texture_transform": more})

        def texture(number):
            return ({"occlusionTexture": {"index": 0}}, {"occlusionTexture": {"index": number}})

        def extra(name, one, other):
            return ({"extensions": {name: one}}, {"extensions": {name: other}})
        glass, half = "KHR_materials_transmission", {"transmissionFactor": 0.5}
        cases = {
            "colour": core()(baseColorFactor=[1, 0, 0, 1]), "metal": core()(metallicFactor=0),
            "roughness": core()(roughnessFactor=0.5),
            "picture of the colour": core(baseColorTexture={"index": 0})(baseColorTexture={"index": 3}),
            "no picture of the colour": core()(baseColorTexture={"index": 0}),
            "glow": ({}, {"emissiveFactor": [1, 0, 0]}),
            "picture of the metal": core()(metallicRoughnessTexture={"index": 0}),
            "another picture of the metal": core(metallicRoughnessTexture={"index": 0})(
                metallicRoughnessTexture={"index": 3}),
            "picture of the shade": ({}, {"occlusionTexture": {"index": 0}}),
            "strength": picture(strength=0.5), "layout": picture(texCoord=1), "moved": turn(offset=[0.5, 0]),
            "turned": turn(rotation=1), "scaled": turn(scale=[2, 1]), "layout of the move": turn(texCoord=1),
            "image": texture(3), "stops across": texture(4), "mirrored down": texture(5), "sharp": texture(6),
            "see-through": ({}, {"alphaMode": "BLEND"}), "cut": ({"alphaMode": "BLEND"}, {"alphaMode": "MASK"}),
            "cutoff": ({"alphaMode": "MASK"}, {"alphaMode": "MASK", "alphaCutoff": 0.2}),
            "opacity": ({"alphaMode": "BLEND"}, {"alphaMode": "BLEND", **self.core(baseColorFactor=[1, 1, 1, 0.5])}),
            "the old kind": ({}, {"extensions": {old: {}}}),
            "gloss is not roughness": (self.core(metallicFactor=0, roughnessFactor=0.2),
                                       {"extensions": {old: {"glossinessFactor": 0.2}}}),
            "how glossy": extra(old, {}, {"glossinessFactor": 0.5}),
            "colour of the old kind": extra(old, {}, {"diffuseFactor": [1, 0, 0, 1]}),
            "picture of the old kind": extra(old, {}, {"diffuseTexture": {"index": 0}}),
            "picture of the gloss": extra(old, {}, {"specularGlossinessTexture": {"index": 0}}),
            "glass": ({}, {"extensions": {glass: half}}),
            "how clear": extra(glass, half, {"transmissionFactor": 1}),
            "picture of the glass": extra(glass, half, {**half, "transmissionTexture": {"index": 0}}),
            "another picture of the glass": extra(glass, *({**half, "transmissionTexture": {"index": n}}
                                                           for n in (0, 3))),
            "a picture for a graphics card": extra(glass, half, {**half, "transmissionTexture": {"index": 8}})}
        for name, pair in cases.items():
            with self.subTest(name=name):
                self.assertIn("look different", self.tells_apart(*pair) or "")

    def own(self, path, size=128, **more):
        """What the bake says of the model's own layout, without a bake: the places or None, and what goes with it."""
        adapter._load_blender()
        import bake
        import glb
        import unwrap
        model = glb.Model(path)
        model.vet()
        return bake.own_layout(model, unwrap.Shape(model.parts), size, **more)

    def cells(self, count, low, high):
        """A square from low to high, in pixels of 128, as count by count cells of two triangles: their places."""
        steps = np.linspace(low, high, count + 1) / 128
        x, y = (grid.ravel() for grid in np.meshgrid(np.arange(count), np.arange(count)))
        a, b, c, d = (np.stack((steps[x + right], steps[y + up]), 1) for right, up in ((0, 0), (1, 0), (1, 1), (0, 1)))
        return np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))

    def sheet(self, spots, height=0, skin=None, **more):
        """A part of a scene that lies in space as it does in its layout."""
        spots = np.reshape(spots, (-1, 2))
        return np.insert(spots, 1, height, 1).reshape(-1, 3, 3), skin or {}, {"TEXCOORD_0": spots, **more}

    def test_auto_keeps_a_layout_that_serves(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        same, there = {"TEXCOORD_0": square}, {"TEXCOORD_0": square, "TEXCOORD_1": square}
        red, blue = np.tile([1, 0, 0, 1], (6, 1)), np.tile([0, 0, 1, 1], (6, 1))
        painted, white = {**same, "COLOR_0": red}, {**same, "COLOR_0": np.ones((6, 4))}
        palette = {"TEXCOORD_0": np.repeat([(0.25, 0.25), (0.75, 0.75)], 3, 0)}
        on_itself = {"TEXCOORD_0": np.tile(square[:3], (2, 1))}
        rolled = np.roll(square.reshape(2, 3, 2), 1, 1).reshape(-1, 2)
        turned = {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [0.5, 0.5]}}}
        elsewhere = self.core(baseColorTexture={"index": 0, "texCoord": 1})
        strip = {"TEXCOORD_0": square * (1 / 8 / 128, 1) + (64.4375 / 128, 0)}
        differ = "^[0-9]+ pixels are used by surfaces that look different there$"
        cases = {
            "mirrored halves": ([(plate(0), {}, same), (plate(1), {}, same)], None),
            "a turned picture": ([(plate(0), self.core(baseColorTexture=turned), same)], None),
            "materials with the same maps": ([(plate(0), {}, same), (plate(1), {"doubleSided": True}, same)], None),
            "a picture on another layout": ([(plate(0), elsewhere, there)], None),
            "corners painted white": ([(plate(0), {}, white), (plate(1), {}, same)], None),
            "both red": ([(plate(0), {}, painted), (plate(1), {}, painted)], None),
            "both red behind a line": ([([self.LINE], {}, {"TEXCOORD_0": square[:3]}), (plate(0), {}, painted),
                                        (plate(1), {}, painted)], None),        # nobody draws the line
            "red on blue": ([(plate(0), {}, painted), (plate(1), {}, {**same, "COLOR_0": blue})], differ),
            "red on blue in one part": ([(plate(0), {}, {**on_itself, "COLOR_0": [*red[:3], *blue[3:]]})], differ),
            "two materials": ([(plate(0), {}, same), (plate(1), self.core(roughnessFactor=0.2), same)], differ),
            "one picture at the same places": ([(plate(n), elsewhere, there) for n in range(2)], None),
            "one picture through two sets": ([(plate(0), elsewhere, there),
                                              (plate(1), self.core(baseColorTexture={"index": 0}), there)], None),
            "with other first corners": ([(plate(0), elsewhere, there), (np.roll(plate(1), 1, 1), elsewhere,
                                                                         {name: rolled for name in there})], None),
            "one picture at other places": ([(plate(0), elsewhere, there),
                                             (plate(1), elsewhere, {**there, "TEXCOORD_1": square * (-1, 1) + (1, 0)})],
                                            differ),
            "a part without a layout": ([(plate(0), {}, same), (plate(1), {})], "^a part has no layout$"),
            "outside": ([(plate(0), {}, {"TEXCOORD_0": square + 0.2})], "^5 corners lie outside the picture$"),
            "single places": ([(plate(0), {}, palette)], "^2 surfaces have no room in the layout$"),
            "partly single places": ([(plate(0), {}, same), (plate(1), {}, palette)], "^2 surfaces have no room"),
            # in pixels: a middle at 64.5, and the nearest pass 0.125 beside it
            "between all passes": ([(plate(0), {}, strip)], "^the layout is smaller than a pixel at this size$"),
            "on a pass of fast": ([(plate(0), {}, {name: spots + (0.125 / 128, 0) for name, spots in strip.items()})],
                                  None)}
        for name, (parts, why) in cases.items():
            with self.subTest(name=name):
                flat, found = self.own(self.scene(*parts, **self.inside(png("white"))))
                self.assertEqual(flat is None, bool(why), found)
                if why:
                    self.assertRegex(found, why)
        # draft has fewer passes, and none of them meets the last one
        self.assertEqual(self.bake(self.scene(*cases["on a pass of fast"][0]))["mesh"]["props"]["layout"], "new")

    def test_a_layout_is_judged_by_all_that_the_maps_read(self):
        # two plates on one place, and one of the numbers that the maps read is a hair larger on the second
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        info = {"index": 0, "texCoord": 1}
        clear, glass = {"alphaMode": "BLEND"}, {"transmissionFactor": 0.5, "transmissionTexture": info}
        pictures = {"colour": self.core(baseColorTexture=info), "values": self.core(metallicRoughnessTexture=info),
                    "occlusion": {"occlusionTexture": info},
                    "glass": {"extensions": {"KHR_materials_transmission": glass}}}
        cases = {**{f"number {k} of the tint": (clear, "COLOR_0", k, 1 / 512) for k in range(4)},
                 **{f"number {k} of the place in the picture of the {name}": (skin, "TEXCOORD_1", k, 2e-5)
                    for name, skin in pictures.items() for k in range(2)},
                 "an opacity that is not used": ({}, "COLOR_0", 3, None),
                 "a place that no picture is read from": ({}, "TEXCOORD_1", 0, None)}
        for name, (skin, key, k, most) in cases.items():
            lists = {"TEXCOORD_0": square, "TEXCOORD_1": square, "COLOR_0": np.full((6, 4), 0.5)}
            for more, kept in ((0.8 * (most or 1), True), (1.2 * (most or 1), most is None)):
                moved = {**lists, key: lists[key] + np.eye(lists[key].shape[1])[k] * more}
                with self.subTest(name=name, more=more):
                    path = self.scene((plate(0), skin, lists), (plate(1), skin, moved), **self.inside(png("white")))
                    self.assertEqual(self.own(path)[0] is not None, kept)
        # a place far beyond all pictures prints no warning with a path of this machine
        lists = {"TEXCOORD_0": square, "TEXCOORD_1": square * 1e36}
        path = self.scene((plate(0), pictures["colour"], lists), (plate(1), pictures["colour"], lists),
                          **self.inside(png("white")))
        with self.strict():
            self.assertIsNotNone(self.own(path)[0])

    def test_a_pixel_is_shared_where_two_surfaces_lie_on_all_four_points_around_its_middle(self):
        adapter._load_blender()
        import bake
        skin, whole = self.core(baseColorFactor=[1, 0, 0, 1]), self.cells(1, 0, 128)
        for wide, shared in ((0.3, 0), (0.6, 90)):      # how far two sheets overlap, on the line of middles at 64.5
            left, right = (whole * (end - start, 90) / 128 + np.divide((start, 10), 128)
                           for start, end in ((10, 64.5 + wide / 2), (64.5 - wide / 2, 120)))
            path = self.scene(self.sheet(left), self.sheet(right, 1, skin))
            with self.subTest(wide=wide):
                self.assertEqual(self.own(path, keep=True)[1], shared)
                self.assertEqual(self.own(path)[1], f"{shared} pixels are used by surfaces that look different there"
                                 if shared else 0)
        # small triangles count as large ones do, and cells of any size leave out no pixel and count none twice
        for count in (8, 40, 80, 200):
            spots = self.cells(count, 40, 64)
            with self.subTest(count=count):
                self.assertEqual(self.own(self.scene(self.sheet(spots), self.sheet(spots, 1, skin)))[1],
                                 "576 pixels are used by surfaces that look different there")
        for count in (1, 8, 25, 40, 50, 60, 80, 96, 100, 120, 240):
            times = bake.around(np.tile(self.cells(count, 40, 64), (2, 1, 1)), 128, bake.BESIDE)
            with self.subTest(count=count):
                self.assertEqual(((times > 1).sum(), times.max()), (576, 2))
        # where one triangle holds more pixels than are looked at in one go
        path = self.scene(self.sheet(whole), self.sheet(whole, 1, skin))
        self.assertEqual(self.own(path, 1024)[1], "1048576 pixels are used by surfaces that look different there")
        # a surface that ends 0.2 of a pixel beside a middle misses one of the four points, whichever side it lies on
        for turn in range(4):
            along = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)])[turn] / np.sqrt(2)
            across = along[::-1] * (-1, 1)
            a, b, c, d = (64.5 + along * far + across * side for far, side in ((-9, -9), (0.2, -9), (0.2, 9), (-9, 9)))
            times = bake.around(np.array([(a, b, c), (a, c, d)]) / 128, 128, bake.BESIDE)
            with self.subTest(turn=turn):
                self.assertEqual((times[63, 64], bake.around(whole, 128, bake.BESIDE).min()), (0, 1))

    def test_the_pixels_of_a_large_triangle_come_in_portions(self):
        adapter._load_blender()
        import bake
        import unwrap
        spots = np.random.default_rng(3).random((40, 3, 2)) * 60
        whole, parts = (list(unwrap._cover(spots, *most)) for most in ((), (50,)))
        self.assertEqual(len(whole), 1)
        self.assertGreater(len(parts), len(whole[0][0]) // 110)         # a portion ends with a whole row of a triangle
        self.assertLessEqual(max(len(number) for number, _, _ in parts), 50 + 60)
        for one, other in zip(whole[0], map(np.concatenate, zip(*parts))):
            np.testing.assert_array_equal(one, other)
        # two triangles of two million pixels each; what lies on their common side belongs to nobody
        found = [len(number) for number, _, _ in bake._cover(self.cells(1, 0, 128) * 2048 - 0.5)]
        self.assertEqual(sum(found), 2048 * 2047)
        self.assertLessEqual(max(found), 1_000_000 + 2048)

    def test_pixels_that_look_different_are_counted_in_turns_where_all_at_once_take_too_much_memory(self):
        adapter._load_blender()
        import bake
        whole, seen, parts = bake._apart, [], []

        def turn(rows, spots, chosen, size):
            seen.append((len(rows), int(chosen.sum())))
            return whole(rows, spots, chosen, size)
        # Three pairs of sheets. One pair differs in the material, one in two numbers of the tint, one in nothing.
        smooth, white = self.core(roughnessFactor=0.2), (1, 1, 1, 1)
        for n, (skin, tint) in enumerate((({}, white), (smooth, white), ({}, white), ({}, (0.5, 0.25, 1, 1)),
                                          ({}, white), ({}, white))):
            spots = self.cells(1, 4 + 40 * (n // 2), 34 + 40 * (n // 2))
            parts.append(self.sheet(spots, n, skin, COLOR_0=np.tile(tint, (6, 1))))
        # what is found is not looked at again, and when all is found, the last number is not asked
        for some, held, turns in ((parts, bake.MOST_HELD, [(3, 2700)]), (parts, 5400, [(2, 2700), (1, 900)]),
                                  (parts, 1, [(1, 2700), (1, 1800), (1, 900)]), (parts[:4], 1, [(1, 1800), (1, 900)])):
            with self.subTest(turns=turns), mock.patch.object(bake, "MOST_HELD", held), \
                    mock.patch.object(bake, "_apart", turn):
                del seen[:]
                self.assertEqual(self.own(self.scene(*some))[1],
                                 "1800 pixels are used by surfaces that look different there")
                self.assertEqual(seen, turns)

    @shaded
    def test_counting_pixels_takes_no_more_time_than_it_has_to(self):
        adapter._load_blender()
        import bake
        import unwrap
        real, rng = unwrap._cover, np.random.default_rng(4)
        # thin triangles, upright and lying down: the same pixels, but few rows to go through
        sides = np.repeat([(0.01, 0.5), (0.5, 0.01)], 200, 0)[:, None]
        thin = rng.random((400, 1, 2)) * 0.5 + rng.random((400, 3, 2)) * sides
        want, rows = np.zeros((128, 128), int), []
        for _, x, y in real(thin * 128 - 0.5):
            np.add.at(want, (127 - y, x), 1)

        def counted(spots, *most):
            rows.append(np.ptp(spots[:, :, 1], 1).sum())
            return real(spots, *most)
        with mock.patch.object(unwrap, "_cover", counted):
            np.testing.assert_array_equal(bake.covers(thin, 128), want)
        self.assertLess(sum(rows), 400 * 0.01 * 128)
        # of a clean layout one of the four points is enough, and a thousand triangles tell that a pass meets it
        plane = self.cells(60, 10, 100)
        with mock.patch.object(bake, "covers", wraps=bake.covers) as asked:
            self.assertEqual(bake.shared_pixels(plane, 128), 0)
            self.assertEqual(asked.call_count, 1)
            self.assertTrue(bake.meets(plane, 128, bake.picture_looks(4)))
            self.assertEqual([len(call.args[0]) for call in asked.call_args_list[1:]], [1000] * 4)
        # but all are asked before it says that no pass meets anything: here only the last one is met
        whole = self.cells(1, 0, 128)
        between = np.tile(whole * (0.05 / 128, 0.8) + (64.475 / 128, 0.1), (600, 1, 1))
        small = np.array([[(2, 1.9), (3.4, 2.2), (2.2, 3.4)]]) / 128
        self.assertFalse(bake.meets(between, 128, bake.picture_looks(4)))
        self.assertTrue(bake.meets(np.concatenate((between, small)), 128, bake.picture_looks(4)))
        # and the largest is among the first, wherever it stands in the file
        for spots, count in ((np.concatenate((between, whole)), 502), (np.concatenate((whole, between)), 1000)):
            with mock.patch.object(bake, "covers", wraps=bake.covers) as asked:
                self.assertTrue(bake.meets(spots, 128, bake.picture_looks(4)))
            self.assertEqual([len(call.args[0]) for call in asked.call_args_list], [count] * 4)
        # what is shared is counted once, for the number in the reply and for the looks
        path = self.scene(self.sheet(plane), self.sheet(plane, 1, self.core(roughnessFactor=0.2)))
        with mock.patch.object(bake, "covers", wraps=bake.covers) as asked:
            self.assertRegex(self.own(path)[1], "look different there$")
        self.assertEqual(asked.call_count, 4 + 4)

    def test_a_line_over_two_surfaces_makes_no_pixel_shared(self):
        # the strip lies on one of the four points of each pixel in its column, so it shares none of them with the sheet
        whole = self.cells(1, 0, 128)
        strip = self.sheet(whole * (0.06 / 128, 1) + (64.2 / 128, 0), 1, self.core(roughnessFactor=0.2))
        line = ([self.LINE], {}, {"TEXCOORD_0": np.reshape(whole[:1], (-1, 2))})
        flat, shared = self.own(self.scene(self.sheet(whole), strip, line))
        self.assertIsNotNone(flat, shared)
        self.assertGreater(shared, 8000)

    def test_glass_counts_for_nothing_without_a_fresh_shade(self):
        # clear glass and none on one place give the same maps, but for the shade; the picture of the glass is damaged
        whole, glass = self.cells(1, 8, 120), "KHR_materials_transmission"
        skins = [{"extensions": {glass: more}} for more in ({}, {"transmissionFactor": 1})]
        path = self.scene(*(self.sheet(whole, n, skin) for n, skin in enumerate(skins)))
        for occlusion, layout in (("none", "kept"), ("keep", "kept"), ("bake", "new")):
            with self.subTest(occlusion=occlusion):
                self.assertEqual(self.bake(path, occlusion=occlusion)["mesh"]["props"]["layout"], layout)
        skins[1]["extensions"][glass]["transmissionTexture"] = {"index": 0}
        path = self.scene(self.sheet(whole, 0, skins[1]), **self.inside(b"no picture"))
        self.bake(path, occlusion="none")
        self.refused(path, "picture.unreadable", occlusion="bake")

    def test_the_margin_follows_the_gap_that_was_found(self):
        adapter._load_blender()
        import bake
        plates = [(np.array(plate(n)) * (1, 1, 1 / 9), {}) for n in range(30)]
        with mock.patch.object(bake, "maps", wraps=bake.maps) as drawn:
            props = self.bake(self.scene(*plates), layout="new", gap=32)["mesh"]["props"]
        self.assertLess(props["gap"], 16)
        self.assertEqual(drawn.call_args.args[2], max(1, props["gap"] // 2))

    def test_a_plane_in_even_cells_is_drawn_on_its_own_layout(self):
        # each cell is one pixel, so every middle lies on a side between two triangles, where nobody counts it
        plane = self.cells(128, 0, 128)
        path = self.scene(self.sheet(plane))
        for layout in ("keep", "auto"):
            with self.subTest(layout=layout):
                props = self.bake(path, layout=layout)["mesh"]["props"]
                self.assertEqual([props.get(name) for name in ("layout", "shared_pixels", "tiny_pieces", "warnings")],
                                 ["kept", 0, 0, None])

    def test_places_packed_as_whole_numbers_are_told_as_such(self):
        # as some programs pack a model: 0 to 1000, and a transform on each picture that makes 0 to 1 of it
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        info = {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [0.001, 0.001]}}}

        def model(*spots, **more):
            lists = {"P": self.packed(np.reshape(plate(0), (-1, 3)))}
            lists.update({f"U{n}": self.packed(rows, kind, **more) for n, (rows, kind) in enumerate(spots)})
            parts = [{"attributes": {"POSITION": "P", "TEXCOORD_0": f"U{n}"}, "material": 0} for n in range(len(spots))]
            return self.assemble("packed.gltf", lists, parts, materials=[self.core(baseColorTexture=info)],
                                 extensionsUsed=["KHR_mesh_quantization"], **self.inside(png("white")))
        why = "the places in the layout are packed as whole numbers, which only the transform of each picture unpacks"
        for keep in (False, True):
            self.assertEqual(self.own(model((square * 1000, "<u2")), keep=keep), (None, why))
            for spots in ([(square * 1000, "<f4")], [(square, "<u2"), (square * 1000, "<f4")]):
                self.assertIn("corners lie outside", self.own(model(*spots), keep=keep)[1])
        for sound in (model((square, "<u2")), model((square * 65535, "<u2"), normalized=True)):
            self.assertEqual(self.own(sound)[1], 0)         # these lie in the picture

    def test_keep_warns_of_everything_that_looks_different(self):
        import glb
        import unwrap
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        red, blue = np.tile([1, 0, 0, 1], (6, 1)), np.tile([0, 0, 1, 1], (6, 1))
        same, there = {"TEXCOORD_0": square}, {"TEXCOORD_0": square, "TEXCOORD_1": square}
        elsewhere = self.core(baseColorTexture={"index": 0, "texCoord": 1})
        on_itself = {"TEXCOORD_0": np.tile(square[:3], (2, 1)), "COLOR_0": [*red[:3], *blue[3:]]}
        cases = {"two plates": [(plate(n), {}, {**same, "COLOR_0": tint}) for n, tint in enumerate((red, blue))],
                 "two triangles": [(plate(0), {}, on_itself)],
                 "two sets": [(plate(n), elsewhere, {**there, "TEXCOORD_1": spots})
                              for n, spots in enumerate((square, square * (-1, 1) + (1, 0)))]}
        for name, parts in cases.items():
            with self.subTest(name=name):
                path = self.scene(*parts, **self.inside(png("white")))
                flat, model = self.own(path, keep=True)[0], glb.Model(path)
                shape = unwrap.Shape(model.parts)
                self.assertRegex(adapter._mixed(model, shape.whole, flat, {"size": 128, "layout": "keep"}),
                                 "^[0-9]+ pixels are used by surfaces that look different there, so one can show the "
                                 "look of another; choose the layout auto or new$")

    def noise(self, size, block=1):
        """A picture of random black and white squares, and the PNG of it."""
        spots, data = np.random.default_rng(4).integers(0, 2, (size // block,) * 2, np.uint8) * 255, io.BytesIO()
        spots = spots.repeat(block, 0).repeat(block, 1)
        Image.fromarray(np.repeat(spots[:, :, None], 3, 2)).save(data, "PNG")
        return spots, data.getvalue()

    def test_a_kept_picture_comes_back_as_it_was(self):
        adapter._load_blender()
        import bake
        whole = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        skin = self.core(metallicRoughnessTexture={"index": 0})
        for ratio, runs in ((1, 1), (2, 4), (4, 16)):
            spots, picture = self.noise(128 * ratio)
            with self.subTest(ratio=ratio), mock.patch.object(bake, "_pass", wraps=bake._pass) as single:
                rough = self.maps(self.bake(self.scene((plate(0), skin, whole), **self.inside(picture)),
                                            quality="fast"))["roughness"]
                self.assertEqual([call.args[1] for call in single.call_args_list].count("values"), runs)
                exact = spots.reshape(128, ratio, 128, ratio).mean((1, 3))
                self.assertLess(np.sqrt(((rough - exact) ** 2).mean()), 1)

    def test_a_kept_layout_takes_as_many_passes_as_its_pictures_need(self):
        adapter._load_blender()
        import bake
        import glb
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        lists = {"TEXCOORD_0": square, "TEXCOORD_1": square}
        sizes = {"one": (128, 128), "small": (64, 32), "twice": (256, 256), "four times": (512, 512),
                 "wide": (256, 128), "high": (128, 256), "between": (192, 192), "eight times": (1024, 1024)}
        numbers = {name: {"index": n} for n, name in enumerate(sizes)}
        pictures = [self.inside(png("white", size))["images"][0] for size in sizes.values()]
        pictures.append({"uri": "data:image/png;base64,AAAA"})

        def sides(*skins, most=4, ways=("colour", "clear", "values"), **more):
            model = glb.Model(self.scene(*((plate(n), skin, {**lists, **more}) for n, skin in enumerate(skins)),
                                         images=pictures, textures=[{"source": n} for n in range(len(pictures))]))
            found = bake.check_pictures(model)
            return tuple(bake.passes(model, found, 128, way, most) for way in ways)

        def turned(**more):
            return {"index": 0, "extensions": {"KHR_texture_transform": more}}
        for name, side in (("one", 1), ("small", 1), ("twice", 2), ("four times", 4), ("wide", 4), ("high", 4),
                           ("between", 4), ("eight times", 4)):
            with self.subTest(name=name):
                info = numbers[name]
                self.assertEqual(sides(self.core(baseColorTexture=info)), (side, side, 1))
                self.assertEqual(sides(self.core(metallicRoughnessTexture=info)), (1, 1, side))
                self.assertEqual(sides({"occlusionTexture": info}), (1, 1, side))
        twice = self.core(metallicRoughnessTexture=numbers["twice"])
        cases = {"no picture": (({},), (1, 1, 1)),
                 "a turned picture": ((self.core(baseColorTexture=turned(rotation=0.1)),), (4, 4, 1)),
                 "a moved picture": ((self.core(baseColorTexture=turned(offset=[0, 0.5])),), (4, 4, 1)),
                 "a scaled picture": ((self.core(baseColorTexture=turned(scale=[2, 1])),), (4, 4, 1)),
                 "a move that says nothing": ((self.core(baseColorTexture=turned()),), (1, 1, 1)),
                 "a move to the same place": ((self.core(baseColorTexture=turned(
                     offset=[0.0, 0], rotation=0.0, scale=[1, 1.0], texCoord=0)),), (1, 1, 1)),
                 "a picture on another layout": (({"occlusionTexture": {"index": 0, "texCoord": 1}},), (1, 1, 4)),
                 "a picture without its layout": (({"occlusionTexture": {"index": 2, "texCoord": 5}},), (1, 1, 1)),
                 "a picture that is not there": ((self.core(baseColorTexture={"index": None}),), (1, 1, 1)),
                 "two sizes": ((twice, self.core(metallicRoughnessTexture=numbers["one"])), (1, 1, 4)),
                 "a small and a large one": ((twice, self.core(metallicRoughnessTexture=numbers["small"])), (1, 1, 4))}
        for name, (skins, want) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(sides(*skins), want)
        # corners with colours of their own make borders inside a part, which only a picture may leave as steps
        painted = {"COLOR_0": np.ones((6, 4))}
        self.assertEqual(sides({}, **painted), (4, 4, 1))
        self.assertEqual(sides(self.core(baseColorTexture=numbers["one"]), **painted), (1, 1, 1))
        # draft never takes more than two
        for name, side in (("one", 1), ("twice", 2), ("four times", 2), ("wide", 2)):
            self.assertEqual(sides(self.core(baseColorTexture=numbers[name]), most=2)[0], side)
        self.assertEqual(sides(self.core(baseColorTexture=turned(rotation=0.1)), most=2)[0], 2)
        # of the bumps only a picture that can be read counts, and of the glow one that shines as well
        for name, info, light, side in (
                ("twice", numbers["twice"], 1, 2), ("turned", turned(rotation=0.1), 1, 4),
                ("a null", {"index": None}, 1, 1), ("without light", turned(rotation=0.1), 0, 1),
                ("a broken place", {**numbers["twice"], "texCoord": "uv1"}, 1, 1),
                ("cannot be opened", {"index": len(sizes)}, 1, 1)):
            with self.subTest(glow=name):
                bent = {**self.core(baseColorTexture=numbers["four times"]), "normalTexture": info}
                self.assertEqual(sides(bent, ways=("colour", "values", "bumps")), (4, 1, side if light else 4))
                skin = {**self.core(baseColorTexture=numbers["four times"]), "emissiveTexture": info,
                        "emissiveFactor": [light] * 3}
                self.assertEqual(sides(skin, ways=("colour", "values", "glow")), (4, 1, side))

    def test_a_border_on_a_kept_layout_is_smooth_and_the_picture_beside_it_exact(self):
        # The left part has values of the size of the map, so one pass is right for them. The right one is plain.
        adapter._load_blender()
        import bake
        a, b, c, d, low, high = (0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0), (0.6, 0, 0), (0.4, 0, 1)
        spots, picture = self.noise(128, 4)
        large = self.inside(png("red", (512, 512)))["images"]
        parts = (([(a, b, high), (a, high, low)], self.core(metallicRoughnessTexture={"index": 0},
                                                            baseColorTexture={"index": 1})),
                 ([(low, high, c), (low, c, d)], self.core(roughnessFactor=0.6)))
        path = self.scene(*((corners, skin, {"TEXCOORD_0": np.reshape(corners, (-1, 3))[:, [0, 2]]})
                            for corners, skin in parts), textures=[{"source": 0}, {"source": 1}],
                          images=[*self.inside(picture)["images"], *large])
        with mock.patch.object(bake, "_pass", wraps=bake._pass) as single:
            rough = self.maps(self.bake(path, quality="fast"))["roughness"]
        ways = [call.args[1] for call in single.call_args_list]
        self.assertEqual((ways.count("colour"), ways.count("values")), (16, 1 + 16))
        share, border = self.leaning()
        exact = share * spots + (1 - share) * 153
        self.assertLess(abs(rough - exact)[border].mean(), 10)
        self.assertLess(np.sqrt(((rough - exact)[~border] ** 2).mean()), 1)

    def test_a_border_to_a_clear_part_on_a_kept_layout_is_smooth(self):
        # red from a picture of the size of the map, which takes one pass, beside a half clear blue
        a, b, c, d, low, high = (0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0), (0.6, 0, 0), (0.4, 0, 1)
        skins = self.core(baseColorTexture={"index": 0}), {"alphaMode": "BLEND",
                                                          **self.core(baseColorFactor=[0, 0, 1, 0.5])}
        sides = [(a, b, high), (a, high, low)], [(low, high, c), (low, c, d)]
        path = self.scene(*((corners, skin, {"TEXCOORD_0": np.reshape(corners, (-1, 3))[:, [0, 2]]})
                            for corners, skin in zip(sides, skins)), **self.inside(png("red", (128, 128))))
        seen = self.maps(self.bake(path, quality="fast"))["base_color"]
        share, border = self.leaning()
        opacity = share + (1 - share) / 2
        self.assertLess(abs(seen[:, :, 3] - 255 * opacity)[border].mean(), 6)
        # the clearer a part, the less its colour counts
        self.assertLess(abs(self.light(seen[:, :, 0]) - share / opacity)[border].mean(), 0.03)

    def test_borders_are_looked_for_between_surfaces_that_look_different(self):
        adapter._load_blender()
        import bake
        import glb
        import unwrap
        whole, dull, rough = self.cells(1, 0, 128), self.core(roughnessFactor=0.2), self.core(roughnessFactor=1)
        left, right = whole * (64.5 / 128, 0.5), whole * (0.25, 0.5) + (64.5 / 128, 0)
        line = ([self.LINE], rough, {"TEXCOORD_0": np.reshape(left[:1], (-1, 2))})
        again, further = self.sheet(right, 0, {**dull, "name": "again"}), self.sheet(right + (1 / 128, 0), 0, rough)
        clear = [{**self.core(baseColorFactor=[1, 1, 1, opacity]), "alphaMode": "BLEND"} for opacity in (0.5, 1)]
        cases = {"side by side": ([self.sheet(left, 0, dull), self.sheet(right, 0, rough)], (64, 64)),
                 "red": ([self.sheet(left), self.sheet(right, 0, self.core(baseColorFactor=[1, 0, 0, 1]))], (64, 64)),
                 "clearer": ([self.sheet(left, 0, clear[0]), self.sheet(right, 0, clear[1])], (64, 64)),
                 "the same look": ([self.sheet(left, 0, dull), again], None),
                 "a pixel between them": ([self.sheet(left, 0, dull), further], None),
                 "a line, which is not drawn": ([line, self.sheet(left, 0, dull), self.sheet(right, 0, dull)], None)}
        for name, (parts, want) in cases.items():
            with self.subTest(name=name):
                model = glb.Model(self.scene(*parts))
                shape = unwrap.Shape(model.parts)
                drawn, spots = bake.without_lines(model, shape, bake.own_layout(model, shape, 128, keep=True)[0])
                found = bake.crossed(model, drawn, spots, 128, bake.picture_looks(4))
                self.assertEqual(None if found is None else (found.sum(), found[:64, 64].sum()), want)
        # only surfaces near another look are gone through, and nothing is missed for that
        rng = np.random.default_rng(4)
        parts = [self.sheet(rng.random((80, 1, 2)) * 0.9 + rng.random((80, 3, 2)) * 0.08, n, skin)
                 for n, skin in enumerate((dull, rough, clear[0]))]
        parts.append(self.sheet(self.cells(20, 0, 20), 3, rough))
        model = glb.Model(self.scene(*parts))
        shape = unwrap.Shape(model.parts)
        flat = bake.own_layout(model, shape, 129, keep=True)[0]
        kinds = np.repeat([1, 2, 3, 2], [len(part.corners) for part in model.parts])
        looks, want = bake.picture_looks(4), [np.zeros((129, 129), bool) for _ in range(4)]
        for look in looks:
            for kind in (1, 2, 3):
                want[kind] |= bake.covers(flat[kinds == kind] + np.divide(look.move, 129), 129) > 0
        np.testing.assert_array_equal(bake.crossed(model, shape.whole, flat, 129, looks), np.sum(want, 0) > 1)
        parts = [self.sheet(spots, 0, skin) for spots, skin in (
            (self.cells(20, 0, 30), dull), (self.cells(20, 66, 90), dull), (self.cells(1, 89.5, 94), rough))]
        model = glb.Model(self.scene(*parts))
        flat = bake.own_layout(model, unwrap.Shape(model.parts), 128, keep=True)[0]
        with mock.patch.object(bake, "_cover", wraps=bake._cover) as asked:
            self.assertIsNotNone(bake.crossed(model, np.ones(1602, bool), flat, 128, looks))
        self.assertEqual([len(call.args[0]) for call in asked.call_args_list], [802] * 16)
        # the blocks of 32 pixels that the box around each triangle touches, one by one
        spots, kinds = rng.random((24, 1, 2)) * 210 + rng.random((24, 3, 2)) * 40, rng.integers(0, 3, 24)
        ends = np.concatenate((spots.min(1) // 32, spots.max(1) // 32 + 1), 1).astype(int).tolist()
        blocks = [{(x, y) for x in range(a, c) for y in range(b, d)} for a, b, c, d in ends]
        want = [any(own & other for other, kind in zip(blocks, kinds) if kind != mine)
                for own, mine in zip(blocks, kinds)]
        self.assertEqual(bake._near_others(spots, kinds, 257).tolist(), want)
        self.assertGreater(min(sum(want), 24 - sum(want)), 4)
        # nobody asks where all maps are of one value, or take all passes as it is
        skins = [self.core(baseColorTexture={"index": 0}, baseColorFactor=[tint, 1, 1, 1]) for tint in (0.5, 1)]
        path = self.scene(self.sheet(left, 0, skins[0]), self.sheet(right, 0, skins[1]),
                          **self.inside(png("white", (256, 256))))
        with mock.patch.object(bake, "crossed", wraps=bake.crossed) as asked:
            self.assertEqual(self.bake(path)["mesh"]["props"]["layout"], "kept")
        self.assertEqual(asked.call_count, 0)

    def test_pieces_that_hardly_show_are_not_told(self):
        small, large = np.array([(2.1, 2.1), (2.3, 2.1), (2.1, 2.3)]) / 128, [(0.2, 0.2), (0.9, 0.2), (0.2, 0.9)]
        for scale, share, want in ((0.03, 0.0009, ["1 piece, 0.1% of the surface, is too small for a pixel of the maps "
                                                   "and may show the colour around; choose a larger size"]),
                                   (0.02, 0.0004, [])):         # which would read as 0.0%
            with self.subTest(share=share):
                triangles = [np.array(self.LEFT) * scale + (0, 0, 1), self.LEFT]
                props = self.bake(self.gltf(triangles, uvs=np.concatenate((small, large))))["mesh"]["props"]
                self.assertEqual((props["tiny_pieces"], props["tiny_share"]), (1, share))
                self.assertEqual(props.get("warnings", []), want)

    @shaded
    def test_a_very_thin_model_is_baked_where_it_would_be_drawn(self):
        # lower than a millionth of its length, but higher than the rounding of its points can bend a line
        spots, red = [(0.02, 0.02), (0.98, 0.02), (0.02, 0.98)], self.core(baseColorFactor=[1, 0, 0, 1])
        for power, drawn in ((20, True), (21, True), (22, False)):
            path = self.scene(([(0, 0, 0), (1, 0, 0), (0, 2.0 ** -power, 0)], red, {"TEXCOORD_0": spots}))
            with self.subTest(power=power):
                if drawn:
                    result = self.bake(path)
                    self.assertEqual(result["mesh"]["props"]["layout"], "kept")
                    self.assertEqual(self.maps(result)["base_color"][40, 40].tolist(), [255, 0, 0])
                    self.refused(path, "model.nothing-to-draw", "large enough", layout="new")   # and not "only lines"
                else:
                    self.refused(path, "model.nothing-to-draw", "no surfaces")

    def broken_factors(self):
        """Materials with a factor that is no number: the name of the factor, its value and the material."""
        old, nan, inf = "KHR_materials_pbrSpecularGlossiness", float("nan"), float("inf")
        single = {"roughnessFactor": lambda value: self.core(roughnessFactor=value),
                  "metallicFactor": lambda value: self.core(metallicFactor=value),
                  "strength of its occlusionTexture": lambda value: {
                      "occlusionTexture": {"index": 0, "strength": value}},
                  "alphaCutoff": lambda value: {"alphaMode": "MASK", "alphaCutoff": value},
                  "glossinessFactor": lambda value: {"extensions": {old: {"glossinessFactor": value}}},
                  "transmissionFactor": lambda value: {
                      "extensions": {"KHR_materials_transmission": {"transmissionFactor": value}}}}
        for name, made in single.items():
            for value in (None, "0.5", nan, inf, -inf, [0.5], 10 ** 400):
                yield name, value, made(value)
        colours = [None, "red", 0.5, [], [1, 0, 0], [1, 0, 0, 1, 1], [[1, 0, 0, 1]], [None, 0, 0, 1], list("1001"),
                   [nan, 0, 0, 1], [1, 0, 0, nan], [inf, 0, 0, 1], [10 ** 400, 0, 0, 1]]
        for value in colours:
            yield "baseColorFactor", value, self.core(baseColorFactor=value)
        for value in (None, [1, 0, 0], [nan, 0, 0, 1]):
            yield "diffuseFactor", value, {"extensions": {old: {"diffuseFactor": value}}}

    def test_a_factor_that_is_no_number_is_a_damaged_model(self):
        import glb
        for name, value, material in self.broken_factors():
            with self.subTest(name=name, value=str(value)[:20]):
                path = self.scene((plate(0), material), **self.inside(png("white")))
                colour = name in ("baseColorFactor", "diffuseFactor")       # the only ones that the unwrap reads
                said, model = "4 finite numbers" if colour else "one finite number", glb.Model(path)
                said = f"^a material of this model has a broken {name}, which should be {said}$"
                with self.assertRaisesRegex(glb.Unreadable, said):
                    (model.colour if colour else model.matter)(model.parts[0])
                if value is None:       # one of each through the whole program, which takes longer
                    self.refused(path, "model.unreadable", said, occlusion="keep")
                    if colour:
                        with self.assertRaisesRegex(adapter.Stop, said) as caught:
                            adapter.unwrap_model(path, self.CHOICES, tempfile.mkdtemp(dir=self.tmp))
                        self.assertEqual(caught.exception.code, "model.unreadable")

    def test_a_sound_factor_counts_however_it_is_written(self):
        import glb

        def read(numbers, **more):
            text = ('{"pbrMetallicRoughness": {"baseColorFactor": [%s, 0, 0, %s], "roughnessFactor": %s}, '
                    '"alphaMode": "MASK", "alphaCutoff": %s}' % numbers)
            model = glb.Model(self.scene((self.LEFT, {**json.loads(text), **more})))
            matter = model.matter(model.parts[0])
            return model.colour(model.parts[0])[2][0].tolist(), matter.rough, matter.cutoff
        for numbers in (("1", "1", "1", "2"), ("1.0", "1.0", "1.0", "2.0"), ("1e0", "10E-1", "0.1e1", "2e+0")):
            with self.subTest(numbers=numbers):
                self.assertEqual(read(numbers), ([1, 0, 0, 1], 1, 2))
        self.assertEqual(read(("3", "1", "-1", "1e39")), ([3, 0, 0, 1], -1, 1e39))      # held back later, not refused
        self.assertEqual(read(("true", "1", "true", "2")), ([1, 0, 0, 1], 1, 2))        # as before this was checked
        # nobody reads these two, so they are no reason to refuse the model
        self.assertIsNone(read(("1", "1", "1", "null"), alphaMode="OPAQUE")[2])
        old = {"KHR_materials_pbrSpecularGlossiness": {"glossinessFactor": 0.25, "metallicFactor": None}}
        model = glb.Model(self.scene((self.LEFT, {**self.core(metallicFactor=None), "extensions": old})))
        self.assertEqual(model.matter(model.parts[0])[:2], (0.25, 0))

    def test_a_corner_colour_that_is_no_number_is_a_damaged_model(self):
        import glb
        corners, said = np.reshape(plate(0), (-1, 3)), "^some corners of this model have a broken colour"
        for channel, value, width in ((0, np.nan, 4), (3, np.nan, 4), (0, np.inf, 4), (1, -np.inf, 3)):
            colours = np.ones((6, width))
            colours[4, channel] = value
            path = self.scene((corners, {}, {"COLOR_0": colours}))
            with self.subTest(channel=channel, value=value, width=width):
                self.both_refuse(path, said)
        # the colour of a point that no triangle uses is seen by nobody
        model = glb.Model(self.scene(([*corners, (5, 5, 5)], {}, {"COLOR_0": [*np.ones((6, 4)), [np.nan] * 4]})))
        np.testing.assert_array_equal(model.colour(model.parts[0])[2], np.ones((6, 4)))

    def test_a_place_in_a_picture_that_is_no_number_is_a_damaged_model(self):
        corners, said = np.reshape(plate(0), (-1, 3)), "^some corners of this model have a broken place in a picture"
        square, inside = corners[:, [0, 2]], self.inside(png("white"))
        colour, broken = self.core(baseColorTexture={"index": 0}), {}
        for value in (np.nan, np.inf, -np.inf):
            broken[value] = square.copy()
            broken[value][4, 1] = value
            with self.subTest(value=value), self.strict():
                self.both_refuse(self.scene((corners, colour, {"TEXCOORD_0": broken[value]}), **inside), said)
        for name in ("metallicRoughnessTexture", "occlusionTexture"):
            info = {"index": 0, "texCoord": 1}
            skin = {name: info} if name == "occlusionTexture" else self.core(**{name: info})
            lists = {"TEXCOORD_0": square, "TEXCOORD_1": broken[np.inf]}
            with self.subTest(name=name), self.strict():
                self.refused(self.scene((corners, skin, lists), **inside), "model.unreadable", said, occlusion="keep")
        # a transform that is no number itself, and one that makes sound places endless
        for turn in ({"offset": [np.inf, 0]}, {"scale": [np.inf, 1]}, {"rotation": np.nan}, {"rotation": np.inf},
                     {"scale": [1.7e308, 1]}):
            moved = self.core(baseColorTexture={"index": 0, "extensions": {"KHR_texture_transform": turn}})
            path = self.scene((corners, moved, {"TEXCOORD_0": square * 2}), **inside)
            sound = np.isfinite(turn.get("scale", [np.inf])).all()      # strict() has a type that may hold the result
            with self.subTest(turn=turn), warnings.catch_warnings() if sound else self.strict():
                warnings.simplefilter("error", RuntimeWarning)
                self.both_refuse(path, said)
        # what no picture is read from may hold anything, and so may a point that no triangle uses
        for value, spots in broken.items():
            path = self.scene((corners, {}, {"TEXCOORD_0": spots}), **inside)
            with self.subTest(unused=value), self.strict():
                self.bake(path)
                self.unwrap(path)
        self.bake(self.scene(([*corners, (5, 5, 5)], colour, {"TEXCOORD_0": [*square, [np.nan] * 2]}), **inside))

    def test_the_number_of_a_layout_counts_however_it_is_written(self):
        spots = {"TEXCOORD_0": np.zeros((6, 2)), "TEXCOORD_1": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        pictures = [self.inside(png(colour)) for colour in ((200, 100, 50), (100, 128, 200))]
        inside = {"images": [one["images"][0] for one in pictures], "textures": [{"source": 0}, {"source": 1}]}
        ways = {"beside the picture": lambda number: {"texCoord": number},
                "in its transform": lambda number: {"extensions": {"KHR_texture_transform": {"texCoord": number}}}}

        def model(name, more):
            skin = self.core(baseColorTexture={"index": 0, **more}, metallicRoughnessTexture={"index": 1, **more})
            return self.scene((plate(0), {**skin, "occlusionTexture": {"index": 1, **more}},
                               {key: rows for key, rows in spots.items() if key == name}), **inside)
        for way, more in ways.items():
            for number in (0.0, 1.0):
                with self.subTest(way=way, number=number):
                    path = model(f"TEXCOORD_{number:.0f}", more(number))
                    maps = self.maps(self.bake(path, layout="new", occlusion="keep", gap=8))
                    self.assertEqual(self.only(maps, *maps), [[50, 100, 200], [100], [128], [200], [128, 255],
                                                               [0]])
                    self.assertEqual(self.painted(path), [[200, 100, 50]])
            for number in (0.5, -1, "1", True, None):
                with self.subTest(way=way, number=number):
                    self.both_refuse(model("TEXCOORD_1", more(number)), "broken texCoord, .* whole number")

    def test_a_broken_layout_number_that_only_the_writer_reads_is_found_before_anything_is_drawn(self):
        adapter._load_blender()
        import bake
        import unwrap
        broken, spots = {"index": 0, "texCoord": "uv1"}, {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        glow, old = {"emissiveTexture": broken}, "KHR_materials_pbrSpecularGlossiness"

        def model(*materials, choices=()):
            used = ["ACME_look", "KHR_materials_variants", old]
            with open(self.scene((plate(0), {}, spots), **self.inside(png("white")), extensionsUsed=used),
                      encoding="utf-8") as f:
                doc = json.load(f)
            doc["materials"] = list(materials)
            looks = {"mappings": [{"material": number, "variants": [0]} for number in choices]}
            doc["meshes"][0]["primitives"][0]["extensions"] = {"KHR_materials_variants": looks}
            return self.save(f"layers{len(os.listdir(self.tmp))}.gltf", json.dumps(doc))
        for name, path in {"glow": model(glow), "bumps": model({"normalTexture": broken}),
                           "an unknown extension": model({"extensions": {"ACME_look": {"shadeTexture": broken}}}),
                           "another look": model({}, self.core(baseColorTexture=broken), choices=[1])}.items():
            with self.subTest(name=name), mock.patch.object(bake, "draw", wraps=bake.draw) as draws, \
                    mock.patch.object(unwrap, "_bake", wraps=unwrap._bake) as paints:
                self.both_refuse(path, "broken texCoord", layout="new", occlusion="bake")
                self.assertEqual((draws.call_count, paints.call_count), (0, 0))
        # what the writer does not read refuses nothing: a kept layout, a material that no surface has, a picture that
        # the new ones replace unread, and a number that names no picture
        self.bake(model(glow), layout="keep")
        for name, path in {"unused": model({}, glow),
                           "replaced": model({**self.core(baseColorTexture=broken), "extensions": {old: {}}}),
                           "no picture": model({"extensions": {"ACME_look": {"shadeTexture": {**broken, "index": 7}}}})
                           }.items():
            with self.subTest(name=name):
                self.bake(path, layout="new")
                self.unwrap(path)
        self.bake(model({**self.core(metallicRoughnessTexture=broken), "extensions": {old: {}}}), layout="new")

    def test_a_corner_number_outside_the_list_is_a_damaged_model(self):
        points = self.packed(np.reshape(plate(0), (-1, 3)))
        for mode, order in ((4, [0, 1, 2, 3, 4, 6]), (4, [0, 1, 2, 3, 4, -1]), (5, [0, 1, 2, -4]), (6, [-6, 1, 2])):
            with self.subTest(mode=mode, order=order):
                path = self.assemble("outside.gltf", {"points": points, "order": self.packed(order, "<i2")},
                                     [{"attributes": {"POSITION": "points"}, "indices": "order", "mode": mode}])
                self.both_refuse(path, "^some surfaces of this model use corners that are not in the file")

    def test_notes_too_deep_to_copy_are_a_damaged_model(self):
        deep = sys.getrecursionlimit()
        # a new layout copies them before the drawing, and a kept one only when the file is written
        for lists in ({}, {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}):
            with open(self.scene((plate(0), {"extras": "here"}, lists)), encoding="utf-8") as f:
                text = f.read()
            path = self.save("deep.gltf", text.replace('"here"', '{"a": ' * deep + "1" + "}" * deep))
            self.both_refuse(path, "^this model is damaged: RecursionError")

    TEXTURES = {"KHR_materials_clearcoat": ("clearcoatTexture", "clearcoatRoughnessTexture", "clearcoatNormalTexture"),
                "KHR_materials_sheen": ("sheenColorTexture", "sheenRoughnessTexture"),
                "KHR_materials_transmission": ("transmissionTexture",),
                "KHR_materials_specular": ("specularTexture", "specularColorTexture"),
                "KHR_materials_volume": ("thicknessTexture",),
                "KHR_materials_iridescence": ("iridescenceTexture", "iridescenceThicknessTexture"),
                "KHR_materials_anisotropy": ("anisotropyTexture",),
                "KHR_materials_diffuse_transmission": ("diffuseTransmissionTexture", "diffuseTransmissionColorTexture"),
                "KHR_materials_pbrSpecularGlossiness": ("specularGlossinessTexture",),
                "EXT_materials_bump": ("bumpTexture",)}

    # In an extension that the provider does not know: what names the one picture of the file, and what does not.
    REAL = {"shadeTexture": {"index": 0}, "decimalTexture": {"index": 0.0}}
    OTHER = {"paletteTexture": {"index": 7}, "nextTexture": {"index": 1}, "nameTexture": {"index": "0"},
             "flagTexture": {"index": False}, "lastTexture": {"index": -1}, "palette": {"index": 0}, "plainTexture": 0}

    def test_a_new_layout_moves_each_real_picture_and_nothing_else_in_an_extension(self):
        known = {name: {key: {"index": 0} for key in keys} for name, keys in self.TEXTURES.items()}
        moved = {name: {key: {"index": 0, "texCoord": 1} for key in keys} for name, keys in self.TEXTURES.items()}
        moved["ACME_look"] = {**{key: {**info, "texCoord": 1} for key, info in self.REAL.items()}, **self.OTHER}
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        path = self.scene((plate(0), {"extensions": {**known, "ACME_look": {**self.REAL, **self.OTHER}}}, spots),
                          **self.inside(png("white")), extensionsUsed=[*known, "ACME_look"])
        for run in (lambda: self.bake(path, layout="new"), lambda: self.unwrap(path)):
            found = read_glb(run()["mesh"]["path"])[0]["materials"][0]["extensions"]
            for key in ("diffuseTexture", "diffuseFactor"):         # the colour itself, which is painted
                found["KHR_materials_pbrSpecularGlossiness"].pop(key)
            self.assertEqual(found, moved)

    def test_a_new_layout_moves_only_the_real_pictures_of_another_look(self):
        own, bump = {"ACME_look": {**self.REAL, **self.OTHER}}, {"index": 0}
        moved = {"ACME_look": {**{key: {**info, "texCoord": 1} for key, info in self.REAL.items()}, **self.OTHER}}
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        path = self.scene((plate(0), {}, spots), (plate(1), {}, spots), **self.inside(png("white")),
                          extensionsUsed=["ACME_look", "KHR_materials_variants"],
                          extensions={"KHR_materials_variants": {"variants": [{"name": "a"}, {"name": "b"}]}})
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model["materials"] = [{"normalTexture": bump, "extensions": own} for _ in range(3)]
        # the first part can also look like the second, whose material is painted, and like nothing else here
        looks = [{"material": 1, "variants": [0]}, {"material": 2, "variants": [1]}]
        model["meshes"][0]["primitives"][0]["extensions"] = {"KHR_materials_variants": {"mappings": looks}}
        path = self.save("looks.gltf", json.dumps(model))
        for run in (lambda: self.bake(path, layout="new"), lambda: self.unwrap(path)):
            after = read_glb(run()["mesh"]["path"])[0]
            part = after["meshes"][0]["primitives"][0]
            choices = [look["material"] for look in part["extensions"]["KHR_materials_variants"]["mappings"]]
            self.assertEqual(len({part["material"], *choices}), 3)
            for number in (part["material"], *choices):
                look = after["materials"][number]
                self.assertEqual((look["extensions"], look["normalTexture"]), (moved, {**bump, "texCoord": 1}))

    def test_numbers_in_an_extension_that_the_file_does_not_list_follow_the_pictures(self):
        images = [self.inside(png(colour))["images"][0] for colour in ("red", "green", "blue")]
        own = {"ACME_palette": {"paletteTexture": {"index": 1}}}
        skin = {**self.core(baseColorTexture={"index": 0}), "extensions": own}
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        path = self.scene((plate(0), skin, spots), images=images, extensions={"KHR_shadow": {"extensions": own}},
                          textures=[{"source": 0}, {"source": 1, "extensions": {"ACME_more": {"source": 2}}}])
        for run in (lambda: self.bake(path, layout="new"), lambda: self.unwrap(path)):
            model = read_glb(run()["mesh"]["path"])[0]
            self.assertNotIn(images[0], model["images"])        # the red one is in the new picture, so numbers move
            for holder in (model["materials"][0], model["extensions"]["KHR_shadow"]):
                texture = model["textures"][holder["extensions"]["ACME_palette"]["paletteTexture"]["index"]]
                sources = texture["source"], texture["extensions"]["ACME_more"]["source"]
                self.assertEqual([model["images"][source] for source in sources], images[1:])

    def test_colour_tags_in_a_picture_are_ignored(self):
        def tagged(name, content):      # behind the first part of a PNG, which is 33 bytes long with its signature
            size, check = (struct.pack(">I", number) for number in (len(content), zlib.crc32(name + content)))
            return plain[:33] + size + name + content + check + plain[33:]
        plain = png((200, 100, 50))
        pictures = {"none": plain, "Display P3": tagged(b"cICP", bytes([12, 13, 0, 1])),
                    "Rec.2100 PQ": tagged(b"cICP", bytes([9, 16, 0, 1])),
                    "gamma": tagged(b"gAMA", struct.pack(">I", 100000))}
        spots, info = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}, {"index": 0}
        for name, picture in pictures.items():
            skin = {**self.core(baseColorTexture=info, metallicRoughnessTexture=info), "occlusionTexture": info}
            path = self.scene((plate(0), skin, spots), **self.inside(picture))
            with self.subTest(name=name):
                maps = self.maps(self.bake(path, layout="new", occlusion="keep", gap=8))
                self.assertEqual(np.unique(maps["base_color"].reshape(-1, 3), axis=0).tolist(), [[200, 100, 50]])
                self.assertEqual(self.only(maps, "occlusion", "roughness", "metallic"), [[200], [100], [50]])
                self.assertEqual(self.painted(path), [[200, 100, 50]])

    def test_a_viewer_that_knows_no_transforms_finds_the_layout_of_each_picture(self):
        spots = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        turn = {"KHR_texture_transform": {"texCoord": 1, "offset": [0.5, 0]}}
        info = {"index": 0, "texCoord": 0, "extensions": turn}
        coat = {"KHR_materials_clearcoat": {"clearcoatTexture": info, "clearcoatRoughnessTexture": info}}
        path = self.scene((plate(0), {"extensions": coat}, {"TEXCOORD_0": spots, "TEXCOORD_1": spots * 0.5}),
                          **self.inside(png("white")), extensionsUsed=["KHR_texture_transform"])
        for layout, outside in (("new", 1), ("keep", 0)):       # a kept first layout stays, so the file still fits it
            with self.subTest(layout=layout):
                model, values = read_glb(self.bake(path, layout=layout)["mesh"]["path"])
                part = model["meshes"][0]["primitives"][0]
                [look] = model["materials"][part["material"]]["extensions"].values()
                self.assertEqual(look, dict.fromkeys(look, {**info, "texCoord": outside}))
                self.assertEqual(len(look), 2)
                order = values(part["indices"]).ravel()
                np.testing.assert_allclose(values(part["attributes"]["TEXCOORD_1"])[order], spots * 0.5, atol=1e-6)

    def test_a_line_is_no_piece_without_a_pixel(self):
        # a line is never drawn, so no size can help it
        large, plain = [(0.2, 0.2), (0.9, 0.2), (0.2, 0.9)], np.array(self.LEFT) + (0, 0, 1)
        small, room = np.array([(2.1, 2.1), (2.3, 2.1), (2.1, 2.3)]) / 128, [(0.6, 0.9), (0.9, 0.9), (0.9, 0.6)]
        corner = np.array([small[1], small[0], (0.02, 0.1)])        # one piece with small, and it lies over pixels
        for places in (small, room):
            path = self.gltf([self.LINE, plain], uvs=np.concatenate((places, large)))
            for more in ({}, {"layout": "keep"}, {"layout": "new"}, {"size": 256}):
                with self.subTest(room=places is room, **more):
                    props = self.bake(path, **more)["mesh"]["props"]
                    self.assertEqual((props["tiny_pieces"], props["tiny_share"]), (0, 0))
                    self.assertNotIn("warnings", props)
                    json.dumps(props, allow_nan=False)
        for places in (small, corner):          # a real surface without a pixel counts, also in one piece with a line
            path = self.gltf([self.LINE, self.LEFT, plain], uvs=np.concatenate((places, small, large)))
            props = self.bake(path, layout="keep")["mesh"]["props"]
            self.assertEqual((props["tiny_pieces"], props["tiny_share"], len(props["warnings"])), (1, 0.5, 1))

    def test_the_largest_maps_get_no_advice_to_choose_larger_ones(self):
        adapter._load_blender()
        said = "1 piece, 50.0% of the surface, is too small for a pixel of the maps and may show the colour around"
        for size, want in ((8191, said + "; choose a larger size"), (8192, said)):
            self.assertEqual(adapter._too_small(1, 0.5, size), want)

    PRICE = ("the pictures of this model take {} GB of graphics memory in a viewer; phones and many browsers may not"
             " have that, so choose the size {} for them")

    def finished(self, images, textures=(), name="finished.glb"):
        """A GLB with these pictures: bytes, which lie one after the other, or the entry itself."""
        entries, views, content = [], [], b""
        for image in images:
            if isinstance(image, bytes):
                views.append({"buffer": 0, "byteOffset": len(content), "byteLength": len(image)})
                content, image = content + image + b"rest" * 3, {"bufferView": len(views) - 1}
            entries.append(image)
        text = json.dumps({"asset": {"version": "2.0"}, "images": entries, "textures": list(textures),
                           "bufferViews": views, "buffers": [{"byteLength": len(content)}]}).encode()
        text += b" " * (-len(text) % 4)
        return self.save(name, struct.pack("<4s4I", b"glTF", 2, 28 + len(text) + len(content), len(text), 0x4E4F534A)
                         + text + struct.pack("<I4s", len(content), b"BIN\0") + content)

    def test_the_largest_maps_come_with_their_price(self):
        adapter._load_blender()

        def picture(wide, high=None):       # only the first bytes say how large it is
            return b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", wide, high or wide)
        four, old, webp = [picture(8192)] * 4, picture(4096), "EXT_texture_webp"
        told, plain = self.inside(old)["images"][0], [{"source": n} for n in range(4)]
        both = {"source": 4, "extensions": {webp: {"source": 5}}}           # a viewer takes the WebP
        packed = {"extensions": {"KHR_texture_basisu": {"source": 4}}}
        for name, size, images, textures, want in (
                ("four maps", 8192, four, plain, "about 1.4"), ("two maps", 8192, four[:2], plain[:2], "about 0.7"),
                ("old ones that stay", 8192, [*four, old, old], plain, "about 1.6"),
                ("old ones that are written as text", 8192, [told, *four, told], plain, "about 1.6"),
                ("as many as a phone can show", 4096, four, plain, None),
                ("one of a kind that is not known here", 8192, [b"what is this", *four, {}], plain, "at least 1.4"),
                ("one that is too large to open here", 8192, [*four, picture(8192, 16384)], plain, "at least 1.4"),
                ("one that only a graphics card can unpack", 8192, [*four, b"KTX"], [*plain, packed], "at least 1.4"),
                ("a WebP and its fallback", 8192, [*four, *four[:2]], [*plain, both], "about 1.8"),
                ("a fallback that is not opened", 8192, [*four, b"odd", four[0]], [*plain, both], "about 1.8"),
                ("a fallback that another texture shows", 8192, [*four, *four[:2]], [*plain, both, {"source": 4}],
                 "about 2.1")):
            with self.subTest(name=name):
                self.assertEqual(adapter._heavy(self.finished(images, textures), size),
                                 want and self.PRICE.format(want, 4096))

    def test_the_price_is_read_one_picture_at_a_time_and_stops_nothing(self):
        adapter._load_blender()
        import bake
        import glb
        opened, seen, start, measure = [], [], glb.Model.__init__, bake._measure

        def model(self, path):
            opened.append(os.path.basename(path))
            start(self, path)

        def one(file, name):
            seen.append(file.read())
            file.seek(0)
            return measure(file, name)
        path = self.scene((plate(0), {}))
        with mock.patch.object(adapter, "COMMON_MAPS", 127), mock.patch.object(glb.Model, "__init__", model), \
                mock.patch.object(bake, "_measure", one):
            result = self.bake(path)
        self.assertEqual(result["mesh"]["props"]["warnings"], [self.PRICE.format("about 0.0", 127)])
        # the finished file can have 600 MB, and a model holds it three times over
        self.assertEqual(opened, ["scene.gltf"])
        with zipfile.ZipFile(result["maps"]["path"]) as archive:
            self.assertEqual(seen[0], archive.read("base_color.png"))
        self.assertEqual([(rows[:4], rows[-8:-4]) for rows in seen], [(b"\x89PNG", b"IEND")] * 2)
        # all is done by then, so no fault of the note may take it away
        for name, content in (("empty.glb", b""), ("text.glb", b"glTF" + b"\0" * 50), ("list.glb", None)):
            with self.subTest(name=name):
                broken = self.save(name, content) if content is not None else os.path.join(self.tmp, "is not there")
                self.assertIsNone(adapter._heavy(broken, 8192))
        with mock.patch.object(adapter, "COMMON_MAPS", 127):
            with mock.patch.object(adapter, "_glb_json", side_effect=MemoryError):
                self.assertEqual(self.warned(path), [])
            with mock.patch.object(bake, "_measure", side_effect=[(8192, 8192), OSError]):
                self.assertEqual(self.warned(path), [self.PRICE.format("at least 0.4", 127)])

    def test_a_new_layout_is_counted_and_not_trusted(self):
        adapter._load_blender()
        import unwrap
        real = unwrap.lay_out

        def careless(*asked):
            copy, flat, pieces, gap = real(*asked)
            return copy, np.stack((flat[0], flat[0])), pieces, gap
        with mock.patch.object(unwrap, "lay_out", careless):
            props = self.bake(self.scene((plate(0), {})), layout="new")["mesh"]["props"]
        self.assertEqual(props["layout"], "new")
        self.assertGreater(props["shared_pixels"], 5000)

    def test_a_layout_that_lies_on_itself_many_times_takes_no_time(self):
        # each triangle of a wall uses half the picture, as with a pattern that repeats
        adapter._load_blender()
        import bake
        import unwrap
        real, half = bake.covers, np.array([(0, 0), (1, 0), (0, 1)])

        def within(flat, *more, most=16, **others):
            self.assertLessEqual(unwrap._areas(flat).sum(), most)       # this is the work that takes the time
            return real(flat, *more, **others)
        y, x = (grid.ravel() for grid in np.mgrid[:40, :40])
        a, b, c, d = (np.stack((x + right, y + up, 0 * x), 1) for right, up in ((0, 0), (1, 0), (1, 1), (0, 1)))
        wall = np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))
        lines = wall.copy()         # all but one are lines in space, but their places in the layout are drawn as well
        lines[1:, 2] = lines[1:, 0] + 2 * (lines[1:, 1] - lines[1:, 0])
        for name, corners in (("wall", wall), ("lines", lines)):
            path = self.gltf(corners, uvs=np.tile(half, (len(wall), 1)))
            with self.subTest(name=name), mock.patch.object(bake, "covers", within):
                props = self.bake(path)["mesh"]["props"]
                why = "the surfaces of the layout add up to more than 16 times the picture"
                self.assertEqual((props["layout"], props["reason"]), ("new", why))
                fix = self.refused(path, "model.layout-unusable", f"^{why}$", layout="keep")
                self.assertEqual(fix, "choose the layout auto or new")
        # sixteen times over is still drawn, with all of its pixels but those on the sides counted as shared
        path = self.gltf(wall[:33], uvs=np.tile(half, (33, 1)))
        self.refused(path, "model.layout-unusable", "16 times", layout="keep")
        path = self.gltf(wall[:32], uvs=np.tile(half, (32, 1)))
        self.assertGreater(self.bake(path, layout="keep")["mesh"]["props"]["shared_pixels"], 8000)
        # a layout that fills the picture to its edges is not taken for one that lies on itself
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        self.assertEqual(self.bake(self.scene((plate(0), {}, {"TEXCOORD_0": square})))["mesh"]["props"]["layout"],
                         "kept")

    def test_a_full_layout_may_be_a_hair_larger_than_the_picture(self):
        # tiles that each begin at a rounded place and have a rounded width overlap by less than any pixel can show
        adapter._load_blender()
        import unwrap
        y, x = (grid.ravel() for grid in np.mgrid[:6, :6])
        halves = np.array([[(0, 0), (1, 0), (0, 1)], [(1, 1), (0, 1), (1, 0)]], np.float32)
        starts = (np.stack((x, y), 1) / 6).astype(np.float32)
        spots = (starts[:, None] + halves[:, None] * np.float32(1 / 6)).reshape(-1, 3, 2)
        self.assertGreater(unwrap._areas(spots.astype(float)).sum(), 1 + 1e-8)      # or this would test nothing
        props = self.bake(self.gltf(np.dstack((spots, 0 * spots[:, :, :1])), uvs=spots.reshape(-1, 2)))["mesh"]["props"]
        self.assertEqual((props["layout"], props["shared_pixels"]), ("kept", 0))

    def test_long_thin_strips_are_a_clean_layout_whichever_way_they_run(self):
        x = np.arange(200)[:, None, None]
        upright = np.concatenate([(np.array(half) + (x * (1, 0))) / (200, 1)
                                  for half in ([(0, 0), (1, 0), (0, 1)], [(1, 1), (0, 1), (1, 0)])])
        for name, spots in (("upright", upright), ("lying down", upright[:, :, ::-1])):
            with self.subTest(name=name):
                path = self.gltf(np.dstack((spots, 0 * spots[:, :, :1])), uvs=spots.reshape(-1, 2))
                props = self.bake(path)["mesh"]["props"]
                self.assertEqual((props["layout"], props["shared_pixels"]), ("kept", 0))

    def test_the_first_thing_wrong_with_a_layout_is_told(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        palette = {"TEXCOORD_0": np.repeat([(0.25, 0.25), (0.75, 0.75)], 3, 0)}
        parts = [(plate(0), {}), (plate(1), {}, {"TEXCOORD_0": square + 0.2}), (plate(2), {}, palette),
                 *((plate(height), self.core(roughnessFactor=height / 9), {"TEXCOORD_0": square * 0.8})
                   for height in (5, 6))]
        reasons = ("a part has no layout", "5 corners lie outside the picture", "2 surfaces have no room in the layout",
                   "6724 pixels are used by surfaces that look different there")
        for first, why in enumerate(reasons):
            props = self.bake(self.scene(*parts[first:], **self.inside(png("white"))))["mesh"]["props"]
            self.assertRegex(props["reason"], f"^{why}$")
            self.assertEqual(len(adapter.bpy.data.objects), 1)      # what the new layout was made on is gone
        small = (plate(4), {}, {"TEXCOORD_0": square * 0.001})
        self.assertIn("no room", self.bake(self.scene(parts[2], small))["mesh"]["props"]["reason"])
        # the middle of one pixel lies 0.005 inside: too close to the side for the bake to insist on it
        spots = np.array([(2.495, 2.2), (2.495, 2.8), (2.9, 2.5)]) / 128
        self.assertEqual(self.bake(self.gltf([self.LEFT], uvs=spots))["mesh"]["props"]["reason"],
                         "the layout is smaller than a pixel at this size")

    def test_one_thing_wrong_is_told_as_one(self):
        past, dot = [(0.1, 0.1), (0.9, 0.1), (0.1, 1.2)], np.array([(2, 1.9), (3.4, 2.2), (2.2, 3.4)]) / 128
        cases = (([self.LEFT], past, "1 corner lies outside the picture"),
                 ([self.LEFT], [(np.nan, 0.1), (0.9, 0.1), (0.1, 0.9)], "1 corner lies outside the picture"),
                 ([self.LEFT], [(0.5, 0.5)] * 3, "1 surface has no room in the layout"))
        for triangles, spots, why in cases:
            with self.subTest(why=why):
                self.assertEqual(self.bake(self.gltf(triangles, uvs=spots))["mesh"]["props"]["reason"], why)
        two = ((np.add(self.LEFT, (0, 0, n)), self.core(roughnessFactor=n), {"TEXCOORD_0": dot}) for n in range(2))
        self.assertEqual(self.bake(self.scene(*two))["mesh"]["props"]["reason"],
                         "1 pixel is used by surfaces that look different there")
        self.refused(self.gltf([self.LEFT], uvs=past), "model.layout-unusable",
                     "^1 corner lies outside the picture, where nothing can be drawn$", layout="keep")

    def test_a_first_layout_that_cannot_be_read_refuses_the_file_unless_a_new_one_is_asked_for(self):
        # no picture uses it, but damage that is found while a file is read always refuses the file
        path = self.scene((plate(0), {}, {"TEXCOORD_0": np.zeros((3, 2))}))         # the plate has six points
        for layout in ("auto", "keep"):
            self.refused(path, "model.unreadable", "damaged", layout=layout)
        result = self.bake(path, layout="new")
        self.assertEqual(result["mesh"]["props"]["layout"], "new")
        model, values = read_glb(result["mesh"]["path"])
        attributes = model["meshes"][0]["primitives"][0]["attributes"]
        self.assertEqual(sorted(attributes), ["POSITION", "TEXCOORD_0"])        # the damaged list is not passed on
        self.assertEqual(len(values(attributes["TEXCOORD_0"])), len(values(attributes["POSITION"])))
        self.assertGreater(np.ptp(values(attributes["TEXCOORD_0"]), 0).min(), 0.5)
        # a layout naming a number the file does not have is refused even for a new layout: the writer would trust it
        clean = self.scene((plate(0), {}, {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}))
        with open(clean, encoding="utf-8") as f:
            gone = json.load(f)
        gone["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = 99
        for layout in ("auto", "keep", "new"):
            self.refused(self.save("gone.gltf", json.dumps(gone)), "model.unreadable", "not in it", layout=layout)

    def test_a_list_or_picture_the_file_does_not_name_refuses_the_bake(self):
        sound = self.every_list()
        self.bake(self.save("sound.gltf", json.dumps(sound)))       # the model is otherwise sound
        for case, hurt in self.missing_numbers().items():
            for layout in ("auto", "keep", "new"):
                with self.subTest(case=case, layout=layout):
                    model = json.loads(json.dumps(sound))
                    hurt(model)
                    self.refused(self.save("hurt.gltf", json.dumps(model)), "model.unreadable", layout=layout)

    def test_what_stays_in_the_file_never_points_to_what_the_bake_adds(self):
        sound = self.every_kept_list()
        self.bake(self.save("sound.gltf", json.dumps(sound)))
        for case, (hurt, said) in self.kept_numbers().items():
            with self.subTest(case=case):
                model = json.loads(json.dumps(sound))
                hurt(model)
                self.refused(self.save("hurt.gltf", json.dumps(model)), "model.unreadable", said)

    def test_a_number_that_only_an_unknown_extension_knows_does_not_refuse_the_bake(self):
        result = self.bake(self.save("own.gltf", json.dumps(self.vendor_model())))
        self.assertEqual(self.vendor_numbers(result), [7, 7, 7])
        for case, model in self.bad_pictures_beside_a_vendor().items():
            with self.subTest(case=case):
                self.refused(self.save("bad.gltf", json.dumps(model)), "model.unreadable",
                             "a picture that is not in it")

    def test_a_sparse_row_outside_its_list_refuses_the_bake(self):
        self.bake(self.sparse_rows([0, 1, 5]))
        for rows, kind in self.OUTSIDE:
            with self.subTest(rows=rows):
                self.refused(self.sparse_rows(rows, kind), "model.unreadable", "shorter than it says")

    def test_a_count_that_is_no_whole_number_refuses_the_bake(self):
        for case, model in self.odd_counts():
            with self.subTest(case=case):
                self.refused(self.save("count.gltf", json.dumps(model)), "model.unreadable", "data .* is missing")

    def test_a_whole_number_written_as_a_decimal_is_read_as_one_by_the_bake(self):
        self.same_with_decimals(self.bake)
        for case, (made, number) in self.decimals().items():
            with self.subTest(case=case):
                self.refused(self.save("number.gltf", json.dumps(made(number + 0.5))), "model.unreadable")

    def test_a_material_that_is_not_in_the_file_refuses_the_bake(self):
        for case, model in self.missing_materials():
            with self.subTest(case=case):
                self.refused(self.save("look.gltf", json.dumps(model)), "model.unreadable", self.NO_MATERIAL)

    def test_a_material_that_is_in_the_file_or_not_named_is_sound_for_the_bake(self):
        self.sound_materials(self.bake)

    def test_a_null_in_place_of_a_material_names_none(self):
        path = self.scene((plate(0), None))
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model["meshes"][0]["primitives"][0]["material"] = None
        null = self.save("null.gltf", json.dumps(model))
        for run in (self.bake, self.unwrap):
            with self.subTest(run=run.__name__):
                files = []
                for one in (path, null):
                    with open(run(one)["mesh"]["path"], "rb") as f:
                        files.append(f.read())
                self.assertEqual(*files)

    def test_a_shape_key_that_moves_no_points_stays_a_shape_key_in_a_bake(self):
        self.still_shape_keys(self.bake(self.shape_keys(), layout="new"), (1, 2, 3))
        self.still_cube(self.bake, layout="new")
        targets = self.still_shape_keys(self.bake(self.shape_keys(), layout="keep"), (1,))
        self.assertEqual([sorted(target) for target in targets[2:]], [["TEXCOORD_0"]] * 2)      # its layout still moves

    def test_a_picture_a_sound_top_level_extension_names_still_works(self):
        sound = self.every_list()
        sound["extensions"] = {"KHR_shadow": {"glowTexture": {"index": 0}, "source": 0}}  # both name a picture it has
        self.bake(self.save("ext.gltf", json.dumps(sound)))
        self.unwrap(self.save("ext.gltf", json.dumps(sound)))

    def test_triangles_without_a_surface_do_not_spoil_a_layout(self):
        # one uses a point twice, the other has its corners in one line: neither needs room, and no point is split
        points = np.concatenate((np.reshape(plate(0), (-1, 3)), [(0.1,) * 3, (0.3,) * 3, (0.7,) * 3]))
        spots = np.concatenate((points[:6, [0, 2]] * 0.8 + 0.1, np.full((3, 2), 0.5)))
        lists = {"points": self.packed(points), "spots": self.packed(spots),
                 "order": self.packed([0, 0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8], "<u2")}
        path = self.assemble("thin.gltf", lists, [{"attributes": {"POSITION": "points", "TEXCOORD_0": "spots"},
                                                   "indices": "order"}])
        result = self.bake(path)
        self.assertEqual(result["mesh"]["props"]["layout"], "kept")
        model, values = read_glb(result["mesh"]["path"])
        part = model["meshes"][0]["primitives"][0]
        np.testing.assert_allclose(values(part["attributes"]["TEXCOORD_0"]), spots, atol=1e-6)
        self.assertEqual(values(part["indices"]).ravel().tolist(), [0, 0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    def test_a_flat_triangle_that_rounding_bends_needs_no_room_but_a_thin_one_does(self):
        # a point on a side of a square leaves a flat triangle there; turned and stored in 32 bits it is not quite flat
        corners = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.3, 0, 0)])
        order = [0, 1, 2, 0, 2, 3, 0, 4, 1]
        spots, random = corners[order, :2] * 0.8 + 0.1, np.random.default_rng(1)
        for turn in range(6):
            points = corners @ np.linalg.qr(random.normal(size=(3, 3)))[0]
            with self.subTest(turn=turn):
                props = self.bake(self.gltf(points[order], uvs=spots))["mesh"]["props"]
                self.assertEqual((props["layout"], props.get("reason")), ("kept", None))
        # nothing thinner than the step on which points are joined into one counts as a surface
        spots[6:] = (0.1, 0.05), (0.5, 0.05), (0.9, 0.05)
        room = "1 surface has no room in the layout"
        for wide, height, why in ((1, 1e-3, room), (1, 3e-6, room), (0.01, 3e-6, room), (1, 7e-7, None),
                                  (1, 3e-7, None)):
            thin = [*corners[order[:6]], (0, 0.5, 0), (wide / 2, 0.5, height), (wide, 0.5, 0)]
            with self.subTest(wide=wide, height=height):
                self.assertEqual(self.bake(self.gltf(thin, uvs=spots))["mesh"]["props"].get("reason"), why)

    def test_far_from_the_origin_a_surface_is_what_the_file_can_hold(self):
        # 32 bits hold the numbers of a point 1,000 units away in steps of 0.00006, which bends a flat triangle more
        corners = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.3, 0, 0), (0, 0.5, 0), (0.5, 0.5, 1e-3),
                            (1, 0.5, 0)])
        flat, thin = [0, 1, 2, 0, 2, 3, 0, 4, 1], [0, 1, 2, 0, 2, 3, 5, 6, 7]
        spots, random = corners[:, :2] * 0.8 + 0.1, np.random.default_rng(1)
        spots[5:] = (0.1, 0.05), (0.5, 0.05), (0.9, 0.05)
        room, away = "1 surface has no room in the layout", np.array((0.6, 0.6, 0.53))
        for turn in range(3):
            turned = corners @ np.linalg.qr(random.normal(size=(3, 3)))[0]
            for far, scale, order, why in ((100, 1, flat, None), (1000, 1, flat, None), (1000, 100, flat, None),
                                           (1000, 0.01, flat, None), (1000, 1, thin, room), (1000, 100, thin, room),
                                           (1000, 0.01, thin, room)):
                with self.subTest(turn=turn, far=far, scale=scale, thin=order is thin):
                    path = self.gltf((turned + away * far)[order], uvs=spots[order], node={"scale": [scale] * 3})
                    self.assertEqual(self.bake(path)["mesh"]["props"].get("reason"), why)
        # each part has its own rounding: what one part cannot hold is a surface in another
        half, low = spots * (0.5, 1), corners * (1, 1, 0.03)
        path = self.scene((low[thin], {}, {"TEXCOORD_0": half[thin]}),
                          (corners[flat] + away * 1000 + (0, 0, 1), {}, {"TEXCOORD_0": half[flat] + (0.5, 0)}),
                          nodes=[{"mesh": 0}, {"mesh": 1, "translation": (away * -1000).tolist()}])
        self.assertEqual(self.bake(path)["mesh"]["props"].get("reason"), room)

    def test_points_stored_as_whole_numbers_are_judged_by_their_own_steps(self):
        # files made small for the web hold their points like this, and a node gives the model its size back
        corners = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.3, 0, 0), (0, 0.5, 0), (0.5, 0.5, 1e-3),
                            (1, 0.5, 0)])
        flat, thin = [0, 1, 2, 0, 2, 3, 0, 4, 1], [0, 1, 2, 0, 2, 3, 5, 6, 7]
        spots, random = corners[:, :2] * 0.8 + 0.1, np.random.default_rng(1)
        spots[5:] = (0.1, 0.05), (0.5, 0.05), (0.9, 0.05)
        room = "1 surface has no room in the layout"
        for turn in range(3):
            turned = corners @ np.linalg.qr(random.normal(size=(3, 3)))[0]
            # in 8 bits, a triangle that is 0.001 high is thinner than one step
            for kind, most, across, start, order, why in (("<i2", 32767, 20000, 0, flat, None),
                                                          ("<i2", 32767, 20000, 0, thin, room),
                                                          ("u1", 255, 80, 120, flat, None)):
                for shares in (False, True):
                    with self.subTest(turn=turn, kind=kind, shares=shares, thin=order is thin):
                        whole = np.rint(turned[order] * across + start)
                        lists = {"points": self.packed(whole, kind, 8, normalized=shares),
                                 "spots": self.packed(spots[order])}
                        path = self.assemble("small.gltf", lists,
                                             [{"attributes": {"POSITION": "points", "TEXCOORD_0": "spots"}}],
                                             nodes=[{"mesh": 0, "scale": [(most if shares else 1) / across] * 3}],
                                             extensionsUsed=["KHR_mesh_quantization"])
                        self.assertEqual(self.bake(path)["mesh"]["props"].get("reason"), why)

    def whole(self, points, spots, kind, **node):
        """Why the layout of these loose triangles, stored as whole numbers, is not kept."""
        lists = {"points": self.packed(points, kind, 8), "spots": self.packed(spots)}
        path = self.assemble("whole.gltf", lists, [{"attributes": {"POSITION": "points", "TEXCOORD_0": "spots"}}],
                             nodes=[{"mesh": 0, **node}], extensionsUsed=["KHR_mesh_quantization"])
        return self.bake(path)["mesh"]["props"].get("reason")

    def test_a_small_face_needs_room_also_when_it_is_only_a_step_wide(self):
        # one face of a box on a single place of the layout: only long thin triangles are passed over
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.25
        spots = np.concatenate([square + (side % 3 * 0.3, side // 3 * 0.3) for side in range(6)])
        spots[-6:] = 0.95
        room = "2 surfaces have no room in the layout"
        for kind in ("u1", "<i2"):
            for side in (1, 2, 4):
                with self.subTest(kind=kind, side=side):
                    self.assertEqual(self.whole(np.reshape(crate((0,) * 3, (side,) * 3), (-1, 3)), spots, kind), room)
        # a fine curved sheet in 8 bits, where every triangle is only two or three steps wide
        rows, columns = (grid.ravel() for grid in np.mgrid[:16, :16])
        spots = np.stack((columns, rows), 1)[:, None] + np.array([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)])
        heights = np.rint(((spots - 8) ** 2).sum(2) / 8)
        points, spots = np.dstack((spots * 2, heights)).reshape(-1, 3), spots.reshape(-1, 2) / 16
        self.assertIsNone(self.whole(points, spots, "u1"))
        spots[600:606] = spots[600]
        self.assertEqual(self.whole(points, spots, "u1"), room)

    def test_steps_are_carried_through_a_node_that_turns_and_stretches(self):
        # a sixth of a full turn around the axis (1, 1, 1), after a scale of its own along each axis
        node = {"rotation": [12 ** -0.5] * 3 + [0.75 ** 0.5], "scale": [1, 10, 0.1]}
        square = np.reshape(plate(0), (-1, 3))
        spots = np.concatenate((square[:, [0, 2]] * 0.8 + 0.1, [(0.1, 0.05), (0.5, 0.05), (0.9, 0.05)]))
        # Two steps are 22 long there. Without the turn they would be 20, with turn and scale mixed up 33.
        for thin, why in (([(0, 0, 0), (21, 25, 0), (0, 50, 0)], None),
                          ([(0, 0, 0), (200, 3, 0), (400, 0, 0)], "1 surface has no room in the layout")):
            self.assertEqual(self.whole(np.concatenate((square * 50, thin)), spots, "<i2", **node), why)

    def test_a_shape_that_moves_a_kept_layout_still_moves_it(self):
        points = np.array([(9, 9, 9), (0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)])      # nothing uses the first
        spots, order = points[:, [0, 2]] * 0.8 + 0.1, [1, 2, 3, 1, 3, 4]
        rows = {"POSITION": points, "TEXCOORD_0": spots, "TEXCOORD_1": spots / 2, "COLOR_0": points * 0 + 1}
        moves = {"POSITION": points / 4, "TEXCOORD_0": spots / 8, "TEXCOORD_1": spots / 16, "COLOR_0": points * 0}
        lists = {name: self.packed(values) for name, values in rows.items()}
        lists.update({f"move {name}": self.packed(values) for name, values in moves.items()})
        lists["order"] = self.packed(order, "<u2")
        target = {name: list(lists).index(f"move {name}") for name in moves}
        path = self.assemble("moving.gltf", lists, [{"attributes": {name: name for name in rows}, "indices": "order",
                                                     "targets": [target]}])
        # No picture uses either layout here: a new layout drops the first one and keeps the spare under its number.
        for layout, names in (("auto", ["POSITION", "TEXCOORD_0", "TEXCOORD_1"]), ("new", ["POSITION", "TEXCOORD_1"])):
            with self.subTest(layout=layout):
                result = self.bake(path, layout=layout)
                self.assertEqual(result["mesh"]["props"]["layout"], "kept" if layout == "auto" else "new")
                model, values = read_glb(result["mesh"]["path"])
                part = model["meshes"][0]["primitives"][0]
                [moved], corners = part["targets"], values(part["indices"]).ravel()
                self.assertEqual(sorted(moved), names)      # the colour is in the picture now
                for name in names:
                    rows = values(moved[name])
                    np.testing.assert_allclose(rows[corners], moves[name][order], atol=1e-6, err_msg=name)
                    self.assertEqual(len(rows), len(values(part["attributes"]["POSITION"])))
                self.numbers_start_at_zero(result)

    def test_a_bake_carries_a_shape_keys_layout_to_where_a_clear_coat_moves_it(self):
        # The old first layout is kept by a clear coat; under a new layout it moves, and its movement moves with it.
        first, moved = [(0, 0), (1, 0), (0, 1)], [(0.1, 0.1), (0.2, 0.1), (0.1, 0.2)]
        lists = {"P": self.packed(self.LEFT), "U": self.packed(first), "MU": self.packed(moved),
                 "O": self.packed([0, 1, 2], "<u2")}
        primitive = {"attributes": {"POSITION": "P", "TEXCOORD_0": "U"}, "indices": "O", "material": 0,
                     "targets": [{"TEXCOORD_0": list(lists).index("MU")}]}
        coat = {"KHR_materials_clearcoat": {"clearcoatTexture": {"index": 0}}}
        path = self.assemble("coat.gltf", lists, [primitive], materials=[{"extensions": coat}],
                             **self.inside(png("red")))
        result = self.bake(path, layout="new")
        self.assertEqual(result["mesh"]["props"]["layout"], "new")
        model, values = read_glb(result["mesh"]["path"])
        part = model["meshes"][0]["primitives"][0]
        [look] = model["materials"][part["material"]]["extensions"].values()
        where = look["clearcoatTexture"]["texCoord"]
        [shape_key], order = part["targets"], values(part["indices"]).ravel()
        self.assertEqual(sorted(shape_key), [f"TEXCOORD_{where}"])  # only the moved first layout, under its number
        np.testing.assert_allclose(values(shape_key[f"TEXCOORD_{where}"])[order], moved, atol=1e-6)
        self.numbers_start_at_zero(result)

    def numbers_start_at_zero(self, result):
        """Every part's COLOR_ and TEXCOORD_ layers run 0, 1, 2, ... with no gap, as glTF wants."""
        model, _ = read_glb(result["mesh"]["path"])
        for mesh in model["meshes"]:
            for part in mesh["primitives"]:
                for stem in ("COLOR_", "TEXCOORD_"):
                    nums = sorted(int(name[len(stem):]) for name in part["attributes"] if name.startswith(stem))
                    self.assertEqual(nums, list(range(len(nums))), f"{stem} of {sorted(part['attributes'])}")

    def colours(self, triangles, first, spare=None, target=None):
        """Bake one triangle with a first colour and maybe a spare one, and give back its written part and reader."""
        lists = {"P": self.packed(triangles), "U": self.packed([(0, 0), (1, 0), (0, 1)]),
                 "C0": self.packed(first), "O": self.packed([0, 1, 2], "<u2")}
        attributes = {"POSITION": "P", "TEXCOORD_0": "U", "COLOR_0": "C0"}
        if spare is not None:
            lists["C1"] = self.packed(spare)
            attributes["COLOR_1"] = "C1"
        if target is not None:
            for name, values in target.items():
                lists[f"m{name}"] = self.packed(values)
            target = {name: list(lists).index(f"m{name}") for name in target}
        primitive = {"attributes": attributes, "indices": "O", "material": 0}
        if target:
            primitive["targets"] = [target]
        path = self.assemble("colours.gltf", lists, [primitive], materials=[self.core(baseColorFactor=[1, 1, 1, 1])],
                             **self.inside(png("red")))
        result = self.bake(path, layout="keep")
        model, values = read_glb(result["mesh"]["path"])
        return result, model["meshes"][0]["primitives"][0], values

    def test_a_bake_keeps_the_colours_past_the_first(self):
        spare = [(0.1, 0.2, 0.3, 1), (0.4, 0.5, 0.6, 1), (0.7, 0.8, 0.9, 1)]       # COLOR_1 stays as it is
        move0, move1 = [(0, 0, 0, 0)] * 3, [(0.05, 0.06, 0.07, 0)] * 3
        result, part, values = self.colours(self.LEFT, [(0.9, 0.8, 0.7, 1)] * 3, spare,
                                             {"COLOR_0": move0, "COLOR_1": move1})
        order = values(part["indices"]).ravel()
        white = values(part["attributes"]["COLOR_0"])       # a plain white first colour keeps the numbers from 0
        self.assertEqual((white.dtype, white.min(), white.max()), (np.dtype("u1"), 255, 255))
        np.testing.assert_allclose(values(part["attributes"]["COLOR_1"])[order], spare, atol=1e-6)
        [shape_key] = part["targets"]
        self.assertEqual(sorted(shape_key), ["COLOR_1"])        # the shape key loses only its COLOR_0 movement
        np.testing.assert_allclose(values(shape_key["COLOR_1"])[order], move1, atol=1e-6)
        self.numbers_start_at_zero(result)
        # a part that has only a first colour loses it and gets no white one
        _, plain, _ = self.colours(self.LEFT, [(0.5, 0.5, 0.5, 1)] * 3)
        self.assertEqual([name for name in plain["attributes"] if name.startswith("COLOR_")], [])

    def _pointer(self, pointer):
        """An animation channel target that drives a value by a glTF pointer."""
        return {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": pointer}}}

    def with_movement(self, target, model=None):
        """A bakeable plate and one animation channel aimed by target; model lets a caller bring its own materials."""
        if model is None:
            scene = self.scene((plate(0), self.core(baseColorFactor=[1, 0, 0, 1], metallicFactor=0.5)))
            with open(scene, encoding="utf-8") as f:
                model = json.load(f)
        blob = np.array([0, 1], "<f4").tobytes() + np.zeros((2, 4), "<f4").tobytes()
        uri = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
        model.setdefault("buffers", []).append({"byteLength": len(blob), "uri": uri})
        buffer, views, nums = len(model["buffers"]) - 1, len(model["bufferViews"]), len(model["accessors"])
        model["bufferViews"] += [{"buffer": buffer, "byteLength": 8},
                                 {"buffer": buffer, "byteOffset": 8, "byteLength": 32}]
        model["accessors"] += [{"bufferView": views, "componentType": 5126, "count": 2, "type": "SCALAR",
                                "min": [0], "max": [1]},
                               {"bufferView": views + 1, "componentType": 5126, "count": 2, "type": "VEC4"}]
        model["animations"] = [{"channels": [{"sampler": 0, "target": target}],
                                "samplers": [{"input": nums, "output": nums + 1}]}]
        return self.save("moved.gltf", json.dumps(model))

    def test_a_movement_of_a_baked_material_value_is_refused(self):
        for pointer in ("/materials/0/pbrMetallicRoughness/baseColorFactor",
                        "/materials/0/pbrMetallicRoughness/metallicFactor",
                        "/materials/0/pbrMetallicRoughness/roughnessFactor", "/materials/0/occlusionTexture/strength",
                        *(f"/materials/0/pbrMetallicRoughness/{name}/extensions/KHR_texture_transform/offset"
                          for name in ("baseColorTexture", "metallicRoughnessTexture"))):
            with self.subTest(pointer=pointer):
                fix = self.refused(self.with_movement(self._pointer(pointer)), "model.animated-material",
                                   "draws into the maps")
                self.assertEqual(fix, "bake the model without that movement")

    def test_a_movement_of_a_spec_gloss_value_the_bake_draws_is_refused(self):
        glossy = {"extensions": {"KHR_materials_pbrSpecularGlossiness":
                                 {"glossinessFactor": 0.3, "diffuseFactor": [1, 0, 0, 1]}}}
        for value in ("glossinessFactor", "diffuseFactor",
                      *(f"{name}/extensions/KHR_texture_transform/offset"
                        for name in ("diffuseTexture", "specularGlossinessTexture"))):
            with self.subTest(value=value):
                with open(self.scene((plate(0), glossy)), encoding="utf-8") as f:
                    model = json.load(f)
                target = self._pointer(f"/materials/0/extensions/KHR_materials_pbrSpecularGlossiness/{value}")
                self.refused(self.with_movement(target, model), "model.animated-material")

    def test_a_movement_of_a_variant_only_material_is_fine_but_a_shown_one_is_refused(self):
        import glb
        used = {"extensionsUsed": [glb.VARIANTS], "extensions": {glb.VARIANTS: {"variants": [{"name": "a"}]}}}
        pointer = self._pointer("/materials/1/pbrMetallicRoughness/baseColorFactor")
        # material 1 is only the variant of the one part: the bake never paints it, so a movement of it is fine
        with open(self.scene((plate(0), self.core(baseColorFactor=[1, 0, 0, 1])), **used), encoding="utf-8") as f:
            variant = json.load(f)
        variant["materials"].append(self.core(baseColorFactor=[0, 1, 0, 1], metallicFactor=0.25))
        variant["meshes"][0]["primitives"][0]["extensions"] = {
            glb.VARIANTS: {"mappings": [{"material": 1, "variants": [0]}]}}
        self.bake(self.with_movement(pointer, json.loads(json.dumps(variant))))
        # a second part shows material 1 as its own look, so the bake paints it and the movement is refused
        shown = self.scene((plate(0), self.core(baseColorFactor=[1, 0, 0, 1])),
                           (plate(1), self.core(baseColorFactor=[0, 1, 0, 1], metallicFactor=0.25)), **used)
        with open(shown, encoding="utf-8") as f:
            model = json.load(f)
        model["meshes"][0]["primitives"][0]["extensions"] = {
            glb.VARIANTS: {"mappings": [{"material": 1, "variants": [0]}]}}
        self.refused(self.with_movement(pointer, model), "model.animated-material")

    def test_a_known_extension_is_checked_even_beside_an_unknown_one(self):
        sound = self.every_list()
        bad = json.loads(json.dumps(sound))        # a known extension names a picture the file does not have
        bad["extensionsUsed"] = ["VENDOR_x"]
        bad["extensions"] = {"VENDOR_x": {}, "KHR_shadow": {"glowTexture": {"index": 99}}}
        self.refused(self.save("bad.gltf", json.dumps(bad)), "model.unreadable")
        self.stopped(self.save("bad.gltf", json.dumps(bad)), "model.unreadable")
        fine = json.loads(json.dumps(sound))       # an unknown extension keeps its number, carried untouched
        fine["extensionsUsed"] = ["VENDOR_x"]
        fine["extensions"] = {"VENDOR_x": {"glowTexture": {"index": 99}}}
        self.bake(self.save("fine.gltf", json.dumps(fine)))
        self.unwrap(self.save("fine.gltf", json.dumps(fine)))
        # a sound texture holding an unknown extension's own source is carried through: the writer walks no texture then
        inside = json.loads(json.dumps(sound))
        inside["extensionsUsed"] = ["VENDOR_x"]
        inside["extensions"] = {"VENDOR_x": {}}
        inside["textures"][0] = {"source": 0, "extensions": {"VENDOR_video": {"source": 3}}}
        self.bake(self.save("inside.gltf", json.dumps(inside)))
        self.unwrap(self.save("inside.gltf", json.dumps(inside)))
        # the writer still adds an image and a sampler, so a plain, basisu or sampler number at the count the file came
        # with would point at the new colour picture: those are checked even beside an unknown extension (one image,
        # one sampler here), unlike a source only the unknown extension holds, which the writer leaves alone (inside)
        bad = {"source the image count": ({"source": 1}, "picture"),
               "only basisu, source the count": ({"extensions": {"KHR_texture_basisu": {"source": 1}}}, "picture"),
               "sampler the sampler count": ({"source": 0, "sampler": 1}, "sampler"),
               "source not in the file": ({"source": 99}, "picture")}
        for case, (texture, word) in bad.items():
            with self.subTest(case=case):
                hurt = json.loads(json.dumps(sound))
                hurt["extensionsUsed"] = ["VENDOR_x"]
                hurt["extensions"] = {"VENDOR_x": {}}
                hurt["textures"][0] = texture
                self.stopped(self.save("hurt.gltf", json.dumps(hurt)), "model.unreadable")
                for layout in ("keep", "new"):
                    self.refused(self.save("hurt.gltf", json.dumps(hurt)), "model.unreadable",
                                 "points to a " + word, layout=layout)

    def test_a_null_sampler_on_a_bump_is_passed_over(self):
        sound = self.every_list()
        sound["textures"][0]["sampler"] = None     # invalid glTF, but the unwrap wrote it before
        self.unwrap(self.save("null.gltf", json.dumps(sound)))

    def test_nulls_the_picture_side_pass_and_a_list_or_texture_null_is_damaged(self):
        # Nulls on the picture side (extensions, source, sampler) are passed over. A null texture is damage, and so is
        # a null in any list of a part that is rewritten, also in one that the unwrap then drops.
        sound = self.every_list()
        attributes, lists = sound["meshes"][0]["primitives"][0]["attributes"], sound["accessors"]
        spare = lists[attributes["TEXCOORD_0"]]         # once more as a layout of its own, which no picture uses
        sound["bufferViews"].append(dict(sound["bufferViews"][spare["bufferView"]]))
        lists.append({**spare, "bufferView": len(sound["bufferViews"]) - 1})
        attributes["TEXCOORD_1"] = len(lists) - 1

        def dropped(model):     # the list and the view of that layout: the unwrap leaves it out, a bake carries it
            return model["accessors"][-1], model["bufferViews"][-1]
        model, _ = read_glb(self.unwrap(self.save("sound.gltf", json.dumps(sound)))["mesh"]["path"])
        names = [name for name in model["meshes"][0]["primitives"][0]["attributes"] if name.startswith("TEXCOORD")]
        self.assertEqual(len(names), 2)         # the new layout and the old first one, which the bump uses
        passes = {"extensions at the top": ["extensions"], "a texture's extensions": ["textures", 0, "extensions"],
                  "a texture's source": ["textures", 0, "source"], "a texture's sampler": ["textures", 0, "sampler"]}
        for place, keys in passes.items():
            with self.subTest(passes=place):
                model = json.loads(json.dumps(sound))
                node = model
                for key in keys[:-1]:
                    node = node[key]
                node[keys[-1]] = None
                self.unwrap(self.save("null.gltf", json.dumps(model)))
        for place in ("a null texture", "a null webp extension", "bufferView", "componentType", "type", "byteOffset",
                      "a null view", "a null view field"):
            with self.subTest(damaged=place):
                model = json.loads(json.dumps(sound))
                if place == "a null texture":
                    model["textures"][0] = None
                elif place == "a null webp extension":
                    model["textures"][0]["extensions"] = {"EXT_texture_webp": None}
                elif place == "a null view":
                    model["bufferViews"][dropped(model)[0]["bufferView"]] = None
                elif place == "a null view field":
                    dropped(model)[1]["byteLength"] = None
                else:
                    dropped(model)[0][place] = None
                path = self.save("null.gltf", json.dumps(model))
                self.stopped(path, "model.unreadable")
                for layout in ("keep", "new"):
                    self.refused(path, "model.unreadable", layout=layout)

    def short_plate(self, kind):
        """A six-point plate whose named carried list has only three rows; kind picks the list and its picture."""
        full = np.reshape([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 0), (1, 0, 1), (0, 0, 1)], (-1, 3))
        uv, short2, short4 = full[:, [0, 2]] * 0.8 + 0.1, np.zeros((3, 2), "<f4"), np.zeros((3, 4), "<f4")
        lists = {"P": self.packed(full), "U": self.packed(uv), "I": self.packed([0, 1, 2, 3, 4, 5], "<u2")}
        attributes, material, targets = {"POSITION": "P", "TEXCOORD_0": "U"}, None, None
        if kind in ("layout used", "layout unused"):
            lists["S"] = self.packed(short2); attributes["TEXCOORD_1"] = "S"
            material = {"normalTexture": {"index": 0, "texCoord": 1}} if kind == "layout used" else None
        elif kind == "first layout used":
            lists["U"] = self.packed(short2); material = {"normalTexture": {"index": 0, "texCoord": 0}}
        elif kind == "colour":
            lists["C0"] = self.packed([(1, 1, 1, 1)] * 6); lists["S"] = self.packed(short4)
            attributes["COLOR_0"], attributes["COLOR_1"] = "C0", "S"
        elif kind == "shape layout":
            lists["T1"] = self.packed(uv); attributes["TEXCOORD_1"] = "T1"
            lists["S"] = self.packed(short2); targets = [{"TEXCOORD_1": "S"}]
        elif kind == "shape colour":
            lists["C0"] = self.packed([(1, 1, 1, 1)] * 6); lists["C1"] = self.packed([(0.5, 0.5, 0.5, 1)] * 6)
            attributes["COLOR_0"], attributes["COLOR_1"] = "C0", "C1"
            lists["S"] = self.packed(short4); targets = [{"COLOR_1": "S"}]
        primitive = {"attributes": attributes, "indices": "I", **({"material": 0} if material else {})}
        more = {"materials": [material], **self.inside(png("red"))} if material else {}
        path = self.assemble("short.gltf", lists, [primitive], **more)
        if targets:
            with open(path, encoding="utf-8") as f:
                model = json.load(f)
            prim = model["meshes"][0]["primitives"][0]
            prim["targets"] = [{k: list(lists).index(v) for k, v in t.items()} for t in targets]
            path = self.save("short.gltf", json.dumps(model))
        return path

    def test_a_carried_list_a_row_short_is_a_damaged_model(self):
        # three rows for six points: a carried list is caught where it is used, a dropped one is left alone
        refuse_unwrap = {"layout used", "first layout used"}
        for kind in ("layout used", "layout unused", "first layout used", "colour", "shape layout", "shape colour"):
            path = self.short_plate(kind)
            with self.subTest(kind=kind, path="unwrap"):
                (self.stopped if kind in refuse_unwrap else lambda p, _: self.unwrap(p))(path, "model.unreadable")
            for layout in ("keep", "new"):
                with self.subTest(kind=kind, layout=layout):
                    self.refused(path, "model.unreadable", layout=layout)

    def test_a_fault_in_the_writer_stays_the_programs_not_the_models(self):
        import glb
        # IndexError and KeyError are exactly what the reading guard takes for damage; the write guard must not, so a
        # fault inside write (not a glb.Unreadable) stays this program's, raw, through both the unwrap and the bake
        path = self.scene((plate(0), {}))
        for fault in (IndexError("gone"), KeyError("gone"), RuntimeError("disk gone")):
            for run, settings in ((adapter.unwrap_model, self.CHOICES), (adapter.bake_model, self.QUICK)):
                with self.subTest(fault=type(fault).__name__, run=run.__name__):
                    out = tempfile.mkdtemp(dir=self.tmp)
                    with mock.patch.object(glb.Model, "_save", side_effect=fault):      # a fault inside write
                        with self.assertRaises(type(fault)):        # not a Stop: it stays provider.failed
                            run(path, settings, out)
                    self.assertEqual(os.listdir(out), [])

    def test_a_short_sparse_normal_is_refused_and_a_sound_one_passes(self):
        self.unwrap(self.sparse_plate(3))                        # a sound sparse normal passes
        with self.no_layout():
            self.stopped(self.sparse_plate(99), "model.unreadable")     # 99 rows do not fit the sparse views

    def test_a_movement_the_bake_does_not_touch_or_of_another_material_is_fine(self):
        for pointer in ("/materials/0/emissiveFactor", "/materials/0/normalTexture/scale",
                        "/materials/0/extensions/KHR_materials_pbrSpecularGlossiness/specularFactor",
                        "/nodes/0/translation", "/cameras/0/perspective/yfov"):
            with self.subTest(pointer=pointer):
                self.bake(self.with_movement(self._pointer(pointer)))
        self.bake(self.with_movement({"node": 0, "path": "translation"}))       # a plain channel, no pointer extension
        with open(self.scene((plate(0), self.core(baseColorFactor=[1, 0, 0, 1]))), encoding="utf-8") as f:
            spare = json.load(f)
        spare["materials"].append(self.core(baseColorFactor=[0, 1, 0, 1]))      # a material no baked part uses may move
        self.bake(self.with_movement(self._pointer("/materials/1/pbrMetallicRoughness/baseColorFactor"), spare))

    def test_only_a_layout_that_has_to_be_kept_gets_the_advice_to_make_another(self):
        small = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.001 + 0.1}
        path = self.scene((plate(0), {}, small))
        self.assertIn("choose the layout auto or new", self.refused(path, "model.nothing-to-draw", layout="keep"))
        narrow = self.gltf([self.NARROW])
        for layout in ("auto", "new"):
            self.assertEqual(self.refused(narrow, "model.nothing-to-draw", layout=layout),
                             "choose a larger size, or export it again as a mesh")

    def test_a_kept_layout_gets_the_margin_that_was_asked_for(self):
        # its picture is turned and on another layout: keep does not mind, the picture is read where it lies
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        info = {"index": 0, "texCoord": 1, "extensions": {"KHR_texture_transform": {"offset": [0.5, 0]}}}
        path = self.scene((plate(0), {"occlusionTexture": info}, {"TEXCOORD_0": square, "TEXCOORD_1": square}),
                          **self.inside(png("black")))
        with self.marked(255):
            black = [(self.maps(self.bake(path, layout="keep", occlusion="keep", gap=gap))["occlusion"] == 0).sum()
                     for gap in (2, 16)]
        narrow, wide = np.sqrt(black)           # of two squares: half the gap more on each side
        self.assertEqual(wide - narrow, 14)
        self.assertLess(abs(narrow - 104), 3)

    FLOOR, CRATE = plate(0, 4, 0), crate((-0.5, 0, -0.5), (0.5, 1, 0.5))

    def shade(self, path, **settings):
        result = self.bake(path, **{"occlusion": "bake", **settings})
        seen = self.texels(result)
        seen.props = result["mesh"]["props"]
        seen.value = self.maps(result)["occlusion"][seen.row, seen.column] / 255
        x, y, z = seen.point.T
        seen.floor = (seen.mesh == 0) & (abs(z) < 0.45) & (abs(x) > 0.55) & (abs(x) < 1.95)
        seen.wall = (seen.mesh == 1) & (abs(seen.facing[:, 0]) > 0.9) & (y > 0.05) & (y < 0.95) & (abs(z) < 0.45)
        return seen

    def middle(self, seen, mesh=0):
        """The average in the middle of a plate that reaches from 0 to 1 and faces up."""
        own = (seen.mesh == mesh) & (seen.facing[:, 1] > 0.9) & (abs(seen.point[:, [0, 2]] - 0.5) < 0.1).all(1)
        return seen.value[own].mean()

    def test_occlusion_follows_the_closed_form_on_a_floor_and_a_hard_edged_wall(self):
        seen = self.shade(self.scene((self.FLOOR, {}), (self.CRATE, {})), quality="clean")
        self.assertEqual(seen.props["samples"], 256)
        x, y, z = seen.point.T
        for own, want in ((seen.floor, open_sky(1, abs(x) - 0.5, 0.5 + z, 0.5 - z, 4)),
                          (seen.wall, open_sky(1.5, y, 2 + z, 2 - z, 4))):
            self.assertGreater(own.sum(), 500)
            self.assertLess(np.sqrt(((seen.value - want)[own] ** 2).mean()), 0.01)

    def test_the_files_own_smooth_shading_is_followed(self):
        round_ones = np.reshape(crate((-0.5,) * 3, (0.5,) * 3), (-1, 3)) * 2 / np.sqrt(3)
        seen = self.shade(self.scene((self.FLOOR, {}), (self.CRATE, {}, {"NORMAL": round_ones})), quality="fast")
        self.assertGreater(seen.value[seen.wall & (seen.point[:, 1] > 0.9)].mean(), 0.9)        # 0.86 with hard edges
        self.assertLess(seen.value[seen.wall].mean(), 0.9)

    @shaded
    def test_every_pixel_gets_all_its_rays_and_is_not_smoothed(self):
        with open(os.path.join(HERE, "..", "..", "..", "spec", "capabilities", "3d", "texture", "bake.yaml"),
                  encoding="utf-8") as f:
            levels = re.search(r"quality: .*enum: \[(.*?)\]", f.read())[1].split(", ")
        few = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.1 + 0.4}     # few pixels for many rays
        path, got = self.scene((plate(0), {}, few)), {}
        for level in levels:
            told = self.bake(path, quality=level)["mesh"]["props"]["samples"]
            cycles = adapter.bpy.context.scene.cycles
            got[level] = told, cycles.samples
            self.assertEqual((cycles.device, cycles.use_adaptive_sampling, cycles.use_denoising), ("CPU", False, False))
        self.assertEqual(got, {"draft": (32, 32), "fast": (128, 128), "clean": (256, 256), "finest": (1024, 1024)})

    def test_smaller_maps_get_more_rays(self):
        import bake
        for sizes, want in (((128, 256, 512), [32, 128, 256, 1024]), ((1024, 1400), [16, 64, 128, 512]),
                            ((1500, 2048, 4096, 8192), [8, 32, 64, 256])):
            for size in sizes:
                with self.subTest(size=size):
                    self.assertEqual([bake.rays(level, size) for level in ("draft", "fast", "clean", "finest")], want)

    @shaded
    def test_a_model_that_nothing_shades_gets_one_look(self):
        import bake
        single, seen = bake._pass, []

        def one(thing, way, picture, look, kind, *more):
            rows = single(thing, way, picture, look, kind, *more)
            if kind == "DIFFUSE":
                seen.append(look)
                rows[tuple(np.argwhere(rows[:, :, 0] != bake.MARK)[:1].T)] = 0.5        # as from a ray just at an edge
            return rows

        def look(path, **settings):
            del seen[:]
            with mock.patch.object(bake, "_pass", one):
                shade = self.maps(self.bake(path, **settings))["occlusion"]
            return len(seen), shade
        number, shade = look(CUBE)
        self.assertEqual((number, np.unique(shade).tolist()), (1, [255]))
        x, z = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(-1, 1, 13))
        points, grid = np.stack((x, (x * x + z * z) / 2, z), -1).reshape(-1, 3), np.arange(169).reshape(13, 13)
        a, b, c, d = (part.ravel() for part in (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]))
        bowl = points[np.concatenate((np.c_[a, b, c], np.c_[a, c, d]))]         # its map is nearly white
        for name, parts in (("a crate on a floor", ((self.FLOOR, {}), (self.CRATE, {}))), ("a bowl", ((bowl, {}),))):
            with self.subTest(name):
                self.assertEqual(look(self.scene(*parts), reach=0.1)[0], 4)
        with mock.patch.object(bake, "rays", return_value=16):          # four rays in a pass are too few to tell
            self.assertEqual(look(CUBE)[0], 4)
        # a floor in the first tile, its roof in the last one, and two tiles without anything, which get no look at all
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.4 + 0.05
        path = self.scene((plate(0), {}, {"TEXCOORD_0": square}), (plate(0.2), {}, {"TEXCOORD_0": square + 0.5}))
        with mock.patch.object(bake, "TILE", 64):
            number, shade = look(path, layout="keep")
        self.assertEqual(number, 4 + 1)
        self.assertLess(shade[28:36, 28:36].max(), 200)
        self.assertEqual(shade[92:100, 92:100].min(), 255)

    @shaded
    def test_all_passes_with_the_move_of_the_first_one_have_to_agree(self):
        import bake
        first, *others = bake.shade_looks(32)
        for answers, want in (([True, True], 2), ([True, False], 5), ([False], 5)):        # a no is not asked again
            with self.subTest(answers=answers), mock.patch.object(bake, "_nothing_shades", side_effect=answers), \
                    mock.patch.object(bake, "shade_looks", return_value=[first, first._replace(), *others]), \
                    mock.patch.object(bake, "_pass", wraps=bake._pass) as passes:
                self.bake(CUBE)
                self.assertEqual(passes.call_count, want)

    def test_two_pixels_side_by_side_are_shade_and_one_is_not(self):
        import bake
        for name, spots, want in (("one", [(3, 3)], True), ("two in a row", [(3, 3), (3, 4)], False),
                                  ("two in a column", [(3, 3), (4, 3)], False),
                                  ("two over a corner", [(3, 3), (4, 4)], True)):
            rows = np.ones((8, 8, 3), np.float32)
            rows[tuple(np.transpose(spots))] = 0.9
            with self.subTest(name):
                self.assertEqual(bake._nothing_shades(rows, np.ones((8, 8), bool)), want)
        rows[3, 4] = bake.MARK          # not drawn, and so no shade
        self.assertTrue(bake._nothing_shades(rows, rows[:, :, 0] != bake.MARK))
        for light, want in ((1 - 1 / 400, False), (1 - 1 / 600, True)):         # less than half a step of the map
            self.assertEqual(bake._nothing_shades(np.full((8, 8, 3), light), np.ones((8, 8), bool)), want)

    def test_reach_is_a_share_of_the_longest_side(self):
        path = self.scene((self.FLOOR, {}), (self.CRATE, {}))
        for reach, want in ((0.0625, 0.993), (0.5, 0.764)):          # 0.25 and 2 units, a quarter unit from the wall
            seen = self.shade(path, reach=reach, quality="fast")
            near = seen.floor & (abs(abs(seen.point[:, 0]) - 0.75) < 0.04) & (abs(seen.point[:, 2]) < 0.1)
            self.assertAlmostEqual(seen.value[near].mean(), want, delta=0.04)

    def test_the_nearest_surface_decides_and_half_the_reach_counts_half(self):
        # a small floor under wide sheets, each at a share of the reach; a sheet at h alone leaves 2 * h - h * h
        cases = {"the nearer of two": (((0.25, {}), (0.26, {})), 0.4375),
                 "half clear, then solid": (((0.25, self.clear(0.5)), (0.5, {})), 0.59375),
                 "cut away, then solid": (((0.25, self.clear(0.3, "MASK")), (0.5, {})), 0.75)}
        for name, (sheets, want) in cases.items():
            with self.subTest(name):
                above = ((plate(0.1 * share), skin) for share, skin in sheets)
                seen = self.shade(self.scene(*self.apart((plate(0, 0.2), {}), *above)), reach=0.1, quality="clean")
                own = seen.value[seen.mesh == 0]
                self.assertAlmostEqual(own.mean(), want, delta=0.003)
                np.testing.assert_allclose(own, want, atol=0.01)            # the pixels at its border too

    def test_a_smooth_model_that_nothing_shades_stays_white(self):
        # smooth normals send some rays below the true surface; such a ray finds nothing, and may not count as shade
        points, normals, _ = ball()
        path = self.scene((points, {}, {"NORMAL": normals.reshape(-1, 3)}))
        self.assertGreater(self.shade(path, reach=0.1, quality="fast", size=256).value.min(), 250 / 255)

    def test_clear_layers_hide_nothing(self):
        clear = [triangle for n in range(1, 21) for triangle in plate(n / 100)]
        parts = (plate(0), {}), (plate(0.25), {}), (clear, self.clear(0))
        without, with_layers = (self.middle(self.shade(self.scene(*self.apart(*own)))) for own in (parts[:2], parts))
        self.assertAlmostEqual(with_layers, without, delta=0.02)
        self.assertLess(without, 0.6)

    @shaded
    def test_a_flat_model_stays_white(self):
        self.assertEqual(self.maps(self.bake(self.scene((plate(0), {}))))["occlusion"].min(), 255)

    def test_copies_of_a_mesh_shade_the_first(self):
        nodes = [{"mesh": 0}, {"mesh": 0, "translation": [0, 0.2, 0]}]
        seen = self.shade(self.scene(*self.apart((plate(0), {})), nodes=nodes), quality="fast")
        self.assertAlmostEqual(self.middle(seen), 0.382, delta=0.04)

    def test_a_tiny_first_copy_leaves_the_others_their_shape(self):
        # beside the floor, and so small that Blender's numbers make one point of it; the second copy is the roof
        nodes = [{"mesh": 0, "scale": [1e-8] * 3, "translation": [3, 0, 0]}, {"mesh": 0, "translation": [0, 0.2, 0]},
                 {"mesh": 1}]
        parts = [(plate(0), {}, {"TEXCOORD_0": room / 128}) for room in self.ROOMS]
        seen = self.shade(self.scene(*parts, nodes=nodes), quality="fast")
        self.assertAlmostEqual(self.middle(seen, 1), 0.207, delta=0.04)

    def test_a_mirrored_part_is_not_turned_inside_out(self):
        aside = crate((0.5, 0, -0.5), (1.5, 1, 0.5))            # mirrored, it stands on the other side of the floor
        out = np.array([np.cross(b - a, c - a) for a, b, c in aside])
        told = {"NORMAL": np.repeat(out / np.linalg.norm(out, axis=1, keepdims=True), 3, 0)}
        walls = []
        for side, lists in ((1, {}), (-1, {}), (-1, told)):
            nodes = [{"mesh": 0}, {"mesh": 1, "scale": [side, 1, 1]}]
            seen = self.shade(self.scene((self.FLOOR, {}), (aside, {}, lists), nodes=nodes), quality="fast")
            x, z = side * seen.point[:, 0], seen.point[:, 2]
            near, far = ((seen.mesh == 0) & (abs(z) < 0.4) & (0.1 < way * x) & (way * x < 0.4) for way in (1, -1))
            self.assertLess(seen.value[near].mean(), seen.value[far].mean() - 0.05)     # the shade lies on its side
            walls.append(seen.value[seen.wall].mean())
        self.assertGreater(walls[0], 0.5)               # inside out, a wall would be black
        np.testing.assert_allclose(walls, walls[0], atol=0.02)

    def test_normals_that_point_into_the_surface_are_not_followed(self):
        out = np.array([np.cross(b - a, c - a) for a, b, c in self.CRATE])
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        # The slanted ones matter most: Blender puts one that points straight back right by itself.
        inward, slanted = ({"NORMAL": np.repeat(rows / np.linalg.norm(rows, axis=1, keepdims=True), 3, 0)}
                           for rows in (-out, np.roll(out, 1, 1) - out))
        hard, *others = (self.shade(self.scene((self.FLOOR, {}), (self.CRATE, {}, lists)), quality="fast")
                         for lists in ({}, inward, slanted))
        for seen in others:
            self.assertAlmostEqual(seen.value[seen.wall].mean(), hard.value[hard.wall].mean(), delta=0.02)

    def test_a_mesh_on_bones_is_baked_alone(self):
        # in centimetres, as rigs often are: a floor with a roof over it, on bones, and a plate without bones
        rig = [corner for height in (0, 20) for corner in plate(height, 100, 50)]
        bones = {"JOINTS_0": [(0, 0, 0, 0)] * 12, "WEIGHTS_0": [(1, 0, 0, 0)] * 12}
        held = {"skin": 0, "scale": [0.01, 0.05, 0.01]}         # bones do not mind that the node stretches it
        for parts, nodes in (([(plate(0), {}), (rig, {}, bones)], [{"mesh": 0}, {"mesh": 1, **held}]),
                             ([(rig, {}, bones)], [{"mesh": 0, **held}])):          # also when all of it is on bones
            seen = self.shade(self.scene(*parts, nodes=nodes, skins=[{"joints": [0]}]), quality="fast")
            last = len(parts) - 1
            floor = (seen.mesh == last) & (seen.point[:, 1] < 10) & (abs(seen.point[:, [0, 2]] - 50) < 10).all(1)
            self.assertAlmostEqual(seen.value[floor].mean(), 0.382, delta=0.04)     # its own roof shades it
            self.assertEqual(seen.value[seen.mesh != last].min(initial=1), 1)       # and nothing else

    def test_only_what_the_file_shows_together_shades(self):
        parts = self.apart((plate(0), {}), (plate(0.2), {}))
        apart = self.shade(self.scene(*parts, scenes=[{"nodes": [0]}, {"nodes": [1]}]))
        self.assertEqual(apart.value.min(), 1)          # the roof belongs to another scene
        self.assertAlmostEqual(self.middle(self.shade(self.scene(*parts), quality="fast")), 0.382, delta=0.04)

    def test_the_darker_of_the_two_occlusions_wins(self):
        skin, own = {"occlusionTexture": {"index": 0}}, self.inside(png((153, 0, 0)))
        seen = self.shade(self.scene((plate(0), skin, self.ONE_SPOT), (plate(0.2), {}), **own), quality="fast")
        self.assertAlmostEqual(self.middle(seen), 0.382, delta=0.03)        # multiplied it would be 0.229
        self.assertLessEqual(seen.value[seen.mesh == 0].max(), 0.6)

    def test_the_occlusion_of_the_file_can_be_kept_or_left_out(self):
        adapter._load_blender()
        import bake
        import glb
        own = {"index": 0, "strength": 0.5}
        white = ("no part of this model has an occlusion picture of its own, so the map is white; choose the occlusion "
                 "bake to make one")
        cases = {       # the picture on the floor, the setting, its value there, the rays and the note
            "fresh": (own, "bake", None, 32, None), "kept": (own, "keep", 204, 0, None),
            "left out": (own, "none", 255, 0, "the occlusion picture of the model was left out, as the setting says"),
            "nothing to keep": (None, "keep", 255, 0, white), "nothing to leave out": (None, "none", 255, 0, None),
            "on a layout that is not there": ({**own, "texCoord": 5}, "keep", 255, 0, white)}
        for name, (info, setting, value, rays, note) in cases.items():
            skin = {"occlusionTexture": info} if info else {}
            path = self.scene(*self.apart((plate(0), skin), (plate(0.2), {})), **self.inside(png((153, 0, 0))))
            with self.subTest(name=name), mock.patch.object(bake, "draw", wraps=bake.draw) as draws:
                result = self.bake(path, occlusion=setting)
                maps, seen, props = self.maps(result)["occlusion"], self.texels(result), result["mesh"]["props"]
                self.assertEqual(props["samples"], rays)
                self.assertEqual("shade" in [call.args[1] for call in draws.call_args_list], setting == "bake")
                self.assertEqual(props.get("warnings"), [note] if note else None)
                floor, roof = (maps[seen.row, seen.column][seen.mesh == mesh] for mesh in (0, 1))
                self.assertEqual(roof.min(), 255)
                if value is None:
                    self.assertLess(floor.mean(), 150)
                else:
                    self.assertEqual(np.unique(floor).tolist(), [value])
                after = glb.Model(result["mesh"]["path"])
                for material in after.json["materials"]:
                    self.assertEqual("occlusionTexture" in material, setting != "none")
                packed = after.json["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
                red = np.array(Image.open(io.BytesIO(after.picture(packed)[0])))[:, :, 0]
                np.testing.assert_array_equal(red, maps)

    def test_another_look_keeps_its_occlusion(self):
        import glb
        with open(self.scene((plate(0), {}, self.ONE_SPOT), **self.inside(png("red"))), encoding="utf-8") as f:
            model = json.load(f)
        model["materials"].append({"occlusionTexture": {"index": 0, "strength": 0.5}})
        choices = [{"material": number, "variants": [number]} for number in (0, 1)]
        model["meshes"][0]["primitives"][0]["extensions"] = {glb.VARIANTS: {"mappings": choices}}
        props = (result := self.bake(self.save("looks.gltf", json.dumps(model)), layout="new"))["mesh"]["props"]
        self.assertNotIn("warnings", props)         # the look that the file opens with has lost nothing
        after = glb.Model(result["mesh"]["path"])
        shown, other = (after.json["materials"][choice["material"]]
                        for choice in glb._choices(after.json["meshes"][0]["primitives"][0]))
        self.assertNotIn("occlusionTexture", shown)
        self.assertEqual(other["occlusionTexture"]["strength"], 0.5)
        self.assertEqual(after.picture(other["occlusionTexture"]["index"])[0], png("red"))

    def test_an_occlusion_that_is_left_out_decides_nothing(self):
        # two halves on one place of the colour, as games have them, each with a place of its own in the occlusion
        adapter._load_blender()
        import bake
        left = "the occlusion picture of the model was left out, as the setting says"
        square, info = np.reshape(plate(0), (-1, 3))[:, [0, 2]], {"index": 1, "texCoord": 1}
        broken = np.r_[[(np.nan, 0)], square[1:]]

        def scene(shade, places=(square * (0.5, 1), square * (0.5, 1) + (0.5, 0)), content=png("red")):
            lists = {"images": [self.inside(one)["images"][0] for one in (png("blue"), content)],
                     "textures": [{"source": 0}, {"source": 1}]}
            skin = {**self.core(baseColorTexture={"index": 0}), "occlusionTexture": shade}
            return self.scene(*((plate(n), skin, {"TEXCOORD_0": square, "TEXCOORD_1": place})
                                for n, place in enumerate(places)), **lists)
        self.assertRegex(self.bake(scene(info), occlusion="keep")["mesh"]["props"]["reason"], "look different there")
        # and a damaged one refuses nothing
        for name, shade, more, notes, layouts in (
                ("sound", info, {}, [left], ("auto", "keep", "new")),
                ("no picture", info, {"content": b"not a picture"}, [left], ("auto",)),
                ("a cut one", info, {"content": png("red")[:40]}, [left], ("auto",)),
                ("a broken place", info, {"places": (broken, broken)}, [left], ("auto", "keep")),
                ("no layout has this name", {**info, "texCoord": "uv1"}, {}, [left], ("auto", "new")),
                ("a broken strength", {**info, "strength": "a"}, {}, [left], ("auto",)),
                ("a null as its number", {"index": None}, {}, None, ("auto",))):
            for layout in layouts:
                with (self.subTest(name=name, layout=layout),
                      mock.patch.object(bake, "_pass", wraps=bake._pass) as single):
                    props = self.bake(scene(shade, **more), layout=layout)["mesh"]["props"]
                    self.assertEqual((props["layout"], props.get("warnings")),
                                     ("new" if layout == "new" else "kept", notes))
                    self.assertEqual([call.args[1] for call in single.call_args_list],
                                     ["colour"] * (4 if layout == "new" else 1))

    @shaded
    def test_normals_go_with_a_stretched_part(self):
        # the same crate twice: as it is, and a quarter as high in a node that makes it four times as high
        round_ones = np.reshape(crate((-0.5,) * 3, (0.5,) * 3), (-1, 3)) * 2 / np.sqrt(3)
        low = round_ones * (1, 4, 1)
        low = {"NORMAL": low / np.linalg.norm(low, axis=1, keepdims=True)}
        walls = []
        for box, lists, node in ((self.CRATE, {"NORMAL": round_ones}, {}),
                                 (np.array(self.CRATE) * (1, 0.25, 1), low, {"scale": [1, 4, 1]})):
            path = self.scene((self.FLOOR, {}), (box, {}, lists), nodes=[{"mesh": 0}, {"mesh": 1, **node}])
            seen = self.texels(result := self.bake(path, quality="fast"))
            wall = (seen.mesh == 1) & (abs(seen.facing[:, 0]) > 0.9)
            walls.append((self.maps(result)["occlusion"][seen.row, seen.column][wall] / 255).mean())
        self.assertAlmostEqual(*walls, delta=0.002)         # 0.005 apart if they do not

    def test_a_place_without_volume_is_no_place(self):
        # a roof that its node presses to a point or flat is not over the floor, and is baked as the file holds it
        parts = self.apart((plate(0), {}), (plate(0.2), {}))
        for size in ([0] * 3, [1, 0, 1]):
            seen = self.shade(self.scene(*parts, nodes=[{"mesh": 0}, {"mesh": 1, "scale": size}]))
            self.assertEqual((seen.value.min(), np.unique(seen.mesh).tolist()), (1, [0, 1]))

    def test_a_slanted_copy_shades_where_it_stands(self):
        # turned and then stretched, the square is a long narrow kite; without its slant it would hide the whole floor
        nodes = [{"mesh": 0}, {"scale": [3, 1, 1 / 3], "translation": [0, 0.05, 0], "children": [2]},
                 {"mesh": 0, "rotation": [0, np.sin(np.pi / 8), 0, np.cos(np.pi / 8)]}]
        seen = self.shade(self.scene((plate(0, 1, 0), {}), nodes=nodes, scenes=[{"nodes": [0, 1]}]), quality="fast")
        x, z = abs(seen.point[:, 0]), abs(seen.point[:, 2])
        self.assertLess(seen.value[(x < 0.1) & (z < 0.05)].mean(), 0.2)
        self.assertGreater(seen.value[(x < 0.1) & (z > 0.4)].mean(), 0.5)

    def test_a_mirrored_part_keeps_its_picture_and_colours(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1
        data = io.BytesIO()
        Image.fromarray(np.uint8([[(0, 255, 0), (0, 0, 255)], [(0, 128, 128), (0, 64, 0)]])).resize((64, 64), 0).save(
            data, "PNG")
        lists = {"TEXCOORD_0": square, "COLOR_0": np.random.default_rng(0).random((6, 3))}
        parts = plate(0), self.core(metallicRoughnessTexture={"index": 0}), lists
        results = [self.bake(self.scene(parts, nodes=[{"mesh": 0, "scale": [side, 1, 1]}],
                                        **self.inside(data.getvalue()))) for side in (1, -1)]
        (plain, turned), seen = map(self.maps, results), self.texels(results[0])
        self.assertGreater(np.ptp(plain["base_color"]), 100)
        # Blender also draws pixels that a side only touches, by the nearest place that it finds, and which one that is
        # hangs on the order of the corners. So only the pixels whose middle lies on the surface are compared.
        for name in plain:
            np.testing.assert_allclose(*(maps[name][seen.row, seen.column] for maps in (turned, plain)), atol=1)

    def test_frames_are_those_of_the_standard(self):
        import bake
        # Beside the ball stand four pairs of triangles, each of which keeps its own direction. The first two touch in
        # one point and no side. The others meet in a side, but their normals are not stored alike, or their places, or
        # the second is folded back in the layout and turned round in space, so that the side runs the same way in both.
        one, two = [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0), (0, 1, 0)]
        more = np.array([one, [(0, 0, 0), (-1, 0, 0), (0, -1, 0)], one, two, one, two,
                         one, [(1, 0, 0), (0, 1, 0), (1, 1, 0)]])
        more[:, :, 2] = [[5], [5], [7], [7], [9], [9], [11], [11]]
        one = [(0, 0), (1, 0), (0, 1)]
        spots = np.array([one, [(0, 0), (0, -1), (1, 0)], one, [(1, 0), (2, 0.5), (0, 1)],
                          one, [(3, 0), (4, 0), (4, 1)], one, [(1, 0), (0, 1), (0.2, 0.1)]])
        up = np.array([1, 1, 1, 0.999, 1, 1, 1, 1])[:, None, None] * (0, 0, 1) + more * 0
        points, normals, places = (np.concatenate(rows) for rows in zip(ball(), (more, up, spots)))
        want, sides = numpy_frames(points, normals, places)
        last_digits = np.random.default_rng(0).uniform(-1e-15, 1e-15, places.shape)
        for size in (1, 1e-12, 1e6):
            tangents, signs = bake.frames(points * size, normals, places + last_digits)
            self.assertLess(degrees(tangents, want).max(), 1e-5)
            np.testing.assert_array_equal(signs, sides)
        self.assertEqual(np.unique(signs).tolist(), [-1, 1])
        judged, sides = blender_frames(points, normals, places)
        self.assertLess(degrees(tangents, judged).max(), 0.01)
        np.testing.assert_array_equal(signs, sides)

    def test_frames_at_hard_edges_and_seams_are_those_of_blender(self):
        import bake
        points = np.array(crate((0, 0, 0), (1, 2, 3)), float)
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        normals = np.repeat(normals[:, None] / np.linalg.norm(normals, axis=1)[:, None, None], 3, 1)
        # each face is laid out from its own side, half of them mirrored, and bent, so that its triangles differ
        u, v = np.array([[np.delete(point, abs(normal).argmax()) for point, normal in zip(*rows)]
                         for rows in zip(points, normals)]).transpose(2, 0, 1)
        places = np.stack((u + 0.2 * v * v, v + 0.1 * u * u), -1)
        places[1] = places[1] @ [[0, 1], [-1, 0]] + (5, 0)          # a seam across the first face
        tangents, signs = bake.frames(points, normals, places)
        judged, sides = blender_frames(points, normals, places)
        self.assertLess(degrees(tangents, judged).max(), 0.01)
        np.testing.assert_array_equal(signs, sides)
        self.assertEqual(np.unique(signs).tolist(), [-1, 1])

    def test_a_triangle_without_room_joins_the_tangents_on_both_sides(self):
        import bake
        points = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (-1, 1, 0)])
        fan = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4)])
        pole = points.copy()
        pole[3] = pole[2]
        line, open_, back = (np.array([(0, 0), (1, 0), (0.75, 0.5), fourth, (0, 1.4)])
                             for fourth in ((0.5625, 0.375), (0.2, 1), (0.75, 0.1)))
        rest = np.nonzero(np.arange(9).reshape(3, 3) != 3)      # one corner of the second lies between two tangents
        for name, spots, places, same in (("all one way", points, line, [0, 1, 2]),
                                          ("all mirrored", points, line * (-1, 1), [0, 1, 2]),
                                          ("each its own way", points, [*line[:4], (1, 0.2)], [0, 2]),
                                          ("two corners on one point, which joins nothing", pole, open_, rest),
                                          ("the same, lying the other way round than all others", pole, back, rest)):
            with self.subTest(name=name):
                rows = spots[fan], np.zeros((3, 3, 3)) + (0, 0, 1), np.array(places)[fan]
                for own, judged in zip(bake.frames(*rows), blender_frames(*rows)):
                    np.testing.assert_allclose(own[same], judged[same], atol=1e-5)

    def test_the_order_and_number_of_triangles_do_not_change_the_frames(self):
        import bake
        for seed in range(5):
            square = bent_square(seed)
            # on each side of the three a triangle with two corners on one point, as x, y, x
            pressed = [np.array([rows[n, [k, (k + 1) % 3, k]] for n in range(3) for k in range(3)]) for rows in square]
            for name, parts, good in (("once", [square], [0, 1, 2]), ("twice", [square, square], [0, 1, 2, 4, 5, 6]),
                                      ("pressed ones last", [square, pressed], [0, 1, 2]),
                                      ("pressed ones first", [pressed, square], [9, 10, 11]),
                                      ("the diagonal first", [[rows[::-1] for rows in square]], [1, 2, 3])):
                points, normals, places = (np.concatenate(rows) for rows in zip(*parts))
                for side in (1, -1):
                    with self.subTest(seed=seed, name=name, side=side):
                        tangents, signs = bake.frames(points, normals, places * (side, 1))
                        judged, sides = blender_frames(points, normals, places * (side, 1))
                        self.assertLess(degrees(tangents, judged)[good].max(), 0.01)
                        np.testing.assert_array_equal(signs[good], sides[good])

    def test_a_triangle_without_a_surface_has_the_frames_of_those_beside_it(self):
        import bake
        points, normals, places = globe()
        tangents, signs = bake.frames(points, normals, places)
        self.assertLess(degrees(tangents, blender_frames(points, normals, places)[0]).max(), 0.01)
        np.testing.assert_array_equal(signs, 1)
        # Where a mirrored half begins it takes those that lie as it does itself, whichever comes first in the file.
        places[:, :, 0] = 0.5 - abs(places[:, :, 0] - 0.5)
        tangents, signs = bake.frames(points, normals, places)
        order = np.random.default_rng(0).permutation(len(points))
        for name, rows, way, pick in (("in another order", (points[order], normals[order], places[order]), 1, order),
                                      ("mirrored", (points, normals, places * (-1, 1)), -1, slice(None))):
            with self.subTest(name=name):
                other, sides = bake.frames(*rows)
                np.testing.assert_allclose(other * way, tangents[pick], atol=1e-9)
                np.testing.assert_array_equal(sides * way, signs[pick])

    def test_a_turned_layout_has_no_room_where_it_had_none(self):
        import bake
        points, _, places = bent_square(0)
        points = points * (1, 1, 0)
        draw = np.random.default_rng(0)
        for turn, middle, away in zip(draw.uniform(0, 2 * np.pi, 40), draw.uniform(0.1, 0.9, 40), np.arange(40) / 4):
            c, s = np.cos(turn), np.sin(turn)
            rows = [np.where(rows == 0.5, middle, rows) for rows in (points, places)]       # where the diagonal is cut
            turned = rows[1] @ [[c, s], [-s, c]] + (away, 0) - (away, 0)
            tangents, signs = bake.frames(rows[0], points * 0 + (0, 0, 1), turned)
            self.assertLess(degrees(tangents, np.array([c, -s, 0])).max(), 1e-5)
            np.testing.assert_array_equal(signs, 1)

    def test_the_frames_of_a_large_mesh_are_the_same_bytes_twice(self):
        import bake
        points, normals, places = (np.tile(rows, (72, 1, 1)) for rows in ball())        # 10,368 triangles
        points = points + 3 * np.repeat(np.arange(72), 144)[:, None, None]
        one, two = (b"".join(rows.tobytes() for rows in bake.frames(points, normals, places)) for _ in range(2))
        self.assertEqual(one, two)

    def test_a_corner_without_room_or_normal_still_gets_a_frame(self):
        import bake
        points, told, places = (rows.copy() for rows in ball())
        a, b, c = points.transpose(1, 0, 2)
        flat = np.cross(b - a, c - a)
        flat = np.repeat(flat[:, None] / np.linalg.norm(flat, axis=1)[:, None, None], 3, 1)
        places[0], told[0] = places[0, 0], [(1, 0, 0), (0, -1, 0), (0.6, 0, 0.8)]       # no room, whatever it faces
        told[1], told[2], told[3, 1], told[4, 2] = 0, np.nan, np.inf, told[4, 2] * 3
        points[5], told[5] = points[5, 0], 0                    # a single point that faces nowhere
        told[6] = -np.inf
        used = told.copy()
        used[1:3], used[3, 1], used[4, 2], used[6] = flat[1:3], flat[3, 1], told[4, 2] / 3, flat[6]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for size in (1, 1e200):             # the transform of a picture may hold any number
                tangents, signs = bake.frames(points, told, places * size)
                np.testing.assert_allclose(np.linalg.norm(tangents, axis=2), 1, atol=1e-6)
                np.testing.assert_allclose((tangents * used).sum(2), 0, atol=1e-6)
                self.assertEqual(np.unique(signs).tolist(), [-1, 1])
            points, _, places = ball()
            points[5], points[6:50, 2], flat[5:50] = points[5, 0], points[6:50, 1], 0       # a point and lines
            hard = bake.frames(points, None, places)[0]
            # normals that lie where the tangents should, so that only rounding is left of these
            astray = np.full((1, 3, 3), (np.sqrt(0.5), np.sqrt(0.5), 0))
            across = bake.frames(np.array([[(0, 0, 0), (1, 1, 0), (0, 0, 1)]]), astray, np.eye(3)[None, :, 1:])[0]
        np.testing.assert_allclose(np.linalg.norm(hard, axis=2), 1, atol=1e-6)
        np.testing.assert_allclose((hard * flat).sum(2), 0, atol=1e-6)
        np.testing.assert_allclose((across * astray).sum(2), 0, atol=1e-6)

    def test_two_flat_triangles_in_one_plane_share_their_frames(self):
        import bake
        places = np.array([(0, 0), (1, 0), (1, 1), (0, 1.5)])
        points = np.array([(u, v, 0.3 * u + 0.4 * v) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))])
        corners = np.array([(0, 1, 2), (0, 2, 3)])          # their directions differ in the last digit
        places = places[corners]
        places[1, 0] = 1e-17                    # and so can the places of one corner, once a layout has been turned
        tangents = bake.frames(points[corners], None, places)[0]
        np.testing.assert_array_equal(tangents[0, [0, 2]].round(9), tangents[1, [0, 1]].round(9))
        self.assertGreater(degrees(tangents[0, 0], tangents[0, 1]), 1)

    def test_a_triangle_pressed_to_a_line_leaves_the_frames_beside_it_alone(self):
        import bake
        points, normals, places = ball()
        more = [], [], []
        for half in (0, 72):        # at the lower edge, once in space, as at a pole, and once in the layout
            for beside, low, away in ((half, 0, (0.1, -0.2)), (half + 1, -0.2, (0, 0))):
                own = [rows[beside, [1, 0, 0]] for rows in (points, normals, places)]
                own[0][2, 1] += low
                own[2][2] += away
                for rows, row in zip(more, own):
                    rows.append(row)
        points, normals, places = (np.concatenate(rows) for rows in zip((points, normals, places), more))
        tangents = bake.frames(points, normals, places)[0]
        np.testing.assert_allclose(tangents[:-4], bake.frames(*ball())[0], atol=1e-9)
        np.testing.assert_allclose((tangents * normals).sum(2), 0, atol=1e-6)

    def test_the_frames_of_the_file_are_taken_as_they_are(self):
        import bake
        import glb
        points, normals, places = ball()
        first, second = places[:, ::-1] * (1, 2), places * (1, -1) + (0, 1)         # glTF counts from the top
        turn = {"rotation": 0.6, "scale": [2, 1]}
        turned = {"index": 0, "texCoord": 1, "extensions": {"KHR_texture_transform": turn}}
        u, v = (second * (2, 1)).transpose(2, 0, 1)
        made = numpy_frames(points, normals, np.stack((np.cos(0.6) * u + np.sin(0.6) * v,
                                                       1 + np.sin(0.6) * u - np.cos(0.6) * v), -1))
        tangents = made[0] * np.cos(0.3) + np.cross(normals, made[0]) * np.sin(0.3) + 0.2 * normals     # not square
        tangents /= np.linalg.norm(tangents, axis=2, keepdims=True)
        fourth = np.resize([1, -1, 0.5], len(points))[:, None].repeat(3, 1)
        stored = np.concatenate((tangents * 1.5, fourth[:, :, None]), 2)
        hurt = stored.copy()
        hurt[3, 0, 0], hurt[3, 1, 0], hurt[4, 2, :3], hurt[5, 0, 3] = np.inf, np.nan, 0, np.nan
        own = {"NORMAL": normals, "TEXCOORD_0": first, "TEXCOORD_1": second}

        def frames(first=0, **lists):
            rows = {key: values.reshape(-1, values.shape[-1]) for key, values in lists.items()}
            model = glb.Model(self.scene((points, None, rows)))
            part = model.parts[0]
            part = glb.Part(part.primitive, part.corners[first:], part.points, part.place, part.mesh)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                return bake.own_frames(model, part, turned)
        mended = tangents.copy(), np.where(fourth < 0, -1, 1)
        for rows, some in zip(mended, made):
            rows[3:6] = some[3:6]
        flat = {key: rows for key, rows in own.items() if key != "NORMAL"}
        for name, lists, (want, signs) in (
                ("sound", {**own, "TANGENT": stored}, (tangents, np.where(fourth < 0, -1, 1))),
                ("hurt", {**own, "TANGENT": hurt}, mended),
                ("none", own, made),
                ("three wide", {**own, "TANGENT": stored[:, :, :3]}, made),
                ("no normals", {**flat, "TANGENT": stored}, frames(**flat))):       # so the format leaves them out
            with self.subTest(name=name):
                found = frames(**lists)
                np.testing.assert_allclose(found[0], want, atol=2e-6)
                np.testing.assert_array_equal(found[1], signs)
        # a part that uses only some of the points in its lists
        np.testing.assert_allclose(frames(first=2, **own, TANGENT=stored)[0], tangents[2:], atol=2e-6)
        a, b, c = points.transpose(1, 0, 2)
        np.testing.assert_allclose((frames(**flat)[0] * np.cross(b - a, c - a)[:, None]).sum(2), 0, atol=1e-6)

    SCROLL = "emissiveTexture/extensions/KHR_texture_transform/offset"

    def lamps(self, path, *what):
        """The scene saved again with movements of its materials, such as 1/emissiveFactor in the second."""
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        with open(self.with_movement({}, model), encoding="utf-8") as f:
            model = json.load(f)
        model["animations"][0]["channels"] = [{"sampler": 0, "target": self._pointer(f"/materials/{one}")}
                                              for one in what]
        return self.save("lamps.gltf", json.dumps(model))

    def test_the_glow_of_a_model_becomes_a_map(self):
        adapter._load_blender()
        import bake
        pictures = [png("white"), self.halves((0, 0, 0), (255, 255, 255)), png((200, 100, 50))]
        lists = {"images": [self.inside(picture)["images"][0] for picture in pictures],
                 "textures": [{"source": number} for number in range(3)]}
        black, white = (0, 0, 0), (255, 255, 255)
        strong = {"emissiveFactor": [0.1, 0.05, 0], "extensions": {self.LAMP: {"emissiveStrength": 10}}}

        def lit(factor, **info):
            return {"emissiveFactor": factor, **({"emissiveTexture": info} if info else {})}

        half = [0.5, 0.25, 1]
        # what each part says, and what the map holds of its left and of its right half
        parts = [(lit(half, index=0), (188, 137, 255), (188, 137, 255)), (strong, (255, 188, 0), (255, 188, 0)),
                 (lit([1, 1, 1], index=1, texCoord=1), black, white),
                 (lit(half, index=2), (200, 100, 50), (200, 100, 50)),          # the movement brings the factor
                 (lit([1, 1, 1], index=2), black, black), ({}, black, black)]   # the first of these scrolls
        square = {"TEXCOORD_1": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        path = self.scene(*self.apart(*((plate(n), skin, square) for n, (skin, *_) in enumerate(parts))), **lists)
        result = self.bake(self.lamps(path, "3/emissiveFactor", f"4/{self.SCROLL}"))
        glow, seen = self.maps(result)["emissive"], self.texels(result)
        self.assertEqual(result["mesh"]["props"]["layout"], "kept")
        for number, (_, *sides) in enumerate(parts):
            for middle, want in zip((0.25, 0.75), sides):
                own = (seen.mesh == number) & (abs(seen.point[:, 0] - middle) < 0.15)
                found = np.unique(glow[seen.row[own], seen.column[own]], axis=0).tolist()
                self.assertEqual(found, [list(want)], (number, middle))
        # what is the same everywhere is not drawn
        for skin, what, want in ((lit(half), (), (188, 137, 255)), (strong, (), (255, 188, 0)), ({}, (), black),
                                 (lit(half), ["0/emissiveFactor"], white),
                                 (lit(half, index=2), [f"0/{self.SCROLL}"], black), (None, (), black)):
            path = self.scene(*self.apart((plate(0), skin)), **lists)
            with self.subTest(skin=skin, what=what), mock.patch.object(bake, "draw", wraps=bake.draw) as draws:
                glow = self.maps(self.bake(self.lamps(path, *what)))["emissive"]
                self.assertEqual(np.unique(glow.reshape(-1, 3), axis=0).tolist(), [list(want)])
                self.assertEqual(draws.call_count, 0)

    @shaded
    def test_the_opacity_of_a_picture_counts_only_for_the_colour(self):
        # the format leaves it out everywhere else, and programs keep other things there, such as the height of bumps
        one, found = {"index": 0}, []
        for opacity in (255, 128, 0):
            picture = self.halves(*[(200, 100, 50, opacity)] * 2)
            skins = [{**self.core(metallicRoughnessTexture=one), "occlusionTexture": one, "emissiveTexture": one,
                      "emissiveFactor": [1, 1, 1]}, self.core(baseColorTexture={"index": 1}), {},
                     self.glass(1, transmissionTexture=one)]
            heights = (1, 1, 0, 0.2)        # the last one is the roof of the one before
            path = self.scene(*self.apart(*((np.array(plate(high)) + (3 * min(n, 2), 0, 0), skin)
                                            for n, (high, skin) in enumerate(zip(heights, skins)))),
                              images=self.inside(picture)["images"] * 2, textures=[{"source": 0}, {"source": 1}])
            result = self.bake(path)
            found.append(self.maps(result))
        seen = self.texels(result)
        for name, mesh, want in (("emissive", 0, (200, 100, 50)), ("roughness", 0, 100), ("metallic", 0, 50),
                                 ("occlusion", 0, 200), ("base_color", 1, (200, 100, 50))):
            own = seen.mesh == mesh
            with self.subTest(name=name):
                values = found[0][name][seen.row[own], seen.column[own]]
                np.testing.assert_array_equal(values, np.broadcast_to(want, values.shape))
        floor = found[0]["occlusion"][seen.row, seen.column][seen.mesh == 2]
        self.assertTrue(100 < floor.mean() < 250, floor.mean())         # part of the light goes through the roof
        for maps in found[1:]:
            for name in maps:
                with self.subTest(name=name):
                    np.testing.assert_array_equal(maps[name], found[0][name])

    def test_a_glow_that_cannot_be_read_refuses_nothing(self):
        # two plates on one place of the layout, so that their looks are compared as well
        square, one, sound = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1, {"index": 0}, png("red")
        spots = {"TEXCOORD_0": square}
        broken = {**spots, "TEXCOORD_1": np.r_[[(np.nan, 0)], square[1:]]}
        cases = {"no layout has this name": ({**one, "texCoord": "uv1"}, spots, self.core(baseColorTexture=one), sound),
                 "a broken transform": ({**one, "extensions": {"KHR_texture_transform": {"scale": "a"}}}, spots, {},
                                        sound),
                 "a place that is no number": ({**one, "texCoord": 1}, broken, {}, sound),
                 "a picture that was cut": (one, spots, {}, sound[:40])}
        for name, (info, lists, more, content) in cases.items():
            skin = {**more, "emissiveTexture": info, "emissiveFactor": [1, 1, 1]}
            path = self.scene(*((plate(n), skin, lists) for n in range(2)), **self.inside(content))
            for layout in ("keep", "auto"):
                with self.subTest(name=name, layout=layout):
                    result = self.bake(path, layout=layout)
                    self.assertEqual(result["mesh"]["props"]["layout"], "kept")
                    self.assertEqual(self.only(self.maps(result), "emissive"), [[0]])

    def test_two_glows_on_one_place_look_different(self):
        def lit(factor=(1, 1, 1), strength=None, **info):
            return {"emissiveFactor": list(factor), **({"emissiveTexture": info} if info else {}),
                    **({"extensions": {self.LAMP: {"emissiveStrength": strength}}} if strength else {})}
        red, dark = (1, 0, 0), (0, 0, 0)
        for name, one, other, differ in (
                ("other factors", lit(red), lit((0, 1, 0)), True), ("other strengths", lit(red, 2), lit(red, 5), False),
                ("a picture", lit(), lit(index=0), True), ("another picture", lit(index=0), lit(index=3), True),
                ("other places in it", lit(index=0), lit(index=0, texCoord=1), True),
                ("other places in the dark", lit(dark, index=0), lit(dark, index=0, texCoord=1), False),
                ("a picture in the dark", lit(dark), lit(dark, index=0), False),
                ("no layout for it", lit(), lit(index=0, texCoord=5), False),
                ("a place that cannot be read", lit(), lit(index=0, texCoord="uv1"), False)):
            with self.subTest(name=name):
                told = self.tells_apart(one, other)
                self.assertRegex(told, "look different there") if differ else self.assertIsNone(told)

    def test_a_glow_that_stays_is_another_look_than_one_that_is_drawn(self):
        adapter._load_blender()
        import bake
        square, one = np.reshape(plate(0), (-1, 3))[:, [0, 2]], {"index": 0}
        turned = {**one, "extensions": {"KHR_texture_transform": {"offset": [0.25, 0]}}}

        def scene(*parts):
            """For each part its places in the layout and what its glow says of the picture."""
            lit = [{"emissiveTexture": info, "emissiveFactor": [1, 1, 1]} for _, info in parts]
            return self.scene(*((plate(n), lit[n], {"TEXCOORD_0": spots, "TEXCOORD_1": square * 0})
                                for n, (spots, _) in enumerate(parts)), **self.inside(png("red")))
        # One of two plates on the same place scrolls, so its map is black: whichever is drawn last, the other loses.
        # Both read one spot of the picture, so that they differ in nothing but that.
        spot = {**turned, "texCoord": 1}
        for number in (0, 1):
            path = self.lamps(scene((square, spot), (square, spot)), f"{number}/{self.SCROLL}")
            with self.subTest(scrolls=number):
                result = self.bake(path)
                self.assertRegex(result["mesh"]["props"]["reason"], "look different there")
                glow, seen = self.maps(result)["emissive"], self.texels(result)
                black = (seen.mesh == number)[:, None]
                np.testing.assert_array_equal(glow[seen.row, seen.column], np.where(black, (0, 0, 0), (255, 0, 0)))
                mixed, black = self.warned(path, layout="keep")
                self.assertIn("look different there", mixed)
                self.assertIn(f"the glow of material {number + 1} is not in emissive.png", black)
        # two black ones look the same, wherever they lie in the picture
        moved = {**one, "extensions": {"KHR_texture_transform": {"offset": [0.5, 0]}}}
        path = self.lamps(scene((square, turned), (square, moved)), f"0/{self.SCROLL}", f"1/{self.SCROLL}")
        props = self.bake(path)["mesh"]["props"]
        [black] = props["warnings"]
        self.assertEqual(props["layout"], "kept")
        self.assertIn("the glow of material 1 and material 2 is not in emissive.png", black)
        # Side by side, the picture that is not drawn does not blur the other, and the border still takes all passes.
        path = scene((square * (64.5 / 128, 1), one), (square * (63.5 / 128, 1) + (64.5 / 128, 0), turned))
        for what, sides in (((), [2]), ((f"1/{self.SCROLL}",), [1, 2])):
            with self.subTest(what=what), mock.patch.object(bake, "draw", wraps=bake.draw) as draws:
                self.bake(self.lamps(path, *what))
                self.assertEqual([(call.args[1], len(call.args[3])) for call in draws.call_args_list],
                                 [("glow", side ** 2) for side in sides])

    def test_mirrored_and_otherwise_stretched_copies_are_found(self):
        import bake
        import glb
        turn = {"rotation": [np.sin(0.4), 0, 0, np.cos(0.4)]}
        high, back = {"scale": [1, 4, 1]}, {"scale": [-1, 1, 1]}
        rig = {"skins": [{"joints": [0]}]}
        for name, copies, more, mirrored, stretched in (
                ("another size", [{}, {"scale": [2, 2, 2]}], {}, False, False),
                ("a mirrored copy", [{}, back], {}, True, False),
                ("mirrored alone", [back], {}, True, False),
                ("mirrored twice", [{}, {"scale": [-1, -1, 1]}], {}, False, False),
                ("the same stretch turned", [high, {**high, **turn}], {}, False, False),
                ("another stretch", [{}, high], {}, False, True),
                ("a tiny one", [{"scale": [1e-9] * 3}, {"scale": [1e-9, 4e-9, 1e-9]}], {}, False, True),
                ("a slight one", [{}, {"scale": [1, 1.001, 1]}], {}, False, False),
                ("a small one", [{}, {"scale": [1, 1.01, 1]}], {}, False, True),
                ("the third", [high, high, back], {}, True, True),
                ("on bones", [{}, {**back, "skin": 0}, {**high, "skin": 0}], rig, False, False),
                ("first on bones", [{**high, "skin": 0}, {}, {"scale": [3, 3, 3]}], rig, False, False),
                ("pressed flat", [{"scale": [1, 0, 1]}, {}, {"scale": [-1, 0, 1]}], {}, False, False),
                # rounding leaves the last one a determinant of about -7e-17
                ("pressed flat below a turned node",
                 [{}, {"rotation": [0.1, 0.3, 0.3, 0.9], "children": [2]}, {"scale": [1, 0, 1], "children": [3]},
                  {"rotation": [0.1, 0.7, 0.5, 0.5]}], {"scenes": [{"nodes": [0, 1]}]}, False, False),
                ("in a scene that does not open", [{}, back, high], {"scenes": [{"nodes": [0]}, {"nodes": [1, 2]}]},
                 False, False)):
            with self.subTest(name=name):
                nodes = [{"mesh": 1, **node} for node in copies]
                more = {"scenes": [{"nodes": list(range(len(nodes)))}], **more}
                nodes.append({"mesh": 0})       # another mesh, plain
                more["scenes"][0]["nodes"].append(len(nodes) - 1)
                model = glb.Model(self.scene((self.LEFT, None), (self.LEFT, None), nodes=nodes, **more))
                self.assertEqual(bake.poses(model), ({1} if mirrored else set(), {1} if stretched else set()))

    def bumpy(self, path, layout="new", size=128, every=False):
        """A model just before its maps are drawn, and what relief says of its tangents."""
        adapter._load_blender()
        import bake
        import glb
        import unwrap
        model = glb.Model(path)
        model.vet()
        shape, stays = unwrap.Shape(model.parts), bake.stays(model, bake.check_pictures(model))
        adapter.bpy.ops.wm.read_factory_settings(use_empty=True)
        flat, places, *_ = adapter._choose_layout(model, shape, {**self.QUICK, "layout": layout, "size": size}, stays)
        drawn, flat = bake.without_lines(model, shape, flat)
        thing, order, meshes, turns = bake.stage(model, drawn, flat)
        bake.dress(meshes, order, model, drawn, self.tmp, 0, 1, stays)
        tangents = bake.relief(thing, order, model, drawn, places, turns, layout == "keep", stays, every)
        return SimpleNamespace(model=model, thing=thing, places=places, tangents=tangents)

    def test_a_tilted_plate_gives_exact_bytes_on_every_layout(self):
        # Each plate has a place of its own in the first layout. Its bumps all point the same way, and how they are read
        # says what comes out: x is the share to the right in the picture, y the one upwards.
        x, y, z = 0.6, 0.2, 0.77
        same = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        u, v = same.T
        left, mirrored, narrow = np.c_[1 - v, u], np.c_[1 - u, v], np.c_[u / 2, v]
        up, down, upwards = (np.tile(way, (6, 1)) for way in ((0, 1, 0), (0, -1, 0), (0, 0, -1, 1)))
        facing = {"NORMAL": up}

        def bent(**info):
            return {"normalTexture": {"index": 0, "texCoord": 1, **info}}
        turn = {"KHR_texture_transform": {"rotation": np.pi / 2}}
        coat = {"extensions": {"KHR_materials_clearcoat": {"clearcoatNormalTexture": {"index": 0}}}}
        # the second layout, the material, more lists, the node, and where the bumps point in the map
        cases = (
            ("the same layout", same, bent(), facing, {}, (x, y, z)),
            ("turned a quarter to the left", left, bent(), facing, {}, (-y, x, z)),
            ("mirrored", mirrored, bent(), facing, {}, (-x, y, z)),
            ("half as wide", narrow, bent(), facing, {}, (x, y, z)),
            ("half the strength", same, bent(scale=0.5), facing, {}, (x / 2, y / 2, z)),
            ("a strength that no shader can square", same, bent(scale=1e300), facing, {}, (x, y, 0)),
            ("a mirrored node", left, bent(), facing, {"scale": [-1, 1, 1]}, (-y, x, z)),
            ("a stretched node", left, bent(), facing, {"scale": [1, 1, 4]}, (-y, x, z)),
            ("normals that point to the back", left, bent(), {"NORMAL": down}, {}, (y, -x, z)),
            ("no normals", left, bent(), {}, {}, (-y, x, z)),
            ("directions of its own", same, bent(), {**facing, "TANGENT": upwards}, {}, (-y, x, z)),
            ("on the first layout", left, bent(texCoord=0), {**facing, "TANGENT": upwards}, {}, (x, y, z)),
            ("turned on the first layout", left, bent(texCoord=0, extensions=turn), facing, {}, (y, -x, z)),
            ("no bumps", left, {}, facing, {}, (0, 0, 1)),
            ("a layout that is not there", left, bent(texCoord=5), facing, {}, (0, 0, 1)),
            ("bumps that stay", left, {**bent(), **coat}, facing, {}, (0, 0, 1)))
        # a line in space comes first. It is not drawn, so the triangles of the plates are not counted as in the file
        parts, nodes = [([self.LINE], {}, {"TEXCOORD_0": np.zeros((3, 2))})], [{"mesh": 0}]
        for n, (_, second, skin, lists, node, _) in enumerate(cases):
            first = (same * 0.8 + 0.1 + np.divmod(n, 4)[::-1]) / 4
            parts.append((plate(0), skin, {"TEXCOORD_0": first, "TEXCOORD_1": second, **lists}))
            nodes.append({"mesh": n + 1, **node})
        picture = png(tuple(coded(x, y, z).tolist()))
        drawn = self.maps(self.bake(self.scene(*parts, nodes=nodes, **self.inside(picture)), layout="keep"))["normal"]
        for n, (name, *_, want) in enumerate(cases):
            row, column = np.multiply(divmod(n, 4), 32)
            with self.subTest(name=name):
                own = drawn[row + 8:row + 24, column + 8:column + 24]
                np.testing.assert_allclose(own, np.broadcast_to(coded(*want), own.shape), atol=1)

    def test_bumps_on_the_layout_of_the_maps_come_back_as_they_were(self):
        adapter._load_blender()
        import bake
        # one picture as large as the map, and one twice as large, whose columns lean to the left and the right in turn
        picture, steep = waves(128), np.tile([coded(0.8, 0, 0.6), coded(-0.8, 0, 0.6)], (256, 128, 1))
        # the format ignores a fourth value
        high = np.dstack((picture, np.resize(np.uint8([255, 128, 0]), (128, 128))))
        lists = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]], "NORMAL": [(0, 1, 0)] * 6}
        for name, rows, want, passes in (("the same size", picture, picture, 1),
                                         ("heights in the opacity", high, picture, 1),
                                         ("twice as large", steep, np.full((128, 128, 3), (128, 128, 255)), 4)):
            data = io.BytesIO()
            Image.fromarray(rows).save(data, "PNG")
            path = self.scene((plate(0), {"normalTexture": {"index": 0}}, lists), **self.inside(data.getvalue()))
            with self.subTest(name=name), mock.patch.object(bake, "_pass", wraps=bake._pass) as single:
                found = self.maps(self.bake(path, quality="fast"))["normal"]
                self.assertEqual([call.args[1] for call in single.call_args_list], ["bumps"] * passes)
                np.testing.assert_allclose(found, want, atol=1)

    def test_a_ball_shows_its_bumps_where_they_were(self):
        adapter._load_blender()
        import bake
        points, normals, places = ball()
        picture, data, single = waves(), io.BytesIO(), bake._pass
        Image.fromarray(picture).save(data, "PNG")
        made = np.dstack(bake.frames(points, normals, places))
        # directions as a careless program stores them: far from the layout, and here and there close to the normal
        rough = np.cross(normals, made[:, :, :3]) + made[:, :, :3]
        rough += np.random.default_rng(0).uniform(-1, 1, (*points.shape[:2], 1)) * normals
        rough = np.dstack((one_long(rough), -made[:, :, 3]))
        turned = np.array([(0.8, 0, 0.6), (0, 1, 0), (-0.6, 0, 0.8)])
        for name, turn, old in (("as it is", np.eye(3), None), ("mirrored", np.diag([-1, 1, 1]) @ turned, None),
                                ("stretched, with directions of its own", turned @ np.diag([1, 2.5, 0.6]), rough)):
            node, numbers = np.eye(4), []
            node[:3, :3] = turn
            rows = {"NORMAL": normals, "TEXCOORD_0": places * (1, -1) + (0, 1),         # glTF counts from the top
                    **({} if old is None else {"TANGENT": old})}
            path = self.scene((points, {"normalTexture": {"index": 0}},
                               {key: own.reshape(-1, own.shape[2]) for key, own in rows.items()}),
                              nodes=[{"mesh": 0, "matrix": node.T.ravel().tolist()}], **self.inside(data.getvalue()))
            stood = self.bumpy(path, size=256)
            new = np.dstack(bake.frames(points, normals, stood.places[0] * (1, -1) + (0, 1)))
            # Blender looks 0.001 pixels to the right of the middle of each pixel and 0.002 above it, so the limit
            # counts there. At the middle itself up to 0.1 degrees come from that alone.
            found = [middles(corners * 256, 256, (0.501, 0.498)) for corners in stood.places[0]]
            own = np.repeat(np.arange(len(found)), [len(row) for row, *_ in found])
            row, column, shares = (np.concatenate(each) for each in zip(*found))

            def seen(numbers, frames):
                return leaning(numbers, shares, normals[own], frames[own, :, :3], frames[own, :, 3], turn)
            spots = (rows["TEXCOORD_0"][own] * shares[:, :, None]).sum(1)
            want = seen(looked_up(picture, spots), made if old is None else old)
            with self.subTest(name=name):
                # numbers that no byte has rounded yet
                with mock.patch.object(bake, "_pass", lambda *more: numbers.append(single(*more)) or numbers[-1]):
                    bake.draw(stood.thing, "bumps", 256, bake.picture_looks(1), how="bumps")
                off = degrees(seen(numbers[0][row, column], new), want)
                self.assertLess(off.max(), 0.01)            # 0.0005 measured
                if turn[0, 0] < 0:      # no tangents beside a mirror
                    continue
                drawn, _ = bake.draw(stood.thing, "bumps", 256, bake.picture_looks(4), how="bumps")
                off = degrees(seen(drawn[row, column] / 255, stood.tangents[0]), want)
                self.assertLess(off.mean(), 0.6)            # 0.21 and 0.34 measured

    def test_what_becomes_of_the_tangents(self):
        adapter._load_blender()
        import bake
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        up, bent, other = {"NORMAL": [(0, 1, 0)] * 6}, {"normalTexture": {"index": 0}}, {"index": 0, "texCoord": 1}
        coat = {**bent, "extensions": {"KHR_materials_clearcoat": {"clearcoatNormalTexture": {"index": 0}}}}
        parts, mirror = [], {"scale": [-1, 1, 1]}
        # what becomes of them on a kept layout, on a new one, and where parts without bumps get the map as well
        cases = (("no bumps", {}, up, {}, None, None, "rows"), ("bumps that stay", coat, up, {}, None, None),
                 ("no layout for them", {"normalTexture": {"index": 0, "texCoord": 5}}, up, {}, None, None, "rows"),
                 ("no bumps and no normals", {}, {}, {}, None, None, False),
                 ("no bumps and a mirrored copy", {}, up, mirror, None, None, False),
                 ("no normals", bent, {}, {}, False, False), ("on the first layout", bent, up, {}, None, "rows"),
                 ("the same with a mirrored copy", bent, up, mirror, None, False),
                 ("another layout with a mirrored copy", {"normalTexture": other}, up, mirror, False, False),
                 ("another layout", {"normalTexture": other}, up, {}, "rows", "rows"))
        for n, (_, skin, lists, *_) in enumerate(cases):
            first = (square * 0.8 + 0.1 + np.divmod(n, 4)[::-1]) / 4
            parts.append((plate(0), skin, {"TEXCOORD_0": first, "TEXCOORD_1": first[:, ::-1], **lists}))
        nodes = [{"mesh": n, **node} for n, case in enumerate(cases) for node in ({}, case[3])]
        path = self.scene(*parts, nodes=nodes, **self.inside(png((128, 128, 255))))
        for way, layout, every in ((4, "keep", False), (5, "new", False), (4, "keep", True), (5, "new", True)):
            made = self.bumpy(path, layout, every=every)
            wanted = [case[6 if every and case[6:] else way] for case in cases]
            for part, places, found, (name, *_), want in zip(made.model.parts, made.places, made.tangents, cases,
                                                             wanted):
                with self.subTest(layout=layout, every=every, name=name):
                    if want != "rows":
                        self.assertIs(found, want)
                        continue
                    self.assertEqual(found.shape, (2, 3, 4))
                    np.testing.assert_allclose(np.linalg.norm(found[:, :, :3], axis=2), 1, atol=1e-6)
                    np.testing.assert_allclose(found[:, :, 1], 0, atol=1e-6)        # square to the normal
                    points, normals = part.points[part.corners], np.array(plate(0)) * 0 + (0, 1, 0)
                    np.testing.assert_allclose(found, np.dstack(numpy_frames(points, normals, places * (1, -1))),
                                               atol=1e-6)
        # where no part with bumps has any, those without bumps need none either
        ways = {"TANGENT": [(1, 0, 0, 1)] * 6}
        for name, lists, skins, want in (
                ("none in the file", up, (bent,), [None, False, False]),
                ("some in the file", {**up, **ways}, (bent,), [None, "rows", "rows"]),
                ("none in the file and new ones", up, (bent, {"normalTexture": other}), [None, "rows", "rows", "rows"]),
                ("taken out, since there are no normals", ways, (bent,), [False, False, False])):
            with self.subTest(name=name):
                places = {f"TEXCOORD_{n}": square for n in range(2)}
                parts = [(skin, lists) for skin in skins] + [({}, up)] * 2
                path = self.scene(*((plate(n), skin, {**places, **own}) for n, (skin, own) in enumerate(parts)),
                                  **self.inside(png((128, 128, 255))))
                found = self.bumpy(path, "keep", every=True).tangents
                self.assertEqual(["rows" if isinstance(rows, np.ndarray) else rows for rows in found], want)
        # a model without any gets no lists for them, which would only take memory
        self.assertNotIn("facing", self.bumpy(self.scene((plate(0), {}, up))).thing.data.attributes)

    def test_bumps_that_cannot_be_read_refuse_nothing(self):
        # two plates on one place of the layout, so that their looks are compared as well
        square, one, sound = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1, {"index": 0}, png("red")
        spots = {"TEXCOORD_0": square}
        broken = {**spots, "TEXCOORD_1": np.r_[[(np.nan, 0)], square[1:]]}
        cases = {"no layout has this name": ({**one, "texCoord": "uv1"}, spots, self.core(baseColorTexture=one), sound),
                 "a broken transform": ({**one, "extensions": {"KHR_texture_transform": {"scale": "a"}}}, spots, {},
                                        sound),
                 "a place that is no number": ({**one, "texCoord": 1}, broken, {}, sound),
                 "a place too far out": ({**one, "texCoord": 1}, {**spots, "TEXCOORD_1": square + 1e30}, {}, sound),
                 "moved too far out": ({**one, "extensions": {"KHR_texture_transform": {"scale": [1e200, 1]}}}, spots,
                                       {}, sound),
                 "a picture that was cut": (one, spots, {}, sound[:40])}
        for name, (info, lists, more, content) in cases.items():
            skin = {**more, "normalTexture": info}
            path = self.scene(*((plate(n), skin, lists) for n in range(2)), **self.inside(content))
            for layout in ("keep", "auto"):
                with self.subTest(name=name, layout=layout):
                    result = self.bake(path, layout=layout)
                    self.assertEqual(result["mesh"]["props"]["layout"], "kept")
                    flat = np.unique(self.maps(result)["normal"].reshape(-1, 3), axis=0)
                    self.assertEqual(flat.tolist(), [[128, 128, 255]])

    def test_two_strengths_of_bumps_on_one_place_look_different(self):
        def bent(**more):
            return {"normalTexture": {"index": 0, **more}}
        turned = {"extensions": {"KHR_texture_transform": {"offset": [0.5, 0]}}}
        for name, other in (("strength", bent(scale=0.5)), ("layout", bent(texCoord=1)), ("moved", bent(**turned)),
                            ("image", bent(index=3)), ("none", {})):
            with self.subTest(name=name):
                self.assertIn("look different", self.tells_apart(bent(), other) or "")
        # what the format says anyway, and what the part has no layout for
        self.assertIsNone(self.tells_apart(bent(), bent(scale=1)))
        self.assertIsNone(self.tells_apart({}, bent(texCoord=5, scale=0.5)))

    def test_bumps_that_lie_differently_on_one_place_look_different(self):
        adapter._load_blender()
        import bake
        square, flat = np.reshape(plate(0), (-1, 3))[:, [0, 2]], np.array(plate(0))
        slanted, quarter = ({"extensions": {"KHR_texture_transform": {"rotation": turn}}}
                            for turn in (np.pi / 4, np.pi / 2))
        ahead, aside = ({"TANGENT": np.tile(way, (6, 1))} for way in ((1, 0, 0, 1), (0, 0, 1, 1)))
        turned, second = {"TANGENT": ahead["TANGENT"] * (1, 1, 1, -1)}, {"texCoord": 1}
        steep = flat @ [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
        # the other half of a mirrored model: each triangle goes round the other way, and so does its place
        half, back = (flat * (-1, 1, 1))[:, ::-1], {"TEXCOORD_0": square.reshape(2, 3, 2)[:, ::-1].reshape(-1, 2)}
        plain, hidden = (flat, {}, {}), [{"nodes": [0]}, {"nodes": [1]}]

        def wide(times, **more):
            return flat, {}, {"scale": [times, 1, 1], **more}
        # Two plates on one place of the layout and of the picture: how both read it, the points, lists and node of
        # each, and whether the picture leads to the same numbers in the map.
        for name, info, one, other, same in (
                ("one is wider", slanted, plain, (flat * (4, 1, 1), {}, {}), False),
                ("its node makes it wider", slanted, plain, wide(4), False),
                ("half as wide again", slanted, plain, wide(1.5), False),
                ("hardly wider", slanted, plain, wide(1.1), True),
                ("its node would, but bones hold it", slanted, plain, wide(4, skin=0), True),
                ("one is wider and not shown", slanted, plain, wide(4, name="hidden"), False),
                ("both are as wide", slanted, (steep, {}, {"scale": [4, 1, 1]}), (steep * (4, 1, 1), {}, {}), True),
                ("one is wider, a quarter turn", quarter, plain, wide(4), True),
                ("a mirrored node", slanted, plain, (flat, {}, {"scale": [-1, 1, 1]}), True),
                ("mirrored halves", slanted, plain, (half, back, {}), True),
                ("other tangents", second, (flat, ahead, {}), (flat, aside, {}), False),
                ("tangents of the other sign", second, (flat, ahead, {}), (flat, turned, {}), False),
                ("the same tangents", second, (flat, aside, {}), (flat, aside, {}), True),
                ("the same places on two layouts", ({}, second), plain, (flat, {"TEXCOORD_1": square}, {}), True),
                ("other tangents where the picture lies as it is", {}, (flat, ahead, {}), (flat, aside, {}), True)):
            parts, nodes = [], []
            for n, (points, lists, node) in enumerate((one, other)):
                up = np.cross(points[0, 1] - points[0, 0], points[0, 2] - points[0, 0])
                own = info[n] if isinstance(info, tuple) else info
                parts.append((points, {"normalTexture": {"index": 0, **own}}, {
                    "TEXCOORD_0": square, "TEXCOORD_1": square[:, ::-1], "NORMAL": [one_long(up)] * 6, **lists}))
                nodes.append({"mesh": n, **node})
            path = self.scene(*parts, nodes=nodes, skins=[{"joints": [0]}], **self.inside(png((128, 128, 255))),
                              scenes=hidden if "hidden" in str(nodes) else None)
            with self.subTest(name=name), mock.patch.object(bake, "frames", wraps=bake.frames) as made:
                kept, found = self.own(path)
                self.assertEqual(kept is not None, same, found)
                if not info:        # nobody asks for them, since they take seconds on a large model
                    made.assert_not_called()

    def test_bumps_that_stay_are_another_look_than_those_that_are_drawn(self):
        adapter._load_blender()
        import bake
        square, bent = np.reshape(plate(0), (-1, 3))[:, [0, 2]], {"normalTexture": {"index": 0}}
        coat = {"extensions": {"KHR_materials_clearcoat": {"clearcoatNormalTexture": {"index": 0}}}}
        turned = {"index": 0, "extensions": {"KHR_texture_transform": {"offset": [0.25, 0]}}}

        def scene(*parts):
            return self.scene(*((plate(n), skin, {"TEXCOORD_0": spots}) for n, (spots, skin) in enumerate(parts)),
                              **self.inside(png(tuple(coded(0.6, 0.2, 0.77).tolist()))))
        # One of two plates on the same place keeps its bumps, so it is flat in the map: whichever is drawn last, the
        # other would lose.
        for number in (0, 1):
            path = scene(*((square, {**bent, **(coat if n == number else {})}) for n in (0, 1)))
            with self.subTest(stays=number):
                result = self.bake(path)
                self.assertRegex(result["mesh"]["props"]["reason"], "look different there")
                blue, seen = self.maps(result)["normal"][:, :, 2], self.texels(result)
                np.testing.assert_allclose(blue[seen.row, seen.column],
                                           np.where(seen.mesh == number, 255, coded(0.6, 0.2, 0.77)[2]), atol=1)
                mixed, flat = self.warned(path, layout="keep")
                self.assertIn("look different there", mixed)
                self.assertIn(f"the bumps of material {number + 1} are not in normal.png", flat)
        # two flat ones look the same, whatever their own bumps say
        other = {"index": 0, "scale": 2, "extensions": {"KHR_texture_transform": {"offset": [0.5, 0]}}}
        path = scene((square, {**bent, **coat}), (square, {"normalTexture": other, **coat}))
        props = self.bake(path)["mesh"]["props"]
        [flat] = props["warnings"]
        self.assertEqual(props["layout"], "kept")
        self.assertIn("the bumps of material 1 and material 2 are not in normal.png", flat)
        # Side by side, the picture that is not drawn does not blur the other, and the border still takes all passes.
        halves = square * (64.5 / 128, 1), square * (63.5 / 128, 1) + (64.5 / 128, 0)
        for more, sides in (({}, [2]), (coat, [1, 2])):
            with self.subTest(more=more), mock.patch.object(bake, "draw", wraps=bake.draw) as draws:
                self.bake(scene((halves[0], bent), (halves[1], {"normalTexture": turned, **more})))
                self.assertEqual([(call.args[1], len(call.args[3])) for call in draws.call_args_list],
                                 [("bumps", side ** 2) for side in sides])

    # A line in space, and layouts in pixels of 128 from the top: the floor and the roof.
    LINE, BENT = ([(0, 0, 0), (1, 0, 0), (0.5, high, 0)] for high in (0, 1e-7))
    ROOMS = [np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 56 + low for low in ((4, 4), (68, 68))]

    def with_line(self, spots, line=LINE, last=False, **settings):
        """The occlusion of a floor under a roof, and of a red line that has these places in the layout, in pixels.

        In the other maps nothing of the line may be found."""
        red = self.core(baseColorFactor=[1, 0, 0, 1], roughnessFactor=0.1, metallicFactor=0.1)
        skin = self.core(baseColorFactor=[0.5, 0.5, 0.5, 1], roughnessFactor=0.37, metallicFactor=0.8)
        parts = [([line], red, {"TEXCOORD_0": np.array(spots) / 128})]
        parts += [(plate(y, side), skin, {"TEXCOORD_0": room / 128})
                  for y, side, room in zip((0, 0.2), (1, 1.5), self.ROOMS)]
        result = self.bake(self.scene(*(parts[::-1] if last else parts)), occlusion="bake", quality="fast", **settings)
        self.assertEqual(result["mesh"]["props"]["layout"], "kept")
        maps = self.maps(result)
        for name, value in (("base_color", 188), ("roughness", 94), ("metallic", 204)):
            self.assertEqual(set(maps[name].ravel().tolist()) - {255}, {value})     # 255: what a test put into the gaps
        return maps["occlusion"]

    def test_a_line_with_room_beside_a_surface_takes_over_its_values(self):
        shade = self.with_line([(61, 20), (66, 20), (61, 40)], gap=16) / 255
        line, beside = shade[21:36, 61], shade[21:36, 59]
        self.assertLess(beside.max(), 0.35)
        np.testing.assert_allclose(line, beside, atol=0.06)         # the average of a few of them

    def test_a_line_with_room_far_from_any_surface_leaves_nothing(self):
        wide, narrow = [(90, 10), (120, 10), (90, 40)], [(90.6, 10), (90.9, 10), (90.6, 40)]    # this on no middle
        for line in (self.LINE, self.BENT):         # the second as rounding does it: rays would leave it
            for spots in (wide, narrow):
                with self.marked(255):
                    self.assertEqual(self.with_line(spots, line, gap=2)[:64, 64:].min(), 255)

    def test_a_pixel_of_a_line_and_a_surface_belongs_to_the_surface(self):
        far, near = [(90, 10), (120, 10), (90, 40)], [(20, 20), (45, 20), (20, 45)]
        for last in (False, True):
            apart, shared = (self.with_line(spots, last=last, gap=1, layout="keep") for spots in (far, near))
            np.testing.assert_array_equal(shared, apart)

    def test_pixels_of_a_line_alone_are_nothing_to_draw(self):
        small = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.1 + 20.1
        path = self.scene(([self.LINE], {}, {"TEXCOORD_0": np.array([(90, 10), (120, 10), (90, 40)]) / 128}),
                          (plate(0), {}, {"TEXCOORD_0": small / 128}))
        self.refused(path, "model.nothing-to-draw", "no surface of this model is large enough", layout="keep")
        props = self.bake(path)["mesh"]["props"]        # auto does not refuse what a new layout can hold
        self.assertEqual((props["layout"], props["reason"]), ("new", "the layout is smaller than a pixel at this size"))

    @shaded
    def test_a_narrow_surface_that_the_file_can_hold_is_drawn(self):
        # lower than a millionth of the model: by a first copy that is much smaller, or in a large scene
        red, blue = (self.core(baseColorFactor=[*colour, 1], roughnessFactor=rough, metallicFactor=metal)
                     for colour, rough, metal in (((1, 0, 0), 0.4, 0.2), ((0, 0, 1), 0.8, 0.6)))
        first, second = ({"TEXCOORD_0": room / 128} for room in self.ROOMS)
        strip, floor = np.array(plate(0, 1, 0)) * (1, 1, 0.004), plate(0, 0.02, 0)      # the floor under its middle
        rows = [(strip, floor, [{"mesh": 0, "scale": [scale] * 3, "translation": [0, 0, 1]},
                                {"mesh": 0, "translation": [0, 0.001, 0]}, {"mesh": 1}])
                for scale in (1e-3, 2e-4, 1e-4)]
        rows += [(strip * (1, 1, 0.5), plate(-1, side, 0), None) for side in (1000, 3000)]
        for number, (narrow, wide, nodes) in enumerate(rows):
            with self.subTest(row=number):
                result = self.bake(self.scene((narrow, red, first), (wide, blue, second), nodes=nodes), quality="fast")
                props = result["mesh"]["props"]
                self.assertEqual((props["layout"], props["tiny_pieces"]), ("kept", 0))
                maps = self.maps(result)
                for low, *want in ((5, (255, 0, 0), 102, 51), (69, (0, 0, 255), 204, 153)):
                    for name, value in zip(("base_color", "roughness", "metallic"), want):
                        own = maps[name][low:low + 54, low:low + 54]
                        np.testing.assert_array_equal(own, np.broadcast_to(value, own.shape))
                if nodes:           # the second copy, as large as in the file, lies over the middle of the floor
                    under, beside = maps["occlusion"][95:97, 80:112] / 255, maps["occlusion"][72:76, 80:112] / 255
                    self.assertLess(under.mean(), 0.2)
                    self.assertGreater(beside.mean(), 0.9)

    def test_meshes_on_bones_do_not_shade_each_other(self):
        high, low = ([*plate(0), *plate(roof)] for roof in (0.2, 0.1))
        bones = {"JOINTS_0": [(0, 0, 0, 0)] * 12, "WEIGHTS_0": [(1, 0, 0, 0)] * 12}
        # Each begins at its spot. At one spot the lower roof would lie between the first floor and its own roof.
        seen = self.shade(self.scene(*self.apart((high, {}, bones), (low, {}, bones)), skins=[{"joints": [0]}],
                                     nodes=[{"mesh": n, "skin": 0} for n in (0, 1)]), quality="fast")
        for mesh, want in ((0, 0.382), (1, 0.197)):
            own = (seen.mesh == mesh) & (abs(seen.point[:, [0, 2]] - 0.5) < 0.1).all(1)
            self.assertAlmostEqual(seen.value[own & (seen.point[:, 1] < 0.01)].mean(), want, delta=0.03)
            self.assertEqual(seen.value[(seen.mesh == mesh) & (seen.point[:, 1] > 0.05)].min(), 1)

    def apart(self, *parts):
        """The parts of a scene, made of squares, with a layout that the bake keeps: each square has its own place.

        To make a new layout takes as long as all the rest of such a bake, and the shade does not depend on it."""
        count = sum(len(part[0]) for part in parts) // 2
        wide, first, laid = int(np.ceil(np.sqrt(count))), 0, []
        for triangles, skin, *own in parts:
            place = np.arange(first, first + len(triangles) // 2)
            spots = np.array([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]) * 0.9 + 0.05
            spots = (np.stack((place % wide, place // wide), 1)[:, None] + spots) / wide
            laid.append((triangles, skin, {"TEXCOORD_0": spots.reshape(-1, 2), **(own[0] if own else {})}))
            first += len(place)
        return laid

    def clear(self, opacity, mode="BLEND"):
        return {"alphaMode": mode, **self.core(baseColorFactor=[1, 1, 1, opacity])}

    def test_see_through_parts_let_the_light_through(self):
        above = crate((0, 0.2, 0), (1, 0.7, 1))         # light passes two of its walls
        one_spot, faint = {"TEXCOORD_0": np.zeros((36, 2))}, {"COLOR_0": [(1, 1, 1, 0)] * 36}
        drawn = {"alphaMode": "BLEND", **self.core(baseColorTexture={"index": 0})}
        gone = io.BytesIO()
        Image.new("RGBA", (4, 4), (255, 255, 255, 0)).save(gone, "PNG")
        cases = ((self.clear(0, "OPAQUE"), {}, 0.382), (self.clear(0.5), {}, 0.635), (self.clear(0), {}, 1),
                 (self.clear(0.6, "MASK"), {}, 0.382), (self.clear(0.3, "MASK"), {}, 1),
                 ({**self.clear(0.6, "MASK"), "alphaCutoff": 0.7}, {}, 1),          # the cutoff is the file's own
                 ({**self.clear(0.3, "MASK"), "alphaCutoff": 0.2}, {}, 0.382),
                 (self.clear(0.5, "MASK"), {}, 0.382),                              # just at the cutoff it stays
                 ({**self.clear(1, "MASK"), "alphaCutoff": 1.5}, {}, 1),            # which may cut all away
                 (drawn, one_spot, 1), (self.clear(1), faint, 1))                   # clear by a picture, by corners
        for skin, lists, want in cases:
            with self.subTest(skin=skin, lists=list(lists)):
                path = self.scene(*self.apart((plate(0), {}), (above, skin, lists)), **self.inside(gone.getvalue()))
                self.assertAlmostEqual(self.middle(self.shade(path)), want, delta=0.04)

    def glass(self, factor=None, opacity=1, mode="OPAQUE", metal=0, **more):
        """A material that lets light through as glass does, which says nothing about its opacity."""
        own = {**({} if factor is None else {"transmissionFactor": factor}), **more}
        return {"alphaMode": mode, "extensions": {"KHR_materials_transmission": own},
                **self.core(baseColorFactor=[1, 1, 1, opacity], metallicFactor=metal)}

    def test_glass_lets_the_light_through(self):
        above = crate((0, 0.2, 0), (1, 0.7, 1))         # light passes two of its walls, as in the test of opacity
        cases = ((self.glass(1), 1), (self.glass(0), 0.382), (self.glass(), 0.382), (self.glass(0.5), 0.635),
                 ({**self.glass(1), "extensions": {"KHR_materials_transmission": None}}, 0.382),
                 (self.glass(0.4, 0.6, "MASK"), 0.575),         # not cut away, so the glass decides
                 (self.glass(0.4, 0.3, "MASK"), 1),             # cut away, whatever the glass says
                 (self.glass(1, metal=1), 0.382),               # metal is never glass
                 (self.glass(1, metal=0.5), 0.635), (self.glass(0.8, metal=0.5), 0.575),
                 ({"extensions": self.glass(1)["extensions"]}, 0.382))      # and a silent file means metal
        for skin, want in cases:
            with self.subTest(skin=skin):
                seen = self.shade(self.scene(*self.apart((plate(0), {}), (above, skin))))
                self.assertAlmostEqual(self.middle(seen), want, delta=0.04)

    def test_glass_and_opacity_add_up(self):
        # half of the light passes beside the surface, and half of the rest through it: as an opacity of a quarter
        above = crate((0, 0.2, 0), (1, 0.7, 1))
        both, quarter, half = (self.middle(self.shade(self.scene(*self.apart((plate(0), {}), (above, skin))),
                                                      quality="fast"))
                               for skin in (self.glass(0.5, 0.5, "BLEND"), self.clear(0.25), self.clear(0.5)))
        self.assertAlmostEqual(both, quarter, delta=0.005)
        self.assertGreater(both, half + 0.1)

    def halves(self, left, right):
        picture, data = Image.new("RGBA" if len(left) == 4 else "RGB", (64, 64), left), io.BytesIO()
        picture.paste(right, (32, 0, 64, 64))
        picture.save(data, "PNG")
        return data.getvalue()

    def test_the_picture_of_glass_says_where_the_light_passes(self):
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        # only red counts: the solid half is full of the other two colours
        clear, half, solid, found = (255, 0, 0), (128, 0, 0), (0, 255, 255), []
        for factor, sides in ((1, (clear, solid)), (1, (solid, clear)), (0.5, (clear, solid)), (4, (half, solid))):
            with self.subTest(factor=factor, sides=sides):
                skin = self.glass(factor, transmissionTexture={"index": 0})
                # The plate between them is all clear and has no picture: it may not share its look with the upper one.
                path = self.scene((plate(0), {}), (plate(0.05), self.glass(1)), (plate(0.1), skin, spots),
                                  **self.inside(self.halves(*sides)))
                seen = self.shade(path)
                inner = (seen.mesh == 0) & (abs(seen.point[:, 2] - 0.5) < 0.2)
                left, right = (seen.value[inner & (abs(seen.point[:, 0] - x) < 0.05)].mean() for x in (0.25, 0.75))
                light, dark = (right, left) if sides[0] == solid else (left, right)
                self.assertLess(dark, 0.25)
                self.assertGreater(light, dark + 0.6 * min(factor, 0.5 if half in sides else 1))
                found.append(light)
        self.assertAlmostEqual(found[2], found[3], delta=0.01)      # a factor above 1 counts as 1

    def test_the_picture_of_glass_lies_where_its_own_layout_puts_it(self):
        # Clear on the left of the picture. Each case moves that to the right half of the plate, and the colour, which
        # uses the same picture by the first layout, stays.
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        spots = {"TEXCOORD_0": square, "TEXCOORD_1": np.c_[1 - square[:, 0], square[:, 1]]}
        moved = {"extensions": {"KHR_texture_transform": {"offset": [0.5, 0]}}}
        for more in ({"texCoord": 1}, moved):
            with self.subTest(more=more):
                skin = self.glass(1, transmissionTexture={"index": 0, **more})
                skin["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
                path = self.scene((plate(0), {}), (plate(0.1), skin, spots),
                                  **self.inside(self.halves((255, 0, 0), (0, 255, 255))))
                seen = self.shade(path)
                inner = (seen.mesh == 0) & (abs(seen.point[:, 2] - 0.5) < 0.2)
                left, right = (seen.value[inner & (abs(seen.point[:, 0] - x) < 0.05)].mean() for x in (0.25, 0.75))
                self.assertLess(left, 0.25)
                self.assertGreater(right, left + 0.6)

    def test_the_metal_half_of_a_picture_is_no_glass(self):
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        # metal is blue; all red and green, so that neither can stand in for it
        metal, other = (255, 255, 255), (255, 255, 0)
        for factor, sides in ((1, (metal, other)), (1, (other, metal)), (0.5, (metal, other))):
            with self.subTest(factor=factor, sides=sides):
                skin = self.glass(1, metal=factor)
                skin["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": 0}
                path = self.scene((plate(0), {}), (plate(0.1), skin, spots), **self.inside(self.halves(*sides)))
                seen = self.shade(path)
                inner = (seen.mesh == 0) & (abs(seen.point[:, 2] - 0.5) < 0.2)
                left, right = (seen.value[inner & (abs(seen.point[:, 0] - x) < 0.05)].mean() for x in (0.25, 0.75))
                closed, clear = (left, right) if sides[0] == metal else (right, left)
                self.assertGreater(clear, 0.75)
                self.assertGreater(clear, closed + 0.3)
                (self.assertLess if factor == 1 else self.assertGreater)(closed, 0.3)

    def test_a_picture_that_cannot_be_measured_is_refused_before_it_is_opened(self):
        adapter._load_blender()
        import bake
        import bpy
        one, out = {"index": 0}, os.path.join(self.tmp, "saved")
        text = "mtllib sky.mtl\nusemtl a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"
        opens = AssertionError("opened first")
        for kind in ("HDR", "OPEN_EXR", "DPX"):         # Blender opens them all
            picture = bpy.data.images.new("sky", 20, 20, float_buffer=True)
            picture.file_format = kind
            picture.save(filepath=out)
            with open(out, "rb") as f:
                content = f.read()
            lists = self.inside(content)
            self.save("sky.png", content)               # the name says nothing about the kind
            self.save("sky.mtl", "newmtl a\nKd 1 1 1\nmap_Kd sky.png\n")
            packed = {"images": [{"bufferView": 0, "mimeType": "image/png"}], "textures": [{"source": 0}]}
            with open(self.scene((plate(0), self.core(baseColorTexture=one), self.ONE_SPOT), **packed),
                      encoding="utf-8") as f:
                model = json.load(f)
            model["images"][0]["bufferView"] = len(model["bufferViews"])
            model["bufferViews"].append({"buffer": len(model["buffers"]), "byteLength": len(content)})
            uri = "data:application/octet-stream;base64," + base64.b64encode(content).decode()
            model["buffers"].append({"uri": uri, "byteLength": len(content)})
            for way, path in (
                    ("colour", self.scene((plate(0), self.core(baseColorTexture=one), self.ONE_SPOT),
                                          name="colour.gltf", **lists)),
                    ("glass", self.scene((plate(0), self.glass(1, transmissionTexture=one), self.ONE_SPOT),
                                         name="glass.gltf", **lists)),
                    ("in a buffer", self.save("buffer.gltf", json.dumps(model))),
                    ("obj", self.save("sky.obj", text))):
                with (self.subTest(kind=kind, way=way), mock.patch.object(bake.unwrap, "_load", side_effect=opens),
                      mock.patch.object(adapter, "_check_pictures", side_effect=opens)):
                    fix = self.refused(path, "picture.unreadable", "size of (sky.png|picture 1) could not be read",
                                       occlusion="bake")        # which is when glass counts
                    self.assertEqual(fix, "save it as PNG, JPEG or WebP")

    def misleading(self):
        """Pictures that say 4 by 4 or 20 by 20 pixels and hold more, by kind."""
        def says(content, at):
            return content[:at] + struct.pack(">II", 4, 4) + content[at + 8:]
        avif, jp2 = (self.saved(kind, (64, 64)).getvalue() for kind in ("AVIF", "JPEG2000"))
        start = jp2.index(b"jp2h") - 4                  # a box that starts with its length and holds ihdr, of 22 bytes
        length, = struct.unpack_from(">I", jp2, start)
        ihdr = says(jp2[start + 8:start + 30], 8)       # Pillow believes the last one, Blender the first
        twice = (jp2[:start] + struct.pack(">I", length + 22) + jp2[start + 4:start + 30] + ihdr
                 + jp2[start + 30:])
        # The first box of an AVIF is longer here, so that its length and version read as the head of a TGA. The place
        # of the picture in the file moves along.
        first, more = struct.unpack_from(">I", avif)[0], 0x200
        place = avif.index(b"mdat") + 4
        moved = avif[first:].replace(struct.pack(">I", place), struct.pack(">I", place + more - first), 1)
        # Blender opens it under each of these names, and Pillow knows only the first as an AVIF.
        both = {f"TGA and {name.decode()}": struct.pack(">I4s4sHH4s", more, b"ftyp", name, 0x0400, 0x0400, b"\1\0\0\0")
                + b"avif" * 123 + moved for name in (b"avif", b"heic")}
        cube = (struct.pack("<4s7I", b"DDS ", 124, 0x81007, 20, 20, 200, 0, 0) + bytes(44)
                + struct.pack("<II4s5I", 32, 4, b"DXT1", 0, 0, 0, 0, 0)
                + struct.pack("<5I", 0x1008, 0xFE00, 0, 0, 0) + bytes(6 * 200))         # six sides, one above another
        return {"AVIF": says(avif, avif.index(b"ispe") + 8), "DDS": cube, "JPEG2000": twice, **both}

    def test_a_picture_that_says_less_than_it_holds_is_refused_before_it_is_opened(self):
        adapter._load_blender()
        import bake
        text = "mtllib sky.mtl\nusemtl a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"
        skin, opens = self.core(baseColorTexture={"index": 0}), AssertionError("opened first")
        self.save("sky.mtl", "newmtl a\nKd 1 1 1\nmap_Kd sky.png\n")
        for kind, content in self.misleading().items():
            self.save("sky.png", content)
            for path in (self.scene((plate(0), skin, self.ONE_SPOT), **self.inside(content)),
                         self.save("sky.obj", text)):
                with (self.subTest(kind=kind, way=path[-4:]), mock.patch.object(bake, "MOST_PICTURE", 400),
                      mock.patch.object(bake.unwrap, "_load", side_effect=opens),
                      mock.patch.object(adapter, "_check_pictures", side_effect=opens)):
                    self.refused(path, "picture.unreadable", "size of (sky.png|picture 1) could not be read")

    def test_a_film_beside_an_obj_is_refused_before_it_is_opened(self):
        # Blender takes a file for a film by its name, and then looks for the start of the film behind these pictures.
        adapter._load_blender()
        text = "mtllib sky.mtl\nusemtl a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"
        path, opens = self.save("sky.obj", text), AssertionError("opened first")
        tga, jpeg = (self.saved(kind, (4, 4)).getvalue() for kind in ("TGA", "JPEG"))
        for name, content in (("sky.mov", tga + bytes(200)), ("sky.ts", jpeg + b"\x47" + bytes(187)),
                              ("sound.mov", png("red")), ("gone.mov", None), ("gone\x07again.mov", None)):
            self.save("sky.mtl", f"newmtl a\nKd 1 1 1\nmap_Kd {name}\n")
            if content:
                self.save(name, content)
            code, said = (("picture.unreadable", f"size of {name} could not be read") if content else
                          ("model.missing-files", "missing or damaged: " + name.replace("\x07", " ")))
            with self.subTest(name=name), mock.patch.object(adapter, "_check_pictures", side_effect=opens):
                self.refused(path, code, said)
        self.save("sky.mtl", "newmtl a\nKd 1 1 1\nmap_Kd one.png\nmap_Bump two.png\n")
        self.refused(path, "model.missing-files", "one.png, two.png")       # pictures are still told together

    def test_keep_adds_up_the_areas_of_a_layout_and_does_not_count_how_deep_it_lies(self):
        adapter._load_blender()
        import bake
        import glb
        import unwrap
        for wide, times, kept in ((0.5, 17, True), (0.5, 128, True), (0.5, 129, False), (1, 33, False)):
            spots = np.tile(np.array([(0, 0), (wide, 0), (0, wide)]), (times, 1))
            model = glb.Model(self.gltf([np.add(self.LEFT, (0, 0, n)) for n in range(times)], uvs=spots))
            flat, found = bake.own_layout(model, unwrap.Shape(model.parts), 128, keep=True)
            with self.subTest(wide=wide, times=times):
                self.assertEqual(flat is not None, kept)
                if not kept:
                    self.assertEqual(found, "the surfaces of the layout add up to more than 16 times the picture")

    def test_the_largest_size_in_the_advice_is_that_of_the_contract(self):
        contract = os.path.join(HERE, "..", "..", "..", "spec", "capabilities", "3d", "texture", "bake.yaml")
        with open(contract, encoding="utf-8") as f:
            largest = re.findall(r"^  size: .*\bmaximum: (\d+)", f.read(), re.MULTILINE)
        self.assertEqual(largest, [str(adapter.LARGEST_MAPS)])

    def test_the_default_size_of_the_contract_is_2048_and_gives_such_maps(self):
        contract = os.path.join(HERE, "..", "..", "..", "spec", "capabilities", "3d", "texture", "bake.yaml")
        with open(contract, encoding="utf-8") as f:
            usual = re.findall(r"^  size: .*\bdefault: (\d+)", f.read(), re.MULTILINE)
        self.assertEqual(usual, ["2048"])
        result = self.bake(self.scene((plate(0), {})), size=int(usual[0]))          # plain, so nothing is drawn
        props = result["maps"]["props"]
        self.assertEqual((result["mesh"]["props"]["size"], props["width"], props["height"]), (2048, 2048, 2048))
        self.assertEqual({rows.shape[:2] for rows in self.maps(result).values()}, {(2048, 2048)})

    def test_a_movement_is_refused_for_just_the_values_that_the_bake_replaces(self):
        import glb
        info, old = {"index": 0, "scale": 0.5, "strength": 0.5}, glb.OLD_KIND
        core = {"baseColorFactor": [0, 0, 0, 0], "metallicFactor": 0.5, "roughnessFactor": 0.5,
                "baseColorTexture": info, "metallicRoughnessTexture": info}
        spec = {"diffuseFactor": [0, 0, 0, 0], "diffuseTexture": info, "specularFactor": [0, 0, 0],
                "glossinessFactor": 0.5, "specularGlossinessTexture": info}
        rest = {"occlusionTexture": info, "normalTexture": info, "emissiveTexture": info, "emissiveFactor": [0, 0, 0],
                "alphaMode": "MASK", "alphaCutoff": 0.4, "doubleSided": True, "name": "all"}
        glass = {"transmissionFactor": 0.5, "transmissionTexture": info}
        material = {**rest, "pbrMetallicRoughness": core, "extensions": {old: spec, glb.GLASS: glass}}
        model = glb.Model(self.scene((self.LEFT, material)))
        model._dress(7, 8, kept=True)
        after = model.json["materials"][0]
        places = ((rest, after, "/{}"), (core, after["pbrMetallicRoughness"], "/pbrMetallicRoughness/{}"),
                  (spec, after["extensions"][old], f"/extensions/{old}/{{}}"),
                  (glass, after["extensions"][glb.GLASS], f"/extensions/{glb.GLASS}/{{}}"))
        # The old kind keeps its shine for a viewer that reads it, but the roughness map is made from these two.
        replaced = {"glossinessFactor", "specularGlossinessTexture"}
        for before, now, _ in places:
            replaced |= {name for name in before if now[name] != before[name]}
        self.assertEqual(set(adapter.BAKED_VALUES), replaced)
        for before, _, way in places:
            for name in before:
                pointer = "/materials/0" + way.format(name)
                with self.subTest(pointer=pointer):
                    self.assertEqual(adapter._names_baked_value(pointer, {0}), name in replaced)

    def test_a_sound_tga_is_baked(self):
        adapter._load_blender()
        import bake
        skin = self.core(baseColorTexture={"index": 0})
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        picture = Image.new("RGB", (64, 32), (200, 200, 200))
        picture.paste((40, 40, 40), (32, 0, 64, 16))        # not the same upside down
        for name, mode, more in (("plain", "RGB", {}), ("run-length", "RGB", {"compression": "tga_rle"}),
                                 ("colour table", "P", {}), ("grey", "L", {}), ("alpha", "RGBA", {}),
                                 ("top-down", "RGB", {"orientation": 1})):
            with self.subTest(name=name):
                maps = []
                for kind, extra in (("PNG", {}), ("TGA", more)):
                    data = io.BytesIO()
                    picture.convert(mode, palette=Image.Palette.ADAPTIVE).save(data, kind, **extra)     # both exact
                    self.assertEqual(bake._measure(io.BytesIO(data.getvalue()), "wood"), (64, 32))
                    path = self.scene((plate(0), skin, spots), **self.inside(data.getvalue()))
                    maps.append(self.maps(self.bake(path)))
                np.testing.assert_array_equal(maps[0]["base_color"], maps[1]["base_color"])
                self.assertTrue({40, 200} <= set(np.unique(maps[1]["base_color"])))

    def test_each_picture_is_opened_once(self):
        adapter._load_blender()
        import bake
        import glb
        spots = {"TEXCOORD_0": np.tile([1.25, 0.5], (6, 1))}        # past the edge, where the way it goes on shows
        over, held = ({"wrapS": way, "wrapT": way} for way in (10497, 33071))
        lists = self.inside(self.halves((128, 128, 128), (200, 200, 200)))
        # six textures of one image: the first three start again past the edge, the others hold the edge
        lists.update(samplers=[over, held], textures=[{"source": 0, "sampler": n // 3} for n in range(6)])
        parts = [(plate(n), {**self.core(baseColorTexture={"index": n}, metallicRoughnessTexture={"index": n}),
                             "alphaMode": "BLEND" if n % 2 else "OPAQUE"}, spots) for n in range(6)]
        parts.append((plate(6), parts[0][1], spots))    # a part more with textures that were met before
        with (mock.patch.object(bake.unwrap, "_load", wraps=bake.unwrap._load) as opened,
              mock.patch.object(glb.Model, "picture", autospec=True, side_effect=glb.Model.picture) as read):
            result = self.bake(self.scene(*parts, **lists))
        self.assertEqual(opened.call_count, 2)          # once as colours and once as values
        self.assertEqual(read.call_count, 18)           # each texture to measure it, as colours and as values
        maps, seen = self.maps(result), self.texels(result)
        for number in range(6):
            own = seen.mesh == number
            for name in ("base_color", "roughness", "metallic"):
                found = maps[name][seen.row[own], seen.column[own]].reshape(own.sum(), -1)[:, 0]
                self.assertEqual(np.unique(found).tolist(), [128 if number < 3 else 200], (number, name))

    @shaded
    def test_glass_changes_nothing_but_the_shade(self):
        above, found = crate((0, 0.2, 0), (1, 0.7, 1)), []
        for factor in (0, 1):
            result = self.bake(self.scene((plate(0), {}), (above, self.glass(factor))))
            found.append((self.maps(result), read_glb(result["mesh"]["path"])[0]["materials"][1]))
        (solid, first), (clear, second) = found
        self.assertEqual(clear["base_color"].shape[2], 3)           # glass is no opacity
        for name in ("base_color", "roughness", "metallic"):
            np.testing.assert_array_equal(solid[name], clear[name])
        self.assertGreater(clear["occlusion"].mean(), solid["occlusion"].mean() + 10)
        name = "KHR_materials_transmission"
        self.assertEqual([look["extensions"].pop(name) for look in (first, second)],
                         [{"transmissionFactor": factor} for factor in (0, 1)])
        self.assertEqual(first, second)
        self.assertEqual(second["alphaMode"], "OPAQUE")

    def test_the_picture_of_glass_is_measured_where_it_is_opened(self):
        adapter._load_blender()
        import bake
        lists, one = self.inside(png("red", (20, 20))), {"index": 0}
        with mock.patch.object(bake, "MOST_PICTURE", 399):
            path = self.scene((plate(0), self.glass(1, transmissionTexture=one), self.ONE_SPOT), **lists)
            self.refused(path, "picture.too-large", "20 by 20", occlusion="bake")
            for factor in (0, None):            # nothing passes, so the picture is not needed
                skin = self.glass(factor, transmissionTexture=one)
                with mock.patch.object(bake.unwrap, "_load", side_effect=AssertionError("opened")):
                    self.bake(self.scene((plate(0), skin, self.ONE_SPOT), **lists), occlusion="bake")

    def test_a_slanted_edge_in_a_picture_is_smooth(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        # The picture is yellow on the left and black on the right, without a blend. The edge leans by a fifth.
        lean = np.c_[square[:, 0] + 0.2 * (square[:, 1] - 0.5), square[:, 1]] * 0.5 + 0.25
        info = {"index": 0, "texCoord": 1}
        skin = self.core(baseColorTexture=info, metallicRoughnessTexture={**info}, metallicFactor=0)
        lists = {**self.inside(self.halves((255, 255, 0), (0, 0, 0))), "samplers": [{"magFilter": 9728}]}
        lists["textures"][0]["sampler"] = 0
        path = self.scene((plate(0), skin, {"TEXCOORD_0": square, "TEXCOORD_1": lean}), **lists)
        maps = self.maps(self.bake(path, layout="keep", quality="fast"))
        want, edge = self.leaning()
        for found in (self.light(maps["base_color"][:, :, 0]), maps["roughness"] / 255):
            np.testing.assert_allclose(found[~edge], want[~edge], atol=0.005)       # flat colours stay exact
            self.assertLess(abs(found - want)[edge].mean(), 0.03)

    def leaning(self):
        """How much of each pixel of 128 lies left of an edge that leans by a fifth, and which hold some of both."""
        y, x = (np.mgrid[:128 * 8, :128 * 8] + 0.5) / 128 / 8
        want = (x + 0.2 * (y - 0.5) < 0.5).reshape(128, 8, 128, 8).mean((1, 3))
        edge = (want > 0) & (want < 1)
        self.assertGreater(edge.sum(), 100)
        return want, edge

    def light(self, stored):
        """How much light a stored colour stands for."""
        stored = stored / 255
        return np.where(stored <= 0.04045, stored / 12.92, ((stored + 0.055) / 1.055) ** 2.4)

    def test_bytes_come_back_from_numbers_as_they_were(self):
        adapter._load_blender()
        import bake
        every = np.arange(256, dtype=np.uint8)
        for how in ("plain", "light"):
            np.testing.assert_array_equal(bake._bytes(bake._numbers(every, how), how), every)
        np.testing.assert_allclose(bake._numbers(every, "light"), self.light(every), atol=1e-6)
        self.assertEqual(bake._bytes(np.float32([0.1, 0.3, -1, 2])).tolist(), [26, 77, 0, 255])

    def test_a_slanted_border_between_two_materials_is_smooth(self):
        # Nothing blends here: the border is one of the surface itself, and Blender gives a pixel to one side only. A
        # colour above 1 is held back before the average, or it would outweigh the black.
        a, b, c, d, low, high = (0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0), (0.6, 0, 0), (0.4, 0, 1)
        sides = (([(a, b, high), (a, high, low)], 1), ([(low, high, c), (low, c, d)], 0))
        path = self.scene(*((corners, self.core(baseColorFactor=[4 * side] * 3 + [1], roughnessFactor=side),
                             {"TEXCOORD_0": np.reshape(corners, (-1, 3))[:, [0, 2]]}) for corners, side in sides))
        want, edge = self.leaning()
        for quality, most in (("fast", 0.025), ("draft", 0.1)):
            maps = self.maps(self.bake(path, layout="keep", quality=quality))
            for name, found in (("roughness", maps["roughness"] / 255),
                                ("colour", self.light(maps["base_color"][:, :, 0]))):
                with self.subTest(quality=quality, name=name):
                    self.assertLess(abs(found - want)[edge].mean(), most)
                    np.testing.assert_allclose(found[~edge], want[~edge], atol=0.005)

    def test_a_pattern_finer_than_the_map_keeps_its_average(self):
        spots, data = np.random.default_rng(4).integers(0, 2, (1024, 1024), np.uint8) * 255, io.BytesIO()
        Image.fromarray(np.repeat(spots[:, :, None], 3, 2)).save(data, "PNG")
        path = self.scene((plate(0), self.core(metallicRoughnessTexture={"index": 0}),
                           {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}), **self.inside(data.getvalue()))
        rough = self.maps(self.bake(path, layout="keep", quality="fast"))["roughness"]
        exact = spots.reshape(128, 8, 128, 8).mean((1, 3))
        self.assertLess(np.sqrt(((rough - exact) ** 2).mean()), 2)

    def leaf(self, mode, small=False):
        """The colour map of a plate that is yellow left of a leaning edge, and clear and black right of it.

        A small one lies in the upper left of the map, and a blue plate in the lower right."""
        def make():
            square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
            lean = np.c_[square[:, 0] + 0.2 * (square[:, 1] - 0.5), square[:, 1]] * 0.5 + 0.25
            lists = {**self.inside(self.halves((255, 255, 0, 255), (0, 0, 0, 0))), "samplers": [{"magFilter": 9728}]}
            lists["textures"][0]["sampler"] = 0
            skin = {**self.core(baseColorTexture={"index": 0, "texCoord": 1}, baseColorFactor=[1, 1, 1, 4]),
                    "alphaMode": mode}          # an opacity above 1 is held back in each pass, not in the average
            if not small:
                return self.scene((plate(0), skin, {"TEXCOORD_0": square, "TEXCOORD_1": lean}), **lists)
            return self.scene((plate(0), skin, {"TEXCOORD_0": square * 0.375 + 0.0625, "TEXCOORD_1": lean}),
                              (plate(1), self.core(baseColorFactor=[0, 0, 1, 1]),
                               {"TEXCOORD_0": square * 0.375 + 0.5625}), **lists)
        quality = "draft" if small else "fast"
        return self.once(f"leaf {mode} {small}", make, layout="keep", quality=quality).maps["base_color"]

    def test_the_edge_of_a_leaf_keeps_its_colour(self):
        want, edge = self.leaning()
        for mode in ("BLEND", "MASK"):
            with self.subTest(mode=mode):
                colour = self.leaf(mode)
                some = colour[:, :, 3] > 0
                np.testing.assert_allclose(colour[some][:, :3], np.tile((255, 255, 0), (some.sum(), 1)), atol=1)
                self.assertLess(abs(colour[:, :, 3] / 255 - want)[edge].mean(), 0.03)
                np.testing.assert_allclose(colour[:, :, 3][~edge] / 255, want[~edge], atol=0.005)

    def test_what_is_clear_beside_a_leaf_is_filled_from_the_leaf(self):
        # a viewer blends neighbours, so black there would come back as a dark line
        self.assertEqual(np.unique(self.leaf("BLEND")[:, :, :3].reshape(-1, 3), axis=0).tolist(), [[255, 255, 0]])

    def test_a_leaf_keeps_its_colour_from_far_away(self):
        adapter._load_blender()
        import bake
        for mode in ("BLEND", "MASK"):
            with self.subTest(mode=mode):
                colour = self.leaf(mode, small=True)
                copy = bake._bytes(self.light(colour[:, :, :3]).reshape(8, 16, 8, 16, 3).mean((1, 3)), "light")
                for low, want in ((0, (255, 255, 0)), (64, (0, 0, 255))):       # the leaf and the plate
                    corner = np.s_[low:low + 64, low:low + 64]
                    solid = colour[corner][:, :, 3] == 255
                    self.assertGreater(solid.sum(), 1000)
                    found = copy.repeat(16, 0).repeat(16, 1)[corner][solid]
                    np.testing.assert_allclose(found, np.tile(want, (len(found), 1)), atol=5)

    def test_a_picture_that_is_clear_everywhere_keeps_its_colour(self):
        # an opacity of 0 in all passes may not turn the colour black, nor into the average of the map
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        lists = {**self.inside(self.halves((255, 0, 0, 0), (0, 0, 255, 0))), "samplers": [{"magFilter": 9728}]}
        lists["textures"][0]["sampler"] = 0
        skin = {**self.core(baseColorTexture={"index": 0}), "alphaMode": "BLEND"}
        path = self.scene((plate(0), skin, {"TEXCOORD_0": square}), **lists)
        colour = self.maps(self.bake(path, layout="keep"))["base_color"]
        self.assertEqual(np.unique(colour[:, :64].reshape(-1, 4), axis=0).tolist(), [[255, 0, 0, 0]])
        self.assertEqual(np.unique(colour[:, 64:].reshape(-1, 4), axis=0).tolist(), [[0, 0, 255, 0]])

    def test_a_cutoff_that_cuts_nothing_away_hides_no_colour(self):
        # what lies at the cutoff is solid, so with 0 a viewer also shows the blue half, whose opacity is 0
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        lists = {**self.inside(self.halves((255, 0, 0, 255), (0, 0, 255, 0))), "samplers": [{"magFilter": 9728}]}
        lists["textures"][0]["sampler"] = 0
        for cutoff in (0, -1):          # the format allows none below 0, but such a file is baked too
            with self.subTest(cutoff=cutoff):
                skin = {**self.core(baseColorTexture={"index": 0}), "alphaMode": "MASK", "alphaCutoff": cutoff}
                path = self.scene((plate(0), skin, {"TEXCOORD_0": square}), **lists)
                colour = self.maps(self.bake(path, layout="keep", quality="draft"))["base_color"]
                self.assertEqual([np.unique(half.reshape(-1, colour.shape[2]), axis=0).tolist()
                                  for half in (colour[:, :64], colour[:, 64:])], [[[255, 0, 0]], [[0, 0, 255]]])
        # one that something raises later still needs the opacity
        raised = [{"channels": [{"target": self._pointer("/materials/0/alphaCutoff")}], "samplers": []}]
        path = self.scene((plate(0), {**skin, "alphaCutoff": 0}, {"TEXCOORD_0": square}), **lists, animations=raised)
        colour = self.maps(self.bake(path, layout="keep"))["base_color"]
        self.assertEqual([np.unique(half[:, :, 3]).tolist() for half in (colour[:, :64], colour[:, 64:])], [[255], [0]])

    def test_the_margin_of_a_colour_is_averaged_as_light(self):
        adapter._load_blender()
        import bake
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        lists = {**self.inside(self.halves((0, 0, 0, 255), (255, 255, 255, 51))), "samplers": [{"magFilter": 9728}]}
        lists["textures"][0]["sampler"] = 0
        for mode in ("OPAQUE", "BLEND"):
            with self.subTest(mode=mode):
                skin = {**self.core(baseColorTexture={"index": 0, "texCoord": 1}), "alphaMode": mode}
                path = self.scene((plate(0), skin, {"TEXCOORD_0": square * 0.5 + 0.25, "TEXCOORD_1": square}), **lists)
                colour = self.maps(self.bake(path, layout="keep"))["base_color"]
                # Blender draws row 31, which the passes touch. Of the three neighbours below, one, then two are white
                self.assertEqual(colour[30, 62:66, 0].tolist(), [0, 156, 213, 255])
                if mode == "BLEND":         # an opacity is averaged as it is
                    self.assertEqual(colour[30, 62:66, 3].tolist(), [255, 187, 119, 51])
                for left in (60, 64):       # the empty half of a block of four by four gets the average of the other
                    empty, held = colour[28:30, left:left + 4], colour[30:32, left:left + 4]
                    want = bake._bytes(self.light(held).mean((0, 1)), "light")
                    if mode == "BLEND":
                        want[3] = bake._bytes(held[:, :, 3].mean() / 255)
                    self.assertEqual(np.unique(empty.reshape(8, -1), axis=0).tolist(), [want.tolist()])

    @shaded
    def test_only_the_colour_is_averaged_as_light(self):
        adapter._load_blender()
        import bake
        calls, grow, fill = [], bake.grow, bake.fill

        def growing(rows, there, rings, how="plain"):
            calls.append(("grow", rows.shape[2], how))
            return grow(rows, there, rings, how)

        def filling(rows, there, how="plain"):
            calls.append(("fill", rows.shape[2], how))
            return fill(rows, there, how)
        with mock.patch.object(bake, "grow", growing), mock.patch.object(bake, "fill", filling):
            self.bake(self.scene((plate(0), self.clear(0.5))))
        opacity, colour, values, shade, bumps = (1, "plain"), (3, "light"), (3, "plain"), (1, "plain"), (3, "bumps")
        self.assertEqual(calls, [(name, *how) for how in (opacity, colour, values, shade, bumps, colour)
                                 for name in ("grow", "fill")])         # the last colour is that of the glow

    @shaded
    def test_the_shade_gets_a_margin_too(self):
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.25
        parts = [(plate(0), {}, {"TEXCOORD_0": square + 0.125}), (plate(0.01, 3), {}, {"TEXCOORD_0": square + 0.625})]
        with self.marked(255):
            shade = self.maps(self.bake(self.scene(*parts), layout="keep", gap=16))["occlusion"]
        self.assertLess(shade[8:56, 8:56].max(), 100)           # 8 pixels round the lower one, which lies in the dark
        self.assertEqual(shade[:56, 64:].min(), 255)

    @shaded
    def test_a_map_of_one_value_is_not_baked(self):
        adapter._load_blender()
        import bake
        picture = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        lists = self.inside(self.halves((255, 100, 0, 255), (0, 200, 90, 100)))
        drawn, two = self.core(baseColorTexture={"index": 0}), lambda one, other: ((plate(0), one), (plate(1), other))
        old = {"extensions": {"KHR_materials_pbrSpecularGlossiness": {"glossinessFactor": 0.9}}}
        clear = [self.clear(opacity) for opacity in (0.2, 0.6)]
        cases = {
            "plain": ([(plate(0), self.core(roughnessFactor=0.3))], ["shade"]),
            "plain and see-through": ([(plate(0), self.clear(0.5))], ["shade"]),
            "two of the old kind": (two(old, old), ["shade"]),
            "a colour picture": ([(plate(0), drawn, picture)], ["colour", "shade"]),
            "a see-through colour picture": ([(plate(0), {**drawn, "alphaMode": "BLEND"}, picture)],
                                             ["colour by clear", "shade"]),
            "a picture of values": ([(plate(0), self.core(metallicRoughnessTexture={"index": 0}), picture)],
                                    ["values", "shade"]),
            "an occlusion picture": ([(plate(0), {"occlusionTexture": {"index": 0}}, picture)], ["values", "shade"]),
            "two roughnesses": (two(*(self.core(roughnessFactor=rough) for rough in (0.1, 0.3))), ["values", "shade"]),
            "a picture of bumps": ([(plate(0), {"normalTexture": {"index": 0}}, picture)], ["shade", "bumps"]),
            "two kinds of metal": (two(*(self.core(metallicFactor=metal) for metal in (0, 1))), ["values", "shade"]),
            "two colours": (two(*(self.core(baseColorFactor=[red, 0, 0, 1]) for red in (0, 1))), ["colour", "shade"]),
            "colours at the corners": ([(plate(0), {}, {"COLOR_0": np.eye(3)[[0, 1, 2, 0, 1, 2]]})],
                                       ["colour", "shade"]),
            "two opacities": (two(*clear), ["clear", "shade"]),
            "two colours of one opacity": (two(*({**self.clear(0.5), **self.core(baseColorFactor=[red, 0, 0, 0.5])}
                                                 for red in (0, 1))), ["colour", "shade"]),
            "a glow picture": ([(plate(0), {"emissiveTexture": {"index": 0}, "emissiveFactor": [1, 1, 1]}, picture)],
                               ["shade", "glow"]),
            "two glows": (two(*({"emissiveFactor": [red, 0, 0]} for red in (0, 1))), ["shade", "glow"]),
            "a glow picture that nothing lights": ([(plate(0), {"emissiveTexture": {"index": 0}}, picture)], ["shade"]),
            "a line in space that is not drawn": ([(plate(0), {}), ([self.LINE], self.core(roughnessFactor=0.1))],
                                                  ["shade"]),
            "a clear part and a solid one": (two(clear[0], {}), ["clear", "shade"])}
        for name, (parts, want) in cases.items():
            lists_of = lists if parts[0][2:] == (picture,) else {}
            with self.subTest(name=name), mock.patch.object(bake, "draw", wraps=bake.draw) as draws:
                self.bake(self.scene(*parts, **lists_of))
                found = [(call.args[1], call.kwargs.get("weight")) for call in draws.call_args_list]
                self.assertEqual([way + (f" by {weight}" if weight else "") for way, weight in found], want)

    def test_plain_gloss_becomes_roughness(self):
        skin = {"extensions": {"KHR_materials_pbrSpecularGlossiness": {"glossinessFactor": 0.9}}}
        self.assertEqual(self.only(self.maps(self.bake(self.scene((plate(0), skin)))), "roughness", "metallic"),
                         [[26], [0]])

    @shaded
    def test_the_passes_share_one_run_of_rays(self):
        adapter._load_blender()
        import bake
        seen, layouts, moved, asked = {}, [], [], []
        single, whole, covers = bake._pass, bake.draw, bake.covers

        def one(thing, way, *more):
            moved.append(layout(thing))
            rows = single(thing, way, *more)
            cycles = adapter.bpy.context.scene.cycles
            self.assertTrue(cycles.use_sample_subset)
            seen.setdefault(way, []).append((cycles.samples, cycles.sample_offset, cycles.sample_subset_length))
            return rows

        def layout(thing):
            return bake.unwrap._read(thing.data.uv_layers[bake.unwrap.LAYOUT].uv, "vector", np.float32, 2)

        def draw(thing, *more, **named):
            before = layout(thing)
            with mock.patch.object(bake, "covers", lambda flat, *more: asked.append(flat) or covers(flat, *more)):
                result = whole(thing, *more, **named)
            layouts.append((before, layout(thing)))
            return result
        skin = self.core(baseColorTexture={"index": 0})
        # with a crate on it, since a plate alone would get one pass of the shade
        path = self.scene((self.FLOOR, skin, self.ONE_SPOT), (self.CRATE, {}), **self.inside(png("red")))
        with mock.patch.object(bake, "_pass", one), mock.patch.object(bake, "draw", draw):
            self.bake(path)
        self.assertEqual(seen, {"colour": [(1, 0, 1)] * 4, "shade": [(32, 0, 8), (32, 8, 8), (32, 16, 8), (32, 24, 8)]})
        self.assertEqual(len(layouts), 2)
        for before, after in layouts:
            np.testing.assert_array_equal(before, after)
        moves = [look.move for look in bake.picture_looks(2) + bake.shade_looks(32)]
        np.testing.assert_allclose([(own - after) * 128 for own in moved],
                                   [np.tile(move, (42, 1)) for move in moves], atol=1e-4)
        # what Blender left out is asked of the first pass of each map, with the layout of that pass
        np.testing.assert_allclose(np.reshape(asked, (-1, 42, 2)), [moved[0], moved[4]], atol=1e-6)

    @shaded
    def test_a_pass_takes_the_seed_that_it_is_given(self):
        adapter._load_blender()
        import bake
        single, found = bake._pass, []

        def one(thing, way, *more):
            if way == "shade" and not found:
                found.extend(single(thing, way, *more[:3], **seed) for seed in ({}, {"seed": 0}, {"seed": 1}))
            return single(thing, way, *more)
        with mock.patch.object(bake, "_pass", one):
            self.bake(self.scene((self.FLOOR, {}), (self.CRATE, {})))
        silent, same, other = found
        np.testing.assert_array_equal(silent, same)
        self.assertGreater((silent != other).any(2).sum(), 100)         # other rays, so another grain

    @shaded
    def test_tiles_give_the_same_maps(self):
        adapter._load_blender()
        import bake
        # Slanted stripes of two sharp colours on the floor, so that a tile beside its place would show. They run on
        # from one triangle to the other: which of them gets a point on their common side is a matter of rounding.
        skin = self.core(baseColorTexture={"index": 0}, metallicRoughnessTexture={"index": 0})
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] @ [[1.5, 0.7], [-0.7, 1.5]]}
        path = self.scene((self.FLOOR, skin, spots), (self.CRATE, {}),
                          **self.inside(self.halves((255, 100, 0), (0, 200, 90))))
        # "fast" for its 128 rays. Four passes for the pictures do here, and take a quarter of the time.
        cheaper, choices = mock.patch.dict(bake.PASSES, fast=2), {"layout": "new", "gap": 16, "quality": "fast"}
        every_pass = mock.patch.object(bake, "_nothing_shades", return_value=False)     # also in a tile without shade
        with cheaper:
            result = self.bake(path, **choices)
        single, seen = bake._pass, []
        whole, texels, there = self.maps(result), self.texels(result), np.zeros((128, 128), bool)
        there[texels.row, texels.column] = True

        def one(thing, way, picture, look, *more):
            seen.append((way, picture.size[0], look, more[1]))
            return single(thing, way, picture, look, *more)
        self.assertEqual(bake.TILE, 2048)       # with 4096 a bake of that size takes three times the memory
        for tile in (64, 90):           # the second does not divide the size, so its last tiles reach past the map
            with self.subTest(tile=tile), mock.patch.object(bake, "TILE", tile), \
                    mock.patch.object(bake, "_pass", one), cheaper, every_pass:
                del seen[:]
                tiled = self.maps(self.bake(path, **choices))
                # pieces lie across both borders, and so do their margins
                self.assertGreater((there[tile - 1] & there[tile]).sum(), 8)
                self.assertGreater((there[:, tile - 1] & there[:, tile]).sum(), 8)
                for name in ("base_color", "roughness", "metallic"):
                    np.testing.assert_allclose(tiled[name], whole[name], atol=1)
                apart = tiled["occlusion"] - whole["occlusion"]
                self.assertLess(abs(apart.mean()), 1)
                self.assertLess(np.sqrt((apart ** 2).mean()), 4)        # the grain alone: 2 with 128 rays
                for way, looks in (("colour", bake.picture_looks(2)), ("values", bake.picture_looks(2)),
                                   ("shade", bake.shade_looks(128))):
                    self.assertEqual([row for row in seen if row[0] == way],
                                     [(way, tile, look, number) for number in range(4) for look in looks])

    @shaded
    def test_a_last_tile_of_one_pixel_is_drawn_like_the_others(self):
        adapter._load_blender()
        import bake
        whole, kinds = bake.draw, []

        def both(thing, way, size, looks, *more, **named):
            rows, there = whole(thing, way, size, looks, *more, **named)
            with mock.patch.object(bake, "TILE", 128):
                tiled, drawn = whole(thing, way, size, looks, *more, **named)
            np.testing.assert_array_equal(drawn, there)
            self.assertTrue(there[:128, 128].any() and there[128, :128].any())
            self.assertFalse(there[128, 128])           # and the tile in the corner has no surface at all
            if way != "shade":
                np.testing.assert_allclose(tiled.astype(int), rows, atol=1)
            kinds.append((way, rows.shape[2]))
            return rows, there
        skin = {"alphaMode": "BLEND", **self.core(baseColorTexture={"index": 0})}
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        wide, high = square * (1, 0.9), square * (0.9, 0.05) + (0, 0.95)
        path = self.scene((plate(0), skin, {"TEXCOORD_0": wide}), (plate(1), skin, {"TEXCOORD_0": high}),
                          **self.inside(self.halves((255, 100, 0, 255), (0, 200, 90, 60))))
        # a narrow tile never stops early, so the large one may not either
        with mock.patch.object(bake, "draw", both), mock.patch.object(bake, "_nothing_shades", return_value=False):
            self.assertEqual(self.bake(path, size=129)["mesh"]["props"]["layout"], "kept")
        self.assertEqual(kinds, [("colour", 4), ("shade", 3)])

    def test_a_last_tile_of_one_pixel_keeps_its_shade(self):
        adapter._load_blender()
        import bake
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        # it ends inside the last pixel, so that the first pass draws nothing beyond it
        path = self.scene((plate(0), {}, {"TEXCOORD_0": square * (0.8, 128.7 / 129) + (0.2, 0)}),
                          (plate(0.02, 3), {}, {"TEXCOORD_0": square * 0.1 + 0.05}))
        with mock.patch.object(bake, "TILE", 128):
            shade = self.maps(self.bake(path, size=129, occlusion="bake", reach=0.1))["occlusion"]
        self.assertLess(shade[120:, 120:].max(), 200)

    @shaded
    def test_a_map_of_one_tile_is_drawn_just_at_its_places(self):
        adapter._load_blender()
        import bake
        whole, single, laid = bake.draw, bake._pass, []

        def layout(thing):
            return bake.unwrap._read(thing.data.uv_layers[bake.unwrap.LAYOUT].uv, "vector", np.float32, 2)

        def one(thing, way, picture, look, *more):
            laid.append((look.move, layout(thing)))
            return single(thing, way, picture, look, *more)

        def draw(thing, *more, **named):
            before = layout(thing)
            result = whole(thing, *more, **named)
            for move, places in laid:           # to the last digit: a ray that starts a hair aside gives another shade
                np.testing.assert_array_equal(places, np.float32(before + np.divide(move, 200)))
            return result
        path = self.gltf([self.LEFT], uvs=np.random.default_rng(0).random((3, 2)))
        with mock.patch.object(bake, "_pass", one), mock.patch.object(bake, "draw", draw), \
                mock.patch.object(bake, "_nothing_shades", return_value=False):
            self.bake(path, size=200, layout="keep")            # by 200, unlike by 128, there is something to round
        self.assertEqual(len(laid), 4)

    def test_a_material_left_out_of_one_tile_is_an_error(self):
        adapter._load_blender()
        import bake
        square, single = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.4 + 0.05, bake._pass
        path = self.scene((plate(0), {}, {"TEXCOORD_0": square}),               # in the first tile
                          (plate(1), self.clear(0.5), {"TEXCOORD_0": square + 0.5}))        # in the last one
        with mock.patch.object(bake, "TILE", 64):
            with mock.patch.object(bake, "_pass", side_effect=single) as seen:
                self.assertEqual(self.bake(path)["mesh"]["props"]["layout"], "kept")        # empty tiles are no fault
            self.assertEqual({call.args[5] for call in seen.call_args_list}, {0, 3})
            for left_out in (0, 1):
                def skip(thing, *more):
                    self.assertEqual(len(thing.data.materials), 2)
                    thing.data.materials[left_out].node_tree.nodes.active.select = False
                    return single(thing, *more)
                with self.subTest(left_out=left_out), mock.patch.object(bake, "_pass", skip), \
                        self.assertRaisesRegex(RuntimeError, r"^(\d+) of \1 pixels were not drawn"):     # of this tile
                    adapter.bake_model(path, self.QUICK, tempfile.mkdtemp(dir=self.tmp))

    def test_a_surface_that_only_a_later_pass_finds_in_a_tile_is_drawn(self):
        adapter._load_blender()
        import bake
        whole, rims = bake.draw, []

        def both(*more, **named):
            rows, there = whole(*more, **named)
            with mock.patch.object(bake, "TILE", 64):
                tiled, drawn = whole(*more, **named)
            np.testing.assert_array_equal(drawn, there)
            # Each tile rounds the places anew, so a colour that the picture mixes of two may come out a step apart.
            np.testing.assert_allclose(tiled.astype(int), rows, atol=1)
            rims.append([int(there[own].sum()) for own in (np.s_[:64, 64:], np.s_[64:, :64], np.s_[64:, 64:])])
            return rows, there
        # Each ends 0.3 of a pixel beyond a border of the tiles, before the first middle there. A pass looks 0.25 aside.
        skin = self.core(baseColorTexture={"index": 0})
        for name, low, high, found in (("on the right", (20, 90), (64.3, 110), [21, 0, 0]),
                                       ("below", (20, 63.7), (40, 110), [0, 21, 0])):
            spots = (np.reshape(plate(0), (-1, 3))[:, [0, 2]] * np.subtract(high, low) + low) / 128
            path = self.scene((plate(0), skin, {"TEXCOORD_0": spots * (1, -1) + (0, 1)}),
                              **self.inside(self.halves((255, 100, 0), (0, 200, 90))))
            with self.subTest(name=name), mock.patch.object(bake, "draw", both):
                self.assertEqual(self.bake(path)["mesh"]["props"]["layout"], "kept")
                self.assertEqual(rims.pop(), found)

    @shaded
    def test_nothing_finished_is_held_while_blender_draws(self):
        adapter._load_blender()
        import bake
        draw, single, as_png, passes, maps, at_pass, at_map = bake.draw, bake._pass, adapter._as_png, [], [], [], []

        def alive(found):
            return [name for name, one in found if one() is not None]

        def one(thing, way, *more):
            at_pass.append((way, alive(passes)))
            rows = single(thing, way, *more)
            passes.append((way, weakref.ref(rows)))
            return rows

        def whole(thing, way, *more, **named):
            at_map.append((way, alive(maps)))
            rows, there = draw(thing, way, *more, **named)
            maps.extend((way, weakref.ref(one)) for one in (rows, there))
            return rows, there

        def png(rows):
            maps.append(("png", weakref.ref(rows)))
            return as_png(rows)
        picture = {"index": 0}
        skin = {"alphaMode": "BLEND", "normalTexture": picture, "emissiveTexture": picture, "emissiveFactor": [1, 1, 1],
                "pbrMetallicRoughness": {"baseColorTexture": picture, "metallicRoughnessTexture": picture}}
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.8 + 0.1}
        path = self.scene((plate(0), skin, spots), **self.inside(self.halves((255, 100, 0, 255), (0, 200, 90, 60))))
        with mock.patch.object(bake, "draw", whole), mock.patch.object(bake, "_pass", one), \
                mock.patch.object(adapter, "_as_png", png), \
                mock.patch.object(bake, "_nothing_shades", lambda *_: False):       # a mock would hold what it is given
            self.bake(path)
        # the values hold three maps, and the shade joins the first of them
        self.assertEqual(at_map, [("colour", []), ("values", []), ("shade", ["values"]), ("bumps", []), ("glow", [])])
        # the opacity is the weight of the colour that was drawn just before it
        self.assertEqual({(way, *names) for way, names in at_pass},
                         {("colour",), ("clear", "colour"), ("values",), ("shade",), ("bumps",), ("glow",)})

    @shaded
    def test_the_grain_of_two_tiles_is_not_the_same(self):
        adapter._load_blender()
        import bake
        # two floors under roofs of their own, far apart, each floor at the same place of its tile
        parts = [(np.array(plate(height)) + (4 * n, 0, 0), {}) for n in (0, 1) for height in (0, 0.2)]
        with mock.patch.object(bake, "TILE", 64):
            shade = self.maps(self.bake(self.scene(*self.apart(*parts)), reach=0.1))["occlusion"]
        one, two = shade[8:56, 8:56], shade[72:120, 8:56]
        self.assertGreater(one.std(), 5)
        self.assertGreater((one != two).mean(), 0.5)

    def test_the_moves_of_the_passes_lie_evenly_in_a_pixel(self):
        adapter._load_blender()
        import bake
        for side, steps in ((2, [-0.25, 0.25]), (4, [-0.375, -0.125, 0.125, 0.375])):
            looks = bake.picture_looks(side)
            self.assertEqual(sorted(look.move for look in looks), [(right, up) for right in steps for up in steps])
        self.assertEqual({key: side ** 2 for key, side in bake.PASSES.items()},
                         {"draft": 4, "fast": 16, "clean": 16, "finest": 16})
        looks = bake.shade_looks(64)
        self.assertEqual([look.move for look in looks], [(-0.25, -0.25), (0.25, 0.25), (0.25, -0.25), (-0.25, 0.25)])
        self.assertEqual([look.rays for look in looks], [(0, 16, 64), (16, 16, 64), (32, 16, 64), (48, 16, 64)])

    @shaded
    def test_a_surface_between_the_points_of_all_passes_is_refused(self):
        # in pixels: the middle of one is at 2.5, and the passes of draft look 0.25 beside it
        cases = {"round the middle alone": [(2.45, 2.45), (2.55, 2.45), (2.5, 2.56)],
                 "round a point of a pass alone": [(2.2, 2.2), (2.3, 2.2), (2.25, 2.31)],
                 "the point of a pass is 0.005 inside": [(2.245, 2.1), (2.245, 2.4), (2.56, 2.55)]}
        for name, spots in cases.items():
            with self.subTest(name=name):
                self.refused(self.gltf([self.LEFT], uvs=np.array(spots) / 128), "model.nothing-to-draw",
                             "large enough", layout="keep")
        for spots, tiny in (([(2.1, 2.1), (2.9, 2.4), (2.4, 2.9)], 0),          # the middle and a pass are well inside
                            ([(2.495, 2), (2.495, 3), (3.4, 2.5)], 1)):         # a pass is, but the middle only 0.005
            path = self.gltf([self.LEFT], uvs=np.array(spots) / 128)
            self.assertEqual(self.bake(path, layout="keep")["mesh"]["props"]["tiny_pieces"], tiny)

    def test_twenty_clear_layers_do_not_darken(self):
        layers = [corner for n in range(1, 21) for corner in plate(n / 25)]
        self.assertEqual(self.middle(self.shade(self.scene((plate(0), {}), (layers, self.clear(0))))), 1)

    @shaded
    def test_a_see_through_surface_does_not_shade_itself(self):
        for opacity in (0, 0.5):
            result = self.bake(self.scene((plate(0), self.clear(opacity))))
            maps = self.maps(result)
            self.assertEqual(maps["occlusion"].min(), 255)
            self.assertEqual(np.unique(maps["base_color"][:, :, 3]).tolist(), [round(opacity * 255)])

    @shaded
    def test_surfaces_in_the_same_place_do_not_black_each_other_out(self):
        back = [corners[::-1] for corners in plate(0)]
        for other in (plate(0), back):
            for near in (0.0001, 0):            # whatever the setting says
                result = self.bake(self.scene(*self.apart((plate(0), {}), (other, {}))), near=near)
                self.assertEqual(self.maps(result)["occlusion"].min(), 255)

    def test_a_part_a_hair_above_another_does_not_shade_it(self):
        # a painted line on its own strip, as on a games table: 0.00005 of the model's size above the floor
        line = plate(0.00005, 0.3)
        seen = self.shade(self.scene(*self.apart((plate(0), {}), (line, {}))))
        self.assertEqual(seen.value[seen.mesh == 0].min(), 1)
        seen = self.shade(self.scene(*self.apart((plate(0), {}), (line, {}))), near=0)      # switched off, it shades
        self.assertLess(self.middle(seen), 0.1)
        seen = self.shade(self.scene(*self.apart((plate(0), {}), (plate(0.001, 0.3), {}))))     # a real roof still does
        self.assertLess(self.middle(seen), 0.1)

    def test_two_copies_in_the_same_place_do_not_shade_each_other(self):
        # one plate, and a floor with a roof, which goes on shading its floor as a single copy does
        for part, want in ((plate(0), 1), ([*plate(0), *plate(0.2)], 0.382)):
            for near in (0.0001, 0):
                floors = []
                for count in (1, 2):
                    path = self.scene(*self.apart((part, {})), nodes=[{"mesh": 0}] * count)
                    seen = self.shade(path, near=near, quality="fast")
                    own = (seen.point[:, 1] < 0.01) & (abs(seen.point[:, [0, 2]] - 0.5) < 0.1).all(1)
                    floors.append(seen.value[own].mean())
                self.assertAlmostEqual(floors[0], want, delta=0.04)
                self.assertAlmostEqual(*floors, delta=0.01)

    def flat_side(self, start, one, two, low, high):
        """Two triangles that begin at start and go along one and two, and their places in the picture, low to high."""
        square = np.array([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)])
        return (start + square @ np.array([one, two])).reshape(2, 3, 3), low + square * np.subtract(high, low)

    def boxed(self, low, high, left, up):
        """A box, and its six sides beside each other in the quarter of the picture that begins at left and up."""
        sides = [self.flat_side((0, 0, 0), (1, 0, 0), (0, 1, 0), (left + 0.16 * (n % 3), up + 0.24 * (n // 3)),
                                (left + 0.16 * (n % 3) + 0.15, up + 0.24 * (n // 3) + 0.23))[1] for n in range(6)]
        return np.array(crate(low, high)), np.concatenate(sides)

    def turned_round(self, part, mirrored=False):
        """The same surface seen from behind, and for a mirrored half on the other side."""
        return part[0][:, ::-1] * ((-1, 1, 1) if mirrored else 1), part[1].reshape(-1, 3, 2)[:, ::-1].reshape(-1, 2)

    def stacked(self, name):
        """A part of a scene with surfaces that share a place in its layout."""
        floor = self.flat_side((-1.2, 0, -1), (0, 0, 2), (2.4, 0, 0), (0.51, 0.51), (0.99, 0.99))
        half = [self.boxed((0.05, 0, -0.3), (0.35, 1, 0.3), 0.01, 0.01),
                self.boxed((0.35, 0.55, -0.1), (0.8, 0.75, 0.1), 0.51, 0.01),
                self.boxed((0.05, 1, -0.2), (0.25, 1.3, 0.2), 0.01, 0.51)]
        figure = half + [self.turned_round(part, mirrored=True) for part in half] + [floor]
        wall = self.flat_side((0.85, 0, -0.6), (0, 1.4, 0), (0, 0, 1.2), (0, 0.495), (0.001, 0.505))
        cup = [self.boxed((-0.4, 0, -0.4), (0.4, 1, 0.4), 0.01, 0.01), floor,
               self.turned_round(self.boxed((-0.36, 0.04, -0.36), (0.36, 1.001, 0.36), 0.01, 0.01))]
        shapes = {"mirrored halves": figure, "the same beside a wall": figure + [wall], "a cup": cup,
                  "equal bolts": [floor] + [self.boxed((x, 0, 0), (x + 0.12, 0.1, 0.12), 0.01, 0.01)
                                            for x in (-0.9, -0.5, -0.1, 0.3, 0.7)],
                  "two dark halves": [self.flat_side((x, y, -0.5), one, two, (low, 0.01), (low + 0.48, 0.49))
                                      for x in (0, -1.2) for y, one, two, low in (
                                          (0, (0, 0, 1), (1, 0, 0), 0.01), (0.03, (1, 0, 0), (0, 0, 1), 0.51))]}
        triangles, spots = zip(*shapes[name])
        return np.concatenate(triangles), {}, {"TEXCOORD_0": np.concatenate(spots)}

    def finer(self, triangles, skin, lists):
        """The same surface with each triangle cut into 64."""
        rows = np.dstack((triangles, lists["TEXCOORD_0"].reshape(-1, 3, 2)))
        for _ in range(3):
            a, b, c = rows.transpose(1, 0, 2)
            d, e, f = (a + b) / 2, (b + c) / 2, (c + a) / 2
            rows = np.concatenate([np.stack(part, 1) for part in ((a, d, f), (d, b, e), (f, e, c), (d, e, f))])
        return rows[:, :, :3], skin, {"TEXCOORD_0": rows[:, :, 3:].reshape(-1, 2)}

    @shaded
    def test_auto_asks_whether_stacked_surfaces_are_shaded_alike(self):
        adapter._load_blender()
        import bake
        import glb
        import unwrap

        def borrowed(part):
            model = glb.Model(self.scene(part))
            shape = unwrap.Shape(model.parts)
            flat = bake.own_layout(model, shape, 256, keep=True)[0]
            adapter.bpy.ops.wm.read_factory_settings(use_empty=True)
            thing, order, meshes, _ = bake.stage(model, shape.whole, flat)
            bake.dress(meshes, order, model, shape.whole, self.tmp, 0.0001, 0.1, bake.stays(model, []))
            group, parts = bake.layers(bake.sheets(shape, flat), flat, 256)
            return bake.borrowed(thing, group, len(parts), ("values",))
        for name, low, high in (("mirrored halves", 0, 0.01), ("equal bolts", 0, 0.01), ("two dark halves", 0, 0.01),
                                ("the same beside a wall", 0.03, 0.07), ("a cup", 0.1, 0.2)):
            with self.subTest(name=name):
                share, faint = borrowed(self.stacked(name))
                self.assertTrue(low <= share < high, share)
                self.assertEqual(faint <= bake.MOST_FAINT, high == 0.01, faint)
                if name in ("mirrored halves", "a cup"):        # how finely it is cut may not matter
                    finer = borrowed(self.finer(*self.stacked(name)))
                    self.assertAlmostEqual(finer[0], share, delta=0.005)
                    self.assertEqual(finer[1] <= bake.MOST_FAINT, high == 0.01, finer)

    @shaded
    def test_a_wall_of_other_shades_gets_a_layout_of_its_own(self):
        adapter._load_blender()
        import bake as source
        import glb
        import unwrap
        triangles, _, lists = self.stacked("a cup")
        skin = {"normalTexture": {"index": 0}, **self.core(baseColorTexture={"index": 0})}
        painted = self.scene((triangles, skin, lists), **self.inside(png("red", (180, 180))))
        result = self.bake(painted, reach=0.1, gap=8)
        props = result["mesh"]["props"]
        share = re.fullmatch(r"(1\d\.\d)% of the surface would get the shade of other places", props["reason"])
        self.assertTrue(share, props)
        self.assertEqual((props["layout"], props["shared_pixels"]), ("new", 0))
        self.assertNotIn("borrowed_shade", props)
        replaced, *lost = props["warnings"]
        self.assertEqual(replaced, f"the model's own layout was replaced: {share[0]}; the layout keep or the occlusion "
                                   "keep keeps more detail")
        # The notes go by the new places. On the old ones it would be 180 pixels on 128, too little to be told.
        model = glb.Model(result["mesh"]["path"])
        before, after = (unwrap._areas(np.reshape(spots, (-1, 3, 2))).sum() * size ** 2 for spots, size in (
            (lists["TEXCOORD_0"], 180), ([model.spots(part, {})[part.corners] for part in model.parts], 128)))
        self.assertEqual(re.findall(r"gets about (\S+) times fewer pixels", " ".join(lost)), [f"{before / after:.1f}"])
        # from here on all is as if a new one had been asked for: the places, the shade, the bumps and the file
        asked = self.bake(painted, reach=0.1, gap=8, layout="new")
        for name in ("mesh", "maps"):
            with open(result[name]["path"], "rb") as one, open(asked[name]["path"], "rb") as other:
                self.assertEqual(one.read(), other.read())

        def bake(name, **settings):
            return self.bake(self.scene(self.stacked(name)), reach=0.1, **settings)["mesh"]["props"]
        alike, kept = bake("mirrored halves"), bake("a cup", layout="keep")
        for props in (alike, kept):
            self.assertEqual(props["layout"], "kept")
            self.assertGreater(props["shared_pixels"], 1000)
        self.assertLess(alike["borrowed_shade"], 0.01)
        self.assertNotIn("warnings", alike)
        self.assertEqual(f"{kept['borrowed_shade']:.1%}", share[1] + "%")
        self.assertEqual(kept["warnings"], [
            f"{share[1]}% of the surface shares its place with surfaces that are shaded otherwise, so it shows an "
            "average; choose the layout auto or new"])
        # nobody asks where no shade is baked, and where hardly anything is shared
        for occlusion, much in (("none", True), ("bake", False)):
            with self.subTest(occlusion=occlusion), mock.patch.object(source, "stacked", return_value=much):
                props = bake("a cup", occlusion=occlusion)
                self.assertEqual((props["layout"], "borrowed_shade" in props), ("kept", False))
        # the limit is asked of the share as it was measured, and only the reply shows it rounded
        for off, layout in ((0.0196, "kept"), (0.02, "kept"), (0.0204, "new"), (0.0206, "new")):
            with self.subTest(off=off), mock.patch.object(source, "borrowed", return_value=(off, 1)):
                props = bake("a cup")
                self.assertEqual((props["layout"], props.get("borrowed_shade", 0.02), len(props.get("warnings", []))),
                                 (layout, 0.02, layout == "new"))
        # a file that only a new layout would refuse keeps its own
        broken = {"extensions": {"ACME_look": {"shadeTexture": {"index": 0, "texCoord": "uv1"}}}}
        path = self.scene((triangles, broken, lists), extensionsUsed=["ACME_look"], **self.inside(png("white")))
        props = self.bake(path, reach=0.1)["mesh"]["props"]
        self.assertEqual((props["layout"], f"{props['borrowed_shade']:.1%}"), ("kept", share[1] + "%"))
        self.assertRegex(props["warnings"][0], "so it shows an average; no new layout could be made, since a picture "
                                               "of this model has a broken texCoord, .*; ")

    @shaded
    def test_surfaces_that_are_shaded_alike_are_drawn_in_one_look(self):
        adapter._load_blender()
        import bake
        single, looks = bake._pass, []

        def one(thing, way, picture, look, *more):
            if picture.size[0] == 128:
                looks.append(look.layer)
            self.assertEqual(way, "shade")          # nothing else is drawn for the question where all is plain
            return single(thing, way, picture, look, *more)
        path = self.scene(self.stacked("mirrored halves"))
        with mock.patch.object(bake, "_pass", one):
            self.bake(self.scene(self.stacked("equal bolts"), name="bolts.gltf"), reach=0.1)
            self.assertEqual(looks, [0] * 4)
            del looks[:]
            result = self.bake(path, reach=0.1)
            self.assertEqual(looks, [0] * 4)
            self.assertEqual(result["mesh"]["props"]["borrowed_shade"], 0)
            with mock.patch.object(bake, "stacked", return_value=False):
                plain = self.maps(self.bake(path, reach=0.1))
            for name, rows in self.maps(result).items():
                np.testing.assert_array_equal(rows, plain[name])
            for faint, want in ((0.005, 1), (0.0051, 2)):          # up to half a percent that nobody sees
                del looks[:]
                with self.subTest(faint=faint), mock.patch.object(bake, "borrowed", return_value=(0, faint)):
                    self.bake(path, reach=0.1)
                    self.assertEqual(len(set(looks)), want)

    def plates(self, count, roof, low, side, size, large, step=0):
        """Equal plates on one place of the layout, of which only the last has a roof at this height, and a large one.

        low and side say where they lie in a map of size pixels, and large is the side of the large one. Each lies step
        pixels further to the right than the one before."""
        square = np.reshape(plate(0), (-1, 3))[:, [0, 2]]
        spots = [square * side + low + (step * n, 0) for n in range(count)]
        spots += [square * 8 + size - 10, square * large + (2, size - 2 - large)]
        places = [np.add(plate(0), (4 * n, 0, 0)) for n in range(count)]
        places += [np.add(plate(roof, 3), (4 * count - 4, 0, 0)), np.add(plate(0, 20), (0, 0, 40))]
        return self.scene((np.concatenate(places), {}, {"TEXCOORD_0": np.concatenate(spots) / size}))

    def test_one_dark_plate_does_not_darken_all_on_its_place(self):
        # One look shows the plate that is last in the file, here the only dark one. The others lie near the average,
        # and of those that are left out of the question nothing is known. So each has to get a look of its own.
        for name, (reach, *layout), least in (
                ("near the average", (0.02, 10, 0.4, 100, 4, 128, 80), 235),
                ("not among the 32 that are asked", (0.02, 73, 0.1, 8, 40, 128, 30), 250),
                ("smaller than a pixel of the question", (0.02, 8, 0.4, 400.6, 1.8, 512, 15), 235),
                ("strips that hide each other in it", (0.02, 8, 0.4, (400.2, 400), (0.9, 40), 512, 15), 235),
                # only the map has points on these two, and each has pixels of its own there
                ("strips between the points it asks", (0.02, 2, 0.1, (400, 401.6), (40, 1.7), 512, 15, 4), 120)):
            with self.subTest(name=name):
                _, _, low, side, size, *_ = layout
                result = self.bake(self.plates(*layout), occlusion="bake", reach=reach, size=size)
                x, y = (np.broadcast_to(low, 2) + np.broadcast_to(side, 2) / 2).astype(int)
                self.assertEqual(result["mesh"]["props"]["layout"], "kept")
                self.assertGreater(self.maps(result)["occlusion"][y, x], least)

    def test_an_occlusion_of_the_model_that_is_darker_needs_no_new_layout(self):
        # an open floor and a dark one on one place, which the file shades itself: black, and not at all
        for colour, layout in (("black", "kept"), ("white", "new")):
            with self.subTest(colour=colour):
                skin = {"occlusionTexture": {"index": 0}}
                path = self.scene(*self.floors("dark", "roof", "open", skin=skin), **self.inside(png(colour)))
                props = self.bake(path, occlusion="bake")["mesh"]["props"]
                self.assertEqual((props["layout"], props.get("borrowed_shade", "none")),
                                 (layout, 0 if layout == "kept" else "none"))

    @shaded
    def test_a_clean_layout_is_not_asked_about_its_shade(self):
        adapter._load_blender()
        import bake
        with mock.patch.object(bake, "stacked", side_effect=AssertionError), \
                mock.patch.object(bake, "layers", side_effect=AssertionError):
            path = self.scene(*self.apart((plate(0), {})))
            self.assertNotIn("borrowed_shade", self.bake(path)["mesh"]["props"])
            with mock.patch.object(bake, "shared_pixels", return_value=9):      # and a new one is not made twice
                self.assertNotIn("borrowed_shade", self.bake(path, layout="new")["mesh"]["props"])
        # What counts is the surface: a pixel under 16 plates counts 16 times, which is 2% of 800.
        for single, want in ((784, True), (785, False)):
            times = np.repeat([16, 1, 0], [1, single, 500])
            with self.subTest(single=single), mock.patch.object(bake, "around", return_value=times) as asked:
                self.assertEqual(bake.stacked("flat", 128), want)
                asked.assert_called_once_with("flat", 128, bake.BESIDE)

    @shaded
    def test_without_room_for_a_new_layout_the_old_one_is_kept(self):
        adapter._load_blender()
        import unwrap
        path, real = self.scene(self.stacked("a cup")), unwrap.lay_out

        def no_room(*asked):
            return real(*asked)[0], None, 9, 1
        want = self.bake(path, layout="keep", reach=0.1)
        with mock.patch.object(unwrap, "lay_out", no_room):
            result = self.bake(path, reach=0.1)
            self.refused(path, "model.too-many-pieces", layout="new")
        props = result["mesh"]["props"]
        self.assertEqual((props["layout"], props["borrowed_shade"]),
                         ("kept", want["mesh"]["props"]["borrowed_shade"]))
        self.assertRegex(props["warnings"][0], "no new layout could be made, since this model falls into too many "
                                               "pieces for maps of this size; choose a larger size$")
        for name, rows in self.maps(result).items():        # and the attempt left nothing that casts a shade
            np.testing.assert_array_equal(rows, self.maps(want)[name])

    def floors(self, *names, skin=None):
        """Parts of a scene: a floor under a roof and one under the open sky, on the same place of the layout."""
        spots, skin = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.45 + 0.02, skin or {}
        parts = {"dark": (plate(0), skin, {"TEXCOORD_0": spots}), "open": (plate(0, 1, 4), skin, {"TEXCOORD_0": spots}),
                 "roof": (plate(0.2), skin, {"TEXCOORD_0": spots + (0.5, 0)}),
                 "line": ([((0, 0, 0), (1, 0, 0), (0.5, 0, 1e-7))], skin, {"TEXCOORD_0": spots[:3] + (0, 0.5)})}
        return [parts[name] for name in names]

    def test_stacked_surfaces_show_the_average_of_their_shades(self):
        adapter._load_blender()
        import bake
        single, looks = bake._pass, []

        def one(thing, way, picture, look, *more):
            looks.append(look)
            return single(thing, way, picture, look, *more)
        # alone the two have 0.178 and 1. A line in space is not drawn, and so in no group.
        for names, dark, tile in ((("dark", "roof", "open"), 0, 2048), (("line", "open", "roof", "dark"), 3, 64)):
            with self.subTest(names=names), mock.patch.object(bake, "TILE", tile), \
                    mock.patch.object(bake, "layers", wraps=bake.layers) as asked:
                seen = self.shade(self.scene(*self.floors(*names)), layout="keep", quality="fast")
                self.assertAlmostEqual(self.middle(seen, dark), 0.589, delta=0.012)
                # first for the question, and then not above the size of one tile
                self.assertEqual([call.args[2] for call in asked.call_args_list], [256, min(tile, 128)])
        with mock.patch.object(bake, "_pass", one), mock.patch.object(bake, "borrowed", return_value=(0, 1)):
            seen = self.shade(self.scene(*self.floors("open", "open")), layout="keep", quality="fast")
        self.assertEqual((seen.value.min(), [look.layer for look in looks]), (1, [0, 1]))

    @shaded
    def test_a_material_left_out_under_another_is_an_error(self):
        adapter._load_blender()
        import bake
        single, spots = bake._pass, {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.5 + 0.1}
        path = self.scene((plate(0), {}, spots), (plate(1), self.clear(0.5), spots))
        for left_out in (0, 1):
            def skip(thing, *more):
                self.assertEqual(len(thing.data.materials), 2)
                thing.data.materials[left_out].node_tree.nodes.active.select = False
                return single(thing, *more)
            with self.subTest(left_out=left_out), mock.patch.object(bake, "_pass", skip), \
                    mock.patch.object(bake, "borrowed", return_value=(0, 1)), \
                    self.assertRaisesRegex(RuntimeError, r"^(\d+) of \1 pixels were not drawn"):
                adapter.bake_model(path, {**self.QUICK, "layout": "keep"}, tempfile.mkdtemp(dir=self.tmp))

    def test_layers_share_out_the_rays(self):
        adapter._load_blender()
        import bake
        import unwrap

        def layers(*sheets, points=None, most=1):
            """The group of each sheet, and the parts of the rays of each group."""
            flat = np.concatenate(sheets)
            heights = np.repeat(np.arange(len(sheets)), [3 * len(sheet) for sheet in sheets])
            points = np.c_[flat.reshape(-1, 2), heights] if points is None else points
            part = SimpleNamespace(place=np.eye(4), points=points, corners=np.arange(len(points)).reshape(-1, 3))
            group, parts = bake.layers(bake.sheets(unwrap.Shape([part]), flat), flat, 128)
            for number in range(len(parts)):        # none is empty, and on no pixel does one have two surfaces
                self.assertIn(bake.covers(flat[group == number], 128).max(), (1, most if number == 32 else 1))
            groups = [set(own) for own in np.split(group.tolist(), np.cumsum([len(sheet) for sheet in sheets])[:-1])]
            self.assertEqual({len(own) for own in groups}, {1})
            return [int(*own) for own in groups], parts
        # up to 60.4, so that the last row of pixels is used by all, but not enough to be shared: nobody has it alone
        square, wide = self.cells(1, 10, 60.4), self.cells(1, 10, 110.4)
        for count in range(1, 18):
            with self.subTest(count=count):
                of = 1 if count < 4 else 2 if count < 8 else 4 if count < 16 else 8
                groups, parts = layers(*[square] * count)
                self.assertEqual((sorted(groups), parts), (list(range(count)), [(k % of, of) for k in range(count)]))
        # one that also lies alone somewhere gets all rays
        groups, parts = layers(wide, *[square] * 3)
        self.assertEqual((sorted(groups), [parts[group][1] for group in groups]), ([0, 1, 2, 3], [1, 2, 2, 2]))
        # a thousand screws may not take a thousand looks: 32 are drawn, here and there in the file, not the first ones
        groups = layers(*[square] * 40)[0]
        self.assertEqual(sorted(groups), [-1] * 8 + list(range(32)))
        late = [number for number, group in enumerate(groups) if group < 0]
        self.assertTrue(late[0] < 32 and late != list(range(8)), late)
        self.assertEqual(groups, layers(*[square] * 40)[0])         # the same ones each time
        # but whoever has a pixel that nobody has drawn comes last, be it for itself or with another
        for count in (1, 2):
            sheets = [wide if number in late[:count] else square for number in range(40)]
            groups, parts = layers(*sheets, most=count)
            self.assertEqual([number for number, group in enumerate(groups) if group < 0], late[count:])
            self.assertEqual({groups[number] for number in late[:count]}, {32})
            self.assertEqual(parts[32], (0, 1))
        # a row of strips, each a little over the next one, does not make each of them wait for the one before
        strips = [square * (6 / 50.4, 1) + (n * 3 / 128, 0) for n in range(36)]
        self.assertLess(len(layers(*strips)[1]), 9)
        # one that overlaps by less than half a pixel shares nothing, and one without any pixel needs no look of its own
        for other in (self.cells(1, 60, 100), self.cells(1, 20.6, 20.9)):
            self.assertEqual(layers(square, other), ([0, 0], [(0, 1)]))
        # two sheets in triangles smaller than a pixel, and one that is folded along a line
        groups, parts = layers(*[self.cells(40, 40, 64)] * 2)
        self.assertEqual((sorted(groups), parts), ([0, 1], [(0, 1)] * 2))
        folded = np.c_[np.concatenate((square, square)).reshape(-1, 2) - 10 / 128, np.zeros(12)]
        folded[6:, 0] *= -1
        groups, parts = layers(square, square, points=folded)
        self.assertEqual((sorted(groups), parts), ([0, 1], [(0, 1)] * 2))

    def test_upright_strips_are_cut_as_fast_as_lying_ones(self):
        adapter._load_blender()
        import bake
        import unwrap
        rows, cover = [], unwrap._cover
        lying = np.concatenate([self.cells(1, 10, 20) * (11, 0.01) + (-0.8, 0.007 * n) for n in range(50)])

        def counted(spots):
            rows.append(np.ptp(spots[:, :, 1], 1).sum())
            return cover(spots)
        for flat in (lying, lying[:, :, ::-1]):
            part = SimpleNamespace(place=np.eye(4), points=np.insert(flat.reshape(-1, 2), 2, 0, 1),
                                   corners=np.arange(3 * len(flat)).reshape(-1, 3))
            with mock.patch.object(unwrap, "_cover", counted):
                self.assertEqual(len(set(bake.sheets(unwrap.Shape([part]), flat).tolist())), 50)
        self.assertAlmostEqual(rows[0], rows[1], delta=1)

    def test_every_layer_gets_a_part_of_each_pass(self):
        adapter._load_blender()
        import bake
        moves = [look.move for look in bake.shade_looks(8)]
        parts = [(k % 8, 8) for k in range(16)]
        looks = bake.shade_looks(64, parts)
        # the first pass of all layers, then the second: so the first ones tell whether anything shades
        self.assertEqual([(look.move, look.layer) for look in looks], [(move, k) for move in moves for k in range(16)])
        for n in range(4):          # eight layers together shoot what one would shoot alone
            shot = [ray for look in looks[16 * n:16 * n + 8] for ray in range(look.rays[0], sum(look.rays[:2]))]
            self.assertEqual(shot, list(range(16 * n, 16 * n + 16)))
            self.assertEqual([look.rays for look in looks[16 * n + 8:16 * n + 16]],
                             [look.rays for look in looks[16 * n:16 * n + 8]])
        few = bake.shade_looks(8, parts)        # never less than one
        self.assertEqual([look.rays for look in few], [(2 * n + k % 2, 1, 8) for n in range(4) for k in range(16)])
        nothing = np.ones((128, 128, 3), np.uint8), np.ones((128, 128), bool)
        for of, want in ((4, bake._nothing_shades), (8, None)):         # one with 4 rays in a pass could miss its shade
            with self.subTest(of=of), mock.patch.object(bake, "draw", return_value=nothing) as draw:
                bake._occlusion(None, 128, 1, nothing[0][:, :, 0], 128, None, [(0, 1), (0, of)])
                self.assertIs(draw.call_args.kwargs["stop"], want)

    def test_the_borrowed_share_is_that_of_all_layers_together(self):
        adapter._load_blender()
        import bake

        def drawn(row, there):
            return np.repeat(np.uint8([row])[:, :, None], 3, 2), np.array([there])
        # The two are 50, 52, 24 and 26 apart, so half of that from their average. In the last pixel there is only the
        # second, and the third layer is not there at all.
        one, two = ([100] * 4 + [0], [True] * 4 + [False]), ([150, 152, 124, 126, 90], [True] * 5)
        none = [0] * 5, [False] * 5
        with mock.patch.object(bake, "draw", side_effect=[drawn(*layer) for layer in (one, two, none)]) as draw:
            self.assertEqual(bake.borrowed("thing", "group", 3, ["values"]), [2 / 9, 6 / 9])
        for number, call in enumerate(draw.call_args_list):
            self.assertEqual((*call.args[:3], call.args[4], call.kwargs), ("thing", "shade", 256, "DIFFUSE",
                                                                           {"group": "group"}))
            self.assertEqual([(look.layer, look.rays) for look in call.args[3]],
                             [(number, (8 * n, 8, 32)) for n in range(4)])
        # where the model has an occlusion of its own, the darker of the two counts
        own = drawn([110, 110, 255, 255, 110], [True] * 5)
        with mock.patch.object(bake, "draw", side_effect=[drawn(*one), drawn(*two), own, own]) as draw:
            self.assertEqual(bake.borrowed("thing", "group", 2, []), [0, 2 / 9])
        for number, call in enumerate(draw.call_args_list[2:]):
            self.assertEqual((*call.args[:3], call.kwargs), ("thing", "values", 256, {"group": "group"}))
            self.assertEqual([(look.layer, look.move) for look in call.args[3]],
                             [(number, (right, up)) for up in (-0.25, 0.25) for right in (-0.25, 0.25)])

    def test_one_odd_surface_among_many_counts_for_all_on_its_place(self):
        adapter._load_blender()
        import bake
        # nine of 200 and one of 100: the average is 190, and only the odd one is far from it
        layers = [(np.full((1, 1, 3), value, np.uint8), np.full((1, 1), True)) for value in [200] * 9 + [100]]
        with mock.patch.object(bake, "draw", side_effect=layers):
            self.assertEqual(bake.borrowed("thing", "group", 10, ["values"]), [0.1, 1])

    def test_what_the_question_leaves_out_speaks_against_one_look(self):
        adapter._load_blender()
        import bake
        large, tiny = self.cells(1, 10, 110), self.cells(1, 0.3, 0.9) + (0.05 / 128, 0)

        def unasked(*others, group=None):
            piece = np.arange(1 + len(others)).repeat(2)
            group = piece * 0 if group is None else np.repeat(group, 2)
            return bake.unasked(piece, group, np.concatenate((large, *others)), 128)
        # beside each other, each with 0.36 pixels and on a middle, but on no point that is asked; 0.5% are 50.3 pixels
        places = [tiny + np.divide((111 + 2 * (n % 8), 2 * (n // 8)), 128) for n in range(140)]
        self.assertFalse(unasked(*places[:139]))
        self.assertTrue(unasked(*places))
        self.assertFalse(unasked(large, group=[0, 1]))
        self.assertTrue(unasked(large))         # in one group each hides the other
        small = self.cells(1, 112, 117.5)       # 0.3% of the surface
        self.assertFalse(unasked(small))
        self.assertTrue(unasked(small, small))
        self.assertTrue(unasked(small, group=[0, -1]))          # one without a group is always too much

    def test_a_part_that_moves_does_not_shade_the_others(self):
        path = self.scene(*self.apart((self.FLOOR, {}), (self.CRATE, {})))
        up = [[0, 0, 0], [0, 1, 0]]

        def floor(path):
            seen = self.shade(path, reach=0.1)
            return seen.value[seen.mesh == 0]
        self.assertLess(floor(path).min(), 0.6)         # the foot of the crate
        # the last list is of a kind that is not known here, which may not stop the bake
        for more in ({}, {"pointer": True}, {"componentType": 5130}):
            with self.subTest(more=more):
                seen = floor(self.moving(path, (1, "translation", up, more)))
                self.assertGreater(seen.mean(), 0.999)
                self.assertGreater(seen.min(), 0.99)

    @shaded
    def test_what_moves_together_or_not_at_all_shades_as_before(self):
        parts, still = self.apart((self.FLOOR, {}), (self.CRATE, {})), [0, 0, 0]
        path = self.scene(*parts)
        want = self.maps(self.bake(path))
        below = self.scene(*parts, name="below.gltf", nodes=[{"mesh": 0}, {"mesh": 1}, {"children": [0, 1]}],
                           scenes=[{"nodes": [2]}])
        for name, moved in (("a movement of nothing", self.moving(path, (1, "translation", [still, still]))),
                            ("both together", self.moving(below, (2, "translation", [still, [0, 1, 0]])))):
            maps = self.maps(self.bake(moved))
            self.assertEqual(sorted(maps), sorted(want))
            for kind in want:
                with self.subTest(name=name, map=kind):
                    np.testing.assert_array_equal(maps[kind], want[kind])

    @shaded
    def test_a_mesh_in_two_groups_is_shaded_in_that_of_its_first_copy(self):
        adapter._load_blender()
        import bake
        import glb
        up = [[0, 0, 0], [0, 1, 0]]
        for count, moves, want in ((2, [1], (2, {0})), (2, [], (1, set())), (9, range(9), (9, {0}))):
            nodes = [{"mesh": 0, "translation": [0, 0.2 * n, 0]} for n in range(count)]
            path = self.scene(*self.apart((plate(0), {})), nodes=nodes)
            path = self.moving(path, *((node, "scale", np.add(up, 1)) for node in moves))
            with self.subTest(count=count, moves=list(moves)):
                self.assertEqual(bake.moving_groups(glb.Model(path)), want)
                darkest = self.maps(self.bake(path))["occlusion"].min()
                self.assertEqual(darkest == 255, bool(moves), darkest)

    def test_a_mesh_on_bones_stands_behind_all_groups(self):
        adapter._load_blender()
        import bake
        import glb
        bones = {"JOINTS_0": [(0, 0, 0, 0)] * 6, "WEIGHTS_0": [(1, 0, 0, 0)] * 6}
        parts = self.apart((self.FLOOR, {}), (self.CRATE, {}), (plate(0), {}, bones))
        path = self.scene(*parts, nodes=[{"mesh": 0}, {"mesh": 1}, {"mesh": 2, "skin": 0}], skins=[{"joints": [0]}])
        seen = self.shade(self.moving(path, (1, "translation", [[0, 0, 0], [0, 1, 0]])))
        self.assertEqual(seen.value[seen.mesh == 2].min(), 1)       # the crate would stand in its middle
        alone = glb.Model(self.scene((plate(0), {}, bones), nodes=[{"mesh": 0, "skin": 0}], skins=[{"joints": [0]}]))
        [(_, place, _)] = bake._arrange(alone, np.ones(2, bool), np.array(plate(0)))
        np.testing.assert_array_equal(place[:3, 3], [0, 0, 3])      # the first spot is for what is shown together

    def test_only_what_shades_is_counted_as_a_group(self):
        adapter._load_blender()
        import bake
        import glb
        nodes = [{"mesh": 0}, {"mesh": 0, "skin": 0}, {"mesh": 0, "scale": [1, 0, 1]}, {"mesh": 1}, {"mesh": 0}]
        path = self.scene((self.LEFT, None), (self.LEFT, None), nodes=nodes, skins=[{"joints": [0]}],
                          scenes=[{"nodes": [0, 1, 2, 3]}, {"nodes": [4]}])
        path = self.moving(path, *((node, "translation", [[0, 0, 0], [0, 1, 0]]) for node in range(1, 5)))
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model["meshes"][1]["primitives"][0]["mode"] = 1         # lines
        self.assertEqual(bake.moving_groups(glb.Model(self.save("lines.gltf", json.dumps(model)))), (1, set()))

    def test_a_picture_that_is_too_large_is_named_before_it_is_opened(self):
        adapter._load_blender()
        import bake
        picture = png("red", (20, 20))
        lists = self.inside(picture)
        lists["images"][0]["name"] = "wood"
        self.save("wood.png", picture)
        self.save("wood.mtl", "newmtl a\nKd 1 1 1\nmap_Kd wood.png\n")
        text = "mtllib wood.mtl\nusemtl a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"
        skin = self.core(metallicRoughnessTexture={"index": 0})
        for path in (self.save("wood.obj", text), self.scene((plate(0), skin, self.ONE_SPOT), **lists)):
            # Two places open pictures: _check_pictures those that an OBJ names, and dress those that the bake draws.
            # Neither may be reached.
            opens = AssertionError("opened first")
            with (mock.patch.object(bake, "MOST_PICTURE", 399), mock.patch.object(bake, "dress", side_effect=opens),
                  mock.patch.object(adapter, "_check_pictures", side_effect=opens)):
                self.refused(path, "picture.too-large", "wood.* 20 by 20")
            self.bake(path)         # 400 pixels are fine under the real limit

    def test_only_the_pictures_that_a_bake_opens_are_measured(self):
        adapter._load_blender()
        import bake
        import glb
        old = "KHR_materials_pbrSpecularGlossiness"
        one = {"index": 0}

        def check(skin, lists=self.ONE_SPOT, picture=png("red", (20, 20))):
            bake.check_pictures(glb.Model(self.scene((plate(0), skin, lists), **self.inside(picture))))

        opened = (self.core(baseColorTexture=one), self.core(metallicRoughnessTexture=one), {"occlusionTexture": one},
                  *({"extensions": {old: {name: one}}} for name in ("diffuseTexture", "specularGlossinessTexture")))
        with mock.patch.object(bake, "MOST_PICTURE", 399):
            for skin in opened:
                with self.subTest(skin=skin):
                    with self.assertRaisesRegex(glb.Unreadable, "^picture 1 .* 20 by 20") as told:
                        check(skin)
                    self.assertEqual((told.exception.code, told.exception.fix),
                                     ("picture.too-large", "make this picture smaller first"))
            check({"normalTexture": one})                   # a bump picture is passed on as it is
            check(self.core(baseColorTexture={"index": None}))      # a null is no picture
            check(opened[0], {})                            # without its layout a picture is not drawn
            with self.assertRaisesRegex(glb.Unreadable, "^the size of picture 1 could not be read"):
                check(opened[0], picture=b"not a picture")

    def looks(self, materials, *parts, moves=(), **more):
        """A model of parts by the numbers of their looks, the shown one first, and of movements by their pointers."""
        import glb
        plates = [(plate(n), {}, self.ONE_SPOT) for n in range(len(parts))]
        with open(self.scene(*plates, **more), encoding="utf-8") as f:
            model = json.load(f)
        model["materials"] = materials
        for mesh, (shown, *others) in zip(model["meshes"], parts):
            choices = [{"material": number, "variants": [n]} for n, number in enumerate(others)]
            mesh["primitives"][0].update({"extensions": {glb.VARIANTS: {"mappings": choices}}} if others else {})
            mesh["primitives"][0]["material"] = shown
            if shown is None:
                del mesh["primitives"][0]["material"]
        targets = [{"node": 0, "path": "translation"}, *map(self._pointer, moves)]
        model["animations"] = [{"channels": [{"target": target}]} for target in targets]
        return glb.Model(self.save("looks.gltf", json.dumps(model)))

    def test_a_material_says_why_its_bumps_stay(self):
        adapter._load_blender()
        import bake
        one, coat, brushed = {"index": 0}, "KHR_materials_clearcoat", "KHR_materials_anisotropy"
        bumps, shut, two = {"normalTexture": one}, {"normalTexture": {"index": 1}}, self.inside(png("red"))
        two["images"].append({"uri": "data:image/png;base64,AAAA"})
        two["textures"].append({"source": 1})

        def why(*all, **more):
            model = self.looks(*all, **two, **more)
            return bake.stays(model, bake.check_pictures(model))[0]
        coated = {"extensions": {coat: {"clearcoatNormalTexture": one}}}
        metal = {"extensions": {brushed: {"anisotropyStrength": 0.5}}}
        reasons = ["a clear coat of it has bumps of its own", "it is brushed metal, which follows the old directions",
                   "another look of it has bumps", "its bump picture cannot be read here",
                   "a movement or a click changes its bumps"]
        self.assertEqual(why([{**bumps, **coated}, {**bumps, **metal}, bumps, shut, bumps, bumps],
                             (0,), (1,), (2, 5), (3,), (4,), (5,), moves=["/materials/4/normalTexture/scale"]),
                         dict(enumerate(reasons)))
        # fresh directions would spoil the bumps of a clear coat, of brushed metal and of another look also where the
        # shown look has none of its own, and one of the parts of a material is enough
        self.assertEqual(why([coated, metal, {}, bumps, {}], (0,), (1,), (2, 4, 3), (2,), (4, 0), (None, 1)),
                         {0: reasons[0], 1: reasons[1], 2: reasons[2], 4: reasons[0], None: reasons[1]})
        # the first reason of the list counts, whichever part gives it
        self.assertEqual(why([shut, bumps, metal], (0,), (0, 1), (0, 2)), {0: reasons[1]})
        # a null is no picture and no metal, a look is not another look of itself, and no bumps cannot move
        nulls = {"normalTexture": {"index": None},
                 "extensions": {coat: {"clearcoatNormalTexture": {"index": None}}, brushed: None}}
        self.assertEqual(why([nulls, bumps, {"extensions": {coat: None}}], (0, 2), (1, 1), (2, 0),
                             moves=["/materials/0/normalTexture/scale", "/materials/1/emissiveFactor",
                                    "/materials/10/normalTexture/scale", "/nodes/0/translation"]), {})

    def test_a_picture_of_bumps_or_glow_that_cannot_be_opened_refuses_nothing(self):
        adapter._load_blender()
        import bake
        import glb
        import bpy
        picture, held, one = png("red", (20, 20)), bake.MOST_PICTURE, {"index": 0}
        sound, broken = self.inside(picture), self.inside(b"not a picture")
        wrong = picture[:45] + bytes([picture[45] ^ 255]) + picture[46:]
        packed = {"textures": [{"extensions": {"KHR_texture_basisu": {"source": 0}}}],
                  "extensionsUsed": ["KHR_texture_basisu"]}
        reasons = [{0: f"its {name} picture cannot be read here"} for name in ("bump", "glow")]
        for name, lists, most in (
                ("broken bytes", broken, held), ("too large", sound, 399),
                # the head of these says a sound size
                ("cut behind the head", self.inside(picture[:40]), held), ("one wrong byte", self.inside(wrong), held),
                ("cut near the end", self.inside(picture[:-20]), held),
                ("packed for a card", {**sound, **packed}, held),
                ("a null sampler", {**sound, "textures": [{"source": 0, "sampler": None}], "samplers": [{}]}, held),
                ("a sampler that is none", {**sound, "textures": [{"source": 0, "sampler": 0}], "samplers": [5]}, held),
                ("no data", {**sound, "images": [{"name": "lost"}]}, held)):
            for way, own in (("normalTexture", [reasons[0], {}]), ("emissiveTexture", [{}, reasons[1]])):
                path = self.scene((plate(0), {way: {"index": 0}}, self.ONE_SPOT), **lists)
                with self.subTest(name=name, way=way), mock.patch.object(bake, "MOST_PICTURE", most):
                    model, before = glb.Model(path), len(bpy.data.images)
                    pictures = bake.check_pictures(model)
                    self.assertEqual(pictures, {None: (None, None), 0: None})
                    self.assertEqual(len(bpy.data.images), before)
                    self.assertEqual(list(bake.stays(model, pictures)), own)
                    self.bake(path)
        # one that has to be opened as a colour is refused, also where the bumps of an earlier part named it first
        colour = self.core(baseColorTexture={"index": 0})
        for way in ("normalTexture", "emissiveTexture"):
            with self.subTest(way=way):
                path = self.scene((plate(0), {way: {"index": 0}}, self.ONE_SPOT),
                                  (plate(1), colour, self.ONE_SPOT), **broken)
                self.refused(path, "picture.unreadable", "size of picture 1 could not be read")
        # a sound one is measured, but only where the part has a layout for it
        size, second = ((20, 20), (10497, 10497)), {**one, "texCoord": 1}
        bpy.data.images.new("another", 1, 1)        # only what was opened here is put away again
        for info, lists, found in ((one, self.ONE_SPOT, {0: size}), (one, {}, {}), (second, self.ONE_SPOT, {}),
                                   (second, {"TEXCOORD_1": np.zeros((6, 2))}, {0: size})):
            for way in ("normalTexture", "emissiveTexture"):
                model, before = glb.Model(self.scene((plate(0), {way: info}, lists), **sound)), len(bpy.data.images)
                pictures = bake.check_pictures(model)
                self.assertEqual(pictures, {None: (None, None), **found})
                self.assertEqual(bake.stays(model, pictures), ({}, {}))
                self.assertEqual(len(bpy.data.images), before)
        # to open one takes long: once for all that show it, not where dress opens it too, and never one too large
        both = {"normalTexture": one, "emissiveTexture": one}
        for skin, most, found, times in ((both, held, size, 1), (both, 399, None, 0),
                                         ({**colour, **both}, held, size, 0)):
            with (mock.patch.object(bake, "MOST_PICTURE", most),
                  mock.patch.object(bake.unwrap, "_load", wraps=bake.unwrap._load) as opened):
                model = glb.Model(self.scene(*[(plate(n), skin, self.ONE_SPOT) for n in range(2)], **sound))
                self.assertEqual((bake.check_pictures(model)[0], opened.call_count), (found, times))

    def test_bumps_and_glow_at_places_that_cannot_be_read_stay(self):
        adapter._load_blender()
        import bake
        import glb
        flat, one, sound = np.reshape(plate(0), (-1, 3))[:, [0, 2]], {"index": 0}, png("red")
        lists, unread, second = {"TEXCOORD_0": flat}, {**one, "texCoord": "uv1"}, {**one, "texCoord": 1}

        def turned(scale):
            return {**one, "extensions": {"KHR_texture_transform": {"scale": scale}}}

        def broken(value):
            return {**lists, "TEXCOORD_1": np.r_[[(value, 0)], flat[1:]]}
        colour = self.core(baseColorTexture=one)
        # Each part by the picture of its bumps and glow, its lists and more of its material, then the materials that
        # stay. That the picture is a colour too, or that of another material, decides nothing, nor does their order.
        for name, parts, content, stay, baked in (
                ("no layout has this name", [(unread, lists, colour)], sound, [0], True),
                ("a broken transform", [(turned("a"), lists, {})], sound, [0], True),
                ("a number too large for any program", [(turned([10 ** 400, 1]), lists, {})], sound, [0], False),
                ("a place that is no number", [(second, broken(np.nan), {})], sound, [0], True),
                ("an endless place", [(second, broken(np.inf), {})], sound, [0], False),
                ("a place too far out", [(second, broken(2 ** 18), {})], sound, [0], True),
                ("a place too far to the left", [(second, broken(-2 ** 18), {})], sound, [0], False),
                ("a place that is still near enough", [(second, broken(2 ** 18 - 1), {})], sound, [], False),
                ("broken in the second material", [(one, lists, {}), (unread, lists, {})], sound, [1], True),
                ("broken in the first material", [(unread, lists, {}), (one, lists, {})], sound, [0], True),
                ("a bad picture that one leaves out", [(second, lists, {}), (one, lists, {})], sound[:40], [1], False)):
            scene = self.scene(*[(plate(n), {**more, "normalTexture": info, "emissiveTexture": info}, rows)
                                 for n, (info, rows, more) in enumerate(parts)], **self.inside(content))
            with self.subTest(name=name):
                model = glb.Model(scene)
                found = bake.stays(model, bake.check_pictures(model))
                for what, reasons in zip(("bump", "glow"), found):
                    self.assertEqual(reasons, dict.fromkeys(stay, f"its {what} picture cannot be read here"))
                if baked:
                    self.bake(scene, layout="keep")
                    if unread in [info for info, *_ in parts]:      # the writer reads it for a new layout
                        self.refused(scene, "model.unreadable", "broken texCoord", layout="new")
                    else:
                        self.bake(scene, layout="new")
        # each part of a material is tried
        for rows in ([broken(0), broken(np.nan)], [broken(np.nan), broken(0)]):
            parts = [(plate(n), {"normalTexture": second}, own) for n, own in enumerate(rows)]
            with open(self.scene(*parts, **self.inside(sound)), encoding="utf-8") as f:
                doc = json.load(f)
            doc["meshes"][1]["primitives"][0]["material"] = 0
            model = glb.Model(self.save("parts.gltf", json.dumps(doc)))
            self.assertEqual(bake.stays(model, bake.check_pictures(model)),
                             ({0: "its bump picture cannot be read here"}, {}))

    def test_a_scrolling_glow_stays_and_a_pulsing_one_does_not(self):
        adapter._load_blender()
        import bake
        place = "emissiveTexture/extensions/KHR_texture_transform/offset"

        def moved(value, **material):
            model = self.looks([material], (0,), moves=[f"/materials/0/{value}"], **self.inside(png("red")))
            return model.changes(0), bake.stays(model, bake.check_pictures(model))[1]
        glow = {"emissiveTexture": {"index": 0}, "emissiveFactor": [1, 1, 1]}
        self.assertEqual(moved(place, **glow),
                         ({place}, {0: "a movement or a click changes the place of its glow picture"}))
        self.assertEqual(moved("emissiveFactor", **glow), ({"emissiveFactor"}, {}))
        self.assertEqual(moved(place), ({place}, {}))           # nothing glows there

    def saved(self, kind, size=(20, 20), **more):
        data = io.BytesIO()
        Image.new("RGB", size, "red").save(data, kind, **more)
        data.seek(0)
        return data

    def test_the_limit_counts_pixels_and_not_the_longer_side(self):
        adapter._load_blender()
        import bake
        import glb
        self.assertEqual(bake.MOST_PICTURE, 8192 * 8192)
        with mock.patch.object(bake, "MOST_PICTURE", 400):
            for kind in ("PNG", "JPEG"):            # one read by hand, one by Pillow
                bake._measure(self.saved(kind, (40, 10)), "wood")
                with self.assertRaisesRegex(glb.Unreadable, "wood .* 401 by 1 pixels"):
                    bake._measure(self.saved(kind, (401, 1)), "wood")

    def test_each_kind_of_picture_is_measured_without_opening_it(self):
        adapter._load_blender()
        import bake
        import glb
        note = PngInfo()
        note.add_text("note", "x" * 2_000_000, zip=True)
        kinds = ("PNG", "JPEG", "WEBP", "BMP", "SGI", "TGA", "TIFF")
        pictures = {kind: self.saved(kind) for kind in kinds}
        pictures["PSD"] = io.BytesIO(         # Pillow does not write one
            b"8BPS" + struct.pack(">H6xHIIHH", 1, 3, 20, 20, 8, 3) + bytes(1214))
        pictures["a PNG that Pillow does not open"] = self.saved("PNG", pnginfo=note)
        with mock.patch.object(bake, "MOST_PICTURE", 399):
            for kind, file in pictures.items():
                with self.subTest(kind=kind), self.assertRaisesRegex(glb.Unreadable, " 20 by 20 pixels"):
                    bake._measure(file, "wood")
        unread = "size of wood could not be read"
        with self.assertRaisesRegex(glb.Unreadable, unread):        # to measure an ICO, Pillow would decode it
            bake._measure(self.saved("ICO", sizes=[(20, 20)]), "wood")
        for kind in ("AVIF", "DDS", "JPEG2000"):             # also a sound one: some of them say too little
            with self.subTest(kind=kind), self.assertRaisesRegex(glb.Unreadable, unread):
                bake._measure(self.saved(kind), "wood")
        for fault in (OSError, ValueError, NotImplementedError, RuntimeError, OverflowError):
            with (self.subTest(fault=fault), mock.patch.object(Image, "open", side_effect=fault),
                  self.assertRaisesRegex(glb.Unreadable, unread)):
                bake._measure(self.saved("JPEG"), "wood")

    def test_the_limit_of_pillow_itself_is_a_refusal_and_its_warning_is_silent(self):
        adapter._load_blender()
        import bake
        import glb
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 300):     # it warns above this and stops at twice as many
                bake._measure(self.saved("JPEG"), "wood")
            with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 100):
                with self.assertRaisesRegex(glb.Unreadable, "wood .* far too many pixels") as told:
                    bake._measure(self.saved("JPEG"), "wood")
        self.assertEqual(told.exception.code, "picture.too-large")

    def test_a_bump_picture_of_an_obj_counts_as_well(self):
        adapter._load_blender()
        import bake
        self.save("bumps.png", png("red", (20, 20)))
        self.save("wall.mtl", "newmtl a\nKd 1 1 1\nmap_Bump bumps.png\n")
        text = "mtllib wall.mtl\nusemtl a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"
        path = self.save("wall.obj", text)
        with mock.patch.object(bake, "MOST_PICTURE", 399):
            self.refused(path, "picture.too-large", "bumps.* 20 by 20")
            os.remove(os.path.join(self.tmp, "bumps.png"))
            self.refused(path, "model.missing-files", "bumps")

    def test_a_bake_leaves_everything_else_as_it_was(self):
        path, before = self.rich()
        # bumps and glow go into the maps, but the picture of a clear coat stays on its layout
        coat = {"KHR_materials_clearcoat": {"clearcoatTexture": before["materials"][0].pop("normalTexture")}}
        before["materials"][0]["extensions"] = coat
        path = self.save("coat.gltf", json.dumps(before))
        result = self.bake(path)
        after, values = read_glb(result["mesh"]["path"])
        for key in ("scene", "scenes", "nodes", "skins", "cameras", "animations", "extras"):
            self.assertEqual(after[key], before[key], key)
        body, wires = after["meshes"][0]["primitives"]
        self.assertEqual(sorted(name for name in body["attributes"] if name.startswith(("T", "N"))),
                         ["NORMAL", "TANGENT", "TEXCOORD_0", "TEXCOORD_1", "TEXCOORD_2"])       # the third stays
        order = values(body["indices"]).ravel()         # the values, not only the names
        for name, want in (("NORMAL", [(0, 0, 1)] * 6), ("TANGENT", [(1, 0, 0, 1)] * 6),
                           ("JOINTS_0", [(0, 1, 0, 1)] * 6), ("JOINTS_1", [(1, 0, 1, 0)] * 6),
                           ("WEIGHTS_0", [(0.1, 0.2, 0.1, 0.1)] * 6), ("WEIGHTS_1", [(0.2, 0.1, 0.1, 0.1)] * 6),
                           ("_NUMBER", [[1], [2], [3], [1], [3], [4]]),
                           ("TEXCOORD_1", [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)])):
            np.testing.assert_allclose(self.elements(result, body["attributes"][name])[order], want, err_msg=name)
        moved = self.elements(result, body["targets"][0]["POSITION"])[order]
        np.testing.assert_allclose(moved[:, 2], (0, 1, 2, 0, 2, 3))
        np.testing.assert_allclose(values(after["animations"][0]["samplers"][0]["output"]), [(1, 0, 0), (2, 0, 0)])
        for key in ("weights", "extras"):
            self.assertEqual(after["meshes"][0][key], before["meshes"][0][key], key)
        for key in ("name", "extras"):
            self.assertEqual(after["materials"][body["material"]][key], before["materials"][0][key], key)
        import glb
        [look] = after["materials"][body["material"]]["extensions"].values()
        self.assertEqual(look["clearcoatTexture"]["texCoord"], 1)
        picture = glb.Model(result["mesh"]["path"]).picture(look["clearcoatTexture"]["index"])[0]
        self.assertEqual(picture, png((128, 128, 255)))
        self.assertEqual(after["materials"][wires["material"]]["pbrMetallicRoughness"]["roughnessFactor"], 0.25)
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model.update(extensionsUsed=["VENDOR_table"], extensions={"VENDOR_table": {"values": 2}})
        after, _ = read_glb(self.bake(self.save("vendor.gltf", json.dumps(model)))["mesh"]["path"])
        self.assertEqual((after["extensions"], after["accessors"][2]), (model["extensions"], model["accessors"][2]))

    def test_corner_colours_are_baked_and_removed(self):
        result = self.bake(self.gltf(plate(0), colours=[(0.5, 0.5, 0.5, 1)] * 6))
        self.assertEqual(np.unique(self.maps(result)["base_color"]).tolist(), [188])
        self.assertNotIn("COLOR_0", read_glb(result["mesh"]["path"])[0]["meshes"][0]["primitives"][0]["attributes"])

    @shaded
    def test_two_bakes_give_the_same_bytes(self):
        path, files = self.scene((self.FLOOR, {}), (self.CRATE, self.clear(0.5))), []
        for turn in range(2):
            result = self.bake(path, quality="fast")
            self.assertEqual(result["mesh"]["props"]["samples"], 128)
            for name in ("mesh", "maps"):
                with open(result[name]["path"], "rb") as f:
                    files.append(f.read())
            if not turn:
                self.bake(CUBE)         # another model in between must leave nothing behind
        self.assertEqual(files[:2], files[2:])

    def test_the_zip_does_not_say_on_which_system_it_was_made(self):
        class OnWindows(zipfile.ZipInfo):
            def __init__(self, *more, **named):
                super().__init__(*more, **named)
                self.create_system = 0
        with mock.patch.object(zipfile, "ZipInfo", OnWindows):
            path = self.bake(self.scene((plate(0), {})))["maps"]["path"]
        with zipfile.ZipFile(path) as archive:
            self.assertEqual([entry.create_system for entry in archive.infolist()], [3] * 6)

    def stored(self, light):
        """The colour of 0 to 255 that stands for this much light."""
        return 255 * np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 0) ** (1 / 2.4) - 0.055)

    def viewed(self, path, own, shares, turn=np.eye(3)):
        """What a viewer shows at places of a model that has one layout, read from its file alone.

        own counts the triangles of all parts, shares says how near each place is to their corners, and turn is the 3 by
        3 of the node. Returns where the places are, in steps of 255 the colour, the roughness, the metallic and a
        quarter of the glow, and where the bumps point."""
        import bake
        import glb
        model, start = glb.Model(path), 0
        point, step, way = np.zeros((len(own), 3)), np.zeros((len(own), 8)), np.zeros((len(own), 3))
        pictures = [np.array(Image.open(io.BytesIO(model.picture(number)[0])).convert("RGB"))
                    for number in range(len(model.json["textures"]))]
        for part in model.parts:
            here = (own >= start) & (own < start + len(part.corners))
            each, near = own[here] - start, shares[here]
            start += len(part.corners)
            lists = {name: model.values(number)[part.own][part.corners]
                     for name, number in part.primitive["attributes"].items()}
            skin = model.json["materials"][part.primitive["material"]]
            core = skin.get("pbrMetallicRoughness", {})
            spots = (lists["TEXCOORD_0"][each] * near[:, :, None]).sum(1)

            def seen(holder, name, read=lambda picture: picture):
                info = holder.get(name)
                return 1 if info is None else looked_up(read(pictures[info["index"]]), spots)

            def lit(picture):       # a viewer mixes the light and not the steps
                return self.light(picture) * 255
            tint = (lists["COLOR_0"][each, :, :3] * near[:, :, None]).sum(1) if "COLOR_0" in lists else 1
            colour = core.get("baseColorFactor", [1, 1, 1, 1])[:3] * seen(core, "baseColorTexture", lit) * tint
            shine = seen(core, "metallicRoughnessTexture") * np.ones((len(each), 3))
            power = skin.get("extensions", {}).get(self.LAMP, {}).get("emissiveStrength", 1)
            glow = np.array(skin.get("emissiveFactor", [0, 0, 0])) * power * seen(skin, "emissiveTexture", lit)
            point[here] = (lists["POSITION"][each] * near[:, :, None]).sum(1)
            step[here] = np.c_[self.stored(colour * np.ones((len(each), 3))),
                               shine[:, 1] * core.get("roughnessFactor", 1) * 255,
                               shine[:, 2] * core.get("metallicFactor", 1) * 255,
                               self.stored(glow * np.ones((len(each), 3)) / 4)]
            normals, high = lists["NORMAL"], skin.get("normalTexture", {}).get("scale", 1)
            frame = (bake.frames(lists["POSITION"], normals, lists["TEXCOORD_0"] * (1, -1) + (0, 1))
                     if "TANGENT" not in lists else (lists["TANGENT"][:, :, :3], lists["TANGENT"][:, :, 3]))
            numbers = (0.5, 0.5, 1) * np.ones((len(each), 3))
            if "normalTexture" in skin:
                numbers = (seen(skin, "normalTexture") - 0.5) * (high, high, 1) + 0.5
            way[here] = leaning(numbers, near, normals[each], *(rows[each] for rows in frame), turn)
        return SimpleNamespace(point=point, step=step, way=way)

    def letter(self, *nodes):
        """A box that shows an F on each side, in its colour, roughness, metallic, bumps and glow. The letter looks
        different turned or mirrored.

        Returns its file, 200 places away from the edges of the letter, as viewed takes them, and the steps there."""
        area = np.zeros((64, 64), int)          # 1 for the letter, and 2 more in the lower half
        area[8:56, 16:28] = area[8:20, 16:50] = area[28:40, 16:42] = 1
        area[32:] += 2
        colour, shine, glow, bumps = (np.array(rows, np.uint8) for rows in (
            [(200, 40, 60), (30, 180, 90), (240, 220, 20), (10, 60, 160)],
            [(0, 60, 200), (0, 220, 30), (0, 130, 120), (0, 20, 250)],
            [(0, 0, 0), (255, 200, 0), (40, 90, 250), (120, 0, 30)],
            [coded(0.5, 0, 0.8), coded(-0.3, 0.4, 0.8), coded(0, -0.6, 0.8), coded(0.1, 0.1, 1)]))
        lists = {"images": [], "textures": [{"source": number} for number in range(4)]}
        for rows in (colour, shine, glow, bumps):
            data = io.BytesIO()
            Image.fromarray(rows[area]).save(data, "PNG")
            lists["images"] += self.inside(data.getvalue())["images"]
        skin = {**self.core(baseColorTexture={"index": 0}, metallicRoughnessTexture={"index": 1}),
                "emissiveTexture": {"index": 2}, "emissiveFactor": [1, 1, 1], "normalTexture": {"index": 3}}
        points = np.array(crate((0, 0, 0), (1, 1, 1)))
        normals = one_long(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]))
        spots = np.tile([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)], (6, 1))
        path = self.scene((points, skin, {"NORMAL": np.repeat(normals, 3, 0), "TEXCOORD_0": spots}), name="letter.gltf",
                          nodes=[{"mesh": 0, **node} for node in nodes], **lists)
        rng = np.random.default_rng(0)
        own, shares = rng.integers(0, 12, 4000), rng.dirichlet((1, 1, 1), 4000)
        column, row = ((spots.reshape(-1, 3, 2)[own] * shares[:, :, None]).sum(1) * 64).astype(int).T
        around = np.lib.stride_tricks.sliding_window_view(np.pad(area, 5, constant_values=9), (11, 11))[row, column]
        calm = np.flatnonzero(np.ptp(around, (1, 2)) == 0)[:200]
        here = area[row[calm], column[calm]]
        self.assertEqual((len(calm), sorted(set(here))), (200, [0, 1, 2, 3]))
        steps = np.c_[colour[here], shine[here][:, 1:], self.stored(self.light(glow[here]) / 4)]
        return path, own[calm], shares[calm], steps

    def test_the_zip_always_has_six_maps_and_the_model_only_its_own(self):
        names = [f"{name}.png" for name in ("base_color", "occlusion", "roughness", "metallic", "normal", "emissive")]
        up = {"NORMAL": [(0, 1, 0)] * 6}
        plain = self.scene((plate(0), self.core(baseColorFactor=[1, 0, 0, 1]), up), name="plain.gltf")
        for path, pictures in ((plain, 2), (self.letter({})[0], 4)):
            with self.subTest(pictures=pictures):
                results = [self.bake(path, layout="new", materials="merge") for _ in range(2)]
                for name in ("mesh", "maps"):
                    one, two = (open(result[name]["path"], "rb") for result in results)
                    with one, two:
                        self.assertEqual(one.read(), two.read())
                with zipfile.ZipFile(results[0]["maps"]["path"]) as archive:
                    self.assertEqual(archive.namelist(), names)
                model, values = read_glb(results[0]["mesh"]["path"])
                [skin], [part] = model["materials"], model["meshes"][0]["primitives"]
                self.assertEqual([len(model["images"]), "normalTexture" in skin, "emissiveTexture" in skin,
                                  "TANGENT" in part["attributes"]], [pictures] + [pictures == 4] * 3)
                maps = self.maps(results[0])
                if pictures == 2:
                    self.assertEqual(np.unique(maps["normal"].reshape(-1, 3), axis=0).tolist(), [[128, 128, 255]])
                    self.assertEqual(maps["emissive"].max(), 0)
                    continue
                ways, facing = (values(part["attributes"][name]) for name in ("TANGENT", "NORMAL"))
                np.testing.assert_allclose(np.linalg.norm(ways[:, :3], axis=1), 1, atol=1e-3)
                np.testing.assert_allclose((ways[:, :3] * facing).sum(1), 0, atol=1e-3)
                np.testing.assert_array_equal(abs(ways[:, 3]), 1)

    def test_a_model_without_bumps_keeps_the_tangents_of_its_file(self):
        # its materials get no normal map, so nothing is done for one, also where they are merged
        rows = np.float32([(1, 0, 0, 1), (0, 0, 1, -1), (-1, 0, 0, 1)] * 2)
        path = self.scene((plate(0), {}, {"NORMAL": [(0, 1, 0)] * 6, "TANGENT": rows}))
        model, values = read_glb(self.bake(path, layout="new", materials="merge")["mesh"]["path"])
        [part] = model["meshes"][0]["primitives"]
        np.testing.assert_array_equal(values(part["attributes"]["TANGENT"])[values(part["indices"]).ravel()], rows)

    def test_the_model_gets_a_new_picture_only_where_it_shows_something(self):
        import glb
        one, flat = {"index": 0}, png((128, 128, 255))
        spots = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]]}
        bent, dark = {"normalTexture": one}, {"emissiveTexture": one}
        coated = {**bent, "extensions": {"KHR_materials_clearcoat": {"clearcoatNormalTexture": one}}}
        # for each material where its bumps and its glow come from afterwards
        for name, skins, content, materials, want in (
                ("a lamp of one colour", [{"emissiveFactor": [0, 1, 0]}], flat, "keep", [(None, "new")]),
                ("a lamp beside another part", [{"emissiveFactor": [0, 1, 0]}, {}], flat, "keep",
                 [(None, "new"), (None, None)]),
                ("a picture without light", [dark], flat, "keep", [(None, "old")]),
                ("the same when merging", [dark], flat, "merge", [(None, "new")]),
                ("a glow that stays", [dark, {"doubleSided": True}], flat[:40], "merge", [(None, "old"), (None, None)]),
                ("bumps that stay", [coated], flat, "merge", [("old", None)]),
                ("bumps that stay beside others", [coated, bent], flat, "merge", [("old", None), ("new", None)])):
            path = self.scene(*((plate(n), skin, spots) for n, skin in enumerate(skins)), **self.inside(content))
            with (self.subTest(name=name), mock.patch.object(glb.Model, "vet_moving", autospec=True) as vetted,
                  mock.patch.object(glb.Model, "write", autospec=True, side_effect=glb.Model.write) as written):
                after = glb.Model(self.bake(path, layout="new", materials=materials)["mesh"]["path"])
                found = [tuple(None if info is None else "old" if after.picture(info["index"])[0] == content else "new"
                               for info in map(skin.get, ("normalTexture", "emissiveTexture")))
                         for skin in after.json["materials"]]
                self.assertEqual(found, want)
                # what is vetted before the bake is what is written after it
                given, asked = (call.call_args.kwargs for call in (written, vetted))
                self.assertEqual([asked["bumps"], asked["glow"], asked["stays"]],
                                 [given["bumps"] is not None, given["glow"] is not None, given["stays"]])

    def test_every_map_is_right_on_a_plain_and_a_mirrored_copy(self):
        nodes = {}, {"scale": [-1, 1, 1], "translation": [3, 0, 0]}
        path, own, shares, steps = self.letter(*nodes)
        result = self.bake(path, layout="new", size=256)
        out = result["mesh"]["path"]
        model, _ = read_glb(out)
        self.assertEqual(model["nodes"], [{"mesh": 0, **node} for node in nodes])
        self.assertNotIn("TANGENT", model["meshes"][0]["primitives"][0]["attributes"])
        self.assertEqual(result["mesh"]["props"]["warnings"],
                         ["mesh 1 is shown mirrored, so its new normal map comes without tangents, and a viewer makes"
                          " them itself"])
        for turn in (np.eye(3), np.diag([-1, 1, 1])):
            before, after = (self.viewed(file, own, shares, turn) for file in (path, out))
            np.testing.assert_allclose(after.point, before.point, atol=1e-6)
            np.testing.assert_allclose(before.step, steps, atol=0.01)
            np.testing.assert_allclose(after.step, steps, atol=2)
            self.assertLess(degrees(after.way, before.way).max(), 1)

    def test_blenders_own_importer_reads_the_result(self):
        path, own, shares, steps = self.letter({})
        out = self.bake(path, layout="new", size=256)["mesh"]["path"]
        bpy = adapter.bpy
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=out)
        [thing] = [thing for thing in bpy.data.objects if thing.type == "MESH"]
        mesh, [layer] = thing.data, thing.data.uv_layers
        mesh.calc_tangents(uvmap=layer.name)
        mesh.calc_loop_triangles()
        # Blender's up is z. Each place is looked up in the triangle with the same three corners.
        up = np.array([(1, 0, 0), (0, 0, -1), (0, 1, 0)])
        place = np.array(thing.matrix_world)[:3, :3]
        found = {}
        for three in (list(triangle.loops) for triangle in mesh.loop_triangles):
            stood = [tuple((place @ mesh.vertices[mesh.loops[loop].vertex_index].co @ up).round(3) + 0.0)
                     for loop in three]
            found[frozenset(stood)] = dict(zip(stood, three))
        points = np.array(crate((0, 0, 0), (1, 1, 1)))
        near = np.array([[found[frozenset(map(tuple, points[number]))][tuple(corner)] for corner in points[number]]
                         for number in own])
        spots = (np.array([[layer.uv[loop].vector for loop in three] for three in near]) * shares[:, :, None]).sum(1)
        normals, tangents = (np.array([[getattr(mesh.loops[loop], name) for loop in three] for three in near])
                             for name in ("normal", "tangent"))
        signs = np.array([[mesh.loops[loop].bitangent_sign for loop in three] for three in near])
        shader = next(node for node in thing.active_material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")

        def leads(socket):
            """The numbers, at the places, of the picture that leads here, and the channel that is taken from it."""
            [link] = socket.links
            if link.from_node.type != "TEX_IMAGE":
                source = {"SEPARATE_COLOR": "Color", "NORMAL_MAP": "Color"}[link.from_node.type]
                return leads(link.from_node.inputs[source])[0], link.from_socket.name
            image = link.from_node.image
            picture = np.reshape(image.pixels, (*image.size[::-1], -1))[::-1, :, :3] * 255
            return looked_up(picture, spots * (1, -1) + (0, 1)) * 255, link.from_socket.name
        colour, glow = (leads(shader.inputs[name])[0] for name in ("Base Color", "Emission Color"))
        np.testing.assert_allclose(colour, steps[:, :3], atol=2)
        np.testing.assert_allclose(self.stored(self.light(glow) / 4), steps[:, 5:], atol=2)
        for column, name, channel in ((3, "Roughness", "Green"), (4, "Metallic", "Blue")):
            picture, taken = leads(shader.inputs[name])
            self.assertEqual(taken, channel)
            np.testing.assert_allclose(picture[:, ("Red", "Green", "Blue").index(taken)], steps[:, column], atol=2)
        way = leaning(leads(shader.inputs["Normal"])[0] / 255, shares, normals, tangents, signs)
        self.assertLess(degrees(way @ up, self.viewed(path, own, shares).way).max(), 1)

    def changed(self, path, change):
        """The scene saved again after this change of its JSON."""
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        change(model)
        return self.save("changed.gltf", json.dumps(model))

    def test_the_reply_tells_what_stays_and_what_moves(self):
        square, one = np.reshape(plate(0), (-1, 3))[:, [0, 2]], {"index": 0}
        rows, up = {"NORMAL": [(0, 1, 0)] * 6, "TEXCOORD_0": square * 0.8 + 0.1}, [[0, 0, 0], [0, 1, 0]]
        bent, coat = {"normalTexture": one}, {"KHR_materials_clearcoat": {"clearcoatNormalTexture": one}}
        high, back = {"scale": [1, 1, 4]}, {"scale": [-1, 1, 1]}

        def model(*skins, nodes=None, moves=(), names=(), content=png((128, 128, 255)), keys=(), weights=(), rows=rows):
            """Plates, one for each material. names are those of the meshes, keys the meshes with shape keys, and
            weights what sets these: for each the list of the file that holds it, its number there, and the values."""
            path = self.scene(*((plate(n), skin, rows) for n, skin in enumerate(skins)), nodes=nodes,
                              **self.inside(content))

            def change(model):
                for mesh, name in zip(model["meshes"], names):
                    mesh["name"] = name
                for number in keys:
                    [part] = model["meshes"][number]["primitives"]
                    part["targets"] = [{"POSITION": part["attributes"]["NORMAL"]}]
                for holder, number, values in weights:
                    model[holder][number]["weights"] = values
            path = self.changed(path, change)
            return self.moving(path, *((node, "translation", up) for node in moves)) if moves else path
        groups = "the parts of this model count as {} groups that move apart, which do not shade each other"
        twice = [{"mesh": 0}, {"mesh": 0}, {"mesh": 1}]
        keyed = "Face has shape keys: colour, shade and bumps are those of the shape without them"
        reason = "a clear coat of it has bumps of its own"
        named = [{"name": name, **bent, "extensions": coat} for name in ("Paint", "Rim", "Roof", "Door", "Sill")]
        nameless = [{}, {**bent, "extensions": {"KHR_materials_anisotropy": {}}}]
        sign = {"name": "Sign", "emissiveTexture": one, "emissiveFactor": [1, 1, 1]}
        mirrored = "its new normal map comes without tangents, and a viewer makes them itself"
        stretched = "Post is shown stretched in more than one way; its normal map fits the first copy"
        bare, aside = {"TEXCOORD_0": rows["TEXCOORD_0"]}, {"normalTexture": {**one, "texCoord": 1}}
        new, keep = {"layout": "new"}, {"layout": "keep"}
        shade = {**keep, "occlusion": "bake"}
        for name, skins, more, settings, want in (
                ("a plain model", [{}], {}, new, []),
                ("two groups", [{}, {}], {"moves": [1]}, shade, [groups.format(2)]),
                ("two groups without a shade", [{}, {}], {"moves": [1]}, {}, []),
                ("a mesh in two groups", [{}, {}], {"nodes": twice, "moves": [1, 2], "names": ["Door"]}, shade,
                 [groups.format(3), "Door stands in parts that move apart; its shade is that of its first copy"]),
                ("bumps that stay", named[:1], {}, new, [f"the bumps of Paint stay on their old layout: {reason}"]),
                ("two that become one material", named[:2], {}, {**new, "materials": "merge"},
                 [f"the bumps of Paint and Rim stay on their old layout, each for this reason: {reason}"]),
                ("many, and another reason", [*named, *nameless], {}, new,
                 [f"the bumps of Paint, Rim, Roof and 2 more stay on their old layout, each for this reason: {reason}",
                  "the bumps of material 7 stay on their old layout: it is brushed metal, which follows the old"
                  " directions"]),
                ("bumps only in the clear coat", [{"extensions": coat}], {}, new, []),
                # a kept layout is no old one, but the files of the ZIP lack what stays
                ("bumps that stay on a kept layout", named[:1], {}, keep,
                 [f"the bumps of Paint are not in normal.png, since {reason}; the model keeps their own picture"]),
                ("two of them on a kept layout", named[:2], {}, keep,
                 [f"the bumps of Paint and Rim are not in normal.png, each for this reason: {reason}; the model keeps"
                  " their own picture"]),
                ("bumps only in the clear coat, on a kept layout", [{"extensions": coat}], {}, keep, []),
                ("a glow that stays on a kept layout", [sign], {"content": png("red")[:40]}, keep,
                 ["the glow of Sign is not in emissive.png, since its glow picture cannot be read here; the model keeps"
                  " its own picture"]),
                ("a glow that stays", [sign], {"content": png("red")[:40]}, new,
                 ["the glow of Sign stays on its old layout: its glow picture cannot be read here"]),
                ("a glow without light", [{**sign, "emissiveFactor": [0, 0, 0]}], {"content": png("red")[:40]}, new,
                 []),
                ("bumps at a place that is no number", [aside], {"rows": {**rows, "TEXCOORD_1": [(np.nan, 0)] * 6}},
                 new, ["the bumps of material 1 stay on their old layout: its bump picture cannot be read here"]),
                ("bumps without a layout", [{**named[0], "normalTexture": {**one, "texCoord": 5}}], {}, new, []),
                ("a mirrored copy", [bent], {"nodes": [{"mesh": 0}, {"mesh": 0, **back}], "names": ["Wing"]}, new,
                 [f"Wing is shown mirrored, so {mirrored}"]),
                ("two of them", [bent, bent, {}], {"nodes": [{"mesh": n, **back} for n in range(3)]}, new,
                 ["mesh 1 and mesh 2 are shown mirrored, so their" + mirrored[3:]]),
                ("a stretched copy", [bent, {}], {"nodes": [{"mesh": n, **way} for n in (0, 1) for way in ({}, high)],
                                                  "names": ["Post", "Plain"]}, new,
                 [stretched]),
                ("plain parts that get flat bumps", [bent, {}, {}], {"nodes": [
                    {"mesh": 0}, {"mesh": 1}, {"mesh": 1, **high}, {"mesh": 2, **back}]},
                 {**new, "materials": "merge"}, []),
                ("a stretched copy without normals", [bent], {"nodes": [{"mesh": 0}, {"mesh": 0, **high}],
                                                              "names": ["Post"], "rows": bare}, new, [stretched]),
                ("mirrored and stretched at once", [bent], {"nodes": [{"mesh": 0}, {"mesh": 0, "scale": [-1, 1, 4]}],
                                                            "names": ["Post"]}, new,
                 [f"Post is shown mirrored, so {mirrored}", stretched]),
                ("both on a kept first layout", [bent], {"nodes": [{"mesh": 0, **way} for way in ({}, high, back)]},
                 keep, []),
                ("both with bumps that move to a kept layout", [aside], {
                    "nodes": [{"mesh": 0, **way} for way in ({}, high, back)], "names": ["Post"],
                    "rows": {**rows, "TEXCOORD_1": square}}, keep,
                 [f"Post is shown mirrored, so {mirrored}", stretched]),
                ("the same without normals", [bent], {"nodes": [{"mesh": 0, **way} for way in ({}, high, back)],
                                                      "rows": bare}, keep, []),
                ("shape keys", [{}, {}], {"names": ["Face"], "keys": [0], "weights": [("meshes", 0, [0])]}, new,
                 [keyed]),
                ("shape keys of a mesh that is not shown", [{}, {}], {"nodes": [{"mesh": 1}], "keys": [0]}, new, []),
                ("one that the mesh sets", [{}], {"names": ["Face"], "keys": [0], "weights": [("meshes", 0, [0.5])]},
                 new, [f"{keyed}, though the file sets one"]),
                ("one that a node sets", [{}], {"names": ["Face"], "keys": [0], "weights": [("nodes", 0, [1])]}, new,
                 [f"{keyed}, though the file sets one"]),
                ("one that the node takes back", [{}], {"names": ["Face"], "keys": [0], "weights": [
                    ("meshes", 0, [0.5]), ("nodes", 0, [0])]}, new, [keyed]),
                ("one of two nodes takes it back", [{}], {"names": ["Face"], "keys": [0], "weights": [
                    ("meshes", 0, [0.5]), ("nodes", 0, [0])], "nodes": [{"mesh": 0}] * 2}, new,
                 [f"{keyed}, though the file sets one"]),
                # a note never stops a bake
                ("uneven weights", [{}], {"names": ["Face"], "keys": [0], "weights": [("meshes", 0, [[0], [0, 1]])]},
                 new, [f"{keyed}, though the file sets one"]),
                ("weights that are no list", [{}], {"names": ["Face"], "keys": [0], "weights": [("meshes", 0, 5)]},
                 new, [keyed])):
            with self.subTest(name=name):
                self.assertEqual(self.warned(model(*skins, **more), **settings), want)
        # of many names only the first three are told, and a name that several have is told once
        holders = [{"name": "Oak"}, {}, {"name": "Elm"}, {"name": 7}, {"name": "Elm"}, {"name": "Fir"}]
        for numbers, want in (([], None), ([4], "Elm is"), ([2, 4], "Elm is"), ([5, 3], "7 and Fir are"),
                              ({2, 1, 0}, "Oak, mesh 2 and Elm are"), (range(5), "Oak, mesh 2, Elm and 1 more are"),
                              (range(6), "Oak, mesh 2, Elm and 2 more are")):
            self.assertEqual(adapter._told(holders, "mesh", numbers, "{} is", "{} are"), want)

    def test_a_name_from_the_file_is_told_as_one_short_line(self):
        adapter._load_blender()
        import bake
        for name, want in ((None, ""), ("", ""), ("Oak  {0}, left", "Oak  {0}, left"), (7, "7"), (["Oak"], "['Oak']"),
                           ("\u0645\u06cc\u0632", "\u0645\u06cc\u0632"), ("a\r\n\tb", "a b"),
                           (" a \x07 \n b\n", "a b"),
                           ("a\x1b[31mb", "a [31mb"), ("a\u202eb\u2028c\ud800", "a b c"), (" \n\t ", ""),
                           ("x" * 60, "x" * 60), ("x" * 61, "x" * 60 + "...")):
            with self.subTest(name=name):
                self.assertEqual(bake.one_line(name), want)
        # every name that a bake tells goes that way: of a mesh, of an extension and of a picture
        rough, tidy = "a\x1b[2J\n" + "x" * 99, "a [2J " + "x" * 54 + "..."
        square = {"TEXCOORD_0": np.reshape(plate(0), (-1, 3))[:, [0, 2]], "NORMAL": [(0, 1, 0)] * 6}

        def name(holder, text=rough):
            return lambda model: model[holder][0].update(name=text)
        mirror = [{"mesh": 0, "scale": [-1, 1, 1]}]
        bent = {"normalTexture": {"index": 0}}
        path = self.scene((plate(0), bent, square), nodes=mirror, **self.inside(png("red")))
        for blank in (False, True):
            path = self.changed(path, name("meshes", "\n\x07" if blank else rough))
            [note] = self.warned(path, layout="new")
            self.assertTrue(note.startswith(("mesh 1" if blank else tidy) + " is shown mirrored"), note)
        path = self.scene((plate(0), {}), (plate(1), {"extensions": {rough: {}}}))
        self.assertEqual(self.warned(path, materials="merge"),
                         [f"2 materials are left; parts of the same kind differ in: {tidy}"])
        skin = self.core(baseColorTexture={"index": 0})
        for content, code in ((b"none", "picture.unreadable"), (png("red", (20, 20)), "picture.too-large")):
            path = self.changed(self.scene((plate(0), skin, square), **self.inside(content)), name("images"))
            with mock.patch.object(bake, "MOST_PICTURE", 399):
                self.refused(path, code, re.escape(tidy))

    def test_a_scene_of_four_materials_becomes_three_and_looks_the_same(self):
        # one wave across each picture, so that what lies between two pixels is told from them
        right, down = np.meshgrid(*[(np.arange(128) + 0.5) / 128 * 2 * np.pi] * 2)
        pictures = [np.stack([128 + 90 * np.sin(a * right + b * down + c) for a, b, c in rows], -1).astype(np.uint8)
                    for rows in (((1, 0, 0), (0, 1, 1), (1, 1, 2)), ((0, 1, 3), (1, 1, 4), (1, 0, 5)),
                                 ((1, 1, 2), (1, 0, 1), (0, 1, 0)))] + [waves()]
        lists = {"images": [], "textures": [{"source": number} for number in range(4)]}
        for rows in pictures:
            data = io.BytesIO()
            Image.fromarray(rows).save(data, "PNG")
            lists["images"] += self.inside(data.getvalue())["images"]
        points, normals, places = ball()
        rows = {"NORMAL": normals.reshape(-1, 3), "TEXCOORD_0": places.reshape(-1, 2) * (1, -1) + (0, 1)}
        painted = {"COLOR_0": np.c_[points.reshape(-1, 3) * 0.3 + 0.6, np.ones(points.size // 3)]}

        def skin(name, colour, rough, metal, **more):
            core = self.core(baseColorFactor=[*colour, 1], roughnessFactor=rough, metallicFactor=metal)
            return {"name": name, **core, **more}
        first = skin("painted", (0.9, 0.6, 0.8), 0.9, 0.7, normalTexture={"index": 3, "scale": 1.3},
                     emissiveTexture={"index": 2}, emissiveFactor=[1, 0.6, 0.2],
                     extensions={self.LAMP: {"emissiveStrength": 4}})
        first["pbrMetallicRoughness"].update(baseColorTexture={"index": 0}, metallicRoughnessTexture={"index": 1})
        skins = [first, skin("plain", (0.1, 0.5, 0.3), 0.35, 0.8),
                 skin("weak lamp", (0.7, 0.7, 0.7), 0.6, 0, emissiveFactor=[0, 0.5, 1]),
                 skin("sheet", (0.8, 0.2, 0.1), 0.5, 0, doubleSided=True)]
        path = self.scene(*((points + (3 * n, 0, 0), skin, {**rows, **(painted if n == 2 else {})})
                            for n, skin in enumerate(skins)), **lists)
        result = self.bake(path, layout="new", size=256, quality="fast", materials="merge")
        props, (model, values) = result["mesh"]["props"], read_glb(result["mesh"]["path"])
        self.assertEqual((props["materials"], len(model["materials"])), (3, 3))
        lost, differ = props["warnings"]
        self.assertIn("times fewer pixels", lost)           # four balls share the map, and one had pictures of its own
        self.assertEqual(differ, "3 materials are left; parts of the same kind differ in: one- or two-sided, the glow")
        rng = np.random.default_rng(0)
        own, shares = rng.integers(0, 4 * len(points), 20000), rng.dirichlet((1, 1, 1), 20000)
        parts = [primitive for mesh in model["meshes"] for primitive in mesh["primitives"]]
        # all have a normal map now, and parts can only be joined where they hold the same lists
        self.assertEqual([sorted(part["attributes"]) for part in parts],
                         [["NORMAL", "POSITION", "TANGENT", "TEXCOORD_0"]] * 4)
        spots = np.concatenate([values(part["attributes"]["TEXCOORD_0"])[values(part["indices"]).ravel()]
                                for part in parts]).reshape(-1, 3, 2) * 256
        # how far each corner lies from the side across it, in pixels of the map
        sides = np.linalg.norm(np.roll(spots, 1, 1) - np.roll(spots, -1, 1), axis=2)
        heights = abs(np.linalg.det(spots[:, 1:] - spots[:, :1]))[:, None] / sides
        inside = np.flatnonzero((shares * heights[own]).min(1) > 1.5)[:2000]
        self.assertEqual(len(inside), 2000)
        before, after = (self.viewed(file, own[inside], shares[inside]) for file in (path, result["mesh"]["path"]))
        np.testing.assert_allclose(after.point, before.point, atol=1e-6)
        np.testing.assert_allclose(after.step, before.step, atol=2)
        self.assertLess(degrees(after.way, before.way).mean(), 0.6)
        kept = self.bake(path, layout="new", size=256, materials="keep")["mesh"]
        self.assertEqual((kept["props"]["materials"], kept["props"]["warnings"]), (4, [lost]))
        model = read_glb(kept["path"])[0]
        self.assertEqual([skin["name"] for skin in model["materials"]], ["painted", "plain", "weak lamp", "sheet"])
        self.assertEqual(["TANGENT" in mesh["primitives"][0]["attributes"] for mesh in model["meshes"]],
                         [True, False, False, False])

    def test_a_model_of_one_kind_has_one_material(self):
        red, blue = (self.core(baseColorFactor=[*colour, 1]) for colour in ((1, 0, 0), (0, 0, 1)))
        plates = self.scene((plate(0), red), (plate(1), blue), name="plates.gltf")
        dark = self.scene((plate(0), red), (plate(1), {"emissiveTexture": {"index": 0}}), name="dark.gltf",
                          **self.inside(png("white")))
        strong = self.scene((plate(0), red), (plate(1), {"extensions": {self.LAMP: {"emissiveStrength": 5}}}),
                            name="strong.gltf")
        glass = self.scene((plate(0), red), (plate(1), blue), (plate(2), self.glass(1)), name="glass.gltf")
        for name, path, count in (("one", CUBE, 1), ("two colours", plates, 1), ("a picture without light", dark, 1),
                                  ("a strength without light", strong, 1), ("with glass", glass, 2)):
            with self.subTest(name=name):
                props = self.bake(path, materials="merge")["mesh"]["props"]
                self.assertEqual((props["materials"], props.get("warnings")), (count, None))

    def test_other_kinds_of_file_are_baked_too(self):
        red = "".join(f"{x} {y} 0 255 0 0\n" for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)))
        ply = ("ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
               "property uchar red\nproperty uchar green\nproperty uchar blue\n"
               "element face 1\nproperty list uchar int vertex_indices\nend_header\n" + red + "4 0 1 2 3\n")
        maps = self.maps(self.bake(self.save("red.ply", ply)))
        self.assertEqual(np.unique(maps["base_color"].reshape(-1, 3), axis=0).tolist(), [[255, 0, 0]])
        corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        stl = b"\0" * 80 + struct.pack("<I", 1) + struct.pack("<12fH", 0, 0, 1, *np.ravel(corners), 0)
        maps = self.maps(self.bake(self.save("one.stl", stl)))
        self.assertEqual(self.only(maps, "roughness", "metallic"), [[153], [0]])

    def test_corner_colours_of_a_scan_are_see_through_only_where_they_say_so(self):
        for opacity in (255, 128):
            rows = "".join(f"{x} {y} 0 255 0 0 {opacity}\n" for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)))
            kinds = [*(f"float {name}" for name in "xyz"),
                     *(f"uchar {name}" for name in ("red", "green", "blue", "alpha"))]
            head = "".join(f"property {kind}\n" for kind in kinds)
            path = self.save("scan.ply", f"ply\nformat ascii 1.0\nelement vertex 4\n{head}element face 1\n"
                                         f"property list uchar int vertex_indices\nend_header\n{rows}4 0 1 2 3\n")
            result = self.bake(path)
            drawn, material = self.maps(result)["base_color"], read_glb(result["mesh"]["path"])[0]["materials"][0]
            clear = opacity < 255
            self.assertEqual(np.unique(drawn.reshape(-1, 4 if clear else 3), axis=0).tolist(),
                             [[255, 0, 0, 128] if clear else [255, 0, 0]])
            self.assertEqual(material.get("alphaMode", "OPAQUE"), "BLEND" if clear else "OPAQUE")

    def test_what_cannot_be_baked_is_refused(self):
        self.refused(self.save("points.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\n"), "model.nothing-to-draw")
        self.refused(self.scene((plate(0), {}), opens=5), "model.unreadable")       # it opens with a scene it has not
        self.refused(self.row("packed.gltf", PACKED), "model.compressed")
        self.refused(self.save("text.glb", b"glTF"), "model.unreadable")
        with mock.patch.object(adapter, "MOST_FACES", 5):
            self.assertEqual(self.refused(CUBE, "model.too-large"), "make the model lighter first, in a 3D program or, "
                             "if it has no pictures, with 3d.mesh.decimate")

    @shaded
    def test_parts_that_differ_in_one_thing_only_do_not_share_a_shader(self):
        # The first part is the measure. Each other part differs from it, or from the part it names, in one thing that
        # the nodes of a shader depend on, and has to look as its own material says.
        left, right, other = (51, 102, 0, 128), (10, 230, 0, 128), (204, 153, 0, 255)
        lists = {"images": [self.inside(self.halves(*sides))["images"][0] for sides in ((left, right), (other, other))],
                 "samplers": [{}, {"wrapS": 33071, "wrapT": 33071}, {"magFilter": 9728}],
                 "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}, {"source": 0, "sampler": 1},
                              {"source": 0, "sampler": 2}]}

        def look(colour=0, shine=0, shade=0, **more):
            return {**self.core(baseColorTexture={"index": colour}, metallicRoughnessTexture={"index": shine}),
                    "occlusionTexture": {"index": shade}, **more}

        def glass(**more):
            return look(extensions={"KHR_materials_transmission": {"transmissionFactor": 1, **more}})
        old = {"diffuseTexture": {"index": 0}, "specularGlossinessTexture": {"index": 0}}
        dark, first = 0.148, ([51, 102, 0, 255], 51, 102)
        # what the maps hold of the part (colour, occlusion, roughness), and how light a floor under it is
        cases = {
            "the measure": (look(), *first, dark),
            "another colour picture": (look(colour=1), [204, 153, 0, 255], 51, 102, None),
            "another picture of values": (look(shine=1), [51, 102, 0, 255], 51, 153, None),
            "another occlusion picture": (look(shade=1), [51, 102, 0, 255], 204, 102, None),
            "the old kind of material": (look(extensions={"KHR_materials_pbrSpecularGlossiness": old}),
                                         [51, 102, 0, 255], 51, 127, None),
            "a picture that stops at its edge": (look(shine=2), [51, 102, 0, 255], 51, 230, None),
            "a picture with sharp pixels": (look(shine=3), None, None, 230, None),
            "see-through": (look(alphaMode="BLEND"), [51, 102, 0, 128], 51, 102, dark + (1 - dark) * 127 / 255),
            "cut and not see-through": (look(alphaMode="MASK"), [51, 102, 0, 128], 51, 102, dark),
            "glass": (glass(), *first, 1),
            "glass with a picture": (glass(transmissionTexture={"index": 0}), *first, dark + (1 - dark) * 0.2),
            "glass with another picture": (glass(transmissionTexture={"index": 1}), *first, dark + (1 - dark) * 0.8)}
        roofs, floors, under = [], [], {}         # under: the mesh of the floor below each part that has one
        for number, (name, (skin, *_, light)) in enumerate(cases.items()):
            # past the edge of the picture; for the sharp one a quarter of a pixel beside the line between its halves
            across = 1.5 + 0.25 / 64 if "sharp" in name else 1.25
            roofs.append((plate(0.2, 1, 2 * number), skin, {"TEXCOORD_0": np.tile((across, 0.5), (6, 1))}))
            if light is not None:
                under[name] = len(cases) + len(floors)
                floors.append((plate(0, 1, 2 * number), {}))
        result = self.bake(self.scene(*roofs, *floors, **lists), layout="new")
        maps, seen = self.maps(result), self.texels(result)
        for number, (name, (_, colour, shade, rough, light)) in enumerate(cases.items()):
            with self.subTest(name=name):
                own = seen.mesh == number
                for key, want in (("base_color", colour), ("occlusion", shade), ("roughness", rough)):
                    if want is not None:
                        found = maps[key][seen.row[own], seen.column[own]]
                        np.testing.assert_allclose(found, np.broadcast_to(want, found.shape), atol=1, err_msg=key)
                if light is not None:
                    inner = (seen.mesh == under[name]) & (abs(seen.point[:, [0, 2]] - 2 * number) < 0.2).all(1)
                    found = maps["occlusion"][seen.row[inner], seen.column[inner]] / 255
                    self.assertAlmostEqual(found.mean(), light, delta=0.06)

    def test_one_clear_part_is_enough_to_keep_the_opacity(self):
        result = self.bake(self.scene((plate(0), self.clear(0.2)), (plate(1), {})))     # the last part is solid
        colour, seen = self.maps(result)["base_color"], self.texels(result)
        self.assertEqual(colour.shape[2], 4)
        np.testing.assert_array_equal(colour[seen.row, seen.column, 3], np.where(seen.mesh == 0, 51, 255))

    def test_each_half_of_a_sparse_list_has_to_fit(self):
        with open(self.sparse_plate(3), encoding="utf-8") as f:
            sound = f.read()
        self.unwrap(self.save("whole.gltf", sound))
        for half, view, room in (("which rows", 3, 2), ("their values", 4, 24)):        # room for two rows of three
            with self.subTest(half=half), self.no_layout():
                model = json.loads(sound)
                model["bufferViews"][view]["byteLength"] = room
                self.stopped(self.save("half.gltf", json.dumps(model)), "model.unreadable")

    def test_a_pixel_of_the_margin_is_the_average_of_what_lies_around_it(self):
        adapter._load_blender()
        import bake
        rows = np.zeros((5, 5, 3), np.uint8)
        rows[1, 1], rows[1, 3], rows[0, 3] = 51, 204, 204
        there = rows[:, :, 0] > 0
        after = bake.grow(rows, there, 1)
        self.assertEqual(rows[1, 2].tolist(), [153] * 3)        # two of 204 and one of 51
        self.assertEqual(rows[1, 0].tolist(), [51] * 3)         # what nobody drew does not count
        self.assertEqual((after[1, 2], after[1, 0], after[4, 4], there.sum()), (True, True, False, 3))
        for how, middle in (("light", 188), ("plain", 128)):    # halfway between black and white, as light or as is
            rows = np.uint8([[[0] * 3, [7] * 3, [255] * 3]] * 3)
            bake.grow(rows, np.array([[True, False, True]] * 3), 1, how)
            self.assertEqual(rows[1, 1].tolist(), [middle] * 3)

    def test_the_margin_in_portions_is_that_of_the_whole_ring(self):
        adapter._load_blender()
        import bake
        rng, seen, numbers = np.random.default_rng(6), [], bake._numbers

        def counted(rows, how):
            seen.append(len(rows))
            return numbers(rows, how)
        # single pixels, strips two wide with gaps of three, and one piece that grows from ring to ring up to the edge
        strips, one = np.broadcast_to(np.arange(40) % 5 < 2, (40, 40)), np.zeros((40, 40), bool)
        one[3:9, 30:] = True
        for name, there in (("pixels", rng.random((40, 40)) < 0.03), ("strips", strips), ("one", one)):
            for how, deep in (("plain", 1), ("light", 3), ("bumps", 3)):
                # what is not there holds other values, and nobody may read them
                rows = rng.integers(0, 256, (40, 40, deep), np.uint8)
                whole, parts = rows.copy(), rows.copy()
                want = bake.grow(whole, there, 5, how)
                with self.subTest(name=name, how=how), mock.patch.object(bake, "MOST_RING", 7), \
                        mock.patch.object(bake, "_numbers", counted):
                    del seen[:]
                    np.testing.assert_array_equal(bake.grow(parts, there, 5, how), want)
                    np.testing.assert_array_equal(parts, whole)
                    self.assertLessEqual(max(seen), 7)
                    self.assertEqual(sum(seen), (want & ~there).sum())          # each pixel once
        with mock.patch.object(bake, "_numbers", counted):
            del seen[:]
            bake.grow(rng.integers(0, 256, (1000, 1000, 1), np.uint8),
                      np.broadcast_to(np.arange(1000) % 4 < 2, (1000, 1000)), 1)
        self.assertEqual((sum(seen), max(seen) <= 2 ** 18), (500_000 - 1000, True))

    def squares(self, size, starts, side):
        """A map of squares in random colours, which one is at each pixel, or -1 between them, and their colours.

        The pixels between them hold that of the last one, so that a fill which reads them goes wrong."""
        piece = np.full((size, size), -1)
        for number, (top, left) in enumerate(itertools.product(starts, starts)):
            piece[top:top + side, left:left + side] = number
        colours = np.random.default_rng(0).integers(0, 256, (piece.max() + 1, 3), np.uint8)
        return colours[piece], piece, colours

    def test_a_small_copy_of_a_map_keeps_the_colours_of_its_pieces(self):
        # from far away a viewer reads small copies of a map, in which the empty area runs into the pieces
        adapter._load_blender()
        import bake
        rows, piece, colours = self.squares(256, range(2, 250, 50), 40)
        bake.fill(rows, piece >= 0, "light")
        small = bake._bytes(self.light(rows).reshape(16, 16, 16, 16, 3).mean((1, 3)), "light").astype(int)
        y, x = np.nonzero(piece >= 0)
        self.assertLess(abs(small[y // 16, x // 16] - colours[piece[y, x]]).mean(), 5)     # 17 with one average colour
        for size in (128, 129, 200, 300):       # also an odd one, and one that is halved to an odd one
            with self.subTest(size=size):
                rows, piece, colours = self.squares(size, range(3, size, 28), 20)
                bake.fill(rows, piece >= 0, "light")
                blocks = np.pad(piece, (0, size % 2), constant_values=-1)
                blocks = blocks.reshape(len(blocks) // 2, 2, -1, 2).max((1, 3))
                near = blocks.repeat(2, 0).repeat(2, 1)[:size, :size]       # the squares are further apart than this
                self.assertGreater(((piece < 0) & (near >= 0)).sum(), 200)
                np.testing.assert_array_equal(rows[near >= 0], colours[near[near >= 0]])

    def test_the_empty_area_is_averaged_as_what_it_holds(self):
        adapter._load_blender()
        import bake

        def filled(upper, how):
            """The colour of the lower half, which is empty, below these pixels."""
            rows = np.full((len(upper[0]),) * 2 + (3,), 99, np.uint8)
            rows[:len(upper)] = upper
            there = np.arange(len(rows)) < len(upper)
            bake.fill(rows, there[:, None].repeat(len(rows), 1), how)
            self.assertEqual(rows[:len(upper)].tolist(), np.array(upper).tolist())
            return np.unique(rows[len(upper):].reshape(-1, 3), axis=0).tolist()

        def bumps(*directions):
            return bake._bytes(np.float32(directions), "bumps")
        for how, middle in (("light", 188), ("plain", 128)):
            self.assertEqual(filled([[[255] * 3, [0] * 3]], how), [[middle] * 3])
        left, right, flat = (-0.6, 0, 0.8), (0.6, 0, 0.8), [128, 128, 255]
        self.assertEqual(bumps((0, 0, 1), right).tolist(), [flat, [204, 128, 230]])
        with np.errstate(divide="raise", invalid="raise"):      # numpy would only print a warning
            for two in (bumps(right, left), bumps((1, 0, 0), (-1, 0, 0))):
                self.assertEqual(filled([two], "bumps"), [flat])
                rows = np.uint8([[two[0], [0] * 3, two[1]]] * 3)
                bake.grow(rows, np.array([[True, False, True]] * 3), 1, "bumps")
                self.assertEqual(rows[1, 1].tolist(), flat)
            # the average of two that lean apart is short, and counts as much as that of two alike: (0, 0, 1) and right
            found = filled([bumps(left, right, right, right)] * 2, "bumps")
            np.testing.assert_allclose(found, bumps((0.6, 0, 1.8)), atol=1)
        random = np.random.default_rng(0)
        there = random.random((64, 64)) < 0.5
        rows = bake._bytes(random.normal(size=(64, 64, 3)).astype(np.float32), "bumps")
        bake.fill(rows, there, "bumps")
        np.testing.assert_allclose(np.linalg.norm(rows[~there] / 127.5 - 1, axis=1), 1, atol=0.01)
        rows = np.zeros((4, 4, 1), np.uint8)
        self.assertEqual(np.unique(bake.fill(rows, rows[:, :, 0] > 0)).tolist(), [255])        # nothing shades there

    def test_a_mesh_that_is_not_shown_stands_as_its_node_stretches_it(self):
        house = [*plate(0), *plate(1)]          # the roof is one unit up, and a fifth of that where the mesh stands
        nodes = [{"mesh": 0}, {"mesh": 1, "scale": [1, 0.2, 1]}]
        parts = self.apart((plate(0), {}), (house, {}))
        seen = self.shade(self.scene(*parts, nodes=nodes, scenes=[{"nodes": [0]}]), quality="fast")
        floor = (seen.mesh == 1) & (seen.point[:, 1] < 0.1) & (abs(seen.point[:, [0, 2]] - 0.5) < 0.1).all(1)
        self.assertAlmostEqual(seen.value[floor].mean(), 0.382, delta=0.04)

    @shaded
    def test_a_face_one_step_wide_in_a_large_model_is_drawn(self):
        # so far from the origin that a step is nearly a millionth of the model, and the faces are no higher than that
        step = float(np.spacing(np.float32(8)))
        faces = [[(x, 8, 8), (x + step, 8, 8), (x, 8 + step, 8)] for x in (8, 9)]
        spots = [(x + left, y) for x in (0, 0.5) for left, y in ((0.05, 0.05), (0.45, 0.05), (0.05, 0.95))]
        path = self.scene((faces, self.core(baseColorFactor=[1, 0, 0, 1]), {"TEXCOORD_0": spots}))
        result = self.bake(path)
        self.assertEqual(result["mesh"]["props"]["layout"], "kept")
        self.assertEqual(self.maps(result)["base_color"][20, 10].tolist(), [255, 0, 0])

    def test_the_layout_of_a_shape_key_gets_the_name_of_the_layout_it_moves(self):
        first = np.array([(0, 0), (1, 0), (0, 1)])
        lists = {"P": self.packed(self.LEFT), "U": self.packed(first), "V": self.packed(first / 2),
                 "M": self.packed(first / 8)}
        primitive = {"attributes": {"POSITION": "P", "TEXCOORD_0": "U", "TEXCOORD_01": "V"},
                     "targets": [{"TEXCOORD_01": list(lists).index("M")}]}
        result = self.bake(self.assemble("key.gltf", lists, [primitive]))
        [part] = read_glb(result["mesh"]["path"])[0]["meshes"][0]["primitives"]
        self.assertEqual(sorted(part["attributes"]), ["POSITION", "TEXCOORD_0", "TEXCOORD_1"])
        self.assertEqual([sorted(target) for target in part["targets"]], [["TEXCOORD_1"]])

    def test_only_what_is_drawn_of_a_picture_can_lose_detail(self):
        small = np.reshape(plate(0), (-1, 3))[:, [0, 2]] * 0.1
        info, inside = {"index": 0}, self.inside(png("white", (1024, 1024)))
        line = [(0, 0), (1, 0), (0, 1)]
        # no number holds the area that this shows
        endless = {**info, "extensions": {"KHR_texture_transform": {"scale": [1e200, 1e200]}}}
        cases = {"the plate alone": (plate(0), small, info),
                 "a line over the whole picture": ([*plate(0), self.LINE], np.concatenate((small, line)), info),
                 "a picture repeated without an end": (plate(0), small, endless),
                 "a null in place of the picture": (plate(0), small * 10, {"index": None})}
        for name, (triangles, spots, picture) in cases.items():
            with self.subTest(name=name), np.errstate(over="ignore"):
                skin = self.core(baseColorTexture=picture)
                path = self.scene((triangles, skin, {"TEXCOORD_0": spots}), **inside)
                self.assertEqual(self.warned(path, layout="new"), [])


# The helpers of the unwrap come with their tests; run those once.
for name in [name for name in dir(test_adapter.UnwrapTests) if name.startswith("test_")]:
    setattr(BakeTests, name, None)


if __name__ == "__main__":
    unittest.main()
