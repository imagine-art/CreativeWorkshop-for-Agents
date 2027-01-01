"""Breaking models into pieces that move. Every result is read back from its file, without Blender.

    .cw/envs/blender/bin/python -I providers/blender/tests/test_shatter.py
"""
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import adapter  # noqa: E402

DEFAULTS = {"style": "burst", "play": "apart", "pieces": 12, "edges": "clean", "inside": "auto", "glow": 0.0, "seconds": 2.0, "hold": 0.5,
            "speed": 0.5, "force": 1.0, "gravity": 1.0, "seed": 1, "up": "auto"}
KINDS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
SIDES = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])     # left right bottom top back front


def box(low=(0, 0, 0), high=(1, 1, 1), skip=()):
    """The triangles of a box."""
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * np.subtract(high, low) + low
    return np.array([corners[side[list(part)]] for number, side in enumerate(SIDES) if number not in skip for part in ((0, 1, 2), (0, 2, 3))])


def ball(radius=1.0, middle=(0, 0, 0), rows=16):
    down, around = np.linspace(0, np.pi, rows + 1), np.linspace(0, 2 * np.pi, 2 * rows + 1)
    around[-1] = 0
    at = lambda i, j: np.array([np.sin(down[i]) * np.sin(around[j]), np.cos(down[i]), np.sin(down[i]) * np.cos(around[j])]) * radius + middle  # noqa: E731
    found = [(at(i, j), at(i + 1, j), at(i + 1, j + 1)) for i in range(rows) for j in range(2 * rows) if i < rows - 1]
    return np.array(found + [(at(i, j), at(i + 1, j + 1), at(i, j + 1)) for i in range(rows) for j in range(2 * rows) if i])


def volume(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return (a * np.cross(b, c)).sum() / 6


def area(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2


def turn(points, quaternion):
    ways, last = quaternion[:3], quaternion[3]
    return points + 2 * np.cross(ways, np.cross(ways, points) + last * points)


class Movie:
    """An animated GLB: the triangles of each piece, with everything that is stored on their corners, and where the piece is at any time."""

    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        length = struct.unpack("<I", data[12:16])[0]
        self.doc, self.data = json.loads(data[20:20 + length]), data[28 + length:]
        self.pieces = []
        for node in self.doc["nodes"]:
            parts = []
            for part in self.doc["meshes"][node["mesh"]]["primitives"]:
                rows = self.read(part["indices"]).ravel().astype(int)
                parts.append({name: self.read(number)[rows].reshape(-1, 3, WIDTHS[self.doc["accessors"][number]["type"]])
                              for name, number in part["attributes"].items()} | {"material": self.doc["materials"][part["material"]]})
            self.pieces.append(parts)
        self.animation, = self.doc["animations"]
        self.tracks = [{} for _ in self.pieces]
        for channel in self.animation["channels"]:
            sampler = self.animation["samplers"][channel["sampler"]]
            assert sampler.get("interpolation", "LINEAR") == "LINEAR"
            self.tracks[channel["target"]["node"]][channel["target"]["path"]] = self.read(sampler["input"]).ravel(), self.read(sampler["output"])
        self.length = max(times[-1] for track in self.tracks for times, _ in track.values())

    def read(self, number):
        entry = self.doc["accessors"][number]
        view, width, kind = self.doc["bufferViews"][entry["bufferView"]], WIDTHS[entry["type"]], KINDS[entry["componentType"]]
        assert "byteStride" not in view
        rows = np.frombuffer(self.data, kind, entry["count"] * width, view.get("byteOffset", 0) + entry.get("byteOffset", 0)).reshape(-1, width)
        return rows / np.iinfo(kind).max if entry.get("normalized") else rows.astype(float) if kind == np.float32 else rows

    def picture(self, number=0):
        view = self.doc["bufferViews"][self.doc["images"][number]["bufferView"]]
        return self.data[view.get("byteOffset", 0):][:view["byteLength"]]

    def place(self, piece, seconds):
        found = []
        for name, plain in (("translation", (0, 0, 0)), ("rotation", (0, 0, 0, 1))):
            times, values = self.tracks[piece].get(name, ([0.0], [self.doc["nodes"][piece].get(name, plain)]))
            found.append(np.array([np.interp(seconds, times, column) for column in np.transpose(values)]))
        return found[0], found[1] / np.linalg.norm(found[1])

    def at(self, seconds, only=None):
        """The triangles of each piece where they are at this time; only the outside or the inside if wanted."""
        moved = []
        for number, parts in enumerate(self.pieces):
            place, quaternion = self.place(number, seconds)
            chosen = [part["POSITION"] for part in parts if only is None or part["material"]["name"].startswith("inside") == (only == "inside")]
            moved.append(turn(np.concatenate(chosen).reshape(-1, 3), quaternion).reshape(-1, 3, 3) + place if chosen else np.zeros((0, 3, 3)))
        return moved

    def middles(self, seconds):
        return np.array([self.place(number, seconds)[0] for number in range(len(self.pieces))])


class ShatterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="{piece} #1 ")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_mirrored_texture_tiles_fold_in_both_directions(self):
        import bpy
        import shatter

        mesh = bpy.data.meshes.new("triangle")
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(0, 0, 0), (0, 1, 0), (1, 1, 0)], [], [(0, 1, 2)])
        layer = mesh.uv_layers.new()
        material = bpy.data.materials.new("sample")
        self.addCleanup(bpy.data.materials.remove, material)
        material.use_nodes = True
        texture = material.node_tree.nodes.new("ShaderNodeTexImage")
        for mode, uv, expected in (("MIRROR", (1.25, -0.25), (0.75, 0.25)),
                                   ("MIRROR", (-2.5, 2.75), (0.5, 0.75)),
                                   ("MIRROR", (1, -2), (1, 0)),
                                   ("REPEAT", (1.25, -0.25), (0.25, 0.75)),
                                   ("EXTEND", (1.25, -0.25), (1, 0))):
            texture.extension = mode
            for corner in layer.data:
                corner.uv = uv
            np.testing.assert_allclose(shatter._places(texture, mesh, [0]), [expected])

    def obj(self, *parts, name="model.obj", colours=None):
        """A model where no two triangles share a corner, each part in its own colour if there are any."""
        path = os.path.join(self.tmp, name)
        with open(path, "w") as f:
            if colours:
                with open(path[:-4] + ".mtl", "w") as m:
                    m.writelines(f"newmtl colour{number}\nKd {' '.join(map(str, colour))}\n" for number, colour in enumerate(colours))
                f.write(f"mtllib {name[:-4]}.mtl\n")
            start = 1
            for number, part in enumerate(parts):
                f.writelines("v {!r} {!r} {!r}\n".format(*point) for point in part.reshape(-1, 3).tolist())
                f.write(f"usemtl colour{number}\n" if colours else "")
                f.writelines(f"f {n} {n + 1} {n + 2}\n" for n in range(start, start + 3 * len(part), 3))
                start += 3 * len(part)
        return path

    def glb(self, triangles, name="model.glb", picture=None, uv=None, normals=None, node=None, material=None, colours=None, change=None):
        """The same as GLB, with a picture on it, with shading, or with a place of its own."""
        rows = {"POSITION": triangles, "NORMAL": normals, "TEXCOORD_0": uv, "COLOR_0": colours}
        chunks, attributes, accessors = [], {}, []
        for key, values in rows.items():
            if values is not None:
                values = np.asarray(values, np.float32).reshape(3 * len(triangles), -1)
                attributes[key] = len(chunks)
                accessors.append({"bufferView": len(chunks), "componentType": 5126, "count": len(values), "type": f"VEC{values.shape[1]}",
                                  "min": values.min(0).tolist(), "max": values.max(0).tolist()})
                chunks.append(values.tobytes())
        doc = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, **(node or {})}],
               "materials": [{"name": "skin", "pbrMetallicRoughness": {"metallicFactor": 0}, **(material or {})}],
               "meshes": [{"primitives": [{"attributes": attributes, "material": 0}]}], "accessors": accessors}
        if picture is not None:
            doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0, **(change or {})}
            doc.update(textures=[{"source": 0}], images=[{"bufferView": len(chunks), "mimeType": "image/png"}])
            chunks.append(picture + b"\0" * (-len(picture) % 4))
        ends = np.cumsum([0] + [len(chunk) for chunk in chunks]).tolist()
        doc.update(buffers=[{"byteLength": ends[-1]}], bufferViews=[{"buffer": 0, "byteOffset": start, "byteLength": end - start} for start, end in zip(ends, ends[1:])])
        head, body = json.dumps(doc).encode(), b"".join(chunks)
        head += b" " * (-len(head) % 4)
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(head) + len(body)) + struct.pack("<II", len(head), 0x4E4F534A) + head)
            f.write(struct.pack("<II", len(body), 0x004E4942) + body)
        return path

    def shatter(self, model, **settings):
        path = model if isinstance(model, str) else self.obj(model)
        out = tempfile.mkdtemp(dir=self.tmp)
        made = adapter.shatter_model(path, {**DEFAULTS, **settings}, out)["mesh"]
        self.assertEqual(os.listdir(out), [os.path.basename(made["path"])])
        movie = Movie(made["path"])
        movie.path = made["path"]
        self.assertEqual(made["props"], {"pieces": len(movie.pieces), "seconds": {**DEFAULTS, **settings}["seconds"], "format": "glb"})
        self.assertAlmostEqual(movie.length, {**DEFAULTS, **settings}["seconds"], 4)
        return movie

    def refuses(self, code, model, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaises(adapter.Stop) as caught:
            adapter.shatter_model(model if isinstance(model, str) else self.obj(model), {**DEFAULTS, **settings}, out)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(os.listdir(out), [])

    def solid(self, movie):
        """Every piece encloses its inside and is shaded from the front."""
        for parts in movie.pieces:
            piece = np.concatenate([part["POSITION"] for part in parts])
            names = np.unique(piece.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
            edges = np.concatenate([names[:, [0, 1]], names[:, [1, 2]], names[:, [2, 0]]])
            edges = edges[edges[:, 0] != edges[:, 1]]
            _, which = np.unique(np.sort(edges, 1), axis=0, return_inverse=True)
            self.assertFalse(np.bincount(which.ravel(), np.where(edges[:, 0] < edges[:, 1], 1, -1)).any(), "a piece has a hole")
            self.assertGreater(volume(piece), 0)
            shades = np.concatenate([part["NORMAL"] for part in parts])
            facing = np.cross(piece[:, 1] - piece[:, 0], piece[:, 2] - piece[:, 0])[:, None]
            behind = (shades * facing).sum(2).min(1) < 0
            self.assertLess(area(piece[behind]) if behind.any() else 0, area(piece) / 1000, "faces are shaded from behind")

    def whole(self, movie, seconds, model, size=1.0):
        """At this time the pieces are solid, fill the model without a gap, and look like it from the outside."""
        self.solid(movie)
        pieces = movie.at(seconds)
        every, outside = np.concatenate(pieces), np.concatenate(movie.at(seconds, "outside"))
        self.assertAlmostEqual(volume(every) / volume(model), 1, 3)
        self.assertAlmostEqual(area(outside) / area(model), 1, 3)
        np.testing.assert_allclose([every.min((0, 1)), every.max((0, 1))], [model.min((0, 1)), model.max((0, 1))], atol=1e-4 * size)

    def test_the_pieces_are_solid_and_fit_together(self):
        for edges in ("clean", "rough"):
            for name, model in (("box", box((-2, 0, 1), (3, 1, 2))), ("ball", ball(3, (5, 0, -2)))):
                with self.subTest(edges=edges, model=name):
                    movie = self.shatter(model, edges=edges, pieces=30)
                    self.assertEqual(len(movie.pieces), 30)
                    self.whole(movie, 0, model, 5)
                    self.whole(movie, 0.5, model, 5)
                    sizes = np.array([volume(piece - piece[0, 0]) for piece in movie.at(0)])
                    self.assertGreater(sizes.max() / sizes.min(), 2)        # not as if from a machine

    def test_a_rough_break_is_not_flat(self):
        for edges in ("clean", "rough"):
            inner = np.concatenate(self.shatter(box(), edges=edges, pieces=4).at(0, "inside"))
            ways = np.cross(inner[:, 1] - inner[:, 0], inner[:, 2] - inner[:, 0])
            ways = (ways / np.linalg.norm(ways, axis=1, keepdims=True)).round(2)
            self.assertEqual(len(np.unique(ways, axis=0)) > 100, edges == "rough")

    def test_first_it_stands_then_it_bursts_and_lands(self):
        model = box((-1, 0, -1), (1, 2, 1))
        movie = self.shatter(model, pieces=20, seconds=5, hold=1, speed=1)
        start = movie.middles(0)
        np.testing.assert_allclose(movie.middles(1), start, atol=1e-5)
        far = [np.linalg.norm(movie.middles(1 + n / 10) - (0, 1, 0), axis=1).mean() for n in range(4)]
        self.assertEqual(sorted(far), far)
        self.assertGreater(far[-1], far[0] * 1.5)
        self.assertGreater(movie.middles(1.2)[:, 2].mean(), start[:, 2].mean() + 0.1)       # towards the viewer
        for seconds in np.linspace(1, 5, 9):
            self.assertGreater(np.concatenate(movie.at(seconds))[..., 1].min(), -1e-3)      # on the ground, not in it
        np.testing.assert_allclose(movie.middles(5), movie.middles(4.9), atol=0.05)         # at rest
        self.assertLess(movie.middles(5)[:, 1].mean(), 0.6)

    def test_backwards_it_forms_the_model(self):
        model = ball()
        movie = self.shatter(model, play="together", hold=0.4)
        self.assertGreater(np.abs(movie.middles(0) - movie.middles(2)).max(), 0.5)
        for seconds in (1.6, 2):
            self.whole(movie, seconds, model)

    def test_a_loop_ends_as_it_began(self):
        model = ball()
        movie = self.shatter(model, play="loop", hold=0.4)
        for seconds in (0, 0.4, 2):
            self.whole(movie, seconds, model)
        self.assertGreater(np.abs(movie.middles(1.2) - movie.middles(0)).max(), 0.5)
        np.testing.assert_allclose(movie.middles(0.7), movie.middles(1.7), atol=1e-4)       # there and back on the same way

    def test_a_dropped_model_falls_in_one_piece(self):
        model = box((-1, 0, -1), (1, 2, 1))
        movie = self.shatter(model, style="drop", hold=0.2, seconds=4)
        start = movie.middles(0)
        for seconds in (0.3, 0.5, 0.8):
            fallen = 9.81 / 2 * (0.5 * (seconds - 0.2)) ** 2        # at half the speed of real life
            np.testing.assert_allclose(movie.middles(seconds), start - (0, fallen, 0), atol=0.01)
        end = np.concatenate(movie.at(4))
        self.assertAlmostEqual(end[..., 1].min(), -0.72, delta=0.02)
        self.assertGreater(np.ptp(end[..., 0]), 2.5)

    def test_crumbling_starts_at_the_top_and_wind_at_the_right(self):
        for style, axis in (("crumble", 1), ("wind", 0)):
            with self.subTest(style=style):
                movie = self.shatter(box((0, 0, 0), (2, 2, 0.4)), style=style, pieces=40, seconds=3, hold=0)
                start = movie.middles(0)
                early = np.linalg.norm(movie.middles(0.7) - start, axis=1) > 0.02
                self.assertTrue(early.any() and not early.all())
                self.assertGreater(start[early, axis].min(), start[~early, axis].mean())
                gone = np.linalg.norm(movie.middles(3) - start, axis=1) > 0.02
                if style == "crumble":      # the lowest pieces lie on the ground already and can stay there
                    self.assertTrue(gone[start[:, 1] > 1].all())
                    self.assertLess(movie.middles(3)[:, 1].mean(), start[:, 1].mean() / 2)
                else:
                    self.assertTrue(gone.all())
        self.assertGreater(movie.middles(3)[:, 0].mean(), start[:, 0].mean() + 1)

    def test_the_wind_carries_a_thin_model_as_far_as_a_solid_one(self):
        ways = []
        for skip in ((), (3,)):         # a block, and a box without a lid
            movie = self.shatter(box((0, 0, 0), (2, 2, 2), skip=skip), style="wind", pieces=30, seconds=3, hold=0)
            ways.append(np.median(np.linalg.norm(movie.middles(3) - movie.middles(0), axis=1)))
        self.assertLess(ways[1], ways[0] * 2)
        self.assertGreater(ways[1], ways[0] / 2)

    def test_without_gravity_there_is_no_ground(self):
        movie = self.shatter(ball(), gravity=0, speed=1)
        self.assertLess(movie.middles(2)[:, 1].min(), -1.5)
        early, late = (movie.middles(seconds + 0.1) - movie.middles(seconds) for seconds in (1.0, 1.8))
        np.testing.assert_allclose(late, early, atol=0.02)
        still = self.shatter(ball(), gravity=0, force=0)
        np.testing.assert_allclose(still.middles(2), still.middles(0), atol=5e-3)

    def test_force_and_speed(self):
        near, far = (np.abs(self.shatter(ball(), force=force, gravity=0).middles(1) - (0, 0, 0)).max() for force in (0.5, 2))
        self.assertGreater(far, near * 2)
        slow, fast = (self.shatter(ball(), speed=speed, gravity=0, pieces=2) for speed in (0.25, 0.5))
        np.testing.assert_allclose(slow.middles(1.5), fast.middles(1), atol=0.02)

    def test_without_a_push_nothing_moves(self):
        """If the shapes that the physics works with overlapped, it would fling the pieces apart by itself."""
        inside_out = ball(0.9)[:, ::-1]
        model = np.concatenate([ball(), inside_out, ball(0.6), box((1.5, -1, -1), (3, 1, 1)), box((1.1, -1, -1), (3, -0.9, 1))])
        for edges in ("clean", "rough"):
            movie = self.shatter(model, pieces=10, edges=edges, force=0, gravity=0)
            self.assertGreater(len(movie.pieces), 10)
            np.testing.assert_allclose(movie.middles(2), movie.middles(0), atol=0.02)

    def test_the_same_seed_breaks_it_the_same_way(self):
        def data(**settings):
            with open(self.shatter(path, edges="rough", **settings).path, "rb") as f:
                return f.read()
        path = self.obj(ball(), box((2, 0, 0), (3, 1, 1), skip=(3,)))
        first = data()
        self.assertEqual(data(), first)
        self.assertNotEqual(data(seed=2), first)

    def test_it_keeps_its_picture_and_shading(self):
        shades = np.zeros((64, 64, 3), np.uint8)
        shades[:, :, 0], shades[:, :, 1] = np.linspace(0, 255, 64), np.linspace(0, 255, 64)[:, None]
        with io.BytesIO() as held:
            Image.fromarray(shades).save(held, "PNG")
            picture = held.getvalue()
        model = ball()
        uv = model[..., :2] / 2.2 + 0.5
        movie = self.shatter(self.glb(model, picture=picture, uv=uv, normals=model), pieces=20)
        self.assertEqual(movie.picture()[:len(picture)], picture)
        outer, inner = ([part for piece in movie.pieces for part in piece if part["material"]["name"].startswith("inside") == hidden] for hidden in (False, True))
        middles = movie.middles(0)
        for number, piece in enumerate(movie.pieces):
            for part in piece:
                points = part["POSITION"] + middles[number]
                if part["material"]["name"] == "skin":
                    np.testing.assert_allclose(part["TEXCOORD_0"], points[..., :2] / 2.2 + 0.5, atol=2e-3)
                    np.testing.assert_allclose(part["NORMAL"], points / np.linalg.norm(points, axis=2, keepdims=True), atol=0.03)
                else:       # the colour near the outside is that of the outside
                    rim = np.linalg.norm(points, axis=2) > 0.994
                    seen = ((points[..., 0] / 2.2 + 0.5) * 255 / 255).clip(0, 1)
                    light = np.where(seen <= 0.04045, seen / 12.92, ((seen + 0.055) / 1.055) ** 2.4)
                    np.testing.assert_allclose(part["COLOR_0"][rim][:, 0], light[rim], atol=0.06)
        self.assertTrue(outer and inner)
        for part in outer:
            self.assertTrue((part.get("COLOR_0", np.ones(1)) == 1).all())       # nothing darkens the picture
        self.assertNotIn("baseColorTexture", inner[0]["material"]["pbrMetallicRoughness"])

    def test_colours_go_all_the_way_through(self):
        red, blue = (0.8, 0.1, 0.1), (0.1, 0.1, 0.7)
        movie = self.shatter(self.obj(box((0, 0, 0), (1, 1, 1)), box((1, 0, 0), (2, 1, 1)), colours=(red, blue)), pieces=16)
        for triangles, part in ((part["POSITION"] + movie.middles(0)[number], part) for number, piece in enumerate(movie.pieces) for part in piece):
            shade = part["material"]["pbrMetallicRoughness"]["baseColorFactor"]
            np.testing.assert_allclose(shade[:3], red if triangles[..., 0].mean() < 1 else blue, atol=0.01)
        joined = [piece for piece in movie.pieces if len({part["material"]["name"] for part in piece}) == 4]
        self.assertTrue(joined)         # what touches stays together, as if it were glued

    def test_solids_that_share_a_side_an_edge_or_a_corner_stay_solid(self):
        bricks = [box((x, y, z), (x + 1, y + 1, z + 1)) for x in range(2) for y in range(2) for z in range(2) if (x, y, z) != (1, 1, 1)]
        for name, model in (("wall", np.concatenate(bricks)), ("edge", np.concatenate([box(), box((1, 1, 0), (2, 2, 1))])),
                            ("corner", np.concatenate([box(), box((1, 1, 1), (2, 2, 2))]))):
            with self.subTest(meets=name):
                self.whole(self.shatter(model, pieces=9), 0, model, 2)

    def test_parts_that_run_through_each_other_are_untangled(self):
        red, blue = (0.8, 0.1, 0.1), (0.1, 0.1, 0.7)
        large, small = box((0, 0, 0), (1, 1, 1)), box((0.5, 0.25, 0.25), (1.5, 0.75, 0.75))
        movie = self.shatter(self.obj(large, small, colours=(red, blue)), pieces=16)
        self.assertAlmostEqual(sum(volume(piece - piece[0, 0]) for piece in movie.at(0)), 1.125, 3)        # what both filled counts once
        for number, piece in enumerate(movie.pieces):
            for part in piece:
                middle = (part["POSITION"] + movie.middles(0)[number]).mean(1)
                if ((middle > (0.51, 0.26, 0.26)) & (middle < (1.49, 0.74, 0.74))).all(1).any():         # the smaller one keeps the place
                    np.testing.assert_allclose(part["material"]["pbrMetallicRoughness"]["baseColorFactor"][:3], blue, atol=0.01)
        for small, together in ((box(), 1), (box((0, 0, 0), (0.5, 0.5, 0.5)), 1), (box((0, 0, 0), (1, 1, 2)), 2)):      # the same twice, and one within the other
            pieces = self.shatter(self.obj(large, small), pieces=8).at(0)
            self.assertAlmostEqual(sum(volume(piece - piece[0, 0]) for piece in pieces), together, 3)

    def test_parts_that_end_flush_leave_no_skin(self):
        """Several sides of these boxes lie in the same plane. Taken out of each other exactly, they would leave a skin without a thickness."""
        lows, sizes = [(0, 3, 3), (2, 2, 2), (0, 3, 3), (0, 1, 3)], [(3, 1, 2), (2, 2, 1), (1, 3, 3), (3, 3, 2)]
        model, filled = [], np.zeros((8, 8, 8), bool)
        for low, size in zip(lows, sizes):
            model.append(box(low, np.add(low, size)))
            filled[tuple(slice(start, start + long) for start, long in zip(low, size))] = True
        movie = self.shatter(np.concatenate(model), pieces=6)
        self.solid(movie)
        self.assertAlmostEqual(sum(volume(piece - piece[0, 0]) for piece in movie.at(0)), filled.sum(), 2)

    def test_faces_folded_flat_are_left_out(self):
        """The export keeps only one of two faces on the same corners, which would leave a hole."""
        adapter._load_blender()
        import shatter
        kept = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3), (4, 5, 0)]
        mesh = adapter.bpy.data.meshes.new("folded")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0)], [], [*kept, (4, 5, 6, 7), (7, 6, 5, 4)])
        shatter._drop_folds(mesh)
        self.assertEqual([tuple(face.vertices) for face in mesh.polygons], kept)

    def test_other_ways_to_colour_a_model(self):
        """A picture that is moved on the model, colours on its corners, and a material that no light changes."""
        stripes = np.zeros((8, 64, 3), np.uint8)
        stripes[:, :32], stripes[:, 32:] = (255, 0, 0), (0, 0, 255)
        with io.BytesIO() as held:
            Image.fromarray(stripes).save(held, "PNG")
            picture = held.getvalue()
        model = box()
        moved = {"extensions": {"KHR_texture_transform": {"offset": [0.75, 0], "scale": [0.5, 1]}}}       # blue on the left, red on the right
        ends = np.where(model[..., :1] < 0.5, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        for name, settings in (("moved", {"picture": picture, "uv": model[..., :2], "change": moved}), ("corners", {"colours": ends})):
            with self.subTest(way=name):
                movie, found = self.shatter(self.glb(model, name + ".glb", **settings), pieces=30), set()
                for number, piece in enumerate(movie.pieces):
                    for part in (part for part in piece if name == "corners" or part["material"]["name"].startswith("inside")):
                        points = part["POSITION"] + movie.middles(0)[number]
                        rim = (np.abs(points - 0.5) > 0.4999).any(2)
                        if name == "corners":       # from one end to the other they change evenly
                            np.testing.assert_allclose(part["COLOR_0"][rim][:, 0], points[rim][:, 0], atol=0.02)
                        for side, here, shade in (("left", rim & (points[..., 0] < 0.2), (0, 0, 1)), ("right", rim & (points[..., 0] > 0.8), (1, 0, 0))):
                            if here.any():
                                found.add(side)
                                np.testing.assert_allclose(part["COLOR_0"][here][:, :3], np.tile(shade, (here.sum(), 1)), atol=0.25)
                self.assertEqual(found, {"left", "right"})
        plain = {"pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.6, 0.2, 1]}, "extensions": {"KHR_materials_unlit": {}}}
        movie = self.shatter(self.glb(model, "unlit.glb", material=plain))
        shades = [part["material"]["pbrMetallicRoughness"]["baseColorFactor"] for piece in movie.pieces for part in piece]
        np.testing.assert_allclose(shades, np.tile((0.1, 0.6, 0.2, 1), (len(shades), 1)), atol=1e-3)

    def test_a_chosen_colour_that_glows(self):
        movie = self.shatter(ball(), inside="#ff8000", glow=3)
        inner = [part["material"] for piece in movie.pieces for part in piece if part["material"]["name"] == "inside"]
        self.assertGreaterEqual(len(inner), len(movie.pieces))
        orange = (1, 0.2159, 0)
        np.testing.assert_allclose(inner[0]["pbrMetallicRoughness"]["baseColorFactor"][:3], orange, atol=1e-3)
        strength = inner[0]["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"]
        np.testing.assert_allclose(np.array(inner[0]["emissiveFactor"]) * strength, np.array(orange) * 3, atol=1e-2)
        self.refuses("settings.unknown-color", ball(), inside="nocolour")

    def test_a_surface_without_an_inside_breaks_like_a_shell(self):
        sheet = box((0, 0, 0), (4, 2, 1), skip=(0, 1, 2, 3, 4))
        for name, model in (("sheet", sheet), ("bowl", box((0, 0, 0), (4, 2, 2), skip=(3,)))):
            with self.subTest(model=name):
                movie = self.shatter(model, pieces=20)
                pieces = movie.at(0)
                self.assertGreaterEqual(len(pieces), 20)
                every = np.concatenate(pieces)
                thick = volume(every - every[0, 0]) / area(model)
                self.assertAlmostEqual(thick, 0.024, delta=0.003)       # of a model 4 long
                np.testing.assert_allclose(every.max((0, 1)), model.max((0, 1)), atol=1e-3)

    def test_small_holes_do_not_make_it_hollow(self):
        model = ball(rows=40)
        holed = np.delete(model, 1700, 0)
        movie = self.shatter(holed)
        self.assertAlmostEqual(sum(volume(piece - piece[0, 0]) for piece in movie.at(0)) / volume(model), 1, 3)

    def test_what_is_hollow_stays_hollow_and_inside_out_is_turned(self):
        inner = box((1, 1, 1), (3, 3, 3))[:, ::-1]
        hollow = np.concatenate([box((0, 0, 0), (4, 4, 4)), inner])
        self.assertAlmostEqual(sum(volume(piece - piece[0, 0]) for piece in self.shatter(hollow).at(0)), 64 - 8, 2)
        self.whole(self.shatter(ball()[:, ::-1]), 0, ball())

    def test_the_outline_of_a_cartoon_figure_is_left_out(self):
        figure = np.concatenate([ball(), ball(1.05)[:, ::-1]])
        self.whole(self.shatter(self.glb(figure)), 0, ball())       # one-sided, so viewers see through its front
        self.assertAlmostEqual(np.concatenate(self.shatter(self.glb(figure, material={"doubleSided": True})).at(0)).max(), 1.05, 3)

    def test_parts_that_stand_apart_move_apart(self):
        model = np.concatenate([ball(1, (4 * n, 0, 0), 8) for n in range(5)])
        movie = self.shatter(model, pieces=2)
        self.assertEqual(len(movie.pieces), 5)
        for piece in movie.at(0):
            self.assertLess(np.ptp(piece, (0, 1))[0], 2.01)
        self.whole(movie, 0, model, 5)

    def test_a_crowd_of_crumbs_stays_with_larger_pieces(self):
        crumbs = [box(at, at + 0.004) for at in np.random.RandomState(3).uniform((1.2, 0, 0), (1.5, 1, 1), (400, 3))]
        movie = self.shatter(np.concatenate([box(), *crumbs]), pieces=10)
        self.assertLessEqual(len(movie.pieces), 40)
        self.assertAlmostEqual(np.concatenate(movie.at(0))[..., 0].max(), max(crumb.max((0, 1))[0] for crumb in crumbs), 3)

    def test_size_place_and_direction_are_kept(self):
        for size in (1e-3, 1e4):
            with self.subTest(size=size):
                model = ball(size, (7 * size, 2 * size, 0))
                self.whole(self.shatter(model, pieces=5), 0, model, size)
        model = box((0, 0, 0), (1, 2, 3))
        placed = self.glb(model, node={"translation": [5, 6, 7], "scale": [2, 2, -2]})         # mirrored
        self.whole(self.shatter(placed), 0, (model * (2, 2, -2) + (5, 6, 7))[:, ::-1], 5)
        lying = self.shatter(self.obj(model), up="z")
        self.whole(lying, 0, np.stack([model[..., 0], model[..., 2], -model[..., 1]], 2), 3)
        self.whole(self.shatter(self.glb(model), up="z"), 0, np.stack([model[..., 0], model[..., 2], -model[..., 1]], 2), 3)

    def test_what_cannot_be_broken_is_refused(self):
        self.refuses("settings.no-time", ball(), seconds=1, hold=0.8)
        path = os.path.join(self.tmp, "dots.obj")
        with open(path, "w") as f:
            f.write("v 0 0 0\nv 1 0 0\nv 0 1 0\n")
        self.refuses("model.nothing-to-draw", path)
        self.refuses("model.unbreakable", np.array([[(0, 0, 0), (1, 0, 0), (2, 0, 0)]], float))         # no more than a line
        with open(path, "w") as f:
            f.write("solid nothing\n")
        self.refuses("model.unknown-kind", shutil.copy(path, os.path.join(self.tmp, "model.fbx")))


if __name__ == "__main__":
    unittest.main()
