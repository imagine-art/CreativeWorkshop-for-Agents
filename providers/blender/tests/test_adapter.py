"""Provider tests, run inside the tool's own isolated environment.

    .cw/envs/blender/bin/python -I providers/blender/tests/test_adapter.py
"""
import base64
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
import zipfile
from unittest import mock

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
CUBE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "mesh", "cube.obj")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402

sys.path.insert(0, HERE)
from test_remesh import RemeshTests  # noqa: E402,F401

SIZE = 96
SETTINGS = {"view": "front", "width": SIZE, "height": SIZE, "background": "transparent", "shadow": False, "up": "auto"}
CORNERS = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
# The triangle (0, 0, 0), (1, 0, 0), (0, 1, 0), packed by Blender on Windows, where it comes with Draco.
PACKED = base64.b64decode("RFJBQ08CAgEBAAAAAwEAAQAAAQf/AREB/wAAAQAJAwAAAgEBAQADA1UVrSoDBHCBMRAAAAAA/z8AAAAAAAAAAAAAAAAAgAAAgD8O")
SIDES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))      # left right bottom top back front


def box(low, high):
    return np.array(low) + CORNERS * (np.array(high) - low)


def png(colour, size=(4, 4)):
    data = io.BytesIO()
    Image.new("RGB", size, colour).save(data, "PNG")
    return data.getvalue()


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="{shot} #1 ")       # Blender gives braces and # a meaning of their own
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def save(self, name, data):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode())
        return path

    def obj(self, *boxes, name="model.obj", head=""):
        text = head + "".join(f"v {x} {y} {z}\n" for points in boxes for x, y, z in points)
        for number in range(len(boxes)):
            text += "".join("f " + " ".join(str(i + 1 + 8 * number) for i in side) + "\n" for side in SIDES)
        return self.save(name, text)

    def gltf(self, triangles, name="model.gltf", node=None, material=None, uvs=None, colours=None, **more):
        """A model of loose triangles, with its data inside."""
        points = np.asarray(triangles, "<f4").reshape(-1, 3)
        parts, attributes, accessors, views = [points.tobytes()], {"POSITION": 0}, [], []
        accessors.append({"bufferView": 0, "componentType": 5126, "count": len(points), "type": "VEC3",
                          "min": np.nan_to_num(points.min(0)).tolist(), "max": np.nan_to_num(points.max(0)).tolist()})
        for key, values, kind in (("TEXCOORD_0", uvs, "VEC2"), ("COLOR_0", colours, "VEC4")):
            if values is not None:
                attributes[key] = len(accessors)
                accessors.append({"bufferView": len(parts), "componentType": 5126, "count": len(points), "type": kind})
                parts.append(np.asarray(values, "<f4").tobytes())
        for part in parts:
            views.append({"buffer": 0, "byteOffset": sum(v["byteLength"] for v in views), "byteLength": len(part)})
        model = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, **(node or {})}],
                 "meshes": [{"primitives": [{"attributes": attributes, **({"material": 0} if material else {})}]}],
                 "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": sum(map(len, parts)), "uri":
                     "data:application/octet-stream;base64," + base64.b64encode(b"".join(parts)).decode()}], **more}
        if material:
            model["materials"] = [{"doubleSided": True, **material}]
        return self.save(name, json.dumps(model))

    def glb(self, doc, name="model.glb"):
        """A binary glTF holding only a JSON chunk, enough to check what files it points to."""
        data = json.dumps(doc).encode()
        data += b" " * (-len(data) % 4)
        chunk = struct.pack("<I", len(data)) + b"JSON" + data
        return self.save(name, struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk)

    def draw(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        result = adapter.render_still(path, {**SETTINGS, **settings}, out)["image"]
        self.assertEqual(os.listdir(out), ["image.png"])        # nothing half-made is left behind
        with Image.open(result["path"]) as image:
            self.assertEqual(image.size, (result["props"]["width"], result["props"]["height"]))
            return np.array(image.convert("RGBA")).astype(int)

    def refuse(self, path, code, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaises(adapter.Stop) as caught:
            adapter.render_still(path, {**SETTINGS, **settings}, out)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(os.listdir(out), [])
        self.assertNotIn("next to", caught.exception.fix)       # the engine hands over the model alone, so that would not help
        return str(caught.exception)

    def frame(self, picture):
        """The rows and columns the model covers: top, bottom, left, right."""
        rows, columns = np.nonzero(picture[..., 3] > 127)
        return rows.min(), rows.max(), columns.min(), columns.max()

    def test_the_model_fills_the_picture_without_touching_its_edge(self):
        for place, size in ((0, (0.0001, 0.0002, 0.0001)), (500, (3, 1, 2)), (0, (90000, 400000, 20000))):
            path = self.obj(box((place, place, place), np.add(place, size)))
            for view in adapter.VIEWS:
                with self.subTest(size=size, view=view):
                    top, bottom, left, right = self.frame(self.draw(path, view=view))
                    self.assertGreaterEqual(min(top, left, SIZE - 1 - bottom, SIZE - 1 - right), 1)
                    np.testing.assert_allclose((top + bottom, left + right), SIZE - 1, atol=3)
                    self.assertGreater(max(bottom - top, right - left), 0.75 * SIZE)

    def test_a_wide_picture_shows_a_tall_model_whole(self):
        picture = self.draw(self.obj(box((0, 0, 0), (1, 5, 1))), width=200, height=50)
        top, bottom, left, right = self.frame(picture)
        self.assertGreater(top, 0)
        self.assertLess(bottom, 49)
        self.assertAlmostEqual((left + right) / 2, 99.5, delta=3)

    def test_each_view_shows_its_own_side(self):
        # A small nose on one side of a body tells where the camera stands.
        body = box((-1, -1, -1), (1, 1, 1))
        nose = {"front": ((-0.2, -0.2, 1), (0.2, 0.2, 2)), "right": ((1, -0.2, -0.2), (2, 0.2, 0.2))}
        path = self.obj(body, box(*nose["right"]))
        top, bottom, left, right = self.frame(self.draw(path, view="front"))
        front = self.draw(path, view="front")
        middle = (bottom + top) // 2
        self.assertGreater(front[middle, right - 2, 3], 127)          # it points to the right from the front
        self.assertLess(front[top + 3, right - 2, 3], 127)
        back = self.draw(path, view="back")
        top, bottom, left, right = self.frame(back)
        self.assertGreater(back[(bottom + top) // 2, left + 2, 3], 127)
        self.assertLess(back[top + 3, left + 2, 3], 127)
        for view in ("left", "right"):                          # and straight at or away from the camera from the sides
            top, bottom, left, right = self.frame(self.draw(path, view=view))
            self.assertAlmostEqual(right - left, bottom - top, delta=2)

    def test_up_follows_the_kind_of_file(self):
        tall_y, tall_z = box((0, 0, 0), (1, 3, 1)), box((0, 0, 0), (1, 1, 3))

        def stl(points):
            faces = [points[list(t)] for a, b, c, d in SIDES for t in ((a, b, c), (a, c, d))]
            return b"\0" * 80 + struct.pack("<I", 12) + b"".join(struct.pack("<12fH", 0, 0, 0, *face.ravel(), 0) for face in faces)

        def ply(points):
            return ("ply\nformat ascii 1.0\nelement vertex 8\nproperty float x\nproperty float y\nproperty float z\n"
                    "element face 6\nproperty list uchar int vertex_indices\nend_header\n"
                    + "".join("%f %f %f\n" % tuple(p) for p in points) + "".join("4 %d %d %d %d\n" % side for side in SIDES))

        def triangles(points):
            return [points[list(t)] for a, b, c, d in SIDES for t in ((a, b, c), (a, c, d))]
        for name, path, up in (("obj", self.obj(tall_y), "auto"), ("stl", self.save("a.stl", stl(tall_z)), "auto"),
                               ("ply", self.save("a.ply", ply(tall_z)), "auto"), ("gltf", self.gltf(triangles(tall_y)), "auto"),
                               ("obj z", self.obj(tall_z, name="z.obj"), "z"), ("stl y", self.save("y.stl", stl(tall_y)), "y"),
                               ("ply y", self.save("y.ply", ply(tall_y)), "y"), ("gltf z", self.gltf(triangles(tall_z), "z.gltf"), "z")):
            with self.subTest(name=name):
                top, bottom, left, right = self.frame(self.draw(path, up=up))
                self.assertGreater(bottom - top, 2 * (right - left))

    def centre(self, picture):
        return picture[SIZE // 2 - 4:SIZE // 2 + 4, SIZE // 2 - 4:SIZE // 2 + 4].mean((0, 1))

    def wall(self, **more):
        return self.gltf([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 0), (1, 1, 0), (0, 1, 0)], **more)

    def test_colours_come_from_materials_pictures_and_painted_corners(self):
        flat = {"metallicFactor": 0, "roughnessFactor": 1}
        inside = "data:image/png;base64," + base64.b64encode(png((0, 0, 255))).decode()
        picture = {"images": [{"uri": inside}], "textures": [{"source": 0}]}
        uvs = [(0, 1), (1, 1), (1, 0), (0, 1), (1, 0), (0, 0)]
        ply = ("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\n"
               "property uchar green\nproperty uchar blue\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
               "0 0 0 255 0 0\n1 0 0 255 0 0\n0.5 0 1 255 0 0\n3 0 1 2\n")
        self.save("skin.mtl", "newmtl skin\nKd 0 0.8 0\n")
        for name, path, channel in (
                ("material", self.wall(material={"pbrMetallicRoughness": {**flat, "baseColorFactor": [1, 0, 0, 1]}}), 0),
                ("picture", self.wall(name="p.gltf", uvs=uvs, material={"pbrMetallicRoughness": {**flat, "baseColorTexture": {"index": 0}}}, **picture), 2),
                ("corners", self.wall(name="c.gltf", colours=[(0, 1, 0, 1)] * 6), 1),
                ("ply corners", self.save("c.ply", ply), 0),
                ("mtl", self.obj(box((0, 0, 0), (1, 1, 1)), head="mtllib skin.mtl\nusemtl skin\n"), 1)):
            with self.subTest(name=name):
                colour = self.centre(self.draw(path))
                others = [colour[i] for i in range(3) if i != channel]
                self.assertGreater(colour[channel], max(others) + 60, colour)

    def test_a_render_links_the_opacity_of_solid_corners_too(self):
        # Without the link, a few pixels of a still would come out one step different from what they were.
        path = self.save("solid.ply", "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
                                      "property float z\nproperty uchar red\nproperty uchar green\n"
                                      "property uchar blue\nelement face 1\nproperty list uchar int vertex_indices\n"
                                      "end_header\n0 0 0 255 0 0\n1 0 0 255 0 0\n0.5 0 1 255 0 0\n3 0 1 2\n")
        adapter._load_blender()
        adapter._stage(path, SETTINGS, (SIZE, SIZE), 1)
        skin = adapter.bpy.data.materials["clay"].node_tree.nodes["Principled BSDF"].inputs
        self.assertTrue(skin["Alpha"].is_linked)

    def test_missing_colours_and_pictures_are_named(self):
        cube = box((0, 0, 0), (1, 1, 1))
        self.assertIn("paint.mtl", self.refuse(self.obj(cube, head="mtllib paint.mtl\n"), "model.missing-files"))
        self.save("found.mtl", "newmtl a\nKd 1 1 1\nmap_Kd wood.png\n")
        self.assertIn("wood.png", self.refuse(self.obj(cube, head="mtllib found.mtl\nusemtl a\n"), "model.missing-files"))
        skin = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
        uvs = np.zeros((6, 2))
        for data in ("gone.png", "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nbroken").decode()):
            path = self.wall(material=skin, uvs=uvs, images=[{"uri": data, "name": "gone"}], textures=[{"source": 0}])
            self.assertIn("gone", self.refuse(path, "model.missing-files"))

    def test_only_files_inside_the_folder_are_allowed(self):
        base = self.tmp
        for ref in ("tex.png", "textures/wood.png", "./a.png", "data:image/png;base64,AAAA"):
            self.assertTrue(adapter._within(base, ref), ref)
        for ref in ("/etc/hostname", "../secret.png", "../../x.png", "..\\secret.png", "C:\\x.png",
                    "\\\\host\\share\\x.png", "file:///etc/hostname", "http://host/x.png", "a/../../x.png", "%2e%2e/x.png"):
            self.assertFalse(adapter._within(base, ref), ref)

    def test_a_model_may_not_pull_in_a_file_from_outside_its_folder(self):
        # A texture path that is absolute or climbs out of the folder would draw that file into the picture.
        skin = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
        uvs = np.zeros((6, 2))
        for where in ("/etc/hostname.png", "../secret.png", "..\\secret.png", "file:///etc/hostname"):
            with self.subTest(kind="gltf", where=where):
                path = self.wall(name="leak.gltf", material=skin, uvs=uvs, images=[{"uri": where}], textures=[{"source": 0}])
                self.assertIn("outside", self.refuse(path, "model.outside-files"))
        doc = {"asset": {"version": "2.0"}, "images": [{"uri": "/etc/hostname.png"}]}
        self.assertIn("outside", self.refuse(self.glb(doc), "model.outside-files"))
        for where in ("/etc/hostname.png", "../secret.png"):
            with self.subTest(kind="obj", where=where):
                self.save("leak.mtl", f"newmtl skin\nKd 1 1 1\nmap_Kd {where}\n")
                path = self.obj(box((0, 0, 0), (1, 1, 1)), name="leak.obj", head="mtllib leak.mtl\nusemtl skin\n")
                self.refuse(path, "model.outside-files")

    def test_light_and_cameras_in_the_file_change_nothing(self):
        lamp = {"extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 90000, "color": [1, 0, 0]}]}},
                "extensionsUsed": ["KHR_lights_punctual"], "scenes": [{"nodes": [0, 1, 2]}],
                "cameras": [{"type": "perspective", "perspective": {"yfov": 0.1, "znear": 0.1}}]}
        nodes = [{"mesh": 0}, {"translation": [0, 0, 9], "extensions": {"KHR_lights_punctual": {"light": 0}}}, {"camera": 0, "translation": [90, 0, 0]}]
        np.testing.assert_array_equal(self.draw(self.wall()), self.draw(self.wall(name="lit.gltf", nodes=nodes, **lamp)))

    def test_a_model_that_moves_by_itself_is_still_framed(self):
        # The movement belongs to the model; Blender would let it undo the size and place given here.
        times, sizes, places = (np.array(v, "<f4").tobytes() for v in ([0, 1], [(3, 3, 3), (1, 1, 1)], [(50, 0, 0), (0, 9, 0)]))
        still, path = self.draw(self.wall(name="still.gltf", node={"scale": [3, 3, 3]})), self.wall(name="moving.gltf")
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model["buffers"].append({"byteLength": 56, "uri": "data:;base64," + base64.b64encode(times + sizes + places).decode()})
        for start, length, kind, more in ((0, 8, "SCALAR", {"min": [0], "max": [1]}), (8, 24, "VEC3", {}), (32, 24, "VEC3", {})):
            model["accessors"].append({"bufferView": len(model["bufferViews"]), "componentType": 5126, "count": 2, "type": kind, **more})
            model["bufferViews"].append({"buffer": 1, "byteOffset": start, "byteLength": length})
        times = len(model["accessors"]) - 3
        model["animations"] = [{"samplers": [{"input": times, "output": times + 1}, {"input": times, "output": times + 2}],
                                "channels": [{"sampler": i, "target": {"node": 0, "path": path}} for i, path in enumerate(("scale", "translation"))]}]
        path = self.save("moving.gltf", json.dumps(model))
        for settings in ({}, {"up": "z", "view": "top"}):
            np.testing.assert_allclose(self.frame(self.draw(path, **settings)), self.frame(still), atol=1)

    def test_parts_fastened_to_a_lamp_or_a_camera_stay_in_place(self):
        lamp = {"extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 90000}]}}, "extensionsUsed": ["KHR_lights_punctual"],
                "cameras": [{"type": "perspective", "perspective": {"yfov": 0.1, "znear": 0.1}}], "scenes": [{"nodes": [0, 1]}]}
        for name, holder in (("nothing", {}), ("light", {"extensions": {"KHR_lights_punctual": {"light": 0}}}), ("camera", {"camera": 0})):
            nodes = [{"mesh": 0}, {"translation": [3, 0, 0], "children": [2], **holder}, {"mesh": 0, "translation": [1, 0, 0]}]
            with self.subTest(name=name):
                top, bottom, left, right = self.frame(self.draw(self.wall(name="lamp.gltf", nodes=nodes, **lamp)))
                self.assertGreater(right - left, 4 * (bottom - top))         # one square at 0 and one at 4

    def red(self, **more):
        return {"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1, "baseColorFactor": [1, 0, 0, 1]}, **more}

    def assert_red(self, picture):
        colour = self.centre(picture)
        self.assertGreater(colour[0], max(colour[1:3]) + 60, colour)
        self.assertGreater(colour[3], 250)

    def test_surfaces_that_are_there_twice_keep_their_colour(self):
        # Cycles draws them black, because each one lies in the shadow of the other.
        wall = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 0), (1, 1, 0), (0, 1, 0)]
        other_cut = [(1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0)]
        for sided in (True, False):
            for name, triangles in (("same", wall * 2), ("facing back", wall + wall[::-1]), ("cut the other way", wall + other_cut)):
                for view in ("front", "back"):
                    with self.subTest(name=name, sided=sided, view=view):
                        if view == "front" or sided or name == "facing back":
                            self.assert_red(self.draw(self.gltf(triangles, material=self.red(doubleSided=sided)), view=view))
        nodes = [{"mesh": 0}, {"mesh": 0}]
        self.assert_red(self.draw(self.wall(name="two.gltf", material=self.red(), nodes=nodes, scenes=[{"nodes": [0, 1]}])))

    def test_a_flat_model_on_the_ground_keeps_its_colour(self):
        floor = [(0, 0, 0), (1, 0, -1), (1, 0, 0), (0, 0, 0), (0, 0, -1), (1, 0, -1)]
        for view in ("top", "three-quarter"):
            self.assert_red(self.draw(self.gltf(floor, material=self.red()), view=view, shadow=True))

    def test_surfaces_that_only_show_from_the_front_do_not_hide_the_rest(self):
        # Cartoon outlines are a larger black copy, turned inside out.
        cube = [box((0, 0, 0), (1, 1, 1))[list(t)] for a, b, c, d in SIDES for t in ((a, b, c), (a, c, d))]
        shell = [box((-0.05,) * 3, (1.05,) * 3)[list(t)] for a, b, c, d in SIDES for t in ((c, b, a), (d, c, a))]
        path = self.gltf(cube, material=self.red())
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        points = np.asarray(shell, "<f4").reshape(-1, 3)
        model["buffers"].append({"byteLength": points.nbytes, "uri": "data:;base64," + base64.b64encode(points.tobytes()).decode()})
        model["bufferViews"].append({"buffer": 1, "byteLength": points.nbytes})
        model["accessors"].append({"bufferView": len(model["bufferViews"]) - 1, "componentType": 5126, "count": len(points), "type": "VEC3",
                                   "min": points.min(0).tolist(), "max": points.max(0).tolist()})
        model["materials"].append({"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1]}})
        model["meshes"][0]["primitives"].append({"attributes": {"POSITION": len(model["accessors"]) - 1}, "material": 1})
        for view in ("front", "back", "top"):
            self.assert_red(self.draw(self.save("toon.gltf", json.dumps(model)), view=view))

    def furnished(self, *parts, materials=1, nodes=None, sided=False, joined=False):
        """A model with a mesh for each part, or one for all: (triangles, colour, number of its material).

        All materials are alike."""
        rows = [np.reshape(triangles, (-1, 3)) for triangles, *_ in parts]
        colours = [[(*colour, 1)] * len(own) for (_, colour, _), own in zip(parts, rows)]
        skin = {"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1}, "doubleSided": sided}
        nodes = nodes or [{"mesh": n} for n in range(len(parts))]
        path = self.gltf(np.concatenate(rows), colours=np.concatenate(colours), materials=[skin] * materials,
                         nodes=nodes, scenes=[{"nodes": list(range(len(nodes)))}])
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        (places, paint), model["accessors"], model["meshes"], start = model["accessors"], [], [], 0
        for n, ((_, _, number), own) in enumerate(zip(parts, rows)):
            model["accessors"] += [{**places, "count": len(own), "byteOffset": start * 12,
                                    "min": own.min(0).tolist(), "max": own.max(0).tolist()},
                                   {**paint, "count": len(own), "byteOffset": start * 16}]
            model["meshes"].append({"primitives": [{"attributes": {"POSITION": 2 * n, "COLOR_0": 2 * n + 1},
                                                    "material": number}]})
            start += len(own)
        if joined:
            model["meshes"] = [{"primitives": [part for mesh in model["meshes"] for part in mesh["primitives"]]}]
            model["nodes"], model["scenes"] = [{"mesh": 0}], [{"nodes": [0]}]
        return self.save("furnished.gltf", json.dumps(model))

    def solid(self, low, high, inwards=False):
        """The triangles of a box, which face outwards, or inwards as those of a room."""
        corners = box(low, high)
        return [corners[list(t)] for a, b, c, d in SIDES
                for t in (((c, b, a), (d, c, a)) if inwards else ((a, b, c), (a, c, d)))]

    def test_a_crate_keeps_its_shadow_in_a_room_of_the_same_material(self):
        white = (0.8, 0.8, 0.8)
        room, crate = self.solid((-2, -1, -2), (2, 1, 2), inwards=True), self.solid((-0.4, -0.99, -0.4), (0.4, 0, 0.4))
        nodes = [{"mesh": n} for n in range(3)] + [{"mesh": 1, "translation": [1.2, 0, 0]}]     # two share one mesh

        def parts(number):
            return [(room, white, 0), (crate, white, number), (np.subtract(crate, (1.2, 0, 0)), white, number)]
        bare = self.draw(self.furnished((room, white, 0)), view="top")
        for way in (1, -1):         # whichever comes first keeps the material
            with self.subTest(way=way):
                two = self.draw(self.furnished(*parts(1)[::way], materials=2, nodes=nodes), view="top")
                darker = bare[..., :3].min(2) - two[..., :3].min(2) > 15        # the crates and their shadows
                self.assertGreater(darker.sum(), 300)
                one = self.draw(self.furnished(*parts(0)[::way], nodes=nodes), view="top")
                np.testing.assert_allclose(one, two, atol=3)
                self.assertEqual(len(adapter.bpy.data.materials), 2)        # one for the room and one for all crates
        for name, some, more in (("seen from both sides", parts(0), {"sided": True}), ("no room", parts(0)[1:], {})):
            with self.subTest(name=name):
                self.draw(self.furnished(*some, **more), view="top")
                self.assertEqual(len(adapter.bpy.data.materials), 1)        # nothing is copied without need
        # in one mesh each material is judged by itself
        apart, joined = (self.draw(self.furnished(*parts(1), materials=2, joined=joined), view="top")
                         for joined in (False, True))
        np.testing.assert_allclose(joined, apart, atol=3)

    def test_a_surface_without_a_material_stops_no_picture(self):
        # the files that are opened here leave none, since the importers and _dress fill the gaps
        adapter._load_blender()
        data = adapter.bpy.data
        adapter.bpy.ops.wm.read_factory_settings(use_empty=True)
        skin = data.materials.new("skin")
        for materials in ([], [None], [skin, None]):
            mesh = data.meshes.new("plate")
            mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
            for material in materials:
                mesh.materials.append(material)
            adapter.bpy.context.scene.collection.objects.link(data.objects.new("plate", mesh))
        adapter._mend()
        self.assertIn("MIX_SHADER", [node.type for node in skin.node_tree.nodes])

    def test_a_card_in_a_room_of_the_same_material_does_not_bring_the_near_wall_back(self):
        room = self.solid((-1, -1, -1), (1, 1, 1), inwards=True)
        front = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
        path = self.furnished((room, (1, 1, 1), 0), (front + front[::-1], (1, 0, 0), 0))
        for view in ("front", "back"):
            self.assert_red(self.draw(path, view=view))

    def test_a_picture_with_nothing_in_it_is_refused(self):
        self.refuse(self.wall(name="one-sided.gltf", material=self.red(doubleSided=False)), "model.nothing-visible", view="back", shadow=True)
        clear = {"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 0]}, "alphaMode": "BLEND"}
        path = self.wall(name="clear.gltf", material=clear)
        self.refuse(path, "model.nothing-visible")
        out = tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaises(adapter.Stop):
            adapter.render_frames(path, {**SETTINGS, "frames": 4}, out)
        self.assertEqual(os.listdir(out), [])

    def test_many_clear_layers_do_not_turn_black(self):
        layers = [(x, y, z / 50) for z in range(20) for x, y in ((0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1))]
        faint = {"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1, "baseColorFactor": [1, 1, 1, 0.05]}, "alphaMode": "BLEND"}
        self.assertGreater(self.centre(self.draw(self.gltf(layers, material=faint), background="#ffffff"))[:3].min(), 200)

    def test_background_and_shadow(self):
        path = self.obj(box((0, 0, 0), (1, 1, 1)), head="o ground\n")
        bare = self.draw(path, view="three-quarter")
        self.assertEqual(bare[2, 2, 3], 0)
        shaded = self.draw(path, view="three-quarter", shadow=True)
        soft = (shaded[..., 3] > 10) & (bare[..., 3] == 0)
        self.assertGreater(soft.sum(), 100)
        self.assertLess(shaded[soft][:, :3].max(), 60)         # a shadow is dark and see-through, not a grey floor
        blue = self.draw(path, background="#0000ff")
        self.assertEqual(blue[2, 2].tolist(), [0, 0, 255, 255])
        self.assertGreater(self.draw(path, view="bottom", shadow=True)[SIZE // 2, SIZE // 2, 3], 250)
        self.assertFalse(adapter.bpy.data.objects["ground"].hide_render)
        self.refuse(path, "settings.unknown-color", background="sky")

    def test_the_same_model_gives_the_same_picture(self):
        first = self.draw(CUBE, view="three-quarter", shadow=True)
        self.draw(self.wall())
        np.testing.assert_array_equal(first, self.draw(CUBE, view="three-quarter", shadow=True))

    def test_a_turn_comes_back_to_where_it_began(self):
        out = os.path.join(self.tmp, "turn")
        os.mkdir(out)
        path = self.obj(box((-1, -1, -1), (1, 1, 1)), box((1, -0.2, -0.2), (4, 0.2, 0.2)), head="o turntable\n")
        result = adapter.render_frames(path, {**SETTINGS, "frames": 8, "width": 96, "height": 64}, out)["frames"]
        self.assertEqual(result["props"], {"frames": 8, "width": 96, "height": 64})
        self.assertAlmostEqual(adapter.bpy.data.objects["turntable"].rotation_euler.z, 0)
        self.assertEqual(os.listdir(out), ["frames.zip"])
        with zipfile.ZipFile(result["path"]) as archive:
            self.assertEqual(archive.namelist(), [f"frame_{n:05d}.png" for n in range(1, 9)])
            frames = [np.array(Image.open(io.BytesIO(archive.read(name)))).astype(int) for name in archive.namelist()]
        for frame in frames:
            top, bottom, left, right = self.frame(frame)
            self.assertGreaterEqual(min(top, left, 63 - bottom, 95 - right), 1)
        steps = [np.abs(a - b).mean() for a, b in zip(frames, frames[1:] + frames[:1])]
        self.assertGreater(min(steps), 1)                       # never the same picture twice, also not at the seam
        self.assertGreater(np.ptp([self.frame(f)[3] for f in frames]), 10)

    def test_models_that_cannot_be_drawn_are_refused(self):
        self.refuse(self.save("points.obj", "v 0 0 0\nv 1 1 1\nv 2 0 1\n"), "model.nothing-to-draw")
        self.refuse(self.save("dot.obj", "v 1 1 1\nv 1 1 1\nv 1 1 1\nf 1 2 3\n"), "model.unreadable")
        self.refuse(self.save("nan.obj", "v 0 0 0\nv 1 0 0\nv nan 1 0\nf 1 2 3\n"), "model.unreadable")
        for spoiled in (0, float("nan")):
            head, corner = b"any" + b"\0" * 77 + struct.pack("<I", 2), struct.pack("<12fH", *[0] * 9, spoiled, 1, 0, 0)
            triangle = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0)
            whole = self.save("two.stl", head + triangle + corner)
            if spoiled:
                self.refuse(whole, "model.unreadable")
            else:
                self.draw(whole, view="top")
                self.refuse(self.save("cut.stl", head + triangle + corner[:20]), "model.unreadable")
        text = "solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n"
        self.draw(self.save("text.stl", text + "endsolid a\n"), view="top")
        self.refuse(self.save("cut.stl", text), "model.unreadable")
        self.refuse(self.save("nan.stl", text.replace("1 0 0", "nan 0 0") + "endsolid a\n"), "model.unreadable")
        self.refuse(self.save("broken.glb", b"glTF" + b"\0" * 50), "model.unreadable")
        self.refuse(self.save("empty.stl", b""), "model.unreadable")
        self.refuse(self.save("shape.off", "OFF\n"), "model.unknown-kind")
        self.refuse(CUBE, "model.too-large", width=4096, height=4097)
        whole = self.wall()
        with open(whole, encoding="utf-8") as f:
            model = json.load(f)
        model["buffers"][0]["uri"] = "far.bin"
        self.assertIn("far.bin", self.refuse(self.save("far.gltf", json.dumps(model)), "model.unreadable"))

    def test_damaged_text_models_are_refused(self):
        # Blender leaves out what it cannot read in these, without a word.
        cube = self.obj(box((0, 0, 0), (1, 1, 1)))
        with open(cube, encoding="utf-8") as f:
            whole = f.read()
        for name, text in (("odd words", whole + "o v nan\ng inf\n# v x\nvn nan nan nan\n"), ("a comment", whole.replace("\n", " # nan\n")),
                           ("backwards", whole + "f -8 -7 -5\n"), ("two lines", whole + "f 1 2 \\\n3\n"), ("no last line end", whole.rstrip()),
                           ("quotes", 'mtllib "skin.mtl"\n' + whole)):
            self.save("skin.mtl", "newmtl skin\nKd 0 0.8 0\n")
            with self.subTest(name=name):
                self.draw(self.save("good.obj", text), width=16, height=16)
        for name, text in (("not a number", whole.replace("v 1", "v x", 1)), ("decimal commas", whole.replace("v 1.0 1.0 1.0", "v 1,0 1,0 1,0")),
                           ("cut inside a face", whole.rstrip()[:-4]), ("a corner that is not there", whole + "f 1 2 9\n"),
                           ("one too far back", whole + "f -9 -8 -7\n"), ("corner zero", whole + "f 0 1 2\n"), ("nan", whole.replace("v 1", "v nan", 1))):
            with self.subTest(name=name):
                self.refuse(self.save("bad.obj", text), "model.unreadable")
        for line in ("mtllib\tgone.mtl\n", "  mtllib gone.mtl\n"):
            self.assertIn("gone.mtl", self.refuse(self.save("bad.obj", line + whole), "model.missing-files"))
        facet = "facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n"
        whole = f"solid a\n{facet}endsolid a\nsolid b\n{facet}endsolid b\n"
        self.draw(self.save("two.stl", whole), view="top")
        for name, text in (("the second part is cut short", whole[:-40]), ("not a number", whole.replace("1 0 0", "x 0 0", 1))):
            with self.subTest(name=name):
                self.refuse(self.save("bad.stl", text), "model.unreadable")

    def row(self, name, *parts):
        """Triangles side by side, each packed with Draco."""
        primitives = [{"attributes": {"POSITION": 2 * n}, "indices": 2 * n + 1, "extensions": {
            "KHR_draco_mesh_compression": {"bufferView": n, "attributes": {"POSITION": 0}}}} for n in range(len(parts))]
        return self.gltf([(0, 0, 0), (1, 0, 0), (0, 1, 0)], name, scenes=[{"nodes": list(range(len(parts)))}],
                         nodes=[{"mesh": n, "translation": [2 * n, 0, 0]} for n in range(len(parts))], meshes=[{"primitives": [p]} for p in primitives],
                         accessors=[{"componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                                    {"componentType": 5123, "count": 3, "type": "SCALAR"}] * len(parts),
                         bufferViews=[{"buffer": n, "byteLength": len(part)} for n, part in enumerate(parts)],
                         buffers=[{"byteLength": len(part), "uri": "data:application/octet-stream;base64," + base64.b64encode(part).decode()} for part in parts],
                         extensionsRequired=["KHR_draco_mesh_compression"], extensionsUsed=["KHR_draco_mesh_compression"])

    def test_a_packed_model_is_drawn_whole_or_refused(self):
        whole = self.row("whole.gltf", PACKED, PACKED)
        adapter._load_blender()
        from io_scene_gltf2.io.com.library import dll_exists
        if dll_exists("bf_intern_draco_bridge", "Draco"):       # not every Blender comes with it
            covered = (self.draw(whole)[..., 3] > 127).any(0)
            starts = np.flatnonzero(covered[1:] & ~covered[:-1])
            self.assertEqual(len(starts), 2)                    # both triangles, with a gap between them
            damaged = "model.unreadable"
        else:
            self.refuse(whole, "model.compressed")
            damaged = "model.compressed"
        for name, part in (("rubbish", b"\0" * len(PACKED)), ("cut short", PACKED[:40]), ("spoiled", PACKED[:30] + b"\xff" * 9 + PACKED[39:])):
            with self.subTest(name=name):
                self.refuse(self.row("damaged.gltf", PACKED, part), damaged)

    def test_a_failure_keeps_the_picture_from_before(self):
        out = os.path.join(self.tmp, "out")
        os.mkdir(out)
        path = adapter.render_still(CUBE, SETTINGS, out)["image"]["path"]
        with open(path, "rb") as f:
            before = f.read()
        with mock.patch.object(adapter, "_shoot", side_effect=RuntimeError("no memory")), self.assertRaises(RuntimeError):
            adapter.render_still(CUBE, SETTINGS, out)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), before)
        self.assertEqual(os.listdir(out), ["image.png"])

    def test_only_replies_reach_the_engine_and_a_bad_request_does_not_stop_the_next(self):
        good = {"id": 5, "method": "invoke", "params": {"capability": "3d.render.still@1", "inputs": {"mesh": {"path": CUBE}},
                                                        "settings": SETTINGS, "output_dir": self.tmp}}
        lines = ["{broken", "[]", '{"id": 2}', '{"id": 3, "method": "dance"}', '{"id": 4, "method": "invoke", "params": 5}',
                 json.dumps(good), '{"id": 6, "method": "describe"}']
        done = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(lines), capture_output=True, text=True, check=True)
        replies = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [None, None, 2, 3, 4, 5, 6])
        self.assertEqual([r["error"]["code"] for r in replies[:5]], [-32700, -32600, -32600, -32601, -32000])
        self.assertIn("image", replies[5]["result"]["outputs"])
        with open(os.path.join(HERE, "..", "machine.yaml"), encoding="utf-8") as f:
            manifest = f.read()
        self.assertEqual(replies[6]["result"]["bindings"], re.findall(r"^  - (\S+@\d+)$", manifest, re.MULTILINE))
        self.assertIn(f'version: "{replies[6]["result"]["upstream_version"]}"', manifest)


def read_glb(path):
    """The description in a GLB and a function that reads one of its lists of numbers."""
    with open(path, "rb") as f:
        data = f.read()
    length = struct.unpack("<I", data[12:16])[0]
    model, block = json.loads(data[20:20 + length]), data[28 + length:]
    if struct.unpack("<I", data[8:12])[0] != len(data) or length % 4:
        raise ValueError("the sizes in the file are wrong")

    def values(index):
        accessor = model["accessors"][index]
        view = model["bufferViews"][accessor["bufferView"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        kind = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(block, kind, accessor["count"] * width, start).reshape(-1, width)

    return model, values


class UnwrapTests(RenderTests):
    """Only the helpers of the tests above are used again."""

    LEFT = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    CHOICES = {"look": "keep", "pieces": "medium", "size": 128, "gap": 4}

    def unwrap(self, path, painting=None, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        inputs = {"mesh": {"path": path}, **({"painting": {"path": painting}} if painting else {})}
        result = adapter.invoke({"capability": "3d.uv.unwrap@1", "inputs": inputs, "settings": {**self.CHOICES, **settings}, "output_dir": out})["outputs"]
        self.assertEqual(sorted(os.listdir(out)), ["layout.png", "model.glb", "picture.png"])
        return result

    def stopped(self, path, code, **more):
        out = tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaises(adapter.Stop) as caught:
            painting = more.pop("painting", None)
            adapter.unwrap_model(path, {**self.CHOICES, **more}, out, painting)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(os.listdir(out), [])

    def look(self, path):
        with Image.open(path) as picture:
            return picture.copy()

    def triangles(self, result):
        """Places in space and in the picture (x to the right, y down, in pixels) of the corners of each triangle."""
        model, values = read_glb(result["mesh"]["path"])
        size, points, spots = result["layout"]["props"]["width"], [], []
        for mesh in model["meshes"]:
            for part in mesh["primitives"]:
                order = values(part["indices"]).ravel()
                points.append(values(part["attributes"]["POSITION"])[order].reshape(-1, 3, 3))
                spots.append(values(part["attributes"]["TEXCOORD_0"])[order].reshape(-1, 3, 2) * size)
        return np.concatenate(points), np.concatenate(spots)

    def owners(self, spots, size):
        """How many triangles cover the middle of each pixel. Each side is tested by itself."""
        covered = np.zeros((size, size), int)
        y, x = np.mgrid[:size, :size] + 0.5
        for a, b, c in spots:
            sides = [(q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]) for p, q in ((a, b), (b, c), (c, a))]
            covered += np.all([side > 1e-3 for side in sides], 0) | np.all([side < -1e-3 for side in sides], 0)
        return covered

    def ramp(self, turns=3, steps=60):
        """A spiral ramp: seen from above, each turn lies on the one below."""
        turn = np.linspace(0, 2 * np.pi * turns, steps)
        inner, outer = (np.c_[r * np.cos(turn), turn * 0.05, r * np.sin(turn)] for r in (1, 2))
        text = "".join(f"v {x} {y} {z}\n" for x, y, z in np.concatenate((inner, outer)))
        return self.save("ramp.obj", text + "".join(f"f {n} {n + steps} {n + steps + 1} {n + 1}\n" for n in range(1, steps)))

    def test_no_two_surfaces_share_a_place_and_nothing_is_lost(self):
        twice = self.gltf([self.LEFT, self.LEFT, self.LEFT[::-1]], "twice.gltf")
        for path, faces in ((CUBE, 12), (self.ramp(), 118), (twice, 3), (self.obj(box((0, 0, 0), (1, 1, 1)), box((0, 0, 0), (9, 9, 9))), 24)):
            for pieces in ("few", "medium", "many"):
                with self.subTest(path=os.path.basename(path), pieces=pieces):
                    result = self.unwrap(path, pieces=pieces, size=256)
                    points, spots = self.triangles(result)
                    self.assertEqual(len(points), faces)
                    self.assertGreaterEqual(spots.min(), 1.9)           # half a gap, or bilinear drawing takes in the other edge
                    self.assertLessEqual(spots.max(), 254.1)
                    covered = self.owners(spots, 256)
                    self.assertLessEqual(covered.max(), 1)
                    self.assertGreater(covered.mean(), 0.2)
                    self.assertAlmostEqual(covered.mean(), result["mesh"]["props"]["used"], delta=0.03)

    def test_pieces_keep_their_gap_and_their_proportions(self):
        for gap in (2, 12):
            result = self.unwrap(CUBE, gap=gap, size=256)
            points, spots = self.triangles(result)
            covered = self.owners(spots, 256) > 0
            label = np.where(covered, np.arange(covered.size).reshape(covered.shape) + 1, 0)
            while True:             # spread the largest number through each piece
                wide = np.pad(label, 1)
                grown = np.where(covered, np.max([wide[1:-1, 1:-1], wide[:-2, 1:-1], wide[2:, 1:-1], wide[1:-1, :-2], wide[1:-1, 2:],
                                                  wide[:-2, :-2], wide[2:, 2:], wide[:-2, 2:], wide[2:, :-2]], 0), 0)
                if np.array_equal(grown, label):
                    break
                label = grown
            self.assertEqual(len(np.unique(label)) - 1, result["mesh"]["props"]["pieces"])
            self.assertEqual(result["mesh"]["props"]["gap"], gap)
            places = [np.argwhere(label == number) for number in np.unique(label)[1:]]
            closest = min(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1).min()) for n, a in enumerate(places) for b in places[:n])
            self.assertGreaterEqual(closest, gap)
            self.assertLess(closest, gap + 3)
            sides = [np.linalg.norm(np.roll(corners, 1, 1) - corners, axis=2) for corners in (points, spots)]
            ratio = sides[1] / sides[0]
            self.assertLess(ratio.max() / ratio.min(), 1.01)        # flat sides are not stretched

    def test_thousands_of_pieces_get_a_smaller_gap(self):
        loose = [np.array(self.LEFT) * 0.5 + (x, y, 0) for x in range(30) for y in range(30)]
        props = self.unwrap(self.gltf(loose), size=256, gap=32)["mesh"]["props"]
        self.assertEqual(props["pieces"], 900)
        self.assertLess(props["gap"], 5)
        self.assertGreater(props["used"], 0.1)
        self.stopped(self.gltf([np.array(self.LEFT) * 0.5 + (x, y, 0) for x in range(140) for y in range(140)]), "model.too-many-pieces")

    def test_colours_from_a_picture_reach_the_same_spots_on_the_model(self):
        # The picture has another colour in each quarter, is used twice over and has a tint.
        quarters = Image.fromarray(np.array([[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (255, 255, 0)]], np.uint8)).resize((64, 64), 0)
        data = io.BytesIO()
        quarters.save(data, "PNG")
        square = [[(0, 0, 0), (1, 0, 0), (1, 1, 0)], [(0, 0, 0), (1, 1, 0), (0, 1, 0)]]
        path = self.gltf(square, uvs=[(0, 2), (2, 2), (2, 0), (0, 2), (2, 0), (0, 0)], textures=[{"source": 0}],
                         material={"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "baseColorFactor": [1, 0.2140411, 1, 1]}},
                         images=[{"uri": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()}])
        result = self.unwrap(path, size=512)
        points, spots = self.triangles(result)
        picture = self.look(result["picture"]["path"])
        self.assertEqual(picture.mode, "RGB")
        for x in (0.1, 0.4, 0.6, 0.9):
            for y in (0.15, 0.35, 0.65, 0.85):
                corner = 1 if x > y else 0          # the triangle that holds this point
                own = next(n for n in range(2) if any(np.allclose(p[:2], (corner, 1 - corner)) for p in points[n]))
                shares = np.linalg.solve(np.c_[points[own][:, :2], np.ones(3)].T, (x, y, 1))
                spot = shares @ spots[own]
                want = [(0, 0, 255), (255, 128, 0), (255, 0, 0), (0, 128, 0)][2 * (y % 0.5 > 0.25) + (x % 0.5 > 0.25)]
                np.testing.assert_allclose(picture.getpixel(tuple(np.floor(spot).astype(int).tolist())), want, atol=2, err_msg=f"{x} {y}")

    def test_corner_colours_are_drawn_once_and_then_removed(self):
        result = self.unwrap(self.gltf([self.LEFT], colours=[(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)],
                                       material={"pbrMetallicRoughness": {}}), size=256)
        points, spots = self.triangles(result)
        picture = np.asarray(self.look(result["picture"]["path"]).convert("RGB")).astype(int)
        middle = np.floor(spots[0].mean(0)).astype(int)
        np.testing.assert_allclose(picture[middle[1], middle[0]], 156, atol=4)      # a third of each colour of light
        self.assertNotIn("COLOR_0", read_glb(result["mesh"]["path"])[0]["meshes"][0]["primitives"][0]["attributes"])

    def test_the_colours_reach_past_the_edge_of_a_piece(self):
        result = self.unwrap(self.gltf([self.LEFT], material={"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}), size=128, gap=16)
        spots = self.triangles(result)[1]
        covered = self.owners(spots, 128) > 0
        grown = covered.copy()
        for step in range(1, 7):        # half the gap, less one for the rounding
            grown[step:] |= covered[:-step]
            grown[:-step] |= covered[step:]
        picture = np.asarray(self.look(result["picture"]["path"]).convert("RGB"))
        self.assertTrue((picture[grown] == (255, 0, 0)).all())

    def test_see_through_parts_keep_their_kind(self):
        data = io.BytesIO()
        Image.fromarray(np.array([[(255, 0, 0, 0), (0, 255, 0, 255)]] * 2, np.uint8), "RGBA").resize((64, 64), 0).save(data, "PNG")
        for extra in ({}, {"extensions": {"KHR_materials_unlit": {}}}):
            for mode in ("OPAQUE", "BLEND", "MASK"):
                with self.subTest(mode=mode, extra=extra):
                    path = self.gltf([self.LEFT], uvs=[(0, 1), (1, 1), (0, 0)], textures=[{"source": 0}],
                                     material={"alphaMode": mode, **({"alphaCutoff": 0.3} if mode == "MASK" else {}), **extra,
                                               "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                                     extensionsUsed=list(extra.get("extensions", {})),
                                     images=[{"uri": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()}])
                    result = self.unwrap(path)
                    material = read_glb(result["mesh"]["path"])[0]["materials"][0]
                    self.assertEqual(material.get("alphaMode", "OPAQUE"), mode)
                    self.assertEqual(material.get("extensions"), extra.get("extensions"))
                    self.assertAlmostEqual(material.get("alphaCutoff", 0.3), 0.3, places=5)
                    spots = self.triangles(result)[1][0]
                    picture = self.look(result["picture"]["path"])
                    self.assertEqual(picture.mode, "RGB" if mode == "OPAQUE" else "RGBA")
                    if mode != "OPAQUE":
                        seen = {picture.getpixel(tuple(np.floor(share @ spots).astype(int).tolist()))
                                for share in np.array([(0.8, 0.1, 0.1), (0.1, 0.8, 0.1)])}
                        self.assertEqual(seen, {(255, 0, 0, 0), (0, 255, 0, 255)})      # the colour under a clear part is kept too

    def test_other_pictures_stay_where_they_were(self):
        bumps = "data:image/png;base64," + base64.b64encode(png((128, 128, 255))).decode()
        red = "data:image/png;base64," + base64.b64encode(png("red")).decode()
        uvs = [(0.1, 0.9), (0.8, 0.9), (0.1, 0.3)]
        path = self.gltf([self.LEFT], uvs=uvs, textures=[{"source": 0}, {"source": 1}], images=[{"uri": red}, {"uri": bumps}],
                         material={"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "normalTexture": {"index": 1}})
        model, values = read_glb(self.unwrap(path)["mesh"]["path"])
        part, material = model["meshes"][0]["primitives"][0], model["materials"][0]
        self.assertEqual(material["normalTexture"]["texCoord"], 1)
        self.assertEqual(material["pbrMetallicRoughness"]["baseColorTexture"].get("texCoord", 0), 0)
        kept = {tuple(np.round((*p, *q), 4).tolist()) for p, q in zip(values(part["attributes"]["POSITION"]), values(part["attributes"]["TEXCOORD_1"]))}
        self.assertEqual(kept, {tuple(np.round((*p, *q), 4).tolist()) for p, q in zip(np.float32(self.LEFT), np.float32(uvs))})

    def test_a_painting_goes_back_onto_the_same_places(self):
        path = self.obj(box((0, 0, 0), (1, 2, 3)))
        first = self.unwrap(path, size=128)
        painting = os.path.join(self.tmp, "painted.png")
        Image.effect_noise((256, 256), 90).convert("RGB").save(painting)       # at twice the size, which is fine
        second = self.unwrap(path, painting=painting, size=128)
        for old, new in zip(self.triangles(first), self.triangles(second)):
            np.testing.assert_array_equal(old, new)
        np.testing.assert_array_equal(np.asarray(self.look(second["picture"]["path"])), np.asarray(self.look(painting)))
        self.assertEqual((second["picture"]["props"]["width"], second["layout"]["props"]["width"]), (256, 128))
        model, _ = read_glb(second["mesh"]["path"])
        with open(second["mesh"]["path"], "rb") as f, open(second["picture"]["path"], "rb") as g:
            self.assertIn(g.read(), f.read())
        self.assertEqual(len(model["images"]), 1)
        Image.new("RGB", (60, 50)).save(painting)
        self.stopped(path, "picture.not-square", painting=painting)
        self.stopped(path, "picture.unreadable", painting=self.save("broken.png", b"no picture"))

    def test_the_layout_shows_the_outlines_and_the_checker_its_squares(self):
        result = self.unwrap(self.gltf([self.LEFT]), look="checker", size=256)
        spots = self.triangles(result)[1][0]
        guide = np.asarray(self.look(result["layout"]["path"]))[:, :, 3] > 200
        rows, columns = np.nonzero(guide)
        lines = [(np.abs((b[0] - a[0]) * (rows + 0.5 - a[1]) - (b[1] - a[1]) * (columns + 0.5 - a[0])) / np.linalg.norm(b - a)) for a, b in zip(spots, np.roll(spots, 1, 0))]
        self.assertLess(np.min(lines, 0).max(), 1.5)
        self.assertGreater(len(rows), np.linalg.norm(spots - np.roll(spots, 1, 0), axis=1).max())
        colours = self.look(result["picture"]["path"]).convert("RGB").getcolors(10 ** 6)
        self.assertGreater(len(colours), 60)

    def test_parts_and_movements_stay_in_their_order(self):
        times = base64.b64encode(np.array([0, 1], "<f4").tobytes() + np.array([(0, 0, 0), (1, 2, 3)], "<f4").tobytes()).decode()
        path = self.gltf([self.LEFT], nodes=[{"mesh": 0, "name": "one"}, {"mesh": 0, "name": "two", "translation": [3, 0, 0]}], scenes=[{"nodes": [0, 1]}])
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model["buffers"].append({"byteLength": 32, "uri": "data:application/octet-stream;base64," + times})
        model["bufferViews"] += [{"buffer": 1, "byteLength": 8}, {"buffer": 1, "byteOffset": 8, "byteLength": 24}]
        model["accessors"] += [{"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]},
                               {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}]
        model["animations"] = [{"name": name, "channels": [{"sampler": 0, "target": {"node": node, "path": "translation"}}],
                                "samplers": [{"input": 1, "output": 2}]} for name, node in (("wave é", 0), ("jump", 0), ("run", 1))]
        written, values = read_glb(self.unwrap(self.save("moving.gltf", json.dumps(model)))["mesh"]["path"])
        self.assertEqual([movement["name"] for movement in written["animations"]], ["wave é", "jump", "run"])
        for movement in written["animations"]:
            moved = next(c for c in movement["channels"] if c["target"]["path"] == "translation")
            np.testing.assert_allclose(values(movement["samplers"][moved["sampler"]]["output"])[-1], (1, 2, 3), atol=1e-5)
        self.assertEqual({node["name"] for node in written["nodes"]}, {"one", "two"})
        self.assertEqual(len(written["meshes"]), 1)         # both copies still share one shape

    def rich(self):
        """A file with something of everything: two scenes, bones, a changing shape, lines, a camera and notes."""
        blob, views, accessors = b"", [], []

        def add(rows, kind="<f4", **more):
            nonlocal blob
            rows = np.asarray(rows, kind)
            rows = rows if rows.ndim > 1 else rows[:, None]
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": rows.nbytes})
            accessors.append({"bufferView": len(views) - 1, "count": len(rows), "componentType": {"<f4": 5126, "<u2": 5123, "u1": 5121}[kind],
                              "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[rows.shape[1]],
                              "min": rows.min(0).tolist(), "max": rows.max(0).tolist(), **more})
            blob += rows.tobytes() + b"\0" * (-rows.nbytes % 4)
            return len(accessors) - 1

        square = add([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (9, 9, 9)])
        skin = {"JOINTS_0": add([(0, 1, 0, 1)] * 5, "u1"), "JOINTS_1": add([(1, 0, 1, 0)] * 5, "u1"),
                "WEIGHTS_0": add([(0.1, 0.2, 0.1, 0.1)] * 5), "WEIGHTS_1": add([(0.2, 0.1, 0.1, 0.1)] * 5)}
        body = {"attributes": {"POSITION": square, "NORMAL": add([(0, 0, 1)] * 5), "TANGENT": add([(1, 0, 0, 1)] * 5), "_NUMBER": add([1, 2, 3, 4, 5]),
                               "TEXCOORD_0": add([(0, 0)] * 5), "TEXCOORD_1": add([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]),
                               "TEXCOORD_2": add([(0.5, 0)] * 5), **skin},
                "indices": add([0, 1, 2, 0, 2, 3], "u1"), "material": 0, "targets": [{"POSITION": add([(0, 0, n) for n in range(5)])}]}
        wires = {"attributes": {"POSITION": square}, "mode": 1, "material": 0}
        bare = {"attributes": {"POSITION": square, "COLOR_0": add([(0, 255, 0)] * 5, "u1", normalized=True)}, "indices": add([0, 1, 3, 2], "<u2"), "mode": 5}
        times, moves = add([0, 0.51]), add([(1, 0, 0), (2, 0, 0)])
        red = "data:image/png;base64," + base64.b64encode(png("red")).decode()
        model = {
            "asset": {"version": "2.0"}, "scene": 1, "scenes": [{"name": "first", "nodes": [0, 3, 4]}, {"name": "second", "nodes": [1, 2]}],
            "nodes": [{"name": "body", "mesh": 0, "skin": 0}, {"name": "same", "mesh": 1, "translation": [5, 0, 0]}, {"name": "same", "mesh": 1, "scale": [-2, 2, 2]},
                      {"name": "bone", "children": [5], "translation": [7, 0, 0]}, {"name": "eye", "camera": 0}, {"name": "tip", "translation": [0, 1, 0]}],
            "meshes": [{"primitives": [body, wires], "weights": [1], "extras": {"targetNames": ["up"]}}, {"primitives": [bare]}],
            "skins": [{"joints": [3, 5], "inverseBindMatrices": add([np.eye(4).ravel()] * 2)}],
            "cameras": [{"type": "perspective", "perspective": {"yfov": 1, "znear": 0.1, "aspectRatio": 1.5}}],
            "animations": [{"channels": [{"sampler": 0, "target": {"node": 3, "path": "translation"}}], "samplers": [{"input": times, "output": moves}]},
                           *({"name": name, "channels": [{"sampler": 0, "target": {"node": node, "path": "translation"}}],
                              "samplers": [{"input": times, "output": moves, "interpolation": "STEP"}]} for name, node in (("run", 1), ("run", 2), ("a", 4)))],
            "materials": [{"name": "paint", "extras": {"note": {"bufferView": "mine"}}, "normalTexture": {"index": 0, "texCoord": 1},
                           "pbrMetallicRoughness": {"baseColorTexture": {"index": 1, "texCoord": 2}, "roughnessFactor": 0.25}}],
            "textures": [{"source": 0}, {"source": 1}], "images": [{"uri": "data:image/png;base64," + base64.b64encode(png((128, 128, 255))).decode()}, {"uri": red}],
            "accessors": accessors, "bufferViews": views, "extras": {"made by": "hand ✓"},
            "buffers": [{"byteLength": len(blob), "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}]}
        return self.save("rich.gltf", json.dumps(model)), json.loads(json.dumps(model))

    def test_everything_else_in_the_file_stays_as_it_was(self):
        path, before = self.rich()
        result = self.unwrap(path)
        after, values = read_glb(result["mesh"]["path"])
        for key in ("scene", "scenes", "nodes", "skins", "cameras", "animations", "extras"):
            self.assertEqual(after[key], before[key], key)
        body, wires = after["meshes"][0]["primitives"]
        self.assertEqual({key: after["meshes"][0][key] for key in ("weights", "extras")}, {key: before["meshes"][0][key] for key in ("weights", "extras")})
        order = values(body["indices"]).ravel()
        for name, want in (("POSITION", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 0), (1, 1, 0), (0, 1, 0)]), ("TANGENT", [(1, 0, 0, 1)] * 6),
                           ("JOINTS_1", [(1, 0, 1, 0)] * 6), ("_NUMBER", [[1], [2], [3], [1], [3], [4]]), ("TEXCOORD_1", [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)])):
            np.testing.assert_allclose(self.elements(result, body["attributes"][name])[order], want, err_msg=name)
        np.testing.assert_allclose(self.elements(result, body["targets"][0]["POSITION"])[order][:, 2], (0, 1, 2, 0, 2, 3))
        self.assertEqual(sorted(name for name in body["attributes"] if name.startswith("TEXCOORD")), ["TEXCOORD_0", "TEXCOORD_1"])     # only what is still in use
        limits = after["accessors"][body["attributes"]["POSITION"]]
        self.assertEqual((limits["min"], limits["max"]), ([0, 0, 0], [1, 1, 0]))        # the unused point is gone
        # The lines keep a material of their own, with the old colour.
        self.assertEqual(wires["mode"], 1)
        np.testing.assert_array_equal(values(wires["attributes"]["POSITION"]), [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (9, 9, 9)])
        self.assertNotEqual(wires["material"], body["material"])
        self.assertEqual(after["materials"][wires["material"]]["pbrMetallicRoughness"], {**before["materials"][0]["pbrMetallicRoughness"], "baseColorTexture": {
            "index": after["materials"][wires["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"], "texCoord": 2}})
        painted = after["materials"][body["material"]]
        self.assertEqual((painted["name"], painted["extras"], painted["normalTexture"]["texCoord"]), ("paint", before["materials"][0]["extras"], 1))
        self.assertEqual(painted["pbrMetallicRoughness"]["roughnessFactor"], 0.25)
        # Each part shows its own colour: a red picture, and green corners without a material.
        bare = after["meshes"][1]["primitives"][0]
        self.assertNotIn("COLOR_0", bare["attributes"])
        picture = self.look(result["picture"]["path"])
        for part, want in ((body, (255, 0, 0)), (bare, (0, 255, 0))):
            spots = self.elements(result, part["attributes"]["TEXCOORD_0"])[values(part["indices"]).ravel()].reshape(-1, 3, 2) * 128
            for spot in spots.mean(1):
                self.assertEqual(picture.getpixel(tuple(np.floor(spot).astype(int).tolist())), want)
        for view in after["bufferViews"]:
            self.assertEqual(view["byteOffset"] % 4, 0)
            self.assertLessEqual(view["byteOffset"] + view["byteLength"], after["buffers"][0]["byteLength"])

    def elements(self, result, number):
        """Rows of an accessor in which each element may be followed by empty bytes."""
        model, _ = read_glb(result["mesh"]["path"])
        with open(result["mesh"]["path"], "rb") as f:
            block = f.read()[28 + struct.unpack("<I", f.seek(12) and f.read(4))[0]:]
        accessor = model["accessors"][number]
        view = model["bufferViews"][accessor["bufferView"]]
        kind, width = {5121: "u1", 5122: "<i2", 5123: "<u2", 5126: "<f4"}[accessor["componentType"]], {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        self.assertEqual(view["byteStride"] % 4, 0)
        return np.array([np.frombuffer(block, kind, width, view["byteOffset"] + n * view["byteStride"]) for n in range(accessor["count"])])

    def packed(self, rows, kind="<f4", step=0, **more):
        """An accessor with its own piece of data, in which each element may be followed by rubbish."""
        rows = np.asarray(rows, kind)
        rows = rows if rows.ndim > 1 else rows[:, None]
        size = rows.dtype.itemsize * rows.shape[1]
        data = np.full((len(rows), max(size, step)), 77, np.uint8)
        data[:, :size] = np.ascontiguousarray(rows).view(np.uint8).reshape(len(rows), size)
        numbers = {"<f4": 5126, "<u4": 5125, "<u2": 5123, "<i2": 5122, "u1": 5121}
        return data.tobytes(), {**({"byteStride": step} if step else {})}, {
            "count": len(rows), "componentType": numbers[kind], "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[rows.shape[1]],
            "min": rows.min(0).tolist(), "max": rows.max(0).tolist(), **more}

    def assemble(self, name, lists, primitives, **more):
        """A GLTF from packed lists; primitives name the lists they use."""
        blob, views, accessors, numbers = b"", [], [], {}
        for key, (data, view, accessor) in lists.items():
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **view})
            numbers[key] = len(accessors)
            accessors.append({"bufferView": len(views) - 1, **accessor})
            blob += data + b"\0" * (-len(data) % 4)
        for primitive in primitives:
            primitive["attributes"] = {key: numbers[value] for key, value in primitive["attributes"].items()}
            if "indices" in primitive:
                primitive["indices"] = numbers[primitive["indices"]]
        model = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "meshes": [{"primitives": primitives}],
                 "accessors": accessors, "bufferViews": views,
                 "buffers": [{"byteLength": len(blob), "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}], **more}
        return self.save(name, json.dumps(model))

    def test_every_way_to_store_a_surface_gives_the_same_surface(self):
        data = io.BytesIO()
        Image.fromarray(np.uint8([[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (255, 255, 255)]])).resize((64, 64), 0).save(data, "WEBP", lossless=True)
        image = "data:image/webp;base64," + base64.b64encode(data.getvalue()).decode()
        points = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], float)
        spots = points[:, :2]
        floats = {"P": self.packed(points), "U": self.packed(spots), "I": self.packed([0, 1, 2, 0, 2, 3], "<u2")}
        sparse = self.packed(points * 0, **{"sparse": {"count": 3, "indices": {"bufferView": 3, "componentType": 5121}, "values": {"bufferView": 4}}})
        plain = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
        ways = {
            "stride": ({**floats, "P": self.packed(points, step=20), "U": self.packed(spots, step=16)}, {}, plain),
            "whole numbers": ({**floats, "P": self.packed(points * 32767, "<i2", 8, normalized=True), "U": self.packed(spots * 255, "u1", 4, normalized=True)}, {}, plain),
            "sparse": ({**floats, "P": sparse, "where": self.packed([1, 2, 3], "u1"), "what": self.packed(points[1:])}, {}, plain),
            "strip": ({**floats, "I": self.packed([0, 1, 3, 2], "u1")}, {"mode": 5}, plain),
            "fan": ({"P": floats["P"], "U": floats["U"]}, {"mode": 6}, plain),
            "other layout": ({**floats, "O": self.packed(spots * 0)}, {}, {"pbrMetallicRoughness": {"baseColorTexture": {
                "index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1}}}}}),
            "old kind": (floats, {}, {"extensions": {"KHR_materials_pbrSpecularGlossiness": {"diffuseTexture": {"index": 0}}}}),
        }
        for name, (lists, more, material) in ways.items():
            with self.subTest(way=name):
                attributes = {"POSITION": "P", "TEXCOORD_0": "U"} if "O" not in lists else {"POSITION": "P", "TEXCOORD_0": "O", "TEXCOORD_1": "U"}
                primitive = {"attributes": attributes, "material": 0, **({"indices": "I"} if "I" in lists else {}), **more}
                result = self.unwrap(self.assemble("way.gltf", lists, [primitive], materials=[material], images=[{"uri": image}],
                                                   textures=[{"extensions": {"EXT_texture_webp": {"source": 0}}}], extensionsUsed=["EXT_texture_webp"]), size=256)
                model, values = read_glb(result["mesh"]["path"])
                part = model["meshes"][0]["primitives"][0]
                scale = 32767 if name == "whole numbers" else 1
                order = values(part["indices"]).ravel()
                corners = (self.elements(result, part["attributes"]["POSITION"])[order] / scale).reshape(-1, 3, 3)
                places = self.elements(result, part["attributes"]["TEXCOORD_0"])[order].reshape(-1, 3, 2) * 256
                self.assertEqual(sorted(map(sorted, np.round(corners).astype(int).tolist())),
                                 sorted(map(sorted, points[[[0, 1, 2], [0, 2, 3]] if name != "strip" else [[0, 1, 3], [1, 2, 3]]].astype(int).tolist())))
                self.assertTrue((np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2] > 0).all())       # still seen from the front
                picture = self.look(result["picture"]["path"])
                for corner, place in zip(corners.reshape(-1, 3), places.reshape(-1, 2)):
                    middle = places.reshape(-1, 3, 2)[[np.array_equal(place, p) for t in places for p in t].index(True) // 3].mean(0)
                    spot = np.floor(place + (middle - place) * 0.1).astype(int)
                    want = {(0, 0): (255, 0, 0), (1, 0): (0, 255, 0), (0, 1): (0, 0, 255), (1, 1): (255, 255, 255)}[tuple(np.round(corner[:2]).astype(int).tolist())]
                    np.testing.assert_allclose(picture.getpixel(tuple(spot.tolist())), want, atol=3)

    def test_a_large_surface_and_many_parts_that_share_its_points(self):
        side = 300
        y, x = np.mgrid[:side, :side]
        points = np.c_[x.ravel(), y.ravel(), np.zeros(side * side)]
        first = (y[:-1, :-1] * side + x[:-1, :-1]).ravel()
        faces = np.concatenate((np.c_[first, first + 1, first + side + 1], np.c_[first, first + side + 1, first + side]))
        lists = {"P": self.packed(points), "I": self.packed(faces.ravel(), "<u4")}
        result = self.unwrap(self.assemble("large.gltf", lists, [{"attributes": {"POSITION": "P"}, "indices": "I"}]))
        corners, _ = self.triangles(result)
        np.testing.assert_array_equal(corners.reshape(-1, 3), points[faces.ravel()])
        few = faces[np.random.default_rng(2).choice(len(faces), 400, replace=False)]
        lists = {"P": lists["P"], **{str(n): self.packed(row, "<u4") for n, row in enumerate(few)}}
        path = self.assemble("shared.gltf", lists, [{"attributes": {"POSITION": "P"}, "indices": str(n)} for n in range(len(few))])
        tracemalloc.start()
        try:
            corners, _ = self.triangles(self.unwrap(path, size=256))
            self.assertLess(tracemalloc.get_traced_memory()[1], 300e6)      # a copy of the list for each part takes 860 MB
        finally:
            tracemalloc.stop()
        np.testing.assert_array_equal(corners, points[few])

    def test_many_layers_need_little_memory(self):
        path = self.ramp(turns=80, steps=2000)
        tracemalloc.start()
        try:
            self.assertGreaterEqual(self.unwrap(path, size=512)["mesh"]["props"]["pieces"], 80)
            self.assertLess(tracemalloc.get_traced_memory()[1], 500e6)      # without a limit for all layers together it takes gigabytes
        finally:
            tracemalloc.stop()

    def test_the_size_of_a_part_in_the_scene_counts(self):
        def model(**node):
            nodes = [{"mesh": 0, **node}, {"mesh": 1, "scale": [3, 3, 3]}]
            lists = {"P": self.packed(self.LEFT), "J": self.packed([(0, 0, 0, 0)] * 3, "u1"), "W": self.packed([(1, 0, 0, 0)] * 3)}
            bones = {"JOINTS_0": "J", "WEIGHTS_0": "W"} if "skin" in node else {}
            path = self.assemble("sizes.gltf", lists, [{"attributes": {"POSITION": "P", **bones}}, {"attributes": {"POSITION": "P"}}],
                                 nodes=[*nodes, {"children": [0, 1], "scale": [2, 2, 2]}, {}], scenes=[{"nodes": [2, 3]}], skins=[{"joints": [3]}])
            with open(path, encoding="utf-8") as f:
                described = json.load(f)
            described["meshes"] = [{"primitives": [primitive]} for primitive in described["meshes"][0]["primitives"]]
            _, spots = self.triangles(self.unwrap(self.save("sizes.gltf", json.dumps(described)), size=512))
            one, two = spots[:, 1] - spots[:, 0], spots[:, 2] - spots[:, 0]
            area = np.abs(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0])
            return area[1] / area[0]
        self.assertAlmostEqual(model(), 9, delta=0.1)
        self.assertAlmostEqual(model(scale=[2, 2, 2]), 9 / 4, delta=0.1)
        self.assertAlmostEqual(model(scale=[2, 2, 2], skin=0), 36, delta=0.5)        # bones place it, not the node

    def test_small_drawings_keep_sharp_pixels(self):
        tiny = io.BytesIO()
        Image.fromarray(np.uint8([[(255, 0, 0), (0, 0, 255)]] * 2)).save(tiny, "PNG")
        for filter, mixed in ((9728, False), (9729, True)):
            path = self.gltf([self.LEFT], uvs=[(0, 1), (1, 1), (0, 0)], textures=[{"source": 0, "sampler": 0}], samplers=[{"magFilter": filter}],
                             material={"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                             images=[{"uri": "data:image/png;base64," + base64.b64encode(tiny.getvalue()).decode()}])
            colours = self.look(self.unwrap(path)["picture"]["path"]).getcolors(10 ** 6)
            blended = sum(count for count, (red, _, blue) in colours if 60 < red < 195 and 60 < blue < 195)
            self.assertEqual(blended > 300, mixed)

    def test_numbers_that_an_unknown_extension_uses_stay_right(self):
        path, _ = self.rich()
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model.update(extensionsUsed=["VENDOR_table"], extensions={"VENDOR_table": {"values": 2, "thumbnail": 2}})
        model["images"].append({"name": "only for the extension", "uri": model["images"][0]["uri"]})
        wanted, was = model["bufferViews"][2], base64.b64decode(model["buffers"][0]["uri"].split(",")[1])
        wanted = was[wanted["byteOffset"]:wanted["byteOffset"] + wanted["byteLength"]]
        result = self.unwrap(self.save("vendor.gltf", json.dumps(model)))["mesh"]["path"]
        after, _ = read_glb(result)
        with open(result, "rb") as f:
            block = f.read()
        block, view = block[28 + struct.unpack("<I", block[12:16])[0]:], after["bufferViews"][2]
        self.assertEqual(block[view["byteOffset"]:view["byteOffset"] + view["byteLength"]], wanted)
        self.assertEqual(after["images"][2], model["images"][2])
        self.assertEqual(after["accessors"][2], model["accessors"][2])  # the extension reads the original values

    def test_unwrapping_again_and_again_leaves_nothing_behind(self):
        path = self.gltf([self.LEFT], material={"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}})
        for _ in range(3):
            path = self.unwrap(path)["mesh"]["path"]
            model, _ = read_glb(path)
            self.assertEqual((len(model["images"]), len(model["textures"]), len(model["materials"])), (1, 1, 1))
            self.assertEqual(sorted(model["meshes"][0]["primitives"][0]["attributes"]), ["POSITION", "TEXCOORD_0"])

    def test_another_look_of_the_model_keeps_its_own_colours(self):
        red, blue = ("data:image/png;base64," + base64.b64encode(png(name)).decode() for name in ("red", "blue"))
        path = self.gltf([self.LEFT], uvs=[(0, 0), (1, 0), (0, 1)], material={}, extensionsUsed=["KHR_materials_variants"], textures=[{"source": 0}, {"source": 1}],
                         images=[{"uri": red}, {"uri": blue}], extensions={"KHR_materials_variants": {"variants": [{"name": "red"}, {"name": "blue"}]}})
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": n}}} for n in range(2)]
        model["meshes"][0]["primitives"][0]["material"] = 0
        model["meshes"][0]["primitives"][0]["extensions"] = {"KHR_materials_variants": {"mappings": [{"material": n, "variants": [n]} for n in range(2)]}}
        after, _ = read_glb(self.unwrap(self.save("looks.gltf", json.dumps(model)))["mesh"]["path"])
        part = after["meshes"][0]["primitives"][0]
        looks = [after["materials"][m["material"]]["pbrMetallicRoughness"]["baseColorTexture"] for m in part["extensions"]["KHR_materials_variants"]["mappings"]]
        self.assertEqual([look.get("texCoord", 0) for look in looks], [0, 1])       # the red one is the look it opens with
        self.assertIn("TEXCOORD_1", part["attributes"])
        self.assertEqual(looks[0], after["materials"][part["material"]]["pbrMetallicRoughness"]["baseColorTexture"])
        self.assertEqual(len(after["images"]), 2)

    def test_pictures_go_on_past_their_edges_in_their_own_way(self):
        data = io.BytesIO()
        Image.fromarray(np.uint8([[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (255, 255, 255)]])).resize((64, 64), 0).save(data, "PNG")
        square = [[(0, 0, 0), (1, 0, 0), (1, 1, 0)], [(0, 0, 0), (1, 1, 0), (0, 1, 0)]]
        spots = np.array([(-1, -1), (2, -1), (2, 2), (-1, -1), (2, 2), (-1, 2)], float)
        pixels = np.uint8([[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (255, 255, 255)]])
        ways = {10497: lambda v: v % 1, 33071: lambda v: np.clip(v, 0.1, 0.9), 33648: lambda v: 1 - abs(v % 2 - 1)}
        for across, down, turn in ((10497, 10497, {}), (33071, 33071, {}), (33648, 33648, {}), (10497, 33071, {}), (33648, 10497, {}), (33071, 33648, {}),
                                   (10497, 10497, {"offset": [0.25, 0.5], "rotation": 0.5, "scale": [0.8, 1.3]})):
            with self.subTest(across=across, down=down, turn=turn):
                path = self.gltf(square, uvs=spots, textures=[{"source": 0, "sampler": 0}], samplers=[{"wrapS": across, "wrapT": down}],
                                 material={"pbrMetallicRoughness": {"baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": turn}}}},
                                 images=[{"uri": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()}], extensionsUsed=["KHR_texture_transform"])
                result = self.unwrap(path, size=512)
                points, places = self.triangles(result)
                picture, checked = self.look(result["picture"]["path"]), 0
                for x, y in np.random.default_rng(1).random((60, 2)):
                    own = next(n for n in range(2) if any(np.allclose(p[:2], (1, 0) if x > y else (0, 1)) for p in points[n]))
                    shares = np.linalg.solve(np.c_[points[own][:, :2], np.ones(3)].T, (x, y, 1))
                    u, v = np.array((3 * x - 1, 3 * y - 1)) * turn.get("scale", 1)
                    angle = turn.get("rotation", 0)
                    u, v = np.array((np.cos(angle) * u + np.sin(angle) * v, -np.sin(angle) * u + np.cos(angle) * v)) + turn.get("offset", 0)
                    u, v = ways[across](u), ways[down](v)
                    if min(abs(u * 2 - round(u * 2)), abs(v * 2 - round(v * 2))) < 0.08:
                        continue        # too close to where two colours meet
                    checked += 1
                    np.testing.assert_allclose(picture.getpixel(tuple(np.floor(shares @ places[own]).astype(int).tolist())), pixels[int(v * 2), int(u * 2)], atol=3)
                self.assertGreater(checked, 25)

    def test_a_smooth_coin_does_not_take_minutes(self):
        import time
        turn = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
        text = "".join(f"v {x} {y} 0\n" for x, y in zip(np.cos(turn), np.sin(turn)))
        path = self.save("coin.obj", text + "".join(f"f 1 {n} {n + 1}\n" for n in range(2, 3000)))
        began = time.monotonic()
        props = self.unwrap(path, size=512)["mesh"]["props"]
        self.assertLess(time.monotonic() - began, 30)           # it took 80 seconds when long thin triangles were searched as whole boxes
        self.assertEqual(props["pieces"], 1)

    def test_the_grid_points_inside_a_triangle_are_found(self):
        adapter._load_blender()
        import unwrap
        corners = np.random.default_rng(3).random((200, 3, 2)) * 40
        corners[:50] = np.round(corners[:50])          # with points right on the corners and sides
        corners[50:100, 2] = corners[50:100, 1] + 0.3       # and with slivers
        with mock.patch.object(unwrap, "_batches", lambda sizes, most, real=unwrap._batches: real(sizes, 700)):
            found = {(int(n), int(x), int(y)) for batch in unwrap._cover(corners) for n, x, y in zip(*batch)}
        y, x = np.mgrid[:41, :41]
        for number, (a, b, c) in enumerate(corners):
            sides = np.array([(q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]) for p, q in ((a, b), (b, c), (c, a))])
            sure, never = (sides > 1e-3).all(0) | (sides < -1e-3).all(0), (sides.max(0) > 1e-3) & (sides.min(0) < -1e-3)
            own = np.zeros((41, 41), bool)
            for n, column, row in found:
                if n == number:
                    own[row, column] = True
            self.assertTrue(own[sure].all(), number)
            self.assertFalse(own[never].any(), number)
            self.assertFalse(own[np.abs(sides).min(0) < 1e-9].any(), number)

    def test_paintings_of_all_kinds_look_as_they_do_elsewhere(self):
        path = self.gltf([self.LEFT], material={"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]}})
        painting = os.path.join(self.tmp, "painted.png")
        Image.fromarray(np.full((64, 64), 32896, np.uint16)).save(painting)         # 16 bits of grey
        self.assertEqual(self.look(self.unwrap(path, painting=painting)["picture"]["path"]).getpixel((5, 5)), (128, 128, 128))
        turned, exif = Image.new("RGB", (64, 64)), Image.Exif()
        turned.paste("white", (0, 0, 64, 32))
        exif[0x0112] = 3
        turned.save(painting[:-3] + "jpg", exif=exif)
        result = self.look(self.unwrap(path, painting=painting[:-3] + "jpg")["picture"]["path"])
        self.assertLess(result.getpixel((30, 5))[0], 20)
        self.assertGreater(result.getpixel((30, 60))[0], 235)
        clear = Image.new("RGBA", (128, 128))
        clear.paste("yellow", (0, 0, 128, 64))
        clear.save(painting)
        result = self.unwrap(path, painting=painting)
        seen, picture = self.owners(self.triangles(result)[1], 128) > 0, self.look(result["picture"]["path"])
        self.assertEqual(picture.mode, "RGB")
        self.assertEqual({tuple(c) for c in np.asarray(picture)[64:][seen[64:]].tolist()}, {(0, 0, 255)})      # nothing painted: the old colour
        self.assertEqual({tuple(c) for c in np.asarray(picture)[:64][seen[:64]].tolist()} | {(255, 255, 0)}, {(255, 255, 0)})
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 100):
            self.stopped(path, "picture.too-large", painting=painting)

    def test_models_of_printers_stand_up_and_become_grey(self):
        corners = np.array([(0, 0, 0), (1, 0, 0), (0, 0, 2)], "<f4")            # two units high
        data = b"\0" * 80 + struct.pack("<I", 1) + struct.pack("<12fH", 0, 1, 0, *corners.ravel(), 0)
        result = self.unwrap(self.save("part.stl", data))
        points, spots = self.triangles(result)
        self.assertAlmostEqual(np.ptp(points[0][:, 1]), 2, places=5)
        middle = tuple(np.floor(spots[0].mean(0)).astype(int).tolist())
        np.testing.assert_allclose(self.look(result["picture"]["path"]).getpixel(middle), (231, 231, 231), atol=1)

    def test_what_cannot_be_unwrapped_is_refused(self):
        self.stopped(self.save("points.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\n"), "model.nothing-to-draw")
        self.stopped(self.save("cut.stl", b"\0" * 80 + struct.pack("<I", 9)), "model.unreadable")
        self.stopped(self.save("outside.gltf", json.dumps({"asset": {"version": "2.0"}, "buffers": [{"uri": "model.bin", "byteLength": 9}]})), "model.missing-files")
        self.stopped(self.row("packed.gltf", PACKED), "model.compressed")
        self.stopped(self.gltf([self.LEFT], images=[{"uri": "bumps.png"}], textures=[{"source": 0}], material={"normalTexture": {"index": 0}}), "model.missing-files")
        for name, text in (("numbers.gltf", b'{"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}], "accessors": [3]}'), ("text.glb", b"glTF"), ("list.gltf", b"[]"), ("half.gltf", b'{"meshes": [{"primitives": [{"attributes": {"POSITION": 4}}]}]}')):
            self.stopped(self.save(name, text), "model.unreadable")
        with mock.patch.object(adapter, "MOST_FACES", 5):
            self.stopped(CUBE, "model.too-large")

    def test_a_picture_that_does_not_open_is_named(self):
        image = "data:image/png;base64," + base64.b64encode(b"not a picture").decode()
        path = self.gltf([self.LEFT], uvs=[(0, 1), (1, 1), (0, 0)], textures=[{"source": 0}], images=[{"uri": image}],
                         material={"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}})
        self.stopped(path, "model.missing-files")

    def every_list(self):
        """A sound model holding a list of every kind the writer carries, a shape key, a material and a picture."""
        plate = np.reshape([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 0), (1, 0, 1), (0, 0, 1)], (-1, 3))
        lists = {"P": self.packed(plate), "U": self.packed(plate[:, [0, 2]] * 0.8 + 0.1),
                 "N": self.packed([(0, 1, 0)] * 6), "C": self.packed([(1, 1, 1, 1)] * 6),
                 "I": self.packed([0, 1, 2, 3, 4, 5], "<u2"), "M": self.packed(plate * 0.0)}
        primitive = {"attributes": {"POSITION": "P", "TEXCOORD_0": "U", "NORMAL": "N", "COLOR_0": "C"},
                     "indices": "I", "material": 0}
        image = "data:image/png;base64," + base64.b64encode(png("red")).decode()
        path = self.assemble("every.gltf", lists, [primitive], images=[{"uri": image}], samplers=[{}],
                             materials=[{"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]},
                                         "normalTexture": {"index": 0}}], textures=[{"source": 0, "sampler": 0}])
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": list(lists).index("M")}]
        return model

    def missing_numbers(self):
        """Each way a file can name a list or a picture it does not have, as a change to a sound model."""
        def attribute(name, value):
            def hurt(model):
                model["meshes"][0]["primitives"][0]["attributes"][name] = value
            return hurt

        def stored(name, where, value):
            def hurt(model):
                model["accessors"][model["meshes"][0]["primitives"][0]["attributes"][name]][where] = value
            return hurt

        def picture(where, value):
            def hurt(model):
                holder = model["materials"][0]["normalTexture"] if where == "index" else model["textures"][0]
                holder[where] = value
            return hurt

        def indices(model):
            model["meshes"][0]["primitives"][0]["indices"] = 99

        def indices_below_zero(model):
            model["meshes"][0]["primitives"][0]["indices"] = -1

        def shape_key(model):
            model["meshes"][0]["primitives"][0]["targets"][0]["POSITION"] = 99

        def count(model):
            model["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = len(model["accessors"])

        def no_pictures(model):
            model["materials"][0]["normalTexture"] = {"index": 0}
            del model["textures"], model["images"]

        def extension(body):        # a known (KHR) top-level extension, which _drop_pictures walks like a material
            def hurt(model):
                model["extensions"] = {"KHR_shadow": body}
            return hurt

        def texture(body):          # replace the bump's texture with one shaped like body
            def hurt(model):
                model["textures"][0] = body
            return hurt

        def view(where, value):     # damage the normal's own buffer view
            def hurt(model):
                number = model["accessors"][model["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]]["bufferView"]
                model["bufferViews"][number][where] = value
            return hurt

        def shape_key_short(model):
            model["accessors"][model["meshes"][0]["primitives"][0]["targets"][0]["POSITION"]]["count"] = 3

        return {
            "a list names 99": attribute("NORMAL", 99),
            "a spare layout names 99": attribute("TEXCOORD_1", 99),
            "the indices name 99": indices,
            "the indices below zero": indices_below_zero,
            "a shape key names 99": shape_key,
            "a number below zero": attribute("NORMAL", -1),
            "a number that is not whole": attribute("NORMAL", 1.5),
            "a number given as true": attribute("NORMAL", True),
            "the number of lists itself": count,
            "a buffer view that is not there": stored("NORMAL", "bufferView", 99),
            "a buffer view below zero": stored("NORMAL", "bufferView", -1),
            "a list longer than its buffer view": stored("NORMAL", "count", 999),
            "a view that starts beyond its buffer": view("byteOffset", 10 ** 6),
            "a view that names no buffer": view("buffer", 99),
            "a normal a row short of the points": stored("NORMAL", "count", 3),
            "a shape key a row short of the points": shape_key_short,
            "a picture in a file without any": no_pictures,
            "a picture that is not there": picture("index", 5),
            "a picture below zero": picture("index", -1),
            "a picture with no image": picture("source", 99),
            "a picture whose image is not a whole number": picture("source", 1.5),
            "a picture with no sampler": picture("sampler", 99),
            "a fallback source that is not there":
                texture({"extensions": {"EXT_texture_webp": {"source": 0}}, "source": 99}),
            "a fallback source that is the count":
                texture({"extensions": {"EXT_texture_webp": {"source": 0}}, "source": 1}),
            "a basisu source that is not there": texture({"extensions": {"KHR_texture_basisu": {"source": 99}}}),
            "a basisu source that is the count": texture({"extensions": {"KHR_texture_basisu": {"source": 1}}}),
            "a source in an extension the file does not list":
                texture({"source": 0, "extensions": {"VENDOR_x": {"source": 99}}}),
            "an extension names a picture that is not there": extension({"glowTexture": {"index": 99}}),
            "an extension holds a source that is not there": extension({"source": 99}),
        }

    def no_layout(self):
        """The file has to be refused before a layout is made, which can take minutes."""
        import unwrap
        return mock.patch.object(unwrap, "lay_out", side_effect=AssertionError("a layout was made first"))

    def test_a_list_or_picture_the_file_does_not_name_refuses_it(self):
        sound = self.every_list()
        self.unwrap(self.save("sound.gltf", json.dumps(sound)))      # the model is otherwise sound
        for case, hurt in self.missing_numbers().items():
            with self.subTest(case=case), self.no_layout():
                model = json.loads(json.dumps(sound))
                hurt(model)
                self.stopped(self.save("hurt.gltf", json.dumps(model)), "model.unreadable")

    def every_kept_list(self):
        """A sound model that also holds what the writer copies as it is: points, bones, movements, copies, an image."""
        model = self.every_list()
        blob = base64.b64decode(model["buffers"][0]["uri"].split(",")[1])

        def view(data):
            nonlocal blob
            model["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
            blob += data + b"\0" * (-len(data) % 4)
            return len(model["bufferViews"]) - 1

        def add(rows, kind, **more):
            stored = view(np.asarray(rows, "<f4").tobytes())
            model["accessors"].append({"bufferView": stored, "componentType": 5126, "count": len(rows), "type": kind,
                                       **more})
            return len(model["accessors"]) - 1

        patch = {"count": 1, "indices": {"bufferView": view(b"\1"), "componentType": 5121},
                 "values": {"bufferView": view(bytes(12))}}
        spots, times = add(self.LEFT, "VEC3", sparse=patch), add([0, 1], "SCALAR")
        model["images"] = [{"mimeType": "image/png", "bufferView": view(png("red"))}]
        model["meshes"][0]["primitives"].append({"attributes": {"POSITION": spots}, "mode": 0})
        model["nodes"] = [{"mesh": 0}, {"extensions": {"EXT_mesh_gpu_instancing": {
            "attributes": {"TRANSLATION": add(self.LEFT, "VEC3")}}}}]
        model["scenes"][0]["nodes"] = [0, 1]
        model["extensionsUsed"] = ["EXT_mesh_gpu_instancing"]
        model["skins"] = [{"joints": [1], "inverseBindMatrices": add([np.eye(4).ravel()], "MAT4")}]
        model["animations"] = [{"channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}],
                                "samplers": [{"input": times, "output": add([(0, 0, 0), (1, 0, 0)], "VEC3")}]}]
        model["buffers"] = [{"byteLength": len(blob), "uri": "data:application/octet-stream;base64,"
                             + base64.b64encode(blob).decode()}]
        return model

    def kept_numbers(self):
        """Changes to that model after which something that stays would point to what the writer adds, and the reply."""
        def points(model):
            return model["meshes"][0]["primitives"][1]

        def stored(model):
            return model["accessors"][points(model)["attributes"]["POSITION"]]

        def bones(model):
            return model["skins"][0]

        def moves(model):
            return model["animations"][0]["samplers"][0]

        def image(model):
            return model["images"][0]
        no_list, no_data = "a list of numbers that is not in it", "a part of the data of this model is missing"
        cases = {
            "points": (lambda m: points(m)["attributes"], "POSITION", "accessors", no_list),
            "the order of points": (points, "indices", "accessors", no_list),
            "bones": (bones, "inverseBindMatrices", "accessors", no_list),
            "the times of a movement": (moves, "input", "accessors", no_list),
            "the values of a movement": (moves, "output", "accessors", no_list),
            "copies": (lambda m: m["nodes"][1]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"], "TRANSLATION",
                       "accessors", no_list),
            "the data of points": (stored, "bufferView", "bufferViews", no_data),
            "the rows of a sparse list": (lambda m: stored(m)["sparse"]["indices"], "bufferView", "bufferViews",
                                          no_data),
            "the values of a sparse list": (lambda m: stored(m)["sparse"]["values"], "bufferView", "bufferViews",
                                            no_data),
            "the data of an image": (image, "bufferView", "bufferViews", no_data),
        }

        def number(holder, key, lists, past):
            def hurt(model):
                holder(model)[key] = len(model[lists]) + past
            return hurt

        def added(model):       # the writer gives what it adds a buffer below zero
            model["bufferViews"][image(model)["bufferView"]]["buffer"] = -1

        def unused(model):      # an unknown extension keeps every image in the file, also one that no texture names
            model["images"].append({"mimeType": "image/png", "bufferView": len(model["bufferViews"])})
            model["extensionsUsed"].append("VENDOR_x")
        found = {f"{case}, {past} past the count": (number(holder, key, lists, past), said)
                 for case, (holder, key, lists, said) in cases.items() for past in (0, 90)}
        return {**found, "an image in a buffer below zero": (added, no_data),
                "an image nobody names": (unused, no_data)}

    def test_what_stays_in_the_file_never_points_to_what_the_writer_adds(self):
        sound = self.every_kept_list()
        self.unwrap(self.save("sound.gltf", json.dumps(sound)))
        for case, (hurt, said) in self.kept_numbers().items():
            with self.subTest(case=case), self.no_layout():
                model = json.loads(json.dumps(sound))
                hurt(model)
                path, out = self.save("hurt.gltf", json.dumps(model)), tempfile.mkdtemp(dir=self.tmp)
                with self.assertRaisesRegex(adapter.Stop, said) as caught:
                    adapter.unwrap_model(path, self.CHOICES, out)
                self.assertEqual(caught.exception.code, "model.unreadable")

    def test_a_model_without_surfaces_is_told_so_also_when_a_number_is_wrong(self):
        points = self.every_kept_list()
        points["meshes"][0]["primitives"] = [{"attributes": {"POSITION": 99}, "mode": 0}]
        for model in (points, {"asset": {"version": "2.0"}}):
            self.stopped(self.save("empty.gltf", json.dumps(model)), "model.nothing-to-draw")

    def test_a_list_that_stays_may_hold_numbers_of_a_kind_not_known_here(self):
        model = self.every_kept_list()
        model["accessors"][model["animations"][0]["samplers"][0]["output"]]["componentType"] = 5130     # 64 bits
        model["extensionsUsed"].append("KHR_accessor_float64")
        model["nodes"][0]["extensions"] = None      # says nothing, so it is no reason to refuse the model
        after = read_glb(self.unwrap(self.save("wide.gltf", json.dumps(model)))["mesh"]["path"])[0]
        self.assertEqual(after["accessors"][after["animations"][0]["samplers"][0]["output"]]["componentType"], 5130)

    def vendor_model(self, number=7, listed=True):
        """An unknown extension with a number of its own: at a surface, at points, and inside a known one at the top."""
        model = self.every_kept_list()
        own = {"ACME_palette": {"paletteTexture": {"index": number}, "source": number}}
        model["materials"][0]["extensions"] = json.loads(json.dumps(own))
        coat = {"clearcoatFactor": 1, "extensions": own}
        model["materials"].append({"extensions": {"KHR_materials_clearcoat": coat}})
        model["meshes"][0]["primitives"][1]["material"] = 1
        model["extensions"] = {"KHR_shadow": {"lights": [{"extensions": own}]}}
        model["extensionsUsed"] += ["KHR_materials_clearcoat"] + ["ACME_palette"] * listed
        return model

    def vendor_numbers(self, result):
        model = read_glb(result["mesh"]["path"])[0]
        coat = model["materials"][1]["extensions"]["KHR_materials_clearcoat"]
        [top] = model["extensions"]["KHR_shadow"]["lights"]
        holders = model["materials"][0], coat, top
        found = [holder["extensions"]["ACME_palette"] for holder in holders]
        numbers = [own["paletteTexture"]["index"] for own in found]
        self.assertEqual(found, [{"paletteTexture": {"index": number}, "source": number} for number in numbers])
        return numbers

    def bad_pictures_beside_a_vendor(self):
        """Files in which a number has to name a picture, although an unknown extension is there."""
        known = self.vendor_model()
        known["materials"][1]["extensions"]["KHR_materials_clearcoat"]["clearcoatTexture"] = {"index": 7}
        # when the file does not list the extension, the writer follows its number like any other
        material, top = self.vendor_model(listed=False), self.vendor_model(listed=False)
        del material["extensions"], top["materials"][0]["extensions"], top["materials"][1]["extensions"]
        return {"a known extension": known, "an unlisted extension in a material": material,
                "an unlisted extension at the top": top}

    def test_a_number_that_only_an_unknown_extension_knows_does_not_refuse_the_model(self):
        result = self.unwrap(self.save("own.gltf", json.dumps(self.vendor_model())))
        self.assertEqual(self.vendor_numbers(result), [7, 7, 7])
        for case, model in self.bad_pictures_beside_a_vendor().items():
            with self.subTest(case=case), self.no_layout():
                self.stopped(self.save("bad.gltf", json.dumps(model)), "model.unreadable")

    def sparse_plate(self, count):
        """A plate whose NORMAL is a sparse accessor patching three rows; its sparse count is set to count."""
        plate = np.reshape([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 0), (1, 0, 1), (0, 0, 1)], (-1, 3)).astype("<f4")
        blobs = [plate.tobytes(), (plate[:, [0, 2]] * 0.8 + 0.1).astype("<f4").tobytes(),
                 np.array([0, 1, 2, 3, 4, 5], "<u2").tobytes(), np.array([0, 1, 2], "u1").tobytes(),
                 np.tile(np.float32([1, 0, 0]), (3, 1)).tobytes()]
        views, blob = [], b""
        for part in blobs:
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(part)})
            blob += part + b"\0" * (-len(part) % 4)
        normal = {"componentType": 5126, "count": 6, "type": "VEC3",     # base zero, the sparse part patches three rows
                  "sparse": {"count": count, "indices": {"bufferView": 3, "componentType": 5121},
                             "values": {"bufferView": 4}}}
        accessors = [{"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3"},
                     {"bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC2"},
                     {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}, normal]
        uri = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
        doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
               "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "NORMAL": 3},
                                           "indices": 2}]}],
               "accessors": accessors, "bufferViews": views,
               "buffers": [{"byteLength": len(blob), "uri": uri}]}
        return self.save("sparse.gltf", json.dumps(doc))

    def sparse_rows(self, rows, kind=5121):
        """A plate with a list of its own (how the wind moves each point) that replaces these rows."""
        with open(self.sparse_plate(3), encoding="utf-8") as f:
            model = json.load(f)
        attributes, store = model["meshes"][0]["primitives"][0]["attributes"], model["buffers"][0]
        attributes["_WIND"] = attributes.pop("NORMAL")
        blob = bytearray(base64.b64decode(store["uri"].split(",")[1]))
        start = model["bufferViews"][3]["byteOffset"]
        blob[start:start + 3] = np.array(rows, "i1" if kind == 5120 else "u1").tobytes()
        store["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
        model["accessors"][attributes["_WIND"]]["sparse"]["indices"]["componentType"] = kind
        return self.save("wind.gltf", json.dumps(model))

    OUTSIDE = (([0, 1, 99], 5121), ([0, 1, 6], 5121), ([0, 1, -1], 5120))       # the list has six rows

    def test_a_sparse_row_outside_its_list_is_a_damaged_model(self):
        self.unwrap(self.sparse_rows([0, 1, 5]))
        for rows, kind in self.OUTSIDE:
            with self.subTest(rows=rows):
                self.stopped(self.sparse_rows(rows, kind), "model.unreadable")

    def second_colours(self, count, sparse):
        """A model with a second list of corner colours, which has this count, or its sparse part does."""
        model = self.every_list()
        attributes = model["meshes"][0]["primitives"][0]["attributes"]
        colours = model["accessors"][attributes["COLOR_0"]]
        attributes["COLOR_1"] = len(model["accessors"])
        part = {"bufferView": colours["bufferView"], "componentType": 5121}
        more = {"sparse": {"count": count, "indices": part, "values": part}} if sparse else {"count": count}
        model["accessors"].append({**colours, **more})
        return model

    def odd_counts(self):
        """Models with a second list of corner colours whose count, or that of its sparse part, is no whole number."""
        for value in (None, 5.5, True, -1, "6"):
            for sparse in (False, True):
                yield f"{value!r}, sparse {sparse}", self.second_colours(value, sparse)

    def test_a_count_that_is_no_whole_number_is_a_damaged_model(self):
        for case, model in self.odd_counts():
            with self.subTest(case=case), self.no_layout():
                self.stopped(self.save("count.gltf", json.dumps(model)), "model.unreadable")

    def decimals(self):
        """Ways to make a model from a number, which the file may write as 6 or as 6.0, and the number to use."""
        kept = self.every_kept_list()
        moves, points = kept["animations"][0]["samplers"][0], kept["meshes"][0]["primitives"][1]["attributes"]

        def named(holder, key):
            def made(number):
                holder[key], was = number, holder[key]
                model = json.loads(json.dumps(kept))
                holder[key] = was
                return model
            return made

        def every_count(number):
            model = self.second_colours(number, False)
            for accessor in model["accessors"]:
                accessor["count"] = number
            return model
        return {"the times of a movement": (named(moves, "input"), moves["input"]),
                "points": (named(points, "POSITION"), points["POSITION"]),
                "a count": (lambda number: self.second_colours(number, False), 6),
                "a sparse count": (lambda number: self.second_colours(number, True), 2),
                "every count": (every_count, 6)}

    def same_with_decimals(self, run):
        for case, (made, number) in self.decimals().items():
            with self.subTest(case=case):
                found = []
                for value in (number, float(number)):
                    path = run(self.save("number.gltf", json.dumps(made(value))))["mesh"]["path"]
                    with open(path, "rb") as f:
                        data = f.read()
                    found.append((read_glb(path)[0], data[20 + struct.unpack("<I", data[12:16])[0]:]))
                self.assertEqual(*found)        # 6 and 6.0 are equal here, and what stays is written as it was
            with self.subTest(case=case, fraction=True):
                self.stopped(self.save("number.gltf", json.dumps(made(number + 0.5))), "model.unreadable")

    def test_a_whole_number_written_as_a_decimal_is_read_as_one(self):
        self.same_with_decimals(self.unwrap)

    def materials(self):
        """Ways to make a model from a number of a material, by who names it, and a number that is in the file."""
        sound = self.every_kept_list()
        sound["materials"] += [{}, {"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]}}]
        sound["extensionsUsed"].append("KHR_materials_variants")
        sound["extensions"] = {"KHR_materials_variants": {"variants": [{"name": "red"}, {"name": "blue"}]}}
        surface, points = sound["meshes"][0]["primitives"]
        for primitive, numbers in ((surface, (0, 2)), (points, (1, 1))):
            primitive["material"] = numbers[0]
            primitive["extensions"] = {"KHR_materials_variants": {
                "mappings": [{"material": number, "variants": [n]} for n, number in enumerate(numbers)]}}

        def named(holder):
            def made(number):
                holder["material"], was = number, holder["material"]
                model = json.loads(json.dumps(sound))
                holder["material"] = was
                return model
            return made, holder["material"]

        def variant(primitive):
            return primitive["extensions"]["KHR_materials_variants"]["mappings"][1]
        return {"a surface": named(surface), "points": named(points), "a variant": named(variant(surface)),
                "a variant of points": named(variant(points))}

    def missing_materials(self):
        """Models in which a part or a variant names a material that is not one of the three in the file."""
        for case, (made, _) in self.materials().items():
            for number in (99, 3, -1, 1.5, True, "1", *((None,) if "variant" in case else ())):
                yield f"{case}, {number!r}", made(number)

    NO_MATERIAL = "points to a material that is not in it"

    def test_a_material_that_is_not_in_the_file_refuses_it(self):
        for case, model in self.missing_materials():
            with self.subTest(case=case), self.no_layout():
                path, out = self.save("look.gltf", json.dumps(model)), tempfile.mkdtemp(dir=self.tmp)
                with self.assertRaisesRegex(adapter.Stop, self.NO_MATERIAL) as caught:
                    adapter.unwrap_model(path, self.CHOICES, out)
                self.assertEqual(caught.exception.code, "model.unreadable")

    def sound_materials(self, run):
        """What is sound stays so: a number written as 1.0, a part that names no material, and points with a null."""
        for case, (made, number) in self.materials().items():
            with self.subTest(case=case):
                found = []
                for value in (number, float(number)):
                    with open(run(self.save("look.gltf", json.dumps(made(value))))["mesh"]["path"], "rb") as f:
                        found.append(f.read())
                self.assertEqual(*found)
        model = self.materials()["points"][0](None)
        parts = model["meshes"][0]["primitives"]
        del parts[0]["material"]
        name = "KHR_materials_variants"
        parts += [{**parts[1], "extensions": empty} for empty in (None, {name: None}, {name: {"mappings": None}})]
        after = read_glb(run(self.save("none.gltf", json.dumps(model)))["mesh"]["path"])[0]["meshes"][0]["primitives"]
        self.assertEqual([part["material"] for part in after], [3, *[None] * 4])    # the surface gets one of its own

    def test_a_material_that_is_in_the_file_or_not_named_is_sound(self):
        self.sound_materials(self.unwrap)

    def shape_keys(self):
        """A model whose shape keys move points and colours, only colours, only a layout, and the last two."""
        first = [(0, 0), (1, 0), (0, 1)]
        lists = {"P": self.packed(self.LEFT), "U": self.packed(first), "C": self.packed([(1, 0, 0, 1)] * 3),
                 "I": self.packed([0, 1, 2], "<u2"), "MP": self.packed(np.array(self.LEFT) / 4),
                 "MC": self.packed([(0, 0.5, 0, 0)] * 3), "MU": self.packed(np.array(first) / 8)}
        moves = {"POSITION": "MP", "COLOR_0": "MC", "TEXCOORD_0": "MU"}
        targets = [{name: list(lists).index(moves[name]) for name in names} for names in
                   (("POSITION", "COLOR_0"), ("COLOR_0",), ("TEXCOORD_0",), ("COLOR_0", "TEXCOORD_0"))]
        path = self.assemble("keys.gltf", lists, [{"attributes": {"POSITION": "P", "TEXCOORD_0": "U", "COLOR_0": "C"},
                                                   "indices": "I", "targets": targets}])
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        model["meshes"][0]["weights"] = [0.1, 0.2, 0.3, 0.4]
        return self.save("keys.gltf", json.dumps(model))

    def still_shape_keys(self, result, still):
        """Every weight still has its shape key, and those named in still move each point by nothing."""
        model, values = read_glb(result["mesh"]["path"])
        [mesh] = model["meshes"]
        [part] = mesh["primitives"]
        self.assertEqual(len(part["targets"]), len(mesh["weights"]))
        order = values(part["indices"]).ravel()
        np.testing.assert_allclose(values(part["targets"][0]["POSITION"])[order], np.array(self.LEFT) / 4)
        self.assertEqual(sorted(part["targets"][0]), ["POSITION"])
        for number in still:
            self.assertEqual(sorted(part["targets"][number]), ["POSITION"])
            stored = model["accessors"][part["targets"][number]["POSITION"]]
            self.assertEqual((stored["type"], stored["componentType"]), ("VEC3", 5126))
            self.assertEqual((stored["min"], stored["max"]), ([0, 0, 0], [0, 0, 0]))     # the format asks for both
            rows = values(part["targets"][number]["POSITION"])
            self.assertEqual((len(rows), rows.any()), (len(values(part["attributes"]["POSITION"])), False))
        return part["targets"]

    def still_cube(self, run, **settings):
        """A cube whose sides share their points has more of them once it is cut, and a still shape key fits those."""
        order = np.array([(a, b, c, a, c, d) for a, b, c, d in SIDES]).ravel()
        lists = {"P": self.packed(CORNERS), "C": self.packed(np.ones((8, 4))), "I": self.packed(order, "<u2"),
                 "MC": self.packed(np.full((8, 4), -0.5))}
        primitive = {"attributes": {"POSITION": "P", "COLOR_0": "C"}, "indices": "I",
                     "targets": [{"COLOR_0": list(lists).index("MC")}]}
        model, values = read_glb(run(self.assemble("cube.gltf", lists, [primitive]), **settings)["mesh"]["path"])
        [part] = model["meshes"][0]["primitives"]
        points, still = values(part["attributes"]["POSITION"]), values(part["targets"][0]["POSITION"])
        self.assertGreater(len(points), len(CORNERS))
        self.assertEqual((still.shape, still.any()), (points.shape, False))

    def test_a_shape_key_that_moves_no_points_stays_a_shape_key(self):
        self.still_shape_keys(self.unwrap(self.shape_keys()), (1, 2, 3))
        self.still_cube(self.unwrap)

    def test_the_layouts_of_a_shape_key_are_left_out(self):
        lists = {"P": self.packed(self.LEFT), "U": self.packed([(0, 0), (1, 0), (0, 1)]),
                 "M": self.packed(np.array(self.LEFT) / 4), "MU": self.packed([(0.1, 0.1), (0.2, 0.1), (0.1, 0.2)])}
        targets = [{"POSITION": list(lists).index("M"), "TEXCOORD_1": list(lists).index("MU")}]
        primitive = {"attributes": {"POSITION": "P", "TEXCOORD_0": "U", "TEXCOORD_1": "U"}, "material": 0,
                     "targets": targets}
        path = self.assemble("shape.gltf", lists, [primitive], textures=[{"source": 0}],
                             materials=[{"normalTexture": {"index": 0, "texCoord": 1}}],
                             images=[{"uri": "data:image/png;base64," + base64.b64encode(png("red")).decode()}])
        part = read_glb(self.unwrap(path)["mesh"]["path"])[0]["meshes"][0]["primitives"][0]
        self.assertIn("TEXCOORD_1", part["attributes"])         # the bump still uses the layout itself
        self.assertEqual([sorted(target) for target in part["targets"]], [["POSITION"]])

    def test_a_scan_is_see_through_only_where_its_corners_are(self):
        for opacity, mode, look in ((255, "RGB", "OPAQUE"), (128, "RGBA", "BLEND")):
            with self.subTest(opacity=opacity):
                rows = "".join(f"{x} {y} 0 255 0 0 {clear}\n" for x, y, clear in
                               ((0, 0, opacity), (1, 0, 255), (1, 1, 255), (0, 1, 255)))
                kinds = [*(f"float {name}" for name in "xyz"),
                         *(f"uchar {name}" for name in ("red", "green", "blue", "alpha"))]
                head = "".join(f"property {kind}\n" for kind in kinds)
                path = self.save("scan.ply", f"ply\nformat ascii 1.0\nelement vertex 4\n{head}element face 1\n"
                                             f"property list uchar int vertex_indices\nend_header\n{rows}4 0 1 2 3\n")
                result = self.unwrap(path)
                self.assertEqual(self.look(result["picture"]["path"]).mode, mode)
                material = read_glb(result["mesh"]["path"])[0]["materials"][0]
                self.assertEqual(material.get("alphaMode", "OPAQUE"), look)

    def side_by_side(self, rows):
        """Points and normals by turns in one piece of data. The list of the normals ends with this many rows."""
        both = np.c_[np.reshape(plate(0), (-1, 3)), np.tile((0, 1, 0), (6, 1))].astype("<f4")
        kind = {"componentType": 5126, "type": "VEC3", "count": 6}
        lists = {"P": (both.tobytes(), {"byteStride": 24}, {**kind}),
                 "N": (b"", {"byteOffset": 12, "byteStride": 24, "byteLength": 24 * (rows - 1) + 12}, {**kind})}
        return self.assemble("side by side.gltf", lists, [{"attributes": {"POSITION": "P", "NORMAL": "N"}}])

    def test_the_last_row_of_a_list_beside_another_needs_no_room_behind_it(self):
        result = self.unwrap(self.side_by_side(6))
        part = read_glb(result["mesh"]["path"])[0]["meshes"][0]["primitives"][0]
        rows = self.elements(result, part["attributes"]["NORMAL"])
        self.assertEqual(np.unique(rows, axis=0).tolist(), [[0, 1, 0]])
        with self.no_layout():          # five rows are more bytes than six normals alone would take
            self.stopped(self.side_by_side(5), "model.unreadable")

    def test_a_list_without_rows_that_is_left_out_is_not_too_short(self):
        model = self.every_list()       # the unwrap leaves a second list of colours out; a list it carries needs rows
        # it begins behind the end of its data, where it has nothing to read
        empty = {"bufferView": 0, "byteOffset": 96, "count": 0, "componentType": 5126, "type": "VEC4"}
        model["accessors"].append(empty)
        model["meshes"][0]["primitives"][0]["attributes"]["COLOR_1"] = len(model["accessors"]) - 1
        self.unwrap(self.save("no rows.gltf", json.dumps(model)))

    def test_a_damaged_image_that_leaves_the_file_is_no_reason_to_refuse_it(self):
        model = self.every_kept_list()          # every extension is known, so an image that nobody names goes
        model["images"].append({"mimeType": "image/png", "bufferView": 99})
        after = read_glb(self.unwrap(self.save("spare.gltf", json.dumps(model)))["mesh"]["path"])[0]
        self.assertEqual(len(after["images"]), 2)       # the new picture and that of the bumps

    def test_null_extensions_of_a_texture_are_sound_beside_an_unknown_extension(self):
        model = self.vendor_model()
        model["textures"][0]["extensions"] = None
        self.assertEqual(self.vendor_numbers(self.unwrap(self.save("null.gltf", json.dumps(model)))), [7, 7, 7])

    def test_deep_notes_beside_an_unknown_extension_do_not_refuse_the_model(self):
        # Deeper than a function in Python can follow, on any system. Reading and writing JSON have a limit of their
        # own, which is higher: 3,000 levels on Windows and 10,000 on Linux and macOS (Python 3.13).
        model, deep = self.vendor_model(), sys.getrecursionlimit() + 100
        model["materials"].append({"extras": "here"})
        text = json.dumps(model).replace('"here"', '{"a": ' * deep + "1" + "}" * deep)
        self.assertEqual(self.vendor_numbers(self.unwrap(self.save("notes.gltf", text))), [7, 7, 7])


def plate(height, side=1.0, middle=0.5):
    """A square that faces up."""
    low, high = middle - side / 2, middle + side / 2
    a, b, c, d = (low, height, high), (high, height, high), (high, height, low), (low, height, low)
    return [(a, b, c), (a, c, d)]


# The helpers above come with their tests; run those once.
for name in [name for name in dir(RenderTests) if name.startswith("test_")]:
    setattr(UnwrapTests, name, None)


if __name__ == "__main__":
    from test_bake import BakeTests  # noqa: F401  (last and only here, since that file takes its helpers from this one)
    unittest.main()
