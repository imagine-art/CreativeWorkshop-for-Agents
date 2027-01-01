"""Models of several materials keep each one: a repeating texture, relief, see-through parts and glow."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import trimesh
from PIL import Image

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
EDITS = ("3d.format.convert@1", "3d.mesh.transform@1", "3d.mesh.repair@1")
RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)


def stripes(left, right):
    picture = Image.new("RGB", (16, 16), left)
    picture.paste(right, (8, 0, 16, 16))
    return picture


def tile(x, repeat, steps=1, **material):
    """A square with its corner at x, on which the picture repeats this many times."""
    line = np.linspace(0, 1, steps + 1)
    spots = np.array([(a, b) for a in line for b in line])
    faces = []
    for i in range(steps):
        for j in range(steps):
            a = i * (steps + 1) + j
            faces += [[a, a + steps + 1, a + steps + 2], [a, a + steps + 2, a + 1]]
    skin = trimesh.visual.TextureVisuals(uv=spots * repeat, material=trimesh.visual.material.PBRMaterial(**material))
    return trimesh.Trimesh(np.column_stack([spots + [x, 0], np.zeros(len(spots))]), faces, process=False, visual=skin)


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, *parts):
        path = os.path.join(self.tmp, "parts.glb")
        trimesh.Scene(parts).export(path)
        return path

    def run_block(self, cap, path, **settings):
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": cap, "settings": settings, "inputs": {"mesh": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        self.assertIn("result", reply, reply)
        return reply["result"]["outputs"]["mesh"]

    def parts(self, mesh):
        """The placed parts of a result, from left to right."""
        return sorted(trimesh.load_scene(mesh["path"]).dump(), key=lambda part: part.bounds[0][0])

    def test_a_repeating_texture_still_repeats_next_to_another_part(self):
        path = self.save(tile(0, 4, baseColorTexture=stripes(RED, GREEN)), tile(2, 1, baseColorTexture=stripes(BLUE, RED)))
        for cap in EDITS:
            for fmt in ("glb", "gltf") if cap == EDITS[0] else ("glb",):
                with self.subTest(capability=cap, format=fmt):
                    first, second = self.parts(self.run_block(cap, path, format=fmt))
                    for part, repeat, colors in ((first, 4, (RED, GREEN)), (second, 1, (BLUE, RED))):
                        np.testing.assert_allclose(np.ptp(part.visual.uv, axis=0), [repeat, repeat], atol=1e-6)
                        picture = part.visual.material.baseColorTexture.convert("RGB")
                        self.assertEqual((picture.getpixel((2, 8)), picture.getpixel((13, 8))), colors)

    def test_each_part_keeps_all_of_its_material(self):
        glass = dict(baseColorFactor=[0, 0, 255, 80], alphaMode="BLEND", doubleSided=True, emissiveFactor=[0.5, 0.0, 0.0])
        path = self.save(tile(0, 1, baseColorTexture=stripes(RED, GREEN), normalTexture=stripes((128, 128, 255), BLUE)),
                         tile(2, 1, **glass))
        for cap in EDITS:
            with self.subTest(capability=cap):
                wall, pane = (part.visual.material for part in self.parts(self.run_block(cap, path)))
                self.assertEqual(wall.normalTexture.convert("RGB").getpixel((2, 8)), (128, 128, 255))
                self.assertNotEqual(wall.alphaMode, "BLEND")
                self.assertEqual((pane.alphaMode, pane.doubleSided, list(pane.baseColorFactor)), ("BLEND", True, [0, 0, 255, 80]))
                self.assertEqual(list(pane.emissiveFactor), [0.5, 0.0, 0.0])

    def test_each_part_keeps_its_own_shading(self):
        """The file says how light falls on one part only. The other one must not get shading that nobody made."""
        slanted, turn = [0.6, 0.0, 0.8], trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1])
        for shaded in (0, 1):
            tiles = [tile(0, 1, baseColorTexture=stripes(RED, GREEN)), tile(0, 1, baseColorTexture=stripes(BLUE, RED))]
            tiles[shaded].vertex_normals = np.tile(slanted, (len(tiles[shaded].vertices), 1))
            scene = trimesh.Scene()
            for place, part in zip((0, 3), tiles):      # the second one is also turned
                scene.add_geometry(part, transform=trimesh.transformations.translation_matrix([place, 0, 0]) @ (turn if place else np.eye(4)))
            path = os.path.join(self.tmp, f"shaded-{shaded}.glb")
            scene.export(path)
            stands = [0.0, 0.6, 0.8] if shaded else slanted
            for cap, more, wanted in ((EDITS[0], {}, stands), (EDITS[0], {"format": "gltf"}, stands),
                                      (EDITS[1], {"center": False, "rotate_z": 180}, [-stands[0], -stands[1], stands[2]])):
                with self.subTest(shaded=shaded, capability=cap, **more):
                    made = trimesh.load_scene(self.run_block(cap, path, **more)["path"])
                    self.assertEqual(len(made.geometry), 2)
                    for part in made.geometry.values():
                        second = abs(part.bounds[:, 0]).max() > 1.5
                        self.assertEqual("vertex_normals" in part._cache, second == bool(shaded))
                        if second == bool(shaded):
                            np.testing.assert_allclose(part.vertex_normals, np.tile(wanted, (4, 1)), atol=1e-6)

    def test_formats_without_pictures_take_the_colours_of_a_repeating_texture(self):
        # Four corners to a repeat, so that corners lie in the middle of both stripes.
        path = self.save(tile(0.0, 2, steps=8, baseColorTexture=stripes(RED, GREEN)), tile(2, 1, baseColorFactor=[0, 0, 255, 255]))
        source = self.parts({"path": path})[0]
        column = {round(x, 3): RED if u % 1 < 0.5 else GREEN for x, u in zip(source.vertices[:, 0], source.visual.uv[:, 0])
                  if u % 0.5 == 0.25}
        self.assertEqual(set(column.values()), {RED, GREEN})
        for cap, more in ((EDITS[0], {}), (EDITS[1], {"center": False}), (EDITS[2], {})):
            for fmt in ("ply", "obj"):
                with self.subTest(capability=cap, format=fmt):
                    made = self.run_block(cap, path, format=fmt, **more)
                    if fmt == "ply":
                        mesh = trimesh.load_mesh(made["path"], process=False)
                        rows = zip(mesh.vertices, mesh.visual.vertex_colors[:, :3])
                    else:       # trimesh skips the colours of corners that also have texture coordinates
                        with open(made["path"], encoding="utf-8") as f:
                            rows = [np.split(np.array(line.split()[1:], float) * [1, 1, 1, 255, 255, 255], 2)
                                    for line in f if line.startswith("v ")]
                    seen = {}
                    for spot, color in rows:
                        seen.setdefault(round(float(spot[0]), 3), set()).add(tuple(int(round(v)) for v in color))
                    for x, color in column.items():
                        self.assertEqual(seen[x], {color})
                    self.assertEqual(seen[2.0], {BLUE})

    def test_every_format_holds_the_whole_shape(self):
        path = self.save(tile(0, 3, baseColorTexture=stripes(RED, GREEN)), tile(2, 1, baseColorFactor=[0, 0, 255, 255]))
        for fmt in ("glb", "gltf", "obj", "stl", "ply", "off", "3mf"):
            with self.subTest(format=fmt):
                made = self.run_block(EDITS[0], path, format=fmt)
                mesh = trimesh.load(made["path"], force="mesh")
                self.assertEqual((made["props"]["faces"], len(mesh.faces)), (4, 4))
                np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [3, 1, 0]], atol=1e-6)

    def test_placed_and_mirrored_copies_stay_in_place(self):
        box = trimesh.creation.box()
        box.visual = trimesh.visual.TextureVisuals(uv=box.vertices[:, :2] * 3, material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=stripes(RED, GREEN)))
        scene = trimesh.Scene(box, base_frame="world")
        for name, x, mirror in (("copy", 3, 1), ("mirrored", 6, -1)):
            place = np.diag([mirror, 1.0, 1.0, 1.0])
            place[0, 3] = x
            scene.graph.update(frame_to=name, matrix=place, geometry=next(iter(scene.geometry)))
        path = os.path.join(self.tmp, "copies.glb")
        scene.export(path)
        for cap, more in ((EDITS[0], {}), (EDITS[1], {"center": False}), (EDITS[2], {})):
            with self.subTest(capability=cap):
                made = self.run_block(cap, path, **more)
                parts = self.parts(made)
                self.assertTrue(made["props"]["watertight"])
                np.testing.assert_allclose([part.centroid[0] for part in parts], [0, 3, 6], atol=1e-6)
                for part in parts:
                    part.merge_vertices(merge_tex=True)
                    self.assertAlmostEqual(part.volume, 1.0, places=5)      # negative when faces point inwards

    def test_repair_joins_materials_at_their_border_and_fills_a_hole_there(self):
        corners = trimesh.creation.box().triangles[1:]       # one triangle is missing
        parts = []
        for triangles, color in ((corners[:5], RED), (corners[5:], BLUE)):
            count = len(triangles) * 3
            parts.append(trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(count).reshape(-1, 3), process=False,
                visual=trimesh.visual.TextureVisuals(uv=np.tile([[0, 0], [2, 0], [2, 2]], (count // 3, 1)),
                material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), color)))))
        for fmt in ("glb", "stl"):
            with self.subTest(format=fmt):
                made = self.run_block(EDITS[2], self.save(*parts), format=fmt)
                self.assertEqual((made["props"]["faces"], made["props"]["watertight"]), (12, True))
                self.assertAlmostEqual(trimesh.load(made["path"], force="mesh").volume, 1.0)
                if fmt == "glb":
                    self.assertEqual({part.visual.material.baseColorTexture.convert("RGB").getpixel((4, 4))
                                      for part in trimesh.load_scene(made["path"]).dump()}, {RED, BLUE})


if __name__ == "__main__":
    unittest.main()
