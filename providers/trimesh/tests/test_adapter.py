"""Provider tests for trimesh adapter."""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import trimesh
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
CUBE = os.path.join(ROOT, "conformance", "fixtures", "mesh", "cube.obj")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_papercraft import PapercraftTests, PatternTests  # noqa: E402,F401
from test_voxelize import VoxelizeTests  # noqa: E402,F401


class TrimeshTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def invoke(self, cap, settings=None, mesh_path=CUBE):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        fmt = os.path.splitext(mesh_path)[1].lstrip(".")
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"mesh": {"path": mesh_path, "format": fmt}}, "output_dir": out_dir,
        }})[0]

    def painted(self, corners, faces):
        path = os.path.join(self.tmp, "painted.ply")
        with open(path, "w", encoding="ascii") as f:
            f.write(f"ply\nformat ascii 1.0\nelement vertex {len(corners)}\nproperty float x\nproperty float y\n"
                    f"property float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\n"
                    "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                    + "\n".join(corners + faces) + "\n")
        return path

    def textured(self, faces=12):
        """A cube as 3D editors export it: every triangle has its own corners, and a picture on its surface."""
        corners = trimesh.creation.box().triangles[:faces].reshape(-1, 3)
        skin = trimesh.visual.TextureVisuals(
            uv=np.tile([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], (faces, 1)),
            material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), (255, 0, 0))))
        path = os.path.join(self.tmp, "textured.glb")
        trimesh.Trimesh(corners, np.arange(len(corners)).reshape(-1, 3), visual=skin, process=False).export(path)
        return path

    def test_texture_seams_are_not_gaps(self):
        path = self.textured()
        report = self.invoke("3d.analyze.inspect@1", mesh_path=path)["result"]["outputs"]["report"]
        self.assertTrue(report["props"]["is_watertight"])
        size = self.invoke("3d.analyze.measure@1", mesh_path=path)["result"]["outputs"]["measurements"]
        self.assertEqual(size["props"], {"surface_area": 6.0, "volume": 1.0})

    def test_edits_keep_the_texture(self):
        for cap in ("3d.format.convert@1", "3d.mesh.transform@1", "3d.mesh.repair@1"):
            with self.subTest(capability=cap):
                out = self.invoke(cap, {"format": "glb"}, self.textured())["result"]["outputs"]["mesh"]["path"]
                picture = trimesh.load(out, force="mesh").visual.material.baseColorTexture
                self.assertEqual(picture.convert("RGB").getpixel((4, 4)), (255, 0, 0))

    def test_repair_fills_holes_but_not_texture_seams(self):
        for faces in (12, 11):      # a whole cube, and one that lacks a triangle
            with self.subTest(faces=faces):
                mesh = self.invoke("3d.mesh.repair@1", mesh_path=self.textured(faces))["result"]["outputs"]["mesh"]
                self.assertEqual((mesh["props"]["faces"], mesh["props"]["watertight"]), (12, True))
                fixed = trimesh.load(mesh["path"], force="mesh")
                self.assertAlmostEqual(fixed.area, 6.0)
                self.assertAlmostEqual(fixed.volume, 1.0)       # negative when faces point inwards

    def looks(self, path):
        """Every colour seen on the surface of a model."""
        mesh = trimesh.load(path, force="mesh")
        visual = mesh.visual.to_color() if mesh.visual.kind == "texture" else mesh.visual
        return {tuple(int(v) for v in color[:3]) for color in np.asarray(visual.vertex_colors)}

    def test_parts_coloured_in_different_ways_keep_their_looks(self):
        scene = trimesh.load_scene(self.textured())
        for x, color in ((3, (0, 0, 255, 255)), (6, (0, 255, 0, 255))):
            box = trimesh.creation.box()
            box.visual.vertex_colors = color
            scene.add_geometry(box, transform=trimesh.transformations.translation_matrix([x, 0, 0]))
        path = os.path.join(self.tmp, "mixed.glb")
        scene.export(path)
        for cap in ("3d.format.convert@1", "3d.mesh.transform@1", "3d.mesh.repair@1"):
            for fmt in ("glb", "ply"):
                with self.subTest(capability=cap, format=fmt):
                    mesh = self.invoke(cap, {"format": fmt}, path)["result"]["outputs"]["mesh"]
                    self.assertEqual((mesh["props"]["faces"], mesh["props"]["watertight"]), (36, True))
                    self.assertEqual(self.looks(mesh["path"]), {(255, 0, 0), (0, 0, 255), (0, 255, 0)})

    def moved_alone(self, mesh):
        """A result on its own in another folder, as people get it."""
        path = os.path.join(tempfile.mkdtemp(dir=self.tmp), os.path.basename(mesh["path"]))
        shutil.copyfile(mesh["path"], path)
        return path

    def corner_colors(self, path):
        """Read an OBJ line by line: trimesh skips the colours of corners that also have texture coordinates."""
        if path.endswith(".ply"):
            return self.looks(path)
        with open(path, encoding="utf-8") as f:
            return {tuple(round(float(v) * 255) for v in line.split()[4:]) for line in f if line.startswith("v ")}

    def with_material(self, name, **material):
        box = trimesh.creation.box()
        box.visual = trimesh.visual.TextureVisuals(uv=np.full((len(box.vertices), 2), 0.5),
                                                   material=trimesh.visual.material.PBRMaterial(**material))
        path = os.path.join(self.tmp, f"{name}.glb")
        box.export(path)
        return path

    def test_obj_and_ply_show_the_colours_of_materials_by_themselves(self):
        red = Image.new("RGB", (8, 8), (255, 0, 0))
        for name, path, color in (("picture", self.textured(), (255, 0, 0)),
                                  ("plain", self.with_material("plain", baseColorFactor=[0, 128, 255, 255]), (0, 128, 255)),
                                  ("tinted picture", self.with_material("tinted", baseColorTexture=red, baseColorFactor=[102, 255, 255, 255]), (102, 0, 0))):
            for cap in ("3d.format.convert@1", "3d.mesh.transform@1", "3d.mesh.repair@1"):
                for fmt in ("obj", "ply"):
                    with self.subTest(name, capability=cap, format=fmt):
                        mesh = self.invoke(cap, {"format": fmt}, path)["result"]["outputs"]["mesh"]
                        self.assertEqual(os.listdir(os.path.dirname(mesh["path"])), [f"mesh.{fmt}"])
                        self.assertEqual(self.corner_colors(self.moved_alone(mesh)), {color})

    def test_obj_texture_respects_explicit_diffuse_tint(self):
        path = os.path.join(self.tmp, "tinted.obj")
        Image.new("RGB", (4, 4), (255, 0, 0)).save(os.path.join(self.tmp, "tile.png"))
        with open(os.path.join(self.tmp, "tile.mtl"), "w") as f:
            f.write("newmtl tile\nKd 0.4 0.4 0.4\nmap_Kd tile.png\n")
        with open(path, "w") as f:
            f.write("mtllib tile.mtl\nusemtl tile\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
                    "vt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n")
        mesh = self.invoke("3d.format.convert@1", {"format": "ply"}, path)["result"]["outputs"]["mesh"]
        self.assertEqual(self.corner_colors(mesh["path"]), {(102, 0, 0)})

    def test_obj_keeps_texture_coordinates_and_names_no_missing_file(self):
        mesh = self.invoke("3d.format.convert@1", {"format": "obj"}, self.textured())["result"]["outputs"]["mesh"]
        with open(mesh["path"], encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual(sum(line.startswith("vt ") for line in lines), 36)
        self.assertEqual([line for line in lines if line.startswith(("mtllib", "usemtl"))], [])

    def test_a_material_without_a_colour_adds_none(self):
        path = self.with_material("bare", metallicFactor=0.0)
        for fmt, colored in (("obj", b"v -0.50000000 -0.50000000 -0.50000000 "), ("ply", b"property uchar red")):
            with self.subTest(format=fmt):
                mesh = self.invoke("3d.format.convert@1", {"format": fmt}, path)["result"]["outputs"]["mesh"]
                with open(mesh["path"], "rb") as f:
                    self.assertNotIn(colored, f.read())

    def test_decimated_obj_keeps_parts_and_their_colours(self):
        scene = trimesh.Scene()
        for x, name, color in ((0, "left", [255, 0, 0, 255]), (3, "right", [0, 0, 255, 255])):
            ball = trimesh.creation.icosphere(subdivisions=2)
            ball.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=color))
            scene.add_geometry(ball, node_name=name, geom_name=name, transform=trimesh.transformations.translation_matrix([x, 0, 0]))
        path = os.path.join(self.tmp, "balls.glb")
        scene.export(path)
        out = self.moved_alone(self.decimate(path, keep=0.25, format="obj"))
        with open(out, encoding="utf-8") as f:
            self.assertEqual(sum(line.startswith("o ") for line in f), 2)
        mesh = trimesh.load(out, force="mesh")
        for corner, color in zip(mesh.vertices, mesh.visual.vertex_colors):
            self.assertEqual(tuple(int(v) for v in color[:3]), (255, 0, 0) if corner[0] < 1.5 else (0, 0, 255))

    def test_a_shape_written_inside_out_still_has_a_volume(self):
        solid = trimesh.creation.box()
        solid.invert()
        hollow = trimesh.util.concatenate([trimesh.creation.box(extents=[2, 2, 2]), solid])
        for name, mesh, volume in (("inverted", solid, 1.0), ("hollow", hollow, 7.0)):
            with self.subTest(name):
                path = os.path.join(self.tmp, f"{name}.stl")
                mesh.export(path)
                size = self.invoke("3d.analyze.measure@1", mesh_path=path)["result"]["outputs"]["measurements"]
                self.assertAlmostEqual(size["props"]["volume"], volume)

    def test_meshes_with_a_colour_per_face(self):
        path = self.painted(["0 0 0", "1 0 0", "0 1 0", "0 0 1"],
                            [f"3 {face} 255 0 0" for face in ("0 2 1", "0 1 3", "0 3 2", "1 2 3")])
        for fmt in ("glb", "gltf", "obj", "stl", "ply", "off", "3mf"):
            with self.subTest(format=fmt):
                mesh = self.invoke("3d.format.convert@1", {"format": fmt}, path)["result"]["outputs"]["mesh"]
                self.assertEqual((mesh["props"]["faces"], mesh["props"]["watertight"]), (4, True))
                if fmt in ("glb", "ply"):
                    colors = trimesh.load(mesh["path"], force="mesh").visual.vertex_colors
                    self.assertEqual({tuple(int(v) for v in c) for c in colors}, {(255, 0, 0, 255)})
        for cap in ("3d.mesh.repair@1", "3d.mesh.transform@1"):
            self.assertIn("result", self.invoke(cap, mesh_path=path))

    def test_face_colours_blend_at_shared_corners_and_survive_cutting_quads(self):
        # Two squares side by side, red then blue: the corners between them belong to both.
        corners = [f"{x} {y} 0" for x in (0, 1, 2) for y in (0, 1)]
        path = self.painted(corners, ["4 0 2 3 1 200 0 0", "4 2 4 5 3 0 0 100"])
        mesh = self.invoke("3d.format.convert@1", {"format": "ply"}, path)["result"]["outputs"]["mesh"]
        result = trimesh.load(mesh["path"], force="mesh", process=False)
        seen = {}
        for corner, color in zip(result.vertices, result.visual.vertex_colors):
            seen.setdefault(int(corner[0]), set()).add(tuple(int(v) for v in color))
        self.assertEqual((seen[0], seen[2]), ({(200, 0, 0, 255)}, {(0, 0, 100, 255)}))
        self.assertEqual(seen[1], {(133, 0, 33, 255), (67, 0, 67, 255)})  # one corner touches more red triangles

    def test_painted_faces_of_mixed_shapes_still_open(self):
        path = self.painted(["0 0 0", "1 0 0", "1 1 0", "0 1 0", "2 0 0"], ["4 0 1 2 3 200 0 0", "3 1 4 2 0 0 100"])
        self.assertEqual(self.invoke("3d.analyze.inspect@1", mesh_path=path)["result"]["outputs"]["report"]["props"]["faces"], 3)
        self.assertIn("result", self.invoke("3d.format.convert@1", {"format": "glb"}, path))

    def test_mixed_faces_keep_their_source_colours_after_triangulation(self):
        # Separate shapes make lost colour and a triangle assigned to the wrong face observable.
        corners = ["0 0 0", "1 0 0", "1 1 0", "0 1 0",
                   "2 0 0", "3 0 0", "3 1 0",
                   "4 0 0", "5 0 0", "5.5 0.5 0", "5 1 0", "4 1 0"]
        polygons = ["4 0 1 2 3 200 0 0", "3 4 5 6 0 0 100", "5 7 8 9 10 11 0 150 0"]
        expected = [(200, 0, 0, 255), (0, 0, 100, 255), (0, 150, 0, 255)]
        for fmt in ("ply", "glb"):
            for faces in (polygons, list(reversed(polygons))):
                with self.subTest(fmt=fmt, order=faces):
                    path = self.painted(corners, faces)
                    mesh = self.invoke("3d.format.convert@1", {"format": fmt}, path)["result"]["outputs"]["mesh"]
                    result = trimesh.load(mesh["path"], force="mesh", process=False)
                    self.assertEqual(len(result.faces), 6)
                    self.assertEqual(result.visual.kind, "vertex")
                    for vertex, color in zip(result.vertices, result.visual.vertex_colors):
                        self.assertEqual(tuple(color), expected[int(vertex[0] // 2)])

    def test_binary_quad_with_colour_and_singular_index_name(self):
        path = os.path.join(self.tmp, "binary.ply")
        with open(path, "wb") as out:
            out.write(b"ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\n"
                      b"property float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_index\n"
                      b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            out.write(struct.pack("<12f", 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0))
            out.write(struct.pack("<B4i3B", 4, 0, 1, 2, 3, 190, 21, 110))
        mesh = self.invoke("3d.format.convert@1", {"format": "ply"}, path)["result"]["outputs"]["mesh"]
        result = trimesh.load(mesh["path"], force="mesh", process=False)
        self.assertEqual(len(result.faces), 2)
        self.assertEqual({tuple(c) for c in result.visual.vertex_colors}, {(190, 21, 110, 255)})

    def test_repair_fills_a_missing_triangle(self):
        broken = os.path.join(self.tmp, "broken.obj")
        with open(CUBE, encoding="utf-8") as src, open(broken, "w", encoding="utf-8") as dest:
            dest.writelines(src.readlines()[:-1])
        result = self.invoke("3d.mesh.repair@1", mesh_path=broken)
        self.assertTrue(result["result"]["outputs"]["mesh"]["props"]["watertight"])

    def test_repair_fills_holes_whatever_the_file_notes_for_each_face(self):
        broken = trimesh.creation.box()
        broken.update_faces(np.arange(len(broken.faces)) > 0)
        binary, text, noted = (os.path.join(self.tmp, name) for name in ("binary.stl", "text.stl", "noted.ply"))
        broken.export(binary)
        with open(text, "w", encoding="ascii") as f:
            f.write(trimesh.exchange.stl.export_stl_ascii(broken))
        marked = broken.copy()
        marked.face_attributes["quality"] = np.arange(len(marked.faces), dtype=np.float32)
        marked.export(noted)
        for path in (binary, text, noted):
            for fmt in ("ply", "stl", "obj", "glb"):
                with self.subTest(source=os.path.basename(path), fmt=fmt):
                    response = self.invoke("3d.mesh.repair@1", {"format": fmt}, path)
                    self.assertIn("result", response, response)
                    out = response["result"]["outputs"]["mesh"]
                    self.assertTrue(out["props"]["watertight"])
                    again = trimesh.load_mesh(out["path"])
                    again.merge_vertices()
                    self.assertEqual(len(again.faces), 12)
                    self.assertAlmostEqual(again.volume, 1, places=5)

    def test_repair_turns_an_inside_out_body_outward(self):
        with open(CUBE, encoding="utf-8") as f:
            lines = f.read().splitlines()
        verts = [line.split()[1:] for line in lines if line.startswith("v ")]
        faces = [[int(i.split("/")[0]) for i in line.split()[1:]] for line in lines if line.startswith("f ")]
        path = os.path.join(self.tmp, "two.obj")
        with open(path, "w", encoding="utf-8") as f:
            for dx in (0, 3):
                f.writelines(f"v {float(x) + dx} {y} {z}\n" for x, y, z in verts)
            f.writelines("f " + " ".join(map(str, face)) + "\n" for face in faces)
            # Second cube: same faces wound backwards.
            f.writelines("f " + " ".join(str(i + len(verts)) for i in reversed(face)) + "\n" for face in faces)
        mesh = self.invoke("3d.mesh.repair@1", mesh_path=path)["result"]["outputs"]["mesh"]
        measured = self.invoke("3d.analyze.measure@1", mesh_path=mesh["path"])["result"]["outputs"]["measurements"]
        self.assertAlmostEqual(measured["props"]["volume"], 2.0, places=3)

    def test_gltf_and_3mf_reopen_without_sidecar_files(self):
        for fmt in ("gltf", "3mf"):
            with self.subTest(fmt=fmt):
                converted = self.invoke("3d.format.convert@1", {"format": fmt})
                self.assertNotIn("error", converted)
                mesh = converted["result"]["outputs"]["mesh"]
                path = os.path.join(tempfile.mkdtemp(dir=self.tmp), f"cube.{fmt}")
                shutil.copyfile(mesh["path"], path)
                reopened = self.invoke("3d.analyze.inspect@1", mesh_path=path)
                self.assertNotIn("error", reopened)
                props = reopened["result"]["outputs"]["report"]["props"]
                self.assertEqual(props["faces"], 12)
                self.assertTrue(props["is_watertight"])

    def test_inspect_measure_repair_transform(self):
        ins = self.invoke("3d.analyze.inspect@1")["result"]["outputs"]["report"]
        self.assertEqual(ins["props"]["vertices"], 8)
        self.assertEqual(ins["props"]["faces"], 12)
        self.assertTrue(ins["props"]["is_watertight"])
        with open(ins["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["vertices"] - report["edges"] + report["faces"], report["euler_number"])

        meas = self.invoke("3d.analyze.measure@1")["result"]["outputs"]["measurements"]
        self.assertAlmostEqual(meas["props"]["volume"], 1.0, places=3)
        self.assertAlmostEqual(meas["props"]["surface_area"], 6.0, places=3)

        rep = self.invoke("3d.mesh.repair@1", {"format": "glb"})["result"]["outputs"]["mesh"]
        self.assertEqual(rep["format"], "glb")

        tx = self.invoke("3d.mesh.transform@1", {
            "center": True, "scale": 2.0, "rotate_x": 0, "rotate_y": 90, "rotate_z": 0, "floor": True, "format": "stl"
        })["result"]["outputs"]["mesh"]
        self.assertEqual(tx["format"], "stl")
        meas2 = self.invoke("3d.analyze.measure@1", mesh_path=tx["path"])["result"]["outputs"]["measurements"]
        self.assertAlmostEqual(meas2["props"]["volume"], 8.0, places=2)

    def test_rejects_a_file_with_no_faces(self):
        path = os.path.join(self.tmp, "points.obj")
        with open(path, "w", encoding="utf-8") as f:
            f.write("v 0 0 0\nv 1 0 0\nv 0 1 0\n")
        for cap in ("3d.format.convert@1", "3d.analyze.inspect@1"):
            self.assertIn("no faces", self.invoke(cap, mesh_path=path)["error"]["message"])

    def test_transform_centres_the_model_after_rotating(self):
        path=os.path.join(self.tmp,"lopsided.obj")
        with open(path,"w",encoding="utf-8") as f:
            f.write("v 0 0 0\nv 4 0 0\nv 0 1 0\nv 0 0 2\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4")
        out=self.invoke("3d.mesh.transform@1", {"center": True, "rotate_x": 45, "format": "obj"}, path)["result"]["outputs"]["mesh"]["path"]
        mesh=trimesh.load(out,force="mesh")
        low, high=mesh.bounds
        for axis in range(3):
            self.assertAlmostEqual(low[axis]+high[axis], 0, places=4)

    def sphere(self, name="sphere.ply", colors=None):
        mesh = trimesh.creation.icosphere(subdivisions=4)     # 5120 triangles
        if colors is not None:
            mesh.visual.vertex_colors = colors(mesh.vertices)
        path = os.path.join(self.tmp, name)
        mesh.export(path)
        return path

    def decimate(self, path, **settings):
        response = self.invoke("3d.mesh.decimate@1", settings, mesh_path=path)
        self.assertIn("result", response, response)
        return response["result"]["outputs"]["mesh"]

    def test_decimate_keeps_the_asked_share_and_the_shape(self):
        out = self.decimate(self.sphere(), keep=0.1)
        self.assertLessEqual(out["props"]["faces"], 512)
        self.assertGreater(out["props"]["faces"], 400)
        self.assertTrue(out["props"]["watertight"])
        np.testing.assert_allclose(trimesh.load_mesh(out["path"]).extents, [2, 2, 2], atol=0.05)

    def test_decimate_face_target_wins_over_keep(self):
        self.assertEqual(self.decimate(self.sphere(), keep=0.9, faces=300)["props"]["faces"], 300)

    def test_decimate_welds_stl_corners_instead_of_tearing(self):
        out = self.decimate(self.sphere("sphere.stl"), faces=500, format="stl")
        self.assertTrue(out["props"]["watertight"])

    def test_decimate_keeps_vertex_colours_in_place(self):
        def halves(points):
            return np.where(points[:, :1] > 0, [255, 0, 0, 255], [0, 0, 255, 255]).astype(np.uint8)

        out = self.decimate(self.sphere(colors=halves), faces=400, format="ply")
        mesh = trimesh.load_mesh(out["path"])
        colors, x = mesh.visual.vertex_colors, mesh.vertices[:, 0]
        self.assertTrue((colors[x > 0.3][:, 0] > 200).all())
        self.assertTrue((colors[x < -0.3][:, 2] > 200).all())

    def test_decimate_never_adds_faces(self):
        self.assertEqual(self.decimate(CUBE, faces=1000)["props"]["faces"], 12)

    def test_decimate_never_returns_an_empty_mesh(self):
        self.assertGreaterEqual(self.decimate(self.sphere(), faces=1)["props"]["faces"], 4)

    def test_decimate_refuses_a_textured_mesh(self):
        response = self.invoke("3d.mesh.decimate@1", {}, mesh_path=self.textured())
        self.assertIn("image texture", response["error"]["message"])

    def test_decimate_keeps_the_colours_of_parts_with_plain_materials(self):
        parts = []
        for x, color in ((0, [255, 0, 0, 255]), (3, [0, 0, 255, 255])):
            part = trimesh.creation.icosphere(subdivisions=3)
            part.apply_translation([x, 0, 0])
            part.visual = trimesh.visual.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(baseColorFactor=color))
            parts.append(part)
        path = os.path.join(self.tmp, "two.glb")
        trimesh.Scene(parts).export(path)
        out = self.decimate(path, keep=0.25, format="ply")
        mesh = trimesh.load_mesh(out["path"])
        colors, x = mesh.visual.vertex_colors, mesh.vertices[:, 0]
        self.assertEqual(colors[x < 1.5][:, :3].tolist(), [[255, 0, 0]] * int((x < 1.5).sum()))
        self.assertEqual(colors[x > 1.5][:, :3].tolist(), [[0, 0, 255]] * int((x > 1.5).sum()))

    def test_decimate_reads_an_uncoloured_glb(self):
        self.assertLess(self.decimate(self.sphere("sphere.glb"), keep=0.2)["props"]["faces"], 1100)

    def test_decimate_exports_obj(self):
        out = self.decimate(self.sphere(), keep=0.2, format="obj")
        self.assertLessEqual(out["props"]["faces"], 1100)
        self.assertTrue(os.path.exists(out["path"]))

    def test_decimate_rejects_invalid_keep(self):
        response = self.invoke("3d.mesh.decimate@1", {"keep": 1.5}, mesh_path=self.sphere())
        self.assertIn("error", response, response)

    def test_decimate_converts_face_colours_to_vertex_colours(self):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        face_colors = np.tile([[255, 0, 0, 255]], (len(mesh.faces), 1))
        face_colors[mesh.vertices[mesh.faces[:, 0], 0] > 0] = [0, 0, 255, 255]
        mesh.visual = trimesh.visual.ColorVisuals(mesh, face_colors=face_colors)
        path = os.path.join(self.tmp, "face.ply")
        mesh.export(path)
        # Face-colour meshes must not crash decimation; colours are converted
        # to vertex colours internally.
        out = self.decimate(path, keep=0.3, format="ply")
        self.assertGreater(out["props"]["faces"], 0)

    def _open_plane(self, n=5):
        """An n x n open plane (2 n^2 triangles) with a rectangular border."""
        vertices = np.array([[i, j, 0.0] for i in range(n + 1) for j in range(n + 1)])
        faces = []
        for i in range(n):
            for j in range(n):
                a = i * (n + 1) + j
                b = a + 1
                c = a + (n + 1)
                d = c + 1
                faces.append([a, b, c])
                faces.append([b, d, c])
        return trimesh.Trimesh(vertices=vertices, faces=np.array(faces), process=False)

    def test_decimate_keeps_open_border(self):
        mesh = self._open_plane()
        path = os.path.join(self.tmp, "open.ply")
        mesh.export(path)
        out = self.decimate(path, faces=10)
        reduced = trimesh.load_mesh(out["path"])
        # With keep_borders=True (default), border vertices can't collapse,
        # so the bounding box stays intact.
        np.testing.assert_allclose(reduced.bounds, mesh.bounds, atol=1e-4)

    def test_decimate_keep_borders_false_allows_more_reduction(self):
        mesh = self._open_plane()
        path = os.path.join(self.tmp, "open.ply")
        mesh.export(path)
        with_borders = self.decimate(path, faces=10, keep_borders=True)
        without_borders = self.decimate(path, faces=10, keep_borders=False)
        # Letting borders collapse allows reduction closer to the target.
        self.assertLessEqual(
            without_borders["props"]["faces"], with_borders["props"]["faces"])

    def test_decimate_face_colours_preserve_zones(self):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        centroids = mesh.triangles_center
        face_colors = np.where(
            centroids[:, :1] > 0,
            [255, 0, 0, 255],
            [0, 0, 255, 255]
        ).astype(np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(mesh, face_colors=face_colors)
        path = os.path.join(self.tmp, "face.ply")
        mesh.export(path)
        out = self.decimate(path, keep=0.3, format="ply")
        loaded = trimesh.load_mesh(out["path"])
        colors = loaded.visual.vertex_colors
        x = loaded.vertices[:, 0]
        # Vertices well inside the red half should be red; deep in blue, blue.
        if (x > 0.5).any():
            self.assertTrue((colors[x > 0.5][:, 0] > 200).all())
        if (x < -0.5).any():
            self.assertTrue((colors[x < -0.5][:, 2] > 200).all())

    def _two_part_scene(self, path="two.glb"):
        scene = trimesh.Scene()
        for x, color in ((0, [255, 0, 0, 255]), (3, [0, 0, 255, 255])):
            part = trimesh.creation.icosphere(subdivisions=3)
            part.visual = trimesh.visual.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(
                    baseColorFactor=color, metallicFactor=0.5, roughnessFactor=0.3))
            scene.add_geometry(part, transform=trimesh.transformations.translation_matrix([x, 0, 0]))
        p = os.path.join(self.tmp, path)
        scene.export(p)
        return p

    def test_decimate_bakes_node_transforms_into_flat_formats(self):
        path = self._two_part_scene()
        for fmt in ("ply", "stl"):
            for keep in (0.25, 1.0):
                with self.subTest(format=fmt, keep=keep):
                    out = self.decimate(path, keep=keep, format=fmt)
                    mesh = trimesh.load_mesh(out["path"])
                    np.testing.assert_allclose(mesh.bounds, [[-1, -1, -1], [4, 1, 1]], atol=0.05)
                    self.assertEqual(len(mesh.faces), out["props"]["faces"])
                    if fmt == "ply":
                        x = mesh.vertices[:, 0]
                        colors = mesh.visual.vertex_colors[:, :3]
                        self.assertTrue((colors[x < 1.5] == [255, 0, 0]).all())
                        self.assertTrue((colors[x > 1.5] == [0, 0, 255]).all())

    def test_decimate_scene_keeps_parts_and_materials(self):
        path = self._two_part_scene()
        out = self.decimate(path, keep=0.25, format="glb")
        loaded = trimesh.load_scene(out["path"])
        geoms = [g for g in loaded.geometry.values()
                 if isinstance(g, trimesh.Trimesh)]
        self.assertEqual(len(geoms), 2)
        for g in geoms:
            mat = g.visual.material
            self.assertEqual(mat.metallicFactor, 0.5)
            self.assertEqual(mat.roughnessFactor, 0.3)
        total_faces = sum(len(g.faces) for g in geoms)
        self.assertLess(total_faces, 2 * 1280)  # reduced from ~2560

    def test_decimate_scene_face_budget_distributed(self):
        path = self._two_part_scene()
        out = self.decimate(path, faces=400, format="glb")
        loaded = trimesh.load_scene(out["path"])
        geoms = [g for g in loaded.geometry.values()
                 if isinstance(g, trimesh.Trimesh)]
        total = sum(len(g.faces) for g in geoms)
        self.assertGreaterEqual(total, 8)  # at least 4 per part
        self.assertLessEqual(total, 400)

    def combine(self, first, second, **settings):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        reply = self.call({"method": "invoke", "params": {
            "capability": "3d.mesh.boolean@1", "settings": settings, "output_dir": out_dir,
            "inputs": {"mesh": {"path": first}, "tool": {"path": second}}}})[0]
        return reply["result"]["outputs"]["mesh"] if "result" in reply else reply["error"]["message"]

    def solid(self, name, mesh, color=None):
        path = os.path.join(self.tmp, name)
        if color:
            mesh.visual.vertex_colors = color
        mesh.export(path)
        return path

    def test_boolean_volumes(self):
        box = self.solid("box.stl", trimesh.creation.box((2, 2, 2)))
        half = {"move": "1,0,0"}
        for operation, volume in (("join", 12), ("cut", 4), ("overlap", 4)):
            for fmt in ("glb", "obj", "stl", "ply", "3mf"):
                made = self.combine(box, box, operation=operation, format=fmt, **half)
                self.assertAlmostEqual(made["props"]["volume"], volume, places=4)
                self.assertTrue(made["props"]["watertight"] and made["props"]["models_touch"], (operation, fmt))
                self.assertAlmostEqual(abs(trimesh.load(made["path"], force="mesh").volume), volume, places=3)

    def test_plain_glb_reopens_as_a_closed_volume_without_repair(self):
        box = self.solid("box.obj", trimesh.creation.box())
        for operation in ("join", "cut", "overlap"):
            with self.subTest(operation=operation):
                output = self.combine(box, box, move="0.3,0,0", operation=operation, format="glb")
                mesh = trimesh.load(output["path"], force="mesh", process=False)
                self.assertTrue(mesh.is_volume)

    def test_boolean_keeps_the_colours_on_both_sides_of_a_cut(self):
        box = self.solid("red.glb", trimesh.creation.box((2, 2, 2)), [255, 0, 0, 255])
        rod = self.solid("blue.glb", trimesh.creation.cylinder(0.5, 4), [0, 0, 255, 255])
        mesh = trimesh.load(self.combine(box, rod, operation="cut")["path"], force="mesh")
        self.assertEqual({tuple(color) for color in mesh.visual.vertex_colors.tolist()},
                         {(255, 0, 0, 255), (0, 0, 255, 255)})
        inside = np.hypot(*mesh.vertices[:, :2].T) < 0.6
        walls = inside[mesh.faces].all(axis=1)
        self.assertTrue((mesh.visual.vertex_colors[mesh.faces[walls]] == [0, 0, 255, 255]).all())

    def test_boolean_scale_leaves_play_for_a_fitting_part(self):
        box = self.solid("box.stl", trimesh.creation.box((4, 4, 4)))
        peg = self.solid("peg.stl", trimesh.creation.box((1, 1, 1)))
        self.assertAlmostEqual(self.combine(box, peg, operation="cut", scale=1.1)["props"]["volume"], 64 - 1.331, places=4)

    def test_boolean_reads_a_model_written_inside_out(self):
        wrong = trimesh.creation.box((2, 2, 2))
        wrong.invert()
        small = self.solid("small.stl", trimesh.creation.box((1, 1, 1)))
        self.assertAlmostEqual(self.combine(self.solid("wrong.stl", wrong), small, operation="cut")["props"]["volume"], 7)

    def test_boolean_says_why_it_cannot_work(self):
        box = self.solid("box.stl", trimesh.creation.box((1, 1, 1)))
        big = self.solid("big.stl", trimesh.creation.box((2, 2, 2)))
        whole = trimesh.creation.box()
        torn = self.solid("torn.stl", trimesh.Trimesh(whole.vertices, whole.faces[:-1], process=False))
        self.assertIn("separate", self.combine(box, box, move="5,0,0"))
        self.assertIn(os.path.basename(torn), self.combine(box, torn))
        self.assertIn("second model is not a closed solid", self.combine(box, torn))
        self.assertIn("do not overlap", self.combine(box, box, operation="overlap", move="5,0,0"))
        self.assertIn("nothing is left", self.combine(box, big, operation="cut"))
        self.assertIn("three numbers", self.combine(box, big, move="1,2"))
        self.assertFalse(self.combine(box, box, operation="cut", move="5,0,0")["props"]["models_touch"])

    def pieces(self, model, **settings):
        path = model
        if not isinstance(model, str):
            path = os.path.join(self.tmp, "kit.stl")
            model.export(path)
        reply = self.invoke("3d.mesh.split-parts@1", settings, path)
        if "error" in reply:
            return reply["error"]["message"], None, None
        out = reply["result"]["outputs"]["archive"]
        with zipfile.ZipFile(out["path"]) as z:
            parts = {name: trimesh.load(io.BytesIO(z.read(name)), file_type=name.rsplit(".")[-1], force="mesh")
                     for name in z.namelist() if name != "manifest.json"}
            return parts, json.loads(z.read("manifest.json")), out["props"]

    @staticmethod
    def kit(*shapes):
        return trimesh.util.concatenate([shape.copy().apply_translation(at) for shape, at in shapes])

    def test_each_loose_piece_becomes_a_file_in_its_place(self):
        kit = self.kit((trimesh.creation.box((2, 2, 2)), (10, 0, 5)), (trimesh.creation.box((6, 4, 2)), (0, 0, 1)),
                       (trimesh.creation.icosphere(radius=0.5), (0, 9, 0)))
        parts, listed, props = self.pieces(kit)
        self.assertEqual(list(parts), ["part-01.stl", "part-02.stl", "part-03.stl"])
        self.assertEqual([row["size"] for row in listed["parts"]][:2], [[6, 4, 2], [2, 2, 2]])
        self.assertEqual(listed["parts"][1]["center"], [10, 0, 5])
        self.assertTrue(all(row["closed"] for row in listed["parts"]))
        np.testing.assert_allclose(parts["part-02.stl"].bounds, [[9, -1, 4], [11, 1, 6]])
        self.assertAlmostEqual(sum(part.volume for part in parts.values()), kit.volume, places=4)
        self.assertEqual((props["count"], props["left_out"]), (3, 0))

    def test_ground_centres_pieces_on_the_floor(self):
        kit = self.kit((trimesh.creation.box((2, 2, 2)), (10, 3, 5)), (trimesh.creation.box((6, 4, 2)), (0, 0, 1)))
        for fmt, bounds in (("stl", [[-1, -1, 0], [1, 1, 2]]), ("glb", [[-1, 0, -1], [1, 2, 1]])):
            with self.subTest(format=fmt):
                parts, _, _ = self.pieces(kit, place="ground", format=fmt)
                np.testing.assert_allclose(parts[f"part-02.{fmt}"].bounds, bounds, atol=1e-6)

    def test_a_hollow_stays_with_its_piece(self):
        hollow = trimesh.creation.box((3, 3, 3))
        hollow.invert()
        loose_ball = trimesh.creation.icosphere(radius=0.5)       # rattles inside the hollow
        for turned in (False, True):
            with self.subTest(inside_out=turned):
                rattle = self.kit((trimesh.creation.box((4, 4, 4)), (0, 0, 0)), (hollow, (0, 0, 0)), (loose_ball, (0, 0, 0)))
                if turned:
                    rattle.invert()
                parts, listed, _ = self.pieces(rattle)
                self.assertEqual([row["faces"] for row in listed["parts"]], [24, len(loose_ball.faces)])
                self.assertAlmostEqual(abs(parts["part-01.stl"].volume), 64 - 27, places=4)

    def test_crumbs_are_left_out_and_counted(self):
        crumbs = [(trimesh.creation.box((0.01, 0.01, 0.01)), (5 + n, 0, 0)) for n in range(4)]
        scan = self.kit((trimesh.creation.box((4, 4, 4)), (0, 0, 0)), *crumbs)
        self.assertEqual({k: v for k, v in self.pieces(scan)[2].items() if k != "bytes"}, {"count": 1, "left_out": 4})
        self.assertEqual(self.pieces(scan, smallest=0)[2]["count"], 5)

    def test_colours_and_pictures_stay_on_the_pieces(self):
        parts, _, _ = self.pieces(self.textured(), format="glb")
        self.assertEqual(list(parts), ["part-01.glb"])        # texture seams are not gaps
        picture = parts["part-01.glb"].visual.material.baseColorTexture
        self.assertEqual(picture.convert("RGB").getpixel((4, 4)), (255, 0, 0))


    def test_split_keeps_the_shell_with_its_own_hollow_even_beside_a_larger_inverted_part(self):
        shell = trimesh.creation.box((4, 4, 4))
        inner = trimesh.creation.box((3, 3, 3))
        inner.invert()
        other = trimesh.creation.box((10, 10, 10))
        other.invert()
        kit = self.kit((shell, (0, 0, 0)), (inner, (0, 0, 0)), (other, (12, 0, 0)))
        parts, listed, _ = self.pieces(kit)
        self.assertEqual([row["faces"] for row in listed["parts"]], [12, 24])
        self.assertAlmostEqual(parts["part-02.stl"].volume, 37)

    def test_split_does_not_swallow_an_overlapping_or_open_part(self):
        shell = trimesh.creation.box((4, 4, 4))
        overlap = trimesh.creation.box()
        overlap.invert()
        flap = trimesh.Trimesh(vertices=[[0, 0, 1], [0, 1, 1], [1, 0, 1]], faces=[[0, 1, 2]])
        for extra, at in [(overlap, (1.75, 0, 0)), (flap, (0, 0, 0))]:
            with self.subTest(at=at):
                kit = self.kit((shell, (0, 0, 0)), (extra, at))
                _, _, props = self.pieces(kit)
                self.assertEqual(props["count"], 2)

    def test_split_3mf_archive_is_reproducible(self):
        def archive():
            info = self.invoke("3d.mesh.split-parts@1", {"format": "3mf"})["result"]["outputs"]["archive"]
            with open(info["path"], "rb") as stream:
                return stream.read()
        self.assertEqual(archive(), archive())

    def test_split_validates_settings_and_limits_outputs(self):
        for key, value in [("format", "off"), ("place", "side"), ("smallest", 101), ("smallest", -1)]:
            with self.subTest(key=key):
                reply = self.invoke("3d.mesh.split-parts@1", {key: value})
                self.assertIn(key, reply["error"]["message"])
        parts = [(trimesh.creation.box(), (2 * n, 0, 0)) for n in range(501)]
        self.assertIn("500", self.pieces(self.kit(*parts))[0])


class SlicesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def saved(self, mesh, name="model.stl"):
        path = os.path.join(self.tmp, name)
        mesh.export(path)
        return path

    def slices(self, path, **settings):
        """The report, and for each layer its outlines as lists of points."""
        import re
        import xml.etree.ElementTree as ET
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "3d.format.slices@1", "inputs": {"mesh": {"path": path}}, "settings": settings,
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"], None, None
        made, name = reply["result"]["outputs"]["vector"], "{http://www.w3.org/2000/svg}"
        self.svg = made["path"]
        cut, engrave = ET.parse(made["path"]).getroot().findall(name + "g")
        layers = {path.get("id"): [np.array([[float(n) for n in point.split()] for point in part.split("L")])
                                   for part in re.findall("M([^MZ]+)Z", path.get("d"))] for path in cut}
        return made["props"], layers, [mark.get("id") for mark in engrave]

    @staticmethod
    def area(loop):
        x, y = loop.T
        return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2

    def test_a_box_becomes_equal_layers_without_spare_points(self):
        props, layers, numbers = self.slices(self.saved(trimesh.creation.box((40, 30, 12))), thickness=3)
        self.assertEqual((props["layers"], props["outlines"], props["model_height"]), (4, 4, 12))
        self.assertEqual(numbers, [f"number-{n}" for n in range(1, 5)])
        for (loop,) in layers.values():
            self.assertEqual(len(loop), 4)
            np.testing.assert_allclose(np.ptp(loop, axis=0), (40, 30), atol=0.01)

    def test_layers_stack_up_to_the_volume_and_keep_holes(self):
        tube = trimesh.creation.annulus(8, 20, 30, sections=96)
        props, layers, _ = self.slices(self.saved(tube), thickness=2)
        self.assertEqual((props["layers"], props["outlines"]), (15, 30))
        volume = sum(max(areas) - min(areas) for areas in ([self.area(loop) for loop in loops] for loops in layers.values())) * 2
        self.assertAlmostEqual(volume / tube.volume, 1, delta=0.01)
        ball = trimesh.creation.icosphere(subdivisions=4, radius=25)
        _, layers, _ = self.slices(self.saved(ball), thickness=1)
        volume = sum(self.area(loop) for loops in layers.values() for loop in loops)
        self.assertAlmostEqual(volume / ball.volume, 1, delta=0.01)

    def test_nothing_is_mirrored(self):
        """An L seen from above has its foot at the lower right, whichever way is up."""
        letter = trimesh.util.concatenate([trimesh.creation.box((10, 40, 6)), trimesh.creation.box((20, 10, 6))])
        letter.apply_translation((0, 0, 3))
        corners = [[0, 0], [30, 0], [30, 10], [10, 10], [10, 40], [0, 40]]
        triangles = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]
        points = [[x, y, z] for z in (0, 6) for x, y in corners]
        faces = [t[::-1] for t in triangles] + [[n + 6 for n in t] for t in triangles]
        for n in range(6):
            m = (n + 1) % 6
            faces += [[n, m, m + 6], [n, m + 6, n + 6]]
        flat = trimesh.Trimesh(points, faces)
        self.assertTrue(flat.is_volume)
        standing = flat.copy()              # the same letter in a format where y is up
        standing.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
        for path in (self.saved(flat, "flat.stl"), self.saved(standing, "standing.glb")):
            _, layers, _ = self.slices(path, thickness=6)
            (loop,), = layers.values()
            loop = loop - loop.min(axis=0)
            self.assertEqual(len(loop), 6)
            # The sheet's y points down, so the foot is at the largest y and reaches right.
            self.assertAlmostEqual(loop[loop[:, 1] > 39.9][:, 0].max(), 30, delta=0.01)
            self.assertAlmostEqual(loop[loop[:, 1] < 0.1][:, 0].max(), 10, delta=0.01)

    def test_height_sets_the_size_and_rows_fit_the_sheet(self):
        path = self.saved(trimesh.creation.cylinder(5, 10, sections=48))
        props, layers, _ = self.slices(path, height=50, thickness=5, sheet_width=120, gap=4)
        self.assertEqual((props["layers"], props["model_height"]), (10, 50))
        self.assertLessEqual(props["width"], 120)
        boxes = [(loop.min(axis=0), loop.max(axis=0)) for (loop,) in layers.values()]
        for n, (low, high) in enumerate(boxes):
            self.assertGreaterEqual(min(low), 3.99)
            for low2, high2 in boxes[:n]:
                self.assertTrue((low >= high2 + 3.98).any() or (low2 >= high + 3.98).any())

    def test_what_cannot_be_cut_is_refused(self):
        box = trimesh.creation.box((40, 30, 12))
        path = self.saved(trimesh.Trimesh(box.vertices, box.faces[:-1], process=False), "open.stl")
        self.assertIn("3d.mesh.repair", self.slices(path)[0])
        path = self.saved(box)
        self.assertIn("does not fit", self.slices(path, sheet_width=30)[0])
        self.assertIn("would need", self.slices(path, height=5000, thickness=1)[0])

    def test_open_contours_and_holes_inside_the_number_band(self):
        import runpy
        helpers = runpy.run_path(os.path.join(os.path.dirname(ADAPTER), "slices.py"))
        outside = np.array([[0., 0.], [40., 0.], [40., 40.], [0., 40.]])
        with self.assertRaisesRegex(ValueError, "open"):
            helpers["_loops"](np.stack([outside[:-1], outside[1:]], axis=1), 1e-6)
        hole = np.array([[18., 5.], [22., 5.], [22., 6.], [18., 6.]])
        x, y, room = helpers["_roomiest"]([outside, hole], 5)
        self.assertGreater(room, 5)
        self.assertFalse(18 <= x <= 22 and 5 - 2.5 <= y <= 6 + 2.5)

    def test_numbers_can_be_left_out_and_runs_repeat(self):
        path = self.saved(trimesh.creation.icosphere(subdivisions=2, radius=20))
        self.assertEqual(self.slices(path, numbers=False)[2], [])
        files = []
        for _ in range(2):
            self.slices(path)
            with open(self.svg, "rb") as f:
                files.append(f.read())
        self.assertEqual(*files)


class ReliefTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def saved(self, image, name="picture.png", **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        return path

    def relief(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.convert.relief@1", "inputs": {"image": {"path": path}}, "settings": settings,
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        made = reply["result"]["outputs"]["mesh"]
        self.mesh_path = made["path"]
        return made["props"], trimesh.load_mesh(made["path"])

    @staticmethod
    def height(mesh, x, y):
        """The height of the front at a place given as shares of the width and height."""
        place = mesh.bounds[0][:2] + mesh.extents[:2] * (x, y)
        front = mesh.vertices[mesh.vertices[:, 2] > 1e-6]
        return front[np.hypot(*(front[:, :2] - place).T).argmin()][2]

    @staticmethod
    def corners():
        """Black, but white at the top left and gray at the bottom right."""
        image = Image.new("L", (120, 80), 0)
        image.paste(255, (0, 0, 60, 40))
        image.paste(128, (60, 40, 120, 80))
        return image

    def test_bright_parts_stand_out_and_nothing_is_mirrored(self):
        props, mesh = self.relief(self.saved(self.corners()), width=60, depth=2, base=1, smooth=0)
        self.assertTrue(mesh.is_volume)
        np.testing.assert_allclose(mesh.extents, (60, 40, 3), atol=0.6)
        self.assertEqual((props["width"], props["thickest"], props["watertight"]), (60, 3, True))
        for x, y, wanted in ((0.2, 0.8, 3), (0.8, 0.8, 1), (0.2, 0.2, 1), (0.8, 0.2, 1 + 2 * 128 / 255)):
            self.assertAlmostEqual(self.height(mesh, x, y), wanted, delta=0.02)

    def test_a_lithophane_is_thick_where_the_photo_is_dark(self):
        _, mesh = self.relief(self.saved(self.corners()), kind="lithophane", depth=2, base=1, smooth=0)
        self.assertAlmostEqual(self.height(mesh, 0.2, 0.8), 1, delta=0.02)
        self.assertAlmostEqual(self.height(mesh, 0.8, 0.8), 3, delta=0.02)
        # A middle gray lets about a fifth of the light through, not half of it.
        self.assertAlmostEqual(self.height(mesh, 0.8, 0.2), 1 + 2 * np.log((128 / 255) ** 2.2) / np.log(0.02), delta=0.02)

    def test_the_longer_side_gets_the_width_and_phone_photos_stand_upright(self):
        photo = self.corners().convert("RGB")
        exif = Image.Exif()
        exif[0x0112] = 6                    # turn right to see it upright
        props, mesh = self.relief(self.saved(photo, "phone.jpg", exif=exif, quality=95), width=90, smooth=0)
        self.assertAlmostEqual(props["height"], 90, delta=0.01)
        self.assertAlmostEqual(props["width"], 60, delta=1)
        self.assertGreater(self.height(mesh, 0.8, 0.8), self.height(mesh, 0.2, 0.8) + 1)

    def test_cutouts_and_fine_depth_maps(self):
        cutout = Image.new("RGBA", (80, 80), (255, 255, 255, 0))
        cutout.paste((200, 200, 200, 255), (20, 20, 60, 60))
        cutout.paste((90, 90, 90, 255), (20, 20, 40, 60))
        _, mesh = self.relief(self.saved(cutout, "cutout.png"), depth=2, base=1, smooth=0)
        self.assertAlmostEqual(self.height(mesh, 0.05, 0.5), 1, delta=0.01)
        self.assertAlmostEqual(self.height(mesh, 0.65, 0.5), 3, delta=0.01)
        slope = np.tile(np.linspace(20000, 21000, 200), (50, 1)).astype(np.uint16)
        _, mesh = self.relief(self.saved(Image.fromarray(slope), "depth.png"), depth=10, detail=200, smooth=0.5)
        steps = {round(z, 2) for z in mesh.vertices[:, 2]}
        self.assertGreater(len(steps), 150)         # 8 bits would leave only four

    def test_cutout_silhouette_and_keyed_depth_keep_the_base_flat(self):
        image = Image.new("RGBA", (12, 8), (255, 255, 255, 0))
        image.paste((255, 255, 255, 255), (3, 2, 9, 6))
        values = np.full((8, 12), 65535, np.uint16)
        values[2:6, 3:9] = 32768
        for path, high in [(self.saved(image), 3), (self.saved(Image.fromarray(values), "deep.png", transparency=65535), 2)]:
            props, mesh = self.relief(path, width=60, depth=2, base=1, smooth=0)
            self.assertAlmostEqual(props["height"], 40)
            self.assertAlmostEqual(self.height(mesh, 0.05, 0.5), 1, places=3)
            self.assertAlmostEqual(self.height(mesh, 0.5, 0.5), high, places=3)

    def test_separate_3mf_exports_are_identical_closed_solids(self):
        path = self.saved(self.corners())
        results = []
        for _ in range(2):
            _, mesh = self.relief(path, format="3mf")
            self.assertTrue(mesh.is_volume)
            with open(self.mesh_path, "rb") as f:
                results.append(f.read())
        self.assertTrue(results[0] == results[1])

    def test_invert_formats_and_refusals(self):
        path = self.saved(self.corners())
        _, mesh = self.relief(path, invert=True, depth=2, base=1, smooth=0, format="glb")
        self.assertAlmostEqual(self.height(mesh, 0.2, 0.8), 1, delta=0.02)
        self.assertIn("even brightness", self.relief(self.saved(Image.new("RGB", (50, 50), "gray"), "flat.png"))[0])


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_hollow import MeshHollowTests  # noqa: E402, F401

class FormatValidateTests(unittest.TestCase):
    """3d.format.validate: structural glTF/GLB checks plus mesh geometry checks."""

    GLB = os.path.join(ROOT, "conformance", "fixtures", "mesh", "cube.glb")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, path, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "3d.format.validate@1", "settings": settings or {},
            "inputs": {"mesh": {"path": path, "format": os.path.splitext(path)[1].lstrip(".")}},
            "output_dir": out_dir}}
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env=env).stdout
        reply = json.loads(out.splitlines()[0])
        if "error" in reply:
            return reply, None
        with open(reply["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            return reply, json.load(f)

    def report(self, path, settings=None):
        reply, report = self.call(path, settings)
        self.assertNotIn("error", reply, reply.get("error"))
        return report

    @staticmethod
    def codes(items):
        return [item["code"] for item in items]

    def glb_parts(self, path=None):
        with open(path or self.GLB, "rb") as f:
            data = f.read()
        parts, offset = [], 12
        while offset < len(data):
            size, kind = struct.unpack_from("<II", data, offset)
            parts.append([kind, data[offset + 8:offset + 8 + size]])
            offset += 8 + size
        return parts

    def write_glb(self, parts, name, version=2, length=None):
        body = b"".join(struct.pack("<II", len(chunk), kind) + chunk for kind, chunk in parts)
        header = struct.pack("<4sII", b"glTF", version, 12 + len(body) if length is None else length)
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(header + body)
        return path

    def edited(self, change, name="edited.glb"):
        parts = self.glb_parts()
        doc = json.loads(parts[0][1])
        change(doc)
        raw = json.dumps(doc, separators=(",", ":")).encode()
        parts[0][1] = raw + b" " * (-len(raw) % 4)
        return self.write_glb(parts, name)

    def save(self, mesh, name):
        path = os.path.join(self.tmp, name)
        mesh.export(path)
        return path

    def test_describe_lists_the_validator(self):
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER],
                             input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "describe"}) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env=env).stdout
        self.assertIn("3d.format.validate@1", json.loads(out)["result"]["bindings"])

    def test_a_sound_glb_cube_is_valid_with_its_statistics(self):
        reply, report = self.call(self.GLB)
        out = reply["result"]["outputs"]["report"]
        self.assertEqual(out["format"], "json")
        self.assertEqual(out["props"], {"valid": True, "errors": 0, "warnings": 0})
        self.assertTrue(report["valid"])
        self.assertEqual(report["format"], "glb")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["structure"]["meshes"], 1)
        self.assertEqual(report["structure"]["accessors"], 2)
        geometry = report["geometry"]
        self.assertEqual((geometry["vertices"], geometry["faces"]), (8, 12))
        self.assertTrue(geometry["watertight"])
        self.assertTrue(geometry["winding_consistent"])
        self.assertEqual(geometry["bounds_min"], [-0.5, -0.5, -0.5])
        self.assertEqual(geometry["extents"], [1.0, 1.0, 1.0])

    def test_a_gltf_with_its_buffer_files_is_valid(self):
        path = self.save(trimesh.creation.box(), "cube.gltf")
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "gltf_buffer_0.bin")))
        report = self.report(path)
        self.assertEqual(report["format"], "gltf")
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["structure"]["buffers"], 2)

    def test_a_gltf_missing_its_buffer_files_says_which(self):
        folder = os.path.join(self.tmp, "alone")
        os.makedirs(folder)
        path = os.path.join(folder, "cube.gltf")
        trimesh.creation.box().export(os.path.join(self.tmp, "cube.gltf"))
        shutil.move(os.path.join(self.tmp, "cube.gltf"), path)
        report = self.report(path)
        self.assertFalse(report["valid"])
        self.assertEqual(self.codes(report["errors"]).count("buffer.not-found"), 2)
        self.assertIn("gltf_buffer_0.bin", report["errors"][0]["message"])

    def test_a_scene_counts_every_node_and_mesh(self):
        scene = trimesh.Scene()
        scene.add_geometry(trimesh.creation.box(), node_name="box")
        scene.add_geometry(trimesh.creation.box(), node_name="moved",
                           transform=trimesh.transformations.translation_matrix([3, 0, 0]))
        report = self.report(self.save(scene, "scene.glb"))
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["geometry"]["nodes"], 2)
        self.assertEqual(report["geometry"]["faces"], 24)
        self.assertEqual(report["geometry"]["bounds_max"][0], 3.5)

    def test_other_mesh_formats_get_geometry_checks_only(self):
        report = self.report(CUBE)
        self.assertTrue(report["valid"])
        self.assertEqual(report["format"], "obj")
        self.assertIsNone(report["structure"])
        self.assertEqual(self.codes(report["warnings"]), ["format.not-gltf"])
        strict = self.report(CUBE, {"strict": True})
        self.assertFalse(strict["valid"])
        self.assertTrue(strict["errors"][0]["promoted"])

    def test_broken_glb_containers_are_reported_not_raised(self):
        with open(self.GLB, "rb") as f:
            data = f.read()
        cases = {
            "magic.glb": (b"XXXX" + data[4:], "glb.magic"),
            "short.glb": (data[:6], "glb.truncated"),
            "empty.glb": (b"", "glb.truncated"),
            "cut.glb": (data[:-30], "glb.chunk-bounds"),
            "length.glb": (data[:8] + struct.pack("<I", 5000) + data[12:], "glb.length"),
            "version.glb": (data[:4] + struct.pack("<I", 1) + data[8:], "glb.version"),
        }
        for name, (content, code) in cases.items():
            with self.subTest(file=name):
                path = os.path.join(self.tmp, name)
                with open(path, "wb") as f:
                    f.write(content)
                report = self.report(path)
                self.assertFalse(report["valid"])
                self.assertIn(code, self.codes(report["errors"]))
        parts = self.glb_parts()
        parts[0][1] = b"{not json   "
        report = self.report(self.write_glb(parts, "json.glb"))
        self.assertIn("gltf.json", self.codes(report["errors"]))
        self.assertIsNone(report["geometry"])

    def test_broken_references_and_bounds_are_errors(self):
        def cycle(doc):
            doc["nodes"][0]["children"] = [0]

        def two_parents(doc):
            doc["nodes"] += [{"children": [0]}, {"children": [0]}]

        cases = [
            (lambda d: d["asset"].__setitem__("version", "1.0"), "asset.version"),
            (lambda d: d["bufferViews"][1].__setitem__("byteLength", 5000), "bufferView.bounds"),
            (lambda d: d["bufferViews"][0].__setitem__("buffer", 4), "bufferView.buffer"),
            (lambda d: d["accessors"][1].__setitem__("count", 500), "accessor.bounds"),
            (lambda d: d["accessors"][1].__setitem__("bufferView", 9), "accessor.bufferView"),
            (lambda d: d["accessors"][1].__setitem__("type", "VEC9"), "accessor.type"),
            (lambda d: d["meshes"][0]["primitives"][0].__setitem__("indices", 9), "primitive.indices"),
            (lambda d: d["meshes"][0]["primitives"][0]["attributes"].pop("POSITION"), "primitive.position"),
            (lambda d: d["accessors"][0].__setitem__("max", [50]), "primitive.index-range"),
            (lambda d: d["meshes"][0]["primitives"][0].__setitem__("material", 0), "primitive.material"),
            (lambda d: d["nodes"][0].__setitem__("mesh", 7), "node.mesh"),
            (lambda d: d["nodes"][0].__setitem__("children", [5]), "node.child"),
            (lambda d: d.__setitem__("scene", 3), "scene.default"),
            (cycle, "node.cycle"),
            (two_parents, "node.parents"),
        ]
        for number, (change, code) in enumerate(cases):
            with self.subTest(code=code):
                report = self.report(self.edited(change, f"case{number}.glb"))
                self.assertFalse(report["valid"])
                self.assertIn(code, self.codes(report["errors"]))
        report = self.report(self.edited(lambda d: d["meshes"][0]["primitives"][0].__setitem__("indices", 9)))
        self.assertNotIn("primitive.triangles", self.codes(report["errors"]))

    def test_damaged_geometry_is_found(self):
        box = trimesh.creation.box()
        faces = np.vstack([box.faces, [[0, 0, 1]]])
        degenerate = trimesh.Trimesh(np.vstack([box.vertices, [[5.0, 5.0, 5.0]]]), faces, process=False)
        report = self.report(self.save(degenerate, "degenerate.glb"))
        self.assertTrue(report["valid"])
        self.assertIn("geometry.degenerate", self.codes(report["warnings"]))
        self.assertIn("geometry.unreferenced", self.codes(report["warnings"]))
        self.assertEqual(report["geometry"]["degenerate_faces"], 1)
        self.assertEqual(report["geometry"]["unreferenced_vertices"], 1)
        strict = self.report(self.save(degenerate, "degenerate2.glb"), {"strict": True})
        self.assertFalse(strict["valid"])
        self.assertEqual(strict["warnings"], [])
        self.assertIn("geometry.degenerate", self.codes(strict["errors"]))

        opened = trimesh.Trimesh(box.vertices, box.faces[:-2], process=False)
        report = self.report(self.save(opened, "open.glb"))
        self.assertIn("geometry.not-watertight", self.codes(report["warnings"]))
        self.assertFalse(report["geometry"]["watertight"])

        doubled = trimesh.Trimesh(box.vertices, np.vstack([box.faces, box.faces[:1]]), process=False)
        report = self.report(self.save(doubled, "doubled.glb"))
        self.assertIn("geometry.duplicate-faces", self.codes(report["warnings"]))

    def test_vertices_that_are_not_numbers_are_errors(self):
        with open(self.GLB, "rb") as f:
            data = bytearray(f.read())
        json_size = struct.unpack_from("<I", data, 12)[0]
        start = 12 + 8 + json_size + 8 + 144          # the first position value in the binary chunk
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                struct.pack_into("<f", data, start, value)
                path = os.path.join(self.tmp, "nan.glb")
                with open(path, "wb") as f:
                    f.write(data)
                report = self.report(path)
                self.assertFalse(report["valid"])
                self.assertIn("geometry.not-finite", self.codes(report["errors"]))

    def test_the_same_model_always_gives_the_same_report(self):
        first = self.call(self.GLB)[0]["result"]["outputs"]["report"]["path"]
        second = self.call(self.GLB)[0]["result"]["outputs"]["report"]["path"]
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())


    def test_quantized_position_requires_khr_mesh_quantization(self):
        import validate_format
        accessors = [{"type": "VEC3", "componentType": 5122, "count": 3, "normalized": True}]
        base = {"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}

        # Without KHR_mesh_quantization, non-float POSITION must still fail.
        core_report = validate_format.Report()
        validate_format._check_meshes(base, accessors, core_report)
        self.assertTrue(any(e["code"] == "primitive.position" and "float VEC3" in e["message"]
                            for e in core_report.errors))

        # With KHR_mesh_quantization declared, normalized signed-short VEC3 is valid.
        quant_doc = {
            **base,
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
        }
        quant_report = validate_format.Report()
        validate_format._check_meshes(quant_doc, accessors, quant_report)
        self.assertEqual(quant_report.errors, [])

        # Float VEC3 remains valid when KHR_mesh_quantization is declared.
        float_accessors = [{"type": "VEC3", "componentType": 5126, "count": 3}]
        float_report = validate_format.Report()
        validate_format._check_meshes(quant_doc, float_accessors, float_report)
        self.assertEqual(float_report.errors, [])

        # Unsigned int (5125) is not allowed for POSITION even with KHR_mesh_quantization.
        bad_quant = validate_format.Report()
        validate_format._check_meshes(quant_doc, [{"type": "VEC3", "componentType": 5125, "count": 3}], bad_quant)
        self.assertTrue(any(e["code"] == "primitive.position" for e in bad_quant.errors))

if __name__ == "__main__":
    unittest.main()
