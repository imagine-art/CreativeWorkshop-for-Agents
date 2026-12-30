"""Tests for 3d.mesh.hollow."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import trimesh

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")


def thinnest_wall(outside, cavity):
    """The thinnest wall: how close the corners of either surface come to the other one's faces."""
    def nearest(points, mesh):
        triangles = np.asarray(mesh.triangles)
        return min(np.linalg.norm(
            trimesh.triangles.closest_point(triangles, np.repeat([point], len(triangles), axis=0)) - point, axis=1
        ).min() for point in points)
    return min(nearest(cavity.vertices, outside), nearest(outside.vertices, cavity))


class MeshHollowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.box_path = os.path.join(self.tmp, "box.stl")
        trimesh.creation.box(extents=[10.0, 10.0, 10.0]).export(self.box_path)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, mesh_path, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "3d.mesh.hollow@1",
                "settings": settings or {},
                "inputs": {"mesh": {"path": mesh_path, "format": os.path.splitext(mesh_path)[1].lstrip(".")}},
                "output_dir": out_dir,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_hollow_box_matches_expected_volume(self):
        # 10x10x10 outer (1000) minus 6x6x6 inner (216) = 784
        reply = self.invoke(self.box_path, {"wall_thickness": 2.0, "format": "stl"})
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["mesh"]
        props = out["props"]
        self.assertAlmostEqual(props["original_volume"], 1000.0, delta=0.5)
        self.assertAlmostEqual(props["hollow_volume"], 784.0, delta=1.0)
        self.assertAlmostEqual(props["material_saved_pct"], 21.6, delta=0.5)
        self.assertTrue(props["watertight"])
        loaded = trimesh.load(out["path"], force="mesh")
        self.assertTrue(loaded.is_watertight)

    def test_drain_hole_punches_bottom_wall(self):
        no_hole = self.invoke(self.box_path, {"wall_thickness": 1.5, "drain_hole": 0.0, "format": "glb"})
        with_hole = self.invoke(self.box_path, {"wall_thickness": 1.5, "drain_hole": 3.0, "hole_axis": "z", "format": "glb"})
        self.assertIn("result", with_hole, with_hole)
        v0 = no_hole["result"]["outputs"]["mesh"]["props"]["hollow_volume"]
        v1 = with_hole["result"]["outputs"]["mesh"]["props"]["hollow_volume"]
        # Cylinder of r=1.5, h=1.5 removes ~10.6 cubic units
        self.assertLess(v1, v0 - 8.0)

    def concave_models(self):
        bars = [trimesh.creation.box(bounds=[[0, 0, 0], far]) for far in ([10, 2, 2], [2, 10, 2])]
        return {"L": trimesh.boolean.union(bars, engine="manifold"), "ring": trimesh.creation.torus(5.0, 1.5, 24, 16)}

    def test_concave_models_keep_their_outside_and_wall(self):
        wall = 0.3
        for name, model in self.concave_models().items():
            with self.subTest(name=name):
                path = os.path.join(self.tmp, name + ".stl")
                model.export(path)
                reply = self.invoke(path, {"wall_thickness": wall, "format": "stl"})
                self.assertIn("result", reply, reply)
                shell = trimesh.load(reply["result"]["outputs"]["mesh"]["path"], force="mesh")
                self.assertTrue(shell.is_watertight)
                parts = sorted(shell.split(only_watertight=False), key=lambda part: -abs(part.volume))
                self.assertEqual(len(parts), 2)
                outside, cavity = parts
                self.assertAlmostEqual(abs(outside.volume), model.volume, delta=model.volume * 1e-3)
                gap = thinnest_wall(outside, cavity)
                self.assertGreater(gap, wall * 0.9)
                self.assertLess(gap, wall * 1.01)

    def test_rounded_model_stays_watertight_in_the_file(self):
        path = os.path.join(self.tmp, "capsule.stl")
        trimesh.creation.capsule(5.0, 2.0).export(path)
        for hole in (0.0, 0.5):
            with self.subTest(drain_hole=hole):
                reply = self.invoke(path, {"wall_thickness": 0.3, "drain_hole": hole, "format": "stl"})
                self.assertIn("result", reply, reply)
                made = reply["result"]["outputs"]["mesh"]
                self.assertTrue(made["props"]["watertight"])
                self.assertTrue(trimesh.load(made["path"], force="mesh").is_watertight)

    def test_drain_hole_that_misses_the_inside_returns_error(self):
        path = os.path.join(self.tmp, "ring.stl")
        self.concave_models()["ring"].export(path)
        reply = self.invoke(path, {"wall_thickness": 0.3, "drain_hole": 0.5})
        self.assertIn("error", reply)
        self.assertIn("drain hole", reply["error"]["message"])

    def test_hole_axis_y_works(self):
        reply = self.invoke(self.box_path, {"wall_thickness": 1.0, "drain_hole": 2.0, "hole_axis": "y", "format": "obj"})
        self.assertIn("result", reply, reply)
        self.assertTrue(os.path.isfile(reply["result"]["outputs"]["mesh"]["path"]))

    def test_wall_too_thick_returns_error(self):
        reply = self.invoke(self.box_path, {"wall_thickness": 5.5})
        self.assertIn("error", reply)

    def test_drain_hole_too_wide_returns_error(self):
        reply = self.invoke(self.box_path, {"wall_thickness": 1.0, "drain_hole": 9.0})
        self.assertIn("error", reply)

    def test_open_mesh_returns_error(self):
        open_path = os.path.join(self.tmp, "open.obj")
        mesh = trimesh.Trimesh(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
            faces=np.array([[0, 1, 2]]),
            process=False,
        )
        mesh.export(open_path)
        reply = self.invoke(open_path, {"wall_thickness": 0.1})
        self.assertIn("error", reply)
