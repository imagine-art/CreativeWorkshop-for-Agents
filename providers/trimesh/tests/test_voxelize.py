"""Unit tests for 3d.mesh.voxelize."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
CUBE = os.path.join(ROOT, "conformance", "fixtures", "mesh", "cube.obj")


class VoxelizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _invoke(self, mesh_path, settings=None):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "3d.mesh.voxelize@1",
                "inputs": {"mesh": {"path": mesh_path, "format": os.path.splitext(mesh_path)[1].lstrip(".")}},
                "settings": settings or {},
                "output_dir": self.tmp.name,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_voxelizes_sphere_into_clean_box_mesh(self):
        sphere_path = os.path.join(self.tmp.name, "sphere.stl")
        trimesh.creation.icosphere(subdivisions=2, radius=10.0).export(sphere_path)
        resp = self._invoke(sphere_path, {"resolution": 10, "fill_interior": True, "format": "stl"})
        out = resp["result"]["outputs"]["mesh"]
        self.assertGreater(out["props"]["voxel_count"], 100)
        loaded = trimesh.load(out["path"], force="mesh")
        self.assertGreater(len(loaded.faces), 100)
        self.assertTrue(loaded.is_watertight)

    def test_voxelizes_fixture_cube_with_explicit_pitch(self):
        resp = self._invoke(CUBE, {"pitch": 0.25, "format": "glb"})
        out = resp["result"]["outputs"]["mesh"]
        self.assertEqual(out["format"], "glb")
        self.assertAlmostEqual(out["props"]["pitch"], 0.25, places=4)
        self.assertTrue(os.path.isfile(out["path"]))

    def test_every_setting_stays_watertight(self):
        shapes = {"sphere": trimesh.creation.icosphere(subdivisions=2), "torus": trimesh.creation.torus(1, 0.3),
                  "capsule": trimesh.creation.capsule(1, 0.4)}
        for name, shape in shapes.items():
            path = os.path.join(self.tmp.name, name + ".stl")
            shape.export(path)
            for settings in ({}, {"hollow": True}, {"fill_interior": True}, {"fill_interior": True, "hollow": True}):
                with self.subTest(shape=name, **settings):
                    out = self._invoke(path, {"resolution": 16, "format": "stl", **settings})["result"]["outputs"]["mesh"]
                    made = trimesh.load(out["path"], force="mesh")
                    self.assertTrue(made.is_watertight)
                    self.assertGreater(made.volume, 0)

    def test_hollow_empties_a_filled_model(self):
        def voxels(**settings):
            return self._invoke(CUBE, {"resolution": 12, **settings})["result"]["outputs"]["mesh"]["props"]["voxel_count"]
        solid, shell = voxels(fill_interior=True), voxels(fill_interior=True, hollow=True)
        self.assertLess(shell, solid * 0.7)


if __name__ == "__main__":
    unittest.main()
