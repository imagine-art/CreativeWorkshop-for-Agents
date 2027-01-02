"""Tests for 3d.print.orient."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import trimesh

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def block(size, *move):
    return trimesh.creation.box(size).apply_translation(move or (0, 0, 0))


def joined(*parts):
    return trimesh.boolean.union(parts, engine="manifold")


def table():
    """A top of 10 x 10 x 1 on a post of 2 x 2 x 20."""
    return joined(block((10, 10, 1), 0, 0, 20.5), block((2, 2, 20.5), 0, 0, 10.25))


def hanging(mesh, up):
    """The area that leans out more than 45 degrees and is not on the plate, measured apart from the tool."""
    corners = np.asarray(mesh.triangles)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = np.linalg.norm(cross, axis=1) / 2
    down = cross[:, up] / np.maximum(2 * areas, 1e-12) < -0.7096
    return float(areas[down & (corners[:, :, up].max(axis=1) > corners[:, :, up].min() + 0.01)].sum())


class PrintOrientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def turn(self, mesh, ending="stl", **settings):
        path = os.path.join(self.tmp, f"model.{ending}")
        mesh.export(path)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "3d.print.orient@1", "settings": settings, "inputs": {"mesh": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        reply = json.loads(done.stdout.splitlines()[0])
        if "error" in reply:
            return None, reply["error"]["message"]
        made = reply["result"]["outputs"]
        with open(made["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        numbers = {"turned_degrees": report["turned_degrees"], **report["after"],
                   **{f"{name}_before": value for name, value in report["before"].items()}}
        return trimesh.load(made["mesh"]["path"], force="mesh"), numbers

    def test_a_table_is_turned_upside_down(self):
        made, props = self.turn(table())
        self.assertAlmostEqual(hanging(table(), 2), 96, places=3)
        self.assertEqual(hanging(made, 2), 0)
        self.assertEqual((props["support_area_before"], props["support_area"], props["support_volume"]), (96, 0, 0))
        self.assertEqual((props["turned_degrees"], props["base_area_before"], props["base_area"]), (180, 4, 100))
        self.assertAlmostEqual(made.volume, table().volume, places=3)       # not mirrored, and the same size
        np.testing.assert_allclose(made.bounds, [[-5, -5, 0], [5, 5, 21]], atol=1e-4)

    def test_each_goal_finds_its_own_way_up(self):
        self.assertAlmostEqual(self.turn(table(), goal="low")[1]["height"], 10, places=3)
        spool = joined(block((12, 12, 1), 0, 0, 0.5), block((2, 2, 30), 0, 0, 15), block((10, 10, 1), 0, 0, 29.5))
        lying, standing = self.turn(spool)[1], self.turn(spool, goal="base")[1]
        self.assertEqual((standing["base_area"], standing["turned_degrees"]), (144, 0))
        self.assertLess(lying["support_volume"], standing["support_volume"] / 2)

    def test_a_long_thin_model_keeps_its_way_without_supports(self):
        """A channel, 4 high and 3 wide with walls of 1. On its back it needs no supports; on its side one wall hangs."""
        for length in (100, 250, 1000):
            channel = trimesh.boolean.difference([block((length, 3, 4)), block((length + 2, 1, 4), 0, 0, 1)], engine="manifold")
            side = channel.copy().apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
            for start, mesh in (("back", channel), ("side", side)):
                with self.subTest(length=length, start=start):
                    made, report = self.turn(mesh)
                    self.assertEqual((hanging(made, 2), report["support_volume"]), (0, 0))
                    self.assertAlmostEqual(report["base_area"], length * 3, places=2)
                    self.assertEqual(report["support_area_before"], 0 if start == "back" else length * 3)
            with self.subTest(length=length, goal="other"):
                self.assertAlmostEqual(self.turn(channel, goal="low")[1]["height"], 3, places=3)
                self.assertAlmostEqual(self.turn(channel, goal="base")[1]["base_area"], length * 4, places=2)

    def test_a_tilted_model_lies_flat_again(self):
        brick = block((3, 2, 1))
        brick.apply_transform(trimesh.transformations.rotation_matrix(0.5, (1, 2, 0.3)))
        made, props = self.turn(brick)
        self.assertAlmostEqual(made.extents[2], 1, places=4)
        self.assertEqual((props["base_area_before"], round(props["base_area"], 3)), (0, 6))

    def test_a_model_that_stands_well_is_not_turned(self):
        for mesh in (block((20, 20, 20)), trimesh.creation.cone(radius=5, height=8)):
            made, props = self.turn(mesh)
            self.assertEqual(props["turned_degrees"], 0)
            np.testing.assert_allclose(np.sort(made.triangles_center, axis=0), np.sort(
                mesh.triangles_center - [0, 0, mesh.bounds[0][2]], axis=0), atol=1e-4)

    def test_overhang_is_what_the_printer_manages(self):
        # A cone on its tip, whose side leans out by 30 degrees.
        cone = trimesh.creation.cone(radius=np.tan(np.radians(30)) * 10, height=10, sections=64)
        cone.apply_transform(trimesh.transformations.rotation_matrix(np.pi, (1, 0, 0)))
        self.assertEqual(self.turn(cone, overhang=45)[1]["support_area_before"], 0)
        self.assertGreater(self.turn(cone, overhang=20)[1]["support_area_before"], 50)

    def test_up_follows_the_kind_of_file(self):
        shape = table()
        shape.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))       # y is up, as in a GLB
        shape.visual.vertex_colors = np.tile((200, 30, 30, 255), (len(shape.vertices), 1))
        for ending, up in (("stl", 2), ("ply", 2), ("glb", 1), ("obj", 1)):
            with self.subTest(format=ending):
                made, props = self.turn(shape, "glb", format=ending)
                self.assertEqual(props["support_area_before"], 96)
                self.assertAlmostEqual(made.extents[up], 21, places=3)
                self.assertAlmostEqual(made.bounds[0][up], 0, places=4)
                self.assertEqual(hanging(made, up), 0)
                if ending != "stl":
                    self.assertEqual(made.visual.vertex_colors[0].tolist()[:3], [200, 30, 30])
        self.assertEqual(self.turn(shape, "stl", up="y")[1]["support_area_before"], 96)

    def test_a_model_written_inside_out_is_measured_right(self):
        shape = table()
        shape.invert()
        props = self.turn(shape)[1]
        self.assertEqual((props["support_area_before"], props["support_area"], props["turned_degrees"]), (96, 0, 180))

    def test_a_flat_model_is_refused(self):
        sheet = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1]], [[0, 1, 2], [1, 3, 2]])
        self.assertIn("flat", self.turn(sheet)[1])


if __name__ == "__main__":
    unittest.main()
