"""Tests for 3d.print.split-to-fit."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import manifold3d
import numpy as np
import trimesh

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def solid(mesh):
    return manifold3d.Manifold(manifold3d.Mesh64(vert_properties=np.ascontiguousarray(mesh.vertices, np.float64),
                                                 tri_verts=np.ascontiguousarray(mesh.faces, np.uint64)))


class SplitToFitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def split(self, mesh, ending="stl", **settings):
        """The printed files by name, the list, and the details; or only the error."""
        path = os.path.join(self.tmp, f"model.{ending}")
        mesh.export(path)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "3d.print.split-to-fit@1", "settings": settings, "inputs": {"mesh": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        reply = json.loads(done.stdout.splitlines()[0])
        if "error" in reply:
            return None, None, reply["error"]["message"]
        made = reply["result"]["outputs"]["archive"]
        with open(made["path"], "rb") as f:
            self.data = f.read()
        with zipfile.ZipFile(made["path"]) as archive:
            files = {name: trimesh.load(io.BytesIO(archive.read(name)), file_type="stl")
                     for name in archive.namelist() if name.endswith(".stl")}
            return files, json.loads(archive.read("manifest.json")), made["props"]

    def holes(self, mesh, files, listed):
        """Put the pieces back together and return what is missing from the model."""
        whole = solid(mesh).translate(tuple(-mesh.bounds[0]))
        back = [solid(files[row["file"]]).translate(tuple(row["from"])) for row in listed["pieces"]]
        return [hole for hole in (whole - manifold3d.Manifold.batch_boolean(back, manifold3d.OpType.Add)).decompose()
                if hole.volume() > 1]

    def test_a_long_block_becomes_two_pieces_with_pegs_that_fit(self):
        block = trimesh.creation.box((300, 100, 50))
        files, listed, props = self.split(block)
        self.assertEqual(sorted(files), ["part-1-1-1.stl", "part-2-1-1.stl", "pegs.stl"])
        self.assertEqual([row["size"] for row in listed["pieces"]], [[150, 100, 50]] * 2)
        self.assertEqual([row["from"] for row in listed["pieces"]], [[0, 0, 0], [150, 0, 0]])
        holes = self.holes(block, files, listed)
        self.assertEqual((len(holes), props["pegs"]), (2, 2))
        pegs = solid(files["pegs.stl"]).decompose()
        self.assertEqual(len(pegs), 2)
        for hole, peg in zip(holes, pegs):
            low, high = np.reshape(hole.bounding_box(), (2, 3))
            thin, long = np.reshape(peg.bounding_box(), (2, 3))
            np.testing.assert_allclose(high - low, [18.3, 6.3, 6.3], atol=0.02)     # as deep in both pieces
            self.assertAlmostEqual((high + low)[0] / 2, 150, places=2)
            np.testing.assert_allclose(long - thin, [6, 6, 18], atol=0.02)          # 0.15 mm of room on every side
            self.assertTrue((low[1:] > 1).all() and (high[1:] < [99, 49]).all())    # a wall stays around it

    def test_pieces_of_a_round_model_fit_and_make_up_the_whole(self):
        ring = trimesh.creation.torus(200, 30)
        files, listed, props = self.split(ring)
        self.assertEqual((props["count"], props["pegs"], listed["cut_faces_without_pegs"]), (8, 16, 0))
        for row in listed["pieces"]:
            self.assertTrue(files[row["file"]].is_watertight)
            np.testing.assert_allclose(files[row["file"]].extents, row["size"], atol=0.01)
            self.assertTrue((np.array(row["size"]) <= [210.001, 210.001, 240.001]).all())
        volume = sum(files[row["file"]].volume for row in listed["pieces"])
        peg_hole = 24 * np.sin(2 * np.pi / 48) * 3.15 ** 2 * 18.3
        self.assertAlmostEqual(volume / (ring.volume - 16 * peg_hole), 1, places=4)
        self.assertEqual(self.split(ring)[1], listed)
        first = self.data
        self.split(ring)
        self.assertEqual(self.data, first)

    def test_cuts_in_every_direction_keep_their_holes_apart(self):
        cube = trimesh.creation.box((300, 300, 300))
        files, listed, props = self.split(cube)
        self.assertEqual((props["count"], props["pegs"]), (8, 24))       # 12 faces where two pieces meet
        self.assertEqual(len(self.holes(cube, files, listed)), 24)

    def test_no_room_for_pegs_is_said(self):
        plate = trimesh.creation.box((300, 100, 5))
        files, listed, props = self.split(plate)
        self.assertEqual((sorted(files), listed["cut_faces_without_pegs"]), (["part-1-1-1.stl", "part-2-1-1.stl"], 1))
        self.assertIn("peg_size", props["warnings"][0])
        self.assertEqual(self.split(plate, peg_size=2)[2]["pegs"], 2)
        self.assertNotIn("warnings", self.split(plate, pegs=False)[2])

    def test_parts_that_only_end_at_a_cut_are_no_joint(self):
        def two(away, thick=25):
            return trimesh.util.concatenate([trimesh.creation.box((150, 75, thick)),
                                             trimesh.creation.box((150, 75, thick)).apply_translation((150, away, 0))])
        for away in (85, 75.05):        # 10 mm apart, and almost edge to edge
            files, listed, props = self.split(two(away))
            self.assertEqual((len(files), props["pegs"], listed["cut_faces_without_pegs"]), (2, 0, 0))
            self.assertNotIn("warnings", props)
        # Joined by an overlap of 30 mm: pegs go into the part that both sides share.
        step = trimesh.boolean.union([trimesh.creation.box((152, 75, 25)).apply_translation((1, 0, 0)),
                                      trimesh.creation.box((152, 75, 25)).apply_translation((149, 45, 0))], engine="manifold")
        files, listed, props = self.split(step)
        holes = self.holes(step, files, listed)
        self.assertEqual((len(holes), props["pegs"], listed["cut_faces_without_pegs"]), (2, 2, 0))

    def test_pegs_are_no_higher_than_the_printer(self):
        files, _, props = self.split(trimesh.creation.box((300, 100, 20)), bed_height=20, peg_size=8)
        self.assertEqual(props["pegs"], 2)
        self.assertLessEqual(files["pegs.stl"].extents[2], 20)

    def test_a_model_that_fits_is_not_cut(self):
        for size, beds in (((100, 90, 80), {}), ((90, 300, 80), {"bed_width": 300, "bed_depth": 100})):
            with self.subTest(size=size):
                files, listed, props = self.split(trimesh.creation.box(size), **beds)
                self.assertEqual((list(files), props["pegs"]), (["part-1-1-1.stl"], 0))
                self.assertEqual(listed["turned_on_the_bed"], bool(beds))
                self.assertIn("fits", props["warnings"][0])

    def test_loose_parts_in_one_box_get_their_own_files(self):
        legs = [trimesh.creation.box((20, 20, 300)).apply_translation((x, 0, 0)) for x in (0, 60)]
        files, _, props = self.split(trimesh.util.concatenate(legs), pegs=False)
        self.assertEqual(sorted(files), ["part-1-1-1-loose-1.stl", "part-1-1-1.stl", "part-1-1-2-loose-1.stl", "part-1-1-2.stl"])
        self.assertEqual(props["count"], 4)

    def test_height_and_up(self):
        model = trimesh.creation.box((1, 4, 2))         # a GLB stands on y
        _, listed, _ = self.split(model, "glb", height=400)
        self.assertEqual(listed["finished_size"], [100, 200, 400])
        self.assertEqual([row["size"][2] for row in listed["pieces"]], [200, 200])
        # Seen from the front, which is z in a GLB: a cube to the right, and one further back.
        corner = trimesh.util.concatenate([trimesh.creation.box((1, 1, 1)).apply_translation(move)
                                           for move in ((0, 0, 0), (3, 0, 0), (0, 0, -2))])
        _, listed, _ = self.split(corner, "glb", height=100, bed_width=200, bed_depth=150)
        self.assertEqual({row["file"]: row["from"] for row in listed["pieces"]}, {
            "part-1-1-1.stl": [0, 0, 0], "part-2-1-1.stl": [300, 0, 0], "part-1-2-1.stl": [0, 200, 0]})

    def test_grid_size_is_checked_before_cutting(self):
        from unittest.mock import patch
        sys.path.insert(0, os.path.dirname(ADAPTER))
        self.addCleanup(sys.path.pop, 0)
        import fit_bed
        block = manifold3d.Manifold.cube((1, 1, 1))
        with (
            patch.object(fit_bed, "_cuts", return_value=[2200000] * 3),
            patch.object(fit_bed, "_drill", side_effect=AssertionError("checked too late")),
            patch.object(fit_bed, "_pieces", side_effect=AssertionError("checked too late")),
        ):
            with self.assertRaisesRegex(ValueError, "10648000000000000000 pieces"):
                fit_bed.write(block, 2, {}, os.path.join(self.tmp, "unused.zip"))

    def test_what_cannot_be_cut_is_refused(self):
        self.assertIn("unit", self.split(trimesh.creation.box((50000, 30000, 9000)))[2])
        opened = trimesh.creation.box((300, 100, 50))
        opened.update_faces(np.arange(len(opened.faces)) > 1)
        self.assertIn("3d.mesh.repair", self.split(opened)[2])


if __name__ == "__main__":
    unittest.main()
