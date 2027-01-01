"""Tests for 3d.print.mold. They put the halves together, pour them and pull them open."""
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


def ball(radius, *move):
    return trimesh.creation.icosphere(subdivisions=3, radius=radius).apply_translation(move or (0, 0, 0))


def joined(*parts):
    return trimesh.boolean.union(parts, engine="manifold")


class MoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def mold(self, mesh, **settings):
        """The details, or the error. The two halves, put together, and what was poured into them are kept."""
        path = os.path.join(self.tmp, "model.stl")
        mesh.export(path)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "3d.print.mold@1", "settings": settings, "inputs": {"mesh": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        reply = json.loads(done.stdout.splitlines()[0])
        if "error" in reply:
            return reply["error"]["message"]
        made = reply["result"]["outputs"]["archive"]
        with open(made["path"], "rb") as f:
            self.data = f.read()
        with zipfile.ZipFile(made["path"]) as archive:
            self.listed = json.loads(archive.read("manifest.json"))
            halves = [trimesh.load(io.BytesIO(archive.read(f"mould-{half}.stl")), file_type="stl") for half in ("bottom", "top")]
        self.assertTrue(all(half.is_watertight for half in halves))
        wide, deep, high = self.listed["mould_size"]
        self.lower = solid(halves[0])
        self.upper = solid(halves[1]).rotate((180, 0, 0)).translate((0, deep, high))
        self.assertLess((self.lower ^ self.upper).volume(), 0.5)
        # The room around the keys is empty too, but it is not connected to the hollow.
        room = (manifold3d.Manifold.cube((wide, deep, high)) - (self.lower + self.upper)).decompose()
        self.cast = max(room, key=lambda part: part.volume())
        return made["props"]

    def caught(self):
        """How much of the casting stands in the way when the halves are pulled apart."""
        return max(max((self.upper.translate((0, 0, way)) ^ self.cast).volume(), (self.lower.translate((0, 0, -way)) ^ self.cast).volume())
                   for way in (0.1, 2, 10, 30))

    def test_moulds_fill_and_open(self):
        box, cylinder, cone = trimesh.creation.box, trimesh.creation.cylinder, trimesh.creation.cone
        cup = trimesh.boolean.difference([cylinder(25, 50), cylinder(20, 50).apply_translation((0, 0, 5))], engine="manifold")
        horns = joined(box((60, 20, 10)), cone(6, 30).apply_translation((-20, 0, 0)), cone(6, 20).apply_translation((20, 0, 0)))
        pyramid = trimesh.Trimesh([(20, 20, 30), (-20, 20, 30), (-20, -20, 30), (20, -20, 30), (0, 0, 0)],
                                  [(0, 1, 2), (0, 2, 3), (1, 0, 4), (2, 1, 4), (3, 2, 4), (0, 3, 4)])      # it splits at its flat top
        for name, mesh, vents in (("pyramid", pyramid, 1), ("ball", ball(25), 0), ("box", box((40, 30, 20)), 1), ("cone", cone(20, 40), 0), ("cup", cup, 1),
                                  ("ring", trimesh.creation.torus(40, 8), 1), ("horns", horns, 2)):
            with self.subTest(shape=name):
                props = self.mold(mesh)
                self.assertEqual((props["surface_held_percent"], props["air_vents"]), (0, vents))
                self.assertNotIn("warnings", props)
                self.assertLess(self.caught(), 0.5)
                self.assertAlmostEqual(self.cast.bounding_box()[5], self.listed["mould_size"][2], places=3)     # open to the outside
                self.assertAlmostEqual(self.cast.volume() / 1000, props["pour_ml"], delta=0.02)
                # The whole model is there, and only the hole and the vents are added to it.
                wanted = solid(mesh).translate(tuple(8 - mesh.bounds[0]))
                self.assertLess((wanted - self.cast).volume(), mesh.volume * 1e-3)
                channels = (np.pi * 4 ** 2 + vents * np.pi) * self.listed["mould_size"][2]
                self.assertLess((self.cast - wanted).volume(), channels)

    def test_a_shape_that_locks_is_said(self):
        figure = joined(ball(25), ball(14, 0, 0, 32))
        self.assertEqual(self.mold(figure, open="z")["opens_along"], "z")
        held = self.mold(figure, open="z")
        self.assertGreater(held["surface_held_percent"], 2)
        self.assertIn("silicone", held["warnings"][0])
        self.assertGreater(self.caught(), 100)
        free = self.mold(figure)            # from the side it opens
        self.assertNotEqual(free["opens_along"], "z")
        self.assertEqual(free["surface_held_percent"], 0)
        self.assertLess(self.caught(), 0.5)

    def test_a_shallow_waist_locks_too(self):
        outline = [(0, -50), (25, -50), (24.6, 0), (25, 50), (0, 50)]
        made = manifold3d.CrossSection([outline]).revolve(48)
        for name, waist in (("coarse", made), ("fine", made.refine(6))):
            with self.subTest(name):
                data = waist.to_mesh64()
                mesh = trimesh.Trimesh(np.asarray(data.vert_properties)[:, :3], np.asarray(data.tri_verts, np.int64))
                free = self.mold(mesh)
                self.assertNotEqual(free["opens_along"], "z")
                self.assertNotIn("warnings", free)
                self.assertLess(self.caught(), 0.5)
                held = self.mold(mesh, open="z")
                self.assertGreater(held["surface_held_percent"], 30)
                self.assertIn("plaster", held["warnings"][0])
                self.assertGreater(self.caught(), 400)

    def test_a_small_ridge_locks_too(self):
        box = trimesh.creation.box
        body = box((60, 60, 40))
        one = joined(body, box((10, 1, 1)).apply_translation((0, 30.2, 5)))
        self.assertNotIn("warnings", self.mold(one, open="z"))          # the split goes through the ridge
        self.assertLess(self.caught(), 0.5)
        two = joined(one, box((10, 1, 1)).apply_translation((0, -30.2, -9)))
        self.assertIn("plaster", self.mold(two, open="z")["warnings"][0])
        self.assertGreater(self.caught(), 0.5)

    def test_the_hole_never_ends_in_the_middle_of_a_ring(self):
        sys.path.insert(0, os.path.dirname(ADAPTER))
        self.addCleanup(sys.path.pop, 0)
        import mold
        ring = manifold3d.CrossSection.circle(20, 48) - manifold3d.CrossSection.circle(15, 48)
        self.assertIsNone(mold._inset(ring, 4))         # 5 wide, so nothing is left of it
        self.assertIsNotNone(mold._inset(ring, 2))
        place = mold._deepest(ring)
        self.assertAlmostEqual(float(np.linalg.norm(place)), 17.5, delta=0.5)

    def test_the_halves_only_fit_one_way(self):
        self.mold(trimesh.creation.box((40, 30, 20)))
        wide, deep, _ = self.listed["mould_size"]
        around = self.upper.rotate((0, 0, 180)).translate((wide, deep, 0))
        self.assertGreater((self.lower ^ around).volume(), 5)

    def test_size_wall_and_hole(self):
        props = self.mold(ball(1), size=50, wall=12, pour=5)
        self.assertEqual(self.listed["casting_size"], [50, 50, 50])
        self.assertEqual(self.listed["mould_size"], [74, 74, 74])
        self.assertAlmostEqual(props["pour_ml"], 65, delta=1)
        plain = self.mold(ball(25), pour=0)
        self.assertAlmostEqual(plain["pour_ml"], ball(25).volume / 1000, places=1)
        narrow = self.mold(trimesh.creation.torus(30, 3))
        self.assertIn("no room for a hole of 8 mm", narrow["warnings"][0])
        tiny = self.mold(trimesh.creation.box((1, 1, 1)))       # most likely in another unit
        self.assertIn("At 1 mm", tiny["warnings"][0])
        self.assertEqual((tiny["pour_ml"], tiny["air_vents"]), (0, 0))

    def test_hollow_and_loose_models(self):
        inside = ball(20)
        inside.invert()
        props = self.mold(trimesh.util.concatenate([ball(30), inside]))
        self.assertIn("solid", props["warnings"][0])
        self.assertAlmostEqual(self.cast.volume() / 1000, props["pour_ml"], delta=0.02)
        self.assertIn("3d.mesh.split-parts", self.mold(trimesh.util.concatenate([ball(10), ball(10, 40, 0, 0)])))

    def test_the_same_model_gives_the_same_file(self):
        self.mold(ball(20))
        first = self.data
        self.mold(ball(20))
        self.assertEqual(self.data, first)

    def test_an_open_model_is_refused(self):
        opened = trimesh.creation.box((40, 30, 20))
        opened.update_faces(np.arange(len(opened.faces)) > 1)
        self.assertIn("3d.mesh.repair", self.mold(opened))


if __name__ == "__main__":
    unittest.main()
