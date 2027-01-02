"""Provider tests for 3D printing, run inside the tool's own environment.

    .cw/envs/kirimoto/bin/python -I providers/kirimoto/tests/test_adapter.py
"""
import base64
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
ENV = os.path.join(ROOT, ".cw", "envs", "kirimoto")
os.environ.setdefault("CW_FILES_DIR", os.path.join(ENV, "files"))
os.environ.setdefault("CW_SOURCE_DIR", os.path.join(ENV, "source"))
sys.path.insert(0, os.path.dirname(ADAPTER))
import numpy as np  # noqa: E402
from manifold3d import Manifold  # noqa: E402

import model  # noqa: E402
import slicing  # noqa: E402
from stop import Stop  # noqa: E402

ROUND = math.pi * (1.75 / 2) ** 2


def box(*size, place=(0, 0, 0)):
    return Manifold.cube(size, True).translate(place)


def triangles(*shapes):
    """The corners of each triangle. Shapes stay separate parts, as in a file."""
    meshes = [shape.to_mesh() for shape in shapes]
    return np.concatenate([mesh.vert_properties[:, :3][mesh.tri_verts] for mesh in meshes]).astype(float)


def save(path, corners):
    """An STL or OBJ file, as text."""
    with open(path, "w", encoding="utf-8") as f:
        if path.endswith(".obj"):
            f.writelines(f"v {x} {y} {z}\n" for x, y, z in corners.reshape(-1, 3).tolist())
            f.writelines(f"f {n} {n + 1} {n + 2}\n" for n in range(1, 3 * len(corners), 3))
        else:
            f.write("solid part\n")
            for three in corners.tolist():
                f.write("facet normal 0 0 0\nouter loop\n")
                f.writelines(f"vertex {x} {y} {z}\n" for x, y, z in three)
                f.write("endloop\nendfacet\n")
            f.write("endsolid part\n")


def lines(path):
    """Every printed line as kind, height, from, to and plastic in cubic millimetres."""
    x = y = z = 0.0
    kind = None
    found = []
    with open(path, encoding="utf-8") as f:
        for row in f:
            if row.startswith(";TYPE:"):
                kind = row[6:].strip()
            if not re.match(r"G[01] ", row):
                continue
            word = {k: float(v) for k, v in re.findall(r"([XYZE])(-?[\d.]+)", row.split(";")[0])}
            to = word.get("X", x), word.get("Y", y)
            z = word.get("Z", z)
            if word.get("E", 0) > 0 and to != (x, y):
                found.append((kind, round(z, 3), (x, y), to, word["E"] * ROUND))
            x, y = to
    return found


class SliceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def slice(self, shape, name="model.stl", **settings):
        path = os.path.join(self.folder, name)
        save(path, shape if isinstance(shape, np.ndarray) else triangles(shape))
        made = slicing.write(path, settings, self.folder)["toolpath"]
        return lines(made["path"]), made["props"], made["path"]

    def stops(self, code, shape, **settings):
        with self.assertRaises(Stop) as caught:
            self.slice(shape, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return caught.exception

    def plastic(self, found, *kinds):
        return sum(line[4] for line in found if line[0] in kinds)

    def test_a_solid_block_gets_its_own_volume_of_plastic(self):
        found, props, _ = self.slice(box(20, 20, 10), infill=100)
        self.assertAlmostEqual(self.plastic(found, "WALL-OUTER", "SKIN", "FILL") / 4000, 1, delta=0.05)
        self.assertEqual(props["layers"], 50)
        for _, _, (ax, ay), (bx, by), plastic in found:
            length = math.hypot(bx - ax, by - ay)
            if length > 2:
                self.assertAlmostEqual(plastic / length, 0.4 * 0.2, delta=0.002)

    def test_walls_stay_inside_the_model_and_in_the_middle_of_the_bed(self):
        found, _, _ = self.slice(box(20, 30, 4), bed_width=100, bed_depth=200)
        points = [p for line in found if line[0] == "WALL-OUTER" for p in line[2:4]]
        for axis, middle, size in ((0, 50, 20), (1, 100, 30)):
            self.assertAlmostEqual(min(p[axis] for p in points), middle - size / 2 + 0.2, delta=0.02)
            self.assertAlmostEqual(max(p[axis] for p in points), middle + size / 2 - 0.2, delta=0.02)
        found, _, _ = self.slice(box(20, 30, 4), center="middle")
        points = [p for line in found if line[0] == "WALL-OUTER" for p in line[2:4]]
        self.assertAlmostEqual(min(p[0] for p in points), -9.8, delta=0.02)

    def test_infill_fills_the_share_that_was_asked_for(self):
        for pattern in slicing.PATTERNS:
            for percent in (15, 60):
                with self.subTest(pattern=pattern, percent=percent):
                    found, _, _ = self.slice(box(60, 60, 5), pattern=pattern, infill=percent, walls=2)
                    fill = [line for line in found if line[0] == "FILL"]
                    room = (60 - 4 * 0.4) ** 2 * 0.2 * len({line[1] for line in fill})
                    self.assertAlmostEqual(self.plastic(fill, "FILL") / room * 100 / percent, 1, delta=0.05)

    def test_supports_only_under_what_hangs(self):
        tee = box(10, 10, 20) + box(40, 10, 5, place=(0, 0, 12))
        found, props, _ = self.slice(tee)
        self.assertTrue(props["supports"])
        under = [line for line in found if line[0] == "SUPPORT"]
        self.assertTrue(under)
        self.assertLess(max(line[1] for line in under), 19.6)
        found, props, _ = self.slice(tee, supports="none")
        self.assertFalse(props["supports"] or [line for line in found if line[0] == "SUPPORT"])
        self.assertIn("hang in the air", props["warnings"][0])
        self.assertFalse(self.slice(box(20, 20, 4))[1]["supports"])

    def test_overhang_is_the_angle_from_upright(self):
        cone = Manifold.cylinder(10, 2, 12, 64)         # leans out 45 degrees
        self.assertTrue(self.slice(cone, overhang=40)[1]["supports"])
        self.assertFalse(self.slice(cone, overhang=50)[1]["supports"])

    def test_the_same_print_however_many_threads(self):
        shape, seen = Manifold.sphere(10, 32), set()
        run = subprocess.run
        for threads in (1, 3):
            def fewer(command, **options):
                with open(command[-1], encoding="utf-8") as f:
                    job = json.load(f)
                with open(command[-1], "w", encoding="utf-8") as f:
                    json.dump({**job, "threads": threads}, f)
                return run(command, **options)
            slicing.subprocess.run = fewer
            try:
                with open(self.slice(shape)[2], "rb") as f:
                    seen.add(f.read())
            finally:
                slicing.subprocess.run = run
        self.assertEqual(len(seen), 1)

    def test_up_and_height(self):
        shape = box(10, 20, 30)
        self.assertEqual(self.slice(shape)[1]["size_mm"], [10, 20, 30])
        self.assertEqual(self.slice(shape, "model.obj")[1]["size_mm"], [30, 10, 20])
        self.assertEqual(self.slice(shape, up="x", height=5)[1]["size_mm"], [10, 15, 5])

    def test_parts_that_overlap_print_as_one(self):
        together = triangles(box(20, 20, 6), box(8, 8, 6))
        found, _, _ = self.slice(together)
        alone, _, _ = self.slice(box(20, 20, 6))
        self.assertAlmostEqual(self.plastic(found, "WALL-OUTER"), self.plastic(alone, "WALL-OUTER"), delta=1)

    def test_a_hollow_stays_hollow(self):
        inner = triangles(box(12, 12, 12))[:, ::-1]
        found, _, _ = self.slice(np.concatenate([triangles(box(20, 20, 20)), inner]), supports="none")
        middle = [line for line in found if line[0] in ("FILL", "SKIN", "WALL-OUTER") and 6 < line[1] < 14]
        self.assertTrue(middle)
        for _, _, a, b, _ in middle:
            self.assertGreater(max(abs((a[0] + b[0]) / 2 - 110), abs((a[1] + b[1]) / 2 - 110)), 6)

    def test_what_is_too_thin_is_said(self):
        self.stops("mesh.too-thin", box(20, 0.05, 20))
        self.stops("mesh.too-thin", box(0.1, 0.1, 0.1))
        _, props, _ = self.slice(triangles(box(20, 20, 5), box(0.05, 20, 5, place=(30, 0, 0))))
        self.assertTrue(any("thinner than the nozzle" in text for text in props["warnings"]))

    def test_what_does_not_fit_is_said(self):
        self.assertIn("with a height of", self.stops("mesh.too-large", box(300, 20, 20)).fix)
        self.stops("mesh.no-edge", box(215, 20, 2), hold="brim")
        self.assertIn("no room for a skirt", self.slice(box(216, 10, 1))[1]["warnings"][0])
        self.stops("settings.layer-height", box(20, 20, 2), layer_height=0.35)

    def test_start_and_end_codes_are_text_and_never_run(self):
        _, _, path = self.slice(box(10, 10, 2), material="petg", start_code="START BED={bed} EXTRUDER={nozzle} | M117 {1+1}", end_code="END_PRINT")
        with open(path, encoding="utf-8") as f:
            rows = [row for row in f.read().splitlines() if not row.startswith(";")]
        self.assertEqual(rows[:2], ["START BED=80 EXTRUDER=235", "M117 {1+1}"])
        self.assertEqual(rows[-1], "END_PRINT")
        self.assertNotIn("G28", "\n".join(rows))

    def test_the_printer_heats_up_first_and_cools_down_last(self):
        _, props, path = self.slice(box(10, 10, 2), nozzle_temperature=199, bed_temperature=0)
        self.assertEqual((props["nozzle_temperature"], props["bed_temperature"]), (199, 0))
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertLess(text.index("M109 S199"), text.index(" E"))
        self.assertNotIn("M190", text)
        self.assertLess(text.rindex("X"), text.index("M104 S0"))

    def test_each_hold(self):
        for hold in ("skirt", "brim", "raft", "none"):
            with self.subTest(hold=hold):
                found, _, _ = self.slice(box(20, 20, 2), hold=hold)
                wide = defaultdict(float)
                for _, z, a, b, _ in found:
                    wide[z] = max(wide[z], abs(a[0] - 110), abs(b[0] - 110))
                around = wide[min(wide)]
                self.assertTrue(around < 10 if hold == "none" else 12 < around < 20, around)

    def test_protocol(self):
        path = os.path.join(self.folder, "flat.obj")
        with open(path, "w", encoding="utf-8") as f:
            f.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        asks = [{"jsonrpc": "2.0", "id": 1, "method": "describe"},
                {"jsonrpc": "2.0", "id": 2, "method": "invoke", "params": {
                    "capability": "3d.print.slice@1", "inputs": {"mesh": {"path": path}}, "settings": {}, "output_dir": self.folder}}]
        done = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(map(json.dumps, asks)), capture_output=True, text=True, check=True)
        first, second = map(json.loads, done.stdout.splitlines())
        self.assertEqual(first["result"]["bindings"], ["3d.print.slice@1"])
        self.assertEqual(second["error"]["data"]["code"], "mesh.flat")


class ReadTests(unittest.TestCase):
    def read(self, corners, **options):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.stl")
            save(path, corners)
            return model.read(path, options.get("up", "auto"), options.get("height", 0))

    def test_parts_that_are_inside_out_are_turned(self):
        good = triangles(box(10, 10, 10))
        mixed = good.copy()
        mixed[::3] = mixed[::3, ::-1]
        beside = np.concatenate([good, triangles(box(10, 10, 10, place=(20, 0, 0)))[:, ::-1]])
        for name, corners, volume in (("all", good[:, ::-1], 1000), ("some", mixed, 1000), ("one part", beside, 2000)):
            with self.subTest(name):
                shape, notes = self.read(corners)
                self.assertAlmostEqual(shape.volume, volume, places=1)
                self.assertFalse(notes)

    def test_hollows_and_overlaps(self):
        big, small = triangles(box(20, 20, 20)), triangles(box(12, 12, 12))
        self.assertAlmostEqual(self.read(np.concatenate([big, small[:, ::-1]]))[0].volume, 8000 - 1728, places=0)
        self.assertAlmostEqual(self.read(np.concatenate([big, small]))[0].volume, 8000, places=0)

    def test_a_lost_triangle_is_put_back_and_a_large_gap_is_said(self):
        corners = triangles(box(10, 10, 10))
        shape, notes = self.read(corners[1:])
        self.assertAlmostEqual(shape.volume, 1000, places=1)
        self.assertFalse(notes)
        ball = triangles(Manifold.sphere(10, 32))
        _, notes = self.read(ball[ball[:, :, 2].mean(1) < 5])
        self.assertIn("has gaps", notes[0])

    def test_mirrored_copies_in_a_scene(self):
        corners = triangles(box(10, 10, 10)).astype("<f4")
        points = corners.reshape(-1, 3)
        scene = {
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"mesh": 0}, {"mesh": 0, "scale": [-2, 1, 1], "translation": [50, 0, 0]}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(points), "type": "VEC3",
                           "min": points.min(0).tolist(), "max": points.max(0).tolist()}],
            "bufferViews": [{"buffer": 0, "byteLength": corners.nbytes}],
            "buffers": [{"byteLength": corners.nbytes, "uri": "data:application/octet-stream;base64," + base64.b64encode(corners.tobytes()).decode()}],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "scene.gltf")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(scene, f)
            shape, _ = model.read(path, "z", 0)
        self.assertAlmostEqual(shape.volume, 3000, places=1)
        self.assertAlmostEqual(shape.size[0], 65, places=3)


if __name__ == "__main__":
    unittest.main()
