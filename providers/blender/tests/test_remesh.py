"""Rebuilding models with even faces. Every result is read back from its file, without Blender.

    .cw/envs/blender/bin/python -I providers/blender/tests/test_remesh.py
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import adapter  # noqa: E402

SIDES = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])     # left right bottom top back front


def box(low=(0, 0, 0), high=(1, 1, 1), skip=(), cuts=1):
    """The four-sided faces of a box, each cut into cuts x cuts."""
    low, size = np.array(low, float), np.subtract(high, low)
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    faces = []
    for number, side in enumerate(SIDES):
        a, b, _, d = corners[side]
        for i in range(cuts):
            for j in range(cuts):
                if (number, i, j) not in skip and (number,) not in skip:
                    faces.append([low + size * (a + (b - a) * u / cuts + (d - a) * v / cuts) for u, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))])
    return np.array(faces)


def ball(radius=1.0, middle=(0, 0, 0), rows=24, below=2.0):
    """A ball of four-sided faces, or the part of it that lies lower than some share of its radius."""
    down, round_ = np.linspace(0, np.pi, rows + 1), np.linspace(0, 2 * np.pi, 2 * rows + 1)
    round_[-1] = 0
    at = lambda i, j: np.array([np.sin(down[i]) * np.sin(round_[j]), np.cos(down[i]), np.sin(down[i]) * np.cos(round_[j])]) * radius + middle  # noqa: E731
    return np.array([[at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)] for i in range(rows) for j in range(2 * rows) if np.cos(down[i]) < below])


def volume(points, faces):
    total = 0
    for n in range(1, faces.shape[1] - 1):
        a, b, c = points[faces[:, 0]], points[faces[:, n]], points[faces[:, n + 1]]
        total += (a * np.cross(b, c)).sum() / 6
    return total


class RemeshTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="{shot} #1 ")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def obj(self, *parts, name="model.obj"):
        faces = np.concatenate(parts)
        path = os.path.join(self.tmp, name)
        with open(path, "w") as f:
            f.writelines("v {!r} {!r} {!r}\n".format(*point) for point in faces.reshape(-1, 3).tolist())       # no two faces share a corner
            f.writelines(f"f {n + 1} {n + 2} {n + 3} {n + 4}\n" for n in range(0, 4 * len(faces), 4))
        return path

    def run_on(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        made = adapter.remesh_model(path, {"faces": 1000, "layout": "grid", "hole": 0.5, "format": "obj", **settings}, out)
        with open(made["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual({**report, "format": "json"}, made["report"]["props"])
        return made["mesh"]["path"], report

    def bytes(self, path):
        with open(path, "rb") as f:
            return f.read()

    def read(self, path):
        with open(path) as f:
            rows = [line.split() for line in f]
        return (np.array([row[1:] for row in rows if row[0] == "v"], float), np.array([row[1:] for row in rows if row[0] == "f"], int) - 1)

    def rebuild(self, *parts, **settings):
        path, report = self.run_on(self.obj(*parts), **settings)
        points, faces = self.read(path)
        self.assertEqual(report["faces"], len(faces))
        self.assertEqual(report["corners"], len(points))
        self.sound(points, faces)
        return points, faces, report

    def sound(self, points, faces):
        """Closed, facing outwards, and without corners that nothing uses."""
        edges = np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2)
        self.assertEqual(sorted(map(tuple, edges.tolist())), sorted(map(tuple, edges[:, ::-1].tolist())))
        self.assertEqual(len(np.unique(edges, axis=0)), len(edges))
        self.assertEqual(len(np.unique(faces)), len(points))
        self.assertGreater(volume(points, faces), 0)

    def refuses(self, code, *parts, **settings):
        path = self.obj(*parts) if len(parts) != 1 or not isinstance(parts[0], str) else parts[0]
        out = tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaises(adapter.Stop) as caught:
            adapter.remesh_model(path, {"faces": 1000, "layout": "grid", "hole": 0.5, "format": "obj", **settings}, out)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(os.listdir(out), [])

    def test_only_four_sided_faces_about_as_many_as_asked(self):
        for layout in ("flow", "grid"):
            for count in (300, 4000):
                with self.subTest(layout=layout, count=count):
                    points, faces, report = self.rebuild(ball(), layout=layout, faces=count)
                    self.assertEqual(faces.shape[1], 4)
                    self.assertAlmostEqual(len(faces) / count, 1, delta=0.15)
                    self.assertAlmostEqual(volume(points, faces), 4 / 3 * np.pi, delta=0.05 + 60 / count)

    def test_the_faces_are_even(self):
        points, faces, report = self.rebuild(ball(), layout="flow", faces=2000)
        sides = np.linalg.norm(points[faces] - points[np.roll(faces, -1, 1)], axis=2)
        self.assertLess(sides.std() / sides.mean(), 0.25)
        self.assertAlmostEqual(report["average_side"], sides.mean(), delta=0.01 * sides.mean())

    def test_a_box_keeps_its_edges_and_corners(self):
        points, faces, report = self.rebuild(box(), layout="flow", faces=2000)
        self.assertLess(report["largest_gap"], 0.005)
        for corner in box().reshape(-1, 3):
            self.assertLess(np.linalg.norm(points - corner, axis=1).min(), 0.005)

    def test_size_and_place_stay_for_tiny_huge_and_far_away_models(self):
        for size, place in ((1, (0, 0, 0)), (1e-5, (0, 0, 0)), (1e6, (0, 0, 0)), (1, (3000, -2000, 500))):
            with self.subTest(size=size, place=place):
                points, faces, report = self.rebuild(box() * (1, 2, 3) * size + place)
                self.assertLess(np.abs(points.min(0) - place).max(), 0.01 * size)
                self.assertLess(np.abs(points.max(0) - place - np.array((1, 2, 3)) * size).max(), 0.01 * size)
                self.assertAlmostEqual(volume(points - place, faces) / size ** 3, 6, delta=0.05)

    def test_overlapping_parts_become_one_surface(self):
        points, faces, _ = self.rebuild(box(), box((0.5, 0.25, 0.25), (1.5, 0.75, 0.75)), faces=4000)
        self.assertAlmostEqual(volume(points, faces), 1.125, delta=0.02)
        inside = (np.abs(points - (0.75, 0.5, 0.5)) < (0.2, 0.2, 0.2)).all(1)
        self.assertFalse(inside.any())

    def test_parts_that_stand_apart_stay_apart(self):
        points, faces, _ = self.rebuild(box(), box((3, 0, 0), (3.2, 0.2, 0.2)), layout="flow")
        self.assertAlmostEqual(points[:, 0].max(), 3.2, delta=0.03)
        self.assertFalse(((points[:, 0] > 1.1) & (points[:, 0] < 2.9)).any())
        self.assertAlmostEqual(volume(points, faces), 1.008, delta=0.02)

    def test_what_is_hidden_inside_is_left_out_and_not_counted_as_a_gap(self):
        points, _, report = self.rebuild(ball(), ball(0.5), faces=4000)
        self.assertGreater(np.linalg.norm(points, axis=1).min(), 0.9)
        self.assertLess(report["largest_gap"], 0.05)

    def test_a_missing_face_is_closed_and_the_inside_stays_full(self):
        """Blender alone makes a skin without any inside of it."""
        for layout in ("flow", "grid"):
            with self.subTest(layout):
                points, faces, report = self.rebuild(box(skip={(3, 3, 3)}, cuts=8), layout=layout)
                self.assertAlmostEqual(volume(points, faces), 1, delta=0.03)
                self.assertEqual((report["holes_closed"], report["widest_hole"]), (1, 0.125))

    def test_holes_of_any_outline(self):
        # an L, two holes that touch at a corner, and a missing corner that does not lie in one plane
        for skip, holes in (({(3, 2, 2), (3, 3, 2), (3, 3, 3)}, 1), ({(3, 2, 2), (3, 3, 3)}, 1), ({(3, 2, 2), (0, 5, 5)}, 2)):
            with self.subTest(skip):
                points, faces, report = self.rebuild(box(skip=skip, cuts=8), faces=3000)
                self.assertAlmostEqual(volume(points, faces), 1, delta=0.03)
                self.assertEqual(report["holes_closed"], holes)

    def test_a_long_thin_crack_is_no_wide_opening(self):
        """The top is two halves that do not quite meet, and the walls have no corner where they end."""
        for gap in (0.0005, 0.004, 0.02):
            with self.subTest(gap):
                halves = box((0, 0, 0), (1, 1, 0.5 - gap / 2))[3:4], box((0, 0, 0.5 + gap / 2), (1, 1, 1))[3:4]
                points, faces, report = self.rebuild(box(skip={(3,)}), *halves, hole=0.3)
                self.assertAlmostEqual(volume(points, faces), 1, delta=0.03)

    def test_a_rim_with_hundreds_of_corners(self):
        """Such a rim is closed in another way."""
        for wave in (0, 0.05):       # in one plane, and up and down
            with self.subTest(wave):
                bowl = ball(rows=100, below=0.05)
                bowl[..., 1] += wave * np.sin(8 * np.arctan2(bowl[..., 0], bowl[..., 2]))
                points, faces, report = self.rebuild(bowl, hole=1)
                self.assertEqual(report["holes_closed"], 1)
                self.assertAlmostEqual(volume(points, faces), 2 / 3 * np.pi, delta=0.25)

    def test_a_wide_opening_stops_unless_it_is_allowed(self):
        bowl = ball(below=0.05)
        self.refuses("model.wide-open", bowl)
        self.refuses("model.wide-open", bowl, layout="flow")
        points, faces, report = self.rebuild(bowl, hole=1)
        self.assertAlmostEqual(volume(points, faces), 2 / 3 * np.pi, delta=0.25)
        self.assertEqual(report["holes_closed"], 1)

    def test_a_wide_opening_that_another_part_shuts_needs_no_lid(self):
        """As a head that stands with its open neck in a collar."""
        for layout in ("flow", "grid"):
            with self.subTest(layout):
                points, faces, report = self.rebuild(ball(below=0.05), box((-1.2, -0.1, -1.2), (1.2, 0.3, 1.2)), layout=layout, faces=3000)
                self.assertEqual((report["holes_closed"], report["widest_hole"]), (0, 0))
                self.assertAlmostEqual(volume(points, faces), 2.4 * 2.4 * 0.4 + 2 / 3 * np.pi - 0.1 * np.pi, delta=0.1)

    def test_sheets_are_refused(self):
        self.refuses("model.wide-open", box(high=(1, 1, 1), skip={(0,), (1,), (2,), (4,), (5,)}, cuts=4))
        self.refuses("model.flat", box(skip={(0,), (1,), (2,), (4,), (5,)}, cuts=4), hole=2)

    def test_faces_that_look_inwards_and_double_faces_do_no_harm(self):
        for faces in (box()[:, ::-1], np.concatenate([box(), box()[:, ::-1]]), np.concatenate([box()[:3], box()[3:, ::-1]])):
            points, faces, report = self.rebuild(faces)
            self.assertAlmostEqual(volume(points, faces), 1, delta=0.02)
            self.assertEqual(report["holes_closed"], 0)

    def test_the_report_tells_how_far_the_surface_moved(self):
        coarse = self.rebuild(box(), box((1, 0.45, 0.45), (3, 0.55, 0.55)), layout="flow", faces=100)[2]
        fine = self.rebuild(box(), box((1, 0.45, 0.45), (3, 0.55, 0.55)), layout="flow", faces=6000)[2]
        self.assertGreater(coarse["largest_gap"], 2 * fine["largest_gap"])
        self.assertAlmostEqual(fine["largest_gap_share"], fine["largest_gap"] / 3, delta=1e-4)

    def test_the_same_request_gives_the_same_files(self):
        path = self.obj(ball(), box())
        for layout in ("flow", "grid"):
            first, second = (self.bytes(self.run_on(path, layout=layout)[0]) for _ in range(2))
            self.assertTrue(first == second, layout)

    def test_every_kind_of_file_stands_upright(self):
        """OBJ and GLB have y up, STL and PLY z. The box is 1 wide, 3 high and 2 deep."""
        source = self.obj(box() * (1, 3, 2) + (5, 0, 0))
        ply, _ = self.run_on(source, format="ply")
        head, _, body = self.bytes(ply).partition(b"end_header\n")
        corners, count = (int(line.split()[-1]) for line in head.splitlines() if line.startswith(b"element"))
        points = np.frombuffer(body, "<f4", 3 * corners).reshape(-1, 3).astype(float)
        rows = np.frombuffer(body, [("n", "u1"), ("i", "<i4", 4)], count, 12 * corners)
        self.assertEqual(set(rows["n"]), {4})
        self.sound(points, rows["i"].copy())
        self.assertLess(np.abs(points.min(0) - (5, -2, 0)).max() + np.abs(points.max(0) - (6, 0, 3)).max(), 0.01)

        stl, _ = self.run_on(ply, format="stl")
        data = self.bytes(stl)
        rows = np.frombuffer(data, [("n", "<f4", 3), ("p", "<f4", (3, 3)), ("_", "<u2")], int.from_bytes(data[80:84], "little"), 84)
        self.assertEqual(len(data), 84 + 50 * len(rows))
        across = np.cross(rows["p"][:, 1] - rows["p"][:, 0], rows["p"][:, 2] - rows["p"][:, 0])
        self.assertGreater((across * rows["n"]).sum(1).min(), 0)
        self.assertLess(np.abs(rows["p"].min((0, 1)) - (5, -2, 0)).max() + np.abs(rows["p"].max((0, 1)) - (6, 0, 3)).max(), 0.02)

        points, faces = self.read(self.run_on(stl)[0])
        self.sound(points, faces)
        self.assertLess(np.abs(points.min(0) - (5, 0, 0)).max() + np.abs(points.max(0) - (6, 3, 2)).max(), 0.03)

    def test_glb_is_sound_and_can_be_opened_again(self):
        glb, _ = self.run_on(self.obj(box() * (1, 3, 2) + (5, 0, 0)), format="glb")
        data = self.bytes(glb)
        self.assertEqual(struct.unpack("<4sII", data[:12]), (b"glTF", 2, len(data)))
        length = struct.unpack("<I", data[12:16])[0]
        info, body = json.loads(data[20:20 + length]), data[28 + length:]
        triangles, points, normals = (np.frombuffer(body, kind, view["byteLength"] // 4, view["byteOffset"]).reshape(-1, 3)
                                      for kind, view in zip(("<u4", "<f4", "<f4"), info["bufferViews"]))
        self.sound(points.astype(float), triangles.astype(int))
        self.assertEqual(info["accessors"][1]["min"], points.min(0).tolist())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
        self.assertGreater((normals * points).sum(1).min(), 0)
        points, faces = self.read(self.run_on(glb)[0])
        self.assertLess(np.abs(points.min(0) - (5, 0, 0)).max() + np.abs(points.max(0) - (6, 3, 2)).max(), 0.02)

    def test_parts_of_a_gltf_are_taken_where_they_stand(self):
        """The same box three times: moved, made larger and mirrored."""
        import base64
        faces = box()
        points = faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3).astype("<f4")
        path = os.path.join(self.tmp, "model.gltf")
        with open(path, "w") as f:
            json.dump({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1, 2]}],
                       "nodes": [{"mesh": 0}, {"mesh": 0, "translation": [2, 0, 0], "scale": [2, 1, 1]}, {"mesh": 0, "scale": [-1, 1, 1], "translation": [-1, 0, 0]}],
                       "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                       "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(points), "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 1]}],
                       "bufferViews": [{"buffer": 0, "byteLength": points.nbytes}],
                       "buffers": [{"byteLength": points.nbytes, "uri": "data:application/octet-stream;base64," + base64.b64encode(points.tobytes()).decode()}]}, f)
        points, faces = self.read(self.run_on(path, faces=3000)[0])
        self.sound(points, faces)
        self.assertAlmostEqual(volume(points, faces), 4, delta=0.06)
        self.assertLess(np.abs(points.min(0) - (-2, 0, 0)).max() + np.abs(points.max(0) - (4, 1, 1)).max(), 0.05)

    def test_damaged_and_empty_models_are_refused(self):
        for text, code in (("v 0 0 0\nv 1 0 0\nl 1 2\n", "model.nothing-to-draw"), ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n", "model.unreadable")):
            path = os.path.join(self.tmp, "broken.obj")
            with open(path, "w") as f:
                f.write(text)
            self.refuses(code, path)


if __name__ == "__main__":
    unittest.main()
