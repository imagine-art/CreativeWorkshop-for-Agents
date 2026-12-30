"""Tests for 3d.format.papercraft: the pattern has to fold back into the model."""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np
import trimesh
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
ADAPTER = os.path.join(SOURCE, "adapter.py")
sys.path.insert(0, SOURCE)
import papercraft  # noqa: E402


def pattern_of(mesh, size=100.0, tab=7.0, paper=(190.0, 277.0), numbers=True):
    points = (mesh.vertices - mesh.bounds[0]) * size / mesh.extents.max()
    model = papercraft.Model(points, np.asarray(mesh.faces), np.ones((len(mesh.faces), 3)))
    return papercraft.Pattern(model, tab, *paper, numbers)


def cells(shapes, step=0.5):
    """How many triangles cover each spot of a fine grid, counting only spots clearly inside."""
    low = complex(shapes.real.min(), shapes.imag.min())
    x = np.arange(0, np.ptp(shapes.real), step)
    y = np.arange(0, np.ptp(shapes.imag), step)
    spots = low + x[None] + 1j * y[:, None]
    count = np.zeros(spots.shape, int)
    for triangle in shapes:
        part = tuple(slice(max(int((side.min() - edge) / step), 0), int((side.max() - edge) / step) + 2)
                     for side, edge in ((triangle.imag, low.imag), (triangle.real, low.real)))
        count[part] += papercraft._inside(spots[part], triangle).min(axis=-1) > 0.01
    return count


class PatternTests(unittest.TestCase):
    def models(self):
        bumpy = trimesh.creation.icosphere(2)
        bumpy.vertices *= 1 + np.random.default_rng(3).normal(0, 0.2, (len(bumpy.vertices), 1))
        return {"box": trimesh.creation.box((1, 2, 3)), "bumpy ball": bumpy,
                "ring": trimesh.creation.torus(3, 1, major_sections=12, minor_sections=6),
                "cone": trimesh.creation.cone(1, 3, sections=16)}

    def test_every_triangle_keeps_its_size_and_faces_up(self):
        for name, mesh in self.models().items():
            with self.subTest(name):
                pattern = pattern_of(mesh)
                corners = pattern.model.corners()
                real = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
                flat = np.abs(np.roll(pattern.flat, -1, axis=1) - pattern.flat)
                np.testing.assert_allclose(flat, real, atol=1e-6)
                a, b, c = pattern.flat.T
                self.assertTrue((((c - a) * np.conj(b - a)).imag > 0).all())

    def test_nothing_in_a_piece_overlaps(self):
        for name, mesh in self.models().items():
            with self.subTest(name):
                for shapes in pattern_of(mesh).outlines:        # faces, tabs and numbers beside the edges
                    self.assertLessEqual(cells(shapes).max(), 1)

    def test_every_edge_is_folded_or_glued_once(self):
        for name, mesh in self.models().items():
            with self.subTest(name):
                pattern = pattern_of(mesh)
                self.assertEqual(pattern.loose, [])
                # A closed model has three edges for every two triangles, and a tree of joins inside each piece.
                self.assertEqual(len(pattern.shared), len(pattern.flat) * 3 // 2)
                joined = len(pattern.shared) - len(pattern.cuts)
                self.assertGreaterEqual(joined, len(pattern.flat) - len(pattern.members))
                self.assertEqual(len(pattern.tabs) + pattern.untabbed, len(pattern.cuts))
                numbers = [text for *_, text, _ in pattern.labels]
                self.assertEqual({text: numbers.count(text) for text in numbers},
                                 {str(i): 2 for i in range(1, len(pattern.cuts) + 1)})

    def test_folds_go_the_right_way(self):
        box = pattern_of(trimesh.creation.box())
        self.assertEqual({kind for *_, kind in box.folds}, {"mountain"})
        # A block with a slot has folds towards the reader inside the slot.
        slot = trimesh.boolean.difference([trimesh.creation.box((3, 3, 3)),
                                           trimesh.creation.box((1, 4, 2), trimesh.transformations.translation_matrix(
                                               (0, 0, 1)))], engine="manifold")
        pattern = pattern_of(slot, 60)
        self.assertEqual({kind for *_, kind in pattern.folds}, {"mountain", "valley"})
        mesh = trimesh.Trimesh(pattern.model.points, pattern.model.faces, process=False)
        convex = dict(zip(map(tuple, mesh.face_adjacency_edges.tolist()), mesh.face_adjacency_convex))
        for face, i, kind in pattern.folds:
            edge = tuple(sorted(int(pattern.model.faces[face, (i + k) % 3]) for k in range(2)))
            self.assertEqual(kind == "mountain", bool(convex[edge]))

    def test_flat_sides_stay_whole(self):
        pattern = pattern_of(trimesh.creation.box(), 60)
        self.assertEqual((len(pattern.members), len(pattern.folds), len(pattern.cuts)), (1, 5, 7))

    def test_a_tab_stays_hidden_behind_the_other_edge(self):
        for name, mesh in self.models().items():
            pattern = pattern_of(mesh)
            other = {(f, i): (g, j) for f, i, g, j in pattern.cuts}
            other.update({value: key for key, value in other.items()})
            for face, i, quad in pattern.tabs:
                with self.subTest(name, face=face):
                    g, j = other[face, i]
                    start, end = pattern.edge(face, i)
                    theirs, ends = pattern.edge(g, j)
                    # Move the tab to where it ends up when both triangles lie side by side.
                    spots = (quad - start) / (end - start) * (theirs - ends) + ends
                    self.assertGreater(papercraft._inside(spots, pattern.flat[g]).min(), -1e-6)

    def test_pages_hold_the_pieces_apart(self):
        pattern = pattern_of(self.models()["bumpy ball"], 200)
        pages = pattern.arrange()
        self.assertGreater(pages, 1)
        for page in range(pages):
            placed = [shapes * turn + move for shapes, (at, turn, move) in zip(pattern.outlines, pattern.places)
                      if at == page]
            self.assertTrue(placed)
            together = np.concatenate(placed)
            self.assertGreaterEqual(min(together.real.min(), together.imag.min()), -1e-6)
            self.assertLessEqual(together.real.max(), 190 + 1e-6)
            self.assertLessEqual(together.imag.max(), 277 + 1e-6)
            self.assertLessEqual(cells(together).max(), 1)

    def test_large_sides_are_split_to_fit_the_paper(self):
        pattern = pattern_of(trimesh.creation.box(), 500)
        self.assertGreater(len(pattern.flat), 12)
        self.assertAlmostEqual(pattern._area(np.arange(len(pattern.flat))), 6 * 500 ** 2, places=2)
        self.assertEqual(pattern.loose, [])     # both sides of every edge were split alike
        self.assertGreaterEqual(pattern.arrange(), 6 * 500 ** 2 / (190 * 277))

    def test_too_large_or_too_small_paper_is_explained(self):
        with self.assertRaisesRegex(ValueError, "smaller"):
            pattern_of(trimesh.creation.box(), 5000).arrange()
        with self.assertRaisesRegex(ValueError, "paper has too little room"):
            pattern_of(trimesh.creation.box(), tab=30, paper=(70, 70))

    def test_open_edges_get_no_tab(self):
        sheet = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
        pattern = pattern_of(sheet)
        self.assertEqual((len(pattern.loose), pattern.tabs, pattern.cuts, pattern.folds), (4, [], [], []))


class PapercraftTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, mesh, name="model.glb"):
        path = os.path.join(self.tmp, name)
        mesh.export(path)
        return path

    def run_adapter(self, path, **settings):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "3d.format.papercraft@1", "settings": settings, "output_dir": out_dir,
            "inputs": {"mesh": {"path": path, "format": path.rsplit(".", 1)[1]}}}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)

    def make(self, path, **settings):
        """The PDF's own bytes, the drawing of each page, and the reported numbers."""
        reply = self.run_adapter(path, **settings)
        self.assertNotIn("error", reply, reply)
        result = reply["result"]["outputs"]["document"]
        with open(result["path"], "rb") as f:
            data = f.read()
        found = re.findall(rb"<< /Filter /FlateDecode /Length (\d+) >>\nstream\n", data)
        pages, at = [], 0
        for length in found:
            at = data.index(b"/Length " + length + b" >>\nstream\n", at) + len(length) + 19
            pages.append(zlib.decompress(data[at:at + int(length)]).decode("ascii"))
        return data, pages, result["props"]

    def test_a_cube_as_pdf(self):
        path = self.save(trimesh.creation.box())
        data, pages, props = self.make(path, size=60)
        self.assertTrue(data.startswith(b"%PDF-1.4") and data.endswith(b"%%EOF\n"))
        self.assertEqual(props, {"pages": 2, "pieces": 1, "triangles": 12, "simplified_from": None, "tabs": 7,
                                 "edges_without_tab": 0, "size_mm": [60.0, 60.0, 60.0]})
        self.assertEqual(len(pages), 2)
        self.assertIn(b"/MediaBox [0 0 595.28 841.89]", data)
        self.assertIn("(1 piece on 1 page. Finished size 60 x 60 x 60 mm.)", pages[0])
        for number in range(1, 8):
            self.assertRegex(pages[1], rf"\({number}\.?\) Tj")
        # The table at the end of the file points at every object.
        start = int(re.search(rb"startxref\n(\d+)", data)[1])
        for number, offset in enumerate(re.findall(rb"(\d{10}) 00000 n", data[start:]), 1):
            self.assertTrue(data[int(offset):].startswith(b"%d 0 obj" % number))
        self.assertEqual(data, self.make(path, size=60)[0])     # the same every time

    def test_settings(self):
        path = self.save(trimesh.creation.box())
        data, pages, props = self.make(path, size=60, paper="letter", tab=0, numbers=False)
        self.assertIn(b"/MediaBox [0 0 612.00 792.00]", data)
        self.assertEqual((props["tabs"], props["edges_without_tab"]), (0, 7))
        self.assertEqual(re.findall(r"\((.*?)\) Tj", pages[1]), ["1 / 1"])
        self.assertIn("tape", pages[0])

    def test_colors(self):
        box = trimesh.creation.box()
        box.visual.vertex_colors = [255, 0, 0, 255]
        path = self.save(box)
        self.assertIn("1.000 0.000 0.000 rg", self.make(path)[1][1])
        self.assertNotIn("1.000 0.000 0.000 rg", self.make(path, colors=False)[1][1])

    def textured(self):
        """A flat square with a picture whose four quarters have different colours."""
        picture = Image.new("RGB", (8, 8), (255, 0, 0))
        picture.paste((0, 0, 255), (4, 0, 8, 4))
        skin = trimesh.visual.TextureVisuals(
            uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]),
            material=trimesh.visual.material.PBRMaterial(baseColorTexture=picture))
        return trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]], visual=skin,
                               process=False)

    def test_the_texture_lands_on_the_right_spot(self):
        data, pages, _ = self.make(self.save(self.textured()), size=100)
        self.assertIn(b"/Subtype /Image /Width 8 /Height 8", data)
        places = re.findall(r"q (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) cm /P Do", pages[1])
        self.assertEqual(len(places), 2)
        # Both triangles show the same picture in the same place, 100 mm wide and not mirrored.
        first, second = np.array(places, float)
        np.testing.assert_allclose(first, second, atol=1e-3)
        a, b, c, d = first[:4]
        self.assertAlmostEqual(np.hypot(a, b), 100, places=2)
        self.assertAlmostEqual(np.hypot(c, d), 100, places=2)
        self.assertAlmostEqual(a * d - b * c, 10000, delta=1)

    def test_the_picture_shows_the_front(self):
        """A red front and a blue back: only the red one is in the picture of the finished model."""
        box = trimesh.creation.box((2, 2, 0.1))
        box.unmerge_vertices()
        box.visual.vertex_colors = np.where(box.vertices[:, 2:] > 0, [[255, 0, 0, 255]], [[0, 0, 255, 255]])
        data = self.make(self.save(box))[0]
        start = data.index(b"/Subtype /Image")
        width, height = map(int, re.search(rb"/Width (\d+) /Height (\d+)", data[start:]).groups())
        length = int(re.search(rb"/Length (\d+)", data[start:])[1])
        at = data.index(b"stream\n", start) + 7
        with Image.open(io.BytesIO(data[at:at + length])) as picture:
            self.assertEqual(picture.size, (width, height))
            red, _, blue = picture.convert("RGB").getpixel((width // 2, height // 2))
        self.assertGreater(red, blue + 100)

    def test_a_detailed_model_is_simplified_and_keeps_its_colours(self):
        ball = trimesh.creation.icosphere(4)
        ball.visual.vertex_colors = np.where(ball.vertices[:, 2:] > 0, [[255, 0, 0, 255]], [[0, 0, 255, 255]])
        _, pages, props = self.make(self.save(ball, "ball.ply"), detail=100, size=80)
        self.assertEqual(props["simplified_from"], 5120)
        self.assertLessEqual(props["triangles"], 100)
        self.assertTrue(all(abs(v - 80) < 4 for v in props["size_mm"]))
        drawing = "".join(pages[1:])
        for color in ("1.000 0.000 0.000 rg", "0.000 0.000 1.000 rg"):
            self.assertIn(color, drawing)

    def test_print_size_uses_the_simplified_mesh(self):
        ball = self.save(trimesh.creation.icosphere(2), "small.stl")
        _, _, props = self.make(ball, detail=20, size=150)
        self.assertEqual(max(props["size_mm"]), 150)

    def test_an_inside_out_model_is_turned(self):
        box = trimesh.creation.box((1, 2, 3))
        right = self.make(self.save(box, "right.stl"))[2]
        box.invert()
        path = self.save(box, "wrong.stl")
        self.assertEqual(self.make(path)[2], right)
        self.assertNotIn("[3 1 0.4 1] 0 d", self.make(path)[1][1])      # a box has no fold towards the reader

    def test_a_model_without_surface_is_refused(self):
        path = os.path.join(self.tmp, "line.obj")
        with open(path, "w", encoding="ascii") as f:
            f.write("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n")
        self.assertIn("surface", self.run_adapter(path)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
