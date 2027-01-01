"""Provider tests for the Manifold adapter, run inside its own isolated environment.

    .cw/envs/manifold/bin/python -I providers/manifold/tests/test_adapter.py
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from manifold3d import Manifold, Mesh

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
MARK = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")
CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"


class Model:
    """A mesh file read back the way a slicer does: corners at the same place are one corner."""

    def __init__(self, corners, faces):
        self.corners, index = np.unique(np.asarray(corners, dtype=np.float32), axis=0, return_inverse=True)
        self.faces = index.ravel()[np.asarray(faces)]
        a, b, c = self.corners[self.faces].astype(float).transpose(1, 0, 2)
        wedges = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
        self.volume = float(wedges.sum())
        self.center = (wedges[:, None] * (a + b + c) / 4).sum(axis=0) / self.volume
        self.bounds = np.array([self.corners.min(axis=0), self.corners.max(axis=0)])

    def closed(self):
        """Every edge belongs to exactly two faces, which run along it in opposite directions."""
        edges = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        one_way = {tuple(edge) for edge in edges.tolist()}
        return self.volume > 0 and len(one_way) == len(edges) and all((b, a) in one_way for a, b in one_way)

    def pieces(self):
        body = Manifold(Mesh(self.corners, self.faces.astype(np.uint32)))
        return len(body.decompose())


def read_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    count = struct.unpack("<I", data[80:84])[0]
    records = np.frombuffer(data[84:], dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("unused", "<u2")])
    assert len(records) == count
    return Model(records["corners"].reshape(-1, 3), np.arange(3 * count).reshape(-1, 3))


def read_glb(path, *, millimetres=True):
    """[(material, model)]"""
    with open(path, "rb") as f:
        data = f.read()
    magic, version, size, length, kind = struct.unpack("<4sIII4s", data[:20])
    assert (magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON")
    tree, blob = json.loads(data[20:20 + length]), data[28 + length:]
    found = []
    for mesh in tree["meshes"]:
        part, = mesh["primitives"]
        arrays = []
        for accessor in (tree["accessors"][part["attributes"]["POSITION"]], tree["accessors"][part["indices"]]):
            view = tree["bufferViews"][accessor["bufferView"]]
            raw = blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
            arrays.append(np.frombuffer(raw, "<f4" if accessor["type"] == "VEC3" else "<u4").reshape(-1, 3))
        # Convert glTF metres to the millimetres used in print settings.
        found.append((tree["materials"][part["material"]], Model(arrays[0].astype(float) * (1000 if millimetres else 1), arrays[1])))
    return found


class AdapterCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8").stdout
        return [json.loads(line) for line in out.splitlines()]


class ManifoldTests(AdapterCase):
    def ask(self, drawing, box="0 0 100 100", **settings):
        """drawing is the inside of an SVG, or the path of a whole one."""
        path = drawing
        if not os.path.isabs(drawing):
            path = os.path.join(self.tmp, "drawing.svg")
            width, height = box.split()[2:]
            with open(path, "w", encoding="utf-8") as f:
                f.write(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                        f'width="{width}" height="{height}" viewBox="{box}">{drawing}</svg>')
        return self.call({"method": "invoke", "params": {
            "capability": "vector.convert.mesh", "settings": settings,
            "inputs": {"vector": {"path": path, "format": "svg"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def make(self, drawing, **settings):
        reply = self.ask(drawing, **settings)
        self.assertIn("result", reply, reply)
        return reply["result"]["outputs"]["mesh"]

    def solid(self, drawing, **settings):
        """The printed model, read back the way a slicer reads it."""
        out = self.make(drawing, format="stl", **settings)
        mesh = read_stl(out["path"])
        self.assertTrue(mesh.closed(), "the model is not closed")
        return mesh

    def colors(self, drawing, **settings):
        """{colour: mesh} of a GLB, with the colours turned back into screen values."""
        out = self.make(drawing, format="glb", **settings)
        found = {}
        for material, mesh in read_glb(out["path"]):
            self.assertTrue(mesh.closed(), material["name"])
            light = np.array(material["pbrMetallicRoughness"]["baseColorFactor"][:3])
            screen = np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)
            found["#" + "".join(f"{round(v * 255):02x}" for v in screen)] = mesh
        self.assertEqual(sorted(found), sorted(out["props"]["colors"]))
        return found

    def top(self, mesh):
        return round(float(mesh.bounds[1][2]), 3)

    # sizes

    def test_the_model_has_the_asked_size_and_the_volume_of_the_drawing(self):
        mesh = self.solid('<rect x="10" y="20" width="50" height="25"/>', size=80, depth=3)
        np.testing.assert_allclose(mesh.bounds, [[-40, -20, 0], [40, 20, 3]], atol=1e-4)
        self.assertAlmostEqual(mesh.volume, 80 * 40 * 3, delta=0.5)

    def test_glb_positions_are_in_metres(self):
        out = self.make('<rect width="100" height="50"/>', format="glb", size=100, depth=3)
        (_, model), = read_glb(out["path"], millimetres=False)
        np.testing.assert_allclose(np.ptp(model.bounds, axis=0), [0.1, 0.05, 0.003], atol=1e-7)

    def test_curves_are_smooth_at_any_drawing_scale(self):
        for unit in (0.01, 1, 1000):
            box = f"0 0 {100 * unit:g} {100 * unit:g}"
            mesh = self.solid(f'<circle cx="{50 * unit:g}" cy="{50 * unit:g}" r="{40 * unit:g}"/>', box=box, depth=2)
            self.assertAlmostEqual(mesh.volume, math.pi * 50 ** 2 * 2, delta=15)

    def test_small_artwork_on_a_large_page_is_as_smooth(self):
        mesh = self.solid('<circle cx="50" cy="50" r="0.2"/>', depth=2)
        self.assertAlmostEqual(mesh.volume, math.pi * 50 ** 2 * 2, delta=15)

    def test_the_picture_is_neither_mirrored_nor_upside_down(self):
        mesh = self.solid('<path d="M0 0H100V20H20V100H0Z"/>', depth=2)     # heavy at the top and on the left
        self.assertLess(mesh.center[0], -5)
        self.assertGreater(mesh.center[1], 5)

    # what an SVG can hold

    def test_holes_follow_the_fill_rule(self):
        square = "M0 0H100V100H0Z M25 25H75V75H25Z"          # both run clockwise
        self.assertAlmostEqual(self.solid(f'<path d="{square}"/>', depth=1).volume, 10000, delta=2)
        self.assertAlmostEqual(self.solid(f'<path fill-rule="evenodd" d="{square}"/>', depth=1).volume, 7500, delta=5)

    def test_strokes_become_solid_with_their_caps_dashes_and_stretch(self):
        line = '<path d="M10 50H90" stroke="#000" stroke-width="10" {}/>'
        self.assertAlmostEqual(self.solid(line.format(""), size=80, depth=1).volume, 800, delta=1)
        self.assertAlmostEqual(self.solid(line.format('stroke-linecap="round"'), size=90, depth=1).volume,
                               800 + math.pi * 25, delta=1)
        self.assertAlmostEqual(self.solid(line.format('stroke-dasharray="20 10"'), size=80, depth=1).volume, 600, delta=1)
        self.assertAlmostEqual(self.solid('<g transform="scale(1 2)"><path d="M10 25H90" stroke="#000" '
                                          'stroke-width="10"/></g>', size=80, depth=1).volume, 1600, delta=1)

    def test_clips_and_masks_cut_the_shape(self):
        clip = ('<clipPath id="c"><rect width="50" height="100"/></clipPath>'
                '<g clip-path="url(#c)"><rect width="100" height="100"/></g>')
        self.assertAlmostEqual(self.solid(clip, size=100, depth=1).volume, 5000, delta=2)
        mask = ('<mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="100" height="100">'
                '<rect width="100" height="100" fill="#fff"/><rect x="25" y="25" width="50" height="50"/></mask>'
                '<rect width="100" height="100" mask="url(#m)"/>')
        self.assertAlmostEqual(self.solid(mask, depth=1).volume, 7500, delta=5)

    def test_styles_symbols_and_shapes_outside_the_page(self):
        drawing = ('<style>.a{fill:#ff0000}</style><symbol id="s"><rect width="50" height="50"/></symbol>'
                   '<use xlink:href="#s" class="a"/><rect class="a" x="50" y="50" width="500" height="500"/>'
                   '<rect width="100" height="100" display="none"/><rect width="100" height="100" fill="none"/>')
        self.assertAlmostEqual(self.colors(drawing, depth=1)["#ff0000"].volume, 5000, delta=10)

    def test_a_highlight_tints_what_is_under_it_and_a_shadow_alone_is_left_out(self):
        drawing = ('<rect width="50" height="100" fill="#000000"/>'
                   '<rect y="50" width="100" height="50" fill="#ffffff" opacity="0.2"/>')
        parts = self.colors(drawing, depth=2)
        self.assertEqual(sorted(parts), ["#000000", "#333333"])
        self.assertEqual({self.top(mesh) for mesh in parts.values()}, {2.0})

    def test_what_cannot_be_kept_is_named(self):
        drawing = ('<linearGradient id="g"><stop stop-color="#ff0000"/><stop offset="1" stop-color="#0000ff"/>'
                   '</linearGradient><filter id="f"><feGaussianBlur stdDeviation="2"/></filter>'
                   '<rect width="100" height="100" fill="url(#g)" filter="url(#f)"/>')
        out = self.make(drawing)
        self.assertIn(out["props"]["colors"][0], ("#800080", "#7f007f", "#7f0080", "#80007f"))
        self.assertEqual(len(out["props"]["warnings"]), 2)

    def test_lettering_without_its_font_is_refused(self):
        error = self.ask('<text x="5" y="50" font-family="No Such Font">Hi</text>')["error"]
        self.assertIn("outlines", error["message"])

    def test_a_drawing_with_nothing_solid_is_refused(self):
        for drawing in ("", '<rect width="9" height="9" fill="none"/>'):
            self.assertIn("no solid shapes", self.ask(drawing)["error"]["message"])

    # layers, base and colours

    def test_raised_shapes_stand_on_the_shape_below(self):
        parts = self.colors(MARK, depth=4, step=1.5)
        self.assertEqual({color: self.top(mesh) for color, mesh in parts.items()},
                         {"#0b0b0c": 4.0, "#7c5cff": 5.5, "#ff7aa2": 7.0})

    def test_neighbours_are_equally_high_and_a_same_coloured_patch_leaves_no_edge(self):
        drawing = ('<rect width="100" height="100" fill="#111111"/><rect x="10" y="10" width="30" height="30" fill="#ff0000"/>'
                   '<rect x="60" y="10" width="30" height="30" fill="#00ff00"/>'
                   '<rect x="30" y="60" width="30" height="30" fill="#111111"/>')
        self.assertEqual({color: self.top(mesh) for color, mesh in self.colors(drawing).items()},
                         {"#111111": 4.0, "#ff0000": 5.0, "#00ff00": 5.0})

    def test_flat_colours_share_one_height_and_never_overlap(self):
        parts = self.colors(MARK, layers="flat", depth=2)
        self.assertEqual({self.top(mesh) for mesh in parts.values()}, {2.0})
        whole = self.solid(MARK, layers="flat", depth=2)
        self.assertAlmostEqual(sum(mesh.volume for mesh in parts.values()), whole.volume, delta=5)

    def test_outline_fills_the_holes(self):
        ring = '<circle cx="50" cy="50" r="40" fill="none" stroke="#000" stroke-width="10"/>'
        self.assertAlmostEqual(self.solid(ring, layers="outline", depth=1).volume, math.pi * 2500, delta=8)

    def test_a_plain_background_can_be_removed(self):
        drawing = '<rect width="100" height="100" fill="#ffffff"/><rect x="40" y="40" width="20" height="10"/>'
        self.assertEqual(sorted(self.colors(drawing)), ["#000000", "#ffffff"])
        parts = self.colors(drawing, background="remove", size=20, depth=1)
        self.assertEqual(list(parts), ["#000000"])
        self.assertAlmostEqual(parts["#000000"].volume, 200, delta=0.5)

    def test_a_base_holds_separate_letters_in_one_piece(self):
        letters = '<rect width="10" height="40"/><rect x="30" width="10" height="40"/><rect x="90" width="10" height="40"/>'
        loose = self.make(letters, format="stl")
        self.assertEqual(loose["props"]["pieces"], 3)
        self.assertIn("3 separate pieces", loose["props"]["warnings"][0])
        for base in ("contour", "rectangle"):
            out = self.make(letters, format="stl", base=base, base_margin=3, base_depth=2, depth=4)
            mesh = read_stl(out["path"])
            self.assertTrue(mesh.closed())
            self.assertEqual(mesh.pieces(), 1, base)
            self.assertNotIn("warnings", out["props"])
            np.testing.assert_allclose(np.ptp(mesh.bounds, axis=0), [106, 46, 6], atol=0.05)
        self.assertEqual(self.top(self.colors(letters, base="contour", base_color="#abcdef")["#abcdef"]), 2.0)

    def test_a_wrong_base_colour_is_refused(self):
        self.assertIn("base_color", self.ask(MARK, base="contour", base_color="blue")["error"]["message"])

    def test_corners_that_only_touch_do_not_share_an_edge(self):
        for layers in ("raised", "flat"):
            mesh = self.solid('<rect width="50" height="50"/><rect x="50" y="50" width="50" height="50"/>',
                              layers=layers, depth=1)
            self.assertAlmostEqual(mesh.volume, 5000, delta=10)

    # files

    def test_3mf_keeps_one_named_part_and_colour_each_in_millimetres(self):
        out = self.make(MARK, format="3mf")
        with zipfile.ZipFile(out["path"]) as z:
            model = ET.fromstring(z.read("3D/3dmodel.model"))
        self.assertEqual(model.get("unit"), "millimeter")
        self.assertEqual([b.get("displaycolor") for b in model.iter(f"{CORE}base")], ["#0B0B0C", "#7C5CFF", "#FF7AA2"])
        parts = [o for o in model.iter(f"{CORE}object") if o.find(f"{CORE}mesh") is not None]
        self.assertEqual([(o.get("name"), o.get("pindex")) for o in parts],
                         [("#0b0b0c", "0"), ("#7c5cff", "1"), ("#ff7aa2", "2")])
        for part in parts:
            corners = [[float(v.get(k)) for k in "xyz"] for v in part.iter(f"{CORE}vertex")]
            faces = [[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in part.iter(f"{CORE}triangle")]
            self.assertTrue(Model(corners, faces).closed())

    def test_the_same_drawing_gives_the_same_file(self):
        for fmt in ("glb", "3mf", "stl"):
            files = []
            for _ in range(2):
                with open(self.make(MARK, format=fmt)["path"], "rb") as f:
                    files.append(f.read())
            self.assertEqual(files[0], files[1], fmt)

    def test_protocol(self):
        about, unknown = self.call({"method": "describe"}, {"method": "dance"})
        self.assertEqual(about["result"]["bindings"], ["vector.convert.mesh@1", "vector.convert.cookie-cutter@1", "vector.convert.shadow-sculpture@1"])
        self.assertEqual(unknown["error"]["data"]["code"], "protocol.unknown-method")



def shadow(mesh, across, up, box, cells=200):
    """The shadow of a mesh on a grid, painted triangle by triangle, without any help from the adapter.

    across and up name the axes of the view, box is the size of the view in millimetres.
    """
    x, y = np.meshgrid(*((np.arange(cells) + 0.5) * side / cells for side in box), indexing="ij")
    dark = np.zeros((cells, cells), dtype=bool)
    for a, b, c in mesh.corners[mesh.faces][:, :, [across, up]].astype(float):
        turn = [(q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]) for p, q in ((a, b), (b, c), (c, a))]
        dark |= np.logical_and.reduce([t > 0 for t in turn]) | np.logical_and.reduce([t < 0 for t in turn])
    return dark


SQUARE = '<rect x="10" y="10" width="80" height="80"/>'
DISC = '<circle cx="50" cy="50" r="40"/>'
ELL = '<path d="M10 10H40V60H90V90H10Z"/>'                       # an L, which no mirroring or turning leaves as it was
TWO = '<path d="M10 10H30V90H10ZM70 10H90V90H70Z"/>'             # two posts
GAP = '<path d="M10 10H90V30H10ZM10 50H90V90H10Z"/>'             # nothing between a quarter and half of the height


class ShadowSculptureTests(AdapterCase):
    def ask(self, settings=None, **drawings):
        inputs = {}
        for name, drawing in drawings.items():
            path = os.path.join(self.tmp, f"{name}.svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{drawing}</svg>')
            inputs[name] = {"path": path, "format": "svg"}
        return self.call({"method": "invoke", "params": {
            "capability": "vector.convert.shadow-sculpture", "settings": settings or {}, "inputs": inputs,
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def sculpt(self, settings=None, **drawings):
        reply = self.ask(settings, **drawings)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]
        mesh = read_stl(out["mesh"]["path"])
        self.assertTrue(mesh.closed(), "the object is not closed")
        return mesh, out["mesh"]["props"], out["shadows"]["path"]

    def test_square_square_and_disc_give_a_cylinder(self):
        mesh, props, _ = self.sculpt(front=SQUARE, side=SQUARE, top=DISC)
        self.assertAlmostEqual(mesh.volume, math.pi * 40 ** 2 * 80, delta=60)
        np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [80, 80, 80]], atol=1e-3)
        self.assertEqual(props["shadow_match_percent"], {"front": 100, "side": 100, "top": 100})
        self.assertNotIn("warnings", props)

    def test_each_shadow_is_its_picture_the_right_way_round(self):
        mesh, props, _ = self.sculpt({"arrange": "keep"}, front=ELL, side=ELL)
        self.assertEqual(props["shadow_match_percent"], {"front": 100, "side": 100})
        center = (np.arange(200) + 0.5) / 200
        across, up = np.meshgrid(center, center, indexing="ij")
        wanted = (across < 3 / 8) | (up < 3 / 8)                # the foot of the L points to the right
        for name, axis in (("front", 0), ("side", 1)):
            with self.subTest(view=name):
                self.assertGreater((shadow(mesh, axis, 2, (80, 80)) == wanted).mean(), 0.99)

    def test_the_top_picture_has_its_lower_edge_at_the_front(self):
        mesh, props, _ = self.sculpt(front=SQUARE, top=ELL)
        self.assertEqual(props["shadow_match_percent"], {"front": 100, "top": 100})
        center = (np.arange(200) + 0.5) / 200
        x, y = np.meshgrid(center, center, indexing="ij")
        self.assertGreater((shadow(mesh, 0, 1, (80, 80)) == ((x < 3 / 8) | (y < 3 / 8))).mean(), 0.99)

    def test_the_reported_match_is_the_shadow_of_the_file(self):
        """What a gap in one picture costs the other one, by hand: a quarter of its height."""
        mesh, props, sheet = self.sculpt({"base": "none"}, front=GAP, side=SQUARE)
        self.assertEqual(props["shadow_match_percent"], {"front": 100, "side": 75})
        self.assertAlmostEqual(shadow(mesh, 1, 2, (80, 80)).mean(), 0.75, delta=0.01)
        self.assertTrue(any("side shadow shows 75" in note for note in props["warnings"]))
        with open(sheet, encoding="utf-8") as f:
            views = {view.get("id"): [path.get("class") for path in view] for view in ET.parse(f).getroot()
                     if view.get("id")}
        self.assertEqual(views, {"front": ["shadow"], "side": ["shadow", "missing"]})

    def test_auto_turns_the_pictures_only_when_that_keeps_more(self):
        corner = '<path d="M10 10H90V90H60V40H10Z"/>'            # the L turned by half a turn
        keep = self.sculpt({"arrange": "keep"}, front=ELL, side=ELL, top=corner)[1]
        auto = self.sculpt(front=ELL, side=ELL, top=corner)[1]
        self.assertEqual(set(keep["arrangement"].values()), {"as drawn"})
        self.assertNotEqual(set(auto["arrangement"].values()), {"as drawn"})
        self.assertGreater(min(auto["shadow_match_percent"].values()), min(keep["shadow_match_percent"].values()))
        already = self.sculpt(front=SQUARE, side=SQUARE, top=ELL)[1]
        self.assertEqual(set(already["arrangement"].values()), {"as drawn"})

    def test_auto_reports_what_the_finished_shadows_show(self):
        """A mirrored front has to appear mirrored in the file as well, not only in the report."""
        corner = '<path d="M10 10H90V90H60V40H10Z"/>'
        mesh, props, _ = self.sculpt(front=ELL, side=ELL, top=corner)
        center = (np.arange(200) + 0.5) / 200
        across, up = np.meshgrid(center, center, indexing="ij")
        for name, axis in (("front", 0), ("side", 1)):
            along = 1 - across if props["arrangement"][name] == "mirrored" else across
            wanted = (along < 3 / 8) | (up < 3 / 8)
            dark = shadow(mesh, axis, 2, (80, 80))
            self.assertFalse((dark & ~wanted).mean() > 0.01, name)
            self.assertAlmostEqual(100 * dark.sum() / wanted.sum(), props["shadow_match_percent"][name], delta=1.5)

    def test_pieces_that_no_shadow_needs_are_left_out(self):
        mesh, props, _ = self.sculpt({"base": "none"}, front=TWO, side=TWO)
        self.assertEqual((props["pieces"], props["spare_pieces_removed"]), (2, 2))
        self.assertEqual(mesh.pieces(), 2)
        self.assertEqual(props["shadow_match_percent"], {"front": 100, "side": 100})
        for axis in (0, 1):
            self.assertAlmostEqual(shadow(mesh, axis, 2, (80, 80)).mean(), 0.5, delta=0.01)
        everything, props, _ = self.sculpt({"base": "none", "spare_pieces": "keep"}, front=TWO, side=TWO)
        self.assertEqual((everything.pieces(), props["spare_pieces_removed"]), (4, 0))

    def test_auto_adds_a_plate_only_when_pieces_would_fall_apart(self):
        mesh, props, _ = self.sculpt({"base_depth": 3}, front=TWO, side=TWO)
        self.assertEqual((props["base"], props["pieces"], mesh.pieces()), (True, 1, 1))
        self.assertAlmostEqual(float(mesh.bounds[0][2]), -3, places=3)
        self.assertFalse(self.sculpt(front=SQUARE, side=DISC)[1]["base"])
        round_foot = self.sculpt({"base": "plate"}, front=DISC, side=DISC)[0]
        self.assertEqual(round_foot.pieces(), 1)

    def test_pieces_in_the_air_are_reported(self):
        props = self.sculpt(front=GAP, side=SQUARE)[1]
        self.assertEqual(props["pieces"], 2)
        self.assertTrue(any("hang in the air" in note for note in props["warnings"]), props)

    def test_light_passes_white_shapes_unless_asked(self):
        page = '<rect width="100" height="100" fill="#fff"/>' + SQUARE + '<rect x="30" y="30" width="40" height="40" fill="#fff"/>'
        mesh = self.sculpt(front=page, side=SQUARE)[0]
        self.assertAlmostEqual(mesh.volume, (80 ** 2 - 40 ** 2) * 80, delta=30)
        whole = self.sculpt({"white": "solid"}, front=page, side=SQUARE)[0]
        self.assertAlmostEqual(whole.volume, 80 ** 3, delta=30)
        white = self.sculpt(front='<g fill="#fff">' + SQUARE + "</g>", side=SQUARE)[1]
        self.assertTrue(any("white" in note for note in white["warnings"]))

    def test_a_glb_stands_upright_in_metres(self):
        tall = '<rect x="40" y="10" width="20" height="80"/>'
        reply = self.ask({"format": "glb", "color": "#ff0000"}, front=tall, side=tall)
        (material, model), = read_glb(reply["result"]["outputs"]["mesh"]["path"], millimetres=False)
        np.testing.assert_allclose(np.ptp(model.bounds, axis=0), [0.02, 0.08, 0.02], atol=1e-6)
        self.assertEqual(material["pbrMetallicRoughness"]["baseColorFactor"], [1.0, 0.0, 0.0, 1.0])
        self.assertTrue(model.closed())

    def test_the_same_pictures_give_the_same_files(self):
        def files():
            out = self.ask({"format": "3mf"}, front=ELL, side=TWO, top=DISC)["result"]["outputs"]
            found = []
            for name in ("mesh", "shadows"):
                with open(out[name]["path"], "rb") as f:
                    found.append(f.read())
            return found
        self.assertEqual(files(), files())

    def test_problems_are_explained(self):
        self.assertIn("one picture is not enough", self.ask(front=SQUARE)["error"]["message"])
        self.assertIn("no solid shapes", self.ask(front=SQUARE, side="")["error"]["message"])
        self.assertIn("color 'red'", self.ask({"color": "red"}, front=SQUARE, side=SQUARE)["error"]["message"])


class CookieCutterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def cut(self, body, view="0 0 100 100", **settings):
        path = os.path.join(self.tmp, "art.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}">{body}</svg>')
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "vector.convert.cookie-cutter@1", "inputs": {"vector": {"path": path}},
            "settings": settings, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        run = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True, encoding="utf-8")
        reply = json.loads(run.stdout)
        return reply["result"]["outputs"]["mesh"] if "result" in reply else reply["error"]["message"]

    def across(self, model, z):
        """The flat shape found at one height."""
        return Manifold(Mesh(model.corners, model.faces.astype(np.uint32))).slice(z)

    def test_the_wall_gets_thin_and_leaves_the_size_of_the_cookie_free(self):
        made = self.cut('<circle cx="50" cy="50" r="50"/>', size=60, border=5, stamp="none", height=20, wall=1.5, edge=0.5)
        self.assertEqual((made["props"]["cookie_mm"], made["props"]["parts"]), ([60, 60], ["cutter"]))
        model = read_stl(made["path"])
        self.assertTrue(model.closed())
        self.assertAlmostEqual(model.bounds[0][2], 0, places=4)
        self.assertAlmostEqual(model.bounds[1][2], 20, places=4)
        for z, thick in ((1, 5.5), (10, 1.5), (17, 1), (19.5, 0.5)):
            ring = self.across(model, z)
            self.assertAlmostEqual(ring.area(), math.pi * ((30 + thick) ** 2 - 30 ** 2), delta=ring.area() * 0.01, msg=str(z))
            self.assertAlmostEqual(ring.bounds()[2] - ring.bounds()[0], 60 + 2 * thick, delta=0.1)

    def test_it_is_mirrored_so_that_the_cookie_is_not(self):
        # The hole of this drawing is at the top left. Seen from the cutting side it has to be at the top right.
        body = '<path fill-rule="evenodd" d="M0 0H100V100H0Z M10 10H40V40H10Z"/>'
        made = self.cut(body, size=100, border=0, format="3mf", stamp="lines")
        self.assertEqual(made["props"]["parts"], ["cutter", "stamp"])
        whole = read_stl(self.cut(body, size=100, border=0, stamp="lines")["path"])
        pieces = Manifold(Mesh(whole.corners, whole.faces.astype(np.uint32))).decompose()
        self.assertEqual(len(pieces), 2)
        stamp = max(pieces, key=lambda piece: piece.bounding_box()[0])
        x0, y0, _, x1, y1, top = stamp.bounding_box()
        self.assertAlmostEqual(top, 5.5, places=3)
        ring = min(stamp.slice(5).decompose(), key=lambda part: part.area()).bounds()
        self.assertGreater((ring[0] + ring[2]) / 2, (x0 + x1) / 2 + 15)
        self.assertGreater((ring[1] + ring[3]) / 2, (y0 + y1) / 2 + 15)

    def test_the_stamp_fits_into_the_cutter(self):
        made = self.cut('<rect width="100" height="60" fill="#111111"/><rect x="30" y="20" width="40" height="20" fill="#ff0000"/>', "0 0 100 60", size=80)
        model = read_stl(made["path"])
        self.assertTrue(model.closed())
        cutter, stamp = sorted(Manifold(Mesh(model.corners, model.faces.astype(np.uint32))).decompose(), key=lambda piece: piece.bounding_box()[0])
        self.assertLess(cutter.bounding_box()[3] + 5, stamp.bounding_box()[0])
        x0, y0, _, x1, y1, _ = stamp.bounding_box()
        for size, cookie in zip((x1 - x0, y1 - y0), made["props"]["cookie_mm"]):
            self.assertAlmostEqual(size, cookie - 1.2, delta=0.1)
        self.assertEqual((cutter.bounding_box()[2], stamp.bounding_box()[2]), (0, 0))

    def test_lines_and_shapes(self):
        body = '<rect width="100" height="100" fill="#ffee00"/><rect x="30" y="30" width="40" height="40" fill="#0000ff"/>'
        areas = {}
        for style in ("lines", "shapes"):
            model = read_stl(self.cut(body, size=106, stamp=style, line=2)["path"])
            areas[style] = sorted(part.area() for part in Manifold(Mesh(model.corners, model.faces.astype(np.uint32))).slice(5).decompose()
                                  if part.bounds()[0] > 0)
        self.assertEqual([round(area) for area in areas["shapes"]], [1600])
        self.assertAlmostEqual(areas["lines"][0], 42 ** 2 - 38 ** 2, delta=2)       # round the blue square
        self.assertEqual(len(areas["lines"]), 2)                                    # and along the edge

    def test_both_sides_of_a_thin_stroke_are_one_line(self):
        body = '<circle cx="50" cy="50" r="50" fill="#ffee00"/><path d="M30 50H70" stroke="#000000" stroke-width="1.5"/>'
        model = read_stl(self.cut(body, size=86, line=1.2)["path"])
        inner = min((part for part in Manifold(Mesh(model.corners, model.faces.astype(np.uint32))).slice(5).decompose() if part.bounds()[0] > 0),
                    key=lambda part: part.area())
        self.assertEqual(len(inner.to_polygons()), 1)

    def test_letters_apart_become_one_cookie(self):
        made = self.cut('<rect width="30" height="60"/><rect x="50" width="30" height="60"/>', "0 0 80 60", size=90, stamp="none")
        model = read_stl(made["path"])
        self.assertTrue(model.closed())
        self.assertEqual(model.pieces(), 1)
        self.assertEqual(len(self.across(model, 10).to_polygons()), 2)              # one wall round one opening

    def test_rounding_keeps_a_narrow_stem_and_warns_about_it(self):
        body = '<circle cx="25" cy="25" r="25"/><rect x="45" y="24.25" width="25" height="1.5"/>'
        made = self.cut(body, "0 0 70 50", size=70, border=0, stamp="none")
        self.assertAlmostEqual(made["props"]["cookie_mm"][0], 70, delta=0.1)
        self.assertIn("may break off", made["props"]["warnings"][0])
        self.assertTrue(read_stl(made["path"]).closed())

    def test_plain_shapes_and_narrow_parts_are_reported(self):
        plain = self.cut('<rect width="100" height="100"/>', border=0)
        self.assertEqual(plain["props"]["parts"], ["cutter"])
        self.assertIn("no stamp", plain["props"]["warnings"][0])
        slim = self.cut('<path d="M0 0H60V100H0Z M60 48H100V50H60Z"/>', border=1, stamp="none")
        self.assertIn("may break off", slim["props"]["warnings"][0])
        self.assertNotIn("warnings", self.cut('<circle cx="50" cy="50" r="50"/>', stamp="none")["props"])

    def test_settings_that_cannot_work_are_explained(self):
        square = '<rect width="100" height="100"/>'
        self.assertIn("thicker than the wall", self.cut(square, wall=1, edge=2))
        self.assertIn("less than 10 mm", self.cut(square, size=30, border=12))

    def test_the_same_drawing_gives_the_same_file(self):
        body = '<circle cx="50" cy="50" r="50" fill="#ffee00"/><circle cx="50" cy="50" r="20" fill="#ff0000"/>'
        for fmt in ("stl", "3mf", "glb"):
            found = []
            for _ in range(2):
                with open(self.cut(body, format=fmt)["path"], "rb") as f:
                    found.append(f.read())
            self.assertEqual(*found)


if __name__ == "__main__":
    unittest.main()
