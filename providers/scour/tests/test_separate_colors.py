"""Tests for vector.svg.separate-colors."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import separate_colors  # noqa: E402

ADAPTER = os.path.join(SRC, "adapter.py")
S = "{http://www.w3.org/2000/svg}"


class SeparateColorsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def invoke(self, body, settings=None, root='viewBox="0 0 100 100"'):
        path = os.path.join(self.tmp, "in.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body if body.startswith("<svg") else
                    f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" {root}>{body}</svg>')
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "vector.svg.separate-colors@1", "settings": settings or {},
            "inputs": {"vector": {"path": path, "format": "svg"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True, text=True)
        return json.loads(done.stdout.splitlines()[0])

    def separate(self, body, root='viewBox="0 0 100 100"', **settings):
        response = self.invoke(body, settings, root)
        self.assertIn("result", response, response)
        self.archive = response["result"]["outputs"]["archive"]["path"]
        with zipfile.ZipFile(self.archive) as z:
            files = {name: z.read(name).decode("utf-8") for name in z.namelist()}
        self.report = json.loads(files.pop("colors.json"))
        return files

    def painted(self, svg):
        """(tag, fill, stroke) of everything that is drawn, outside definitions."""
        found = []

        def visit(elem):
            name = elem.tag.replace(S, "")
            if name in ("defs", "clipPath", "mask", "linearGradient", "marker"):
                return
            if "fill" in elem.attrib or "stroke" in elem.attrib:
                found.append((name, elem.get("fill"), elem.get("stroke")))
            for child in elem:
                visit(child)
        for child in ET.fromstring(svg):
            visit(child)
        return found

    def test_one_file_per_colour_on_the_same_canvas(self):
        files = self.separate('<rect width="40" height="40" fill="red"/><circle cx="60" cy="60" r="20" fill="#00f"/><path d="M0 0h9v9z" fill="#f00"/>',
                              'width="50mm" height="50mm" viewBox="0 0 100 100"')
        self.assertEqual(list(files), ["color-ff0000.svg", "color-0000ff.svg", "layered.svg"])
        self.assertEqual([tag for tag, *_ in self.painted(files["color-ff0000.svg"])], ["rect", "path"])
        self.assertEqual(self.painted(files["color-0000ff.svg"]), [("circle", "#0000ff", "none")])
        for svg in files.values():
            root = ET.fromstring(svg)
            self.assertEqual([root.get(name) for name in ("width", "height", "viewBox")], ["50mm", "50mm", "0 0 100 100"])
        self.assertEqual([(each["color"], each["shapes"]) for each in self.report["layers"]], [("#ff0000", 2), ("#0000ff", 1)])

    def test_fill_and_stroke_go_to_their_own_layers(self):
        shape = '<path d="M10 10h50v50z" fill="red" stroke="blue" stroke-width="4"/>'
        files = self.separate(shape)
        self.assertEqual(self.painted(files["color-ff0000.svg"]), [("path", "#ff0000", "none")])
        self.assertEqual(self.painted(files["color-0000ff.svg"]), [("path", "none", "#0000ff")])
        self.assertEqual(list(self.separate(shape, include_strokes=False, layered_svg=False)), ["color-ff0000.svg"])

    def test_same_colour_in_many_spellings(self):
        files = self.separate('<style>.a{fill:hsl(0 100% 50%)} #b{fill:red!important}</style><g fill="#F00"><path d="M0 0h9v9z"/></g>'
                              '<path class="a" fill="blue" d="M0 0h9v9z"/><path id="b" style="fill:blue" d="M0 0h9v9z"/>'
                              '<g color="rgb(255,0,0)"><path fill="currentColor" d="M0 0h9v9z"/></g>'
                              '<g style="--ink: red"><path style="fill:var(--ink)" d="M0 0h9v9z"/><path style="fill:var(--no, #ff0000)" d="M0 0h9v9z"/></g>')
        self.assertEqual(list(files), ["color-ff0000.svg", "layered.svg"])
        self.assertEqual(self.report["layers"][0]["shapes"], 6)

    def test_shapes_without_a_fill_are_black(self):
        self.assertEqual(list(self.separate('<path d="M0 0h9v9z"/>', layered_svg=False)), ["color-000000.svg"])

    def test_opacity_stays_with_its_colour(self):
        files = self.separate('<path d="M0 0h9v9z" fill="rgba(255,0,0,.5)" fill-opacity=".5"/><path d="M0 0h9v9z" fill="red"/>', layered_svg=False)
        self.assertEqual([elem.get("fill-opacity") for elem in ET.fromstring(files["color-ff0000.svg"])], ["0.25", None])

    def test_what_is_not_shown_has_no_layer(self):
        files = self.separate('<path d="M0 0h9v9z" fill="red"/><path d="M0 0h9v9z" fill="blue" display="none"/><g visibility="hidden"><path d="M0 0h9v9z" fill="lime"/></g>'
                              '<path d="M0 0h9v9z" fill="cyan" opacity="0"/><rect width="0" height="9" fill="pink"/><defs><path id="x" d="M0 0h9v9z" fill="navy"/></defs>'
                              '<path d="M0 0h9" fill="none" stroke="teal" stroke-width="0"/>', layered_svg=False)
        self.assertEqual(list(files), ["color-ff0000.svg"])

    def test_gradients_and_pictures_have_their_own_layers(self):
        files = self.separate('<defs><linearGradient id="g"><stop stop-color="red"/></linearGradient><linearGradient id="unused"/></defs>'
                              '<rect width="50" height="9" fill="url(#g)"/><rect width="9" height="9" fill="url(#missing) blue"/>'
                              '<image width="9" height="9" href="data:image/png;base64,AA=="/>', layered_svg=False)
        self.assertEqual(list(files), ["gradients.svg", "color-0000ff.svg", "images.svg"])
        self.assertIn('id="g"', files["gradients.svg"])
        self.assertNotIn("unused", files["gradients.svg"])
        self.assertNotIn("linearGradient", files["color-0000ff.svg"])

    def test_clones_are_separated_by_the_colour_of_each_place(self):
        files = self.separate('<symbol id="s" viewBox="0 0 10 10"><circle cx="5" cy="5" r="5" fill="currentColor"/><path d="M4 4h2v2z" fill="white"/></symbol>'
                              '<use href="#s" width="20" height="20" color="red"/><use xlink:href="#s" x="50" width="20" height="20" color="blue"/>'
                              '<path id="p" d="M0 0h9v9z"/><use href="#p" x="5" y="6"/>')
        self.assertEqual(list(files), ["color-ff0000.svg", "color-ffffff.svg", "color-0000ff.svg", "color-000000.svg", "layered.svg"])
        self.assertEqual([len(self.painted(files[f"color-{ink}.svg"])) for ink in ("ff0000", "ffffff", "0000ff", "000000")], [1, 2, 1, 2])
        self.assertIn("translate(5 6)", files["color-000000.svg"])
        self.assertNotIn("<use", "".join(files.values()))

    def test_clip_paths_that_borrow_a_shape_keep_it(self):
        files = self.separate('<clipPath id="c"><use href="#star"/></clipPath><path id="star" d="M0 0h9v9z" fill="red"/>'
                              '<g clip-path="url(#c)"><rect width="50" height="50" fill="blue"/></g>', layered_svg=False)
        root = ET.fromstring(files["color-0000ff.svg"])
        ids = {elem.get("id") for elem in root.iter()}
        target = root.find(f".//{S}clipPath/{S}use").get("href")[1:]
        self.assertIn(target, ids)
        self.assertNotIn("clipPath", files["color-ff0000.svg"])

    def test_words_keep_their_place(self):
        files = self.separate('<text x="5" y="50" fill="red">Buy <tspan fill="blue">two</tspan> now</text>', layered_svg=False)
        for ink, fills in (("ff0000", ["#ff0000", "none"]), ("0000ff", ["none", "#0000ff"])):
            root = ET.fromstring(files[f"color-{ink}.svg"])
            self.assertEqual("".join(root.itertext()), "Buy two now")
            self.assertEqual([elem.get("fill") for elem in root.iter() if elem.get("fill")], fills)

    def test_arrow_heads_have_their_own_colour(self):
        files = self.separate('<marker id="m" markerWidth="4" markerHeight="4"><path d="M0 0h4v4z" fill="lime"/></marker>'
                              '<path d="M10 10h50" fill="none" stroke="red" marker-end="url(#m)"/>', layered_svg=False)
        self.assertEqual(list(files), ["color-ff0000.svg", "color-00ff00.svg"])
        self.assertEqual(self.painted(files["color-00ff00.svg"]), [("path", "none", "none")])
        self.assertIn('fill="#00ff00"', files["color-00ff00.svg"])
        self.assertNotIn("<marker", files["color-ff0000.svg"])

    def test_tolerance_joins_colours_that_look_alike(self):
        body = '<rect width="50" height="50" fill="#e11d48"/><rect x="60" width="9" height="9" fill="#e01e49"/><rect y="60" width="9" height="9" fill="#2563eb"/>'
        self.assertEqual(len(self.separate(body, layered_svg=False)), 3)
        files = self.separate(body, tolerance=2, layered_svg=False)
        self.assertEqual(list(files), ["color-e11d48.svg", "color-2563eb.svg"])
        self.assertEqual({fill for _, fill, _ in self.painted(files["color-e11d48.svg"])}, {"#e11d48"})
        self.assertEqual(self.report["layers"][0]["joined"], ["#e01e49"])

    def test_colour_distance_matches_published_values(self):
        self.assertAlmostEqual(separate_colors.colour_distance("#ffffff", "#000000"), 100, delta=0.1)
        self.assertAlmostEqual(separate_colors.colour_distance("#ff0000", "#0000ff"), 52.88, delta=0.3)
        self.assertEqual(separate_colors.colour_distance("#123456", "#123456"), 0)

    def test_background_is_left_out_and_reported(self):
        body = '<rect width="100%" height="100%" fill="#fffbe6"/><circle cx="50" cy="50" r="20" fill="red"/>'
        self.assertEqual(list(self.separate(body, layered_svg=False)), ["color-ff0000.svg"])
        self.assertEqual(self.report["background"], "#fffbe6")
        self.assertEqual(len(self.separate(body, ignore_background=False, layered_svg=False)), 2)
        self.assertEqual(len(self.separate(body.replace("<rect", '<rect rx="9"'), layered_svg=False)), 2)
        self.assertEqual(list(self.separate('<rect width="100" height="100" fill="red"/>', layered_svg=False)), ["color-ff0000.svg"])

    def test_area_share_counts_what_is_on_top(self):
        self.separate('<rect width="50" height="100" fill="red"/><g transform="scale(2)"><rect width="25" height="25" fill="blue"/></g>'
                      '<path d="M75 0V100" stroke="lime" stroke-width="10" fill="none"/>')
        shares = {each["color"]: each["area_share"] for each in self.report["layers"]}
        for ink, share in (("#ff0000", 0.25), ("#0000ff", 0.25), ("#00ff00", 0.1)):
            self.assertAlmostEqual(shares[ink], share, delta=0.01)

    def test_layered_file_has_named_layers_and_unique_ids(self):
        layered = self.separate('<clipPath id="c"><rect width="50" height="50"/></clipPath><g id="all" clip-path="url(#c)">'
                                '<rect width="40" height="40" fill="red"/><circle cx="50" cy="50" r="9" fill="blue"/></g>')["layered.svg"]
        root = ET.fromstring(layered)
        label = "{http://www.inkscape.org/namespaces/inkscape}label"
        self.assertEqual([(each.get("id"), each.get(label)) for each in root], [("color-ff0000", "#ff0000"), ("color-0000ff", "#0000ff")])
        ids = [elem.get("id") for elem in root.iter() if elem.get("id")]
        self.assertEqual(len(ids), len(set(ids)))
        for elem in root.iter():
            if elem.get("clip-path"):
                self.assertIn(elem.get("clip-path")[5:-1], ids)

    def test_same_input_same_file(self):
        digests = set()
        for _ in range(2):
            self.separate('<rect width="50" height="50" fill="red" stroke="blue"/><path d="M0 0h9v9z" fill="lime"/>', tolerance=5)
            with open(self.archive, "rb") as f:
                digests.add(hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(len(digests), 1)

    def test_refusals(self):
        many = "".join(f'<path d="M0 0h9v9z" fill="rgb({i * 20},0,0)"/>' for i in range(5))
        message = self.invoke(many, {"max_colors": 4})["error"]["message"]
        self.assertIn("5 colours", message)
        self.assertIn("tolerance", message)
        self.assertIn("nothing", self.invoke("<g/>")["error"]["message"])
        self.assertIn("error", self.invoke("<svg><not closed"))
        self.assertIn("error", self.invoke('<path d="M0 0h9v9z"/>', {"tolerance": 40}))


if __name__ == "__main__":
    unittest.main()
