"""The paper-layers utility, run inside the OpenCV environment."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from xml.etree import ElementTree

import cv2
import numpy as np

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import paper_layers as paper  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"


def target(size=400):
    """Rings from black in the middle to white outside."""
    image = np.full((size, size, 3), 255, np.uint8)
    for radius, shade in ((0.4, 170), (0.28, 85), (0.14, 0)):
        cv2.circle(image, (size // 2,) * 2, int(size * radius), (shade,) * 3, -1)
    return image


def area(path):
    points = np.array([[float(n) for n in pair.split()] for pair in path.strip("MZ").split("L")])
    x, y = points.T
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


class PaperLayers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def ask(self, image, **settings):
        path = os.path.join(self.dir, "in.png")
        cv2.imwrite(path, image)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.convert.paper-layers@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": self.dir}}
        reply = json.loads(subprocess.run([sys.executable, "-I", os.path.join(SRC, "adapter.py")], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["message"]
        out = reply["result"]["outputs"]
        with zipfile.ZipFile(out["archive"]["path"]) as z:
            files = {name: z.read(name) for name in z.namelist()}
        return json.loads(files["sheets.json"]), files, out

    def lines(self, svg, group):
        root = ElementTree.fromstring(svg)
        return [path.get("d") for g in root.iter(SVG + "g") if g.get("id") == group for path in g.iter(SVG + "path")]

    def test_rings_become_openings_with_the_right_size(self):
        report, files, out = self.ask(target(), layers=4, width=220, frame=10)
        self.assertEqual((report["width_mm"], report["height_mm"], len(report["sheets"])), (220, 220, 4))
        self.assertEqual([(s["openings"], s["loose_pieces"]) for s in report["sheets"]], [(1, 1), (1, 1), (1, 1), (0, 0)])
        for n, radius in ((1, 0.14), (2, 0.28), (3, 0.4)):
            piece = min(map(area, self.lines(files[f"sheet-0{n}.svg"], "cut")))
            self.assertAlmostEqual(piece / (np.pi * (radius * 200) ** 2), 1, delta=0.03)
        root = ElementTree.fromstring(files["sheet-01.svg"])
        self.assertEqual((root.get("width"), root.get("height"), root.get("viewBox")), ("220mm", "220mm", "0 0 220 220"))
        picture = cv2.imread(out["preview"]["path"])
        self.assertEqual(picture.shape[:2], (out["preview"]["props"]["height"], out["preview"]["props"]["width"]))

    def test_loose_pieces_are_marked_on_the_sheet_behind(self):
        _, files, _ = self.ask(target(), layers=4)
        self.assertEqual(self.lines(files["sheet-01.svg"], "marks"), [])
        for n in (1, 2, 3):
            marks = self.lines(files[f"sheet-0{n + 1}.svg"], "marks")
            self.assertEqual(len(marks), 1)
            self.assertIn(marks[0], self.lines(files[f"sheet-0{n}.svg"], "cut"))

    def test_there_is_always_paper_behind_paper(self):
        rng = np.random.default_rng(3)
        light = cv2.GaussianBlur(rng.integers(0, 256, (300, 400), np.uint8), (0, 0), 9)
        light = cv2.normalize(light, None, 0, 255, cv2.NORM_MINMAX)
        for dark in (True, False):
            stack = paper.sheets(light, 5, 20, 5, dark)
            self.assertEqual(len(stack), 5)
            for front, back in zip(stack, stack[1:]):
                self.assertFalse(((front == 1) & (back == 0)).any())
                self.assertGreater(back.sum(), front.sum())
            for mask in stack:
                self.assertTrue(mask[:20].all() and mask[-20:].all() and mask[:, :20].all() and mask[:, -20:].all())
            self.assertTrue(stack[-1].all())

    def test_small_parts_are_left_out(self):
        image = target()
        cv2.circle(image, (40, 40), 2, (0, 0, 0), -1)               # a speck of 2 mm
        fine = self.ask(image, layers=4, width=200, detail=0.5)[0]
        rough = self.ask(image, layers=4, width=200, detail=4)[0]
        self.assertGreater(sum(s["loose_pieces"] for s in fine["sheets"]), 3)
        self.assertEqual(sum(s["loose_pieces"] for s in rough["sheets"]), 3)

    def test_order_and_colors(self):
        shades = [int(s["color"][1:3], 16) for s in self.ask(target(), layers=4)[0]["sheets"]]
        self.assertEqual(shades, sorted(shades))
        shades = [int(s["color"][1:3], 16) for s in self.ask(target(), layers=4, front="light")[0]["sheets"]]
        self.assertEqual(shades, sorted(shades, reverse=True))
        white = self.ask(target(), layers=4, colors="white")[0]["sheets"]
        self.assertEqual({s["color"] for s in white}, {"#faf9f6"})

    def test_see_through_and_16_bit_pictures(self):
        logo = np.dstack([np.zeros((400, 400, 3), np.uint8), 255 - target()[..., 0]])
        self.assertEqual(self.ask(logo, layers=4)[0]["sheets"][0]["loose_pieces"], 1)
        plain, deep = self.ask(target(), layers=4)[1], self.ask(target().astype(np.uint16) * 257, layers=4)[1]
        self.assertEqual(plain, deep)

    def test_pictures_and_settings_that_cannot_work(self):
        self.assertIn("different shades", self.ask(np.full((100, 100, 3), 200, np.uint8)))
        self.assertIn("frame leaves too little room", self.ask(target(), width=60, frame=30))
        self.assertIn("too narrow", self.ask(cv2.resize(target(), (20, 900)), width=100, frame=30))


if __name__ == "__main__":
    unittest.main()
