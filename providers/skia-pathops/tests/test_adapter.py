import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import pathops
from fontTools.svgLib.path import parse_path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name, data=None):
        path = os.path.join(self.tmp, name)
        if data is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        return path

    def invoke(self, cap, inputs, settings=None):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": cap + "@1", "settings": settings or {}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {name: {"path": path} for name, path in inputs.items()}}}
        out = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, env=os.environ).stdout
        return json.loads(out.splitlines()[-1])


SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 30 30">{}</svg>'


class PathopsTests(Base):
    def bounds(self, response):
        with open(response["result"]["outputs"]["vector"]["path"], encoding="utf-8") as f:
            d = f.read().split(' d="')[1].split('"')[0]
        path = pathops.Path()
        parse_path(d, path.getPen())
        return tuple(round(v) for v in path.bounds)

    def combine(self, operation, first='<rect width="10" height="10"/>', second='<rect x="5" y="5" width="10" height="10"/>'):
        inputs = {"vector": self.path("a.svg", SVG.format(first)), "other": self.path("b.svg", SVG.format(second))}
        return self.invoke("vector.path.boolean", inputs, {"operation": operation})

    def test_operations(self):
        self.assertEqual(self.bounds(self.combine("union")), (0, 0, 15, 15))
        self.assertEqual(self.bounds(self.combine("intersect")), (5, 5, 10, 10))
        self.assertEqual(self.bounds(self.combine("subtract")), (0, 0, 10, 10))
        self.assertEqual(self.bounds(self.combine("exclude")), (0, 0, 15, 15))

    def test_group_transform(self):
        moved = '<g transform="translate(20,0)"><rect width="5" height="5"/></g>'
        self.assertEqual(self.bounds(self.combine("union", second=moved)), (0, 0, 25, 10))

    def test_disjoint_intersection_errors(self):
        response = self.combine("intersect", second='<rect x="20" y="20" width="5" height="5"/>')
        self.assertIn("empty", response["error"]["message"])

    def test_text_is_refused(self):
        response = self.combine("union", second="<text>hi</text>")
        self.assertIn("not supported", response["error"]["message"])

    def test_stroke_outline(self):
        line = self.path("l.svg", SVG.format('<line x1="0" y1="10" x2="20" y2="10"/>'))
        response = self.invoke("vector.path.stroke-to-path", {"vector": line}, {"width": 4})
        self.assertEqual(self.bounds(response), (0, 8, 20, 12))


if __name__ == "__main__":
    unittest.main()
