import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestScourAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svg = os.path.join(self.tmp.name, "icon.svg")
        with open(self.svg, "w", encoding="utf-8") as f:
            f.write(
                '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">'
                '<!-- editor comment -->'
                '<rect x="40" y="50" width="60" height="40" fill="#ff0000" stroke="#0000ff"/>'
                '</svg>'
            )

    def tearDown(self):
        self.tmp.cleanup()

    def test_optimize_recolor_crop(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r1 = adapter.invoke({
            "capability": "vector.svg.optimize@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {"precision": 3, "strip_comments": True},
            "output_dir": out_dir,
        })
        with open(r1["outputs"]["vector"]["path"], encoding="utf-8") as f:
            opt = f.read()
        self.assertNotIn("editor comment", opt)

        r2 = adapter.invoke({
            "capability": "vector.svg.recolor@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {"from_color": "#ff0000", "to_color": "#00aa88"},
            "output_dir": out_dir,
        })
        with open(r2["outputs"]["vector"]["path"], encoding="utf-8") as f:
            rec = f.read()
        self.assertIn("#00aa88", rec)

        r3 = adapter.invoke({
            "capability": "vector.svg.crop-to-content@1",
            "inputs": {"vector": {"path": self.svg, "format": "svg"}},
            "settings": {"padding": 5},
            "output_dir": out_dir,
        })
        self.assertEqual(r3["outputs"]["vector"]["props"]["viewBox"], "35 45 70 50")


if __name__ == "__main__":
    unittest.main()
