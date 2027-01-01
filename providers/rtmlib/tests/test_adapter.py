import json
import os
import sys
import tempfile
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import adapter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
RIG = os.path.join(ROOT, "conformance", "fixtures", "rig", "character.rig")


class TestFindJoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def run_it(self, **settings):
        r = adapter.invoke({"capability": "animation.rig-2d.find-joints@1", "inputs": {"rig": {"path": RIG}},
                            "settings": settings, "output_dir": self.tmp.name})
        with zipfile.ZipFile(r["outputs"]["rig"]["path"]) as z:
            self.assertEqual(z.getinfo("rig.json").date_time, (1980, 1, 1, 0, 0, 0))     # not the time of the run
            return r["outputs"]["rig"]["props"], json.loads(z.read("rig.json")), len(z.namelist())

    def test_joints_move_onto_the_art_and_drawn_pivots_stay(self):
        with zipfile.ZipFile(RIG) as z:
            before = {b["name"]: b for b in json.loads(z.read("rig.json"))["bones"]}
            files = len(z.namelist())
        props, doc, count = self.run_it()
        after = {b["name"]: b for b in doc["bones"]}
        self.assertEqual(count, files)                           # every layer image carried over
        self.assertGreaterEqual(props["moved"], 8)
        for name, b in before.items():                           # pivots drawn by the artist are untouched
            if b.get("from") == "art":
                self.assertEqual((after[name]["x"], after[name]["y"]), (b["x"], b["y"]), name)
        for s in ("l", "r"):                                     # limbs stay on their own side, top to bottom
            side = 1 if s == "l" else -1
            self.assertGreater(side * (after[f"hand_{s}"]["x"] - after["hips"]["x"]), 0)
            self.assertLess(after[f"arm_{s}"]["y"], after[f"forearm_{s}"]["y"])
            self.assertLess(after[f"thigh_{s}"]["y"], after[f"calf_{s}"]["y"])
            self.assertLess(after[f"calf_{s}"]["y"], after[f"foot_{s}"]["y"])
        self.assertLess(after["neck"]["y"], after["torso"]["y"])
        self.assertLess(after["torso"]["y"], after["hips"]["y"])
        self.assertIn("pose", doc)
        self.assertEqual(doc["joints_found_with"]["by"], "OpenMMLab")

    def test_a_very_strict_setting_moves_nothing_and_says_so(self):
        props, doc, _ = self.run_it(confidence=8)
        self.assertEqual(props["moved"], 0)
        self.assertTrue(any("could not see" in w for w in doc["warnings"]))


if __name__ == "__main__":
    unittest.main()
