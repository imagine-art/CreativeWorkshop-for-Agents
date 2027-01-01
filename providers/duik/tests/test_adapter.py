"""Provider tests for the duik adapter (runs inside its own environment)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
RIG = os.path.join(ROOT, "conformance", "fixtures", "rig", "character.rig")


class DuikTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, **settings):
        req = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.rig-2d.after-effects@1", "settings": settings,
            "inputs": {"rig": {"path": RIG, "format": "rig"}}, "output_dir": self.tmp}}
        env = {**os.environ, "PYTHONUTF8": "1",
               "CW_SOURCE_DIR": os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "source")}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(req) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env=env).stdout
        return json.loads(out)["result"]["outputs"]["bundle"]

    def test_bundle_is_ready_to_run(self):
        bundle = self.invoke(fps=25)
        self.assertEqual(bundle["props"]["host"], "after-effects")
        with zipfile.ZipFile(bundle["path"]) as z:
            names = z.namelist()
            folder = names[0].split("/")[0]
            script = z.read(f"{folder}/{bundle['props']['script']}").decode("utf-8")
            oco = json.loads(z.read(f"{folder}/Hero.oco"))
            for needed in ("duik/Duik_api.jsxinc", "duik/libs/DuAEF.jsxinc", "duik/libs/api3.jsxinc",
                           "duik/LICENSE.md", "README.txt"):
                self.assertIn(f"{folder}/{needed}", names)
            data = script.split("var CHARACTER = ", 1)[1]
            layers = json.JSONDecoder().raw_decode(data)[0]["layers"]
            self.assertTrue(all(f"{folder}/{layer['file']}" in names for layer in layers))
        self.assertIn('#include "duik/Duik_api.jsxinc"', script)
        self.assertIn("Duik.Rig.auto(", script)
        self.assertIn('"fps": 25.0', script)
        self.assertNotIn("/*CHARACTER*/", script)
        self.assertNotIn("\r\n", script)
        self.assertEqual(oco["resolution"], [600, 900])

    def test_the_same_rig_gives_the_same_file(self):
        """No file in the bundle carries the time of the run."""
        with zipfile.ZipFile(self.invoke()["path"]) as z:
            self.assertEqual({entry.date_time for entry in z.infolist()}, {(1980, 1, 1, 0, 0, 0)})

    def test_armature_lands_on_the_rig_joints(self):
        bundle = self.invoke()
        with zipfile.ZipFile(bundle["path"]) as z:
            folder = z.namelist()[0].split("/")[0]
            oco = json.loads(z.read(f"{folder}/Hero.oco"))
        with zipfile.ZipFile(RIG) as z:
            bones = {b["name"]: b for b in json.loads(z.read("rig.json"))["bones"]}
        hips = oco["limbs"][0]["armature"][0]
        self.assertEqual(hips["name"], "Hips")
        # Duik: pixels = [x * pixelsPerCm + world.x, world.y - y * pixelsPerCm]
        to_px = lambda b: (b["x"] * oco["pixelsPerCm"] + oco["world"][0], oco["world"][1] - b["y"] * oco["pixelsPerCm"])
        near = lambda node, bone: [self.assertAlmostEqual(u, v, delta=0.05) for u, v in zip(to_px(node), (bone["x"], bone["y"]))]
        near(hips, bones["hips"])
        torso = hips["children"][0]["children"][0]["children"][0]       # Hips > Spine > Spine 2 > Torso
        self.assertEqual(torso["name"], "Torso")
        shoulder = next(l for l in torso["limbs"] if l["side"] == "L")["armature"][0]
        self.assertEqual(shoulder["type"], "clavicle")
        near(shoulder["children"][0], bones["arm_l"])
        tail = next(l for l in hips["limbs"] if l["limb"] == "tail")["armature"][0]
        near(tail, bones["tail_1"])
        self.assertEqual(bundle["props"]["limbs"], 7)   # spine, arms, legs, tail, ponytail


if __name__ == "__main__":
    unittest.main()
