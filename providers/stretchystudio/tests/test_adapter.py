"""Provider tests for the stretchystudio adapter (runs inside its own environment)."""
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
CHARACTER = os.path.join(ROOT, "conformance", "fixtures", "layered", "character.psd")
AKA = os.path.join(ROOT, "conformance", "fixtures", "layered", "aka.psd")   # seagetch, CC-BY 4.0: see NOTICE


class StretchyStudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, path, **settings):
        req = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.rig-2d.from-layers@1", "settings": settings,
            "inputs": {"character": {"path": path, "format": "psd"}}, "output_dir": self.tmp}}
        env = {**os.environ, "PYTHONUTF8": "1",
               "CW_SOURCE_DIR": os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "source")}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(req) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env=env).stdout
        return json.loads(out)

    def test_rigs_the_sample_character(self):
        rig = self.invoke(CHARACTER, name="Hero")["result"]["outputs"]["rig"]
        with zipfile.ZipFile(rig["path"]) as z:
            doc = json.loads(z.read("rig.json"))
            self.assertTrue(all(layer["file"] in z.namelist() for layer in doc["layers"]))
        bones = {b["name"]: b for b in doc["bones"]}
        self.assertEqual(doc["format"], "cw-rig-2d@1")
        self.assertEqual(doc["name"], "Hero")
        self.assertEqual(len(doc["layers"]), 25)          # 17 parts + tail and ponytail cut into 4 each
        for name in ("hips", "torso", "neck", "head", "arm_l", "hand_r", "thigh_l", "foot_tip_r"):
            self.assertIn(name, bones)
        # the character's left is on the image's right; joints run top to bottom
        self.assertGreater(bones["hand_l"]["x"], bones["hand_r"]["x"])
        self.assertLess(bones["head"]["y"], bones["hips"]["y"])
        self.assertLess(bones["calf_l"]["y"], bones["foot_l"]["y"])
        parts = {layer["name"]: layer["bone"] for layer in doc["layers"]}
        self.assertEqual(parts["Head"], "head")
        self.assertEqual(parts["Foot L"], "foot_l")
        self.assertEqual(doc["warnings"], [])

    def test_the_same_character_gives_the_same_file(self):
        """No file in the rig carries the time of the run."""
        rig = self.invoke(CHARACTER)["result"]["outputs"]["rig"]
        with zipfile.ZipFile(rig["path"]) as z:
            self.assertEqual({entry.date_time for entry in z.infolist()}, {(1980, 1, 1, 0, 0, 0)})

    def test_joints_sit_where_pieces_meet(self):
        rig = self.invoke(CHARACTER)["result"]["outputs"]["rig"]
        with zipfile.ZipFile(rig["path"]) as z:
            doc = json.loads(z.read("rig.json"))
        bones = {b["name"]: b for b in doc["bones"]}
        # sample art: upper arm L spans x 385-430, y 250-400; forearm L starts at y 390; thigh L at y 480
        self.assertTrue(385 <= bones["arm_l"]["x"] <= 430 and bones["arm_l"]["y"] <= 260)
        self.assertTrue(385 <= bones["forearm_l"]["y"] <= 400)
        self.assertTrue(480 <= bones["thigh_l"]["y"] <= 495)
        parts = {layer["name"]: layer["bone"] for layer in doc["layers"]}
        self.assertEqual((parts["Upper Arm L"], parts["Forearm L"], parts["Shin R"]), ("arm_l", "forearm_l", "calf_r"))

    def test_tail_and_ponytail_get_bone_chains(self):
        rig = self.invoke(CHARACTER)["result"]["outputs"]["rig"]
        with zipfile.ZipFile(rig["path"]) as z:
            doc = json.loads(z.read("rig.json"))
        bones = {b["name"]: b for b in doc["bones"]}
        self.assertEqual([bones[f"tail_{i}"]["parent"] for i in (1, 2)], ["hips", "tail_1"])
        self.assertEqual(bones["hair1_1"]["parent"], "head")
        # the ponytail starts where it meets the head, at the top, and hangs down
        self.assertLess(bones["hair1_1"]["y"], bones["hair1_tip"]["y"])
        pieces = {layer["name"]: layer["bone"] for layer in doc["layers"]}
        self.assertEqual(pieces["Tail 1"], "tail_1")
        self.assertEqual(pieces["Ponytail 4"], "hair1_4")

    def test_real_art_with_sides_named_from_the_viewer(self):
        """Aka names L/R from the viewer's side. Hands, arms and their pieces must all land on the
        character's own side, and no limb may cross the body."""
        rig = self.invoke(AKA)["result"]["outputs"]["rig"]
        with zipfile.ZipFile(rig["path"]) as z:
            doc = json.loads(z.read("rig.json"))
        self.assertTrue(any("viewer" in w for w in doc["warnings"]))
        bones = {b["name"]: b for b in doc["bones"]}
        mid, H = bones["hips"]["x"], doc["canvas"]["height"]
        for s, sign in (("l", 1), ("r", -1)):
            for joint in ("arm", "forearm", "hand", "hand_tip", "thigh", "foot"):
                self.assertGreater(sign * (bones[f"{joint}_{s}"]["x"] - mid), 0, f"{joint}_{s} on the wrong side")
            tip, hand = bones[f"hand_tip_{s}"], bones[f"hand_{s}"]
            self.assertLess(abs(tip["x"] - hand["x"]) + abs(tip["y"] - hand["y"]), 0.15 * H)
        self.assertTrue(any(b["limb"] == "tail" for b in doc["bones"]))

    def test_layer_masks_and_opacity_are_applied(self):
        from PIL import Image
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        psd = PSDImage.new("RGBA", (64, 64))
        for i, name in enumerate(("foot L", "hips", "torso", "head", "guide")):
            psd.append(PixelLayer.frompil(Image.new("RGBA", (8, 8), (255, 0, 0, 255)), psd, name, 48 - 10 * i, 8))
        mask = Image.new("L", (8, 8), 0)
        mask.paste(255, (0, 0, 4, 8))
        psd[3].create_mask(mask, top=psd[3].top, left=psd[3].left)    # head: right half masked out
        psd[2].opacity = 128                                          # torso
        psd[4].opacity = 0                                            # guide
        path = os.path.join(self.tmp, "masked.psd")
        psd.save(path)
        rig = self.invoke(path)["result"]["outputs"]["rig"]
        with zipfile.ZipFile(rig["path"]) as z:
            doc = json.loads(z.read("rig.json"))
            alpha = {layer["name"]: Image.open(z.open(layer["file"])).getchannel("A") for layer in doc["layers"]}
        self.assertNotIn("guide", alpha)
        self.assertEqual(alpha["head"].getbbox(), (0, 0, 4, 8))
        self.assertEqual(alpha["torso"].getextrema(), (128, 128))

    def test_group_named_like_its_tag_stays_one_part(self):
        from PIL import Image
        from psd_tools import PSDImage
        from psd_tools.api.layers import Group, PixelLayer
        psd = PSDImage.new("RGBA", (64, 64))
        art = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
        for i, name in enumerate(("hips", "torso")):
            psd.append(PixelLayer.frompil(art, psd, name, 40 - 10 * i, 8))
        for i, name in enumerate(("neck", "face")):
            group = Group.new(psd, name)
            for piece in ("fill", "lines"):
                group.append(PixelLayer.frompil(art, psd, f"{name} {piece}", 20 - 10 * i, 8))
        path = os.path.join(self.tmp, "groups.psd")
        psd.save(path)
        rig = self.invoke(path)["result"]["outputs"]["rig"]
        with zipfile.ZipFile(rig["path"]) as z:
            doc = json.loads(z.read("rig.json"))
        self.assertEqual(sorted(layer["name"] for layer in doc["layers"]), ["face", "hips", "neck", "torso"])

    def test_unnamed_layers_teach_the_fix(self):
        from PIL import Image
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        psd = PSDImage.new("RGBA", (64, 64))
        for i in range(3):
            psd.append(PixelLayer.frompil(Image.new("RGBA", (8, 8), (255, 0, 0, 255)), psd, f"Layer {i}", 8 * i, 8 * i))
        path = os.path.join(self.tmp, "unnamed.psd")
        psd.save(path)
        error = self.invoke(path)["error"]["data"]
        self.assertEqual(error["code"], "input.invalid")
        self.assertIn("hand L", error["message"])

    def test_joints_between_large_pieces(self):
        from PIL import Image
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        psd = PSDImage.new("RGBA", (1200, 2000))
        for name, x, y, w, h in (("head", 800, 0, 200, 200), ("torso", 800, 200, 200, 600),
                                 ("upper arm L", 100, 100, 600, 900), ("forearm L", 200, 980, 400, 500),
                                 ("hand L", 300, 1470, 200, 200)):
            psd.append(PixelLayer.frompil(Image.new("RGBA", (w, h), (255, 0, 0, 255)), psd, name, y, x))
        path = os.path.join(self.tmp, "large.psd")
        psd.save(path)
        rig = self.invoke(path)["result"]["outputs"]["rig"]
        with zipfile.ZipFile(rig["path"]) as z:
            doc = json.loads(z.read("rig.json"))
        elbow = next(b for b in doc["bones"] if b["name"] == "forearm_l")
        self.assertAlmostEqual(elbow["y"], 990, delta=3)   # the pieces overlap from y 980 to 1000


if __name__ == "__main__":
    unittest.main()
