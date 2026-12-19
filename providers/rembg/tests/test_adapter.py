import os
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestRembgAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img = os.path.join(self.tmp.name, "subject.png")
        im = Image.new("RGB", (160, 160), (240, 240, 240))
        d = ImageDraw.Draw(im)
        d.ellipse([45, 35, 115, 125], fill=(20, 40, 140))
        im.save(self.img)

    def tearDown(self):
        self.tmp.cleanup()

    def test_remove_mask_and_crop(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r1 = adapter.invoke({
            "capability": "image.background.remove@1",
            "inputs": {"image": {"path": self.img, "format": "png"}},
            "settings": {"feather": 0.5},
            "output_dir": out_dir,
        })
        p1 = r1["outputs"]["image"]["path"]
        self.assertTrue(os.path.isfile(p1))
        with Image.open(p1) as cut:
            self.assertEqual(cut.mode, "RGBA")
            self.assertEqual(cut.size, (160, 160))

        r2 = adapter.invoke({
            "capability": "image.segment.subject@1",
            "inputs": {"image": {"path": self.img, "format": "png"}},
            "settings": {"invert": True},
            "output_dir": out_dir,
        })
        with Image.open(r2["outputs"]["mask"]["path"]) as mask:
            self.assertEqual(mask.mode, "L")

        r3 = adapter.invoke({
            "capability": "image.geometry.crop-to-subject@1",
            "inputs": {"image": {"path": self.img, "format": "png"}},
            "settings": {"padding": 0.1, "aspect_ratio": "1:1"},
            "output_dir": out_dir,
        })
        with Image.open(r3["outputs"]["image"]["path"]) as crop:
            self.assertGreater(crop.width, 0)
            self.assertAlmostEqual(crop.width / crop.height, 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
