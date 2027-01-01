"""Print sizes worked out by hand and checked against the tool.

    .cw/envs/pillow/bin/python -I providers/pillow/tests/test_print_size.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")


class PrintSizeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def picture(self, width, height, name="in.png", **options):
        path = os.path.join(self.folder, name)
        Image.new("RGB", (width, height)).save(path, **options)
        return path

    def call(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "image.analyze.print-size@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": self.folder}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)

    def report(self, path, **settings):
        output = self.call(path, **settings)["result"]["outputs"]["report"]
        with open(output["path"], encoding="utf-8") as stream:
            return json.load(stream)

    def test_a_4_by_6_photo_at_300_dots_per_inch(self):
        entry, = self.report(self.picture(1800, 1200), paper="4x6in")["prints"]
        self.assertEqual((entry["dpi"], entry["quality"], entry["cut_off_percent"], entry["ok"]), (300, "sharp", 0.0, True))
        self.assertEqual((entry["width_mm"], entry["height_mm"]), (152.4, 101.6))

    def test_fill_cuts_off_and_whole_does_not(self):
        path = self.picture(2000, 2000)
        fill, = self.report(path, paper="4x6in")["prints"]
        self.assertEqual((fill["dpi"], fill["cut_off_percent"]), (333, 33.3))
        whole, = self.report(path, paper="4x6in", fit="whole")["prints"]
        self.assertEqual((whole["dpi"], whole["cut_off_percent"]), (500, 0.0))

    def test_suggested_scale_reaches_the_target(self):
        for width, height, factor in ((1170, 780, 1.1), (900, 600, 1.4), (600, 400, 2.0)):
            with self.subTest(width=width):
                settings = {"paper": "4x6in", "quality": "good"}
                entry, = self.report(self.picture(width, height), **settings)["prints"]
                self.assertIn(f"by {factor:.1f} times", entry["fix"])
                larger = self.picture(round(width * factor), round(height * factor))
                self.assertTrue(self.report(larger, **settings)["prints"][0]["ok"])

    def test_the_paper_turns_with_the_picture(self):
        wide, = self.report(self.picture(3508, 2480), paper="a4")["prints"]
        tall, = self.report(self.picture(2480, 3508, "tall.png"), paper="a4")["prints"]
        self.assertEqual((wide["dpi"], tall["dpi"]), (300, 300))
        self.assertGreater(wide["width_mm"], wide["height_mm"])
        self.assertLess(tall["width_mm"], tall["height_mm"])

    def test_a_phone_photo_is_judged_as_viewers_show_it(self):
        exif = Image.Exif()
        exif[0x0112] = 6                # stored wide, shown upright
        result = self.report(self.picture(400, 300, "phone.jpg", exif=exif))
        self.assertEqual((result["width"], result["height"]), (300, 400))

    def test_a_small_picture_is_told_what_to_do(self):
        path = self.picture(800, 600)
        entry, = self.report(path, paper="a4")["prints"]
        self.assertEqual((entry["quality"], entry["ok"]), ("soft", False))
        self.assertIn("upscale", entry["fix"])
        huge, = self.report(path, paper="a1")["prints"]
        self.assertIn("take the photo again", huge["fix"])

    def test_every_size_and_the_largest_print(self):
        result = self.report(self.picture(3000, 2000))
        self.assertEqual(len(result["prints"]), 12)
        self.assertEqual(result["largest_print"]["sharp"], {"width_mm": 254, "height_mm": 169})
        self.assertTrue(result["ok"])

    def test_custom_size_and_the_quality_asked_for(self):
        path = self.picture(1000, 1000)
        self.assertTrue(self.report(path, paper="custom", width_mm=127, height_mm=127, quality="good")["ok"])
        self.assertFalse(self.report(path, paper="custom", width_mm=127, height_mm=127, quality="sharp")["ok"])
        self.assertIn("width_mm", self.call(path, paper="custom")["error"]["message"])

    def test_stop_and_several_pages(self):
        small = self.picture(100, 100)
        self.assertIn("too few pixels", self.call(small, paper="a4", on_fail="stop")["error"]["message"])
        pages = os.path.join(self.folder, "pages.tiff")
        page = Image.new("RGB", (8, 8))
        page.save(pages, save_all=True, append_images=[page.copy()])
        self.assertIn("several", self.call(pages)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
