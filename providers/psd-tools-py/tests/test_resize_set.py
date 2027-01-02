"""Tests for design.layout.resize-set. PSD files are built here."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import Image, ImageDraw
from psd_tools import PSDImage

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
SOURCE = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SOURCE)
import resize_set  # noqa: E402

SIZES = "160x600 300x250 336x280 728x90 970x250 1080x1080 1080x1920 1200x628 1280x720 1600x900 1920x1080 300x600"


def ad_psd(path, extra=None, skip=()):
    psd = PSDImage.new("RGBA", (640, 640), color=(0, 0, 0, 0))

    def add(name, color, box, painter=None):
        if name in skip:
            return
        left, top, right, bottom = box
        image = Image.new("RGBA", (right - left, bottom - top), color)
        if painter:
            painter(image)
        psd.create_pixel_layer(image, name=name, left=left, top=top)

    add("background", (18, 32, 64, 255), (0, 0, 640, 640))

    def product(image):
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 20, 240, 280), fill=(230, 90, 40, 255))
        draw.rectangle((110, 120, 150, 170), fill=(0, 0, 0, 0))
        draw.rectangle((0, 0, 279, 319), outline=(0, 0, 0, 0))

    add("product", (0, 0, 0, 0), (180, 180, 460, 500), product)

    def headline(image):
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 16, 380, 54), fill=(255, 255, 255, 255))

    add("headline", (0, 0, 0, 0), (120, 40, 520, 110), headline)
    add("logo", (250, 210, 60, 255), (24, 24, 120, 120))
    add("button", (40, 180, 120, 255), (220, 540, 420, 600))
    if extra:
        extra(psd)
    psd.save(path)
    return path


class ResizeSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = subprocess.Popen([sys.executable, "-I", "-X", "utf8", ADAPTER], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tool.stdin.close()
        cls.tool.wait(30)
        cls.tool.stdout.close()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.source = ad_psd(os.path.join(self.tmp, "ad.psd"))

    def call(self, source, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "design.layout.resize-set@1", "settings": settings,
            "inputs": {"layered": {"path": source}}, "output_dir": self.tmp}}
        self.tool.stdin.write(json.dumps(request) + "\n")
        self.tool.stdin.flush()
        return json.loads(self.tool.stdout.readline())

    def run_ok(self, source=None, **settings):
        reply = self.call(source or self.source, **settings)
        self.assertNotIn("error", reply, reply)
        outputs = reply["result"]["outputs"]
        with zipfile.ZipFile(outputs["archive"]["path"]) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        report = json.loads(files.pop("layout.json"))
        pictures = {name: Image.open(io.BytesIO(data)).convert("RGB") for name, data in files.items()}
        return pictures, report, outputs

    def test_twelve_sizes_keep_layers_apart_and_unstretched(self):
        pictures, report, _ = self.run_ok(sizes=SIZES, minimum_text=12, safe_area=0.05)
        self.assertEqual(len(report["sizes"]), 12)
        self.assertEqual(sorted(pictures), sorted(item["file"] for item in report["sizes"]))
        for item in report["sizes"]:
            picture = pictures[item["file"]]
            self.assertEqual(picture.size, (item["width"], item["height"]))
            safe = item["safe"]
            boxes = []
            for layer in item["layers"]:
                if layer["role"] == "background":
                    self.assertAlmostEqual(layer["scale_x"], layer["scale_y"], places=3)
                    continue
                self.assertAlmostEqual(layer["scale_x"], layer["scale_y"], delta=0.03)
                box = (layer["x"], layer["y"], layer["x"] + layer["width"], layer["y"] + layer["height"])
                self.assertGreaterEqual(box[0], safe[0])
                self.assertGreaterEqual(box[1], safe[1])
                self.assertLessEqual(box[2], safe[2])
                self.assertLessEqual(box[3], safe[3])
                if layer["role"] == "headline":
                    self.assertGreaterEqual(layer["height"], 12)
                for other in boxes:
                    overlap = not (box[2] <= other[0] or other[2] <= box[0] or box[3] <= other[1] or other[3] <= box[1])
                    self.assertFalse(overlap, item["file"])
                boxes.append(box)
            colors = picture.getcolors(maxcolors=200000)
            self.assertTrue(any(color[1][0] > 180 and color[1][1] < 140 for color in colors), item["file"])

    def test_known_product_colour_survives_the_move(self):
        pictures, report, _ = self.run_ok(sizes="400x400")
        picture = pictures["400x400.png"]
        product = next(layer for layer in report["sizes"][0]["layers"] if layer["role"] == "product")
        sample = picture.getpixel((product["x"] + product["width"] // 4, product["y"] + product["height"] // 4))
        self.assertGreater(sample[0], 180)
        self.assertLess(sample[2], 90)

    def test_transparent_layer_pixels_do_not_turn_black(self):
        pictures, report, _ = self.run_ok(sizes="320x480")
        picture = pictures["320x480.png"]
        product = next(layer for layer in report["sizes"][0]["layers"] if layer["role"] == "product")
        hole = picture.getpixel((product["x"] + product["width"] // 2, product["y"] + product["height"] // 2))
        self.assertLess(hole[0], 80)
        self.assertGreater(hole[2], 30)
        self.assertNotEqual(hole, (0, 0, 0))

    def test_one_size_and_too_many_sizes(self):
        pictures, report, _ = self.run_ok(sizes="300x250")
        self.assertEqual(list(pictures), ["300x250.png"])
        self.assertEqual(len(report["sizes"]), 1)
        too_many = " ".join(f"{100 + i}x{120 + i}" for i in range(25))
        error = self.call(self.source, sizes=too_many)["error"]["data"]
        self.assertEqual(error["code"], "design.unsuitable")
        empty = self.call(self.source, sizes="")["error"]["data"]
        self.assertIn("size", empty["message"])

    def test_unclear_role_and_missing_transparency_of_roles_are_refused(self):
        path = os.path.join(self.tmp, "odd.psd")

        def extra(psd):
            psd.create_pixel_layer(Image.new("RGBA", (20, 20), (1, 2, 3, 255)), name="sparkle", left=0, top=0)

        ad_psd(path, extra=extra)
        error = self.call(path, sizes="300x250")["error"]["data"]
        self.assertEqual(error["code"], "design.unsuitable")
        self.assertIn("sparkle", error["message"])
        self.assertIn("roles", error["fix"])

    def test_a_size_that_cannot_hold_the_headline_is_refused(self):
        error = self.call(self.source, sizes="80x40", minimum_text=36, safe_area=0.1,
                          drop_order="")["error"]["data"]
        self.assertEqual(error["code"], "design.unsuitable")
        self.assertIn("80x40", error["message"])

    def test_drop_order_can_remove_the_button(self):
        pictures, report, _ = self.run_ok(sizes="728x90", minimum_text=10, safe_area=0.04,
                                          drop_order="button logo")
        roles = {layer["role"] for layer in report["sizes"][0]["layers"]}
        self.assertIn("product", roles)
        self.assertIn("headline", roles)
        self.assertIn("728x90.png", pictures)

    def test_roles_setting_maps_unusual_names(self):
        path = os.path.join(self.tmp, "named.psd")
        psd = PSDImage.new("RGBA", (200, 200))
        psd.create_pixel_layer(Image.new("RGBA", (200, 200), (10, 20, 40, 255)), name="Sky", left=0, top=0)
        psd.create_pixel_layer(Image.new("RGBA", (80, 80), (220, 40, 40, 255)), name="Bottle", left=60, top=80)
        psd.create_pixel_layer(Image.new("RGBA", (120, 30), (255, 255, 255, 255)), name="Title", left=40, top=20)
        psd.create_pixel_layer(Image.new("RGBA", (40, 40), (250, 210, 40, 255)), name="Mark", left=10, top=10)
        psd.create_pixel_layer(Image.new("RGBA", (70, 24), (30, 180, 90, 255)), name="Buy", left=60, top=160)
        psd.save(path)
        pictures, report, _ = self.run_ok(
            path, sizes="300x250",
            roles="background=Sky product=Bottle headline=Title logo=Mark button=Buy")
        roles = {layer["role"] for layer in report["sizes"][0]["layers"]}
        self.assertEqual(roles, {"background", "product", "headline", "logo", "button"})
        self.assertEqual(pictures["300x250.png"].size, (300, 250))

    def test_paths_with_spaces_and_other_letters(self):
        folder = os.path.join(self.tmp, "anzeige Größe")
        os.makedirs(folder)
        source = ad_psd(os.path.join(folder, "werbung datei.psd"))
        pictures, _, outputs = self.run_ok(source, sizes="240x240")
        self.assertTrue(os.path.isfile(outputs["layout"]["path"]))
        self.assertEqual(pictures["240x240.png"].size, (240, 240))

    def test_portrait_small_and_large_sources(self):
        path = os.path.join(self.tmp, "tall.psd")
        psd = PSDImage.new("RGBA", (200, 800))
        psd.create_pixel_layer(Image.new("RGBA", (200, 800), (12, 24, 48, 255)), name="background", left=0, top=0)
        psd.create_pixel_layer(Image.new("RGBA", (80, 200), (220, 70, 40, 255)), name="product", left=60, top=300)
        psd.create_pixel_layer(Image.new("RGBA", (160, 40), (255, 255, 255, 255)), name="headline", left=20, top=40)
        psd.create_pixel_layer(Image.new("RGBA", (40, 40), (240, 200, 40, 255)), name="logo", left=10, top=10)
        psd.create_pixel_layer(Image.new("RGBA", (90, 28), (40, 170, 110, 255)), name="button", left=50, top=740)
        psd.save(path)
        pictures, _, _ = self.run_ok(path, sizes="160x600")
        self.assertEqual(pictures["160x600.png"].size, (160, 600))
        huge = self.call(self.source, sizes="9000x100")["error"]["data"]
        self.assertEqual(huge["code"], "design.unsuitable")

    def test_flat_file_and_missing_background_are_refused(self):
        flat = os.path.join(self.tmp, "flat.psd")
        PSDImage.frompil(Image.new("RGB", (40, 40), "red")).save(flat)
        self.assertEqual(self.call(flat, sizes="200x200")["error"]["data"]["code"], "image.not-a-psd")
        path = os.path.join(self.tmp, "nobg.psd")
        ad_psd(path, skip=("background",))
        error = self.call(path, sizes="200x200")["error"]["data"]
        self.assertIn("background", error["message"])

    def test_two_runs_match_and_layout_file_is_written(self):
        first = self.run_ok(sizes="280x280")
        second_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, second_dir, ignore_errors=True)
        request = {"jsonrpc": "2.0", "id": 2, "method": "invoke", "params": {
            "capability": "design.layout.resize-set@1", "settings": {"sizes": "280x280"},
            "inputs": {"layered": {"path": self.source}}, "output_dir": second_dir}}
        self.tool.stdin.write(json.dumps(request) + "\n")
        self.tool.stdin.flush()
        reply = json.loads(self.tool.stdout.readline())
        with open(first[2]["archive"]["path"], "rb") as handle:
            one = handle.read()
        with open(reply["result"]["outputs"]["archive"]["path"], "rb") as handle:
            two = handle.read()
        self.assertEqual(one, two)
        with zipfile.ZipFile(io.BytesIO(one)) as archive:
            self.assertEqual({item.date_time for item in archive.infolist()}, {(1980, 1, 1, 0, 0, 0)})
        with open(first[2]["layout"]["path"], encoding="utf-8") as handle:
            data = json.load(handle)
        self.assertEqual(data["sizes"][0]["width"], 280)

    def test_two_layers_with_one_role_are_both_kept(self):
        path = os.path.join(self.tmp, "two.psd")

        def extra(psd):
            psd.create_pixel_layer(Image.new("RGBA", (200, 20), (255, 0, 255, 255)), name="subtitle", left=220, top=120)

        ad_psd(path, extra=extra)
        pictures, report, _ = self.run_ok(path, sizes="600x600")
        headline = next(layer for layer in report["sizes"][0]["layers"] if layer["role"] == "headline")
        self.assertEqual(headline["name"], "headline + subtitle")
        colors = [color for _, color in pictures["600x600.png"].getcolors(maxcolors=400000)]
        self.assertIn((255, 0, 255), colors)
        self.assertIn((255, 255, 255), colors)

    def test_the_same_shape_gets_the_same_layout_at_every_scale(self):
        _, report, _ = self.run_ok(sizes="1280x720 1920x1080")
        small, large = report["sizes"]
        for one, two in zip(small["layers"], large["layers"]):
            self.assertEqual(one["role"], two["role"])
            for key in ("x", "y", "width", "height"):
                self.assertAlmostEqual(one[key] * 1.5, two[key], delta=6)

    def test_names_with_spaces_and_short_words(self):
        self.assertEqual(resize_set.parse_roles("headline=Main Title logo=Mark"),
                         {"Main Title": "headline", "Mark": "logo"})
        self.assertIsNone(resize_set.infer_role("octagon", {}))
        self.assertEqual(resize_set.infer_role("CTA green", {}), "button")

    def test_algorithm_is_not_identity(self):
        pictures, report, _ = self.run_ok(sizes="500x200")
        self.assertEqual(pictures["500x200.png"].size, (500, 200))
        self.assertNotEqual(pictures["500x200.png"].size, (640, 640))
        product = next(layer for layer in report["sizes"][0]["layers"] if layer["role"] == "product")
        self.assertNotEqual((product["x"], product["y"]), (180, 180))

    def test_direct_solver_refuses_zero_sizes_and_keeps_uniform_scale(self):
        with self.assertRaises(resize_set.Unsuitable):
            resize_set.parse_sizes("")
        layers, _ = resize_set.load_layers(self.source, {})
        placed, dropped, safe = resize_set.layout_one(
            layers, (1080, 1080), 12, 0.06, "headline product logo button background", "button logo")
        self.assertEqual(dropped, [])
        for item in placed:
            self.assertAlmostEqual(item["scale_x"], item["scale_y"], delta=0.03)
            if item["role"] != "background":
                self.assertTrue(resize_set._inside(item["box"], safe))


if __name__ == "__main__":
    unittest.main()
