"""Circle-crop provider tests.

    .cw/envs/pillow/bin/python -I providers/pillow/tests/test_circle_crop.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def _open_copy(path):
    with Image.open(path) as im:
        im.load()
        return im.copy()


class CircleCropTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def png(self, name, image):
        path = os.path.join(self.dir, name)
        image.save(path, "PNG")
        return path

    def invoke(self, capability, settings=None, path=None):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": capability, "settings": settings or {},
            "inputs": {"image": {"path": path, "format": "png"}},
            "output_dir": self.dir,
        }}
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8", env=env).stdout
        return json.loads(out.splitlines()[0])

    def cut(self, image, settings=None, name="src.png"):
        path = self.png(name, image)
        response = self.invoke("image.geometry.circle-crop", settings or {}, path)
        self.assertIn("result", response, response)
        out = response["result"]["outputs"]["image"]
        self.assertEqual(out["format"], "png")
        return _open_copy(out["path"]), out

    def split_picture(self):
        image = Image.new("RGB", (120, 80), (20, 40, 200))
        ImageDraw.Draw(image).rectangle((0, 0, 39, 79), fill=(220, 30, 30))
        ImageDraw.Draw(image).rectangle((80, 0, 119, 79), fill=(30, 180, 40))
        return image

    def test_feather_reaches_flat_sides_of_a_badge(self):
        image = Image.new("RGB", (128, 128), "red")
        soft, _ = self.cut(image, {"shape": "rounded-square", "feather": 8}, "badge.png")
        for xy in ((0, 64), (127, 64), (64, 0), (64, 127)):
            self.assertTrue(100 < soft.getpixel(xy)[3] < 175)
        self.assertEqual(soft.getpixel((64, 64))[3], 255)

    def test_circle_keeps_the_middle_and_clears_the_corners(self):
        out, props = self.cut(Image.new("RGB", (80, 60), (30, 90, 180)))
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.size, (60, 60))
        self.assertEqual(out.getpixel((0, 0))[3], 0)
        self.assertEqual(out.getpixel((59, 0))[3], 0)
        cx, cy = 30, 30
        self.assertEqual(out.getpixel((cx, cy))[3], 255)
        self.assertEqual(out.getpixel((cx, cy))[:3], (30, 90, 180))
        self.assertEqual((props["props"]["width"], props["props"]["height"]), (60, 60))

    def test_rounded_square_keeps_the_near_corner_a_circle_cuts_away(self):
        source = Image.new("RGB", (64, 64), (40, 40, 40))
        circle, _ = self.cut(source, {"shape": "circle", "diameter": 64}, "circle.png")
        square, _ = self.cut(source, {"shape": "rounded-square", "diameter": 64, "corner_radius": 6}, "square.png")
        self.assertEqual(circle.getpixel((3, 3))[3], 0)
        self.assertEqual(square.getpixel((3, 3))[3], 255)
        self.assertEqual(square.getpixel((32, 32))[:3], (40, 40, 40))

    def test_ellipse_is_wider_than_it_is_tall(self):
        out, _ = self.cut(Image.new("RGB", (120, 80), (10, 80, 160)), {
            "shape": "ellipse", "width": 100, "height": 40,
        })
        self.assertEqual(out.size, (100, 40))
        self.assertEqual(out.getpixel((50, 20))[3], 255)
        self.assertEqual(out.getpixel((2, 2))[3], 0)
        self.assertEqual(out.getpixel((97, 2))[3], 0)
        self.assertGreater(out.getpixel((8, 20))[3], 200)

    def test_ring_paints_the_rim_in_the_chosen_colour(self):
        out, _ = self.cut(Image.new("RGB", (80, 80), (12, 12, 12)), {
            "diameter": 80, "border_width": 6, "border_color": "#FFCC00",
        })
        rim = out.getpixel((40, 2))
        self.assertGreater(rim[3], 200)
        self.assertGreater(rim[0], 200)
        self.assertGreater(rim[1], 160)
        self.assertLess(rim[2], 40)
        self.assertEqual(out.getpixel((40, 40))[:3], (12, 12, 12))

    def test_point_focus_takes_the_left_or_right_side(self):
        source = self.split_picture()
        left, _ = self.cut(source, {"focus": "point", "center_x": 0.15, "center_y": 0.5, "diameter": 40}, "left.png")
        right, _ = self.cut(source, {"focus": "point", "center_x": 0.85, "center_y": 0.5, "diameter": 40}, "right.png")
        centre, _ = self.cut(source, {"focus": "centre", "diameter": 40}, "mid.png")
        self.assertEqual(left.getpixel((20, 20))[:3], (220, 30, 30))
        self.assertEqual(right.getpixel((20, 20))[:3], (30, 180, 40))
        self.assertEqual(centre.getpixel((20, 20))[:3], (20, 40, 200))

    def test_feather_softens_the_edge(self):
        hard, _ = self.cut(Image.new("RGB", (80, 80), (90, 20, 20)), {"diameter": 80, "feather": 0}, "hard.png")
        soft, _ = self.cut(Image.new("RGB", (80, 80), (90, 20, 20)), {"diameter": 80, "feather": 8}, "soft.png")
        self.assertEqual(hard.getpixel((3, 3))[3], 0)
        edge = soft.getpixel((3, 3))[3]
        self.assertGreater(edge, 5)
        self.assertLess(edge, 80)

    def test_background_and_padding_fill_the_canvas(self):
        out, _ = self.cut(Image.new("RGB", (50, 50), (8, 8, 8)), {
            "diameter": 40, "padding": 10, "background": "#112233",
        })
        self.assertEqual(out.size, (60, 60))
        self.assertEqual(out.getpixel((0, 0)), (17, 34, 51, 255))
        self.assertEqual(out.getpixel((30, 30))[:3], (8, 8, 8))

    def test_transparent_png_keeps_a_clear_surround(self):
        out, _ = self.cut(Image.new("RGB", (48, 48), (1, 2, 3)), {"padding": 4, "background": "transparent"})
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.getpixel((0, 0))[3], 0)
        self.assertEqual(out.getpixel((out.size[0] // 2, out.size[1] // 2))[3], 255)

    def test_rejects_bad_settings(self):
        path = self.png("src.png", Image.new("RGB", (48, 48), (10, 10, 10)))
        for settings in ({"center_x": 2}, {"shape": "star"}, {"border_width": 90}, {"focus": "face"}):
            with self.subTest(settings=settings):
                response = self.invoke("image.geometry.circle-crop", settings, path)
                self.assertIn("error", response)

    def test_source_alpha_survives_the_cut_on_clear_and_solid_backgrounds(self):
        clear = Image.new("RGBA", (64, 64), (200, 40, 40, 255))
        clear.putpixel((32, 32), (200, 40, 40, 0))
        clear.putpixel((32, 33), (200, 40, 40, 128))
        for background in ("transparent", "#112233"):
            with self.subTest(background=background):
                out, _ = self.cut(clear, {"diameter": 64, "background": background}, f"alpha-{background}.png")
                hidden = out.getpixel((32, 32))
                half = out.getpixel((32, 33))
                if background == "transparent":
                    self.assertEqual(hidden[3], 0)
                    self.assertAlmostEqual(half[3], 128, delta=2)
                else:
                    self.assertEqual(hidden[:3], (17, 34, 51))
                    self.assertEqual(hidden[3], 255)
                    self.assertGreater(half[0], 80)
                    self.assertLess(half[0], 140)
                feathered, _ = self.cut(clear, {
                    "diameter": 64, "feather": 8, "background": background,
                }, f"feather-{background}.png")
                edge = feathered.getpixel((3, 3))
                if background == "transparent":
                    self.assertGreater(edge[3], 5)
                    self.assertLess(edge[3], 80)
                else:
                    self.assertEqual(edge[3], 255)
                    self.assertNotEqual(edge[:3], (200, 40, 40))
                    self.assertNotEqual(edge[:3], (17, 34, 51))

    def test_border_never_picks_up_hidden_color_from_clear_pixels(self):
        for shape in ("circle", "rounded-square", "ellipse"):
            settings = {"shape": shape, "border_width": 4}
            with self.subTest(shape=shape):
                red, _ = self.cut(Image.new("RGBA", (140, 140), (255, 0, 0, 0)), settings)
                blue, _ = self.cut(Image.new("RGBA", (140, 140), (0, 0, 255, 0)), settings)
                self.assertTrue(red.getbbox())
                self.assertTrue(red.tobytes() == blue.tobytes())

    def test_is_deterministic(self):
        path = self.png("src.png", Image.new("RGB", (64, 64), (200, 40, 40)))
        a = self.invoke("image.geometry.circle-crop", {"shape": "ellipse"}, path)["result"]["outputs"]["image"]["path"]
        b = self.invoke("image.geometry.circle-crop", {"shape": "ellipse"}, path)["result"]["outputs"]["image"]["path"]
        with open(a, "rb") as fa, open(b, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


if __name__ == "__main__":
    unittest.main()
