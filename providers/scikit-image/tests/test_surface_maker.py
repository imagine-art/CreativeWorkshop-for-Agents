"""Tests for the surfaces that are drawn from colours. They look at the finished pictures."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
STYLES = ("bricks", "tiles", "planks", "flagstones", "terrazzo", "marble", "plaster", "woven")
sys.path.insert(0, os.path.dirname(ADAPTER))
import surface_maker  # noqa: E402

MAPS = ("color", "normal", "height", "roughness", "occlusion")
RED, GREEN, WHITE = "#b03020", "#208040", "#f0f0f0"


class SurfaceMakerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def make(self, colors=(RED, WHITE), size=256, **settings):
        """{map: pixels}, or the error message. `colors` is a list, or the text of a palette file."""
        path = os.path.join(self.tmp, "my.palette")
        with open(path, "w", encoding="utf-8") as f:
            f.write(colors if isinstance(colors, str) else json.dumps({"colors": [{"hex": code} for code in colors]}))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "material.generate.procedural@1", "settings": {"size": size, **settings},
            "inputs": {"palette": {"path": path}}, "output_dir": self.tmp}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"]
        made = {}
        for name, item in reply["result"]["outputs"].items():
            self.assertEqual((item["props"]["width"], item["props"]["height"]), (size, size))
            with Image.open(item["path"]) as picture:
                made[name] = np.asarray(picture).astype(float)
        return made

    @staticmethod
    def is_red(color):
        return color[..., 0] - color[..., 1] > 60

    def test_every_style_repeats_without_a_seam(self):
        for style in STYLES:
            for count in (2, 5):
                made = self.make((RED, GREEN, WHITE), style=style, count=count, wear=0.6)
                self.assertEqual(tuple(made), MAPS)
                for name, picture in made.items():
                    for axis in (0, 1):
                        with self.subTest(style=style, count=count, map=name, axis=axis):
                            steps = np.abs(np.roll(picture, -1, axis) - picture)
                            steps = steps.mean(axis=tuple(i for i in range(picture.ndim) if i != axis))
                            # the step over the edge is one like the others
                            self.assertLessEqual(steps[-1], steps[:-1].max() * 1.3 + 1e-9)

    def test_light_and_shade_go_on_over_the_edge(self):
        """The maps are those of the relief also when it is seen from half a picture further."""
        made = self.make(style="tiles", count=4, joint=0.5)
        turned = np.roll(made["height"] / 65535, (128, 128), (0, 1))
        normal = (surface_maker._normals(turned, 1, "nearest") + 1) / 2 * 255
        shade = surface_maker._hollows(turned, "nearest") * 255
        for wanted, found in ((normal, made["normal"]), (shade, made["occlusion"])):
            found = np.roll(found, (128, 128), (0, 1))
            self.assertLess(np.abs(found - wanted)[64:192, 64:192].max(), 2)

    def test_stones_know_their_neighbours_over_the_edge(self):
        for count in (2, 3, 6):
            points = np.random.default_rng(count).random((count * count, 2))
            which, edge = surface_maker._stones(40, points)
            around = np.concatenate([points + (y, x) for y in range(-2, 3) for x in range(-2, 3)])
            for row, column in np.ndindex(40, 40):
                place = (np.array((row, column)) + 0.5) / 40
                apart = around - place
                far = (apart ** 2).sum(axis=1)
                own = far.argmin()
                others = np.arange(len(around)) != own
                wanted = ((far[others] - far[own]) / 2 / np.linalg.norm(apart[others] - apart[own], axis=1)).min()
                self.assertEqual(which[row, column], own % len(points))
                self.assertAlmostEqual(edge[row, column], wanted, places=5)

    def test_the_number_of_bricks(self):
        for style, count, rows in (("bricks", 3, 8), ("bricks", 4, 12), ("tiles", 5, 5)):
            with self.subTest(style=style, count=count):
                color = self.make(style=style, count=count, wear=0, variation=0, joint=0.5)["color"]
                red = self.is_red(color)
                along = red[int(128 / rows)]                    # the middle of the first row
                self.assertEqual((along != np.roll(along, 1)).sum(), 2 * count)
                full = red.mean(axis=1) < 0.1                   # rows of pixels with nothing but joint
                self.assertEqual((full & ~np.roll(full, 1)).sum(), rows)

    def test_colours_come_from_the_palette(self):
        for style in STYLES:
            with self.subTest(style=style):
                color = self.make(("#808080", "#808080"), style=style, count=3, variation=0)["color"]
                self.assertLess((color.max(axis=2) - color.min(axis=2)).max(), 2)      # no tint of its own
                self.assertLess(np.abs(np.median(color) - 128), 10)
        color = self.make((RED, GREEN, WHITE), style="tiles", variation=0, wear=0)["color"]
        middles = color[32::64, 32::64].reshape(-1, 3)
        reds = (np.abs(middles - (0xb0, 0x30, 0x20)).max(axis=1) < 16).sum()
        greens = (np.abs(middles - (0x20, 0x80, 0x40)).max(axis=1) < 16).sum()
        self.assertEqual((reds, greens), (8, 8))

    def test_which_colour_goes_into_the_joints(self):
        colors = ("#404040", "#b03020", "#f0f0f0", "#909090")
        for pick, value in (("first", 0x40), ("last", 0x90), ("darkest", 0x40), ("lightest", 0xf0)):
            with self.subTest(pick=pick):
                color = self.make(colors, style="tiles", joint=1, variation=0, wear=0, joint_color=pick)["color"]
                self.assertLess(np.abs(color[0, 32::64].mean(axis=0) - value).max(), 12)
        one = self.make((RED,), style="bricks", variation=0, wear=0)["color"]
        self.assertGreater(np.ptp(one[..., 0]), 60)             # with one colour, the joints are a darker one
        self.assertGreater(np.ptp(self.make(("#000000",), style="bricks")["color"]), 60)

    def test_relief_and_light_agree(self):
        made = self.make(style="tiles", wear=0, joint=0.6)
        joint, middle = (0, 32), (32, 32)
        self.assertGreater(made["height"][middle], made["height"][joint] + 20000)
        self.assertLess(made["occlusion"][joint], made["occlusion"][middle] - 20)
        self.assertGreater(made["roughness"][joint], made["roughness"][middle] + 60)
        normal = made["normal"]
        top, bottom = normal[2:6, 32, 1].max(), normal[58:62, 32, 1].min()
        self.assertGreater(top, 150)                            # the upper rim looks up
        self.assertLess(bottom, 105)
        self.assertGreater(normal[32, 58:62, 0].max(), 150)     # and the right one to the right
        down = self.make(style="tiles", wear=0, joint=0.6, green="down")["normal"]
        self.assertLessEqual(np.abs(down[..., 1] - (255 - normal[..., 1])).max(), 1)
        flat = self.make(style="tiles", depth=0)["normal"]
        self.assertLessEqual(np.abs(flat - (128, 128, 255)).max(), 1)

    def test_the_settings_do_what_they_say(self):
        def red(**settings):
            return self.is_red(self.make(count=3, variation=0, **settings)["color"]).mean()

        for style in ("bricks", "tiles", "planks", "flagstones", "terrazzo", "woven"):
            with self.subTest(style=style):
                self.assertGreater(red(style=style, joint=0.1), red(style=style, joint=1) + 0.02)
        for style, least in (("bricks", 0.35), ("tiles", 0.5), ("planks", 0.7), ("flagstones", 0.4), ("woven", 0.5)):
            with self.subTest(style=style, joint=1):
                self.assertGreater(red(style=style, joint=1), least)
        for style in ("terrazzo", "marble", "plaster"):             # all of a floor shines when it is polished
            with self.subTest(style=style, polish=1):
                self.assertLess(np.percentile(self.make(style=style, polish=1)["roughness"], 99), 70)
        rough = [self.make(style="flagstones", polish=value)["roughness"].mean() for value in (0, 0.5, 1)]
        self.assertTrue(rough[0] > rough[1] + 20 > rough[2] + 40, rough)
        even, mixed = (self.make((RED,), style="tiles", variation=value)["color"][32::64, 32::64, 0].std() for value in (0, 1))
        self.assertGreater(mixed, even + 5)
        new, old = (self.make(style="bricks", wear=value)["height"] for value in (0, 1))
        self.assertGreater(np.abs(old - new).mean(), 500)

    def test_small_and_large_pieces_are_equally_steep(self):
        for style in ("bricks", "tiles", "flagstones", "woven"):
            with self.subTest(style=style):
                few, many = (self.make(size=1024, style=style, count=count, wear=0) for count in (3, 12))
                steep = [np.percentile(255 - made["normal"][..., 2], 90) for made in (few, many)]
                self.assertLess(abs(steep[0] - steep[1]), 25, steep)
                self.assertGreater(np.percentile(many["occlusion"], 5), 25)

    def test_threads_go_over_and_under(self):
        made = self.make((RED, GREEN, "#000000"), style="woven", count=2, wear=0, variation=0, joint=0.4)
        color = made["color"]
        across, down = color[16], color[:, 16]                      # along the middle of a thread in each direction
        self.assertGreater(across.max(axis=1).min(), 90)            # nowhere does the ground show
        self.assertGreater(down.max(axis=1).min(), 90)
        self.assertEqual({bool(red) for red in self.is_red(across)}, {True, False})
        self.assertLess(color[0, 0].max(), 40)                      # only in the holes between four threads
        many = self.make((RED, GREEN, "#2040c0", "#e0c020", "#000000"), style="woven", count=2, variation=0)["color"]
        for wanted in ((0xb0, 0x30, 0x20), (0x20, 0x80, 0x40), (0x20, 0x40, 0xc0), (0xe0, 0xc0, 0x20)):
            self.assertGreater((np.abs(many - wanted).max(axis=2) < 20).mean(), 0.05)

    def test_marble_always_has_veins(self):
        for seed in range(12):
            color = self.make((WHITE, "#000000"), size=128, style="marble", count=2, seed=seed, variation=0)["color"]
            self.assertLess(color.min(), 130, seed)

    def test_every_setting_at_its_ends(self):
        for style in STYLES:
            for end in (0, 1):
                with self.subTest(style=style, end=end):
                    made = self.make((RED, GREEN, WHITE), size=400 if end else 64, style=style, count=24 if end else 2, joint=end, wear=end,
                                     polish=end, variation=end, depth=10 * end)
                    self.assertEqual(tuple(made), MAPS)
                    self.assertGreater(np.ptp(made["color"]), 0)

        for style in ("bricks", "woven"):
            self.assertIn("pixels small", self.make(size=64, style=style, count=24))

    def test_a_seed_gives_the_same_surface_in_every_size(self):
        for style in STYLES:
            with self.subTest(style=style):
                small = self.make((RED, GREEN, WHITE), size=128, style=style, count=2, seed=7)["color"]
                large = self.make((RED, GREEN, WHITE), size=512, style=style, count=2, seed=7)["color"]
                large = large.reshape(128, 4, 128, 4, 3).mean(axis=(1, 3))
                self.assertLess(np.abs(small - large).mean(), 9)
                again = self.make((RED, GREEN, WHITE), size=128, style=style, count=2, seed=7)["color"]
                self.assertTrue((again == small).all())
                other = self.make((RED, GREEN, WHITE), size=128, style=style, count=2, seed=8)["color"]
                self.assertGreater(np.abs(other - small).max(), 9)

    def test_palette_files(self):
        wanted = self.make((RED, WHITE))["color"]
        for text in ('{"colors": ["#b03020", "f0f0f0"]}', '["#B03020", "#F0F0F0FF"]',
                     '\ufeff{"colors": [{"rgb": [176, 48, 32]}, {"hex": "#f0f0f0", "rgb": [1, 2, 3]}]}',
                     "GIMP Palette\nName: Wall 2\nColumns: 2\n#\n176  48  32\tBrick\n240 240 240\n"):
            with self.subTest(text=text):
                self.assertTrue((self.make(text)["color"] == wanted).all())
        self.assertTrue((self.make('["red", "white"]')["color"] == self.make(("#ff0000", "#ffffff"))["color"]).all())
        for text, message in (("", "not a palette"), ("hello", "not a palette"), ("{}", "no colours"), ("7", "no colours"),
                              ('{"colors": []}', "no colours"), ("GIMP Palette\n#\n", "no colours"),
                              ('{"colors": "red"}', "no colours"), ('{"colors": ["brick red"]}', "brick red"),
                              ('{"colors": [{"rgb": [1, null, 3]}]}', "cannot be read"),
                              ('{"colors": [{"rgb": [NaN, 1, 2]}]}', "cannot be read"), ('{"colors": [{"rgb": [true, 1, 2]}]}', "cannot be read"), ('{"colors": [null]}', "cannot be read")):
            with self.subTest(text=text):
                self.assertIn(message, self.make(text))


if __name__ == "__main__":
    unittest.main()
