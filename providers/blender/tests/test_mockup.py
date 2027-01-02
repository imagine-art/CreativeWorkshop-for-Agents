"""Tests of the product pictures. They run inside the tool's own isolated environment, together with test_adapter.py.

    .cw/envs/blender/bin/python -I providers/blender/tests/test_mockup.py
"""
import colorsys
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import adapter  # noqa: E402

SETTINGS = {"product": "mug", "color": "auto", "fit": "auto", "size": 0, "view": "best", "background": "auto", "shadow": False, "width": 16, "height": 16}
FIRM = ("mug", "cup", "can", "bottle", "box", "bag", "book", "card", "phone", "laptop", "monitor", "poster", "billboard")
SEWN = ("shirt", "tote", "duffel")
PRODUCTS = FIRM + SEWN
ROUND, SHAPED = ("mug", "cup", "can", "bottle"), ("box", "bag", "book", "card", "poster", "billboard")
RED, GREEN, BLUE, YELLOW = (220, 30, 30), (30, 170, 60), (30, 60, 210), (235, 200, 30)


def quarters(width, height, mode="RGB"):
    """Red and green above, blue and yellow below."""
    picture = Image.new("RGB", (width, height), RED)
    picture.paste(GREEN, (width // 2, 0, width, height))
    picture.paste(BLUE, (0, height // 2, width // 2, height))
    picture.paste(YELLOW, (width // 2, height // 2, width, height))
    return picture.convert(mode)


def logo(colour=RED, size=(200, 200), room=0):
    """A square of one colour on nothing, with this much empty room around it."""
    picture = Image.new("RGBA", (size[0] + 2 * room, size[1] + 2 * room), (0, 0, 0, 0))
    picture.paste((*colour, 255), (room, room, room + size[0], room + size[1]))
    ImageDraw.Draw(picture).rectangle((room, room, room + size[0] // 4, room + size[1] // 4), (0, 0, 0, 0))        # a corner is missing
    return picture


def where(picture, colour, within=0.06):
    """The spots of this hue in a picture."""
    pixels = np.asarray(picture.convert("RGBA"), float) / 255
    hue = colorsys.rgb_to_hsv(*(value / 255 for value in colour))[0]
    high, low = pixels[..., :3].max(2), pixels[..., :3].min(2)
    spread = np.maximum(high - low, 1e-6)
    red, green, blue = (pixels[..., axis] for axis in range(3))
    turn = np.where(high == red, (green - blue) / spread % 6, np.where(high == green, (blue - red) / spread + 2, (red - green) / spread + 4)) / 6
    return (np.abs((turn - hue + 0.5) % 1 - 0.5) < within) & (high - low > 0.25) & (pixels[..., 3] > 0.9)


def middle(spots):
    down, across = np.nonzero(spots)
    return across.mean(), down.mean()


class MockupTests(unittest.TestCase):
    fallen = {}

    @classmethod
    def setUpClass(cls):
        """Fabric that is cut the same falls the same, so the tests let it fall only once."""
        adapter._load_blender()
        import cloth        # needs Blender
        fall = cloth.drape

        def drape(mesh, seams, body, *rest, **feel):
            cut = np.array([corner.co for corner in mesh.verts]).tobytes()
            if cut in cls.fallen:
                adapter.bpy.data.objects.remove(body)
            else:
                cls.fallen[cut] = fall(mesh, seams, body, *rest, **feel)
            return cls.fallen[cut].copy()

        quick = mock.patch.object(cloth, "drape", drape)
        quick.start()
        cls.addClassCleanup(quick.stop)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="{shot} #1 ")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def save(self, design, name="design.png", **how):
        path = os.path.join(self.tmp, name)
        design.save(path, **how)
        return path

    def make(self, design, **settings):
        path = design if isinstance(design, str) else self.save(design)
        made = adapter.make_mockup(path, {**SETTINGS, **settings}, self.tmp)
        with Image.open(made["image"]["path"]) as picture:
            return made, picture.copy()

    def model(self, design, **settings):
        """The finished 3D model: its points, the picture on it, and the measured width and height of that picture in metres.
        It is looked at as soon as it is there, without waiting for a photo of it."""
        class Seen(Exception):
            pass

        def look(path, *_):
            seen.append(self.measure(path))
            raise Seen

        seen = []
        with mock.patch.object(adapter, "_stage", look), self.assertRaises(Seen):
            self.make(design, **settings)
        return seen[0]

    def measure(self, path):
        adapter.bpy.ops.wm.read_factory_settings(use_empty=True)
        adapter._open(path, "y")
        everything, areas = [], []
        for thing, points in adapter._surfaces():
            everything.append(points)
            mesh = thing.data
            for number, slot in enumerate(thing.material_slots):
                if slot.material.name != "artwork" or thing.name == "card.027":
                    continue
                spots = np.array([face.loop_indices[:3] for face in mesh.polygons if face.material_index == number])
                flat = adapter._read(mesh.uv_layers[0].uv, "vector", np.float32, 2)[spots].astype(float)
                solid = points[adapter._read(mesh.loops, "vertex_index", np.int32)[spots]]
                # How far one steps on the product for a whole step across and up the picture, from every triangle.
                steps = np.linalg.solve(flat[:, 1:] - flat[:, :1], solid[:, 1:] - solid[:, :1])
                self.assertLess(np.abs(flat.reshape(-1, 2).min(0)).max() + np.abs(flat.reshape(-1, 2).max(0) - 1).max(), 1e-4)          # from edge to edge
                size = np.linalg.norm(np.cross(solid[:, 1] - solid[:, 0], solid[:, 2] - solid[:, 0]), axis=1)
                areas.append(np.linalg.norm(steps, axis=2)[size > size.max() / 3])      # not the narrow strips of a fold
                if len(areas) == 1:
                    picture = next(node.image for node in slot.material.node_tree.nodes if node.type == "TEX_IMAGE")
                    pixels = np.empty(len(picture.pixels), np.float32)
                    picture.pixels.foreach_get(pixels)
                    pixels = pixels.reshape(picture.size[1], picture.size[0], 4)[::-1]
        self.assertTrue(areas)
        return np.concatenate(everything), Image.fromarray((pixels * 255).round().astype(np.uint8)), areas[0]

    def refused(self, code, design, **settings):
        with self.assertRaises(adapter.Stop) as caught:
            self.make(design, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)

    def test_every_product_shows_the_design_the_right_way_round(self):
        design = self.save(quarters(300, 300))
        for product in PRODUCTS:
            with self.subTest(product):
                fit = "fill" if product in SEWN else "auto"         # the same cut as below, so that it falls only once
                _, picture = self.make(design, product=product, view="front", fit=fit, color="#ffffff", background="transparent", width=128, height=128)
                red, green, blue, yellow = (middle(where(picture, colour)) for colour in (RED, GREEN, BLUE, YELLOW))
                for left, right in ((red, green), (blue, yellow)):
                    self.assertGreater(right[0] - left[0], 8)
                    self.assertLess(abs(right[1] - left[1]), 4)
                for above, below in ((red, blue), (green, yellow)):
                    self.assertGreater(below[1] - above[1], 6)
                    self.assertLess(abs(below[0] - above[0]), 4)

    def test_the_design_keeps_its_proportions(self):
        for product in FIRM:
            for size, fit in (((400, 300), "whole"), ((300, 500), "auto"), ((900, 200), "around")):
                with self.subTest(product=product, size=size, fit=fit):
                    _, picture, steps = self.model(Image.new("RGB", size, RED), product=product, fit=fit, color="#0000ff")
                    self.assertLess(np.ptp(steps[:, 1]) / steps[:, 1].mean(), 0.01)
                    if (product, fit) != ("cup", "around"):         # it is wider at the top
                        self.assertLess(np.ptp(steps[:, 0]) / steps[:, 0].mean(), 0.01)
                    left, top, right, bottom = Image.fromarray(where(picture, RED)).getbbox()
                    wide, high = (right - left) / picture.width * steps[:, 0].mean(), (bottom - top) / picture.height * steps[:, 1].mean()
                    if fit == "around":
                        self.assertEqual((left, right), (0, picture.width))
                    self.assertAlmostEqual(wide / high / (size[0] / size[1]), 1, delta=0.012)

    def test_products_have_their_real_size(self):
        for product, across, high in (("mug", 0.1171, 0.095), ("cup", 0.0914, 0.118), ("can", 0.058, 0.1453), ("bottle", 0.073, 0.2572),
                                      ("phone", 0.0723, 0.1475), ("laptop", 0.312, 0.2146), ("box", 0.15, 0.2), ("monitor", 0.6117, 0.4832)):
            with self.subTest(product):
                points, _, _ = self.model(logo(), product=product)
                size = np.ptp(points, 0)
                self.assertAlmostEqual(size[0], across, delta=0.0006)
                self.assertAlmostEqual(size[2], high, delta=0.0006)
                self.assertAlmostEqual(points[:, 2].min(), 0, delta=0.0003)
        for size, across, high in (((600, 300), 6, 3), ((500, 140), 8.018, 2.245)):          # 18 square metres
            _, _, steps = self.model(Image.new("RGB", size, RED), product="billboard")
            self.assertLess(np.abs(steps.mean(0) - (across, high)).max(), 0.002)

    def test_fabric_bends_but_hardly_stretches_the_design(self):
        import cloth        # needs Blender
        cut, hair = cloth.cut, np.random.default_rng(1)

        def nudged(mesh, *rest):            # on another computer the smallest differences add up to other folds
            rim = cut(mesh, *rest)
            for corner in mesh.verts:
                corner.co.y += hair.normal(0, 1e-6)
            return rim

        for product, size, wide, tall, print_size in (("shirt", (200, 500), 0.720, 0.700, (0.19, 0.38)), ("tote", (200, 500), 0.365, 0.635, None),
                                                      ("duffel", (500, 200), 0.575, 0.390, None)):
            with self.subTest(product=product, size=size), mock.patch.object(cloth, "cut", nudged if product == "shirt" else cut):
                design = quarters(*size)
                ImageDraw.Draw(design).rectangle((0, 0, size[0] - 1, size[1] - 1), outline=(0, 0, 0), width=6)
                points, picture, steps = self.model(design, product=product, color="#ffffff")
                self.assertLess(np.abs(np.ptp(points, 0)[[0, 2]] - (wide, tall)).max(), 0.012)
                self.assertAlmostEqual(points[:, 2].min(), 0, delta=0.0003)
                dark, drawn = (np.asarray(picture.convert("RGB")).min(2) < 200), np.asarray(picture.convert("RGB")).max(2) < 90
                left, top, right, bottom = Image.fromarray(dark).getbbox()
                self.assertAlmostEqual(left + right, picture.width, delta=2)
                self.assertAlmostEqual(top + bottom, picture.height, delta=2)
                for edge in (drawn[top + 2, left + 2:right - 2], drawn[bottom - 3, left + 2:right - 2], drawn[top + 2:bottom - 2, left + 2],
                             drawn[top + 2:bottom - 2, right - 3]):
                    self.assertTrue(edge.all())         # nothing is cut off
                typical = np.median(steps, 0)
                across, high = np.multiply(typical, ((right - left) / picture.width, (bottom - top) / picture.height))
                self.assertAlmostEqual(across / high / (size[0] / size[1]), 1, delta=0.02)
                self.assertGreater((np.abs(steps / typical - 1).max(1) < 0.1).mean(), 0.96 if product == "shirt" else 0.999)
                if print_size:
                    self.assertLess(np.abs(typical / print_size - 1).max(), 0.015)
                    self.assertGreater((np.abs(steps / print_size - 1).max(1) < 0.1).mean(), 0.96)

    def test_a_tote_is_made_of_natural_cotton(self):
        for colour, settings, cotton in ((RED, {}, (241, 235, 222)), (RED, {"color": "#ffffff"}, (255, 255, 255)), ((250, 240, 200), {}, (34, 32, 40))):
            _, picture, _ = self.model(logo(colour, room=50), product="tote", fit="fill", **settings)
            self.assertLess(np.abs(np.array(picture.convert("RGB").getpixel((3, picture.height // 2))) - cotton).max(), 2)

    def test_what_hangs_does_not_touch_the_ground(self):
        design, dark = self.save(logo()), []
        adapter._load_blender()
        import products     # needs Blender
        for far in (products.FLOATING["tote"], 0):
            with mock.patch.dict(products.FLOATING, tote=far):
                _, picture = self.make(design, product="tote", view="front", fit="fill", background="transparent", shadow=True, width=64, height=64)
            alpha = np.asarray(picture.getchannel("A")).astype(int)
            dark.append(alpha[np.nonzero((alpha > 250).any(1))[0].max() + 1].max())
        self.assertLess(dark[0], dark[1] - 10)

    def test_flat_products_take_the_shape_of_the_design(self):
        sizes = {"bag": ((300, 330), (330, 300)), "card": ((300, 180), (180, 300)), "billboard": ((600, 300), (360, 200), (500, 140))}
        for product in SHAPED:
            for size in sizes.get(product, ((400, 300), (300, 400), (350, 250))):
                with self.subTest(product=product, size=size):
                    _, picture, steps = self.model(Image.new("RGB", size, RED), product=product, color="#0000ff")
                    self.assertAlmostEqual(steps[:, 0].mean() / steps[:, 1].mean() / (size[0] / size[1]), 1, delta=0.01)
                    self.assertTrue(where(picture, RED).all())

    def test_a_design_is_only_cut_when_asked(self):
        def seen(size, product, **settings):
            """Whether the sides and the ends of a design with a line along its edge are there."""
            design = Image.new("RGB", size, RED)
            ImageDraw.Draw(design).rectangle((0, 0, size[0] - 1, size[1] - 1), outline=GREEN, width=size[1] // 20)
            _, picture, _ = self.model(design, product=product, color="#0000ff", **settings)
            green = where(picture, GREEN)
            return green[picture.height // 2].any(), green[:, picture.width // 2].any()

        self.assertEqual(seen((300, 500), "phone", fit="fill"), (False, True))       # its sides are cut
        self.assertEqual(seen((300, 1000), "phone", fit="fill"), (True, False))
        for product in FIRM:
            for size in ((500, 100), (100, 500), (300, 300)):
                with self.subTest(product=product, size=size):
                    self.assertEqual(seen(size, product), (True, True))

    def test_the_design_sits_in_the_middle(self):
        for product in FIRM:
            for size in ((500, 100), (100, 500)):
                with self.subTest(product=product, size=size):
                    _, picture, _ = self.model(quarters(*size), product=product, color="#ffffff")
                    left, top, right, bottom = Image.fromarray(np.asarray(picture.convert("RGB")).min(2) < 200).getbbox()
                    self.assertAlmostEqual(left + right, picture.width, delta=2)
                    self.assertAlmostEqual(top + bottom, picture.height, delta=2)
                    shares = [where(picture, colour).sum() for colour in (RED, GREEN, BLUE, YELLOW)]
                    self.assertLess(max(shares) / min(shares), 1.03)

    def test_wide_designs_go_around_and_fit_and_size_do_as_they_say(self):
        def share(shape, product, **settings):
            _, picture, steps = self.model(Image.new("RGB", shape, RED), product=product, color="#0000ff", **settings)
            left, top, right, bottom = Image.fromarray(where(picture, RED)).getbbox()
            return steps[:, 0].mean(), (right - left) / picture.width, (bottom - top) / picture.height

        whole = {"mug": 300 / 360 * np.pi * 0.082, "can": np.pi * 0.058, "bottle": np.pi * 0.073}
        for product, side in whole.items():
            with self.subTest(product):
                self.assertAlmostEqual(share((1600, 300), product, fit="around")[0], side, delta=0.0002)
                self.assertLess(share((1600, 300), product, fit="whole")[0], side / 2)
        striped = Image.new("RGB", (3000, 800), RED)
        striped.paste(GREEN, (0, 0, 3000, 400))
        for product, ratio in (("mug", 2.8), ("cup", 3.1), ("can", 1.5), ("bottle", 1.85)):
            with self.subTest(product):
                _, front, _ = self.model(striped.resize((int(ratio * 0.9 * 500), 500)), product=product)
                _, around, _ = self.model(striped.resize((int(ratio * 1.05 * 500), 500)), product=product)
                self.assertGreater(around.width / around.height, 1.3 * front.width / front.height)
        faint = Image.new("RGB", (1560, 1000), (20, 160, 145))
        for left in range(0, 1560, 120):
            faint.paste((40, 170, 158), (left, 0, left + 60, 1000))
        self.assertAlmostEqual(self.model(faint, product="can")[2][:, 0].mean(), whole["can"], delta=0.0002)        # not a logo on one colour
        self.assertAlmostEqual(share((300, 300), "poster", size=0.4, fit="whole")[1], 0.4, delta=0.01)
        self.assertAlmostEqual(share((300, 300), "poster", size=0.4)[1], 0.4, delta=0.01)
        self.assertEqual(share((300, 300), "poster", size=0.4, fit="fill")[1:], (1, 1))

    def test_a_design_that_nearly_fits_is_shown_to_its_edge(self):
        """Such as a screenshot of another phone. Each has a red line along its edge."""
        for product, size, line in (("phone", (1080, 2400), 20), ("laptop", (3024, 1964), 20), ("monitor", (1920, 1120), 10),
                                    ("can", (1520, 1000), 20), ("mug", (1000, 1040), 20)):
            design = Image.new("RGB", size, (20, 22, 30))
            draw = ImageDraw.Draw(design)
            draw.rectangle((0, 0, size[0] - 1, size[1] - 1), outline=RED, width=line)
            draw.ellipse((size[0] // 4, size[1] // 4, size[0] * 3 // 4, size[1] * 3 // 4), fill=GREEN)
            with self.subTest(product=product, size=size):
                _, picture, _ = self.model(design, product=product, color="#0000ff")
                left, top, right, bottom = Image.fromarray(where(picture, RED)).getbbox()
                self.assertAlmostEqual((right - left) / (bottom - top) / (size[0] / size[1]), 1, delta=0.01)
                shown = np.asarray(picture.convert("RGB").crop((left, top, right, bottom)).resize((size[0] // 4, size[1] // 4), Image.Resampling.BOX), int)
                for edge in (shown[1], shown[-2], shown[:, 1], shown[:, -2]):       # the whole line on each side, and nothing from around it
                    self.assertLess(np.abs(edge - RED).max(), 40)
                draw.rectangle((0, size[1] // 2, size[0], size[1]), fill=GREEN)         # without a colour of its own, the rest goes on like the edge
                _, picture, _ = self.model(design, product=product)
                pixels = np.asarray(picture.convert("RGB"), int)
                for side in (pixels[:, 0], pixels[:, -1]):
                    self.assertLess(np.abs(side[:int(len(side) * 0.48)] - RED).max(), 40)
                    self.assertLess(np.abs(side[int(len(side) * 0.52):] - GREEN).max(), 40)

    def test_a_logo_keeps_its_distance_and_its_empty_edge_does_not_count(self):
        for product, usual in (("mug", 0.7), ("phone", 0.7), ("box", 0.7)):
            for room in (0, 300):
                with self.subTest(product=product, room=room):
                    _, picture, _ = self.model(logo(size=(400, 200), room=room), product=product)
                    left, _, right, _ = Image.fromarray(where(picture, RED)).getbbox()
                    self.assertAlmostEqual((right - left) / picture.width, usual, delta=0.01)
        _, placed, _ = self.model(logo(size=(75, 100), room=100), product="box", fit="fill")       # but it does for a finished sheet
        left, _, right, _ = Image.fromarray(where(placed, RED)).getbbox()
        self.assertAlmostEqual((right - left) / placed.width, 75 / 275, delta=0.01)
        flat = Image.new("RGB", (400, 400), (250, 250, 250))
        flat.paste(RED, (100, 100, 300, 300))
        _, picture, _ = self.model(flat, product="can")                 # a logo on a plain background
        self.assertAlmostEqual(where(picture, RED).any(0).mean(), 0.35, delta=0.01)

    def test_the_colour_of_the_product(self):
        framed = quarters(300, 200)
        framed.paste((70, 30, 160), (0, 0, 300, 20))
        ImageDraw.Draw(framed).rectangle((0, 0, 299, 199), outline=(70, 30, 160), width=20)
        half = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        half.paste((250, 250, 240, 255), (50, 50, 150, 150))
        for design, settings, colour in ((framed, {}, (70, 30, 160)), (logo(), {}, (255, 255, 255)), (logo((250, 240, 200)), {}, (34, 32, 40)),
                                         (half, {}, (34, 32, 40)), (logo(), {"color": "#123456"}, (0x12, 0x34, 0x56)),
                                         (framed, {"color": " Teal "}, (0, 128, 128))):
            _, picture, _ = self.model(design, product="phone", fit="whole", **settings)
            self.assertLess(np.abs(np.array(picture.convert("RGB").getpixel((3, picture.height // 2))) - colour).max(), 2)

    def test_screens_and_paper_show_the_colours_of_the_design(self):
        design = self.save(quarters(400, 400))
        for product, within in (("phone", 14), ("laptop", 14), ("poster", 45)):
            _, picture = self.make(design, product=product, view="front", color="#ffffff", width=128, height=128)
            for colour in (RED, GREEN, BLUE, YELLOW):
                found = np.median(np.asarray(picture.convert("RGB"), float)[where(picture, colour)], 0)
                with self.subTest(product=product, colour=colour, found=found.tolist()):
                    self.assertLess(np.abs(found - colour).max(), within)

    def test_nothing_hides_a_part_of_the_design(self):
        design = self.save(Image.new("RGB", (1000, 1000), RED))
        for product in PRODUCTS:
            if product not in ("bag", "card"):      # the handles hang in front, and there are two cards
                _, picture = self.make(design, product=product, view="front", fit="fill", color="#0000ff", background="transparent", width=128, height=128)
                spots = where(picture, RED)
                beside = [np.flip(np.maximum.accumulate(np.flip(spots, way), axis), way) for axis in (0, 1) for way in ((), (axis,))]
                between = [beside[0] & beside[1], beside[2] & beside[3]]        # the design is above and below, and left and right
                inside = np.logical_and.reduce(between)
                if product in SEWN:         # also at its edge, but the edge itself bends with the fabric by a spot or two
                    whole = np.logical_or.reduce(between)
                    inside |= np.logical_and.reduce([np.roll(whole, step, axis) for axis in (0, 1) for step in (-2, 2)])
                with self.subTest(product):
                    self.assertLessEqual((inside & ~spots).sum(), 3)

    def test_every_view_shows_its_side_of_the_product(self):
        design, sides = self.save(Image.new("RGB", (300, 300), RED)), {}
        for view in ("best", "front", "left", "right", "above"):
            _, picture = self.make(design, product="box", view=view, color="#0040ff", background="transparent", width=96, height=96)
            bare, design_spots = where(picture, BLUE, 0.1), where(picture, RED)
            bare[0, 0] |= not bare.any()
            sides[view] = (*np.subtract(middle(bare), middle(design_spots)), bare.sum() / design_spots.sum())
        self.assertLess(sides["left"][0], -20)
        self.assertGreater(sides["right"][0], 20)
        self.assertGreater(sides["best"][0], 20)
        self.assertLess(sides["front"][2], 0.05)
        self.assertLess(sides["above"][1], -20)
        self.assertGreater(sides["above"][2], 2 * sides["best"][2])

    def test_background_and_shadow(self):
        design = self.save(quarters(300, 300))
        _, clear = self.make(design, product="can", background="transparent", width=64, height=64)
        self.assertEqual(clear.getpixel((0, 0))[3], 0)
        _, dark = self.make(design, product="can", background="transparent", shadow=True, width=64, height=64)
        self.assertGreater(np.asarray(dark.getchannel("A")).astype(float).sum(), 1.05 * np.asarray(clear.getchannel("A")).astype(float).sum())
        _, green = self.make(design, product="can", background="#00ff00", width=64, height=48)
        self.assertEqual((green.size, green.getpixel((0, 0))), ((64, 48), (0, 255, 0, 255)))
        for picture, tint in ((logo((90, 40, 220)), (222, 214, 238)), (logo((60, 60, 60)), (232, 232, 235))):
            _, auto = self.make(picture, width=32, height=32)
            self.assertLess(np.abs(np.array(auto.getpixel((0, 0))[:3]) - tint).max(), 5)

    def test_the_picture_shows_the_model(self):
        """The model, photographed by the utility for any 3D model from the same side, gives the same picture."""
        design, plain = self.save(quarters(300, 200)), {"background": "transparent", "shadow": True, "width": 64, "height": 64}
        for product in ("mug", "laptop", "card"):
            made, picture = self.make(design, product=product, view="front", **plain)
            self.assertEqual(made["image"]["props"], {"width": 64, "height": 64, "format": "png"})
            with open(made["model"]["path"], "rb") as f:
                doc = json.loads(f.read()[20:].split(b"BIN\0")[0][:-4].rstrip())
            parts = [part for node in doc["nodes"] if "mesh" in node for part in doc["meshes"][node["mesh"]]["primitives"]]
            self.assertEqual(made["model"]["props"]["faces"], sum(doc["accessors"][part["indices"]]["count"] // 3 for part in parts))
            high = {"mug": 14, "laptop": 14, "card": 38}[product]
            with mock.patch.dict(adapter.VIEWS, front=(0, high)):
                still = adapter.render_still(made["model"]["path"], {"view": "front", "up": "auto", **plain}, tempfile.mkdtemp(dir=self.tmp))
            with self.subTest(product), Image.open(still["image"]["path"]) as other:
                self.assertEqual(picture.tobytes(), other.tobytes())

    def test_the_same_design_gives_the_same_files(self):
        design, files = self.save(quarters(200, 500)), []
        for product in ("card", "phone", "tote") * 2:
            if len(files) == 3:             # now the fabric has to fall once more
                self.addCleanup(self.fallen.update, dict(self.fallen))
                self.fallen.clear()
            made, _ = self.make(design, product=product, shadow=True, width=48, height=48)
            files.append([open(made[port]["path"], "rb").read() for port in ("image", "model")])
        self.assertEqual(files[:3], files[3:])
        self.assertNotEqual(files[0], files[1])

    def test_designs_of_all_kinds_look_as_they_do_elsewhere(self):
        def corners(path):
            _, picture, _ = self.model(path, product="poster")
            spots = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
            return [picture.convert("RGB").getpixel((int(picture.width * x), int(picture.height * y))) for x, y in spots]

        def alike(found, wanted, within):
            self.assertLess(np.abs(np.array(found, float) - wanted).max(), within)

        plain, wanted = quarters(300, 200), [RED, GREEN, BLUE, YELLOW]
        turned = Image.Exif()
        turned[0x0112] = 6          # a phone that was held upright
        alike(corners(self.save(plain.transpose(Image.Transpose.ROTATE_90), "turned.jpg", exif=turned, quality=95)), wanted, 12)
        alike(corners(self.save(plain.quantize(8), "few.png")), wanted, 3)
        alike(corners(self.save(plain, "photo.webp", lossless=True)), wanted, 2)
        alike(corners(self.save(plain, "moving.gif", save_all=True, append_images=[Image.new("RGB", (300, 200))])), wanted, 3)
        alike(corners(self.save(plain.convert("RGBA"), "clear.png")), wanted, 2)
        grey = np.repeat(np.linspace(0, 65535, 300).astype(np.uint16)[None], 200, 0)
        alike(corners(self.save(Image.fromarray(grey), "deep.png")), [(64, 64, 64), (191, 191, 191)] * 2, 3)
        self.assertEqual(len(set(corners(self.save(plain.convert("CMYK"), "print.jpg")))), 4)
        swapped = io.BytesIO(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()).getvalue()
        red, blue = swapped.index(b"rXYZ") + 4, swapped.index(b"bXYZ") + 4
        swapped = bytearray(swapped)
        swapped[red:red + 8], swapped[blue:blue + 8] = swapped[blue:blue + 8], swapped[red:red + 8]
        found = corners(self.save(plain, "other.png", icc_profile=bytes(swapped)))                 # its profile says that red and blue have changed places
        self.assertGreater(found[0][2], 150)
        self.assertLess(found[0][0], 90)
        alike(corners(self.save(plain, "broken.png", icc_profile=b"nothing like a profile" * 9)), wanted, 2)
        grey = plain.convert("L")
        shades = [(grey.getpixel(spot),) * 3 for spot in ((9, 9), (290, 9), (9, 190), (290, 190))]
        alike(corners(self.save(grey, "grey.png", icc_profile=bytes(swapped))), shades, 2)

    def test_tiny_and_extreme_designs_work(self):
        for size, product, fit in (((1, 1), "mug", "auto"), ((1, 1), "book", "fill"), ((2, 3000), "can", "around"), ((2, 3000), "card", "auto"),
                                   ((3000, 2), "phone", "whole"), ((3000, 2), "bag", "fill"), ((5000, 5000), "cup", "auto")):
            with self.subTest(size=size, product=product, fit=fit):
                made, _ = self.make(Image.new("RGB", size, RED), product=product, fit=fit, color="#0000ff")
                _, picture, _ = self.measure(made["model"]["path"])
                self.assertLessEqual(max(picture.size), 4096)
                self.assertTrue(where(picture, RED).any())

    def test_a_heavy_photo_makes_a_lighter_model(self):
        noise = np.random.default_rng(1).integers(0, 255, (1500, 1500, 3), np.uint8)
        path = self.save(Image.fromarray(noise).filter(ImageFilter.GaussianBlur(1)))
        made, _ = self.make(path, product="poster")
        self.assertLess(os.path.getsize(made["model"]["path"]), 0.8 * os.path.getsize(path))

    def test_what_cannot_be_shown_is_refused(self):
        self.refused("picture.empty", Image.new("RGBA", (50, 50), (255, 0, 0, 0)))
        for data in (b"", b"no picture", b"<svg xmlns='http://www.w3.org/2000/svg'/>"):
            path = os.path.join(self.tmp, "design.png")
            with open(path, "wb") as f:
                f.write(data)
            self.refused("picture.unreadable", path)
        cut = self.save(quarters(300, 200))
        with open(cut, "r+b") as f:
            f.truncate(300)
        self.refused("picture.unreadable", cut)
        self.refused("picture.unreadable", self.save(Image.fromarray(np.ones((20, 20), np.float32)), "numbers.tiff"))
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 1000):
            self.refused("picture.too-large", quarters(300, 200))
        for settings in ({"color": "transparent"}, {"color": "#ff000080"}, {"color": "purplish"}, {"background": "nowhere"}, {"color": ""}):
            self.refused("settings.unknown-color", logo(), **settings)

    def test_a_failure_keeps_the_files_from_before(self):
        made, _ = self.make(logo())
        before = [open(made[port]["path"], "rb").read() for port in ("image", "model")]
        with mock.patch.object(adapter, "_shoot", side_effect=RuntimeError("no memory")), self.assertRaises(RuntimeError):
            self.make(quarters(300, 200))
        self.assertEqual([open(made[port]["path"], "rb").read() for port in ("image", "model")], before)
        self.assertEqual(sorted(os.listdir(self.tmp)), ["design.png", "image.png", "model.glb"])


if __name__ == "__main__":
    unittest.main()
