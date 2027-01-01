"""Tests for 3d.generate.from-depth. The room is computed here, so the true distance of every spot is known."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageCms, ImageFilter, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image")
sys.path.insert(0, SOURCE)
import adapter  # noqa: E402
import scene  # noqa: E402

VIEW = 60
SIZE = 320, 210


def room(size=SIZE):
    """(distance of every spot in metres, photo, which thing it is): a floor, a wall, a ball and a post."""
    wide, high = size
    focus = wide / 2 / math.tan(math.radians(VIEW / 2))
    x, y = np.meshgrid(np.arange(wide) + 0.5 - wide / 2, high / 2 - np.arange(high) - 0.5)
    ray = np.stack([x / focus, y / focus, -np.ones_like(x)], axis=-1)
    away, colour, thing = np.full((high, wide), 6.0), np.zeros((high, wide, 3)), np.zeros((high, wide), int)

    def squares(a, b, light, dark):
        return np.where(((np.floor(a * 2) + np.floor(b * 2)) % 2)[..., None] > 0, light, dark)

    colour[:] = squares(ray[..., 0] * 6, ray[..., 1] * 6, [200, 190, 160], [150, 140, 120])
    floor = np.where(ray[..., 1] < 0, -1.2 / np.minimum(ray[..., 1], -1e-9), np.inf)
    here = floor < away
    away[here], thing[here] = floor[here], 1
    colour[here] = squares(ray[..., 0] * away, away, [90, 130, 90], [60, 90, 60])[here]
    middle, radius = np.array([-0.6, -0.5, -3.0]), 0.7
    a, b = (ray ** 2).sum(axis=-1), ray @ middle
    inside = b * b - a * (middle @ middle - radius ** 2)
    ball = (b - np.sqrt(np.maximum(inside, 0))) / a
    here = (inside > 0) & (ball < away)
    away[here], thing[here] = ball[here], 2
    light = np.clip((ray * ball[..., None] - middle) / radius @ np.array([0.4, 0.8, 0.45]), 0, 1)
    colour[here] = (np.array([220, 70, 60]) * (0.4 + 0.6 * light[..., None]))[here]
    here = (np.abs(ray[..., 0] * 2 - 0.8) < 0.12) & (ray[..., 1] * 2 < 0.6)
    away[here], thing[here], colour[here] = 2.0, 3, [60, 90, 200]
    return away, Image.fromarray(np.clip(colour, 0, 255).astype(np.uint8)), thing


def nearness(away):
    return (1 / away - 1 / away.max()) / (1 / away.min() - 1 / away.max())


def grey(part):
    return Image.fromarray(np.rint(part * 255).astype(np.uint8))


class Scene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.away, cls.photo, cls.thing = room()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def save(self, picture, name="depth.png", **options):
        path = os.path.join(self.dir, name)
        picture.save(path, **options)
        return path

    def make(self, depth, photo=None, **settings):
        """(props, mesh) of a depth picture."""
        settings = {"near": float(self.away.min()), "far": float(self.away.max()), "view": VIEW, **settings}
        made = adapter.generate_from_depth(self.save(depth), settings, self.dir, photo)["mesh"]
        return made["props"], adapter._load_mesh(made["path"])

    def ask(self, depth, photo=None, **settings):
        """The reply of the adapter itself."""
        inputs = {"depth": {"path": depth}, **({"photo": {"path": photo}} if photo else {})}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "3d.generate.from-depth@1", "inputs": inputs, "settings": settings, "output_dir": self.dir}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(SOURCE, "adapter.py")],
                                          input=json.dumps(request) + "\n", capture_output=True, text=True,
                                          encoding="utf-8", check=True).stdout)
        return reply["result"]["outputs"]["mesh"] if "result" in reply else reply["error"]["data"]

    def places(self, mesh):
        """(row, column) of the photo in which every point of the mesh is seen from the camera."""
        points = np.asarray(mesh.vertices)
        focus = SIZE[0] / 2 / math.tan(math.radians(VIEW / 2))
        column = points[:, 0] / -points[:, 2] * focus + SIZE[0] / 2 - 0.5
        row = SIZE[1] / 2 - points[:, 1] / -points[:, 2] * focus - 0.5
        return np.rint(row).astype(int), np.rint(column).astype(int)

    def assertTrue3D(self, mesh, usual=0.005, most=0.03):
        row, column = self.places(mesh)
        self.assertTrue((row >= 0).all() and (row < SIZE[1]).all() and (column >= 0).all() and (column < SIZE[0]).all())
        true = self.away[row, column]
        wrong = np.abs(-np.asarray(mesh.vertices)[:, 2] - true) / true
        self.assertLess(np.median(wrong), usual)
        self.assertLess(np.percentile(wrong, 99), most)

    def assertCutOpen(self, mesh, most=0):
        """No triangle spans from one thing to another that is far behind it."""
        row, column = self.places(mesh)
        ends = mesh.edges_unique
        thing = self.thing[row, column][ends]
        gap = np.ptp(np.asarray(mesh.vertices)[ends][:, :, 2], axis=1)
        self.assertLessEqual(int(((thing[:, 0] != thing[:, 1]) & (gap > 0.4)).sum()), most)

    def broken(self):
        path = os.path.join(self.dir, "broken.png")
        with open(path, "wb") as handle:
            handle.write(b"this is no picture")
        return path

    def test_opaque_alpha_keeps_a_thin_post(self):
        values = np.full((100, 100), 70, dtype=np.uint8)
        values[15:85, 50:52] = 240
        depth = Image.fromarray(values)
        for mode in ("RGB", "RGBA"):
            photo = self.save(Image.new(mode, depth.size, "red"), "post.png")
            props, mesh = self.make(depth, photo)
            self.assertEqual(props["pieces"], 2)
            self.assertEqual(len(mesh.vertices), 10000)

    def test_every_kind_of_depth_map_gives_the_true_distances(self):
        near, span = nearness(self.away), np.ptp(self.away)
        maps = {"estimated, 8 bit": (grey(near), {}),
                "estimated, 16 bit": (Image.fromarray(np.rint(near * 65535).astype(np.uint16)), {}),
                "3D program": (grey((self.away - self.away.min()) / span), {"values": "dark-is-near"}),
                "millimetres": (Image.fromarray(np.rint(self.away * 1000).astype(np.uint16)), {"values": "millimetres"})}
        for name, (picture, settings) in maps.items():
            with self.subTest(name):
                props, mesh = self.make(picture, **settings)
                self.assertTrue3D(mesh)
                self.assertCutOpen(mesh)
                self.assertEqual(props["pieces"], 3)        # the ball, the post, and the floor with the wall
                self.assertAlmostEqual(props["nearest"], 2, delta=0.03)
                self.assertAlmostEqual(props["farthest"], 6, delta=0.05)

    def test_metres_from_a_float_tiff(self):
        away = self.away.astype(np.float32).copy()
        away[:20, :30] = np.nan
        path = self.save(Image.fromarray(away), "depth.tif")
        made = adapter.generate_from_depth(path, {"values": "metres", "view": VIEW}, self.dir)["mesh"]
        mesh = adapter._load_mesh(made["path"])
        self.assertTrue3D(mesh)
        row, column = self.places(mesh)
        self.assertFalse(((row < 20) & (column < 30)).any())

    def test_a_blurred_map_is_cut_too(self):
        _, mesh = self.make(grey(nearness(self.away)).filter(ImageFilter.GaussianBlur(1)))
        self.assertTrue3D(mesh, most=0.06)
        self.assertCutOpen(mesh, most=4)

    def test_grey_levels_do_not_become_stairs(self):
        """Along the floor the height is the same everywhere. With stairs it would jump by the size of a level."""
        _, mesh = self.make(grey(nearness(self.away)))
        row, column = self.places(mesh)
        floor = (self.thing[row, column] == 1) & (row > 150) & (column > 180) & (column < 240)
        self.assertGreater(floor.sum(), 200)
        self.assertLess(np.std(np.asarray(mesh.vertices)[floor, 1]), 0.0012)

    def test_threads_across_a_gap_are_cut(self):
        """Hair in an estimated map leaves strips of a few points that slope from the front to the back."""
        wide = np.tile(np.where(np.arange(320) < 160, 1.0, 0.0), (210, 1))
        for row in (60, 61, 120):
            wide[row] = np.clip((190 - np.arange(320)) / 60, 0, 1)
        _, mesh = self.make(grey(wide))
        away = -np.asarray(mesh.vertices)[:, 2]
        links = mesh.edges_unique
        label = scene._pieces(len(away), links[:, 0], links[:, 1])
        self.assertNotEqual(label[away.argmin()], label[away.argmax()])

    def test_without_cuts_it_is_one_sheet(self):
        props, mesh = self.make(grey(nearness(self.away)), cut=0)
        self.assertEqual(props["pieces"], 1)
        self.assertEqual(len(mesh.faces), 2 * (SIZE[0] - 1) * (SIZE[1] - 1))

    def test_the_front_looks_at_the_camera(self):
        _, mesh = self.make(grey(nearness(self.away)))
        corners = np.asarray(mesh.vertices)[mesh.faces]
        out = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.assertTrue(((out * corners[:, 0]).sum(axis=1) < 0).all())

    def test_the_photo_lies_on_the_right_spots(self):
        photo = self.save(self.photo, "photo.png")
        _, mesh = self.make(grey(nearness(self.away)), photo)
        row, column = self.places(mesh)
        picture = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB")).astype(int)
        self.assertEqual(picture.shape[:2], SIZE[::-1])
        uv = np.asarray(mesh.visual.uv)
        np.testing.assert_allclose(uv[:, 0], (column + 0.5) / SIZE[0], atol=1e-3)
        np.testing.assert_allclose(1 - uv[:, 1], (row + 0.5) / SIZE[1], atol=1e-3)
        self.assertLess(np.median(np.abs(picture - np.asarray(self.photo))), 4)
        for kind in ("ply", "obj"):
            _, mesh = self.make(grey(nearness(self.away)), photo, format=kind)
            row, column = self.places(mesh)
            painted = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(int)
            self.assertLess(np.abs(painted - np.asarray(self.photo)[row, column]).mean(), 2, kind)
        _, mesh = self.make(grey(nearness(self.away)), photo, format="stl")
        self.assertTrue3D(mesh)

    def test_only_a_cutout(self):
        cutout = self.photo.convert("RGBA")
        cutout.putalpha(Image.fromarray(((self.thing == 2) * 255).astype(np.uint8)))
        _, mesh = self.make(grey(nearness(self.away)), self.save(cutout, "ball.png"))
        row, column = self.places(mesh)
        self.assertGreater((self.thing[row, column] == 2).mean(), 0.98)
        links = mesh.edges_unique
        label = scene._pieces(len(mesh.vertices), links[:, 0], links[:, 1])
        self.assertGreater(np.bincount(label).max() / len(label), 0.98)     # crumbs can come off its steep rim
        self.assertGreater(len(label), 0.92 * (self.thing == 2).sum())      # all but its two outermost points

    def test_a_turned_phone_photo_and_another_size(self):
        exif = Image.Exif()
        exif[0x0112] = 6                        # stored lying down, shown turned to the right
        big = self.photo.resize((960, 630)).transpose(Image.Transpose.ROTATE_90)
        _, mesh = self.make(grey(nearness(self.away)), self.save(big, "phone.jpg", exif=exif, quality=95))
        shown = mesh.visual.material.baseColorTexture
        self.assertEqual(shown.size, (960, 630))
        wrong = np.asarray(shown.convert("RGB").resize(SIZE)).astype(int) - np.asarray(self.photo)
        self.assertLess(np.abs(wrong).mean(), 6)

    def test_uncompressed_tiffs_are_turned_too(self):
        flat = grey(np.add.outer(np.arange(54), np.arange(90)) / 255)
        for turn in range(1, 9):
            noted = flat.copy()
            noted.getexif()[274] = turn
            upright = np.asarray(ImageOps.exif_transpose(noted))
            self.assertEqual(upright.shape, (90, 54) if turn > 4 else (54, 90))
            for how in ("raw", "tiff_lzw"):
                path = self.save(flat, "scan.tif", compression=how, tiffinfo={274: turn})
                np.testing.assert_array_equal(scene._levels(path)[0], upright)
                np.testing.assert_array_equal(np.asarray(scene._photo(path)[0])[..., 0], upright)

    def test_a_poster_before_an_animation_is_not_used(self):
        moving = [Image.new("RGBA", (9, 9), colour) for colour in ("red", "blue")]
        path = self.save(Image.new("RGBA", (9, 9), (0, 0, 0, 0)), "poster.png", save_all=True, default_image=True, append_images=moving)
        picture, cover = scene._photo(path)
        self.assertEqual((picture.getpixel((4, 4)), cover), ((255, 0, 0), None))

    def test_detail_view_and_limit(self):
        near = grey(nearness(self.away))
        _, small = self.make(near, detail=80)
        self.assertLess(len(small.vertices), 80 * 54)
        self.assertGreater(len(small.vertices), 80 * 40)
        self.assertTrue3D(small, usual=0.02, most=0.12)
        wide, narrow = (np.ptp(np.asarray(self.make(near, view=view)[1].vertices)[:, 0]) for view in (90, 30))
        self.assertAlmostEqual(wide / narrow, math.tan(math.pi / 4) / math.tan(math.pi / 12), delta=0.01)
        real = Image.fromarray(np.rint(self.away * 1000).astype(np.uint16))
        props, _ = self.make(real, values="millimetres", near=2.2, far=5, limit=True)
        self.assertGreaterEqual(props["nearest"], 2.2)
        self.assertLessEqual(props["farthest"], 5.0001)

    def test_a_cutout_fills_the_range_even_with_some_background_at_its_rim(self):
        """near and far belong to the person, not to the wall that shows along the edge of the mask."""
        depth = grey(nearness(self.away)).resize((960, 630))
        mask = Image.fromarray(((self.thing == 2) * 255).astype(np.uint8)).resize((960, 630), Image.Resampling.NEAREST)
        middle = []
        for grow in (1, 5):
            cutout = self.photo.resize((960, 630)).convert("RGBA")
            cutout.putalpha(mask.filter(ImageFilter.MaxFilter(grow)))
            props, mesh = self.make(depth, self.save(cutout, "ball.png"), near=1, far=2)
            self.assertAlmostEqual(props["nearest"], 1, places=3)
            self.assertAlmostEqual(props["farthest"], 2, places=3)
            middle.append(np.median(-np.asarray(mesh.vertices)[:, 2]))
        self.assertAlmostEqual(*middle, delta=0.05)

    def test_one_stray_pixel_does_not_set_the_range(self):
        levels = np.rint((self.away - 2) / 4 * 2000).astype(np.uint16)
        levels[30, 200] = 65535
        props, mesh = self.make(Image.fromarray(levels), values="dark-is-near")
        self.assertAlmostEqual(props["farthest"], 6, places=3)
        self.assertEqual(props["pieces"], 3)
        self.assertTrue3D(mesh)

    def test_a_long_floor_stays_joined_to_the_wall(self):
        """100 m of floor. Near the wall one row of points covers many metres, which is no gap."""
        wide, high = 640, 420
        down = (np.arange(high) + 0.5 - high / 2) / (wide / 2 / math.tan(math.radians(VIEW / 2)))
        away = np.tile(np.minimum(1.6 / np.maximum(down, 1e-9), 100)[:, None], (1, wide))
        span = np.ptp(away)
        for values, part in (("dark-is-near", (away - away.min()) / span), ("bright-is-near", nearness(away))):
            fine = Image.fromarray(np.rint(part * 65535).astype(np.uint16))
            props, mesh = self.make(fine, values=values, near=float(away.min()), far=100)
            self.assertEqual(props["pieces"], 1, values)
            points = np.asarray(mesh.vertices)
            floor = points[:, 2] > -80
            self.assertLess(np.abs(points[floor, 1] + 1.6).max(), 0.05, values)

    def test_an_even_slope_is_no_edge_however_steep(self):
        slope = np.tile(np.rint(np.linspace(255, 0, 210))[:, None], (1, 320)).astype(np.uint8)
        self.assertEqual(self.make(Image.fromarray(slope), detail=16)[0]["pieces"], 1)       # each step is a tenth of the depth

    def test_view_is_measured_along_the_longer_side(self):
        upright = grey(np.rot90(nearness(self.away)))
        _, mesh = self.make(upright, cut=0)
        points = np.asarray(mesh.vertices)
        slope = np.abs(points[:, 1] / points[:, 2]).max()
        self.assertAlmostEqual(slope, math.tan(math.radians(VIEW / 2)) * 319 / 320, places=4)

    def test_a_large_map_puts_no_points_between_two_things(self):
        large = np.where(np.arange(1900) < 951, 200, 40).astype(np.uint8)
        _, mesh = self.make(Image.fromarray(np.tile(large, (900, 1))), near=1, far=3, detail=300)
        self.assertEqual(set(np.round(-np.asarray(mesh.vertices)[:, 2], 3)), {1.0, 3.0})

    def test_cut_decides_which_jumps_open(self):
        steps = np.tile(np.repeat([0, 25, 255], (100, 100, 120)), (210, 1)).astype(np.uint8)     # a tenth, then the rest
        for cut, pieces in ((0.05, 3), (0.2, 2), (1, 1)):
            self.assertEqual(self.make(Image.fromarray(steps), cut=cut)[0]["pieces"], pieces, cut)
        # Real distances: 0.2 m is a gap at 1 m, but not at 10 m, whatever else is in the picture.
        steps = np.tile(np.repeat([1000, 1200, 10000, 10200, 20000], 64), (210, 1)).astype(np.uint16)
        self.assertEqual(self.make(Image.fromarray(steps), values="millimetres")[0]["pieces"], 4)

    def test_transparent_parts_of_the_depth_map(self):
        near = np.rint(nearness(self.away) * 254).astype(np.uint8) + 1
        clear = np.where(self.thing == 3, 0, 255).astype(np.uint8)
        fine = near.astype(np.uint16) * 256
        fine[self.thing == 3] = 7
        self.save(Image.fromarray(fine), "key.png", transparency=7)
        with Image.open(os.path.join(self.dir, "key.png")) as key:
            for picture, options in ((Image.fromarray(np.dstack([near, clear]), "LA"), {}), (key, {"transparency": 7})):
                made = adapter.generate_from_depth(self.save(picture, **options), {"view": VIEW}, self.dir)["mesh"]
                row, column = self.places(adapter._load_mesh(made["path"]))
                self.assertFalse((self.thing[row, column] == 3).any())

    def test_the_first_picture_of_a_moving_one(self):
        still = grey(nearness(self.away))
        path = self.save(still, "moving.png", save_all=True, append_images=[Image.new("L", SIZE, 9)])
        made = adapter.generate_from_depth(path, {"near": 2, "far": 6, "view": VIEW}, self.dir)["mesh"]
        self.assertTrue3D(adapter._load_mesh(made["path"]))

    def colour(self, photo, name="photo.png", **options):
        _, mesh = self.make(grey(nearness(self.away)), self.save(photo, name, **options))
        return np.asarray(mesh.visual.material.baseColorTexture.convert("RGB")).reshape(-1, 3).mean(axis=0)

    def test_photos_with_16_bits_or_decimals_keep_their_brightness(self):
        shape = SIZE[::-1]
        for picture, name in ((Image.fromarray(np.full(shape, 100 * 257, np.uint16)), "deep.png"),
                              (Image.fromarray(np.where(np.arange(320) < 1, 1, np.full(shape, 100 / 255)).astype(np.float32)), "part.tif")):
            np.testing.assert_allclose(self.colour(picture, name), 100, atol=2)

    def test_the_colour_profile_of_the_photo_is_used(self):
        swapped = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        # Exchange the red and the blue of sRGB, so that red numbers mean blue.
        swapped = swapped.replace(b"rXYZ", b"?XYZ").replace(b"bXYZ", b"rXYZ").replace(b"?XYZ", b"bXYZ")
        red, _, blue = self.colour(Image.new("RGB", SIZE, (220, 60, 50)), icc_profile=swapped)
        self.assertGreater(blue, red + 100)
        kept = self.colour(Image.new("RGB", SIZE, (220, 60, 50)), icc_profile=b"no profile")
        np.testing.assert_allclose(kept, (220, 60, 50), atol=3)

    def test_what_gives_no_scene_is_refused_with_a_reason(self):
        depth = self.save(grey(nearness(self.away)), "good.png")
        rainbow = np.stack([nearness(self.away), 1 - nearness(self.away), nearness(self.away) * 0], axis=-1)
        cases = {"in colour": (self.save(Image.fromarray((rainbow * 255).astype(np.uint8)), "rainbow.png"), None, {}),
                 "same value": (self.save(Image.new("L", (40, 30), 90), "flat.png"), None, {}),
                 "same view": (depth, self.save(self.photo.crop((0, 0, 200, 210)), "part.png"), {}),
                 "transparent everywhere": (depth, self.save(Image.new("RGBA", SIZE), "clear.png"), {}),
                 "smaller than far": (depth, None, {"near": 5, "far": 2}),
                 "8 bits": (depth, None, {"values": "millimetres"}),
                 "depth map cannot be read": (self.broken(), None, {}),
                 "photo cannot be read": (depth, self.broken(), {}),
                 "no values": (self.save(Image.fromarray(np.full((30, 40), np.nan, np.float32)), "nan.tif"), None, {}),
                 "no distances": (self.save(Image.new("I;16", (40, 30), 0), "empty.png"), None, {"values": "millimetres"})}
        for words, (path, photo, settings) in cases.items():
            answer = self.ask(path, photo, **settings)
            self.assertEqual(answer.get("code"), "input.unsuitable", words)
            self.assertIn(words, answer["message"])

    def test_the_sample_comes_out_the_same_twice(self):
        made = []
        for _ in range(2):
            answer = self.ask(os.path.join(FIXTURES, "scene-depth.png"), os.path.join(FIXTURES, "scene-photo.jpg"))
            self.assertEqual(answer["props"]["pieces"], 3)
            with open(answer["path"], "rb") as handle:
                made.append(handle.read())
        self.assertEqual(*made)


if __name__ == "__main__":
    unittest.main()
