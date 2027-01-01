"""Tests for image.analyze.normals: the geometry with known surfaces, and the real model with drawn pictures."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import numpy as np
from PIL import Image, ImageCms, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SOURCE)
import adapter  # noqa: E402

LENS = (300.0, 320.0, 60.0, 45.0)


def flat(direction, width=120, height=90, lens=LENS, away=3.0):
    """How far every point of an endless flat surface is that faces in this direction."""
    direction = np.array(direction, float) / np.linalg.norm(direction)
    across, down = (np.arange(width) + 0.5 - lens[2]) / lens[0], (np.arange(height)[:, None] + 0.5 - lens[3]) / lens[1]
    return (-away / (direction[0] * across + direction[1] * down + direction[2])).astype(np.float32), direction


def apart(one, other):
    """The angle between directions, in degrees."""
    return np.degrees(np.arccos(np.clip((one * other).sum(-1), -1, 1)))


def ball(size=400):
    """A drawn ball in front of a wall, lit from the upper left, and the direction of every point on it, y up, z to you."""
    y, x = np.mgrid[-1.3:1.3:size * 1j, -1.3:1.3:size * 1j]
    on = x * x + y * y < 1
    arrows = np.stack([x, -y, np.sqrt(np.clip(1 - x * x - y * y, 0, 1))], axis=-1)
    light = np.clip(arrows @ np.array([-0.5, 0.6, 0.62]), 0, 1)
    shade = np.where(on, 40 + 200 * light, np.linspace(90, 160, size)[:, None])
    return Image.fromarray(np.stack([shade, shade * 0.95, shade * 0.9], axis=-1).astype(np.uint8)), arrows, x * x + y * y < 0.8


class WithFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def save(self, image, name="picture.png", **options):
        path = os.path.join(self.dir, name)
        image.save(path, **options)
        return path

    def run_on(self, path, **settings):
        result = adapter.invoke({"capability": "image.analyze.normals@1", "inputs": {"image": {"path": path}},
                                 "settings": settings, "output_dir": self.dir})["outputs"]["normal"]
        with Image.open(result["path"]) as picture:
            picture.load()
        self.assertEqual((result["props"]["width"], result["props"]["height"]), picture.size)
        return picture


class Geometry(unittest.TestCase):
    def test_flat_surfaces_in_every_direction(self):
        for direction in ((0, 0, -1), (0.5, 0, -1), (-0.5, 0, -1), (0, -1, -0.5), (0, 1, -0.6), (0.3, -0.4, -0.8)):
            for reach in (7, 8):
                far, expected = flat(direction)
                self.assertLess(apart(adapter.directions(far, LENS, reach), expected).max(), 0.5, (direction, reach))

    def test_an_edge_between_two_surfaces_stays_sharp(self):
        front, facing = flat((0, 0, -1), away=2)
        behind, slanted = flat((-0.5, 0, -1), away=4)
        far = np.where(np.arange(120) < 60, front, behind)
        got = adapter.directions(far, LENS, 8)
        self.assertLess(apart(got[:, :59], facing).max(), 1)
        self.assertLess(apart(got[:, 61:], slanted).max(), 1)

    def test_a_wide_lens_and_the_middle_of_each_point(self):
        lens = (40.0, 44.0, 20.0, 15.0)
        for direction in ((0.3, 0, -1), (0, -0.3, -1), (-0.2, 0.2, -1)):
            far, expected = flat(direction, 40, 30, lens)
            self.assertLess(apart(adapter.directions(far, lens, 8), expected).max(), 0.3, direction)

    def test_surfaces_that_are_only_a_little_apart(self):
        front, facing = flat((0, 0, -1), away=2)
        behind, _ = flat((0, 0, -1), away=2.04)
        got = adapter.directions(np.where(np.arange(120) < 60, front, behind), LENS, 8)
        self.assertLess(apart(got, facing)[:, [*range(58), *range(62, 120)]].max(), 1)

    def test_a_slanted_surface_next_to_another_needs_the_second_look(self):
        left, one = flat((0.8, 0, -1), away=2)
        right, other = flat((-0.8, 0, -1), away=2)
        got = adapter.directions(np.maximum(left, right), LENS, 8)
        here = np.where((left > right)[..., None], one, other)
        self.assertLess(apart(got, here).mean(), 1.5)

    def test_noise_is_evened_out(self):
        far, expected = flat((0.3, -0.4, -0.8))
        noisy = far * (1 + np.random.default_rng(1).normal(0, 0.0005, far.shape).astype(np.float32))
        self.assertLess(np.median(apart(adapter.directions(noisy, LENS, 8), expected)), 3)

    def test_where_nothing_fits_there_is_still_a_direction(self):
        rough = np.random.default_rng(2).uniform(0.1, 50, (30, 40)).astype(np.float32)
        with np.errstate(divide="raise", invalid="raise"):
            for far in (rough, rough[:14, :14], np.zeros((14, 14), np.float32)):
                got = adapter.directions(far, LENS, 8)
                self.assertLess(abs(np.linalg.norm(got, axis=-1) - 1).max(), 1e-3)

    def test_the_mirrored_look_is_turned_back(self):
        far, expected = flat((0.5, -0.2, -0.8), 126, 84, (300.0, 320.0, 63.0, 42.0))
        looks = [(far, (300.0, 320.0, 63.0, 42.0)), (far[:, ::-1], (300.0, 320.0, 63.0, 42.0))]
        with mock.patch.object(adapter, "distances", side_effect=looks) as asked:
            got = adapter.normals(Image.new("RGB", (126, 84)))
        self.assertLess(apart(got, expected).max(), 0.6)
        self.assertEqual([call.args[1] for call in asked.call_args_list], [504, 504])

    def test_both_looks_and_how_closely_each_detail_looks(self):
        picture = Image.new("RGB", (20, 10), "red")
        picture.paste("blue", (0, 0, 10, 10))
        plain = np.tile(np.array([0, 0, -1], np.float32), (5, 6, 1))
        for detail, side, reach in (("normal", 504, 8), ("fine", 756, 7)):
            with mock.patch.object(adapter, "distances", return_value=("far", "lens")) as asked, \
                    mock.patch.object(adapter, "directions", return_value=plain) as found:
                adapter.normals(picture, detail)
            self.assertEqual([call.args for call in found.call_args_list], [("far", "lens", reach)] * 2)
            self.assertEqual([(call.args[0].getpixel((2, 2)), call.args[1]) for call in asked.call_args_list],
                             [((0, 0, 255), side), ((255, 0, 0), side)])

    def test_the_two_looks_are_averaged_in_place(self):
        ahead, right = np.tile(np.array([0, 0, -1], np.float32), (12, 20, 1)), np.array([0.6, 0, -0.8], np.float32)
        mirrored = ahead.copy()
        mirrored[:, 10:] = (-0.6, 0, -0.8)                                  # the left half of the photo, as its mirror image shows it
        with mock.patch.object(adapter, "distances", return_value=(None, None)), \
                mock.patch.object(adapter, "directions", side_effect=[ahead, mirrored]):
            got = adapter.normals(Image.new("RGB", (20, 12)))
        np.testing.assert_allclose(got[5, 3], adapter.unit(ahead[0, 0] + right), atol=1e-5)
        np.testing.assert_allclose(got[5, 16], (0, 0, -1), atol=1e-5)

    def test_a_single_wrong_point_goes(self):
        good = np.tile(np.array([0, 0, -1], np.float32), (20, 20, 1))
        bad = good.copy()
        bad[10, 10] = (1, 0, 0)
        with mock.patch.object(adapter, "distances", return_value=(None, None)), \
                mock.patch.object(adapter, "directions", side_effect=[bad, good]):
            self.assertLess(apart(adapter.normals(Image.new("RGB", (20, 20))), good).max(), 0.01)

    def test_colours(self):
        for direction, up, down in (((0, 0, -1), (128, 128, 255), (128, 128, 255)), ((1, 0, 0), (255, 128, 128), (255, 128, 128)),
                                    ((0, -1, 0), (128, 255, 128), (128, 0, 128)), ((-1, 0, 0), (0, 128, 128), (0, 128, 128))):
            arrows = np.tile(np.array(direction, np.float32), (4, 6, 1))
            for green, expected in (("up", up), ("down", down)):
                got = adapter.paint(arrows, (60, 40), green)
                self.assertEqual(got.size, (60, 40))
                self.assertLessEqual(np.abs(np.array(got.getpixel((30, 20))) - expected).max(), 1, (direction, green))

    def test_colours_between_points_keep_their_length(self):
        arrows = np.array([[[0.8, 0, -0.6], [-0.8, 0, -0.6]]], np.float32)
        got = np.asarray(adapter.paint(arrows, (50, 20)), float) / 127.5 - 1
        self.assertLess(abs(np.linalg.norm(got, axis=-1) - 1).max(), 0.02)
        self.assertGreater(len(np.unique(got[10, :, 0])), 20)               # no steps


class WhatTheModelIsGiven(unittest.TestCase):
    def given(self, picture, side):
        model = mock.Mock()
        model.run.return_value = [np.ones((1, 1, 2, 3), np.float32), np.array([[[[5, 0, 7], [0, 6, 8], [0, 0, 1]]]], np.float32)]
        with mock.patch.object(adapter, "_model", return_value=model):
            far, lens = adapter.distances(picture, side)
        self.assertEqual((far.shape, tuple(lens)), ((2, 3), (5, 6, 7, 8)))
        return model.run.call_args.args[1]["pixel_values"]

    def test_size_and_colours(self):
        self.assertEqual(self.given(Image.new("RGB", (4000, 3000)), 504).shape, (1, 1, 3, 378, 504))
        self.assertEqual(self.given(Image.new("RGB", (300, 400)), 756).shape, (1, 1, 3, 756, 560))
        self.assertEqual(self.given(Image.new("RGB", (5000, 2)), 504).shape, (1, 1, 3, 28, 504))
        got = self.given(Image.new("RGB", (50, 50), (255, 128, 0)), 504)[0, 0, :, 100, 100]
        np.testing.assert_allclose(got, [(1 - 0.485) / 0.229, (128 / 255 - 0.456) / 0.224, -0.406 / 0.225], atol=1e-4)


    def test_the_right_way_around_and_always_as_many_threads(self):
        picture = Image.new("RGB", (100, 100), "black")
        picture.paste("white", (60, 0, 100, 30))
        got = self.given(picture, 504)[0, 0, 0]
        self.assertEqual([got[y, x] > 0 for y, x in ((50, 450), (50, 50), (450, 450), (450, 50))], [True, False, False, False])
        with mock.patch.dict(adapter._LOADED, clear=True), mock.patch.object(adapter.ort, "InferenceSession") as made:
            adapter._model()
        self.assertEqual(made.call_args.args[1].intra_op_num_threads, 8)

    def test_small_parts_are_neither_skipped_nor_blurred(self):
        fine = np.tile(np.array([[0, 255], [255, 0]], np.uint8), (504, 504))
        got = self.given(Image.fromarray(fine).convert("RGB"), 504)[0, 0, 0, 20:-20, 20:-20] * 0.229 + 0.485
        self.assertLess(abs(got - 0.5).max(), 0.02)                         # an even grey, not stripes
        edge = np.zeros((100, 100), np.uint8)
        edge[:, 50:] = 200
        got = self.given(Image.fromarray(edge).convert("RGB"), 504)[0, 0, 0, 250] * 0.229 + 0.485
        self.assertGreater(got.max(), 200 / 255 + 0.02)                     # enlarged with a crisp edge

    def test_the_picture_is_not_too_large_to_open(self):
        with mock.patch.object(Image, "open", side_effect=Image.DecompressionBombError("large")):
            with self.assertRaisesRegex(adapter.Unsuitable, "too many pixels"):
                adapter.open_picture(__file__)


class Pictures(WithFolder):
    def test_sixteen_bits_keep_their_range_however_dark_they_are(self):
        for value, expected in ((255, 1), (4095, 16), (16383, 64), (32768, 128), (65535, 255)):
            path = self.save(Image.fromarray(np.full((30, 40), value, np.uint16)))
            self.assertEqual(adapter.open_picture(path)[0].getpixel((5, 5)), (expected,) * 3, value)

    def test_a_profile_for_greys_is_used_on_greys(self):
        with mock.patch.object(ImageCms, "ImageCmsProfile"), \
                mock.patch.object(ImageCms, "profileToProfile", return_value=Image.new("RGB", (9, 9), "blue")) as used:
            adapter.open_picture(self.save(Image.new("L", (9, 9), 90), icc_profile=b"for greys"))
        self.assertEqual(used.call_args.args[0].mode, "L")

    def test_the_settings_are_passed_on(self):
        up = np.tile(np.array([0, -1, 0], np.float32), (4, 4, 1))
        path = self.save(Image.new("RGB", (20, 20)))
        for settings, detail, green in (({}, "normal", 255), ({"detail": "fine", "green": "down"}, "fine", 0)):
            with mock.patch.object(adapter, "normals", return_value=up) as asked:
                self.assertEqual(self.run_on(path, **settings).getpixel((5, 5))[1], green)
            self.assertEqual(asked.call_args.args[1], detail)

    def test_half_see_through_stays_half(self):
        picture = Image.new("RGBA", (20, 20), (200, 10, 10, 100))
        with mock.patch.object(adapter, "normals", return_value=np.tile(np.array([0, 0, -1], np.float32), (4, 4, 1))):
            self.assertEqual(self.run_on(self.save(picture)).getpixel((5, 5)), (128, 128, 255, 100))

    def test_upright_and_solid(self):
        sideways = Image.new("RGB", (40, 20), "red")
        exif = sideways.getexif()
        exif[274] = 6
        picture, cover = adapter.open_picture(self.save(sideways, "turned.jpg", exif=exif))
        self.assertEqual((picture.size, cover), ((20, 40), None))
        half = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
        half.paste((255, 255, 255, 255), (0, 0, 20, 20))
        picture, cover = adapter.open_picture(self.save(half))
        self.assertEqual([picture.getpixel((5, 5)), picture.getpixel((30, 5))], [(255, 255, 255), (128, 128, 128)])
        self.assertEqual([cover.getpixel((5, 5)), cover.getpixel((30, 5))], [255, 0])

    def test_deep_greys_are_neither_white_nor_black(self):
        grey = np.tile(np.arange(0, 240, 2, np.uint16), (30, 1))
        for name, values in (("deep.png", grey * 257), ("part.tif", (grey / 255).astype(np.float32))):
            seen = np.asarray(adapter.open_picture(self.save(Image.fromarray(values), name))[0])[..., 0]
            self.assertLess(abs(seen.astype(int) - grey).max(), 3, name)

    def test_the_first_picture_of_an_animation(self):
        frames = [Image.new("RGB", (20, 20), colour) for colour in ("red", "blue", "green")]
        path = self.save(frames[0], "moving.gif", save_all=True, append_images=frames[1:])
        self.assertEqual(adapter.open_picture(path)[0].getpixel((5, 5)), (255, 0, 0))

    def test_a_colour_profile_is_used(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        with mock.patch.object(ImageCms, "profileToProfile", return_value=Image.new("RGB", (9, 9), "blue")):
            self.assertEqual(adapter.open_picture(self.save(Image.new("RGB", (9, 9), "red"), icc_profile=profile))[0].getpixel((1, 1)), (0, 0, 255))
        self.assertEqual(adapter.open_picture(self.save(Image.new("RGB", (9, 9), "red"), icc_profile=b"damaged"))[0].getpixel((1, 1)), (255, 0, 0))

    def test_a_see_through_deep_grey_is_only_that_grey(self):
        for key in (0, 32896, 65535):
            samples = np.array([[key, 10000, 32897, 65534]], np.uint16)
            seen = adapter.open_picture(self.save(Image.fromarray(samples), transparency=key))[0]
            self.assertEqual([seen.getpixel((x, 0))[0] for x in (1, 2, 3)], [39, 128, 255], key)
        blank = Image.fromarray(np.full((8, 8), 32896, np.uint16))
        with self.assertRaisesRegex(adapter.Unsuitable, "fully transparent"):
            adapter.open_picture(self.save(blank, transparency=32896))

    def deep(self, rows, key, turned=False):
        """Writes a PNG with 16 bits for each colour, in which one colour means see-through."""
        rows = np.array(rows, ">u2")
        parts = [(b"IHDR", struct.pack(">IIBBBBB", rows.shape[1], rows.shape[0], 16, 2, 0, 0, 0)), (b"tRNS", struct.pack(">3H", *key)),
                 (b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in rows))), (b"IEND", b"")]
        if turned:
            exif = Image.Exif()
            exif[274] = 6
            parts.insert(1, (b"eXIf", exif.tobytes()[6:]))
        path = os.path.join(self.dir, "deep.png")
        with open(path, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n")
            for name, data in parts:
                handle.write(struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data)))
        return path

    def test_a_see_through_deep_colour_is_only_that_colour(self):
        key = (51400, 3084, 1285)
        almost = [(51401, 3084, 1285), (51400, 3085, 1285), (51400, 3084, 1284), (0, 0, 0)]
        for turned in (False, True):
            path = self.deep([[key, *almost]], key, turned)
            self.assertEqual(list(adapter.open_picture(path)[1].tobytes()), [0, 255, 255, 255, 255], turned)
        with self.assertRaisesRegex(adapter.Unsuitable, "fully transparent"):
            adapter.open_picture(self.deep([[key, key]], key))

    def test_an_uncompressed_tiff_is_turned_too(self):
        grey = Image.fromarray(np.add.outer(np.arange(54), np.arange(90)).astype(np.uint8))
        for turn in range(1, 9):
            noted = grey.copy()
            noted.getexif()[274] = turn
            upright = ImageOps.exif_transpose(noted).convert("RGB")
            self.assertEqual(upright.size, (54, 90) if turn > 4 else (90, 54))
            for how in ("raw", "tiff_lzw"):
                path = self.save(grey, "scan.tif", compression=how, tiffinfo={274: turn})
                seen = adapter.open_picture(path)[0]
                self.assertEqual((seen.size, seen.tobytes()), (upright.size, upright.tobytes()), (turn, how))

    def test_a_poster_before_an_animation_is_not_used(self):
        poster, moving = Image.new("RGBA", (9, 9), (0, 0, 0, 0)), [Image.new("RGBA", (9, 9), colour) for colour in ("red", "blue")]
        path = self.save(poster, "poster.png", save_all=True, default_image=True, append_images=moving)
        self.assertEqual(adapter.open_picture(path)[0].getpixel((4, 4)), (255, 0, 0))
        path = self.save(moving[0], "none.png", save_all=True, append_images=moving[1:])
        self.assertEqual(adapter.open_picture(path)[0].getpixel((4, 4)), (255, 0, 0))

    def test_what_cannot_be_used(self):
        path = os.path.join(self.dir, "broken.png")
        with open(path, "wb") as handle:
            handle.write(b"not a picture")
        for path, message in ((path, "cannot be read"), (self.save(Image.new("RGBA", (9, 9), (0, 0, 0, 0))), "fully transparent")):
            with self.assertRaisesRegex(adapter.Unsuitable, message):
                self.run_on(path)


class RealModel(WithFolder):
    def test_a_ball(self):
        picture, arrows, on = ball()
        path = self.save(picture)
        seen = {}
        for settings in ({}, {"detail": "fine"}, {"green": "down"}):
            got = np.asarray(self.run_on(path, **settings), float) / 127.5 - 1
            seen[str(settings)] = got
            if settings != {"green": "down"}:
                self.assertLess(apart(adapter.unit(got), arrows)[on].mean(), 13, settings)
        usual, fine, down = seen.values()
        self.assertGreater(abs(usual - fine).mean(), 0.001)
        self.assertLess(abs(usual[..., 1] + down[..., 1]).max(), 0.01)
        self.assertTrue(np.array_equal(usual[..., [0, 2]], down[..., [0, 2]]))

    def test_the_same_every_time_and_see_through_parts_stay(self):
        picture, _, on = ball(300)
        picture.putalpha(Image.fromarray((on * 255).astype(np.uint8)))
        path = self.save(picture)
        first, second = self.run_on(path), self.run_on(path)
        self.assertEqual((first.mode, first.size), ("RGBA", (300, 300)))
        self.assertTrue(np.array_equal(np.asarray(first), np.asarray(second)))
        self.assertTrue(np.array_equal(np.asarray(first)[..., 3] > 0, on))

    def test_very_small_and_very_long(self):
        for size in ((1, 1), (3, 900), (1200, 5)):
            with np.errstate(divide="raise", invalid="raise"):
                self.assertEqual(self.run_on(self.save(Image.new("RGB", size, "teal"))).size, size)


class Protocol(WithFolder):
    def test_over_the_wire(self):
        bad = {"capability": "image.analyze.normals@1", "inputs": {"image": {"path": "nothing.png"}}, "output_dir": self.dir}
        lines = [{"id": 1, "method": "describe"}, {"id": 2, "method": "invoke", "params": bad},
                 {"id": 3, "method": "invoke", "params": dict(bad, capability="image.other")}, {"id": 4, "method": "shutdown"}]
        run = subprocess.run([sys.executable, os.path.join(SOURCE, "adapter.py")], capture_output=True, text=True, encoding="utf-8",
                             input="".join(json.dumps(line) + "\n" for line in lines), timeout=120)
        replies = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(replies[0]["result"]["bindings"], ["image.analyze.normals@1"])
        self.assertEqual(replies[1]["error"]["data"]["code"], "input.unsuitable")
        self.assertEqual(replies[2]["error"]["data"]["code"], "provider.failed")
        self.assertEqual(replies[3]["result"], {"ok": True})


if __name__ == "__main__":
    unittest.main()
