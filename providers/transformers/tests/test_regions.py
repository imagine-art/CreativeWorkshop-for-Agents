"""Tests for splitting a picture into its objects. The model is only used when its files are installed."""
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
import zlib
from unittest import mock

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import adapter  # noqa: E402
import regions  # noqa: E402

INSTALLED = os.path.isfile(os.path.join(adapter._files_dir(), regions.MODEL_FILES, "model.safetensors"))
SETTINGS = {"detail": "normal", "minimum_size": 0.1, "most": 100, "size": "object"}


def block(left, top, right, bottom, size=(200, 100)):
    mask = np.zeros((size[1], size[0]), bool)
    mask[top:bottom, left:right] = True
    return mask


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.photo = os.path.join(self.tmp, "in.png")

    def split(self, picture, found=None, save=None, **settings):
        """Run the utility and return every file in the ZIP. `found` stands in for the model."""
        picture.save(self.photo, **(save or {}))
        stand_in = mock.patch.object(regions, "find", return_value=found) if found is not None else mock.MagicMock()
        with stand_in:
            out = adapter.invoke({"capability": "image.segment.everything@1",
                                  "inputs": {"image": {"path": self.photo}},
                                  "settings": {**SETTINGS, **settings}, "output_dir": self.tmp})
        files = {}
        with zipfile.ZipFile(out["outputs"]["archive"]["path"]) as archive:
            for name in archive.namelist():
                data = archive.read(name)
                files[name] = json.loads(data) if name.endswith(".json") else Image.open(io.BytesIO(data))
        self.assertEqual(out["outputs"]["archive"]["props"]["objects"], len(files["objects.json"]["objects"]))
        return files

    def stops(self, code, call, *args, **settings):
        with self.assertRaises(regions.Stop) as caught:
            call(*args, **settings)
        self.assertEqual(caught.exception.code, "transformers." + code)
        self.assertTrue(caught.exception.fix)


class TestArrange(unittest.TestCase):
    def arrange(self, *found, detail="normal", minimum=0, most=255):
        return regions.arrange(list(found), detail, minimum, most)

    def test_a_part_lies_on_top_of_its_whole(self):
        grid = self.arrange(block(20, 20, 40, 40), block(0, 0, 100, 100))
        self.assertEqual((grid[30, 30], grid[80, 80], grid[50, 150]), (2, 1, 0))

    def test_few_leaves_parts_out(self):
        grid = self.arrange(block(20, 20, 40, 40), block(0, 0, 100, 100), block(120, 0, 180, 50), detail="few")
        self.assertEqual((grid[30, 30], grid[10, 150], grid.max()), (1, 2, 2))

    def test_the_same_thing_found_twice_counts_once(self):
        self.assertEqual(self.arrange(block(0, 0, 100, 100), block(2, 0, 100, 100)).max(), 1)

    def test_the_whole_picture_is_not_an_object(self):
        self.assertIsNone(self.arrange(block(0, 0, 200, 100)))
        self.assertIsNone(self.arrange())

    def test_small_things_and_things_past_the_limit_are_left_out(self):
        found = [block(0, 0, 100, 100), block(110, 0, 150, 50), block(160, 0, 164, 4)]
        self.assertEqual(self.arrange(*found, minimum=1).max(), 2)
        self.assertEqual(self.arrange(*found, most=1).max(), 1)
        self.assertIsNone(self.arrange(found[2], minimum=1))

    def test_a_part_that_is_left_out_stays_with_its_whole(self):
        whole, part = block(0, 0, 100, 100), block(20, 20, 40, 40)
        self.assertEqual(np.bincount(self.arrange(whole, part).ravel()).tolist(), [10000, 9600, 400])
        for name, found, limits in (("most", (whole, part), {"most": 1}), ("minimum_size", (whole, block(20, 20, 23, 23)), {"minimum": 1})):
            with self.subTest(name):
                np.testing.assert_array_equal(self.arrange(*found, **limits), whole)

    def test_a_part_goes_to_the_nearest_whole_that_is_kept(self):
        person, jacket, badge = block(0, 0, 100, 100), block(0, 0, 60, 100), block(20, 20, 40, 40)
        grid = self.arrange(person, jacket, badge, most=2)
        self.assertEqual((grid[30, 30], grid[10, 10], grid[10, 80], grid.max()), (1, 1, 2, 2))      # the jacket is the largest to see
        np.testing.assert_array_equal(self.arrange(person, jacket, badge, most=1), person)
        # a part that sticks out of its whole leaves nothing of itself outside
        np.testing.assert_array_equal(self.arrange(person, block(90, 20, 102, 40), most=1), person)

    def test_one_object_is_the_whole_even_when_its_parts_cover_most_of_it(self):
        person, top, bottom = block(0, 0, 100, 100), block(0, 0, 100, 55), block(0, 57, 100, 100)
        np.testing.assert_array_equal(self.arrange(person, top, bottom, most=1), person)

    def test_what_is_left_of_a_covered_part_goes_to_its_whole(self):
        person, jacket, shirt = block(0, 0, 100, 100), block(0, 0, 60, 60), block(0, 0, 60, 47)     # 780 pixels are left of the jacket
        grid = self.arrange(person, jacket, shirt, minimum=5)
        self.assertEqual((grid[55, 30], grid[90, 90], grid[10, 10], grid.max()), (1, 1, 2, 2))

    def test_numbers_follow_the_visible_size(self):
        grid = self.arrange(block(0, 0, 100, 100), block(0, 0, 100, 70))      # 3000 pixels are left of the whole
        self.assertEqual((grid[10, 10], grid[90, 10]), (1, 2))

    def test_more_finds_than_numbers(self):
        found = [block(x * 16, y * 16, x * 16 + 12, y * 16 + 12, (400, 400)) for x in range(20) for y in range(20)]
        self.assertEqual(self.arrange(*found).max(), 255)

    def test_stray_pixels_join_their_surroundings(self):
        ground = block(0, 0, 300, 300, (600, 300))
        ground[100, 100] = False
        ground[150, 450] = True
        grid = self.arrange(ground)
        self.assertEqual((grid[100, 100], grid[150, 450]), (1, 0))


class TestFiles(Case):
    def test_every_part_is_in_the_archive(self):
        picture = Image.new("RGB", (200, 100), (10, 200, 30))
        files = self.split(picture, [block(0, 0, 100, 100), block(20, 10, 40, 40)])
        self.assertEqual(list(files), ["objects/001.png", "objects/002.png", "rest.png", "map.png", "overview.png",
                                       "objects.json"])
        self.assertEqual(files["objects/002.png"].size, (20, 30))
        self.assertEqual(files["objects/002.png"].getpixel((5, 5)), (10, 200, 30, 255))
        self.assertEqual(files["objects/001.png"].getpixel((30, 20))[3], 0)
        listed = files["objects.json"]["objects"][1]
        self.assertEqual(listed, {"number": 2, "file": "objects/002.png", "x": 20, "y": 10, "width": 20, "height": 30,
                                  "share": 3.0})
        numbers = files["map.png"]
        self.assertEqual([numbers.getpixel(at) for at in ((5, 5), (30, 20), (150, 50))], [1, 2, 0])
        self.assertEqual(files["overview.png"].size, (200, 100))

    def test_empty_space_does_not_count_as_an_object(self):
        picture = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
        picture.paste((200, 30, 30, 255), (120, 30, 160, 70))
        square = block(120, 30, 160, 70)
        for name, empty in (("beside", block(0, 0, 60, 100)), ("joined", block(0, 0, 60, 100) | square), ("around", ~square)):
            for most in (1, 2):
                with self.subTest(name, most=most):
                    files = self.split(picture, [empty, square], most=most)
                    self.assertEqual(files["objects.json"]["objects"], [{"number": 1, "file": "objects/001.png", "x": 120, "y": 30,
                                                                         "width": 40, "height": 40, "share": 8.0}])
                    self.assertEqual(files["objects/001.png"].getcolors(), [(1600, (200, 30, 30, 255))])
                    np.testing.assert_array_equal(np.asarray(files["map.png"]), square)

    def test_what_can_be_seen_decides_the_order_and_the_limits(self):
        picture = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
        picture.paste((10, 90, 200, 255), (0, 0, 10, 40))           # 400 pixels to see in a find of 5000
        picture.paste((200, 30, 30, 255), (120, 30, 160, 70))
        found = [block(0, 0, 50, 100), block(120, 30, 160, 70)]
        self.assertEqual([thing["share"] for thing in self.split(picture, found)["objects.json"]["objects"]], [8.0, 2.0])
        for limits in ({"most": 1}, {"minimum_size": 3}):
            with self.subTest(limits):
                listed = self.split(picture, found, **limits)["objects.json"]["objects"]
                self.assertEqual([(thing["x"], thing["share"]) for thing in listed], [(120, 8.0)])

    def test_a_soft_edge_is_not_an_object_of_its_own(self):
        picture = Image.new("RGBA", (200, 100), (200, 30, 30, 0))
        picture.paste((200, 30, 30, 90), (119, 29, 161, 71))
        picture.paste((200, 30, 30, 255), (120, 30, 160, 70))
        square = block(120, 30, 160, 70)
        self.assertEqual(len(self.split(picture, [~square, square])["objects.json"]["objects"]), 1)

    def test_soft_edges_of_a_large_picture_stay_as_they_are(self):
        alpha = Image.new("L", (1600, 800))
        alpha.paste(255, (400, 200, 800, 600))
        alpha = alpha.filter(ImageFilter.GaussianBlur(6))
        picture = Image.new("RGBA", alpha.size, (200, 30, 30, 255))
        picture.putalpha(alpha)
        files = self.split(picture, [block(80, 40, 220, 160, (400, 200))], size="canvas")
        np.testing.assert_array_equal(np.asarray(files["objects/001.png"])[..., 3], np.asarray(alpha))

    def test_canvas_pieces_stack_back_into_the_picture(self):
        picture = Image.effect_noise((800, 400), 90).convert("RGB")
        files = self.split(picture, [block(0, 0, 200, 200, (400, 200)), block(50, 50, 120, 90, (400, 200))], size="canvas")
        total = sum(np.asarray(files[name])[..., 3].astype(int)
                    for name in ("objects/001.png", "objects/002.png", "rest.png"))
        self.assertEqual(files["objects/002.png"].size, (800, 400))
        self.assertLessEqual(abs(total - 255).max(), 3)     # the soft edges of neighbours add up

    def test_see_through_parts_stay_see_through(self):
        picture = Image.new("RGBA", (200, 100), (200, 0, 0, 0))
        picture.paste((200, 0, 0, 255), (0, 0, 50, 100))
        files = self.split(picture, [block(0, 0, 90, 100), block(120, 0, 200, 100)], size="canvas")
        self.assertEqual(len(files["objects.json"]["objects"]), 1)
        self.assertEqual(files["objects/001.png"].getchannel("A").getbbox(), (0, 0, 50, 100))
        self.assertIsNone(files["objects.json"]["rest"])
        self.assertNotIn("rest.png", files)
        self.stops("nothing-found", self.split, Image.new("RGBA", (200, 100)), [block(0, 0, 90, 100)])

    def test_photos_are_turned_upright_and_keep_their_colour_profile(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        files = self.split(Image.new("RGB", (100, 200)), [block(0, 0, 90, 100)],
                           save={"exif": exif, "icc_profile": profile})
        self.assertEqual(files["map.png"].size, (200, 100))
        self.assertEqual(files["objects/001.png"].info["icc_profile"], profile)
        self.assertNotIn("icc_profile", files["map.png"].info)

    def test_deep_grays_keep_their_shades(self):
        picture = Image.fromarray(np.full((100, 200), 32896, np.uint16))
        files = self.split(picture, [block(0, 0, 90, 100)])
        self.assertEqual(files["objects/001.png"].getpixel((5, 5)), (128, 128, 128, 255))

    def test_a_see_through_shade_is_found_in_every_depth(self):
        """A PNG can name one shade as see-through. Here its neighbour is the square, which looks the same in 8 bits."""
        square = block(100, 30, 140, 70)
        found = [block(0, 0, 60, 100), square]

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        for name, depth, colours, shade in (("gray", 16, 1, 40000), ("colour", 16, 3, 40000), ("gray", 8, 1, 100), ("colour", 8, 3, 100),
                                            ("gray", 4, 1, 5), ("gray", 2, 1, 1)):
            samples = np.repeat((square + shade)[..., None], colours, axis=2).reshape(100, -1)
            bits = (samples[..., None] >> np.arange(depth - 1, -1, -1) & 1).astype(np.uint8).reshape(100, -1)
            rows = b"".join(b"\0" + np.packbits(row).tobytes() for row in bits)
            for turned in (False, True):
                exif = Image.Exif()
                exif[0x0112] = 3 if turned else 1           # upside down
                data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 200, 100, depth, 2 if colours == 3 else 0, 0, 0, 0))
                        + chunk(b"tRNS", struct.pack(">H", shade) * colours) + chunk(b"eXIf", exif.tobytes().removeprefix(b"Exif\0\0"))
                        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
                finds = [np.rot90(find, 2) for find in found] if turned else found
                with self.subTest(name, depth=depth, turned=turned):
                    def save(path, data=data):
                        with open(path, "wb") as file:
                            file.write(data)

                    files = self.split(mock.Mock(save=save), finds, most=1, size="canvas")
                    np.testing.assert_array_equal(np.asarray(files["map.png"]), finds[1])
                    np.testing.assert_array_equal(np.asarray(files["objects/001.png"])[..., 3], finds[1] * 255)

    def test_the_same_picture_gives_the_same_file(self):
        picture = Image.new("RGB", (200, 100), "navy")
        written = []
        for _ in range(2):
            self.split(picture, [block(0, 0, 90, 100)])
            with open(os.path.join(self.tmp, "objects.zip"), "rb") as file:
                written.append(file.read())
        self.assertEqual(*written)

    def test_nothing_found_says_what_to_change(self):
        self.stops("nothing-found", self.split, Image.new("RGB", (200, 100)), [])

    def test_missing_model_says_what_to_run(self):
        with mock.patch.object(regions, "_FINDER", None):
            self.stops("missing-model", regions._load, self.tmp)

    def test_every_detail_is_one_the_model_library_accepts(self):
        from transformers import Sam2ImageProcessor

        for detail, wanted in regions.DETAIL.items():
            with self.subTest(detail):
                _, points, pictures, _ = Sam2ImageProcessor().generate_crop_boxes(
                    Image.new("RGB", (300, 200)), 1024, crop_n_layers=wanted.get("crops_n_layers", 0),
                    points_per_crop=wanted["points_per_crop"])
                self.assertEqual(points.shape[1], wanted["points_per_crop"] ** 2)
                self.assertEqual(len(pictures), 5 if detail == "many" else 1)


@unittest.skipUnless(INSTALLED, "the model files are not installed")
class TestWithModel(Case):
    def test_three_shapes_are_three_objects(self):
        picture = Image.new("RGB", (480, 320), (235, 235, 225))
        draw = ImageDraw.Draw(picture)
        draw.ellipse((40, 60, 160, 180), fill=(200, 30, 40))
        draw.rectangle((210, 170, 330, 290), fill=(30, 60, 190))
        draw.polygon([(400, 50), (460, 170), (340, 170)], fill=(20, 140, 60))
        numbers = np.asarray(self.split(picture, detail="few")["map.png"])
        shapes = [numbers[at] for at in ((120, 100), (230, 270), (130, 400))]
        self.assertEqual(len({*shapes, numbers[20, 250]}), 4, shapes)
        self.assertNotIn(0, shapes)
        circle = np.hypot(*np.mgrid[-120:200, -100:380]) <= 60
        mine = numbers == shapes[0]
        self.assertGreater((mine & circle).sum() / (mine | circle).sum(), 0.95)


if __name__ == "__main__":
    unittest.main()
