"""Tests for selecting objects. The models are only used when their files are installed."""
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageCms, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import adapter  # noqa: E402
import objects  # noqa: E402

FACE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image", "face.png")
FILES = adapter._files_dir()
INSTALLED = all(os.path.isfile(os.path.join(FILES, name, "model.safetensors"))
                for name in (objects.FINDER_FILES, objects.SELECTOR_FILES))


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.photo = os.path.join(self.tmp, "in.png")
        Image.new("RGB", (200, 100), (10, 200, 30)).save(self.photo)

    def run_block(self, name, path=None, **settings):
        defaults = {
            "image.segment.text": {"objects": "person", "confidence": 0.2, "result": "mask", "invert": False},
            "image.segment.prompt": {"points": "", "exclude": "", "box": "", "extent": "auto", "result": "mask",
                                     "invert": False}}[name]
        out = adapter.invoke({"capability": name + "@1", "inputs": {"image": {"path": path or self.photo}},
                              "settings": {**defaults, **settings}, "output_dir": self.tmp})
        return next(iter(out["outputs"].values()))

    def mask(self, name, path=None, **settings):
        with Image.open(self.run_block(name, path, **settings)["path"]) as picture:
            return np.asarray(picture) > 127

    def stops(self, code, call, *args, **settings):
        with self.assertRaises(objects.Stop) as caught:
            call(*args, **settings)
        self.assertEqual(caught.exception.code, "transformers." + code)
        self.assertTrue(caught.exception.fix)


class TestWithoutModels(Case):
    def select(self, name="image.segment.prompt", **settings):
        """Run with a stand-in that selects the left half, and return the picture and what was asked."""
        strength = np.full((100, 200), -9.0, np.float32)
        strength[:, :100] = 9
        with mock.patch.object(objects, "_select", return_value=strength) as asked:
            item = self.run_block(name, **settings)
        with Image.open(item["path"]) as picture:       # Windows cannot remove a file that is still open
            picture.load()
            return picture, asked.call_args

    def test_names_are_split_and_repeated_ones_dropped(self):
        self.assertEqual(objects.names(" red  car, dog,,red car\ncat "), ["red car", "dog", "cat"])
        self.stops("no-name", objects.names, " , ")

    def test_places_are_shares_or_pixels(self):
        self.assertEqual(objects.read_points("0.5,0.5 1,0", (200, 100), "points"), [[100, 50], [200, 0]])
        self.assertEqual(objects.read_points("50,20", (200, 100), "points"), [[50, 20]])
        self.stops("outside", objects.read_points, "50,300", (200, 100), "points")
        for wrong in ("5", "1,2,3", "a,b", "nan,0.5"):
            with self.subTest(wrong), self.assertRaises(objects.Stop):
                objects.read_points(wrong, (200, 100), "points")

    def test_each_thing_is_kept_once(self):
        boxes = np.array([[0, 0, 100, 100], [5, 5, 100, 100], [200, 0, 300, 100], [0, 0, 100, 99], [0, 0, 100, 60]], float)
        scores, labels = np.array([.9, .8, .7, .6, .5]), np.array([0, 0, 0, 1, 1])
        self.assertEqual(objects._keep_each_once(scores, labels, boxes), [0, 2, 4])

    def test_mask_cutout_and_invert(self):
        mask, _ = self.select()
        self.assertEqual((mask.mode, mask.size), ("L", (200, 100)))
        self.assertEqual((mask.getpixel((10, 50)), mask.getpixel((190, 50))), (255, 0))
        cutout, _ = self.select(result="cutout", invert=True)
        self.assertEqual((cutout.getpixel((10, 50))[3], cutout.getpixel((190, 50))), (0, (10, 200, 30, 255)))

    def test_middle_is_used_without_a_place(self):
        _, call = self.select()
        self.assertEqual(call.kwargs["points"], [[100, 50]])

    def test_places_to_leave_out_and_corners_in_any_order(self):
        _, call = self.select(points="0.2,0.5", exclude="0.9,0.5", box="0.5,1 0,0")
        self.assertEqual(call.kwargs["labels"], [1, 0])
        self.assertEqual(call.kwargs["boxes"], [[0, 0, 100, 100]])

    def test_transparent_parts_stay_out(self):
        picture = Image.new("RGBA", (200, 100), (10, 200, 30, 255))
        picture.paste((0, 0, 0, 0), (0, 0, 50, 100))
        picture.save(self.photo)
        self.assertEqual(objects.open_picture(self.photo)[0].getpixel((10, 50)), (255, 255, 255))
        for invert in (False, True):
            mask, _ = self.select(invert=invert)
            self.assertEqual(mask.getpixel((10, 50)), 0)

    def test_cutout_keeps_the_colour_profile(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        Image.new("RGB", (200, 100)).save(self.photo, icc_profile=profile)
        self.assertEqual(self.select(result="cutout")[0].info.get("icc_profile"), profile)

    def test_sixteen_bit_picture_is_not_blown_out(self):
        Image.fromarray(np.full((100, 200), 32768, np.uint16)).save(self.photo)
        self.assertEqual(objects.open_picture(self.photo)[0].getpixel((5, 5)), (127, 127, 127))

    def test_problems_say_what_to_do(self):
        self.stops("bad-box", self.run_block, "image.segment.prompt", box="0,0 1,1 0.5,0.5")
        self.stops("bad-box", self.run_block, "image.segment.prompt", box="0.5,0 0.5,1")
        with mock.patch.object(objects, "find", return_value=[]):
            self.stops("not-found", self.run_block, "image.segment.text")

    def test_a_box_without_a_selection_is_not_a_cutout(self):
        found = [("person", 0.9, [10.0, 10.0, 60.0, 90.0])]
        for name in ("image.segment.text", "image.segment.prompt"):
            for invert in (False, True):
                with self.subTest(name=name, invert=invert), mock.patch.object(objects, "find", return_value=found), \
                        mock.patch.object(objects, "_select", return_value=np.full((100, 200), -9.0, np.float32)):
                    self.stops("nothing-selected", self.run_block, name, invert=invert)
        self.assertEqual(os.listdir(self.tmp), ["in.png"])
        with mock.patch.object(objects, "find", return_value=found):
            self.assertEqual(self.select("image.segment.text")[0].getpixel((10, 50)), 255)

    def test_a_selection_that_nobody_can_see_is_not_a_cutout(self):
        picture = Image.new("RGBA", (200, 100), (10, 200, 30, 255))
        picture.paste((0, 0, 0, 0), (0, 0, 50, 100))
        picture.save(self.photo)
        found = [("person", 0.9, [0.0, 0.0, 50.0, 100.0])]
        for columns in (50, 51):
            strength = np.full((100, 200), -9.0, np.float32)
            strength[:, :columns] = 9
            for name in ("image.segment.text", "image.segment.prompt"):
                for invert in (False, True):
                    with self.subTest(columns=columns, name=name, invert=invert), \
                            mock.patch.object(objects, "find", return_value=found), \
                            mock.patch.object(objects, "_select", return_value=strength):
                        if columns == 50:
                            self.stops("nothing-selected", self.run_block, name, invert=invert)
                        else:
                            self.assertEqual(self.mask(name, invert=invert).sum(), 14900 if invert else 100)

    def test_the_see_through_shade_of_a_sixteen_bit_picture_stays_out(self):
        Image.fromarray(np.tile(np.array([32768, 32769], np.uint16), (100, 100))).save(self.photo, transparency=32768)
        flat, _, alpha, _ = objects.open_picture(self.photo)
        self.assertEqual([flat.getpixel((x, 5))[0] for x in (0, 1)], [255, 127])
        self.assertEqual([alpha.getpixel((x, 5)) for x in (0, 1)], [0, 255])

    def test_answers_requests_and_reports_problems(self):
        requests = [{"id": 1, "method": "describe"}, {"id": 2, "method": "invoke", "params": {
            "capability": "image.segment.prompt@1", "inputs": {"image": {"path": self.photo}}, "output_dir": self.tmp,
            "settings": {"points": "9,900", "exclude": "", "box": ""}}}, {"id": 3, "method": "shutdown"}]
        with mock.patch.object(sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests)))), \
                mock.patch.object(sys, "stdout", io.StringIO()) as out:
            adapter.main()
        described, failed, closed = map(json.loads, out.getvalue().splitlines())
        self.assertEqual(described["result"]["bindings"], [adapter.CAPABILITY, *adapter.OBJECTS])
        self.assertEqual(failed["error"]["data"]["code"], "transformers.outside")
        self.assertTrue(closed["result"]["ok"])


@unittest.skipUnless(INSTALLED, "the models are not installed")
class TestWithModels(Case):
    def test_finds_what_is_there_and_not_what_is_missing(self):
        found = objects.find(objects.open_picture(FACE)[0], ["person", "elephant", "truck"], 0.2, FILES)
        self.assertEqual([name for name, _, _ in found], ["person"])
        for got, expected in zip(found[0][2], (25, 63, 125, 211)):
            self.assertAlmostEqual(got, expected, delta=8)

    def test_long_name_is_refused(self):
        self.stops("long-name", self.run_block, "image.segment.text", FACE, objects="very " * 30 + "old car")

    def test_name_selects_the_person_only(self):
        mask = self.mask("image.segment.text", FACE)
        self.assertGreater(mask[100:200, 60:90].mean(), 0.9)
        self.assertEqual(mask[:, 140:].sum(), 0)

    def test_big_photo_gives_places_and_mask_at_its_own_size(self):
        with Image.open(FACE) as face:
            face.convert("RGB").resize((4800, 2700)).save(self.photo)
        mask = self.mask("image.segment.text")
        self.assertEqual(mask.shape, (2700, 4800))
        self.assertGreater(mask[1000:2000, 600:900].mean(), 0.9)
        self.assertEqual(mask[:, 1400:].sum(), 0)

    def shapes(self):
        picture = Image.new("RGB", (400, 300), "white")
        draw = ImageDraw.Draw(picture)
        draw.ellipse((40, 100, 140, 200), fill="red")
        draw.rectangle((250, 100, 350, 200), fill="blue")
        picture.save(self.photo)

    def test_click_and_box_select_the_shape_there(self):
        self.shapes()
        for settings in ({"points": "300,150"}, {"box": "350,205 245,95"}):
            with self.subTest(settings):
                mask = self.mask("image.segment.prompt", **settings)
                self.assertGreater(mask[105:195, 255:345].mean(), 0.98)
                self.assertLess(mask[:, :240].mean(), 0.01)

    def test_many_boxes_are_selected_together(self):
        self.shapes()
        boxes = [[40, 100, 140, 200], [250, 100, 350, 200]] * 17
        strength = objects._select(objects.open_picture(self.photo)[0], FILES, boxes=boxes)
        self.assertTrue(strength[150, 90] > 0 and strength[150, 300] > 0 and strength[20, 200] < 0)


if __name__ == "__main__":
    unittest.main()
