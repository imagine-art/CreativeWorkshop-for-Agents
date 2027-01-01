"""Provider tests. The model tests are skipped when the model is not installed."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import adapter  # noqa: E402

FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image")
INSTALLED = os.path.isfile(adapter._file("text.onnx"))


class EmbedCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def embed(self, path, phrase=""):
        item = adapter.invoke({"capability": adapter.CAPABILITY, "inputs": {"image": {"path": path}},
                               "settings": {"phrase": phrase}, "output_dir": self.tmp})["outputs"]["embedding"]
        with open(item["path"], encoding="utf-8") as f:
            return json.load(f), item["props"]


class TestWithoutModel(EmbedCase):
    def picture(self, image, **save):
        path = os.path.join(self.tmp, "input.png")
        image.save(path, **save)
        return path

    def seen(self, image, **save):
        with mock.patch.object(adapter, "_image_vector", return_value=np.array([1.0, 0.0])) as look:
            self.embed(self.picture(image, **save))
        return look.call_args.args[0]

    def test_similarity_is_the_dot_product_and_only_there_with_a_phrase(self):
        path = self.picture(Image.new("RGB", (8, 8)))
        with mock.patch.object(adapter, "_image_vector", return_value=np.array([0.6, 0.8])), \
                mock.patch.object(adapter, "_phrase_vector", return_value=np.array([1.0, 0.0])) as words:
            plain, props = self.embed(path, "  ")
            self.assertNotIn("phrase", plain)
            self.assertEqual(props, {"dimensions": 2})
            report, props = self.embed(path, " Red  car ")
        words.assert_called_once_with("Red car")
        self.assertEqual(report["phrase"], {"text": "Red car", "similarity": 0.6, "vector": [1.0, 0.0]})
        self.assertEqual(props["similarity"], 0.6)

    def test_vectors_get_length_one(self):
        self.assertEqual(adapter._unit(np.array([[3.0, 4.0]])).tolist(), [0.6, 0.8])
        for bad in ([0.0, 0.0], [np.nan, 1.0]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "no usable vector"):
                adapter._unit(np.array(bad))

    def test_transparent_areas_are_seen_as_white(self):
        self.assertEqual(self.seen(Image.new("RGBA", (8, 8), (0, 0, 0, 0))).getpixel((4, 4)), (255, 255, 255))

    def test_sixteen_bit_grey_keeps_its_tones(self):
        grey = Image.fromarray(np.full((8, 8), 32896, dtype=np.uint16))
        self.assertEqual(self.seen(grey).getpixel((4, 4)), (128, 128, 128))

    def test_a_cutout_looks_the_same_in_8_and_16_bits(self):
        shades = np.zeros((18, 32), np.uint8)
        shades[1:17, 8:24] = np.arange(100, 116)
        for clear in (0, 128):
            with self.subTest(clear=clear):
                canvas = np.where(shades == 0, clear, shades).astype(np.uint16)
                few = self.seen(Image.fromarray(canvas.astype(np.uint8)), transparency=clear)
                many = self.seen(Image.fromarray(canvas * 257), transparency=clear * 257)
                self.assertEqual(few.getpixel((0, 0)), (255, 255, 255))
                self.assertTrue(np.array_equal(np.asarray(few), np.asarray(many)))
        near = self.seen(Image.fromarray(np.array([[32896, 32897]], np.uint16)), transparency=32896)
        self.assertEqual([near.getpixel((x, 0))[0] for x in (0, 1)], [255, 128])

    def test_turned_photo_is_seen_upright(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        self.assertEqual(self.seen(Image.new("RGB", (80, 40)), exif=exif).size, (40, 80))

    def test_missing_model_says_how_to_get_it(self):
        with mock.patch.dict(os.environ, {"CW_FILES_DIR": self.tmp}), mock.patch.dict(adapter._LOADED, clear=True), \
                self.assertRaisesRegex(FileNotFoundError, "cw add siglip2"):
            adapter._session("vision.onnx")

    def test_other_utilities_are_refused(self):
        with self.assertRaisesRegex(LookupError, "does not implement"):
            adapter.invoke({"capability": "image.analyze.text@1"})


@unittest.skipUnless(INSTALLED, "the model is not installed")
class TestWithModel(EmbedCase):
    PICTURES = ("landscape.png", "text-sample.png", "codes.png")

    def best(self, phrase):
        return max(self.PICTURES, key=lambda name: self.embed(os.path.join(FIXTURES, name), phrase)[1]["similarity"])

    def test_words_find_the_right_picture(self):
        for phrase, want in (("Mountains at sunset", "landscape.png"), ("montañas al atardecer", "landscape.png"),
                             ("a QR code", "codes.png"), ("the words hello workshop", "text-sample.png")):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.best(phrase), want)

    def test_a_smaller_copy_is_closer_than_another_picture(self):
        with Image.open(os.path.join(FIXTURES, "landscape.png")) as opened:
            opened.convert("RGB").resize((300, 200)).save(os.path.join(self.tmp, "copy.jpg"), quality=60)
        first, copy, other = (np.array(self.embed(path)[0]["vector"]) for path in (
            os.path.join(FIXTURES, "landscape.png"), os.path.join(self.tmp, "copy.jpg"),
            os.path.join(FIXTURES, "codes.png")))
        self.assertAlmostEqual(float(first @ first), 1.0, places=4)
        self.assertGreater(first @ copy, 0.9)
        self.assertGreater(first @ copy, first @ other + 0.2)

    def test_a_phrase_that_does_not_fit_is_refused_instead_of_cut(self):
        with self.assertRaisesRegex(ValueError, "too long"):
            adapter._phrase_vector("mountain " * 200)


if __name__ == "__main__":
    unittest.main()
