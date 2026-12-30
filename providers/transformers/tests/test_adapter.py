"""Provider tests; all inference tests use a fake processor/model, not live downloads."""
import contextlib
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


class FakeTorch:
    @staticmethod
    def inference_mode():
        return contextlib.nullcontext()


class FakeModel:
    def __call__(self, **_inputs):
        return object()

    def to(self, _device):
        return self

    def eval(self):
        return self


class FakeProcessor:
    def __init__(self, values=None):
        self.values = values
        self.seen_size = None

    def __call__(self, *, images, return_tensors):
        self.seen_size = images.size
        assert return_tensors == "pt"
        return {"pixel_values": np.zeros((1, 3, 4, 4), dtype=np.float32)}

    def post_process_depth_estimation(self, _outputs, *, target_sizes):
        height, width = target_sizes[0]
        if self.values is None:
            values = np.linspace(0.0, 1.0, height * width, dtype=np.float32).reshape(height, width)
        else:
            values = np.resize(np.asarray(self.values, dtype=np.float32), (height, width))
        return [{"predicted_depth": values}]


class TestDepthAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.image_path = os.path.join(self.tmp.name, "input.png")
        Image.new("RGB", (48, 32), (100, 120, 140)).save(self.image_path)

    def tearDown(self):
        self.tmp.cleanup()
        adapter._PROCESSOR = None
        adapter._MODEL = None

    def _invoke(self, path=None, capability=adapter.CAPABILITY):
        return adapter.invoke({
            "capability": capability,
            "inputs": {"image": {"path": path or self.image_path, "format": "png"}},
            "settings": {},
            "output_dir": self.tmp.name,
        })

    def test_creates_grayscale_png_with_input_dimensions(self):
        processor = FakeProcessor()
        with mock.patch.dict(sys.modules, {"torch": FakeTorch()}), \
                mock.patch.object(adapter, "_load_estimator", return_value=(processor, FakeModel())):
            result = self._invoke()
        item = result["outputs"]["depth"]
        self.assertTrue(os.path.isfile(item["path"]))
        with Image.open(item["path"]) as output:
            self.assertEqual(output.mode, "L")
            self.assertEqual(output.size, (48, 32))
            pixels = np.asarray(output)
            self.assertEqual(int(pixels.min()), 0)
            self.assertEqual(int(pixels.max()), 255)
        self.assertEqual(item["props"]["depth_kind"], "relative")

    def test_exif_orientation_is_applied_before_prediction(self):
        path = os.path.join(self.tmp.name, "rotated.jpg")
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.new("RGB", (80, 40), (20, 80, 120)).save(path, exif=exif)
        processor = FakeProcessor()
        with mock.patch.dict(sys.modules, {"torch": FakeTorch()}), \
                mock.patch.object(adapter, "_load_estimator", return_value=(processor, FakeModel())):
            result = self._invoke(path=path)
        self.assertEqual(processor.seen_size, (40, 80))
        with Image.open(result["outputs"]["depth"]["path"]) as output:
            self.assertEqual(output.size, (40, 80))

    def test_deep_grays_reach_the_model_with_their_brightness(self):
        seen = []

        def estimate(image):
            seen.append(image.getpixel((5, 5)))
            return Image.new("L", image.size, 0)

        cases = (("g16.png", "I;16", 32768), ("whole.tif", "I", 32768), ("float.tif", "F", 0.5))
        for name, mode, value in cases:
            with self.subTest(mode=mode), mock.patch.object(adapter, "_estimate", estimate):
                path = os.path.join(self.tmp.name, name)
                Image.new(mode, (48, 32), value).save(path)
                self._invoke(path=path)
                self.assertEqual(seen[-1], (128, 128, 128))

    def test_deep_values_without_a_known_brightness_are_refused(self):
        for mode, value, note in (("I", 70000, "0 to 65535"), ("I", -1, "0 to 65535"),
                                  ("F", 255.0, "0 is black"), ("F", float("nan"), "0 is black")):
            with self.subTest(mode=mode, value=value), self.assertRaisesRegex(ValueError, note):
                path = os.path.join(self.tmp.name, "deep.tif")
                Image.new(mode, (48, 32), value).save(path)
                self._invoke(path=path)

    def test_windows_username_fallback_uses_user_profile(self):
        for env, expected in (({"USERPROFILE": r"C:\Users\runneradmin"}, "runneradmin"),
                              ({"USERNAME": "existing"}, "existing"), ({}, "creativeworkshop")):
            with self.subTest(env=env), mock.patch.object(adapter.os, "name", "nt"), \
                    mock.patch.dict(os.environ, env, clear=True):
                adapter._ensure_windows_username()
                self.assertEqual(os.environ["USERNAME"], expected)

    def test_constant_prediction_becomes_finite_black_map(self):
        depth = adapter._normalise_depth(np.full((4, 5), 7.0, dtype=np.float32))
        values = np.asarray(depth)
        self.assertEqual(depth.mode, "L")
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(int(values.max()), 0)

    def test_single_row_prediction_preserves_dimensions(self):
        prediction = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
        result = adapter._normalise_depth(prediction)
        self.assertEqual(result.size, (4, 1))
        self.assertEqual(result.mode, "L")


    def test_single_column_prediction_preserves_dimensions(self):
        prediction = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
        result = adapter._normalise_depth(prediction)
        self.assertEqual(result.size, (1, 3))
        self.assertEqual(result.mode, "L")

    def test_non_finite_values_are_handled_without_nan_output(self):
        depth = adapter._normalise_depth(np.array([[np.nan, 1.0], [np.inf, 2.0]], dtype=np.float32))
        values = np.asarray(depth)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values.shape, (2, 2))

    def test_all_non_finite_prediction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no finite"):
            adapter._normalise_depth(np.full((3, 3), np.nan, dtype=np.float32))

    def test_invalid_prediction_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid prediction shape"):
            adapter._normalise_depth(np.zeros((1, 2, 3, 4), dtype=np.float32))

    def test_unsupported_capability_is_rejected(self):
        with self.assertRaisesRegex(LookupError, "does not implement"):
            self._invoke(capability="image.analyze.text@1")


class SeveralFrames(unittest.TestCase):
    def test_animations_and_pages_are_refused(self):
        import json, os, subprocess, sys, tempfile
        from PIL import Image
        adapter = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter.py")
        frames = [Image.new("RGB", (160, 120), c) for c in ("red", "green", "blue")]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("moving.gif", "pages.tif"):
                path = os.path.join(tmp, name)
                frames[0].save(path, save_all=True, append_images=frames[1:])
                request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                    "capability": "image.analyze.depth@1", "inputs": {"image": {"path": path}}, "output_dir": tmp,
                    "settings": {}}}
                out = subprocess.run([sys.executable, "-I", "-X", "utf8", adapter], input=json.dumps(request) + "\n",
                                     capture_output=True, text=True, encoding="utf-8").stdout
                self.assertIn("single-frame", json.dumps(json.loads(out.splitlines()[-1])), name)


if __name__ == "__main__":
    unittest.main()
