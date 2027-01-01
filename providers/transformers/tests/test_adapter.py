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




class FakeCharacterEmbedder:
    """Deterministic lightweight embedder for offline unit tests (no model download)."""

    def embed(self, images, batch_size=16):
        vecs = []
        for img in images:
            thumb = img.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
            arr = (np.asarray(thumb, dtype=np.float32) / 255.0) - 0.5
            # Combine spatial grid + color channel stats so visual changes shift cosine similarity
            feat = np.concatenate([arr.reshape(-1), arr.mean(axis=(0, 1)) * 4.0, arr.std(axis=(0, 1)) * 4.0])
            norm = float(np.linalg.norm(feat)) + 1e-8
            vecs.append((feat / norm).astype(np.float32))
        return np.stack(vecs, axis=0)


def _draw_test_character(size=(128, 96), dx=0, jacket=(215, 55, 50), hat=(40, 105, 210), present=True):
    from PIL import ImageDraw

    img = Image.new("RGB", size, (225, 236, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, int(size[1] * 0.78), size[0], size[1]], fill=(168, 196, 152))
    if not present:
        return img
    cx = size[0] // 2 + dx
    cy = int(size[1] * 0.50)
    draw.rectangle([cx - 14, cy, cx + 14, cy + 26], fill=jacket, outline=(25, 25, 30), width=2)
    draw.ellipse([cx - 14, cy - 26, cx + 14, cy + 2], fill=(248, 214, 174), outline=(25, 25, 30), width=2)
    draw.pieslice([cx - 16, cy - 32, cx + 16, cy - 10], start=180, end=360, fill=hat, outline=(20, 20, 25), width=2)
    return img


def _write_test_video(frames, path, fps=8):
    import av

    with av.open(path, mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height = frames[0].size
        stream.pix_fmt = "yuv420p"
        for pil_img in frames:
            vframe = av.VideoFrame.from_image(pil_img)
            for packet in stream.encode(vframe):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class TestCharacterConsistency(unittest.TestCase):
    def setUp(self):
        import character_consistency as cc

        self.cc = cc
        self.tmp = tempfile.TemporaryDirectory()
        self.ref_path = os.path.join(self.tmp.name, "ref.png")
        _draw_test_character(size=(128, 128)).save(self.ref_path)
        self.embedder = FakeCharacterEmbedder()

    def tearDown(self):
        self.tmp.cleanup()

    def test_sample_times_start_at_the_first_picture(self):
        import av
        from fractions import Fraction

        path = os.path.join(self.tmp.name, "offset.mp4")
        with av.open(path, mode="w") as out:
            stream = out.add_stream("mpeg4", rate=8)
            stream.width = stream.height = 128
            stream.pix_fmt = "yuv420p"
            picture = _draw_test_character(size=(128, 128))
            for i in range(24):
                frame = av.VideoFrame.from_image(picture)
                frame.time_base = Fraction(1, 8)
                frame.pts = i + 80
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        frames, meta = self.cc._sample_video_frames(path, 2)
        self.assertEqual([t for _, t, _ in frames], [0, 0.5, 1, 1.5, 2, 2.5])
        self.assertEqual(meta["duration_seconds"], 3.0)

    def test_describe_lists_character_consistency(self):
        import io
        import json

        req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "describe"}) + "\n"
        out = io.StringIO()
        with mock.patch.object(sys, "stdin", io.StringIO(req)), mock.patch.object(sys, "stdout", out):
            adapter.main()
        resp = json.loads(out.getvalue().strip())
        self.assertIn("image.analyze.depth@1", resp["result"]["bindings"])
        self.assertIn("video.analyze.character-consistency@1", resp["result"]["bindings"])

    def test_consistent_video_has_no_drift(self):
        import json

        vid = os.path.join(self.tmp.name, "consistent.mp4")
        frames = [_draw_test_character(dx=i % 4 - 2) for i in range(12)]
        _write_test_video(frames, vid, fps=8)

        out_dir = os.path.join(self.tmp.name, "out_ok")
        with mock.patch.object(self.cc, "_load_embedder", return_value=self.embedder):
            result = adapter.invoke({
                "capability": "video.analyze.character-consistency@1",
                "inputs": {"video": {"path": vid}, "reference": {"path": self.ref_path}},
                "settings": {"sample_rate": 4, "threshold": 0.72, "presence_threshold": 0.45},
                "output_dir": out_dir,
            })

        report_out = result["outputs"]["report"]
        sheet_out = result["outputs"]["contact_sheet"]
        self.assertTrue(os.path.isfile(report_out["path"]))
        self.assertTrue(os.path.isfile(sheet_out["path"]))
        with Image.open(sheet_out["path"]) as sheet:
            self.assertEqual(sheet.size, (sheet_out["props"]["width"], sheet_out["props"]["height"]))

        with open(report_out["path"], encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertEqual(report["summary"]["drift_range_count"], 0)
        self.assertEqual(report["summary"]["missing_frames"], 0)
        self.assertGreater(report["summary"]["overall_score"], 0.75)

    def test_detects_mid_clip_drift_range(self):
        import json

        vid = os.path.join(self.tmp.name, "drift.mp4")
        frames = []
        for i in range(24):
            if 8 <= i < 16:
                frames.append(_draw_test_character(jacket=(35, 190, 70), hat=(175, 45, 195)))
            else:
                frames.append(_draw_test_character())
        _write_test_video(frames, vid, fps=8)

        out_dir = os.path.join(self.tmp.name, "out_drift")
        with mock.patch.object(self.cc, "_load_embedder", return_value=self.embedder):
            result = adapter.invoke({
                "capability": "video.analyze.character-consistency@1",
                "inputs": {"video": {"path": vid}, "reference": {"path": self.ref_path}},
                "settings": {"sample_rate": 4, "threshold": 0.78, "presence_threshold": 0.45, "color_weight": 0.45},
                "output_dir": out_dir,
            })

        with open(result["outputs"]["report"]["path"], encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertGreaterEqual(report["summary"]["drift_range_count"], 1)
        first_range = report["drift_ranges"][0]
        self.assertGreaterEqual(first_range["start_seconds"], 0.75)
        self.assertLessEqual(first_range["start_seconds"], 1.25)
        self.assertIn("color_palette_shift", first_range["reasons"])

    def test_detects_missing_character_frames(self):
        import json

        vid = os.path.join(self.tmp.name, "missing.mp4")
        frames = [Image.new("RGB", (128, 96), (10, 10, 10)) for _ in range(12)]
        _write_test_video(frames, vid, fps=8)

        out_dir = os.path.join(self.tmp.name, "out_missing")
        with mock.patch.object(self.cc, "_load_embedder", return_value=self.embedder):
            result = adapter.invoke({
                "capability": "video.analyze.character-consistency@1",
                "inputs": {"video": {"path": vid}, "reference": {"path": self.ref_path}},
                "settings": {"sample_rate": 4, "threshold": 0.85, "presence_threshold": 0.75},
                "output_dir": out_dir,
            })

        with open(result["outputs"]["report"]["path"], encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertEqual(report["summary"]["missing_frames"], report["summary"]["sampled_frames"])
        self.assertEqual(report["summary"]["overall_score"], 0.0)
        self.assertTrue(any("not detected" in w for w in report["warnings"]))

    def test_extra_references_zip_and_fixed_region(self):
        import json
        import zipfile

        alt_ref = os.path.join(self.tmp.name, "alt.png")
        _draw_test_character(size=(128, 128), jacket=(40, 180, 90), hat=(170, 50, 190)).save(alt_ref)
        zip_path = os.path.join(self.tmp.name, "refs.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(alt_ref, arcname="alt.png")
            zf.writestr("notes.txt", "ignored")

        vid = os.path.join(self.tmp.name, "alt_clip.mp4")
        frames = [_draw_test_character(jacket=(40, 180, 90), hat=(170, 50, 190)) for _ in range(8)]
        _write_test_video(frames, vid, fps=8)

        out_dir = os.path.join(self.tmp.name, "out_multi")
        with mock.patch.object(self.cc, "_load_embedder", return_value=self.embedder):
            result = adapter.invoke({
                "capability": "video.analyze.character-consistency@1",
                "inputs": {
                    "video": {"path": vid},
                    "reference": {"path": self.ref_path},
                    "extra_references": {"path": zip_path},
                },
                "settings": {"sample_rate": 4, "region": "0.1,0.05,0.8,0.9"},
                "output_dir": out_dir,
            })

        with open(result["outputs"]["report"]["path"], encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertEqual(len(report["references"]), 2)
        self.assertEqual(report["frames"][0]["best_reference"], "alt.png")
        self.assertTrue(any("Skipped 1 non-image" in w for w in report["warnings"]))

    def test_rejects_invalid_settings_and_inputs(self):
        vid = os.path.join(self.tmp.name, "tiny.mp4")
        _write_test_video([_draw_test_character() for _ in range(4)], vid, fps=8)

        with self.assertRaises(self.cc.ConsistencyError) as ctx:
            self.cc.analyze_character_consistency(
                vid, self.ref_path, os.path.join(self.tmp.name, "bad1"),
                {"threshold": 0.5, "presence_threshold": 0.6},
                embedder=self.embedder,
            )
        self.assertEqual(ctx.exception.code, "setting.invalid")

        with self.assertRaises(self.cc.ConsistencyError) as ctx2:
            self.cc.analyze_character_consistency(
                vid, self.ref_path, os.path.join(self.tmp.name, "bad2"),
                {"region": "0.5,0.5,0.8,0.8"},
                embedder=self.embedder,
            )
        self.assertEqual(ctx2.exception.code, "setting.invalid")

        bad_vid = os.path.join(self.tmp.name, "not_a_video.mp4")
        with open(bad_vid, "wb") as handle:
            handle.write(b"not a valid video")
        with self.assertRaises(self.cc.ConsistencyError) as ctx3:
            self.cc.analyze_character_consistency(
                bad_vid, self.ref_path, os.path.join(self.tmp.name, "bad3"),
                {},
                embedder=self.embedder,
            )
        self.assertEqual(ctx3.exception.code, "input.invalid")

    def test_deterministic_results(self):
        import json

        vid = os.path.join(self.tmp.name, "det.mp4")
        _write_test_video([_draw_test_character() for _ in range(8)], vid, fps=8)
        out1 = os.path.join(self.tmp.name, "det1")
        out2 = os.path.join(self.tmp.name, "det2")
        self.cc.analyze_character_consistency(vid, self.ref_path, out1, {"sample_rate": 4}, embedder=self.embedder)
        self.cc.analyze_character_consistency(vid, self.ref_path, out2, {"sample_rate": 4}, embedder=self.embedder)
        with open(os.path.join(out1, "consistency-report.json"), encoding="utf-8") as f1, open(
            os.path.join(out2, "consistency-report.json"), encoding="utf-8"
        ) as f2:
            self.assertEqual(json.load(f1), json.load(f2))


if __name__ == "__main__":
    unittest.main()
