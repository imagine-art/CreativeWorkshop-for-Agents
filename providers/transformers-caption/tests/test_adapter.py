"""Caption adapter tests with a fake processor and model, without downloads."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import adapter  # noqa: E402


class TestCaptionAdapter(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, {"CW_FILES_DIR": str(self.root)}))
        adapter._load_model.cache_clear()
        self.addCleanup(adapter._load_model.cache_clear)

        self.processor = mock.Mock(return_value={"input_ids": [[1, 2]]})
        self.processor.batch_decode.return_value = ["<s>A café.</s>"]
        self.processor.post_process_generation.return_value = {adapter.TASK: "A café."}
        self.model = mock.Mock()
        self.model.generate.return_value = [[3, 4]]
        self.processor_loader = mock.Mock(return_value=self.processor)
        self.model_loader = mock.Mock(return_value=self.model)
        self.dtype = object()
        self.enterContext(mock.patch.dict(sys.modules, {
            "torch": SimpleNamespace(float32=self.dtype, inference_mode=nullcontext),
            "transformers": SimpleNamespace(
                Florence2Processor=SimpleNamespace(from_pretrained=self.processor_loader),
                Florence2ForConditionalGeneration=SimpleNamespace(from_pretrained=self.model_loader),
            ),
        }))
        self.model_dir = self.root / "florence-2-large"
        self.model_dir.mkdir()
        self.weights = self.model_dir / "model.safetensors"
        self.weights.touch()

    def _params(self, image, output="output"):
        return {
            "capability": adapter.CAPABILITY,
            "inputs": {"image": {"path": str(image)}},
            "settings": {},
            "output_dir": str(self.root / output),
        }

    def test_cpu_caption_corrects_orientation_and_writes_utf8(self):
        image = self.root / "rotated.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.new("L", (80, 40), 100).save(image, exif=exif)

        output = adapter.invoke(self._params(image))["outputs"]["caption"]

        self.assertEqual(output["format"], "txt")
        path = Path(output["path"])
        self.assertEqual(path.parent, self.root / "output")
        self.assertEqual(path.read_text(encoding="utf-8"), "A café.\n")
        options = self.processor.call_args.kwargs
        self.assertEqual((options["images"].mode, options["images"].size), ("RGB", (40, 80)))
        self.assertEqual(options["text"], "<MORE_DETAILED_CAPTION>")
        self.assertEqual(options["return_tensors"], "pt")
        self.model.generate.assert_called_once_with(
            input_ids=[[1, 2]], max_new_tokens=128, num_beams=3, do_sample=False,
        )
        self.processor.batch_decode.assert_called_once_with([[3, 4]], skip_special_tokens=False)
        self.processor.post_process_generation.assert_called_once_with(
            text="<s>A café.</s>", task=adapter.TASK, image_size=(40, 80),
        )

    def test_local_cpu_model_is_loaded_once_for_two_requests(self):
        image = self.root / "image.png"
        Image.new("RGB", (16, 12)).save(image)

        adapter.invoke(self._params(image, "first"))
        adapter.invoke(self._params(image, "second"))

        self.processor_loader.assert_called_once_with(self.model_dir, local_files_only=True, backend="pil")
        self.model_loader.assert_called_once_with(
            self.model_dir, local_files_only=True, use_safetensors=True, dtype=self.dtype,
        )
        self.model.to.assert_called_once_with("cpu")
        self.model.eval.assert_called_once_with()
        self.assertEqual(self.model.generate.call_count, 2)

    def test_transparent_png_uses_white_after_exif_orientation(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        prepared = []
        for hidden in (0, 255):
            path = self.root / f"transparent-{hidden}.png"
            image = Image.new("RGBA", (3, 2), (hidden, hidden, hidden, 0))
            image.putpixel((0, 0), (0, 0, 0, 255))
            image.putpixel((2, 1), (0, 0, 0, 128))
            image.save(path, exif=exif)

            adapter.invoke(self._params(path))
            prepared.append(self.processor.call_args.kwargs["images"])

        black_hidden, white_hidden = prepared
        self.assertEqual(black_hidden.tobytes(), white_hidden.tobytes())
        self.assertEqual((black_hidden.mode, black_hidden.size), ("RGB", (2, 3)))
        self.assertEqual(black_hidden.getpixel((1, 0)), (0, 0, 0))
        self.assertEqual(black_hidden.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(black_hidden.getpixel((0, 2)), (127, 127, 127))

    def test_palette_transparency_uses_white(self):
        path = self.root / "palette.png"
        image = Image.new("P", (2, 1))
        image.putpalette([0, 0, 0, 255, 0, 0])
        image.putpixel((1, 0), 1)
        image.save(path, transparency=1)

        adapter.invoke(self._params(path))

        prepared = self.processor.call_args.kwargs["images"]
        self.assertEqual(prepared.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(prepared.getpixel((1, 0)), (255, 255, 255))

    def test_empty_caption_does_not_write_an_output(self):
        image = self.root / "image.png"
        Image.new("RGB", (16, 12)).save(image)
        self.processor.post_process_generation.return_value = {adapter.TASK: ""}

        with self.assertRaisesRegex(ValueError, "empty caption"):
            adapter.invoke(self._params(image))

        self.assertFalse((self.root / "output" / "caption.txt").exists())

    def test_missing_weights_returns_setup_instruction_over_protocol(self):
        self.weights.unlink()
        image = self.root / "image.png"
        Image.new("RGB", (16, 12)).save(image)
        requests = [
            {"id": 1, "method": "describe"},
            {"id": 2, "method": "invoke", "params": self._params(image)},
            {"id": 3, "method": "shutdown"},
        ]
        stdin = io.StringIO("\n".join(map(json.dumps, requests)))
        stdout = io.StringIO()
        with mock.patch.object(sys, "stdin", stdin), mock.patch.object(sys, "stdout", stdout):
            adapter.main()

        describe, invocation, shutdown = map(json.loads, stdout.getvalue().splitlines())
        self.assertEqual(describe["result"]["bindings"], ["image.analyze.caption@1"])
        self.assertIn("weights were not found", invocation["error"]["message"])
        self.assertIn("cw add transformers-caption", invocation["error"]["data"]["fix"])
        self.assertEqual(shutdown["result"], {"ok": True})
        self.model_loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
