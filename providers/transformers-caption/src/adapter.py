"""Generate image captions on CPU with the runtime-installed Florence-2 model."""

import getpass
import json
import os
import sys
from functools import cache
from pathlib import Path

from PIL import Image, ImageOps


PROVIDER = "transformers-caption"
UPSTREAM_VERSION = "5.27.1"
CAPABILITY = "image.analyze.caption@1"
TASK = "<MORE_DETAILED_CAPTION>"


@cache
def _load_model():
    files_dir = Path(os.environ.get("CW_FILES_DIR") or Path(sys.prefix) / "files")
    model_dir = files_dir / "florence-2-large"
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"Florence-2 weights were not found in {model_dir}")

    # The isolated Windows environment can omit the username PyTorch expects.
    if os.name == "nt":
        try:
            getpass.getuser()
        except (ImportError, OSError):
            os.environ["USERNAME"] = Path(os.environ.get("USERPROFILE", "")).name or "creativeworkshop"

    import torch
    import transformers

    processor = transformers.Florence2Processor.from_pretrained(
        model_dir, local_files_only=True, backend="pil"
    )
    model = transformers.Florence2ForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, dtype=torch.float32
    )
    model.to("cpu")
    model.eval()
    return processor, model


def _caption(image):
    processor, model = _load_model()
    import torch

    inputs = processor(text=TASK, images=image, return_tensors="pt")
    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=128, num_beams=3, do_sample=False)
    decoded = processor.batch_decode(tokens, skip_special_tokens=False)[0]
    caption = processor.post_process_generation(text=decoded, task=TASK, image_size=image.size)[TASK]
    if not caption:
        raise ValueError("Florence-2 returned an empty caption")
    return caption


def invoke(params):
    capability = params["capability"]
    if capability != CAPABILITY:
        raise LookupError(f"{PROVIDER} does not implement {capability}")

    with Image.open(params["inputs"]["image"]["path"]) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.has_transparency_data:
            foreground = image.convert("RGBA")
            image = Image.new("RGB", foreground.size, "white")
            image.paste(foreground, mask=foreground.getchannel("A"))
        else:
            image = image.convert("RGB")
    caption = _caption(image)

    output_dir = Path(params["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "caption.txt"
    output.write_text(caption + "\n", encoding="utf-8")
    return {"outputs": {"caption": {"path": str(output), "format": "txt"}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        method = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            method = request["method"]
            if method == "describe":
                result = {"provider": PROVIDER, "upstream_version": UPSTREAM_VERSION,
                          "bindings": [CAPABILITY]}
            elif method == "invoke":
                result = invoke(request["params"])
            elif method == "shutdown":
                result = {"ok": True}
            else:
                raise ValueError(f"unknown method: {method}")
            response = {"jsonrpc": "2.0", "id": request_id, "result": result}
        except Exception as exc:
            response = {"jsonrpc": "2.0", "id": request_id, "error": {
                "code": -32000,
                "message": str(exc),
                "data": {
                    "code": "transformers-caption.failed",
                    "message": str(exc),
                    "fix": "check the input image and run `cw add transformers-caption` to prepare the model",
                },
            }}
        print(json.dumps(response), flush=True)
        if method == "shutdown":
            return


if __name__ == "__main__":
    main()
