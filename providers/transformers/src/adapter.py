"""Transformers provider: CPU relative-depth estimation with Depth Anything V2 Small."""
import json
import math
import os
import sys
from array import array

import numpy as np
from PIL import Image, ImageOps

PROVIDER = "transformers"
UPSTREAM_VERSION = "5.27.1"
CAPABILITY = "image.analyze.depth@1"
RELIGHT = "image.effects.relight@1"
BINDINGS = [CAPABILITY, RELIGHT]
MODEL_FILES = "depth-anything-v2-small"
_PROCESSOR = None
_MODEL = None


def _model_dir():
    files_dir = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
    return os.path.join(files_dir, MODEL_FILES)


def _ensure_windows_username():
    """Provide a username when the isolated Windows runtime omits it."""
    if os.name != "nt":
        return

    username_keys = ("LOGNAME", "USER", "LNAME", "USERNAME")

    if any(os.environ.get(key) for key in username_keys):
        return

    import ntpath

    user_profile = os.environ.get("USERPROFILE", "")
    username = ntpath.basename(user_profile.rstrip("\\/"))

    os.environ["USERNAME"] = username or "creativeworkshop"


def _load_estimator():
    """Load the pinned model once, strictly from the runtime-installed local files."""
    global _PROCESSOR, _MODEL

    if _PROCESSOR is None or _MODEL is None:
        _ensure_windows_username()
        import torch

        from transformers import AutoModelForDepthEstimation
        from transformers.models.dpt.image_processing_pil_dpt import (
            DPTImageProcessorPil,
        )

        model_dir = _model_dir()

        if not os.path.isfile(os.path.join(model_dir, "model.safetensors")):
            raise FileNotFoundError(
                f"Depth Anything V2 Small weights were not found in {model_dir}; "
                "run `bin/cw add transformers` while connected to the internet"
            )

        # Use the explicit PIL backend instead of AutoImageProcessor.
        _PROCESSOR = DPTImageProcessorPil.from_pretrained(
            model_dir,
            local_files_only=True,
        )

        _MODEL = AutoModelForDepthEstimation.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
        )

        _MODEL.to("cpu")
        _MODEL.eval()

    return _PROCESSOR, _MODEL

def _normalise_depth(prediction):
    """Convert a 2-D prediction to an 8-bit grayscale image."""
    values = np.asarray(prediction, dtype=np.float32)

    # Remove leading batch/channel dimensions, but retain H and W.
    while values.ndim > 2 and values.shape[0] == 1:
        values = values[0]

    if values.ndim != 2 or not values.size:
        raise ValueError("depth model returned an invalid prediction shape")

    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("depth model returned no finite depth values")

    low = float(values[finite].min())
    high = float(values[finite].max())
    values = np.nan_to_num(values, nan=low, posinf=high, neginf=low)

    if high - low <= 1e-8:
        pixels = np.zeros(values.shape, dtype=np.uint8)
    else:
        scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
        pixels = np.rint(scaled * 255.0).astype(np.uint8)

    return Image.fromarray(pixels)


def _predict_depth(image):
    processor, model = _load_estimator()
    import torch

    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs)
    processed = processor.post_process_depth_estimation(
        outputs, target_sizes=[(image.height, image.width)]
    )
    if not processed or "predicted_depth" not in processed[0]:
        raise ValueError("depth model did not return predicted_depth")
    values = np.asarray(processed[0]["predicted_depth"], dtype=np.float32)
    while values.ndim > 2 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 2 or not values.size:
        raise ValueError("depth model returned an invalid prediction shape")
    return values


def _estimate(image):
    return _normalise_depth(_predict_depth(image))


def _to_8bit(image):
    """Scale deep grays to 8-bit; Pillow's own convert() clips them to white, and the model sees nothing."""
    if image.mode == "F":
        low, high = image.getextrema()
        # The extrema skip values that are not a number; one of those spoils the sum.
        if not (math.isfinite(sum(array("f", image.tobytes()))) and low >= -0.125 and high <= 2.0):
            raise ValueError("this picture's float values are not all between -0.125 and 2: 0 is black and 1 is "
                             "white. Save it with values from 0 to 1, or as a 16-bit TIFF")
        return image.point(lambda value: value * 255 + 0.5).convert("L")       # the conversion clips
    if image.mode == "I":
        low, high = image.getextrema()
        if low < 0 or high > 65535:
            raise ValueError("this picture has whole-number values outside 0 to 65535, so it cannot be read as a "
                             "16-bit gray. Save it as an unsigned 16-bit TIFF")
    elif not image.mode.startswith("I;16"):
        return image
    return image.convert("I").point(lambda value: (value + 128) / 257).convert("L")


def invoke(params):
    capability = params["capability"]
    if capability not in BINDINGS:
        raise LookupError(f"{PROVIDER} does not implement {capability}")

    source = params["inputs"]["image"]["path"]
    output_dir = params["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    if capability == RELIGHT:
        if os.path.dirname(__file__) not in sys.path:
            sys.path.insert(0, os.path.dirname(__file__))
        import relight
        try:
            return {"outputs": relight.apply(
                source, params.get("settings") or {}, output_dir, _predict_depth
            )}
        except relight.Invalid as exc:
            raise ValueError(str(exc)) from exc
        except relight.Unsuitable:
            raise

    with Image.open(source) as opened:
        image = _to_8bit(ImageOps.exif_transpose(opened)).convert("RGB")
        width, height = image.size
        depth = _estimate(image)

    if depth.size != (width, height):
        raise ValueError(
            f"depth model returned {depth.size[0]}x{depth.size[1]}, "
            f"expected {width}x{height}"
        )

    output = os.path.join(output_dir, "depth.png")
    depth.save(output, format="PNG")
    return {"outputs": {"depth": {
        "path": output,
        "format": "png",
        "props": {"width": width, "height": height, "mode": "L", "depth_kind": "relative"},
    }}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")
        try:
            method = request.get("method")
            if method == "describe":
                result = {"provider": PROVIDER, "upstream_version": UPSTREAM_VERSION,
                          "bindings": list(BINDINGS)}
            elif method == "invoke":
                result = invoke(request.get("params") or {})
            elif method == "shutdown":
                response = {"jsonrpc": "2.0", "id": request_id, "result": {"ok": True}}
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            response = {"jsonrpc": "2.0", "id": request_id, "result": result}
        except Exception as exc:
            code = "transformers.failed"
            fix = "check the input image and provider installation"
            name = type(exc).__name__
            if name == "Unsuitable":
                code = "input.unsuitable"
                fix = "use a photo with visible shape, fewer than 9 lamps, or a smaller picture"
            elif isinstance(exc, ValueError):
                code = "input.invalid"
                fix = "see the description of the setting"
            response = {"jsonrpc": "2.0", "id": request_id,
                        "error": {"code": -32000, "message": str(exc),
                                  "data": {"code": code, "message": str(exc), "fix": fix}}}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
