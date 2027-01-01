"""ddcolor provider: speaks provider-protocol@1 to colour black-and-white photos with DDColor on the CPU."""
import json
import os
import sys

# PyTorch calls getpass.getuser during import. The isolated Windows environment
# can omit USERNAME and has no Unix pwd fallback.
if os.name == "nt" and not os.environ.get("USERNAME"):
    os.environ["USERNAME"] = "creativeworkshop"

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ddcolor.model import DDColor

MODEL = "ddcolor_modelscope.bin"
SIDE = 512                    # the model always looks at the whole picture, fitted into 512 x 512
MAX_SIDE, MAX_PIXELS = 16384, 64_000_000
SAVE = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "TIFF": "tiff", "BMP": "bmp"}
DEEP = ("I;16", "I;16L", "I;16B", "I")
_MODEL = None


class Refusal(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _model():
    global _MODEL
    if _MODEL is None:
        folder = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
        path = os.path.join(folder, "model", MODEL)
        if not os.path.isfile(path):
            raise RuntimeError(f"the model file {path} is missing; rebuild the tool with: cw add ddcolor")
        # the settings in the config.json next to the model
        model = DDColor(encoder_name="convnext-l", decoder_name="MultiScaleColorDecoder", input_size=(SIDE, SIDE),
                        num_output_channels=2, last_norm="Spectral", do_normalize=False,
                        num_queries=100, num_scales=3, dec_layers=9)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        _MODEL = model.eval()
    return _MODEL


def _pixels(image):
    """The picture as RGB floats from 0 to 1, and its transparency as an 8-bit picture or None."""
    if image.mode in DEEP:
        samples = np.asarray(image.convert("I"), dtype=np.float32)
        key = image.info.get("transparency")
        alpha = None if key is None else Image.fromarray(np.where(samples == key, 0, 255).astype(np.uint8))
        return np.repeat((np.clip(samples, 0, 65535) / 65535)[..., None], 3, axis=2), alpha
    alpha = None
    if image.has_transparency_data:
        image = image.convert("RGBA")
        alpha = image.getchannel("A")
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255, alpha


def _colour(rgb, vividness):
    """Keep the lightness of every pixel and replace its colour by what the model sees in the whole picture."""
    height, width, _ = rgb.shape
    how = cv2.INTER_AREA if height > SIDE and width > SIDE else cv2.INTER_LINEAR
    small = cv2.cvtColor(cv2.resize(rgb, (SIDE, SIDE), interpolation=how), cv2.COLOR_RGB2Lab)
    small[..., 1:] = 0
    gray = cv2.cvtColor(small, cv2.COLOR_Lab2RGB)
    with torch.inference_mode():
        found = _model()(torch.from_numpy(gray.transpose(2, 0, 1).copy())[None])[0].numpy()
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    for channel in (0, 1):
        lab[..., channel + 1] = vividness * cv2.resize(found[channel], (width, height), interpolation=cv2.INTER_LINEAR)
    return np.round(np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1) * 255).astype(np.uint8)


def _several_frames(image):
    """Whether using only the first picture would lose a frame, a page or a view.

    Many phones add previews and depth maps to a JPEG, which Pillow then calls an MPO. So it does the two views of a
    stereo photo. An extra picture only belongs to the photo if the file calls it a preview, or says nothing about it
    and it is smaller on both sides.
    """
    if getattr(image, "n_frames", 1) == 1:
        return False
    if image.format != "MPO":
        return True
    width, height = image.size
    kinds = [entry["Attribute"]["MPType"] for entry in image.mpinfo.get(0xB002, ())]
    try:
        for n in range(1, image.n_frames):
            try:
                image.seek(n)
            except (OSError, ValueError, SyntaxError, EOFError):
                continue                    # listed, but cut off: there is nothing to lose
            kind = kinds[n] if n < len(kinds) else "Unknown"
            smaller = image.width < width and image.height < height
            if not (kind.startswith("Large Thumbnail") or kind == "Undefined" and smaller):
                return True
        return False
    finally:
        image.seek(0)


def _print_size(image):
    """The pixels per inch of the picture as it is shown, or None when the file does not say."""
    try:
        across, down = (float(n) for n in image.info["dpi"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not (1 < across < 65536 and 1 < down < 65536):       # 0 or 1 stands for "unknown" in many files
        return None
    return (down, across) if image.getexif().get(0x0112, 1) in (5, 6, 7, 8) else (across, down)


def colorize(params):
    vividness = float((params.get("settings") or {}).get("vividness", 1))
    if not 0 <= vividness <= 2:
        raise ValueError("Choose a vividness from 0 to 2")
    # Reading via a stream avoids a second rotation of memory-mapped 16-bit TIFFs.
    with open(params["inputs"]["image"]["path"], "rb") as stream, Image.open(stream) as image:
        if _several_frames(image):
            if image.format == "MPO":
                raise Refusal("this file holds several views, such as the two of a stereo photo, and only one can be coloured",
                              "save the view you want as a picture of its own first")
            raise Refusal(f"this is an animation with {image.n_frames} frames, and only a still picture can be coloured",
                          "take the frames out with image.animated.extract-frames and colour the one you need")
        width, height = image.size
        if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
            raise Refusal(f"{width}x{height} is larger than the {MAX_SIDE} pixels a side and "
                          f"{MAX_PIXELS // 1_000_000} megapixels this utility colours", "crop or shrink the picture first")
        dpi = _print_size(image)        # asked before loading, which can drop the camera orientation of a TIFF
        image.load()
        kind = "JPEG" if image.format == "MPO" else image.format
        icc = image.info.get("icc_profile")
        image = ImageOps.exif_transpose(image)
        exif = image.getexif()
    if icc and icc[16:20] != b"RGB ":     # a gray or CMYK profile does not fit the RGB result
        icc = None
    rgb, alpha = _pixels(image)
    picture = Image.fromarray(_colour(rgb, vividness))
    if alpha is not None:
        picture.putalpha(alpha)

    kind = kind if kind in SAVE else "PNG"
    extra = {"quality": 95, "subsampling": 0} if kind == "JPEG" else {"lossless": True} if kind == "WEBP" else {}
    if icc:
        extra["icc_profile"] = icc
    if dpi:
        extra["dpi"] = dpi
    if exif and kind in ("JPEG", "PNG", "WEBP", "TIFF"):
        # a scan's own description of its gray pixels must not end up in the colour file
        for tag in (258, 262, 277, 339) if kind == "TIFF" else ():
            exif.pop(tag, None)
        extra["exif"] = exif
    out = os.path.join(params["output_dir"], f"colorized.{SAVE[kind]}")
    picture.save(out, format=kind, **extra)
    return {"outputs": {"image": {"path": out, "format": SAVE[kind],
                                  "props": {"width": picture.width, "height": picture.height, "mode": picture.mode}}}}


HANDLERS = {"image.restore.colorize@1": colorize}


def describe(_params):
    return {"provider": "ddcolor", "upstream_version": "2adb63f", "bindings": sorted(HANDLERS)}


def invoke(params):
    handler = HANDLERS.get(params.get("capability"))
    if handler is None:
        raise LookupError(params.get("capability"))
    return handler(params)


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except Refusal as exc:
            resp = _error(rid, "input.unsupported", str(exc), exc.fix)
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"ddcolor does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid picture")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
