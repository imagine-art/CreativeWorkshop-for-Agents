"""spandrel provider: speaks provider-protocol@1 to upscale pictures with Real-ESRGAN x4plus on the CPU."""
import json
import os
import sys

# PyTorch calls getpass.getuser during import. The isolated Windows environment
# can omit USERNAME and has no Unix pwd fallback.
if os.name == "nt" and not os.environ.get("USERNAME"):
    os.environ["USERNAME"] = "creativeworkshop"

import numpy as np
import spandrel
import torch
from PIL import Image, ImageOps

MODEL = "RealESRGAN_x4plus.safetensors"
TILE, PAD = 256, 48           # tiles of 256 pixels, each seen with 48 more on every side so the seams match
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
            raise RuntimeError(f"the model file {path} is missing; rebuild the tool with: cw add spandrel")
        model = spandrel.ModelLoader(device="cpu").load_from_file(path)
        if not isinstance(model, spandrel.ImageModelDescriptor) or model.scale != 4:
            raise RuntimeError(f"{MODEL} did not load as a 4x image model")
        _MODEL = model.eval()
    return _MODEL


def _upscale(rgb, tile=TILE, pad=PAD, scale=4):
    """rgb: height x width x 3, floats from 0 to 1. Downsample each padded tile before cropping."""
    model = _model()
    height, width, _ = rgb.shape
    out = np.empty((height * scale, width * scale, 3), dtype=np.float32)
    picture = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
    with torch.inference_mode():
        for top in range(0, height, tile):
            for left in range(0, width, tile):
                bottom, right = min(top + tile, height), min(left + tile, width)
                y0, x0 = max(top - pad, 0), max(left - pad, 0)
                y1, x1 = min(bottom + pad, height), min(right + pad, width)
                result = model(picture[:, :, y0:y1, x0:x1])[0].clamp_(0, 1).numpy()
                patch = result.transpose(1, 2, 0)
                if scale != 4:
                    patch = _resize(patch, ((x1 - x0) * scale, (y1 - y0) * scale))
                y, x = (top - y0) * scale, (left - x0) * scale
                out[top * scale:bottom * scale, left * scale:right * scale] = patch[
                    y:y + (bottom - top) * scale, x:x + (right - left) * scale]
    return out


def _resize(channels, size, how=Image.Resampling.LANCZOS):
    """Resize each float channel; used to go from 4x down to 2x or 3x, and for transparency."""
    return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(c), "F").resize(size, how))
                     for c in channels.transpose(2, 0, 1)], axis=2)


def _layers(image):
    """Split a picture into colour (floats, 3 channels), alpha (or None), and how to put it back together."""
    if image.mode in DEEP:
        transparent = image.info.get("transparency")
        samples = np.asarray(image.convert("I"), dtype=np.float32)
        alpha = None if transparent is None else np.where(samples == transparent, 0.0, 1.0).astype(np.float32)
        gray = np.clip(samples, 0, 65535) / 65535
        return np.repeat(gray[..., None], 3, axis=2), alpha, "I;16"
    if image.mode in ("L", "RGB", "1") and image.has_transparency_data:
        image = image.convert("RGBA" if image.mode == "RGB" else "LA")
    if image.mode == "P":
        image = image.convert("RGBA" if "transparency" in image.info else "RGB")
    elif image.mode == "PA":
        image = image.convert("RGBA")
    elif image.mode in ("1", "F", "La"):
        image = image.convert("LA" if image.mode == "La" else "L")
    elif image.mode not in ("L", "LA", "RGB", "RGBA"):
        image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    gray = image.mode in ("L", "LA")
    alpha = None
    if image.mode in ("LA", "RGBA"):
        alpha = np.asarray(image.getchannel("A"), dtype=np.float32) / 255
        image = image.convert("L" if gray else "RGB")
    colour = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    return colour, alpha, ("LA" if alpha is not None else "L") if gray else ("RGBA" if alpha is not None else "RGB")


def _assemble(colour, alpha, mode):
    if mode == "I;16":
        gray = np.round(np.clip(colour.mean(axis=2), 0, 1) * 65535).astype(np.uint16)
        if alpha is None:
            return Image.fromarray(gray)  # 16-bit gray
        mode, colour = "LA", np.repeat(gray[..., None] / 65535, 3, axis=2)  # transparency needs 8-bit gray here
    pixels = np.round(np.clip(colour, 0, 1) * 255).astype(np.uint8)
    picture = Image.fromarray(pixels, "RGB")
    if mode in ("L", "LA"):
        picture = Image.fromarray(np.round(np.clip(colour.mean(axis=2), 0, 1) * 255).astype(np.uint8), "L")
    if alpha is not None:
        picture.putalpha(Image.fromarray(np.round(np.clip(alpha, 0, 1) * 255).astype(np.uint8), "L"))
    return picture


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


def upscale(params):
    settings = params.get("settings") or {}
    scale = int(settings.get("scale", 4))
    if scale not in (2, 3, 4):
        raise ValueError("Choose an upscale factor of 2, 3 or 4")
    # Reading via a stream avoids a second rotation of memory-mapped 16-bit TIFFs.
    with open(params["inputs"]["image"]["path"], "rb") as stream, Image.open(stream) as image:
        if _several_frames(image):
            if image.format == "MPO":
                raise Refusal("this file holds several views, such as the two of a stereo photo, and only one can be upscaled",
                              "save the view you want as a picture of its own first")
            raise Refusal(f"this is an animation with {image.n_frames} frames, and only a still picture can be upscaled",
                          "take the frames out with image.animated.extract-frames and upscale those")
        width, height = image.size
        size = (width * scale, height * scale)
        if max(size) > MAX_SIDE or size[0] * size[1] > MAX_PIXELS:
            raise Refusal(f"{width}x{height} upscaled {scale} times would be {size[0]}x{size[1]}, larger than the "
                          f"{MAX_SIDE} pixels a side and {MAX_PIXELS // 1_000_000} megapixels this utility makes",
                          "use a smaller scale, or crop the picture first")
        dpi = _print_size(image)        # asked before loading, which can drop the camera orientation of a TIFF
        image.load()
        kind = "JPEG" if image.format == "MPO" else image.format
        icc = image.info.get("icc_profile")
        image = ImageOps.exif_transpose(image)
        exif = image.getexif()
    size = (image.width * scale, image.height * scale)
    if image.mode == "CMYK":          # the colours are converted, so its CMYK profile no longer applies
        icc = None
    colour, alpha, mode = _layers(image)
    colour = _upscale(colour, scale=scale)
    if alpha is not None:   # bilinear: Lanczos would leave a faint haze over fully transparent areas
        alpha = _resize(alpha[..., None], size, Image.Resampling.BILINEAR)[..., 0]
    picture = _assemble(colour, alpha, mode)

    kind = kind if kind in SAVE else "PNG"
    if kind == "JPEG" and picture.mode not in ("L", "RGB"):
        kind = "PNG"
    if picture.mode == "I;16" and kind not in ("PNG", "TIFF"):
        kind = "PNG"
    extra = {"quality": 95, "subsampling": 0} if kind == "JPEG" else {"lossless": True} if kind == "WEBP" else {}
    if icc:
        extra["icc_profile"] = icc
    if dpi:
        extra["dpi"] = dpi
    if exif and kind in ("JPEG", "PNG", "WEBP", "TIFF"):
        extra["exif"] = exif
    out = os.path.join(params["output_dir"], f"upscaled.{SAVE[kind]}")
    picture.save(out, format=kind, **extra)
    return {"outputs": {"image": {"path": out, "format": SAVE[kind],
                                  "props": {"width": picture.width, "height": picture.height,
                                            "scale": scale, "mode": picture.mode}}}}


HANDLERS = {"image.enhance.upscale@1": upscale}


def describe(_params):
    return {"provider": "spandrel", "upstream_version": spandrel.__version__, "bindings": sorted(HANDLERS)}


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
            resp = _error(rid, "provider.unsupported", f"spandrel does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid picture")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
