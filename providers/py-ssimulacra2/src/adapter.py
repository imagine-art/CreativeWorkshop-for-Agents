"""py-ssimulacra2 provider: speaks provider-protocol@1 and saves the smallest picture that still looks the same."""
import io
import json
import os
import sys
from importlib.metadata import version

import numpy as np
from PIL import Image, ImageCms, ImageOps
from ssimulacra2 import compute_ssimulacra2

PROVIDER = "py-ssimulacra2"
EXTENSIONS = {"avif": "avif", "webp": "webp", "jpeg": "jpg"}
SMALLEST = 16       # the score shrinks a picture several times and needs a few pixels to look at


class Unsupported(Exception):
    """A healthy file of a kind this tool cannot use."""


def _eight_bit(image):
    """A gray picture of 16 or 32 bits with 8, as it looks. Pillow's own convert() clips the samples instead."""
    levels = np.asarray(image)
    if image.mode.startswith("I;16"):
        gray = Image.fromarray((levels >> 8).astype(np.uint8))
        # A PNG transparency key names an exact 16-bit sample. Nearby shades can share its high byte.
        if "transparency" in image.info:
            opaque = levels != image.info["transparency"]
            gray.putalpha(Image.fromarray(opaque.astype(np.uint8) * 255))
        return gray
    # The same limits as the other picture tools: whole numbers are 16-bit grays, and decimals go a little past black and white.
    low, high, white = (0, 65535, 65535) if image.mode == "I" else (-0.125, 2.0, 1)
    if not (levels.min() >= low and levels.max() <= high):          # also when some are not numbers
        raise Unsupported("the gray values of this picture do not say what is black and what is white. Save it as a 16-bit TIFF or PNG")
    return Image.fromarray(np.rint(np.clip(levels / white, 0, 1) * 255).astype(np.uint8))


def _print_size(image):
    """The pixels per inch of the picture as it is shown, or None when the file does not say."""
    try:
        across, down = (float(n) for n in image.info["dpi"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not (1 < across < 65536 and 1 < down < 65536):       # 0 or 1 stands for "unknown" in many files
        return None
    return (down, across) if image.getexif().get(0x0112, 1) in (5, 6, 7, 8) else (across, down)


def _load(path):
    """The picture upright, in RGB or RGBA, with its colour profile."""
    # Reading via a stream avoids a second rotation of memory-mapped 16-bit TIFFs.
    with open(path, "rb") as stream, Image.open(stream) as im:
        if getattr(im, "n_frames", 1) > 1 and im.format != "TIFF":
            raise Unsupported("this picture moves; compressing it would keep only one frame")
        icc = im.info.get("icc_profile")
        alpha = im.has_transparency_data
        dpi = _print_size(im)
        im = ImageOps.exif_transpose(im)
        if im.mode == "CMYK":
            if icc:     # the profile describes ink, which screens and web formats do not have
                im = ImageCms.profileToProfile(im, io.BytesIO(icc), ImageCms.createProfile("sRGB"), outputMode="RGB")
            icc = None
        if im.mode.startswith(("I", "F")):
            im = _eight_bit(im)
        gray = im.mode in ("1", "L", "LA")
        im = im.convert("RGBA" if alpha else "RGB")
        # Converting high bit depths makes a new image without the original metadata.
        im.info["dpi"] = dpi
        return im, None if gray else icc


def _encode(im, icc, fmt, quality):
    out = io.BytesIO()
    extra = {"icc_profile": icc} if icc else {}
    if fmt == "avif":
        im.save(out, "AVIF", quality=quality, subsampling="4:4:4", speed=5, **extra)
    elif fmt == "webp":
        im.save(out, "WEBP", quality=quality, method=6, use_sharp_yuv=True, **extra)
    else:
        if im.info.get("dpi"):
            extra["dpi"] = im.info["dpi"]
        im.save(out, "JPEG", quality=quality, optimize=True, progressive=True,
                subsampling=0 if quality >= 90 else 2, **extra)
    return out.getvalue()


def _views(im, density):
    """What people see: at the size it is shown and, when parts are clear, on black and on white."""
    if im.mode == "RGBA":
        views = []
        for shade in (0, 255):
            page = Image.new("RGBA", im.size, (shade, shade, shade, 255))
            views.append(Image.alpha_composite(page, im).convert("RGB"))
    else:
        views = [im]
    if density > 1:
        size = [max(SMALLEST, round(side / density)) for side in im.size]
        views = [view.resize(size, Image.Resampling.LANCZOS) for view in views]
    files = []
    for view in views:
        file = io.BytesIO()
        view.save(file, "PNG", compress_level=0)
        files.append(file)
    return files


def _score(originals, data, mode, density):
    with Image.open(io.BytesIO(data)) as im:
        copies = _views(im.convert(mode), density)
    scores = []
    for original, copy in zip(originals, copies):
        original.seek(0)
        copy.seek(0)
        scores.append(float(compute_ssimulacra2(original, copy)))
    return min(scores)


def visually_lossless(path, s, out_dir):
    fmt, target, density = s["format"], s["match"], s["pixel_density"]
    im, icc = _load(path)
    if min(im.size) < SMALLEST:
        raise Unsupported(f"the picture is {im.width}x{im.height} and too small to score")
    if fmt == "jpeg" and im.mode == "RGBA":
        raise Unsupported("JPEG has no transparency")
    originals = _views(im, density)
    low, high, best = 30, 100, None
    while low <= high:      # a higher quality looks closer to the original, so halve the range each time
        quality = (low + high) // 2
        data = _encode(im, icc, fmt, quality)
        score = _score(originals, data, im.mode, density)
        if score >= target:
            best, high = (data, quality, score), quality - 1
        else:
            low = quality + 1
    if best is None and fmt == "webp":      # its colours are stored at half size, except without any loss
        out = io.BytesIO()
        im.save(out, "WEBP", lossless=True, method=6, **({"icc_profile": icc} if icc else {}))
        best = out.getvalue(), 100, 100.0
    if best is None:
        raise Unsupported(f"{fmt} cannot reach a match of {target} for this picture")
    data, quality, score = best
    out = os.path.join(out_dir, f"image.{EXTENSIONS[fmt]}")
    with open(out, "wb") as f:
        f.write(data)
    before = os.path.getsize(path)
    return {"image": {"type": "Image", "format": EXTENSIONS[fmt], "path": out, "props": {
        "width": im.width, "height": im.height, "match": round(score, 1), "quality": quality,
        "bytes": len(data), "original_bytes": before, "saved_percent": round(100 - 100 * len(data) / before, 1)}}}


HANDLERS = {"image.compress.visually-lossless": visually_lossless}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["image"]["path"], params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": version("ssimulacra2"), "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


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
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"{PROVIDER} does not implement {exc}", "check machine.yaml bindings")
        except Unsupported as exc:
            resp = _error(rid, "input.unsupported", str(exc), "use a still picture of at least 16x16 pixels, AVIF or WebP for transparency, or a lower match")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid image")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
