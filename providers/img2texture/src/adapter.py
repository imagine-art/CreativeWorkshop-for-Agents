"""img2texture provider: speaks provider-protocol@1 for creating seamless tileable textures."""
import importlib.metadata
import io
import json
import math
import os
import sys
from array import array

from PIL import Image, ImageCms, ImageOps
from img2texture import image_to_seamless

# A phone photo can have 200 million pixels (16320 x 12240). Pillow refuses anything over 179 million as a possible
# decompression bomb, so such photos failed before any work was done; a real bomb is still refused over 420 million.
Image.MAX_IMAGE_PIXELS = 210_000_000

PROVIDER = "img2texture"


def _from_32bit(image):
    """32-bit grays as 16-bit ones: whole numbers 0 to 65535, or decimals from 0 (black) to 1 (white)."""
    low, high = image.getextrema()
    if image.mode == "I":
        if low < 0 or high > 65535:
            raise ValueError("this picture has whole-number values outside 0 to 65535, so it cannot be read as a "
                             "16-bit gray. Save it as an unsigned 16-bit TIFF")
        return image.convert("I;16")
    # The extrema skip values that are not a number; one of those spoils the sum.
    if not (math.isfinite(sum(array("f", image.tobytes()))) and low >= -0.125 and high <= 2.0):
        raise ValueError("this picture's float values are not all between -0.125 and 2: 0 is black and 1 is white. "
                         "Save it with values from 0 to 1, or as a 16-bit TIFF")
    return image.point(lambda value: value * 65535 + 0.5).convert("I").convert("I;16")     # both conversions clip


def _to_8bit(image):
    """Scale 16-bit grays to 8-bit; Pillow's own convert() clips them to white."""
    if image.mode in ("I", "F"):
        image = _from_32bit(image)
    if not image.mode.startswith("I;16"):
        return image
    samples = image.convert("I")
    transparent = samples.info.pop("transparency", None)
    image = samples.point(lambda value: (value + 128) / 257).convert("L")
    if transparent is not None:
        alpha = [255] * 65536
        alpha[transparent] = 0
        image.putalpha(samples.point(alpha, "L"))
    return image


def _to_rgb(image, icc):
    """The texture is RGB, so a print or grayscale profile no longer fits it: apply that one, and keep an RGB one."""
    alpha = image.convert("RGBA").getchannel("A") if image.has_transparency_data else None
    if icc and icc[16:20] != b"RGB ":
        kind = {b"CMYK": "CMYK", b"GRAY": "L"}.get(icc[16:20])
        if kind and (image.mode == "CMYK") == (kind == "CMYK"):
            try:
                image = ImageCms.profileToProfile(image.convert(kind), ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                                  ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ImageCms.PyCMSError, OSError):
                pass                    # a damaged profile says nothing about the colours
        icc = None
    if alpha:
        image = image.convert("RGB")
        image.putalpha(alpha)
        image.info.pop("transparency", None)    # a see-through palette colour is in the alpha now
    return image, icc


def _several_frames(image):
    """Whether using only the first picture would lose a frame, a page or a view.

    Phones and cameras add previews, depth maps and gain maps to a photo. Pillow calls such a JPEG an MPO, but so it
    does the two views of a stereo photo. An extra picture is only a companion of the photo if the file calls it a
    preview, or says nothing about it and it is smaller than the photo on both sides. When in doubt, it is a view.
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
            smaller = image.width < width and image.height < height
            kind = kinds[n] if n < len(kinds) else "Unknown"
            if not (kind.startswith("Large Thumbnail") or kind == "Undefined" and smaller):
                return True
        return False
    finally:
        image.seek(0)


def make_tileable(inp, s, out_dir):
    overlap = float(s.get("overlap", 0.2))
    with Image.open(inp) as im:
        if _several_frames(im):
            raise ValueError("This operation requires a single-frame image to avoid losing pages, frames or views")
        im.load()
        src, icc = _to_rgb(_to_8bit(ImageOps.exif_transpose(im)), im.info.get("icc_profile"))
        dpi = im.info.get("dpi")
    if int(min(src.size) * overlap) < 1:        # the library blends a strip this wide, and fails on an empty one
        raise ValueError(f"the picture is {src.width} x {src.height} pixels, too small to blend with an overlap of "
                         f"{overlap:g}: each side needs at least {math.ceil(1 / overlap)} pixels at this overlap")
    if src.has_transparency_data:
        # the library returns RGB only, so blend premultiplied colour and alpha separately
        pre = src.convert("RGBA").convert("RGBa")
        color = image_to_seamless(Image.merge("RGB", pre.split()[:3]), overlap=overlap)
        alpha = image_to_seamless(pre.split()[3].convert("RGB"), overlap=overlap).getchannel(0)
        result = Image.merge("RGBa", (*color.split(), alpha)).convert("RGBA")
    else:
        result = image_to_seamless(src.convert("RGB"), overlap=overlap)
    out = os.path.join(out_dir, "tileable.png")
    result.info.pop("icc_profile", None)
    result.save(out, "PNG", icc_profile=icc, dpi=dpi)
    return {"image": {"path": out, "format": "png",
                      "props": {"width": result.width, "height": result.height, "format": "png",
                                "overlap": overlap, "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "material.texture.make-tileable":
        raise LookupError(cap)
    return {"outputs": make_tileable(params["inputs"]["image"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("img2texture")
    except Exception:
        ver = "1.1.2.post2"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["material.texture.make-tileable@1"]}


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
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"img2texture does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid image")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
