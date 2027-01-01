"""Colour provider: speaks provider-protocol@1 for 3D LUTs, grading pictures and simulating colour blindness."""
import codecs
import io
import json
import math
import os
import sys
import tempfile
from array import array

import colour
import numpy as np
from PIL import Image, ImageCms, ImageOps

PROVIDER = "colour-science"


BLOCK = 1 << 18     # pixels changed at a time: the interpolation of a LUT needs about 450 bytes for each

# Tritan colour blindness, from Brettel, Vienot and Mollon (1997) with the numbers of libDaltonLens (public domain).
# A plane through the grays splits the colours in two, and each side has its own matrix for linear light.
TRITAN_SPLIT = np.array([0.03901, -0.02788, -0.01113])
TRITAN = np.array([[[1.01277, 0.13548, -0.14826], [-0.01243, 0.86812, 0.14431], [0.07589, 0.80500, 0.11911]],
                   [[0.93678, 0.18979, -0.12657], [0.06154, 0.81526, 0.12320], [-0.37562, 1.12767, 0.24796]]])


READABLE = (".cube", ".spi3d", ".spi1d", ".csp")


def _lut_text(data):
    """The reader takes only UTF-8, and an invisible mark at the start for data. Titles are written in any encoding."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", "replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def _read_lut(path):
    name = os.path.basename(path)
    kind = os.path.splitext(name)[1].lower()
    if kind not in READABLE:
        raise ValueError(f"cannot read a LUT in the format of {name!r}. Export the look as one of: {', '.join(READABLE)}")
    with open(path, "rb") as f:
        text = _lut_text(f.read())
    with tempfile.TemporaryDirectory() as tmp:
        copy = os.path.join(tmp, "look" + kind)
        with open(copy, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        try:
            lut = colour.read_LUT(copy)
        except Exception as exc:
            raise ValueError(f"the LUT {name!r} is damaged or incomplete. Export or download it again") from exc
    # A value that is not a number would come out as black.
    for step in lut.sequence if isinstance(lut, colour.LUTSequence) else [lut]:
        if hasattr(step, "table") and not (np.isfinite(step.table).all() and np.isfinite(step.domain).all()):
            raise ValueError(f"the LUT {name!r} holds values that are not numbers. Export or download it again")
    return lut


def _in_blocks(image, change):
    """Change a picture block by block. A photo in one piece takes several gigabytes of memory."""
    pixels = np.asarray(image)
    out = np.empty_like(pixels)
    rows = max(1, BLOCK // pixels.shape[1])
    for top in range(0, len(pixels), rows):
        block = pixels[top:top + rows].astype(np.float64) / 255.0
        out[top:top + rows] = np.rint(np.clip(change(block), 0.0, 1.0) * 255.0)
    return Image.fromarray(out, mode="RGB")


def _build_preset_lut(preset, size=17, strength=1.0):
    lut = colour.LUT3D(size=int(size), name=f"CreativeWorkshop-{preset}")
    t = lut.table.copy()
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    if preset == "warm":
        graded = np.stack([
            np.clip(r * 1.07 + 0.02, 0.0, 1.0),
            np.clip(g * 1.01 + 0.005, 0.0, 1.0),
            np.clip(b * 0.90, 0.0, 1.0),
        ], axis=-1)
    elif preset == "cool":
        graded = np.stack([
            np.clip(r * 0.91, 0.0, 1.0),
            np.clip(g * 0.99 + 0.005, 0.0, 1.0),
            np.clip(b * 1.08 + 0.02, 0.0, 1.0),
        ], axis=-1)
    elif preset == "film":
        # Gentle S-curve with slightly lifted shadows and warm highlights.
        s_curve = 0.04 + 0.92 * (3 * t * t - 2 * t * t * t) * 0.45 + 0.55 * (0.04 + 0.92 * t)
        graded = np.stack([
            np.clip(s_curve[..., 0] * 1.03, 0.0, 1.0),
            np.clip(s_curve[..., 1] * 1.00, 0.0, 1.0),
            np.clip(s_curve[..., 2] * 0.95 + 0.015, 0.0, 1.0),
        ], axis=-1)
    elif preset == "fade":
        graded = np.clip(0.08 + 0.84 * t, 0.0, 1.0)
    elif preset == "high-contrast":
        graded = np.clip((t - 0.5) * 1.32 + 0.5, 0.0, 1.0)
    elif preset == "identity":
        graded = t
    else:
        raise ValueError(f"invalid LUT preset {preset!r}")
    alpha = max(0.0, min(1.0, float(strength)))
    lut.table = np.clip((1.0 - alpha) * t + alpha * graded, 0.0, 1.0)
    return lut


def lut_create(inp, s, out_dir):
    with open(inp, "rb") as f:
        overrides = json.loads(f.read())      # finds out by itself whether it is UTF-8 or UTF-16
    if not isinstance(overrides, dict):
        raise ValueError("LUT spec must be a JSON object")
    preset = overrides.get("preset", s.get("preset", "warm"))
    size = overrides.get("size", s.get("size", 17))
    strength = overrides.get("strength", s.get("strength", 1.0))
    if type(size) is not int or not 2 <= size <= 65:
        raise ValueError("size must be an integer between 2 and 65")
    if type(strength) not in (int, float) or not 0 <= strength <= 1:
        raise ValueError("strength must be a number between 0 and 1")
    lut = _build_preset_lut(preset, size=size, strength=strength)
    out = os.path.join(out_dir, f"{preset}.cube")
    colour.write_LUT(lut, out)
    return {"lut": {"path": out, "format": "cube",
                    "props": {"format": "cube", "preset": preset, "size": size,
                              "bytes": os.path.getsize(out)}}}


def lut_convert(inp, s, out_dir):
    fmt = str(s.get("format", "cube")).lower()
    target_size = int(s.get("size", 0))
    lut = _read_lut(inp)
    if target_size >= 2 and isinstance(lut, colour.LUT3D) and lut.size != target_size:
        grid = colour.LUT3D.linear_table(target_size, lut.domain)
        lut = colour.LUT3D(table=lut.apply(grid), name=lut.name, domain=lut.domain)
    is_3d = isinstance(lut, colour.LUT3D)
    if (fmt == "spi3d" and not is_3d) or (fmt == "spi1d" and is_3d):
        raise ValueError(f"{fmt} cannot hold a {'3D' if is_3d else '1D'} LUT: choose cube or csp")
    if fmt == "spi3d" and not np.array_equal(lut.domain, [[0, 0, 0], [1, 1, 1]]):
        low, high = lut.domain.min(), lut.domain.max()
        raise ValueError(f"spi3d only takes colours from 0 to 1, but this LUT covers {low:g} to {high:g}: choose cube or csp")
    out = os.path.join(out_dir, f"converted.{fmt}")
    colour.write_LUT(lut, out)
    size = int(getattr(lut, "size", 0))
    return {"lut": {"path": out, "format": fmt,
                    "props": {"format": fmt, "size": size, "bytes": os.path.getsize(out)}}}


def _to_srgb(im):
    """LUTs expect sRGB values, and the result is saved without a profile, so convert a photo that has one."""
    icc = im.info.get("icc_profile")
    kind = "CMYK" if im.mode == "CMYK" else "L" if im.mode in ("1", "L", "LA") else "RGB"
    if not icc or icc[16:20] != {"CMYK": b"CMYK", "L": b"GRAY", "RGB": b"RGB "}[kind]:
        return im.convert("RGB")
    try:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        return ImageCms.profileToProfile(im.convert(kind), profile, ImageCms.createProfile("sRGB"), outputMode="RGB")
    except (ImageCms.PyCMSError, OSError):      # a damaged profile is no reason to refuse the photo
        return im.convert("RGB")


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


def _recolour(inp, out, change):
    """Change the colours of any picture as sRGB values from 0 to 1. Keeps its transparency and print size."""
    with Image.open(inp) as im:
        if _several_frames(im):
            raise ValueError("This operation requires a single-frame image to avoid losing pages, frames or views")
        # The decoder reduces RGB16 to eight bits. Adjacent colours can then match the same key.
        if (im.format == "PNG" and im.mode == "RGB" and "transparency" in im.info
                and any(tile.args == "RGB;16B" for tile in im.tile)):
            raise ValueError("a 16-bit RGB transparency key can hide other colours. Export the original as RGBA first")
        im.load()
        dpi = im.info.get("dpi")
        ImageOps.exif_transpose(im, in_place=True)
        if im.mode in ("I", "F"):
            im = _from_32bit(im)
        if im.mode.startswith("I;16") and "transparency" in im.info:
            alpha = Image.fromarray(np.where(np.asarray(im) == im.info["transparency"], 0, 255).astype("uint8"))
        else:
            alpha = im.convert("RGBA").getchannel("A") if im.has_transparency_data else None
        if im.mode.startswith("I;16"):  # Pillow's convert() clips 16-bit grays to white
            im = im.convert("I").point(lambda value: (value + 128) / 257).convert("L")
        result = _in_blocks(_to_srgb(im), change)
        if alpha is not None:
            result.putalpha(alpha)
    result.save(out, "PNG", dpi=dpi)
    return {"path": out, "format": "png", "props": {"width": result.width, "height": result.height, "format": "png"}}


def apply_lut(inp, s, out_dir):
    lut_path = str(s.get("lut_path") or "").strip()
    preset = str(s.get("preset", "warm"))
    strength = max(0.0, min(1.0, float(s.get("strength", 1.0))))
    lut = _read_lut(lut_path) if lut_path else _build_preset_lut(preset, size=17, strength=1.0)

    def graded(block):
        return (1.0 - strength) * block + strength * np.clip(lut.apply(block), 0.0, 1.0)
    image = _recolour(inp, os.path.join(out_dir, "graded.png"), graded)
    image["props"]["preset"] = os.path.basename(lut_path) if lut_path else preset
    return {"image": image}


def _cvd_matrices(condition, amount):
    """What this kind of colour blindness does to linear light: one matrix for each side of TRITAN_SPLIT."""
    if condition == "tritan":       # Colour only has an approximation, which shows colours apart that look the same
        return np.eye(3) + amount * (TRITAN - np.eye(3))
    name = {"protan": "Protanomaly", "deutan": "Deuteranomaly"}[condition]
    # The model of Machado, Oliveira and Fernandes (2009) is published in steps of 0.1. Between two steps, Colour 0.4.7
    # reads the wrong ones (0.95 comes out as 1), so ask it for the nearest two and mix them here.
    step = min(int(amount * 10), 9)
    below, above = (colour.matrix_cvd_Machado2009(name, n / 10) for n in (step, step + 1))
    return np.array([below + (amount * 10 - step) * (above - below)] * 2)


def simulate_cvd(inp, s, out_dir):
    condition = str(s.get("condition", "deutan"))
    amount = max(0.0, min(1.0, float(s.get("amount", 1.0))))
    one, other = _cvd_matrices(condition, amount)

    def seen(block):
        light = colour.cctf_decoding(block, function="sRGB")
        light = np.where((light @ TRITAN_SPLIT)[..., None] >= 0, light @ one.T, light @ other.T)
        return colour.cctf_encoding(np.clip(light, 0.0, 1.0), function="sRGB")
    image = _recolour(inp, os.path.join(out_dir, f"{condition}.png"), seen)
    image["props"].update(condition=condition, amount=amount)
    return {"image": image}


HANDLERS = {
    "color.lut.create": ("spec", lut_create),
    "color.lut.convert": ("lut", lut_convert),
    "image.adjust.apply-lut": ("image", apply_lut),
    "image.filter.simulate-cvd": ("image", simulate_cvd),
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    port, fn = HANDLERS[cap]
    return {"outputs": fn(params["inputs"][port]["path"],
                          params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(colour, "__version__", "0.4.7"),
            "bindings": [f"{k}@1" for k in HANDLERS]}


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
            resp = _error(rid, "provider.unsupported", f"colour-science does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input LUT or image is valid")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
