"""Check still reference images before AI generation and optionally write a prepared package."""
import functools
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import tempfile
import warnings
import zipfile
import zlib
from decimal import Decimal

import numpy as np
import tifffile
from PIL import Image, ImageCms, ImageOps
from scipy import ndimage

CHECKED = "2026-12-30"
DOCS = {
    "imagineart-image-to-video": "https://docs.imagine.art/video-tools/image-to-video",
    "imagineart-reference": "https://docs.imagine.art/video-tools/reference-to-video",
    "imagineart-motion-control": "https://docs.imagine.art/video-tools/motion-control",
    "imagineart-api": "https://docs.imagine.art/api/uploads",
}
FORMATS = ["jpeg", "png", "webp"]
PRESETS = {
    "generic": {"max_file_mb": 0, "documented": []},
    "imagineart-image-to-video": {"max_file_mb": 80, "documented": ["formats", "max_file_mb"]},
    "imagineart-reference": {"max_file_mb": 80, "documented": ["formats", "max_file_mb"]},
    "imagineart-motion-control": {"max_file_mb": 80, "documented": ["max_file_mb"]},
    "imagineart-api": {"max_file_mb": 100, "documented": ["max_file_mb"]},
}
EXT = {"jpeg": "jpg", "png": "png", "webp": "webp"}
DEFAULTS = {
    "action": "check",
    "preset": "generic",
    "max_file_mb": -1,
    "min_side": -1,
    "max_side": -1,
    "aspect": "keep",
    "fit": "pad",
    "upscale": False,
    "transparency": "flatten",
    "background": "#ffffff",
    "output_format": "auto",
    "blur_threshold": 30,
    "strip_metadata": False,
    "animation": "stop",
    "on_fail": "report",
}
ENUMS = {
    "action": ["check", "prepare"],
    "preset": list(PRESETS),
    "fit": ["pad", "crop"],
    "transparency": ["flatten", "preserve"],
    "output_format": ["auto", "png", "jpeg", "webp"],
    "animation": ["stop", "first-frame"],
    "on_fail": ["report", "stop"],
}
RANGES = {
    "max_file_mb": (-1, 10000),
    "min_side": (-1, 8192),
    "max_side": (-1, 8192),
    "blur_threshold": (0, 1000000),
}
MAX_PIXELS = 50_000_000
UPRIGHT = {
    1: lambda a: a,
    2: lambda a: a[:, ::-1],
    3: lambda a: a[::-1, ::-1],
    4: lambda a: a[::-1],
    5: lambda a: a.swapaxes(0, 1),
    6: lambda a: np.rot90(a, 3),
    7: lambda a: a.swapaxes(0, 1)[::-1, ::-1],
    8: lambda a: np.rot90(a, 1),
}


def settings(given):
    given = given or {}
    if not isinstance(given, dict):
        raise ValueError("settings must be an object")
    unknown = sorted(set(given) - set(DEFAULTS))
    if unknown:
        raise ValueError("unknown setting: " + ", ".join(unknown))
    s = dict(DEFAULTS)
    s.update(given)
    for key, default in DEFAULTS.items():
        v = s[key]
        if isinstance(default, bool):
            ok = isinstance(v, bool)
        elif isinstance(default, int) and key in ("min_side", "max_side"):
            ok = isinstance(v, int) and not isinstance(v, bool)
        elif isinstance(default, (int, float)):
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        else:
            ok = isinstance(v, str)
        if not ok:
            raise ValueError(f"invalid {key}: {v!r}")
        if key in ENUMS and v not in ENUMS[key]:
            raise ValueError(f"invalid {key}: {v!r}; use one of {', '.join(ENUMS[key])}")
        if key in RANGES:
            lo, hi = RANGES[key]
            if not lo <= v <= hi or (v < 0 and v != -1):
                raise ValueError(f"invalid {key}: {v!r}; use -1 for the preset, 0 to disable, or a positive limit")
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", s["background"]):
        raise ValueError("background must be an opaque colour such as #ffffff")
    p = PRESETS[s["preset"]]
    s["aspects"] = parse_aspects(s["aspect"])
    mb = p["max_file_mb"] if s["max_file_mb"] == -1 else s["max_file_mb"]
    s["bytes_limit"] = int(Decimal(str(mb)) * Decimal(1000000))
    if 0 < mb and s["bytes_limit"] < 1:
        raise ValueError("max_file_mb is smaller than one byte")
    s["file_mb"] = mb
    s["advisory_min"] = s["min_side"] == -1
    s["low"] = 256 if s["min_side"] == -1 else s["min_side"]
    s["high"] = 0 if s["max_side"] == -1 else s["max_side"]
    if not s["advisory_min"] and s["low"] and s["high"] and s["low"] > s["high"]:
        raise ValueError("min_side cannot be greater than max_side")
    return s


def parse_aspects(value):
    if value == "keep":
        return []
    parts = value.split(",")
    out = []
    if not value.strip() or len(parts) > 20:
        raise ValueError("aspect must be keep or a comma-separated list such as 1:1,16:9,9:16")
    for part in parts:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*", part)
        if not m:
            raise ValueError(f"invalid aspect {part!r}; use keep or ratios such as 1:1,16:9,9:16")
        a, b = float(m.group(1)), float(m.group(2))
        if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b <= 0:
            raise ValueError(f"invalid aspect {part!r}; both numbers must be greater than zero")
        r = a / b
        if not 0.05 <= r <= 20:
            raise ValueError(f"invalid aspect {part!r}; the ratio must be between 1:20 and 20:1")
        out.append((part.strip(), r))
    return out


def matches(w, h, ratio):
    return abs((w / h) / ratio - 1.0) <= 0.01


def colour(s):
    v = s["background"]
    return np.array([int(v[i:i + 2], 16) / 255.0 for i in (1, 3, 5)], dtype=np.float32)


def add(items, code, severity, message, suggestion, fixable=False):
    items.append({"code": code, "severity": severity, "message": message,
                  "suggestion": suggestion, "fixable": bool(fixable)})


def sniff(data):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return "tiff"
    if data[:2] == b"BM":
        return "bmp"
    if data[:4] == b"\x00\x00\x01\x00":
        return "ico"
    if data[4:8] == b"ftyp" and (data[8:12] in (b"avif", b"avis") or b"avif" in data[16:32]):
        return "avif"
    return "unknown"


def png_chunks(data):
    pos = 8
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError("the PNG file is truncated")
        size = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        end = pos + 8 + size
        if end + 4 > len(data):
            raise ValueError("the PNG file is truncated")
        body = data[pos + 8:end]
        crc = struct.unpack(">I", data[end:end + 4])[0]
        if zlib.crc32(kind + body) & 0xFFFFFFFF != crc:
            raise ValueError("the PNG file has a damaged chunk")
        yield kind, body
        pos = end + 4
        if kind == b"IEND":
            return
    raise ValueError("the PNG file has no end")


def decode_png16(data):
    """Decode a 16-bit PNG without losing precision, including Adam7 interlacing."""
    chunks = list(png_chunks(data))
    header = next((b for k, b in chunks if k == b"IHDR"), None)
    if header is None or len(header) != 13:
        raise ValueError("the PNG file has no valid header")
    w, h, bits, kind, comp, filt, interlace = struct.unpack(">IIBBBBB", header)
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(kind)
    if bits != 16 or channels is None or comp or filt or interlace not in (0, 1):
        raise ValueError("unsupported 16-bit PNG encoding")
    passes = [(0, 0, 1, 1)] if not interlace else [
        (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
        (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    bpp = channels * 2
    expected = 0
    for x, y, dx, dy in passes:
        pw, ph = len(range(x, w, dx)), len(range(y, h, dy))
        if pw and ph:
            expected += ph * (1 + pw * bpp)
    dec = zlib.decompressobj()
    raw = dec.decompress(b"".join(b for k, b in chunks if k == b"IDAT"), expected + 1)
    if len(raw) != expected or not dec.eof:
        raise ValueError("the PNG pixel data is truncated or damaged")
    out = np.empty((h, w, channels), dtype=np.uint16)
    pos = 0
    for x, y, dx, dy in passes:
        pw, ph = len(range(x, w, dx)), len(range(y, h, dy))
        if not pw or not ph:
            continue
        stride = pw * bpp
        plane = np.empty((ph, stride), dtype=np.uint8)
        prev = bytearray(stride)
        for row in range(ph):
            f = raw[pos]
            line = raw[pos + 1:pos + 1 + stride]
            pos += 1 + stride
            if f == 0:
                cur = bytearray(line)
            elif f == 1:
                a = np.frombuffer(line, dtype=np.uint8).reshape(pw, bpp)
                cur = bytearray(np.cumsum(a, axis=0, dtype=np.uint8).tobytes())
            elif f == 2:
                a = np.frombuffer(line, dtype=np.uint8)
                b = np.frombuffer(prev, dtype=np.uint8)
                cur = bytearray(np.add(a, b, dtype=np.uint8).tobytes())
            elif f == 3:
                cur = bytearray(line)
                for i in range(bpp):
                    cur[i] = (cur[i] + prev[i] // 2) & 255
                for i in range(bpp, stride):
                    cur[i] = (cur[i] + ((cur[i - bpp] + prev[i]) >> 1)) & 255
            elif f == 4:
                cur = bytearray(line)
                for i in range(bpp):
                    cur[i] = (cur[i] + prev[i]) & 255
                for i in range(bpp, stride):
                    a = cur[i - bpp]
                    b = prev[i]
                    c = prev[i - bpp]
                    if a != b or b != c:
                        pa = abs(b - c)
                        pb = abs(a - c)
                        pc = abs(a + b - 2 * c)
                        pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                        cur[i] = (cur[i] + pr) & 255
                    else:
                        cur[i] = (cur[i] + a) & 255
            else:
                raise ValueError("the PNG file has an invalid row filter")
            plane[row] = np.frombuffer(cur, dtype=np.uint8)
            prev = cur
        pixels = plane.reshape(-1).view(">u2").astype(np.uint16).reshape(ph, pw, channels)
        out[y::dy, x::dx] = pixels
    rgba = np.empty((h, w, 4), dtype=np.float32)
    v = out.astype(np.float32) / np.float32(65535)
    if channels in (1, 2):
        rgba[..., :3] = v[..., :1]
    else:
        rgba[..., :3] = v[..., :3]
    rgba[..., 3] = v[..., -1] if channels in (2, 4) else 1.0
    trns = next((b for k, b in chunks if k == b"tRNS"), None)
    if trns is not None and kind == 0:
        if len(trns) != 2:
            raise ValueError("the PNG transparency data is damaged")
        key = struct.unpack(">H", trns)[0]
        rgba[..., 3] = (out[..., 0] != key).astype(np.float32)
    elif trns is not None and kind == 2:
        if len(trns) != 6:
            raise ValueError("the PNG transparency data is damaged")
        key = np.array(struct.unpack(">HHH", trns), dtype=np.uint16)
        rgba[..., 3] = (~np.all(out == key, axis=2)).astype(np.float32)
    return rgba


def rgba_array(rgb, alpha=None):
    h, w = rgb.shape[:2]
    out = np.empty((h, w, 4), dtype=np.float32)
    if rgb.ndim == 2:
        out[..., :3] = rgb[..., None]
    else:
        out[..., :3] = rgb[..., :3]
    out[..., 3] = 1.0 if alpha is None else alpha
    return out


def normalize(a, notes):
    if a.dtype == np.bool_:
        return a.astype(np.float32)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / np.float32(255)
    if a.dtype == np.uint16:
        return a.astype(np.float32) / np.float32(65535)
    if a.dtype.kind == "f":
        if not np.isfinite(a).all():
            raise ValueError("the image contains pixel values that are not finite numbers")
        if a.size and (float(a.min()) < -0.125 or float(a.max()) > 2):
            raise ValueError("floating-point image values must be between 0 and 1")
        if a.size and (float(a.min()) < 0 or float(a.max()) > 1):
            notes.append("Floating-point colours outside 0 to 1 were clipped.")
        return np.clip(a.astype(np.float32), 0, 1)
    raise ValueError(f"unsupported TIFF sample type {a.dtype}; save the image as 8-bit or 16-bit")


def read_tiff(data, notes):
    with tifffile.TiffFile(io.BytesIO(data)) as tf:
        if not tf.pages:
            raise ValueError("the TIFF file has no pages")
        p = tf.pages[0]
        w, h = int(p.imagewidth), int(p.imagelength)
        if w * h > MAX_PIXELS:
            raise ValueError(f"the image is larger than {MAX_PIXELS:,} pixels")
        frames = len(tf.pages)
        orientation = int(p.tags[274].value) if 274 in p.tags else 1
        icc = bytes(p.tags[34675].value) if 34675 in p.tags else None
        bits = p.bitspersample
        depth = int(max(bits)) if isinstance(bits, (tuple, list)) else int(bits)
        photometric = p.photometric.name
        metadata = any(tag in p.tags for tag in (271, 272, 305, 306, 315, 33432, 34665, 34853, 700, 33723))
        gps = 34853 in p.tags
        try:
            a = p.asarray()
        except (ValueError, KeyError) as exc:
            # Pillow can read some compressions that this TIFF reader cannot.
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                # getexif removes orientation after Pillow loads and turns a TIFF.
                before = None
            with Image.open(io.BytesIO(data)) as im:
                before = im.getexif().get(274, 1)
                converted = im.convert("RGBA")
                arr = np.asarray(converted, dtype=np.float32) / np.float32(255)
            if before in (5, 6, 7, 8, 2, 3, 4):
                inverse = {2: 2, 3: 3, 4: 4, 5: 5, 6: 8, 7: 7, 8: 6}
                arr = UPRIGHT[inverse[before]](arr)
            if depth > 8:
                raise ValueError("cannot read this compressed high-bit-depth TIFF without losing precision") from exc
            return arr, dict(stored_width=w, stored_height=h, frames=frames, orientation=orientation,
                             bits=depth, mode="RGBA", icc=icc, metadata=metadata, gps=gps)

        if p.planarconfig == 2 and a.ndim == 3:
            a = np.moveaxis(a, 0, -1)
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        extras = [int(e) for e in p.extrasamples]
        base = {"MINISBLACK": 1, "MINISWHITE": 1, "PALETTE": 1, "RGB": 3, "SEPARATED": 4}.get(photometric)
        if base is None:
            raise ValueError(f"unsupported TIFF colour type {photometric}; save it as RGB or grayscale")
        if a.ndim == 2:
            planes = [a]
        elif a.ndim == 3:
            planes = [a[..., i] for i in range(a.shape[2])]
        else:
            raise ValueError("unsupported TIFF dimensions")
        if len(planes) > base + 1:
            raise ValueError("the TIFF has extra channels; save a copy with only colour and transparency")
        alpha = normalize(planes[base], notes) if len(planes) == base + 1 else None
        if alpha is not None and extras and extras[0] == 0:
            raise ValueError("the TIFF has an unspecified extra channel; save it as ordinary RGB or RGBA")

        if photometric == "PALETTE":
            cmap = p.colormap
            if cmap is None:
                raise ValueError("the TIFF palette is missing")
            idx = planes[0].astype(np.intp)
            rgb = np.stack([cmap[i][idx] for i in range(3)], axis=-1).astype(np.float32) / np.float32(65535)
        elif photometric == "SEPARATED":
            cmyk = np.stack([normalize(v, notes) for v in planes[:4]], axis=-1)
            u8 = np.rint(cmyk * 255).astype(np.uint8)
            rgb = convert_cmyk(Image.fromarray(u8, "CMYK"), icc)
            icc = None
        else:
            if base == 1:
                rgb = normalize(planes[0], notes)
                if photometric == "MINISWHITE":
                    rgb = 1 - rgb
            else:
                rgb = np.stack([normalize(v, notes) for v in planes[:3]], axis=-1)
            transparent = p.tags.get(42113)
            if transparent is not None and alpha is None:
                keys = transparent.value
                if not isinstance(keys, (tuple, list)):
                    keys = (keys,)
                mask = np.ones((h, w), dtype=bool)
                for i, key in enumerate(keys[:base]):
                    mask &= planes[i] == key
                alpha = (~mask).astype(np.float32)
        if alpha is not None and extras and extras[0] == 1:
            # Associated alpha stores colour already multiplied by opacity.
            rgb = np.divide(rgb, alpha[..., None] if rgb.ndim == 3 else alpha,
                            out=np.zeros_like(rgb), where=(alpha[..., None] if rgb.ndim == 3 else alpha) > 0)
            rgb = np.clip(rgb, 0, 1)
        mode = {"MINISBLACK": "L", "MINISWHITE": "L", "PALETTE": "P", "RGB": "RGB", "SEPARATED": "CMYK"}[photometric]
        if alpha is not None:
            mode += "A"
        return rgba_array(rgb, alpha), dict(stored_width=w, stored_height=h, frames=frames,
                                           orientation=orientation, bits=depth, mode=mode, icc=icc,
                                           metadata=metadata, gps=gps)


def convert_cmyk(im, icc):
    if icc:
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            dst = ImageCms.ImageCmsProfile(io.BytesIO(srgb()))
            return np.asarray(ImageCms.profileToProfile(im, src, dst, outputMode="RGB"), dtype=np.float32) / 255
        except Exception as exc:
            raise ValueError("the image has a damaged CMYK colour profile") from exc
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255


def srgb():
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    data = bytearray(profile.tobytes())
    # ICC header creation date; keep the same bytes for repeated runs.
    data[24:36] = struct.pack(">6H", 2000, 1, 1, 0, 0, 0)
    return bytes(data)


def ignore_image_deprecations(fn):
    """Deprecations do not mean that an image is damaged; real decoding errors still fail."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=PendingDeprecationWarning)
            warnings.filterwarnings(
                "ignore",
                message=r"Palette images with Transparency expressed in bytes should be converted to RGBA images$",
                category=UserWarning,
            )
            return fn(*args, **kwargs)
    return wrapped


@ignore_image_deprecations
def read_image(path):
    notes = []
    with open(path, "rb") as f:
        data = f.read()
    if not data:
        raise ValueError("the file is empty")
    fmt = sniff(data)
    if fmt == "unknown":
        raise ValueError("the file is not a readable image")
    name_ext = os.path.splitext(path)[1].lower().lstrip(".")
    name_ext = {"jpg": "jpeg", "tif": "tiff"}.get(name_ext, name_ext)

    if fmt == "tiff":
        arr, info = read_tiff(data, notes)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
                if w * h > MAX_PIXELS:
                    raise ValueError(f"the image is larger than {MAX_PIXELS:,} pixels")
                actual = im.format
                expected = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP", "gif": "GIF",
                            "bmp": "BMP", "ico": "ICO", "avif": "AVIF"}[fmt]
                if actual != expected and not (fmt == "jpeg" and actual == "MPO"):
                    raise ValueError("the image header and its decoded format disagree")
                frames = 1 if fmt == "ico" else int(getattr(im, "n_frames", 1))
                if actual == "MPO":
                    # Phones store previews next to the main JPEG; only the primary picture is the photo.
                    frames = 1
                    notes.append("The JPEG contains additional pictures; only the primary picture is used.")
                im.seek(0)
                icc = im.info.get("icc_profile")
                exif = im.getexif()
                orientation = exif.get(274, 1)
                metadata = bool(exif) or any(k in im.info for k in ("exif", "xmp", "XML:com.adobe.xmp", "comment"))
                gps = 34853 in exif
                mode = im.mode
                depth = 8
                arr = None
                if fmt == "png":
                    chunks = list(png_chunks(data))
                    ihdr = next((b for k, b in chunks if k == b"IHDR"), b"")
                    if len(ihdr) != 13:
                        raise ValueError("the PNG file has no valid header")
                    depth = ihdr[8]
                    if depth == 16:
                        arr = decode_png16(data)
                if arr is None:
                    im.load()
                    if mode == "CMYK":
                        arr = rgba_array(convert_cmyk(im, icc))
                        icc = None
                    elif mode == "LAB":
                        arr = rgba_array(np.asarray(im.convert("RGB"), dtype=np.float32) / 255)
                    elif mode.startswith("I;16") or mode in ("I", "F"):
                        a = np.asarray(im)
                        if mode == "I":
                            if a.min() < 0 or a.max() > 65535:
                                raise ValueError("the image has pixel values outside the 16-bit range")
                            a = a.astype(np.uint16)
                        v = normalize(a, notes)
                        depth = 32 if mode == "F" else 16
                        alpha = None
                        if "transparency" in im.info:
                            alpha = (a != im.info["transparency"]).astype(np.float32)
                        arr = rgba_array(v, alpha)
                    else:
                        rgba = im.convert("RGBA")
                        arr = np.asarray(rgba, dtype=np.float32) / np.float32(255)
                        if fmt == "bmp" and "bits" in im.info:
                            depth = min(8, int(im.info["bits"]))
                info = dict(stored_width=w, stored_height=h, frames=frames, orientation=orientation,
                            bits=int(depth), mode=mode, icc=icc, metadata=metadata, gps=gps)
                if actual == "MPO":
                    info["additional_pictures"] = True

    orientation = info["orientation"]
    info["invalid_orientation"] = orientation not in UPRIGHT
    if not info["invalid_orientation"]:
        arr = UPRIGHT[orientation](arr)
    arr = np.ascontiguousarray(arr, dtype=np.float32)

    icc = info.pop("icc")
    info["icc"] = bool(icc)
    info["preserve_icc"] = None
    space = icc[16:20] if icc and len(icc) >= 20 else b""
    if icc:
        if space == b"RGB " and info["bits"] > 8:
            # Keep high precision by retaining the RGB profile rather than converting through 8-bit samples.
            try:
                ImageCms.ImageCmsProfile(io.BytesIO(icc))
            except Exception as exc:
                raise ValueError("the image has a damaged colour profile") from exc
            info["preserve_icc"] = icc
        elif space in (b"RGB ", b"GRAY"):
            try:
                src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
                dst = ImageCms.ImageCmsProfile(io.BytesIO(srgb()))
                if space == b"GRAY":
                    source = Image.fromarray(to_u8(arr[..., 0]), "L")
                else:
                    source = Image.fromarray(to_u8(arr[..., :3]), "RGB")
                converted = ImageCms.profileToProfile(source, src, dst, outputMode="RGB")
                arr[..., :3] = np.asarray(converted, dtype=np.float32) / np.float32(255)
                info["colour_converted"] = True
            except Exception as exc:
                raise ValueError("the image has a damaged or unsupported colour profile") from exc
        else:
            raise ValueError("the image has an unsupported colour profile; convert it to sRGB first")

    info.update(format=fmt, extension=name_ext, width=int(arr.shape[1]), height=int(arr.shape[0]),
                size_bytes=len(data))
    return arr, info, notes


def to_u8(a):
    return np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)


def to_u16(a):
    return np.clip(np.rint(a * 65535), 0, 65535).astype(np.uint16)


def flatten(arr, bg):
    alpha = arr[..., 3:4]
    return arr[..., :3] * alpha + bg * (1.0 - alpha)


def blur_measure(rgb):
    im = Image.fromarray(to_u8(rgb), "RGB")
    if max(im.size) > 512:
        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.float64)
    gray = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
    if min(gray.shape) < 3:
        return None
    padded = np.pad(gray, 1, mode="edge")
    lap = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
           - 4 * padded[1:-1, 1:-1])
    return float(np.var(lap))


def check(arr, info, s):
    items = []
    w, h = info["width"], info["height"]
    if info["format"] not in FORMATS:
        add(items, "format", "error", f"The image format is {info['format']}; accepted formats are JPEG, PNG and WebP.",
            "Prepare a copy as PNG.", True)
    if info["extension"] != info["format"]:
        add(items, "extension", "error",
            f"The file ending .{info['extension']} does not match the actual {info['format']} content.",
            "Use the correct file ending or prepare a copy.", True)
    if s["bytes_limit"] and info["size_bytes"] > s["bytes_limit"]:
        add(items, "file_size", "error",
            f"The file is {info['size_bytes']} bytes; the limit is {s['bytes_limit']} bytes.",
            "Prepare a compressed copy.", True)
    if s["low"] and min(w, h) < s["low"]:
        if s["advisory_min"]:
            add(items, "low_resolution", "warning",
                f"The image is {w}x{h}; the shorter side is below the generic recommendation of {s['low']} pixels.",
                "Use a larger original, or set min_side and upscale to require a larger copy.")
        else:
            add(items, "low_resolution", "error", f"The image is {w}x{h}; the shorter side must be at least {s['low']} pixels.",
                "Use a larger original or prepare with upscale enabled.", s["upscale"])
    if s["high"] and max(w, h) > s["high"]:
        add(items, "high_resolution", "error", f"The image is {w}x{h}; the longer side must be at most {s['high']} pixels.",
            "Prepare a smaller copy.", True)
    if s["aspects"] and not any(matches(w, h, r) for _, r in s["aspects"]):
        add(items, "aspect_ratio", "error",
            f"The displayed aspect ratio is {w}:{h}; allowed ratios are {s['aspect']}.",
            "Prepare a padded copy, or use fit=crop.", True)
    if info["invalid_orientation"]:
        add(items, "orientation", "error", f"The EXIF orientation value {info['orientation']!r} is invalid.",
            "Save the image again with the correct orientation.")
    elif info["orientation"] != 1:
        add(items, "orientation", "warning",
            f"EXIF orientation {info['orientation']} changes how the image is displayed.",
            "Prepare a copy with the orientation applied to its pixels.", True)
    alpha = arr[..., 3]
    transparent = bool(np.any(alpha < 1))
    if not np.any(alpha > 0):
        add(items, "empty_image", "error", "The image is completely transparent.", "Use an image with a visible subject.")
    elif transparent:
        if s["transparency"] == "preserve":
            if s["output_format"] == "jpeg":
                add(items, "transparency", "error", "JPEG cannot preserve transparency.",
                    "Choose PNG or WebP, or flatten the transparency.")
            else:
                add(items, "transparency", "info", "The image contains transparency, which will be preserved.",
                    "Check that the chosen generator accepts transparent images.")
        else:
            add(items, "transparency", "warning", "The image contains transparency.",
                f"Prepare a copy flattened onto {s['background']}, or set transparency=preserve.", True)
    if info["frames"] > 1:
        first = s["animation"] == "first-frame"
        add(items, "multiple_frames", "error", f"The image contains {info['frames']} frames or pages.",
            "Set animation=first-frame to prepare only the first one, or use video for motion.", first)
    if info["mode"] not in ("RGB", "RGBA", "L", "LA", "P", "PA") or info["mode"] in ("CMYK",):
        add(items, "colour_mode", "warning", f"The image uses colour mode {info['mode']}.",
            "Prepare an RGB copy.", True)
    if info.get("colour_converted"):
        add(items, "colour_profile", "info", "The image has an embedded colour profile; a rewritten copy is converted to sRGB.",
            "No action is needed unless other changes are required.")
    if info["metadata"]:
        add(items, "metadata", "warning" if s["strip_metadata"] else "info",
            "The image contains metadata" + (" including location data." if info["gps"] else "."),
            "Set strip_metadata=true when preparing to remove metadata.", s["strip_metadata"])
    score = blur_measure(flatten(arr, colour(s)))
    if s["blur_threshold"] and score is not None and score < s["blur_threshold"] and np.any(alpha > 0):
        add(items, "blur", "warning",
            f"The image may be blurry or have little detail (detail score {score:.2f}, threshold {s['blur_threshold']:g}).",
            "Use a sharper original. Preparing a copy does not sharpen the image.")
    elif score is None:
        add(items, "blur_unavailable", "info", "The image is too small to measure blur.", "Use a larger image.")
    return items, score, transparent


def plan_geometry(w, h, s, scale_extra=1.0):
    """Return crop box, content size, canvas size and paste offset."""
    crop = (0, 0, w, h)
    cw, ch = w, h
    chosen = None
    if s["aspects"] and not any(matches(w, h, r) for _, r in s["aspects"]):
        chosen = min(s["aspects"], key=lambda x: abs(math.log((w / h) / x[1])))[1]
    elif s["aspects"]:
        chosen = min(s["aspects"], key=lambda x: abs(math.log((w / h) / x[1])))[1]
        # Keep an existing image that already matches, unless it has to be resized anyway.
    content_w, content_h = w, h
    change_aspect = bool(s["aspects"] and not any(matches(w, h, r) for _, r in s["aspects"]))
    if change_aspect:
        r = chosen
        if s["fit"] == "pad":
            if w / h > r:
                ch = max(h, int(round(w / r)))
            else:
                cw = max(w, int(round(h * r)))
        else:
            if w / h > r:
                cw = max(1, min(w, int(round(h * r))))
            else:
                ch = max(1, min(h, int(round(w / r))))
            left, top = (w - cw) // 2, (h - ch) // 2
            crop = (left, top, left + cw, top + ch)
            content_w, content_h = cw, ch

    low = 0 if s["advisory_min"] else s["low"]
    high = s["high"]
    scale = 1.0
    if high and max(cw, ch) > high:
        scale = high / max(cw, ch)
    if scale_extra < 1:
        scale *= scale_extra
    if low and min(cw, ch) * scale < low:
        needed = low / min(cw, ch)
        if scale_extra < 1:
            raise ValueError("cannot reduce the file size further without going below min_side")
        if not s["upscale"]:
            raise ValueError(f"the prepared image would have a shorter side below {low} pixels; "
                             "use a larger original or set upscale=true")
        scale = needed
        if high and max(cw, ch) * scale > high + 1e-6:
            raise ValueError("min_side and max_side cannot both be met with this aspect ratio; change the limits or aspect")

    if abs(scale - 1.0) < 1e-12:
        fw, fh = cw, ch
    else:
        fw, fh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))

    # Rounding must never put the result outside an inclusive pixel limit.
    if high and max(fw, fh) > high:
        if fw >= fh:
            fh = max(1, int(round(fh * high / fw)))
            fw = high
        else:
            fw = max(1, int(round(fw * high / fh)))
            fh = high
    if low and min(fw, fh) < low:
        if fw <= fh:
            fh = max(fh, int(math.ceil(fh * low / fw)))
            fw = low
        else:
            fw = max(fw, int(math.ceil(fw * low / fh)))
            fh = low
    if high and max(fw, fh) > high:
        raise ValueError("min_side and max_side cannot both be met with this aspect ratio")
    if fw * fh > MAX_PIXELS:
        raise ValueError(f"the prepared image would be larger than {MAX_PIXELS:,} pixels")

    if change_aspect and s["fit"] == "pad":
        factor = min(fw / content_w, fh / content_h)
        # Keep the whole picture and avoid enlarging one axis beyond the canvas.
        if fw >= content_w and fh >= content_h and scale == 1:
            rw, rh = content_w, content_h
        else:
            rw = max(1, min(fw, int(round(content_w * factor))))
            rh = max(1, min(fh, int(round(content_h * factor))))
    else:
        rw, rh = fw, fh
    return {"crop": crop, "content": (rw, rh), "canvas": (fw, fh),
            "offset": ((fw - rw) // 2, (fh - rh) // 2)}


def resize_channel(a, size):
    if (a.shape[1], a.shape[0]) == tuple(size):
        return a.copy()
    im = Image.fromarray(np.ascontiguousarray(a, dtype=np.float32), "F")
    down = size[0] < a.shape[1] or size[1] < a.shape[0]
    return np.asarray(im.resize(size, Image.Resampling.LANCZOS if down else Image.Resampling.BICUBIC),
                      dtype=np.float32).copy()


def transform(arr, plan, s):
    preserve = s["transparency"] == "preserve"
    bg = colour(s)
    x0, y0, x1, y1 = plan["crop"]
    src = arr[y0:y1, x0:x1]
    rw, rh = plan["content"]
    fw, fh = plan["canvas"]
    ox, oy = plan["offset"]

    if preserve:
        # Premultiply so invisible colours cannot bleed into visible edges.
        alpha = src[..., 3]
        changed = (src.shape[1], src.shape[0]) != (rw, rh)
        if changed:
            a = np.clip(resize_channel(alpha, (rw, rh)), 0, 1)
            premult = np.stack([resize_channel(src[..., c] * alpha, (rw, rh)) for c in range(3)], axis=-1)
            rgb = np.divide(premult, a[..., None], out=np.zeros_like(premult), where=a[..., None] > 1e-7)
            pixels = rgba_array(np.clip(rgb, 0, 1), a)
        else:
            pixels = src.copy()
        canvas = np.zeros((fh, fw, 4), dtype=np.float32)
        canvas[oy:oy + rh, ox:ox + rw] = pixels
        return canvas

    rgb = flatten(src, bg)
    if (src.shape[1], src.shape[0]) != (rw, rh):
        rgb = np.stack([resize_channel(rgb[..., c], (rw, rh)) for c in range(3)], axis=-1)
    canvas = np.empty((fh, fw, 3), dtype=np.float32)
    canvas[:] = bg
    canvas[oy:oy + rh, ox:ox + rw] = np.clip(rgb, 0, 1)
    return canvas


def encode_png(arr, bits, icc=None):
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    h, w, c = arr.shape
    if bits == 16:
        v = to_u16(arr).astype(">u2")
    else:
        v = to_u8(arr)
    rows = v.reshape(h, -1).view(np.uint8)
    # Sub filtering gives useful compression while remaining vectorized.
    step = c * (bits // 8)
    filtered = rows.copy()
    filtered[:, step:] = rows[:, step:] - rows[:, :-step]
    raw = np.empty((h, rows.shape[1] + 1), dtype=np.uint8)
    raw[:, 0] = 1
    raw[:, 1:] = filtered
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    out += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bits, 6 if c == 4 else 2, 0, 0, 0))
    if icc:
        out += chunk(b"iCCP", b"RGB profile\x00\x00" + zlib.compress(icc))
    out += chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
    out += chunk(b"IEND", b"")
    return bytes(out)


def encode(arr, fmt, bits=8, quality=92, icc=None):
    if fmt == "png":
        return encode_png(arr, bits, icc)
    buf = io.BytesIO()
    im = Image.fromarray(to_u8(arr))
    options = {"icc_profile": icc} if icc else {}
    if fmt == "jpeg":
        if im.mode == "RGBA":
            raise ValueError("JPEG cannot preserve transparency")
        im.save(buf, "JPEG", quality=quality, subsampling=0 if quality >= 90 else 2, **options)
    elif fmt == "webp":
        if max(im.size) > 16383:
            raise ValueError("WebP cannot store an image wider or taller than 16383 pixels")
        im.save(buf, "WEBP", lossless=quality == 100, quality=quality, method=4, exact=True, **options)
    else:
        raise ValueError(f"unsupported output format {fmt}")
    return buf.getvalue()


def report_limits(s):
    p = PRESETS[s["preset"]]
    overridden = []
    for key in ("max_file_mb", "min_side", "max_side"):
        if s[key] != -1:
            overridden.append(key)
    if s["aspect"] != "keep":
        overridden.append("aspect")
    return {
        "formats": FORMATS,
        "max_file_bytes": s["bytes_limit"] or None,
        "min_side": s["low"] or None,
        "min_side_kind": "generic recommendation" if s["advisory_min"] else "configured limit",
        "max_side": s["high"] or None,
        "aspect": s["aspect"],
        "blur_threshold": s["blur_threshold"],
        "bytes_per_mb": 1000000,
        "source": DOCS.get(s["preset"]),
        "source_checked": CHECKED if s["preset"] in DOCS else None,
        "documented_by_imagineart": [k for k in p["documented"] if k not in overridden],
        "overridden": overridden,
        "note": ("Only the fields listed in documented_by_imagineart come from ImagineArt documentation. "
                 "Other values are generic or set by the caller. MB is counted conservatively as 1,000,000 bytes."),
    }


def write_package(out_dir, report, media=None):
    path = os.path.join(out_dir, "reference.zip")
    os.makedirs(out_dir, exist_ok=True)
    report_bytes = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        entry = zipfile.ZipInfo("report.json", date_time=(1980, 1, 1, 0, 0, 0))
        entry.external_attr = 0o644 << 16
        z.writestr(entry, report_bytes)
        if media:
            filename, source = media
            entry = zipfile.ZipInfo(filename, date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o644 << 16
            with open(source, "rb") as src, z.open(entry, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst)
    remaining = report.get("remaining", report["issues"])
    messages = [f"{i['severity']}: {i['message']} {i['suggestion']}" for i in remaining
                if i["severity"] in ("error", "warning")]
    return {"package": {"path": path, "format": "zip",
                        "props": {"ready": report["ready"], "action": report["action"],
                                  "prepared": media is not None, **({"warnings": messages} if messages else {})}}}


def public_info(info):
    return {k: v for k, v in info.items() if k not in ("preserve_icc",)}


@ignore_image_deprecations
def run(path, given, out_dir):
    s = settings(given)
    try:
        arr, info, notes = read_image(path)
    except Exception as exc:
        message = f"Cannot read the image: {exc}"
        if s["action"] == "prepare" or s["on_fail"] == "stop":
            raise ValueError(message) from exc
        issues = []
        add(issues, "unreadable", "error", message, "Use an undamaged image file in a supported format.")
        report = {"action": s["action"], "preset": s["preset"], "ready": False, "limits": report_limits(s),
                  "input": {"size_bytes": os.path.getsize(path) if os.path.isfile(path) else None},
                  "issues": issues, "remaining": issues, "changes": [], "output": None}
        return write_package(out_dir, report)

    issues, score, transparent = check(arr, info, s)
    source = public_info(info)
    source.update(aspect_ratio=round(info["width"] / info["height"], 6), has_transparency=transparent,
                  detail_score=None if score is None else round(score, 4))
    report = {"action": s["action"], "preset": s["preset"],
              "ready": not any(i["severity"] == "error" for i in issues),
              "limits": report_limits(s), "input": source, "issues": issues,
              "remaining": issues, "changes": [], "output": None, "notes": notes}
    if s["action"] == "check":
        if s["on_fail"] == "stop" and not report["ready"]:
            raise ValueError("the reference image is not ready: " +
                             "; ".join(i["message"] for i in issues if i["severity"] == "error"))
        return write_package(out_dir, report)

    blocking = [i for i in issues if i["severity"] == "error" and not i["fixable"]]
    if blocking:
        raise ValueError("cannot prepare the reference image: " +
                         "; ".join(f"{i['message']} {i['suggestion']}" for i in blocking))

    requested = s["output_format"]
    needs = [i for i in issues if i["fixable"]]
    rewrite = bool(needs) or (requested != "auto" and requested != info["format"]) or s["strip_metadata"]
    # Preserve is an explicit choice; no change is needed if the original already stores transparency correctly.
    with tempfile.TemporaryDirectory(prefix="reference-", dir=out_dir) as tmp:
        if not rewrite:
            fmt = info["format"]
            dest = os.path.join(tmp, "reference." + EXT[fmt])
            shutil.copyfile(path, dest)
        else:
            preserve = s["transparency"] == "preserve" and transparent
            candidates = [requested] if requested != "auto" else ["png"]
            if requested == "auto":
                # Keep JPEG for photographic JPEG input only when compression is needed; otherwise use lossless PNG.
                candidates = ["jpeg", "png"] if info["format"] == "jpeg" and not preserve else ["png"]
            depth = 16 if info["bits"] > 8 else 8
            icc = info["preserve_icc"]
            extra = 1.0
            chosen = None
            last_error = None
            for attempt in range(12):
                try:
                    plan = plan_geometry(info["width"], info["height"], s, scale_extra=extra)
                except ValueError as exc:
                    if attempt == 0:
                        raise
                    last_error = exc
                    break
                pixels = transform(arr, plan, s)
                tries = []
                for fmt in candidates:
                    if fmt == "jpeg":
                        tries.extend([("jpeg", q) for q in (95, 90, 85, 80, 70, 60)])
                    elif fmt == "webp":
                        tries.extend([("webp", q) for q in (100, 90, 80, 70, 60)])
                    else:
                        tries.append(("png", 100))
                if requested == "auto" and s["bytes_limit"]:
                    if preserve:
                        tries.extend([("webp", 100), ("webp", 85), ("webp", 70)])
                    else:
                        tries.extend([("jpeg", q) for q in (90, 85, 80, 70, 60)])
                seen = set()
                for fmt, quality in tries:
                    if (fmt, quality) in seen:
                        continue
                    seen.add((fmt, quality))
                    encoded = encode(pixels, fmt, depth if fmt == "png" else 8, quality, icc)
                    if not s["bytes_limit"] or len(encoded) <= s["bytes_limit"]:
                        chosen = (fmt, quality, encoded, plan, depth if fmt == "png" else 8)
                        break
                if chosen:
                    break
                extra *= 0.8
            if not chosen:
                detail = f" ({last_error})" if last_error else ""
                raise ValueError("cannot prepare an image within max_file_mb while respecting the other limits" + detail +
                                 "; increase max_file_mb or choose another output_format")
            fmt, quality, encoded, plan, out_depth = chosen
            dest = os.path.join(tmp, "reference." + EXT[fmt])
            with open(dest, "wb") as f:
                f.write(encoded)
            changes = report["changes"]
            if info["orientation"] not in (1,) and not info["invalid_orientation"]:
                changes.append(f"Applied EXIF orientation {info['orientation']}.")
            if fmt != info["format"]:
                changes.append(f"Converted {info['format']} to {fmt}.")
            if info["extension"] != fmt:
                changes.append(f"Named the copy with the .{EXT[fmt]} ending.")
            if plan["crop"] != (0, 0, info["width"], info["height"]):
                changes.append("Cropped the centre to fit the requested aspect ratio.")
            if plan["content"] != plan["canvas"]:
                changes.append("Added padding around the whole image to fit the requested aspect ratio.")
            cw = plan["crop"][2] - plan["crop"][0]
            ch = plan["crop"][3] - plan["crop"][1]
            if tuple(plan["content"]) != (cw, ch):
                changes.append(f"Resized the picture from {cw}x{ch} to {plan['content'][0]}x{plan['content'][1]}.")
                if plan["content"][0] > cw or plan["content"][1] > ch:
                    changes.append("Upscaling does not restore missing detail.")
            if transparent and s["transparency"] == "flatten":
                changes.append(f"Flattened transparency onto {s['background']}.")
            if info["bits"] > out_depth:
                changes.append(f"Converted {info['bits']}-bit samples to {out_depth}-bit.")
            if info.get("colour_converted"):
                changes.append("Converted the embedded colour profile to sRGB.")
            if info["metadata"]:
                changes.append("Removed EXIF and other descriptive metadata.")
            if info["frames"] > 1:
                changes.append("Kept only the first frame or page, as requested.")
            if info.get("additional_pictures"):
                changes.append("Kept only the primary JPEG picture.")
            if not changes:
                changes.append(f"Saved a new {fmt} copy.")

        # Read the actual written file back before returning it.
        check_arr, check_info, _ = read_image(dest)
        after, after_score, after_transparent = check(check_arr, check_info, s)
        errors = [i for i in after if i["severity"] == "error"]
        if errors:
            raise ValueError("the prepared image did not pass verification: " + "; ".join(i["message"] for i in errors))
        output = public_info(check_info)
        output.update(file=os.path.basename(dest), has_transparency=after_transparent,
                      aspect_ratio=round(check_info["width"] / check_info["height"], 6),
                      detail_score=None if after_score is None else round(after_score, 4),
                      sha256=digest(dest), unchanged=not rewrite)
        report.update(ready=True, remaining=after, output=output)
        return write_package(out_dir, report, (os.path.basename(dest), dest))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
