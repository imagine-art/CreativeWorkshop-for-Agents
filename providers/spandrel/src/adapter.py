"""spandrel provider: speaks provider-protocol@1 to upscale pictures with Real-ESRGAN x4plus and to erase objects
with LaMa, on the CPU."""
import json
import os
import sys
from collections import deque

# PyTorch calls getpass.getuser during import. The isolated Windows environment
# can omit USERNAME and has no Unix pwd fallback.
if os.name == "nt" and not os.environ.get("USERNAME"):
    os.environ["USERNAME"] = "creativeworkshop"

import numpy as np
import spandrel
import torch
from PIL import Image, ImageOps

MODEL = "RealESRGAN_x4plus.safetensors"
LAMA = "big-lama.safetensors"  # the generator of LaMa's own big-lama release, tensor for tensor
WORK = 1024                    # LaMa fills a crop around each mark; a larger crop is shrunk to 1024 pixels a side
CONTEXT, CELL = 128, 64        # each crop shows LaMa at least 128 pixels around the mark; marks are grouped by 64
TILE, PAD = 256, 48           # tiles of 256 pixels, each seen with 48 more on every side so the seams match
MAX_SIDE, MAX_PIXELS = 16384, 64_000_000
SAVE = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "TIFF": "tiff", "BMP": "bmp"}
DEEP = ("I;16", "I;16L", "I;16B", "I")
_MODEL = None
_LAMA = None


class Refusal(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _file(name):
    folder = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
    path = os.path.join(folder, "model", name)
    if not os.path.isfile(path):
        raise RuntimeError(f"the model file {path} is missing; rebuild the tool with: cw add spandrel")
    return path


def _model():
    global _MODEL
    if _MODEL is None:
        model = spandrel.ModelLoader(device="cpu").load_from_file(_file(MODEL))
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


def _lama():
    global _LAMA
    if _LAMA is None:
        model = spandrel.ModelLoader(device="cpu").load_from_file(_file(LAMA))
        if not isinstance(model, spandrel.MaskedImageModelDescriptor) or model.architecture.id != "LaMa":
            raise RuntimeError(f"{LAMA} did not load as a LaMa inpainting model")
        _LAMA = model.eval()
    return _LAMA


def _boxes(text, width, height):
    """'x,y x,y' corners, as shares when all four are from 0 to 1, otherwise pixels; boxes separated by ';'."""
    boxes = []
    for part in (p.strip() for p in str(text).split(";")):
        if not part:
            continue
        try:
            numbers = [float(n) for n in part.replace(",", " ").split()]
        except ValueError:
            numbers = []
        if len(numbers) != 4:
            raise ValueError(f"box {part!r} needs two corners written as x,y x,y")
        if all(0 <= n <= 1 for n in numbers):
            numbers = [n * (width if i % 2 == 0 else height) for i, n in enumerate(numbers)]
        (x0, x1), (y0, y1) = sorted(numbers[0::2]), sorted(numbers[1::2])
        left, top = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
        right, bottom = min(int(np.ceil(x1)), width), min(int(np.ceil(y1)), height)
        if right <= left or bottom <= top:
            raise Refusal(f"box {part!r} covers nothing inside the {width}x{height} picture",
                          "give corners inside the picture, as shares from 0 to 1 or in pixels")
        boxes.append((left, top, right, bottom))
    if not boxes:
        raise Refusal("nothing is marked to erase", "give a box around it, or a mask_path picture that is white there")
    return boxes


def _mask_file(path, size):
    with Image.open(path) as mask:
        mask.load()
        mask = ImageOps.exif_transpose(mask)
    if mask.size != size:
        raise Refusal(f"the mask is {mask.width}x{mask.height} but the picture is {size[0]}x{size[1]}",
                      "make the mask the same size as the picture, white where to erase and black elsewhere")
    if mask.mode in DEEP or mask.mode == "F":   # white is the top of the mask's own range, not 255
        samples = np.asarray(mask, dtype=np.float64)
        white = np.nan_to_num(samples / (1 if mask.mode == "F" else 65535))
        if mask.info.get("transparency") is not None:
            white[samples == mask.info["transparency"]] = 0
    elif mask.has_transparency_data:   # a pixel nobody can see is not marked, whatever its colour
        rgba = np.asarray(mask.convert("RGBA"), dtype=np.float64) / 255
        white = rgba[..., :3] @ [0.299, 0.587, 0.114] * rgba[..., 3]
    else:
        white = np.asarray(mask.convert("L"), dtype=np.float64) / 255
    return white >= 0.5


def _grow(hole, radius):
    """Mark every pixel within radius of a marked one (a square around it), with running sums along each axis."""
    if radius <= 0 or not hole.any():
        return hole
    for axis in (0, 1):
        n = hole.shape[axis]
        counts = np.cumsum(hole, axis=axis, dtype=np.int32)
        counts = np.concatenate([np.zeros_like(counts.take([0], axis=axis)), counts], axis=axis)
        index = np.arange(n)
        hole = counts.take(np.minimum(index + radius + 1, n), axis=axis) > counts.take(np.maximum(index - radius, 0), axis=axis)
    return hole


def _areas(hole):
    """Crops to fill: marks are grouped on a 64-pixel grid, and groups whose crops would overlap are joined."""
    height, width = hole.shape
    rows, cols = -(-height // CELL), -(-width // CELL)
    grid = np.zeros((rows * CELL, cols * CELL), dtype=bool)
    grid[:height, :width] = hole
    grid = grid.reshape(rows, CELL, cols, CELL).any(axis=(1, 3))
    seen, rects = np.zeros_like(grid), []
    for start in zip(*np.nonzero(grid)):
        if seen[start]:
            continue
        seen[start], queue, cells = True, deque([start]), []
        while queue:
            r, c = queue.popleft()
            cells.append((r, c))
            for nr in (r - 1, r, r + 1):
                for nc in (c - 1, c, c + 1):
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        queue.append((nr, nc))
        rs, cs = [r for r, _ in cells], [c for _, c in cells]
        rects.append([min(rs) * CELL, min(cs) * CELL, (max(rs) + 1) * CELL, (max(cs) + 1) * CELL])
    crops = []
    for top, left, bottom, right in rects:
        part = hole[top:bottom, left:right]   # the marked pixels' own bounds inside the cells
        ys, xs = np.nonzero(part.any(axis=1))[0], np.nonzero(part.any(axis=0))[0]
        top, bottom, left, right = top + ys[0], top + ys[-1] + 1, left + xs[0], left + xs[-1] + 1
        pad = max(CONTEXT, bottom - top, right - left)
        crops.append([max(top - pad, 0), max(left - pad, 0), min(bottom + pad, height), min(right + pad, width)])
    joined = True
    while joined:
        joined = False
        for i in range(len(crops)):
            for j in range(i + 1, len(crops)):
                a, b = crops[i], crops[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    crops[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del crops[j]
                    joined = True
                    break
            if joined:
                break
    return sorted(crops)


def _fill(rgb, hole):
    """rgb: height x width x 3, floats from 0 to 1. LaMa fills the marked pixels of each crop; nothing else changes."""
    model, out = _lama(), rgb.copy()
    crops = _areas(hole)
    for y0, x0, y1, x1 in crops:
        picture, holes = rgb[y0:y1, x0:x1], hole[y0:y1, x0:x1]
        height, width = holes.shape
        factor = min(1.0, WORK / max(height, width))
        size = (max(round(width * factor), 16), max(round(height * factor), 16))
        if factor < 1:   # a hole touching any shrunk pixel stays marked, so no part of the object is kept as context
            picture = _resize(picture, size, Image.Resampling.BILINEAR)
            small = _resize(holes[..., None].astype(np.float32), size, Image.Resampling.BILINEAR)[..., 0] > 0
        else:
            small = holes
        h, w = small.shape
        pad_h, pad_w = max(-(-h // 8) * 8, 16) - h, max(-(-w // 8) * 8, 16) - w
        x = torch.from_numpy(np.ascontiguousarray(picture.transpose(2, 0, 1)))[None]
        m = torch.from_numpy(small.astype(np.float32))[None, None]
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        m = torch.nn.functional.pad(m, (0, pad_w, 0, pad_h), mode="replicate")
        with torch.inference_mode():
            result = model(x, m)[0, :, :h, :w].clamp_(0, 1).numpy().transpose(1, 2, 0)
        if factor < 1:
            result = _resize(np.ascontiguousarray(result), (width, height))
        region = out[y0:y1, x0:x1]
        region[holes] = np.clip(result[holes], 0, 1)
    return out, len(crops)


# Kinds of picture remove_object gives back in their own kind of samples; the last three are filled in RGB
KEPT = ("1", "L", "LA", "P", "RGB", "RGBA", "I;16", "I;16L", "I;16B", "I", "F", "CMYK", "LAB", "YCbCr")
CONVERTED = ("CMYK", "LAB", "YCbCr")


def _scale(image):
    """For 32-bit and float pictures, the lowest finite sample and the span up to the highest."""
    values = np.asarray(image, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return (float(finite.min()), float(finite.max() - finite.min())) if finite.size else (0.0, 0.0)


def _colour(image, scale):
    """What LaMa sees, height x width x 3 floats from 0 to 1, from any kind of picture in KEPT."""
    if image.mode in ("I", "F") or image.mode.startswith("I;16"):
        low, span = scale if image.mode in ("I", "F") else (0.0, 65535.0)
        with np.errstate(invalid="ignore"):
            gray = (np.asarray(image, dtype=np.float64) - low) / span if span > 0 else np.zeros(image.size[::-1])
        return np.repeat(np.nan_to_num(np.clip(gray, 0, 1)).astype(np.float32)[..., None], 3, axis=2)
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def _palette_fill(image, filled, marked):
    """Each filled pixel of a palette picture becomes the nearest colour of its own palette that is not see-through."""
    palette = np.asarray(image.getpalette("RGB"), dtype=np.float32).reshape(-1, 3)
    alpha = np.full(len(palette), 255)
    key = image.info.get("transparency")
    if isinstance(key, int) and key < len(palette):
        alpha[key] = 0
    elif isinstance(key, bytes):
        alpha[:len(key)] = list(key[:len(palette)])
    choices = np.nonzero(alpha == 255)[0]
    if not choices.size:
        choices = np.arange(len(palette))
    wanted, index = filled[marked] * 255, np.empty(int(marked.sum()), dtype=np.uint8)
    for start in range(0, len(wanted), 65536):   # in parts, so a large mark needs little memory
        part = wanted[start:start + 65536]
        distance = ((part[:, None, :] - palette[choices][None]) ** 2).sum(axis=2)
        index[start:start + 65536] = choices[distance.argmin(axis=1)]
    fill = np.zeros(marked.shape, dtype=np.uint8)
    fill[marked] = index
    return fill, alpha


def _put_back(image, filled, hole, scale):
    """The picture with only its marked pixels replaced, written in its own kind of samples: the same bit depth,
    palette and transparency, and every other sample exactly as it was."""
    mode, samples = image.mode, np.asarray(image)
    marked, key, gray = hole.copy(), image.info.get("transparency"), filled.mean(axis=2)
    if mode in CONVERTED:
        fill = np.asarray(Image.fromarray(np.round(np.clip(filled, 0, 1) * 255).astype(np.uint8), "RGB").convert(mode))
    elif mode == "1":
        fill = gray >= 0.5
    elif mode == "P":
        fill, alpha = _palette_fill(image, filled, marked)
        marked &= alpha[samples] == 255   # a see-through pixel stays see-through, as transparency does elsewhere
    elif mode in ("L", "LA"):
        fill = np.round(np.clip(gray, 0, 1) * 255).astype(np.uint8)
    elif mode in ("RGB", "RGBA"):
        fill = np.round(np.clip(filled, 0, 1) * 255).astype(np.uint8)
    elif mode in ("I", "F"):
        low, span = scale
        fill = low + np.clip(gray, 0, 1).astype(np.float64) * span
        fill = np.round(fill).astype(samples.dtype) if mode == "I" else fill.astype(samples.dtype)
    else:   # I;16
        fill = np.round(np.clip(gray, 0, 1) * 65535).astype(samples.dtype)
    if key is not None and mode != "P":   # a transparent colour: what was see-through stays so, and no fill becomes it
        key = np.asarray(key)
        marked &= ~np.all(samples == key, axis=-1) if samples.ndim == 3 else samples != key
        clash = np.all(fill == key, axis=-1) if fill.ndim == 3 else fill == key
        if clash.any():
            nudged = fill[..., 0] if fill.ndim == 3 else fill
            first = int(key.flat[0])
            nudged[clash] = first - 1 if first > 0 else first + 1
    out = samples.copy()
    if mode in ("LA", "RGBA"):   # the colour channels only; transparency is never filled
        out[..., :-1][marked] = fill[marked].reshape(int(marked.sum()), -1)
    else:
        out[marked] = fill[marked]
    picture = image.copy()
    picture.frombytes(np.packbits(out, axis=1).tobytes() if mode == "1" else np.ascontiguousarray(out).tobytes())
    if not np.array_equal(np.asarray(picture)[~hole], samples[~hole], equal_nan=mode == "F"):
        raise RuntimeError(f"a {mode} picture did not keep its pixels outside the mark")
    return picture


def _same(path, picture):
    """Whether the saved file reads back as exactly this picture: samples, kind, palette and transparent colour."""
    deep = lambda mode: "I;16" if mode.startswith("I;16") else mode
    try:
        with Image.open(path) as saved:
            saved.load()
            return (saved.size == picture.size and deep(saved.mode) == deep(picture.mode)
                    and np.array_equal(np.asarray(saved), np.asarray(picture), equal_nan=picture.mode == "F")
                    and saved.info.get("transparency") == picture.info.get("transparency")
                    and (picture.mode != "P" or saved.getpalette() == picture.getpalette()))
    except (OSError, ValueError):
        return False


def _save(picture, kind, icc, exif, folder):
    """Saves in the picture's own file type if that holds it exactly, otherwise as PNG, then TIFF; reads each back."""
    for kind in dict.fromkeys((kind, "PNG", "TIFF")):
        extra = {"lossless": True, "exact": True} if kind == "WEBP" else {}   # exact: colour under transparency too
        if icc:
            extra["icc_profile"] = icc
        if exif and kind in ("PNG", "WEBP", "TIFF"):
            extra["exif"] = exif
        path = os.path.join(folder, f"erased.{SAVE[kind]}")
        try:
            picture.save(path, format=kind, **extra)
        except (OSError, ValueError, KeyError):
            pass
        else:
            if _same(path, picture):
                return path, kind
        if os.path.exists(path):
            os.remove(path)
    raise Refusal(f"a {picture.mode} picture cannot be saved so that every pixel outside the mark reads back unchanged",
                  "convert it to 8-bit RGB or a single-channel 8- or 16-bit gray picture first")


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


def remove_object(params):
    settings = params.get("settings") or {}
    margin = float(settings.get("margin", 0.005))
    if not 0 <= margin <= 0.1:
        raise ValueError("margin is a share of the longer side of the picture, from 0 to 0.1")
    with Image.open(params["inputs"]["image"]["path"]) as image:
        frames = getattr(image, "n_frames", 1)
        if frames > 1:
            raise Refusal(f"this is an animation with {frames} frames, and only a still picture can be edited here",
                          "take the frames out with image.animated.extract-frames and erase from those")
        # Pillow decodes multi-channel 16-bit PNG and TIFF to 8 bits. Once loaded,
        # a read-back check cannot see the lost low bytes outside the mark.
        if len(image.getbands()) > 1 and (
            (image.format == "PNG" and any(tile.args in ("RGB;16B", "RGBA;16B", "LA;16B") for tile in image.tile))
            or (image.format == "TIFF" and any(bits > 8 for bits in image.tag_v2.get(258, ())))
        ):
            raise Refusal("this picture would lose precision outside the mark",
                          "export a copy as 8-bit RGB or RGBA, or use a single-channel 16-bit gray picture")
        if image.mode not in KEPT or (image.mode == "1" and "transparency" in image.info):
            raise Refusal(f"a {image.mode} picture cannot be given back with every pixel outside the mark unchanged",
                          "convert it to 8-bit RGB or a single-channel 8- or 16-bit gray picture first")
        width, height = image.size
        if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
            raise Refusal(f"{width}x{height} is larger than the {MAX_SIDE} pixels a side and "
                          f"{MAX_PIXELS // 1_000_000} megapixels this utility edits", "crop or shrink the picture first")
        image.load()
        kind = image.format
        icc = image.info.get("icc_profile")
        image = ImageOps.exif_transpose(image)
        exif = image.getexif()
    width, height = image.size
    mask_path = str(settings.get("mask_path") or "").strip()
    if mask_path:
        hole = _mask_file(mask_path, image.size)
    else:
        hole = np.zeros((height, width), dtype=bool)
        for left, top, right, bottom in _boxes(settings.get("box", "0.4,0.3 0.6,0.7"), width, height):
            hole[top:bottom, left:right] = True
    hole = _grow(hole, round(margin * max(width, height)))
    marked = int(hole.sum())
    if not marked:
        raise Refusal("nothing is marked to erase: the mask has no white", "paint what to erase white on a black mask")
    if marked == hole.size:
        raise Refusal("the whole picture is marked, so nothing is left to fill the gap from",
                      "mark only what to erase, with a smaller box or margin")

    scale = _scale(image) if image.mode in ("I", "F") else None
    filled, areas = _fill(_colour(image, scale), hole)
    picture = _put_back(image, filled, hole, scale)
    if picture.mode in CONVERTED or picture.mode in ("I", "F"):
        kind = "TIFF"
    elif kind not in SAVE or kind == "JPEG":   # PNG instead of JPEG: nothing outside is compressed again
        kind = "PNG"
    out, kind = _save(picture, kind, icc, exif, params["output_dir"])
    return {"outputs": {"image": {"path": out, "format": SAVE[kind],
                                  "props": {"width": picture.width, "height": picture.height, "mode": picture.mode,
                                            "erased": round(marked / hole.size, 4), "areas": areas}}}}

HANDLERS = {"image.enhance.upscale@1": upscale, "image.restore.remove-object@1": remove_object}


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
