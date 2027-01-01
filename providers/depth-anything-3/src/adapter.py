"""Finds which way the surfaces in a photo face, from the distances that Depth Anything 3 sees in it, on the CPU."""
import io
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageCms, ImageOps

CELL = 14                                   # the model sees a picture as cells of 14 x 14 pixels
LOOK = {"normal": (504, 8), "fine": (756, 7)}       # the long side for the model, and how far around a point to look
SAME = 0.005                                # points whose distance fits within half a percent are on one surface
_LOADED = {}


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _model():
    if not _LOADED:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 8    # the same everywhere, as the number of threads changes the last digits
        path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "model", "model.onnx")
        _LOADED["model"] = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    return _LOADED["model"]


def _to_8bit(picture):
    """Pillow's own convert() turns deep greys white."""
    if picture.mode != "F" and not picture.mode.startswith("I"):
        return picture
    values = np.nan_to_num(np.asarray(picture).astype(np.float64), posinf=0, neginf=0)
    # A file of 16 bits has their whole range, however dark it is. One of 32 bits, or with fractions, does not say
    # where white is: there it is the value that all but a few stray pixels stay under.
    top = np.percentile(values, 99.9)
    likely = {"F": (1, 255, 65535), "I": (255, 65535)}.get(picture.mode, (65535,))
    most = next((white for white in likely if top <= white * 1.01), top)
    return Image.fromarray(np.rint(np.clip(values / most, 0, 1) * 255).astype(np.uint8))


def _low_halves(opened, path):
    """The lower 8 of the 16 bits of each colour, which Pillow leaves out, where one colour means see-through. Or None."""
    if "transparency" not in opened.info or [tile[3] for tile in opened.tile] not in (["RGB;16B"], [("RGB;16B",)]):
        return None
    with Image.open(path) as again:
        again.tile = [(*tile[:3], "RGB;16L") for tile in again.tile]        # read each pair of bytes the other way round
        again.load()
        return ImageOps.exif_transpose(again)


def open_picture(path):
    """The picture upright and in sRGB, on grey where it is transparent, and how solid it is, or None."""
    try:
        with open(path, "rb") as handle, Image.open(handle) as opened:     # by its path, a raw TIFF would not be turned
            if getattr(opened, "n_frames", 1) > 1:          # the first picture that moves, not a poster in front of it
                opened.seek(1 if getattr(opened, "default_image", False) else 0)
            low = _low_halves(opened, path)
            opened.load()
            picture = ImageOps.exif_transpose(opened)
    except Image.DecompressionBombError:
        raise Unsuitable("the picture has too many pixels", "make it smaller first") from None
    except (OSError, SyntaxError, ValueError):
        raise Unsuitable("the file cannot be read as a picture", "check that it opens in a picture viewer") from None
    if picture.mode.startswith("I") and "transparency" in picture.info:
        # Compare before RGBA conversion clips different deep greys to the same value.
        opaque = np.asarray(picture) != picture.info["transparency"]
        cover = Image.fromarray(opaque.astype(np.uint8) * 255)
    elif low is not None:
        key = np.array(picture.info["transparency"])
        opaque = ((np.asarray(picture) != key >> 8) | (np.asarray(low) != key & 255)).any(axis=2)
        cover = Image.fromarray(opaque.astype(np.uint8) * 255)
    else:
        cover = picture.convert("RGBA").getchannel("A") if picture.has_transparency_data else None
    profile = picture.info.get("icc_profile")
    picture = _to_8bit(picture)
    if profile:
        try:
            plain = picture if picture.mode in ("RGB", "CMYK", "L") else picture.convert("RGB")
            picture = ImageCms.profileToProfile(plain, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                                ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass                            # a damaged profile, or one for another kind of picture
    picture = picture.convert("RGB")
    if cover is not None:
        if cover.getextrema()[1] == 0:
            raise Unsuitable("the picture is fully transparent", "use a picture with something in it")
        picture = Image.composite(picture, Image.new("RGB", picture.size, "grey"), cover)
    return picture, cover


def distances(picture, side):
    """How far away every point is, and the lens: its focal lengths and its centre, in pixels."""
    scale = side / max(picture.size)
    size = [max(2, round(length * scale / CELL)) * CELL for length in picture.size]      # one cell gives no answer
    pixels = np.asarray(picture.resize(size, Image.Resampling.BICUBIC), np.float32) / 255
    pixels = (pixels - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    far, lens = _model().run(["predicted_depth", "intrinsics"], {"pixel_values": pixels.transpose(2, 0, 1)[None, None]})
    return far[0, 0], (lens[0, 0, 0, 0], lens[0, 0, 1, 1], lens[0, 0, 0, 2], lens[0, 0, 1, 2])


def directions(far, lens, reach):
    """Which way each point faces: x to the right, y down, z away from you.

    On a flat surface, one divided by the distance grows evenly across the picture. So this fits an even slope
    around every point, twice, and the second time leaves out what does not belong to the same surface.
    """
    height, width = far.shape
    near = 1 / np.maximum(far, 1e-6)
    around = np.pad(near, reach, constant_values=np.nan)
    across, down, here = np.zeros_like(near), np.zeros_like(near), near
    for slack in (2, 1):
        sums = np.zeros((9, height, width), np.float32)
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                if dx * dx + dy * dy > reach * reach + 0.5:
                    continue
                other = around[reach + dy:reach + dy + height, reach + dx:reach + dx + width]
                off = (other - (here + across * dx + down * dy)) / (slack * SAME * near)
                # the little that is added decides where nothing fits, such as on a speck
                weight = np.nan_to_num((np.exp(-off * off) + 1e-6) * np.exp(-1.125 * (dx * dx + dy * dy) / (reach * reach)))
                other = np.nan_to_num(other)
                for total, value in zip(sums, (1, dx, dy, dx * dx, dx * dy, dy * dy, other, other * dx, other * dy)):
                    total += weight * value
        count, x, y, xx, xy, yy, n, nx, ny = sums.astype(np.float64)
        xx, xy, yy = xx - x * x / count + 1e-3 * count, xy - x * y / count, yy - y * y / count + 1e-3 * count
        nx, ny, whole = nx - x * n / count, ny - y * n / count, xx * yy - xy * xy
        across, down = (nx * yy - ny * xy) / whole, (ny * xx - nx * xy) / whole
        here = (n - across * x - down * y) / count
        across, down, here = (part.astype(np.float32) for part in (across, down, here))
    right, below = np.arange(width) + 0.5 - lens[2], np.arange(height)[:, None] + 0.5 - lens[3]
    return -unit(np.stack([across * lens[0], down * lens[1], here - across * right - down * below], axis=-1))


def unit(arrows):
    return arrows / np.maximum(np.linalg.norm(arrows, axis=-1, keepdims=True), 1e-9)


def normals(picture, detail="normal"):
    """The directions as seen in the photo and in its mirror image, together: that evens out the noise of the model."""
    side, reach = LOOK[detail]
    seen = directions(*distances(picture, side), reach)
    mirrored = directions(*distances(ImageOps.mirror(picture), side), reach)
    both = seen + mirrored[:, ::-1] * np.array([-1, 1, 1], np.float32)
    around = np.pad(both, ((1, 1), (1, 1), (0, 0)), mode="edge")        # single wrong points on the edges of things go
    return unit(np.median([around[y:y + both.shape[0], x:x + both.shape[1]] for y in range(3) for x in range(3)], axis=0))


def paint(arrows, size, green="up"):
    """The directions as colours, as large as the photo."""
    parts = [Image.fromarray(arrows[..., part].astype(np.float32)).resize(size, Image.Resampling.BILINEAR) for part in range(3)]
    length = np.sqrt(sum(np.square(np.asarray(part)) for part in parts))
    colours = [np.rint(127.5 + 127.5 * sign * np.asarray(part) / np.maximum(length, 1e-9)).astype(np.uint8)
               for part, sign in zip(parts, (1, -1 if green == "up" else 1, -1))]
    return Image.merge("RGB", [Image.fromarray(colour) for colour in colours])


def invoke(params):
    if params["capability"].split("@")[0] != "image.analyze.normals":
        raise LookupError(f"depth-anything-3 does not implement {params['capability']}")
    settings = params.get("settings") or {}
    picture, cover = open_picture(params["inputs"]["image"]["path"])
    result = paint(normals(picture, settings.get("detail", "normal")), picture.size, settings.get("green", "up"))
    if cover is not None:
        result.putalpha(cover)
    path = os.path.join(params["output_dir"], "normal.png")
    result.save(path)
    return {"outputs": {"normal": {"path": path, "format": "png", "props": {"width": result.width, "height": result.height}}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        reply = {"jsonrpc": "2.0", "id": request.get("id")}
        method = request.get("method")
        try:
            if method == "describe":
                reply["result"] = {"provider": "depth-anything-3", "bindings": ["image.analyze.normals@1"]}
            elif method == "invoke":
                reply["result"] = invoke(request.get("params") or {})
            elif method == "shutdown":
                reply["result"] = {"ok": True}
            else:
                raise ValueError(f"unknown method: {method}")
        except Exception as error:
            known = isinstance(error, Unsuitable)
            reply["error"] = {"code": -32000, "message": str(error), "data": {
                "code": "input.unsuitable" if known else "provider.failed", "message": str(error),
                "fix": error.fix if known else "check the picture, and that `bin/cw add depth-anything-3` finished"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        if method == "shutdown":
            return


if __name__ == "__main__":
    main()
