"""Turn a picture into a solid plate whose thickness follows its brightness."""
import hashlib
import io
import re
import uuid
import zipfile

import numpy as np
import trimesh
from PIL import Image, ImageFilter, ImageOps

DARKEST = 0.02      # how much light the darkest part of a lithophane lets through, next to the brightest


def _brightness(path, longest, smooth):
    """Rows of brightness from 0 to 1, and how opaque each place is."""
    with Image.open(path) as picture:
        if getattr(picture, "n_frames", 1) > 1 and picture.format != "MPO":      # MPO: a phone photo with a preview
            raise ValueError("This operation requires a single-frame image to avoid losing pages, frames or views")
        picture = ImageOps.exif_transpose(picture)
        if picture.mode.startswith(("I", "F")):         # 16-bit depth maps and scans hold far finer steps
            values = np.asarray(picture, dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("the height map contains non-finite samples")
            top = 65535 if picture.mode.startswith("I") else max(1.0, float(values.max()))
            gray = Image.fromarray(np.clip(values / top, 0, 1).astype(np.float32))
            key = picture.info.get("transparency")
            cover = None if key is None else Image.fromarray((values != key).astype(np.uint8) * 255)
        else:
            cover = picture.convert("RGBA").getchannel("A") if picture.has_transparency_data else None
            gray = Image.fromarray(np.asarray(picture.convert("RGB").convert("L"), dtype=np.float32) / 255)
    scale = min(1.0, longest / max(gray.size))
    size = tuple(max(2, round(side * scale)) for side in gray.size)
    if cover is not None:
        # Blend by opacity, or the hidden colour behind a cutout would leave a rim around it.
        opaque = Image.fromarray(np.asarray(cover, dtype=np.float32) / 255)
        weighted = Image.fromarray(np.asarray(gray) * np.asarray(opaque)).resize(size, Image.Resampling.BOX)
        cover = np.asarray(opaque.resize(size, Image.Resampling.BOX))
        rows = np.divide(np.asarray(weighted), cover, out=np.zeros_like(cover), where=cover > 1e-4)
    else:
        rows = np.asarray(gray.resize(size, Image.Resampling.BOX))
    if smooth:
        # Pillow blurs whole numbers only, so blur the rounded picture and keep the fine steps apart from it.
        coarse = np.rint(rows * 255) / 255
        blurred = Image.fromarray(np.rint(rows * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(smooth))
        rows = np.asarray(blurred, dtype=np.float32) / 255 + (rows - coarse)
    return np.clip(rows, 0, 1), cover, gray.size


def _plate(heights, width, size):
    """A closed solid: the relief on top, a flat back at zero, and four walls."""
    down, across = heights.shape
    scale = width / max(size)
    xs, ys = np.meshgrid(np.linspace(0, size[0] * scale, across), np.linspace(size[1] * scale, 0, down))
    top = np.column_stack([xs.ravel(), ys.ravel(), heights.ravel()])
    count = across * down
    a = (np.arange(down - 1)[:, None] * across + np.arange(across - 1)).ravel()
    b, c, d = a + 1, a + across, a + across + 1
    # Split each square along its flatter diagonal: ridges stay smooth instead of turning into teeth.
    level = heights.ravel()
    flat = np.abs(level[a] - level[d]) < np.abs(level[b] - level[c])
    first = np.where(flat[:, None], np.column_stack([a, c, d]), np.column_stack([a, c, b]))
    second = np.where(flat[:, None], np.column_stack([a, d, b]), np.column_stack([b, c, d]))
    # The rim once around, counterclockwise seen from the front.
    rim = np.concatenate([np.arange(down) * across, (down - 1) * across + np.arange(1, across),
                          np.arange(down - 2, -1, -1) * across + across - 1, np.arange(across - 2, 0, -1)])
    ring, turn = len(rim), np.arange(len(rim))
    after, low = np.roll(rim, -1), count + turn
    low_after = count + (turn + 1) % ring
    walls = np.vstack([np.column_stack([rim, low, low_after]), np.column_stack([rim, low_after, after])])
    # The back needs only its rim and a middle point.
    middle = count + ring
    back = np.column_stack([np.full(ring, middle), low_after, low])
    base = top[rim] * (1, 1, 0)
    centre = [[xs[0, -1] / 2, ys[0, 0] / 2, 0]]
    return trimesh.Trimesh(np.vstack([top, base, centre]), np.vstack([first, second, walls, back]), process=False)


def build(path, s):
    width, depth, base = float(s.get("width", 100)), float(s.get("depth", 3)), float(s.get("base", 0.8))
    kind = str(s.get("kind", "relief"))
    rows, cover, size = _brightness(path, int(s.get("detail", 400)), float(s.get("smooth", 0.5)))
    low, high = float(rows.min()), float(rows.max())
    if high - low < 0.004 and (cover is None or np.ptp(cover) == 0):
        raise ValueError("the picture has one even brightness, so the relief would be flat. Choose a picture with contrast")
    if s.get("full_range", True):
        shown = rows if cover is None else rows[cover > 0.5]
        if len(shown.ravel()):
            low, high = float(shown.min()), float(shown.max())
        if high - low > 1e-6:  # A single bright silhouette on transparency keeps its height.
            rows = np.clip((rows - low) / (high - low), 0, 1)
    if s.get("invert", False):
        rows = 1 - rows
    if kind == "lithophane":
        # Each extra millimetre swallows the same share of the light, so thickness follows the logarithm of the shade.
        light = np.maximum(rows ** 2.2, DARKEST)
        rows = np.log(light) / np.log(DARKEST)
    if cover is not None:
        rows = rows * cover                 # around a cutout only the base plate stays
    if np.ptp(rows) < 1e-6:
        raise ValueError("the visible picture has one even brightness, so the relief would be flat")
    mesh = _plate(base + rows * depth, width, size)
    size = mesh.extents
    return mesh, {"width": round(float(size[0]), 3), "height": round(float(size[1]), 3),
                  "thickest": round(float(size[2]), 3), "kind": kind}


def write_3mf(mesh, path):
    """Keep the exporter's geometry and give each production element a stable UUID."""
    ids = {}
    def stable(match):
        key = match.group()
        if key not in ids:
            ids[key] = str(uuid.uuid5(namespace, str(len(ids)))).encode("ascii")
        return ids[key]

    digest = hashlib.sha256(mesh.vertices.tobytes())
    digest.update(mesh.faces.tobytes())
    namespace = uuid.UUID(bytes=digest.digest()[:16])
    with zipfile.ZipFile(io.BytesIO(mesh.export(file_type="3mf"))) as original, zipfile.ZipFile(path, "w") as output:
        for name in original.namelist():
            data = original.read(name)
            if name.endswith(".model"):
                data = re.sub(rb'(?<=UUID=")[0-9a-f-]{36}', stable, data)
            output.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
