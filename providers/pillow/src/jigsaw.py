"""Jigsaw: a grid of pieces whose inner edges each carry one tab, drawn as smooth curves in millimetres."""
import json
import math
import os
import random
import zipfile
import io

from PIL import Image, ImageDraw, ImageOps

from image_inputs import _float_to_16bit, _int_to_16bit, _optimize_color_mode_losslessly

# One edge from (0, 0) to (1, 0) with a tab toward +y, as cubic curves; y is in units of the knob size.
TAB = (((0.00, 0.00), (0.20, 0.00), (0.42, -0.10), (0.40, 0.20)),
       ((0.40, 0.20), (0.38, 0.45), (0.26, 0.55), (0.29, 0.75)),
       ((0.29, 0.75), (0.33, 1.08), (0.67, 1.08), (0.71, 0.75)),
       ((0.71, 0.75), (0.74, 0.55), (0.62, 0.45), (0.60, 0.20)),
       ((0.60, 0.20), (0.58, -0.10), (0.80, 0.00), (1.00, 0.00)))


def grid(pieces, width, height):
    """Columns and rows giving about `pieces` near-square pieces."""
    columns = max(2, round(math.sqrt(pieces * width / height)))
    columns = min(columns, max(2, pieces // 2))      # there are always two rows
    return columns, max(2, round(pieces / columns))


def edge(a, b, knob, wobble, rng):
    """The curves of one inner edge from a to b."""
    ux, uy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(ux, uy)
    side = rng.choice((-1, 1))
    slide = rng.uniform(-0.06, 0.06) * wobble
    size = knob * (1 + rng.uniform(-0.12, 0.12) * wobble)

    def at(point):
        x, y = point
        x += slide * math.sin(math.pi * x)          # the ends stay put, the tab moves along the edge
        lift = y * size * side / length            # ux, uy already carry the length
        return a[0] + ux * x - uy * lift, a[1] + uy * x + ux * lift

    return [tuple(at(p) for p in curve) for curve in TAB]


def cuts(width, height, columns, rows, knob, wobble, seed):
    """Every inner cut, each a chain of cubic curves running the whole way across."""
    rng = random.Random(seed)
    w, h = width / columns, height / rows
    corner = {}
    for i in range(columns + 1):
        for j in range(rows + 1):
            dx = rng.uniform(-0.05, 0.05) * wobble * w if 0 < i < columns else 0
            dy = rng.uniform(-0.05, 0.05) * wobble * h if 0 < j < rows else 0
            corner[i, j] = (i * w + dx, j * h + dy)
    size = knob * min(w, h)
    lines = [[c for i in range(columns) for c in edge(corner[i, j], corner[i + 1, j], size, wobble, rng)]
             for j in range(1, rows)]
    lines += [[c for j in range(rows) for c in edge(corner[i, j], corner[i, j + 1], size, wobble, rng)]
              for i in range(1, columns)]
    return lines


def _svg(width, height, lines):
    paths = []
    for line in lines:
        d = "M%.3f %.3f" % line[0][0]
        d += "".join("C%.3f %.3f %.3f %.3f %.3f %.3f" % (*c[1], *c[2], *c[3]) for c in line)
        paths.append(f'<path d="{d}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}mm" height="{height:.3f}mm" '
            f'viewBox="0 0 {width:g} {height:.3f}">\n<g fill="none" stroke="#e00" stroke-width="0.2">\n'
            f'<rect width="{width:g}" height="{height:.3f}"/>\n' + "\n".join(paths) + "\n</g>\n</svg>\n")


def _flatten(line, scale, steps=16):
    points = []
    for p0, p1, p2, p3 in line:
        for k in range(steps + 1):
            t = k / steps
            u = 1 - t
            points.append(tuple(scale * (u * u * u * p0[i] + 3 * u * u * t * p1[i] + 3 * u * t * t * p2[i]
                                         + t * t * t * p3[i]) for i in (0, 1)))
    return points


def _png(image):
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def make(path, settings, out_dir):
    with Image.open(path) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im)
        profile = im.info.get("icc_profile")
        if im.mode in ("I", "F"):           # whole numbers 0 to 65535, or 0 (black) to 1 (white), as the other tools read them
            im = _int_to_16bit(im) if im.mode == "I" else _float_to_16bit(im)
        if im.mode.startswith("I;16"):
            data = im.tobytes()                       # two bytes a pixel: the upper one is the 8-bit shade
            im = Image.frombytes("L", im.size, data[0 if im.mode == "I;16B" else 1::2])
            if profile:
                im.info["icc_profile"] = profile
        rgba = _optimize_color_mode_losslessly(im).convert("RGBA")
    if min(rgba.size) < 16:
        raise ValueError("the picture is too small to cut into pieces")
    picture = Image.new("RGBA", rgba.size, "white")
    picture.alpha_composite(rgba)
    picture = picture.convert("RGB")

    width = float(settings.get("width", 280))
    height = width * picture.height / picture.width
    columns, rows = grid(int(settings.get("pieces", 48)), width, height)
    piece = min(width / columns, height / rows)
    if piece < 8:
        raise ValueError(f"pieces of {piece:.1f} mm are too small to cut: ask for fewer pieces or a larger width")
    lines = cuts(width, height, columns, rows, int(settings.get("knob", 21)) / 100,
                 int(settings.get("wobble", 60)) / 100, int(settings.get("seed", 1)))

    preview = picture.copy()
    preview.thumbnail((2000, 2000), Image.LANCZOS)
    scale = preview.width / width
    draw = ImageDraw.Draw(preview)
    thick = max(1, round(preview.width / 700))
    for line in lines:
        draw.line(_flatten(line, scale), fill=(255, 255, 255), width=thick * 3, joint="curve")
        draw.line(_flatten(line, scale), fill=(20, 20, 20), width=thick, joint="curve")

    report = {"pieces": columns * rows, "columns": columns, "rows": rows,
              "width_mm": round(width, 2), "height_mm": round(height, 2),
              "print_dpi": round(picture.width / width * 25.4)}
    files = {"cut.svg": _svg(width, height, lines).encode(), "print.png": _png(picture),
             "preview.png": _png(preview), "report.json": (json.dumps(report) + "\n").encode()}
    out = os.path.join(out_dir, "jigsaw.zip")
    with zipfile.ZipFile(out, "w") as z:
        for name, blob in files.items():
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, blob)
    return {"path": out}
