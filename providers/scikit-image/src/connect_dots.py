"""Connect-the-dots: trace the shapes, keep the points that carry their form, and number them.

Each shape's edge is simplified to the corners that matter. The tolerance is searched so that all shapes
together have about the number of dots asked for; long straight runs get dots in between.
"""
import json
import math
import os
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage import filters, measure

import depth

DPI = 200
PAPERS = {"a4": (210, 297), "letter": (215.9, 279.4), "a3": (297, 420)}
MARGIN_MM = 15
TRACE = 900            # the shape is traced at this longest side


def _mm(value):
    return value / 25.4 * DPI


def _picture(path):
    """Grey levels on white, turned the way viewers show it."""
    with Image.open(path) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I;16"):          # scanners and Macs often store the bytes in the other order (I;16B)
            im = depth.gray16(im)
        elif im.mode in ("I", "F"):         # Pillow's own conversion clips them to black and white
            im = Image.fromarray(np.rint(depth.unit(np.asarray(im)) * 255).astype(np.uint8), "L")
        rgba = im.convert("RGBA")
    clear = rgba.getchannel("A").getextrema()[0] < 128
    white = Image.new("RGBA", rgba.size, "white")
    white.alpha_composite(rgba)
    return white.convert("L"), rgba.getchannel("A") if clear else None


def _mask(grey, alpha):
    scale = TRACE / max(grey.size)
    size = (max(1, round(grey.width * scale)), max(1, round(grey.height * scale)))
    if alpha is not None:
        return np.asarray(alpha.resize(size, Image.LANCZOS)) >= 128
    levels = np.asarray(grey.resize(size, Image.LANCZOS), dtype=float)
    if levels.min() == levels.max():
        raise ValueError("the picture is one flat tone, so there is no shape to trace")
    mask = levels <= filters.threshold_otsu(levels)
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return ~mask if edge.mean() > 0.5 else mask          # the tone around the edge is the background


def _length(points):
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def outlines(mask, shapes, holes):
    """Closed (x, y) loops, largest shapes first, each optionally followed by its openings."""
    labels = measure.label(mask, connectivity=2)
    regions = sorted(measure.regionprops(labels), key=lambda r: (-r.area, r.label))
    regions = [r for r in regions[:shapes] if r.area >= mask.size * 0.002]
    loops = []
    for region in regions:
        top, left = region.bbox[0], region.bbox[1]
        found = measure.find_contours(np.pad(region.image, 1).astype(float), 0.5)
        found = sorted((c for c in found if len(c) > 8), key=lambda c: -_length(c))
        if not found:
            continue
        keep = found[:1] + ([c for c in found[1:] if _length(c) > 0.08 * _length(found[0])] if holes else [])
        loops.extend(np.stack([c[:, 1] + left - 1, c[:, 0] + top - 1], 1) for c in keep)
    return loops


def _corners(loop, tolerance, closest):
    points = measure.approximate_polygon(loop, tolerance)[:-1]
    out = [points[0]]
    for point in points[1:]:                             # dots closer than this would print on top of each other
        if math.dist(point, out[-1]) >= closest:
            out.append(point)
    if len(out) > 3 and math.dist(out[-1], out[0]) < closest:
        out.pop()
    return out


def place(loops, wanted):
    """The dots of every loop, `wanted` in all when the shape allows it.

    Corners come first; the dots left over go evenly into the longest runs between them.
    """
    closest = sum(_length(loop) for loop in loops) / wanted * 0.25
    low, high = 2.0, TRACE / 4                           # under two pixels it would follow the pixel steps
    best = None
    for _ in range(24):
        tolerance = math.sqrt(low * high)
        corners = [c for c in (_corners(loop, tolerance, closest) for loop in loops) if len(c) >= 3]
        count = sum(len(c) for c in corners)
        if corners and count <= wanted and (best is None or count > best[0]):
            best = (count, corners)
        low, high = (tolerance, high) if count > wanted else (low, tolerance)
    if best is None:                                     # more corners than dots asked for: keep the plainest form
        corners = [c for c in (_corners(loop, low, closest) for loop in loops) if len(c) >= 3]
        if not corners:
            raise ValueError("the shape is too small to dot")
        best = (sum(len(c) for c in corners), corners)
    count, corners = best
    runs = [(i, j, math.dist(c[j], c[(j + 1) % len(c)])) for i, c in enumerate(corners) for j in range(len(c))]
    parts = [1] * len(runs)
    for _ in range(wanted - count):
        parts[max(range(len(runs)), key=lambda k: (runs[k][2] / parts[k], -k))] += 1
    dots = [[] for _ in corners]
    for (i, j, _), n in zip(runs, parts):
        a, b = corners[i][j], corners[i][(j + 1) % len(corners[i])]
        dots[i].extend(a + (b - a) * k / n for k in range(n))
    return [np.array(d) for d in dots]


def _number_spot(dot, outward, text_size, taken, radius):
    """Where a number goes: just outside the outline, turning round the dot until it hits nothing."""
    start = math.atan2(outward[1], outward[0])
    width, height = text_size
    for reach in (1.0, 1.7, 2.5):
        for turn in (0, 0.5, -0.5, 1, -1, 1.6, -1.6, 2.3, -2.3, math.pi):
            angle = start + turn
            gap = (radius * 1.6 + height * 0.5) * reach
            x = dot[0] + math.cos(angle) * (gap + width * 0.3 * abs(math.cos(angle)))
            y = dot[1] + math.sin(angle) * gap
            box = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
            if not any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in taken):
                return box
    return box


def _page(dots, size, faint, numbered_lines):
    page = Image.new("L", size, 255)
    if faint is not None:
        page.paste(faint[0], faint[1])
    draw = ImageDraw.Draw(page)
    radius = _mm(0.7)
    font = ImageFont.load_default(size=round(_mm(2.6)))
    taken = [(x - radius, y - radius, x + radius, y + radius) for loop in dots for x, y in loop]
    number = 0
    for loop in dots:
        if numbered_lines:
            draw.line([tuple(p) for p in loop] + [tuple(loop[0])], fill=60, width=max(2, round(_mm(0.4))))
        x, y = loop[:, 0], loop[:, 1]
        turning = 1 if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0 else -1
        first = number + 1
        for i, dot in enumerate(loop):
            number += 1
            along = loop[(i + 1) % len(loop)] - loop[i - 1]
            outward = (along[1] * turning, -along[0] * turning)
            left, top, right, bottom = font.getbbox(str(number))
            box = _number_spot(dot, outward, (right - left, bottom - top), taken, radius)
            taken.append(box)
            draw.text((box[0] - left, box[1] - top), str(number), font=font, fill=0)
        for i, (px, py) in enumerate(loop):
            r = radius * (1.7 if number - len(loop) + 1 + i == first else 1.0)     # a bigger dot starts a shape
            draw.ellipse((px - r, py - r, px + r, py + r), fill=0)
    return page


def make(path, settings, out_dir):
    grey, alpha = _picture(path)
    loops = outlines(_mask(grey, alpha), int(settings.get("shapes", 3)), bool(settings.get("holes", True)))
    if not loops:
        raise ValueError("no shape stands out from the background")
    dots = place(loops, int(settings.get("dots", 60)))

    wide, tall = PAPERS[settings.get("paper", "a4")]
    low = np.min([d.min(0) for d in dots], axis=0)
    span = np.maximum(np.max([d.max(0) for d in dots], axis=0) - low, 1)
    if span[0] > span[1]:
        wide, tall = tall, wide
    size = (round(_mm(wide)), round(_mm(tall)))
    room = np.array(size) - 2 * _mm(MARGIN_MM)
    scale = float(min(room / span))
    shift = (np.array(size) - span * scale) / 2 - low * scale
    placed = [d * scale + shift for d in dots]

    faint = None
    guide = int(settings.get("guide", 0))
    if guide:
        trace = TRACE / max(grey.size)
        shown = grey.resize((max(1, round(grey.width * trace * scale)), max(1, round(grey.height * trace * scale))),
                            Image.LANCZOS).point(lambda v: round(255 - (255 - v) * guide / 100))
        faint = (shown, (round(shift[0]), round(shift[1])))

    puzzle = _page(placed, size, faint, False)
    answer = _page(placed, size, faint, True)
    data = {"page_mm": [wide, tall], "dots": sum(len(d) for d in placed),
            "shapes": [[[round(float(x) / DPI * 25.4, 2), round(float(y) / DPI * 25.4, 2)] for x, y in d]
                       for d in placed]}
    files = {}
    for name, page, kind in (("puzzle.pdf", puzzle, "PDF"), ("puzzle.png", puzzle, "PNG"),
                             ("answer.png", answer, "PNG")):
        target = os.path.join(out_dir, name)
        if kind == "PDF":
            stamp = time.gmtime(315532800)            # the same picture gives the same bytes
            page.save(target, "PDF", resolution=DPI, creationDate=stamp, modDate=stamp)
        else:
            page.save(target, "PNG", dpi=(DPI, DPI))
        with open(target, "rb") as f:
            files[name] = f.read()
        os.remove(target)
    files["dots.json"] = (json.dumps(data) + "\n").encode()
    out = os.path.join(out_dir, "connect-the-dots.zip")
    with zipfile.ZipFile(out, "w") as z:
        for name, blob in files.items():
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, blob)
    return {"archive": {"path": out}}
