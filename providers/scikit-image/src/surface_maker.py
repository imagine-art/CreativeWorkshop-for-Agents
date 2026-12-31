"""Draw surfaces such as bricks, wood and marble from nothing but colours, with the maps for a 3D program.

Everything is laid out on a square that goes from 0 to 1 and starts again at its edges, so the pictures repeat without
a seam. A seed gives the same surface in every size: only the number of pixels that look at it changes.
"""
import json
import math
import re

import numpy as np
from PIL import ImageColor
from scipy import ndimage
from scipy.spatial import cKDTree

from surface_maps import LUMA, _hollows, _normals, _save

STRIP = 1 << 18             # pixels that are compared with the stones at once, to stay small in memory


# ---------------------------------------------------------------- colours

def _colors(path):
    """The colours of a palette file, from 0 to 1. Reads our own files and those of GIMP."""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    if text.lstrip().startswith("GIMP Palette"):
        found = [[int(part) for part in line.split()[:3]] for line in text.splitlines()
                 if re.match(r"\s*\d+\s+\d+\s+\d+(\s|$)", line)]
    else:
        try:
            data = json.loads(text)
        except ValueError:
            raise ValueError("this is not a palette file") from None
        items = data.get("colors") if isinstance(data, dict) else data
        found = [_color(item) for item in items] if isinstance(items, list) else []
    if not found:
        raise ValueError("the palette holds no colours")
    return np.clip(np.array(found, float) / 255, 0, 1)


def _color(item):
    code = item.get("hex") if isinstance(item, dict) else item
    if isinstance(code, str) and re.fullmatch(r"#?([0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})", code.strip()):
        code = code.strip().lstrip("#")
        code = "".join(digit * 2 for digit in code[:3]) if len(code) < 6 else code[:6]
        return [int(code[at:at + 2], 16) for at in (0, 2, 4)]
    if isinstance(code, str):
        try:
            return list(ImageColor.getrgb(code.strip())[:3])         # a name, such as red
        except ValueError:
            pass
    rgb = item.get("rgb") if isinstance(item, dict) else None
    if isinstance(rgb, list) and len(rgb) >= 3 and all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in rgb[:3]):
        return rgb[:3]
    raise ValueError(f"a colour of the palette cannot be read: {str(item)[:60]}")


# ---------------------------------------------------------------- building blocks

def _between(knots, size, axis):
    """Smooth curves through a ring of knots, one value for each pixel. They close at the edge."""
    count = knots.shape[axis]
    at = (np.arange(size) + 0.5) / size * count
    first = np.floor(at).astype(int)
    t = at - first
    total, shape = 0, (-1, 1) if axis == 0 else (1, -1)
    # Added up knot by knot: a matrix product would round differently from one computer to the next.
    for step, weight in enumerate(((1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3)):
        total = total + np.take(knots, (first + step - 1) % count, axis) * (weight / 6).astype(np.float32).reshape(shape)
    return total


def _noise(rng, size, down, across, octaves=1, fade=0.5):
    """Soft random hills with a spread of about 1, `down` and `across` of them along the sides."""
    total, power, loudness = np.zeros((size, size), np.float32), 0.0, 1.0
    for _ in range(octaves):
        knots = rng.standard_normal((down, across)).astype(np.float32)
        if down <= size and across <= size:     # finer than the pixels, it would only flicker
            total += loudness * (_between(_between(knots, size, 0), size, 1))
        power += (loudness * 0.48) ** 2         # what the smooth curve leaves of the spread, in both directions
        down, across, loudness = down * 2, across * 2, loudness * fade
    return total / power ** 0.5


def _grid(size):
    at = (np.arange(size) + 0.5) / size
    return np.broadcast_to(at[:, None], (size, size)), np.broadcast_to(at, (size, size))


def _ramp(values, low, high):
    """0 below `low`, 1 above `high`, and a soft step between."""
    t = np.clip((values - low) / max(high - low, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def _look(picture, y, x):
    """The picture at any place, also past its edges."""
    size = len(picture)
    return ndimage.map_coordinates(picture, [y * size - 0.5, x * size - 0.5], order=1, mode="grid-wrap")


def _stones(size, points):
    """For each pixel: which stone it belongs to, and how far away the edge of that stone is."""
    # The square is surrounded by copies of itself, so that a stone at the edge has its real neighbours.
    copies = np.mgrid[-1:2, -1:2].reshape(2, -1).T
    points = np.concatenate([points % 1 + copy for copy in copies])
    tree, pieces = cKDTree(points), len(points) // len(copies)
    which, edge = np.empty(size * size, np.int64), np.empty(size * size, np.float32)
    at = (np.arange(size) + 0.5) / size
    for start in range(0, size * size, STRIP):
        pixels = np.arange(start, min(start + STRIP, size * size))
        place = np.column_stack((at[pixels // size], at[pixels % size]))
        _, found = tree.query(place, 12)
        apart = points[found] - place[:, None]
        own, others = apart[:, :1], apart[:, 1:]
        gap = np.linalg.norm(others - own, axis=2)
        which[pixels] = found[:, 0] % pieces
        edge[pixels] = (((others ** 2).sum(2) - (own ** 2).sum(2)) / (2 * np.maximum(gap, 1e-9))).min(1)
    return which.reshape(size, size), edge.reshape(size, size)


def _scatter(rng, count, loose, shift=False):
    """Points in rows, each moved a little; `shift` moves every other row by half a step."""
    row, column = np.mgrid[:count, :count]
    move = rng.uniform(-loose, loose, (2, count, count))
    half = 0.5 * (row % 2) if shift else 0
    return np.column_stack(((row + 0.5 + move[0]).ravel(), (column + 0.5 + half + move[1]).ravel())) / count


# ---------------------------------------------------------------- the surfaces
# Each returns: height (0 to 1), the number of the piece at each pixel, how much of the pixel is that piece and not the
# joint, spots that are lighter or darker, and how matt the surface is (0 to 1).

def _laid(rng, size, rows, columns, shifts, joint, s):
    """Rectangles in rows: each row starts where `shifts` says. Joint and pieces are in parts of the whole."""
    y, x = _grid(size)
    row = np.minimum((y * rows).astype(int), rows - 1)
    along = x * columns - shifts[row]
    column = np.floor(along).astype(int)
    down = (y * rows - row - 0.5) / rows
    across = (along - column - 0.5) / columns
    piece = row * columns + column % columns
    crooked = s["wear"] * 0.2 * joint * _noise(rng, size, rows * 4, max(columns, rows) * 4, 3)
    # The distance to the edge, with corners that are a little round.
    corner = joint * (0.3 + s["wear"])
    outside = np.stack((np.abs(down) - 0.5 / rows + corner, np.abs(across) - 0.5 / columns + corner))
    edge = corner - np.hypot(*np.maximum(outside, 0)) - np.minimum(outside.max(0), 0)
    return piece, edge - joint / 2 + crooked


def _raised(edge, size, joint, thinnest):
    """How much of each pixel is the piece, and how far its rounded rim has risen there."""
    part = np.clip(edge * size + 0.5, 0, 1)
    return part, _ramp(edge, -joint * 0.15, max(joint * 0.8, thinnest))


def _bricks(rng, size, s):
    count, joint = s["count"], s["joint"] / s["count"] / 7.5
    rows = max(1, round(count * 1.5)) * 2                           # an even number, so that the bond closes
    piece, edge = _laid(rng, size, rows, count, np.arange(rows) % 2 * 0.5, joint, s)
    part, rise = _raised(edge, size, joint, 0.015 / count)
    grain = _noise(rng, size, count * 12, count * 12, 4, 0.7)
    dents = _ramp(_noise(rng, size, count * 5, count * 5, 3), 1.2, 2.2) * s["wear"]
    level = rng.uniform(-1, 1, rows * count)[piece] * 0.06
    height = 0.2 + rise * (0.62 + level) + 0.035 * grain * (0.3 + s["wear"]) - 0.35 * dents * rise
    return height, piece, part, 0.35 * grain - 0.8 * dents, 0.85


def _tiles(rng, size, s):
    count, joint = s["count"], s["joint"] / s["count"] / 5
    piece, edge = _laid(rng, size, count, count, np.zeros(count), joint, {**s, "wear": s["wear"] * 0.3})
    part, rise = _raised(edge, size, joint, 0.03 / count)
    tilt = rng.uniform(-1, 1, count * count)[piece] * 0.03
    cloud = _noise(rng, size, count * 2, count * 2, 4)
    return 0.25 + rise * (0.65 + tilt) + 0.004 * cloud, piece, part, 0.25 * cloud, 0.2 + 0.03 * cloud


def _planks(rng, size, s):
    count, joint = s["count"], s["joint"] / s["count"] / 14
    boards = 1 if count < 6 else 2                                  # in each row, so that they stay long
    piece, edge = _laid(rng, size, count, boards, rng.random(count), joint, {**s, "wear": s["wear"] * 0.5})
    part, rise = _raised(edge, size, joint, 0.03 / count)
    y, x = _grid(size)
    # Every board is cut from another place of the same trunk.
    place = rng.random((2, count * boards))
    y, x = y + place[0][piece], x + place[1][piece]
    trunk = _noise(rng, size, max(2, count), 2, 2)
    rings = np.sin(2 * np.pi * (3 * trunk + 2.5 * _noise(rng, size, count * 3, 2, 2)))
    fibres = _noise(rng, size, count * 24, 6, 3, 0.8)
    rings, fibres = _look(rings, y, x), _look(fibres, y, x)
    cracks = _ramp(fibres, 1.6, 2.6) * s["wear"]
    height = 0.2 + rise * 0.6 + rise * (0.05 * rings + 0.04 * fibres - 0.3 * cracks)
    return height, piece, part, 0.55 * rings + 0.35 * fibres - 1.2 * cracks, 0.6 - 0.08 * rings


def _flagstones(rng, size, s):
    count, joint = s["count"], s["joint"] / s["count"] / 4
    piece, edge = _stones(size, _scatter(rng, count, 0.32, count % 2 == 0))
    edge = edge - joint / 2 + 0.12 * joint * _noise(rng, size, count * 4, count * 4, 2)
    part = np.clip(edge * size + 0.5, 0, 1)
    rise = 0.8 * _ramp(edge, -joint * 0.15, max(joint * 0.8, 0.03 / count)) + 0.2 * _ramp(edge, 0, 0.3 / count)
    grain = _noise(rng, size, count * 8, count * 8, 4, 0.65)
    dents = _ramp(_noise(rng, size, count * 4, count * 4, 3), 1, 2.2) * s["wear"]
    level = rng.uniform(-1, 1, count * count)[piece] * 0.07
    height = 0.2 + rise * (0.62 + level) + 0.035 * grain * (0.3 + s["wear"]) - 0.15 * dents * rise
    return height, piece, part, 0.3 * grain - 0.4 * dents, 0.75


def _terrazzo(rng, size, s):
    count = s["count"] * 3
    piece, edge = _stones(size, _scatter(rng, count, 0.48))
    # Chips of all sizes: each stone is ground down by another amount, and some are gone.
    ground = rng.uniform(0.02, 0.42, count * count)[piece] / count * (0.5 + s["joint"] * 2)
    edge = edge - ground + 0.02 / count * _noise(rng, size, count * 3, count * 3, 2)
    part = np.clip(edge * size + 0.5, 0, 1)
    cloud = _noise(rng, size, count, count, 4)
    pits = _ramp(_noise(rng, size, count * 5, count * 5, 2), 2, 2.8) * s["wear"]
    return 0.8 + 0.02 * part - 0.4 * pits + 0.004 * cloud, piece, part, 0.25 * cloud - pits, 0.2 + 0.05 * (1 - part)


def _marble(rng, size, s):
    count = s["count"]
    y, x = _grid(size)
    bend = 0.35 / count
    y = y + bend * _noise(rng, size, count, count, 4)
    x = x + bend * _noise(rng, size, count, count, 4)
    thin = 0.05 + 0.5 * s["joint"]
    strong = _look(_noise(rng, size, count, count, 2), y, x)         # veins come and go
    strong = 0.15 + 0.85 * _ramp(strong, *np.percentile(strong, (30, 85)))
    veins = np.exp(-np.abs(_look(_noise(rng, size, count, count, 3), y, x)) / thin) * strong
    fine = np.exp(-np.abs(_look(_noise(rng, size, count * 3, count * 3, 3), y, x)) / thin * 1.6) * strong
    cloud = _look(_noise(rng, size, count, count, 5), y, x)
    veins = np.maximum(veins, 0.5 * fine)
    veins = np.clip(veins / np.percentile(veins, 99.5), 0, 1)        # the strongest is always plain to see
    scratches = _ramp(_noise(rng, size, count * 30, count * 30, 1), 1.5, 3) * s["wear"]
    return (0.8 - 0.03 * veins - 0.05 * scratches, np.zeros((size, size), int), 1 - 0.85 * veins,
            0.35 * cloud, 0.15 + 0.1 * veins + 0.3 * scratches)


def _plaster(rng, size, s):
    count = s["count"]
    broad = _noise(rng, size, count, count, 3)
    y, x = _grid(size)
    bend = 0.25 / count
    strokes = _look(_noise(rng, size, count * 6, count * 2, 3, 0.6),
                    y + bend * _noise(rng, size, count, count, 2), x + bend * _noise(rng, size, count, count, 2))
    sand = _noise(rng, size, count * 40, count * 40, 2, 0.8)
    holes = _ramp(_noise(rng, size, count * 8, count * 8, 3), 1.7, 2.4) * s["wear"]
    height = 0.6 + 0.05 * broad + 0.06 * strokes + 0.02 * sand - 0.35 * holes
    dirt = _ramp(broad + 0.6 * strokes, 0.4, 2.2) * (0.3 + s["wear"])
    return height, np.zeros((size, size), int), 1 - 0.6 * dirt, 0.15 * strokes + 0.12 * sand - holes, 0.85


def _woven(rng, size, s):
    threads = 4 * s["count"]
    y, x = _grid(size)
    wobble = 0.12 * s["wear"] / threads
    y = y + wobble * _noise(rng, size, threads // 2, threads // 2, 2)
    x = x + wobble * _noise(rng, size, threads // 2, threads // 2, 2)
    row, column = np.floor(y * threads).astype(int), np.floor(x * threads).astype(int)
    down, across = y * threads - row - 0.5, x * threads - column - 0.5
    over = (row + column) % 2 == 0                                   # here the thread that runs across lies on top
    wide = 0.5 - 0.3 * s["joint"]

    def thread(span, along):
        """How much of the pixel it covers, its height, and its twist. `along` is 0 on top and 1 at its lowest place."""
        round_ = np.sqrt(np.clip(1 - (span / wide) ** 2, 0, 1))
        twist = np.sin(2 * np.pi * (along + span) * 3) * round_
        return (np.clip((wide - np.abs(span)) / threads * size + 0.5, 0, 1),
                0.4 + 0.5 * round_ * np.cos(0.8 * np.pi * along) + 0.03 * twist, twist)

    span, along = np.where(over, down, across), np.where(over, across, down)
    top, below = thread(span, along), thread(along, 1 - np.abs(span))
    lies_across, seen = np.where(top[0] > 0.5, over, ~over), top[0]
    height, twist = (seen * high + (1 - seen) * low for high, low in zip(top[1:], below[1:]))
    part = np.maximum(top[0], below[0])
    fluff = _noise(rng, size, threads * 4, threads * 4, 2)
    return (0.05 + part * (height - 0.05) + 0.02 * fluff, np.where(lies_across, row % threads, threads + column % threads),
            part, 0.2 * twist + 0.2 * fluff - 0.5 * (1 - seen), 0.9)


STYLES = {"bricks": _bricks, "tiles": _tiles, "planks": _planks, "flagstones": _flagstones, "terrazzo": _terrazzo,
          "marble": _marble, "plaster": _plaster, "woven": _woven}
GAPS = ("bricks", "tiles", "planks", "flagstones", "woven")         # with something matt between the pieces
FLATTER = {"bricks": 0.4, "woven": 0.33}
FINER = {"bricks": 3, "terrazzo": 3, "woven": 4}                     # their pieces are this much smaller than 1 / count


# ---------------------------------------------------------------- putting it together

def _paint(rng, style, count, piece, part, spots, palette, variation):
    """Pieces take the colours by chance, and the last colour fills the joints and veins between them."""
    between = palette[-1]
    if len(palette) == 1:                                           # a darker tone of it, or a lighter one of black
        between = palette[0] * 0.5 if palette[0].max() > 0.3 else 0.65 * palette[0] + 0.35
    own = palette[:-1] if len(palette) > 1 else palette
    pieces = int(piece.max()) + 1 if style != "woven" else 8 * count
    if style == "woven":                                            # by turns: one for threads across, one for those down
        turn = np.arange(pieces // 2)
        chosen = np.concatenate([turn * 2 % (len(own) + len(own) % 2), (turn * 2 + 1) % (len(own) + len(own) % 2)]) % len(own)
    elif pieces == 1:
        chosen = np.zeros(1, int)
    else:                                                           # as many of each colour, in any order
        chosen = rng.permutation(np.arange(pieces) % len(own))
    light = rng.standard_normal(pieces) * 0.16 * variation
    shade = (light[piece] + 0.16 * spots * (0.3 + variation))[..., None].astype(np.float32)
    color = own[chosen].astype(np.float32)[piece]
    if pieces == 1 and len(own) > 1:                                # clouds of the other colours in one slab
        places = np.clip(0.5 + 0.35 * spots, 0, 1) * (len(own) - 1)
        color = np.dstack([np.interp(places, np.arange(len(own)), own[:, i]) for i in range(3)])
    color = color * np.exp(np.minimum(shade, 0)) + (1 - color) * (1 - np.exp(-np.maximum(shade, 0) * 0.7))
    ground = between * np.exp(np.minimum(0.1 * spots, 0))[..., None]
    part = part[..., None]
    return np.clip(color * part + ground * (1 - part), 0, 1)


def make(palette_path, settings, out_dir):
    palette = _colors(palette_path)
    bright, pick = palette @ np.array(LUMA), str(settings.get("joint_color", "last"))
    at = {"first": 0, "darkest": int(bright.argmin()), "lightest": int(bright.argmax())}.get(pick, len(palette) - 1)
    palette = np.concatenate([np.delete(palette, at, axis=0), palette[at:at + 1]])
    s = {"joint": 0.3, "wear": 0.3, "count": 4, **settings}
    s = {**s, "joint": float(s["joint"]), "wear": float(s["wear"]), "count": int(s["count"])}
    style, size = str(s.get("style", "bricks")), int(s.get("size", 1024))
    if style not in STYLES:
        raise ValueError(f"there is no style {style!r}; choose one of {', '.join(STYLES)}")
    smallest = size / s["count"] / FINER.get(style, 1)
    if smallest < 4:
        raise ValueError(f"the {style} would be {smallest:.1f} pixels small; raise size or lower count")
    rng = np.random.default_rng([int(s.get("seed", 1)), list(STYLES).index(style)])
    height, piece, part, spots, matt = STYLES[style](rng, size, s)
    color = _paint(rng, style, s["count"], piece, part, spots, palette, float(s.get("variation", 0.5)))
    height = np.clip(height, 0, 1).astype(np.float64)
    polish = float(s.get("polish", 0))
    shiny = matt * (1 - 0.9 * polish)
    rough = np.clip(shiny + (0.9 - shiny) * (1 - part) * (style in GAPS) + 0.03 * spots, 0.03, 1)
    # Bricks of half the size are half as deep. Without this, their sides would be steeper and the gaps black.
    relief = 4 / s["count"] * FLATTER.get(style, 1)
    normal = _normals(height, float(s.get("depth", 1)) * relief, "wrap")
    if str(s.get("green", "up")) == "down":
        normal = normal * (1, -1, 1)
    return {"color": _save(color, out_dir, "color"), "normal": _save((normal + 1) / 2, out_dir, "normal"),
            "height": _save(height, out_dir, "height"), "roughness": _save(rough, out_dir, "roughness"),
            "occlusion": _save(_hollows(height * min(relief, 2), "wrap"), out_dir, "occlusion")}
