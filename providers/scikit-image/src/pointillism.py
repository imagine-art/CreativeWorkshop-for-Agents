"""Pointillism: a photo becomes a Seurat-style painting of coloured paint dots and dabs on a canvas.

The dabs sit on a jittered, staggered layout, so no two rows line up like a printing screen. Each dab is a
slightly irregular oval whose size varies from dab to dab, and it carries a soft lighter ridge of thick paint.
The canvas, a warm woven ground by default, shows in the gaps between the dabs. With the divisionist palette
every dab is a pure hue: the local colour is pushed towards a stronger chroma and its hue is turned a little
one way or the other, so neighbouring dabs differ and the eye mixes them, as in Seurat's divisionism. Neutral
areas get small touches of colour. With the photo palette every dab keeps the colour of the photo, with small
changes of tone from dab to dab.
"""
import math
import re

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage import color

SS = 2                  # dabs are drawn this many times larger and then scaled down, for smooth edges
MAX_DABS = 400000       # keeps very large pictures with very small dots within a reasonable time
DEFAULTS = {
    "dot_size": 0,
    "density": 0.5,
    "palette": "divisionist",
    "canvas": "#f2ead8",
}
PALETTES = ("divisionist", "photo")
HEX = re.compile(r"^#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _hex(value, name):
    if not isinstance(value, str) or not HEX.match(value.strip()):
        raise ValueError(f"{name} must be a colour as hex, such as #f2ead8, not {value!r}")
    v = value.strip().lstrip("#").lower()
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    return "#" + v


def hexrgb(value):
    v = value.lstrip("#")
    return np.array([int(v[i:i + 2], 16) for i in (0, 2, 4)], float) / 255


def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low:g} to {high:g}, not {value!r}")
    return float(value)


def settings_of(settings):
    """The settings with defaults filled in, or a ValueError that says what is wrong."""
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    unknown = sorted(set(settings) - set(DEFAULTS), key=str)
    if unknown:
        raise ValueError(f"unknown setting {unknown[0]!r}; available: {', '.join(DEFAULTS)}")
    out = dict(DEFAULTS)
    out.update(settings)
    out["dot_size"] = _number(out["dot_size"], "dot_size", 0, 80)
    out["density"] = _number(out["density"], "density", 0, 1)
    if not isinstance(out["palette"], str) or out["palette"] not in PALETTES:
        raise ValueError(f"palette must be one of {', '.join(PALETTES)}, not {out['palette']!r}")
    out["canvas"] = _hex(out["canvas"], "canvas")
    return out


def dot_diameter(H, W, dot_size):
    """The typical dab diameter in pixels: the chosen size, or about 1/110 of the longer side."""
    if dot_size > 0:
        return max(float(dot_size), 1.5)
    return max(2.5, max(H, W) / 110)


def _extend(rgb, alpha):
    """Continue the visible colours under fully transparent pixels, so hidden colours do not reach the dabs."""
    if alpha is None:
        return rgb
    visible = alpha > 0
    if visible.all() or not visible.any():
        return rgb
    nearest = ndimage.distance_transform_edt(~visible, return_distances=False, return_indices=True)
    return rgb[nearest[0], nearest[1]]


def _canvas(H, W, col, rng):
    """A woven canvas ground with a light grain."""
    base = np.ones((H, W, 3)) * col
    grain = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 0.6)
    weave = (np.sin(np.arange(W) * np.pi / 1.5)[None, :] + np.sin(np.arange(H) * np.pi / 1.5)[:, None]) * 0.5
    texture = (grain * 0.6 + weave * 0.5) * 0.03
    return np.clip(base + texture[..., None], 0, 1)


def _dab(cx, cy, rx, ry, angle, rng, n=20):
    """An irregular oval dab, as a list of points."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    wobble = 1 + rng.normal(0, 0.06, n)
    wobble = 0.5 * wobble + 0.25 * np.roll(wobble, 1) + 0.25 * np.roll(wobble, -1)
    x, y = rx * np.cos(t) * wobble, ry * np.sin(t) * wobble
    c, s = math.cos(angle), math.sin(angle)
    return list(zip(cx + x * c - y * s, cy + x * s + y * c))


def divisionist(c, rng):
    """A pure-hue dab colour for the local colour c (0..1 RGB)."""
    lab = color.rgb2lab(np.clip(c, 0, 1).reshape(1, 1, 3))[0, 0]
    L, a, b = lab
    chroma = math.hypot(a, b)
    hue = math.atan2(b, a)
    if chroma < 6:          # neutrals: small touches of colour, as Seurat dotted greys with colour
        hue2 = rng.uniform(-math.pi, math.pi)
        chroma2 = chroma + 7 * rng.random()
    else:
        hue2 = hue + rng.choice([-0.35, -0.18, 0.0, 0.0, 0.18, 0.35])
        chroma2 = chroma * 1.55 + 5
    lab2 = np.array([np.clip(L + rng.normal(0, 2.5), 0, 100), chroma2 * math.cos(hue2), chroma2 * math.sin(hue2)])
    return np.clip(color.lab2rgb(lab2.reshape(1, 1, 3))[0, 0], 0, 1)


def _layout(H, W, spacing, rng):
    """Dab centres on a staggered grid, each moved at random, reaching past every border and corner."""
    pts = []
    rows = int(H / (spacing * 0.88)) + 3
    cols = int(W / spacing) + 3
    for j in range(-1, rows):
        for i in range(-1, cols):
            x = (i + 0.5 * (j % 2)) * spacing + rng.uniform(-0.42, 0.42) * spacing
            y = j * spacing * 0.88 + rng.uniform(-0.42, 0.42) * spacing
            pts.append((x, y))
    rng.shuffle(pts)        # later dabs overlap earlier ones in no fixed order, like paint laid by hand
    return pts


def paint(rgb, alpha, settings):
    """Paint the picture. Returns the 8-bit RGB painting, notes and details."""
    s = settings_of(settings)
    rgb = np.clip(np.asarray(rgb, float), 0, 1)
    H, W = rgb.shape[:2]
    if alpha is not None:
        alpha = np.clip(np.asarray(alpha, float), 0, 1)
        if not (alpha > 0).any():
            raise ValueError("the picture is fully transparent, so there is nothing to paint")
    rgb = _extend(rgb, alpha)
    notes = []
    d = dot_diameter(H, W, s["dot_size"])
    spacing = d * (1.05 - 0.35 * s["density"])
    estimate = (H / (spacing * 0.88) + 3) * (W / spacing + 3)
    if estimate > MAX_DABS:
        spacing *= math.sqrt(estimate / MAX_DABS)
        d *= math.sqrt(estimate / MAX_DABS)
        notes.append("the dots would be too many for this picture, so they were made larger")
    ss = SS if max(H, W) * SS <= 9000 else 1
    bh, bw = H * ss, W * ss
    if ss > 1:
        big = np.asarray(Image.fromarray((rgb * 255).round().astype(np.uint8)).resize((bw, bh), Image.BICUBIC))
        big = big.astype(float) / 255
        cover = None if alpha is None else np.asarray(
            Image.fromarray((alpha * 255).round().astype(np.uint8)).resize((bw, bh), Image.BILINEAR)).astype(float) / 255
    else:
        big, cover = rgb, alpha
    rng = np.random.default_rng(11)
    ground = _canvas(bh, bw, hexrgb(s["canvas"]), rng)
    img = Image.fromarray((ground * 255).round().astype(np.uint8)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    count = 0
    for x, y in _layout(bh, bw, spacing * ss, rng):
        ix = int(np.clip(round(x), 0, bw - 1))
        iy = int(np.clip(round(y), 0, bh - 1))
        a = 1.0 if cover is None else float(cover[iy, ix])
        if a <= 0:
            continue
        c = big[iy, ix]
        size = d * ss * rng.uniform(0.7, 1.3)
        rx = size / 2
        ry = rx * rng.uniform(0.72, 0.98)
        angle = rng.uniform(0, np.pi)
        if s["palette"] == "divisionist":
            pc = divisionist(c, rng)
        else:
            pc = np.clip(c * (0.95 + 0.1 * rng.random()) + rng.normal(0, 0.012, 3), 0, 1)
        fill = tuple(int(v) for v in np.clip(pc * 255, 0, 255)) + (int(round(255 * a)),)
        draw.polygon(_dab(x, y, rx, ry, angle, rng), fill=fill)
        ridge = tuple(int(v) for v in np.clip(pc * 255 + (255 - pc * 255) * 0.18, 0, 255)) + (int(round(110 * a)),)
        draw.polygon(_dab(x - rx * 0.15, y - ry * 0.18, rx * 0.55, ry * 0.45, angle, rng, 12), fill=ridge)
        count += 1
    out = img.convert("RGB")
    if ss > 1:
        out = out.resize((W, H), Image.LANCZOS)
    result = np.asarray(out).copy()
    if count == 0:
        notes.append("no dab landed on the visible part of the picture, so only the canvas is shown")
    details = {
        "dot_size": round(float(d), 2),
        "density": s["density"],
        "palette": s["palette"],
        "canvas": s["canvas"],
        "dabs": int(count),
    }
    return result, notes, details
