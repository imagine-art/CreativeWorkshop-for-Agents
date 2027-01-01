"""Linocut and woodcut block prints: a photo becomes bold flat ink, with the mid tones carved as
gouge strokes that follow the shapes of the picture and short chisel marks left in the cut-away paper.

The strokes are traced along the direction of the picture's edges, found with the structure tensor, so
they bend around faces, fur and folds like cuts made with a gouge. Several ink colours are printed as a
reduction print: the lightest ink goes down first over everything that is not bare paper, then darker
inks are printed over the darker tones. Besides the print, the tool writes a mirrored block template,
ready to trace onto the block and carve, and one separated layer per ink colour.
"""
import io
import math
import re
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage import color, restoration, transform

WORK = 1300             # the longer side, in pixels, on which the tones and strokes are worked out
SS = 2                  # strokes are drawn this many times larger and then scaled down, for smooth edges
DEFAULTS = {
    "style": "linocut",
    "inks": "",
    "colors": 1,
    "paper": "#f2ead8",
    "density": 0.5,
    "detail": 0.5,
    "texture": 0.6,
}
STYLES = ("linocut", "woodcut")
DEFAULT_INKS = {1: ("#1b1a17",), 2: ("#b8352a", "#1b1a17"), 3: ("#e0a33a", "#c4452d", "#1f1c1a")}
HEX = re.compile(r"^#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _hex(value, name):
    if not isinstance(value, str) or not HEX.match(value.strip()):
        raise ValueError(f"{name} must be a colour as hex, such as #1b1a17, not {value!r}")
    v = value.strip().lstrip("#").lower()
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    return "#" + v


def hexrgb(value):
    v = value.lstrip("#")
    return np.array([int(v[i:i + 2], 16) for i in (0, 2, 4)], float) / 255


def settings_of(settings):
    """The settings with defaults filled in, or a ValueError that says what is wrong."""
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    unknown = sorted(set(settings) - set(DEFAULTS), key=str)
    if unknown:
        raise ValueError(f"unknown setting {unknown[0]!r}; available: {', '.join(DEFAULTS)}")
    out = dict(DEFAULTS)
    out.update(settings)
    if not isinstance(out["style"], str) or out["style"] not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {out['style']!r}")
    colors = out["colors"]
    if isinstance(colors, bool) or not isinstance(colors, (int, float)) or int(colors) != colors or not 1 <= colors <= 3:
        raise ValueError(f"colors must be a whole number from 1 to 3, not {colors!r}")
    out["colors"] = int(colors)
    inks = out["inks"]
    if inks is None:
        inks = ""
    if not isinstance(inks, str):
        raise ValueError(f"inks must be text with ink colours as hex, separated by commas, not {inks!r}")
    if inks.strip():
        parts = [p for p in (p.strip() for p in inks.split(",")) if p]
        if not 1 <= len(parts) <= 3:
            raise ValueError(f"inks takes one to three colours, not {len(parts)}")
        chosen = tuple(_hex(p, "inks") for p in parts)
    else:
        chosen = DEFAULT_INKS[out["colors"]]
    out["inks"] = chosen
    out["colors"] = len(chosen)
    out["paper"] = _hex(out["paper"], "paper")
    for name in ("density", "detail", "texture"):
        v = out[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError(f"{name} must be a number from 0 to 1, not {v!r}")
        out[name] = float(v)
    return out


def _extend(rgb, alpha):
    """Continue the visible colours under fully transparent pixels, so hidden colours do not reach the print."""
    if alpha is None:
        return rgb
    visible = alpha > 0
    if visible.all() or not visible.any():
        return rgb
    nearest = ndimage.distance_transform_edt(~visible, return_distances=False, return_indices=True)
    return rgb[nearest[0], nearest[1]]


def _prepare(rgb, alpha, detail):
    H, W = rgb.shape[:2]
    rgb = _extend(np.clip(np.asarray(rgb, float), 0, 1), alpha)
    scale = min(1.0, WORK / max(H, W))
    h, w = max(1, round(H * scale)), max(1, round(W * scale))
    small = transform.resize(rgb, (h, w, 3), anti_aliasing=True) if scale < 1 else rgb.copy()
    if min(h, w) >= 3:
        small = restoration.denoise_bilateral(small, sigma_color=0.05 + 0.07 * (1 - detail),
                                              sigma_spatial=max(1.5, (2 + 4 * (1 - detail)) * max(h, w) / 1000),
                                              channel_axis=-1)
    L = color.rgb2lab(np.clip(small, 0, 1))[..., 0] / 100
    lo, hi = np.percentile(L, (1, 99))
    if hi - lo > 0.05:
        L = np.clip((L - lo) / (hi - lo), 0, 1)
    L = np.clip((L - 0.5) * 1.12 + 0.5, 0, 1)
    a = None
    if alpha is not None:
        a = transform.resize(np.asarray(alpha, float), (h, w), anti_aliasing=True) if scale < 1 else np.asarray(alpha, float)
    return small, L, a


def _orientation(L):
    """The direction along the edges at every pixel, from the structure tensor, smoothed so it turns gently."""
    h, w = L.shape
    if min(h, w) < 3:
        return np.zeros((h, w))
    Ls = ndimage.gaussian_filter(L, 1.5)
    gy, gx = np.gradient(Ls)
    st = max(3.0, 5.0 * max(h, w) / 1000)
    Jxx = ndimage.gaussian_filter(gx * gx, st)
    Jxy = ndimage.gaussian_filter(gx * gy, st)
    Jyy = ndimage.gaussian_filter(gy * gy, st)
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-9)
    c = ndimage.gaussian_filter(coh * np.cos(2 * theta), st * 1.4)
    s = ndimage.gaussian_filter(coh * np.sin(2 * theta), st * 1.4)
    return 0.5 * np.arctan2(s, c)


def _sample(a, x, y):
    return ndimage.map_coordinates(a, [np.atleast_1d(y), np.atleast_1d(x)], order=1, mode="nearest")


def _trace(theta, x0, y0, step, max_steps, stop):
    h, w = theta.shape
    halves = []
    for direction in (1, -1):
        x, y = x0, y0
        px = py = None
        out = []
        for _ in range(max_steps):
            th = _sample(theta, x, y)[0]
            dx, dy = math.cos(th), math.sin(th)
            if px is None:
                dx, dy = dx * direction, dy * direction
            elif dx * px + dy * py < 0:
                dx, dy = -dx, -dy
            x, y = x + dx * step, y + dy * step
            px, py = dx, dy
            if not (0 <= x <= w - 1 and 0 <= y <= h - 1) or stop(x, y):
                break
            out.append((x, y))
        halves.append(out)
    return halves[1][::-1] + [(x0, y0)] + halves[0]


def _strokes(theta, seeds_mask, stop_mask, spacing, width_map, half_length, rng, min_gap, short_ok=False):
    """Tapered strokes that follow the orientation, kept apart by min_gap. Polygons in working pixels."""
    h, w = theta.shape
    occupied = np.zeros((h, w), bool)
    polys = []
    seeds = [(x + rng.uniform(-0.3, 0.3) * spacing, y + rng.uniform(-0.3, 0.3) * spacing)
             for y in np.arange(spacing * 0.5, h, spacing) for x in np.arange(spacing * 0.5, w, spacing)]
    rng.shuffle(seeds)
    step = max(1.0, spacing / 5)
    for x0, y0 in seeds:
        if not (0 <= x0 < w and 0 <= y0 < h):
            continue
        ix, iy = int(x0), int(y0)
        if not seeds_mask[iy, ix] or occupied[iy, ix]:
            continue

        def stop(x, y, w=w, h=h):
            jx = min(max(int(round(x)), 0), w - 1)
            jy = min(max(int(round(y)), 0), h - 1)
            return (not stop_mask[jy, jx]) or occupied[jy, jx]

        pts = _trace(theta, x0, y0, step, max(1, int(half_length / step)), stop)
        if len(pts) < (3 if short_ok else max(4, int(spacing * 1.2 / step))):
            continue
        P = np.array(pts, float)
        n = len(P)
        taper = np.sin(np.pi * np.linspace(0, 1, n)) ** 0.5
        tang = np.gradient(P, axis=0)
        tl = np.hypot(tang[:, 0], tang[:, 1]) + 1e-9
        nx, ny = -tang[:, 1] / tl, tang[:, 0] / tl
        hw = 0.5 * _sample(width_map, P[:, 0], P[:, 1]) * taper
        left = np.stack([P[:, 0] + nx * hw, P[:, 1] + ny * hw], 1)
        right = np.stack([P[:, 0] - nx * hw, P[:, 1] - ny * hw], 1)
        polys.append(np.concatenate([left, right[::-1]]))
        line = np.zeros((h, w), bool)
        line[np.clip(P[:, 1].round().astype(int), 0, h - 1), np.clip(P[:, 0].round().astype(int), 0, w - 1)] = True
        occupied |= ndimage.distance_transform_edt(~line) < min_gap
    return polys


def _paint(polys, shape, scale_x, scale_y):
    h, w = shape
    canvas = Image.new("L", (max(1, w * SS), max(1, h * SS)), 0)
    pen = ImageDraw.Draw(canvas)
    for poly in polys:
        pen.polygon([(x * SS * scale_x, y * SS * scale_y) for x, y in poly], fill=255)
    return np.asarray(canvas, float) / 255


def _value_noise(shape, cell, rng):
    h, w = shape
    gh, gw = int(h / cell) + 3, int(w / cell) + 3
    z = ndimage.zoom(rng.random((gh, gw)), (cell, cell), order=3, mode="nearest")
    z = z[:h, :w]
    if z.shape != (h, w):
        z = np.pad(z, ((0, h - z.shape[0]), (0, w - z.shape[1])), mode="edge")
    return z


def _up(a, size):
    """A working-size map at another size, smoothly."""
    W, H = size
    return np.asarray(Image.fromarray(np.asarray(a, np.float32), mode="F").resize((W, H), Image.BICUBIC))


def _carve(L, alpha_small, s, rng):
    """Where the block keeps its ink, at working size times SS: solid darks, mid tones cut by gouge strokes."""
    h, w = L.shape
    unit = max(h, w) / 1000
    detail, density = s["detail"], s["density"]
    theta = _orientation(L)
    spacing = max(2.5, (7.0 + 9.0 * (1 - density)) * unit)
    dark_t = 0.20 + 0.06 * (1 - detail)
    light_t = 0.80 - 0.06 * (1 - detail)
    paper_area = L >= light_t
    mid = (L >= dark_t) & ~paper_area
    rel = np.clip((L - dark_t) / (light_t - dark_t), 0, 1)
    width_map = spacing * (0.16 + 0.62 * rel ** 1.1)
    stop_mask = (L > dark_t - 0.07) & (L < light_t + 0.08)
    gouges = _strokes(theta, mid, stop_mask, spacing, width_map, spacing * (5 + 5 * detail), rng, spacing * 0.78)
    chisel_w = np.full_like(L, spacing * 0.20)
    chisel = _strokes(theta, paper_area & (L < 0.97), paper_area, spacing * 1.9, chisel_w, spacing * 1.6, rng,
                      spacing * 1.6, short_ok=True)
    size = (w * SS, h * SS)
    ink = np.clip(_up((~paper_area).astype(float), size), 0, 1)
    ink = ink * (1 - _paint(gouges, (h, w), 1, 1))
    ink = np.maximum(ink, _paint(chisel, (h, w), 1, 1) * 0.9)
    if alpha_small is not None:
        ink = ink * np.clip(_up(alpha_small, size), 0, 1)      # transparent parts are cut away
    return ink, len(gouges), len(chisel), (dark_t, light_t)


def _ink_texture(ink, unit, rng, amount):
    """Uneven ink pickup: mottling, small specks of paper, and slightly rough edges."""
    if amount <= 0:
        return ink
    H, W = ink.shape
    field = 0.65 * _value_noise((H, W), max(3.0, 9 * unit), rng) + 0.35 * _value_noise((H, W), max(1.5, 2.5 * unit), rng)
    field = (field - field.min()) / (np.ptp(field) + 1e-9)
    rough = ndimage.gaussian_filter(rng.normal(size=(H, W)), max(0.6, 0.8 * unit))
    rough /= np.abs(rough).max() + 1e-9
    soft = ndimage.gaussian_filter(ink, max(0.6, 0.7 * unit))
    cov = ink + rough * (4 * soft * (1 - soft)) * 0.9 * amount
    out = np.clip((cov - 0.5) * 6 + 0.5, 0, 1)
    patchy = np.clip((0.42 - field) / 0.42, 0, 1) ** 1.5
    out = out * (1 - amount * 0.38 * patchy)
    holes = rng.random((H, W)) > 1 - 0.012 * amount
    if unit >= 1.5:
        holes = ndimage.binary_dilation(holes)
    out = np.where(holes & (ink > 0.5), out * (1 - 0.75 * amount), out)
    return np.clip(out, 0, 1)


def _wood_grain(shape, unit, rng):
    """Long, slightly wavy grain lines running along the plank."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    period = max(5.0, 11 * unit)
    warp = (_value_noise((H, W), max(20.0, 90 * unit), rng) - 0.5) * period * 3.0
    wobble = np.sin(xx / (max(W, 1) * 0.23) * 2 * np.pi + rng.uniform(0, 6)) * period * 0.35
    tri = np.abs((yy + warp + wobble) / period - np.round((yy + warp + wobble) / period)) * 2
    width = 0.12 + 0.14 * _value_noise((H, W), max(10.0, 40 * unit), rng)
    lines = np.clip((width - tri) / 0.06, 0, 1)
    fade = np.clip((_value_noise((H, W), max(15.0, 60 * unit), rng) - 0.25) * 2.2, 0, 1)
    return lines * fade


def _paper(shape, unit, rng, paper_rgb, amount):
    H, W = shape
    fibre = ndimage.gaussian_filter(rng.normal(size=(H, W)), (max(0.5, 0.6 * unit), max(1.0, 2.5 * unit)))
    fibre /= np.abs(fibre).max() + 1e-9
    cloud = _value_noise((H, W), max(20.0, 120 * unit), rng) - 0.5
    shade = 1 + amount * (0.05 * fibre + 0.07 * cloud)
    return np.clip(paper_rgb[None, None, :] * shade[..., None], 0, 1)


def _bands(L, n, light_t):
    """Tone limits between the inks, darkest first; empty for one ink."""
    if n == 1:
        return []
    inside = L[L < light_t]
    if inside.size == 0:
        inside = L.ravel()
    return [float(v) for v in np.quantile(inside, np.linspace(0, 1, n + 1)[1:-1])]


def _zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return buf.getvalue()


def _png(arr, icc=None, dpi=None):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG", icc_profile=icc, **({"dpi": dpi} if dpi else {}))
    return buf.getvalue()


def draw(rgb, alpha, settings, icc=None, dpi=None):
    """Returns (print RGB uint8, block template uint8 RGB, zip bytes of the layers, notes, details)."""
    s = settings_of(settings)
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("the picture has no pixels to turn into a block print")
    H, W = rgb.shape[:2]
    if not np.isfinite(rgb).all():
        raise ValueError("the picture contains invalid pixel values")
    if alpha is not None:
        alpha = np.asarray(alpha, float)
        if alpha.shape != (H, W):
            raise ValueError("the transparency mask does not match the picture")
        if not np.any(alpha > 0):
            raise ValueError("nothing to print: the picture is fully transparent")
        if np.all(alpha >= 1):
            alpha = None
    notes = []
    visible = np.clip(rgb, 0, 1) if alpha is None else np.clip(rgb, 0, 1)[np.asarray(alpha) > 0]
    flat = bool(np.ptp(visible.reshape(-1, 3), axis=0).max() < 0.02)      # checked before smoothing, which bends borders
    small, L, a_small = _prepare(rgb, alpha, s["detail"])
    if flat:
        level = float(color.rgb2lab(np.asarray(visible, float).reshape(1, -1, 3))[..., 0].mean() / 100)
        L = np.full_like(L, 0.1 if level < 0.55 else 0.95)
    rng = np.random.default_rng(7)
    ink_small, gouges, chisels, (dark_t, light_t) = _carve(L, a_small, s, rng)
    ink = np.clip(_up(ink_small, (W, H)), 0, 1)
    unit = max(H, W) / 1000
    if s["style"] == "woodcut":
        grain = _wood_grain((H, W), unit, np.random.default_rng(5))
        ink = ink * (1 - 0.9 * grain * (ink > 0.3))
        if alpha is not None:
            ink = ink * np.clip(alpha, 0, 1)
    block = ink.copy()                                  # what the block prints, before the ink texture
    ink_t = _ink_texture(ink, unit, np.random.default_rng(11), s["texture"])
    if alpha is not None:
        ink_t = ink_t * np.clip(alpha, 0, 1)
    inks = [hexrgb(c) for c in s["inks"]]
    n = len(inks)
    tone = _up(L, (W, H))
    cuts = _bands(L, n, light_t)
    sheet = _paper((H, W), unit, np.random.default_rng(3), hexrgb(s["paper"]), 0.4 + 0.6 * s["texture"])
    out = sheet.copy()
    layers = []
    edges = [-1.0] + cuts + [2.0]
    for k in range(n):
        if n == 1:
            cov = ink_t
        else:
            # ink k, counted from the lightest, prints where the tone is darker than the top of its band
            darker = tone < edges[n - k]
            cov = np.where(darker | (block > 0.35) & (tone >= light_t), ink_t, 0.0)
            if k == 0:
                cov = ink_t
        out = out * (1 - cov[..., None]) + inks[k][None, None, :] * cov[..., None]
        layers.append(cov)
    result = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)

    # the mirrored block: black where the block stays raised and prints, white where it is carved away
    raised = block[:, ::-1] > 0.5
    template = np.where(raised[..., None], np.array([25, 25, 25]), np.array([255, 255, 255])).astype(np.uint8)
    files = []
    for k, cov in enumerate(layers):
        layer = np.full((H, W, 3), 255.0)
        layer = layer * (1 - cov[..., None]) + inks[k][None, None, :] * 255 * cov[..., None]
        files.append((f"layer-{k + 1}-{s['inks'][k].lstrip('#')}.png", _png(layer.round().astype(np.uint8), dpi=dpi)))
    archive = _zip(files)
    if flat:
        notes.append("the picture is one flat tone, so the print has no carved strokes")
    details = {
        "style": s["style"],
        "inks": list(s["inks"]),
        "paper": s["paper"],
        "gouge_strokes": int(gouges),
        "chisel_marks": int(chisels),
        "ink": round(float((block > 0.5).mean()), 4),
        "layers": [name for name, _ in files],
    }
    return result, template, archive, notes, details
