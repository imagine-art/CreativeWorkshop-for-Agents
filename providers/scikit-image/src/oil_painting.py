"""Oil painting: a photo becomes opaque layers of directional brush strokes with raised paint on canvas."""
import math
import struct
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import color, transform

DEFAULTS = {
    "style": "classic",
    "brush": 0.5,
    "detail": 0.5,
    "impasto": 0.5,
    "direction": "follow",
    "light": "top-left",
    "vibrance": 0.6,
    "canvas": "linen",
    "canvas_strength": 0.5,
    "background": "preserve",
    "seed": 0,
}
CHOICES = {
    "style": ("classic", "portrait", "expressive", "palette-knife"),
    "direction": ("follow", "horizontal", "vertical", "diagonal", "cross-diagonal"),
    "light": ("top-left", "top-right", "bottom-left", "bottom-right"),
    "canvas": ("none", "fine", "linen", "coarse"),
    "background": ("preserve", "canvas"),
}
# brush multiplier, length-to-width ratio, curvature, detail threshold multiplier
STYLES = {
    "classic": (1.0, 3.0, 0.55, 1.0),
    "portrait": (0.65, 2.4, 0.35, 0.60),
    "expressive": (1.25, 4.2, 1.25, 1.35),
    "palette-knife": (1.20, 2.2, 0.0, 1.15),
}
# thread spacing across the longer side
CANVASES = {"none": 0, "fine": 300, "linen": 200, "coarse": 125}
LIGHTS = {
    "top-left": (-1.0, -1.0),
    "top-right": (1.0, -1.0),
    "bottom-left": (-1.0, 1.0),
    "bottom-right": (1.0, 1.0),
}
WORK = 1200
F = np.float32


def settings_of(settings):
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    unknown = sorted(set(settings) - set(DEFAULTS), key=str)
    if unknown:
        raise ValueError(f"unknown setting {unknown[0]!r}; available: {', '.join(DEFAULTS)}")
    out = {}
    for name, default in DEFAULTS.items():
        v = settings.get(name, default)
        if name in CHOICES:
            if not isinstance(v, str) or v not in CHOICES[name]:
                raise ValueError(f"{name} must be one of {', '.join(CHOICES[name])}, not {v!r}")
        elif name == "seed":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 9999 or int(v) != v:
                raise ValueError(f"seed must be a whole number between 0 and 9999, not {v!r}")
            v = int(v)
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                raise ValueError(f"{name} must be a number between 0 and 1, not {v!r}")
            v = float(v)
        out[name] = v
    return out


def _blur(x, sigma):
    sigma = max(0.0, float(sigma))
    if sigma == 0:
        return x.copy()
    sig = (sigma, sigma, 0) if x.ndim == 3 else (sigma, sigma)
    return ndimage.gaussian_filter(x, sig, mode="nearest", truncate=2.5)


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sample(src, ys, xs):
    """Bilinear samples at rows ys and columns xs, both 2D arrays or broadcastable pairs."""
    h, w = src.shape[:2]
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    fy = (ys - y0).astype(F)
    fx = (xs - x0).astype(F)
    if src.ndim == 3:
        fy = fy[..., None]
        fx = fx[..., None]
    top = src[y0, x0] * (1 - fx) + src[y0, x1] * fx
    bottom = src[y1, x0] * (1 - fx) + src[y1, x1] * fx
    return (top * (1 - fy) + bottom * fy).astype(F)


class _Noise:
    """Smooth value noise over a whole picture, sampled in strips, so every scale looks alike."""

    def __init__(self, rng, h, w, cells, along=1.0):
        n = max(h, w)
        self.step_x = n / cells * along
        self.step_y = n / cells
        gh = int(math.ceil(h / self.step_y)) + 2
        gw = int(math.ceil(w / self.step_x)) + 2
        self.grid = np.clip(rng.standard_normal((gh, gw)).astype(F) * 0.5, -1.6, 1.6)

    def at(self, y, x):
        gy = np.clip(y / self.step_y, 0, self.grid.shape[0] - 1)
        gx = np.clip(x / self.step_x, 0, self.grid.shape[1] - 1)
        y0 = np.floor(gy).astype(np.int32)
        x0 = np.floor(gx).astype(np.int32)
        y1 = np.minimum(y0 + 1, self.grid.shape[0] - 1)
        x1 = np.minimum(x0 + 1, self.grid.shape[1] - 1)
        fy = gy - y0
        fx = gx - x0
        fy = (fy * fy * (3 - 2 * fy)).astype(F)
        fx = (fx * fx * (3 - 2 * fx)).astype(F)
        g = self.grid
        top = g[y0, x0] * (1 - fx) + g[y0, x1] * fx
        bot = g[y1, x0] * (1 - fx) + g[y1, x1] * fx
        return (top * (1 - fy) + bot * fy).astype(F)


def _extend(rgb, alpha):
    """Give invisible pixels the colour of the nearest visible one; hidden colours never reach the painting."""
    if alpha is None:
        return rgb
    visible = alpha > 0
    if visible.all():
        return rgb
    nearest = ndimage.distance_transform_edt(~visible, return_distances=False, return_indices=True)
    out = rgb[nearest[0], nearest[1]]
    return out


def _down(rgb, alpha, shape):
    h, w = rgb.shape[:2]
    if (h, w) == shape:
        return _extend(np.asarray(rgb, dtype=F), alpha), None if alpha is None else np.asarray(alpha, dtype=F)

    def shrink(a):
        return transform.resize(a, shape, order=1, mode="edge", anti_aliasing=True,
                                preserve_range=True, clip=False).astype(F)

    if alpha is None:
        out = np.empty(shape + (3,), F)
        for c in range(3):
            out[..., c] = shrink(rgb[..., c].astype(F, copy=False))
        return np.clip(out, 0, 1), None
    a = np.asarray(alpha, dtype=F)
    small_a = np.clip(shrink(a), 0, 1)
    out = np.empty(shape + (3,), F)
    for c in range(3):
        weighted = shrink((rgb[..., c] * a).astype(F))
        out[..., c] = np.divide(weighted, small_a, out=np.zeros_like(weighted), where=small_a > 1e-8)
    return np.clip(_extend(out, small_a), 0, 1), small_a


def _saturate(rgb, vibrance):
    """Change chroma without changing hue, limiting the change before any channel clips."""
    if vibrance < 0.5:
        # Fade toward each pixel's luma so saturated colours stay distinct from white.
        grey = (rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=F))[..., None]
        return np.clip(grey + (rgb - grey) * (2.0 * vibrance), 0.0, 1.0).astype(F)
    high = rgb.max(axis=-1, keepdims=True)
    low = rgb.min(axis=-1, keepdims=True)
    span = high - low
    saturation = np.divide(span, high, out=np.zeros_like(span), where=high > 1e-6)
    # Muted colours gain more than colours that are already strong.
    gain = 1.0 + (vibrance - 0.5) * 2.0 * (0.18 + 0.42 * (1.0 - saturation))
    allowed = np.divide(high, span, out=np.ones_like(span) * 100, where=span > 1e-6)
    gain = np.minimum(gain, np.maximum(allowed, 1.0))
    return np.clip(high - (high - rgb) * gain, 0.0, 1.0).astype(F)


def _gradient(a):
    """Derivatives down and across; a single row or column has no change along that axis."""
    h, w = a.shape
    gy = np.gradient(a, axis=0) if h > 1 else np.zeros_like(a)
    gx = np.gradient(a, axis=1) if w > 1 else np.zeros_like(a)
    return gy, gx


def _flow(lab, rng, direction, unit):
    """Stroke angles follow contours; weak areas keep a gently changing hand-painted direction."""
    h, w = lab.shape[:2]
    noise = _Noise(rng, h, w, 5)
    y = np.arange(h, dtype=F)[:, None]
    x = np.arange(w, dtype=F)[None, :]
    if direction != "follow":
        fixed = {"horizontal": 0.0, "vertical": math.pi / 2,
                 "diagonal": -math.pi / 4, "cross-diagonal": math.pi / 4}[direction]
        return np.broadcast_to(F(fixed), (h, w)).copy()
    smooth = _blur(lab, max(0.6, 1.5 * unit))
    xx = np.zeros((h, w), F)
    yy = np.zeros((h, w), F)
    xy = np.zeros((h, w), F)
    for c in range(3):
        gy, gx = _gradient(smooth[..., c])
        xx += gx * gx
        yy += gy * gy
        xy += gx * gy
    spread = max(1.0, 12.0 * unit)
    xx, yy, xy = (_blur(a, spread) for a in (xx, yy, xy))
    # The tangent is perpendicular to the gradient: reverse the double-angle vector.
    energy = xx + yy
    coherence = np.sqrt((xx - yy) ** 2 + 4.0 * xy ** 2)
    strength = energy / (energy + 2.0)
    confidence = coherence / (energy + 1e-6) * strength
    # Normalised tangent double angle.
    dx = -(xx - yy) / (coherence + 1e-6)
    dy = -(2.0 * xy) / (coherence + 1e-6)
    base = -0.45 + 1.1 * noise.at(y, x)
    c2 = confidence * dx + (1.0 - confidence) * np.cos(2.0 * base)
    s2 = confidence * dy + (1.0 - confidence) * np.sin(2.0 * base)
    return (0.5 * np.arctan2(s2, c2)).astype(F)


def _axis(length, spacing):
    """Evenly spaced positions that always include the first and last pixel."""
    if length <= 1:
        return np.zeros(1, F)
    count = int(math.ceil((length - 1) / max(spacing, 1.0))) + 1
    return np.linspace(0, length - 1, count, dtype=F)


def _layer(canvas, height, lab, reference, flow, rng, width, ratio, bend, knife,
           alpha, threshold, variation, opacity, blend=0.0):
    h, w = height.shape
    spacing = max(1.0, width * (0.95 if threshold <= 0 else 1.05))
    ys = _axis(h, spacing)
    xs = _axis(w, spacing)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    dy_step = float(ys[1] - ys[0]) if len(ys) > 1 else 0.0
    dx_step = float(xs[1] - xs[0]) if len(xs) > 1 else 0.0
    jy = rng.uniform(-0.38, 0.38, gy.shape).astype(F) * dy_step
    jx = rng.uniform(-0.38, 0.38, gy.shape).astype(F) * dx_step
    # Keep the outer strokes on the exact borders and the four corner strokes on the corners.
    jy[0, :] = 0
    jy[-1, :] = 0
    jx[:, 0] = 0
    jx[:, -1] = 0
    py = np.clip(gy + jy, 0, h - 1).ravel()
    px = np.clip(gx + jx, 0, w - 1).ravel()
    count = len(py)
    order = rng.permutation(count)
    random = rng.random((count, 6)).astype(F)
    painted = 0

    for i in order:
        cy = float(py[i])
        cx = float(px[i])
        iy = int(round(cy))
        ix = int(round(cx))
        if alpha is not None and alpha[iy, ix] <= 0:
            continue
        r = random[i]
        centre = lab[iy, ix]
        if threshold > 0:
            current = canvas[iy, ix]
            target = reference[iy, ix]
            error = float(np.max(np.abs(current - target)))
            if error < threshold:
                continue
        half_w = max(0.65, width * (0.40 + 0.18 * float(r[0])))
        half_l = max(1.0, width * ratio * (0.40 + 0.18 * float(r[1])))
        angle = float(flow[iy, ix]) + (float(r[2]) - 0.5) * 0.30
        ca = math.cos(angle)
        sa = math.sin(angle)
        curve = bend * (float(r[3]) - 0.5) * 2.0
        extent_x = abs(half_l * ca) + abs(half_w * (1 + abs(curve)) * sa) + 1
        extent_y = abs(half_l * sa) + abs(half_w * (1 + abs(curve)) * ca) + 1
        x0 = max(0, int(math.floor(cx - extent_x)))
        x1 = min(w, int(math.ceil(cx + extent_x)) + 1)
        y0 = max(0, int(math.floor(cy - extent_y)))
        y1 = min(h, int(math.ceil(cy + extent_y)) + 1)
        dx = np.arange(x0, x1, dtype=F)[None, :] - cx
        dy = np.arange(y0, y1, dtype=F)[:, None] - cy
        u = (dx * ca + dy * sa) / half_l
        v = (-dx * sa + dy * ca) / half_w - curve * u * u
        au = np.abs(u)
        av = np.abs(v)
        if knife:
            edge = np.maximum(au, av + 0.12 * u)
            distance = (1.0 - edge) * half_w
        else:
            # A loaded brush leaves a long body and fairly blunt, rounded ends.
            shape = av * av + np.power(au, 4.0)
            distance = (1.0 - shape) * half_w * 0.65
        region = (slice(y0, y1), slice(x0, x1))
        mask = np.clip(distance + 0.5, 0.0, 1.0)
        if not np.any(mask):
            continue

        # Stop the brush where the underlying picture changes to another colour.
        delta = lab[region] - centre
        difference = np.sum(delta * delta, axis=-1)
        mask *= np.clip((45.0 ** 2 - difference) / (45.0 ** 2 - 25.0 ** 2), 0.0, 1.0)

        phase = float(r[4]) * 2.0 * math.pi
        if knife:
            bristle = 0.25 * np.sin(v * 5.0 + phase)
        else:
            bristle = (0.55 * np.sin(v * 6.0 + phase)
                       + 0.25 * np.sin(v * 11.0 + phase * 1.7 + u * 0.8))
        mask *= opacity
        shade = (float(r[5]) - 0.5) * variation
        base = reference[iy, ix]
        # Each stroke is a separate load of paint, with slight changes only along its own length.
        local = reference[region]
        paint = np.broadcast_to(base, local.shape) if blend == 0 else base + blend * (local - base)
        change = shade + bristle * variation * 0.38
        # Keep black dark while allowing highlights on very dark paint to come from the lighting.
        paint = paint + change[..., None] * (0.35 + 0.65 * (1.0 - np.abs(paint * 2.0 - 1.0)))
        m = mask[..., None]
        patch = canvas[region]
        patch += (paint - patch) * m

        rim = np.clip(av, 0.0, 1.0)
        thick = 0.55 + 0.22 * float(r[0]) + 0.20 * rim ** 3 + 0.16 * bristle
        thick *= np.clip((1.0 - au) * 5.0, 0.0, 1.0) * 0.55 + 0.45
        hp = height[region]
        hp += (thick - hp) * mask
        painted += 1
    return painted


def _lighting(height, light, scale):
    gy, gx = _gradient(height)
    lx, ly = LIGHTS[light]
    # Positive where the surface faces the light, which is up-left by default.
    return (-(gx * lx + gy * ly) * scale / math.sqrt(2.0)).astype(F)


def _weave(y, x, h, w, canvas):
    """Height of interlaced horizontal and vertical threads, in about -1 to 1."""
    threads = CANVASES[canvas]
    if not threads:
        return np.zeros(np.broadcast_shapes(y.shape, x.shape), F)
    period = max(h, w) / threads
    # Threads too fine for this picture fade out instead of turning into moire.
    visibility = float(np.clip((period - 1.5) / 2.0, 0.0, 1.0))
    if visibility == 0:
        return np.zeros(np.broadcast_shapes(y.shape, x.shape), F)
    px = (x + 0.5) / period
    py = (y + 0.5) / (period * 1.04)
    warp = np.cos(2.0 * math.pi * px)
    weft = np.cos(2.0 * math.pi * py)
    alternate = np.sin(math.pi * px) * np.sin(math.pi * py)
    return (visibility * (0.38 * warp + 0.38 * weft + 0.32 * alternate)).astype(F)


def draw(rgb, alpha, settings, sixteen=False):
    s = settings_of(settings)
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("the picture has no pixels to paint")
    h, w = rgb.shape[:2]
    if alpha is not None:
        alpha = np.asarray(alpha)
        if alpha.shape != (h, w):
            raise ValueError("the transparency mask does not match the picture")
        if not np.isfinite(alpha).all() or not np.isfinite(rgb).all():
            raise ValueError("the picture contains invalid pixel values")
        if not np.any(alpha > 0):
            raise ValueError("nothing to paint: the picture is fully transparent")
        if np.all(alpha >= 1):
            alpha = None
    elif not np.isfinite(rgb).all():
        raise ValueError("the picture contains invalid pixel values")

    n = max(h, w)
    scale = min(1.0, WORK / n)
    shape = (max(1, round(h * scale)), max(1, round(w * scale)))
    sh, sw = shape
    small, small_a = _down(rgb, alpha, shape)
    if small_a is not None and alpha is not None and not np.any(small_a > 0):
        # A tiny visible part can disappear when a very large picture is reduced for painting.
        chosen = np.asarray(alpha) > 0
        mean = np.asarray(rgb[chosen], dtype=F).mean(axis=0)
        small[:] = np.clip(mean, 0, 1)
        iy, ix = np.unravel_index(int(np.argmax(alpha)), alpha.shape)
        small_a = small_a.copy()
        small_a[min(sh - 1, int((iy + 0.5) * sh / h)), min(sw - 1, int((ix + 0.5) * sw / w))] = 1.0
    visible = small.reshape(-1, 3) if small_a is None else small[small_a > 0]
    flat = bool(len(visible) and np.max(np.ptp(visible, axis=0)) < 1e-5)
    del visible

    rng = np.random.default_rng(2903 + s["seed"])
    unit = max(sh, sw) / WORK
    style_size, ratio, bend, detail_style = STYLES[s["style"]]
    knife = s["style"] == "palette-knife"
    width = 30.0 * style_size * (0.5 + s["brush"]) * unit
    width = max(width, min(2.0, float(max(sh, sw))))

    lab = color.rgb2lab(_blur(small, max(0.0, min(0.8, 1.2 * unit)))).astype(F)
    flow = _flow(lab, rng, s["direction"], unit)
    # An opaque undercoat covers everything, including the exact corners and edges.
    # Near strong boundaries it keeps the original colour, so no halo is left between strokes.
    canvas = small.copy() if flat else _blur(small, max(0.5, width * 0.15))
    if not flat:
        changed = np.max(np.abs(canvas - small), axis=-1)
        keep = _smoothstep(0.06, 0.22, changed)[..., None]
        canvas += (small - canvas) * keep
        del changed, keep
    height = np.full(shape, 0.25, F)
    variation = 0.11 if s["style"] != "portrait" else 0.065
    total = 0

    layers = [
        (1.00, 0.0, 0.96),
        (0.62, 0.0, 0.94),
        (0.42, 0.065 + 0.10 * (1.0 - s["detail"]), 0.95),
        (0.25, 0.11 + 0.16 * (1.0 - s["detail"]), 0.96),
    ]
    for index, (relative, threshold, opacity) in enumerate(layers):
        if index == 3 and s["detail"] <= 0:
            continue
        size = width * relative
        if index >= 2 and size < 1.2:
            continue
        reference = small if flat else _blur(small, min(3.0, max(0.35, size * 0.10)))
        if index >= 2:
            reference = small * 0.65 + reference * 0.35
        threshold = threshold * detail_style
        # Tiny pictures: avoid painting thousands of sub-pixel strokes.
        size = max(size, min(1.5, float(max(sh, sw))))
        total += _layer(canvas, height, lab, reference, flow, rng, size, ratio,
                        bend * (1.5 if s["style"] == "expressive" else 1.0),
                        knife, small_a, threshold, variation * (1.0 if index < 2 else 0.65), opacity, blend=0.0 if index < 2 else 0.25)
        del reference

    canvas = _saturate(np.clip(canvas, 0.0, 1.0), s["vibrance"])
    surface = _blur(height, max(0.45, min(1.2, width * 0.035)))
    relief = _lighting(surface, s["light"], max(1.0, width * 0.10))
    relief = np.tanh(relief * 1.6).astype(F)
    del lab, flow, height, surface

    preserve = alpha is not None and s["background"] == "preserve"
    channels = 4 if preserve else 3
    maximum = 65535 if sixteen else 255
    out = np.empty((h, w, channels), np.uint16 if sixteen else np.uint8)
    rows = max(1, min(h, 200000 // w))
    for start in range(0, h, rows):
        stop = min(h, start + rows)
        y = np.arange(start, stop, dtype=F)[:, None]
        x = np.arange(w, dtype=F)[None, :]
        if shape == (h, w):
            part = canvas[start:stop].copy()
            lit = relief[start:stop]
        else:
            sy = (y + 0.5) * sh / h - 0.5
            sx = (x + 0.5) * sw / w - 0.5
            part = _sample(canvas, sy, sx)
            lit = _sample(relief, sy, sx)
        weave = _weave(y, x, h, w, s["canvas"])
        texture = weave * s["canvas_strength"] * 0.13
        light = lit * s["impasto"] * 0.65
        combined = (light + texture)[..., None]
        part = part * (1.0 + combined) + np.maximum(light, 0.0)[..., None] * 0.12
        a = None if alpha is None else np.asarray(alpha[start:stop], dtype=F)
        if a is not None and not preserve:
            ground = np.asarray((0.91, 0.88, 0.80), dtype=F) + (texture * 0.7)[..., None]
            part = part * a[..., None] + ground * (1.0 - a[..., None])
        encoded = np.rint(np.clip(part, 0.0, 1.0) * maximum).astype(out.dtype)
        if preserve:
            encoded[a <= 0] = 0
            out[start:stop, :, :3] = encoded
            out[start:stop, :, 3] = np.rint(np.clip(a, 0.0, 1.0) * maximum).astype(out.dtype)
        else:
            out[start:stop] = encoded

    notes = []
    if flat:
        notes.append("the picture is a single flat colour, so only brush strokes and surface texture vary")
    if n < 128:
        notes.append(f"the photo is only {w} x {h} pixels, so the brush strokes and canvas are coarse; a larger photo gives finer detail")
    details = {
        "style": s["style"],
        "direction": s["direction"],
        "canvas": s["canvas"],
        "background": "transparent" if preserve else ("canvas" if alpha is not None else "opaque"),
        "bit_depth": 16 if sixteen else 8,
        "seed": s["seed"],
        "strokes": int(total),
    }
    return out, notes, details




PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def read_png16(path):
    """Read the samples of a 16-bit colour or grey-and-alpha PNG, which Pillow reduces to 8 bits.

    Returns None for every other file, which the provider reads as usual.
    """
    with open(path, "rb") as f:
        if f.read(8) != PNG_SIGNATURE:
            return None
        head = f.read(25)
        if len(head) < 25 or head[4:8] != b"IHDR":
            return None
        w, h, bits, kind, compression, filtering, interlace = struct.unpack(">IIBBBBB", head[8:21])
        if bits != 16 or kind not in (2, 4, 6):
            return None
        c = {2: 3, 4: 2, 6: 4}[kind]
        if compression or filtering or interlace not in (0, 1):
            raise ValueError("the 16-bit PNG has an unsupported header")
        from PIL import Image
        with Image.open(path) as im:
            pass                    # apply Pillow's limit on the number of pixels
        compressed = []
        key = None
        ended = False
        while True:
            header = f.read(8)
            if len(header) != 8:
                break
            length, tag = struct.unpack(">I4s", header)
            data = f.read(length)
            crc = f.read(4)
            if len(data) != length or len(crc) != 4:
                raise ValueError("the 16-bit PNG is truncated")
            if tag in (b"IDAT", b"tRNS", b"IEND"):
                if zlib.crc32(tag + data) & 0xFFFFFFFF != struct.unpack(">I", crc)[0]:
                    raise ValueError("the 16-bit PNG is damaged")
            if tag == b"IDAT":
                compressed.append(data)
            elif tag == b"tRNS":
                key = data
            elif tag == b"IEND":
                ended = True
                break
        if not ended:
            raise ValueError("the 16-bit PNG is truncated")

    passes = [(0, 0, 1, 1)] if not interlace else [
        (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
        (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    passes = [(x, y, dx, dy, len(range(x, w, dx)), len(range(y, h, dy))) for x, y, dx, dy in passes]
    passes = [p for p in passes if p[4] and p[5]]
    bpp = 2 * c
    expected = sum(ph * (1 + pw * bpp) for _, _, _, _, pw, ph in passes)
    z = zlib.decompressobj()
    try:
        raw = z.decompress(b"".join(compressed), expected + 1)
    except zlib.error as exc:
        raise ValueError(f"the 16-bit PNG is damaged: {exc}") from exc
    del compressed
    if len(raw) != expected:
        raise ValueError("the 16-bit PNG has missing or extra pixel data")

    out = np.empty((h, w, c), np.uint16)
    offset = 0
    for x, y, dx, dy, pw, ph in passes:
        stride = pw * bpp
        rows = np.frombuffer(raw, np.uint8, ph * (stride + 1), offset).reshape(ph, stride + 1)
        offset += ph * (stride + 1)
        pixels = np.empty((ph, stride), np.uint8)
        prev = bytearray(stride)
        for j in range(ph):
            ft = int(rows[j, 0])
            line = rows[j, 1:]
            if ft == 0:
                cur = bytearray(line.tobytes())
            elif ft == 1:
                cur = bytearray(np.cumsum(line.reshape(pw, bpp), axis=0, dtype=np.uint8).tobytes())
            elif ft == 2:
                above = np.frombuffer(prev, np.uint8)
                cur = bytearray(np.add(line, above, dtype=np.uint8).tobytes())
            elif ft == 3:
                cur = bytearray(line.tobytes())
                for i in range(bpp):
                    cur[i] = (cur[i] + (prev[i] >> 1)) & 255
                for i in range(bpp, stride):
                    cur[i] = (cur[i] + ((cur[i - bpp] + prev[i]) >> 1)) & 255
            elif ft == 4:
                cur = bytearray(line.tobytes())
                for i in range(bpp):
                    cur[i] = (cur[i] + prev[i]) & 255
                for i in range(bpp, stride):
                    a = cur[i - bpp]
                    b = prev[i]
                    d = prev[i - bpp]
                    pa = abs(b - d)
                    pb = abs(a - d)
                    pd = abs(a + b - 2 * d)
                    if pa <= pb and pa <= pd:
                        predictor = a
                    elif pb <= pd:
                        predictor = b
                    else:
                        predictor = d
                    cur[i] = (cur[i] + predictor) & 255
            else:
                raise ValueError(f"the 16-bit PNG has an invalid filter {ft}")
            pixels[j] = np.frombuffer(cur, np.uint8)
            prev = cur
        out[y::dy, x::dx] = pixels.view(">u2").reshape(ph, pw, c)
    rgb = np.repeat(out[..., :1], 3, axis=-1) if c == 2 else out[..., :3]
    alpha = None
    if c in (2, 4):
        alpha = out[..., -1].astype(F) / F(65535)
    elif key is not None:
        values = struct.unpack(">H", key) if c == 2 else struct.unpack(">HHH", key)
        transparent = np.all(out == np.asarray(values, np.uint16), axis=-1)
        alpha = (~transparent).astype(F)
    return rgb.astype(F) / F(65535), alpha


def save(path, arr, icc=None, dpi=None):
    if arr.dtype == np.uint8:
        Image.fromarray(arr).save(path, format="PNG", icc_profile=icc, **({"dpi": dpi} if dpi else {}))
        return
    h, w, c = arr.shape

    def chunk(f, kind, data):
        f.write(struct.pack(">I", len(data)) + kind + data)
        f.write(struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    # Pillow cannot write 16-bit colour PNG, so write the standard PNG chunks here.
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        chunk(f, b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6 if c == 4 else 2, 0, 0, 0))
        if icc:
            chunk(f, b"iCCP", b"ICC Profile\x00\x00" + zlib.compress(icc))
        if dpi:
            chunk(f, b"pHYs", struct.pack(">IIB", round(dpi[0] / 0.0254), round(dpi[1] / 0.0254), 1))
        z = zlib.compressobj(3)
        rows = max(1, min(h, 200000 // w))
        for start in range(0, h, rows):
            block = arr[start:start + rows].astype(">u2").view(np.uint8).reshape(min(rows, h - start), w * c * 2)
            filtered = np.zeros((len(block), w * c * 2 + 1), np.uint8)
            filtered[:, 1:] = block
            data = z.compress(filtered.tobytes())
            if data:
                chunk(f, b"IDAT", data)
        chunk(f, b"IDAT", z.compress(b"") + z.flush())
        chunk(f, b"IEND", b"")
