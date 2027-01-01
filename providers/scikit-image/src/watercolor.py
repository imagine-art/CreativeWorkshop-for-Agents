"""Watercolor: a photo becomes translucent colour washes on paper, with pigment gathered at the edges.

The washes are simplified in CIELAB without crossing strong colour boundaries, so neighbouring colours
do not mix into grey. Paper grain changes the density of the pigment itself, and white stays white.
"""
import math
import struct
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import color, transform

DEFAULTS = {
    "style": "classic",
    "wash": 0.5,
    "edges": 0.5,
    "vibrance": 0.5,
    "paper": "cold-press",
    "background": "preserve",
    "border": "full",
    "seed": 0,
}
CHOICES = {
    "style": ("classic", "wet", "detailed"),
    "paper": ("none", "smooth", "cold-press", "rough", "warm"),
    "background": ("preserve", "paper"),
    "border": ("full", "faded"),
}
# wash radius in pixels at a longer side of 1200, edge strength, wet displacement, retained detail
STYLES = {
    "classic": (6.0, 1.0, 2.2, 0.08),
    "wet": (8.5, 0.75, 5.0, 0.02),
    "detailed": (2.8, 1.0, 0.7, 0.42),
}
# pigment granulation, bare paper variation, warm tint
PAPERS = {
    "none": (0.0, 0.0, (1.0, 1.0, 1.0)),
    "smooth": (0.15, 0.010, (1.0, 1.0, 1.0)),
    "cold-press": (0.34, 0.022, (1.0, 1.0, 1.0)),
    "rough": (0.48, 0.030, (1.0, 1.0, 1.0)),
    "warm": (0.34, 0.022, (0.992, 0.965, 0.895)),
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
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                    or int(v) != v or not 0 <= v <= 9999:
                raise ValueError(f"seed must be a whole number between 0 and 9999, not {v!r}")
            v = int(v)
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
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


def _washes(lab, radius):
    """Average within the most even neighbouring patch, which keeps colour boundaries apart."""
    if radius < 0.8:
        return _blur(lab, max(0.0, radius * 0.5))
    h, w = lab.shape[:2]
    pre = _blur(lab, max(0.55, radius * 0.28))
    square = _blur(np.sum(lab * lab, axis=-1), max(0.55, radius * 0.28))
    acc = np.zeros_like(lab)
    den = np.zeros((h, w), F)
    yy = np.arange(h)
    xx = np.arange(w)
    for k in range(8):
        angle = 2 * math.pi * k / 8
        mean = np.zeros_like(lab)
        second = np.zeros((h, w), F)
        samples = 0
        for dist, da in ((0.45, -0.4), (0.45, 0.4), (1.0, -0.4), (1.0, 0.4), (1.0, 0.0)):
            dy = int(round(dist * radius * math.sin(angle + da)))
            dx = int(round(dist * radius * math.cos(angle + da)))
            index = np.ix_(np.clip(yy + dy, 0, h - 1), np.clip(xx + dx, 0, w - 1))
            mean += pre[index]
            second += square[index]
            samples += 1
        mean /= samples
        variance = np.maximum(second / samples - np.sum(mean * mean, axis=-1), 0)
        diff = np.sum((mean - lab) ** 2, axis=-1)
        weight = 1.0 / (1.0 + (variance / 60.0 + diff / 300.0) ** 2) + 1e-8
        weight = weight.astype(F)
        acc += mean * weight[..., None]
        den += weight
    return (acc / den[..., None]).astype(F)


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


def _density(rgb, k):
    """More or less of the same pigment: white remains white and the hue of the wash stays."""
    return np.power(np.clip(rgb, 0.0, 1.0), np.clip(k, 0.55, 2.2)[..., None], dtype=F)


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

    radius, edge_style, wet, retain = STYLES[s["style"]]
    gran, bare, tint = PAPERS[s["paper"]]
    paper = np.asarray(tint, dtype=F)
    rng = np.random.default_rng(1701 + s["seed"])
    broad = _Noise(rng, h, w, 9, 1.3)
    medium = _Noise(rng, h, w, 32, 1.2)
    flow_y = _Noise(rng, h, w, 40)
    flow_x = _Noise(rng, h, w, 40)
    n = max(h, w)
    coarse_cells = min(n, 140 if s["paper"] == "rough" else 200)
    fine_cells = min(n, 650)
    coarse = _Noise(rng, h, w, coarse_cells, 1.15)
    fine = _Noise(rng, h, w, fine_cells)
    border_noise = _Noise(rng, h, w, 22)

    scale = min(1.0, WORK / n)
    shape = (max(1, round(h * scale)), max(1, round(w * scale)))
    sh, sw = shape
    small, small_a = _down(rgb, alpha, shape)

    visible = None if small_a is None else small_a > 0
    sample = small.reshape(-1, 3) if visible is None else small[visible]
    flat = bool(len(sample) and np.max(np.ptp(sample, axis=0)) < 1e-5)
    del sample

    unit = max(sh, sw) / WORK
    size = (0.35 + 1.3 * s["wash"]) * radius * unit
    lab = color.rgb2lab(small).astype(F)
    if flat:
        washed = lab.copy()
    else:
        washed = _washes(lab, size)
        if s["style"] in ("classic", "wet"):
            washed = _washes(washed, max(0.8, size * (0.65 if s["style"] == "wet" else 0.5)))
        washed = (1.0 - retain) * washed + retain * lab
    del lab

    # A little sideways drift, like pigment moving through wet paper.
    drift = wet * (0.35 + 1.3 * s["wash"]) * unit
    if drift > 0 and not flat:
        y = (np.arange(sh, dtype=F)[:, None] + 0.5) * h / sh - 0.5
        x = (np.arange(sw, dtype=F)[None, :] + 0.5) * w / sw - 0.5
        yy, xx = np.broadcast_arrays(y, x)
        fy = flow_y.at(yy, xx)
        fx = flow_x.at(yy, xx)
        moved = _sample(washed, np.arange(sh, dtype=F)[:, None] + fy * drift,
                        np.arange(sw, dtype=F)[None, :] + fx * drift)
        # Keep the main boundaries crisp: large colour changes drift less.
        change = np.sqrt(np.sum((moved - washed) ** 2, axis=-1))
        mix = (1.0 / (1.0 + (change / 30.0) ** 2))[..., None]
        washed = washed + mix * (moved - washed)
        del moved, change, mix, yy, xx, fy, fx

    # Pigment gathers where a wash dries. Use every colour channel, including equally light colours.
    if flat:
        rim = np.zeros((sh, sw), F)
    else:
        e = max(0.65, 1.1 * unit * (0.7 + 0.6 * s["wash"]))
        inner = _blur(washed, e * 0.65)
        outer = _blur(washed, e * 3.0)
        difference = np.sqrt(np.sum((inner - outer) ** 2, axis=-1))
        rim = _smoothstep(1.5, 24.0, difference).astype(F)
        del inner, outer, difference
    if small_a is not None:
        ea = max(0.7, 1.3 * unit)
        rim = np.maximum(rim, np.clip(np.abs(_blur(small_a, ea * 0.6) - _blur(small_a, ea * 3)) * 3, 0, 1))

    base = np.clip(color.lab2rgb(washed), 0, 1).astype(F)
    del washed
    base = _saturate(base, s["vibrance"])

    # Leave bright, nearly white areas as clean paper and open very deep shadows a little.
    low = base.min(axis=-1)
    highlight = _smoothstep(0.90, 0.995, low)[..., None]
    base += highlight * (1.0 - base) * 0.65
    base = base + F(0.035) * np.power(1.0 - base, 6)
    base = np.clip(base, 0, 1).astype(F)
    del low, highlight

    edge = s["edges"] * edge_style * 0.60
    base = _density(base, 1.0 + edge * rim)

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
            part = base[start:stop].copy()
        else:
            part = _sample(base, (y + 0.5) * sh / h - 0.5, (x + 0.5) * sw / w - 0.5)

        cloud = 0.65 * broad.at(y, x) + 0.35 * medium.at(y, x)
        tooth = 0.60 * coarse.at(y, x) + 0.40 * fine.at(y, x)
        # Soft overlapping layers of wash, bounded by gently irregular dried edges.
        layer = _smoothstep(-0.18, 0.18, medium.at(y, x) + 0.35 * broad.at(y, x))
        k = (0.91 + (0.08 + 0.22 * s["wash"]) * cloud
             + (0.04 + 0.10 * s["wash"]) * (layer - 0.5) - gran * tooth)
        part = _density(part, k)

        surface = paper * (1.0 - bare * (0.5 + 0.3 * np.clip(tooth, -1.6, 1.6)))[..., None]
        part *= surface

        a = None if alpha is None else np.asarray(alpha[start:stop], dtype=F)
        if s["border"] == "faded":
            # Distance to each side, relative to half the picture, so narrow strips fade evenly too.
            dx = np.minimum(x + 0.5, w - x - 0.5) / max(w / 2.0, 0.5)
            dy = np.minimum(y + 0.5, h - y - 0.5) / max(h / 2.0, 0.5)
            d = np.minimum(dx, dy)
            width = 0.15 + 0.075 * border_noise.at(y, x) + 0.025 * medium.at(y, x)
            fade = _smoothstep(0.025, width, d).astype(F)
            if w == 1:
                fade = _smoothstep(0.025, width, np.broadcast_to(dy, d.shape)).astype(F)
            if h == 1:
                fade = _smoothstep(0.025, width, np.broadcast_to(dx, d.shape)).astype(F)
            if preserve:
                a = a * fade
            else:
                part = part * fade[..., None] + surface * (1.0 - fade[..., None])

        if a is not None and not preserve:
            part = part * a[..., None] + surface * (1.0 - a[..., None])

        encoded = np.rint(np.clip(part, 0, 1) * maximum).astype(out.dtype)
        if preserve:
            hidden = a <= 0
            encoded[hidden] = 0
            out[start:stop, :, :3] = encoded
            out[start:stop, :, 3] = np.rint(np.clip(a, 0, 1) * maximum).astype(out.dtype)
        else:
            out[start:stop] = encoded

    notes = []
    if flat:
        notes.append("the picture is a single flat colour, so it was painted as one even wash")
    if n < 128:
        notes.append(f"the photo is only {w} x {h} pixels, so the washes and paper grain are coarse; a larger photo gives finer detail")
    details = {
        "style": s["style"],
        "paper": s["paper"],
        "background": "transparent" if preserve else ("paper" if alpha is not None else "opaque"),
        "bit_depth": 16 if sixteen else 8,
        "seed": s["seed"],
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
