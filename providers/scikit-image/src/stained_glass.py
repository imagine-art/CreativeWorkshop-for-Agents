"""Stained glass: a photo becomes coloured glass pieces held together by dark lead lines."""
import numpy as np
from scipy import ndimage
from skimage import color, segmentation, transform

DEFAULTS = {
    "style": "classic",
    "pieces": 220,
    "lead": "medium",
    "came": "black",
    "vibrance": 0.6,
    "background": "preserve",
}
CHOICES = {
    "style": ("classic", "mosaic", "bold", "cathedral"),
    "lead": ("none", "thin", "medium", "thick"),
    "came": ("black", "dark", "bronze"),
    "background": ("preserve", "white"),
}
RANGES = {"pieces": (12, 2000), "vibrance": (0.0, 1.0)}
# piece count multiplier, SLIC compactness, lead width multiplier, extra saturation
STYLES = {
    "classic": (1.0, 20.0, 1.0, 1.0),
    "mosaic": (2.2, 25.0, 0.75, 1.05),
    "bold": (0.4, 12.0, 1.6, 1.0),
    "cathedral": (0.8, 16.0, 1.25, 1.25),
}
LEADS = {"none": 0.0, "thin": 0.0028, "medium": 0.0048, "thick": 0.0080}
CAME = {
    "black": (0.02, 0.02, 0.02),
    "dark": (0.10, 0.10, 0.11),
    "bronze": (0.30, 0.20, 0.10),
}
WORK = 900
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
        else:
            lo, hi = RANGES[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise ValueError(f"{name} must be a number between {lo} and {hi}, not {v!r}")
            if name == "pieces":
                if int(v) != v:
                    raise ValueError(f"pieces must be a whole number between {lo} and {hi}, not {v!r}")
                v = int(v)
            else:
                v = float(v)
        out[name] = v
    return out


def _extend(rgb, alpha):
    """Continue visible colours under fully transparent pixels."""
    if alpha is None:
        return rgb
    visible = alpha > 0
    if visible.all() or not visible.any():
        return rgb if visible.any() else np.zeros_like(rgb)
    nearest = ndimage.distance_transform_edt(~visible, return_distances=False, return_indices=True)
    return rgb[nearest[0], nearest[1]]


def _shrink(a, shape):
    return transform.resize(a, shape, order=1, mode="edge", anti_aliasing=True,
                            preserve_range=True, clip=False).astype(F)


def _work_copy(rgb, alpha):
    h, w = rgb.shape[:2]
    scale = WORK / max(h, w)
    rgb = np.clip(np.asarray(rgb, dtype=F), 0, 1)
    a = None if alpha is None else np.clip(np.asarray(alpha, dtype=F), 0, 1)
    if scale >= 1:
        return _extend(rgb, a), a, 1.0
    shape = (max(1, int(round(h * scale))), max(1, int(round(w * scale))))
    small_a = None if a is None else np.clip(_shrink(a, shape), 0, 1)
    out = np.empty(shape + (3,), F)
    for c in range(3):
        if a is None:
            out[..., c] = _shrink(rgb[..., c], shape)
        else:
            weighted = _shrink(rgb[..., c] * a, shape)
            out[..., c] = np.divide(weighted, small_a, out=np.zeros_like(weighted), where=small_a > 1e-8)
    if a is not None:
        # Recover colours from extremely faint reduced pixels, too.
        faint = (small_a > 0) & (small_a <= 1e-8)
        if faint.any():
            good = small_a > 1e-8
            if good.any():
                nearest = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
                out[faint] = out[nearest[0][faint], nearest[1][faint]]
            else:
                factor = np.float64(1.0) / np.float64(a.max())
                denominator = _shrink((a * factor).astype(F), shape)
                for c in range(3):
                    numerator = _shrink((rgb[..., c] * a * factor).astype(F), shape)
                    values = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
                    out[..., c][faint] = values[faint]
    return np.clip(_extend(out, small_a), 0, 1), small_a, scale


def _grow(a, shape, order):
    if a.shape[:2] == shape:
        return a
    return transform.resize(a, shape, order=order, mode="edge", anti_aliasing=False,
                            preserve_range=True, clip=False)


def count_limit_ok(seg):
    return seg.size <= 4_000_000


def _pieces(small, visible, count, compactness, smooth):
    """Label the glass pieces. Transparent parts are kept out of the pieces."""
    h, w = small.shape[:2]
    labels = np.full((h, w), -1, np.int32)
    if not visible.any():
        return labels, 0
    n = int(max(1, min(count, visible.sum() // 4)))
    if n <= 1 or visible.sum() < 8:
        labels[visible] = 0
        return labels, 1
    seg = segmentation.slic(small, n_segments=n, compactness=compactness, sigma=1.0,
                            start_label=0, enforce_connectivity=True, mask=visible if not visible.all() else None,
                            channel_axis=-1)
    seg = np.where(visible, seg, -1)
    # Smoothing every piece's mask and giving each pixel to the strongest one turns the jagged
    # superpixel borders into the flowing curves of cut glass, and removes small spikes and loops.
    if smooth > 0 and min(h, w) >= 3:
        best = np.full((h, w), -1.0, F)
        chosen = seg.copy()
        for k in np.unique(seg[visible]):
            m = ndimage.gaussian_filter((seg == k).astype(F), smooth)
            better = visible & (m > best)
            best[better] = m[better]
            chosen[better] = k
        seg = np.where(visible, chosen, -1)
    # A small island of one piece inside another becomes a blob of lead, so it joins the piece around it.
    if count_limit_ok(seg):
        smallest = max(6.0, 0.12 * visible.sum() / max(len(np.unique(seg[visible])), 1))
        for _ in range(3):
            changed = False
            for k in np.unique(seg[visible]):
                comp, n = ndimage.label(seg == k)
                if n == 0:
                    continue
                sizes = ndimage.sum(np.ones_like(comp), comp, range(1, n + 1))
                for c in range(1, n + 1):
                    if sizes[c - 1] >= smallest or sizes[c - 1] == visible.sum():
                        continue
                    island = comp == c
                    ring = ndimage.binary_dilation(island, iterations=2) & ~island & (seg >= 0)
                    if not ring.any():
                        continue
                    vals, cnts = np.unique(seg[ring], return_counts=True)
                    seg[island] = vals[np.argmax(cnts)]
                    changed = True
            if not changed:
                break
    seg, _, _ = segmentation.relabel_sequential(seg + 1)
    seg = seg.astype(np.int32) - 1          # transparent stays -1
    used = np.unique(seg[visible])
    remap = np.full(int(seg.max()) + 1, -1, np.int32)
    remap[used] = np.arange(len(used))
    seg = np.where(seg >= 0, remap[np.clip(seg, 0, None)], -1)
    return seg.astype(np.int32), int(len(used))


def draw(rgb, alpha, settings):
    s = settings_of(settings)
    h, w = rgb.shape[:2]
    rgb = np.clip(np.asarray(rgb, dtype=F), 0, 1)
    alpha = None if alpha is None else np.clip(np.asarray(alpha, dtype=F), 0, 1)
    mult, compactness, lead_mult, extra = STYLES[s["style"]]
    small, small_a, scale = _work_copy(rgb, alpha)
    # Every pixel that is not fully clear is glass, including translucent ones.
    visible = np.ones(small.shape[:2], bool) if small_a is None else small_a > 0
    notes = []
    if alpha is not None and not visible.any() and (alpha > 0).any():
        # A tiny translucent detail can disappear from the reduced working copy.
        chosen = alpha > 0
        mean = np.average(rgb[chosen], axis=0, weights=alpha[chosen]).astype(F)
        iy, ix = np.unravel_index(int(np.argmax(alpha)), alpha.shape)
        sh, sw = small_a.shape
        sy = min(sh - 1, int((iy + 0.5) * sh / h))
        sx = min(sw - 1, int((ix + 0.5) * sw / w))
        small = np.empty_like(small)
        small[:] = mean
        visible[sy, sx] = True
        notes.append("the visible part of the picture is very small, so it becomes a single pane of glass")
    wanted = int(round(s["pieces"] * mult))
    spacing = np.sqrt(visible.sum() / max(wanted, 1)) if visible.any() else 1.0
    smooth = float(np.clip(0.09 * spacing, 1.2, 8.0))
    labels, count = _pieces(small, visible, wanted, compactness, smooth)

    flat = float(np.ptp(small[visible], axis=0).max()) < 1.5 / 255 if visible.any() else True
    # A flat cut-out still gets glass pieces and a lead line around its outline.
    flat = flat and alpha is None
    if flat and count > 0:
        labels[visible] = 0
        count = 1

    means = np.zeros((max(count, 1), 3), F)
    if count:
        for c in range(3):
            means[:, c] = np.nan_to_num(ndimage.mean(small[..., c], labels, range(count)))
    if flat and count:
        means[0] = small[visible].reshape(-1, 3).mean(axis=0)

    # Colours of the glass: saturation follows vibrance (0.5 keeps the photo's own strength).
    glass = means.copy()
    if not flat and s["vibrance"] < 0.5:
        # Fade toward each pane's luma so saturated colours stay distinct from white.
        grey = (glass @ np.array([0.2126, 0.7152, 0.0722], dtype=F))[..., None]
        base = glass
        if extra != 1.0 and s["vibrance"] > 0:
            # Keep the transition continuous for styles that add saturation at vibrance 0.5.
            hsv = color.rgb2hsv(np.clip(glass[None], 0, 1))[0]
            hsv[:, 1] = np.clip(hsv[:, 1] * extra, 0, 1)
            base = color.hsv2rgb(hsv[None])[0].astype(F)
        glass = np.clip(grey + (base - grey) * (2.0 * s["vibrance"]), 0.0, 1.0).astype(F)
    elif not flat:
        hsv = color.rgb2hsv(np.clip(glass[None], 0, 1))[0]
        hsv[:, 1] = np.clip(hsv[:, 1] * (2.0 * s["vibrance"]) * extra, 0, 1)
        glass = color.hsv2rgb(hsv[None])[0].astype(F)
    elif s["vibrance"] == 0:
        grey = glass @ np.array([0.2126, 0.7152, 0.0722], F)
        glass = np.repeat(grey[:, None], 3, axis=1)

    # Full-size piece labels, taken from the nearest working pixel.
    if (h, w) == labels.shape:
        full = labels
    else:
        ys = np.minimum(((np.arange(h) + 0.5) * labels.shape[0] / h).astype(int), labels.shape[0] - 1)
        xs = np.minimum(((np.arange(w) + 0.5) * labels.shape[1] / w).astype(int), labels.shape[1] - 1)
        full = labels[ys][:, xs]
    inside = np.ones((h, w), bool) if alpha is None else alpha > 0
    missing = inside & (full < 0)
    if missing.any() and (full >= 0).any():
        nearest = ndimage.distance_transform_edt(full < 0, return_distances=False, return_indices=True)
        full = np.where(missing, full[nearest[0], nearest[1]], full)
    fills = glass[np.clip(full, 0, None)]

    lead = LEADS[s["lead"]] * lead_mult * max(h, w)
    if flat:
        lead = 0.0
    if lead > 0 and count > 0:
        # Boundaries between pieces, and the edge of a cut-out, measured on the working copy and
        # enlarged smoothly so the lead lines stay even at any size.
        lab_for_edges = np.where(visible, labels, -1)
        edges = np.zeros(labels.shape, bool)
        edges[:, 1:] |= (lab_for_edges[:, 1:] != lab_for_edges[:, :-1])
        edges[1:, :] |= (lab_for_edges[1:, :] != lab_for_edges[:-1, :])
        # put the line between the two pixels: mark both sides
        edges[:, :-1] |= edges[:, 1:]
        edges[:-1, :] |= edges[1:, :]
        dist = ndimage.distance_transform_edt(~edges).astype(F)
        if scale < 1:
            dist = _grow(dist, (h, w), 1).astype(F) / scale
        half = max(lead / 2.0, 0.5)
        cov = np.clip(half + 0.5 - dist, 0, 1)
        # glass is a little darker next to the lead, like light through a real pane
        shade = np.clip(dist / (lead * 4.0), 0, 1)
        fills = fills * (0.82 + 0.18 * shade)[..., None]
    else:
        cov = np.zeros((h, w), F)
    ink = np.array(CAME[s["came"]], F)
    out_rgb = fills * (1.0 - cov[..., None]) + ink * cov[..., None]

    if alpha is None:
        out = np.rint(np.clip(out_rgb, 0, 1) * 255).astype(np.uint8)
        background = "opaque"
    elif s["background"] == "white":
        a = alpha[..., None]
        out = np.rint(np.clip(out_rgb * a + (1.0 - a), 0, 1) * 255).astype(np.uint8)
        background = "white"
    else:
        out = np.zeros((h, w, 4), np.uint8)
        out[..., :3] = np.rint(np.clip(out_rgb, 0, 1) * 255).astype(np.uint8)
        out[..., 3] = np.rint(alpha * 255).astype(np.uint8)
        out[out[..., 3] == 0] = 0
        background = "transparent"

    if alpha is not None and (alpha > 0).any() and count == 0:
        notes.append("the visible pixels could not be divided into glass pieces")
    if alpha is not None:
        lost = (alpha > 0) & (np.rint(alpha * 255) == 0)
        if lost.any():
            notes.append("some pixels are almost fully transparent and disappear in the 8-bit PNG")
    if flat:
        notes.append("the picture is a single flat colour, so it becomes one pane of glass without lead lines")
    if max(h, w) < 64:
        notes.append(f"the photo is only {w} x {h} pixels, so the glass pieces are coarse; a larger photo gives cleaner pieces")
    palette = ["#%02x%02x%02x" % tuple(int(v) for v in np.rint(np.clip(c, 0, 1) * 255)) for c in glass[:count]]
    details = {
        "style": s["style"],
        "pieces": int(count),
        "palette": palette,
        "lead_width": round(float(lead), 2),
        "background": background,
        "bit_depth": 8,
    }
    return out, notes, details
