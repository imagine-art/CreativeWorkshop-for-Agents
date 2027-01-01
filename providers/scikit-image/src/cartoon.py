"""Cartoon: a photo becomes a few solid colour regions with dark outlines."""
import warnings

import numpy as np
from scipy import ndimage
from skimage import color, feature, transform

DEFAULTS = {
    "style": "classic",
    "colors": 10,
    "detail": 0.5,
    "outlines": "medium",
    "ink": "dark",
    "vibrance": 0.65,
    "background": "preserve",
}
CHOICES = {
    "style": ("classic", "bold", "portrait", "retro"),
    "outlines": ("none", "thin", "medium", "bold"),
    "ink": ("dark", "black", "brown"),
    "background": ("preserve", "white"),
}
RANGES = {"colors": (2, 32), "detail": (0.0, 1.0), "vibrance": (0.0, 1.0)}
# smoothing strength, smallest area multiplier, outline threshold, outline width multiplier
STYLES = {
    "classic": (1.0, 1.0, 1.0, 1.0),
    "bold": (1.45, 2.2, 1.35, 1.35),
    "portrait": (0.70, 0.35, 1.20, 0.85),
    "retro": (1.15, 1.4, 1.15, 1.0),
}
LINES = {"none": 0.0, "thin": 0.0020, "medium": 0.0036, "bold": 0.0060}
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
        else:
            lo, hi = RANGES[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise ValueError(f"{name} must be a number between {lo} and {hi}, not {v!r}")
            if name == "colors":
                if int(v) != v:
                    raise ValueError(f"colors must be a whole number between {lo} and {hi}, not {v!r}")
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
    if visible.all():
        return rgb
    if not visible.any():
        return np.zeros_like(rgb)
    nearest = ndimage.distance_transform_edt(~visible, return_distances=False, return_indices=True)
    return rgb[nearest[0], nearest[1]]


def _down(rgb, alpha, shape):
    if rgb.shape[:2] == shape:
        return _extend(np.clip(np.asarray(rgb, dtype=F), 0, 1), alpha), None if alpha is None else np.asarray(alpha, dtype=F)

    def shrink(a):
        return transform.resize(a, shape, order=1, mode="edge", anti_aliasing=True,
                                preserve_range=True, clip=False).astype(F)

    a = None if alpha is None else np.clip(np.asarray(alpha, dtype=F), 0, 1)
    small_a = None if a is None else np.clip(shrink(a), 0, 1)
    out = np.empty(shape + (3,), F)
    for c in range(3):
        channel = rgb[..., c].astype(F, copy=False)
        if a is None:
            out[..., c] = shrink(channel)
        else:
            weighted = shrink(channel * a)
            out[..., c] = np.divide(weighted, small_a, out=np.zeros_like(weighted), where=small_a > 1e-8)
    return np.clip(_extend(out, small_a), 0, 1), small_a


def _smooth(lab, strength, detail):
    """Edge-preserving smoothing: similar colours merge while eyes and other sharp details remain."""
    h, w = lab.shape[:2]
    if h * w <= 1:
        return lab.copy()
    unit = max(h, w) / 800.0
    radius = strength * (1.5 - detail)
    sigma = 5.0 + 7.0 * strength * (1.25 - 0.6 * detail)
    current = lab
    for scale in (0.8, 1.6, 2.8):
        step = int(round(scale * unit * radius))
        if step < 1:
            if scale < 1.0 and radius >= 0.5:
                step = 1
            else:
                continue
        total = current.copy()
        weights = np.ones((h, w), F)
        padded = np.pad(current, ((step, step), (step, step), (0, 0)), mode="edge")
        ref = np.pad(lab, ((step, step), (step, step), (0, 0)), mode="edge")
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            window = (slice(step + dy * step, step + dy * step + h),
                      slice(step + dx * step, step + dx * step + w))
            neighbour = padded[window]
            d = ref[window] - lab
            dist = np.einsum("ijk,ijk->ij", d, d)
            diagonal = 0.7 if dy and dx else 1.0
            weight = (diagonal * np.exp(dist * F(-0.5 / (sigma * sigma)))).astype(F)
            weights += weight
            total += neighbour * weight[..., None]
        current = total / weights[..., None]
    return current.astype(F, copy=False)


def _nearest(points, palette):
    flat = points.reshape(-1, 3)
    out = np.empty(len(flat), np.int32)
    for start in range(0, len(flat), 100000):
        part = flat[start:start + 100000]
        best = np.full(len(part), np.inf, F)
        chosen = np.zeros(len(part), np.int32)
        for k, centre in enumerate(palette):
            d = part - centre
            dist = np.einsum("ij,ij->i", d, d)
            better = dist < best
            best[better] = dist[better]
            chosen[better] = k
        out[start:start + len(part)] = chosen
    return out.reshape(points.shape[:-1])


def _palette(lab, visible, count):
    """Deterministic clustering in CIELAB. Small contrasting features count for more than their size."""
    pixels = lab[visible] if visible is not None else lab.reshape(-1, 3)
    bins = np.floor(pixels / 3.0).astype(np.int64) + 128
    codes = (bins[:, 0] * 512 + bins[:, 1]) * 512 + bins[:, 2]
    _, which, sizes = np.unique(codes, return_inverse=True, return_counts=True)
    which = which.ravel()
    centres = np.stack([np.bincount(which, pixels[:, c], len(sizes)) / sizes for c in range(3)], 1).astype(F)
    # Keep clustering bounded on very colourful pictures by sampling bins in a fixed order.
    if len(centres) > 12000:
        order = np.argsort(-sizes, kind="stable")
        keep = order[:8000]
        rest = order[8000:]
        extra = rest[np.linspace(0, len(rest) - 1, 4000).astype(np.int64)]
        index = np.sort(np.concatenate([keep, extra]))
        centres, sizes = centres[index], sizes[index]
    weights = np.asarray(sizes, dtype=np.float64)
    importance = weights ** 0.65
    chosen = [int(np.argmax(weights))]
    far = ((centres - centres[chosen[0]]) ** 2).sum(1)
    while len(chosen) < count:
        score = importance * far
        k = int(np.argmax(score))
        if far[k] < 4.0:
            break
        chosen.append(k)
        far = np.minimum(far, ((centres - centres[k]) ** 2).sum(1))
    palette = centres[chosen].copy()
    fit = weights ** 0.8
    for _ in range(25):
        nearest = _nearest(centres, palette)
        total = np.bincount(nearest, fit, len(palette))
        moved = np.stack([np.bincount(nearest, fit * centres[:, c], len(palette)) for c in range(3)], 1)
        moved = np.where(total[:, None] > 0, moved / np.maximum(total[:, None], 1e-12), palette).astype(F)
        done = float(np.abs(moved - palette).max()) < 0.05
        palette = moved
        if done:
            break
    # Merge colours that the eye cannot tell apart.
    nearest = _nearest(centres, palette)
    total = np.bincount(nearest, weights, len(palette))
    kept = []
    for k in np.argsort(-total, kind="stable"):
        if total[k] <= 0:
            continue
        if all(float(((palette[k] - palette[j]) ** 2).sum()) >= 4.0 for j in kept):
            kept.append(int(k))
    palette = palette[kept]
    return palette[np.argsort(palette[:, 0], kind="stable")]


def _vote(labels, count, sigma):
    if count <= 1 or sigma <= 0:
        return labels
    out = labels.copy()
    best = np.full(labels.shape, -1.0, F)
    for k in range(count):
        mask = labels == k
        if not mask.any():
            continue
        votes = ndimage.gaussian_filter(mask.astype(F), sigma, mode="nearest", truncate=2.5)
        better = votes > best
        out[better] = k
        best[better] = votes[better]
    return out


def _clean(labels, palette, minimum, detail):
    """Join small speckles to the neighbouring area that they touch most and most resemble."""
    if minimum <= 1:
        return labels
    k_count = len(palette)
    distances = np.sqrt(((palette[:, None, :] - palette[None, :, :]) ** 2).sum(-1))
    for _ in range(3):
        comp = np.zeros(labels.shape, np.int32)
        count = 0
        for k in np.unique(labels):
            found, n = ndimage.label(labels == k)
            inside = found > 0
            comp[inside] = found[inside] - 1 + count
            count += n
        if count <= 1:
            break
        sizes = np.bincount(comp.ravel(), minlength=count)
        small = sizes < minimum
        if not small.any() or small.all():
            break
        first = np.zeros(count, np.int64)
        flat = comp.ravel()
        first[flat] = np.arange(flat.size)
        colours = labels.ravel()[first]
        source, target, other = [], [], []
        for a, b, la, lb in (
            (comp[:, :-1], comp[:, 1:], labels[:, :-1], labels[:, 1:]),
            (comp[:, 1:], comp[:, :-1], labels[:, 1:], labels[:, :-1]),
            (comp[:-1, :], comp[1:, :], labels[:-1, :], labels[1:, :]),
            (comp[1:, :], comp[:-1, :], labels[1:, :], labels[:-1, :]),
        ):
            mask = small[a] & (la != lb)
            source.append(a[mask])
            target.append(lb[mask])
            other.append(b[mask])
        source = np.concatenate(source).astype(np.int64)
        target = np.concatenate(target).astype(np.int64)
        other = np.concatenate(other)
        if not len(source):
            break
        # Give neighbouring large areas more weight, so small ones do not just swap colours.
        weight = np.where(small[other], 0.25, 1.0)
        scores = np.bincount(source * k_count + target, weights=weight,
                             minlength=count * k_count)
        nonzero = np.flatnonzero(scores)
        ids = nonzero // k_count
        cols = nonzero % k_count
        diff = distances[colours[ids], cols]
        score = scores[nonzero] / (12.0 + diff) ** 1.25
        order = np.lexsort((cols, -score, ids))
        ids, cols = ids[order], cols[order]
        take = np.ones(len(ids), bool)
        take[1:] = ids[1:] != ids[:-1]
        ids, cols = ids[take], cols[take]
        chosen_diff = distances[colours[ids], cols]
        # Strong, reasonably sized details such as eyes and pupils survive.
        contrast = 72.0 - 52.0 * detail
        keep = (chosen_diff > contrast) & (sizes[ids] >= max(2, minimum * 0.18))
        change = ~keep
        if not change.any():
            break
        mapping = colours.copy()
        mapping[ids[change]] = cols[change]
        updated = mapping[comp].astype(np.int32)
        if np.array_equal(updated, labels):
            break
        labels = updated
    return labels


def _style_colour(rgb, style, vibrance):
    """Adjust colour strength in CIELAB, keeping lightness and reducing chroma to stay within RGB."""
    rgb = np.clip(np.asarray(rgb, dtype=F), 0, 1)
    lab = color.rgb2lab(rgb[None, :, :].astype(np.float64)).astype(F)
    chroma = 1.0 + (vibrance - 0.5) * (0.9 if vibrance >= 0.5 else 2.0)
    lab[..., 1:] *= chroma
    if style == "bold":
        lab[..., 0] = np.clip((lab[..., 0] - 50.0) * 1.06 + 50.0, 0, 100)
    elif style == "retro":
        lab[..., 0] = 8.0 + lab[..., 0] * 0.86
        warmth = min(1.0, 2.0 * vibrance)
        lab[..., 1] = lab[..., 1] * 0.80 + 3.0 * warmth
        lab[..., 2] = lab[..., 2] * 0.80 + 9.0 * warmth

    def convert(x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return color.lab2rgb(x.astype(np.float64))

    out = convert(lab)
    outside = np.any((out < -1e-4) | (out > 1.0001), axis=-1)
    if outside.any():
        low = np.zeros(lab.shape[:2], F)
        high = np.ones(lab.shape[:2], F)
        for _ in range(10):
            mid = (low + high) * 0.5
            trial = lab.copy()
            trial[..., 1:] *= mid[..., None]
            values = convert(trial)
            bad = np.any((values < -1e-4) | (values > 1.0001), axis=-1)
            high = np.where(bad, mid, high)
            low = np.where(bad, low, mid)
        trial = lab.copy()
        trial[..., 1:] *= np.where(outside, low, 1.0)[..., None]
        out = convert(trial)
    out = np.clip(out[0], 0, 1).astype(F)
    if vibrance == 0:
        # Remove tiny colour differences left by the Lab conversion, which anti-aliased ink can expose.
        grey = out @ np.array([0.2126, 0.7152, 0.0722], dtype=F)
        out = np.repeat(grey[:, None], 3, axis=1).astype(F)
    return out


def _edges(labels, palette, threshold, alpha):
    """Mark both pixels of each strong colour boundary. The picture's outer border is not an edge."""
    h, w = labels.shape
    dist = np.sqrt(((palette[:, None, :] - palette[None, :, :]) ** 2).sum(-1))
    edges = np.zeros((h, w), bool)
    visible = np.ones((h, w), bool) if alpha is None else alpha > 0
    for axis in (0, 1):
        if axis == 0:
            a, b = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        else:
            a, b = (slice(None), slice(None, -1)), (slice(None), slice(1, None))
        la, lb = labels[a], labels[b]
        va, vb = visible[a], visible[b]
        change = (va & vb & (la != lb) & (dist[la, lb] >= threshold)) | (va != vb)
        edges[a] |= change
        edges[b] |= change
    return edges


def _structural_edges(lab, alpha, detail, line_factor):
    """Trace long contours of the photo itself, including contours between similar fill colours."""
    unit = max(lab.shape[:2]) / 800.0
    sigma = max(1.0, 2.4 * unit)
    high = (0.30 - 0.16 * detail) * line_factor
    edges = np.zeros(lab.shape[:2], bool)
    gain = max(1.0, sigma / 1.5)
    for c, weight in enumerate((1.0, 0.8, 0.8)):
        layer = lab[..., c] * F(weight / 100.0 * gain)
        if float(np.ptp(layer)) < high * 0.5:
            continue
        edges |= feature.canny(layer, sigma=sigma, low_threshold=high * 0.6,
                               high_threshold=high, mode="nearest")
    if alpha is not None:
        edges &= alpha > 0
    if edges.any():
        comp, count = ndimage.label(edges, structure=np.ones((3, 3), bool))
        sizes = np.bincount(comp.ravel(), minlength=count + 1)
        shortest = max(3, int(round(max(lab.shape[:2]) * (0.075 - 0.055 * detail))))
        remove = sizes < shortest
        remove[0] = True
        edges = ~remove[comp]
    return edges


def _dark_features(lab, alpha, detail):
    """Compact dark features, such as eyes and noses, that should remain solid dark areas."""
    light = lab[..., 0]
    unit = max(light.shape) / 800.0
    sp = max(0.6, unit)
    fine = ndimage.gaussian_filter(light, sp * 0.7, mode="nearest")
    broad = ndimage.gaussian_filter(light, sp * 6.0, mode="nearest")
    found = ((broad - fine) >= (32.0 - 16.0 * detail)) & (fine < 45.0)
    if alpha is not None:
        found &= alpha > 0
    if found.any():
        comp, count = ndimage.label(found, structure=np.ones((3, 3), bool))
        sizes = np.bincount(comp.ravel(), minlength=count + 1)
        smallest = max(2, int(round((max(lab.shape[:2]) / 800.0) ** 2 * (12.0 - 9.0 * detail))))
        remove = sizes < smallest
        remove[0] = True
        found = ~remove[comp]
    return found


def _axis(length, small):
    return ((np.arange(length, dtype=F) + 0.5) * (small / length) - 0.5).clip(0, small - 1)


class _Grid:
    """Bilinear mapping from a working-size array to strips of the original size."""

    def __init__(self, full, small):
        self.h, self.w = full
        self.sh, self.sw = small
        y, x = _axis(self.h, self.sh), _axis(self.w, self.sw)
        self.y = y
        self.x0 = np.floor(x).astype(np.int32)
        self.x1 = np.minimum(self.x0 + 1, self.sw - 1)
        self.fx = (x - self.x0).astype(F)

    def sample(self, a, start, stop):
        if (self.h, self.w) == (self.sh, self.sw):
            return a[start:stop]
        y = self.y[start:stop, None]
        y0 = np.floor(y).astype(np.int32)
        y1 = np.minimum(y0 + 1, self.sh - 1)
        fy = (y - y0).astype(F)
        fx = self.fx[None, :]
        top = a[y0, self.x0[None, :]] * (1 - fx) + a[y0, self.x1[None, :]] * fx
        bottom = a[y1, self.x0[None, :]] * (1 - fx) + a[y1, self.x1[None, :]] * fx
        return top * (1 - fy) + bottom * fy


    def labels(self, a, start, stop):
        """Enlarge solid regions by a weighted choice among neighbouring pixels, without mixing colours."""
        if (self.h, self.w) == (self.sh, self.sw):
            return a[start:stop]
        y = self.y[start:stop, None]
        y0 = np.floor(y).astype(np.int32)
        y1 = np.minimum(y0 + 1, self.sh - 1)
        fy = (y - y0).astype(F)
        fx = self.fx[None, :]
        xs = (self.x0[None, :], self.x1[None, :])
        corners = [
            (a[y0, xs[0]], (1 - fy) * (1 - fx)),
            (a[y0, xs[1]], (1 - fy) * fx),
            (a[y1, xs[0]], fy * (1 - fx)),
            (a[y1, xs[1]], fy * fx),
        ]
        best = np.full(corners[0][0].shape, -1.0, F)
        out = corners[0][0].copy()
        for label, weight in corners:
            score = np.zeros(best.shape, F)
            for other, other_weight in corners:
                score += np.where(label == other, other_weight, 0).astype(F)
            better = score > best
            out[better] = label[better]
            best[better] = score[better]
        return out


def draw(rgb, alpha, settings):
    s = settings_of(settings)
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("the picture has no pixels to turn into a cartoon")
    h, w = rgb.shape[:2]
    if not np.isfinite(rgb).all():
        raise ValueError("the picture contains invalid pixel values")
    if alpha is not None:
        alpha = np.asarray(alpha)
        if alpha.shape != (h, w):
            raise ValueError("the transparency mask does not match the picture")
        if not np.isfinite(alpha).all():
            raise ValueError("the transparency mask contains invalid pixel values")
        if not np.any(alpha > 0):
            raise ValueError("nothing to draw: the picture is fully transparent")
        if np.all(alpha >= 1):
            alpha = None

    n = max(h, w)
    scale = min(1.0, WORK / n)
    shape = (max(1, round(h * scale)), max(1, round(w * scale)))
    sh, sw = shape
    small, small_a = _down(rgb, alpha, shape)
    if alpha is not None and small_a is not None and not np.any(small_a > 0):
        # Very small visible parts can disappear when a large picture is reduced.
        chosen = alpha > 0
        small[:] = np.clip(np.asarray(rgb[chosen], dtype=F).mean(axis=0), 0, 1)
        small_a = np.zeros(shape, F)
        iy, ix = np.unravel_index(int(np.argmax(alpha)), alpha.shape)
        small_a[min(sh - 1, int((iy + 0.5) * sh / h)), min(sw - 1, int((ix + 0.5) * sw / w))] = 1.0

    strength, area_factor, line_factor, width_factor = STYLES[s["style"]]
    detail = s["detail"]
    lab = color.rgb2lab(np.clip(small, 0, 1)).astype(F)
    smooth = _smooth(lab, strength, detail)
    visible = None if small_a is None else small_a > 0
    pixels = smooth[visible] if visible is not None else smooth.reshape(-1, 3)
    flat = bool(np.max(np.ptp(pixels, axis=0)) < 0.05)
    if flat:
        palette = pixels.mean(axis=0, keepdims=True).astype(F)
        labels = np.zeros(shape, np.int32)
    else:
        palette = _palette(smooth, visible, s["colors"])
        if visible is not None:
            smooth = _extend(smooth, small_a)
        labels = _nearest(smooth, palette).astype(np.int32)
        unit = max(sh, sw) / 800.0
        sigma = unit * strength * (1.35 - 0.95 * detail)
        if sigma >= 0.35 and len(palette) > 1:
            labels = _vote(labels, len(palette), sigma)
        labels = _clean(labels, palette, _minimum(shape, detail, area_factor), detail)

        if s["colors"] >= 6 and detail > 0:
            features = _dark_features(lab, small_a, detail)
            if features.any():
                dark = np.median(lab[features], axis=0).astype(F)
                darkest = int(np.argmin(palette[:, 0]))
                if palette[darkest, 0] - dark[0] >= 8.0:
                    present = np.unique(labels)
                    if len(present) >= s["colors"] or len(palette) >= s["colors"]:
                        # Free a palette place by merging the two most similar colours.
                        ids = present if len(present) > 1 else np.arange(len(palette))
                        candidates = palette[ids]
                        pair = ((candidates[:, None, :] - candidates[None, :, :]) ** 2).sum(-1)
                        np.fill_diagonal(pair, np.inf)
                        a_index, b_index = np.unravel_index(int(np.argmin(pair)), pair.shape)
                        i, j = int(ids[a_index]), int(ids[b_index])
                        labels[labels == j] = i
                        palette = palette.copy()
                        palette[i] = (palette[i] + palette[j]) * 0.5
                        keep = [k for k in range(len(palette)) if k != j]
                    else:
                        keep = list(range(len(palette)))
                    remap = np.zeros(len(palette), np.int32)
                    remap[keep] = np.arange(len(keep), dtype=np.int32)
                    labels = remap[labels]
                    palette = np.vstack([palette[keep], dark[None, :]]).astype(F)
                    labels[features] = len(palette) - 1
                    smooth = smooth.copy()
                    smooth[features] = lab[features]
                elif np.sqrt(float(((palette[darkest] - dark) ** 2).sum())) < 25.0:
                    labels[features] = darkest

        # Refresh each fill colour from the pixels that actually use it.
        used = visible if visible is not None else np.ones(shape, bool)
        old = labels[used]
        counts = np.bincount(old, minlength=len(palette))
        present = np.flatnonzero(counts)
        refreshed = np.stack([
            np.bincount(old, smooth[..., c][used], minlength=len(palette))[present] / counts[present]
            for c in range(3)], axis=1).astype(F)
        remap = np.zeros(len(palette), np.int32)
        remap[present] = np.arange(len(present), dtype=np.int32)
        labels = remap[labels]
        palette = refreshed
    dark_lines = _structural_edges(smooth, small_a, detail, line_factor) if s["outlines"] != "none" and not flat else None
    del lab, smooth, pixels

    fills = _style_colour(color.lab2rgb(palette[None, :, :].astype(np.float64))[0], s["style"], s["vibrance"])
    fill_bytes = np.rint(fills * 255).astype(np.uint8)
    # Sorting from dark to light gives a stable palette in the returned properties.
    order = np.argsort(palette[:, 0], kind="stable")
    remap = np.empty(len(order), np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    labels, palette = remap[labels], palette[order]
    fills, fill_bytes = fills[order], fill_bytes[order]

    # Merge fills that ended up as exactly the same 8-bit colour, keeping the dark-to-light order.
    unique, kept, lookup = {}, [], []
    for k, c in enumerate(fill_bytes):
        key = tuple(int(v) for v in c)
        if key not in unique:
            unique[key] = len(kept)
            kept.append(k)
        lookup.append(unique[key])
    if len(kept) < len(fill_bytes):
        labels = np.asarray(lookup, dtype=np.int32)[labels]
        palette, fills, fill_bytes = palette[kept], fills[kept], fill_bytes[kept]

    threshold = (25.0 - 15.0 * detail) * line_factor
    line = LINES[s["outlines"]] * width_factor * n
    if line > 0:
        line = min(max(line, min(1.0, float(n))), max(1.0, n / 3.0))
    distance = None
    if line > 0:
        edges = _edges(labels, palette, threshold, small_a)
        if dark_lines is not None:
            edges |= dark_lines
        # Remove very short isolated marks.
        if edges.any():
            comp, count = ndimage.label(edges, structure=np.ones((3, 3), bool))
            sizes = np.bincount(comp.ravel(), minlength=count + 1)
            shortest = max(2, int(round(max(sh, sw) * (0.030 - 0.026 * detail))))
            short = sizes < shortest
            short[0] = True
            edges = ~short[comp]
        if edges.any():
            distance = ndimage.distance_transform_edt(~edges).astype(F)

    out_channels = 4 if alpha is not None and s["background"] == "preserve" else 3
    out = np.empty((h, w, out_channels), np.uint8)
    grid = _Grid((h, w), shape)
    factor = 1.0 if shape == (h, w) else n / max(sh, sw)
    rows = max(1, min(h, 200000 // w))
    for start in range(0, h, rows):
        stop = min(h, start + rows)
        part_labels = grid.labels(labels, start, stop)
        part = fills[part_labels].copy()
        coverage = np.zeros(part_labels.shape, F)
        if distance is not None:
            d = grid.sample(distance, start, stop) * factor
            coverage = _outline_coverage(d, line, s["outlines"])
        if s["ink"] == "black":
            ink = np.zeros_like(part)
        elif s["ink"] == "brown":
            ink = np.broadcast_to(np.array([0.20, 0.12, 0.09], F), part.shape)
        else:
            ink = np.minimum(part, np.array([0.067, 0.067, 0.067], F))
        part = part * (1.0 - coverage[..., None]) + ink * coverage[..., None]
        if alpha is not None:
            a = np.clip(np.asarray(alpha[start:stop], dtype=F), 0, 1)
            if out_channels == 4:
                out[start:stop, :, :3] = np.rint(np.clip(part, 0, 1) * 255).astype(np.uint8)
                out[start:stop, :, 3] = np.rint(a * 255).astype(np.uint8)
                out[start:stop][out[start:stop, :, 3] == 0] = 0
                continue
            part = part * a[..., None] + (1.0 - a[..., None])
        out[start:stop] = np.rint(np.clip(part, 0, 1) * 255).astype(np.uint8)

    notes = []
    if flat:
        notes.append("the picture is a single flat colour, so there are no colour regions inside it")
    if n < 128:
        notes.append(f"the photo is only {w} x {h} pixels, so the outlines are coarse; a larger photo gives smoother outlines")
    details = {
        "style": s["style"],
        "palette": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in fill_bytes],
        "colors": int(len(fill_bytes)),
        "outline_width": round(float(line), 2),
        "background": "transparent" if out_channels == 4 else ("white" if alpha is not None else "opaque"),
        "bit_depth": 8,
    }
    return out, notes, details


def _outline_coverage(d, line, outlines):
    """Anti-aliased ink coverage. Small pictures need separate steps for the narrowest outlines."""
    radius = max(1.0, line / 2.0 + 0.25)
    if outlines == "bold":
        # Spread bold outlines onto neighbouring pixels even when the picture is small.
        radius = max(1.5, radius)
    coverage = np.clip(radius - d, 0, 1).astype(F)
    if outlines == "thin" and line < 1.5:
        # A line narrower than one pixel is drawn with partial coverage, becoming fully solid at 1.5.
        opacity = 0.60 + 0.40 * (max(1.0, line) - 1.0) / 0.5
        coverage *= F(opacity)
    return coverage


def _minimum(shape, detail, factor):
    side = max(shape) * (0.022 - 0.019 * detail)
    return int(round(side * side * factor))
