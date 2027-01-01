"""Decide which inks print a picture, and how much of each one every spot needs."""
from itertools import combinations

import numpy as np
from scipy import ndimage
from scipy.cluster import vq
from skimage import color

GRID = 33           # steps per channel of the table that maps a colour to its mix of inks
CALM = 0.004        # how much a mix of similar inks is preferred to one of very different inks, which looks grainier
SAME = 6            # colours closer than this print as one


def lab(rgb):
    return color.rgb2lab(np.asarray(rgb, dtype=np.float64))


def linear(rgb):
    """Amounts of light, which is what the eye adds up when small dots lie side by side."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def encoded(light):
    light = np.clip(light, 0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def name(rgb):
    """A plain word for the label of a film."""
    light, a, b = lab(rgb)
    if np.hypot(a, b) < 12:
        return "black" if light < 22 else "white" if light > 92 else "gray"
    hue = np.degrees(np.arctan2(b, a)) % 360
    if 40 < hue < 112 and light > 80 and np.hypot(a, b) < 35:
        return "cream"
    for limit, word in ((15, "pink"), (44, "red"), (78, "orange"), (108, "yellow"), (190, "green"), (235, "teal"),
                        (310, "blue"), (340, "purple"), (361, "pink")):
        if hue < limit:
            break
    if word in ("orange", "yellow", "red") and light < 45 and np.hypot(a, b) < 45:
        return "brown"
    if word == "yellow" and light < 65:
        return "olive"
    return "red" if word == "pink" and light < 50 else word


def mix(colors, palette):
    """The share of every palette colour that comes closest to each colour, and what is left of the difference.

    Shares are never negative and add up to 1. The best mix never needs more than four colours, so each group of up
    to four is solved directly."""
    light, wanted = linear(colors), lab(colors)
    points = linear(palette)
    far = ((wanted[:, None] - lab(palette)[None]) ** 2).sum(axis=2)
    best, shares = np.full(len(light), np.inf), np.zeros((len(light), len(points)))
    error = np.zeros(len(light))
    for size in range(1, min(4, len(points)) + 1):
        for group in combinations(range(len(points)), size):
            corner, sides = points[group[0]], points[list(group[1:])] - points[group[0]]
            if size > 1 and np.linalg.svd(sides, compute_uv=False)[-1] < 1e-3:
                continue        # these lie on one line or plane, and a smaller group does the same
            rest = (light - corner) @ np.linalg.pinv(sides) if size > 1 else np.zeros((len(light), 0))
            part = np.column_stack([1 - rest.sum(axis=1), rest])
            fits = np.flatnonzero((part > -1e-9).all(axis=1))
            if not len(fits):
                continue
            part = np.clip(part[fits], 0, 1)
            off = ((lab(encoded(part @ points[list(group)])) - wanted[fits]) ** 2).sum(axis=1)
            cost = off + CALM * (part * far[np.ix_(fits, group)]).sum(axis=1)
            wins = cost < best[fits] - 1e-9
            fits = fits[wins]
            best[fits], error[fits] = cost[wins], np.sqrt(off[wins])
            shares[fits] = 0
            shares[np.ix_(fits, group)] = part[wins]
    return shares, error, best


def _calm(rgb):
    """Where the picture is flat: no edge, no texture."""
    spread = ndimage.maximum_filter(rgb, (3, 3, 1)).astype(int) - ndimage.minimum_filter(rgb, (3, 3, 1))
    return spread.max(axis=2) <= 12


def flat_colors(rgb, seen):
    """The few plain colours that artwork is made of with the area of each, or None for a picture with shades."""
    calm = _calm(rgb) & seen
    if calm.sum() < 0.4 * seen.sum():
        return None
    pixels = rgb[calm].astype(np.int64)
    _, bins, counts = np.unique((pixels >> 2) @ (4096, 64, 1), return_inverse=True, return_counts=True)
    bins = np.column_stack([np.bincount(bins, pixels[:, i]) for i in range(3)]) / counts[:, None]
    tones = lab(bins / 255)
    left, found, areas = counts.astype(float), [], []
    while left.sum() > 0.0005 * counts.sum() and len(found) < 40:
        peak = tones[np.argmax(left)]
        near = np.linalg.norm(tones - peak, axis=1) < SAME
        # The middle of a noisy patch is truer than its most common value.
        found.append(np.rint((bins[near] * left[near, None]).sum(axis=0) / left[near].sum()) / 255)
        areas.append(left[near].sum() / counts.sum())
        left[near] = 0
    off = np.linalg.norm(tones[:, None] - lab(np.array(found))[None], axis=2).min(axis=1)
    if counts[off < 3.5].sum() < 0.93 * counts.sum():
        return None
    # JPEG leaves traces of colours that look like a large one nearby. They are not worth a screen.
    kept = []
    for c, share in sorted(zip(found, areas), key=lambda pair: -pair[1]):
        if share > 0.01 or all(np.linalg.norm(lab(c) - lab(k)) > 20 for k in kept):
            kept.append(c)
    return np.array(kept)


def _sample(rgb, seen, groups=60):
    """A few dozen colours that stand for the whole picture, how much area each covers, and its purest colours."""
    pixels = rgb[seen]
    pick = np.random.default_rng(1).choice(len(pixels), min(len(pixels), 20000), replace=False)
    pixels = pixels[pick] / 255
    tones = lab(pixels)
    if len(np.unique(pixels, axis=0)) <= groups:
        centers, member = np.unique(tones, axis=0, return_inverse=True)
        member = member.ravel()
    else:
        centers, member = vq.kmeans2(tones, groups, minit="++", seed=1)
    size = np.bincount(member, minlength=len(centers)).astype(float)
    kept = size > 0
    colors = np.clip(color.lab2rgb(centers[kept]), 0, 1)
    vivid = []
    hue, strength = np.arctan2(tones[:, 2], tones[:, 1]), np.hypot(tones[:, 1], tones[:, 2])
    for sector in range(12):
        inside = np.flatnonzero((np.floor((hue + np.pi) / (2 * np.pi) * 12) == sector) & (strength > 20))
        if len(inside) >= 20:
            vivid.append(pixels[inside[np.argsort(strength[inside])[-max(len(inside) // 50, 1)]]])
    return colors, size[kept], vivid


def _with_one_more(colors, before, base, options):
    """For every option, how well each colour can be mixed once that ink joins the others. Only mixes that use the
    new ink have to be tried, and all options are solved at the same time."""
    light, wanted = linear(colors), lab(colors)
    points, new = linear(base), linear(options)
    far = ((wanted[:, None] - lab(base)[None]) ** 2).sum(axis=2)
    far_new = ((wanted[None] - lab(options)[:, None]) ** 2).sum(axis=2)
    best = np.repeat(before[None], len(options), axis=0)
    for size in range(min(3, len(base)) + 1):
        for group in map(list, combinations(range(len(base)), size)):
            part, fits = np.ones((len(options), len(colors), 1)), np.ones(best.shape, bool)
            if size:
                sides = points[group][None] - new[:, None]
                rest = (light[None] - new[:, None]) @ np.linalg.pinv(sides)
                part = np.concatenate([1 - rest.sum(axis=2, keepdims=True), rest], axis=2)
                fits = (part > -1e-9).all(axis=2) & (np.linalg.svd(sides, compute_uv=False)[:, -1:] > 1e-3)
            row, column = np.nonzero(fits)
            if not len(row):
                continue
            part = np.clip(part[row, column], 0, 1)
            made = part[:, :1] * new[row] + part[:, 1:] @ points[group]
            cost = ((lab(encoded(made)) - wanted[column]) ** 2).sum(axis=1)
            cost += CALM * (part[:, 0] * far_new[row, column] + (part[:, 1:] * far[column][:, group]).sum(axis=1))
            best[row, column] = np.minimum(best[row, column], cost)
    return best


def choose(rgb, seen, garment, most):
    """Pick inks one by one, each time the one that brings the mixes closest to the picture."""
    colors, size, vivid = _sample(rgb, seen)
    weight = np.sqrt(size) / np.sqrt(size).sum()        # small bright details count for more than their area
    options = [*colors, *vivid, np.full(3, 0.07), np.ones(3)]
    options = np.array([c for c in options if np.linalg.norm(lab(c) - lab(garment)) > SAME])
    if not len(options):
        return []

    def best(kept):
        base = np.array([garment, *kept])
        costs = _with_one_more(colors, mix(colors, base)[2], base, options)
        scores = np.sqrt(costs) @ weight
        return options[scores.argmin()], scores.min()

    inks, now = [], np.sqrt(mix(colors, garment[None])[2]) @ weight
    while len(inks) < most:
        ink, score = best(inks)
        if now - score < 0.35:
            break
        inks, now = [*inks, ink], score
    for spot in range(len(inks) if len(inks) > 1 else 0):       # an early pick may be poor once the others are there
        ink, score = best(inks[:spot] + inks[spot + 1:])
        if score < now - 1e-6:
            inks[spot], now = ink, score
    return inks


def posterize(rgb, seen, garment, most):
    """The inks for a picture with shades that has to be printed without any."""
    colors, size, _ = _sample(rgb, seen)
    centers, _ = vq.kmeans2(np.repeat(lab(colors), np.ceil(size / size.max() * 50).astype(int), axis=0),
                            min(most, len(colors)), minit="++", seed=1)
    inks = [c for c in np.clip(color.lab2rgb(centers), 0, 1) if np.linalg.norm(lab(c) - lab(garment)) > SAME]
    return inks


WEAK = 0.55         # how much of its own colour an ink keeps on dark fabric without a white base


def _over_white(table, palette, light):
    """Change the mixes for dark fabric, where halftone dots of white lie below those of the light inks.

    The two do not land on each other, so white shows in the gaps, and ink beside the white looks dull. For each
    amount of white the other inks are adjusted for both, and the amount that comes closest is kept."""
    points, ground = linear(palette), linear(palette[0])
    white = int(np.argmin(np.where(light, np.linalg.norm(lab(palette) - (100, 0, 0), axis=1), np.inf)))
    white = white if np.linalg.norm(lab(palette[white]) - (100, 0, 0)) < 12 else None
    wanted, total = lab(encoded(table @ points)), table[:, light].sum(axis=1)

    def adjust(amount):
        """The mixes for this amount of white, and how well they match."""
        kept = WEAK + (1 - WEAK) * amount
        made = table.copy()
        made[:, light] /= kept
        if white is not None:       # the gaps already give some of the white
            made[:, white] = 0
            bare = np.maximum(1 - made[:, 1:].sum(axis=1), 0)
            extra = np.maximum(table[:, white] - amount * bare, 0) / max(kept - amount, 1e-6)
            made[:, white] = np.minimum(extra, 2 * table[:, white]) if amount < 0.99 else table[:, white]
        dark = made[:, ~light][:, 1:].sum(axis=1)
        made[:, light] *= np.minimum((1 - dark) / np.maximum(made[:, light].sum(axis=1), 1e-9), 1)[:, None]
        made[:, 0] = np.maximum(1 - made[:, 1:].sum(axis=1), 0)
        seen = made[:, ~light][:, 1:] @ points[~light][1:] + kept * (made[:, light] @ points[light])
        seen += (1 - kept) * made[:, light].sum(axis=1)[:, None] * ground
        seen += made[:, :1] * (amount + (1 - amount) * ground)
        cost = ((lab(encoded(seen)) - wanted) ** 2).sum(axis=1) + 4 * (1 - amount) * total
        cost += 5 * CALM * made[:, 0] * amount * ((wanted - (100, 0, 0)) ** 2).sum(axis=1)     # white specks in the dark
        return made, cost

    best, mixes, below = np.full(len(table), np.inf), table.copy(), np.zeros(len(table))
    for amount in np.linspace(0, 1, 51):
        made, cost = adjust(amount)
        wins = cost < best
        best[wins], mixes[wins], below[wins] = cost[wins], made[wins], amount
    return mixes, below


def shares(rgb, palette, light=None):
    """How much of each palette colour every pixel needs, by way of a table, as one plane per colour. With the light
    inks marked, one more plane is the white base below them."""
    steps = np.linspace(0, 1, GRID)
    table, _, _ = mix(np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1).reshape(-1, 3), palette)
    alone = np.eye(len(palette))
    if light is not None:
        table, below = _over_white(table, palette, light)
        table, alone = np.column_stack([table, below]), np.column_stack([alone, light])
    table = table.reshape(GRID, GRID, GRID, -1).astype(np.float32)
    tones = lab(palette)
    out = np.empty((table.shape[-1], *rgb.shape[:2]), np.float32)
    for top in range(0, rgb.shape[0], 256):
        strip = rgb[top:top + 256].astype(np.float32) / 255
        spot = np.moveaxis(strip, 2, 0) * (GRID - 1)
        planes = np.stack([ndimage.map_coordinates(table[..., i], spot, order=1, mode="nearest")
                           for i in range(len(out))])
        # A colour that is an ink itself has to print solid, without pinholes.
        off = np.linalg.norm(color.rgb2lab(strip)[None] - tones[:, None, None], axis=3)
        pure = np.clip((4 - off.min(axis=0)) / 2.5, 0, 1)
        planes *= 1 - pure
        planes += pure * np.moveaxis(alone[off.argmin(axis=0)], 2, 0)
        out[:, top:top + 256] = planes
    return out


def _distance(rgb, tones):
    off = np.empty((len(tones), *rgb.shape[:2]), np.float32)
    for top in range(0, rgb.shape[0], 256):
        strip = color.rgb2lab(rgb[top:top + 256].astype(np.float32) / 255)
        off[:, top:top + 256] = np.linalg.norm(strip[None] - tones[:, None, None], axis=3)
    return off


def nearest(rgb, palette):
    """One palette colour per pixel. The blurred rim between two colours joins one of them, not a third colour
    that happens to lie between the two."""
    off = _distance(rgb, lab(palette))
    label = off.argmin(axis=0)
    around = np.stack([ndimage.maximum_filter((label == i) & (off[i] < 4), 5) for i in range(len(palette))])
    y, x = np.nonzero(~_calm(rgb))
    pixel, first, near = rgb[y, x] / 255, label[y, x], around[:, y, x]
    closest, joined = np.full(len(y), 0.06), first.copy()
    for i, j in combinations(range(len(palette)), 2):
        line = palette[j] - palette[i]
        along = np.clip((pixel - palette[i]) @ line / (line @ line), 0, 1)
        away = np.linalg.norm(pixel - palette[i] - along[:, None] * line, axis=1)
        rim = near[i] & near[j] & (first != i) & (first != j) & (away < closest)
        joined[rim] = np.where(along[rim] < 0.5, i, j)
        closest[rim] = away[rim]
    label[y, x] = joined
    return label


def refine(rgb, label, palette):
    """The same choice on an enlarged picture: the blurred rims now place the outline between the pixels."""
    height, width = rgb.shape[:2]
    rows = np.arange(height) * label.shape[0] // height
    columns = np.arange(width) * label.shape[1] // width
    off = _distance(rgb, lab(palette))
    for i in range(len(palette)):
        off[i][~ndimage.maximum_filter(label == i, 3)[rows][:, columns]] = np.inf
    return off.argmin(axis=0)
