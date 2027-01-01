"""Lift ink, such as a signature, a stamp or a handwritten note, off a photo of paper onto a transparent background."""
import os
import re

import cv2
import numpy as np

import photos

MOST = 50_000_000                   # pixels: a 50-megapixel phone photo
FLOOR = 31                          # of 255: the least darkening that counts as ink; below it is paper grain and noise
STEEP = 0.15                        # paper that changes brightness this much between neighbours is an edge, not paper
BLUE = "#1f3a93"                    # the blue of a ballpoint pen


class Unsuitable(ValueError):
    """A photo with no ink to lift, or no paper to lift it from."""


def colour(value):
    """None to keep the ink's own colour, else the (blue, green, red) to paint it."""
    name = str(value if value is not None else "keep").strip().lower()
    name = {"black": "#000000", "blue": BLUE}.get(name, name)
    if name == "keep":
        return None
    if not re.fullmatch(r"#[0-9a-f]{6}", name):
        raise ValueError(f"color {value!r} is not keep, black, blue or a colour such as #1f3a93")
    return tuple(int(name[at:at + 2], 16) for at in (5, 3, 1))


def _yes(value, default):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)


def paper(picture):
    """How the bare paper looks under every pixel, shadows and all, and where the paper ends or a hard shadow falls.

    Every stroke is covered by the paper around it, so ink of any colour stands out against the paper it is on."""
    high, wide = picture.shape[:2]
    scale = min(1.0, 512 / min(high, wide))
    small = cv2.resize(picture, (max(1, round(wide * scale)), max(1, round(high * scale))),
                       interpolation=cv2.INTER_AREA)
    size = max(3, min(small.shape[:2]) // 12 | 1)               # wider than any pen stroke, narrower than a shadow
    shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    bare = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, shape), size)
    light = np.maximum(bare.mean(axis=2, dtype=np.float32), 1.0)
    change = cv2.morphologyEx(light, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) / light
    edge = cv2.dilate((change > STEEP).astype(np.uint8), np.ones((5, 5), np.uint8))
    bare = cv2.GaussianBlur(bare, (0, 0), 1.0)
    return (cv2.resize(bare, (wide, high), interpolation=cv2.INTER_LINEAR),
            cv2.resize(edge, (wide, high), interpolation=cv2.INTER_NEAREST).view(bool))


def darkness(picture, bare):
    """How much of the light the ink takes away, from 0 on bare paper to 255 for black, in its darkest colour, and how
    much light that is next to the whitest paper in the photo.

    The first finds ink in a shadow; the second keeps the grain of a dark table, which takes away much of very little
    light, from looking like ink."""
    least, most = None, None
    for channel in range(3):
        ratio = cv2.divide(picture[..., channel], bare[..., channel], scale=255)
        least = ratio if least is None else np.minimum(least, ratio, out=least)
        lost = cv2.subtract(bare[..., channel], picture[..., channel])
        most = lost if most is None else np.maximum(most, lost, out=most)
    white = max(1.0, float(np.percentile(bare[::7, ::7].max(axis=2), 95)))
    return np.subtract(255, least, out=least), cv2.convertScaleAbs(most, alpha=255.0 / white)


def thickness(mask):
    """How wide the strokes in a mask are, in pixels."""
    if not mask.any():
        return 1.0
    inside = cv2.distanceTransform(mask.view(np.uint8), cv2.DIST_L2, 3)
    return max(1.0, 2.0 * float(np.percentile(inside[mask], 90)))


def _lines(strong, weak, dark, pen):
    """Take straight lines, such as ruled paper or a signing line, out of both masks, keeping strokes that cross them.
    Of a line printed paler than the ink, only the ink on it stays.

    Returns how many lines were taken out."""
    high, wide = strong.shape
    longest = max(40, wide // 2)
    found = cv2.HoughLinesP(weak.view(np.uint8) * np.uint8(255), 1, np.pi / 1440, max(20, longest // 2),
                            minLineLength=longest, maxLineGap=max(3, round(pen * 2)))      # rules print paler than ink
    bands = np.zeros((high, wide), np.uint8)
    for x1, y1, x2, y2 in ([] if found is None else found[:, 0].astype(int)):
        if abs(y2 - y1) <= abs(x2 - x1) * np.tan(np.radians(15)):        # within 15 degrees of level
            thick = round(_across(weak, x1, y1, x2, y2)) + 3
            (x1, y1), (x2, y2) = _follow(weak, (x1, y1), (x2, y2), thick, max(3, round(pen * 2)))
            cv2.line(bands, (x1, y1), (x2, y2), 1, thickness=thick)
    count, labels = cv2.connectedComponents(bands, connectivity=8)
    full = float(np.percentile(dark[strong], 75)) if strong.any() else 255.0     # how dark the pen writes
    for line in range(1, count):
        band = labels == line
        rim = cv2.dilate(band.view(np.uint8), np.ones((5, 1), np.uint8)).view(bool) & ~band
        crossed = (rim & strong).any(axis=0)            # columns where a stroke reaches the line from above or below
        across = int(np.median(band.sum(axis=0)[band.any(axis=0)]))
        # a slanting stroke meets the line above in some columns and leaves it below in others: keep those in between
        crossed = cv2.morphologyEx(crossed.astype(np.uint8)[None, :], cv2.MORPH_CLOSE,
                                   np.ones((1, 2 * across + 1), np.uint8))[0].view(bool)
        gone = band & ~crossed[None, :]
        printed = float(np.median(dark[gone & weak])) if (gone & weak).any() else full
        if printed < 0.75 * full:
            # a line printed paler than the ink: keep whatever is clearly darker than it, also a stroke that runs
            # along the line for a while, as an underline does
            gone = band & (dark < printed + 0.3 * (255 - printed))
        strong &= ~gone
        weak &= ~gone
    return count - 1


def _follow(weak, start, end, thick, gap):
    """Carry a line found in the clear ink on along the faint ink, to where it really ends, such as into a shadow."""
    (x1, y1), (x2, y2) = sorted([start, end])
    slope, high, wide, half = (y2 - y1) / (x2 - x1), weak.shape[0], weak.shape[1], thick // 2 + 1

    def onward(x, step):
        last, missed = x, 0
        while 0 <= x + step < wide and missed <= gap:
            x += step
            y = round(y1 + slope * (x - x1))
            if weak[max(0, y - half):min(high, y + half + 1), x].any():
                last, missed = x, 0
            else:
                missed += 1
        return last

    left, right = onward(x1, -1), onward(x2, 1)
    return (left, round(y1 + slope * (left - x1))), (right, round(y1 + slope * (right - x1)))


def _across(mask, x1, y1, x2, y2):
    """How thick the line between two points is, measured straight down through it."""
    runs = []
    for step in np.linspace(0.0, 1.0, 25):
        x, y = round(x1 + (x2 - x1) * step), round(y1 + (y2 - y1) * step)
        if not mask[y, x]:
            continue
        top, bottom = y, y
        while top > 0 and mask[top - 1, x]:
            top -= 1
        while bottom < mask.shape[0] - 1 and mask[bottom + 1, x]:
            bottom += 1
        runs.append(bottom - top + 1)
    return float(np.median(runs)) if runs else 1.0


def _ink(weak, strong):
    """The marks that are ink: faint pixels joined to clear ink, less specks and patches far thicker than the pen that
    are no ink, such as a strip of table cut by the edge of the photo, or a corner of the paper in the shade."""
    high, wide = weak.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(weak.view(np.uint8), connectivity=8)
    kept = np.zeros(count, bool)
    kept[np.unique(labels[strong])] = True
    kept[0] = False
    left, top = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    right, bottom = left + stats[:, cv2.CC_STAT_WIDTH], top + stats[:, cv2.CC_STAT_HEIGHT]
    cut = (left == 0) | (top == 0) | (right == wide) | (bottom == high)
    inner = kept & ~cut
    pen = thickness(strong & (inner if inner.any() else kept)[labels])
    for mark in np.nonzero(kept)[0]:
        if max(right[mark] - left[mark], bottom[mark] - top[mark]) <= 3 * pen:
            continue                                                    # too small to be thicker than three pens
        box = np.s_[top[mark]:bottom[mark], left[mark]:right[mark]]
        own = labels[box] == mark
        solid = cv2.morphologyEx(own.view(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).view(bool)
        if thickness(solid) > 3 * pen and (cut[mark] or strong[box][own].mean() < 0.5):
            kept[mark] = False                          # cut by the photo's edge, or mostly faint: not a blot of ink
    kept &= stats[:, cv2.CC_STAT_AREA] >= max(4.0, 0.5 * pen * pen)     # specks smaller than a dot of the pen
    return kept[labels], pen


def lift(path, settings, out_dir):
    paint = colour(settings.get("color"))
    margin = int(settings.get("margin", 16))
    if not 0 <= margin <= 1000:
        raise ValueError("margin must be from 0 to 1000 pixels")
    sensitivity = float(settings.get("sensitivity", 0.5))
    if not 0.0 <= sensitivity <= 1.0:
        raise ValueError("sensitivity must be from 0 to 1")
    picture, icc = photos.read(path)
    high, wide = picture.shape[:2]
    if high * wide > MOST:
        raise ValueError(f"the photo is {high * wide / 1e6:.0f} million pixels; the most is "
                         f"{MOST // 1_000_000} million. "
                         "Make it smaller first")
    bare, edge = paper(picture)
    dark, depth = darkness(picture, bare)
    otsu, _ = cv2.threshold(dark, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    clear = min(250.0, max(otsu, FLOOR) * 2.0 ** ((0.5 - sensitivity) * 2))
    weak = dark >= clear / 2
    strong = (dark >= clear) & (depth >= FLOOR) & ~edge
    del edge, depth
    lines = _lines(strong, weak, dark, thickness(strong)) if _yes(settings.get("lines"), False) else 0
    ink, pen = _ink(weak, strong)
    del weak
    if not ink.any():
        raise Unsuitable(f"no ink was found in {os.path.basename(path)}. Photograph it in good light with the paper "
                         "filling most of the picture, or raise sensitivity for faint pencil")
    if ink.mean() > 0.4:
        raise Unsuitable("most of the picture came out as ink. Photograph dark ink on light paper, with the paper "
                         "filling most of the picture")

    if _yes(settings.get("crop"), True):
        rows, columns = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
        top, bottom = max(0, rows[0] - margin), min(high, rows[-1] + 1 + margin)
        left, right = max(0, columns[0] - margin), min(wide, columns[-1] + 1 + margin)
    else:
        top, left, bottom, right = 0, 0, high, wide
    window = np.s_[top:bottom, left:right]
    dark, ink, strong = dark[window].astype(np.float32), ink[window], strong[window]
    core = ink & strong
    full = float(np.percentile(dark[core], 75)) if core.any() else clear      # how dark the pen writes when it is full
    alpha = np.clip((dark - clear / 2) / max(full - clear / 2, 1.0), 0.0, 1.0)
    alpha[~ink] = 0.0

    if paint is None:
        # how much light each pixel lets through, as it would look on white paper, then the colour that looks like
        # that at this alpha; averaged over the stroke so the colour stays clean where the ink is thin
        through = np.clip(picture[window].astype(np.float32) / np.maximum(bare[window], 1).astype(np.float32), 0, 1)
        tint = 255.0 * (through - (1.0 - alpha[..., None])) / np.maximum(alpha[..., None], 1e-3)
        weight = alpha * alpha
        blur = max(1.0, pen / 2)
        spread = cv2.GaussianBlur(weight, (0, 0), blur)
        solid = alpha >= 0.99
        overall = np.median(tint[solid if solid.any() else alpha > 0], axis=0)
        tint = cv2.GaussianBlur(tint * weight[..., None], (0, 0), blur) / np.maximum(spread, 1e-6)[..., None]
        tint[spread < 1e-4] = overall                       # away from the ink, its colour, so edges never show a halo
        tint = np.clip(tint, 0, 255)
    else:
        overall = np.array(paint, np.float32)
        tint = np.broadcast_to(overall, alpha.shape + (3,))

    lifted = np.dstack([np.rint(tint).astype(np.uint8), np.rint(alpha * 255).astype(np.uint8)])
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "signature.png")
    photos.write(out, lifted, icc if paint is None else None)       # a chosen colour is sRGB, whatever the photo is
    blue, green, red = (int(round(float(c))) for c in np.clip(overall, 0, 255))
    return {"path": out, "format": "png", "props": {
        "format": "png", "width": int(lifted.shape[1]), "height": int(lifted.shape[0]),
        "ink": f"#{red:02x}{green:02x}{blue:02x}", "box": [int(left), int(top), int(right - left), int(bottom - top)],
        "lines_removed": lines}}
