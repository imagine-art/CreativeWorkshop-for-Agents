"""Find how far a photo or scan leans, from its level and upright lines, and turn it straight."""
import math

import numpy as np
from scipy import ndimage
from skimage import feature, filters, transform

LONG_SIDE = 1024        # lines are looked for on a copy of at most this size
STEP = 0.1              # degrees between the tilts that are tried
WIDEST = 45             # beyond this a level line and an upright one cannot be told apart
CLEAR = 1.5             # the best tilt must gather this much more than a usual one to be believed
SMALL = 16              # a picture with a side under this has no lines to read
FEW = 60                # fewer edge points than this say nothing about lines


def _votes(points, tilts, upright):
    """For each tilt, how far the edge points gather into straight lines of that direction: 0 is no more than usual."""
    if points.sum() < FEW:
        return np.zeros(len(tilts))
    # A line that leans by t degrees is found at t for an upright one and at 90 + t for a level one.
    found, _, _ = transform.hough_line(points, theta=np.radians(tilts if upright else tilts + 90))
    found = found.astype(np.float64)
    # Points on one line fall in one place and their count is squared. Scattered points stay a low sum.
    gathered = ndimage.gaussian_filter1d((found * found).sum(axis=0), 1.0, mode="nearest")
    return gathered / np.median(gathered) - 1


def lean(gray, limit, lines):
    """The degrees the picture leans clockwise, or None when no clear lines tell."""
    if min(gray.shape) < SMALL:
        return None
    scale = LONG_SIDE / max(gray.shape)
    if scale < 1:
        gray = transform.rescale(gray, scale, anti_aliasing=True)
    edges = feature.canny(gray, sigma=1.5)
    down, across = filters.sobel_h(gray), filters.sobel_v(gray)
    level = edges & (np.abs(down) >= np.abs(across))        # brightness changes from top to bottom
    tilts = np.arange(-WIDEST, WIDEST + STEP / 2, STEP)
    votes = np.zeros(len(tilts))
    if lines in ("both", "level"):
        votes += _votes(level, tilts, upright=False)
    if lines in ("both", "upright"):
        votes += _votes(edges & ~level, tilts, upright=True)
    allowed = np.abs(tilts) <= limit + STEP / 2
    best = int(np.argmax(np.where(allowed, votes, -np.inf)))
    if votes[best] < CLEAR:
        return None
    beside = [i for i in (best - 1, best + 1) if 0 <= i < len(tilts)]
    if len(beside) < 2 or not all(allowed[i] for i in beside):
        if max(votes[i] for i in beside) > votes[best]:
            return None                                     # still rising at the limit: the lines lean further
        return float(tilts[best])
    # The three highest points lie on a curve whose top is between the steps.
    before, here, after = votes[best - 1], votes[best], votes[best + 1]
    bend = before - 2 * here + after
    shift = 0.0 if bend == 0 else 0.5 * (before - after) / bend
    return float(tilts[best] + max(-0.5, min(0.5, shift)) * STEP)


def _inner(width, height, degrees):
    """The largest upright frame of the same shape that holds no empty corner after turning."""
    turn = math.radians(abs(degrees))
    part = min(width / (width * math.cos(turn) + height * math.sin(turn)),
               height / (width * math.sin(turn) + height * math.cos(turn)))
    return max(1, math.floor(width * part)), max(1, math.floor(height * part))


def level(rgb, alpha, degrees, corners):
    """Undo a clockwise lean of the given degrees by turning the other way. Returns the colours and the opacity."""
    height, width = rgb.shape[:2]
    opacity = np.ones((height, width)) if alpha is None else alpha
    # Weight colours by opacity while pixels are mixed, or hidden colours show along every edge.
    planes = np.dstack([rgb * opacity[..., None], opacity]).astype(np.float32)     # half the memory of a large photo
    # Past the border the picture is empty, mirrored, or for a crop repeated, so that nothing dark is mixed in.
    grow, edge = corners == "transparent", {"transparent": "constant", "mirror": "reflect"}.get(corners, "edge")
    turned = transform.rotate(planes, degrees, resize=grow, order=3, mode=edge, cval=0.0, preserve_range=True)
    if corners == "crop":
        wide, high = _inner(width, height, degrees)
        left, top = (width - wide) // 2, (height - high) // 2
        turned = turned[top:top + high, left:left + wide]
    turned = np.clip(turned, 0.0, 1.0)
    opacity = turned[..., 3:]
    colours = np.divide(turned[..., :3], opacity, out=np.zeros_like(turned[..., :3]), where=opacity > 1e-6)
    return np.clip(colours, 0.0, 1.0), opacity[..., 0]
