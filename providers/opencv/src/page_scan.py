"""Turn a photo of a page into a flat, clean scan.

A page photographed with a phone lies crooked in the picture, is wider at the near end than at the far one, and is
lit unevenly. This finds the four corners of the page, pulls it into a rectangle of the shape the paper has, and evens
out the light on it, the way a scanning app does.
"""
import math
import os
import re

import cv2
import numpy as np

import photos
import portrait

SMALL = 640         # the page is looked for in the photo made this many dots long
FINE = 1600         # and its edges are placed in the photo made this many dots long
LEAST = 0.04        # a page fills at least this share of the photo
CLOSE = 0.02        # gaps this share of the photo wide are closed: letters, rules and stamps are part of the paper
EDGE = 3            # a corner this many dots from the rim of the small photo lies on the rim
FAINT = 4.0         # across the weakest edge of a page the picture is still this many shades (of 255) lighter or darker
BESIDE = (3, 7)     # measured from this many to this many dots beside the edge in the small photo
DARK_LEAST = 0.3    # a page darker than the table fills this much: a smaller dark shape is a picture on the page
SNAP = 0.012        # an edge is placed within this share of the length of the photo of where it was first seen
SHAPES = {"a4": 2 ** 0.5, "letter": 11 / 8.5, "legal": 14 / 8.5, "square": 1.0}
NEAR = 0.035        # a page this close to a standard shape is taken to have it
LARGEST = 8192      # dots along the longer side of the scan
LOOKS = ("clean", "original", "gray", "black-and-white")
GRID = 48           # the light on the page is measured in squares this many to the longer side
PLAIN = 0.9         # blank paper in the open is at least this bright, compared with the lightest paper around it
LEVEL = 0.6         # opposite sides less than this many degrees apart run level: where they would meet cannot be told
STEEP = 0.2         # opposite sides of the page differ by this share in the photo: it was seen at a steep slant
SHADE = 0.45        # and paper in a shadow at least this bright
HARD = 0.5          # the edge of a shadow does less than this share of its darkening from one dot to the next
TINT = 0.3          # light this far from neutral is taken out; stronger colour is the colour of the paper
ALIKE = 0.06        # blank paper is this close to one colour all over the page


class NoPage(ValueError):
    """The corners given do not describe a page."""


def _meet(first, second):
    """Where two lines cross, each given as a point and a direction, or None if they run side by side."""
    (px, py, dx, dy), (qx, qy, ex, ey) = first, second
    across = dx * ey - dy * ex
    if abs(across) < 1e-9:
        return None
    along = ((qx - px) * ey - (qy - py) * ex) / across
    return px + along * dx, py + along * dy


def _sides(corners):
    """The four sides of an outline as lines: a point on each and its direction."""
    lines = []
    for at in range(len(corners)):
        (x0, y0), (x1, y1) = corners[at], corners[(at + 1) % len(corners)]
        lines.append((x0, y0, x1 - x0, y1 - y0))
    return lines


def _along_rim(start, end, wide, high):
    """Whether a stretch from one point to another runs along the rim of the photo."""
    (x0, y0), (x1, y1) = start, end
    return bool((x0 <= EDGE and x1 <= EDGE) or (y0 <= EDGE and y1 <= EDGE)
                or (x0 >= wide - 1 - EDGE and x1 >= wide - 1 - EDGE) or (y0 >= high - 1 - EDGE and y1 >= high - 1 - EDGE))


def _four(outline, wide, high):
    """The four-sided shape an outline has, or None. A folded corner or a rounded one is not a side: the four longest
    stretches are, and where they would meet are the corners, also when one lies under a fold. Where the page runs
    out of the photo, the rim of the photo is not a side of it either, as long as four others show: the corner
    that is out of sight is where those meet."""
    around = cv2.arcLength(outline, True)
    points = cv2.approxPolyDP(outline, 0.012 * around, True).reshape(-1, 2).astype(np.float64)
    if len(points) < 4:
        return None
    lines = _sides(points)
    while len(lines) > 4:
        lengths = [math.hypot(line[2], line[3]) for line in lines]
        rim = [at for at, line in enumerate(lines)
               if _along_rim(line[:2], (line[0] + line[2], line[1] + line[3]), wide, high)]
        lines.pop(min(rim, key=lambda at: lengths[at]) if rim else int(np.argmin(lengths)))
    corners = [_meet(lines[at - 1], lines[at]) for at in range(4)]
    if any(corner is None for corner in corners):
        return None
    return np.array(corners, np.float64)


def _ordered(corners):
    """The corners clockwise from the one at the top left, as the photo shows them."""
    corners = np.asarray(corners, np.float64)
    middle = corners.mean(0)
    turn = np.arctan2(corners[:, 1] - middle[1], corners[:, 0] - middle[0])
    corners = corners[np.argsort(turn)]                 # clockwise on a screen, where y grows downwards
    first = int(np.argmin(corners.sum(1)))
    return np.roll(corners, -first, 0)


def _sane(corners, wide, high):
    """Whether four corners can be a page: a shape without dents, large enough, with no corner far outside."""
    if not cv2.isContourConvex(corners.astype(np.float32).reshape(-1, 1, 2)):
        return False
    if cv2.contourArea(corners.astype(np.float32)) < LEAST * wide * high:
        return False
    reach = 0.25 * max(wide, high)
    if (corners < -reach).any() or (corners[:, 0] > wide + reach).any() or (corners[:, 1] > high + reach).any():
        return False
    lengths = [math.hypot(*(corners[at] - corners[at - 1])) for at in range(4)]
    if min(lengths) < 0.2 * max(lengths) or min(lengths[0] / lengths[2], lengths[2] / lengths[0]) < 0.4:
        return False
    if min(lengths[1] / lengths[3], lengths[3] / lengths[1]) < 0.4:
        return False
    for at in range(4):
        one, two = corners[at - 1] - corners[at], corners[(at + 1) % 4] - corners[at]
        angle = math.degrees(math.acos(np.clip(np.dot(one, two) / (np.linalg.norm(one) * np.linalg.norm(two)), -1, 1)))
        if not 40 <= angle <= 140:
            return False
    return True


def _across(gray, corners, steps=60):
    """How much lighter the picture is just inside each side of an outline than just outside it: over the whole
    side, over the weakest sixth of it, and at the weaker of its two ends. The edge of a page is a step from the
    table to the paper that runs from corner to corner. A line drawn on the page or a joint in the table has the
    same on both sides, and a line that only passes through has nothing beside it further on. None for a side of
    which too little is in the photo to tell."""
    high, wide = gray.shape
    middle = corners.mean(0)
    found = []
    for at in range(4):
        start, end = corners[at], corners[(at + 1) % 4]
        along = end - start
        length = np.linalg.norm(along)
        inward = np.array([-along[1], along[0]]) / max(length, 1e-9)
        if np.dot(middle - start, inward) < 0:
            inward = -inward
        spots = start + np.linspace(0.03, 0.97, steps)[:, None] * along
        bands = []
        for way in (1, -1):
            depth = way * np.arange(BESIDE[0], BESIDE[1] + 1)
            xs = np.rint(spots[:, None, 0] + depth[None, :] * inward[0]).astype(int)
            ys = np.rint(spots[:, None, 1] + depth[None, :] * inward[1]).astype(int)
            inside = (xs >= 0) & (xs < wide) & (ys >= 0) & (ys < high)
            total = np.where(inside, gray[np.clip(ys, 0, high - 1), np.clip(xs, 0, wide - 1)], 0.0).sum(1)
            bands.append(np.where(inside.any(1), total / np.maximum(inside.sum(1), 1), np.nan))
        step = bands[0] - bands[1]
        step = step[~np.isnan(step)]            # where the side runs out of the photo there is nothing to measure
        if len(step) < 0.4 * steps:
            found.append(None)
            continue
        ranked = np.sort(step)
        # A table with a pattern has the colour of the paper in places: the middle four fifths of what is measured
        # along the side say how high the step is.
        whole = float(ranked[len(step) // 10:len(step) - len(step) // 10].mean())
        parts = [float(part.mean()) for part in np.array_split(step, 6)]
        ends = [float(step[:len(step) // 9].mean()), float(step[-(len(step) // 9):].mean())]
        found.append((whole, min(parts) if whole > 0 else max(parts), min(ends) if whole > 0 else max(ends)))
    return found


def _on_rim(corners, wide, high):
    """Which sides of an outline run along the rim of the photo: the page goes on beyond it there."""
    return [_along_rim(corners[at], corners[(at + 1) % 4], wide, high) for at in range(4)]


def _runs_out(gray, corners, rims, way, step):
    """Whether the page goes on beyond the photo at each side of an outline that lies on the rim: the paper then
    reaches the rim, so what is next to the rim there looks like the page and not like the table."""
    high, wide = gray.shape
    cover = np.zeros((high, wide), np.uint8)
    cv2.fillConvexPoly(cover, np.rint(corners).astype(np.int32), 255)
    paper = float(np.median(gray[cover > 0]))
    middle = corners.mean(0)
    for at in range(4):
        if not rims[at]:
            continue
        start, end = corners[at], corners[(at + 1) % 4]
        along = end - start
        inward = np.array([-along[1], along[0]]) / max(np.linalg.norm(along), 1e-9)
        if np.dot(middle - start, inward) < 0:
            inward = -inward
        spots = start + np.linspace(0.08, 0.92, 60)[:, None] * along + inward * (BESIDE[0] + BESIDE[1]) / 2
        xs = np.clip(np.rint(spots[:, 0]).astype(int), 0, wide - 1)
        ys = np.clip(np.rint(spots[:, 1]).astype(int), 0, high - 1)
        like_table = way * (paper - gray[ys, xs]) > step / 2
        if like_table.mean() > 0.25:
            return False
    return True


def _outlines(small):
    """Outlines of everything in the small photo that could be the page."""
    high, wide = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    light = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.5)
    colour = cv2.GaussianBlur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (0, 0), 1.5)
    views = [light, np.clip(light - 2 * colour, 0, 255), np.clip(255 - 4 * colour, 0, 255), lab[..., 1], lab[..., 2]]
    # A cloth with a pattern is one colour from far away, and so is a page with writing on it.
    for far in (5, 10):
        views += [cv2.GaussianBlur(views[0], (0, 0), far), cv2.GaussianBlur(views[1], (0, 0), far)]
    masks = []
    for view in views:
        view = view.astype(np.uint8)
        _, mask = cv2.threshold(view, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        masks += [mask, 255 - mask]
    # What is closed in by edges, whatever its colour.
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    soft = cv2.GaussianBlur(small, (0, 0), 1.2)
    for low, top in ((40, 100), (12, 30)):      # strong edges, and the faint ones of white paper on a white table
        edges = cv2.Canny(gray, low, top)
        for channel in cv2.split(soft):
            edges |= cv2.Canny(channel, low, top)
        walls = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        count, areas, facts, _ = cv2.connectedComponentsWithStats(255 - walls, connectivity=4)
        for number in range(1, count):
            if facts[number, cv2.CC_STAT_AREA] >= LEAST * wide * high / 4:
                masks.append(np.where(areas == number, 255, 0).astype(np.uint8))
    gap = max(3, int(CLOSE * max(wide, high))) | 1
    closing = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
    opening = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap // 2 | 1, gap // 2 | 1))
    for mask in masks:
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, closing), cv2.MORPH_OPEN, opening)
        shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for shape in shapes:
            if cv2.contourArea(shape) >= LEAST * wide * high:
                yield cv2.convexHull(shape)


def _slope(gray):
    gray = gray.astype(np.float32)
    return cv2.Scharr(gray, cv2.CV_32F, 1, 0) / 16, cv2.Scharr(gray, cv2.CV_32F, 0, 1) / 16


def _place(slope, corners, signs, rims, reach):
    """Put each side of an outline on the edge in the picture next to it: the line through the strongest change
    across it within reach. A side that runs along the rim of the photo stays there. `signs` says for each side
    whether the inside is the lighter one (1), the darker one (-1), or either (0)."""
    high, wide = slope[0].shape
    middle = corners.mean(0)
    lines = []
    steps = np.arange(-reach, reach + 1)
    for at in range(4):
        start, end = corners[at], corners[(at + 1) % 4]
        along = end - start
        length = np.linalg.norm(along)
        line = (start[0], start[1], along[0], along[1])
        if rims[at] or length < 8:
            lines.append(line)
            continue
        inward = np.array([-along[1], along[0]]) / length
        if np.dot(middle - start, inward) < 0:
            inward = -inward
        spots = start + np.linspace(0.06, 0.94, 64)[:, None] * along
        xs = np.rint(spots[:, None, 0] + steps[None, :] * inward[0]).astype(int)
        ys = np.rint(spots[:, None, 1] + steps[None, :] * inward[1]).astype(int)
        inside = (xs >= 1) & (xs < wide - 1) & (ys >= 1) & (ys < high - 1)
        xs, ys = np.clip(xs, 0, wide - 1), np.clip(ys, 0, high - 1)
        change = slope[0][ys, xs] * inward[0] + slope[1][ys, xs] * inward[1]
        change = np.abs(change) if signs[at] == 0 else change * signs[at]
        change = np.where(inside, change, -1.0)
        if signs[at] == 0:
            # Which of several edges near the side is meant is not known yet: the one most of the side agrees on.
            best = int(np.argmax(np.median(change, 0)))
            window = slice(max(0, best - 2), best + 3)
            pick = np.argmax(change[:, window], 1) + window.start
        else:
            pick = np.argmax(change, 1)
        strong = change[np.arange(len(pick)), pick] >= FAINT / 2
        if strong.sum() >= 12:
            placed = spots[strong] + steps[pick[strong], None] * inward
            vx, vy, x0, y0 = cv2.fitLine(placed.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            line = (float(x0), float(y0), float(vx), float(vy))
        lines.append(line)
    met = [_meet(lines[at - 1], lines[at]) for at in range(4)]
    if any(corner is None for corner in met):
        return corners
    met = np.array(met, np.float64)
    return met if _sane(met, wide, high) else corners


def _from_lines(small):
    """Outlines made of the long straight lines in the small photo, two by two. This finds a page whose edge is faint
    or broken in places, which nothing closes in all the way around."""
    high, wide = small.shape[:2]
    soft = cv2.GaussianBlur(small, (0, 0), 1.2)
    edges = cv2.Canny(cv2.cvtColor(soft, cv2.COLOR_BGR2GRAY), 12, 30)
    for channel in cv2.split(soft):
        edges |= cv2.Canny(channel, 12, 30)
    # Letters are short: what is left when the short pieces are gone is mostly the edges of things.
    count, areas, facts, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    long = np.zeros(count, np.uint8)
    long[1:] = np.where(np.maximum(facts[1:, cv2.CC_STAT_WIDTH], facts[1:, cv2.CC_STAT_HEIGHT]) >= 0.1 * min(wide, high), 255, 0)
    edges = long[areas]
    found = cv2.HoughLines(edges, 1, np.pi / 180, int(0.18 * min(wide, high)))
    if found is None:
        return
    kept = []
    for rho, theta in found[:, 0]:
        if rho < 0:
            rho, theta = -rho, theta - np.pi
        if all(abs(rho - other[0]) > 10 or abs(math.remainder(theta - other[1], 2 * np.pi)) > math.radians(6) for other in kept):
            kept.append((float(rho), float(theta)))
        if len(kept) == 12:
            break
    lines = [(rho * math.cos(theta), rho * math.sin(theta), -math.sin(theta), math.cos(theta)) for rho, theta in kept]
    centre = np.array([wide / 2, high / 2])

    def lean(first, second):
        return abs(math.remainder(math.atan2(first[3], first[2]) - math.atan2(second[3], second[2]), np.pi))

    def apart(first, second):
        normal = np.array([-first[3], first[2]])
        return abs(np.dot(np.array(second[:2]) - np.array(first[:2]), normal))

    pairs = [(a, b) for a in range(len(lines)) for b in range(a + 1, len(lines))
             if lean(lines[a], lines[b]) < math.radians(30) and apart(lines[a], lines[b]) > 0.2 * min(wide, high)]
    for one in range(len(pairs)):
        for two in range(one + 1, len(pairs)):
            (a, b), (c, d) = pairs[one], pairs[two]
            if len({a, b, c, d}) < 4 or lean(lines[a], lines[c]) < math.radians(45):
                continue
            corners = [_meet(lines[a], lines[c]), _meet(lines[c], lines[b]), _meet(lines[b], lines[d]), _meet(lines[d], lines[a])]
            if all(corner is not None for corner in corners):
                yield np.array(corners, np.float64)


def find(picture):
    """The four corners of the page in a photo, clockwise from the top left, in dots of the photo, or None when no
    page shows. `picture` is 8-bit BGR."""
    found = _find(picture)
    return None if found is None else found[0]


def _find(picture):
    """The corners of the page, and for each of its sides whether it is the rim of the photo, or None."""
    high, wide = picture.shape[:2]
    scale = SMALL / max(wide, high)
    small = cv2.resize(picture, (max(1, round(wide * scale)), max(1, round(high * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    soft = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    slope = _slope(soft)
    best = None
    seen = set()

    def weigh(corners):
        nonlocal best
        corners = _ordered(corners)
        if not _sane(corners, sw, sh):
            return
        rims = _on_rim(corners, sw, sh)
        if sum(rims) > 2:
            return                      # the photo itself, or a table that fills it
        corners = _ordered(_place(slope, corners, [0] * 4, rims, reach=10))
        key = tuple(np.rint(corners / 4).astype(int).ravel())
        if key in seen:
            return
        seen.add(key)
        rims = _on_rim(corners, sw, sh)
        if sum(rims) > 2:
            return
        changes = [change for change, rim in zip(_across(soft, corners), rims) if not rim]
        if any(change is None for change in changes):
            return
        one_way = {np.sign(change[0]) for change in changes}
        if len(one_way) > 1:
            return                      # a page is lighter than the table all around, or darker all around
        lighter = one_way.pop() > 0
        way = 1 if lighter else -1
        steps = [way * change[0] for change in changes]
        if min(steps) < FAINT or min(way * change[1] for change in changes) < FAINT / 2:
            return                      # an edge of the page runs from corner to corner
        if any(rims) and not _runs_out(soft, corners, rims, way, min(steps)):
            return                      # the table shows between the page and the rim: the page ends before it
        area = cv2.contourArea(corners.astype(np.float32)) / (sw * sh)
        if not lighter and area < DARK_LEAST:
            return                      # a picture or a dark box on the page, not a dark page
        # Paper is the lightest thing on most tables, and what lies on the page is smaller than the page: of all
        # that has four clear edges, the page is the largest light one. Its edges reach its corners, which those of
        # a shape made of three edges of the page and a joint in the table do not, and they are about as strong
        # as each other, which those of such a shape are not either.
        whole = min(way * change[2] for change in changes) >= FAINT / 2
        value = (lighter, whole, area * (min(steps) / max(steps)) ** 0.5 * (0.8 ** sum(rims)))
        if best is None or value > best[0]:
            best = (value, corners, 1 if lighter else -1, rims)

    for outline in _outlines(small):
        corners = _four(outline, sw, sh)
        if corners is not None:
            weigh(corners)
    for corners in _from_lines(small):
        weigh(corners)
    if best is None:
        return None
    _, corners, sign, rims = best
    scale = FINE / max(wide, high)
    if scale < 1:
        fine = cv2.resize(picture, (round(wide * scale), round(high * scale)), interpolation=cv2.INTER_AREA)
    else:
        fine, scale = picture, 1.0
    corners = corners * (fine.shape[1] / sw)
    slope = _slope(cv2.GaussianBlur(cv2.cvtColor(fine, cv2.COLOR_BGR2GRAY), (0, 0), 1.0))
    for reach in (int(SNAP * FINE), max(3, int(SNAP * FINE / 3))):
        corners = _place(slope, corners, [sign] * 4, rims, reach)
    return (corners / scale).astype(np.float64), rims


def slant(corners):
    """By what share the longer of two opposite sides of the page is longer than the shorter in the photo: 0 from
    straight above, more the flatter the page is seen."""
    top, right, bottom, left = (float(np.linalg.norm(corners[(i + 1) % 4] - corners[i])) for i in range(4))
    return max(max(top, bottom) / max(min(top, bottom), 1e-9), max(left, right) / max(min(left, right), 1e-9)) - 1


def level(corners):
    """Whether two opposite sides of the page run level with each other in the photo, so that they do not show
    where they would meet."""
    sides = [corners[(i + 1) % 4] - corners[i] for i in range(4)]
    apart = []
    for one, other in ((sides[0], sides[2]), (sides[1], sides[3])):
        cross = abs(float(one[0] * other[1] - one[1] * other[0]))
        apart.append(math.degrees(math.asin(min(1.0, cross / max(float(np.linalg.norm(one) * np.linalg.norm(other)), 1e-9)))))
    return min(apart) < LEVEL


def shape_of(corners, wide, high):
    """(how much taller than wide the page is, whether the photo told). A page seen at a slant is shortened one way
    more than the other, and the way its sides run together says by how much. That takes both pairs of sides. When
    one pair stays parallel or the corners are not placed well enough, the answer is the shape of the outline as it
    lies in the photo, which is too short along the slant. When one pair is all but parallel the answer is worked
    out, but a pixel more or less at a corner moves it, so it is not counted as told."""
    centre = np.array([wide / 2, high / 2])
    top_left, top_right, bottom_right, bottom_left = (np.append(corner - centre, 1.0) for corner in corners)
    flat = (np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])) / max(
        np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3]), 1e-9)
    m1, m2, m3, m4 = bottom_left, bottom_right, top_left, top_right
    below = np.dot(np.cross(m2, m4), m3), np.dot(np.cross(m3, m4), m2)
    if min(abs(below[0]), abs(below[1])) < 1e-9:
        return flat, False
    n2 = np.dot(np.cross(m1, m4), m3) / below[0] * m2 - m1
    n3 = np.dot(np.cross(m1, m4), m2) / below[1] * m3 - m1
    if abs(n2[2]) < 1e-7 or abs(n3[2]) < 1e-7:
        return flat, False              # one pair of sides does not run together, or neither does
    focal = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
    if not (0.4 * max(wide, high)) ** 2 <= focal <= (6 * max(wide, high)) ** 2:
        return flat, False              # no lens sees like that: the corners are not placed well enough to tell
    across = (n2[0] ** 2 + n2[1] ** 2) / focal + n2[2] ** 2
    down = (n3[0] ** 2 + n3[1] ** 2) / focal + n3[2] ** 2
    if not (across > 0 and down > 0 and 0.6 * flat <= math.sqrt(down / across) <= 1.7 * flat):
        return flat, False
    return math.sqrt(down / across), not level(corners)


def _light(page):
    """The light on the page: how bright blank paper is at each place, for each colour. `page` is float BGR, 0 to 1."""
    high, wide = page.shape[:2]
    scale = 480 / max(wide, high)
    small = cv2.resize(page, (max(8, round(wide * scale)), max(8, round(high * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    size = max(3, max(sw, sh) // GRID) | 1
    # Ink is darker than the paper around it and thinner than a square, so the lightest of each square is paper.
    paper = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    paper = cv2.medianBlur((paper * 255).astype(np.uint8), 5).astype(np.float32) / 255
    bright = np.clip(paper.max(2), 1e-3, None)
    # The light changes slowly over a page, so it is the smooth surface under its lightest parts, and a place far
    # darker than that surface is something printed.
    ys, xs = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xs, ys = xs / sw - 0.5, ys / sh - 0.5
    terms = np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys], -1).reshape(-1, 6)
    values, keep = bright.reshape(-1), np.ones(sw * sh, bool)
    surface = values
    for _ in range(4):
        fit, *_ = np.linalg.lstsq(terms[keep], values[keep], rcond=None)
        surface = terms @ fit
        keep = values >= PLAIN * surface
        if keep.sum() < 50:
            keep[:] = True
            break
    surface = np.clip(surface.reshape(sh, sw), 0.05, None)
    share = bright / surface
    plain = share >= PLAIN
    # Paper has one colour, the lamp another, and both are the same all over the page.
    colour = np.median((paper / bright[..., None])[plain], 0) if plain.any() else np.ones(3, np.float32)
    same = np.abs(paper / bright[..., None] - colour).max(2) <= ALIKE
    plain &= same
    # A shadow makes the paper darker and fades out at its edge. A grey box, a band behind a heading or the sky in
    # a printed photo is darker too, and ends at a line. Only what fades out is taken for light.
    dim = same & (share >= SHADE) & ~plain
    slope = np.hypot(*np.gradient(np.log(bright)))
    slope = cv2.dilate(slope.astype(np.float32), np.ones((5, 5), np.uint8))     # the steepest place nearby
    count, areas = cv2.connectedComponents(dim.astype(np.uint8), connectivity=8)
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    shadow = np.zeros_like(dim)
    for number in range(1, count):
        place = areas == number
        around = cv2.dilate(place.astype(np.uint8), ring).astype(bool) & ~place
        if not around.any():
            shadow |= place             # the whole page is in the shade
            continue
        depth = -math.log(max(float(np.median(share[place])), 1e-3))
        if float(np.median(slope[around])) * 2 < HARD * depth and plain[around].mean() > 0.5:
            shadow |= place
    known = plain | shadow
    # Under a picture the light is that on the paper around it.
    weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), size * 2)
    spread = cv2.GaussianBlur(np.where(known, share, 0).astype(np.float32), (0, 0), size * 2) / np.maximum(weight, 1e-4)
    share = np.where(known, share, np.where(weight > 0.02, spread, 1.0)).astype(np.float32)
    level = cv2.GaussianBlur(share * surface, (0, 0), size * 0.75)
    tint = colour.astype(np.float32) if (1 - colour).max() <= TINT else np.ones(3, np.float32)  # the lamp, not the paper
    light = level[..., None] * tint[None, None, :]
    return cv2.resize(light, (wide, high), interpolation=cv2.INTER_CUBIC)


def clean(page):
    """Even out the light on a flat page: blank paper becomes white all over, and ink keeps its colour."""
    even = page / np.clip(_light(page), 0.02, None)
    # Paper is a little uneven and a little grey still: what is nearly white is white.
    gray = even.min(2)
    dark = float(np.percentile(gray, 1))
    low = min(dark * 0.6, 0.25)
    return np.clip((even - low) / (0.93 - low), 0, 1)


def black_and_white(page):
    """Black ink on white paper and nothing between, but for the soft edge of each stroke."""
    gray = cv2.cvtColor(clean(page).astype(np.float32), cv2.COLOR_BGR2GRAY)
    level, _ = cv2.threshold((gray * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    level = min(max(level / 255, 0.45), 0.8)
    return np.clip((gray - level) / 0.16 + 0.5, 0, 1)


def given(text, wide, high):
    """The corners someone wrote down, clockwise from the top left: dots of the photo, or parts of it from 0 to 1."""
    numbers = [part for part in re.split(r"[\s,;]+", str(text).strip()) if part]
    try:
        numbers = [float(number) for number in numbers]
    except ValueError:
        raise NoPage("corners must be four x,y pairs such as 120,80;1900,140;1850,2600;90,2500") from None
    if len(numbers) != 8 or not all(math.isfinite(number) for number in numbers):
        raise NoPage(f"corners must be exactly 4 points: x1,y1;x2,y2;x3,y3;x4,y4. Got {len(numbers) / 2:g}")
    corners = np.array(numbers, np.float64).reshape(4, 2)
    if corners.max() <= 1.0:
        # A fraction of 1 marks the last pixel, not the first one beyond the photo.
        corners = np.minimum(corners * [wide, high], [wide - 1, high - 1])
    if not cv2.isContourConvex(corners.astype(np.float32).reshape(-1, 1, 2)) or cv2.contourArea(corners.astype(np.float32)) < 16:
        raise NoPage("corners must go around the page: top left, top right, bottom right, bottom left")
    return corners


def scan(path, settings, out_dir):
    look, paper = settings.get("look", "clean"), settings.get("paper", "auto")
    if look not in LOOKS:
        raise ValueError(f"look must be one of: {', '.join(LOOKS)}")
    if paper != "auto" and paper not in SHAPES:
        raise ValueError(f"paper must be one of: auto, {', '.join(SHAPES)}")
    picture, alpha, icc = portrait._read_photo(path)
    high, wide = picture.shape[:2]
    top = float(np.iinfo(picture.dtype).max)
    warnings = []
    if alpha is not None and int(alpha.min()) < top:
        cover = (alpha.astype(np.float32) / top)[..., None]
        picture = (picture * cover + top * (1 - cover)).astype(picture.dtype)
        warnings.append("The picture was see-through in places. Those are white in the scan.")
    eight = picture if picture.dtype == np.uint8 else (picture / 257).astype(np.uint8)
    written = str(settings.get("corners", "") or "").strip()
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)                # one thread gives the same scan on every computer
    try:
        return _scan(picture, eight, icc, written, look, paper, warnings, out_dir)
    finally:
        cv2.setNumThreads(threads)


def _scan(picture, eight, icc, written, look, paper, warnings, out_dir):
    high, wide = picture.shape[:2]
    top = float(np.iinfo(picture.dtype).max)
    guessed = False
    if written:
        corners, found = given(written, wide, high), True
    else:
        seen = _find(eight)
        found = seen is not None
        if found:
            corners = seen[0]
            if any(seen[1]):
                guessed = True
                warnings.append("The page runs out of the photo, so only the part that shows was straightened and "
                                "its shape is a guess. Photograph it with all four corners showing.")
        else:
            corners = np.array([[0, 0], [wide - 1, 0], [wide - 1, high - 1], [0, high - 1]], np.float64)
            warnings.append("No page was found in the photo, so all of it was kept. Photograph the page on a table "
                            "of another colour with all four corners showing, or give its corners.")
    if (corners < -1).any() or (corners[:, 0] > wide).any() or (corners[:, 1] > high).any():
        warnings.append("A corner of the page is outside the photo. That part is white in the scan.")
    named = "other"
    if not found:
        page, out_wide, out_high = picture, wide, high
    else:
        tall, told = shape_of(corners, wide, high)
        if paper != "auto":
            named, tall = paper, (SHAPES[paper] if tall >= 1 else 1 / SHAPES[paper])
        else:
            if not told and not guessed and slant(corners) > STEEP:
                warnings.append("The page was photographed at a steep slant with two of its sides level in the photo, "
                                "which hides how long it is, so the scan may be squeezed along the slant. Name the "
                                f"paper ({', '.join(SHAPES)}) to give it its true shape, or photograph it from above "
                                "its middle.")
            for name, shape in SHAPES.items():
                for way in (shape, 1 / shape):
                    if abs(tall / way - 1) <= NEAR and name != "square":
                        named, tall = name, way
        # As many dots as the page has in the photo where it is largest, so nothing is lost and little is made up.
        # Manual corners name pixel centres. Automatically detected edges bound the page.
        extra = 1 if written else 0
        out_wide = extra + max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3]))
        out_high = extra + max(np.linalg.norm(corners[3] - corners[0]), np.linalg.norm(corners[2] - corners[1]))
        if out_high / max(out_wide, 1e-9) < tall:
            out_high = out_wide * tall
        else:
            out_wide = out_high / tall
        shrink = min(1.0, LARGEST / max(out_wide, out_high))
        out_wide, out_high = max(8, round(out_wide * shrink)), max(8, round(out_high * shrink))
        target = np.array([[0, 0], [out_wide - 1, 0], [out_wide - 1, out_high - 1], [0, out_high - 1]], np.float32)
        matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
        # The scan is as large as the page is at its largest in the photo, so no part of it is made much smaller here.
        page = cv2.warpPerspective(picture, matrix, (out_wide, out_high), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(top, top, top))
    if look != "original":
        flat = page.astype(np.float32) / top
        flat = black_and_white(flat) if look == "black-and-white" else clean(flat)
        if look == "gray":
            flat = cv2.cvtColor(flat.astype(np.float32), cv2.COLOR_BGR2GRAY)
        page = np.rint(flat * top).astype(picture.dtype)
    out = os.path.join(out_dir, "scan.png")
    photos.write(out, page, icc if page.ndim == 3 else None)
    props = {"format": "png", "width": out_wide, "height": out_high, "page_found": bool(found), "paper": named,
             "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in corners]}
    if warnings:
        props["warnings"] = warnings
    return {"path": out, "format": "png", "props": props}
