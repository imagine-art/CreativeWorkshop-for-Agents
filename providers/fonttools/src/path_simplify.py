"""Draw the outlines of an SVG with fewer points, within a distance that nobody sees."""
import math
import os
import tempfile
import xml.etree.ElementTree as ET

import pathops
from fontTools.misc.transform import Identity

import icon_font

MOST_POINTS = 400_000


def _minus(a, b):
    return a[0] - b[0], a[1] - b[1]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _unit(a):
    size = math.hypot(*a)
    return (a[0] / size, a[1] / size) if size else (0.0, 0.0)


def _curve(points, t):
    u = 1 - t
    a, b, c, d = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
    p, q, r, s = points
    return a * p[0] + b * q[0] + c * r[0] + d * s[0], a * p[1] + b * q[1] + c * r[1] + d * s[1]


def _contours(element):
    """Each outline as (dense points, how many points the drawing used, whether it is closed)."""
    found, line, count = [], [], 0
    for verb, points in icon_font._path(element):
        if verb == pathops.PathVerb.MOVE:
            if len(line) > 1:
                found.append((line, count, False))
            line, count = [points[0]], 1
        elif verb == pathops.PathVerb.CLOSE:
            if len(line) > 1:
                found.append((line, count, True))
            line, count = line[:1], 1
        else:
            here = line[-1]
            count += len(points)
            if len(points) == 1:
                line.append(points[0])
                continue
            if len(points) == 2:            # a curve with one handle is also one with two
                q, end = points
                points = [tuple(here[i] + 2 / 3 * (q[i] - here[i]) for i in (0, 1)),
                          tuple(end[i] + 2 / 3 * (q[i] - end[i]) for i in (0, 1)), end]
            line += [_curve((here, *points), n / 16) for n in range(1, 17)]
    if len(line) > 1:
        found.append((line, count, False))
    return found


def _dense(line, step):
    """Points no farther apart than a step, so that long straight parts weigh as much as wiggly ones."""
    result = [line[0]]
    for a, b in zip(line, line[1:]):
        length = math.dist(a, b)
        if not length:
            continue
        parts = min(math.ceil(length / step), 200)
        result += [(a[0] + (b[0] - a[0]) * n / parts, a[1] + (b[1] - a[1]) * n / parts) for n in range(1, parts + 1)]
    return result


def _corners(line, closed, reach, sharp):
    """Where the outline turns sharply, judged over a stretch, so that the steps of a traced edge are not corners."""
    count, turns = len(line) - (1 if closed else 0), {}
    spans = [math.dist(a, b) for a, b in zip(line, line[1:])]

    def away(at, way):
        """The point about one reach before or after this one."""
        gone, here = 0.0, at
        while gone < reach:
            step = here if way > 0 else here - 1
            if closed:
                step %= count
            elif not 0 <= step < len(spans):
                break
            gone += spans[step]
            here += way
            if closed:
                here %= count
                if here == at:
                    break
        return line[here]

    for at in range(count) if closed else range(1, count - 1):
        before, after = _unit(_minus(line[at], away(at, -1))), _unit(_minus(away(at, 1), line[at]))
        turn = math.degrees(math.acos(max(-1.0, min(1.0, _dot(before, after)))))
        if turn > sharp:
            turns[at] = turn
    found, place = [], [0.0]
    for span in spans:
        place.append(place[-1] + span)
    for at in sorted(turns, key=lambda n: -turns[n]):       # of a cluster only the sharpest is the corner
        near = (abs(place[at] - place[n]) for n in found)
        if all(min(d, place[-1] - d) if closed else d for d in near) and all(
                (min(abs(place[at] - place[n]), place[-1] - abs(place[at] - place[n])) if closed else abs(place[at] - place[n])) > reach
                for n in found):
            found.append(at)
    return sorted(found)


def _bezier(points, places, left, right):
    """The curve with these ends and directions that lies closest to the points (Schneider 1990)."""
    first, last = points[0], points[-1]
    c00 = c01 = c11 = x0 = x1 = 0.0
    for point, t in zip(points, places):
        u = 1 - t
        b1, b2 = 3 * u * u * t, 3 * u * t * t
        a1, a2 = (left[0] * b1, left[1] * b1), (right[0] * b2, right[1] * b2)
        near, far = u * u * u + b1, b2 + t * t * t
        rest = point[0] - first[0] * near - last[0] * far, point[1] - first[1] * near - last[1] * far
        c00, c01, c11 = c00 + _dot(a1, a1), c01 + _dot(a1, a2), c11 + _dot(a2, a2)
        x0, x1 = x0 + _dot(a1, rest), x1 + _dot(a2, rest)
    size, whole = math.dist(first, last), c00 * c11 - c01 * c01
    one = (x0 * c11 - x1 * c01) / whole if abs(whole) > 1e-12 else 0.0
    two = (c00 * x1 - c01 * x0) / whole if abs(whole) > 1e-12 else 0.0
    if min(one, two) < size * 1e-3 or max(one, two) > size * 20:
        one = two = size / 3
    return first, (first[0] + left[0] * one, first[1] + left[1] * one), (last[0] + right[0] * two, last[1] + right[1] * two), last


def _nearer(curve, point, t):
    """One step of Newton towards the place on the curve that is closest to the point."""
    p, q, r, s = curve
    u, here = 1 - t, _curve(curve, t)
    first = [3 * (u * u * (q[i] - p[i]) + 2 * u * t * (r[i] - q[i]) + t * t * (s[i] - r[i])) for i in (0, 1)]
    second = [6 * (u * (r[i] - 2 * q[i] + p[i]) + t * (s[i] - 2 * r[i] + q[i])) for i in (0, 1)]
    gap = _minus(here, point)
    below = _dot(first, first) + _dot(gap, second)
    return min(1.0, max(0.0, t - _dot(gap, first) / below)) if abs(below) > 1e-12 else t


def _direction(points, reach, end):
    """Which way the outline leaves its first point, or comes from its last, over a short stretch."""
    base, order = points[-1 if end else 0], points[-2::-1] if end else points[1:]
    for point in order:
        if math.dist(point, base) >= reach:
            return _unit(_minus(point, base))
    return _unit(_minus(order[-1], base))


def _fit(points, left, right, limit, reach, out):
    first, last = points[0], points[-1]
    chord = _unit(_minus(last, first))
    if len(points) == 2 or chord != (0.0, 0.0) and all(
            abs((p[0] - first[0]) * chord[1] - (p[1] - first[1]) * chord[0]) <= limit * 0.6
            and -limit <= _dot(_minus(p, first), chord) <= math.dist(first, last) + limit for p in points):
        out.append((last,))
        return
    places = [0.0]
    for a, b in zip(points, points[1:]):
        places.append(places[-1] + math.dist(a, b))
    places = [place / places[-1] for place in places]
    worst, at = math.inf, len(points) // 2
    for _ in range(5):
        curve = _bezier(points, places, left, right)
        gaps = [math.dist(_curve(curve, t), point) for t, point in zip(places, points)]
        worst = max(gaps)
        at = gaps.index(worst)
        if worst <= limit:
            out.append(curve[1:])
            return
        if worst > limit * 6:
            break
        places = [_nearer(curve, point, t) for t, point in zip(places, points)]
    at = min(max(at, 1), len(points) - 2)
    middle = _unit(_minus(_direction(points[:at + 1], reach, True), _direction(points[at:], reach, False)))
    if middle == (0.0, 0.0):
        middle = _direction(points[:at + 1], reach, True)
    _fit(points[:at + 1], left, middle, limit, reach, out)
    _fit(points[at:], (-middle[0], -middle[1]), right, limit, reach, out)


def _redraw(line, closed, limit, sharp):
    """The outline as a list of lines (one point) and curves (three points), after its first point."""
    reach = limit * 4
    line = _dense(line, limit)
    if closed and line[0] != line[-1]:
        line = _dense([*line, line[0]], limit)
    if len(line) < 3:
        return line[0], [(point,) for point in line[1:]]
    corners = _corners(line, closed, reach, sharp)
    if closed and corners:
        line = [*line[corners[0]:-1], *line[:corners[0] + 1]]
        corners = [n - corners[0] for n in corners[1:]]
    ends, out = [0, *(n for n in corners if 0 < n < len(line) - 1), len(line) - 1], []
    round_ = closed and len(ends) == 2 and not corners and not _turns_at_start(line, reach, sharp)
    for a, b in zip(ends, ends[1:]):
        piece = line[a:b + 1]
        if round_:                   # no corner at all: leave the first point the way the last one arrives
            half = len(piece) // 2
            ahead = _unit(_minus(_direction(piece, reach, False), _direction(piece, reach, True)))
            middle = _unit(_minus(piece[half - 1], piece[half + 1]))
            _fit(piece[:half + 1], ahead, middle, limit, reach, out)
            _fit(piece[half:], (-middle[0], -middle[1]), (-ahead[0], -ahead[1]), limit, reach, out)
        else:
            _fit(piece, _direction(piece, reach, False), _direction(piece, reach, True), limit, reach, out)
    return line[0], out


def _turns_at_start(line, reach, sharp):
    before, after = _direction(line, reach, True), _direction(line, reach, False)
    return math.degrees(math.acos(max(-1.0, min(1.0, -_dot(before, after))))) > sharp


def _text(value, digits=3):
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def write(source, s, out_dir):
    with open(source, "rb") as f, tempfile.TemporaryDirectory() as folder:
        data = f.read()
        root = icon_font._simplify(data, folder)
    width, height = float(root.get("width")), float(root.get("height"))
    limit = float(s.get("tolerance", 0.2)) / 100 * math.hypot(width, height)
    sharp, before, after = float(s.get("corner", 40)), 0, 0

    def walk(parent, place):
        """Outlines are compared where the page shows them. A group may stretch one direction only, so that no single number
        says how large a distance inside it becomes."""
        nonlocal before, after
        for child in parent:
            inner = place.transform(icon_font._matrix(child))
            if child.tag != f"{icon_font.SVG}path":
                walk(child, inner)
                continue
            size = abs(inner[0] * inner[3] - inner[1] * inner[2])
            if size < 1e-12:            # squeezed to nothing, so there is nothing to see or to measure
                continue
            back, text = inner.inverse(), []
            digits = 3 + max(0, math.ceil(math.log10(max(math.hypot(*inner[:4]), 1))))      # finer where the page enlarges it
            for line, count, closed in _contours(child):
                line = inner.transformPoints(line)
                before += count
                if before > MOST_POINTS:
                    raise ValueError(f"the drawing has more than {MOST_POINTS} points. Split it into parts")
                span = max(max(p[i] for p in line) - min(p[i] for p in line) for i in (0, 1))
                start, steps = _redraw(line, closed, min(limit, max(span / 12, 1e-6)), sharp)     # small dots keep their shape
                used = 1 + sum(map(len, steps))
                if closed and steps and len(steps[-1]) == 1:
                    used, steps = used - 1, steps[:-1]              # closing draws the last line
                after += used
                start, steps = back.transformPoint(start), [back.transformPoints(step) for step in steps]
                text.append(f"M{_text(start[0], digits)} {_text(start[1], digits)}" + "".join(
                    ("L" if len(step) == 1 else "C") + " ".join(f"{_text(x, digits)} {_text(y, digits)}" for x, y in step)
                    for step in steps)
                    + ("Z" if closed else ""))
            child.set("d", "".join(text))

    walk(root, Identity)
    if not before:
        raise ValueError("the drawing has no outlines to simplify")
    root.set("viewBox", f"0 0 {root.get('width')} {root.get('height')}")
    root[0:0] = icon_font.description(data)
    ET.register_namespace("", icon_font.SVG[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    out = os.path.join(out_dir, "simplified.svg")
    ET.ElementTree(root).write(out, encoding="utf-8")
    return {"vector": {"path": out, "format": "svg", "props": {
        "points_before": before, "points_after": after, "bytes_before": os.path.getsize(source), "bytes": os.path.getsize(out)}}}
