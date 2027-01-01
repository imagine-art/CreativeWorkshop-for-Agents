"""Find a card of known size in a photo, pull it straight and print front and back at true size on one PDF page."""
import itertools
import math
import os
import zlib

import cv2
import numpy as np

import photos

PAPER = {"a4": (210.0, 297.0), "us-letter": (215.9, 279.4)}         # millimetres
CARD = (85.6, 53.98)            # ID-1, the size of ID, bank and most licence cards
ROUND = 3.0                     # millimetres; the corners of such a card, a little less than the 3.18 of the standard
TOP, GAP, EDGE = 25.0, 10.0, 10.0
LOOK = 1000                     # pixels on the long side while searching
FINE = 2400                     # and while the sides are placed exactly
FINEST, COARSE, LEAST = 600, 200, 100       # dots per inch: never more, warn below, refuse below
MOST_SIDES = 14                 # long pieces of edge to combine
DIFFERENT = 5                   # of 255: least difference in lightness or colour between card and table
SURE, SAFE = 0.33, 0.45         # of 1. Less than the first is better refused than printed; below the second comes a warning
SMALLEST = 0.03                 # part of the photo that a card covers at least
SKEW, CLOSE = 0.05, 0.03         # how far (as a logarithm) the shape may be from that of the card, and usually is. A4 paper
                                # is 0.115 off from straight above, and 0.05 from a slant
HELD, WEAKEST = 0.78, 0.64      # how much of all its sides, and of each, must lie on straight edges
# Focal lengths to try, in long sides of the photo, and what counts against them: most phones are between 0.7 and 0.95.
LENSES = ((0.7, 0.0), (0.8, 0.0), (0.95, 0.0), (1.2, 0.015), (1.6, 0.02))


class Unsuitable(ValueError):
    """A photo in which the card cannot be found or read."""


def corners(value, wide, high, name):
    """None to search, else the four corners in pixels."""
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text == "whole":
        return np.array([(0, 0), (wide, 0), (wide, high), (0, high)], np.float64)
    try:
        points = np.array([[float(n) for n in pair.split(",")] for pair in text.strip(";").split(";")], np.float64)
    except ValueError:
        points = np.empty(0)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError(f"{name} needs four corners such as 120,80;900,95;890,600;110,580, or whole")
    if points.max() <= 1.05:                    # parts, perhaps rounded to just outside
        points = np.where((points > -0.05) & (points < 0), 0, np.minimum(points, 1)) * (wide, high)
    if (points < -1).any() or (points > (wide + 1, high + 1)).any():
        raise ValueError(f"{name} has a corner outside the photo, which is {wide} by {high} pixels")
    if _turning(points) <= 0 or abs(_area(points)) < 100:
        raise ValueError(f"{name} must go around the card: top left, top right, bottom right, bottom left")
    return points


def _area(quad):
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _turning(quad):
    """The sharpest turn: positive when the corners go clockwise around a shape without dents."""
    along = np.roll(quad, -1, axis=0) - quad
    after = np.roll(along, -1, axis=0)
    size = np.maximum(np.linalg.norm(along, axis=1) * np.linalg.norm(after, axis=1), 1e-9)
    return float(((along[:, 0] * after[:, 1] - along[:, 1] * after[:, 0]) / size).min())


def _shape(quad, wide, high):
    """Width divided by height of the flat rectangle that looks like this, for every lens in LENSES."""
    centre, long = np.array([wide / 2, high / 2]), max(wide, high)
    square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], np.float32)
    view = cv2.getPerspectiveTransform(square, ((quad - centre) / long).astype(np.float32))
    return [(float(np.linalg.norm(view[:, 0] / (lens, lens, 1)) / max(1e-9, np.linalg.norm(view[:, 1] / (lens, lens, 1)))), extra)
            for lens, extra in LENSES]


def _skew(quad, size, ratio):
    return min(abs(math.log(max(shape, 1e-9) / ratio)) + extra for shape, extra in _shape(quad, *size))


def _sharp(picture):
    """The channels in which a card can stand out from the table, a little smoothed."""
    return cv2.GaussianBlur(cv2.cvtColor(picture, cv2.COLOR_BGR2LAB), (0, 0), 1.2)


def _outlines(channels):
    """Shapes that edges close in, and shapes that differ from what lies along the rim of the photo."""
    high, wide = channels.shape[:2]
    masks = []
    for channel in cv2.split(channels):
        for low, top in ((12, 36), (30, 90), (70, 180)):
            edges = cv2.Canny(channel, low, top)
            masks += [cv2.dilate(edges, np.ones((3, 3), np.uint8)), cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))]
    rim = max(4, min(high, wide) // 40)
    around = np.concatenate([part.reshape(-1, 3) for part in (channels[:rim], channels[-rim:], channels[:, :rim], channels[:, -rim:])])
    away = np.abs(channels.astype(np.float32) - np.median(around, axis=0)).max(axis=2)
    away = np.clip(away, 0, 255).astype(np.uint8)
    level, _ = cv2.threshold(away, 0, 255, cv2.THRESH_OTSU)
    for cut in (level * 0.5, level, level * 1.4):
        mask = (away > cut).astype(np.uint8) * 255
        masks.append(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    light = channels[..., 0]
    for kind in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        masks.append(cv2.threshold(light, 0, 255, kind | cv2.THRESH_OTSU)[1])
    for mask in masks:
        for outline in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(outline) >= 4:
                if cv2.contourArea(cv2.convexHull(outline)) >= SMALLEST * high * wide:
                    yield outline


def _four(hull):
    """The hull as four corners, or None. The corners of a card are round, so its long sides count, not its points."""
    around = cv2.arcLength(hull, True)
    for part in (0.015, 0.025, 0.04, 0.06):
        shape = cv2.approxPolyDP(hull, part * around, True).reshape(-1, 2).astype(np.float64)
        if len(shape) < 4:
            return None
        if len(shape) <= 8:
            break
    else:
        return None
    if len(shape) > 4:                  # keep the four longest sides and let them meet
        sides = sorted(sorted(range(len(shape)), key=lambda n: -np.linalg.norm(shape[(n + 1) % len(shape)] - shape[n]))[:4])
        lines = [(shape[n], shape[(n + 1) % len(shape)] - shape[n]) for n in sides]
        shape = _meet(lines)
        if shape is None:
            return None
    if _area(shape) < 0:
        shape = shape[::-1]
    # the hull must fill the four corners, or it was something else
    return shape if _turning(shape) > 0.3 and cv2.contourArea(hull) > 0.85 * _area(shape) else None


def _meet(lines):
    """Where each line (point, direction) crosses the one before."""
    found = []
    for (p, u), (q, v) in zip([lines[-1], *lines[:-1]], lines):
        cross = u[0] * v[1] - u[1] * v[0]
        if abs(cross) < 0.2 * np.linalg.norm(u) * np.linalg.norm(v):
            return None
        found.append(p + u * ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / cross)
    return np.array(found)


def _from_sides(outlines, size):
    """Cards from long straight pieces of outline, for when a finger or a cable covers part of the edge."""
    pieces = []
    for outline in outlines:
        shape = cv2.approxPolyDP(outline, 4, True).reshape(-1, 2).astype(np.float64)
        pieces += [(a, b) for a, b in zip(shape, np.roll(shape, -1, axis=0)) if np.linalg.norm(b - a) > 0.1 * max(size)]
    kept = []
    for a, b in sorted(pieces, key=lambda piece: -np.linalg.norm(piece[1] - piece[0])):
        along = (b - a) / np.linalg.norm(b - a)
        out = np.array([along[1], -along[0]])
        if all(max(abs(np.dot(c - a, out)), abs(np.dot(d - a, out))) > 8 for c, d in kept):
            kept.append((a, b))
        if len(kept) == MOST_SIDES:
            break
    for four in itertools.combinations(kept, 4):
        centre = np.mean([(a + b) / 2 for a, b in four], axis=0)
        lines = []
        for a, b in four:                       # clockwise around the middle
            along = b - a
            if along[0] * (centre[1] - a[1]) - along[1] * (centre[0] - a[0]) < 0:
                a, along = b, -along
            lines.append((a, along))
        lines.sort(key=lambda line: math.atan2(line[1][1], line[1][0]))
        turns = [math.atan2(v[1], v[0]) - math.atan2(u[1], u[0]) for (_, u), (_, v) in zip(lines, lines[1:])]
        if min(turns) < 0.6 or max(turns) > 2.6:
            continue
        quad = _meet(lines)
        if quad is None or _turning(quad) < 0.3 or _area(quad) < SMALLEST * size[0] * size[1]:
            continue
        if _beyond(quad, size) <= 0.15:
            yield quad


def _fit(channels, quad, reach):
    """Move each side onto the edge next to it, at most this many pixels away.

    Returns the corners and how much of the sides lies on straight edges, or 0 when one side hardly does."""
    lines, held = [], []
    where = np.arange(-reach, reach + 0.5, 0.5, dtype=np.float32)
    steps = np.arange(-reach - 1, reach + 1.5, 0.5, dtype=np.float32)
    at = np.arange(2, 2 + len(where))                 # of where, in steps
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        along = end - start
        length = np.linalg.norm(along)
        if length < 20:
            return None, 0.0
        along = along / length
        out = np.array([along[1], -along[0]])
        spots = start + along * (np.linspace(0.08, 0.92, 90)[:, None] * length)         # away from the round corners
        grid = (spots[:, None, :] + out * steps[None, :, None]).astype(np.float32)
        seen = cv2.remap(channels, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        sharp = np.abs(seen[:, at + 2] - seen[:, at - 2]).max(axis=2)                   # over two pixels
        inside = ((grid[..., 0] > 1) & (grid[..., 1] > 1) & (grid[..., 0] < channels.shape[1] - 2) & (grid[..., 1] < channels.shape[0] - 2))[:, at]
        step = np.where(inside, sharp, 0)
        # Several edges can run next to each other, such as a card and its shadow. Vote for the line that most spots share.
        strong = np.minimum(step, 24.0)
        rows = np.arange(len(spots))
        share = np.linspace(0, 1, len(spots))
        ends = where[::max(2, round(reach / 4))]
        first, last = (side.ravel() for side in np.meshgrid(ends, ends))
        tried = first[:, None] + (last - first)[:, None] * share
        votes = strong[rows, np.clip(np.rint((tried - where[0]) * 2).astype(int), 0, len(where) - 1)].sum(axis=1)
        line = tried[votes.argmax()]
        near = np.abs(where[None] - line[:, None]) <= max(1.5, reach / 8)
        local = np.where(near, step, 0)
        peak = local.argmax(axis=1)
        good = local[rows, peak] >= 6
        if good.sum() < 10:
            return None, 0.0
        # an edge, unlike a texture, stays on one line
        slope, start_at = np.polyfit(rows[good], where[peak][good], 1)
        held.append(float((good & (np.abs(where[peak] - slope * rows - start_at) <= max(1.5, reach / 8))).mean()))
        points = (spots + out * where[peak][:, None])[good].astype(np.float32)
        vx, vy, x, y = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x, y], np.float64), np.array([vx, vy], np.float64)))
    return _meet(lines), (min(held) * 0.5 + sum(held) / 8) if min(held) >= WEAKEST else 0.0


def _alone(channels, quad):
    """How much this looks like a thing that lies on a table, from 0 to 1.

    The joints of tiles and the frame of a portrait on the card also make rectangles. But a joint has one colour on both
    sides, and next to a card there is the same table on every side. When one side is a line on the card, the edges of the
    card run on past the corners."""
    size = np.array([channels.shape[1], channels.shape[0]])

    def look(points):
        inside = ((points >= 1) & (points <= size - 2)).all(axis=-1)
        grid = points.astype(np.float32)
        return cv2.remap(channels, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32), inside

    apart, runs, table = [], 0, []
    strip = np.arange(7, 14, dtype=np.float64)
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        length = np.linalg.norm(end - start)
        along = (end - start) / length
        out = np.array([along[1], -along[0]])
        spots = start + along * (np.linspace(0.12, 0.88, 40)[:, None] * length)
        outer, seen = look(spots[:, None] + out * strip[None, :, None])
        inner, _ = look(spots[:, None] - out * strip[None, :, None])
        seen = seen.all(axis=1)
        if seen.sum() >= 10:
            outer, inner = np.median(outer, axis=1)[seen], np.median(inner, axis=1)[seen]
            apart.append(float((np.abs(outer - inner).max(axis=1) >= DIFFERENT).mean()))
            table.append(np.median(outer, axis=0))
        own = float(np.abs(np.median(outer, axis=0) - np.median(inner, axis=0)).max()) if seen.sum() >= 10 else 0.0
        past = np.linspace(0.05, 0.2, 24)[:, None] * length
        for tip, way in ((start, -along), (end, along)):
            across, seen = look((tip + way * past)[:, None] + out * np.arange(-4, 4.5, 0.5)[None, :, None])
            seen = seen.all(axis=1)
            if seen.sum() >= 12:                    # an edge has the same step all along; the grain of a table has not
                runs += float(np.abs((across[:, 4:] - across[:, :-4])[seen].mean(axis=0)).max()) >= max(5.0, 0.35 * own)
    if min(apart, default=1.0) < 0.6:
        return 0.0
    uneven = float(np.linalg.norm(np.array(table) - np.median(table, axis=0), axis=1).max()) if table else 0.0
    return 0.45 ** runs * math.exp(-(uneven / 45) ** 2) * (1.0 if len(table) > 2 else 0.8)


def _beyond(quad, size):
    """How far the farthest corner is outside the photo, as a part of its long side."""
    return max(0.0, float(-quad.min()), float((quad - size).max())) / max(size)


def find(picture, ratio):
    """(the four corners of the card in pixels, clockwise, or None; how sure that is; whether there is a second card)"""
    high, wide = picture.shape[:2]
    scale = min(1.0, LOOK / max(high, wide))
    small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else picture
    channels, size = _sharp(small), (small.shape[1], small.shape[0])
    seen, cards, best = [], [], 0.0
    outlines = list(_outlines(channels))
    guesses = [quad for quad in map(_four, map(cv2.convexHull, outlines)) if quad is not None]
    for quad in itertools.chain(guesses, _from_sides(outlines, size)):
        if min(_skew(quad, size, ratio), _skew(quad, size, 1 / ratio)) > 3 * SKEW:
            continue
        if any(min(np.abs(np.roll(quad, n, axis=0) - old).max() for n in range(4)) < 4 for old in seen):
            continue
        seen.append(quad)
        for reach in (5, 20):               # a guess can be right already, or be off by the round corners
            placed, held = _fit(channels, quad, reach)
            if reach > 5 and placed is not None and _turning(placed) > 0.3:
                placed, held = _fit(channels, placed, 5)
            if placed is None or held < HELD or _turning(placed) < 0.3:
                continue
            skew = min(_skew(placed, size, ratio), _skew(placed, size, 1 / ratio))
            if skew > SKEW or _beyond(placed, size) > 0.15:
                continue
            room = math.sqrt(_area(placed) / (size[0] * size[1]))       # the card holds the smaller frames, not the other way
            sure = held ** 3 * math.exp(-(skew / CLOSE) ** 2)
            if sure >= SURE and sure * room > 0.4 * best:
                sure *= _alone(channels, placed)
                if sure >= SURE:
                    cards.append((sure * room, sure, placed))
                    best = max(best, sure * room)
    if not cards:
        return None, 0.0, False
    _, sure, quad = max(cards, key=lambda card: card[0])
    # A card with a light border has a second frame just inside its edge.
    outer = [card for card in cards if card[1] > 0.6 * sure and _area(quad) * 1.02 < _area(card[2]) < 1.35 * _area(quad)
             and all(cv2.pointPolygonTest(card[2].astype(np.float32), (float(x), float(y)), True) > -2 for x, y in quad)]
    if outer:
        _, sure, quad = max(outer, key=lambda card: card[0])
    middle = tuple(float(n) for n in quad.mean(axis=0))
    second = any(card[1] >= SAFE and 0.5 < _area(card[2]) / _area(quad) < 2
                 and cv2.pointPolygonTest(card[2].astype(np.float32), middle, False) < 0
                 and cv2.pointPolygonTest(quad.astype(np.float32), tuple(float(n) for n in card[2].mean(axis=0)), False) < 0 for card in cards)
    quad = quad / scale
    fine = min(1.0, FINE / max(high, wide))
    if fine > scale:
        larger = cv2.resize(picture, None, fx=fine, fy=fine, interpolation=cv2.INTER_AREA) if fine < 1 else picture
        placed, held = _fit(_sharp(larger), quad * fine, max(4, round(2.5 * fine / scale)))
        if placed is not None and held >= 0.7:
            quad = placed / fine
    return quad, sure, second


def _lying(quad, size, ratio):
    """The corners from the top left of the card lying on its long side, and whether it stood on its short side."""
    first = min(range(4), key=lambda n: quad[n][1] + quad[(n + 1) % 4][1])          # the side at the top of the photo
    quad = np.roll(quad, -first, axis=0)
    upright = _skew(quad, size, 1 / ratio) < _skew(quad, size, ratio)
    return np.roll(quad, 1, axis=0) if upright else quad, upright       # its left side becomes the top


def flatten(picture, quad, width_mm, height_mm):
    """The card alone, and how many dots of the photo there are per inch of it."""
    along = [np.linalg.norm(quad[(n + 1) % 4] - quad[n]) for n in range(4)]
    dots = min((along[0] + along[2]) / 2 / width_mm, (along[1] + along[3]) / 2 / height_mm) * 25.4
    for_card = max(along[0], along[2]) / width_mm * 25.4
    fine = min(max(for_card, dots), 4 * FINEST)
    wide, high = round(width_mm / 25.4 * fine), round(height_mm / 25.4 * fine)
    target = np.array([(0, 0), (wide, 0), (wide, high), (0, high)], np.float32) - 0.5
    card = cv2.warpPerspective(picture, cv2.getPerspectiveTransform((quad - 0.5).astype(np.float32), target), (wide, high),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    if fine > FINEST:
        card = cv2.resize(card, (round(width_mm / 25.4 * FINEST), round(height_mm / 25.4 * FINEST)), interpolation=cv2.INTER_AREA)
    return card, dots


def _face(card, detector):
    """How many quarter turns clockwise put the largest face on the card upright, or None without a face."""
    scale = min(1.0, 640 / max(card.shape[:2]))
    small = cv2.resize(card, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    best, turn = 0.0, None
    for turns in range(4):
        view = np.ascontiguousarray(np.rot90(small, -turns))
        found = detector((view.shape[1], view.shape[0]), 0.75).detect(view)[1]
        for face in found if found is not None else ():
            # The model also finds faces that lie on their side. In an upright one the mouth is straight below the eyes.
            eyes, mouth = (face[4:6] + face[6:8]) / 2, (face[10:12] + face[12:14]) / 2
            down = mouth - eyes
            if down[1] > 1.5 * abs(down[0]) and face[14] * math.sqrt(face[2] * face[3]) > best:
                best, turn = float(face[14] * math.sqrt(face[2] * face[3])), turns
    return turn


def _soften(card, dots):
    """White where the round corners of a card end and the table shows."""
    high, wide = card.shape[:2]
    radius = ROUND / 25.4 * dots
    y, x = np.ogrid[:high, :wide]
    dx = np.maximum(np.maximum(radius - x - 0.5, x + 0.5 - (wide - radius)), 0)
    dy = np.maximum(np.maximum(radius - y - 0.5, y + 0.5 - (high - radius)), 0)
    cover = np.clip(radius - np.hypot(dx, dy) + 0.5, 0, 1)[..., None]
    return np.rint(card * cover + 255.0 * (1 - cover)).astype(np.uint8)


def _pdf(path, paper, pictures):
    """One page with pictures, each (JPEG, width, height, gray, colour profile, x, y, width and height in millimetres)."""
    point = 72 / 25.4
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", None, None]
    names, drawn = [], []
    for number, (data, wide, high, gray, icc, x, y, w, h) in enumerate(pictures):
        space = "/DeviceGray" if gray else "/DeviceRGB"
        if icc and not gray:
            packed = zlib.compress(icc)
            objects.append((f"<< /N 3 /Alternate /DeviceRGB /Filter /FlateDecode /Length {len(packed)} >>", packed))
            space = f"[/ICCBased {len(objects)} 0 R]"
        objects.append((f"<< /Type /XObject /Subtype /Image /Width {wide} /Height {high} /ColorSpace {space} "
                        f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(data)} >>", data))
        names.append(f"/Card{number} {len(objects)} 0 R")
        drawn.append(f"q {w * point:.4f} 0 0 {h * point:.4f} {x * point:.4f} {(paper[1] - y - h) * point:.4f} cm /Card{number} Do Q")
    objects[2] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {paper[0] * point:.4f} {paper[1] * point:.4f}] "
                  f"/Resources << /XObject << {' '.join(names)} >> >> /Contents 4 0 R >>")
    body = "\n".join(drawn).encode()
    objects[3] = (f"<< /Length {len(body)} >>", body)
    # Viewers fit a page to the paper by default, which would make the card smaller than it is.
    objects[0] = "<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>"
    out, places = bytearray(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n"), []
    for number, item in enumerate(objects, 1):
        places.append(len(out))
        head, stream = item if isinstance(item, tuple) else (item, None)
        out += f"{number} 0 obj\n{head}\n".encode()
        if stream is not None:
            out += b"stream\n" + stream + b"\nendstream\n"
        out += b"endobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode() + b"".join(b"%010d 00000 n \n" % at for at in places)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    with open(path, "wb") as f:
        f.write(out)


def _places(sizes, paper):
    """Left and top of each card: below each other, or side by side when that is the only way they fit."""
    tall = sum(h for _, h in sizes) + GAP * (len(sizes) - 1)
    if max(w for w, _ in sizes) <= paper[0] - 2 * EDGE and tall <= paper[1] - 2 * EDGE:
        top = min(TOP, paper[1] - EDGE - tall)
        return [((paper[0] - w) / 2, top + sum(size[1] + GAP for size in sizes[:n])) for n, (w, _) in enumerate(sizes)]
    across = sum(w for w, _ in sizes) + GAP * (len(sizes) - 1)
    if across <= paper[0] - 2 * EDGE and max(h for _, h in sizes) <= paper[1] - 2 * EDGE:
        left = (paper[0] - across) / 2
        return [(left + sum(size[0] + GAP for size in sizes[:n]), TOP) for n in range(len(sizes))]
    raise ValueError("cards of this size do not fit on one page. Print one side at a time, or check width_mm and height_mm")


def _whole(icc):
    """Whether a colour profile is one for colour pictures and complete."""
    return bool(icc) and icc[16:20] == b"RGB " and int.from_bytes(icc[:4], "big") == len(icc)


def _same(one, other):
    if os.path.getsize(one) != os.path.getsize(other):
        return False
    with open(one, "rb") as a, open(other, "rb") as b:
        return a.read() == b.read()


def copy(front, back, settings, out_dir, detector):
    long, short = (float(settings.get(name) or usual) for name, usual in zip(("width_mm", "height_mm"), CARD))
    if long < short:
        long, short = short, long
    paper = PAPER[str(settings.get("paper") or "a4")]
    gray = str(settings.get("look") or "color") == "gray"
    usual = abs(long - CARD[0]) <= 1 and abs(short - CARD[1]) <= 1
    cards, notes, known = [], [], None
    for side, path in (("front", front), ("back", back)):
        if path is None:
            continue
        picture, icc = photos.read(path)
        high, wide = picture.shape[:2]
        if min(high, wide) < 100:
            raise Unsuitable(f"the photo of the {side} is only {wide} by {high} pixels")
        given = corners(settings.get(f"{side}_corners"), wide, high, f"{side}_corners")
        quad, sure, second = (given, 1.0, False) if given is not None else find(picture, long / short)
        if quad is None:
            raise Unsuitable(f"no card of {long:g} by {short:g} mm was found in the photo of the {side}")
        if given is None:
            quad, upright = _lying(quad, (wide, high), long / short)
        else:                           # the corners say which way is up; only find out which side is the long one
            upright = _skew(quad, (wide, high), short / long) < _skew(quad, (wide, high), long / short)
            quad = np.roll(quad, 1, axis=0) if upright else quad
            if _skew(quad, (wide, high), long / short) > 0.12:
                notes.append(f"The {side} is stretched, because its corners do not have the shape of a card of {long:g} by {short:g} mm.")
        if sure < SAFE:
            notes.append(f"An edge of the {side} was hard to see. Check that nothing of the card is cut off. A table of another colour helps, or {side}_corners.")
        if second:
            notes.append(f"There seems to be more than one card in the photo of the {side}. Only one was used.")
        if _beyond(quad, (wide, high)) > 0.05:
            raise Unsuitable(f"the card is only partly in the photo of the {side}")
        if _beyond(quad, (wide, high)) > 0.004:
            notes.append(f"A corner of the {side} is outside the photo, so a part of the card is missing.")
        card, dots = flatten(picture, quad, long, short)
        if dots < LEAST:
            raise Unsuitable(f"the card in the photo of the {side} is too small to read: {dots:.0f} dots per inch")
        if dots < COARSE:
            notes.append(f"The {side} has only {dots:.0f} dots per inch, so small print may be hard to read. Take the photo from closer by.")
        if usual:
            card = _soften(card, card.shape[1] / long * 25.4)
        turns = None if given is not None else _face(card, detector)
        if turns is None:
            if given is not None:
                turns = 3 if upright else 0
            elif known is not None and known[0] == upright:      # photographed like the front, so turned like it
                turns = known[1]
            elif known is not None:
                turns = known[1] % 2 * 3
            else:
                turns = 3 if upright else 0
            if given is None and (upright or turns or known is not None and known[0] != upright):
                notes.append(f"No face shows which way the {side} is up. If it is wrong, use turn_{side}.")
        if side == "front":
            known = upright, turns
            if given is not None:               # its corners say which way is up; put that the way a found card has it
                lying, stood = _lying(quad, (wide, high), long / short)
                known = stood, -int(np.argmin(np.linalg.norm(lying - given[0], axis=1))) % 4
        turns = (turns + int(settings.get(f"turn_{side}") or 0) // 90) % 4
        card = np.ascontiguousarray(np.rot90(card, -turns))
        if gray:
            card = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
        cards.append((card, icc if _whole(icc) else None, (short, long) if turns % 2 else (long, short), quad, dots))
    if back is not None and _same(front, back):
        notes.append("The front and the back are the same photo.")
    places = _places([size for _, _, size, _, _ in cards], paper)
    pictures = []
    for (card, icc, size, _, _), place in zip(cards, places):
        done, data = cv2.imencode(".jpg", card, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not done:
            raise OSError("the card could not be written as JPEG")
        pictures.append((data.tobytes(), card.shape[1], card.shape[0], gray, icc, *place, *size))
    out = os.path.join(out_dir, "id-card.pdf")
    _pdf(out, paper, pictures)
    props = {"pages": 1, "cards": [{"width_mm": size[0], "height_mm": size[1], "left_mm": round(place[0], 2), "top_mm": round(place[1], 2),
                                    "dots_per_inch": round(dots), "corners": ";".join(f"{x:.1f},{y:.1f}" for x, y in quad)}
                                   for (_, _, size, quad, dots), place in zip(cards, places)]}
    if notes:
        props["warnings"] = notes
    return {"path": out, "format": "pdf", "props": props}
