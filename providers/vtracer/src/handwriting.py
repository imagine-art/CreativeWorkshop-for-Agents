"""Read filled-in handwriting sheets and build a font from them.

OpenCV finds the printed markers and flattens the page, VTracer turns the ink into curves and fontTools writes the font.
"""
import os
import re
import unicodedata
import zlib

import cv2
import numpy as np
import vtracer
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.misc.transform import Transform
from fontTools.pens.areaPen import AreaPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.svgLib.path import parse_path

from PIL import Image, ImageOps

import handwriting_sheet as sheet

FINE = 24                       # dots per millimetre that pages are read at
ABOVE = 18                      # millimetres above the frame that are read too, for the code with the name
COARSEST = 4.0                  # dots per millimetre below which letters turn into blobs
SMALLEST = 0.05                 # square millimetres; anything smaller is dust or a printer's dot
EM = 1000
TALL = 450                      # height of a small x in the font
SAME_DATE = 2398377600          # 1980 in font time, so that two runs give the same font
BAND = 20                       # font units per step when the sides of two letters are compared
STRAY = 120                     # font units a letter may miss the line by and still be moved to it
CLOSEST = 25                    # font units that always stay between two letters
SITTING = set("abcdefhiklmnorstuvwxzABCDEFGHIKLMNOPRSTUVWXYZ0123456789.:!?&\u00df\u00e6\u0153\u0142\u0111"
              "\u00c6\u0152\u0141\u0110")
FLAT_TOPPED = "acemnorsuvwxz"
BELOW = {"\u0327", "\u0328", "\u0326"}
TWINS = {"\u2019": "'", "\u2018": "'", "\u201d": '"', "\u201c": '"', "\u2212": "-", "\u2010": "-"}


class Unsuitable(ValueError):
    """Readable pictures that no font can be made from."""


class Unreadable(ValueError):
    """A file that is missing, damaged or not a picture."""


def split_paths(value):
    """Names from a comma-separated list. A comma inside an existing file name is part of the name."""
    pieces, paths, start = str(value or "").split(","), [], 0
    while start < len(pieces):
        end = next((e for e in range(len(pieces), start, -1) if os.path.isfile(",".join(pieces[start:e]).strip())),
                   start + 1)
        name = ",".join(pieces[start:end]).strip()
        if name:
            paths.append(name)
        start = end
    return paths


def _read(path, name):
    """The picture as OpenCV wants it, upright and with any see-through parts on white."""
    try:
        with Image.open(path) as im:
            picture = ImageOps.exif_transpose(im)
            if picture.mode.startswith("I;16"):         # Pillow's own conversion turns nearly every gray white
                # A transparent PNG sample and an opaque neighbour may round to the same gray.
                values = np.asarray(picture)
                gray = ((values.astype(np.uint32) + 128) // 257).astype(np.uint8)
                if "transparency" in picture.info:
                    gray[values == picture.info["transparency"]] = 255
                picture = Image.fromarray(gray)
            if picture.has_transparency_data:
                picture = picture.convert("RGBA")
                picture = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture)
            return np.asarray(picture.convert("RGB"))[..., ::-1].copy()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise Unreadable(f"{name} cannot be read. Save it as JPEG or PNG first") from exc


# Reading a page

def _find(picture):
    """{marker number: its four corners} in the picture. Large photos are also tried smaller, where paper grain is gone."""
    settings = cv2.aruco.DetectorParameters()
    settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(sheet.dictionary(), settings)
    grey, best = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), {}
    for side in (0, 2400, 1400):
        scale = side / max(grey.shape) if side else 1.0
        if scale > 1:
            continue
        small = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if side else grey
        corners, numbers, _ = detector.detectMarkers(small)
        found = {}
        for number, corner in zip([] if numbers is None else numbers.ravel().tolist(), corners):
            if number < 8 * sheet.PAGES:
                found[number] = (corner[0] + 0.5) / scale - 0.5
        if len(found) > len(best):
            best = found
        if len(best) >= 8:
            break
    return best


def _terms(points):
    """Page places, from -1 to 1, as the terms of a gentle bend."""
    x, y = points[..., 0] / sheet.FRAME[0] * 2 - 1, points[..., 1] / sheet.FRAME[1] * 2 - 1
    return np.stack([np.ones_like(x), x, y, x * y, x * x, y * y, x * y * y, y * y * y], axis=-1)


def _flatten(picture, name):
    """(page number, the page seen straight from above, dots per millimetre in the photo)."""
    found = _find(picture)
    if not found:
        raise Unsuitable(f"no black square markers of the handwriting sheet were found in {name}")
    pages = [number // 8 for number in found]
    page = max(sorted(set(pages)), key=pages.count)
    places = {n: corners for n, corners in sheet.markers(page).items() if n in found}
    left, right = {n % 4 for n in places if n % 8 < 4}, {n % 4 for n in places if n % 8 >= 4}
    if len(left) < 2 or len(right) < 2:
        raise Unsuitable(f"only {len(places)} of the 8 black square markers can be seen in {name}")
    there = np.float64([c for corners in places.values() for c in corners])
    here = np.float64([c for n in places for c in found[n]])
    matrix, _ = cv2.findHomography(there, here, 0)
    if matrix is None:
        raise Unsuitable(f"the black square markers in {name} do not form a page")
    off = here - cv2.perspectiveTransform(there[None], matrix)[0]
    sides = [np.linalg.norm(found[n][k] - found[n][k - 1]) for n in places for k in range(4)]
    density = float(np.median(sides)) / sheet.MARKER
    if np.abs(off).max() > density * 6:
        raise Unsuitable(f"the paper in {name} is too crumpled or bent to be read")
    if density < COARSEST:
        raise Unsuitable(f"{name} is too small: the sheet has {density:.1f} dots per millimetre and needs {COARSEST:g}")
    # Paper is never quite flat. With all markers in view, what the straight view misses is spread as a gentle bend.
    bend = np.linalg.lstsq(_terms(there), off, rcond=None)[0] if len(places) == 8 else np.zeros((8, 2))
    step = 2.0
    grid = np.stack(np.meshgrid(np.arange(0, sheet.FRAME[0] + step, step),
                                np.arange(-ABOVE, sheet.FRAME[1] + step, step)), axis=-1)
    spots = cv2.perspectiveTransform(grid.reshape(1, -1, 2), matrix)[0].reshape(grid.shape)
    inside = np.clip(grid, 0, sheet.FRAME)
    spots = np.float32(spots + _terms(inside) @ bend)
    width, height = round(sheet.FRAME[0] * FINE), round((sheet.FRAME[1] + ABOVE) * FINE)
    # Middles of dots: dot 0 lies half a dot from the edge of the page.
    across, down = np.meshgrid(*(np.float32((np.arange(size) + 0.5) / FINE / step) for size in (width, height)))
    lookup = cv2.remap(spots, across, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if density > FINE * 1.5:                # a very fine scan: average its dots rather than skip some
        picture = cv2.GaussianBlur(picture, (0, 0), density / FINE / 2)
    flat = cv2.remap(picture, lookup, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return page, flat, density


def _printed_name(flat):
    """The name from the square code above the frame, or nothing when it cannot be read."""
    left, top, size = sheet.CODE
    rim = 2.0
    x, y = round((left - rim) * FINE), max(0, round((ABOVE + top - rim) * FINE))
    part = flat[y:round((ABOVE + top + size + rim) * FINE), max(0, x):round((left + size + rim) * FINE)]
    for scale in (0.5, 0.35, 0.75):
        small = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        small = cv2.copyMakeBorder(small, 30, 30, 30, 30, cv2.BORDER_REPLICATE)
        try:
            name = sheet.clean_name(cv2.QRCodeDetector().detectAndDecode(small)[0])
        except (cv2.error, UnicodeDecodeError):
            continue
        if name:
            return name
    return ""


def _ink(flat, density):
    """Where there is ink. The paper is evened out first, so shadows and yellow lamps do not matter."""
    small = cv2.resize(flat, None, fx=2 / FINE, fy=2 / FINE, interpolation=cv2.INTER_AREA)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), 4), (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR)
    # The darkest of the three colours shows blue, red and black pens equally well.
    light = np.zeros(flat.shape[:2], np.float32)
    for channel in range(3):
        part = np.float32(flat[..., channel]) / np.maximum(paper[..., channel], 8)
        light = part if channel == 0 else np.minimum(light, part, out=light)
    cv2.GaussianBlur(light, (0, 0), min(4.0, max(1.6, 0.45 * FINE / density)), dst=light)
    light = light[round(ABOVE * FINE):]
    writing = np.zeros(light.shape, bool)
    for char, left, top in sheet.cells():
        for (width, height), here in ((sheet.CELL, True), (sheet.label_size(char), False)):
            writing[round(top * FINE):round((top + height) * FINE), round(left * FINE):round((left + width) * FINE)] = here
    dark = light[writing & (light < 0.6)]
    if dark.size < 200:
        return np.zeros(light.shape, np.uint8)
    # Printed lines stay above 0.75, so the limit never goes that high, not even for a pale pen.
    limit = min(0.68, (1 + float(np.percentile(dark, 25))) / 2)
    return np.uint8((light < limit) & writing)


def _boxes(ink):
    """{character: (its ink, left, top)} in dots, and the characters that ran into another box."""
    count, labels, stats, middles = cv2.connectedComponentsWithStats(ink, connectivity=8)
    owners, cut = {}, set()
    cells = sheet.cells()
    width, height = sheet.CELL[0] * FINE, sheet.CELL[1] * FINE

    def owner(x, y):
        column, row = int((x - sheet.GRID_LEFT * FINE) // width), int(y // height)
        n = row * sheet.COLUMNS + column
        return n if 0 <= column < sheet.COLUMNS and 0 <= n < len(cells) else None

    for part in range(1, count):
        x, y, wide, high, area = stats[part].tolist()
        if area < SMALLEST * FINE * FINE:
            continue
        n = owner(*middles[part])
        if n is None:
            continue
        _, left, top = cells[n]
        beyond = (max(left * FINE - x, x + wide - left * FINE - width) / width,
                  max(top * FINE - y, y + high - top * FINE - height) / height)
        if max(beyond) > 0.3:       # far into the next box: two letters that touch, which are parted at the printed line
            over = {owner(px, py) for px in np.arange(x, x + wide, width / 4) for py in np.arange(y, y + high, height / 4)}
            for other in over - {None}:
                _, left, top = cells[other]
                piece = np.zeros_like(labels, bool)
                area_of = np.s_[round(top * FINE):round(top * FINE + height), round(left * FINE):round(left * FINE + width)]
                piece[area_of] = labels[area_of] == part
                if piece.sum() >= SMALLEST * FINE * FINE * 10:
                    cut.add(cells[other][0])
                    owners.setdefault(other, []).append(piece)
        else:
            owners.setdefault(n, []).append((part, x, y, wide, high))
    result = {}
    for n, parts in owners.items():
        spans = [np.array([*np.argwhere(p).min(0)[::-1], *(np.argwhere(p).max(0)[::-1] + 1)]) if isinstance(p, np.ndarray)
                 else np.array([p[1], p[2], p[1] + p[3], p[2] + p[4]]) for p in parts]
        x1, y1 = np.min(spans, axis=0)[:2]
        x2, y2 = np.max(spans, axis=0)[2:]
        mask = np.zeros((y2 - y1, x2 - x1), bool)
        for p in parts:
            mask |= p[y1:y2, x1:x2] if isinstance(p, np.ndarray) else labels[y1:y2, x1:x2] == p[0]
        char, left, top = cells[n]
        result[char] = (mask, int(x1) - round(left * FINE), int(y1) - round(top * FINE))
    return result, cut


# Drawing the letters

class Shape:
    """Curves in font units with y upwards, and how far they reach."""

    def __init__(self, contours):
        self.contours = contours                # [[pen command, ...]], one list per closed line
        points = np.float64([p for contour in contours for _, args in contour for p in args if p is not None])
        self.box = (*points.min(0), *points.max(0))

    def moved(self, *matrix):
        """The same drawing after a Transform; mirrored drawings are not needed anywhere."""
        out = RecordingPen()
        self.draw(TransformPen(out, Transform(*matrix)))
        return Shape(_split(out.value))

    def draw(self, pen):
        for contour in self.contours:
            for name, args in contour:
                getattr(pen, name)(*args)

    def __add__(self, other):
        return Shape(self.contours + other.contours)


def _split(commands):
    contours = []
    for name, args in commands:
        if name == "moveTo":
            contours.append([])
        contours[-1].append((name, args))
    return contours


def _trace(mask, bolder):
    """A Shape in dots, y upwards from the top left corner of the mask."""
    rim = 8 + int(np.ceil(bolder))
    picture = cv2.copyMakeBorder(np.uint8(mask) * 255, rim, rim, rim, rim, cv2.BORDER_CONSTANT)
    if bolder > 0:
        distance = cv2.distanceTransform(255 - picture, cv2.DIST_L2, 5)
        picture = np.uint8(distance <= bolder) * 255
    picture = cv2.cvtColor(255 - picture, cv2.COLOR_GRAY2RGBA)
    config = vtracer.Config(clustering="binary", mode="spline", filter_speckle=2, corner_threshold=70, length_threshold=6.0,
                            splice_threshold=50, path_precision=2)
    svg = vtracer.convert_pixels(picture.tobytes(), picture.shape[1], picture.shape[0], config)
    contours = []
    for tag in re.findall(r"<path\b[^>]*>", svg):
        drawn, shift = re.search(r'\bd="([^"]*)"', tag), re.search(r'translate\(\s*([-\d.]+)[ ,]+([-\d.]+)', tag)
        x, y = (float(shift[1]), float(shift[2])) if shift else (0.0, 0.0)
        pen = RecordingPen()
        parse_path(drawn[1], TransformPen(pen, Transform(1, 0, 0, -1, x - rim, rim - y)))
        # The first line of each path goes around the ink and the others around its holes.
        for n, contour in enumerate(_split(pen.value)):
            area = AreaPen()
            for name, args in contour:
                getattr(area, name)(*args)
            if abs(area.value) < 4:
                continue
            if (area.value > 0) != (n > 0):     # outlines run clockwise in TrueType, holes the other way
                back = RecordingPen()
                turn = ReverseContourPen(back)
                for name, args in contour:
                    getattr(turn, name)(*args)
                contour = back.value
            contours.append(contour)
    return Shape(contours) if contours else None


def _without_dot(shape):
    """An i or j without its dot, ready for an accent, or None when it was written in one stroke."""
    parts = []
    for contour in shape.contours:              # a hole belongs to the outline it follows
        area = AreaPen()
        for name, args in contour:
            getattr(area, name)(*args)
        if area.value < 0 or not parts:
            parts.append([])
        parts[-1].append(contour)
    parts = sorted((Shape(p) for p in parts), key=lambda p: p.box[3] - p.box[1])
    body = parts[-1]
    above = [p for p in parts[:-1] if p.box[1] > body.box[3] - (body.box[3] - body.box[1]) * 0.15]
    if not above:
        return None
    for part in parts[:-1]:
        if part not in above:
            body = body + part
    return body


def _accented(base, mark, sign, gap):
    """Put an accent over the middle of a letter, or hang it below."""
    middle = (base.box[0] + base.box[2]) / 2 - (mark.box[0] + mark.box[2]) / 2
    if sign == "\u0328":                        # an ogonek hangs from the right foot
        middle = base.box[2] - mark.box[2] - (base.box[2] - base.box[0]) * 0.05
    if sign == "\u0326":
        rise = min(0, base.box[1]) - gap - mark.box[3]
    elif sign in BELOW:
        rise = base.box[1] + gap * 0.15 - mark.box[3]
    else:
        rise = base.box[3] + gap - mark.box[1]
    return base + mark.moved(1, 0, 0, 1, middle, rise)


def _more(shapes):
    """Characters that follow from the written ones: accented letters, curly quotes, dashes and turned signs."""
    made = {}
    plain = {letter: _without_dot(shapes[letter]) if letter in shapes else None for letter in "ij"}
    if plain["i"]:
        made["\u0131"] = plain["i"]
    marks = {sign: shapes[sign] for sign in sheet.MARKS if sign in shapes}
    dot = shapes.get(".")
    if dot:
        marks["\u0307"] = dot
    if "," in shapes:
        marks["\u0326"] = shapes[","]
    if "-" in shapes:
        marks["\u0304"] = shapes["-"]
    for code in [*range(0xC0, 0x180), *range(0x218, 0x21C)]:
        char = chr(code)
        parts = unicodedata.normalize("NFD", char)
        if len(parts) != 2 or char in shapes:
            continue
        letter, sign = parts
        if char in "\u0122\u0123\u0136\u0137\u013b\u013c\u0145\u0146\u0156\u0157":
            sign = "\u0326"                     # named a cedilla in Unicode, but Latvian writes a comma
        base, mark = plain.get(letter, shapes.get(letter)), marks.get(sign)
        if char in "\u010f\u013d\u013e\u0165":  # a caron beside a tall letter is written like an apostrophe
            mark = shapes.get("'")
            if base and mark:
                made[char] = base + mark.moved(1, 0, 0, 1, base.box[2] + 25 - mark.box[0], base.box[3] - mark.box[3])
        elif char == "\u0123" and base and mark:
            turned = mark.moved(-1, 0, 0, -1, 0, 0)
            made[char] = _accented(base, turned, "\u0301", 50)
        elif base and mark:
            made[char] = _accented(base, mark, sign, 50)
    for char, source in TWINS.items():
        if source in shapes:
            made[char] = shapes[source]
    for char, stretch in (("\u2013", 1.5), ("\u2014", 2.4)):
        if "-" in shapes:
            made[char] = shapes["-"].moved(stretch, 0, 0, 1, 0, 0)
    for char, source in (("\u00a1", "!"), ("\u00bf", "?")):
        if source in shapes:
            shape = shapes[source]
            made[char] = shape.moved(-1, 0, 0, -1, 0, shape.box[1] + shape.box[3] - TALL * 0.35)
    if dot:
        step = max(dot.box[2] - dot.box[0], 40) * 2.2
        made["\u2026"] = dot + dot.moved(1, 0, 0, 1, step, 0) + dot.moved(1, 0, 0, 1, 2 * step, 0)
        made["\u00b7"] = dot.moved(1, 0, 0, 1, 0, TALL * 0.55 - dot.box[1])
        made["\u2022"] = dot.moved(1.9, 0, 0, 1.9, 0, TALL * 0.45 - 1.9 * dot.box[1])
    top = max((shapes[c].box[3] for c in "bdhklABDEH" if c in shapes), default=TALL * 1.5)
    for char, sign in (("`", "\u0300"), ("^", "\u0302"), ("\u00b4", "\u0301"), ("\u00a8", "\u0308")):
        if sign in shapes and char not in shapes:
            made[char] = shapes[sign].moved(1, 0, 0, 1, 0, top - shapes[sign].box[3])
    return made


# Spacing

def _points(shape):
    """Points along the outline, close enough together to measure it."""
    found = []
    for contour in shape.contours:
        at = None
        for name, args in contour:
            if name == "curveTo":
                a, b, c, d = np.float64([at, *args])
                t = np.linspace(0, 1, 9)[1:, None]
                found += list(a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t ** 3)
            elif name == "lineTo":
                found += [np.float64(at) + (np.float64(args[0]) - at) * t for t in np.linspace(0, 1, 17)[1:]]
            elif name == "moveTo":
                found.append(np.float64(args[0]))
            at = args[-1] if args else at
    return np.array(found)


def _placed(shape):
    """The drawing with its left edge at zero. A tail such as that of a j may reach under the letter before."""
    points = _points(shape)
    above = points[points[:, 1] > 0]
    edge = shape.box[0]
    if len(above) and shape.box[1] < -60:
        edge = min(above[:, 0].min(), edge + 160)
    return shape.moved(1, 0, 0, 1, -edge, 0)


def _sides(shape, bottom, count):
    """How far the ink is from the left and right edge of the letter, step by step upwards. Empty steps are infinite."""
    left, right, points = np.full(count, np.inf), np.full(count, np.inf), _points(shape)
    steps = np.clip(((points[:, 1] - bottom) // BAND).astype(int), 0, count - 1)
    np.minimum.at(left, steps, points[:, 0])
    np.minimum.at(right, steps, shape.box[2] - points[:, 0])
    return left, right


def _reach(side):
    """Letters come close diagonally too, so each step counts its neighbours."""
    padded = np.pad(side, 1, constant_values=np.inf)
    return np.minimum(np.minimum(padded[:-2], padded[2:]), side)


def _group(char):
    """Characters that share their kerning, or None for signs that need none."""
    char = TWINS.get(char, char)
    parts = unicodedata.normalize("NFD", char)
    if len(parts) == 2 and char not in "\u010f\u013e\u0165":
        # What reaches over a small letter, such as the bar of a T, must stay clear of an accent.
        if parts[1] in BELOW:
            return parts[0] + "\u0327"
        return parts[0] if parts[0].isupper() else parts[0] + "\u0301"
    if char.isalpha() or char in ".,:;!?'\"-\u2013\u2014\u2026()[]/":
        return char
    return None


def _kerning(groups, bearing):
    """{(left group, right group): change}. The drawings in a group are compared by their outermost ink."""
    everything = [shape for shapes in groups.values() for shape in shapes]
    bottom = min(s.box[1] for s in everything)
    count = int((max(s.box[3] for s in everything) - bottom) // BAND) + 1
    names, lefts, rights = list(groups), [], []
    for shapes in groups.values():
        sides = [_sides(shape, bottom, count) for shape in shapes]
        lefts.append(_reach(np.min([a for a, _ in sides], axis=0)))
        rights.append(_reach(np.min([b for _, b in sides], axis=0)))
    lefts, rights = np.array(lefts), np.array(rights)
    gaps = {}
    for a, name in enumerate(names):
        between = np.minimum(rights[a] + lefts, 1e6) + 2 * bearing                  # one row for every second letter
        nearest = between.min(axis=1)
        clipped = np.minimum(between, nearest[:, None] + 160)
        seen = np.isfinite(lefts) | np.isfinite(rights[a])
        looks = (clipped * seen).sum(axis=1) / seen.sum(axis=1)
        for b, other in enumerate(names):
            gaps[name, other] = (0.5 * nearest[b] + 0.5 * looks[b], nearest[b])
    small = [gaps[a, b][0] for a in names for b in names if a in FLAT_TOPPED and b in FLAT_TOPPED]
    usual = float(np.median(small or [look for look, _ in gaps.values()]))
    changes = {}
    for pair, (look, nearest) in gaps.items():
        if nearest > 1e5:                       # nothing at the same height, such as a comma and a quote
            nearest = look = 2 * bearing + 60
        change = max(min(usual - look, 40.0), -220.0, CLOSEST - nearest)
        if abs(change) >= 10:
            changes[pair] = round(change)
    return changes


# Writing the font

def _glyph_name(char, version=0):
    return f"uni{ord(char):04X}" + (f".alt{version}" if version else "")


def _features(kerning, groups, versions, everything):
    """OpenType rules: kerning between groups, and other drawings of a letter that was used a moment ago."""
    lines = ["languagesystem DFLT dflt;", "languagesystem latn dflt;"]
    if versions:
        nearby = 5
        lines.append(f"@any = [{' '.join(everything)}];")
        for number, names in enumerate(versions.values()):
            lines.append(f"lookup turn{number} {{")
            for apart in range(nearby):
                for n, before in enumerate(names):
                    after = names[(n + 1) % len(names)]
                    between = " @any" * apart
                    if after == names[0]:       # the first drawing is already there, and later rules must not change it
                        lines.append(f"  ignore sub {before}{between} {names[0]}';")
                    else:
                        lines.append(f"  sub {before}{between} {names[0]}' by {after};")
            lines.append(f"}} turn{number};")
        lines += ["feature calt {", *(f"  lookup turn{n};" for n in range(len(versions))), "} calt;"]
        for version in range(1, max(map(len, versions.values()))):
            pairs = [(names[0], names[version]) for names in versions.values() if len(names) > version]
            lines += [f"feature ss{version:02d} {{", *(f"  sub {a} by {b};" for a, b in pairs), f"}} ss{version:02d};"]
    if kerning:
        ids = {char: n for n, char in enumerate(groups)}
        used = sorted({ids[c] for pair in kerning for c in pair})
        chars = list(groups)
        lines += [f"@k{n} = [{' '.join(groups[chars[n]])}];" for n in used]
        lines += ["feature kern {", *(f"  pos @k{ids[a]} @k{ids[b]} {value};" for (a, b), value in kerning.items()),
                  "} kern;"]
    return "\n".join(lines)


def _postscript(name):
    plain = "".join(c for c in unicodedata.normalize("NFKD", name) if c.isascii() and c.isalnum())
    return plain[:48] if name.isascii() and plain else f"{plain[:32] or 'Handwriting'}{zlib.crc32(name.encode('utf-8')):08x}"


def _write(path, name, drawings, settings):
    """drawings: {character: [Shape, ...]}, the first one being the usual one."""
    bearing = 38 * float(settings.get("spacing", 1.0))
    drawings = {char: [_placed(shape) for shape in shapes] for char, shapes in drawings.items() if char not in sheet.MARKS}
    glyphs, advances, cmap, groups, versions = {}, {}, {}, {}, {}

    def add(glyph, shape):
        pen = TTGlyphPen(None)
        shape.draw(TransformPen(Cu2QuPen(pen, 0.6, reverse_direction=False), (1, 0, 0, 1, bearing, 0)))
        glyphs[glyph] = pen.glyph()
        advances[glyph] = max(1, round(shape.box[2] + 2 * bearing))

    empty = TTGlyphPen(None)
    for x1, y1, x2, y2 in ((60, 0, 440, 700), (110, 50, 390, 650)):
        corners = [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]
        empty.moveTo(corners[0])
        for corner in corners[1:] if x1 == 60 else corners[:0:-1]:
            empty.lineTo(corner)
        empty.closePath()
    glyphs[".notdef"], advances[".notdef"] = empty.glyph(), 500
    for char in sorted(drawings):
        names = [_glyph_name(char, n) for n in range(len(drawings[char]))]
        for glyph, shape in zip(names, drawings[char]):
            add(glyph, shape)
        cmap[ord(char)], groups[char] = names[0], names
        if len(names) > 1:
            versions[char] = names
    small = [advances[_glyph_name(c)] for c in "abcdeghnopqsuvxyz" if c in drawings] or [advances[g] for g in cmap.values()]
    for glyph, codes in (("space", (0x20, 0xA0)),):
        glyphs[glyph], advances[glyph] = TTGlyphPen(None).glyph(), round(float(np.median(small)) * 0.62)
        cmap.update({code: glyph for code in codes})
    order = [".notdef", "space", *(g for g in glyphs if g not in (".notdef", "space"))]
    builder = FontBuilder(EM, isTTF=True)
    builder.setupGlyphOrder(order)
    builder.setupCharacterMap(cmap)
    builder.setupGlyf(glyphs)
    table = builder.font["glyf"]
    builder.setupHorizontalMetrics({g: (advances[g], getattr(table[g], "xMin", 0)) for g in order})
    boxes = [shape.box for shapes in drawings.values() for shape in shapes]
    up, down = max(850, int(np.ceil(max(b[3] for b in boxes)))), max(250, int(np.ceil(-min(b[1] for b in boxes))))
    builder.setupHorizontalHeader(ascent=up, descent=-down, lineGap=0)
    capitals = [s.box[3] for c in "HEFTIXZ" for s in drawings.get(c, [])]
    builder.setupOS2(version=4, sTypoAscender=up, sTypoDescender=-down, sTypoLineGap=0, usWinAscent=up, usWinDescent=down,
                     sxHeight=TALL, sCapHeight=round(float(np.median(capitals))) if capitals else 700,
                     fsSelection=0b11000000, fsType=0, achVendID="NONE")
    builder.font["OS/2"].recalcUnicodeRanges(builder.font)
    builder.font["OS/2"].recalcCodePageRanges(builder.font)
    code = _postscript(name)
    builder.setupNameTable({"familyName": name, "styleName": "Regular", "uniqueFontIdentifier": f"{code}-Regular",
                            "fullName": name, "psName": f"{code}-Regular", "version": "Version 1.000"}, mac=False)
    builder.setupPost(underlinePosition=-100, underlineThickness=40)
    builder.setupHead(unitsPerEm=EM, created=SAME_DATE, modified=SAME_DATE, fontRevision=1.0)
    font = builder.font
    sets, members = {}, {}
    for char in sorted(drawings):
        key = _group(char)
        if key:
            sets.setdefault(key, []).extend(drawings[char])
            members.setdefault(key, []).extend(groups[char])
    kerning = _kerning(sets, bearing)
    rules = _features(kerning, members, versions, order[1:])
    addOpenTypeFeaturesFromString(font, rules)
    font.recalcTimestamp = False
    kind = str(settings.get("format", "ttf"))
    font.flavor = None if kind == "ttf" else kind
    font.save(path)
    return len(order), len(kerning)


def make(paths, settings, out_dir):
    names = ["the first picture", *(f"picture {n}" for n in range(2, len(paths) + 1))] if len(paths) > 1 else ["the picture"]
    pages, printed, touching, details = {}, "", set(), []
    for path, label in zip(paths, names):
        page, flat, density = _flatten(_read(path, label), label)
        if page in pages:
            raise Unsuitable(f"{label} shows page {page + 1} of the sheet, and so does another picture")
        printed = printed or _printed_name(flat)
        pages[page], cut = _boxes(_ink(flat, density))
        touching |= cut
        details.append({"page": page + 1, "characters": len(pages[page]), "dots_per_mm": round(density, 1)})
    raw = [pages[n] for n in sorted(pages) if pages[n]]
    if not any(char.isalnum() for page in raw for char in page if len(char) == 1 and char not in sheet.MARKS):
        raise Unsuitable("no writing was found in the boxes of the sheet")
    heights = [sheet.BASELINE * FINE - top for page in raw for char, (_, _, top) in page.items() if char in FLAT_TOPPED]
    capitals = [(sheet.BASELINE * FINE - top) * 0.62 for page in raw for char, (_, _, top) in page.items()
                if char.isupper()]
    printed_height = (sheet.BASELINE - sheet.X_HEIGHT) * FINE
    seen = float(np.median(heights or capitals or [printed_height]))
    scale = TALL / min(max(seen, printed_height * 0.45), printed_height * 1.7)
    bolder = float(settings.get("thicken", 0)) / scale / 2
    tidy = float(settings.get("straighten", 0.5))
    drawings = {}
    for page in raw:
        for char, (mask, left, top) in page.items():
            shape = _trace(mask, bolder)
            if shape is None:
                continue
            shape = shape.moved(scale, 0, 0, scale, left * scale, (sheet.BASELINE * FINE - top) * scale)
            # A letter far off the line is meant to be there, such as an f with a tail.
            drift = shape.box[1] * tidy if char in SITTING and abs(shape.box[1]) < STRAY else 0.0
            drawings.setdefault(char, []).append(shape.moved(1, 0, 0, 1, 0, -drift))
    made = _more({char: shapes[0] for char, shapes in drawings.items()})
    written = sorted(c for c in drawings if c not in sheet.MARKS)
    drawings.update({char: [shape] for char, shape in made.items() if char not in drawings})
    name = sheet.clean_name(settings.get("name", "")) or printed or "My Handwriting"
    kind = str(settings.get("format", "ttf"))
    out = os.path.join(out_dir, f"handwriting.{kind}")
    glyphs, pairs = _write(out, name, drawings, settings)
    missing = [c for c in sheet.CHARACTERS if c not in drawings]
    report = {"name": name, "pages": details, "written": "".join(written),
              "added": "".join(sorted(c for c in made if c not in written)),
              "missing": "".join(c for c in missing if c not in sheet.MARKS),
              "missing_accents": "".join(sheet.MARKS[c] for c in missing if c in sheet.MARKS),
              "touching": "".join(sorted(touching - set(sheet.MARKS))), "glyphs": glyphs, "kerning_pairs": pairs}
    return out, kind, report
