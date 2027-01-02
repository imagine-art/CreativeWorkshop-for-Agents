"""Read an SVG as lines to follow or as the areas it shows, in millimetres.

usvg first resolves styles, units, symbols, text and nested pictures, so only paths, groups, clips and masks are left.
"""
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon

SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}href"
LABEL = "{http://www.inkscape.org/namespaces/inkscape}label"
MM = 25.4 / 96                  # an SVG has 96 units to the inch
MOST_SHAPES = 50000
MOST_DASHES = 100000
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
NOTHING = Polygon()
CAPS = {"butt": "flat", "round": "round", "square": "square"}
ANY_FONT = r"[' ](serif|sans-serif|cursive|fantasy|monospace)\b"
# The font to use where a drawing allows any of a kind. usvg itself knows only the first of each, and Linux has none of those.
KINDS = {
    "serif": ("Times New Roman", "Liberation Serif", "Tinos", "Times", "Noto Serif", "DejaVu Serif", "FreeSerif"),
    "sans-serif": ("Arial", "Liberation Sans", "Arimo", "Helvetica", "Noto Sans", "DejaVu Sans", "FreeSans"),
    "monospace": ("Courier New", "Liberation Mono", "Cousine", "Menlo", "Noto Sans Mono", "DejaVu Sans Mono", "FreeMono"),
    "cursive": ("Comic Sans MS", "Comic Neue", "Apple Chancery", "URW Chancery L", "Z003"),
    "fantasy": ("Impact", "Anton", "Papyrus"),
}


def _usvg():
    name = "usvg.exe" if os.name == "nt" else "usvg"
    folder = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise ValueError("the verified SVG reader is missing. Prepare this tool again")
    return path


def _flatten(path, out, *options):
    """Run usvg and return its complaints about fonts."""
    run = subprocess.run([_usvg(), "--indent", "none", *options, path, out],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode:
        raise ValueError(f"cannot read this SVG: {(run.stderr or run.stdout).strip()[-300:]}")
    return [re.sub(r"^.*?\): ", "", line).rstrip(".") for line in run.stderr.splitlines() if "usvg::text" in line]


def _any_of_a_kind(path, out):
    """The usvg options that name an installed font for each kind, and for lettering that names no font at all."""
    run = subprocess.run([_usvg(), "--list-fonts", path, out], capture_output=True, text=True, encoding="utf-8", errors="replace")
    # usvg lists them in another order on every computer. Fonts of symbols come last, because they have no letters.
    installed = sorted(set(re.findall(r"'([^']+) \([^()']*\)'", run.stdout)),
                       key=lambda name: (bool(re.search("dingbat|emoji|icon|symbol|webding|wingding|^D0500", name, re.I)), name))
    found = {kind: next((name for name in names if name in installed), None) for kind, names in KINDS.items()}
    spare = found["sans-serif"] or found["serif"] or next(iter(installed), None)
    if not spare:
        return {}
    return {"--font-family": found["serif"] or spare, **{f"--{kind}-family": name or spare for kind, name in found.items()}}


def _can_have_text(data):
    """Whether there may be lettering in an SVG, which can also be compressed."""
    return data.startswith(b"\x1f\x8b") or b"text" in data


def utf8(data):
    """The SVG in UTF-8, because usvg reads nothing else. PowerShell saves UTF-16."""
    try:
        return data.decode("utf-16").encode() if data[:2] in (b"\xff\xfe", b"\xfe\xff") else data
    except UnicodeError:
        return data             # damaged, and usvg says so


def simplify(path, folder):
    """The same picture as plain paths. Lettering whose font is missing is refused.

    Without the font, usvg leaves the lettering out, or draws it in Times New Roman where that is installed. The
    second run takes that stand-in away, so both cases are noticed. A drawing that itself allows any serif or
    sans-serif font gets one.
    """
    source, out, trial = (os.path.join(folder, name) for name in ("source.svg", "plain.svg", "trial.svg"))
    links = "--resources-dir", os.path.dirname(os.path.abspath(path))       # for pictures next to the drawing
    with open(path, "rb") as f:
        data = utf8(f.read())
    try:
        with open(source, "wb") as f:
            f.write(data)
        lost, kinds = _flatten(source, out, *links), {}
        if lost:
            kinds = _any_of_a_kind(source, out)
            lost = _flatten(source, out, *links, *sum(kinds.items(), ()))
        if _can_have_text(data) and not lost:
            lost = [line for line in _flatten(source, trial, *links, *sum({**kinds, "--serif-family": "no stand-in"}.items(), ()))
                    if not re.search(ANY_FONT, line)]
        if lost:
            raise ValueError(f"some lettering has no font on this computer ({lost[0]}). "
                             "Convert the text to outlines in the design app, or install the font")
        return ET.parse(out).getroot()
    finally:
        for name in (source, out, trial):
            if os.path.exists(name):
                os.remove(name)


def labels(path):
    """{group id: the layer name the person typed}, which usvg does not keep."""
    with open(path, "rb") as f:
        data = utf8(f.read())
    try:
        drawing = ET.fromstring(data.decode())           # as text, or the parser believes a first line that says UTF-16
        return {e.get("id"): e.get(LABEL) for e in drawing.iter(f"{SVG}g") if e.get("id") and e.get(LABEL)}
    except (ET.ParseError, UnicodeError):       # a compressed SVG
        return {}


def rgb(text):
    return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))


def light(color):
    return (0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]) / 255


def _matrix(element):
    text = element.get("transform")
    if not text:
        return IDENTITY
    a, b, c, d, e, f = (float(n) for n in re.findall(r"[-+.\deE]+", text[text.index("("):]))
    return np.array([[a, c, e], [b, d, f]])


def _times(outer, inner):
    return np.hstack([outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2:] + outer[:, 2:]])


def _place(points, matrix):
    return np.asarray(points, dtype=float) @ matrix[:, :2].T + matrix[:, 2]


def _reference(element, name):
    match = re.match(r"url\(#(.+?)\)", element.get(name) or "")
    return match and match[1]


def _angle(a, b):
    """How far each direction in a turns to the one in b."""
    return np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(axis=-1))


def _curve(points, tolerance, radius):
    """Points along a quadratic or cubic curve, without its start.

    They are close enough for the curve itself and for a line drawn beside it at the given distance.
    """
    points = np.asarray(points)
    degree = len(points) - 1
    bend = np.linalg.norm(points[2:] - 2 * points[1:-1] + points[:-2], axis=1).max()
    count = math.sqrt(degree * (degree - 1) * bend / 8 / tolerance)
    if radius > tolerance:
        legs = np.diff(points, axis=0)
        legs = legs[np.linalg.norm(legs, axis=1) > 0]
        turn = np.abs(_angle(legs[:-1], legs[1:])).sum() if len(legs) > 1 else 0
        count = max(count, 1.5 * turn / _step(radius, tolerance))
    t = np.linspace(0, 1, min(max(math.ceil(count), 1), 2000) + 1)[1:, None]
    if degree == 2:
        return (1 - t) ** 2 * points[0] + 2 * t * (1 - t) * points[1] + t ** 2 * points[2]
    return ((1 - t) ** 3 * points[0] + 3 * t * (1 - t) ** 2 * points[1]
            + 3 * t ** 2 * (1 - t) * points[2] + t ** 3 * points[3])


def _step(radius, tolerance):
    """The angle between two points on a circle whose straight connection stays within the tolerance."""
    return 2 * math.acos(max(1 - tolerance / radius, 0))


def quarter(radius, tolerance):
    """How many straight pieces a quarter of a circle needs."""
    return min(max(math.ceil(math.pi / 2 / _step(radius, tolerance)), 2), 500) if radius > tolerance else 2


def _contours(element, matrix, tolerance, radius=0.0):
    """[(points, closed)]. usvg writes absolute M, L, Q, C and Z only. A line without length is a single point."""
    contours, line = [], []

    def finish(closed):
        if len(line) > 1:
            points = np.array(line)
            contours.append((points[np.append(True, np.any(np.diff(points, axis=0) != 0, axis=1))], closed))

    for letter, numbers in re.findall(r"([MLQCZ])([^MLQCZ]*)", element.get("d", "")):
        points = _place(np.array(numbers.split(), dtype=float).reshape(-1, 2), matrix)
        if letter == "M":
            finish(False)
            line = [points[0]]
        elif letter == "L":
            line.append(points[0])
        elif letter == "Z":
            line.append(line[0])
            finish(True)
            line = [line[0]]                # a path may go on from where the last shape closed
        else:
            line.extend(_curve([line[-1], *points], tolerance, radius))
    finish(False)
    return contours


def polygons(shape):
    """The parts of a result that have an area. Cutting shapes can leave stray points and lines."""
    if shape.geom_type == "Polygon":
        return [] if shape.is_empty else [shape]
    return [part for piece in getattr(shape, "geoms", []) for part in polygons(piece)]


def area_of(shape):
    parts = polygons(shape)
    return parts[0] if len(parts) == 1 else MultiPolygon(parts) if parts else NOTHING


def join(shapes):
    return area_of(shapely.union_all([s for s in shapes if not s.is_empty]))


def _winding(points, contours):
    """How many times the contours run around each point."""
    turns = np.zeros(len(points), dtype=int)
    x, y = points[:, :1], points[:, 1:]
    for line in contours:
        a, b = line, np.roll(line, -1, axis=0)
        inside = (a[:, 1] <= y) != (b[:, 1] <= y)
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        turns += (inside & (cross > x)) @ np.where(b[:, 1] > a[:, 1], 1, -1)
    return turns


def filled(contours, even_odd):
    """The area that closed contours paint, which may cross themselves and each other."""
    contours = [points for points in contours if len(points) > 2]
    if not contours:
        return NOTHING
    if len(contours) == 1:
        shape = Polygon(contours[0])
        if shape.is_valid:
            return shape
    edges = shapely.union_all([LineString(np.vstack([c, c[:1]])) for c in contours])
    cells = shapely.get_parts(shapely.polygonize([edges]))
    if not len(cells):
        return NOTHING
    turns = _winding(shapely.get_coordinates(shapely.point_on_surface(cells)), contours)
    return join(cells[turns % 2 == 1 if even_odd else turns != 0])


def _dashes(points, closed, pattern, offset):
    """The visible pieces of a dashed line. On a closed line the last dash runs on into the first one."""
    if len(pattern) % 2:
        pattern = pattern * 2
    along = np.append(0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    length, period = along[-1], sum(pattern)
    if period <= 0 or min(pattern) < 0:
        return [points]
    if length / period * len(pattern) > MOST_DASHES:
        raise ValueError("this SVG has a line with over 100,000 dashes. Draw it as a plain line")
    pieces, at, index = [], -(offset % period), 0
    while at < length:
        start, end = max(at, 0), min(at + pattern[index % len(pattern)], length)
        if index % 2 == 0 and end > start:
            inner = (along > start) & (along < end)
            ends = [[np.interp(s, along, points[:, k]) for k in (0, 1)] for s in (start, end)]
            pieces.append(np.vstack([ends[0], points[inner], ends[1]]))
        at += pattern[index % len(pattern)]
        index += 1
    if closed and len(pieces) > 1 and np.allclose(pieces[0][0], pieces[-1][-1]):
        pieces[0] = np.vstack([pieces.pop(), pieces[0][1:]])
    return pieces


def _tips(points, closed, radius, limit, smooth):
    """The pointed corners of a line. Shapely blunts them in its own way, which is not how an SVG looks."""
    legs = np.diff(points, axis=0)
    legs /= np.linalg.norm(legs, axis=1)[:, None]
    before, after, corners = legs[:-1], legs[1:], points[1:-1]
    if closed:
        before, after = np.vstack([before, legs[-1:]]), np.vstack([after, legs[:1]])
        corners = np.vstack([corners, points[:1]])
    turn = _angle(before, after)
    reach = np.cos(turn / 2)
    tips = []
    for at in np.flatnonzero((np.abs(turn) > smooth) & (reach * limit >= 1)):
        side = -np.sign(turn[at])
        a, b = (side * radius * np.array([-leg[at][1], leg[at][0]]) for leg in (before, after))
        middle = (a + b) / np.linalg.norm(a + b) * radius / reach[at]
        tips.append(Polygon(corners[at] + np.array([[0, 0], a, middle, b])))
    return tips


class Shape:
    """One path of the drawing: where it is, how it is painted and what it is cut off by."""

    def __init__(self, element, matrix, visible, names, fill, stroke):
        self.element, self.matrix, self.visible, self.names = element, matrix, visible, names
        self.fill, self.stroke = fill, stroke           # (colour, opacity) or None
        self.color = (stroke or fill)[0]

    def _dash(self):
        text = self.element.get("stroke-dasharray", "")
        return [float(n) for n in re.split(r"[\s,]+", text.strip()) if n], float(self.element.get("stroke-dashoffset", 0))

    def fill_area(self, tolerance, rule="fill-rule"):
        contours = [points for points, _ in _contours(self.element, self.matrix, tolerance)]
        return filled(contours, self.element.get(rule) == "evenodd")

    def stroke_area(self, tolerance):
        """The area of a line with its thickness. It is drawn before the transform, which may stretch it."""
        radius = float(self.element.get("stroke-width", 1)) / 2
        zoom = np.linalg.norm(self.matrix[:, :2], 2)
        if radius <= 0 or abs(np.linalg.det(self.matrix[:, :2])) < 1e-12:
            return NOTHING
        fine = tolerance / zoom
        cap = CAPS[self.element.get("stroke-linecap", "butt")]
        rounded = self.element.get("stroke-linejoin") == "round"
        pointed = self.element.get("stroke-linejoin", "miter").startswith("miter")
        smooth = 1.2 * _step(radius, fine) if radius > fine else 0.1
        pattern, offset = self._dash()
        parts = []
        for points, closed in _contours(self.element, IDENTITY, fine, radius):
            if len(points) == 1:
                if cap != "flat":
                    parts.append(shapely.buffer(shapely.points(points[0]), radius, quad_segs=quarter(radius, fine),
                                                cap_style=cap))
                continue
            for line in _dashes(points, closed, pattern, offset) if pattern else [points]:
                whole = closed and not pattern and len(line) > 3
                parts.append(shapely.buffer(shapely.linearrings(line) if whole else LineString(line), radius,
                                            quad_segs=quarter(radius, fine), cap_style=cap,
                                            join_style="round" if rounded else "bevel"))
                if pointed and len(line) > 2:
                    parts += _tips(line, whole, radius, float(self.element.get("stroke-miterlimit", 4)), smooth)
        return shapely.transform(join(parts), lambda points: _place(points, self.matrix))

    def areas(self, tolerance):
        """[(area, colour, opacity)], bottom to top."""
        order = ("stroke", "fill") if self.element.get("paint-order", "").startswith("stroke") else ("fill", "stroke")
        found = []
        for name in order:
            paint = getattr(self, name)
            if paint:
                area = self.fill_area(tolerance) if name == "fill" else self.stroke_area(tolerance)
                if self.visible is not None and not area.is_empty:
                    area = area_of(area & self.visible)
                if not area.is_empty:
                    found.append((area, *paint))
        return found

    def lines(self, tolerance):
        """[(points, closed)]: the edge of a filled shape, or the middle of a line. A dot is a single point."""
        edges = []
        if self.fill:
            area = self.fill_area(tolerance)
            if area.area > 1e-6 * area.length ** 2:            # a plain line has a fill that shows nothing
                if self.visible is not None:
                    area = area_of(area & self.visible)
                    edges = [(np.array(ring.coords), True) for part in polygons(area)
                             for ring in (part.exterior, *part.interiors)]
                else:
                    edges = [(points if (points[0] == points[-1]).all() else np.vstack([points, points[:1]]), True)
                             for points, _ in _contours(self.element, self.matrix, tolerance) if len(points) > 2]
        if not self.stroke:
            return edges
        pattern, offset = self._dash()
        found = []
        if pattern:
            fine = tolerance / max(np.linalg.norm(self.matrix[:, :2], 2), 1e-12)
            for points, closed in _contours(self.element, IDENTITY, fine):
                if len(points) == 1 or (edges and len(points) > 2):
                    continue
                found += [(_place(piece, self.matrix), False) for piece in _dashes(points, closed, pattern, offset)]
        else:
            found = _contours(self.element, self.matrix, tolerance)
            if edges:   # A filled compound path may also include standalone strokes.
                found = [(points, closed) for points, closed in found if len(points) <= 2]
        if self.visible is None:
            return edges + found
        kept = edges
        for points, closed in found:
            line = LineString(points if len(points) > 1 else np.repeat(points, 2, axis=0))
            if self.visible.covers(line):
                kept.append((points, closed))
                continue
            inside = shapely.line_merge(line & self.visible)
            kept += [(np.array(part.coords), False) for part in shapely.get_parts(inside)
                     if part.geom_type == "LineString"]
        return kept


class Drawing:
    """The visible paths of an SVG, bottom to top. y points down, as in the SVG."""

    def __init__(self, root, names, scale, tolerance):
        self.tolerance, self.labels = tolerance, names
        self.named = {e.get("id"): e for e in root.iter() if e.get("id")}
        self.notes, self.shapes = [], []
        self.page = np.array([float(root.get("width")), float(root.get("height"))]) * scale
        self._walk(root, IDENTITY * scale, 1.0, None, (), self.shapes)
        while self.shapes and all(len(s.names) > 1 and s.names[0] == self.shapes[0].names[0] for s in self.shapes):
            for shape in self.shapes:           # one group around everything is no layer
                shape.names = shape.names[1:]

    def _note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def _paint(self, element, name, seen):
        """The one colour and opacity that stand for a paint."""
        seen *= float(element.get(f"{name}-opacity", 1))
        text = element.get(name, "none")
        color = None
        if text.startswith("#"):
            color = rgb(text)
        elif text != "none":
            color, alpha = self._average(self.named.get(_reference(element, name)))
            seen *= alpha
        return (color, seen) if color is not None and seen > 0 else None

    def _average(self, source):
        while source is not None and source.find(f"{SVG}stop") is None and source.get(XLINK, "")[1:] in self.named:
            source = self.named[source.get(XLINK)[1:]]
        if source is None:
            return None, 0.0
        if source.tag == f"{SVG}pattern":
            self._note("A pattern fill was read as one plain colour")
            return next((rgb(e.get("fill")) for e in source.iter(f"{SVG}path") if e.get("fill", "").startswith("#")),
                        (128, 128, 128)), 1.0
        stops = [(float(s.get("offset", 0)), *rgb(s.get("stop-color", "#000000")), float(s.get("stop-opacity", 1)))
                 for s in source.iter(f"{SVG}stop")]
        if not stops:
            return None, 0.0
        self._note("A gradient was read as its average colour")
        stops = np.array([(0.0, *stops[0][1:]), *stops, (1.0, *stops[-1][1:])])
        share = np.diff(stops[:, 0])
        mean = ((stops[1:, 1:] + stops[:-1, 1:]) / 2 * share[:, None]).sum(axis=0) / max(share.sum(), 1e-9)
        return tuple(min(int(round(c)), 240) for c in mean[:3]), float(mean[3])     # never plain white, which is empty

    def _clip(self, name, matrix):
        """The area a clip path leaves visible."""
        clip = self.named.get(name)
        if clip is None:
            return NOTHING
        inner = _times(matrix, _matrix(clip))
        area = self._clip_parts(clip, inner)
        if _reference(clip, "clip-path"):
            area = area_of(area & self._clip(_reference(clip, "clip-path"), matrix))
        return area

    def _clip_parts(self, parent, matrix):
        parts = []
        for child in parent:
            inner = _times(matrix, _matrix(child))
            if child.tag == f"{SVG}path" and child.get("visibility") not in ("hidden", "collapse"):
                part = Shape(child, inner, None, (), (None, 1), None).fill_area(self.tolerance, "clip-rule")
            elif child.tag == f"{SVG}g":
                part = self._clip_parts(child, inner)
            else:
                continue
            if _reference(child, "clip-path"):
                part = area_of(part & self._clip(_reference(child, "clip-path"), inner))
            parts.append(part)
        return join(parts)

    def _mask(self, name, matrix):
        """The area a mask leaves at least half visible."""
        mask = self.named.get(name)
        if mask is None:
            return NOTHING
        x, y, w, h = (float(mask.get(k)) for k in ("x", "y", "width", "height"))
        frame = Polygon(_place([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], matrix))
        inside = []
        self._walk(mask, matrix, 1.0, frame, (), inside)
        area, by_alpha = NOTHING, mask.get("mask-type") == "alpha"
        for shape in inside:
            for part, color, alpha in shape.areas(self.tolerance):
                if (1.0 if by_alpha else light(color)) * alpha >= 0.5:
                    area = join([area, part])
                elif alpha >= 0.5:
                    area = area_of(area - part)
        if _reference(mask, "mask"):
            area = area_of(area & self._mask(_reference(mask, "mask"), matrix))
        return area

    def _walk(self, parent, matrix, opacity, visible, names, shapes):
        for child in parent:
            if child.tag == f"{SVG}image":
                self._note("A photo inside the SVG was left out. Trace it to shapes first")
            if child.tag not in (f"{SVG}g", f"{SVG}path") or child.get("visibility") in ("hidden", "collapse"):
                continue
            inner, seen, area = _times(matrix, _matrix(child)), opacity * float(child.get("opacity", 1)), visible
            for cut, reader in (("clip-path", self._clip), ("mask", self._mask)):
                if _reference(child, cut):
                    limit = reader(_reference(child, cut), inner)
                    area = limit if area is None else area_of(area & limit)
            if child.get("filter"):
                self._note("Shadows, blurs and other effects were left out")
            if seen <= 0 or area is not None and area.is_empty:
                continue
            if area is not None:
                shapely.prepare(area)
            if child.tag == f"{SVG}g":
                name = child.get("id")
                self._walk(child, inner, seen, area, (*names, self.labels.get(name, name)) if name else names, shapes)
                continue
            fill, stroke = (self._paint(child, name, seen) for name in ("fill", "stroke"))
            if fill or stroke:
                shapes.append(Shape(child, inner, area, names, fill, stroke))
            if len(shapes) > MOST_SHAPES:
                raise ValueError(f"this SVG has more than {MOST_SHAPES} shapes. Simplify it first")
