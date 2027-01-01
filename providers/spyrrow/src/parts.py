"""Find the separate parts of an SVG and the outline of each, in millimetres.

usvg first resolves styles, units, symbols and text, so only paths, pictures, groups and clips are left. An outline is what a
part covers from outside: holes count as covered, because nothing is laid inside of them.
"""
import copy
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from stop import Stop

SVG = "{http://www.w3.org/2000/svg}"
LABEL = "{http://www.inkscape.org/namespaces/inkscape}label"
MM = 25.4 / 96                  # an SVG has 96 units to the inch
FINE = 0.01                     # millimetres that an outline may stray from the drawing
MOST_SHAPES = 20000
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
SHOWN = ("g", "path", "image")


def _usvg(path, out, *options):
    name = "usvg.exe" if os.name == "nt" else "usvg"
    folder = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    if not os.path.isfile(os.path.join(folder, name)):
        raise Stop("provider.missing-file", "the SVG reader is not downloaded yet", "run: bin/cw add spyrrow")
    run = subprocess.run([os.path.join(folder, name), "--indent", "none", *options, path, out], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode:
        raise Stop("drawing.unreadable", f"cannot read this SVG: {(run.stderr or run.stdout).strip()[-200:]}", "open it in a design app and save it again as SVG")
    return [line for line in run.stderr.splitlines() if "usvg::text" in line]


def plain(path, folder):
    """The same picture as plain paths."""
    out = os.path.join(folder, "plain.svg")
    try:
        if _usvg(path, out):
            raise Stop("drawing.missing-font", "some words in the drawing have no font on this computer", "turn the text into outlines first, with vector.text.to-path or in the design app")
        return ET.parse(out).getroot()
    finally:
        if os.path.exists(out):
            os.remove(out)


def labels(path):
    """{id: the layer name the person typed}, which usvg does not keep."""
    try:
        return {e.get("id"): e.get(LABEL) for e in ET.parse(path).iter() if e.get("id") and e.get(LABEL)}
    except ET.ParseError:           # a compressed SVG
        return {}


def _matrix(element):
    text = element.get("transform")
    if not text:
        return IDENTITY
    a, b, c, d, e, f = (float(n) for n in re.findall(r"[-+.\deE]+", text[text.index("("):]))
    return np.array([[a, c, e], [b, d, f]])


def _times(outer, inner):
    return np.hstack([outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2:] + outer[:, 2:]])


def _place(points, matrix):
    return np.asarray(points, dtype=float).reshape(-1, 2) @ matrix[:, :2].T + matrix[:, 2]


def _curve(points):
    points = np.asarray(points)
    degree = len(points) - 1
    bend = np.linalg.norm(points[2:] - 2 * points[1:-1] + points[:-2], axis=1).max()
    count = min(max(math.ceil(math.sqrt(degree * (degree - 1) * bend / 8 / FINE)), 1), 500)
    t = np.linspace(0, 1, count + 1)[1:, None]
    if degree == 2:
        return (1 - t) ** 2 * points[0] + 2 * t * (1 - t) * points[1] + t ** 2 * points[2]
    return (1 - t) ** 3 * points[0] + 3 * t * (1 - t) ** 2 * points[1] + 3 * t ** 2 * (1 - t) * points[2] + t ** 3 * points[3]


def _contours(element, matrix):
    """[(points, closed)]. usvg writes absolute M, L, Q, C and Z only."""
    found, line = [], []
    for letter, numbers in re.findall(r"([MLQCZ])([^MLQCZ]*)", element.get("d", "")):
        points = _place(np.array(numbers.split(), dtype=float), matrix) if numbers.strip() else []
        if letter == "M":
            if len(line) > 1:
                found.append((np.array(line), False))
            line = [points[0]]
        elif letter == "Z":
            found.append((np.array([*line, line[0]]), True))
            line = [line[0]]
        elif letter == "L":
            line.append(points[0])
        else:
            line.extend(_curve([line[-1], *points]))
    if len(line) > 1:
        found.append((np.array(line), False))
    return found


def solid(shape):
    """The shape without its holes and without stray lines."""
    pieces = [piece for piece in shapely.get_parts(shapely.get_parts(shape)) if piece.geom_type == "Polygon" and piece.area > 0]
    return shapely.union_all([Polygon(piece.exterior) for piece in pieces]) if pieces else Polygon()


def _inside(points):
    """All that a line goes around, also when it crosses itself."""
    if len(points) < 3:
        return Polygon()
    ring = np.vstack([points, points[:1]])
    whole = Polygon(ring)
    return whole if whole.is_valid else solid(shapely.union_all(shapely.get_parts(shapely.polygonize([shapely.union_all([LineString(ring)])]))))


def _outline(element, matrix):
    """What one path or picture covers."""
    if element.tag == f"{SVG}image":
        x, y, w, h = (float(element.get(k, 0)) for k in ("x", "y", "width", "height"))
        return Polygon(_place([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], matrix))
    filled, lined = element.get("fill", "none") != "none", element.get("stroke", "none") != "none"
    radius = float(element.get("stroke-width", 1)) / 2 * np.linalg.norm(matrix[:, :2], 2) if lined else 0
    pointed = element.get("stroke-linejoin", "miter").startswith("miter")
    pieces = []
    for points, closed in _contours(element, matrix):
        if filled or closed:
            pieces.append(_inside(points))
        if lined:
            line = LineString(points) if np.ptp(points, axis=0).any() else Point(points[0])
            pieces.append(line.buffer(max(radius, FINE), cap_style="square" if element.get("stroke-linecap") == "square" else "round"))
            if pointed and closed and len(points) > 3 and pieces[-2].geom_type == "Polygon" and not pieces[-2].is_empty:
                pieces.append(pieces[-2].buffer(radius, join_style="mitre", mitre_limit=float(element.get("stroke-miterlimit", 4))))
    return solid(shapely.union_all(pieces)) if pieces else Polygon()


class Part:
    """name, outline, and the paths and pictures that belong to it."""

    def __init__(self, name, outline, leaves):
        self.name, self.outline, self.leaves = name, outline, leaves


class Drawing:
    def __init__(self, path, folder, way="auto"):
        self.root, self.names = plain(path, folder), labels(path)
        self.page = np.array([float(self.root.get("width")), float(self.root.get("height"))]) * MM
        self.named = {e.get("id"): e for e in self.root.iter() if e.get("id")}
        self.notes, self.leaves = [], []            # (element, outline, the groups around it)
        self._walk(self.root, IDENTITY * MM, None, ())
        if not self.leaves:
            raise Stop("drawing.empty", "this SVG shows no shapes", "give an SVG with the shapes to lay out")
        self._background()
        self.parts = self._whole() if way == "whole" else self._groups() if way == "groups" else self._touching()

    def _clip(self, name, matrix):
        clip = self.named.get(name)
        if clip is None:
            return Polygon()
        inner = _times(matrix, _matrix(clip))
        return solid(shapely.union_all([_outline(e, _times(inner, _matrix(e))) for e in clip.iter(f"{SVG}path")]))

    def _walk(self, parent, matrix, limit, around):
        for child in parent:
            if child.tag[len(SVG):] not in SHOWN or child.get("visibility") in ("hidden", "collapse"):
                continue
            inner, seen = _times(matrix, _matrix(child)), limit
            cut = re.match(r"url\(#(.+?)\)", child.get("clip-path") or "")
            if cut:
                area = self._clip(cut[1], inner)
                seen = area if limit is None else area & limit
            if child.get("filter") and "effects" not in self.notes:
                self.notes.append("effects")
            if child.tag == f"{SVG}g":
                self._walk(child, inner, seen, (*around, child))
                continue
            outline = _outline(child, inner)
            outline = outline if seen is None else solid(outline & seen)
            if not outline.is_empty:
                self.leaves.append((child, outline, around))
            if len(self.leaves) > MOST_SHAPES:
                raise Stop("drawing.too-many", f"this SVG has more than {MOST_SHAPES} shapes", "simplify it first")

    def _background(self):
        """A plain rectangle as large as the page lies behind the parts and is none itself."""
        element, outline, _ = self.leaves[0]
        x0, y0, x1, y1 = outline.bounds
        page = Polygon([(0, 0), (self.page[0], 0), tuple(self.page), (0, self.page[1])])
        if len(self.leaves) > 1 and element.tag == f"{SVG}path" and outline.area > 0.999 * (x1 - x0) * (y1 - y0) and outline.buffer(0.5).covers(page):
            self.leaves.pop(0)
            self.notes.append("background")

    def _name(self, leaves):
        """The name of the first group that holds only this part, or of its first shape."""
        elements = {id(leaf[0]) for leaf in leaves}
        for group in leaves[0][2]:
            if group.get("id") and {id(e) for e, _, around in self.leaves if any(g is group for g in around)} == elements:
                return self.names.get(group.get("id"), group.get("id"))
        found = next((e.get("id") for e, _, _ in leaves if e.get("id")), "")
        return self.names.get(found, found)

    def _part(self, leaves):
        outline = solid(shapely.union_all([leaf[1] for leaf in leaves]))
        if outline.geom_type != "Polygon":
            outline = outline.convex_hull           # loose pieces that stay together
        return Part(self._name(leaves), outline, [leaf[0] for leaf in leaves])

    def _whole(self):
        return self._finish([self._part(self.leaves)])

    def _groups(self):
        """One part for each group, or for each shape beside the groups. Groups around everything do not count."""
        depth = 0
        while all(len(leaf[2]) > depth and leaf[2][depth] is self.leaves[0][2][depth] for leaf in self.leaves):
            depth += 1
        sets = {}
        for leaf in self.leaves:
            sets.setdefault(id(leaf[2][depth] if len(leaf[2]) > depth else leaf[0]), []).append(leaf)
        return self._finish([self._part(leaves) for leaves in sets.values()])

    def _touching(self):
        """Shapes that touch, or lie inside of one another, are one part."""
        outlines = [leaf[1] for leaf in self.leaves]
        first, second = shapely.STRtree(outlines).query(outlines, predicate="intersects")
        root = list(range(len(outlines)))

        def find(n):
            while root[n] != n:
                root[n] = root[root[n]]
                n = root[n]
            return n
        for a, b in zip(first.tolist(), second.tolist()):
            root[max(find(a), find(b))] = min(find(a), find(b))
        sets = {}
        for n, leaf in enumerate(self.leaves):
            sets.setdefault(find(n), []).append(leaf)
        return self._finish([self._part(leaves) for leaves in sets.values()])

    def _finish(self, parts):
        used = {part.name for part in parts}
        for n, part in enumerate(parts, 1):
            if not part.name:
                part.name = next(name for name in (f"part-{n}" + "x" * k for k in range(99)) if name not in used)
                used.add(part.name)
        return parts

    def copy_of(self, part):
        """The part alone, with the groups around it, so that it keeps its look."""
        keep = {id(leaf) for leaf in part.leaves}

        def prune(parent):
            out = []
            for child in parent:
                if child.tag == f"{SVG}g":
                    inside = prune(child)
                    if not inside:
                        continue
                    new = ET.Element(child.tag, {k: v for k, v in child.attrib.items() if k != "id"})
                    new.extend(inside)
                elif id(child) in keep:
                    new = copy.deepcopy(child)
                    new.attrib.pop("id", None)
                else:
                    continue
                out.append(new)
            return out
        return prune(self.root)

    def definitions(self):
        return [copy.deepcopy(child) for child in self.root if child.tag[len(SVG):] not in SHOWN]
