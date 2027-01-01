"""Paint an SVG, already flattened by usvg, through a writer that knows only solid shapes, lines, clips and pictures.

Blur, see-through layers and whatever else the format cannot hold become small pictures. Each one shows everything
below it too, so it can simply be placed on top. All other shapes stay shapes.
"""
import io
import math
import re
import xml.etree.ElementTree as ET

import resvg_py
from PIL import Image, ImageChops

SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}href"
ET.register_namespace("", SVG[1:-1])
ET.register_namespace("xlink", XLINK[1:-5])
WHITE = (255, 255, 255)
MOST_PICTURES = 200             # beyond this, one picture of the whole page is smaller and quicker
MOST_TILES = 20_000             # shapes to write for one pattern
MOST_PIXELS = 40_000_000        # in one picture
IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def shallow(element):
    """A copy with its own attributes and list of children, but the same children."""
    own = ET.Element(element.tag, dict(element.attrib))
    own.extend(element)
    return own


def times(m, n):
    """The matrix that applies n first and then m."""
    return (m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1], m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3],
            m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5])


def place(m, x, y):
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


def stretch(m):
    """The largest and smallest zoom of a matrix."""
    a, b = math.hypot(m[0] + m[3], m[1] - m[2]) / 2, math.hypot(m[0] - m[3], m[1] + m[2]) / 2
    return a + b, abs(a - b)


def matrix_of(element, name="transform"):
    text = element.get(name)
    return tuple(float(n) for n in re.findall(r"[-+.\deE]+", text[text.index("("):])) if text else IDENTITY


def segments(element):
    """[(letter, points)] with only M, L, C and Z. usvg writes absolute M, L, Q, C and Z."""
    found, at, start = [], (0.0, 0.0), (0.0, 0.0)
    for letter, text in re.findall(r"([MLQCZ])([^MLQCZ]*)", element.get("d", "")):
        numbers = [float(n) for n in text.split()]
        points = list(zip(numbers[::2], numbers[1::2]))
        if letter == "Q":
            (x, y), end = points
            points = [((at[0] + 2 * x) / 3, (at[1] + 2 * y) / 3), ((end[0] + 2 * x) / 3, (end[1] + 2 * y) / 3), end]
            letter = "C"
        found.append((letter, points))
        at = points[-1] if points else start
        if letter == "M":
            start = at
    return found


def moved(path, m):
    return [(letter, [place(m, *p) for p in points]) for letter, points in path]


def with_dots(path, cap, step):
    """Give a line without length a tiny one, or it would not show its round or square ends."""
    found = []
    for letter, points in path:
        if letter == "M" or not found:
            found.append([])
        found[-1].append((letter, points))
    for i, line in enumerate(found):
        start = line[0][1][0]
        if len(line) > 1 and all(p == start for _, points in line for p in points):
            found[i] = [] if cap == "butt" else [("M", [start]), ("L", [(start[0] + step, start[1])])]
    return [segment for line in found for segment in line]


def box_of(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def path_box(path):
    return box_of([p for _, points in path for p in points])


def grown(box, by):
    return box[0] - by, box[1] - by, box[2] + by, box[3] + by


def meet(a, b):
    """The common part of two boxes, or None."""
    box = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return box if box[0] < box[2] and box[1] < box[3] else None


def rgb(text):
    return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))


class Stroke:
    def __init__(self, element):
        self.width = float(element.get("stroke-width", 1))
        self.cap = element.get("stroke-linecap", "butt")
        join = element.get("stroke-linejoin", "miter")
        self.join = join if join in ("round", "bevel") else "miter"
        self.limit = float(element.get("stroke-miterlimit", 4))
        self.dashes = [float(n) for n in re.split(r"[\s,]+", element.get("stroke-dasharray", "").strip()) if n]
        self.offset = float(element.get("stroke-dashoffset", 0))

    def reach(self):
        """How far from its path a line can paint."""
        return self.width / 2 * max(self.limit if self.join == "miter" else 1, math.sqrt(2))


class Gradient:
    """A gradient that runs on in its last colour and hides what is below it."""

    def __init__(self, element, stops):
        self.stops, self.matrix = stops, matrix_of(element, "gradientTransform")
        names = ("x1", "y1", "x2", "y2") if element.tag == f"{SVG}linearGradient" else ("fx", "fy", "fr", "cx", "cy", "r")
        self.coords = [float(element.get(n, element.get(n[1:], 0) if n in ("fx", "fy") else 0)) for n in names]


class Artwork:
    def __init__(self, root, dpi):
        self.root = root
        self.size = float(root.get("width")), float(root.get("height"))
        self.page = (0.0, 0.0, *self.size)
        self.named = {e.get("id"): e for e in root.iter() if e.get("id")}
        self.clip_count = 0
        self.clip_checks = {}
        self._lay_tiles(root, IDENTITY)
        self.dpi, self.zoom = dpi, 1.0
        self.pictures = 0
        self.lowest_dpi = dpi
        self.painted = []               # boxes that are no longer white paper

    def paint(self, writer, scale):
        """scale: how much larger than the SVG the artwork is. The writer gets sizes in 96ths of an inch."""
        self.writer, self.scale = writer, scale
        self.zoom = self.dpi / 96 * scale               # picture pixels for each unit of the SVG
        self.steps, self.pictures, self.painted, self.lowest_dpi = [], 0, [], self.dpi
        self.overflows = False
        self._walk(self.root, IDENTITY, self.page, 1.0, ())
        if self.pictures > MOST_PICTURES:
            self.steps, self.pictures = [], 0
            self._picture((), self.page)
        if self.overflows:
            writer.crop()
        for step in self.steps:
            step()

    def _add(self, action, *args):
        self.steps.append(lambda: action(*args))

    def _to_page(self, m=IDENTITY):
        return times((self.scale, 0, 0, self.scale, 0, 0), m)

    def _reference(self, element, name):
        match = re.match(r"url\(#(.+?)\)", element.get(name) or "")
        return match and self.named.get(match[1])

    # Patterns

    def _lay_tiles(self, parent, m):
        """Repeat the shapes of each pattern, because a picture of it would round the tiles to whole pixels."""
        for index, child in enumerate(list(parent)):
            if child.tag == f"{SVG}g":
                self._lay_tiles(child, times(m, matrix_of(child)))
            elif child.tag == f"{SVG}path":
                pattern = self._reference(child, "fill")
                if pattern is not None and pattern.tag == f"{SVG}pattern":
                    tiles = self._tiles(child, pattern, times(m, matrix_of(child)))
                    if tiles is not None:
                        parent[index] = tiles

    def _clip_to(self, path, even_odd):
        """The reference to a new clip path."""
        self.clip_count += 1
        name = f"tile-clip-{self.clip_count}"
        while name in self.named:
            name += "x"
        clip = ET.Element(f"{SVG}clipPath", {"id": name})
        ET.SubElement(clip, f"{SVG}path", {"d": path, "clip-rule": "evenodd" if even_odd else "nonzero"})
        definitions = ET.Element(f"{SVG}defs")
        definitions.append(clip)
        self.root.insert(len(self.root), definitions)
        self.named[name] = clip
        return f"url(#{name})"

    def _tiles(self, element, pattern, m):
        """The path as a group: the tiles inside its outline and, if it has one, its line."""
        x, y, w, h = (float(pattern.get(name, 0)) for name in ("x", "y", "width", "height"))
        own = matrix_of(pattern, "patternTransform")
        path = segments(element)
        if w <= 0 or h <= 0 or not path or stretch(times(m, own))[1] < 1e-9:
            return None
        area = meet(path_box(moved(path, m)), self.page)
        if area is None:
            return None
        a, b, c, d, e, f = times(m, own)                    # which tiles touch the visible part
        size = a * d - b * c
        back = d / size, -b / size, -c / size, a / size, (c * f - d * e) / size, (b * e - a * f) / size
        left, top, right, bottom = self._frame({"x": area[0], "y": area[1], "width": area[2] - area[0],
                                                "height": area[3] - area[1]}, back)
        columns = range(math.floor((left - x) / w), math.ceil((right - x) / w))
        rows = range(math.floor((top - y) / h), math.ceil((bottom - y) / h))
        shapes = sum(1 for e in pattern.iter() if e.tag in (f"{SVG}path", f"{SVG}image"))
        if len(columns) * len(rows) * max(shapes, 1) > MOST_TILES:
            return None
        group = ET.Element(f"{SVG}g")
        if element.get("transform"):
            group.set("transform", element.get("transform"))
        inside = ET.Element(f"{SVG}g", {"clip-path": self._clip_to(element.get("d"), element.get("fill-rule") == "evenodd")})
        if float(element.get("fill-opacity", 1)) < 1:
            inside.set("opacity", element.get("fill-opacity"))
        turned = ET.SubElement(inside, f"{SVG}g", {"transform": f"matrix({' '.join(map(repr, own))})"})
        boxes = [box for child in pattern if (box := self._bounds(child, IDENTITY))]
        spills = any(not (l >= -1e-4 and t >= -1e-4 and r <= w + 1e-4 and b <= h + 1e-4) for l, t, r, b in boxes)
        edge = spills and self._clip_to(f"M 0 0 L {w} 0 L {w} {h} L 0 {h} Z", False)
        for row in rows:
            for column in columns:
                at = (1, 0, 0, 1, x + column * w, y + row * h)
                tile = ET.SubElement(turned, f"{SVG}g", {"transform": f"matrix({' '.join(map(repr, at))})"})
                if edge:
                    tile.set("clip-path", edge)
                tile.extend([shallow(child) for child in pattern])
                self._lay_tiles(tile, times(times(m, own), at))
        parts = [inside]
        if element.get("stroke", "none") != "none":
            line = shallow(element)
            line.set("fill", "none")
            line.attrib.pop("transform", None)
            parts.insert(0 if element.get("paint-order", "").startswith("stroke") else 1, line)
        group.extend(parts)
        return group

    # What the format can hold

    def _clips(self, element, m):
        """[(path, even_odd)] to clip by in turn, or None if only a picture shows it."""
        found, clip = [], self._reference(element, "clip-path")
        while clip is not None:
            inner = times(m, matrix_of(clip))
            path, rules, boxes = [], set(), []
            for child in clip:
                if child.tag != f"{SVG}path" or child.get("clip-path") or child.get("visibility", "visible") != "visible":
                    return None
                part = moved(segments(child), times(inner, matrix_of(child)))
                if not part:
                    continue
                box = path_box(part)
                if any(meet(box, other) for other in boxes):        # together they could cancel out
                    return None
                boxes.append(box)
                rules.add(child.get("clip-rule") == "evenodd")
                path += part
            if len(rules) > 1 or not self._can_clip(path, True in rules):
                return None
            found.append((path, True in rules))
            clip = self._reference(clip, "clip-path")
        return found

    def _can_clip(self, path, even_odd):
        """Whether the format clips by this path as the SVG does. A star drawn in one line has a hole by one rule only."""
        if self.writer.both_clip_rules or even_odd or not path:
            return True
        key = str(path)
        if key not in self.clip_checks:
            x0, y0, x1, y1 = path_box(path)
            data = " ".join(" ".join([letter, *(f"{x!r} {y!r}" for x, y in points)]) for letter, points in path)
            looks = [resvg_py.svg_to_bytes(skip_system_fonts=True, background="#ffffff", svg_string=(
                f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" preserveAspectRatio="none" '
                f'viewBox="{x0} {y0} {max(x1 - x0, 1e-6)} {max(y1 - y0, 1e-6)}"><path fill-rule="{rule}" d="{data}"/></svg>'))
                for rule in ("nonzero", "evenodd")]
            with Image.open(io.BytesIO(looks[0])) as a, Image.open(io.BytesIO(looks[1])) as b:
                worst = ImageChops.difference(a.convert("L"), b.convert("L")).getextrema()[1]
            self.clip_checks[key] = worst < 128
        return self.clip_checks[key]

    @staticmethod
    def _around(outer, box):
        return outer[0] <= box[0] and outer[1] <= box[1] and outer[2] >= box[2] and outer[3] >= box[3]

    @staticmethod
    def _covers(path, box):
        """Whether a path is an upright rectangle around the box, so that clipping by it changes nothing."""
        corners = [points[0] for letter, points in path if letter in "ML"]
        if len(path) not in (4, 5) or [letter for letter, _ in path[:4]] != ["M", "L", "L", "L"] or path[4:] not in ([], [("Z", [])]):
            return False
        x0, y0, x1, y1 = path_box(path)
        return (set(corners) == {(x0, y0), (x1, y0), (x1, y1), (x0, y1)} and (corners[0][0] == corners[1][0]) != (corners[0][1] == corners[1][1])
                and Artwork._around((x0, y0, x1, y1), box))

    def _gradient(self, element):
        if element is None or element.tag not in (f"{SVG}linearGradient", f"{SVG}radialGradient"):
            return None
        if element.get("spreadMethod", "pad") != "pad":
            return None
        source = element
        while source is not None and source.find(f"{SVG}stop") is None:
            source = self.named.get((source.get(XLINK) or source.get("href") or "")[1:])
        if source is None or any(float(s.get("stop-opacity", 1)) < 1 for s in source.iter(f"{SVG}stop")):
            return None
        stops = [(float(s.get("offset", 0)), rgb(s.get("stop-color", "#000000"))) for s in source.iter(f"{SVG}stop")]
        found = Gradient(element, stops)
        if stretch(found.matrix)[1] < 1e-9:
            return None
        if len(found.coords) == 6:
            fx, fy, fr, cx, cy, r = found.coords
            if math.hypot(fx - cx, fy - cy) + fr > r * 0.999:
                return None
        return found

    def _bounds(self, element, m):
        """The box that an element and everything in it can paint."""
        m = times(m, matrix_of(element))
        if element.tag == f"{SVG}path":
            path = segments(element)
            if not path:
                return None
            reach = Stroke(element).reach() if element.get("stroke", "none") != "none" else 0
            return grown(path_box(moved(path, m)), reach * stretch(m)[0])
        boxes = []
        if element.tag == f"{SVG}image":
            boxes = [self._frame(element, m)]
        elif element.tag == f"{SVG}g":
            boxes = [box for child in element if (box := self._bounds(child, m))]
            for name in re.findall(r"url\(#(.+?)\)", element.get("filter") or ""):
                boxes.append(self._frame(self.named[name], m))
        if not boxes:
            return None
        return box_of([p for box in boxes for p in (box[:2], box[2:])])

    @staticmethod
    def _frame(element, m):
        x, y, w, h = (float(element.get(name, 0)) for name in ("x", "y", "width", "height"))
        return box_of([place(m, *p) for p in ((x, y), (x + w, y), (x, y + h), (x + w, y + h))])

    def _on_paper(self, box):
        return not any(meet(box, other) for other in self.painted)

    # The drawing, bottom to top

    def _walk(self, parent, m, visible, opacity, trail):
        for index, child in enumerate(parent):
            if child.tag not in (f"{SVG}g", f"{SVG}path", f"{SVG}image"):
                continue
            if child.get("visibility") in ("hidden", "collapse"):
                continue
            here = (*trail, index)
            box = self._bounds(child, m)
            if box and child.tag != f"{SVG}g" and meet(box, visible) and not self._around(grown(self.page, 1e-3), box):
                self.overflows = True
            box = box and meet(box, visible)
            if box is None:
                continue
            inner = times(m, matrix_of(child))
            if child.tag == f"{SVG}path":
                self._path(child, inner, visible, box, opacity, here)
            elif child.tag == f"{SVG}image":
                self._picture(here, box)
            elif not self._group(child, m, inner, visible, box, opacity, here):
                continue                # what its children paint is already noted, and the gaps between them are still paper
            self.painted.append(box)

    def _group(self, group, m, inner, visible, box, opacity, here):
        """Whether the whole group became one picture, which covers all of its box."""
        own = float(group.get("opacity", 1))
        blend = re.search(r"mix-blend-mode:\s*(?!normal)\w", group.get("style") or "")
        clips = self._clips(group, inner)
        if group.get("mask") or group.get("filter") or blend or clips is None or own < 1 and not self._single(group):
            self._picture(here, box)
            return True
        clips = [clip for clip in clips if not self._covers(clip[0], box)]
        for path, _ in clips:
            corners = path_box(path) if path else (0, 0, 0, 0)
            visible = meet(visible, corners) if visible else None
        if visible is None:
            return False
        if clips:
            self._add(self.writer.save)
            for path, even_odd in clips:
                self._add(self.writer.clip, moved(path, self._to_page()), even_odd)
        self._walk(group, inner, visible, opacity * own, here)
        if clips:
            self._add(self.writer.restore)
        return False

    @staticmethod
    def _single(group):
        """Whether a group paints only once, so that its opacity is that of the paint."""
        return len(group) == 1 and group[0].tag == f"{SVG}path" and "none" in (group[0].get("fill", "none"),
                                                                                group[0].get("stroke", "none"))

    def _path(self, element, m, visible, box, opacity, here):
        path = segments(element)
        order = ("stroke", "fill") if element.get("paint-order", "").startswith("stroke") else ("fill", "stroke")
        paints = [name for name in order if element.get(name, "none") != "none"]
        for number, name in enumerate(paints):
            seen = opacity * float(element.get(f"{name}-opacity", 1))
            text = element.get(name)
            color = rgb(text) if text.startswith("#") else None
            if color and seen < 1 and number == 0 and self._on_paper(box):
                color, seen = tuple(round(c * seen + w * (1 - seen)) for c, w in zip(color, WHITE)), 1
            gradient = self._gradient(self._reference(element, name)) if color is None and self.writer.gradients else None
            page = self._to_page(m)
            if name == "fill":
                left, top, right, bottom = path_box(path)
                if left == right or top == bottom:
                    continue
                shape = moved(path, page), element.get("fill-rule") == "evenodd"
                if seen == 1 and color:
                    self._add(self.writer.fill, *shape, color)
                elif seen == 1 and gradient:
                    self._add(self.writer.fill_gradient, *shape, gradient, page)
                elif area := meet(path_box(moved(path, m)), visible):
                    if self._can_clip(*shape):
                        self._picture(here, area, shape, paints[:number])
                    else:
                        self._picture(here, area, None, paints[:number + 1])
            else:
                stroke = Stroke(element)
                if seen == 1 and (color or gradient) and self.writer.can_stroke(m):
                    self._add(self.writer.stroke, path, page, stroke, color or gradient)
                else:
                    self._picture(here, box, None, paints[:number + 1])

    # Pictures

    def _picture(self, trail, box, shape=None, paints=None):
        """Place a picture of everything up to this element. With a shape, only inside it and without its own edge."""
        self.pictures += 1
        self._add(self._place_picture, trail, box, shape, paints)

    def _place_picture(self, trail, box, shape, paints):
        zoom = self.zoom
        pixels = (box[2] - box[0]) * (box[3] - box[1]) * zoom ** 2
        if pixels > MOST_PIXELS:
            zoom *= math.sqrt(MOST_PIXELS / pixels)
            self.lowest_dpi = min(self.lowest_dpi, self.dpi * zoom / self.zoom)
        left, top = math.floor(box[0] * zoom + 1e-6), math.floor(box[1] * zoom + 1e-6)
        wide = max(math.ceil(box[2] * zoom - 1e-6) - left, 1)
        high = max(math.ceil(box[3] * zoom - 1e-6) - top, 1)
        root = self._up_to(trail, shape is not None, paints, 4 / zoom)
        root.set("viewBox", " ".join(repr(n / zoom) for n in (left, top, wide, high)))
        root.set("width", str(wide))
        root.set("height", str(high))
        root.set("preserveAspectRatio", "none")
        png = resvg_py.svg_to_bytes(svg_string=ET.tostring(root, encoding="unicode"), background="#ffffff",
                                    skip_system_fonts=True)
        with Image.open(io.BytesIO(png)) as image:
            image = image.convert("RGB")
        unit = self.scale / zoom
        if shape:
            self.writer.save()
            self.writer.clip(*shape)
        self.writer.picture(left * unit, top * unit, wide * unit, high * unit, image)
        if shape:
            self.writer.restore()

    def _up_to(self, trail, only_inside, paints, margin):
        """A copy of the SVG without anything above the element."""
        root = shallow(self.root)
        parent, m = root, IDENTITY
        for depth, index in enumerate(trail):
            kept = list(parent)
            definitions = [e for e in kept[index + 1:] if e.tag == f"{SVG}defs"]
            element = shallow(kept[index])
            parent[:] = [*kept[:index], element, *definitions]
            m = times(m, matrix_of(element))
            if depth < len(trail) - 1:
                element.attrib.pop("clip-path", None)   # the file clips the picture, sharper than pixels can
            parent, last = element, parent
        if paints is None or not trail:
            return root
        for name in {"fill", "stroke"} - set(paints):
            element.set(name, "none")
        if only_inside:
            source = self._find(trail)
            x0, y0, x1, y1 = grown(path_box(segments(source)), margin / max(stretch(m)[1], 1e-9))
            cover = ET.Element(f"{SVG}path", {"d": f"M {x0} {y0} L {x1} {y0} L {x1} {y1} L {x0} {y1} Z", "stroke": "none"})
            for name in ("fill", "fill-opacity", "transform"):
                if source.get(name):
                    cover.set(name, source.get(name))
            last.insert(list(last).index(element) + 1, cover)
        return root

    def _find(self, trail):
        element = self.root
        for index in trail:
            element = element[index]
        return element
