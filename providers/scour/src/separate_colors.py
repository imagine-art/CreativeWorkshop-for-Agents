"""Take an SVG apart into one file for each ink colour (vector.svg.separate-colors)."""
import copy
import io
import json
import math
import os
import re
import xml.etree.ElementTree as ET
import zipfile

import cssselect2
import tinycss2
import tinycss2.color4

SVG = "http://www.w3.org/2000/svg"
LINK = "{http://www.w3.org/1999/xlink}href"
INKSCAPE = "http://www.inkscape.org/namespaces/inkscape"
SHAPES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
TEXTS = {"text", "tspan", "textPath", "tref"}
PICTURES = {"image", "foreignObject"}
GROUPS = {"svg", "g", "a", "switch"}
# drawn only where something refers to them
RESOURCES = {"defs", "symbol", "clipPath", "mask", "pattern", "marker", "linearGradient", "radialGradient", "filter"}
MARKERS = ("marker-start", "marker-mid", "marker-end")
DEFAULTS = {"fill": "black", "stroke": "none", "color": "black", "fill-opacity": "1", "stroke-opacity": "1", "stroke-width": "1",
            "fill-rule": "nonzero", "visibility": "visible", **dict.fromkeys(MARKERS, "none")}
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
REFERENCE = re.compile(r"""url\(\s*['"]?#([^'")\s]+)['"]?\s*\)""")
VARIABLE = re.compile(r"var\(\s*(--[\w-]+)\s*(?:,((?:[^()]|\([^()]*\))*))?\)")
MOST_ELEMENTS = 100_000
GRID = 240      # cells along the longer side when areas are measured


def _name(elem):
    return elem.tag.split("}")[-1]


def _declarations(css):
    """Every declaration as (name, value, important), with the marker shorthand written out."""
    for item in tinycss2.parse_declaration_list(css, skip_comments=True, skip_whitespace=True):
        if item.type == "declaration":
            value = tinycss2.serialize([token for token in item.value if token.type != "comment"]).strip()
            name = item.name if item.name.startswith("--") else item.lower_name
            for each in MARKERS if name == "marker" else (name,):
                yield each, value, item.important


def _inline_css(root, rules_of):
    """Write what the style sheets say on the elements themselves. Only the fonts stay in a sheet."""
    matcher, sheets = cssselect2.Matcher(), [elem for elem in root.iter() if _name(elem) == "style"]
    for sheet in sheets:
        fonts = []
        for rule in tinycss2.parse_stylesheet(sheet.text or "", skip_comments=True, skip_whitespace=True):
            if rule.type == "at-rule" and rule.lower_at_keyword == "font-face":
                fonts.append(rule.serialize())
        if sheet.get("media", "all").strip() in ("all", "", "screen"):
            for rule, unconditional in rules_of(sheet.text or ""):
                if not unconditional:
                    continue
                try:
                    selectors = cssselect2.compile_selector_list(rule.prelude)
                except cssselect2.SelectorError:
                    continue
                for selector in selectors:
                    matcher.add_selector(selector, list(_declarations(rule.content)))
        sheet.text = "\n".join(fonts)
    styles = {}
    for wrapped in cssselect2.ElementWrapper.from_xml_root(root).iter_subtree():
        elem = wrapped.etree_element
        found = [item for *_, pseudo, items in matcher.match(wrapped) if pseudo is None for item in items]
        found += _declarations(elem.get("style", ""))
        styles[elem] = {name: value for strong in (False, True) for name, value, important in found if important == strong}
    for elem, style in styles.items():
        elem.attrib.pop("class", None)
        elem.attrib.pop("style", None)
        if style:
            elem.set("style", ";".join(f"{name}:{value}" for name, value in style.items()))
    for parent in list(root.iter()):
        for sheet in [child for child in parent if child in sheets and not child.text]:
            parent.remove(sheet)


def _href(elem):
    link = (elem.get("href") or elem.get(LINK) or "").strip()
    return link[1:] if link.startswith("#") else None


def _parents(root):
    return {child: elem for elem in root.iter() for child in elem}


def _ids(root):
    return {elem.get("id"): elem for elem in reversed(list(root.iter())) if elem.get("id")}


def _in_resource(elem, parents):
    while elem is not None and _name(elem) not in RESOURCES:
        elem = parents.get(elem)
    return elem is not None


def _bare_copy(elem):
    twin = copy.deepcopy(elem)
    twin.tail = None
    for each in twin.iter():
        each.attrib.pop("id", None)
    return twin


def _free_resources(root):
    """Clip paths, masks and curved text may borrow a shape of the picture. Give them their own copy, which no layer changes."""
    copies, home = {}, None
    while True:
        ids, parents = _ids(root), _parents(root)
        todo = [elem for elem in root.iter() if _href(elem) in ids and _href(elem) not in copies.values()
                and (_name(elem) == "textPath" or _in_resource(elem, parents)) and not _in_resource(ids[_href(elem)], parents)]
        if not todo:
            return
        if home is None:
            home = ET.Element(f"{{{SVG}}}defs")
            root.insert(0, home)
        for elem in todo:
            old = _href(elem)
            if old not in copies:
                copies[old] = f"{old}-shape"
                while copies[old] in ids:
                    copies[old] += "-"
                twin = _bare_copy(ids[old])
                twin.set("id", copies[old])
                home.append(twin)
            elem.set("href" if elem.get("href") else LINK, f"#{copies[old]}")
        if len(copies) > 1000:
            raise ValueError("the drawing refers to itself too many times; expand its clones first")


def _expand_uses(root):
    """Put the shapes in place of every <use>, because one symbol can have a different colour at each place."""
    ids, parents, count = _ids(root), _parents(root), 0
    todo = [(elem, ()) for elem in root.iter() if _name(elem) == "use"]
    while todo:
        use, above = todo.pop()
        parent, target = parents.get(use), ids.get(_href(use))
        if parent is None or _in_resource(use, parents) and not _in_marker(use, parents):
            continue
        place = list(parent).index(use)
        parent.remove(use)
        if target is None or target in above:
            continue
        group = ET.Element(f"{{{SVG}}}g", {name: value for name, value in use.attrib.items()
                                         if name not in ("x", "y", "width", "height", "href", LINK)})
        x, y = use.get("x", "0"), use.get("y", "0")
        twin = _bare_copy(target)
        if _name(target) in ("symbol", "svg"):
            twin.tag = f"{{{SVG}}}svg"
            for side in ("width", "height"):
                if use.get(side) or _name(target) == "symbol":
                    twin.set(side, use.get(side) or target.get(side) or "100%")
            twin.attrib.update({"x": x, "y": y})
        elif (x, y) != ("0", "0"):
            group.set("transform", f"{group.get('transform', '')} translate({_plain(x)} {_plain(y)})".strip())
        group.append(twin)
        group.tail = use.tail
        parent.insert(place, group)
        parents[group] = parent
        for elem in group.iter():
            count += 1
            for child in elem:
                parents[child] = elem
            if _name(elem) == "use":
                todo.append((elem, (*above, target)))
        if count > MOST_ELEMENTS:
            raise ValueError(f"the clones in this drawing stand for more than {MOST_ELEMENTS} shapes; split it into smaller files")


def _plain(length):
    """A translate() takes no units, so 5px has to be written as 5."""
    found = re.fullmatch(rf"\s*({NUMBER})(?:px)?\s*", length)
    return found[1] if found else "0"


def _in_marker(elem, parents):
    while elem is not None and _name(elem) not in RESOURCES:
        elem = parents.get(elem)
    return elem is not None and _name(elem) == "marker"


class _Styles:
    """The value that a property has in the end, after attributes, styles, inheritance and variables."""

    def __init__(self, root):
        self.parents, self.known = _parents(root), {}

    def own(self, elem):
        if elem not in self.known:
            self.known[elem] = {name: value for name, value, _ in _declarations(elem.get("style", ""))}
        return self.known[elem]

    def get(self, elem, name, inherits=True):
        while elem is not None:
            value = self.own(elem).get(name, None if name.startswith("--") else elem.get(name))
            if value is not None:
                value = self._variables(elem, value).strip()
                if value.lower() in ("initial", "unset", "revert") and not (inherits and value.lower() != "initial"):
                    break
                if value.lower() not in ("inherit", "unset", "revert", ""):
                    return value
                if not inherits and value.lower() != "inherit":
                    break
            elif not inherits:
                break
            elem = self.parents.get(elem)
        return DEFAULTS.get(name)

    def _variables(self, elem, value):
        for _ in range(20):
            found = VARIABLE.search(value)
            if not found:
                break
            value = value[:found.start()] + (self.get(elem, found[1]) or found[2] or "").strip() + value[found.end():]
        return value

    def number(self, elem, name, inherits=True):
        found = re.fullmatch(rf"({NUMBER})(%?)", self.get(elem, name, inherits) or "1")
        return min(1.0, max(0.0, float(found[1]) / (100 if found[2] else 1))) if found else 1.0


def read_colour(text):
    """A CSS colour as ("#rrggbb", opacity). None if it is not a colour."""
    colour = tinycss2.color4.parse_color(re.sub(r"\s*icc-color\(.*", "", text))
    if colour is None or isinstance(colour, str):
        return None
    try:
        rgb = [value or 0.0 for value in colour.to("srgb").coordinates]
    except NotImplementedError:
        x, y, z = (value or 0.0 for value in colour.to("xyz-d65").coordinates)
        linear = (3.2409699 * x - 1.5373832 * y - 0.4986108 * z, -0.9692436 * x + 1.8759675 * y + 0.0415551 * z,
                  0.0556301 * x - 0.2039770 * y + 1.0569715 * z)
        rgb = [12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055 for v in linear]
    return "#" + "".join(f"{math.floor(min(1, max(0, v)) * 255 + 0.5 + 1e-6):02x}" for v in rgb), colour.alpha


def _lab(colour):
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))]
    x, y, z = (sum(a * b for a, b in zip(row, linear)) for row in (
        (0.4339499, 0.3762098, 0.1898403), (0.2126729, 0.7151522, 0.0721750), (0.0177566, 0.1094680, 0.8727755)))
    fx, fy, fz = (v ** (1 / 3) if v > 216 / 24389 else (24389 / 27 * v + 16) / 116 for v in (x, y, z))
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def colour_distance(one, two):
    """CIEDE2000: about 1 is the smallest difference that the eye can see."""
    (l1, a1, b1), (l2, a2, b2) = _lab(one), _lab(two)
    chroma = ((math.hypot(a1, b1) + math.hypot(a2, b2)) / 2) ** 7
    stretch = 1.5 - 0.5 * math.sqrt(chroma / (chroma + 25 ** 7))
    c1, c2 = math.hypot(a1 * stretch, b1), math.hypot(a2 * stretch, b2)
    h1, h2 = (math.degrees(math.atan2(b, a * stretch)) % 360 for a, b in ((a1, b1), (a2, b2)))
    turn = 0.0 if not c1 * c2 else (h2 - h1 + 180) % 360 - 180
    dl, dc, dh = l2 - l1, c2 - c1, 2 * math.sqrt(c1 * c2) * math.sin(math.radians(turn / 2))
    light, c = (l1 + l2) / 2, (c1 + c2) / 2
    h = h1 + h2 if not c1 * c2 else (h1 + turn / 2) % 360
    t = (1 - 0.17 * math.cos(math.radians(h - 30)) + 0.24 * math.cos(math.radians(2 * h))
         + 0.32 * math.cos(math.radians(3 * h + 6)) - 0.20 * math.cos(math.radians(4 * h - 63)))
    sl = 1 + 0.015 * (light - 50) ** 2 / math.sqrt(20 + (light - 50) ** 2)
    sc, sh = 1 + 0.045 * c, 1 + 0.015 * c * t
    rt = -2 * math.sqrt(c ** 7 / (c ** 7 + 25 ** 7)) * math.sin(math.radians(60 * math.exp(-(((h - 275) / 25) ** 2))))
    return math.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dh / sh) ** 2 + rt * dc / sc * dh / sh)


class _Reader:
    """Finds what every element is painted with: {element: {"fill": (ink, opacity), "stroke": (ink, opacity)}}."""

    def __init__(self, root, strokes, kit):
        self.root, self.strokes, self.kit = root, strokes, kit
        self.styles, self.ids = _Styles(root), _ids(root)
        self.paints, self.markers, self.order = {}, {}, []
        self.walk(root, None)

    def paint(self, elem, kind, context):
        value = self.styles.get(elem, kind)
        if value.lower() in ("context-fill", "context-stroke"):
            return context[value.lower()[8:]] if context else None
        opacity = self.styles.number(elem, f"{kind}-opacity")
        if value.lower().startswith("url("):
            found = REFERENCE.match(value)
            if found and found[1] in self.ids:
                return ("gradients", opacity, value) if opacity else None
            value = value[value.index(")") + 1:].strip() or "none"
        if value.lower() == "none":
            return None
        if value.lower() == "currentcolor":
            value = self.styles.get(elem, "color")
        colour = read_colour(value) or read_colour(DEFAULTS["fill"])
        return (colour[0], opacity * colour[1], colour[0]) if opacity * colour[1] else None

    def walk(self, elem, context):
        """Go through what is drawn, bottom to top. Returns the inks met."""
        name, styles = _name(elem), self.styles
        if styles.get(elem, "display", False) == "none" or not styles.number(elem, "opacity", False):
            return set()
        if name in GROUPS or name == "marker":
            children = [child for child in elem if _name(child) != "marker"]     # drawn at the lines that use them
            if name == "switch":        # a viewer shows the first one it can: skip those that need more than plain SVG
                plain = [child for child in children if not child.get("requiredExtensions")]
                children = [child for child in plain if child.get("systemLanguage") is None][:1] or plain[:1]
            return set().union(*(self.walk(child, context) for child in children))
        if styles.get(elem, "visibility") != "visible" and name not in TEXTS:
            return set()
        if name in PICTURES:
            self.paints[elem] = {"picture": ("images", 1.0, None)}
            self.order.append(elem)
            return {"images"}
        if name not in SHAPES | TEXTS:
            return set()
        found = {}
        if name in SHAPES or styles.get(elem, "visibility") == "visible" and "".join(
                [elem.text or "", *(child.tail or "" for child in elem)]).strip():
            if name != "line":
                found["fill"] = self.paint(elem, "fill", context)
            if self.strokes and not re.fullmatch(r"0*\.?0*(?:[a-z]+|%)?", styles.get(elem, "stroke-width")):
                found["stroke"] = self.paint(elem, "stroke", context)
        if name in SHAPES and not self.kit._shape_points(elem, lambda size, default=0.0: self.size(elem, size, default))[0]:
            return set()
        found = {kind: ink for kind, ink in found.items() if ink}
        inks = {ink[0] for ink in found.values()}
        self.paints[elem] = found
        if inks:
            self.order.append(elem)
        if name in TEXTS:
            for child in elem:
                inks |= self.walk(child, context)
        elif name in ("path", "line", "polyline", "polygon"):
            for role in MARKERS:
                link = REFERENCE.match(styles.get(elem, role))
                marker = self.ids.get(link[1]) if link else None
                if marker is not None and _name(marker) == "marker":
                    if marker not in self.markers:
                        self.markers[marker] = set()
                        self.markers[marker] = self.walk(marker, {kind: found.get(kind) for kind in ("fill", "stroke")})
                    inks |= self.markers[marker]
        return inks

    def size(self, elem, name, default=0.0):
        """What the shape measures. Sizes may come from CSS, and percentages count from the canvas."""
        if name == "d":
            found = re.fullmatch(r"""path\(\s*(?:\w+\s*,\s*)?['"](.*)['"]\s*\)""", self.styles.own(elem).get("d", ""), re.S)
            return found[1] if found else elem.get("d", "")
        width, height = self.kit._canvas(self.root)
        full = math.hypot(width, height) / math.sqrt(2) if name in ("r", "stroke-width") else height if name in (
            "y", "height", "cy", "ry", "y1", "y2") else width
        value = self.styles.get(elem, name, name == "stroke-width")
        length = self.kit._length(value, full=full) if value else None
        return default if length is None else length

    def outline(self, elem):
        """The lines around a shape on the canvas, and how much its stroke is scaled."""
        matrix, box, at = self.kit._IDENTITY, None, elem
        width, height = self.kit._canvas(self.root)
        while at is not None and at is not self.root:
            if _name(at) == "svg":      # a nested picture with its own scale
                w, h = self.size(at, "width", width), self.size(at, "height", height)
                box = self.kit._view_box(at)
                if box:
                    matrix = self.kit._compose(self.kit._fit(box, at.get("preserveAspectRatio"), w, h), matrix)
                matrix = self.kit._compose((1.0, 0.0, 0.0, 1.0, self.size(at, "x"), self.size(at, "y")), matrix)
            matrix = self.kit._compose(self.kit._transform(self.styles.get(at, "transform", False)), matrix)
            at = self.styles.parents.get(at)
        a, b, c, d, e, f = matrix
        _, path = self.kit._shape_points(elem, lambda name, default=0.0: self.size(elem, name, default))
        lines = []
        for pieces, closed in self.kit._path_points(path)[1]:
            line = [point for number, piece in enumerate(pieces) for point in _flatten(piece)[1 if number else 0:]]
            if line:
                lines.append(([(a * x + c * y + e, b * x + d * y + f) for x, y in line], closed))
        return lines, math.sqrt(abs(a * d - b * c))


def _flatten(piece):
    points, span = piece
    if span:
        (cx, cy), (ax, ay), (bx, by) = points
        steps = max(2, math.ceil(abs(span[1]) * 6))
        turns = (span[0] + span[1] * i / steps for i in range(steps + 1))
        return [(cx + ax * math.cos(t) + bx * math.sin(t), cy + ay * math.cos(t) + by * math.sin(t)) for t in turns]
    if len(points) < 3:
        return points
    line = []
    for i in range(13):
        level, t = points, i / 12
        while len(level) > 1:
            level = [(x + (u - x) * t, y + (v - y) * t) for (x, y), (u, v) in zip(level, level[1:])]
        line += level
    return line


def _areas(reader, canvas):
    """The share of the canvas on which each ink is on top, counted on a grid. Text, pictures and clipping are left out."""
    x0, y0, width, height = canvas
    cell = max(width, height) / GRID
    columns, rows = max(1, round(width / cell)), max(1, round(height / cell))
    grid = [[None] * columns for _ in range(rows)]
    for elem in reader.order:
        if _name(elem) not in SHAPES or elem not in reader.paints:
            continue
        lines, scale = reader.outline(elem)
        lines = [([((x - x0) / cell, (y - y0) / cell) for x, y in line], closed) for line, closed in lines]
        paint = reader.paints[elem]
        if "fill" in paint:
            _paint_fill(grid, [line for line, _ in lines], reader.styles.get(elem, "fill-rule") == "evenodd", paint["fill"][0])
        if "stroke" in paint:
            _paint_stroke(grid, lines, reader.size(elem, "stroke-width", 1.0) * scale / cell, paint["stroke"][0])
    counts = {}
    for row in grid:
        for ink in row:
            counts[ink] = counts.get(ink, 0) + 1
    return {ink: count / (columns * rows) for ink, count in counts.items() if ink}


def _paint_fill(grid, lines, evenodd, ink):
    crossings = {}
    for line in lines:
        for (xa, ya), (xb, yb) in zip(line, line[1:] + line[:1]):
            low, high = sorted((ya, yb))
            for row in range(max(0, math.ceil(low - 0.5)), min(len(grid), math.ceil(high - 0.5))):
                crossings.setdefault(row, []).append((xa + (row + 0.5 - ya) * (xb - xa) / (yb - ya), 1 if yb > ya else -1))
    for row, found in crossings.items():
        found.sort()
        winding, cells = 0, grid[row]
        for (left, way), (right, _) in zip(found, found[1:]):
            winding += way
            if winding % 2 if evenodd else winding:
                a, b = (min(len(cells), max(0, math.ceil(x - 0.5))) for x in (left, right))
                cells[a:b] = [ink] * (b - a)


def _paint_stroke(grid, lines, width, ink):
    reach = max(width, 1.0) / 2
    for line, closed in lines:
        for (xa, ya), (xb, yb) in zip(line, line[1:]):
            dx, dy = xb - xa, yb - ya
            long = dx * dx + dy * dy
            for row in range(max(0, math.ceil(min(ya, yb) - reach - 0.5)), min(len(grid), math.floor(max(ya, yb) + reach - 0.5) + 1)):
                cells, y = grid[row], row + 0.5
                for column in range(max(0, math.ceil(min(xa, xb) - reach - 0.5)), min(len(cells), math.floor(max(xa, xb) + reach - 0.5) + 1)):
                    # of a line thinner than a cell only a part of the cells counts
                    if width < 1 and (column * 7 + row * 5) % 16 >= width * 16:
                        continue
                    x = column + 0.5
                    t = min(1.0, max(0.0, ((x - xa) * dx + (y - ya) * dy) / long)) if long else 0.0
                    if (x - xa - t * dx) ** 2 + (y - ya - t * dy) ** 2 <= reach * reach:
                        cells[column] = ink


def _background(reader, canvas):
    """The plain rectangle over the whole canvas at the very bottom, if there is one and something lies on it."""
    first = reader.order[0]
    paint = reader.paints[first]
    if len(reader.order) < 2 or _name(first) not in SHAPES or set(paint) != {"fill"} or paint["fill"][1] < 1:
        return None
    lines, _ = reader.outline(first)
    points = {(round(x, 3), round(y, 3)) for line, _ in lines for x, y in line}
    x0, y0, width, height = canvas
    slack = max(width, height) / 200
    if len(lines) != 1 or len(points) != 4 or len({x for x, _ in points}) != 2 or len({y for _, y in points}) != 2:
        return None
    (left, right), (top, bottom) = (sorted({point[axis] for point in points}) for axis in (0, 1))
    covers = left <= x0 + slack and top <= y0 + slack and right >= x0 + width - slack and bottom >= y0 + height - slack
    return first if covers else None


def _merge(weights, tolerance):
    """Which colour each one becomes: the most used colour among those that look the same."""
    kept, becomes = [], {}
    for colour in sorted(weights, key=lambda each: (-weights[each][0], -weights[each][1], each)):
        near = [(colour_distance(colour, other), other) for other in kept] if tolerance else []
        becomes[colour] = min(near)[1] if near and min(near)[0] <= tolerance else colour
        if becomes[colour] == colour:
            kept.append(colour)
    return becomes


def _set(elem, values):
    """Set properties where they win over everything else, and nowhere else."""
    style = [(name, value) for name, value, _ in _declarations(elem.get("style", "")) if name not in values]
    elem.attrib.pop("style", None)
    if style:
        elem.set("style", ";".join(f"{name}:{value}" for name, value in style))
    elem.attrib.update(values)


def _number(value):
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _layer(elem, ink, reader):
    """A copy of the element with only what is painted in this ink. None if nothing is."""
    name = _name(elem)
    if name in ("script", "title", "desc", "metadata", "style"):
        return copy.deepcopy(elem) if name == "style" else None
    if name in RESOURCES - {"defs", "marker"}:
        return copy.deepcopy(elem)
    twin = ET.Element(elem.tag, elem.attrib)
    twin.text, twin.tail = elem.text, elem.tail
    if name in GROUPS | {"defs", "marker"}:
        kept = [_layer(child, ink, reader) if name != "defs" or _name(child) in RESOURCES | {"style"} else copy.deepcopy(child) for child in elem]
        twin.extend(child for child in kept if child is not None)
        painted = any(_name(child) not in RESOURCES | {"style"} for child in twin)
        return twin if painted or name in ("defs", "marker") or len(twin) else None
    if elem not in reader.paints:
        return None
    paint = reader.paints[elem]
    if name in PICTURES:
        return copy.deepcopy(elem) if ink == "images" else None
    here = {kind: found for kind, found in paint.items() if found[0] == ink}
    values = {kind: here[kind][2] if kind in here else "none" for kind in ("fill", "stroke")}
    values.update({f"{kind}-opacity": _number(found[1]) for kind, found in here.items()
                   if found[1] < 1 or reader.styles.get(elem, f"{kind}-opacity") != "1"})
    arrows = False
    if name in SHAPES:
        for role in MARKERS:
            link = REFERENCE.match(reader.styles.get(elem, role))
            marker = reader.ids.get(link[1]) if link else None
            if ink in reader.markers.get(marker, ()):
                arrows = True
            elif marker is not None:
                values[role] = "none"
        twin.text = None
    _set(twin, values)
    if name in TEXTS:
        kept = [_layer(child, ink, reader) for child in elem]
        # words in other colours keep their place, but are not painted
        twin.extend(child if child is not None else _unpainted(old) for child, old in zip(kept, elem))
        here = here or any(child is not None for child in kept)
    return twin if here or arrows else None


def _unpainted(elem):
    twin = copy.deepcopy(elem)
    for each in twin.iter():
        _set(each, {"fill": "none", "stroke": "none"})
    return twin


def _links(elem):
    """The ids that an element refers to."""
    for name, value in elem.attrib.items():
        if name in ("href", LINK) and value.strip().startswith("#"):
            yield value.strip()[1:]
        elif "url(" in value:
            yield from REFERENCE.findall(value)


def _drop_unused(root):
    """Remove the gradients, clip paths and other definitions that this layer does not use."""
    ids, needed, todo = _ids(root), set(), []

    def visit(elem):
        for child in elem:
            if _name(child) not in RESOURCES:
                visit(child)
        todo.extend(_links(elem))

    visit(root)
    while todo:
        link = todo.pop()
        if link in ids and link not in needed:
            needed.add(link)
            for elem in ids[link].iter():
                todo.extend(_links(elem))

    def prune(elem, defined):
        for child in list(elem):
            inside = defined or _name(child) in RESOURCES
            if inside and _name(child) != "style" and not any(each.get("id") in needed for each in child.iter()):
                elem.remove(child)
            elif not inside or _name(child) == "defs" or child.get("id") not in needed:
                prune(child, inside)

    prune(root, False)


def _prefixed(root, prefix):
    """Give the ids of a layer their own names, so that layers can stand together in one file."""
    ids = {elem.get("id") for elem in root.iter() if elem.get("id")}
    for elem in root.iter():
        for name, value in list(elem.attrib.items()):
            if name == "id":
                elem.set(name, prefix + value)
            elif name in ("href", LINK) and value.strip()[1:] in ids and value.strip().startswith("#"):
                elem.set(name, f"#{prefix}{value.strip()[1:]}")
            elif "url(" in value:
                elem.set(name, REFERENCE.sub(lambda found: f"url(#{prefix if found[1] in ids else ''}{found[1]})", value))


def _text(root):
    return ET.tostring(root, encoding="unicode") + "\n"


def separate(svg_text, tolerance, strokes, layered, ignore_background, max_colors, kit):
    """The files of the archive as {name: text}, with the list of colours."""
    root = ET.fromstring(svg_text)
    if _name(root) != "svg":
        raise ValueError("this is not an SVG picture")
    for elem in root.iter():
        if "}" not in elem.tag:
            elem.tag = f"{{{SVG}}}{elem.tag}"
    _inline_css(root, kit._css_rules)
    _free_resources(root)
    _expand_uses(root)
    reader = _Reader(root, strokes, kit)
    # an element that was reached but shows nothing in the end does not count
    if not reader.order:
        raise ValueError("nothing in this SVG is painted" + ("" if strokes else ", apart from strokes; turn include_strokes on"))
    box = kit._view_box(root)
    canvas = box or (0.0, 0.0, *kit._canvas(root))
    report = {}
    ground = _background(reader, canvas) if ignore_background else None
    if ground is not None:
        report["background"] = reader.paints.pop(ground)["fill"][0]
        reader.order.remove(ground)
    areas, uses = _areas(reader, canvas), {}
    for elem in reader.order:
        for ink in {paint[0] for paint in reader.paints[elem].values()}:
            uses[ink] = uses.get(ink, 0) + 1
    special = [ink for ink in ("gradients", "images") if ink in uses]
    becomes = _merge({ink: (areas.get(ink, 0.0), uses[ink]) for ink in uses if ink not in special}, tolerance)
    colours = set(becomes.values())
    if len(colours) > max_colors:
        raise ValueError(f"the drawing has {len(colours)} colours and max_colors is {max_colors}; raise tolerance to join colours that look alike, "
                         "or raise max_colors")
    for elem, paint in reader.paints.items():
        for kind, (ink, opacity, value) in paint.items():
            if ink in becomes:
                paint[kind] = (becomes[ink], opacity, becomes[ink])
    for marker, inks in reader.markers.items():
        reader.markers[marker] = {becomes.get(ink, ink) for ink in inks}

    order = []      # bottom to top, each ink where it first appears
    for elem in reader.order:
        for kind in ("fill", "stroke", "picture"):
            ink = reader.paints[elem].get(kind, (None,))[0]
            if ink and ink not in order:
                order.append(ink)
    joined = ET.Element(root.tag, root.attrib)
    files, layers = {}, []
    for ink in order:
        layer = _layer(root, ink, reader)
        _drop_unused(layer)
        name = f"color-{ink[1:]}" if ink.startswith("#") else ink
        files[f"{name}.svg"] = _text(layer)
        members = sorted(old for old, new in becomes.items() if new == ink and old != ink)
        shapes = sum(any(paint[0] == ink for paint in reader.paints[elem].values()) for elem in reader.order)
        entry = {"file": f"{name}.svg", **({"color": ink} if ink in colours else {}), "shapes": shapes}
        if ink != "images":
            entry["area_share"] = round(sum(areas.get(each, 0.0) for each in (ink, *members)), 4)
        layers.append({**entry, **({"joined": members} if members else {})})
        if layered:
            group = ET.SubElement(joined, f"{{{SVG}}}g", {"id": name, f"{{{INKSCAPE}}}groupmode": "layer", f"{{{INKSCAPE}}}label": ink})
            _prefixed(layer, f"{name}-")
            for child in layer:
                if _name(child) != "style":
                    group.append(child)
                elif ink == order[0]:
                    joined.insert(0, child)
    if layered:
        files["layered.svg"] = _text(joined)
    files["colors.json"] = json.dumps({"colors": len(colours), "layers": layers, **report}, indent=2) + "\n"
    return files, len(colours)


def run(svg_text, s, out_dir, kit):
    tolerance, most = float(s.get("tolerance", 0)), int(s.get("max_colors", 32))
    if not 0 <= tolerance <= 30:
        raise ValueError("tolerance must be between 0 and 30")
    if not 1 <= most <= 64:
        raise ValueError("max_colors must be between 1 and 64")
    ET.register_namespace("inkscape", INKSCAPE)
    files, colours = separate(svg_text, tolerance, bool(s.get("include_strokes", True)), bool(s.get("layered_svg", True)),
                              bool(s.get("ignore_background", True)), most, kit)
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        for name, text in files.items():
            entry = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            entry.compress_type, entry.create_system = zipfile.ZIP_DEFLATED, 3
            archive.writestr(entry, text.encode("utf-8"))
    out = os.path.join(out_dir, "colors.zip")
    with open(out, "wb") as f:
        f.write(packed.getvalue())
    return {"outputs": {"archive": {"path": out, "format": "zip", "props": {"colors": colours, "files": list(files)}}}}
