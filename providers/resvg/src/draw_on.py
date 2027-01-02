"""Turn a drawing into a Lottie animation that draws itself.

usvg has resolved styles, symbols and text already, so only paths, pictures and groups are left. Every line is followed by a
pen. When all lines of a shape are there, the pen makes way for the shape itself, so the last frame is the drawing.
"""
import base64
import copy
import io
import math
import re
import xml.etree.ElementTree as ET

import resvg_py
from PIL import Image

SVG = "{http://www.w3.org/2000/svg}"
RATE = 60
FADE = 0.5                  # seconds for a colour to appear, or less in a short animation
MOST_LINES = 20000
BLENDS = ("normal", "multiply", "screen", "overlay", "darken", "lighten", "color-dodge", "color-burn", "hard-light", "soft-light",
          "difference", "exclusion", "hue", "saturation", "color", "luminosity")
ALPHA, LUMINANCE = 1, 3     # how the layer above cuts out the one below


def _matrix(text):
    return tuple(float(n) for n in re.findall(r"[-+.\deE]+", text[text.index("("):])) if text else (1, 0, 0, 1, 0, 0)


def _times(m, n):
    return (m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1], m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3],
            m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5])


def _place(m, x, y):
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


def _inverse(m):
    d = m[0] * m[3] - m[1] * m[2]
    a, b, c, e = m[3] / d, -m[1] / d, -m[2] / d, m[0] / d
    return a, b, c, e, -a * m[4] - c * m[5], -b * m[4] - e * m[5]


def _even(m):
    """Whether the matrix keeps circles round, so that a line stays equally wide."""
    size = math.hypot(*m[:4])
    return math.hypot(m[0] - m[3], m[1] + m[2]) < 1e-3 * size or math.hypot(m[0] + m[3], m[1] - m[2]) < 1e-3 * size


def _scale(m):
    return math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))


def _lines(d, m):
    """[(curves, closed)], where a curve is four points. usvg writes absolute M, L, Q, C and Z only."""
    lines, curves, at = [], [], None
    for letter, numbers in re.findall(r"([MLQCZ])([^MLQCZ]*)", d):
        n = [float(x) for x in numbers.split()]
        points = [_place(m, x, y) for x, y in zip(n[::2], n[1::2])]
        if letter == "M":
            if curves:
                lines.append((curves, False))
            curves, at = [], points[0]
        elif letter == "Z":
            if curves:
                start = curves[0][0]
                if math.dist(at, start) > 1e-6:
                    curves.append((at, at, start, start))
                lines.append((curves, True))
                curves, at = [], start          # a path may go on from where the last shape closed
        else:
            if letter == "L":
                points = [at, *points, *points]
            elif letter == "Q":
                (ax, ay), (bx, by), (cx, cy) = at, *points
                points = [((ax + 2 * bx) / 3, (ay + 2 * by) / 3), ((cx + 2 * bx) / 3, (cy + 2 * by) / 3), points[1]]
            curves.append((at, *points))
            at = points[-1]
    if curves:
        lines.append((curves, False))
    return lines


def _length(curves):
    total = 0.0
    for a, b, c, d in curves:
        last = a
        for n in range(1, 9):
            t = n / 8
            u = 1 - t
            k = u ** 3, 3 * t * u * u, 3 * t * t * u, t ** 3
            point = tuple(k[0] * a[i] + k[1] * b[i] + k[2] * c[i] + k[3] * d[i] for i in (0, 1))
            total += math.dist(last, point)
            last = point
    return total


def _covers(lines, width, height):
    """Whether this is a rectangle behind the whole drawing."""
    if len(lines) != 1 or len(lines[0][0]) != 4 or any(a != b or c != d for a, b, c, d in lines[0][0]):
        return False
    corners = [curve[0] for curve in lines[0][0]]
    xs, ys = sorted(x for x, _ in corners), sorted(y for _, y in corners)
    near = 1.0
    return (abs(xs[0] - xs[1]) < near and abs(xs[2] - xs[3]) < near and abs(ys[0] - ys[1]) < near and abs(ys[2] - ys[3]) < near
            and xs[0] <= near and ys[0] <= near and xs[3] >= width - near and ys[3] >= height - near)


def _still(value):
    return {"a": 0, "k": value}


def _steps(*keys):
    """An opacity that jumps: (frame, value) pairs."""
    return {"a": 1, "k": [{"t": t, "s": [v], "h": 1} for t, v in keys]}


def _glide(start, end, first, last, soft=True):
    ease = {"o": {"x": [0.33], "y": [0]}, "i": {"x": [0.67], "y": [1]}} if soft else {"o": {"x": [0.5], "y": [0.5]}, "i": {"x": [0.5], "y": [0.5]}}
    return {"a": 1, "k": [{"t": start, "s": [first], **ease}, {"t": end, "s": [last]}]}


def _transform(opacity=100, m=(0, 1, 1)):
    """m is the turn in degrees and the two scales."""
    return {"ty": "tr", "p": _still([0, 0]), "a": _still([0, 0]), "s": _still([m[1] * 100, m[2] * 100]), "r": _still(m[0]),
            "o": opacity if isinstance(opacity, dict) else _still(opacity), "sk": _still(0), "sa": _still(0)}


def _group(items, opacity=100, m=(0, 1, 1)):
    return {"ty": "gr", "it": [*items, _transform(opacity, m)]}


def _shape(curves, closed, back=None):
    corners = [curve[0] for curve in curves] + ([] if closed else [curves[-1][3]])
    after = [curve[1] for curve in curves] + ([] if closed else [corners[-1]])
    before = [curve[2] for curve in curves]
    before = [before[-1], *before[:-1]] if closed else [corners[0], *before]
    if back:
        corners, after, before = ([_place(back, *p) for p in points] for points in (corners, after, before))

    def off(points):
        return [[round(p[0] - c[0], 5), round(p[1] - c[1], 5)] for p, c in zip(points, corners)]
    return {"ty": "sh", "ks": _still({"c": closed, "v": [[round(x, 5), round(y, 5)] for x, y in corners], "i": off(before), "o": off(after)})}


def _rgb(text):
    return [round(int(text[i:i + 2], 16) / 255, 5) for i in (1, 3, 5)]


class Drawing:
    def __init__(self, root, settings):
        self.defs = {e.get("id"): e for e in root.iter() if e.get("id")}
        self.all_defs = root.find(f"{SVG}defs")
        wide, high = float(root.get("width")), float(root.get("height"))
        k = settings["size"] / max(wide, high)
        # Video needs even sides.
        self.width, self.height = (max(2, 2 * round(side * k / 2)) for side in (wide, high))
        self.base = (k, 0, 0, k, (self.width - wide * k) / 2, (self.height - high * k) / 2)
        self.pen_color = settings["line_color"]
        self.pen_width = settings["line_width"] or max(self.width, self.height) / 300
        self.fade = min(FADE, settings["duration"] * 0.2) * RATE
        self.draw = settings["duration"] * RATE - 2 - self.fade         # done two frames early: video may skip the last one
        self.end = math.ceil((settings["duration"] + settings["hold"]) * RATE)
        self.assets, self.waiting, self.pictures = [], [], 0

    # Reading ----------------------------------------------------------------------------------------------------------------

    def read(self, parent, m, moving=True):
        """The parts of a group, from back to front."""
        parts = []
        for element in parent:
            kind = element.tag.rpartition("}")[2]
            if kind == "path":
                parts.append(self._path(element, m, moving))
            elif kind == "image":
                parts.append(self._picture(element, m, [], moving))
            elif kind == "g":
                inner = _times(m, _matrix(element.get("transform")))
                blend = re.search(r"mix-blend-mode:([\w-]+)", element.get("style", ""))
                group = {"opacity": float(element.get("opacity", 1)), "blend": BLENDS.index(blend[1]) if blend else 0,
                         "clip": self._cutter(element, "clip-path", inner), "mask": self._cutter(element, "mask", inner)}
                if element.get("filter"):       # a shadow or blur: no line can draw it
                    bare = copy.copy(element)
                    for name in ("opacity", "clip-path", "mask", "style"):
                        bare.attrib.pop(name, None)
                    inside = [self._pens(path, n) for path, n in self._paths(element, inner)] if moving else []
                    children = [self._picture(bare, m, [line for lines in inside for line in lines], moving)]
                else:
                    children = self.read(element, inner, moving)
                if not any((group["blend"], group["clip"], group["mask"])) and (
                        group["opacity"] == 1 or len(children) == 1 and self._dim(children[0], group["opacity"])):
                    parts += children
                elif children:
                    parts.append({"kind": "group", "children": children, **group})
        return parts

    def _paths(self, element, m):
        for child in element:
            kind = child.tag.rpartition("}")[2]
            if kind == "path":
                yield child, m
            elif kind == "g":
                yield from self._paths(child, _times(m, _matrix(child.get("transform"))))

    def _dim(self, part, opacity):
        """Give the opacity of a group to its only part, if that looks the same."""
        if part["kind"] != "path" or part["fill"] and part["stroke"]:
            return False
        part["opacity"] *= opacity
        for pen in part["pens"]:
            pen["opacity"] *= opacity
        return True

    def _reference(self, element, name):
        found = re.match(r"url\(#(.+?)\)", element.get(name) or "")
        return self.defs.get(found[1]) if found else None

    def _cutter(self, element, name, m):
        """What a clip or a mask leaves visible, or None."""
        cutter = self._reference(element, name)
        if cutter is None:
            return None
        inner = _times(m, _matrix(cutter.get("transform")))
        children = self.read(cutter, inner, moving=False)
        nested = self._cutter(cutter, name, m)
        if name == "clip-path":
            if nested is None and len(children) == 1 and children[0]["kind"] == "path" and _covers(children[0]["lines"], self.width, self.height):
                return None         # Design apps clip everything to the page
            return {"children": children, "how": ALPHA, "nested": nested}
        x, y, wide, high = (float(cutter.get(side, 0)) for side in ("x", "y", "width", "height"))
        region = ET.Element(f"{SVG}path", {"fill": "#000000", "d": f"M {x} {y} L {x + wide} {y} L {x + wide} {y + high} L {x} {y + high} Z"})
        return {"children": children, "how": ALPHA if "alpha" in cutter.get("mask-type", "") + cutter.get("style", "") else LUMINANCE,
                "nested": nested, "region": {"children": [self._path(region, m, False)], "how": ALPHA, "nested": None}}

    def _path(self, element, m, moving):
        fill, stroke = (None if value == "none" else value for value in (element.get("fill", "none"), element.get("stroke", "none")))
        lines = _lines(element.get("d", ""), m)
        if not self._plain(element, "fill", m) or not self._plain(element, "stroke", m):
            return self._picture(element, m, self._pens(element, m), moving)
        part = {"kind": "path", "element": element, "m": m, "lines": lines, "fill": fill, "stroke": stroke, "opacity": 1.0, "pens": [], "start": None}
        if moving:
            part["pens"] = [] if not stroke and _covers(lines, self.width, self.height) else self._pens(element, m)
            self.waiting.append(part)
        return part

    def _plain(self, element, paint, m):
        """Whether Lottie can show this paint as it is. Else the shape becomes a picture."""
        value = element.get(paint, "none")
        if value == "none":
            return True
        if paint == "stroke" and not _even(m):
            return False
        if not value.startswith("url"):
            return True
        source = self._reference(element, paint)
        if source is None or source.get("spreadMethod", "pad") != "pad":
            return False
        if source.tag == f"{SVG}linearGradient":
            return True
        full = _times(m, _matrix(source.get("gradientTransform")))
        return (source.tag == f"{SVG}radialGradient" and abs(full[0] * full[3] - full[1] * full[2]) > 1e-9 and float(source.get("fr", 0)) == 0
                and source.get("fx", source.get("cx")) == source.get("cx") and source.get("fy", source.get("cy")) == source.get("cy")
                and (paint == "fill" or _even(full)))

    def _pens(self, element, m):
        """A pen for every line of a shape."""
        stroke = element.get("stroke", "none") != "none"
        own = stroke and self._plain(element, "stroke", m)
        return [{"curves": curves, "closed": closed, "length": _length(curves), "opacity": 1.0, "element": element, "m": m, "own": own}
                for curves, closed in _lines(element.get("d", ""), m)]

    def _picture(self, element, m, pens, moving):
        part = {"kind": "picture", "element": element, "m": m, "pens": pens, "start": None}
        if moving:
            self.waiting.append(part)
        return part

    # Timing -----------------------------------------------------------------------------------------------------------------

    def schedule(self, overlap):
        pens = [pen for part in self.waiting for pen in part["pens"]]
        if len(pens) > MOST_LINES:
            raise ValueError(f"this drawing has {len(pens)} lines, and {MOST_LINES} is the most. Simplify it first")
        # By the root of its length: else one large frame takes most of the time, and the letters in it none.
        longest = max((pen["length"] for pen in pens), default=0) ** 0.5
        at = total = 0.0
        for pen in pens:
            lasts = (1 - overlap) * pen["length"] ** 0.5 + overlap * longest
            pen["start"], pen["end"] = at, at + lasts
            at += (1 - overlap) * lasts
            total = max(total, pen["end"])
        speed, now = self.draw / total if total else 0, 0.0
        for part in self.waiting:
            for pen in part["pens"]:
                pen["start"], pen["end"] = round(pen["start"] * speed, 3), round(pen["end"] * speed, 3)
                now = max(now, pen["end"])
            if part["pens"]:
                part["start"] = max(pen["end"] for pen in part["pens"])
            else:
                part["start"] = round(now, 3)

    # Writing ----------------------------------------------------------------------------------------------------------------

    def _paint(self, element, paint, m, opacity):
        """A fill or line of a shape, and the space that its path has to be in for it."""
        value = element.get(paint)
        item = {"o": _still(round(float(element.get(f"{paint}-opacity", 1)) * opacity * 100, 3))}
        space = None
        if paint == "fill":
            item["r"] = 2 if "evenodd" in (element.get("fill-rule"), element.get("clip-rule")) else 1
        else:
            wide = _scale(m)
            item.update(w=_still(round(float(element.get("stroke-width", 1)) * wide, 4)),
                        lc={"butt": 1, "round": 2, "square": 3}[element.get("stroke-linecap", "butt")],
                        lj={"miter": 1, "miter-clip": 1, "round": 2, "bevel": 3}[element.get("stroke-linejoin", "miter")],
                        ml=float(element.get("stroke-miterlimit", 4)))
            dashes = [float(n) * wide for n in element.get("stroke-dasharray", "").replace(",", " ").split()]
            if dashes:
                dashes *= 1 + len(dashes) % 2
                # Without a name for each, lottie-web does not show the shape at all.
                item["d"] = [{"n": "dg"[n % 2], "nm": f"dash{n}", "v": _still(round(dash, 4))} for n, dash in enumerate(dashes)]
                item["d"].append({"n": "o", "nm": "offset", "v": _still(round(float(element.get("stroke-dashoffset", 0)) * wide, 4))})
        if not value.startswith("url"):
            return {"ty": "fl" if paint == "fill" else "st", "c": _still([*_rgb(value), 1]), **item}, None
        source = self._reference(element, paint)
        full = _times(m, _matrix(source.get("gradientTransform")))
        stops = [(min(max(float(stop.get("offset", 0)), 0), 1), _rgb(stop.get("stop-color", "#000000")), float(stop.get("stop-opacity", 1))) for stop in source]
        numbers = [n for offset, color, _ in stops for n in (offset, *color)]
        if any(alpha < 1 for _, _, alpha in stops):
            numbers += [n for offset, _, alpha in stops for n in (offset, alpha)]
        if source.tag == f"{SVG}linearGradient":
            x1, y1, x2, y2 = (float(source.get(name, 0)) for name in ("x1", "y1", "x2", "y2"))
            start, end = _place(full, x1, y1), _place(full, x2, y2)
            # The colours run square to the line in Lottie. In a slanted gradient they do not, so straighten it.
            side = _place((*full[:4], 0, 0), y1 - y2, x2 - x1)
            along, size = (end[0] - start[0], end[1] - start[1]), math.hypot(*side)
            if size:
                normal = -side[1] / size, side[0] / size
                reach = along[0] * normal[0] + along[1] * normal[1]
                end = start[0] + normal[0] * reach, start[1] + normal[1] * reach
            item["t"] = 1
        else:
            cx, cy, radius = (float(source.get(name, 0)) for name in ("cx", "cy", "r"))
            start = _place(full, cx, cy)
            if _even(full):
                end = start[0] + radius * _scale(full), start[1]
            else:
                # An ellipse is a circle that was stretched and then turned. Draw the shape in the space of that circle.
                a, b, c, d = full[:4]
                turn = math.atan2(2 * (a * b + c * d), a * a + c * c - b * b - d * d) / 2
                cos, sin = math.cos(turn), math.sin(turn)
                one, two = math.hypot(a * cos + b * sin, c * cos + d * sin), math.hypot(b * cos - a * sin, d * cos - c * sin)
                back = _inverse((cos * one, sin * one, -sin * two, cos * two, 0, 0))
                space = back, (math.degrees(turn), one, two)
                start = _place(back, *start)
                end = start[0] + radius, start[1]
            item["t"] = 2
        return {"ty": "gf" if paint == "fill" else "gs", "s": _still(list(start)), "e": _still(list(end)),
                "g": {"p": len(stops), "k": _still(numbers)}, **item}, space

    def _pen(self, pen, finish, fades):
        element, m = pen["element"], pen["m"]
        if pen["own"]:
            line = self._paint(element, "stroke", m, pen["opacity"])[0]
        else:
            value = next((v for v in (element.get("stroke"), element.get("fill")) if v and v != "none"), "#808080")
            source = self._reference(element, "fill") if value.startswith("url") else None
            if value.startswith("url"):
                stops = [_rgb(stop.get("stop-color", "#000000")) for stop in source.iter(f"{SVG}stop")] if source is not None else []
                color = [round(sum(c) / len(stops), 5) for c in zip(*stops)] if stops else [0.5, 0.5, 0.5]
            else:
                color = _rgb(value)
            line = {"ty": "st", "c": _still([*(_rgb(self.pen_color) if self.pen_color else color), 1]), "w": _still(round(self.pen_width, 4)),
                    "lc": 2, "lj": 2, "o": _still(round(pen["opacity"] * float(element.get("fill-opacity", 1)) * 100, 3))}
        start, end = pen["start"], max(pen["end"], pen["start"] + 0.01)
        trim = {"ty": "tm", "s": _still(0), "e": _glide(start, end, 0, 100, soft=False), "o": _still(0), "m": 1}
        keys = [(0, 0), (start, 100)] if start > 0 else [(0, 100)]
        if fades:       # it makes way while the colour comes in
            shown = _steps(*keys)
            shown["k"] += _glide(max(finish, end), max(finish, end) + self.fade, 100, 0)["k"]
        else:
            shown = _steps(*keys, (max(finish, end), 0))
        return _group([_shape(pen["curves"], pen["closed"]), trim, line], shown)

    def _items(self, part):
        """A shape as Lottie shapes, front first."""
        element, start, items = part["element"], part["start"], {}
        for paint in ("fill", "stroke"):
            if part[paint]:
                item, space = self._paint(element, paint, part["m"], part["opacity"])
                shapes = [_shape(curves, closed, space and space[0]) for curves, closed in part["lines"]]
                if start is None:
                    shown = 100
                elif paint == "fill":
                    shown = _glide(start, start + self.fade, 0, 100)
                else:
                    shown = _steps((0, 0), (max(start, 0.01), 100))
                items[paint] = _group([*shapes, item], shown, space[1] if space else (0, 1, 1))
        order = ("fill", "stroke") if (element.get("paint-order") or "").startswith("stroke") else ("stroke", "fill")
        pens = [self._pen(pen, start, not part["stroke"]) for pen in part["pens"] if pen["length"] > 0]
        return pens + [items[paint] for paint in order if paint in items]

    def _layer(self, kind, **more):
        return {"ty": kind, "ip": 0, "op": self.end, "st": 0, "sr": 1, "bm": 0, "ao": 0, "ddd": 0, **more,
                "ks": {"o": _still(100), "r": _still(0), "p": _still([0, 0, 0]), "a": _still([0, 0, 0]), "s": _still([100, 100, 100]), **more.get("ks", {})}}

    def _scene(self, layers, **more):
        """Layers packed into one."""
        name = f"scene{len(self.assets)}"
        self.assets.append({"id": name, "layers": self._numbered(layers)})
        return self._layer(0, refId=name, w=self.width, h=self.height, **more)

    @staticmethod
    def _numbered(layers):
        for n, layer in enumerate(layers, 1):
            layer["ind"] = n
        return layers

    def write(self, parts):
        """Layers, front first."""
        layers, shapes = [], []

        def close():
            if shapes:
                layers.append(self._layer(4, shapes=[item for group in reversed(shapes) for item in group]))
                shapes.clear()
        for part in parts:
            if part["kind"] == "path":
                shapes.append(self._items(part))
                continue
            close()
            if part["kind"] == "picture":
                layers += self._show(part)
                continue
            inside = self.write(part["children"])
            for cutter in (part["clip"], part["mask"]):
                inside = self._cut(inside, cutter)
            if inside:
                layers.append(self._scene(inside, bm=part["blend"], ks={"o": _still(round(part["opacity"] * 100, 3))}))
        close()
        return layers[::-1]

    def _cut(self, layers, cutter):
        """Leave only what the cutter shows."""
        while cutter and layers:
            shape = self.write(cutter["children"])
            if cutter.get("region"):
                shape = self._cut(shape, cutter["region"])
            if not shape:
                return []
            layers = [self._scene(shape, td=1), self._scene(layers, tt=cutter["how"])]
            cutter = cutter["nested"]
        return layers

    def _show(self, part):
        """A photo, pattern, shadow or blur: a picture that fades in where the pens have been. Back first."""
        m = " ".join(f"{n:.9g}" for n in part["m"])
        page = ET.Element(f"{SVG}svg", {"width": str(self.width), "height": str(self.height)})
        if self.all_defs is not None:
            page.append(self.all_defs)
        ET.SubElement(page, f"{SVG}g", {"transform": f"matrix({m})"}).append(part["element"])
        image = Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=ET.tostring(page, encoding="unicode"), dpi=96)))
        box, start = image.getbbox(), part["start"]
        layers = []
        if box:
            data = io.BytesIO()
            image.crop(box).save(data, "PNG")
            name = f"picture{len(self.assets)}"
            self.assets.append({"id": name, "w": box[2] - box[0], "h": box[3] - box[1], "u": "", "e": 1,
                                "p": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()})
            shown = _still(100) if start is None else _glide(start, start + self.fade, 0, 100)
            layers.append(self._layer(2, refId=name, ks={"p": _still([box[0], box[1], 0]), "o": shown}))
            self.pictures += 1
        pens = [self._pen(pen, start, True) for pen in part["pens"] if pen["length"] > 0]
        if pens and start is not None:
            layers.append(self._layer(4, shapes=pens))
        return layers


def animate(svg, settings):
    """The Lottie animation of a drawing that usvg has simplified, and the numbers of lines and pictures in it."""
    root = ET.fromstring(svg)
    drawing = Drawing(root, settings)
    parts = drawing.read(root, drawing.base)
    if not drawing.waiting:
        raise ValueError("there is nothing to draw in this SVG")
    drawing.schedule(settings["overlap"])
    layers = drawing._numbered(drawing.write(parts))
    return ({"v": "5.7.0", "fr": RATE, "ip": 0, "op": drawing.end, "w": drawing.width, "h": drawing.height, "nm": "drawing", "ddd": 0,
             "assets": drawing.assets, "layers": layers}, sum(pen["length"] > 0 for part in drawing.waiting for pen in part["pens"]), drawing.pictures)
