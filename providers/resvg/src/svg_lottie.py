"""Write an SVG that usvg has simplified as a Lottie animation.

usvg leaves only paths, pictures and groups, with every style, unit and reference worked out. Each group that needs
opacity, a clip, a mask or a blend mode becomes a scene of its own, so that it is applied to the whole group at once.
Everything else ends up as shapes, with the transforms worked into the points.
"""
import math
import re
import xml.etree.ElementTree as ET

SVG = "{http://www.w3.org/2000/svg}"
HREF = "{http://www.w3.org/1999/xlink}href"
SAME = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
BLENDS = ("normal", "multiply", "screen", "overlay", "darken", "lighten", "color-dodge", "color-burn", "hard-light",
          "soft-light", "difference", "exclusion", "hue", "saturation", "color", "luminosity")
CAPS, JOINS = {"butt": 1, "round": 2, "square": 3}, {"miter": 1, "miter-clip": 1, "arcs": 1, "round": 2, "bevel": 3}
SCENE, PICTURE, SHAPES = 0, 2, 4
BY_ALPHA, BY_BRIGHTNESS = 1, 3


def write(svg, seconds, fps):
    """The Lottie animation for a simplified SVG, and a list of what it could not take along."""
    return _Drawing(ET.fromstring(svg), max(1, round(seconds * fps)), fps).finish()


class _Drawing:
    def __init__(self, root, frames, fps):
        self.root, self.frames, self.fps = root, frames, fps
        self.right, self.bottom = (float(root.get(side)) for side in ("width", "height"))
        self.width, self.height = (max(1, math.ceil(side - 0.01)) for side in (self.right, self.bottom))
        self.named = {part.get("id"): part for part in root.iter() if part.get("id")}
        self.assets, self.lost = [], {}

    def finish(self):
        layers = self.layers(self.root, SAME)
        return {"v": "5.7.0", "fr": self.fps, "ip": 0, "op": self.frames, "w": self.width, "h": self.height, "ddd": 0,
                "assets": self.assets, "layers": self.numbered(layers)}, list(self.lost)

    # ------------------------------------------------------------ layers

    def layers(self, parent, matrix, clipping=False):
        """The layers that draw everything in a group, topmost first, as Lottie orders them."""
        found = []          # in drawing order
        sheet = None        # the layer that neighbouring shapes share

        def add_shapes(shapes, name):
            nonlocal sheet
            if shapes and not (sheet and found[-1] is sheet):
                sheet = self.layer(SHAPES, shapes=[], nm=name or "shapes")
                found.append(sheet)
            if shapes:
                sheet["shapes"][:0] = shapes

        def visit(part, matrix):
            tag = part.tag.replace(SVG, "")
            inner = _times(matrix, _matrix(part.get("transform")))
            if self.is_plain(part):
                if tag == "path":
                    add_shapes(self.shapes(part, inner, clipping), part.get("id"))
                elif tag == "image":
                    found.extend(self.picture(part, inner))
                elif tag == "g":
                    for child in part:
                        visit(child, inner)
            else:
                found.extend(self.scene(part, inner, clipping))

        for part in parent:
            if part.tag != SVG + "defs":
                visit(part, matrix)
        return found[::-1]

    def is_plain(self, part):
        return not (part.get("mask") or part.get("filter") or part.get("clip-path") or float(part.get("opacity", 1)) != 1
                    or re.search("mix-blend-mode:(?!normal)|isolation:isolate", part.get("style", "")))

    def scene(self, part, matrix, clipping):
        """A group whose opacity, clip, mask or blend mode counts for all of it together."""
        if part.get("filter"):
            self.lost["a filter, such as a blur or a shadow"] = True
        if part.tag == SVG + "path":
            shapes = self.shapes(part, matrix, clipping)
            layers = [self.layer(SHAPES, shapes=shapes, nm=part.get("id") or "shapes")] if shapes else []
        else:
            layers = self.layers(part, matrix, clipping)
        for name, by in (("clip-path", BY_ALPHA), ("mask", BY_BRIGHTNESS)):
            cover = self.named.get(_link(part.get(name)))
            if cover is not None:
                layers = self.covered(layers, cover, matrix, by)
        opacity, blend = float(part.get("opacity", 1)), re.search(r"mix-blend-mode:([\w-]+)", part.get("style", ""))
        if blend and blend[1] not in BLENDS:
            self.lost[f"the blend mode {blend[1]}"] = True
        blend = BLENDS.index(blend[1]) if blend and blend[1] in BLENDS else 0
        if not layers:
            return []
        if opacity == 1 and not blend and "isolation:isolate" not in part.get("style", ""):
            return layers[::-1]
        scene = self.together(layers, part.get("id"))
        scene["ks"]["o"]["k"] = _short(100 * opacity)
        scene["bm"] = blend
        return [scene]

    def covered(self, layers, cover, matrix, by):
        """Show layers only where a clip or a mask lets them through."""
        clipping = by == BY_ALPHA
        inner = _times(matrix, _matrix(cover.get("transform")))
        if clipping and self.covers_all(cover, inner):
            return layers
        shape = self.layers(cover, inner, clipping)
        for name in ("clip-path", "mask"):          # a clip can be clipped, and a mask masked
            other = self.named.get(_link(cover.get(name)))
            if other is not None and shape:
                shape = self.covered(shape, other, matrix, BY_ALPHA if name == "clip-path" else BY_BRIGHTNESS)
        if not shape or not layers:
            return []
        if not clipping:
            if cover.get("mask-type") == "alpha":
                by = BY_ALPHA
            box = [float(cover.get(key, 0)) for key in ("x", "y", "width", "height")]
            points = _corners(box, matrix)
            if not self.holds_canvas(points):
                edge = self.layer(SHAPES, nm="edge", shapes=[_group([_shape(_outline(points)), _paint([0, 0, 0], 1)])])
                shape = [{**edge, "td": 1}, {**self.together(shape), "tt": BY_ALPHA}]
        window, content = self.together(shape, cover.get("id")), self.together(layers)
        return [{**window, "td": 1}, {**content, "tt": by}]

    def covers_all(self, clip, matrix):
        """Many programs clip a drawing to its own canvas, which changes nothing."""
        if clip.get("clip-path") or len(clip) != 1 or clip[0].tag != SVG + "path" or clip[0].get("clip-path"):
            return False
        found = re.fullmatch(r"M (\S+) (\S+) L (\S+) (\S+) L (\S+) (\S+) L (\S+) (\S+) Z", clip[0].get("d", ""))
        if not found:
            return False
        inner = _times(matrix, _matrix(clip[0].get("transform")))
        numbers = [float(n) for n in found.groups()]
        return self.holds_canvas([_apply(inner, *numbers[i:i + 2]) for i in (0, 2, 4, 6)])

    def holds_canvas(self, points):
        """Whether a rectangle with these corners is upright and reaches every edge of the canvas."""
        xs, ys = ([round(point[axis], 2) for point in points] for axis in (0, 1))
        corners = list(zip(xs, ys))
        # Four different corners, each straight across or down from the one before: the same four can also make an hourglass.
        upright = (len(set(xs)) == len(set(ys)) == 2 and len(set(corners)) == 4
                   and all(x == x0 or y == y0 for (x0, y0), (x, y) in zip(corners, corners[1:] + corners[:1])))
        return upright and min(xs) <= 0.01 and min(ys) <= 0.01 and max(xs) >= self.right - 0.01 and max(ys) >= self.bottom - 0.01

    def layer(self, kind, **more):
        still = {"o": 100, "r": 0, "p": [0, 0, 0], "a": [0, 0, 0], "s": [100, 100, 100]}
        return {"ty": kind, "ddd": 0, "sr": 1, "ks": {key: _still(value) for key, value in still.items()}, "ao": 0,
                "ip": 0, "op": self.frames, "st": 0, "bm": 0, **more}

    def together(self, layers, name=None):
        """One layer that shows the given ones."""
        only = layers[0]
        if len(layers) == 1 and only["ks"]["o"]["k"] == 100 and not only["bm"] and only["ty"] != PICTURE:
            return only
        scene = f"scene_{len(self.assets)}"
        self.assets.append({"id": scene, "layers": self.numbered(layers)})
        return self.layer(SCENE, refId=scene, w=self.width, h=self.height, nm=name or scene)

    def numbered(self, layers):
        return [{**layer, "ind": number} for number, layer in enumerate(layers, 1)]

    def picture(self, part, matrix):
        link = part.get(HREF) or part.get("href") or ""
        kind = re.match(r"data:image/(png|jpe?g|webp|gif)\b", link)
        if not kind:
            self.lost["a picture that is not PNG, JPEG, WebP or GIF"] = True
            return []
        width, height = float(part.get("width")), float(part.get("height"))
        matrix = _times(matrix, (1, 0, 0, 1, float(part.get("x", 0)), float(part.get("y", 0))))
        name = f"picture_{len(self.assets)}"
        self.assets.append({"id": name, "w": _short(width), "h": _short(height), "u": "", "p": re.sub(r"\s", "", link), "e": 1})
        layer = self.layer(PICTURE, refId=name, nm=part.get("id") or name)
        layer["ks"].update(_place(matrix))
        return [layer]

    # ------------------------------------------------------------ shapes

    def shapes(self, path, matrix, clipping):
        """The groups that fill and outline a path, topmost first."""
        if path.get("visibility", "visible") != "visible":
            return []
        contours, name = _contours(path.get("d", "")), path.get("id")
        if clipping:
            rule = path.get("clip-rule")
            return [_group([*_bend(contours, matrix), _paint([0, 0, 0], 1, rule)], name)]
        done = []
        fill, stroke = path.get("fill", "#000000"), path.get("stroke", "none")
        if fill != "none":
            done += self.filled(path, fill, contours, matrix, name)
        if stroke != "none":
            done += self.outlined(path, stroke, contours, matrix, name)
        return done if path.get("paint-order", "").startswith("stroke") else done[::-1]

    def filled(self, path, fill, contours, matrix, name):
        opacity, rule = float(path.get("fill-opacity", 1)), path.get("fill-rule")
        if fill.startswith("#"):
            return [_group([*_bend(contours, matrix), _paint(_color(fill), opacity, rule)], name)]
        source = self.gradient(fill)
        if source is None:
            return []
        own = _times(matrix, _matrix(source.get("gradientTransform")))
        if source.tag.endswith("radialGradient") and not _is_even(own) and _inverse(own):
            # Lottie only has round gradients. Draw it round and stretch it together with the path.
            back = _times(_inverse(own), matrix)
            size = 1 / _zoom(own)         # keep enough digits: such a gradient is often one unit wide
            grow, shrink = (1 / size, 0, 0, 1 / size, 0, 0), (size, 0, 0, size, 0, 0)
            paint = {"ty": "gf", "o": _still(_short(100 * opacity)), "r": _rule(rule), **_ramp(source, grow)}
            return [_group([*_bend(contours, _times(grow, back)), paint], name, _times(own, shrink))]
        paint = {"ty": "gf", "o": _still(_short(100 * opacity)), "r": _rule(rule), **_ramp(source, own)}
        return [_group([*_bend(contours, matrix), paint], name)]

    def outlined(self, path, stroke, contours, matrix, name):
        # An uneven transform also stretches the line, so then the group keeps it. Otherwise only the width changes.
        even = _is_even(matrix)
        inner, zoom = (matrix, _zoom(matrix)) if even or not _inverse(matrix) else (SAME, 1)
        look = {"o": _still(_short(100 * float(path.get("stroke-opacity", 1)))),
                "w": _still(_short(float(path.get("stroke-width", 1)) * zoom)),
                "lc": CAPS[path.get("stroke-linecap", "butt")], "lj": JOINS[path.get("stroke-linejoin", "miter")],
                "ml": float(path.get("stroke-miterlimit", 4))}
        dashes = [float(n) for n in re.split(r"[\s,]+", path.get("stroke-dasharray", "").strip()) if n not in ("", "none")]
        if dashes:
            look["d"] = [{"n": "dg"[i % 2], "nm": f"dash {i + 1}", "v": _still(_short(n * zoom))} for i, n in enumerate(dashes)]
            look["d"].append({"n": "o", "nm": "offset", "v": _still(_short(float(path.get("stroke-dashoffset", 0)) * zoom))})
        if stroke.startswith("#"):
            paint = {"ty": "st", "c": _still(_color(stroke)), **look}
        else:
            source = self.gradient(stroke)
            if source is None:
                return []
            own = _times(inner, _matrix(source.get("gradientTransform")))
            if source.tag.endswith("radialGradient") and not _is_even(own):
                self.lost["the oval form of a round gradient on a line"] = True
            paint = {"ty": "gs", **look, **_ramp(source, own)}
        return [_group([*_bend(contours, inner), paint], name, SAME if inner is matrix else matrix)]

    def gradient(self, link):
        source = self.named.get(_link(link))
        if source is None or not source.tag.endswith("Gradient"):
            self.lost["a pattern"] = True
            return None
        if source.get("spreadMethod", "pad") != "pad":
            self.lost["the repeating part of a gradient"] = True
        if source.get("color-interpolation") == "linearRGB":
            self.lost["the linear colour mixing of a gradient"] = True
        return source


# ------------------------------------------------------------ parts of a Lottie file

def _still(value):
    return {"a": 0, "k": value}


def _short(number):
    number = round(number, 3)
    return int(number) if number == int(number) else number


def _group(items, name=None, matrix=SAME):
    place = {"o": _still(100), "r": _still(0), "p": _still([0, 0]), "a": _still([0, 0]), "s": _still([100, 100]),
             "sk": _still(0), "sa": _still(0)}
    if matrix != SAME:
        place.update(_place(matrix))
    return {"ty": "gr", **({"nm": name} if name else {}), "it": [*items, {"ty": "tr", **place}]}


def _place(matrix):
    """A transform as the position, turn, scale and skew that Lottie wants."""
    a, b, c, d, e, f = matrix
    across, area = math.hypot(a, b), a * d - b * c
    turn, skew = math.atan2(b, a), -math.atan2(a * c + b * d, area) if area > 0 else math.atan2(a * c + b * d, -area) if area else 0
    digits = {"p": [e, f], "r": math.degrees(turn), "s": [100 * across, 100 * area / across if across else 0],
              "sk": math.degrees(skew), "sa": 0}
    return {key: _still([round(n, 5) for n in value] if isinstance(value, list) else round(value, 5)) for key, value in digits.items()}


def _paint(color, opacity, rule=None):
    return {"ty": "fl", "c": _still(color), "o": _still(_short(100 * opacity)), "r": _rule(rule)}


def _rule(name):
    return 2 if name == "evenodd" else 1


def _color(text):
    return [round(int(text[i:i + 2], 16) / 255, 4) for i in (1, 3, 5)]


def _ramp(source, matrix):
    """The colours and the place of a gradient."""
    stops = [(float(stop.get("offset", 0)), _color(stop.get("stop-color", "#000000")), float(stop.get("stop-opacity", 1)))
             for stop in source]
    number = lambda key, default=0.0: float(source.get(key, default))
    values = [n for at, color, _ in stops for n in (round(at, 4), *color)]
    if any(opacity != 1 for _, _, opacity in stops):
        values += [n for at, _, opacity in stops for n in (round(at, 4), round(opacity, 4))]
    ramp = {"g": {"p": len(stops), "k": _still(values)}}
    if source.tag.endswith("radialGradient"):
        x, y, radius = number("cx"), number("cy"), number("r")
        start, end = _apply(matrix, x, y), _apply(matrix, x + radius, y)
        focus = _apply(matrix, number("fx", x), number("fy", y))
        size, away = math.dist(start, end), math.dist(start, focus)
        turn = math.atan2(focus[1] - start[1], focus[0] - start[0]) - math.atan2(end[1] - start[1], end[0] - start[0])
        ramp.update(t=2, h=_still(_short(100 * away / size) if size else 0), a=_still(_short(math.degrees(turn)) if away else 0))
    else:
        x1, y1, x2, y2 = (number(key) for key in ("x1", "y1", "x2", "y2"))
        start, end = _apply(matrix, x1, y1), _apply(matrix, x2, y2)
        # The colours run in stripes. A skewed transform tilts them, and the direction has to stay square to them.
        side = _apply(matrix, x1 - (y2 - y1), y1 + (x2 - x1))
        stripe = (side[0] - start[0], side[1] - start[1])
        size = stripe[0] ** 2 + stripe[1] ** 2
        if size:
            along = ((end[0] - start[0]) * stripe[0] + (end[1] - start[1]) * stripe[1]) / size
            end = (end[0] - along * stripe[0], end[1] - along * stripe[1])
        ramp["t"] = 1
    return {**ramp, "s": _still([_short(n) for n in start]), "e": _still([_short(n) for n in end])}


# ------------------------------------------------------------ paths and transforms

def _contours(data):
    """The separate lines of a path as [points, closed], where a point is (into, at, out)."""
    contours, numbers = [], []
    for command, rest in re.findall(r"([A-Za-z])([^A-Za-z]*(?:[eE][-+]?\d+[^A-Za-z]*)*)", data):
        numbers = [float(n) for n in rest.split()]
        spots = list(zip(numbers[::2], numbers[1::2]))
        if command == "M":
            start = spots[0]
            contours.append([[[start, start, start]], False])
        elif command == "Z":
            points = contours[-1][0]
            contours[-1][1], start = True, points[0][1]
            if len(points) > 1 and math.dist(points[-1][1], start) < 1e-4:     # back where it began: one point, not two
                points[0][0] = points[-1][0]
                points.pop()
        else:
            if contours[-1][1]:             # drawing goes on from where the closed line began
                start = contours[-1][0][0][1]
                contours.append([[[start, start, start]], False])
            points = contours[-1][0]
            before, at = points[-1][1], spots[-1]
            if command == "L":
                first, second = before, at
            elif command == "Q":
                first, second = ([p + (q - p) * 2 / 3 for p, q in zip(end, spots[0])] for end in (before, at))
            elif command == "C":
                first, second = spots[:2]
            else:
                raise ValueError(f"unknown path command {command}")
            points[-1][2] = first
            points.append([second, at, at])
    return contours


def _bend(contours, matrix):
    return [_shape(_curve([[_apply(matrix, *spot) for spot in point] for point in points], closed)) for points, closed in contours]


def _shape(curve):
    return {"ty": "sh", "ks": _still(curve)}


def _curve(points, closed):
    near = lambda spot, at: [_short(spot[0] - at[0]), _short(spot[1] - at[1])]
    return {"i": [near(into, at) for into, at, _ in points], "o": [near(out, at) for _, at, out in points],
            "v": [[_short(n) for n in at] for _, at, _ in points], "c": closed}


def _outline(corners):
    return _curve([[corner] * 3 for corner in corners], True)


def _corners(box, matrix):
    x, y, width, height = box
    return [_apply(matrix, *spot) for spot in ((x, y), (x + width, y), (x + width, y + height), (x, y + height))]


def _link(value):
    found = re.fullmatch(r"url\(#(.*)\)", value or "")
    return found[1] if found else None


def _matrix(text):
    return tuple(float(n) for n in text[text.index("(") + 1:-1].split()) if text else SAME


def _times(outer, inner):
    a, b, c, d, e, f = outer
    g, h, i, j, k, m = inner
    return (a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * m + e, b * k + d * m + f)


def _apply(matrix, x, y):
    a, b, c, d, e, f = matrix
    return (a * x + c * y + e, b * x + d * y + f)


def _inverse(matrix):
    a, b, c, d, e, f = matrix
    area = a * d - b * c
    if abs(area) < 1e-12:
        return None
    return (d / area, -b / area, -c / area, a / area, (c * f - d * e) / area, (b * e - a * f) / area)


def _zoom(matrix):
    return math.sqrt(abs(matrix[0] * matrix[3] - matrix[1] * matrix[2]))


def _is_even(matrix):
    """Whether a circle stays a circle."""
    a, b, c, d = matrix[:4]
    size = max(map(abs, (a, b, c, d))) or 1
    turned = abs(a - d) + abs(b + c)
    flipped = abs(a + d) + abs(b - c)
    return min(turned, flipped) < 1e-4 * size
