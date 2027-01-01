"""Write artwork as an Enhanced Metafile, for Office and other Windows programs. Record layouts: Microsoft's [MS-EMF]."""
import math
import struct

import artwork

CAPS = {"butt": 0x200, "round": 0, "square": 0x100}
JOINS = {"miter": 0x2000, "round": 0, "bevel": 0x1000}
GEOMETRIC = 0x10000
NO_BRUSH, NO_PEN = 0x80000005, 0x80000008       # stock objects of Windows
MITERS = 3, 10                                  # every program points corners up to the first and none beyond the second
FINE = 30000                                    # steps along the longer side of the page


def _flat(path, tolerance):
    """[(points, closed)] with curves as short straight pieces."""
    found, line = [], []
    for letter, points in path:
        if letter == "M":
            if len(line) > 1:
                found.append((line, False))
            line = [points[0]]
        elif letter == "L":
            line.append(points[0])
        elif letter == "C":
            a, (b, c, d) = line[-1], points
            bend = max(math.hypot(a[0] - 2 * b[0] + c[0], a[1] - 2 * b[1] + c[1]),
                       math.hypot(b[0] - 2 * c[0] + d[0], b[1] - 2 * c[1] + d[1]))
            count = min(max(math.ceil(math.sqrt(0.75 * bend / tolerance)), 1), 500)
            for i in range(1, count + 1):
                t = i / count
                u = 1 - t
                line.append(tuple(u ** 3 * a[k] + 3 * u * u * t * b[k] + 3 * u * t * t * c[k] + t ** 3 * d[k] for k in (0, 1)))
        elif line:
            found.append((line if line[-1] == line[0] else [*line, line[0]], True))
            line = line[:1]                 # a path may go on from where the last shape closed
    if len(line) > 1:
        found.append((line, False))
    return found


def dashed(path, dashes, offset, tolerance):
    """The visible pieces of a dashed line. Metafiles have no dashes that all programs read the same way."""
    dashes = dashes * 2 if len(dashes) % 2 else dashes
    period, pieces = sum(dashes), []
    for points, closed in _flat(path, tolerance):
        length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        if length / period * len(dashes) > 100000:
            raise ValueError("this SVG has a line with over 100,000 dashes. Draw it as a plain line")
        index, left = 0, offset % period
        while left > dashes[index] or left == dashes[index] > 0:
            left -= dashes[index]
            index = (index + 1) % len(dashes)
        left = dashes[index] - left
        own, piece = [], [points[0]] if index % 2 == 0 else None
        whole = True
        for a, b in zip(points, points[1:]):
            size, at = math.dist(a, b), 0.0
            while size - at > left:
                at += left
                p = tuple(a[k] + (b[k] - a[k]) * at / size for k in (0, 1))
                if piece is not None:
                    own.append([*piece, p])
                    piece = None
                else:
                    piece = [p]
                whole = False
                index = (index + 1) % len(dashes)
                left = dashes[index]
            left -= size - at
            if piece is not None:
                piece.append(b)
        if piece is not None and len(piece) > 1:
            own.append(piece)
        if closed and not whole and len(own) > 1 and own[0][0] == points[0] and own[-1][-1] == points[-1]:
            own[0] = [*own.pop(), *own[0][1:]]              # the last dash runs on into the first
        for piece in own:
            pieces += [("M", piece[:1]), *(("L", [p]) for p in piece[1:])]
    return pieces


def tips(path, radius, limit, tolerance):
    """The pointed corners of a line as small shapes, or None if they look the same without help.

    Programs disagree on how a metafile stores the limit for pointed corners, so it cannot be set.
    """
    found, same = [], True
    for points, closed in _flat(path, tolerance):
        points = [p for p, q in zip(points, [None, *points]) if p != q]
        corners = list(zip(points, points[1:], points[2:]))
        if closed and len(points) > 2:
            corners.append((points[-2], points[0], points[1]))
        for a, b, c in corners:
            (ux, uy), (vx, vy) = (((q[0] - p[0]) / math.dist(p, q), (q[1] - p[1]) / math.dist(p, q)) for p, q in ((a, b), (b, c)))
            half = math.sqrt(max((1 + ux * vx + uy * vy) / 2, 0))       # 1 is straight on, 0 is straight back
            pointed = half * limit >= 1
            same = same and (half * MITERS[0] >= 1 if pointed else half * MITERS[1] < 1)
            if pointed and half < 0.999:
                side = -radius if ux * vy - uy * vx > 0 else radius
                p, q = (b[0] - uy * side, b[1] + ux * side), (b[0] - vy * side, b[1] + vx * side)
                middle = (p[0] + q[0]) / 2 - b[0], (p[1] + q[1]) / 2 - b[1]
                tip = b[0] + middle[0] / half ** 2, b[1] + middle[1] / half ** 2
                found += [("M", [b]), ("L", [p]), ("L", [tip]), ("L", [q]), ("Z", [])]
    return None if same else found


class Writer:
    gradients = False
    both_clip_rules = False                                 # most programs clip by the even-odd rule, whatever the file says

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.mm = width * 25.4 / 96, height * 25.4 / 96
        self.steps = max(round(FINE / max(self.mm)), 1)     # whole steps in a millimetre
        self.unit = self.steps * 25.4 / 96
        self.right, self.bottom = (max(round(size * self.unit), 1) for size in (width, height))
        self.box = struct.pack("<4i", 0, 0, self.right - 1, self.bottom - 1)
        self.records, self.rule = [], None
        self.clipped = [False]                              # now, and at each save
        self._add(17, struct.pack("<I", 1))                 # one unit is one step
        self._add(18, struct.pack("<I", 1))                 # no background behind lines
        self._add(21, struct.pack("<I", 4))                 # smooth pictures when they are scaled

    def crop(self):
        self.clipped[-1] = True
        self._add(30, struct.pack("<4i", 0, 0, self.right, self.bottom))

    @staticmethod
    def can_stroke(matrix):
        most, least = artwork.stretch(matrix)               # a pen has the same width in all directions
        return least > 0.99 * most > 0

    def _add(self, kind, data=b""):
        self.records.append(struct.pack("<2I", kind, len(data) + 8) + data)

    def _points(self, points):
        return struct.pack(f"<{2 * len(points)}i", *(round(n * self.unit) for p in points for n in p))

    def _path(self, path):
        self._add(59)
        curves = []
        for letter, points in [*path, ("", [])]:
            if letter == "C":
                curves += points
                continue
            if curves:
                self._add(5, self.box + struct.pack("<I", len(curves)) + self._points(curves))
                curves = []
            if letter in ("M", "L"):
                self._add(27 if letter == "M" else 54, self._points(points))
            elif letter == "Z":
                self._add(61)
        self._add(60)

    def _fill_rule(self, even_odd):
        if self.rule != even_odd:
            self._add(19, struct.pack("<I", 1 if even_odd else 2))
            self.rule = even_odd

    def save(self):
        self.clipped.append(self.clipped[-1])
        self._add(33)

    def restore(self):
        self.clipped.pop()
        self._add(34, struct.pack("<i", -1))
        self.rule = None

    def clip(self, path, even_odd):
        self._fill_rule(even_odd)
        self._path(path)
        self._add(67, struct.pack("<I", 1 if self.clipped[-1] else 5))      # cut the clip further, or start one
        self.clipped[-1] = True

    def _with(self, path, kind, data, none, paint):
        """Paint a path with a new brush or pen and without the other one. Some readers need them before the path."""
        self._add(kind, struct.pack("<I", 1) + data)
        self._add(37, struct.pack("<I", 1))
        self._add(37, struct.pack("<I", none))
        self._path(path)
        self._add(paint, self.box)
        self._add(37, struct.pack("<I", NO_BRUSH))
        self._add(37, struct.pack("<I", NO_PEN))
        self._add(40, struct.pack("<I", 1))

    def fill(self, path, even_odd, color):
        self._fill_rule(even_odd)
        self._with(path, 39, struct.pack("<I3BxI", 0, *color, 0), NO_PEN, 62)

    def stroke(self, path, matrix, stroke, color):
        zoom = math.sqrt(abs(matrix[0] * matrix[3] - matrix[1] * matrix[2]))
        if sum(stroke.dashes) > 0:
            path = dashed(path, stroke.dashes, stroke.offset, 0.5 / (zoom * self.unit))
        path = artwork.with_dots(artwork.moved(path, matrix), stroke.cap, 1 / self.unit)
        if not path:
            return
        width, join = stroke.width * zoom, stroke.join
        points = tips(path, width / 2, max(stroke.limit, 1), 0.5 / self.unit) if join == "miter" else None
        if points is not None:
            join = "bevel"
        style = GEOMETRIC | CAPS[stroke.cap] | JOINS[join]
        pen = struct.pack("<4I3I3BxII", 0, 0, 0, 0, style, max(round(width * self.unit), 1), 0, *color, 0, 0)
        self._with(path, 95, pen, NO_BRUSH, 64)
        if points:
            self.fill(points, False, color)

    def picture(self, x, y, w, h, image):
        left, top = round(x * self.unit), round(y * self.unit)
        wide, high = max(round((x + w) * self.unit) - left, 1), max(round((y + h) * self.unit) - top, 1)
        stride = (image.width * 3 + 3) & ~3
        bits = image.tobytes("raw", "BGR", stride, -1)
        info = struct.pack("<IiiHHIIiiII", 40, image.width, image.height, 1, 24, 0, len(bits), 0, 0, 0, 0)
        self._add(81, self.box + struct.pack("<14I", *(n & 0xFFFFFFFF for n in (
            left, top, 0, 0, image.width, image.height, 80, 40, 120, len(bits), 0, 0x00CC0020, wide, high))) + info + bits)

    def finish(self):
        body = b"".join(self.records) + struct.pack("<5I", 14, 20, 0, 16, 20)
        frame = struct.pack("<4i", 0, 0, *(max(round(size * 100), 1) for size in self.mm))
        screen = 320, 240                       # millimetres; only its ratio to the steps matters
        head = (struct.pack("<2I", 1, 108) + self.box + frame
                + struct.pack("<4s3I2H3I", b" EMF", 0x10000, 108 + len(body), len(self.records) + 2, 2, 0, 0, 0, 0)
                + struct.pack("<4i", *(size * self.steps for size in screen), *screen)
                + struct.pack("<3I2i", 0, 0, 0, *(size * 1000 for size in screen)))
        return head + body
