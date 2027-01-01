"""Write artwork as Encapsulated PostScript, for print shops and page layout programs."""
import base64
import math
import zlib

import artwork

CAPS = {"butt": 0, "round": 1, "square": 2}
JOINS = {"miter": 0, "round": 1, "bevel": 2}
LETTERS = {"M": "m", "L": "l", "C": "c", "Z": "h"}


def _n(*numbers):
    return " ".join(f"{n:.4f}".rstrip("0").rstrip(".") if abs(n) >= 5e-5 else "0" for n in numbers)


def _path(path):
    return "\n".join(" ".join([*(_n(*p) for p in points), LETTERS[letter]]) for letter, points in path)


def _matrix(m):
    return "[" + " ".join(f"{n:.9g}" for n in m) + "] concat"


def _color(color):
    return _n(*(c / 255 for c in color))


def _function(stops):
    """A PostScript function from 0..1 to a colour."""
    stops = [(0.0, stops[0][1]), *stops, (1.0, stops[-1][1])]
    pieces = [(a, b) for a, b in zip(stops, stops[1:]) if b[0] - a[0] > 1e-5] or [(stops[0], stops[-1])]
    parts = [f"<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [{_color(a[1])}] /C1 [{_color(b[1])}] >>" for a, b in pieces]
    if len(parts) == 1:
        return parts[0]
    bounds = " ".join(f"{b[0]:.6f}" for _, b in pieces[:-1])
    return (f"<< /FunctionType 3 /Domain [0 1] /Bounds [{bounds}] /Encode [{'0 1 ' * len(parts)}]\n/Functions [\n"
            + "\n".join(parts) + "\n] >>")


class Writer:
    gradients = True
    both_clip_rules = True

    def __init__(self, width, height):
        self.width, self.height = width * 0.75, height * 0.75           # points
        self.body = []

    @staticmethod
    def can_stroke(_matrix):
        return True

    def crop(self):
        self.body.append(f"0 0 {_n(self.width / 0.75, self.height / 0.75)} rectclip")

    def save(self):
        self.body.append("q")

    def restore(self):
        self.body.append("Q")

    def clip(self, path, even_odd):
        self.body += ["n", _path(path), "W*" if even_odd else "W"]

    def fill(self, path, even_odd, color):
        self.body += [f"{_color(color)} rg n", _path(path), "f*" if even_odd else "f"]

    def fill_gradient(self, path, even_odd, gradient, matrix):
        self.save()
        self.clip(path, even_odd)
        self.body.append(_matrix(matrix))
        self._shade(gradient)
        self.restore()

    def _shade(self, gradient):
        kind = 2 if len(gradient.coords) == 4 else 3
        coords = " ".join(f"{n:.9g}" for n in gradient.coords)
        self.body += [_matrix(gradient.matrix), f"<< /ShadingType {kind} /ColorSpace /DeviceRGB /Extend [true true]",
                      f"/Coords [{coords}] /Function", _function(gradient.stops), ">> shfill"]

    def stroke(self, path, matrix, stroke, paint):
        path = artwork.with_dots(path, stroke.cap, stroke.width / 1000)
        # The line is drawn before the matrix is applied, because the matrix may stretch it.
        self.body += ["q", _matrix(matrix), f"{stroke.width:.9g} w {CAPS[stroke.cap]} J {JOINS[stroke.join]} j {_n(max(stroke.limit, 1))} M"]
        if sum(stroke.dashes) > 0:
            self.body.append(f"[{' '.join(f'{d:.9g}' for d in stroke.dashes)}] {stroke.offset:.9g} d")
        self.body += ["n", "\n".join(" ".join([*(f"{x:.9g} {y:.9g}" for x, y in points), LETTERS[letter]])
                                     for letter, points in path)]
        if isinstance(paint, artwork.Gradient):
            self.body.append("strokepath W")
            self._shade(paint)
        else:
            self.body.append(f"{_color(paint)} rg S")
        self.body.append("Q")

    def picture(self, x, y, w, h, image):
        data = base64.a85encode(zlib.compress(image.tobytes(), 9), wrapcol=76).decode("ascii")
        data = data.replace("\n%", "\n %")                  # a line that starts with % could pass for a comment
        wide, high = image.size
        self.body += ["q", f"{_n(x, y)} translate {_n(w, h)} scale /DeviceRGB setcolorspace",
                      "{ /data currentfile /ASCII85Decode filter def",
                      f"<< /ImageType 1 /Width {wide} /Height {high} /BitsPerComponent 8 /Decode [0 1 0 1 0 1]",
                      f"/ImageMatrix [{wide} 0 0 {high} 0 0] /DataSource data /FlateDecode filter >> image",
                      "data flushfile } exec", f" {data}~>" if data[0] == "%" else f"{data}~>", "Q"]

    def finish(self):
        head = f"""%!PS-Adobe-3.0 EPSF-3.0
%%BoundingBox: 0 0 {math.ceil(self.width - 1e-4)} {math.ceil(self.height - 1e-4)}
%%HiResBoundingBox: 0 0 {_n(self.width, self.height)}
%%Creator: CreativeWorkshop
%%LanguageLevel: 3
%%DocumentData: Clean7Bit
%%Pages: 1
%%EndComments
%%Page: 1 1
save 40 dict begin
/q /gsave load def /Q /grestore load def /n /newpath load def
/m /moveto load def /l /lineto load def /c /curveto load def /h /closepath load def
/W {{ clip newpath }} bind def /W* {{ eoclip newpath }} bind def
/f /fill load def /f* /eofill load def /S /stroke load def /rg /setrgbcolor load def
/w /setlinewidth load def /J /setlinecap load def /j /setlinejoin load def
/M /setmiterlimit load def /d /setdash load def
[0.75 0 0 -0.75 0 {_n(self.height)}] concat"""
        return "\n".join([head, *self.body, "end restore showpage", "%%Trailer", "%%EOF", ""]).encode("ascii")
