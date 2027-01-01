"""Words as outlines, shaped by HarfBuzz, so that the letters of joined scripts connect when a font input has them."""
import os
import re
import sys
import unicodedata

import uharfbuzz as hb

from stop import Stop


class Face:
    def __init__(self, path, weight):
        try:
            face = hb.Face(hb.Blob.from_file_path(path))
            self.font = hb.Font(face)
            if not face.glyph_count:
                raise ValueError("no letters")
        except Exception as exc:
            raise Stop("font.unusable", "this font cannot be used", "give a TTF or OTF font") from exc
        self.font.set_variations({"wght": weight})
        self.units = face.upem

    def has(self, letter):
        return self.font.get_nominal_glyph(ord(letter)) is not None


def runs(text):
    """Pieces that run in one direction, from left to right as they are seen."""
    kinds = [unicodedata.bidirectional(letter) for letter in text]
    strong = [kind for kind in kinds if kind in ("L", "R", "AL")]
    if not any(kind in ("R", "AL") for kind in strong):
        return [(text, "ltr")]
    base = "ltr" if strong[0] == "L" else "rtl"
    pieces = [[found[0], "ltr"] if found[1] else [found[0], base] for found in
              re.finditer(r"([A-Za-z0-9\u00c0-\u024f\u0660-\u0669\u06f0-\u06f9](?:[^\u0590-\u08ff\ufb1d-\ufefc]*[A-Za-z0-9%\u00c0-\u024f\u0660-\u0669\u06f0-\u06f9])?)|[^A-Za-z0-9\u00c0-\u024f\u0660-\u0669\u06f0-\u06f9]+", text)]
    if base == "ltr":
        for piece in pieces:
            if any(unicodedata.bidirectional(letter) in ("R", "AL") for letter in piece[0]):
                piece[1] = "rtl"
        return [tuple(piece) for piece in pieces]
    return [tuple(piece) for piece in reversed(pieces)]


class Writer:
    def __init__(self, *names, extra=None):
        folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "font")
        if not os.path.isfile(os.path.join(folder, "NotoSans.ttf")):
            raise Stop("provider.missing-font", "the font is not downloaded yet", "run: bin/cw add d3-celestial")
        self.paths = ([extra] if extra else []) + [os.path.join(folder, name) for name in names]
        self.faces = {}

    def _pieces(self, text, weight):
        """(piece, direction, face): letters of one font stay together."""
        if weight not in self.faces:
            self.faces[weight] = [Face(path, weight) for path in self.paths]
        for run, direction in runs(text):
            out = []
            for letter in run:
                loose = letter.isspace() or unicodedata.category(letter)[0] in "MC"
                face = out[-1][1] if loose and out else next((face for face in self.faces[weight] if face.has(letter)), None)
                if face is None:
                    raise Stop("font.missing-letter", f"{text!r} has {letter!r}, which the font does not have", "give a font with these letters as the font input")
                if out and out[-1][1] is face:
                    out[-1][0] += letter
                else:
                    out.append([letter, face])
            for piece, face in out if direction == "ltr" else reversed(out):
                yield piece, direction, face

    def write(self, text, size, weight=400, space=0.0):
        """(width, path) of a line that starts at 0, 0, with extra space between the letters."""
        text = " ".join(text.split())
        x, parts = 0.0, []
        for piece, direction, face in self._pieces(text, weight):
            buffer = hb.Buffer()
            buffer.add_str(piece)
            buffer.guess_segment_properties()
            buffer.direction = direction
            hb.shape(face.font, buffer)
            k = size / face.units
            for info, place in zip(buffer.glyph_infos, buffer.glyph_positions):
                parts.append(_outline(face.font, info.codepoint, x + place.x_offset * k, -place.y_offset * k, k))
                x += place.x_advance * k + space
        return max(0.0, x - space), "".join(parts)


def _outline(font, glyph, x, y, k):
    out = []

    def add(sign):
        def draw(*values):
            out.append(sign + " ".join(f"{(x + v * k) if i % 2 == 0 else (y - v * k):.2f}".rstrip("0").rstrip(".") for i, v in enumerate(values[:-1])))
        return draw
    pen = hb.DrawFuncs()
    pen.set_move_to_func(add("M"))
    pen.set_line_to_func(add("L"))
    pen.set_quadratic_to_func(add("Q"))
    pen.set_cubic_to_func(add("C"))
    pen.set_close_path_func(lambda _data: out.append("Z"))
    font.draw_glyph(glyph, pen, None)
    return "".join(out)
