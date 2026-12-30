"""Words as outlines, shaped by HarfBuzz, so that Urdu and Arabic letters join."""
import os
import re
import sys
import unicodedata

import uharfbuzz as hb

from drawing import Path
from stop import Stop

STYLES = {"speech": ("ComicNeue-Bold.ttf", 1.0), "loud": ("ComicNeue-Bold.ttf", 1.25), "soft": ("ComicNeue-BoldItalic.ttf", 0.92), "sound": ("Bangers-Regular.ttf", 1.0)}


class Face:
    def __init__(self, path):
        try:
            face = hb.Face(hb.Blob.from_file_path(path))
            self.font = hb.Font(face)
            if not face.glyph_count:
                raise ValueError("no letters")
        except Exception as exc:
            raise Stop("font.unusable", "this font cannot be used", "give a TTF or OTF font") from exc
        self.font.set_variations({"wght": 700})
        self.units = face.upem

    def has(self, letter):
        return self.font.get_nominal_glyph(ord(letter)) is not None


def right_to_left(text):
    """Whether the first letter with a direction is Arabic, Urdu or Hebrew."""
    return next((kind != "L" for kind in map(unicodedata.bidirectional, text) if kind in ("L", "R", "AL")), False)


def runs(text):
    """Pieces that run in one direction, from left to right as they are seen."""
    if not any(unicodedata.bidirectional(letter) in ("R", "AL") for letter in text):
        return [(text, "ltr")]
    latin = r"A-Za-z0-9\u00c0-\u024f\u0660-\u0669\u06f0-\u06f9"
    pieces = [(found[0], bool(found[1])) for found in re.finditer(rf"([{latin}](?:[^\u0590-\u08ff\ufb1d-\ufefc]*[{latin}%])?)|[^{latin}]+", text)]
    if right_to_left(text):
        return [(piece, "ltr" if left else "rtl") for piece, left in reversed(pieces)]
    return [(piece, "rtl" if any(unicodedata.bidirectional(letter) in ("R", "AL") for letter in piece) else "ltr") for piece, _ in pieces]


class Writer:
    def __init__(self, extra=None):
        self.folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "font")
        if not os.path.isfile(os.path.join(self.folder, "Vazirmatn.ttf")):
            raise Stop("provider.missing-font", "the fonts are not downloaded yet", "run: bin/cw add skia-pathops")
        self.extra, self.faces = extra, {}

    def _faces(self, style):
        paths = ([self.extra] if self.extra else []) + [os.path.join(self.folder, name) for name in (STYLES[style][0], "ComicNeue-Bold.ttf", "Vazirmatn.ttf")]
        for path in paths:
            if path not in self.faces:
                self.faces[path] = Face(path)
        return [self.faces[path] for path in paths]

    def _pieces(self, text, style):
        faces = self._faces(style)
        for run, direction in runs(text):
            out = []
            for letter in run:
                loose = letter.isspace() or unicodedata.category(letter)[0] in "MC"
                face = out[-1][1] if loose and out else next((face for face in faces if face.has(letter)), None)
                if face is None:
                    raise Stop("font.missing-letter", f"{text!r} has {letter!r}, which the font does not have", "give a font with these letters as the font input")
                if out and out[-1][1] is face:
                    out[-1][0] += letter
                else:
                    out.append([letter, face])
            for piece, face in out if direction == "ltr" else reversed(out):
                yield piece, direction, face

    def _shape(self, text, size, style):
        size *= STYLES[style][1]
        for piece, direction, face in self._pieces(text, style):
            buffer = hb.Buffer()
            buffer.add_str(piece)
            buffer.guess_segment_properties()
            buffer.direction = direction
            hb.shape(face.font, buffer)
            yield face, size / face.units, list(zip(buffer.glyph_infos, buffer.glyph_positions))

    def width(self, text, size, style="speech"):
        return sum(place.x_advance * k for _, k, glyphs in self._shape(text, size, style) for _, place in glyphs)

    def path(self, text, x, y, size, style="speech"):
        """The outlines of a line that starts at x, y."""
        out = Path()
        for face, k, glyphs in self._shape(text, size, style):
            for info, place in glyphs:
                _outline(out, face.font, info.codepoint, x + place.x_offset * k, y - place.y_offset * k, k)
                x += place.x_advance * k
        return out


def _outline(out, font, glyph, x, y, k):
    def at(values):
        return [(x + v * k) if i % 2 == 0 else (y - v * k) for i, v in enumerate(values[:-1])]
    pen = hb.DrawFuncs()
    pen.set_move_to_func(lambda *v: out.moveTo(*at(v)))
    pen.set_line_to_func(lambda *v: out.lineTo(*at(v)))
    pen.set_quadratic_to_func(lambda *v: out.quadTo(*at(v)))
    pen.set_cubic_to_func(lambda *v: out.cubicTo(*at(v)))
    pen.set_close_path_func(lambda _data: out.close())
    font.draw_glyph(glyph, pen, None)
