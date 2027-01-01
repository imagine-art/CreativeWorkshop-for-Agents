"""pygments provider: speaks provider-protocol@1 and draws source code as a picture."""
import json
import os
import re
import sys
import unicodedata
from xml.sax.saxutils import escape, quoteattr

import pygments
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont, TTLibError
from pygments.lexers import get_lexer_by_name, get_lexer_for_filename, guess_lexer
from pygments.lexers.special import TextLexer
from pygments.styles import get_style_by_name
from pygments.util import ClassNotFound

PROVIDER = "pygments"
CAPABILITY = "design.typeset.code"
THEMES = {      # colours of the words, and what lies behind the window
    "dark": ("one-dark", ("#5b7cfa", "#a86bf0")), "light": ("xcode", ("#c9d6ff", "#e2e2f0")), "night": ("night-owl", ("#0f6e84", "#3b3f9c")),
    "warm": ("gruvbox-dark", ("#d79921", "#cc5b34")), "paper": ("solarized-light", ("#d8c9a3", "#b9a97f")), "contrast": ("bw", ("#111111", "#444444"))}
BUTTONS = ("#ff5f57", "#febc2e", "#28c840")
LEADING = 1.5           # line height, in letter heights
MOST = 2000             # lines in one picture


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


class Face:
    def __init__(self, path):
        try:
            self.font = TTFont(path, fontNumber=0)
            self.letters, self.glyphs = self.font.getBestCmap() or {}, self.font.getGlyphSet()
        except (TTLibError, OSError, KeyError) as exc:
            raise Stop("font.unusable", "this font cannot be used", "give a TTF or OTF font") from exc
        self.units = self.font["head"].unitsPerEm

    def draw(self, pen, letter, x, y, size, cells, cell):
        """One letter in its cells. Letters of another font are made to fit."""
        glyph = self.glyphs[self.letters[ord(letter)]]
        scale = size / self.units
        width = glyph.width * scale
        if cells and width > cells * cell * 1.02:
            scale *= cells * cell / width
            width = cells * cell
        shape = DecomposingRecordingPen(self.glyphs)
        glyph.draw(shape)
        shape.replay(TransformPen(pen, (scale, 0, 0, -scale, x + (cells * cell - width) / 2 if cells else x, y)))


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("code.not-text", "this file is not text in UTF-8", "give a file with source code, saved as UTF-8") from exc
    if "\0" in text:
        raise Stop("code.not-text", "this file is not text", "give a file with source code")
    text = text.replace("\r\n", "\n").replace("\r", "\n").rstrip()
    if not text.strip():
        raise Stop("code.empty", "there is no code in this file", "give a file with source code")
    return text


def find_lexer(language, path, text):
    options = {"stripnl": False, "ensurenl": False}
    if language.strip().lower() not in ("", "auto"):
        try:
            return get_lexer_by_name(language.strip().lower(), **options)
        except ClassNotFound as exc:
            raise Stop("setting.invalid", f"{language!r} is not a known language", "use a name such as python, js, html, css, bash, json or text") from exc
    try:
        return get_lexer_for_filename(path, text, **options)
    except ClassNotFound:
        pass
    try:
        found = guess_lexer(text, **options)
    except ClassNotFound:
        found = None
    return found or TextLexer(**options)


def numbers(words, last, name):
    """Line numbers from words like 3,7-9."""
    out = set()
    for part in filter(None, (part.strip() for part in words.split(","))):
        found = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        first, end = (int(found[1]), int(found[2] or found[1])) if found else (0, 0)
        if not 1 <= first <= end:
            raise Stop("setting.invalid", f"{name} has {part!r}", "write line numbers like 3 or 7-9, separated by commas")
        if first > last:
            raise Stop("setting.invalid", f"{name} asks for line {first}, and the file has {last}", f"use lines from 1 to {last}")
        out.update(range(first, min(end, last) + 1))
    return out


def cells_of(letter):
    if unicodedata.category(letter) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(letter) in "WF" else 1


def lay_out(lexer, text, style, tab, wrap):
    """[[ (letter, cells, colour, bold, italic, underline) ]] for every line, and which file line each belongs to."""
    lines, column = [[]], 0
    for kind, value in lexer.get_tokens(text):
        while not style.styles_token(kind):
            kind = kind.parent
        look = style.style_for_token(kind)
        for letter in value:
            if letter == "\n":
                lines.append([])
                column = 0
                continue
            for part in " " * (tab - column % tab) if letter == "\t" else letter:
                if unicodedata.category(part) == "Cc":
                    part = "\ufffd"
                cells = cells_of(part)
                lines[-1].append((part, cells, look["color"], look["bold"], look["italic"], look["underline"]))
                column += cells
    lines = lines[:text.count("\n") + 1]
    rows = []
    for number, line in enumerate(lines, 1):
        row, used = [], 0
        rows.append((number, row))
        for item in line:
            if wrap and row and used + item[1] > wrap:
                space = next((i for i in range(len(row) - 1, len(row) // 2, -1) if row[i][0] == " "), len(row) - 1)
                row[space + 1:], rest = [], row[space + 1:]         # go on after the last space, if there is one near the end
                row, used = rest, sum(part[1] for part in rest)
                rows.append((None, row))
            row.append(item)
            used += item[1]
    return rows


def _colour(value, name):
    found = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value.strip())
    if not found:
        raise Stop("setting.invalid", f"{name} has {value.strip()!r}, which is not a colour", "use hex colours such as #336699")
    short = found[1].lower()
    return "#" + ("".join(c * 2 for c in short) if len(short) == 3 else short)


def _mix(one, other, share):
    return "#" + "".join(f"{round(int(one[i:i + 2], 16) * (1 - share) + int(other[i:i + 2], 16) * share):02x}" for i in (1, 3, 5))


def _light(colour):
    return sum(int(colour[i:i + 2], 16) * weight for i, weight in ((1, 0.299), (3, 0.587), (5, 0.114))) > 140


def _selector(letter):
    """Whether this only chooses a form of the letter before it, such as an emoji or a plain sign. It shows nothing itself."""
    return letter in "\u180b\u180c\u180d\u180f" or "\ufe00" <= letter <= "\ufe0f" or "\U000e0100" <= letter <= "\U000e01ef"


class Picture:
    def __init__(self, extra, size):
        folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "font")
        if not os.path.isfile(os.path.join(folder, "regular.ttf")):
            raise Stop("provider.missing-font", "the code font is not downloaded yet", f"run: bin/cw add {PROVIDER}")
        self.folder, self.faces, self.size = folder, {}, size
        self.extra = Face(extra) if extra else None
        plain = self.face("regular")
        self.cell = plain.glyphs[plain.letters[ord("0")]].width / plain.units * size
        self.parts = []

    def face(self, name):
        if name not in self.faces:
            self.faces[name] = Face(os.path.join(self.folder, name + ".ttf"))
        return self.faces[name]

    def words(self, row, x, y, where):
        """Letters on the grid, one path for each run of one colour."""
        pens, order = {}, []
        for letter, cells, colour, bold, italic, underline in row:
            if colour not in pens:
                pens[colour] = SVGPathPen(None, ntos=lambda n: f"{n:.2f}".rstrip("0").rstrip("."))
                order.append(colour)
            pen = pens[colour]
            if letter.strip() and unicodedata.category(letter) != "Cf" and not _selector(letter):
                if unicodedata.bidirectional(letter) in ("R", "AL"):
                    raise Stop("code.right-to-left", f"{where} has letters that run from right to left ({letter!r})", "write them in another script for the picture")
                chosen = [self.face("bold" if bold else "italic" if italic else "regular"), self.face("regular"), self.extra]
                face = next((face for face in chosen if face and ord(letter) in face.letters), None)
                if face is None:
                    raise Stop("font.missing-letter", f"{where} has {letter!r}, which the font does not have",
                               "give a font that has it as the font input" if not self.extra else "give another font, or remove the letter")
                face.draw(pen, letter, x if cells else x - self.cell, y, self.size, cells, self.cell)
            if underline and cells:
                top, thick = y + self.size * 0.12, self.size * 0.06
                pen.moveTo((x, top)), pen.lineTo((x + cells * self.cell, top)), pen.lineTo((x + cells * self.cell, top + thick)), pen.lineTo((x, top + thick)), pen.closePath()
            x += cells * self.cell
        for colour in order:
            drawn = pens[colour].getCommands()
            if drawn:
                self.parts.append(f'<path fill="{colour}" d="{drawn}"/>')
        return x

    def box(self, x, y, width, height, fill, round_=0):
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}"' + (f' rx="{round_:g}"' if round_ else "") + f' fill="{fill}"/>')


def draw(path, font, settings, out_dir):
    text = read(path)
    lexer = find_lexer(str(settings.get("language", "auto")), path, text)
    name, auto_backdrop = THEMES[settings.get("theme", "dark")]
    style = get_style_by_name(name)
    paper = _colour(style.background_color, "theme")
    ink = "#" + (style.style_for_token(pygments.token.Token.Text)["color"] or ("1f2328" if _light(paper) else "e6e6e6"))
    last = text.count("\n") + 1
    shown = numbers(str(settings.get("lines", "")), last, "lines") or set(range(1, last + 1))
    marked = numbers(str(settings.get("highlight", "")), last, "highlight")
    rows, number = [], 0
    for found, row in lay_out(lexer, text, style, int(settings.get("tab_size", 4)), int(settings.get("wrap", 0))):
        number = found or number
        if number in shown:
            rows.append((found, number, [(letter, cells, "#" + colour if colour else ink, bold, italic, line) for letter, cells, colour, bold, italic, line in row]))
    if len(rows) > MOST:
        raise Stop("code.too-long", f"{len(rows)} lines do not fit into one picture", "choose some with lines, such as 1-40")

    size, margin = int(settings.get("size", 24)), int(settings.get("margin", 56))
    picture = Picture(font, size)
    cell, leading, inner = picture.cell, size * LEADING, size * 1.1
    gutter = cell * (len(str(max(shown))) + 2) if settings.get("line_numbers") else 0
    title = " ".join(str(settings.get("title", "")).split())
    bar = size * 2 if settings.get("window", True) or title else 0
    buttons = size * 3.6 if settings.get("window", True) else 0
    title_cells = sum(map(cells_of, title))
    widest = max(sum(item[1] for item in row) for _, _, row in rows)
    width = max(inner * 2 + gutter + widest * cell, title_cells * cell * 0.75 + 2 * (buttons + inner), size * 10)
    height = bar + len(rows) * leading + inner * (1.6 if bar else 2)
    whole = [round(width + 2 * margin), round(height + 2 * margin)]

    backdrop = str(settings.get("backdrop", "auto")).strip() or "auto"
    if backdrop != "transparent":
        colours = auto_backdrop if backdrop == "auto" else [_colour(part, "backdrop") for part in backdrop.split(",")]
        if len(colours) > 2:
            raise Stop("setting.invalid", "backdrop has more than two colours", "give one colour, or two for a gradient")
        fill = colours[0]
        if len(colours) == 2 and margin:
            picture.parts.append(f'<defs><linearGradient id="backdrop" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{colours[0]}"/>'
                                 f'<stop offset="1" stop-color="{colours[1]}"/></linearGradient></defs>')
            fill = "url(#backdrop)"
        if margin:
            picture.box(0, 0, *whole, fill)
    picture.box(margin, margin, width, height, paper, size * 0.5 if margin or backdrop == "transparent" else 0)
    quiet = _mix(ink, paper, 0.45)
    if buttons:
        for i, colour in enumerate(BUTTONS):
            picture.parts.append(f'<circle cx="{margin + inner + size * (0.25 + 0.85 * i):g}" cy="{margin + bar * 0.55:g}" r="{size * 0.25:g}" fill="{colour}"/>')
    if title:
        small = Picture(font, size * 0.75)
        small.words([(letter, cells_of(letter), quiet, False, False, False) for letter in title],
                    margin + (width - title_cells * small.cell) / 2, margin + bar * 0.55 + size * 0.26, "the title")
        picture.parts += small.parts
    top = margin + (bar or inner) + (inner * 0.6 if bar else 0)
    for i, (found, number, row) in enumerate(rows):
        y = top + i * leading
        if number in marked:
            picture.box(margin, y, width, leading, _mix(paper, ink, 0.13))
            picture.box(margin, y, size * 0.16, leading, auto_backdrop[0] if auto_backdrop[0] != paper else ink)
        base = y + leading * 0.5 + size * 0.36
        if gutter and found:
            digits = str(found)
            picture.words([(digit, 1, ink if number in marked else quiet, False, False, False) for digit in digits],
                          margin + inner + gutter - cell * (len(digits) + 2), base, "the line number")
        picture.words(row, margin + inner + gutter, base, f"line {number}")
    label = title or f"{lexer.name} code"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{whole[0]}" height="{whole[1]}" viewBox="0 0 {whole[0]} {whole[1]}" role="img" '
           f'aria-label={quoteattr(label)}>\n<title>{escape(label)}</title>\n' + "\n".join(picture.parts) + "\n</svg>\n")
    out = os.path.join(out_dir, "code.svg")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    return {"vector": {"path": out, "format": "svg", "props": {
        "format": "svg", "width": whole[0], "height": whole[1], "language": lexer.name, "lines": len({number for _, number, _ in rows})}}}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": pygments.__version__, "bindings": [f"{CAPABILITY}@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    inputs = params["inputs"]
    font = inputs["font"]["path"] if inputs.get("font") else None
    return {"outputs": draw(inputs["source"]["path"], font, params.get("settings") or {}, params["output_dir"])}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    out, sys.stdout = sys.stdout, sys.stderr        # stray prints must never corrupt the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except Stop as exc:
            response = _error(request_id, exc.code, str(exc), exc.fix)
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"{PROVIDER} does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the file holds source code")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
