"""Build an icon font from a ZIP of SVG files.

usvg first resolves styles, units, symbols and text, so only paths, groups, clips and masks are left. Skia turns those
into one outline per icon, and fontTools writes the font.
"""
import bisect
import hashlib
import html
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pathops
from fontTools.agl import UV2AGL
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.misc.transform import Identity, Transform
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}href"
EM = 2048                       # height of an icon in font units
FINE = 8                        # shapes are combined this many times larger, because Skia works in quarter units
FIRST, LAST = 0xE000, 0xF8FF    # characters that Unicode leaves free for private use
SAME_DATE = 2398377600          # 1980 in font time, so that two runs give the same font
MOST_BYTES = 256 * 1024 * 1024
ROWS = 61                       # how many rows across a shape are checked
WIDEST = 16                     # times the height
CAPS = {"butt": pathops.LineCap.BUTT_CAP, "round": pathops.LineCap.ROUND_CAP, "square": pathops.LineCap.SQUARE_CAP}
JOINS = {"miter": pathops.LineJoin.MITER_JOIN, "round": pathops.LineJoin.ROUND_JOIN,
         "bevel": pathops.LineJoin.BEVEL_JOIN}
UNION, CUT, SHARED = pathops.PathOp.UNION, pathops.PathOp.DIFFERENCE, pathops.PathOp.INTERSECTION
ANY_FONT = r"[' ](serif|sans-serif|cursive|fantasy|monospace)\b"
# The font to use where a drawing allows any of a kind. usvg itself knows only the first of each, and Linux has none of those.
KINDS = {
    "serif": ("Times New Roman", "Liberation Serif", "Tinos", "Times", "Noto Serif", "DejaVu Serif", "FreeSerif"),
    "sans-serif": ("Arial", "Liberation Sans", "Arimo", "Helvetica", "Noto Sans", "DejaVu Sans", "FreeSans"),
    "monospace": ("Courier New", "Liberation Mono", "Cousine", "Menlo", "Noto Sans Mono", "DejaVu Sans Mono", "FreeMono"),
    "cursive": ("Comic Sans MS", "Comic Neue", "Apple Chancery", "URW Chancery L", "Z003"),
    "fantasy": ("Impact", "Anton", "Papyrus"),
}


def slug(text):
    """A name that is safe in a file name and a CSS class. Letters of any language are kept."""
    text = re.sub(r"[^\w]+", "-", unicodedata.normalize("NFC", text).lower())
    return re.sub(r"-*_[-_]*", "_", text).strip("-_")


# Reading the drawings

def _usvg():
    name = "usvg.exe" if os.name == "nt" else "usvg"
    folder = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise ValueError("the verified SVG reader is missing. Prepare this tool again")
    return path


def utf8(data):
    """The SVG in UTF-8, because usvg reads nothing else. PowerShell saves UTF-16."""
    try:
        return data.decode("utf-16").encode() if data[:2] in (b"\xff\xfe", b"\xfe\xff") else data
    except UnicodeError:
        return data             # damaged, and usvg says so


def _flatten(source, out, options):
    """Run usvg and return its complaints about fonts."""
    run = subprocess.run([_usvg(), "--indent", "none", "--resources-dir", os.path.dirname(source), *sum(options.items(), ()), source, out],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode:
        raise ValueError(f"cannot be read as an SVG ({(run.stderr or run.stdout).strip()[-200:]})")
    return [line for line in run.stderr.splitlines() if "usvg::text" in line]


def _any_of_a_kind(path, out):
    """The usvg options that name an installed font for each kind, and for lettering that names no font at all."""
    run = subprocess.run([_usvg(), "--list-fonts", path, out], capture_output=True, text=True, encoding="utf-8", errors="replace")
    # usvg lists them in another order on every computer. Fonts of symbols come last, because they have no letters.
    installed = sorted(set(re.findall(r"'([^']+) \([^()']*\)'", run.stdout)),
                       key=lambda name: (bool(re.search("dingbat|emoji|icon|symbol|webding|wingding|^D0500", name, re.I)), name))
    found = {kind: next((name for name in names if name in installed), None) for kind, names in KINDS.items()}
    spare = found["sans-serif"] or found["serif"] or next(iter(installed), None)
    if not spare:
        return {}
    return {"--font-family": found["serif"] or spare, **{f"--{kind}-family": name or spare for kind, name in found.items()}}


def _can_have_text(data):
    """Whether there may be lettering in an SVG, which can also be compressed."""
    return data.startswith(b"\x1f\x8b") or b"text" in data


def _simplify(data, folder):
    """The drawing as plain paths. Lettering gets any font of its kind where it allows one, such as sans-serif. Lettering
    that names only fonts that are not installed is refused, because usvg leaves it out or draws it in a serif font."""
    source, out, trial = (os.path.join(folder, name) for name in ("icon.svg", "plain.svg", "trial.svg"))
    data = utf8(data)
    with open(source, "wb") as file:
        file.write(data)
    lost, kinds = _flatten(source, out, {}), {}
    if lost:
        kinds = _any_of_a_kind(source, out)
        lost = _flatten(source, out, kinds)
    if not lost and _can_have_text(data):
        lost = [line for line in _flatten(source, trial, {**kinds, "--serif-family": "no stand-in"}) if not re.search(ANY_FONT, line)]
    if lost:
        raise ValueError("has lettering whose font is not on this computer; convert the text to outlines")
    return ET.parse(out).getroot()


def _matrix(element):
    text = element.get("transform")
    if not text:
        return Identity
    return Transform(*(float(n) for n in re.findall(r"[-+.\deE]+", text[text.index("("):])))


def _reference(element, name):
    match = re.match(r"url\(#(.+?)\)", element.get(name) or "")
    return match and match[1]


def _path(element, zoom=1.0):
    """usvg writes absolute M, L, Q, C and Z only."""
    path = pathops.Path()
    draw = {"M": path.moveTo, "L": path.lineTo, "Q": path.quadTo, "C": path.cubicTo}
    for letter, numbers in re.findall(r"([MLQCZ])([^MLQCZ]*)", element.get("d", "")):
        if letter == "Z":
            path.close()
        else:
            draw[letter](*(float(n) * zoom for n in numbers.split()))
    return path


def _moved(path, matrix):
    return path.transform(*matrix)


def _edges(path):
    """The straight pieces of an outline, curves cut into short ones, as (x0, y0, x1, y1)."""
    edges, start, here = [], None, None
    for verb, points in path:
        if verb == pathops.PathVerb.MOVE:
            if start and here != start:
                edges.append((*here, *start))
            start = here = points[0]
        elif verb == pathops.PathVerb.CLOSE:
            if here != start:
                edges.append((*here, *start))
            here = start
        else:
            line, last = [here, *points], here
            bend = max((abs(p[0] - 2 * q[0] + r[0]) + abs(p[1] - 2 * q[1] + r[1])
                        for p, q, r in zip(line, line[1:], line[2:])), default=0)
            steps = min(math.ceil(math.sqrt(bend / 5)), 32) or 1        # within a few units of the curve
            for step in range(1, steps + 1):
                t = step / steps
                u = 1 - t
                if len(line) == 2:
                    x, y = line[1]
                elif len(line) == 3:
                    x, y = (u * u * p + 2 * u * t * q + t * t * r for p, q, r in zip(*line))
                else:
                    x, y = (u * u * u * p + 3 * u * u * t * q + 3 * u * t * t * r + t * t * t * v
                            for p, q, r, v in zip(*line))
                edges.append((*last, x, y))
                last = (x, y)
            here = points[-1]
    if start and here != start:
        edges.append((*here, *start))
    return edges


def _crossings(path, rows):
    """For each row, the sorted (x, direction) where the outline crosses it."""
    found = [[] for _ in rows]
    for x0, y0, x1, y1 in _edges(path):
        low, high = (y0, y1) if y0 < y1 else (y1, y0)
        for index in range(bisect.bisect_left(rows, low), bisect.bisect_left(rows, high)):
            found[index].append((x0 + (rows[index] - y0) * (x1 - x0) / (y1 - y0), 1 if y1 > y0 else -1))
    return found


def _agrees(a, b, how, result):
    """Whether a combined outline covers what it should, measured along rows across it. Skia is wrong at times."""
    boxes = [path.bounds for path in (a, b, result) if not _empty(path)]
    if not boxes:
        return True
    top, bottom = min(box[1] for box in boxes), max(box[3] for box in boxes)
    rows = [top + (bottom - top) * (index + 0.4871) / ROWS for index in range(ROWS)]
    odd = [path.fillType == pathops.FillType.EVEN_ODD for path in (a, b, result)]
    for row in zip(*(_crossings(path, rows) for path in (a, b, result))):
        events = sorted((x, which, way) for which, line in enumerate(row) for x, way in line)
        turns, wrong, before = [0, 0, 0], 0.0, 0.0
        for x, which, way in events:
            in_a, in_b, inside = (bool(n % 2) if is_odd else n != 0 for n, is_odd in zip(turns, odd))
            wanted = (in_a or in_b) if how == UNION else in_a and (in_b if how == SHARED else not in_b)
            if inside != wanted:
                wrong += x - before
            before = x
            turns[which] += way
        if wrong > EM * FINE / 40:
            return False
    return True


def _combine(a, b, how):
    """Turning the shapes changes the order in which Skia meets the edges, which gets it past its mistakes."""
    for angle in (0, 0.37, 1.13, 1.9, 2.71, 4.02):
        turn = Identity.rotate(angle)
        try:
            result = pathops.op(_moved(a, turn), _moved(b, turn), how, fix_winding=True)
        except pathops.PathOpsError:
            continue
        result = _moved(result, turn.inverse())
        if _agrees(a, b, how, result):
            return result
    raise ValueError("has shapes that could not be combined; merge them in the design app")


def _within(path, area):
    """Whether an area is a plain rectangle around the whole path, so that it cuts nothing off."""
    left, top, right, bottom = area.bounds
    x0, y0, x1, y1 = path.bounds
    size = (right - left) * (bottom - top)
    return left <= x0 and top <= y0 and x1 <= right and y1 <= bottom and abs(abs(area.area) - size) <= size * 1e-6


def _box(x, y, width, height, matrix=Identity):
    path = pathops.Path()
    path.moveTo(x, y)
    for corner in ((x + width, y), (x + width, y + height), (x, y + height)):
        path.lineTo(*corner)
    path.close()
    return _moved(path, matrix)


def _empty(path):
    return not len(list(path.segments))


def _light(color):
    red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


class Drawing:
    """The visible shapes of one SVG, bottom to top, as (outline, colour, opacity)."""

    def __init__(self, root):
        self.named = {e.get("id"): e for e in root.iter() if e.get("id")}
        self.notes = set()
        width, height = float(root.get("width")), float(root.get("height"))
        self.scale = EM * FINE / height
        self.width = width * self.scale
        matrix = Identity.scale(self.scale)
        self.shapes = []
        self._walk(root, matrix, 1.0, _box(0, 0, width, height, matrix), self.shapes)

    def _paint(self, element, name):
        text, alpha = element.get(name, "none"), float(element.get(f"{name}-opacity", 1))
        if text == "none":
            return None, 0.0
        if text.startswith("#"):
            return text, alpha
        source = self.named.get(_reference(element, name))
        while source is not None and source.get(XLINK, "")[1:] in self.named and source.find(f"{SVG}stop") is None:
            source = self.named[source.get(XLINK)[1:]]
        stops = [] if source is None else [float(s.get("stop-opacity", 1)) for s in source.iter(f"{SVG}stop")]
        return "gradient", alpha * (sum(stops) / len(stops) if stops else 1.0)

    def _fill(self, element, matrix, rule="fill-rule"):
        path = _moved(_path(element), matrix)
        path.fillType = pathops.FillType.EVEN_ODD if element.get(rule) == "evenodd" else pathops.FillType.WINDING
        return path

    def _stroke(self, element, matrix):
        """The outline of a stroke. It is drawn before the transform, which may stretch it."""
        width, zoom = float(element.get("stroke-width", 1)), math.sqrt(abs(matrix[0] * matrix[3] - matrix[1] * matrix[2]))
        if width <= 0 or zoom == 0:
            return pathops.Path()
        path = _path(element, zoom)
        dashes = [float(n) * zoom for n in re.split(r"[\s,]+", element.get("stroke-dasharray", "").strip()) if n]
        path.stroke(width * zoom, CAPS[element.get("stroke-linecap", "butt")],
                    JOINS.get(element.get("stroke-linejoin", "miter"), pathops.LineJoin.MITER_JOIN),
                    float(element.get("stroke-miterlimit", 4)), dashes or None,
                    float(element.get("stroke-dashoffset", 0)) * zoom)
        path.convertConicsToQuads(0.25)
        return _moved(path, matrix.scale(1 / zoom))

    def _clip(self, name, matrix):
        """The area a clip path leaves visible."""
        clip = self.named.get(name)
        if clip is None:
            return pathops.Path()
        area = self._clip_shapes(clip, matrix.transform(_matrix(clip)))
        if _reference(clip, "clip-path"):
            area = _combine(area, self._clip(_reference(clip, "clip-path"), matrix), SHARED)
        return area

    def _clip_shapes(self, parent, matrix):
        area = pathops.Path()
        for child in parent:
            inner = matrix.transform(_matrix(child))
            if child.tag == f"{SVG}path" and child.get("visibility") not in ("hidden", "collapse"):
                part = self._fill(child, inner, "clip-rule")
            elif child.tag == f"{SVG}g":
                part = self._clip_shapes(child, inner)
            else:
                continue
            if _reference(child, "clip-path"):
                part = _combine(part, self._clip(_reference(child, "clip-path"), inner), SHARED)
            area = _combine(area, part, UNION)
        return area

    def _mask(self, name, matrix):
        """The area a mask leaves at least half visible."""
        mask = self.named.get(name)
        if mask is None:
            return pathops.Path()
        inside = []
        self._walk(mask, matrix, 1.0, _box(*(float(mask.get(k)) for k in ("x", "y", "width", "height")), matrix), inside)
        area, by_alpha = pathops.Path(), mask.get("mask-type") == "alpha"
        for shape, color, alpha in inside:
            light = 1.0 if by_alpha or color == "gradient" else _light(color)
            if light * alpha >= 0.5:
                area = _combine(area, shape, UNION)
            elif alpha >= 0.5:
                area = _combine(area, shape, CUT)
        if _reference(mask, "mask"):
            area = _combine(area, self._mask(_reference(mask, "mask"), matrix), SHARED)
        return area

    def _walk(self, parent, matrix, opacity, visible, shapes):
        for child in parent:
            if child.tag == f"{SVG}image":
                self.notes.add("a photo inside was left out")
            if child.tag not in (f"{SVG}g", f"{SVG}path") or child.get("visibility") in ("hidden", "collapse"):
                continue
            inner = matrix.transform(_matrix(child))
            area, seen = visible, opacity * float(child.get("opacity", 1))
            if _reference(child, "clip-path"):
                area = _combine(area, self._clip(_reference(child, "clip-path"), inner), SHARED)
            if _reference(child, "mask"):
                area = _combine(area, self._mask(_reference(child, "mask"), inner), SHARED)
            if child.get("filter"):
                self.notes.add("shadows and other effects were left out")
            if child.tag == f"{SVG}g":
                self._walk(child, inner, seen, area, shapes)
                continue
            order = ("stroke", "fill") if child.get("paint-order", "").startswith("stroke") else ("fill", "stroke")
            for name in order:
                color, alpha = self._paint(child, name)
                if color is None or alpha * seen <= 0:
                    continue
                shape = self._fill(child, inner) if name == "fill" else self._stroke(child, inner)
                if _empty(shape) or _empty(area):
                    continue
                if not _within(shape, area):
                    shape = _combine(shape, area, SHARED)
                if not _empty(shape):
                    shapes.append((shape, color, alpha * seen))


def outline(data):
    """(outline, width, notes) of an icon in one colour, y down, EM * FINE units high.

    White on another colour is what a one-colour icon can only show as a hole. An icon that is all white stays solid.
    """
    with tempfile.TemporaryDirectory() as folder:
        drawing = Drawing(_simplify(data, folder))
    shapes, notes = [s for s in drawing.shapes if s[2] >= 0.5], drawing.notes
    if len(shapes) < len(drawing.shapes) and shapes:
        notes.add("faint shapes were left out")
    elif not shapes:
        shapes = drawing.shapes             # all of it is faint: the strength does not matter in one colour
    white = {color for _, color, _ in shapes if color != "gradient" and _light(color) > 0.95}
    colors = {color for _, color, _ in shapes} - white
    if not colors:
        white = set()
    if len(colors) > 1 or "gradient" in colors:
        notes.add("several colours became one")
    ink = pathops.Path()
    for shape, color, _ in shapes:
        ink = _combine(ink, shape, CUT if color in white else UNION)
    if _empty(ink):
        raise ValueError("shows nothing that can be drawn in one colour"
                         + "".join(f"; {note}" for note in sorted(notes)))
    return ink, drawing.width, notes


# Names and codes

def read_zip(path, previous):
    """{icon name: SVG data}. Two files with one name are told apart by their folder."""
    files = {}
    with zipfile.ZipFile(path) as archive:
        entries = []
        for entry in archive.infolist():
            parts = entry.filename.replace("\\", "/").split("/")
            hidden = any(part.startswith((".", "__MACOSX")) for part in parts)
            if not entry.is_dir() and not hidden and parts[-1].lower().endswith(".svg"):
                entries.append((parts, entry))
        if sum(entry.file_size for _, entry in entries) > MOST_BYTES:
            raise ValueError("the SVG files in this ZIP are over 256 MB together")
        for parts, entry in entries:
            if tuple(parts) in files:
                raise ValueError(f"{entry.filename} appears twice in the ZIP. Rename one")
            files[tuple(parts)] = archive.read(entry)
    if not files:
        raise ValueError("found no SVG files in this ZIP")
    if len(files) > LAST - FIRST + 1:
        raise ValueError(f"a font has room for {LAST - FIRST + 1} icons, this ZIP has {len(files)}")
    # Keep an earlier name when a second folder adds (or removes) a namesake.
    names, depth = {parts: previous.get("/".join(parts), slug(parts[-1][:-4])) for parts in files}, 1
    while True:
        taken = {}
        for parts, name in names.items():
            taken.setdefault(name, []).append(parts)
        same = [group for group in taken.values() if len(group) > 1]
        nameless = taken.get("", [])
        if nameless:
            raise ValueError(f"{'/'.join(nameless[0])} needs a file name with a letter or a digit")
        if not same:
            break
        depth += 1
        for group in same:
            if all(len(parts) < depth or "/".join(parts) in previous for parts in group):
                raise ValueError(f"{' and '.join('/'.join(parts) for parts in group[:2])} would both be named "
                                 f"{names[group[0]]}. Rename one")
            for parts in group:
                if "/".join(parts) in previous:
                    continue
                names[parts] = slug("-".join([*parts[-depth:-1], parts[-1][:-4]]))
    ordered = sorted(files, key=lambda parts: names[parts])
    return {names[key]: files[key] for key in ordered}, {"/".join(key): names[key] for key in ordered}


def read_codes(path):
    """Read a previous icon map once. Older maps have no path associations."""
    if not path:
        return {}, {}
    try:
        with open(path, encoding="utf-8-sig") as file:
            saved = json.load(file)
        icons, retired = saved["icons"], saved.get("retired", {})
        known = {name: int(code, 16) for name, code in (retired | icons).items()}
        paths = saved.get("paths", {})
        if not isinstance(paths, dict) or set(icons).intersection(retired):
            raise ValueError()
        if any(not isinstance(name, str) or name not in icons for name in paths.values()):
            raise ValueError()
        if len(set(paths.values())) != len(paths) or any(not name or slug(name) != name for name in known):
            raise ValueError()
    except (KeyError, ValueError, AttributeError, TypeError) as exc:
        raise ValueError("codes must be the icons.json of an earlier run, "
                         'such as {"icons": {"home": "e000"}}') from exc
    if len(set(known.values())) < len(known):
        raise ValueError("codes gives the same code to two icons")
    if any(not FIRST <= code <= LAST for code in known.values()):
        raise ValueError(f"codes must lie between {FIRST:x} and {LAST:x}, the range set aside for icons")
    return known, paths


def assign_codes(names, known):
    """({name: code}, {name: code of an icon that is gone}). A code is never given to another icon."""
    used = set(known.values())
    free = (code for code in range(FIRST, LAST + 1) if code not in used)
    codes = {}
    for name in names:
        codes[name] = known[name] if name in known else next(free, None)
        if codes[name] is None:
            raise ValueError("no free codes are left. Start again without codes")
    return codes, {name: code for name, code in known.items() if name not in codes}


# Writing the font

def _glyph(path, width, trim):
    """(glyph, advance) in font units, standing on the baseline."""
    if trim:
        left, top, right, bottom = path.bounds
        size = max(right - left, bottom - top)
        scale, advance = EM / size, EM
        matrix = Transform(scale, 0, 0, -scale, EM / 2 - scale * (left + right) / 2, EM / 2 + scale * (top + bottom) / 2)
    else:
        advance = round(width / FINE)
        matrix = Transform(1 / FINE, 0, 0, -1 / FINE, 0, EM)
    pen = TTGlyphPen(None)
    # The flip turns the outlines around, which is the direction TrueType wants.
    path.draw(TransformPen(Cu2QuPen(pen, max_err=0.5, reverse_direction=False), matrix))
    return pen.glyph(), advance


def build_font(family, drawings, codes, trim, ligatures):
    order, cmap, glyphs, advances = [".notdef", "space"], {0x20: "space"}, {}, {}
    glyphs[".notdef"] = glyphs["space"] = TTGlyphPen(None).glyph()
    advances[".notdef"] = advances["space"] = EM // 2
    typed = {name for name in codes if re.fullmatch(r"[a-z0-9_-]{2,}", name)} if ligatures else set()
    for letter in sorted(set("".join(typed))):          # letters show nothing until they spell an icon
        glyph = UV2AGL[ord(letter)]
        order.append(glyph)
        cmap[ord(letter)], glyphs[glyph], advances[glyph] = glyph, TTGlyphPen(None).glyph(), EM // 2
    for name, code in codes.items():
        glyph = f"uni{code:04X}"
        order.append(glyph)
        cmap[code] = glyph
        glyphs[glyph], advances[glyph] = _glyph(*drawings[name], trim)
    builder = FontBuilder(EM, isTTF=True)
    builder.font.recalcTimestamp = False
    builder.updateHead(created=SAME_DATE, modified=SAME_DATE)
    builder.setupGlyphOrder(order)
    builder.setupCharacterMap(cmap)
    builder.setupGlyf(glyphs)
    table = builder.font["glyf"]
    builder.setupHorizontalMetrics({name: (advances[name], getattr(table[name], "xMin", 0)) for name in order})
    builder.setupHorizontalHeader(ascent=EM, descent=0)
    builder.setupOS2(sTypoAscender=EM, sTypoDescender=0, sTypoLineGap=0, usWinAscent=EM, usWinDescent=0,
                     achVendID="NONE", fsSelection=0x40)
    builder.setupPost(isFixedPitch=0)
    if typed:
        rules = "\n".join(f"  sub {' '.join(UV2AGL[ord(c)] for c in name)} by uni{codes[name]:04X};" for name in sorted(typed))
        addOpenTypeFeaturesFromString(builder.font, f"languagesystem DFLT dflt;\nlanguagesystem latn dflt;\n"
                                                    f"feature liga {{\n{rules}\n}} liga;\n")
    return builder.font


def stylesheet(family, stem, prefix, codes, version):
    rules = "\n".join(f'.{prefix}-{name}::before {{ content: "\\{code:x}"; }}' for name, code in codes.items())
    return f"""@font-face {{
  font-family: "{family}";
  src: url("{stem}.woff2?{version}") format("woff2"), url("{stem}.ttf?{version}") format("truetype");
  font-weight: normal;
  font-style: normal;
  font-display: block;
}}

.{prefix} {{
  display: inline-block;
  font-family: "{family}" !important;
  font-weight: normal;
  font-style: normal;
  font-variant: normal;
  line-height: 1;
  text-transform: none;
  vertical-align: -0.125em;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}}

{rules}
"""


def preview(family, stem, prefix, codes):
    cells = "\n".join(f'<li><i class="{prefix} {prefix}-{name}" aria-hidden="true"></i><b>{name}</b><code>{code:x}</code></li>'
                      for name, code in codes.items())
    title = html.escape(family)
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{title}</title>
<link rel="stylesheet" href="{stem}.css">
<style>
body {{ margin: 2rem; font: 14px/1.4 system-ui, sans-serif; color: #1c1c1c; background: #fff; }}
ul {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(8rem, 1fr)); gap: 1rem; padding: 0; list-style: none; }}
li {{ display: grid; justify-items: center; gap: .4rem; padding: 1rem .5rem; border: 1px solid #ddd; border-radius: 8px; overflow: hidden; }}
li i {{ font-size: 32px; }}
b {{ font-weight: 500; text-align: center; overflow-wrap: anywhere; }}
code {{ color: #666; }}
</style>
<h1>{title}</h1>
<p>{len(codes)} icons. Use one with <code>&lt;i class="{prefix} {prefix}-{next(iter(codes))}" aria-hidden="true"&gt;&lt;/i&gt;</code></p>
<ul>
{cells}
</ul>
</html>
"""


def _saved(font, flavor=None):
    font.flavor = flavor
    buffer = io.BytesIO()
    font.save(buffer)
    return buffer.getvalue()


def _few(names):
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def convert(icons, known, settings, out_dir, set_names):
    family = re.sub(r"[^\w -]+", " ", str(settings.get("name", "icons"))).strip()
    stem, prefix = slug(family), slug(str(settings.get("prefix", "icon")))
    if not stem:
        raise ValueError("name needs a letter or a digit")
    if not prefix or prefix[0].isdigit():
        raise ValueError("prefix must start with a letter")
    known, previous = read_codes(known)
    files, paths = read_zip(icons, previous)
    codes, retired = assign_codes(files, known)

    def draw(data):
        try:
            return outline(data)
        except (ValueError, pathops.PathOpsError, ET.ParseError) as exc:
            return exc

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        drawn = dict(zip(files, pool.map(draw, files.values())))
    failed = [f"{name} {result}" for name, result in drawn.items() if isinstance(result, Exception)]
    if failed:
        raise ValueError(f"{len(failed)} of {len(files)} icons cannot be used: " + "; ".join(failed[:5])
                         + (f"; and {len(failed) - 5} more" if len(failed) > 5 else ""))
    trim = bool(settings.get("trim", False))
    wide = [name for name, (_, width, _) in drawn.items() if width > WIDEST * EM * FINE]
    if wide and not trim:
        raise ValueError(f"{_few(wide)}: more than {WIDEST} times as wide as high. Turn on trim or crop the canvas")

    font = build_font(family, {name: result[:2] for name, result in drawn.items()}, codes, trim,
                      bool(settings.get("ligatures", True)))
    builder = FontBuilder(font=font)
    builder.setupNameTable({"familyName": family, "styleName": "Regular"}, mac=False)
    set_names(font, family, "Regular")
    ttf = _saved(font)
    woff2 = _saved(font, "woff2")
    listing = {"font": family, "paths": paths, "icons": {name: f"{code:x}" for name, code in codes.items()}}
    if retired:
        listing["retired"] = {name: f"{code:x}" for name, code in retired.items()}
    contents = {
        f"{stem}.woff2": woff2,
        f"{stem}.ttf": ttf,
        f"{stem}.css": stylesheet(family, stem, prefix, codes, hashlib.sha256(ttf).hexdigest()[:8]).encode(),
        "icons.json": (json.dumps(listing, indent=2, ensure_ascii=False) + "\n").encode(),
        "preview.html": preview(family, stem, prefix, codes).encode(),
    }
    path = os.path.join(out_dir, "icon-font.zip")
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in contents.items():
            entry = zipfile.ZipInfo(name)               # a fixed date keeps two runs the same
            entry.compress_type, entry.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            archive.writestr(entry, data)
    props = {"icons": len(codes), "files": list(contents), "woff2_bytes": len(woff2), "ttf_bytes": len(ttf),
             "bytes": os.path.getsize(path)}
    notes = {}
    for name, (_, _, found) in drawn.items():
        for note in found:
            notes.setdefault(note, []).append(name)
    if notes:
        props["warnings"] = [f"{note[0].upper()}{note[1:]}: {_few(names)}" for note, names in sorted(notes.items())]
    return {"archive": {"path": path, "format": "zip", "props": props}}
