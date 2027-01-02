"""Read an SVG as it looks on screen: a list of coloured areas that do not overlap, each with its layer number.

usvg first resolves styles, units, symbols, text and nested pictures, so only paths, groups, clips and masks are left.
"""
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pathops
from manifold3d import CrossSection, JoinType, OpType

SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}href"
FINENESS = 10000        # a curve strays from the drawing by at most this fraction of the longest side
MOST_SHAPES = 20000
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
CAPS = {"butt": pathops.LineCap.BUTT_CAP, "round": pathops.LineCap.ROUND_CAP, "square": pathops.LineCap.SQUARE_CAP}
JOINS = {"miter": pathops.LineJoin.MITER_JOIN, "round": pathops.LineJoin.ROUND_JOIN,
         "bevel": pathops.LineJoin.BEVEL_JOIN}
# The font to use where a drawing allows any of a kind. usvg itself knows only the first of each, and Linux has none of those.
KINDS = {
    "serif": ("Times New Roman", "Liberation Serif", "Tinos", "Times", "Noto Serif", "DejaVu Serif", "FreeSerif"),
    "sans-serif": ("Arial", "Liberation Sans", "Arimo", "Helvetica", "Noto Sans", "DejaVu Sans", "FreeSans"),
    "monospace": ("Courier New", "Liberation Mono", "Cousine", "Menlo", "Noto Sans Mono", "DejaVu Sans Mono", "FreeMono"),
    "cursive": ("Comic Sans MS", "Comic Neue", "Apple Chancery", "URW Chancery L", "Z003"),
    "fantasy": ("Impact", "Anton", "Papyrus"),
}


def _usvg():
    name = "usvg.exe" if os.name == "nt" else "usvg"
    folder = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise ValueError("the verified SVG reader is missing. Prepare this tool again")
    return path


def _flatten(path, out, *options):
    """Run usvg and return its complaints about fonts."""
    run = subprocess.run([_usvg(), "--indent", "none", *options, path, out],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode:
        raise ValueError(f"cannot read this SVG: {(run.stderr or run.stdout).strip()[-300:]}")
    return [re.sub(r"^.*?\): ", "", line).rstrip(".") for line in run.stderr.splitlines() if "usvg::text" in line]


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


def utf8(data):
    """The SVG in UTF-8, because usvg reads nothing else. PowerShell saves UTF-16."""
    try:
        return data.decode("utf-16").encode() if data[:2] in (b"\xff\xfe", b"\xfe\xff") else data
    except UnicodeError:
        return data             # damaged, and usvg says so


def simplify(path, folder):
    """The same picture as plain paths. Lettering whose font is missing is refused.

    Without the font, usvg leaves the lettering out, or draws it in Times New Roman where that is installed. The
    second run takes that stand-in away, so both cases are noticed. A drawing that itself allows any serif or
    sans-serif font gets one.
    """
    source, out, trial = (os.path.join(folder, name) for name in ("source.svg", "plain.svg", "trial.svg"))
    links = "--resources-dir", os.path.dirname(os.path.abspath(path))       # for pictures next to the drawing
    with open(path, "rb") as f:
        data = utf8(f.read())
    try:
        with open(source, "wb") as f:
            f.write(data)
        lost, kinds = _flatten(source, out, *links), {}
        if lost:
            kinds = _any_of_a_kind(source, out)
            lost = _flatten(source, out, *links, *sum(kinds.items(), ()))
        if _can_have_text(data) and not lost:
            lost = [line for line in _flatten(source, trial, *links, *sum({**kinds, "--serif-family": "no stand-in"}.items(), ()))
                    if not re.search(r"[' ](serif|sans-serif|cursive|fantasy|monospace)\b", line)]
        if lost:
            raise ValueError(f"some lettering has no font on this computer ({lost[0]}). "
                             "Convert the text to outlines in the design app, or install the font")
        return ET.parse(out).getroot()
    finally:
        for name in (source, out, trial):
            if os.path.exists(name):
                os.remove(name)


def _matrix(element):
    text = element.get("transform")
    if not text:
        return IDENTITY
    a, b, c, d, e, f = (float(n) for n in re.findall(r"[-+.\deE]+", text[text.index("("):]))
    return np.array([[a, c, e], [b, d, f]])


def _times(outer, inner):
    return np.hstack([outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2:] + outer[:, 2:]])


def _place(points, matrix):
    return np.asarray(points, dtype=float) @ matrix[:, :2].T + matrix[:, 2]


def _reference(element, name):
    match = re.match(r"url\(#(.+?)\)", element.get(name) or "")
    return match and match[1]


def _curve(points, tolerance):
    """Points along a quadratic or cubic curve, without its start. The count follows from the largest bend."""
    points = np.asarray(points)
    degree = len(points) - 1
    bend = np.linalg.norm(points[2:] - 2 * points[1:-1] + points[:-2], axis=1).max()
    count = min(max(math.ceil(math.sqrt(degree * (degree - 1) * bend / 8 / tolerance)), 1), 2000)
    t = np.linspace(0, 1, count + 1)[1:, None]
    if degree == 2:
        return (1 - t) ** 2 * points[0] + 2 * t * (1 - t) * points[1] + t ** 2 * points[2]
    return ((1 - t) ** 3 * points[0] + 3 * t * (1 - t) ** 2 * points[1]
            + 3 * t ** 2 * (1 - t) * points[2] + t ** 3 * points[3])


def _commands(data):
    """usvg writes absolute M, L, Q, C and Z only."""
    for letter, numbers in re.findall(r"([MLQCZ])([^MLQCZ]*)", data):
        yield letter, np.array([float(n) for n in numbers.split()]).reshape(-1, 2)


def _contours(commands, matrix, tolerance):
    contours, line = [], []
    for letter, points in commands:
        points = _place(points, matrix)
        if letter == "M":
            line = [points[0]]
            contours.append(line)
        elif letter == "L":
            line.append(points[0])
        elif letter == "Z":
            line = [line[0]]                # a path may go on from where the last shape closed
            contours.append(line)
        else:
            line.extend(_curve([line[-1], *points], tolerance))
    return [np.array(c) for c in contours if len(c) > 2]


def _stroke(element, matrix, tolerance):
    """The outline of a stroke. It is drawn before the transform, which may stretch it."""
    width = float(element.get("stroke-width", 1))
    zoom = math.sqrt(abs(np.linalg.det(matrix[:, :2])))
    if width <= 0 or zoom == 0:
        return CrossSection()
    grow = zoom / tolerance                 # Skia rounds to about a quarter of a unit, so make units small
    path = pathops.Path()
    draw = {"M": path.moveTo, "L": path.lineTo, "Q": path.quadTo, "C": path.cubicTo}
    for letter, points in _commands(element.get("d", "")):
        if letter == "Z":
            path.close()
        else:
            draw[letter](*(points * grow).ravel())
    dashes = [float(n) * grow for n in re.split(r"[\s,]+", element.get("stroke-dasharray", "").strip()) if n]
    path.stroke(width * grow, CAPS[element.get("stroke-linecap", "butt")],
                JOINS.get(element.get("stroke-linejoin", "miter"), pathops.LineJoin.MITER_JOIN),
                float(element.get("stroke-miterlimit", 4)), dashes or None,
                float(element.get("stroke-dashoffset", 0)) * grow)
    path.convertConicsToQuads(0.25)
    names = {pathops.PathVerb.MOVE: "M", pathops.PathVerb.LINE: "L", pathops.PathVerb.QUAD: "Q",
             pathops.PathVerb.CUBIC: "C", pathops.PathVerb.CLOSE: "Z"}
    outline = [(names[verb], np.array(points, dtype=float).reshape(-1, 2) / grow) for verb, points in path]
    contours = _contours(outline, matrix, tolerance)
    return CrossSection.non_zero(contours) if contours else CrossSection()


def join(shapes):
    shapes = [s for s in shapes if not s.is_empty()]
    return CrossSection.batch_boolean(shapes, OpType.Add) if shapes else CrossSection()


def _apart(a, b):
    p, q = a.bounds(), b.bounds()
    return p[2] <= q[0] or q[2] <= p[0] or p[3] <= q[1] or q[3] <= p[1]


def rgb(text):
    return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))


class Reader:
    def __init__(self, root, tolerance):
        self.tolerance = tolerance
        self.named = {e.get("id"): e for e in root.iter() if e.get("id")}
        self.notes = []
        width, height = float(root.get("width")), float(root.get("height"))
        self.canvas = CrossSection([[[0, 0], [width, 0], [width, height], [0, height]]])
        self.shapes = []
        self._walk(root, IDENTITY, 1.0, self.canvas, self.shapes)

    def _note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def _paint(self, element, name):
        """The one colour and opacity that stand for a paint."""
        own = float(element.get(f"{name}-opacity", 1))
        text = element.get(name, "none")
        if text == "none":
            return None, 0.0
        if text.startswith("#"):
            return rgb(text), own
        source = self.named.get(_reference(element, name))
        if source is None:
            return None, 0.0
        while source.get(XLINK) and source.find(f"{SVG}stop") is None and source.get(XLINK)[1:] in self.named:
            source = self.named[source.get(XLINK)[1:]]
        if source.tag == f"{SVG}pattern":
            self._note("A pattern fill became one plain colour")
            solid = next((e for e in source.iter(f"{SVG}path") if e.get("fill", "").startswith("#")), None)
            return (rgb(solid.get("fill")) if solid is not None else (128, 128, 128)), own
        stops = [(float(s.get("offset", 0)), *rgb(s.get("stop-color", "#000000")), float(s.get("stop-opacity", 1)))
                 for s in source.iter(f"{SVG}stop")]
        if not stops:
            return None, 0.0
        self._note("A gradient became its average colour")
        stops = np.array([(0.0, *stops[0][1:]), *stops, (1.0, *stops[-1][1:])])
        share = np.diff(stops[:, 0])
        mean = ((stops[1:, 1:] + stops[:-1, 1:]) / 2 * share[:, None]).sum(axis=0) / max(share.sum(), 1e-9)
        return tuple(int(round(c)) for c in mean[:3]), own * float(mean[3])

    def _fill(self, element, matrix, rule="fill-rule"):
        contours = _contours(_commands(element.get("d", "")), matrix, self.tolerance)
        if not contours:
            return CrossSection()
        read = CrossSection.even_odd if element.get(rule) == "evenodd" else CrossSection.non_zero
        return read(contours)

    def _clip(self, name, matrix):
        """The area a clip path leaves visible."""
        clip = self.named.get(name)
        if clip is None:
            return CrossSection()
        matrix = _times(matrix, _matrix(clip))
        parts = []

        def collect(parent, matrix):
            for child in parent:
                inner = _times(matrix, _matrix(child))
                if child.tag == f"{SVG}path" and child.get("visibility") not in ("hidden", "collapse"):
                    part = self._fill(child, inner, "clip-rule")
                elif child.tag == f"{SVG}g":
                    before = len(parts)
                    collect(child, inner)
                    part = join(parts[before:])
                    del parts[before:]
                else:
                    continue
                if _reference(child, "clip-path"):
                    part ^= self._clip(_reference(child, "clip-path"), inner)
                parts.append(part)

        collect(clip, matrix)
        area = join(parts)
        if _reference(clip, "clip-path"):
            area ^= self._clip(_reference(clip, "clip-path"), matrix)
        return area

    def _mask(self, name, matrix):
        """The area a mask leaves at least half visible."""
        mask = self.named.get(name)
        if mask is None:
            return CrossSection()
        x, y, w, h = (float(mask.get(k)) for k in ("x", "y", "width", "height"))
        frame = CrossSection.non_zero([_place([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], matrix)])
        inside = []
        self._walk(mask, matrix, 1.0, frame, inside)
        area, by_alpha = CrossSection(), mask.get("mask-type") == "alpha"
        for shape, color, alpha in inside:
            light = 1.0 if by_alpha else (0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]) / 255
            if light * alpha >= 0.5:
                area += shape
            elif alpha >= 0.5:
                area -= shape
        if _reference(mask, "mask"):
            area ^= self._mask(_reference(mask, "mask"), matrix)
        return area

    def _walk(self, parent, matrix, opacity, visible, shapes):
        for child in parent:
            if child.tag == f"{SVG}image":
                self._note("A photo inside the SVG was left out: trace it to shapes first")
            if child.tag not in (f"{SVG}g", f"{SVG}path"):
                continue
            inner = _times(matrix, _matrix(child))
            area, seen = visible, opacity * float(child.get("opacity", 1))
            if _reference(child, "clip-path"):
                area ^= self._clip(_reference(child, "clip-path"), inner)
            if _reference(child, "mask"):
                area ^= self._mask(_reference(child, "mask"), inner)
            if child.get("filter"):
                self._note("Shadows, blurs and other filter effects were left out")
            if area.is_empty() or seen <= 0:
                continue
            if child.tag == f"{SVG}g":
                self._walk(child, inner, seen, area, shapes)
                continue
            if child.get("visibility") in ("hidden", "collapse"):
                continue
            order = ("stroke", "fill") if child.get("paint-order", "").startswith("stroke") else ("fill", "stroke")
            for name in order:
                color, alpha = self._paint(child, name)
                if color is None or alpha * seen <= 0:
                    continue
                shape = (self._fill(child, inner) if name == "fill" else _stroke(child, inner, self.tolerance)) ^ area
                if not shape.is_empty():
                    shapes.append((shape, color, alpha * seen))
                if len(shapes) > MOST_SHAPES:
                    raise ValueError(f"this SVG has more than {MOST_SHAPES} shapes. Simplify it first")


def _solid(shape, tolerance):
    """True when a shape is more than the sliver left where two edges meet."""
    return not shape.offset(-tolerance, JoinType.Miter).is_empty()


def _stack(shapes, tolerance):
    """Paint the shapes in order. Returns [area, colour, layer] entries that never overlap.

    A shape goes one layer above the highest one it covers, so two letters side by side on one plate are equally
    high. A mostly see-through shape, such as a highlight, only tints what is under it.
    """
    areas = []
    for shape, color, alpha in shapes:
        under = []
        for entry in areas:
            if not _apart(shape, entry[0]):
                shared = shape ^ entry[0]
                if _solid(shared, tolerance):
                    under.append((entry, shared))
        tint = alpha < 0.5
        layer = max([entry[2] + (entry[1] != color) for entry, _ in under], default=0)
        fresh = [[shared, tuple(round(alpha * c + (1 - alpha) * b) for c, b in zip(color, entry[1])),
                  entry[2] if tint else layer] for entry, shared in under]
        if not tint:
            rest = shape - join([entry[0] for entry, _ in under])
            if _solid(rest, tolerance):
                fresh.append([rest, color, layer])
        for entry, _ in under:
            entry[0] -= shape
        areas = [entry for entry in areas if not entry[0].is_empty()]
        merged = {}
        for area, tone, level in fresh:
            merged.setdefault((tone, level), []).append(area)
        areas += [[join(parts), tone, level] for (tone, level), parts in merged.items()]
    merged = {}
    for area, tone, level in areas:
        merged.setdefault((tone, level), []).append(area)
    return [[join(parts), tone, level] for (tone, level), parts in merged.items()]


def read(path, folder, background="keep"):
    """[(area, colour, layer)], the finest detail in SVG units, and notes about what could not be kept."""
    root = simplify(path, folder)
    tolerance = max(float(root.get("width")), float(root.get("height"))) / FINENESS
    while True:
        reader = Reader(root, tolerance)
        shapes = reader.shapes
        if background == "remove" and shapes and shapes[0][0].area() >= 0.98 * reader.canvas.area():
            shapes = shapes[1:]
        if not shapes:
            break
        boxes = np.array([shape.bounds() for shape, _, _ in shapes])
        wanted = float((boxes[:, 2:].max(axis=0) - boxes[:, :2].min(axis=0)).max()) / FINENESS
        if tolerance <= wanted * 1.5:
            break
        tolerance = wanted                  # small artwork on a large page: read the curves again, finer
    areas = _stack(shapes, tolerance) if shapes else []
    if not areas:
        raise ValueError("found no solid shapes in this SVG" + "".join(f". {note}" for note in reader.notes))
    return areas, tolerance, reader.notes
