"""Draw a box as one flat piece of paper, with its picture, to print, cut out, fold and glue."""
import os
import re
import shutil
import tempfile

import typst

from flipbook import EDGE
from photo_calendar import PAPERS, _quoted

BLEED = 1.5         # millimetres that colour and picture go past a line, so that a cut beside it shows no white
PLAY = 0.5          # millimetres that a flap is narrower than the hole it closes


def _tab(size):
    return max(6.0, min(14.0, size * 0.5))


def carton(width, depth, height, thick):
    """One piece: a strip to glue, back, side, front, side. Lid and bottom hang on the back.

    Everything here is in millimetres from the top left corner: the cut line, the fold lines and the faces.
    """
    wide, deep, high = width + thick, depth + thick, height + 2 * thick
    glue, tuck = _tab(deep), min(height - thick, max(8.0, min(15.0, deep * 0.6)))
    # Both side flaps lie under the lid, so neither may reach the middle.
    dust = min(deep * 0.75, width / 2 - PLAY)
    walls, x = [], glue
    for name, size in (("back", wide), ("side", deep), ("front", wide), ("other side", deep - thick)):
        walls.append((name, x, size))
        x += size
    top = deep + tuck
    bottom = top + high
    upper, lower, folds = [], [], []
    for name, left, size in walls:
        right = left + size
        if name == "back":
            a, b, cut = left + PLAY, right - PLAY, min(tuck, wide / 4) * 0.5
            reach = [(left, 0), (a, 0), (a, deep + tuck - cut), (a + cut, deep + tuck), (b - cut, deep + tuck), (b, deep + tuck - cut), (b, 0), (right, 0)]
            folds += [(a, top - deep, b, top - deep), (a, bottom + deep, b, bottom + deep), (a, top, b, top), (a, bottom, b, bottom)]
        elif name == "front":
            reach = [(left, 0), (right, 0)]
        else:
            slant = min(5.0, size * 0.15)
            reach = [(left, 0), (left + PLAY, 0), (left + slant, dust), (right - slant, dust), (right - PLAY, 0), (right, 0)]
            folds += [(left + PLAY, top, right - PLAY, top), (left + PLAY, bottom, right - PLAY, bottom)]
        upper += [(px, top - py) for px, py in reach]
        lower += [(px, bottom + py) for px, py in reach]
        folds.append((left, top, left, bottom))
    slant = min(glue * 0.6, high / 4)
    line = upper + lower[::-1] + [(0, bottom - slant), (0, top + slant)]
    faces = {name: (left, top, size, high) for name, left, size in walls}
    return {"cut": _tidy(line), "folds": folds, "faces": faces, "size": (x, 2 * top + high),
            "glue": [[(0, top + slant), (glue - BLEED, top), (glue - BLEED, bottom), (0, bottom - slant)]]}


def tray(width, depth, height, thick):
    """A flat box: the bottom, four walls around it, and a tab to glue at each end of the front and back walls."""
    wide, deep, high = width + thick, depth + thick, height + thick / 2
    tab = min(_tab(high), deep / 2 - PLAY)
    slant = min(tab * 0.5, high / 4)
    left, top = high, high
    right, bottom = left + wide, top + deep
    line = [(left, 0), (right, 0), (right + tab, slant), (right + tab, top - slant), (right, top),
            (right + high, top), (right + high, bottom), (right, bottom),
            (right + tab, bottom + slant), (right + tab, bottom + high - slant), (right, bottom + high),
            (left, bottom + high), (left - tab, bottom + high - slant), (left - tab, bottom + slant), (left, bottom),
            (0, bottom), (0, top), (left, top), (left - tab, top - slant), (left - tab, slant)]
    folds = [(left, top, right, top), (left, bottom, right, bottom), (left, 0, left, bottom + high), (right, 0, right, bottom + high)]
    glue = []
    for side, x in ((-1, left), (1, right)):
        for y in (0, bottom):
            glue.append([(x + side * BLEED, y), (x + side * tab, y + slant), (x + side * tab, y + high - slant), (x + side * BLEED, y + high)])
    faces = {"top": (left, top, wide, deep), "across": (0, top, wide + 2 * high, deep), "along": (left, 0, wide, deep + 2 * high)}
    return {"cut": _tidy(line), "folds": folds, "faces": faces, "size": (wide + 2 * high, deep + 2 * high), "glue": glue}


def _tidy(line):
    """The same outline without points that are named twice in a row."""
    return [point for n, point in enumerate(line) if point != line[n - 1]]


def _pictures(net, style, where):
    """[(visible part, whole picture)] as left, top, width and height."""
    faces = net["faces"]
    if style == "lid":
        if where == "front":
            return [(faces["top"], faces["top"])]
        whole = _grown((0, 0, *net["size"]), BLEED, BLEED)
        return [(_grown(faces["across"], BLEED, 0), whole), (_grown(faces["along"], 0, BLEED), whole)]
    if where == "front":
        return [(_grown(faces[name], 0, BLEED),) * 2 for name in ("front", "back")]
    left, top, _, high = faces["back"]
    around = net["size"][0] - left
    band = _grown((left, top, around, high), 0, BLEED)
    # The middle of the picture is the middle of the front, so its two ends meet at the middle of the back.
    middle = faces["front"][0] + faces["front"][2] / 2
    start = middle - around / 2
    # The strip that goes under the last side carries on with the picture for a moment, in case the fold is not exact.
    band = (band[0] - BLEED, band[1], band[2] + 2 * BLEED, band[3])
    return [(band, (start + turn * around, band[1], around, band[3])) for turn in (-1, 0)]


def _grown(area, x, y):
    return area[0] - x, area[1] - y, area[2] + 2 * x, area[3] + 2 * y


def _sheet(net, papers):
    """The first paper that holds the net, as the name and the size the way it is turned."""
    for name in papers:
        for size in (PAPERS[name], PAPERS[name][::-1]):
            if all(need <= has - 2 * EDGE + 1e-6 for need, has in zip(net["size"], size)):
                return name, size
    return None


def _page(net, page, picture, style, s):
    dx, dy = ((has - need) / 2 for has, need in zip(page, net["size"]))
    parts = [f"#set page(width: {page[0]}mm, height: {page[1]}mm, margin: 0mm)"]

    def shape(points, look):
        return "#place(polygon(" + look + ", " + ", ".join(f"({x + dx:.3f}mm, {y + dy:.3f}mm)" for x, y in points) + "))"

    color = f"rgb({_quoted(s['color'])})"
    if s["color"].lower() != "#ffffff":
        parts.append(shape(net["cut"], f'fill: {color}, stroke: (paint: {color}, thickness: {2 * BLEED}mm, join: "round")'))
    if picture:
        fit = {"fill": "cover", "whole": "contain"}[s["fit"]]
        for (x, y, w, h), (px, py, pw, ph) in _pictures(net, style, s["picture"]):
            if fit == "contain":            # some air, so that no logo touches a fold
                air = min(pw, ph) * 0.08
                px, py, pw, ph = _grown((px, py, pw, ph), -air, -air)
            parts.append(f"#place(dx: {x + dx:.3f}mm, dy: {y + dy:.3f}mm, box(width: {w:.3f}mm, height: {h:.3f}mm, clip: true, "
                         f"place(dx: {px - x:.3f}mm, dy: {py - y:.3f}mm, image({_quoted(picture)}, width: {pw:.3f}mm, height: {ph:.3f}mm, fit: {_quoted(fit)}))))")
    parts += [shape(points, "fill: white, stroke: none") for points in net["glue"]]      # glue holds better on bare paper
    for x1, y1, x2, y2 in net["folds"]:
        for stroke in ("0.4pt + white", '(paint: luma(110), thickness: 0.4pt, dash: "dashed")'):
            parts.append(f"#place(line(start: ({x1 + dx:.3f}mm, {y1 + dy:.3f}mm), end: ({x2 + dx:.3f}mm, {y2 + dy:.3f}mm), stroke: {stroke}))")
    parts.append(shape(net["cut"], "fill: none, stroke: 0.5pt + black"))
    return "\n".join(parts)


def write(image, s, out_dir, undated):
    style, thick = str(s.get("style", "carton")), float(s.get("thickness", 0.3))
    width, depth, height = float(s.get("width", 60)), float(s.get("depth", 35)), float(s.get("height", 90))
    look = {"color": str(s.get("color", "#ffffff")), "picture": str(s.get("picture", "wrap")), "fit": str(s.get("picture_fit", "fill"))}
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", look["color"]):
        raise ValueError("color must be written as six digits, such as #f4d9c6")
    with open(image, "rb") as f:
        head = f.read(12)
    kind = "jpg" if head[:2] == b"\xff\xd8" else "png" if head[:4] == b"\x89PNG" else None
    if kind is None:
        raise ValueError("the picture is not a JPEG or PNG. Convert it with image.format.convert first")
    if style == "lid":
        # The lid goes over walls that are two layers thick at the corners, and slides.
        over = 4 * thick + 2 * PLAY
        nets = [(tray(width + over, depth + over, min(height, max(12.0, height * 0.4)), thick), "picture." + kind),
                (tray(width, depth, height, thick), None)]
    else:
        nets = [(carton(width, depth, height, thick), "picture." + kind)]
    paper = str(s.get("paper", "auto"))
    papers = ("a4", "a3") if paper == "auto" else (paper,)
    sheets = [_sheet(net, papers) for net, _ in nets]
    for (net, _), sheet in zip(nets, sheets):
        if sheet is None:
            need = " by ".join(str(int(-(-size // 1)) + 2 * EDGE) for size in net["size"])
            raise ValueError(f"this box needs a sheet of {need} mm, and {papers[-1].upper()} is smaller. Choose a smaller box or larger paper")
    if len({name for name, _ in sheets}) > 1:       # both parts on the same paper
        sheets = [_sheet(net, ("a3",)) for net, _ in nets]
    out = os.path.join(out_dir, "paper-box.pdf")
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        shutil.copyfile(image, os.path.join(folder, "picture." + kind))
        source = os.path.join(folder, "box.typ")
        with open(source, "w", encoding="utf-8", newline="\n") as f:
            f.write(undated + "\n#pagebreak()\n".join(_page(net, page, picture, style, look) for (net, picture), (_, page) in zip(nets, sheets)) + "\n")
        made = typst.compile(source)
    with open(out, "wb") as f:
        f.write(made)
    return {"document": {"path": out, "format": "pdf", "props": {
        "pages": len(nets), "paper": sheets[0][0], "inside_mm": [width, depth, height],
        "flat_mm": [[round(side, 1) for side in net["size"]] for net, _ in nets], "bytes": len(made)}}}
