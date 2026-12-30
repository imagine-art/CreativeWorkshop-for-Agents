"""Turns the words of an SVG into outlines, so that a drawing looks the same everywhere and needs no font."""
import io
import re
import unicodedata
import xml.etree.ElementTree as ET

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

SVG = "{http://www.w3.org/2000/svg}"
SPACE = "{http://www.w3.org/XML/1998/namespace}space"
FONT_STYLES = ("font-", "text-anchor", "text-decoration", "text-rendering", "letter-spacing")
WORDS_ONLY = {"x", "y", "dx", "dy", "font-size", "font-family", "font-weight", "font-style", "text-anchor", "textLength", "lengthAdjust", SPACE}
ET.register_namespace("", SVG[1:-1])
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


class MissingLetter(Exception):
    pass


class Face:
    def __init__(self, data):
        font = TTFont(io.BytesIO(data), lazy=False)
        if font.flavor:                             # a web font: unpack it for the shaper
            font.flavor, plain = None, io.BytesIO()
            font.save(plain)
            data = plain.getvalue()
        self.letters, self.glyphs, self.order = font.getBestCmap() or {}, font.getGlyphSet(), font.getGlyphOrder()
        self.units = font["head"].unitsPerEm
        self.font = hb.Font(hb.Face(data))

    def shape(self, text):
        """[(glyph name, x, y)] and the width, in font units."""
        text = unicodedata.normalize("NFC", text)
        for letter in text:
            if ord(letter) not in self.letters and unicodedata.category(letter) not in ("Cf", "Cc", "Zs"):
                raise MissingLetter(letter)
        placed, at = [], 0
        for part, leftwards in in_visual_order(text):
            buffer = hb.Buffer()
            buffer.add_str(part)
            buffer.guess_segment_properties()
            buffer.direction = "rtl" if leftwards else "ltr"
            hb.shape(self.font, buffer)
            for info, position in zip(buffer.glyph_infos, buffer.glyph_positions):
                if info.codepoint:                  # glyph 0 is the empty box, here for a space the font does not have
                    placed.append((self.order[info.codepoint], at + position.x_offset, position.y_offset))
                at += position.x_advance if info.codepoint else self.units // 4
        return placed, at


def in_visual_order(text):
    """[(part, runs to the left)] from left to right, for words, numbers and right-to-left scripts in one line."""
    kinds = [unicodedata.bidirectional(letter) for letter in text]
    strong = [{"L": "L", "R": "R", "AL": "R"}.get(kind) for kind in kinds]
    base = next((side for side in strong if side), "L")
    sides, last = [], base
    for i, kind in enumerate(kinds):
        last = strong[i] or last
        if kind in ("EN", "AN"):
            sides.append("number" if last == "R" else "L")
        elif kind == "NSM" and sides:
            sides.append(sides[-1])                 # an accent stays with its letter
        elif (kind == "CS" or kind == "ES" and "AL" not in kinds[:i]) and sides and sides[-1] == "number" and kinds[i + 1:i + 2] in (["EN"], ["AN"]):
            sides.append("number")                  # the comma in 1,200
        else:
            sides.append(strong[i])
    for i, side in enumerate(sides):                # spaces and signs go with the words around them
        if side is None:
            before = "R" if i and sides[i - 1] == "number" else sides[i - 1] if i else base
            after = next((later for later in sides[i + 1:] if later), base)
            sides[i] = before if before == ("R" if after == "number" else after) else base
    levels = [{"L": 0 if base == "L" else 2, "R": 1, "number": 2}[side] for side in sides]
    parts = []
    for letter, level in zip(text, levels):
        if parts and parts[-1][1] == level:
            parts[-1][0] += letter
        else:
            parts.append([letter, level])
    for depth in (2, 1):
        i = 0
        while i < len(parts):
            end = i
            while end < len(parts) and parts[end][1] >= depth:
                end += 1
            parts[i:end] = parts[i:end][::-1]
            i = max(end, i + 1)
    return [(part, level == 1) for part, level in parts]


def _style(element):
    pairs = (item.split(":", 1) for item in (element.get("style") or "").split(";") if ":" in item)
    style = {name.strip(): value.strip() for name, value in pairs}
    for name in ("font-size", "font-family", "text-anchor", "text-decoration"):
        if element.get(name):
            style.setdefault(name, element.get(name))
    return style


def _number(value, default=0.0, size=16.0):
    found = re.match(r"\s*(-?[\d.]+)(em)?", value or "")
    return float(found[1]) * (size if found[2] else 1) if found else default


def _plain(element):
    """What stays of an element once its words are shapes: colour, class, place."""
    kept = {name: value for name, value in element.attrib.items() if name not in WORDS_ONLY and name != "style"}
    style = ";".join(f"{name}:{value}" for name, value in _style(element).items() if not name.startswith(FONT_STYLES))
    return {**kept, "style": style} if style else kept


def _draw(element, choose):
    """One <text> as a group of paths."""
    keep_spaces = element.get(SPACE) == "preserve"
    lines, words = [], []

    def add(text, owner, style):
        text = re.sub(r"[ \t\r\n]" if keep_spaces else r"[ \t\r\n]+", " ", text or "")
        if text:
            lines[-1]["pieces"].append((text, owner, style))
            words.append(text)

    def visit(node, inherited, classes):
        style = {**inherited, **_style(node)}
        classes = classes + (node.get("class") or "").split()
        style["classes"], size = classes, _number(style.get("font-size"), 16)
        if node.get("x") is not None or node.get("y") is not None or not lines:
            last = lines[-1] if lines else {"x": 0.0, "y": 0.0}
            lines.append({"x": _number(node.get("x"), last["x"], size), "y": _number(node.get("y"), last["y"], size), "pieces": [],
                          "length": _number(node.get("textLength")), "anchor": style.get("text-anchor", "start")})
        lines[-1]["y"] += _number(node.get("dy"), size=size)
        add(node.text, node, style)
        for child in node:
            visit(child, style, classes)
            add(child.tail, node, style)

    visit(element, {}, [])
    group = ET.Element(SVG + "g", _plain(element))
    if "".join(words).strip():
        group.set("role", "img")
        group.set("aria-label", " ".join("".join(words).split()))
    for line in lines:
        pieces = line["pieces"]
        if not keep_spaces and pieces:
            pieces[0] = (pieces[0][0].lstrip(" "), *pieces[0][1:])
            pieces[-1] = (pieces[-1][0].rstrip(" "), *pieces[-1][1:])
        shaped = []
        for text, owner, style in pieces:
            face, size = choose(style), _number(style.get("font-size"), 16)
            placed, width = face.shape(text)
            shaped.append((placed, width * size / face.units, face, size, owner, style))
        total = sum(piece[1] for piece in shaped)
        stretch = line["length"] / total if line["length"] and total else 1
        at = line["x"] - total * stretch * {"middle": 0.5, "end": 1}.get(line["anchor"], 0)
        for placed, width, face, size, owner, style in shaped:
            scale = size / face.units
            pen = SVGPathPen(face.glyphs, ntos=lambda n: f"{n:.2f}".rstrip("0").rstrip("."))
            for name, x, y in placed:
                face.glyphs[name].draw(TransformPen(pen, (scale * stretch, 0, 0, -scale, at + x * scale * stretch, line["y"] - y * scale)))
            drawn = pen.getCommands()
            for kind, up in (("underline", -0.1), ("line-through", 0.27)):
                if kind in style.get("text-decoration", "") and width:
                    top, right = line["y"] - up * size, at + width * stretch
                    drawn += f"M{at:.2f},{top:.2f}H{right:.2f}V{top + size * 0.06:.2f}H{at:.2f}Z"
            if drawn:
                ET.SubElement(group, SVG + "path", {**(_plain(owner) if owner is not element else {}), "d": drawn})
            at += width * stretch
    return group


def outline(root, choose):
    """Replaces every <text>. choose(style) gives the Face; style has the CSS values and "classes"."""
    for parent in list(root.iter()):
        for i, child in enumerate(list(parent)):
            if child.tag == SVG + "text":
                shape = _draw(child, choose)
                shape.tail = child.tail
                parent[i] = shape
