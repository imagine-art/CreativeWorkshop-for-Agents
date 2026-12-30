"""Lay out logical runs in visual order and paint once at the reference frame."""
import os
import sys
import unicodedata
from itertools import groupby
from pathlib import Path

import numpy as np
import uharfbuzz as hb
from bidi import algorithm as bidi

DEFAULTS = ("NotoSans.ttf", "Vazirmatn.ttf", "NotoSansDevanagari.ttf")


def fonts(path=None):
    root = Path(os.environ.get("CW_FILES_DIR") or Path(sys.prefix) / "files")
    result = {}
    for file in [Path(path)] if path else [root / name for name in DEFAULTS]:
        face = hb.Face(file.read_bytes())
        if not face.glyph_count:
            raise ValueError("Unreadable font. Choose an outline TTF or OTF.")
        font = hb.Font(face)
        font.set_variations({"wght": 750})
        result[file.name] = font
    return result


def directions(line):
    state = bidi.get_empty_storage()
    state["base_level"] = bidi.get_base_level(line)
    state["base_dir"] = ("L", "R")[state["base_level"]]
    bidi.get_embedding_levels(line, state)
    for i, char in enumerate(state["chars"]):
        char["index"] = i
        # Keep shaping controls in their logical run through the bidi pass.
        if char["type"] == "BN":
            char["type"] = "NSM"
    bidi.explicit_embed_and_overrides(state)
    bidi.resolve_weak_types(state)
    bidi.resolve_neutral_types(state, False)
    bidi.resolve_implicit_levels(state, False)
    bidi.reorder_resolved_levels(state, False)
    for level, items in groupby(state["chars"], lambda c: c["level"]):
        yield level % 2, "".join(c["ch"] for c in sorted(items, key=lambda c: c["index"]))


def script_of(char):
    buf = hb.Buffer()
    buf.add_str(char)
    buf.guess_segment_properties()
    return buf.script


def runs(line, faces):
    for rtl, part in directions(line):
        scripts = [script_of(c) for c in part]
        script = next(filter(None, scripts), "Zyyy")
        chosen = []
        previous = None
        for char, tag in zip(part, scripts):
            script = tag or script
            candidates = [name for name, font in faces.items() if font.get_nominal_glyph(ord(char))]
            if script == "Deva" and DEFAULTS[2] in candidates:
                candidates = [DEFAULTS[2]]
            if unicodedata.category(char) == "Cf":
                candidates = list(faces)
            name = previous if previous in candidates and not tag else candidates[0]
            chosen.append((script, name, char))
            previous = name
        groups = [(key, "".join(v[2] for v in group)) for key, group in groupby(chosen, lambda v: v[:2])]
        for (script, name), text in reversed(groups) if rtl else groups:
            buf = hb.Buffer()
            buf.add_str(text)
            buf.direction = "rtl" if rtl else "ltr"
            buf.script = script
            buf.language = "und"
            hb.shape(faces[name], buf)
            yield name, buf


def layout(text, faces):
    if not text.strip():
        raise ValueError("Empty title. Enter visible text.")
    missing = [c for c in dict.fromkeys(text) if c not in "\r\n" and unicodedata.category(c) != "Cf"
               and not any(f.get_nominal_glyph(ord(c)) for f in faces.values())]
    if missing:
        detail = ", ".join(f"{c} (U+{ord(c):04X})" for c in missing)
        raise ValueError(f"Missing characters: {detail}. Supply a font containing them.")
    lines, used = [], []
    for line in text.splitlines():
        pen = 0
        glyphs = []
        for name, buf in runs(line, faces):
            font = faces[name]
            unit = 1 / font.face.upem
            for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
                gid = info.codepoint
                box = font.get_glyph_extents(gid)
                if not gid:
                    raise ValueError(f"Missing glyph at {line!r}. Choose another font.")
                if box and box.width and box.height:
                    x, y = pen + unit * pos.x_offset, -unit * pos.y_offset
                    left, top = x + box.x_bearing * unit, y - box.y_bearing * unit
                    glyphs.append((font, gid, x, y, left, top, left + box.width * unit, top - box.height * unit))
                    used.append(name)
                pen += unit * pos.x_advance
        lines.append(glyphs)
    if not used:
        raise ValueError("Empty title. Enter visible text.")
    return lines, list(dict.fromkeys(used))


def render(text, path, size, position, dimensions):
    lines, used = layout(text, fonts(path))
    width, height = dimensions
    ink = [g for line in lines for g in line]
    top, bottom = min(g[5] for g in ink), max(g[7] for g in ink)
    letter = bottom - top
    spans = [(min((g[4] for g in line), default=0), max((g[6] for g in line), default=0)) for line in lines]
    aspect = max(b - a for a, b in spans) / letter
    rows = 1 + 1.2 * (len(lines) - 1)
    limit = min(width / height / aspect, 1 / rows) * 100
    if size > limit:
        raise ValueError(f"Title too large. Largest size that fits is {int(limit * 100) / 100:g}%.")
    pixels = height * size / 100
    scale = pixels / letter

    def anchor(room, first, last):
        margin = min(room / 2, height * 0.04)
        return margin if first in position else room - margin if last in position else room / 2

    origin = anchor(width - aspect * pixels, "left", "right")
    baseline = anchor(height - rows * pixels, "top", "bottom") - top * scale
    draw = hb.RasterDraw()
    for line, (a, b) in zip(lines, spans):
        start = origin + (aspect * pixels - (a + b) * scale) / 2
        for font, gid, x, y, *_ in line:
            s = scale / font.face.upem
            draw.transform = (s, 0, 0, -s, start + x * scale, baseline + y * scale)
            if not draw.draw_glyph_or_fail(font, gid):
                raise ValueError("Cannot draw this glyph. Choose an outline font.")
        baseline += 1.2 * pixels
    draw.extents = hb.RasterExtents(0, 0, width, height, 0)
    image = draw.render()
    mask = np.frombuffer(image.buffer, np.uint8).reshape(height, image.extents.stride)[:, :width]
    return mask.astype(np.float32) / 255, used
