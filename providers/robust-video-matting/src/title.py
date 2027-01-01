"""Lay out logical runs in visual order and paint once at the reference frame."""
import os
import sys
import unicodedata
from itertools import groupby
from pathlib import Path

import numpy as np
import uharfbuzz as hb
from bidi import algorithm as bidi
from bidi.mirror import MIRRORED

DEFAULTS = ("NotoSans.ttf", "Vazirmatn.ttf", "NotoSansDevanagari.ttf")
# Each opening bracket and the bracket that closes it, as in Unicode's BidiBrackets.txt (15.0). The partner is always
# the bracket's mirror, so python-bidi's mirror table has them, apart from four pairs that Unicode 14 added.
CLOSING = {a: b for a, b in MIRRORED.items() if unicodedata.category(a) == "Ps"}
CLOSING.update((chr(a), chr(a + 1)) for a in (0x2E55, 0x2E57, 0x2E59, 0x2E5B))
EQUIVALENT = {"\u232a": "\u3009"}        # U+232A closes what U+3009 closes: they are canonical equivalents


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


def resolve_bracket_pairs(state):
    """Give both brackets of a pair one direction: rule N0 of Unicode's bidirectional algorithm (UAX #9, with BD16),
    which python-bidi's older module lacks. It belongs between the module's weak and neutral steps."""
    strong = {"L": "L", "R": "R", "EN": "R", "AN": "R"}     # the rule counts numbers as right to left
    closers = set(CLOSING.values())
    runs = [(run["sor"], state["chars"][run["start"]:run["start"] + run["length"]]) for run in state["runs"]]
    # Two things make the module's runs differ from Unicode's, and then what its weak step decided can differ too, so
    # such a line is left as it was. directions() keeps zero-width characters as marks, and one alone in an embedding
    # is a run of its own. And the module nests to level 61 where Unicode goes to 125.
    if any(chars[0]["level"] >= 60 or all(char["orig"] == "BN" for char in chars) for _, chars in runs):
        return
    for start_direction, chars in runs:
        chars = [char for char in chars if char["orig"] != "BN"]        # the rule reads a run without them
        embedding = "LR"[chars[0]["level"] % 2]
        types = [strong.get(char["type"]) for char in chars]
        stack, pairs = [], []
        for position, char in enumerate(chars):
            if char["type"] != "ON":        # a bracket pairs only while it is neutral: an override makes it a letter
                continue
            if char["ch"] in CLOSING:
                if len(stack) == 63:        # the rule keeps 63 open: with no room for one more, the run has no pairs
                    pairs = []
                    break
                partner = CLOSING[char["ch"]]
                stack.append((EQUIVALENT.get(partner, partner), position))
            elif char["ch"] in closers:
                for depth in range(len(stack) - 1, -1, -1):
                    if stack[depth][0] == EQUIVALENT.get(char["ch"], char["ch"]):
                        pairs.append((stack[depth][1], position))
                        del stack[depth:]
                        break
        for opening, closing in sorted(pairs):
            inside = {types[i] for i in range(opening + 1, closing)} - {None}
            if embedding in inside:
                side = embedding
            elif inside:        # only the other direction inside: go by the text before the pair
                side = next((types[i] for i in range(opening - 1, -1, -1) if types[i]), start_direction)
            else:
                continue
            for bracket in (opening, closing):
                types[bracket] = chars[bracket]["type"] = side
                for mark in range(bracket + 1, len(chars)):     # the marks after a bracket go with it
                    if chars[mark]["orig"] != "NSM":
                        break
                    types[mark] = chars[mark]["type"] = side


def resolve_weak_types_without_zero_width(state):
    """python-bidi's weak step for a line with no embedding or override controls, with the zero-width characters
    (Unicode's class BN) out of its sight, as Unicode leaves them out of these rules (UAX #9, X9). directions() keeps
    them as marks, and a mark after a separator counted as a second separator: the rule that keeps 12/05 together
    wants a single one, so the number fell into parts."""
    seen = [char for char in state["chars"] if char["orig"] != "BN"]
    # without those controls the line is one run, which here is as long as what is left in sight
    bidi.resolve_weak_types({"chars": seen, "runs": [{**run, "length": len(seen)} for run in state["runs"]]})


def directions(line):
    if any(char in "\u2066\u2067\u2068\u2069" for char in line):       # python-bidi's older module cannot order them
        raise ValueError("Direction isolates (U+2066 to U+2069) are not supported. Remove them from the title.")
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
    # With embedding or override controls the module's runs are not always Unicode's: a zero-width character alone or
    # first in an embedding, or under an override, counts as a letter there. A line with one of them, or with the
    # control that closes them, keeps the module's own step.
    explicit = any(char in "\u202a\u202b\u202c\u202d\u202e" for char in line)
    if explicit:
        bidi.resolve_weak_types(state)
    else:
        resolve_weak_types_without_zero_width(state)
    resolve_bracket_pairs(state)
    if not explicit:
        # A bracket only gets its direction above. Let following controls inherit it now.
        previous = state["base_dir"]
        for char in state["chars"]:
            if char["orig"] == "BN":        # the type of the character before it, as a mark takes it
                char["type"] = previous
            previous = char["type"]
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
