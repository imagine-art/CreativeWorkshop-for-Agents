"""fontTools provider: speaks provider-protocol@1 for font conversion, subsetting, inspection, SVG export and icon fonts."""
import io
import json
import math
import os
import re
import sys
import unicodedata
import zlib

import fontTools
from fontTools import subset as ft_subset
from fontTools.fontBuilder import FontBuilder
from fontTools.merge import Merger, Options as MergeOptions
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.filterPen import ContourFilterPen
from fontTools.pens.qu2cuPen import Qu2CuPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTCollection, TTFont
from fontTools.ttLib.scaleUpem import scale_upem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
import bidi_runs  # noqa: E402
import combine_layout  # noqa: E402
import font_changes  # noqa: E402
import glyph_sheet  # noqa: E402
import edit_metrics  # noqa: E402
import icon_font  # noqa: E402
import inspect_kerning  # noqa: E402
import web_ranges  # noqa: E402
import path_simplify  # noqa: E402
import path_offset  # noqa: E402

PROVIDER = "fonttools"


def _name(font, name_id):
    table = font.get("name")
    if not table:
        return None
    rec = table.getDebugName(name_id)
    return rec


def _postscript_name(family, style):
    """The name PostScript and PDF use, which must be ASCII. A checksum stands in for letters it cannot hold, so
    two fonts named in Urdu or Chinese do not end up with the same one."""
    def safe(text):
        return "".join(c for c in text if c.isascii() and (c.isalnum() or c == "-"))

    if family.isascii() and style.isascii():
        return safe(f"{family}-{style}")[:63]
    checksum = f"{zlib.crc32(f'{family}-{style}'.encode('utf-8')):08x}"
    return f"{safe(family).strip('-')[:32] or 'Font'}{checksum}-{safe(style).strip('-')[:20] or 'Style'}"


def _cff_text(text, fallback):
    """CFF strings hold Latin-1 only; the name table keeps the real name in full."""
    try:
        text.encode("latin-1")
    except UnicodeEncodeError:
        return fallback
    return text


def _set_names(font, family, style):
    """Name a font. Apps that know only regular, bold and italic see any other style as a family of its own."""
    full = family if style.lower() == "regular" else f"{family} {style}"
    ps = _postscript_name(family, style)
    unique = "".join(c for c in f"{family}-{style}" if c.isalnum() or c == "-")[:63]
    linked_family, linked_style = family, style
    if style.lower() not in ("regular", "bold", "italic", "bold italic"):
        words = style.split()
        linked_style = "Italic" if words[-1:] == ["Italic"] else "Regular"
        linked_family = " ".join([family] + (words[:-1] if linked_style == "Italic" else words))
    name_table = font["name"]
    # Drop other platforms and languages too, or some systems keep showing the old name.
    for nid in (1, 2, 3, 4, 6, 16, 17, 18, 21, 22, 25):
        name_table.removeNames(nameID=nid)
    for nid, val in ((1, linked_family), (2, linked_style), (3, unique), (4, full), (6, ps), (16, family), (17, style)):
        name_table.setName(val, nid, 3, 1, 0x409)
    if "CFF " in font:  # OpenType fonts with PostScript outlines hold a second copy of the names
        cff = font["CFF "].cff
        cff.fontNames = [ps]
        cff[0].FullName, cff[0].FamilyName = _cff_text(full, ps), _cff_text(family, ps)


def _symbols(font):
    """The table of a symbol font such as Wingdings, which has no table of ordinary letters, or None."""
    return None if font.getBestCmap() or "cmap" not in font else font["cmap"].getcmap(3, 0)


def _characters(font):
    """Which glyph each character shows. Symbol fonts keep theirs at U+F020 and up, and editors show them for
    the plain letters as well."""
    symbols = _symbols(font)
    if not symbols:
        return font.getBestCmap() or {}
    letters = {code - 0xF000: name for code, name in symbols.cmap.items() if 0xF020 <= code <= 0xF0FF}
    return {**letters, **symbols.cmap}


def _collection_names(path):
    """The fonts in a collection, or nothing for a file with one font."""
    with open(path, "rb") as f:
        if f.read(4) != b"ttcf":
            return []
    with TTCollection(path) as fonts:
        return [_name(font, 4) or _name(font, 1) or f"font {i}" for i, font in enumerate(fonts, 1)]


def _require_single(path):
    names = _collection_names(path)
    if names:
        raise ValueError(f"this file is a collection of {len(names)} fonts ({', '.join(names)}). "
                         "Export the one you want as a TTF or OTF file")


def _missing_characters(font, text):
    """Characters that would show as an empty box. Line breaks and invisible joiners never need a glyph."""
    cmap = _characters(font)
    return "".join(ch for ch in dict.fromkeys(text) if ord(ch) not in cmap and not ch.isspace()
                   and unicodedata.category(ch) not in ("Cc", "Cf") and not "\ufe00" <= ch <= "\ufe0f")


def convert_web(inp, s, out_dir):
    fmt = s.get("format", "woff2")
    out = os.path.join(out_dir, f"font.{fmt}")
    with TTFont(inp, recalcTimestamp=False) as font:
        font.flavor = fmt
        font.save(out)
        glyphs = len(font.getGlyphOrder())
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "glyphs": glyphs, "bytes": os.path.getsize(out)}}}


def convert_desktop(inp, s, out_dir):
    with TTFont(inp, recalcTimestamp=False) as font:
        is_otf = "CFF " in font or "CFF2" in font
        fmt = "otf" if is_otf else "ttf"
        out = os.path.join(out_dir, f"font.{fmt}")
        font.flavor = None
        font.save(out)
        glyphs = len(font.getGlyphOrder())
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "glyphs": glyphs, "bytes": os.path.getsize(out)}}}


# Characters Unicode lets a font leave out (Default_Ignorable_Code_Point), such as joiners, direction marks and
# variation selectors. HarfBuzz uses them to shape the letters around them and draws nothing for them. It does
# draw the Hangul fillers and the shorthand format controls, so a font must have those, and they are not here.
IGNORABLE = ((0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x17B4, 0x17B5), (0x180B, 0x180F),
             (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
             (0xFFF0, 0xFFF8), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF))


def _ignorable(char):
    return any(low <= ord(char) <= high for low, high in IGNORABLE)


def _sfnt(inp):
    """The font as the bytes in its file, the way HarfBuzz reads a font. WOFF and WOFF2 are unpacked first, each table
    copied as it is stored, except those WOFF2 keeps in a form of its own (glyf, loca and sometimes hmtx), which
    fontTools rebuilds. Tables handed to HarfBuzz one at a time after fontTools had read them would each be compiled
    anew, and then the widths in hmtx and their count in hhea could disagree."""
    with open(inp, "rb") as f:
        data = f.read()
    if data[:4] in (b"wOFF", b"wOF2"):
        with TTFont(io.BytesIO(data), recalcBBoxes=False, recalcTimestamp=False) as font:
            if "hmtx" in getattr(font.flavorData, "transformedTables", ()) and "hhea" in font and "maxp" in font:
                # fontTools rebuilds hmtx in its short form and leaves the count in hhea as stored: count them again
                glyphs = int.from_bytes(font.reader["maxp"][4:6], "big")
                font["hhea"].numberOfHMetrics = (len(font.reader["hmtx"]) - 2 * glyphs) // 2
            font.flavor = font.flavorData = None
            unpacked = io.BytesIO()
            font.save(unpacked, reorderTables=True)
        data = unpacked.getvalue()
    return data


def _unicode_only(data):
    """The font without its symbol table. HarfBuzz reads a symbol table before a Unicode one, and fontTools, so
    this tool too, reads the Unicode one."""
    with TTFont(io.BytesIO(data), recalcBBoxes=False, recalcTimestamp=False) as font:
        font["cmap"].tables = [table for table in font["cmap"].tables if (table.platformID, table.platEncID) != (3, 0)]
        out = io.BytesIO()
        font.save(out)
    return out.getvalue()


def _shaped(data, text, keep_hidden=False):
    """The glyphs the font draws for the text, from left to right, with where HarfBuzz places them. Unicode's
    bidirectional algorithm, through python-bidi, orders the line into runs of one direction; each run is split by
    script, and each piece is shaped in its run's direction with the whole line as context. A bracket a right-to-left
    run must mirror is refused when HarfBuzz leaves its own glyph: the font has no mirrored form and its rtlm
    feature, if it has one, does not mirror this bracket. Hidden characters are shaped as HarfBuzz's invisible glyph,
    so a mark beyond one still sits on its letter, and left out of the result."""
    import uharfbuzz as hb

    def script(char):
        buf = hb.Buffer()
        buf.add_str(char)
        buf.guess_segment_properties()
        return buf.script

    shaper = hb.Font(hb.Face(hb.Blob(data)))
    flags = hb.BufferFlags
    invisible = 0xFFFFFFFF      # no font has this glyph
    shaped = []
    for level, start, end in bidi_runs.visual_runs(text, hidden=_ignorable):
        first_seen = next((index for index in range(start, end) if not _ignorable(text[index])), None)
        if first_seen is not None and bidi_runs.is_mark(text[first_seen]) \
                and any(not _ignorable(char) for char in text[:start]):
            raise ValueError("a mark is cut off from its letter by a direction mark or control. Remove it")
        pieces = []     # characters of no one script, such as spaces, digits and marks, join the piece they are in
        for index in range(start, end):
            char = text[index]
            # a mark stays with its letter whatever its own script, like a Hebrew point on an Arabic letter
            kind = None if _ignorable(char) or bidi_runs.is_mark(char) else script(char)
            if pieces and (kind is None or pieces[-1][0] in (None, kind)):
                pieces[-1] = [pieces[-1][0] or kind, pieces[-1][1], index + 1]
            else:
                pieces.append([kind, index, index + 1])
        if level % 2:
            pieces.reverse()        # the last piece of a right-to-left run is the one on the left
        for kind, first, after in pieces:
            buf = hb.Buffer()
            buf.add_str(text, first, after - first)     # the rest of the line is context, so joining sees past the piece
            if kind:
                buf.script = kind       # the piece's own script, not that of an invisible character before it
            buf.guess_segment_properties()
            buf.direction = "rtl" if level % 2 else "ltr"
            # nothing in place of a hidden character, not even a space: some spaces have ink. A symbol font draws them all
            if keep_hidden:
                buf.flags = flags.PRESERVE_DEFAULT_IGNORABLES
            else:
                buf.invisible_glyph = invisible
            hb.shape(shaper, buf)
            drawn = {info.codepoint for info in buf.glyph_infos}
            for char in text[first:after] if level % 2 else "":
                mirror = bidi_runs.MIRRORS.get(char)
                if mirror and shaper.get_nominal_glyph(ord(mirror)) is None \
                        and shaper.get_nominal_glyph(ord(char)) in drawn:
                    raise ValueError(f"the font has no mirrored form of {char!r} for right-to-left text. "
                                     f"Use a font that has {mirror!r}")
            shaped.extend((info, pos) for info, pos in zip(buf.glyph_infos, buf.glyph_positions)
                          if info.codepoint != invisible)       # an invisible glyph has no advance
    return shaped


def glyphs_to_svg(inp, s, out_dir):
    text = str(s.get("text", "ABC")) or "A"
    if any(unicodedata.bidirectional(char) == "B" or char in "\u000b\u000c\u2028" for char in text):
        raise ValueError("the text has a line break. Export one line of text at a time")
    data = _sfnt(inp)
    with TTFont(io.BytesIO(data), recalcTimestamp=False) as font:
        cmap = _characters(font)
        symbols = _symbols(font)  # a symbol font draws every character it is given, invisible ones too
        missing = "".join(ch for ch in dict.fromkeys(text) if ord(ch) not in cmap and (symbols or not _ignorable(ch)))
        if missing:  # a box would be drawn in their place
            raise ValueError(f"the font does not have these characters: {missing!r}. Use a font that has them")
        glyph_set = font.getGlyphSet()
        order = font.getGlyphOrder()
        upm = int(font["head"].unitsPerEm) if "head" in font else 1000
        asc = int(font["hhea"].ascent) if "hhea" in font else round(upm * 0.8)
        desc = int(font["hhea"].descent) if "hhea" in font else -round(upm * 0.2)

        if symbols:     # a letter a symbol font keeps at U+F020 and up, as _characters reads it
            text = "".join(chr(0xF000 + ord(char)) if 0x20 <= ord(char) <= 0xFF and ord(char) not in symbols.cmap
                           and 0xF000 + ord(char) in symbols.cmap else char for char in text)
        elif "cmap" in font and font["cmap"].getcmap(3, 0):
            data = _unicode_only(data)
        paths, ink = [], []
        cursor_x = 0
        outlines = {}       # each glyph is drawn once, however often the text uses it
        for info, pos in _shaped(data, text, keep_hidden=bool(symbols)):
            if not info.codepoint:
                raise ValueError("the font draws part of this text as an empty box. Use a font that has all of it")
            gname = order[info.codepoint]
            if gname in glyph_set:
                if gname not in outlines:
                    pen, bounds = SVGPathPen(glyph_set), BoundsPen(glyph_set)
                    glyph_set[gname].draw(pen)
                    glyph_set[gname].draw(bounds)
                    outlines[gname] = pen.getCommands(), bounds.bounds
                d, box = outlines[gname]
                if d:
                    x, y = cursor_x + pos.x_offset, asc - pos.y_offset
                    paths.append(f'  <path d="{d}" transform="translate({x}, {y}) scale(1, -1)"/>')
                    if box:
                        left, bottom, right, top = box
                        ink.append((x + left, y - top, x + right, y - bottom))
            cursor_x += pos.x_advance

    # the line, widened to take in any ink that reaches past it, such as a mark set below the descender
    boxes = [(0, 0, max(upm // 2, cursor_x), max(upm, asc - desc)), *ink]
    min_x, min_y = math.floor(min(box[0] for box in boxes)), math.floor(min(box[1] for box in boxes))
    width = math.ceil(max(box[2] for box in boxes)) - min_x
    height = math.ceil(max(box[3] for box in boxes)) - min_y
    view = f"{min_x} {min_y} {width} {height}"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" '
        f'width="{width}" height="{height}">\n'
        + "\n".join(paths)
        + "\n</svg>\n"
    )
    out = os.path.join(out_dir, "glyphs.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write(svg)
    return {"vector": {"path": out, "format": "svg",
                       "props": {"characters": len(text), "paths": len(paths), "viewBox": view}}}


def _mark_style(font):
    """Office programs go by these marks, not by the name, to find the bold and italic fonts of a family."""
    from fontTools.varLib import instancer
    if "head" in font and "OS/2" in font:
        font["head"].macStyle &= ~0b11      # keep what is said about width, outline and shadow
        others = font["head"].macStyle
        instancer.setRibbiBits(font)
        font["head"].macStyle |= others


def edit_rename(inp, s, out_dir):
    family = str(s.get("family", "Custom Font")).strip()
    style = str(s.get("style", "Regular")).strip() or "Regular"
    if not family:
        raise ValueError("the family name is empty, so the font would have no name in any menu")
    with TTFont(inp, recalcTimestamp=False) as font:
        fmt = font.flavor or ("otf" if ("CFF " in font or "CFF2" in font) else "ttf")
        _set_names(font, family, style)
        _mark_style(font)
        out = os.path.join(out_dir, f"renamed.{fmt}")
        font.save(out)
    return {"font": {"path": out, "format": fmt,
                     "props": {"family": family, "style": style, "format": fmt}}}


def inspect_coverage(inp, s, out_dir):
    sample = str(s.get("text", "ABC"))
    with TTFont(inp, recalcTimestamp=False) as font:
        cmap = _characters(font)
        codepoints = sorted(cmap.keys())
        missing = sorted({ch for ch in sample if ord(ch) not in cmap})
        covered = sorted({ch for ch in sample if ord(ch) in cmap})
    report = {
        "codepoint_count": len(codepoints),
        "sample_checked": sample,
        "covered": covered,
        "missing": missing,
        "all_covered": len(missing) == 0,
        "codepoints_hex": [f"U+{cp:04X}" for cp in codepoints],
    }
    out = os.path.join(out_dir, "coverage.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"coverage": {"path": out, "format": "json",
                         "props": {"codepoint_count": len(codepoints), "all_covered": report["all_covered"]}}}


def inspect_metadata(inp, s, out_dir):
    with TTFont(inp, recalcTimestamp=False) as font:
        axes = []
        if "fvar" in font:
            axes = [{"tag": a.axisTag, "min": a.minValue, "default": a.defaultValue, "max": a.maxValue}
                    for a in font["fvar"].axes]
        meta = {
            "family": _name(font, 16) or _name(font, 1),
            "style": _name(font, 17) or _name(font, 2),
            "full_name": _name(font, 4),
            "version": _name(font, 5),
            "postscript_name": _name(font, 6),
            "license": _name(font, 13),
            "flavor": font.flavor or ("otf" if ("CFF " in font or "CFF2" in font) else "ttf"),
            "glyph_count": len(font.getGlyphOrder()),
            "units_per_em": int(font["head"].unitsPerEm) if "head" in font else None,
            "tables": sorted(font.keys()),
            "variable_axes": axes,
        }
    out = os.path.join(out_dir, "metadata.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return {"metadata": {"path": out, "format": "json",
                         "props": {"family": meta["family"], "glyph_count": meta["glyph_count"], "flavor": meta["flavor"]}}}


def subset_characters(inp, s, out_dir):
    text = str(s.get("text", "ABC"))
    unicodes = str(s.get("unicodes", "")).strip()
    fmt = s.get("format", "woff2")
    options = ft_subset.Options()
    options.flavor = None if fmt == "ttf" else fmt
    subsetter = ft_subset.Subsetter(options=options)
    try:
        ranges = ft_subset.parse_unicodes(unicodes) if unicodes else []
    except ValueError:
        raise ValueError(f"unicodes needs codes such as U+0041 or U+0020-007E, got {unicodes!r}") from None
    with TTFont(inp, recalcTimestamp=False) as font:
        cmap = _characters(font)
        if ranges and text == "ABC" and not set(map(ord, text)).issubset(cmap):
            text = ""       # only the default: an icon font has no letters
        wanted = {*map(ord, text), *ranges}
        if _symbols(font):
            options.symbol_cmap = True
            wanted |= {code + 0xF000 for code in wanted if 0x20 <= code <= 0xFF}
        subsetter.populate(unicodes=wanted)
        missing = _missing_characters(font, text)
        if missing:
            raise ValueError(f"the font does not have these characters: {missing!r}. Use a font that has them, "
                             "or leave them out")
        if not wanted & set(cmap):
            raise ValueError("the font has none of the characters asked for, so the subset would be empty")
        before = len(font.getGlyphOrder())
        subsetter.subset(font)
        after = len(font.getGlyphOrder())
        if fmt == "ttf" and ("CFF " in font or "CFF2" in font):
            fmt = "otf"  # the outlines stay as they are, so name the file for what it holds
        out = os.path.join(out_dir, f"subset.{fmt}")
        ft_subset.save_font(font, out, options)
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "glyphs_before": before, "glyphs_after": after,
                               "bytes": os.path.getsize(out)}}}


class _StartOnCurve(ContourFilterPen):
    """TrueType allows a contour of control points alone, often a circle or a dot. Give it a point to start from:
    halfway between two control points the curve passes through anyway."""

    def filterContour(self, contour):
        name, points = contour[0]
        if name != "qCurveTo" or points[-1] is not None:
            return contour
        (x0, y0), (x1, y1) = points[-2], points[0]
        start = ((x0 + x1) / 2, (y0 + y1) / 2)
        return [("moveTo", (start,)), ("qCurveTo", (*points[:-1], start)), ("closePath", ())]


def convert_outlines(inp, s, out_dir):
    target = str(s.get("target", "otf")).lower()
    tol = float(s.get("tolerance", 1.0))
    out = os.path.join(out_dir, f"outlines.{target}")
    with TTFont(inp, recalcTimestamp=False) as font:
        is_cff = "CFF " in font or "CFF2" in font
        if (target == "otf" and is_cff) or (target == "ttf" and not is_cff):
            font.flavor = None
            font.save(out)
            glyphs = len(font.getGlyphOrder())
            return {"font": {"path": out, "format": target,
                             "props": {"format": target, "glyphs": glyphs, "converted": False,
                                       "bytes": os.path.getsize(out)}}}
        if "fvar" in font:
            from fontTools.varLib import instancer
            instancer.instantiateVariableFont(font, {}, inplace=True, static=True)
        if target == "otf" and font.getGlyphOrder()[0] != ".notdef":
            # CFF requires the first glyph to be named .notdef; reload without names to get it.
            font["post"].formatType = 3.0
            buf = io.BytesIO()
            font.flavor = None
            font.save(buf)
            font = TTFont(buf, recalcTimestamp=False)
        gs = font.getGlyphSet()
        order = font.getGlyphOrder()
        upm = int(font["head"].unitsPerEm)
        hmtx = font["hmtx"]
        # Only the outline tables are replaced, so layout, naming and metrics survive.
        fb = FontBuilder(font=font)

        if target == "otf":
            charstrings = {}
            for gname in order:
                t2 = T2CharStringPen(hmtx[gname][0], gs)
                pen = _StartOnCurve(Qu2CuPen(t2, max_err=tol, all_cubic=True))
                gs[gname].draw(pen)
                charstrings[gname] = t2.getCharString()
            family = _name(font, 1) or "Font"
            style = _name(font, 2) or "Regular"
            ps_name = _postscript_name(family, style) or "Font-Regular"
            for tag in ("glyf", "loca", "fpgm", "prep", "cvt ", "gasp", "hdmx", "LTSH", "VDMX", "DSIG"):
                if tag in font:
                    del font[tag]
            fb.isTTF = False
            font.sfntVersion = "OTTO"
            fb.setupCFF(psName=ps_name, fontInfo={"FullName": _cff_text(f"{family} {style}", ps_name),
                                                  "FontMatrix": [1 / upm, 0, 0, 1 / upm, 0, 0]},
                        charStringsDict=charstrings, privateDict={})
            fb.setupMaxp()
        else:
            glyf = {}
            for gname in order:
                tt = TTGlyphPen(gs)
                pen = Cu2QuPen(tt, max_err=tol, reverse_direction=True)
                gs[gname].draw(pen)
                glyf[gname] = tt.glyph()
            for tag in ("CFF ", "CFF2", "VORG", "DSIG"):
                if tag in font:
                    del font[tag]
            fb.isTTF = True
            font.sfntVersion = "\x00\x01\x00\x00"
            fb.setupGlyf(glyf)
            for gname, glyph in font["glyf"].glyphs.items():
                hmtx[gname] = (hmtx[gname][0], getattr(glyph, "xMin", 0))
            fb.setupMaxp()
            post = font["post"]
            post.formatType, post.extraNames, post.mapping = 2.0, [], {}

        font.flavor = None
        font.save(out)
        glyphs = len(order)
    return {"font": {"path": out, "format": target,
                     "props": {"format": target, "glyphs": glyphs, "converted": True,
                               "bytes": os.path.getsize(out)}}}


def _instance_style(font, place):
    """The font's own name for a place on its axes, such as Bold, or the settings that lead there."""
    for instance in font["fvar"].instances:
        name = _name(font, instance.subfamilyNameID)
        if name and instance.coordinates == place:
            return name
    defaults = {axis.axisTag: axis.defaultValue for axis in font["fvar"].axes}
    return " ".join(f"{tag}{value:g}" for tag, value in place.items() if value != defaults[tag])


def instance_static(inp, s, out_dir):
    axes_raw = str(s.get("axes", "wght=400")).strip()
    coords = {}
    for pair in axes_raw.split(","):
        if not pair.strip():
            continue
        k, sep, v = pair.partition("=")
        k = k.strip()
        if not sep or not k:
            raise ValueError(f"axes needs axis=value pairs such as wght=700, got {pair.strip()!r}")
        coords[k] = float(v.strip())
    with TTFont(inp, recalcTimestamp=False) as font:
        fmt = "otf" if ("CFF " in font or "CFF2" in font) else "ttf"
        out = os.path.join(out_dir, f"static.{fmt}")
        instantiated = "fvar" in font
        chosen = axes_raw != "wght=400"  # the default may not suit every font
        if not instantiated and chosen:
            raise ValueError("this is not a variable font: it has one fixed style, so its axes cannot be set")
        if instantiated:
            from fontTools.varLib import instancer
            axes = {a.axisTag: a for a in font["fvar"].axes}
            unknown = sorted(set(coords) - set(axes))
            if unknown and chosen:
                raise ValueError(f"the font has no axis {', '.join(unknown)}; it has {', '.join(sorted(axes))}")
            place = {tag: coords.get(tag, axis.defaultValue) for tag, axis in axes.items()}
            for tag, axis in axes.items():
                if not axis.minValue <= place[tag] <= axis.maxValue:
                    if chosen:
                        raise ValueError(f"{tag} goes from {axis.minValue:g} to {axis.maxValue:g} in this font, "
                                         f"got {place[tag]:g}")
                    place[tag] = min(max(place[tag], axis.minValue), axis.maxValue)
            if any(place[tag] != axis.defaultValue for tag, axis in axes.items()):
                # Otherwise every weight would carry the same name, and apps could not tell them apart.
                _set_names(font, _name(font, 16) or _name(font, 1) or "Font", _instance_style(font, place))
                font["head"].macStyle = 0
                instancer.setRibbiBits(font)
            instancer.instantiateVariableFont(font, place, inplace=True, static=True)
        font.flavor = None
        font.save(out)
        glyphs = len(font.getGlyphOrder())
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "glyphs": glyphs, "instantiated": instantiated,
                               "bytes": os.path.getsize(out)}}}


def _prepare_part(font, name, characters=None):
    """A static font with curves that TrueType can hold, reduced to the characters when given."""
    if "fvar" in font:
        raise ValueError(f"the {name} font is variable. Pick one weight with font.instance.static first")
    if "glyf" not in font and "CFF " not in font:
        raise ValueError(f"the {name} font has no outlines that can be combined, such as a font of colour pictures")
    if characters is not None:
        options = ft_subset.Options()
        options.layout_features = ["*"]         # joining, ligatures and marks travel with the letters
        options.name_IDs, options.notdef_outline, options.hinting = ["*"], True, False
        subsetter = ft_subset.Subsetter(options=options)
        subsetter.populate(unicodes=characters)
        subsetter.subset(font)


def _as_truetype(font):
    """Redraw PostScript curves as TrueType ones, which both parts must share."""
    if "glyf" in font:
        return
    glyphs, drawn = font.getGlyphSet(), {}
    for glyph_name in font.getGlyphOrder():
        pen = TTGlyphPen(None)
        glyphs[glyph_name].draw(Cu2QuPen(pen, max_err=font["head"].unitsPerEm / 1000, reverse_direction=True))
        drawn[glyph_name] = pen.glyph()
    advances = {glyph_name: advance for glyph_name, (advance, _) in font["hmtx"].metrics.items()}
    for tag in ("CFF ", "VORG"):
        if tag in font:
            del font[tag]
    builder = FontBuilder(font=font)
    builder.isTTF = True
    font.sfntVersion = "\x00\x01\x00\x00"
    builder.setupGlyf(drawn)
    builder.setupHorizontalMetrics({glyph_name: (advance, getattr(drawn[glyph_name], "xMin", 0))
                                    for glyph_name, advance in advances.items()})
    builder.setupMaxp()


def _in_ranges(available, wanted):
    """Intersect requested ranges with the actual characters without expanding large ranges."""
    if not wanted:
        return available
    selected = set()
    for item in re.split(r"[,\s]+", wanted):
        match = re.fullmatch(r"(?:U\+|0x)?([0-9a-f]{1,6})(?:-(?:U\+|0x)?([0-9a-f]{1,6}))?", item, re.I)
        if match:
            start = int(match[1], 16)
            end = int(match[2] or match[1], 16)
            if 0 <= start <= end <= 0x10FFFF:
                if start == end:
                    if start in available:
                        selected.add(start)
                else:
                    selected.update(code for code in available if start <= code <= end)
                continue
        raise ValueError(f"unicodes must look like U+0600-06FF,U+0750-077F, not {wanted!r}")
    return selected


def merge_combine(inp, s, out_dir, other):
    fmt = str(s.get("format", "ttf"))
    wanted = str(s.get("unicodes", "") or "").strip()
    with TTFont(inp, recalcTimestamp=False) as main, TTFont(other, recalcTimestamp=False) as added:
        have = set(main.getBestCmap() or {})
        if not have:
            raise ValueError("the main font has no characters that text can use")
        signs = _symbols(added)
        if signs:       # they keep their codes, U+F020 and up, in the table of ordinary characters
            signs.platEncID = 1
        extra = _in_ranges(set(added.getBestCmap() or {}) - have, wanted)
        if not extra:
            raise ValueError("the second font has none of the characters asked for that the main font lacks, "
                             "so there is nothing to add")
        created = min(main["head"].created, added["head"].created)
        modified = max(main["head"].modified, added["head"].modified)
        for part in (main, added):
            combine_layout.kerning_to_gpos(part)
        rights = combine_layout.rights(main, added)
        _prepare_part(main, "main")
        _prepare_part(added, "second", extra)
        for part in (main, added):
            heights = combine_layout.origins(part)
            _as_truetype(part)
            combine_layout.hang(part, heights)
            part.flavor = None
        # The second font's hints refer to its original grid and glyph indices.
        for tag in ("cvt ", "fpgm", "prep", "hdmx", "VDMX", "LTSH"):
            if tag in added:
                del added[tag]
        grid = main["head"].unitsPerEm
        size = round(grid * float(s.get("scale", 1)))
        if added["head"].unitsPerEm != size:
            scale_upem(added, size)
        added["head"].unitsPerEm = grid
        combine_layout.prepare(main, added)
        options = MergeOptions()
        options.drop_tables = ["DSIG", "BASE", "MATH", "FFTM", "PCLT", "meta"]
        merged = Merger(options=options).merge([main, added])
        combine_layout.sort_features(merged)
        for key, texts in rights.items():
            merged["name"].setName("\n".join(texts), *key)
    # The merger normally stamps the result with the wall clock.
    merged["head"].created = created
    merged["head"].modified = modified
    lost = (have | extra) - set(merged.getBestCmap() or {})
    if lost:
        raise RuntimeError(f"{len(lost)} characters did not fit in the combined font")
    family = str(s.get("family", "") or "").strip()
    if family:
        _set_names(merged, family, _name(merged, 17) or _name(merged, 2) or "Regular")
    out = os.path.join(out_dir, f"font.{fmt}")
    merged.flavor = None if fmt == "ttf" else fmt
    merged.recalcTimestamp = False
    merged.save(out)
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "characters": len(have | extra), "added_characters": len(extra),
                               "glyphs": len(merged.getGlyphOrder()), "bytes": os.path.getsize(out)}}}


def subset_web_ranges(inp, s, out_dir):
    return web_ranges.write(inp, s, out_dir, _characters, _name)


def inspect_compare(inp, s, out_dir, other):
    return font_changes.write(inp, other, s, out_dir, _characters, _name)


def inspect_glyph_sheet(inp, s, out_dir):
    return glyph_sheet.render_glyph_sheet(inp, s, out_dir, _symbols)


HANDLERS = {
    "font.convert.web": convert_web,
    "font.convert.desktop": convert_desktop,
    "font.convert.outlines": convert_outlines,
    "font.convert.glyphs-to-svg": glyphs_to_svg,
    "font.edit.metrics": edit_metrics.edit_metrics,
    "font.edit.rename": edit_rename,
    "font.inspect.coverage": inspect_coverage,
    "font.inspect.kerning": inspect_kerning.inspect,
    "font.inspect.metadata": inspect_metadata,
    "font.inspect.compare": inspect_compare,
    "font.inspect.glyph-sheet": inspect_glyph_sheet,
    "font.instance.static": instance_static,
    "font.merge.combine": merge_combine,
    "font.subset.characters": subset_characters,
    "font.subset.web-ranges": subset_web_ranges,
}


def convert_icon_font(inputs, s, out_dir):
    return icon_font.convert(inputs["icons"]["path"], (inputs.get("codes") or {}).get("path"), s, out_dir, _set_names)


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap == "vector.convert.icon-font":
        return {"outputs": convert_icon_font(params["inputs"], params.get("settings") or {}, params["output_dir"])}
    if cap == "vector.path.simplify":
        inputs = params["inputs"]
        return {"outputs": path_simplify.write(inputs["vector"]["path"], params.get("settings") or {}, params["output_dir"])}
    if cap == "vector.path.offset":
        inputs = params["inputs"]
        return {"outputs": path_offset.write(inputs["vector"]["path"], params.get("settings") or {}, params["output_dir"])}
    if cap not in HANDLERS:
        raise LookupError(cap)
    inputs = params["inputs"]
    _require_single(inputs["font"]["path"])
    other = {}
    if cap in ("font.merge.combine", "font.inspect.compare"):
        other["other"] = inputs["other"]["path"]
        _require_single(other["other"])
    return {"outputs": HANDLERS[cap](inputs["font"]["path"], params.get("settings") or {},
                                     params["output_dir"], **other)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": fontTools.__version__,
            "bindings": [f"{k}@1" for k in [*HANDLERS, "vector.convert.icon-font", "vector.path.simplify", "vector.path.offset"]]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"fonttools does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid font file, or a ZIP of SVG icons for an icon font")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
