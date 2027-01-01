"""Adjust vertical line-height metrics and horizontal tracking of a font via fontTools."""
import os

from fontTools.misc.psCharStrings import T2WidthExtractor
from fontTools.ttLib import TTFont

_SKIP_TRACKING = {".notdef", ".null", "nonmarkingreturn", "CR"}
_UNSTATED = -10 ** 9      # no real width: marks a CFF glyph that leaves its width to the font


def _set_cff_widths(font, advances):
    """Write new advances into a CFF font's charstrings, which carry their own copy of each width."""
    top = font["CFF "].cff.topDictIndex[0]
    glyphs = {name: top.CharStrings[name] for name in advances}
    for charstring in glyphs.values():
        charstring.decompile()
    if any(len(c.program) > 1 and c.program[1] in ("callsubr", "callgsubr") for c in glyphs.values()):
        font["CFF "].cff.desubroutinize()      # the width may sit inside a shared routine: write each glyph out
        glyphs = {name: top.CharStrings[name] for name in advances}
    for name, charstring in glyphs.items():
        charstring.decompile()
        extractor = T2WidthExtractor(getattr(charstring.private, "Subrs", []), charstring.globalSubrs,
                                     charstring.private.nominalWidthX, _UNSTATED)
        extractor.execute(charstring)
        # A width, when there is one, is the first number. A glyph without one uses the font's default.
        width = advances[name] - charstring.private.nominalWidthX
        if extractor.width != _UNSTATED:
            charstring.program[0] = width
        else:
            charstring.program.insert(0, width)


def edit_metrics(inp_path, settings, out_dir):
    lh_scale = float(settings.get("line_height_scale", 1.0))
    if not (0.5 <= lh_scale <= 2.5):
        raise ValueError("line_height_scale must be between 0.5 and 2.5")
    asc_delta = int(settings.get("ascender_delta", 0))
    desc_delta = int(settings.get("descender_delta", 0))
    line_gap = int(settings.get("line_gap", -1))
    tracking = int(settings.get("tracking", 0))
    use_typo = bool(settings.get("use_typo_metrics", True))

    ext = os.path.splitext(inp_path)[1].lower()
    fmt = ext.lstrip(".") if ext in (".ttf", ".otf", ".woff", ".woff2") else "ttf"
    out_path = os.path.join(out_dir, f"metrics.{fmt}")

    font = TTFont(inp_path, recalcTimestamp=False)
    try:
        upm = int(font["head"].unitsPerEm) if "head" in font else 1000

        # 1. Vertical metrics across hhea and OS/2
        if "hhea" in font:
            hhea = font["hhea"]
            new_asc = int(round(hhea.ascent * lh_scale)) + asc_delta
            new_desc = int(round(hhea.descent * lh_scale)) + desc_delta
            new_gap = hhea.lineGap if line_gap < 0 else line_gap
            hhea.ascent = new_asc
            hhea.descent = new_desc
            hhea.lineGap = new_gap
        else:
            new_asc = new_desc = new_gap = 0

        if "OS/2" in font:
            os2 = font["OS/2"]
            if "hhea" in font:
                os2.sTypoAscender = new_asc
                os2.sTypoDescender = new_desc
                os2.sTypoLineGap = new_gap
                os2.usWinAscent = max(0, new_asc)
                os2.usWinDescent = max(0, -new_desc)
            if use_typo and os2.version >= 2:
                os2.version = max(4, os2.version)      # the flag exists from version 4, which has the fields of 2 and 3
                os2.fsSelection |= (1 << 7)

        # 2. Horizontal tracking across hmtx (skip .notdef and zero-width combining marks). The space goes
        # after each glyph: outlines stay put, so the points where accents attach still match them.
        adjusted_glyphs = 0
        if tracking != 0 and "hmtx" in font:
            hmtx = font["hmtx"].metrics
            advances = {}
            for gname, (adv, lsb) in list(hmtx.items()):
                if gname in _SKIP_TRACKING or adv <= 0:
                    continue
                advances[gname] = max(1, adv + tracking)
                hmtx[gname] = (advances[gname], lsb)
                adjusted_glyphs += 1
            if "CFF " in font:
                _set_cff_widths(font, advances)

        if fmt in ("woff", "woff2"):
            font.flavor = fmt
        font.save(out_path)
    finally:
        font.close()

    return {
        "font": {
            "path": out_path,
            "format": fmt,
            "props": {
                "units_per_em": upm,
                "ascent": new_asc,
                "descent": new_desc,
                "line_gap": new_gap,
                "tracking": tracking,
                "adjusted_glyphs": adjusted_glyphs,
            },
        }
    }
