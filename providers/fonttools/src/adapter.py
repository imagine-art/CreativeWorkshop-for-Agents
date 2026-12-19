"""fontTools provider: speaks provider-protocol@1 for font conversion, subsetting, inspection, and SVG export."""
import json
import os
import sys

import fontTools
from fontTools import subset as ft_subset
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.qu2cuPen import Qu2CuPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

PROVIDER = "fonttools"


def _name(font, name_id):
    table = font.get("name")
    if not table:
        return None
    rec = table.getDebugName(name_id)
    return rec


def convert_web(inp, s, out_dir):
    fmt = s.get("format", "woff2")
    out = os.path.join(out_dir, f"font.{fmt}")
    with TTFont(inp) as font:
        font.flavor = fmt
        font.save(out)
        glyphs = len(font.getGlyphOrder())
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "glyphs": glyphs, "bytes": os.path.getsize(out)}}}


def convert_desktop(inp, s, out_dir):
    with TTFont(inp) as font:
        is_otf = "CFF " in font or "CFF2" in font
        fmt = "otf" if is_otf else "ttf"
        out = os.path.join(out_dir, f"font.{fmt}")
        font.flavor = None
        font.save(out)
        glyphs = len(font.getGlyphOrder())
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "glyphs": glyphs, "bytes": os.path.getsize(out)}}}


def glyphs_to_svg(inp, s, out_dir):
    text = str(s.get("text", "ABC")) or "A"
    with TTFont(inp) as font:
        cmap = font.getBestCmap() or {}
        glyph_set = font.getGlyphSet()
        upm = int(font["head"].unitsPerEm) if "head" in font else 1000
        asc = int(font["hhea"].ascent) if "hhea" in font else round(upm * 0.8)
        desc = int(font["hhea"].descent) if "hhea" in font else -round(upm * 0.2)
        hmtx = font["hmtx"].metrics if "hmtx" in font else {}

        paths = []
        cursor_x = 0
        for ch in text:
            gname = cmap.get(ord(ch)) or ".notdef"
            if gname in glyph_set:
                pen = SVGPathPen(glyph_set)
                glyph_set[gname].draw(pen)
                d = pen.getCommands()
                if d:
                    paths.append(f'  <path d="{d}" transform="translate({cursor_x}, {asc}) scale(1, -1)"/>')
                adv = hmtx.get(gname, (upm // 2, 0))[0]
            else:
                adv = upm // 2
            cursor_x += adv

    width = max(upm // 2, cursor_x)
    height = max(upm, asc - desc)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">\n'
        + "\n".join(paths)
        + "\n</svg>\n"
    )
    out = os.path.join(out_dir, "glyphs.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write(svg)
    return {"vector": {"path": out, "format": "svg",
                       "props": {"characters": len(text), "paths": len(paths), "viewBox": f"0 0 {width} {height}"}}}


def edit_rename(inp, s, out_dir):
    family = str(s.get("family", "Custom Font")).strip()
    style = str(s.get("style", "Regular")).strip()
    full = f"{family} {style}".strip() if style.lower() != "regular" else family
    ps = "".join(c for c in f"{family}-{style}" if c.isalnum() or c == "-")[:63]
    with TTFont(inp) as font:
        fmt = font.flavor or ("otf" if ("CFF " in font or "CFF2" in font) else "ttf")
        name_table = font["name"]
        for nid, val in ((1, family), (2, style), (4, full), (6, ps), (16, family), (17, style)):
            name_table.setName(val, nid, 3, 1, 0x409)
        out = os.path.join(out_dir, f"renamed.{fmt}")
        font.save(out)
    return {"font": {"path": out, "format": fmt,
                     "props": {"family": family, "style": style, "format": fmt}}}


def inspect_coverage(inp, s, out_dir):
    sample = str(s.get("text", "ABC"))
    with TTFont(inp) as font:
        cmap = font.getBestCmap() or {}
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
    with TTFont(inp) as font:
        axes = []
        if "fvar" in font:
            axes = [{"tag": a.axisTag, "min": a.minValue, "default": a.defaultValue, "max": a.maxValue}
                    for a in font["fvar"].axes]
        meta = {
            "family": _name(font, 1),
            "style": _name(font, 2),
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
    out = os.path.join(out_dir, f"subset.{fmt}")
    options = ft_subset.Options()
    options.flavor = None if fmt == "ttf" else fmt
    subsetter = ft_subset.Subsetter(options=options)
    subsetter.populate(text=text, unicodes=ft_subset.parse_unicodes(unicodes) if unicodes else [])
    with TTFont(inp) as font:
        before = len(font.getGlyphOrder())
        subsetter.subset(font)
        after = len(font.getGlyphOrder())
        ft_subset.save_font(font, out, options)
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "glyphs_before": before, "glyphs_after": after,
                               "bytes": os.path.getsize(out)}}}


def convert_outlines(inp, s, out_dir):
    target = str(s.get("target", "otf")).lower()
    tol = float(s.get("tolerance", 1.0))
    out = os.path.join(out_dir, f"outlines.{target}")
    with TTFont(inp) as font:
        is_cff = "CFF " in font or "CFF2" in font
        if (target == "otf" and is_cff) or (target == "ttf" and not is_cff):
            font.flavor = None
            font.save(out)
            glyphs = len(font.getGlyphOrder())
            return {"font": {"path": out, "format": target,
                             "props": {"format": target, "glyphs": glyphs, "converted": False,
                                       "bytes": os.path.getsize(out)}}}
        gs = font.getGlyphSet()
        order = font.getGlyphOrder()
        upm = int(font["head"].unitsPerEm) if "head" in font else 1000
        cmap = font.getBestCmap() or {}
        hmtx = dict(font["hmtx"].metrics)
        asc = int(font["hhea"].ascent) if "hhea" in font else round(upm * 0.8)
        desc = int(font["hhea"].descent) if "hhea" in font else -round(upm * 0.2)
        family = _name(font, 1) or "Font"
        style = _name(font, 2) or "Regular"
        ps_name = "".join(c for c in f"{family}-{style}" if c.isalnum() or c == "-")[:63] or "Font-Regular"

        if target == "otf":
            charstrings = {}
            for gname in order:
                t2 = T2CharStringPen(hmtx[gname][0], gs)
                pen = Qu2CuPen(t2, max_err=tol, all_cubic=True)
                gs[gname].draw(pen)
                charstrings[gname] = t2.getCharString()
            fb = FontBuilder(upm, isTTF=False)
            fb.setupGlyphOrder(order)
            fb.setupCharacterMap(cmap)
            fb.setupCFF(psName=ps_name, fontInfo={"FullName": f"{family} {style}"},
                        charStringsDict=charstrings, privateDict={})
        else:
            glyf = {}
            for gname in order:
                tt = TTGlyphPen(gs)
                pen = Cu2QuPen(tt, max_err=tol, reverse_direction=True)
                gs[gname].draw(pen)
                glyf[gname] = tt.glyph()
            fb = FontBuilder(upm, isTTF=True)
            fb.setupGlyphOrder(order)
            fb.setupCharacterMap(cmap)
            fb.setupGlyf(glyf)

        fb.setupHorizontalMetrics(hmtx)
        fb.setupHorizontalHeader(ascent=asc, descent=desc)
        fb.setupNameTable({"familyName": family, "styleName": style})
        fb.setupOS2()
        fb.setupPost()
        fb.save(out)
        glyphs = len(order)
    return {"font": {"path": out, "format": target,
                     "props": {"format": target, "glyphs": glyphs, "converted": True,
                               "bytes": os.path.getsize(out)}}}


def instance_static(inp, s, out_dir):
    axes_raw = str(s.get("axes", "wght=400")).strip()
    coords = {}
    for pair in axes_raw.split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        k = k.strip()
        if k:
            coords[k] = float(v.strip())
    with TTFont(inp) as font:
        fmt = "otf" if ("CFF " in font or "CFF2" in font) else "ttf"
        out = os.path.join(out_dir, f"static.{fmt}")
        instantiated = False
        if "fvar" in font and coords:
            from fontTools.varLib import instancer
            valid_axes = {a.axisTag for a in font["fvar"].axes}
            filtered = {k: v for k, v in coords.items() if k in valid_axes}
            if filtered:
                inst = instancer.instantiateVariableFont(font, filtered)
                inst.flavor = None
                inst.save(out)
                instantiated = True
        if not instantiated:
            font.flavor = None
            font.save(out)
        glyphs = len(font.getGlyphOrder())
    return {"font": {"path": out, "format": fmt,
                     "props": {"format": fmt, "glyphs": glyphs, "instantiated": instantiated,
                               "bytes": os.path.getsize(out)}}}


HANDLERS = {
    "font.convert.web": convert_web,
    "font.convert.desktop": convert_desktop,
    "font.convert.outlines": convert_outlines,
    "font.convert.glyphs-to-svg": glyphs_to_svg,
    "font.edit.rename": edit_rename,
    "font.inspect.coverage": inspect_coverage,
    "font.inspect.metadata": inspect_metadata,
    "font.instance.static": instance_static,
    "font.subset.characters": subset_characters,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["font"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": fontTools.__version__,
            "bindings": [f"{k}@1" for k in HANDLERS]}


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
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid font file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
