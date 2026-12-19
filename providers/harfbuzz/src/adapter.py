"""HarfBuzz provider: speaks provider-protocol@1 for text shaping and layout measurement."""
import importlib.metadata
import json
import os
import sys

import uharfbuzz as hb

PROVIDER = "harfbuzz"


def _shape(inp, text, font_size, direction):
    with open(inp, "rb") as f:
        data = f.read()
    blob = hb.Blob(data)
    face = hb.Face(blob)
    if not face.glyph_count:
        raise ValueError("font contains no readable glyphs")
    font = hb.Font(face)
    upm = face.upem or 1000
    scale = float(font_size) / float(upm)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    if direction in ("ltr", "rtl"):
        buf.direction = direction
    hb.shape(font, buf)
    infos = buf.glyph_infos
    positions = buf.glyph_positions or ()
    extents = font.get_font_extents(buf.direction)
    glyphs = []
    pen_x = 0.0
    for info, pos in zip(infos, positions):
        x_adv = pos.x_advance * scale
        y_adv = pos.y_advance * scale
        x_off = pos.x_offset * scale
        y_off = pos.y_offset * scale
        glyphs.append({
            "glyph_id": int(info.codepoint),
            "cluster": int(info.cluster),
            "x": round(pen_x + x_off, 3),
            "y": round(y_off, 3),
            "x_advance": round(x_adv, 3),
            "y_advance": round(y_adv, 3),
            "x_offset": round(x_off, 3),
            "y_offset": round(y_off, 3),
        })
        pen_x += x_adv
    asc = round(extents.ascender * scale, 3)
    desc = round(extents.descender * scale, 3)
    line_gap = round(extents.line_gap * scale, 3)
    line_height = round((extents.ascender - extents.descender + extents.line_gap) * scale, 3)
    return {
        "text": text,
        "font_size": float(font_size),
        "units_per_em": int(upm),
        "direction": str(buf.direction),
        "width": round(pen_x, 3),
        "height": max(0.0, line_height),
        "ascent": asc,
        "descent": desc,
        "line_gap": line_gap,
        "glyph_count": len(glyphs),
        "glyphs": glyphs,
    }


def shape_measure(inp, s, out_dir):
    text = str(s.get("text", "Hello world"))
    font_size = float(s.get("font_size", 32))
    direction = str(s.get("direction", "ltr")).lower()
    shaped = _shape(inp, text, font_size, direction)
    metrics = {k: v for k, v in shaped.items() if k != "glyphs"}
    out = os.path.join(out_dir, "metrics.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return {"metrics": {"path": out, "format": "json",
                        "props": {"width": metrics["width"], "height": metrics["height"],
                                  "glyph_count": metrics["glyph_count"]}}}


def shape_text(inp, s, out_dir):
    text = str(s.get("text", "Hello"))
    font_size = float(s.get("font_size", 32))
    direction = str(s.get("direction", "ltr")).lower()
    shaped = _shape(inp, text, font_size, direction)
    out = os.path.join(out_dir, "shaped.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(shaped, f, indent=2)
    return {"glyphs": {"path": out, "format": "json",
                       "props": {"width": shaped["width"], "glyph_count": shaped["glyph_count"],
                                 "direction": shaped["direction"]}}}


HANDLERS = {
    "font.shape.measure": shape_measure,
    "font.shape.text": shape_text,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["font"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("uharfbuzz")
    except Exception:
        ver = "0.57.0"
    return {"provider": PROVIDER, "upstream_version": ver,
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
            resp = _error(rid, "provider.unsupported", f"harfbuzz does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid font file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
