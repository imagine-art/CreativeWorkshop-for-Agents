"""scour provider: SVG minification, recoloring, and tight viewBox cropping."""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

from scour import scour as scour_mod

_SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _norm_hex(val):
    if not val:
        return ""
    s = val.strip().lower()
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3 and all(c in "0123456789abcdef" for c in h):
            return "#" + "".join(c * 2 for c in h)
        if len(h) == 6 and all(c in "0123456789abcdef" for c in h):
            return "#" + h
    return s


def _recolor_value(val, src_norm, dst_hex):
    cur = _norm_hex(val)
    if not cur or cur in ("none", "transparent", "currentcolor") or cur.startswith("url("):
        return val, False
    if not src_norm or cur == src_norm:
        return dst_hex, True
    return val, False


def _recolor_svg(svg_text, from_color, to_color):
    root = ET.fromstring(svg_text)
    src_norm = _norm_hex(from_color) if from_color else ""
    dst_hex = _norm_hex(to_color) or "#111111"
    changed = 0
    for elem in root.iter():
        for attr in ("fill", "stroke", "stop-color"):
            if attr in elem.attrib:
                new_val, did = _recolor_value(elem.attrib[attr], src_norm, dst_hex)
                if did:
                    elem.attrib[attr] = new_val
                    changed += 1
        style = elem.attrib.get("style")
        if style:
            parts = []
            style_changed = False
            for item in style.split(";"):
                if ":" not in item:
                    if item.strip():
                        parts.append(item)
                    continue
                k, v = item.split(":", 1)
                if k.strip().lower() in ("fill", "stroke", "stop-color"):
                    new_v, did = _recolor_value(v, src_norm, dst_hex)
                    if did:
                        v = new_v
                        changed += 1
                        style_changed = True
                parts.append(f"{k.strip()}:{v.strip()}")
            if style_changed:
                elem.attrib["style"] = ";".join(parts)
    if changed == 0 and not src_norm:
        root.attrib["fill"] = dst_hex
        changed = 1
    return ET.tostring(root, encoding="unicode", xml_declaration=False), changed


def _f(val, default=0.0):
    if val is None:
        return default
    m = _NUM_RE.search(str(val))
    return float(m.group(0)) if m else default


def _path_points(d):
    tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d or "")
    pts = []
    i = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
                continue
        if not cmd:
            break
        u = cmd.upper()
        rel = cmd.islower()
        try:
            if u in ("M", "L", "T"):
                x, y = float(tokens[i]), float(tokens[i + 1])
                i += 2
                cx, cy = (cx + x, cy + y) if rel else (x, y)
                if u == "M":
                    sx, sy = cx, cy
                    cmd = "l" if rel else "L"
                pts.append((cx, cy))
            elif u == "H":
                x = float(tokens[i])
                i += 1
                cx = cx + x if rel else x
                pts.append((cx, cy))
            elif u == "V":
                y = float(tokens[i])
                i += 1
                cy = cy + y if rel else y
                pts.append((cx, cy))
            elif u == "C":
                vals = [float(tokens[i + k]) for k in range(6)]
                i += 6
                for k in (0, 2, 4):
                    px, py = (cx + vals[k], cy + vals[k + 1]) if rel else (vals[k], vals[k + 1])
                    pts.append((px, py))
                cx, cy = pts[-1]
            elif u in ("S", "Q"):
                vals = [float(tokens[i + k]) for k in range(4)]
                i += 4
                for k in (0, 2):
                    px, py = (cx + vals[k], cy + vals[k + 1]) if rel else (vals[k], vals[k + 1])
                    pts.append((px, py))
                cx, cy = pts[-1]
            elif u == "A":
                x, y = float(tokens[i + 5]), float(tokens[i + 6])
                i += 7
                cx, cy = (cx + x, cy + y) if rel else (x, y)
                pts.append((cx, cy))
            else:
                i += 1
        except (IndexError, ValueError):
            break
    return pts


def _crop_svg(svg_text, padding):
    root = ET.fromstring(svg_text)
    xs, ys = [], []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag == "rect":
            x, y = _f(elem.attrib.get("x")), _f(elem.attrib.get("y"))
            w, h = _f(elem.attrib.get("width")), _f(elem.attrib.get("height"))
            if w > 0 and h > 0:
                xs.extend([x, x + w])
                ys.extend([y, y + h])
        elif tag == "circle":
            cx, cy, r = _f(elem.attrib.get("cx")), _f(elem.attrib.get("cy")), _f(elem.attrib.get("r"))
            if r > 0:
                xs.extend([cx - r, cx + r])
                ys.extend([cy - r, cy + r])
        elif tag == "ellipse":
            cx, cy = _f(elem.attrib.get("cx")), _f(elem.attrib.get("cy"))
            rx, ry = _f(elem.attrib.get("rx")), _f(elem.attrib.get("ry"))
            if rx > 0 and ry > 0:
                xs.extend([cx - rx, cx + rx])
                ys.extend([cy - ry, cy + ry])
        elif tag == "line":
            xs.extend([_f(elem.attrib.get("x1")), _f(elem.attrib.get("x2"))])
            ys.extend([_f(elem.attrib.get("y1")), _f(elem.attrib.get("y2"))])
        elif tag in ("polygon", "polyline"):
            nums = [float(n) for n in _NUM_RE.findall(elem.attrib.get("points", ""))]
            xs.extend(nums[0::2])
            ys.extend(nums[1::2])
        elif tag == "path":
            for px, py in _path_points(elem.attrib.get("d", "")):
                xs.append(px)
                ys.append(py)
    if xs and ys:
        min_x, max_x = min(xs) - padding, max(xs) + padding
        min_y, max_y = min(ys) - padding, max(ys) + padding
        w = max(1.0, max_x - min_x)
        h = max(1.0, max_y - min_y)
        root.attrib["viewBox"] = f"{min_x:g} {min_y:g} {w:g} {h:g}"
        root.attrib["width"] = f"{w:g}"
        root.attrib["height"] = f"{h:g}"
    return ET.tostring(root, encoding="unicode", xml_declaration=False), root.attrib.get("viewBox", "")


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["vector"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]
    with open(src, encoding="utf-8", errors="replace") as f:
        svg_text = f.read()

    if cap == "vector.svg.optimize@1":
        opts = scour_mod.generateDefaultOptions()
        opts.digits = int(s.get("precision", 4))
        opts.strip_comments = bool(s.get("strip_comments", True))
        opts.remove_metadata = True
        opts.strip_ids = False
        opts.shorten_ids = bool(s.get("shorten_ids", False))
        opts.enable_viewboxing = True
        opts.indent_type = "none"
        opts.newlines = False
        optimized = scour_mod.scourString(svg_text, options=opts)
        out = os.path.join(out_dir, "optimized.svg")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(optimized)
        return {"outputs": {"vector": {"path": out, "format": "svg",
                                       "props": {"bytes_in": len(svg_text.encode("utf-8")),
                                                 "bytes_out": os.path.getsize(out)}}}}

    if cap == "vector.svg.recolor@1":
        out_svg, count = _recolor_svg(svg_text, str(s.get("from_color", "")), str(s.get("to_color", "#111111")))
        out = os.path.join(out_dir, "recolored.svg")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(out_svg)
        return {"outputs": {"vector": {"path": out, "format": "svg", "props": {"replaced": count}}}}

    if cap == "vector.svg.crop-to-content@1":
        out_svg, vb = _crop_svg(svg_text, float(s.get("padding", 0.0)))
        out = os.path.join(out_dir, "cropped.svg")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(out_svg)
        return {"outputs": {"vector": {"path": out, "format": "svg", "props": {"viewBox": vb}}}}

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'scour', "upstream_version": '0.38.2', "bindings": ['vector.svg.optimize@1', 'vector.svg.recolor@1', 'vector.svg.crop-to-content@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "scour.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
