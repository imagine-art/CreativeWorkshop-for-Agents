"""Shapely provider: speaks provider-protocol@1 for SVG vector path boolean operations."""
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

import shapely
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

PROVIDER = "shapely-svg"
SVG_NS = "http://www.w3.org/2000/svg"
NON_RENDERED = {"defs", "clipPath", "mask", "symbol", "marker", "pattern", "linearGradient", "radialGradient", "title", "desc", "metadata"}
PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
TRANSFORM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _local(tag):
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _mat_mul(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _apply_mat(mat, x, y):
    a, b, c, d, e, f = mat
    return (a * x + c * y + e, b * x + d * y + f)


def _parse_transform(attr):
    mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not attr:
        return mat
    for name, raw_args in TRANSFORM_RE.findall(attr):
        args = [float(x) for x in NUM_RE.findall(raw_args)]
        op = name.lower()
        if op == "translate" and args:
            tx = args[0]
            ty = args[1] if len(args) > 1 else 0.0
            step = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif op == "scale" and args:
            sx = args[0]
            sy = args[1] if len(args) > 1 else sx
            step = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif op == "rotate" and args:
            ang = math.radians(args[0])
            ca, sa = math.cos(ang), math.sin(ang)
            if len(args) >= 3:
                cx, cy = args[1], args[2]
                step = _mat_mul((1, 0, 0, 1, cx, cy), _mat_mul((ca, sa, -sa, ca, 0, 0), (1, 0, 0, 1, -cx, -cy)))
            else:
                step = (ca, sa, -sa, ca, 0.0, 0.0)
        elif op == "skewx" and args:
            step = (1.0, 0.0, math.tan(math.radians(args[0])), 1.0, 0.0, 0.0)
        elif op == "skewy" and args:
            step = (1.0, math.tan(math.radians(args[0])), 0.0, 1.0, 0.0, 0.0)
        elif op == "matrix" and len(args) >= 6:
            step = tuple(args[:6])
        else:
            continue
        mat = _mat_mul(mat, step)
    return mat


def _float_attr(el, name, default=0.0):
    raw = el.attrib.get(name)
    if not raw:
        return default
    m = NUM_RE.search(raw)
    return float(m.group(0)) if m else default


def _flatten_cubic(p0, p1, p2, p3, tol):
    chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    ctrl = (
        math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        + math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        + math.hypot(p3[0] - p2[0], p3[1] - p2[1])
    )
    steps = max(4, min(64, int(math.ceil(max(ctrl, chord) / max(tol, 0.05)))))
    pts = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _flatten_quad(p0, p1, p2, tol):
    c1 = (p0[0] + 2.0 / 3.0 * (p1[0] - p0[0]), p0[1] + 2.0 / 3.0 * (p1[1] - p0[1]))
    c2 = (p2[0] + 2.0 / 3.0 * (p1[0] - p2[0]), p2[1] + 2.0 / 3.0 * (p1[1] - p2[1]))
    return _flatten_cubic(p0, c1, c2, p2, tol)


def _flatten_arc(p0, rx, ry, x_rot_deg, large_arc, sweep, p1, tol):
    x1, y1 = p0
    x2, y2 = p1
    if rx == 0 or ry == 0 or (abs(x1 - x2) < 1e-9 and abs(y1 - y2) < 1e-9):
        return [p1]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(x_rot_deg % 360.0)
    cphi, sphi = math.cos(phi), math.sin(phi)
    dx2 = (x1 - x2) / 2.0
    dy2 = (y1 - y2) / 2.0
    x1p = cphi * dx2 + sphi * dy2
    y1p = -sphi * dx2 + cphi * dy2
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = max(0.0, rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = math.sqrt(num / den) if den > 1e-12 else 0.0
    if bool(large_arc) == bool(sweep):
        coef = -coef
    cxp = coef * (rx * y1p) / ry
    cyp = coef * -(ry * x1p) / rx
    cx = cphi * cxp - sphi * cyp + (x1 + x2) / 2.0
    cy = sphi * cxp + cphi * cyp + (y1 + y2) / 2.0

    def _vec_angle(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        ang = math.acos(max(-1.0, min(1.0, dot / mag))) if mag > 1e-12 else 0.0
        return -ang if (ux * vy - uy * vx) < 0 else ang

    vx, vy = (x1p - cxp) / rx, (y1p - cyp) / ry
    wx, wy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = _vec_angle(1.0, 0.0, vx, vy)
    dtheta = _vec_angle(vx, vy, wx, wy)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    arc_len = abs(dtheta) * max(rx, ry)
    steps = max(4, min(96, int(math.ceil(arc_len / max(tol, 0.05)))))
    pts = []
    for i in range(1, steps + 1):
        t = theta1 + dtheta * (i / steps)
        ct, st = math.cos(t), math.sin(t)
        x = cphi * (rx * ct) - sphi * (ry * st) + cx
        y = sphi * (rx * ct) + cphi * (ry * st) + cy
        pts.append((x, y))
    return pts


def _parse_path_rings(d, tol):
    tokens = PATH_TOKEN_RE.findall(d or "")
    rings = []
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    last_ctrl = None
    last_cmd = None
    ring = []
    i = 0
    cmd = None

    def _next_float():
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                if len(ring) >= 3:
                    rings.append(ring)
                ring = []
                cur = start
                last_ctrl = None
                last_cmd = cmd
                continue
        if cmd is None:
            break
        rel = cmd.islower()
        op = cmd.upper()

        if op == "M":
            x, y = _next_float(), _next_float()
            if rel:
                x, y = cur[0] + x, cur[1] + y
            if len(ring) >= 3:
                rings.append(ring)
            cur = start = (x, y)
            ring = [cur]
            last_ctrl = None
            cmd = "l" if rel else "L"
        elif op == "L":
            x, y = _next_float(), _next_float()
            if rel:
                x, y = cur[0] + x, cur[1] + y
            cur = (x, y)
            ring.append(cur)
            last_ctrl = None
        elif op == "H":
            x = _next_float()
            if rel:
                x = cur[0] + x
            cur = (x, cur[1])
            ring.append(cur)
            last_ctrl = None
        elif op == "V":
            y = _next_float()
            if rel:
                y = cur[1] + y
            cur = (cur[0], y)
            ring.append(cur)
            last_ctrl = None
        elif op == "C":
            x1, y1, x2, y2, x, y = (_next_float() for _ in range(6))
            if rel:
                x1, y1 = cur[0] + x1, cur[1] + y1
                x2, y2 = cur[0] + x2, cur[1] + y2
                x, y = cur[0] + x, cur[1] + y
            ring.extend(_flatten_cubic(cur, (x1, y1), (x2, y2), (x, y), tol))
            last_ctrl = (x2, y2)
            cur = (x, y)
        elif op == "S":
            x2, y2, x, y = (_next_float() for _ in range(4))
            if rel:
                x2, y2 = cur[0] + x2, cur[1] + y2
                x, y = cur[0] + x, cur[1] + y
            if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                x1, y1 = 2 * cur[0] - last_ctrl[0], 2 * cur[1] - last_ctrl[1]
            else:
                x1, y1 = cur
            ring.extend(_flatten_cubic(cur, (x1, y1), (x2, y2), (x, y), tol))
            last_ctrl = (x2, y2)
            cur = (x, y)
        elif op == "Q":
            x1, y1, x, y = (_next_float() for _ in range(4))
            if rel:
                x1, y1 = cur[0] + x1, cur[1] + y1
                x, y = cur[0] + x, cur[1] + y
            ring.extend(_flatten_quad(cur, (x1, y1), (x, y), tol))
            last_ctrl = (x1, y1)
            cur = (x, y)
        elif op == "T":
            x, y = _next_float(), _next_float()
            if rel:
                x, y = cur[0] + x, cur[1] + y
            if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                x1, y1 = 2 * cur[0] - last_ctrl[0], 2 * cur[1] - last_ctrl[1]
            else:
                x1, y1 = cur
            ring.extend(_flatten_quad(cur, (x1, y1), (x, y), tol))
            last_ctrl = (x1, y1)
            cur = (x, y)
        elif op == "A":
            rx, ry, rot = _next_float(), _next_float(), _next_float()
            large_arc, sweep = int(_next_float()), int(_next_float())
            x, y = _next_float(), _next_float()
            if rel:
                x, y = cur[0] + x, cur[1] + y
            ring.extend(_flatten_arc(cur, rx, ry, rot, large_arc, sweep, (x, y), tol))
            cur = (x, y)
            last_ctrl = None
        else:
            break
        last_cmd = cmd

    if len(ring) >= 3:
        rings.append(ring)
    return rings


def _signed_area(pts):
    area = 0.0
    for i, (x1, y1) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def _rings_to_geom(rings, mat, fill_rule="nonzero"):
    prepared = []
    for pts in rings:
        tpts = [_apply_mat(mat, x, y) for x, y in pts]
        if len(tpts) < 3:
            continue
        p = Polygon(tpts)
        if not p.is_valid:
            p = make_valid(p)
        if not p.is_empty and p.area > 1e-9:
            prepared.append((p, 1 if _signed_area(tpts) >= 0 else -1))
    if not prepared:
        return None
    if len(prepared) == 1:
        return prepared[0][0]

    rule = (fill_rule or "nonzero").strip().lower()
    if rule == "evenodd":
        result = prepared[0][0]
        for p, _orient in prepared[1:]:
            result = result.symmetric_difference(p)
        return make_valid(result) if not result.is_valid else result

    # Nonzero: same-wound nested rings stay filled; opposite-wound nested rings become holes.
    result = unary_union([p for p, _orient in prepared])
    prepared.sort(key=lambda item: item[0].area, reverse=True)
    for poly, orient in prepared:
        containers = [
            (other, other_orient)
            for other, other_orient in prepared
            if other.area > poly.area + 1e-9 and other.contains(poly.representative_point())
        ]
        if not containers:
            continue
        _parent, parent_orient = min(containers, key=lambda item: item[0].area)
        if parent_orient != orient:
            result = result.difference(poly)
    return make_valid(result) if not result.is_valid else result


def _fill_rule(el, inherited):
    raw = el.attrib.get("fill-rule")
    if not raw:
        style = el.attrib.get("style", "")
        match = re.search(r"(?:^|;)\s*fill-rule\s*:\s*([^;]+)", style)
        raw = match.group(1).strip() if match else inherited
    value = (raw or "nonzero").strip().lower()
    return "evenodd" if value == "evenodd" else "nonzero"


def _element_to_geom(el, mat, tol, fill_rule="nonzero"):
    tag = _local(el.tag)
    if tag == "rect":
        x = _float_attr(el, "x", 0.0)
        y = _float_attr(el, "y", 0.0)
        w = _float_attr(el, "width", 0.0)
        h = _float_attr(el, "height", 0.0)
        if w <= 0 or h <= 0:
            return None
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        return _rings_to_geom([pts], mat, fill_rule)
    if tag in ("circle", "ellipse"):
        cx = _float_attr(el, "cx", 0.0)
        cy = _float_attr(el, "cy", 0.0)
        if tag == "circle":
            rx = ry = _float_attr(el, "r", 0.0)
        else:
            rx = _float_attr(el, "rx", 0.0)
            ry = _float_attr(el, "ry", 0.0)
        if rx <= 0 or ry <= 0:
            return None
        circum = 2.0 * math.pi * max(rx, ry)
        steps = max(16, min(180, int(math.ceil(circum / max(tol, 0.05)))))
        pts = [(cx + rx * math.cos(2 * math.pi * k / steps), cy + ry * math.sin(2 * math.pi * k / steps)) for k in range(steps)]
        return _rings_to_geom([pts], mat, fill_rule)
    if tag in ("polygon", "polyline"):
        nums = [float(x) for x in NUM_RE.findall(el.attrib.get("points", ""))]
        pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
        return _rings_to_geom([pts], mat, fill_rule) if len(pts) >= 3 else None
    if tag == "path":
        rings = _parse_path_rings(el.attrib.get("d", ""), tol)
        return _rings_to_geom(rings, mat, fill_rule)
    return None


def _collect_shapes(el, parent_mat, tol, out, fill_rule="nonzero"):
    tag = _local(el.tag)
    if tag in NON_RENDERED:
        return
    mat = _mat_mul(parent_mat, _parse_transform(el.attrib.get("transform", "")))
    fill_rule = _fill_rule(el, fill_rule)
    if tag in ("path", "rect", "circle", "ellipse", "polygon", "polyline"):
        geom = _element_to_geom(el, mat, tol, fill_rule)
        if geom is not None and not geom.is_empty:
            style = {k: el.attrib[k] for k in ("fill", "stroke", "stroke-width", "opacity", "style") if k in el.attrib}
            out.append((geom, style))
    else:
        for child in el:
            _collect_shapes(child, mat, tol, out, fill_rule)


def _extract_polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-9 else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _fmt_num(val, precision):
    s = f"{val:.{precision}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _ring_to_d(coords, precision):
    pts = list(coords)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if not pts:
        return ""
    parts = [f"M {_fmt_num(pts[0][0], precision)} {_fmt_num(pts[0][1], precision)}"]
    for x, y in pts[1:]:
        parts.append(f"L {_fmt_num(x, precision)} {_fmt_num(y, precision)}")
    parts.append("Z")
    return " ".join(parts)


def _geom_to_path_d(geom, precision):
    polys = _extract_polygons(geom)
    segments = []
    for poly in polys:
        ext = _ring_to_d(poly.exterior.coords, precision)
        if ext:
            segments.append(ext)
        for hole in poly.interiors:
            hd = _ring_to_d(hole.coords, precision)
            if hd:
                segments.append(hd)
    return " ".join(segments)


OP_ALIASES = {
    "union": "union",
    "difference": "difference",
    "subtract": "difference",
    "intersection": "intersection",
    "intersect": "intersection",
    "exclusion": "exclusion",
    "exclude": "exclusion",
    "division": "division",
}


def _load_shapes(path, tol):
    if not path or not os.path.isfile(path):
        raise ValueError(f"input SVG file not found: {path}")
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        raise ValueError(f"invalid SVG XML: {exc}") from exc
    root = tree.getroot()
    shapes = []
    _collect_shapes(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), tol, shapes)
    if not shapes:
        raise ValueError("no closed vector shapes or paths found in SVG")
    return root, shapes


def path_boolean(inp, settings, out_dir, other=None):
    s = settings or {}
    requested = str(s.get("operation", "union")).strip().lower()
    op = OP_ALIASES.get(requested)
    if not op:
        raise ValueError(
            f"operation must be union, difference, intersection, exclusion, division, "
            f"or the subtract/intersect/exclude aliases; got {requested!r}"
        )

    tol = s.get("tolerance", 0.5)
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(float(tol)) or not (0.05 <= float(tol) <= 10.0):
        raise ValueError("tolerance must be a number between 0.05 and 10.0")
    tol = float(tol)

    precision = s.get("precision", 3)
    if isinstance(precision, bool) or not isinstance(precision, int) or not (1 <= precision <= 6):
        raise ValueError("precision must be an integer between 1 and 6")

    preserve_style = bool(s.get("preserve_style", True))

    root, shapes = _load_shapes(inp, tol)
    other_shapes = []
    if other:
        _other_root, other_shapes = _load_shapes(other, tol)

    geoms = [g for g, _ in shapes]
    first_style = shapes[0][1] if preserve_style else {}
    color = str(s.get("color", "") or "").strip()

    if other_shapes:
        left = unary_union(geoms)
        right = unary_union([g for g, _ in other_shapes])
        if op == "union":
            pieces = [unary_union([left, right])]
        elif op == "difference":
            pieces = [left.difference(right)]
        elif op == "intersection":
            pieces = [left.intersection(right)]
        elif op == "exclusion":
            pieces = [left.symmetric_difference(right)]
        else:
            pieces = [left.difference(right), left.intersection(right)]
        shapes = shapes + other_shapes
    elif op == "union":
        pieces = [unary_union(geoms)]
    elif op == "difference":
        base = geoms[0]
        pieces = [base.difference(unary_union(geoms[1:])) if len(geoms) > 1 else base]
    elif op == "intersection":
        cur = geoms[0]
        for g in geoms[1:]:
            cur = cur.intersection(g)
        pieces = [cur]
    elif op == "exclusion":
        cur = geoms[0]
        for g in geoms[1:]:
            cur = cur.symmetric_difference(g)
        pieces = [cur]
    else:  # division
        base = geoms[0]
        if len(geoms) == 1:
            pieces = [base]
        else:
            cutters = unary_union(geoms[1:])
            pieces = [base.difference(cutters), base.intersection(cutters)]

    ET.register_namespace("", SVG_NS)
    svg_attrib = {}
    for attr in ("width", "height", "viewBox"):
        if attr in root.attrib:
            svg_attrib[attr] = root.attrib[attr]

    out_root = ET.Element(f"{{{SVG_NS}}}svg", svg_attrib)
    total_area = 0.0
    output_paths = 0

    for piece in pieces:
        d = _geom_to_path_d(piece, precision)
        if not d:
            continue
        p_attrib = {"d": d, "fill-rule": "evenodd"}
        for k, v in first_style.items():
            p_attrib[k] = v
        if color and not preserve_style:
            p_attrib["fill"] = color
        elif "fill" not in p_attrib and "style" not in p_attrib:
            p_attrib["fill"] = color or "#000000"
        ET.SubElement(out_root, f"{{{SVG_NS}}}path", p_attrib)
        total_area += sum(poly.area for poly in _extract_polygons(piece))
        output_paths += 1

    out_path = os.path.join(out_dir, f"boolean-{op}.svg")
    xml_bytes = ET.tostring(out_root, encoding="utf-8", xml_declaration=True)
    with open(out_path, "wb") as fh:
        fh.write(xml_bytes)

    return {
        "vector": {
            "path": out_path,
            "format": "svg",
            "props": {
                "format": "svg",
                "operation": op,
                "input_shapes": len(shapes),
                "output_paths": output_paths,
                "area": round(total_area, 4),
                "bytes": len(xml_bytes),
            },
        }
    }


HANDLERS = {
    "vector.path.boolean": path_boolean,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    inputs = params["inputs"]
    inp = (inputs.get("vector") or next(iter(inputs.values())))["path"]
    other = (inputs.get("other") or {}).get("path")
    return {"outputs": HANDLERS[cap](inp, params.get("settings") or {}, params["output_dir"], other)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(shapely, "__version__", "2.1.2"),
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
            resp = _error(rid, "provider.unsupported", f"shapely-svg does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}",
                          "supply a valid SVG with closed shapes or paths and check boolean settings")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
