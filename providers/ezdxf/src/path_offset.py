"""Offset (outset/inset) SVG vector paths using usvg and Shapely."""
import math
import os
import re
import xml.sax.saxutils as saxutils

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

import artwork

SVG = artwork.SVG
JOIN_STYLES = {"round": "round", "miter": "mitre", "bevel": "bevel"}


def _parse_viewbox(root):
    vb = root.get("viewBox")
    if vb:
        parts = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", vb)]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return tuple(parts)
    def _num(val, fallback=100.0):
        m = re.search(r"[-+]?\d*\.?\d+", str(val or ""))
        return float(m.group(0)) if m else fallback
    return (0.0, 0.0, _num(root.get("width"), 100.0), _num(root.get("height"), 100.0))


def _collect_paths(node, matrix, inherited_fill, inherited_stroke, inherited_sw, out):
    tag = node.tag
    if tag in (f"{SVG}defs", f"{SVG}clipPath", f"{SVG}mask", f"{SVG}metadata"):
        return
    m = artwork._times(matrix, artwork._matrix(node))
    fill = node.get("fill", inherited_fill)
    stroke = node.get("stroke", inherited_stroke)
    sw = node.get("stroke-width", inherited_sw)

    if tag == f"{SVG}path" and node.get("d"):
        out.append((node, m, fill, stroke, sw))
        return

    for child in node:
        _collect_paths(child, m, fill, stroke, sw, out)


def _path_to_geometry(node, matrix, fill, stroke, sw, tolerance):
    contours = artwork._contours(node, matrix, tolerance)
    if not contours:
        return None

    has_fill = fill not in (None, "none", "transparent")
    has_stroke = stroke not in (None, "none", "transparent")

    geoms = []
    if has_fill or not has_stroke:
        even_odd = (node.get("fill-rule") or "nonzero").strip().lower() == "evenodd"
        area = artwork.filled([pts for pts, _ in contours], even_odd)
        if not area.is_empty:
            geoms.append(area)

    if has_stroke and not geoms:
        try:
            stroke_w = max(float(sw or 1.0), 0.1)
        except ValueError:
            stroke_w = 1.0
        for pts, closed in contours:
            if len(pts) >= 2:
                if closed and len(pts) >= 3:
                    pts = np.vstack([pts, pts[0]])
                ls = LineString(pts)
                if not ls.is_empty:
                    geoms.append(ls.buffer(stroke_w / 2.0, cap_style="round", join_style="round"))

    if not geoms:
        return None
    combined = unary_union(geoms)
    if not combined.is_valid:
        combined = shapely.make_valid(combined)
    return combined if not combined.is_empty else None


def _extract_polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-9 else []
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if p.area > 1e-9]
    if hasattr(geom, "geoms"):
        res = []
        for g in geom.geoms:
            res.extend(_extract_polygons(g))
        return res
    return []


def _fmt(val):
    s = f"{val:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _ring_to_d(coords):
    pts = list(coords)
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 3:
        return ""
    parts = [f"M{_fmt(pts[0][0])} {_fmt(pts[0][1])}"]
    for x, y in pts[1:]:
        parts.append(f"L{_fmt(x)} {_fmt(y)}")
    parts.append("Z")
    return "".join(parts)


def _geom_to_svg_d(geom):
    subpaths = []
    for poly in _extract_polygons(geom):
        ext = _ring_to_d(poly.exterior.coords)
        if ext:
            subpaths.append(ext)
        for interior in poly.interiors:
            hole = _ring_to_d(interior.coords)
            if hole:
                subpaths.append(hole)
    return " ".join(subpaths)


def _safe_color(val, fallback):
    if not val or val in ("none", "transparent") or val.startswith("url("):
        return fallback
    return val


def offset_svg(inp, settings, output_dir):
    distance = float(settings.get("distance", 4.0))
    if not (-500.0 <= distance <= 500.0):
        raise ValueError("distance must be between -500.0 and 500.0")

    join = str(settings.get("join", "round"))
    if join not in JOIN_STYLES:
        raise ValueError(f"join must be one of {', '.join(JOIN_STYLES)}")

    miter_limit = float(settings.get("miter_limit", 4.0))
    if not (1.0 <= miter_limit <= 50.0):
        raise ValueError("miter_limit must be between 1.0 and 50.0")

    merge = bool(settings.get("merge", False))
    keep_original = bool(settings.get("keep_original", False))
    expand_viewbox = bool(settings.get("expand_viewbox", True))

    root = artwork.simplify(inp, output_dir)
    vx, vy, vw, vh = _parse_viewbox(root)
    tolerance = max(min(vw, vh) / 2000.0, 0.05)

    collected = []
    _collect_paths(root, artwork.IDENTITY, "#000000", "none", "1", collected)
    if not collected:
        raise ValueError("this SVG contains no vector paths to offset")

    items = []
    for node, matrix, fill, stroke, sw in collected:
        geom = _path_to_geometry(node, matrix, fill, stroke, sw, tolerance)
        if geom is not None:
            color = _safe_color(fill, _safe_color(stroke, "#000000"))
            items.append((geom, color))

    if not items:
        raise ValueError("this SVG contains no valid geometry to offset")

    quad_segs = 16 if join == "round" else 8
    offset_items = []
    eroded_count = 0

    for geom, color in items:
        if distance == 0.0:
            buf = geom
        else:
            buf = geom.buffer(
                distance,
                quad_segs=quad_segs,
                join_style=JOIN_STYLES[join],
                mitre_limit=miter_limit,
            )
            if not buf.is_valid:
                buf = shapely.make_valid(buf)
        if buf.is_empty:
            eroded_count += 1
        else:
            offset_items.append((buf, color))

    if not offset_items and not keep_original:
        raise ValueError(
            f"inset distance {distance} completely eroded all shapes; try a smaller negative distance"
        )

    if merge and offset_items:
        merged = unary_union([g for g, _ in offset_items])
        if not merged.is_valid:
            merged = shapely.make_valid(merged)
        offset_items = [(merged, offset_items[0][1])]

    # Compute bounds to optionally expand viewBox on positive outset.
    minx, miny, maxx, maxy = vx, vy, vx + vw, vy + vh
    if expand_viewbox and distance > 0:
        all_geoms = [g for g, _ in offset_items]
        if keep_original:
            all_geoms.extend(g for g, _ in items)
        for g in all_geoms:
            bx0, by0, bx1, by1 = g.bounds
            minx = min(minx, bx0)
            miny = min(miny, by0)
            maxx = max(maxx, bx1)
            maxy = max(maxy, by1)
        pad = max(distance * 0.1, 1.0)
        if minx < vx or miny < vy or maxx > vx + vw or maxy > vy + vh:
            minx -= pad
            miny -= pad
            maxx += pad
            maxy += pad

    out_w = maxx - minx
    out_h = maxy - miny

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_fmt(out_w)}" height="{_fmt(out_h)}" '
        f'viewBox="{_fmt(minx)} {_fmt(miny)} {_fmt(out_w)} {_fmt(out_h)}">'
    ]

    if offset_items:
        lines.append('  <g id="offset-paths">')
        for geom, color in offset_items:
            d = _geom_to_svg_d(geom)
            if d:
                fill_attr = saxutils.quoteattr(color)
                if keep_original:
                    lines.append(f'    <path d="{d}" fill={fill_attr} fill-opacity="0.35" fill-rule="evenodd"/>')
                else:
                    lines.append(f'    <path d="{d}" fill={fill_attr} fill-rule="evenodd"/>')
        lines.append("  </g>")

    if keep_original:
        lines.append('  <g id="original-paths">')
        for geom, color in items:
            d = _geom_to_svg_d(geom)
            if d:
                fill_attr = saxutils.quoteattr(color)
                lines.append(f'    <path d="{d}" fill={fill_attr} fill-rule="evenodd"/>')
        lines.append("  </g>")

    lines.append("</svg>")
    out_path = os.path.join(output_dir, "offset.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    input_area = sum(g.area for g, _ in items)
    output_area = sum(g.area for g, _ in offset_items)

    return {
        "vector": {
            "path": out_path,
            "format": "svg",
            "props": {
                "distance": distance,
                "join": join,
                "input_shapes": len(items),
                "output_shapes": len(offset_items),
                "eroded_shapes": eroded_count,
                "input_area": round(float(input_area), 3),
                "output_area": round(float(output_area), 3),
                "width": round(float(out_w), 3),
                "height": round(float(out_h), 3),
                "bytes": os.path.getsize(out_path),
            },
        }
    }
