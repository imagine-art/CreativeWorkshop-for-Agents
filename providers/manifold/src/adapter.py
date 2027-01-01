"""Manifold provider: speaks provider-protocol@1 and turns SVG artwork into solid 3D models."""
import importlib.metadata
import json
import os
import re
import sys

import numpy as np
from manifold3d import Manifold, OpType

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
import artwork  # noqa: E402
import cutter  # noqa: E402
import shadows  # noqa: E402
import solid  # noqa: E402

PROVIDER = "manifold"


def _color(text, setting="base_color"):
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        raise ValueError(f"{setting} {text!r} is not a hex colour such as #1a1a1a")
    return artwork.rgb(text)


def _hex(color):
    return "#{:02x}{:02x}{:02x}".format(*color)


def convert_mesh(inputs, s, out_dir):
    inp = inputs["vector"]["path"]
    fmt, style, base = s.get("format", "glb"), s.get("layers", "raised"), s.get("base", "none")
    areas, tolerance, notes = artwork.read(inp, out_dir, s.get("background", "keep"))

    # Millimetres, centred, with y up instead of down. The back lies on z = 0 and the picture faces +z:
    # it stands facing the viewer where y is up, and lies face up on the plate where z is up.
    whole = artwork.join(area for area, _, _ in areas)
    x0, y0, x1, y1 = whole.bounds()
    scale = float(s.get("size", 100)) / max(x1 - x0, y1 - y0)
    fine = tolerance * scale
    place = ((scale, 0, -scale * (x0 + x1) / 2), (0, -scale, scale * (y0 + y1) / 2))
    areas = [(area.transform(place), color, layer) for area, color, layer in areas]
    whole = solid.clean(solid.closed(whole.transform(place), fine / 4), fine)
    if style == "outline":
        color = max(areas, key=lambda entry: entry[0].area())[1]
        areas = [(solid.clean(solid.outer(whole), fine), color, 0)]
    elif style == "flat":
        flat = {}
        for area, color, _ in areas:
            flat.setdefault(color, []).append(area)
        areas = [(artwork.join(parts), color, 0) for color, parts in flat.items()]
    areas.sort(key=lambda entry: (entry[2], entry[1]))

    depth, step = float(s.get("depth", 4)), float(s.get("step", 1))
    floor, bodies = 0.0, []                 # (colour, area, bottom, top)
    if base != "none":
        floor = float(s.get("base_depth", 2))
        color = _color(s.get("base_color", "#ffffff"))
        slab = solid.plate(solid.outer(whole), base, float(s.get("base_margin", 4)), fine)
        bodies.append((color, slab, 0.0, floor))

    if fmt == "stl":
        # One solid. Each level reaches down to the back and holds every level above it, so nothing is left hollow.
        for level in sorted({layer for _, _, layer in areas}):
            tier = solid.closed(artwork.join(area for area, _, layer in areas if layer >= level), fine / 4)
            bodies.append((None, solid.clean(tier, fine), 0.0, floor + depth + level * step))
        pieces = [solid.extrude(area, low, high) for _, area, low, high in bodies if not area.is_empty()]
        solids = [(None, Manifold.batch_boolean(pieces, OpType.Add))]
    else:
        bodies += [(color, solid.clean(area, fine), floor, floor + depth + layer * step) for area, color, layer in areas]
        by_color = {}
        for color, area, low, high in bodies:
            if area.is_empty():
                continue
            by_color.setdefault(color, []).append(solid.extrude(area, low, high))
        solids = [(color, Manifold.batch_boolean(group, OpType.Add)) for color, group in by_color.items()]

    parts = [("model" if color is None else _hex(color), color, solid.triangles(body))
             for color, body in solids if not body.is_empty()]
    if not parts:
        raise ValueError("every shape in this SVG is too thin to stand as a solid")
    path = solid.write(out_dir, fmt, parts)
    pieces = 1 if base != "none" else len(whole.decompose())
    if pieces > 1 and fmt != "glb":
        notes.append(f"The model is in {pieces} separate pieces. Set base to contour or rectangle to hold them together")
    corners = np.concatenate([points for _, _, (points, _) in parts])
    width, height, thickness = (round(float(v), 3) for v in np.ptp(corners, axis=0))
    props = {"width_mm": width, "height_mm": height, "depth_mm": thickness,
             "colors": [name for name, color, _ in parts if color is not None], "pieces": pieces,
             "faces": sum(len(faces) for _, _, (_, faces) in parts), "format": fmt, "bytes": os.path.getsize(path)}
    if notes:
        props["warnings"] = notes
    return {"mesh": {"path": path, "format": fmt, "props": props}}


def shadow_sculpture(inputs, s, out_dir):
    fmt, color = s.get("format", "stl"), _color(s.get("color", "#d8d8d8"), "color")
    names = [name for name in shadows.VIEWS if inputs.get(name)]
    if len(names) < 2:
        raise ValueError("one picture is not enough. Give a side picture, a top picture or both")
    pictures, notes, finest = {}, [], 0.0
    for name in names:
        area, tolerance, remarks = shadows.silhouette(inputs[name]["path"], out_dir, s.get("white", "open"))
        pictures[name] = area
        finest = max(finest, tolerance / max(np.ptp(np.reshape(area.bounds(), (2, 2)), axis=0)))
        notes += [f"{name}: {remark}" for remark in remarks]

    changes = {}
    if len(names) == 3 and s.get("arrange", "auto") == "auto":
        pictures, changes = shadows.arrange(pictures)
    pictures, box, stretch = shadows.place(pictures, float(s.get("size", 80)))
    fine = finest * max(box)
    body = shadows.shared(pictures, box)
    if body.is_empty():
        raise ValueError("these pictures share no solid at all. Choose pictures with fewer gaps")
    pieces = [piece for piece in body.decompose() if piece.volume() > fine ** 3]
    found = len(pieces)
    if s.get("spare_pieces", "remove") == "remove" and found > 1:
        pieces = shadows.needed(pieces, names, fine)
    body = Manifold.batch_boolean(pieces, OpType.Add)
    casts = {name: shadows.cast(body, name) for name in names}
    kept = {name: shadows.share(pictures[name], casts[name]) for name in names}

    base = s.get("base", "auto")
    based = base == "plate" or base == "auto" and len(pieces) > 1
    if based:
        body = shadows.plate(body, box, float(s.get("base_depth", 2)))
    loose = len(body.decompose())

    for name, change in changes.items():
        notes.append(f"The {name} picture was {change}, because the three pictures keep more of their shapes that way"
                     + (". Its shadow reads correctly from the opposite side" if change == "mirrored" else ""))
    if not 0.8 <= stretch <= 1.25:
        notes.append(f"The top picture was stretched to {stretch:.2f} times its own proportions to fit the other two")
    for name, percent in kept.items():
        if percent < 98:
            notes.append(f"The {name} shadow shows {percent}% of its picture. The other pictures leave no material for "
                         "the rest, which is red in the shadows file")
    if loose > 1:
        notes.append(f"The object is in {loose} separate pieces"
                     + (", so some would hang in the air. Join the shapes in the pictures" if based
                        else ". Set base to plate to hold them together"))

    if fmt == "glb":                        # up is y in GLB files and z in the others
        body = body.transform([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0]])
    path = solid.write(out_dir, fmt, [("sculpture", color, solid.triangles(body))])
    proof = os.path.join(out_dir, "shadows.svg")
    shadows.sheet(proof, pictures, casts, box, fine)
    width, depth, height = (round(float(v), 3) for v in box)
    props = {"width_mm": width, "depth_mm": depth, "height_mm": height, "shadow_match_percent": kept,
             "arrangement": {name: changes.get(name, "as drawn") for name in names},
             "pieces": loose, "spare_pieces_removed": found - len(pieces), "base": based,
             "volume_cm3": round(body.volume() / 1000, 3), "faces": body.num_tri(), "format": fmt,
             "bytes": os.path.getsize(path)}
    if notes:
        props["warnings"] = notes
    return {"mesh": {"path": path, "format": fmt, "props": props},
            "shadows": {"path": proof, "format": "svg", "props": {"shadow_match_percent": kept}}}


def cookie_cutter(inputs, s, out_dir):
    fmt, style = s.get("format", "stl"), s.get("stamp", "lines")
    size, border, line = float(s.get("size", 80)), float(s.get("border", 3)), float(s.get("line", 1.2))
    height, wall, edge = float(s.get("height", 15)), float(s.get("wall", 1.2)), float(s.get("edge", 0.5))
    if edge > wall:
        raise ValueError("the cutting edge is thicker than the wall. Make edge smaller or wall larger")
    if size - 2 * border < 10:
        raise ValueError("the border leaves less than 10 mm for the artwork. Make size larger or border smaller")
    areas, tolerance, notes = artwork.read(inputs["vector"]["path"], out_dir, s.get("background", "keep"))

    whole = artwork.join(area for area, _, _ in areas)
    x0, y0, x1, y1 = whole.bounds()
    scale = (size - 2 * border) / max(x1 - x0, y1 - y0)
    fine = tolerance * scale
    # The cutter is used upside down, which mirrors it. SVG has y down and the model y up, so x is turned round here.
    place = ((-scale, 0, scale * (x0 + x1) / 2), (0, -scale, scale * (y0 + y1) / 2))
    areas = [(area.transform(place), color, layer) for area, color, layer in areas]
    whole = solid.closed(whole.transform(place), fine)
    shape = cutter.outline(whole, border, fine)
    if shape.is_empty():
        raise ValueError("the artwork is too thin for a cookie. Use a larger border")
    if cutter.slim(shape):
        notes.append(f"Some parts of the cookie are narrower than {cutter.SLIM:g} mm and may break off. Use a larger size or border")

    bodies = [("cutter", "#7c9cbf", cutter.cutter(shape, height, wall, edge, fine))]
    drawn = cutter.ridges(areas, shape, style, line, fine) if style != "none" else None
    if drawn is not None and drawn.is_empty():
        notes.append("There is nothing inside the outline to press in, so there is no stamp")
    elif drawn is not None:
        bodies.append(("stamp", "#e0a458", cutter.stamp(shape, drawn, fine)))
        placed = cutter.beside(bodies[0][2], bodies[1][2])
        bodies = [(name, color, body) for (name, color, _), body in zip(bodies, placed)]
    x0, y0, x1, y1 = shape.bounds()
    together = Manifold.batch_boolean([body for _, _, body in bodies], OpType.Add)
    a0, b0, _, a1, b1, _ = together.bounding_box()
    if fmt == "stl":
        parts = [("model", None, solid.triangles(together))]
    else:
        parts = [(name, _color(color), solid.triangles(body)) for name, color, body in bodies]
    path = solid.write(out_dir, fmt, parts)
    props = {"cookie_mm": [round(x1 - x0, 1), round(y1 - y0, 1)], "plate_mm": [round(a1 - a0, 1), round(b1 - b0, 1)],
             "height_mm": height, "parts": [name for name, _, _ in bodies], "plastic_cm3": round(together.volume() / 1000, 1),
             "faces": sum(len(faces) for _, _, (_, faces) in parts), "format": fmt, "bytes": os.path.getsize(path)}
    if notes:
        props["warnings"] = notes
    return {"mesh": {"path": path, "format": fmt, "props": props}}


HANDLERS = {"vector.convert.mesh": convert_mesh, "vector.convert.cookie-cutter": cookie_cutter, "vector.convert.shadow-sculpture": shadow_sculpture}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"], params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": importlib.metadata.version("manifold3d"),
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
            resp = _error(rid, "provider.unsupported", f"manifold does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is an SVG with filled or stroked shapes")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
