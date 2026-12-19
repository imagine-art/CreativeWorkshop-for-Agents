"""trimesh provider: speaks provider-protocol@1 for 3D mesh inspection, measurement, repair, and transform."""
import json
import math
import os
import sys

import trimesh

PROVIDER = "trimesh"


def _load_mesh(path):
    loaded = trimesh.load(path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError("3D scene contains no mesh geometry")
        loaded = trimesh.util.concatenate(geoms)
    return loaded


def _export_mesh(mesh, out_dir, fmt):
    out = os.path.join(out_dir, f"mesh.{fmt}")
    mesh.export(out, file_type=fmt)
    return {"mesh": {"path": out, "format": fmt,
                     "props": {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
                               "watertight": bool(mesh.is_watertight), "format": fmt,
                               "bytes": os.path.getsize(out)}}}


def analyze_inspect(inp, s, out_dir):
    mesh = _load_mesh(inp)
    bounds = [[round(float(x), 6) for x in row] for row in mesh.bounds.tolist()]
    extents = [round(float(x), 6) for x in mesh.extents.tolist()]
    report = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "edges": len(mesh.edges_unique),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "euler_number": int(mesh.euler_number),
        "bounds_min": bounds[0],
        "bounds_max": bounds[1],
        "extents": extents,
    }
    out = os.path.join(out_dir, "inspect.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"report": {"path": out, "format": "json",
                       "props": {"vertices": report["vertices"], "faces": report["faces"],
                                 "is_watertight": report["is_watertight"]}}}


def analyze_measure(inp, s, out_dir):
    mesh = _load_mesh(inp)
    extents = [round(float(x), 6) for x in mesh.extents.tolist()]
    com = [round(float(x), 6) for x in mesh.center_mass.tolist()] if mesh.is_volume else [
        round(float(x), 6) for x in mesh.centroid.tolist()
    ]
    data = {
        "surface_area": round(float(mesh.area), 6),
        "volume": round(float(mesh.volume), 6) if mesh.is_volume else None,
        "extents": {"x": extents[0], "y": extents[1], "z": extents[2]},
        "center_of_mass": com,
        "is_volume": bool(mesh.is_volume),
    }
    out = os.path.join(out_dir, "measurements.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"measurements": {"path": out, "format": "json",
                             "props": {"surface_area": data["surface_area"], "volume": data["volume"]}}}


def mesh_repair(inp, s, out_dir):
    fmt = s.get("format", "glb")
    mesh = _load_mesh(inp)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    trimesh.repair.fill_holes(mesh)
    trimesh.repair.fix_normals(mesh)
    return _export_mesh(mesh, out_dir, fmt)


def mesh_transform(inp, s, out_dir):
    fmt = s.get("format", "glb")
    mesh = _load_mesh(inp)
    if s.get("center", True):
        mesh.apply_translation(-mesh.bounding_box.centroid)
    scale = float(s.get("scale", 1.0))
    if scale != 1.0:
        mesh.apply_scale(scale)
    for axis_name, vec in (("rotate_x", [1, 0, 0]), ("rotate_y", [0, 1, 0]), ("rotate_z", [0, 0, 1])):
        deg = float(s.get(axis_name, 0))
        if deg != 0:
            mat = trimesh.transformations.rotation_matrix(math.radians(deg), vec)
            mesh.apply_transform(mat)
    if s.get("floor", False):
        min_y = float(mesh.bounds[0][1])
        mesh.apply_translation([0.0, -min_y, 0.0])
    return _export_mesh(mesh, out_dir, fmt)


def format_convert(inp, s, out_dir):
    fmt = str(s.get("format", "glb")).lower()
    mesh = _load_mesh(inp)
    return _export_mesh(mesh, out_dir, fmt)


HANDLERS = {
    "3d.analyze.inspect": analyze_inspect,
    "3d.analyze.measure": analyze_measure,
    "3d.format.convert": format_convert,
    "3d.mesh.repair": mesh_repair,
    "3d.mesh.transform": mesh_transform,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["mesh"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": trimesh.__version__,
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
            resp = _error(rid, "provider.unsupported", f"trimesh does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid 3D mesh")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
