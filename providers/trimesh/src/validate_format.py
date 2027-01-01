"""Check a glTF or GLB model for structural problems and report them as JSON.

The checks read the container and the glTF JSON directly, then load the model to look at its
triangles. Other mesh formats skip the glTF checks and only get the geometry checks.
"""
import base64
import json
import math
import os
import struct
from urllib.parse import unquote

import numpy as np
import trimesh

GLB_MAGIC = b"glTF"
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
COMPONENT_BYTES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
INDEX_TYPES = (5121, 5123, 5125)
QUANTIZED_POSITION_TYPES = (5120, 5121, 5122, 5123, 5126)
LISTED = 20          # how many face or vertex numbers a message names before it says "and more"


class Report:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, code, message, where=None):
        self.errors.append({"code": code, "message": message, **({"where": where} if where else {})})

    def warn(self, code, message, where=None):
        self.warnings.append({"code": code, "message": message, **({"where": where} if where else {})})


def _numbers(values):
    shown = ", ".join(str(int(v)) for v in values[:LISTED])
    return shown + (f" and {len(values) - LISTED} more" if len(values) > LISTED else "")


def _is_index(value, size):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < size


def _read_glb(data, report):
    """Return the JSON document and the binary chunk of a GLB file, or None when it cannot be read."""
    if len(data) < 12:
        report.error("glb.truncated", "the file is shorter than the 12-byte GLB header")
        return None, None
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        report.error("glb.magic", "the file does not start with the GLB signature")
        return None, None
    if version != 2:
        report.error("glb.version", f"GLB version is {version}, only version 2 is supported")
        return None, None
    if length != len(data):
        report.error("glb.length", f"the header says {length} bytes, the file has {len(data)}")
    end = min(length, len(data))
    chunks, offset = [], 12
    while offset < end:
        if offset + 8 > end:
            report.error("glb.chunk-header", f"a chunk header at byte {offset} is cut off")
            break
        size, kind = struct.unpack_from("<II", data, offset)
        if size % 4:
            report.warn("glb.chunk-alignment", f"chunk at byte {offset} has length {size}, not a multiple of 4")
        if offset + 8 + size > end:
            report.error("glb.chunk-bounds", f"chunk at byte {offset} runs past the end of the file")
            break
        chunks.append((kind, data[offset + 8:offset + 8 + size]))
        offset += 8 + size
    if not chunks or chunks[0][0] != JSON_CHUNK:
        report.error("glb.json-chunk", "the first chunk of a GLB must be the JSON chunk")
        return None, None
    binary = None
    for position, (kind, body) in enumerate(chunks[1:], 1):
        if kind == BIN_CHUNK and binary is None and position == 1:
            binary = body
        elif kind == BIN_CHUNK:
            report.error("glb.bin-chunk", "a GLB may hold only one binary chunk, right after the JSON")
        else:
            report.warn("glb.unknown-chunk", f"chunk {position} has unknown type 0x{kind:08X} and is skipped")
    return _parse_json(chunks[0][1], report), binary


def _parse_json(raw, report):
    try:
        doc = json.loads(raw.decode("utf-8").rstrip(" \t\r\n\0"))
    except (UnicodeDecodeError, ValueError) as exc:
        report.error("gltf.json", f"the JSON cannot be read: {exc}")
        return None
    if not isinstance(doc, dict):
        report.error("gltf.json", "the JSON root must be an object")
        return None
    return doc


def _sniff(path):
    with open(path, "rb") as f:
        head = f.read(4)
    if head == GLB_MAGIC:
        return "glb"
    if head.lstrip()[:1] in (b"{", b"\xef") or os.path.splitext(path)[1].lower() == ".gltf":
        return "gltf"
    return os.path.splitext(path)[1].lower().lstrip(".") or "unknown"


def _load_buffers(doc, kind, binary, folder, report):
    """The bytes of every buffer, or None for a buffer that is missing or unreadable."""
    buffers = []
    for i, buf in enumerate(doc.get("buffers") or []):
        where = f"buffers[{i}]"
        declared = buf.get("byteLength") if isinstance(buf, dict) else None
        if not isinstance(declared, int) or declared < 0:
            report.error("buffer.length", "byteLength must be a whole number of bytes", where)
            declared = None
        uri = buf.get("uri") if isinstance(buf, dict) else None
        data = None
        if uri is None:
            if kind == "glb" and i == 0 and binary is not None:
                data = binary
            else:
                report.error("buffer.missing", "buffer has no uri and no binary chunk holds it", where)
        elif isinstance(uri, str) and uri.startswith("data:"):
            try:
                data = base64.b64decode(uri.split(",", 1)[1], validate=False)
            except (IndexError, ValueError):
                report.error("buffer.data-uri", "embedded data uri cannot be decoded", where)
        elif isinstance(uri, str):
            name = unquote(uri)
            target = os.path.normpath(os.path.join(folder, name))
            if os.path.isabs(name) or os.path.commonpath([folder, target]) != folder:
                report.error("buffer.outside", f"buffer {name!r} points outside the model's folder", where)
            elif not os.path.isfile(target):
                report.error("buffer.not-found", f"buffer file {name!r} is missing next to the model", where)
            else:
                with open(target, "rb") as f:
                    data = f.read()
        if data is not None and declared is not None:
            if len(data) < declared:
                report.error("buffer.short", f"buffer holds {len(data)} bytes, byteLength says {declared}", where)
            elif len(data) > declared + 3:
                report.warn("buffer.long", f"buffer holds {len(data)} bytes, more than byteLength {declared}", where)
        buffers.append(data)
    return buffers


def _check_views(doc, buffers, report):
    views = doc.get("bufferViews") or []
    for i, view in enumerate(views):
        where = f"bufferViews[{i}]"
        if not isinstance(view, dict) or not _is_index(view.get("buffer"), len(buffers)):
            report.error("bufferView.buffer", "bufferView refers to a buffer that does not exist", where)
            continue
        start, size = view.get("byteOffset", 0), view.get("byteLength")
        if not isinstance(start, int) or start < 0 or not isinstance(size, int) or size < 0:
            report.error("bufferView.range", "byteOffset and byteLength must be whole numbers, zero or more", where)
            continue
        buf = (doc.get("buffers") or [])[view["buffer"]]
        declared = buf.get("byteLength") if isinstance(buf, dict) else None
        if isinstance(declared, int) and start + size > declared:
            report.error("bufferView.bounds", f"bytes {start} to {start + size} lie past the end of buffer "
                         f"{view['buffer']} ({declared} bytes)", where)
        stride = view.get("byteStride")
        if stride is not None and (not isinstance(stride, int) or not 4 <= stride <= 252 or stride % 4):
            report.error("bufferView.stride", f"byteStride {stride!r} must be a multiple of 4 from 4 to 252", where)
    return views


def _accessor_bytes(acc):
    comp, kind = COMPONENT_BYTES.get(acc.get("componentType")), TYPE_COUNT.get(acc.get("type"))
    if comp is None or kind is None:
        return None
    if acc.get("type", "").startswith("MAT") and comp < 4:      # matrix columns are padded to 4 bytes
        return kind // int(acc["type"][3]) * 4 * int(acc["type"][3])
    return comp * kind


def _check_accessors(doc, views, report):
    accessors = doc.get("accessors") or []
    for i, acc in enumerate(accessors):
        where = f"accessors[{i}]"
        if not isinstance(acc, dict):
            report.error("accessor.type", "accessor must be an object", where)
            continue
        element = _accessor_bytes(acc)
        count = acc.get("count")
        if element is None:
            report.error("accessor.type", f"unknown componentType {acc.get('componentType')!r} or type "
                         f"{acc.get('type')!r}", where)
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            report.error("accessor.count", "count must be a whole number of at least 1", where)
            continue
        if "bufferView" not in acc or element is None:
            continue
        if not _is_index(acc["bufferView"], len(views)) or not isinstance(views[acc["bufferView"]], dict):
            report.error("accessor.bufferView", "accessor refers to a bufferView that does not exist", where)
            continue
        view = views[acc["bufferView"]]
        start = acc.get("byteOffset", 0)
        stride = view.get("byteStride") or element
        if not isinstance(start, int) or start < 0:
            report.error("accessor.offset", "byteOffset must be a whole number, zero or more", where)
        elif isinstance(view.get("byteLength"), int) and start + stride * (count - 1) + element > view["byteLength"]:
            report.error("accessor.bounds", f"{count} elements of {element} bytes do not fit in bufferView "
                         f"{acc['bufferView']} ({view['byteLength']} bytes)", where)
        if isinstance(start, int) and (start + (view.get("byteOffset") or 0)) % COMPONENT_BYTES[acc["componentType"]]:
            report.error("accessor.alignment", "accessor data does not start on a multiple of its component size", where)
    return accessors


def _check_meshes(doc, accessors, report):
    meshes = doc.get("meshes") or []
    materials = doc.get("materials") or []
    extensions = set(doc.get("extensionsUsed") or ()) | set(doc.get("extensionsRequired") or ())
    quantized = "KHR_mesh_quantization" in extensions
    position_types = QUANTIZED_POSITION_TYPES if quantized else (5126,)
    for m, mesh in enumerate(meshes):
        primitives = mesh.get("primitives") if isinstance(mesh, dict) else None
        if not primitives:
            report.warn("mesh.empty", "mesh has no primitives", f"meshes[{m}]")
            continue
        for p, prim in enumerate(primitives):
            where = f"meshes[{m}].primitives[{p}]"
            attributes = prim.get("attributes") if isinstance(prim, dict) else None
            if not isinstance(attributes, dict) or "POSITION" not in attributes:
                report.error("primitive.position", "primitive has no POSITION attribute", where)
                continue
            counts = set()
            for name, index in attributes.items():
                if not _is_index(index, len(accessors)):
                    report.error("primitive.attribute", f"attribute {name} refers to accessor {index!r}, "
                                 "which does not exist", where)
                elif isinstance(accessors[index], dict):
                    counts.add(accessors[index].get("count"))
                    if name == "POSITION" and (accessors[index].get("type") != "VEC3"
                                               or accessors[index].get("componentType") not in position_types):
                        msg = ("POSITION must be float or quantized integer VEC3" if quantized
                               else "POSITION must be float VEC3")
                        report.error("primitive.position", msg, where)
            if len(counts) > 1:
                report.error("primitive.attribute-count", "attributes of one primitive have different counts", where)
            mode = prim.get("mode", 4)
            if "indices" in prim:
                index = prim["indices"]
                if not _is_index(index, len(accessors)):
                    report.error("primitive.indices", f"indices refers to accessor {index!r}, which does not exist", where)
                elif isinstance(accessors[index], dict):
                    acc = accessors[index]
                    if acc.get("type") != "SCALAR" or acc.get("componentType") not in INDEX_TYPES:
                        report.error("primitive.indices", "indices must be unsigned byte, short or int SCALAR", where)
                    position = attributes["POSITION"]
                    if _is_index(position, len(accessors)) and isinstance(acc.get("max"), list) \
                            and isinstance(accessors[position], dict):
                        vertices = accessors[position].get("count")
                        if isinstance(vertices, int) and acc["max"] and acc["max"][0] >= vertices:
                            report.error("primitive.index-range", f"indices reach vertex {acc['max'][0]}, but POSITION "
                                         f"has {vertices} vertices", where)
            if mode == 4 and ("indices" not in prim or _is_index(prim["indices"], len(accessors))):
                total = None
                if "indices" in prim:
                    total = accessors[prim["indices"]].get("count") if isinstance(accessors[prim["indices"]], dict) else None
                elif _is_index(attributes["POSITION"], len(accessors)):
                    total = accessors[attributes["POSITION"]].get("count")
                if isinstance(total, int) and total % 3:
                    report.error("primitive.triangles", f"{total} indices do not make whole triangles", where)
            if "material" in prim and not _is_index(prim["material"], len(materials)):
                report.error("primitive.material", f"material {prim['material']!r} does not exist", where)
    return meshes


def _check_nodes(doc, meshes, report):
    nodes = doc.get("nodes") or []
    parents = {}
    for n, node in enumerate(nodes):
        where = f"nodes[{n}]"
        if not isinstance(node, dict):
            report.error("node.type", "node must be an object", where)
            continue
        if "mesh" in node and not _is_index(node["mesh"], len(meshes)):
            report.error("node.mesh", f"node refers to mesh {node['mesh']!r}, which does not exist", where)
        if "matrix" in node and any(k in node for k in ("translation", "rotation", "scale")):
            report.error("node.transform", "node has both a matrix and translation, rotation or scale", where)
        for key, size in (("matrix", 16), ("translation", 3), ("rotation", 4), ("scale", 3)):
            value = node.get(key)
            if key in node and (not isinstance(value, list) or len(value) != size
                                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value)):
                report.error("node.transform", f"{key} must be {size} finite numbers", where)
        for child in node.get("children") or []:
            if not _is_index(child, len(nodes)):
                report.error("node.child", f"child {child!r} is not an existing node", where)
            elif child in parents:
                report.error("node.parents", f"node {child} is a child of both node {parents[child]} and node {n}", where)
            else:
                parents[child] = n
    # Walk down from every node; a node reached twice on one path closes a loop.
    state = {}
    for start in range(len(nodes)):
        if state.get(start):
            continue
        stack = [(start, iter((nodes[start].get("children") or []) if isinstance(nodes[start], dict) else []))]
        state[start] = 1
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                state[node] = 2
                stack.pop()
            elif _is_index(child, len(nodes)) and state.get(child) == 1:
                report.error("node.cycle", f"node {child} is its own ancestor through node {node}", f"nodes[{node}]")
            elif _is_index(child, len(nodes)) and not state.get(child):
                state[child] = 1
                kids = nodes[child].get("children") if isinstance(nodes[child], dict) else []
                stack.append((child, iter(kids or [])))
    scenes = doc.get("scenes") or []
    for s, scene in enumerate(scenes):
        for root in (scene.get("nodes") or []) if isinstance(scene, dict) else []:
            if not _is_index(root, len(nodes)):
                report.error("scene.node", f"scene refers to node {root!r}, which does not exist", f"scenes[{s}]")
    if "scene" in doc and not _is_index(doc["scene"], len(scenes)):
        report.error("scene.default", f"default scene {doc['scene']!r} does not exist", "scene")
    return nodes


def _check_document(doc, kind, binary, folder, report):
    asset = doc.get("asset")
    if not isinstance(asset, dict) or "version" not in asset:
        report.error("asset.version", "asset.version is missing")
    elif str(asset["version"]) != "2.0":
        report.error("asset.version", f"asset.version is {asset['version']!r}, only 2.0 is supported")
    buffers = _load_buffers(doc, kind, binary, folder, report)
    views = _check_views(doc, buffers, report)
    accessors = _check_accessors(doc, views, report)
    meshes = _check_meshes(doc, accessors, report)
    nodes = _check_nodes(doc, meshes, report)
    if not meshes:
        report.warn("gltf.no-meshes", "the file holds no meshes")
    return {"buffers": len(buffers), "buffer_views": len(views), "accessors": len(accessors),
            "meshes": len(meshes), "nodes": len(nodes), "materials": len(doc.get("materials") or []),
            "scenes": len(doc.get("scenes") or []), "animations": len(doc.get("animations") or [])}


def _check_geometry(path, report):
    """Load the model and look at its triangles in world space. Returns statistics, or None if it cannot load."""
    try:
        scene = trimesh.load_scene(path)
    except Exception as exc:  # the loader raises many kinds of errors for damaged files
        report.error("load.failed", f"the model cannot be opened: {type(exc).__name__}: {exc}"[:300])
        return None
    stats = {"nodes": len(scene.graph.nodes_geometry), "geometries": 0, "vertices": 0, "faces": 0,
             "degenerate_faces": 0, "duplicate_faces": 0, "unreferenced_vertices": 0}
    closed, oriented = [], []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        geom = scene.geometry.get(name)
        if not isinstance(geom, trimesh.Trimesh):
            report.warn("geometry.not-mesh", f"{name!r} is not a triangle mesh and was not checked", node)
            continue
        stats["geometries"] += 1
        vertices = trimesh.transform_points(np.asarray(geom.vertices, dtype=float), transform)
        faces = np.asarray(geom.faces)
        stats["vertices"] += len(vertices)
        stats["faces"] += len(faces)
        if not len(faces):
            report.error("geometry.empty", f"{name!r} has no faces", node)
            continue
        bad = ~np.isfinite(vertices).all(axis=1)
        if bad.any():
            report.error("geometry.not-finite", f"{name!r} has {int(bad.sum())} vertices that are NaN or infinite: "
                         + _numbers(np.flatnonzero(bad)), node)
            continue
        outside = (faces < 0).any(axis=1) | (faces >= len(vertices)).any(axis=1)
        if outside.any():
            report.error("geometry.index-range", f"{name!r} has {int(outside.sum())} faces that point at a vertex "
                         "that does not exist", node)
            faces = faces[~outside]
        repeated = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
        corners = vertices[faces]
        area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        flat = ~repeated & ~(area > 0)
        degenerate = np.flatnonzero(repeated | flat)
        if len(degenerate):
            stats["degenerate_faces"] += len(degenerate)
            report.warn("geometry.degenerate", f"{name!r} has {len(degenerate)} faces with no area: "
                        + _numbers(degenerate), node)
        _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        twice = len(faces) - len(unique)
        if twice:
            stats["duplicate_faces"] += twice
            report.warn("geometry.duplicate-faces", f"{name!r} has {twice} faces drawn more than once", node)
        loose = len(vertices) - len(np.unique(faces))
        if loose:
            stats["unreferenced_vertices"] += loose
            report.warn("geometry.unreferenced", f"{name!r} has {loose} vertices that no face uses", node)
        normals = getattr(geom, "face_normals", None) if not len(degenerate) else None
        if normals is not None and len(normals) and not np.isfinite(np.asarray(normals)).all():
            report.warn("geometry.normals", f"{name!r} has face normals that are NaN", node)
        shape = trimesh.Trimesh(vertices=geom.vertices, faces=geom.faces, process=False)
        shape.merge_vertices()
        closed.append(bool(shape.is_watertight))
        oriented.append(bool(shape.is_winding_consistent))
    if not stats["geometries"]:
        report.error("geometry.none", "the file holds no triangle mesh")
    if not stats["faces"]:
        report.error("geometry.empty", "the model has no faces")
    stats["watertight"] = bool(closed) and all(closed)
    stats["winding_consistent"] = bool(oriented) and all(oriented)
    if closed and not stats["watertight"]:
        report.warn("geometry.not-watertight", "the surface has holes or open edges")
    if oriented and not stats["winding_consistent"]:
        report.warn("geometry.winding", "neighbouring faces point in opposite directions")
    bounds = np.asarray(scene.bounds, dtype=float) if len(scene.geometry) else None
    if bounds is not None and bounds.shape == (2, 3) and np.isfinite(bounds).all():
        stats["bounds_min"] = [round(float(x), 6) for x in bounds[0]]
        stats["bounds_max"] = [round(float(x), 6) for x in bounds[1]]
        stats["extents"] = [round(float(x), 6) for x in bounds[1] - bounds[0]]
    return stats


def validate(path, settings, out_dir):
    strict = bool(settings.get("strict", False))
    report = Report()
    kind = _sniff(path)
    container = None
    if kind == "glb":
        with open(path, "rb") as f:
            doc, binary = _read_glb(f.read(), report)
        if doc is not None:
            container = _check_document(doc, kind, binary, os.path.dirname(os.path.abspath(path)), report)
    elif kind == "gltf":
        with open(path, "rb") as f:
            doc = _parse_json(f.read(), report)
        if doc is not None:
            container = _check_document(doc, kind, None, os.path.dirname(os.path.abspath(path)), report)
    else:
        report.warn("format.not-gltf", f"{kind} files get the geometry checks only, not the glTF structure checks")
    geometry = _check_geometry(path, report) if not any(
        e["code"] in ("glb.magic", "glb.truncated", "glb.json-chunk", "gltf.json") for e in report.errors) else None
    errors, warnings = report.errors, report.warnings
    if strict and warnings:
        errors = errors + [dict(w, promoted=True) for w in warnings]
        warnings = []
    result = {
        "valid": not errors,
        "format": kind,
        "strict": strict,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "structure": container,
        "geometry": geometry,
        "scope": "structural glTF/GLB checks and mesh geometry checks; not the full Khronos glTF specification",
    }
    out = os.path.join(out_dir, "validation.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return {"report": {"path": out, "format": "json",
                       "props": {"valid": result["valid"], "errors": len(errors), "warnings": len(warnings)}}}
