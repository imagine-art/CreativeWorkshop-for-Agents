"""trimesh provider: speaks provider-protocol@1 for 3D mesh inspection, measurement, repair, transform, and decimation."""
import json
import math
import os
import sys

import fast_simplification
import manifold3d
import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loose_parts  # noqa: E402
import papercraft  # noqa: E402
import papersheets  # noqa: E402
import hollow  # noqa: E402
import relief  # noqa: E402
import slices  # noqa: E402
import voxelize  # noqa: E402

PROVIDER = "trimesh"


def _triangle_colors(mesh):
    """Use the PLY reader's triangulation order, including interleaved triangles and polygons."""
    painted = mesh.visual.face_colors
    if len(painted) == len(mesh.faces):
        return painted

    # The PLY reader retains the original polygons, but the colours still index those
    # polygons after triangulation. Feed the same triangulator the face ID at every corner.
    data = mesh.metadata.get("_ply_raw", {}).get("face", {}).get("data", {})
    fields = data.dtype.names if isinstance(data, np.ndarray) else data
    for key in ("vertex_indices", "vertex_index"):
        if fields and key in fields:
            polygons = data[key]
            if "f1" in (polygons.dtype.names or ()):
                polygons = polygons["f1"]  # binary PLY list records store (count, indices)
            if len(polygons) != len(painted):
                break
            if polygons.ndim == 2 and polygons.shape[1] == 4 and len(mesh.faces) == 2 * len(painted):
                return np.tile(painted, (2, 1))
            labels = [[i] * len(polygon) for i, polygon in enumerate(polygons)]
            triangles = trimesh.geometry.triangulate_quads(labels)
            if len(triangles) == len(mesh.faces):
                return painted[triangles[:, 0]]
            break
    raise ValueError("cannot match face colours to triangles. Triangulate the painted mesh before exporting")


def _color_corners(mesh):
    """Average incident triangle colours at each vertex without requiring SciPy."""
    faces, painted = mesh.faces, _triangle_colors(mesh)
    corners = faces.ravel()
    colors = np.zeros((len(mesh.vertices), 4))
    np.add.at(colors, corners, np.repeat(painted, 3, axis=0))
    colors /= np.maximum(np.bincount(corners, minlength=len(colors)), 1)[:, None]
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.rint(colors).astype(np.uint8))


def _paint_as_texture(mesh):
    """Move the colours of a mesh into a picture, so it can join textured parts without either losing its look."""
    skin = mesh.visual.to_texture()
    mesh.visual = trimesh.visual.TextureVisuals(uv=skin.uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=skin.material.image, metallicFactor=0.0))


def _load_mesh(path):
    return _flatten_scene(trimesh.load_scene(path))


def _flatten_scene(scene):
    """Bake node transforms into the vertices and keep the colours of each part."""
    parts = [part for part in scene.geometry.values() if isinstance(part, trimesh.Trimesh) and len(part.faces)]
    for part in parts:
        if part.visual.kind == "face":
            _color_corners(part)
    if any(part.visual.kind == "texture" for part in parts):
        for part in parts:
            if part.visual.kind != "texture":
                _paint_as_texture(part)
    loaded = scene.to_mesh()
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError("3D scene contains no mesh geometry")
        loaded = trimesh.util.concatenate(geoms)
    if len(loaded.faces) == 0:
        raise ValueError("no faces found: the file is empty or holds only points")
    return loaded


def _welded(mesh):
    """A copy joined by position alone. Files repeat a vertex wherever the texture or shading has a seam,
    and those seams are not gaps in the shape."""
    shape = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    shape.merge_vertices()
    return shape


def _corner_colors(mesh):
    """The colour each corner gets from its material, or None when the material has none."""
    material, count = mesh.visual.material, len(mesh.vertices)
    if isinstance(material, trimesh.visual.material.PBRMaterial):
        picture, tint = material.baseColorTexture, material.baseColorFactor
    else:
        picture, tint = getattr(material, "image", None), None
        plain = getattr(material, "diffuse", None)
        # The library fills in its own grey when a file names no colour.
        explicit = "kd" in getattr(material, "kwargs", {})
        if plain is not None and (explicit or list(plain) != list(trimesh.visual.material.SimpleMaterial().diffuse)):
            tint = plain
    colors = trimesh.visual.color.uv_to_color(mesh.visual.uv, picture)
    if tint is None:
        return colors
    if colors is None:
        return np.tile(np.asarray(tint, dtype=np.uint8), (count, 1))
    return np.rint(colors * (np.asarray(tint) / 255)).astype(np.uint8)     # a material can tint its picture


def _color_corners_by_material(mesh):
    """Swap a material for the colour it gives each corner."""
    colors = _corner_colors(mesh)
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=colors)


def _write_obj(model, parts, out):
    """Save an OBJ that shows its colours by itself.

    Its materials and pictures would be files of their own, which do not travel with the result, so each corner
    carries its colour. Texture coordinates stay, for people who still have the picture.
    """
    corners = []
    for part in parts:
        colors = _corner_colors(part) if part.visual.kind == "texture" else None
        corners += [""] * len(part.vertices) if colors is None else [
            " {:.6f} {:.6f} {:.6f}".format(*color) for color in (colors[:, :3] / 255).tolist()]
    corners = iter(corners)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for line in trimesh.exchange.obj.export_obj(model).splitlines():
            if line.startswith("v "):
                line += next(corners)
            elif line.startswith(("mtllib ", "usemtl ")):
                continue
            f.write(line + "\n")


def _export_mesh(mesh, out_dir, fmt, *, stable_plate=False):
    out = os.path.join(out_dir, f"mesh.{fmt}")
    options = {"embed_buffers": True} if fmt == "gltf" else {}
    if fmt == "ply" and mesh.visual.kind == "texture":      # PLY holds no picture: give each corner its colour
        _color_corners_by_material(mesh)
    if fmt == "obj":
        if mesh.visual.kind == "texture" and not _has_picture(mesh):
            _color_corners_by_material(mesh)
        _write_obj(mesh, [mesh], out)
    elif fmt == "3mf" and stable_plate:
        relief.write_3mf(mesh, out)
    else:
        mesh.export(out, file_type=fmt, **options)
    return {"mesh": {"path": out, "format": fmt,
                     "props": {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
                               "watertight": bool(_welded(mesh).is_watertight), "format": fmt,
                               "bytes": os.path.getsize(out)}}}


def analyze_inspect(inp, s, out_dir):
    mesh = _load_mesh(inp)
    shape = _welded(mesh)
    bounds = [[round(float(x), 6) for x in row] for row in mesh.bounds.tolist()]
    extents = [round(float(x), 6) for x in mesh.extents.tolist()]
    report = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "edges": len(shape.edges_unique),
        "is_watertight": bool(shape.is_watertight),
        "is_winding_consistent": bool(shape.is_winding_consistent),
        "euler_number": int(shape.euler_number),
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
    mesh = _welded(_load_mesh(inp))
    if mesh.is_watertight and mesh.is_winding_consistent and mesh.volume < 0:
        mesh.invert()       # a closed shape written inside out still has a size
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
    # Repair the joined shape, then copy the result back, so texture seams are neither lost nor filled as holes.
    shape = _welded(mesh)
    whole = (np.diff(np.sort(shape.faces, axis=1), axis=1) > 0).all(axis=1)
    mesh.update_faces(whole)
    shape.update_faces(whole)
    before = shape.faces.copy()
    seamed = np.zeros(len(shape.vertices), dtype=np.int64)
    seamed[before] = mesh.faces
    trimesh.repair.fill_holes(shape)
    # Each body needs its own outward check, or an inside-out part stays that way.
    trimesh.repair.fix_normals(shape, multibody=True)
    kept, added = shape.faces[:len(before)], shape.faces[len(before):]
    if len(added):
        # Notes that a file has for each face, such as the two spare bytes in an STL, do not cover the new ones.
        mesh.face_attributes.clear()
    order = (kept[:, :, None] == before[:, None, :]).argmax(axis=2)      # a flipped face lists its corners in reverse
    mesh.faces = np.vstack((np.take_along_axis(np.asarray(mesh.faces), order, axis=1), seamed[added]))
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


def _has_picture(mesh):
    """True when the look depends on an image, which needs texture coordinates to stay in place."""
    if mesh.visual.kind != "texture":
        return False
    material = mesh.visual.material
    names = ("image", "baseColorTexture", "normalTexture", "emissiveTexture",
             "occlusionTexture", "metallicRoughnessTexture")
    return any(getattr(material, name, None) is not None for name in names)


def _transfer_face_colors(centroids, face_colors, result):
    """Give each new vertex the colour of the closest original face.

    Takes centroid and colour arrays directly so we never touch the original
    mesh's visual properties (which would trigger trimesh's lazy face->vertex
    conversion and require SciPy).
    """
    verts = result.vertices
    n = len(verts)
    out = np.empty((n, 4), dtype=np.uint8)
    chunk = max(1, 5_000_000 // max(len(centroids), 1))
    for i in range(0, n, chunk):
        block = verts[i:i + chunk]
        d2 = ((block[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
        out[i:i + chunk] = face_colors[d2.argmin(axis=1)]
    result.visual = trimesh.visual.ColorVisuals(result, vertex_colors=out)
    return result


def _real_picture(mesh, inp):
    """True when the mesh has an image texture that came from the file itself.

    When several plain-coloured parts are joined into one mesh, trimesh may
    synthesise a picture. That picture is safe to turn back into vertex colours.
    A picture that was already in the file is not - it encodes real UV data.
    """
    if not _has_picture(mesh):
        return False
    scene = trimesh.load_scene(inp)
    parts = [p for p in scene.geometry.values() if isinstance(p, trimesh.Trimesh)]
    return any(_has_picture(part) for part in parts)


def _scene_parts(scene):
    """Return (node_name, geom_name, mesh, transform) for every mesh part."""
    parts = []
    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph.get(node_name)
        geom = scene.geometry.get(geom_name)
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces):
            parts.append((node_name, geom_name, geom, transform))
    return parts


def _export_scene(scene, out_dir, fmt):
    if fmt in ("ply", "stl"):
        return _export_mesh(_flatten_scene(scene), out_dir, fmt)
    out = os.path.join(out_dir, f"mesh.{fmt}")
    options = {"embed_buffers": True} if fmt == "gltf" else {}
    if fmt == "obj":
        for part in scene.geometry.values():
            if isinstance(part, trimesh.Trimesh) and part.visual.kind == "texture" and not _has_picture(part):
                _color_corners_by_material(part)
        _write_obj(scene, scene.dump(), out)
    else:
        scene.export(out, file_type=fmt, **options)
    parts = [g for g in scene.geometry.values() if isinstance(g, trimesh.Trimesh)]
    total_v = sum(len(p.vertices) for p in parts)
    total_f = sum(len(p.faces) for p in parts)
    watertight = all(_welded(p).is_watertight for p in parts) if parts else False
    return {"mesh": {"path": out, "format": fmt, "props": {
        "vertices": int(total_v), "faces": int(total_f),
        "watertight": bool(watertight), "format": fmt,
        "bytes": os.path.getsize(out),
    }}}


def _decimate_part(part, target, keep_borders):
    """Decimate a single Trimesh, preserving its visual (PBR or colours)."""
    if target >= len(part.faces):
        return part.copy()

    if _has_picture(part):
        raise ValueError(
            "this mesh has an image texture, which decimation would lose. "
            "Use an untextured or vertex-coloured mesh")

    # Snapshot face colours as numpy arrays instead of using part.copy().
    # part.copy() triggers trimesh's visual.copy() which lazily calls
    # vertex_colors, and the face->vertex conversion pulls in SciPy. Taking the
    # arrays directly avoids that path.
    orig_centroids = None
    orig_face_colors = None
    if part.visual.kind == "face":
        orig_centroids = part.triangles_center.copy()
        orig_face_colors = part.visual.face_colors.copy()
        part = trimesh.Trimesh(
            vertices=part.vertices.copy(),
            faces=part.faces.copy(),
            process=False)

    shape = _welded(part)
    points, faces, collapses = fast_simplification.simplify(
        shape.vertices, shape.faces, target_count=target,
        return_collapses=True, preserve_border=keep_borders)
    points, faces, moved_to = fast_simplification.replay_simplification(
        shape.vertices, shape.faces, collapses)
    if len(faces) == 0:
        raise ValueError("nothing would be left of this mesh: ask for more faces")

    result = trimesh.Trimesh(vertices=points, faces=faces, process=False)

    if orig_centroids is not None:
        _transfer_face_colors(orig_centroids, orig_face_colors, result)
    elif part.visual.kind == "vertex":
        old = part.visual.vertex_colors[part.faces.ravel()]
        new = moved_to[shape.faces.ravel()]
        colors = np.zeros((len(points), 4))
        np.add.at(colors, new, old)
        colors /= np.maximum(np.bincount(new, minlength=len(points)), 1)[:, None]
        result.visual = trimesh.visual.ColorVisuals(
            result, vertex_colors=np.rint(colors).astype(np.uint8))
    elif part.visual.kind == "texture":
        result.visual = trimesh.visual.TextureVisuals(
            material=part.visual.material)
    return result


def mesh_decimate(inp, s, out_dir):
    fmt = s.get("format", "glb")
    keep = s.get("keep")
    if keep is not None and not (0 < float(keep) <= 1):
        raise ValueError("keep must be between 0 and 1")

    scene = trimesh.load_scene(inp)
    parts = _scene_parts(scene)
    if not parts:
        raise ValueError("3D scene contains no mesh geometry")

    total_faces = sum(len(p[2].faces) for p in parts)
    wanted = int(s.get("faces", 0)) or round(
        total_faces * float(keep if keep is not None else 0.5))
    wanted = max(wanted, 4 * len(parts))

    if wanted >= total_faces:
        return _export_scene(scene, out_dir, fmt)

    for _, _, part, _ in parts:
        if _has_picture(part) and _real_picture(part, inp):
            raise ValueError(
                "this mesh has an image texture, which decimation would lose. "
                "Use an untextured or vertex-coloured mesh")

    keep_borders = bool(s.get("keep_borders", True))
    new_scene = trimesh.Scene()

    for node_name, geom_name, part, transform in parts:
        share = len(part.faces) / total_faces
        part_target = max(4, round(wanted * share))
        decimated = _decimate_part(part, part_target, keep_borders)
        new_scene.add_geometry(
            decimated, node_name=node_name, geom_name=node_name,
            transform=transform)

    return _export_scene(new_scene, out_dir, fmt)


def format_convert(inp, s, out_dir):
    fmt = str(s.get("format", "glb")).lower()
    mesh = _load_mesh(inp)
    return _export_mesh(mesh, out_dir, fmt)


def _up(inp, s):
    """The upward axis. Printing formats stand on z, animation formats on y."""
    up = str(s.get("up", "auto"))
    if up != "auto":
        return up
    return "z" if os.path.splitext(inp)[1].lower() in (".stl", ".3mf", ".ply") else "y"


def format_slices(inp, s, out_dir):
    mesh = _welded(_load_mesh(inp))
    if not mesh.is_watertight:
        raise ValueError("the model has gaps, so its layers would have open outlines. Run 3d.mesh.repair on it first")
    out = os.path.join(out_dir, "layers.svg")
    props = slices.write(mesh, "xyz".index(_up(inp, s)), s, out)
    return {"vector": {"path": out, "format": "svg", "props": props}}


def _look(mesh):
    """The colour of every triangle from 0 to 1, and the texture with its positions when there is one."""
    if mesh.visual.kind != "texture":
        colors = mesh.visual.vertex_colors[mesh.faces] if mesh.visual.kind else np.full((len(mesh.faces), 3, 4), 255)
        return _on_white(colors).mean(axis=1), None, None
    plain = _on_white(_corner_colors(mesh)[mesh.faces]).mean(axis=1)
    if not _has_picture(mesh):
        return plain, None, None
    material = mesh.visual.material
    pbr = isinstance(material, trimesh.visual.material.PBRMaterial)
    picture = material.baseColorTexture if pbr else getattr(material, "image", None)
    if picture is None:         # only a relief or gloss picture, which paper cannot show
        return plain, None, None
    picture = picture.convert("RGBA")
    picture.thumbnail((3000, 3000))
    tint = np.asarray(material.baseColorFactor) / 255 if pbr and material.baseColorFactor is not None else 1
    picture = Image.fromarray(np.rint(_on_white(np.asarray(picture) * tint) * 255).astype(np.uint8), "RGB")
    uv = np.asarray(mesh.visual.uv, float)[mesh.faces]
    pixels, total = np.asarray(picture) / 255, 0
    weights = [np.array([a, b, 7 - a - b]) / 7 for a in range(1, 6) for b in range(1, 7 - a)]
    for weight in weights:
        u, v = np.einsum("nij,i->jn", uv, weight)
        total = total + pixels[((1 - v % 1) * picture.height).astype(int) % picture.height,
                               (u % 1 * picture.width).astype(int) % picture.width]
    return total / len(weights), picture, uv[..., 0] + 1j * uv[..., 1]


def _on_white(colors):
    """See-through colours as they look on paper."""
    colors = np.asarray(colors, float) / 255
    return colors[..., :3] * colors[..., 3:] + 1 - colors[..., 3:]


def _simplify_for_paper(shape, colors, detail):
    """Fewer triangles, each in the average colour of the part of the model that it replaces."""
    for keep_borders in (True, False):      # open edges can hold so many triangles that the goal is out of reach
        points, faces = fast_simplification.simplify(shape.vertices, shape.faces, target_count=detail,
                                                     preserve_border=keep_borders)
        if len(faces) <= 1.1 * detail:
            break
    small = trimesh.Trimesh(points, faces, process=False)
    small.update_faces(small.nondegenerate_faces())
    if len(small.faces) == 0:
        raise ValueError("nothing would be left of this model: ask for more detail")
    old, spread = shape.triangles_center, small.triangles
    total = np.zeros((len(small.faces), 3))
    for weights in ((1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4)):
        spots = np.einsum("nij,i->nj", spread, np.array(weights) / sum(weights))
        for i in range(0, len(spots), 100):
            near = ((spots[i:i + 100, None] - old[None]) ** 2).sum(axis=2).argmin(axis=1)
            total[i:i + 100] += colors[near] / 4
    return np.asarray(small.vertices), np.asarray(small.faces), total


def format_papercraft(inp, s, out_dir):
    mesh = _load_mesh(inp)
    colors, picture, skin = _look(mesh)
    shape = _welded(mesh)
    keep = shape.nondegenerate_faces()
    if not keep.any():
        raise ValueError("the model has no surface to unfold")
    shape.update_faces(keep)
    before = shape.faces.copy()
    trimesh.repair.fix_normals(shape, multibody=True)       # the printed side has to be the outside
    order = (shape.faces[:, :, None] == before[:, None, :]).argmax(axis=2)
    colors = colors[keep]
    skin = None if skin is None else np.take_along_axis(skin[keep], order, axis=1)
    detail = int(s.get("detail", 300))
    if len(shape.faces) > detail:
        points, faces, colors = _simplify_for_paper(shape, colors, detail)
        picture = skin = None
    else:
        points, faces = np.asarray(shape.vertices), np.asarray(shape.faces)
    # Simplification can move the outer vertices. Size the actual pattern.
    scale = float(s.get("size", 150)) / float(np.ptp(points, axis=0).max())
    model = papercraft.Model((points - points.min(axis=0)) * scale, faces, colors, skin)

    paper, margin = papersheets.PAPER[str(s.get("paper", "a4"))], float(s.get("margin", 10))
    pattern = papercraft.Pattern(model, float(s.get("tab", 7)), paper[0] - 2 * margin, paper[1] - 2 * margin,
                                 bool(s.get("numbers", True)))
    pages = pattern.arrange()
    colored = bool(s.get("colors", True)) and (picture is not None or bool((colors < 0.999).any()))
    out = os.path.join(out_dir, "papercraft.pdf")
    papersheets.write(pattern, pages, _up(inp, s), colored, picture if colored else None, paper, margin, out)
    return {"document": {"path": out, "format": "pdf", "props": {
        "pages": pages + 1, "pieces": len(pattern.members), "triangles": int(len(model.faces)),
        "simplified_from": int(len(before)) if len(before) > detail else None,
        "tabs": len(pattern.tabs), "edges_without_tab": pattern.untabbed if pattern.tab else len(pattern.cuts),
        "size_mm": [round(float(v), 1) for v in np.ptp(model.points, axis=0)]}}}


def _offset(value):
    try:
        place = [float(part) for part in str(value).split(",")]
    except ValueError:
        place = []
    if len(place) != 3 or not all(map(math.isfinite, place)):
        raise ValueError(f"move must be three numbers x,y,z such as 0,0,10, not {value!r}")
    return place


def _solid(path, name, filename, scale=1.0, move=(0.0, 0.0, 0.0)):
    """The model as a closed solid whose corners carry their colour, so that cut edges are coloured too."""
    mesh = _load_mesh(path)
    painted = mesh.visual.kind is not None
    if mesh.visual.kind == "texture":
        mesh.visual = mesh.visual.to_color()
    shape = _welded(mesh)
    if not (shape.is_watertight and shape.is_winding_consistent):
        raise ValueError(f"{filename}: the {name} model is not a closed solid, so it has no inside to join or cut. "
                         "Run 3d.mesh.repair on it first")
    faces = np.asarray(mesh.faces)
    if shape.volume < 0:        # written inside out
        faces = faces[:, ::-1]
    corners = np.hstack([np.asarray(mesh.vertices, float) * scale + move, mesh.visual.vertex_colors / 255.0])
    data = manifold3d.Mesh64(vert_properties=np.ascontiguousarray(corners, np.float64),
                             tri_verts=np.ascontiguousarray(faces, np.uint64))
    data.merge()                # a texture or shading seam repeats corners; it is not a gap
    solid = manifold3d.Manifold(data)
    if solid.status() != manifold3d.Error.NoError or solid.is_empty():
        raise ValueError(f"{filename}: the {name} model is not a clean solid. Run 3d.mesh.repair on it first")
    return solid, painted


def mesh_boolean(inp, s, out_dir, tool):
    names = s.get("_input_names") or [os.path.basename(inp), os.path.basename(tool)]
    first, first_has_color = _solid(inp, "first", names[0])
    second, second_has_color = _solid(tool, "second", names[1], float(s.get("scale", 1)),
                                     _offset(s.get("move", "0,0,0")))
    operation = str(s.get("operation", "join"))
    solid = {"join": first.__add__, "cut": first.__sub__, "overlap": first.__xor__}[operation](second)
    if solid.is_empty():
        raise ValueError("the second model covers the whole first model, so nothing is left. Make it smaller or move it"
                         if operation == "cut" else
                         "the two models do not overlap. Move the second one with 'move', and check that both use the "
                         "same units")
    if operation == "join" and sum(part.volume() > 0 for part in solid.decompose()) > 1:
        raise ValueError("the result has separate parts. Move the second model so it joins the first")
    data = solid.to_mesh64()
    corners = np.asarray(data.vert_properties)
    result = trimesh.Trimesh(corners[:, :3], np.asarray(data.tri_verts, np.int64), process=False)
    if first_has_color or second_has_color:
        result.visual.vertex_colors = np.rint(np.clip(corners[:, 3:7], 0, 1) * 255).astype(np.uint8)
    else:
        # Manifold duplicates corners at operand boundaries for per-vertex properties.
        # Plain meshes have no colour seam to preserve. Share the indices before writing.
        result.merge_vertices()
    made = _export_mesh(result, out_dir, str(s.get("format", "glb")))
    made["mesh"]["props"]["volume"] = round(float(solid.volume()), 6)
    # Say so when the second model had no effect: a cut that misses returns the first model as it was.
    made["mesh"]["props"]["models_touch"] = not (first ^ second).is_empty()
    return made


def image_convert_relief(inp, s, out_dir):
    mesh, props = relief.build(inp, s)
    made = _export_mesh(mesh, out_dir, str(s.get("format", "stl")), stable_plate=True)
    made["mesh"]["props"].update(props)
    return made


def mesh_voxelize(inp, s, out_dir):
    mesh = _load_mesh(inp)
    result, props = voxelize.voxelize_mesh(mesh, s)
    made = _export_mesh(result, out_dir, str(s.get("format", "glb")))
    made["mesh"]["props"].update(props)
    return made


def mesh_split_parts(inp, s, out_dir):
    mesh = _load_mesh(inp)
    out = os.path.join(out_dir, "parts.zip")
    props = loose_parts.write(mesh, _welded(mesh), s, out, _export_mesh)
    return {"archive": {"path": out, "format": "zip", "props": props}}



def mesh_hollow(inp, s, out_dir):
    mesh = _load_mesh(inp)
    result, props = hollow.build(mesh, s)
    made = _export_mesh(result, out_dir, str(s.get("format", "glb")))
    made["mesh"]["props"].update(props)
    return made

HANDLERS = {
    "3d.analyze.inspect": analyze_inspect,
    "3d.analyze.measure": analyze_measure,
    "3d.format.convert": format_convert,
    "3d.format.papercraft": format_papercraft,
    "3d.format.slices": format_slices,
    "3d.mesh.boolean": mesh_boolean,
    "3d.mesh.decimate": mesh_decimate,
    "3d.mesh.hollow": mesh_hollow,
    "3d.mesh.repair": mesh_repair,
    "3d.mesh.split-parts": mesh_split_parts,
    "3d.mesh.transform": mesh_transform,
    "3d.mesh.voxelize": mesh_voxelize,
    "image.convert.relief": image_convert_relief,
}


import struct

ANIMATION_DROP_CAPS = {
    "3d.format.convert",
    "3d.mesh.decimate",
    "3d.mesh.repair",
    "3d.mesh.transform",
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    primary = "image" if cap == "image.convert.relief" else "mesh"
    others = {name: item["path"] for name, item in params["inputs"].items() if name != primary}
    handler_result = HANDLERS[cap](params["inputs"][primary]["path"],
                                     params.get("settings") or {}, params["output_dir"], **others)
    outputs = dict(handler_result) if isinstance(handler_result, dict) else {"value": handler_result}
    if cap in ANIMATION_DROP_CAPS:
        in_path = params.get("inputs", {}).get(primary, {}).get("path", "")
        out_path = outputs.get("path", "") if isinstance(outputs, dict) else ""
        in_counts = _gltf_media_counts(in_path)
        out_counts = _gltf_media_counts(out_path)
        if in_counts is not None and out_counts is not None:
            in_anim, in_skin = in_counts
            out_anim, out_skin = out_counts
            warnings = list(outputs.get("warnings") or [])
            if in_anim > 0 and out_anim == 0:
                warnings.append(f"{cap} dropped {in_anim} animation(s) from {os.path.basename(in_path)}")
            if in_skin > 0 and out_skin == 0:
                warnings.append(f"{cap} dropped {in_skin} skin/skeleton(s) from {os.path.basename(in_path)}")
            if warnings:
                outputs["warnings"] = warnings
    return {"outputs": outputs}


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


import struct



def _gltf_media_counts(path: str):
    if not path or not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".gltf":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif ext == ".glb":
            with open(path, "rb") as f:
                header = f.read(12)
                if len(header) < 12:
                    return None
                magic, version, _length = struct.unpack("<III", header)
                if magic != 0x46546C67 or version != 2:
                    return None
                chunk_header = f.read(8)
                if len(chunk_header) < 8:
                    return None
                chunk_len, chunk_type = struct.unpack("<II", chunk_header)
                if chunk_type != 0x4E4F534A:
                    return None
                data = json.loads(f.read(chunk_len).decode("utf-8"))
        else:
            return None
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    anims = data.get("animations")
    skins = data.get("skins")
    anim_count = len(anims) if isinstance(anims, list) else 0
    skin_count = len(skins) if isinstance(skins, list) else 0
    return (anim_count, skin_count)
