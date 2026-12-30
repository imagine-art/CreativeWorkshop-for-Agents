"""A new surface of even, four-sided faces for a model of any quality.

The model is first turned into a solid on a fine grid, which joins parts that overlap and leaves out what is
hidden inside. Then new faces are laid over that solid. The grid only finds an inside if the surface is closed:
with a single face missing, it quietly gives a skin of no thickness around nothing. So holes are closed before.
"""
import json
import struct

import bpy
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree

ENLARGE = 100
LONGEST_RIM = 150       # corners; above that, finding the smallest lid takes too long
SETTLE = 4
SHARP = 0.8              # the cosine between two faces, at about 37 degrees
TRIES = 12              # holes to try without a lid
LOOKS = 20_000          # points at which the old and the new surface are compared


class Failed(Exception):
    """No sound surface came out."""


class WideOpen(Exception):
    """An opening is too wide to guess what belongs there."""

    def __init__(self, width):
        super().__init__(width)
        self.width = width


class Flat(Exception):
    """The model holds no space."""


# ---------------------------------------------------------------- the old surface, closed

def weld(points, triangles):
    """Make corners in the same place one, and leave out triangles without a surface. The model is about 1 wide."""
    _, first, where = np.unique(np.round(points, 6) + 0.0, axis=0, return_index=True, return_inverse=True)
    triangles = where.reshape(-1)[triangles]
    a, b, c = triangles.T
    triangles = triangles[(a != b) & (b != c) & (c != a)]
    # The same triangle twice, as in models drawn from both sides, is one surface.
    _, once = np.unique(np.sort(triangles, 1), axis=0, return_index=True)
    return points[first], triangles[np.sort(once)]


def rims(triangles):
    """The edges that an odd number of triangles share, joined into the rims of the holes. Closed models have none."""
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    edges, times = np.unique(edges, axis=0, return_counts=True)
    beside = {}
    for a, b in edges[times % 2 == 1].tolist():
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    found, seen = [], set()
    for start in sorted(beside):
        if start in seen:
            continue
        seen.add(start)
        rim, line = [], [start]
        while line:
            here = line.pop()
            for there in beside[here]:
                if here < there:
                    rim.append((here, there))
                if there not in seen:
                    seen.add(there)
                    line.append(there)
        found.append((rim, beside))
    return found


def _round(rim, beside):
    """The corners of a rim in order, or None if it crosses itself."""
    corners = {corner for edge in rim for corner in edge}
    if any(len(beside[corner]) != 2 for corner in corners):
        return None
    way = [rim[0][0], rim[0][1]]
    while len(way) < len(corners):
        one, other = beside[way[-1]]
        way.append(other if one == way[-2] else one)
    return way


def _smallest(rim):
    """The triangles that span a rim with the least surface, so that a crack is closed along itself and not across."""
    count = len(rim)
    cost, split = np.zeros((count, count)), np.zeros((count, count), int)
    for far in range(2, count):
        for a in range(count - far):
            b = a + far
            between = rim[a + 1:b]
            surface = np.linalg.norm(np.cross(rim[b] - rim[a], between - rim[a]), axis=1)
            total = cost[a, a + 1:b] + cost[a + 1:b, b] + surface
            split[a, b] = a + 1 + int(total.argmin())
            cost[a, b] = total.min()
    out, todo = [], [(0, count - 1)]
    while todo:
        a, b = todo.pop()
        if b - a > 1:
            middle = int(split[a, b])
            out.append((a, middle, b))
            todo += [(a, middle), (middle, b)]
    return np.array(out)


def lids(points, triangles):
    """A lid for every hole, widest first, as (width, triangles), and the points with those that the lids add."""
    found = []
    for rim, beside in rims(triangles):
        way, lid = _round(rim, beside), None
        if way and len(way) <= LONGEST_RIM:
            lid = np.array(way)[_smallest(points[way])]
        elif way:
            flat = mathutils.geometry.tessellate_polygon([[mathutils.Vector(points[corner]) for corner in way]])
            lid = np.array([[way[i] for i in triangle] for triangle in flat], int).reshape(-1, 3)
            edges, times = np.unique(np.sort(lid[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True)
            if sorted(map(tuple, edges[times % 2 == 1].tolist())) != sorted(rim):
                lid = None          # corners in one line were left out
        if lid is None:             # a triangle from each edge to the middle closes any rim, even one that crosses itself
            points = np.concatenate([points, [points[sorted({c for edge in rim for c in edge})].mean(0)]])
            lid = np.array([(a, b, len(points) - 1) for a, b in rim])
        # As wide as a square of the same area: a long crack is no wide opening.
        found.append((measure(points, lid)[0] ** 0.5, lid))
    return points, sorted(found, key=lambda hole: -hole[0])


def pieces(triangles, count):
    """A number for each point, the same for all points of one connected piece."""
    ends = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    piece = np.arange(count)
    while True:
        lowest = np.minimum(piece[ends[:, 0]], piece[ends[:, 1]])
        after = piece.copy()
        for side in range(2):
            np.minimum.at(after, piece[ends[:, side]], lowest)
        after = after[after]
        if (after == piece).all():
            return piece
        piece = after


def close(points, triangles, widest, step, tries):
    """Put a lid on the holes. Returns the closed surface and the widths of the holes that got one.

    A hole can lead into another part, as an open neck that ends inside a collar does. The other part already keeps
    the inside apart from the outside, so no lid is needed, however wide the hole. Try the widest ones without.
    """
    points, holes = lids(points, triangles)
    if not holes:
        return points, triangles, []
    piece = pieces(triangles, len(points))
    whole = np.concatenate([triangles] + [lid for _, lid in holes])
    space = volume(solid(points, whole, step))
    kept = list(range(len(holes)))
    for number in range(min(len(holes), tries)):
        mine = piece[triangles[:, 0]]
        # The piece with this hole, and all its lids. Without its inside, that much would be missing.
        its = piece[holes[number][1][0, 0]]
        alone = np.concatenate([triangles[mine == its]] + [lid for _, lid in holes if (piece[lid] == its).any()])
        others = [n for n in kept if n != number]
        left = volume(solid(points, np.concatenate([triangles] + [holes[n][1] for n in others]), step))
        if left > space * 0.5 and space - left < 0.3 * volume(solid(points, alone, step * 2)):
            kept, space = others, left
    if kept and holes[kept[0]][0] > widest:
        raise WideOpen(holes[kept[0]][0])
    return points, np.concatenate([triangles] + [holes[n][1] for n in kept]), [holes[n][0] for n in kept]


# ---------------------------------------------------------------- the new surface

def _thing(points, faces):
    mesh = bpy.data.meshes.new("model")
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.asarray(points, np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel().astype(np.int32))
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(len(faces), dtype=np.int32) * faces.shape[1])
    mesh.update(calc_edges=True)
    thing = bpy.data.objects.new("model", mesh)
    bpy.context.scene.collection.objects.link(thing)
    for other in bpy.context.selected_objects:
        other.select_set(False)
    thing.select_set(True)
    bpy.context.view_layer.objects.active = thing
    return thing


def _take(thing):
    """The corners and four-sided faces of an object, which is then thrown away."""
    mesh = thing.data
    points, faces = np.empty(len(mesh.vertices) * 3, np.float32), np.empty(len(mesh.loops), np.int32)
    mesh.vertices.foreach_get("co", points)
    mesh.loops.foreach_get("vertex_index", faces)
    four = len(faces) == 4 * len(mesh.polygons)
    bpy.data.meshes.remove(mesh)        # and the object with it
    if not four or not len(faces):
        raise Failed
    return points.reshape(-1, 3).astype(float), faces.reshape(-1, 4)


def solid(points, triangles, step):
    """The outside of the model on a grid of this step."""
    thing = _thing(points, triangles)
    thing.data.remesh_voxel_size, thing.data.remesh_voxel_adaptivity = step, 0
    try:
        bpy.ops.object.voxel_remesh()
    except RuntimeError:
        raise Failed from None
    return _take(thing)


def halves(faces):
    return faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def measure(points, triangles):
    a, b, c = points[triangles].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    return float(np.linalg.norm(normal, axis=1).sum() / 2), float((a * normal).sum() / 6)


def volume(made):
    return measure(made[0], halves(made[1]))[1]


def is_closed(faces):
    """Each edge has exactly two faces, which run along it in opposite directions."""
    edges = np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2)
    if len(np.unique(edges, axis=0)) != len(edges):
        return False
    _, times = np.unique(np.sort(edges, 1), axis=0, return_counts=True)
    return bool((times == 2).all())


def grid(points, triangles, count):
    """Cut the model into a grid that gives about this many faces."""
    area = measure(points, triangles)[0]
    step, low, high, best = (area / count) ** 0.5, 0.0, float("inf"), None
    for _ in range(14):
        try:
            made = solid(points, triangles, step)
        except Failed:          # a grid too coarse to catch anything
            high, step = step, step / 2 if not low else (low * step) ** 0.5
            continue
        if best is None or abs(len(made[1]) - count) < abs(len(best[1]) - count):
            best = made
        if abs(len(made[1]) - count) <= count * 0.02:
            break
        low, high = (step, high) if len(made[1]) > count else (low, step)
        step = (low * high) ** 0.5 if low and high < float("inf") else step * (len(made[1]) / count) ** 0.5
    if best is None:
        raise Failed
    return best


def _fine(area, count):
    return (area / min(max(count * 8, 40_000), 400_000)) ** 0.5


def flow(points, triangles, count):
    """Lay about this many faces along the shape, over a finer grid that gives it a sound surface."""
    area = measure(points, triangles)[0]
    fine = _fine(area, count)
    for step, evenings in ((fine, 0), (fine, 1), (fine * 0.8, 1), (fine * 1.3, 2)):
        base = solid(points, triangles, step)
        space = volume(base)
        # The laying comes out a little short of the number asked for, hence the 5 percent more.
        # Blender takes sides shorter than 0.0001 for a fault, whatever the size of the model. So enlarge it.
        thing = _thing(_even_out(*base, evenings) * ENLARGE, base[1])
        try:
            done = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=round(count * 1.05), seed=0, use_mesh_symmetry=False)
            made = _take(thing)
        except (RuntimeError, Failed):
            continue
        made = _settle(made[0] / ENLARGE, made[1], base), made[1]
        if "FINISHED" in done and is_closed(made[1]) and abs(volume(made) - space) < 0.2 * space:
            return made
    raise Failed


def _settle(points, faces, base):
    """The laying leaves ragged places and lies a little off. Even the corners out and put them back on the surface.

    Those on a sharp edge move only along it, and those where several sharp edges meet stay, or a box would get round.
    """
    surface = BVHTree.FromPolygons(base[0].tolist(), base[1].tolist())
    a, b, c, d = points[faces].transpose(1, 0, 2)
    facing = _unit(np.cross(c - a, d - b))
    edges = np.sort(np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2), 1)
    order = np.lexsort(edges.T)         # brings the two faces of each edge together
    one, other = (order // 4).reshape(-1, 2).T
    edges = edges[order[::2]]
    sharp = edges[(facing[one] * facing[other]).sum(1) < SHARP]
    creases = np.bincount(sharp.ravel(), minlength=len(points))
    for _ in range(SETTLE):
        moved = _even_out(points, faces, 1, edges)
        along = _even_out(points, faces, 1, sharp) if len(sharp) else points
        moved[creases > 0] = points[creases > 0]
        moved[creases == 2] = along[creases == 2]
        points = np.array([surface.find_nearest(mathutils.Vector(point))[0] for point in moved.tolist()])
    return points


def _even_out(points, faces, times, edges=None):
    """Move each corner halfway to the middle of its neighbours, which pulls apart those that nearly touch."""
    if edges is None:
        edges = np.unique(np.sort(np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
    ends, others = edges.ravel(), edges[:, ::-1].ravel()
    beside = np.maximum(np.bincount(ends, minlength=len(points)), 1)[:, None]
    for _ in range(times):
        middle = np.stack([np.bincount(ends, points[others, axis], len(points)) for axis in range(3)], 1) / beside
        points = (points + middle) / 2
    return points


def rebuild(points, triangles, count, layout, widest):
    """New corners and faces for a model that is about 1 wide, and what was done to it."""
    points, triangles = weld(points, triangles)
    if not len(triangles):
        raise Flat
    fine = _fine(measure(points, triangles)[0], count) * 0.8        # the finest grid finds the most leaks
    for tries in (TRIES, 0):
        at, closed, holes = close(points, triangles, widest, fine, tries)
        area = measure(at, closed)[0]
        near = (area / 60_000) ** 0.5
        outside = solid(at, closed, near)
        if volume(outside) < 1e-5 * area:
            raise Flat
        try:
            made = (flow if layout == "flow" else grid)(at, closed, count)
        except Failed:
            continue
        if volume(made) > 0.3 * volume(outside):
            return *made, holes, gaps(at, closed, outside, made, 2 * near)
        # A narrow crack was tight on one grid and leaks on another. Put a lid on every hole then.
    raise Failed


def gaps(points, triangles, outside, made, near):
    """The average and the largest distance between the outside of the old surface and the new one, seen from both."""
    old, new, hull = (BVHTree.FromPolygons(p.tolist(), f.tolist()) for p, f in ((points, triangles), made, outside))
    corners = np.concatenate([points, points[triangles].mean(1)])
    far = []
    for point in map(mathutils.Vector, corners[::max(1, len(corners) // LOOKS)].tolist()):
        place, normal, _, away = hull.find_nearest(point)
        if away < near or (point - place).dot(normal) > 0:      # what is hidden inside was left out on purpose
            far.append(new.find_nearest(point)[3])
    fresh = np.concatenate([made[0], made[0][made[1]].mean(1)])
    far += [old.find_nearest(mathutils.Vector(point))[3] for point in fresh[::max(1, len(fresh) // LOOKS)].tolist()]
    return sum(far) / len(far), max(far)


# ---------------------------------------------------------------- files

def write(path, kind, points, faces):
    """Save the model. OBJ and PLY hold four-sided faces, STL and GLB triangles."""
    three = halves(faces)
    if kind == "obj":
        with open(path, "w", encoding="ascii", newline="\n") as f:
            f.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in points.tolist())
            f.writelines(f"f {a} {b} {c} {d}\n" for a, b, c, d in (faces + 1).tolist())
        return
    with open(path, "wb") as f:
        if kind == "ply":
            f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\n"
                     f"property float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
            f.write(points.astype("<f4").tobytes())
            rows = np.empty(len(faces), [("n", "u1"), ("i", "<i4", 4)])
            rows["n"], rows["i"] = 4, faces
            f.write(rows.tobytes())
        elif kind == "stl":
            rows = np.zeros(len(three), [("n", "<f4", 3), ("p", "<f4", (3, 3)), ("_", "<u2")])
            rows["p"] = points[three]
            rows["n"] = _unit(np.cross(points[three[:, 1]] - points[three[:, 0]], points[three[:, 2]] - points[three[:, 0]]))
            f.write(bytes(80) + struct.pack("<I", len(three)) + rows.tobytes())
        else:
            f.write(_glb(points, three))


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, length, out=np.tile([0.0, 0.0, 1.0], (len(vectors), 1)), where=length > 0)


def _glb(points, triangles):
    # The numbers in the file are small ones, and the place of the model stands next to them: nothing is rounded off.
    middle = (points.min(0) + points.max(0)) / 2
    place = (points - middle).astype("<f4")
    across = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]])
    normals = np.stack([np.bincount(triangles.ravel(), np.repeat(across[:, axis], 3), len(points)) for axis in range(3)], 1)
    parts = [triangles.astype("<u4").tobytes(), place.tobytes(), _unit(normals).astype("<f4").tobytes()]
    starts = np.cumsum([0] + [len(part) for part in parts]).tolist()
    info = {"asset": {"version": "2.0", "generator": "CreativeWorkshop"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": "model", "translation": middle.tolist()}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 1, "NORMAL": 2}, "indices": 0}]}],
            "accessors": [{"bufferView": 0, "componentType": 5125, "count": triangles.size, "type": "SCALAR"},
                          {"bufferView": 1, "componentType": 5126, "count": len(points), "type": "VEC3",
                           "min": place.min(0).tolist(), "max": place.max(0).tolist()},
                          {"bufferView": 2, "componentType": 5126, "count": len(points), "type": "VEC3"}],
            "bufferViews": [{"buffer": 0, "byteOffset": start, "byteLength": len(part), "target": target}
                            for start, part, target in zip(starts, parts, (34963, 34962, 34962))],
            "buffers": [{"byteLength": starts[-1]}]}
    text = json.dumps(info, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    data = b"".join(parts)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(data)) + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(data), 0x004E4942) + data)
