"""Breaks a model into solid pieces, lets Blender's physics move them and keeps the movement as an animation."""
import functools
import itertools
import math

import bpy      # first, because it brings bmesh and mathutils with it
import bmesh
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree

RATE = 30               # keyframes for each second; viewers draw what lies between them
SIZE = 2.0              # the longest side while the pieces move, as if the model were two metres long
WELD = 1e-5             # corners closer than this are one corner
ROUGH = 0.3             # how far a rough edge may leave the straight one, for a piece one unit wide
HOLE = 0.1              # openings up to this wide are taken for faults of the model
GAP = 1e-4              # the room that a part leaves around another one in it; where both end at the same place, none would leave a skin
MOST_KNOTS = 300        # how many parts, from the largest on, are freed from others that run through them
SKIN = 0.012            # how thick a surface becomes that has no inside
DEEP = 0.75             # how far it falls at most before it breaks
EARTH = 9.81
START, BLINK = 3, 0.01  # frames that the physics needs to take over, and how short they are


class Unbreakable(Exception):
    """No pieces could be made of this model."""


def shatter(turn, settings, colour):
    """Replaces the model in the scene, turned upright, by its pieces and their movement. Returns how many there are."""
    chance = np.random.RandomState(settings["seed"])
    thing = _join(turn)
    scale, middle = _make_solid(thing.data)
    inside = bpy.data.materials.new("inside")
    thing = _untangle(thing, inside)
    points = _read(thing.data.vertices, "co", np.float32, 3).astype(np.float64)
    spots = _spread(thing, settings["pieces"], chance)
    block = _cells(spots, points.min(0), points.max(0), settings["edges"] == "rough", chance)
    broken = _cut(thing, block, inside)
    _colour_inside(broken, colour, settings["glow"])
    pieces = _take_apart(broken, _sort_out(broken, spots))
    weights, centres = (np.concatenate(part) for part in zip(*(_weigh(piece, np.zeros(len(piece.vertices), int)) for piece in pieces)))
    path = _direct(_corners(pieces, centres), spots, weights, centres, settings, chance)
    _animate(pieces, centres, path, scale, middle)
    return len(pieces)


def _join(turn):
    """The whole model as a single mesh that keeps its colours, pictures and smooth shading."""
    parts = []
    for item in bpy.context.evaluated_depsgraph_get().object_instances:
        if item.object.type == "MESH" and item.show_self and len(item.object.data.polygons):
            mesh, place = _keep(item.object.data), turn @ item.matrix_world
            mesh.transform(place)
            if place.determinant() < 0:
                mesh.flip_normals()
            parts.append(mesh)
    _clear()
    for mesh in parts:
        _free_normals(mesh)
        _exact_colours(mesh)
    return _together(parts)


def _together(parts):
    things = [_show("part", mesh) for mesh in parts]
    with bpy.context.temp_override(active_object=things[0], object=things[0], selected_objects=things, selected_editable_objects=things):
        if len(things) > 1:
            bpy.ops.object.join()
    return things[0]


def _keep(shown):
    """A copy of a mesh as it is shown, with the materials themselves instead of what Blender made of them to show it."""
    mesh = shown.copy()
    for number, material in enumerate(mesh.materials):
        mesh.materials[number] = material.original if material else None
    return mesh


def _clear():
    for thing in list(bpy.data.objects):
        bpy.data.objects.remove(thing)


def _show(name, data):
    thing = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(thing)
    return thing


def _free_normals(mesh, flat=False):
    """Keep the shading as plain directions. Blender's own way of storing it breaks when the faces around a corner change."""
    rows = mesh.corner_normals
    if flat:
        rows = np.repeat(_read(mesh.polygons, "normal", np.float32, 3), _read(mesh.polygons, "loop_total", np.int32), 0)
    else:
        rows = _read(rows, "vector", np.float32, 3)
    if "custom_normal" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["custom_normal"])
    mesh.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", rows.ravel())


def _exact_colours(mesh):
    """Colours on corners that are stored in bytes would come out too dark between two corners."""
    for name in [layer.name for layer in mesh.color_attributes if layer.data_type == "BYTE_COLOR"]:
        layer = mesh.color_attributes[name]
        domain, held = layer.domain, _read(layer.data, "color", np.float32, 4)
        mesh.color_attributes.remove(layer)
        mesh.color_attributes.new(name, "FLOAT_COLOR", domain).data.foreach_set("color", held.ravel())


def _read(rows, name, kind, width=1):
    values = np.empty(len(rows) * width, kind)
    rows.foreach_get(name, values)
    return values.reshape(-1, width) if width > 1 else values


def _loose_ends(mesh):
    """A corner of every edge that is not walked as often one way as the other. Without any, the surface encloses its inside."""
    corners = _read(mesh.loops, "vertex_index", np.int32)
    starts, totals = _read(mesh.polygons, "loop_start", np.int32), _read(mesh.polygons, "loop_total", np.int32)
    following = np.arange(1, len(corners) + 1)
    following[starts + totals - 1] = starts
    ends = corners[following]
    edges = np.minimum(corners, ends).astype(np.int64) * len(mesh.vertices) + np.maximum(corners, ends)
    _, first, which = np.unique(edges, return_index=True, return_inverse=True)
    return corners[first[np.bincount(which, np.where(corners < ends, 1, -1)) != 0]]


def _connected(mesh):
    """For each corner of the mesh the number of the connected part it belongs to."""
    return _groups(len(mesh.vertices), _read(mesh.edges, "vertices", np.int32, 2))


def _groups(count, ends):
    """The number of the group of each thing, when these pairs of things belong together."""
    group = np.arange(count)
    while True:
        low = np.minimum(group[ends[:, 0]], group[ends[:, 1]])
        new = group.copy()
        np.minimum.at(new, group[ends[:, 0]], low)
        np.minimum.at(new, group[ends[:, 1]], low)
        new = new[new]
        if np.array_equal(new, group):
            return np.unique(group, return_inverse=True)[1]
        group = new


def _make_solid(mesh):
    """Make sure that every part of the model encloses its inside. Returns how much larger it became, and the point that is now the origin."""
    points = _read(mesh.vertices, "co", np.float32, 3)
    low, high = points.min(0), points.max(0)
    scale = SIZE / float((high - low).max())
    middle = mathutils.Vector(((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]))
    mesh.transform(mathutils.Matrix.Scale(scale, 4) @ mathutils.Matrix.Translation(-middle))
    _edit(mesh, _weld)
    if len(_loose_ends(mesh)):
        _edit(mesh, _patch, *_open_parts(mesh))
    if len(_loose_ends(mesh)):
        _edit(mesh, _thicken, *_open_parts(mesh))
    _turn_out(mesh)
    _right_shading(mesh)
    return scale, middle


def _weld(build):
    """Make one corner of all that lie in the same place, but only within a shell. If two solids that touch became one,
    Blender would drop a face that both have, and leave them open."""
    build.verts.index_update()
    build.faces.index_update()
    same = bmesh.ops.find_doubles(build, verts=build.verts, dist=WELD)["targetmap"]
    home = np.arange(len(build.verts))
    for vert, target in same.items():
        home[vert.index] = target.index
    shells = _shells(build, home)
    if len(shells):
        of, at = build.faces.layers.int.new("shell"), build.verts.layers.int.new("home")
        for face, shell in zip(build.faces, shells.tolist()):
            face[of] = shell
        for vert, place in zip(build.verts, home.tolist()):
            vert[at] = place
        bmesh.ops.split_edges(build, edges=build.edges)
        first, same = {}, {}
        for vert in build.verts:
            if vert.link_faces:
                one = first.setdefault((vert.link_faces[0][of], vert[at]), vert)
                if one != vert:
                    same[vert] = one
    bmesh.ops.weld_verts(build, targetmap=same)
    if len(shells):
        build.faces.layers.int.remove(of)
        build.verts.layers.int.remove(at)


def _shells(build, home):
    """The number of the shell that each face belongs to. Nothing if no two shells meet anywhere."""
    sizes = np.array([len(face.verts) for face in build.faces])
    faces, last = np.repeat(np.arange(len(sizes)), sizes), np.cumsum(sizes) - 1
    corners = home[[vert.index for face in build.faces for vert in face.verts]]
    ends = np.roll(corners, -1)
    ends[last] = corners[last - sizes + 1]
    real = corners != ends
    faces, corners, ends = faces[real], corners[real], ends[real]
    _, which, times = np.unique(np.minimum(corners, ends).astype(np.int64) * len(home) + np.maximum(corners, ends), return_inverse=True, return_counts=True)
    order = np.argsort(which, kind="stable")
    starts = np.cumsum(times) - times
    pairs = [np.stack([faces[order[starts[times == 2]]], faces[order[starts[times == 2] + 1]]], 1)]
    build.normal_update()
    build.verts.ensure_lookup_table()
    build.faces.ensure_lookup_table()
    for start, count in zip(starts[times > 2].tolist(), times[times > 2].tolist()):
        rows = order[start:start + count]
        low = min(corners[rows[0]], ends[rows[0]])
        along = (build.verts[max(corners[rows[0]], ends[rows[0]])].co - build.verts[low].co).normalized()
        one, other = [faces[rows[(corners[rows] == low) == way]].tolist() for way in (True, False)]
        found = []
        for row, a in enumerate(one):       # inside a solid, turn from this face around the edge until the next one
            out = build.faces[a].normal
            into = out.cross(along)
            for column, b in enumerate(other):
                to = along.cross(build.faces[b].normal)
                angle = math.atan2(-to.dot(out), to.dot(into)) % math.tau
                found.append((round(angle if angle > 1e-3 else math.tau, 3), abs(row - column), a, b))      # of equal ones, those that come in the same order
        taken = set()
        for _, _, a, b in sorted(found):
            if (a, 0) not in taken and (b, 1) not in taken:
                taken |= {(a, 0), (b, 1)}
                pairs.append([(a, b)])
    shells = _groups(len(sizes), np.concatenate(pairs))
    used = np.unique(corners)
    return shells if len(np.unique(shells[faces])) > len(np.unique(_groups(len(home), np.stack([corners, ends], 1))[used])) else ()


def _edit(mesh, change, *more):
    build = bmesh.new()
    build.from_mesh(mesh)
    change(build, *more)
    build.to_mesh(mesh)
    build.free()


def _open_parts(mesh):
    """The connected part of each corner, and which of the parts are open."""
    group = _connected(mesh)
    is_open = np.zeros(group.max() + 1, bool)
    is_open[group[_loose_ends(mesh)]] = True
    return group, is_open


def _patch(build, group, is_open):
    """Close small holes, which scans and generated models often have without anybody noticing."""
    bmesh.ops.recalc_face_normals(build, faces=[face for face in build.faces if is_open[group[face.verts[0].index]]])
    seen, rims = set(), []
    for edge in [edge for edge in build.edges if edge.is_boundary]:
        rim, more = [], [edge]
        while more:
            one = more.pop()
            if one not in seen:
                seen.add(one)
                rim.append(one)
                more += [other for vert in one.verts for other in vert.link_edges if other.is_boundary]
        if rim and np.ptp([vert.co for one in rim for vert in one.verts], 0).max() < HOLE:
            rims += rim
    for face in bmesh.ops.holes_fill(build, edges=rims, sides=0)["faces"] if rims else ():
        for corner in face.loops:
            beside = corner.link_loop_radial_next
            corner.copy_from(beside if beside.vert == corner.vert else beside.link_loop_next)
        face.material_index = face.loops[0].link_loop_radial_next.face.material_index
    _in_order(build)


def _in_order(build):
    """New edges and faces come in another order each time."""
    build.verts.index_update()
    for rows in (build.edges, build.faces):
        for number, row in enumerate(sorted(rows, key=lambda row: sorted(vert.index for vert in row.verts))):
            row.index = number
        rows.sort()


def _thicken(build, group, is_open):
    """Give open parts a thickness, like the shell of an egg."""
    faces = [face for face in build.faces if is_open[group[face.verts[0].index]]]
    for face in build.faces:
        face.tag = False
    for face in faces:
        face.tag = True
    bmesh.ops.split_edges(build, edges=[edge for edge in build.edges if len(edge.link_faces) > 2 and edge.link_faces[0].tag])
    bmesh.ops.recalc_face_normals(build, faces=faces)
    bmesh.ops.split_edges(build, edges=[edge for edge in build.edges if len(edge.link_faces) == 2 and edge.link_faces[0].tag and not edge.is_contiguous])
    build.normal_update()
    home, places = build.verts.layers.int.new("home"), []
    for number, vert in enumerate(build.verts):
        vert[home] = number
        places.append(vert.co.copy())
    pushes, slant = [mathutils.Vector() for _ in places], [1.0] * len(places)
    for face in faces:
        for corner in face.loops:
            pushes[corner.vert[home]] += face.normal * corner.calc_angle()
    for push in pushes:
        push.normalize()
    for face in faces:
        for vert in face.verts:
            slant[vert[home]] = min(slant[vert[home]], face.normal.dot(pushes[vert[home]]))
    bmesh.ops.solidify(build, geom=faces, thickness=SKIN)
    for vert in build.verts:        # its own steps differ a little each time, and grow thorns at sharp corners
        number = vert[home]
        if (side := (vert.co - places[number]).dot(pushes[number])):
            vert.co = places[number] + pushes[number] * math.copysign(SKIN * min(1 / max(slant[number], 0.1), 1.75), side)
    build.verts.layers.int.remove(home)
    _in_order(build)


def _turn_out(mesh):
    """A closed part that is inside out is a hole in the part around it. Where there is none around it, turn it.
    If it can be seen from the inside only and has the others within it, it is the outline of a cartoon figure, which no piece can have."""
    mesh.calc_loop_triangles()
    points, corners = _read(mesh.vertices, "co", np.float32, 3), _read(mesh.loop_triangles, "vertices", np.int32, 3)
    group = _connected(mesh)
    of = group[corners[:, 0]]
    volume = _weigh(mesh, group)[0]
    if not (volume < 0).any():
        return
    seen_through = np.array([bool(material and material.use_backface_culling) for material in mesh.materials] or [False])
    one_sided = np.zeros(len(volume), bool)
    one_sided[of] = seen_through[np.minimum(_read(mesh.loop_triangles, "material_index", np.int32), len(seen_through) - 1)]
    solid = volume[of] >= 0
    tree = BVHTree.FromPolygons(points.tolist(), corners[solid].tolist(), all_triangles=True) if solid.any() else None
    turned, outline = np.zeros(len(volume), bool), np.zeros(len(volume), bool)
    first = np.unique(group, return_index=True)[1]
    for part in np.flatnonzero(volume < 0):
        if tree is None or not _inside(tree, points[first[part]]):
            around = points[group == part]
            outline[part] = one_sided[part] and solid.any() and _holds(around, points[np.unique(corners[solid])])
            turned[part] = not outline[part]

    def change(build):
        bmesh.ops.reverse_faces(build, faces=[face for face in build.faces if turned[group[face.verts[0].index]]])
        bmesh.ops.delete(build, geom=[vert for vert in build.verts if outline[group[vert.index]]], context="VERTS")

    _edit(mesh, change)


def _untangle(thing, inside):
    """Where parts run through each other, the smaller one keeps the place. If both filled it, their broken faces would flicker."""
    mesh, group = thing.data, _connected(thing.data)
    points, volume = _read(mesh.vertices, "co", np.float32, 3), _weigh(mesh, group)[0]
    low, high = np.full((len(volume), 3), np.inf), np.full((len(volume), 3), -np.inf)
    np.minimum.at(low, group, points)
    np.maximum.at(high, group, points)
    order = np.argsort(-volume, kind="stable")
    solids = order[volume[order] > 0]
    beside = {}
    for number, one in enumerate(solids[:MOST_KNOTS]):
        rest = solids[number + 1:]
        beside[one] = rest[(low[rest] < high[one] - GAP).all(1) & (high[rest] > low[one] + GAP).all(1)]
    if not any(len(rest) for rest in beside.values()):
        return thing
    home = np.arange(len(volume))
    for hollow in np.flatnonzero(volume <= 0):          # it belongs to the smallest solid that it is in
        around = [one for one in solids[::-1] if (low[one] <= low[hollow]).all() and (high[one] >= high[hollow]).all()]
        home[hollow] = next((one for one in around if _inside(_tree(mesh, group == one), points[np.argmax(group == hollow)])), hollow)
    faces = home[group[_read(mesh.loops, "vertex_index", np.int32)[_read(mesh.polygons, "loop_start", np.int32)]]]
    whole = {part.attributes["piece"].data[0].value: part for part in _take_apart(mesh, faces)}
    things, shapes = {}, {}         # not in the scene, where each would cost time
    for one, part in whole.items():
        things[one], shapes[one] = bpy.data.objects.new("part", part), bpy.data.objects.new("shape", part.copy())
        shapes[one].data.vertices.foreach_set("co", _swollen(part, GAP).ravel())
    for one, rest in beside.items():
        if len(rest):
            tools = bpy.data.collections.new("tools")
            for other in rest:
                tools.objects.link(shapes[other])
            bpy.context.scene.collection.objects.link(things[one])
            left = _carve(things[one], tools, "DIFFERENCE")
            bpy.context.scene.collection.objects.unlink(things[one])
            bpy.data.collections.remove(tools)
            if len(left.polygons) == 0:
                del whole[one]
            elif abs(_weigh(left, np.zeros(len(left.vertices), int))[0][0] - volume[home == one].sum()) > 1e-6:
                left.materials.append(inside)
                skin = _read(left.polygons, "material_index", np.int32)
                skin[_read(left.attributes["piece"].data, "value", np.int32) != one] = len(left.materials) - 1
                left.polygons.foreach_set("material_index", skin)
                whole[one] = left
    _clear()
    thing = _together(list(whole.values()))
    thing.data.attributes.remove(thing.data.attributes["piece"])        # from now on it is the number of a cell
    _right_shading(thing.data)
    return thing


def _swollen(mesh, much):
    return _read(mesh.vertices, "co", np.float32, 3) + _read(mesh.vertex_normals, "vector", np.float32, 3) * much


def _tree(mesh, chosen):
    """The surface of the chosen corners, to shoot rays at."""
    mesh.calc_loop_triangles()
    rows = _read(mesh.loop_triangles, "vertices", np.int32, 3)
    return BVHTree.FromPolygons(_read(mesh.vertices, "co", np.float32, 3).tolist(), rows[chosen[rows[:, 0]]].tolist(), all_triangles=True)


def _carve(thing, tool, way):
    """What is left of a solid thing. Its new faces keep the material of the tool."""
    change = thing.modifiers.new("cut", "BOOLEAN")
    change.operation, change.solver, change.material_mode = way, "MANIFOLD", "TRANSFER"
    if isinstance(tool, bpy.types.Collection):
        change.operand_type, change.collection = "COLLECTION", tool
    else:
        change.object = tool
    depsgraph = bpy.context.evaluated_depsgraph_get()
    left = bpy.data.meshes.new_from_object(thing.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
    thing.modifiers.remove(change)
    _drop_folds(left)
    return left


def _drop_folds(mesh):
    """Two faces back to back on the same corners have nothing between them. The export would keep only one, which leaves a hole."""
    corners, starts = _read(mesh.loops, "vertex_index", np.int32).astype(np.int64), _read(mesh.polygons, "loop_start", np.int32)
    if not len(starts):
        return
    alike = np.stack([np.add.reduceat(corners ** power, starts) for power in (0, 1, 2)], 1)
    _, which, times = np.unique(alike, axis=0, return_inverse=True, return_counts=True)
    first, folds = {}, []
    for number in np.flatnonzero(times[which.ravel()] > 1).tolist():
        face = frozenset(mesh.polygons[number].vertices)
        if face in first and mesh.polygons[number].normal.dot(mesh.polygons[first[face]].normal) < 0:
            folds += [first.pop(face), number]
        else:
            first[face] = number
    if folds:
        gone = set(folds)
        _edit(mesh, lambda build: bmesh.ops.delete(build, geom=[face for face in build.faces if face.index in gone], context="FACES"))


def _holds(around, points):
    """Whether most of these points lie within the reach of those."""
    return ((points > around.min(0)) & (points < around.max(0))).all(1).mean() > 0.5


def _inside(tree, point):
    way, depth, place = mathutils.Vector((0.5773, 0.2113, 0.7887)).normalized(), 0, mathutils.Vector(point)
    while True:
        hit, normal, _, _ = tree.ray_cast(place, way)
        if hit is None:
            return depth > 0
        depth += 1 if normal.dot(way) > 0 else -1
        place = hit + way * WELD


def _right_shading(mesh):
    """Turning and copying faces leaves some of them shaded from behind."""
    flat = np.repeat(_read(mesh.polygons, "normal", np.float32, 3), _read(mesh.polygons, "loop_total", np.int32), 0)
    kept = mesh.attributes["custom_normal"].data
    shade = _read(kept, "vector", np.float32, 3)
    side = (shade * flat).sum(1)
    shade[side < 0] *= -1
    shade[np.abs(side) < 0.15] = flat[np.abs(side) < 0.15]
    kept.foreach_set("vector", shade.ravel())


def _spread(thing, count, chance):
    """Places for the middles of the pieces, inside the model and more of them where it is thick."""
    mesh = thing.data
    mesh.calc_loop_triangles()
    points = _read(mesh.vertices, "co", np.float32, 3).astype(np.float64)
    first, second, third = (points[row] for row in _read(mesh.loop_triangles, "vertices", np.int32, 3).T)
    across = np.cross(second - first, third - first)
    double = np.linalg.norm(across, axis=1)
    if not double.sum() > 0:
        raise Unbreakable
    picked = chance.choice(len(double), count * 40, p=double / double.sum())
    along, up = chance.random_sample((2, len(picked), 1))
    along, up = np.where(along + up > 1, (1 - along, 1 - up), (along, up))
    places = first[picked] + (second - first)[picked] * along + (third - first)[picked] * up
    ways = -across[picked] / double[picked, None]
    depth = np.zeros(len(picked))
    for number, (place, way) in enumerate(zip(places + ways * WELD, ways)):
        hit, where, _, _ = thing.ray_cast(place, way)
        depth[number] = max((where - mathutils.Vector(place)).length, WELD) if hit else WELD
    places += ways * (depth * chance.random_sample(len(depth)))[:, None]
    places = places[chance.choice(len(places), count * 10, replace=False, p=depth / depth.sum())]
    middles, gap = [places[0]], np.linalg.norm(places - places[0], axis=1)
    while len(middles) < count:
        some = chance.choice(len(places), 2, replace=False)      # of more, the pieces would be too much alike
        best = places[some[np.argmax(gap[some])] if gap[some].any() else np.argmax(gap)]
        middles.append(best)
        gap = np.minimum(gap, np.linalg.norm(places - best, axis=1))
    return np.array(middles)


def _cell(middles, number, low, high):
    """The flat sides of the space that is nearer to this middle than to any other, each with its neighbour's number."""
    own, ends = middles[number], np.stack([low, high])
    sides = [(-1, np.stack([ends[[int(c) for c in corner], range(3)] for corner in side.split()])) for side in (
        "000 010 110 100", "001 101 111 011", "000 100 101 001", "010 011 111 110", "000 001 011 010", "100 110 111 101")]
    far, reach = np.linalg.norm(middles - own, axis=1), np.inf
    for other in np.argsort(far)[1:]:
        if far[other] / 2 > reach:
            break
        way = (middles[other] - own) / far[other]
        wall = way @ (middles[other] + own) / 2
        kept, seam = [], {}
        for neighbour, side in sides:
            over = side @ way - wall
            within = over <= 0
            if within.all():
                kept.append((neighbour, side))
            elif within.any():
                outline = []
                for here in range(len(side)):
                    there = (here + 1) % len(side)
                    if within[here]:
                        outline.append(side[here])
                    if within[here] != within[there]:
                        near, off = (here, there) if within[here] else (there, here)
                        outline.append(side[near] + (side[off] - side[near]) * (over[near] / (over[near] - over[off])))
                        if within[here]:
                            leave = outline[-1]
                        else:
                            enter = outline[-1]
                if not np.array_equal(enter, leave):
                    seam[enter.tobytes()] = leave
                kept.append((neighbour, np.array(outline)))
        if seam:
            cap = [next(iter(seam.values()))]
            while len(cap) < len(seam):
                cap.append(seam[cap[-1].tobytes()])
            kept.append((int(other), np.array(cap)))
            reach = math.sqrt(max(((side - own) ** 2).sum(1).max() for _, side in kept))
        sides = kept
    return sides


def _cells(middles, low, high, rough, chance):
    """A block of cells that fill the space around the model without a gap, one for each middle."""
    size = (np.prod(high - low + 0.2) / len(middles)) ** (1 / 3)
    margin = 0.1 + (ROUGH * size if rough else 0)
    low, high = low - margin, high + margin
    shake, seams = _shaker(chance, size, low, high, margin), {}
    points, faces, owners, start = [], [], [], 0
    for number in range(len(middles)):
        sides = _cell(middles, number, low, high)
        if rough:
            sides = [tile for neighbour, side in sides for tile in _tiles(side, seams, (min(number, neighbour), max(number, neighbour)), size / 6)]
        else:
            sides = [side for _, side in sides]
        flat = np.concatenate(sides)
        _, first, same = np.unique(flat, axis=0, return_index=True, return_inverse=True)
        points.append(shake(flat[first]) if rough else flat[first])
        at = 0
        for side in sides:
            ring = same.ravel()[at:at + len(side)]
            at += len(side)
            ring = ring[ring != np.roll(ring, 1)]
            if len(ring) > 2:
                faces.append((ring + start).tolist())
                owners.append(number)
        start += len(first)
    block = bpy.data.meshes.new("block")
    block.from_pydata(np.concatenate(points).tolist(), [], faces)
    block.attributes.new("piece", "INT", "FACE").data.foreach_set("value", np.array(owners, np.int32) + 1)
    return block


def _tiles(side, seams, seam, step):
    """Small triangles for a side that will be rough. Both cells at a seam get the same ones, so that they still fit."""
    ring = []
    for here, there in zip(side, np.roll(side, -1, 0)):
        turned = tuple(here) > tuple(there)
        one, two = (there, here) if turned else (here, there)
        parts = max(1, math.ceil(np.linalg.norm(two - one) / step))
        line = one + (two - one) * (np.arange(parts + 1) / parts)[:, None]
        line[-1] = two
        ring.append((line[::-1] if turned else line)[:-1])
    ring, middle = np.concatenate(ring), side.mean(0)
    facing = sum(np.cross(a - middle, b - middle) for a, b in zip(side, np.roll(side, -1, 0)))
    if seam[0] < 0 or np.linalg.norm(facing) < step ** 2 * 1e-4:        # the outside of the block, or hardly a side at all
        return [ring]
    if seam in seams:
        old, inner, corners = seams[seam]
        same = np.linalg.norm(old[:, None] - ring[None], axis=2).argmin(1)
        if len(np.unique(same)) == len(ring) == len(old):
            every = np.concatenate([ring[same], inner])
            return [every[row[::-1]] for row in corners]
    long = side[np.argmax(np.linalg.norm(side - middle, axis=1))] - middle
    along = long / np.linalg.norm(long)
    up = np.cross(facing, along)
    up /= np.linalg.norm(up)
    flat = np.stack([(ring - middle) @ along, (ring - middle) @ up], 1)
    reach = int(np.abs(flat).max() / step) + 1
    across, down = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1))
    grid = np.stack([(across + down % 2 / 2).ravel(), down.ravel() * 0.866], 1) * step
    ways = np.roll(flat, -1, 0) - flat
    lengths = np.linalg.norm(ways, axis=1)
    ways, starts = ways[lengths > 1e-9] / lengths[lengths > 1e-9, None], flat[lengths > 1e-9]
    depth = ways[:, 0] * (grid[:, None, 1] - starts[:, 1]) - ways[:, 1] * (grid[:, None, 0] - starts[:, 0])
    grid = grid[depth.min(1) > step * 0.4]
    spots = np.concatenate([flat, grid])
    found = mathutils.geometry.delaunay_2d_cdt([mathutils.Vector(spot) for spot in spots.tolist()], [], [list(range(len(flat)))], 1, 1e-9)
    if len(found[0]) != len(spots):
        return [ring]
    origin = np.array([was[0] for was in found[3]])
    corners = [origin[list(row)] for row in found[2]]
    inner = middle + grid[:, :1] * along + grid[:, 1:] * up
    seams[seam] = ring, inner, corners
    every = np.concatenate([ring, inner])
    return [every[row] for row in corners]


def _shaker(chance, size, low, high, margin):
    """Moves points a little, and points that are close to each other alike. The outside of the block stays as it is."""
    waves = []
    for octave in (1, 2, 4, 8):
        ways, pushes = chance.normal(size=(2, 8, 3))
        ways *= 2 * math.pi * octave / (2.2 * size) / np.linalg.norm(ways, axis=1, keepdims=True)
        pushes *= 0.045 * size / octave / np.linalg.norm(pushes, axis=1, keepdims=True)
        waves.append((ways, pushes, chance.random_sample(8) * 2 * math.pi))

    def shake(points):
        push = sum(np.sin(points @ ways.T + shift) @ pushes for ways, pushes, shift in waves)
        push *= ROUGH * size / np.maximum(np.linalg.norm(push, axis=1, keepdims=True), ROUGH * size)
        return points + push * np.clip(np.minimum(points - low, high - points).min(1, keepdims=True) / margin, 0, 1)

    return shake


def _cut(thing, block, inside):
    """All pieces at once, in one mesh. Faces that were inside have the last material."""
    block.materials.append(inside)
    _free_normals(block, flat=True)
    broken = _carve(thing, _show("knife", block), "INTERSECT")
    _clear()
    if not len(broken.polygons):
        raise Unbreakable
    materials, skin = list(broken.materials), _read(broken.polygons, "material_index", np.int32)
    last = materials.index(inside)
    broken.materials.clear()
    for material in materials[:last] + materials[last + 1:] + [inside]:
        broken.materials.append(material)
    broken.polygons.foreach_set("material_index", np.where(skin == last, len(materials) - 1, skin - (skin > last)).astype(np.int32))
    return broken


def _colour_inside(broken, colour, glow):
    """What was inside gets the chosen colour, or else that of the outside next to it, as if it went all the way through."""
    count = len(broken.materials) - 1
    if colour:
        _paint(broken.materials[count], colour, glow)
        return
    skin, totals = _read(broken.polygons, "material_index", np.int32), _read(broken.polygons, "loop_total", np.int32)
    inner, area = skin == count, _read(broken.polygons, "area", np.float32)
    edges, faces = _read(broken.loops, "edge_index", np.int32), np.repeat(np.arange(len(totals)), totals)
    order = np.argsort(edges, kind="stable")
    pair = np.flatnonzero(edges[order][1:] == edges[order][:-1])
    one, two = faces[order][pair], faces[order][pair + 1]
    one, two = np.append(one, two), np.append(two, one)
    points, ends = _read(broken.vertices, "co", np.float32, 3), _read(broken.edges, "vertices", np.int32, 2)
    long = np.tile(np.linalg.norm(points[ends[:, 0]] - points[ends[:, 1]], axis=1)[edges[order][pair]], 2)
    while (next_to := (skin[one] == count) & (skin[two] < count)).any():
        meets, which = np.unique(one[next_to].astype(np.int64) * count + skin[two[next_to]], return_inverse=True)
        meets = meets[np.argsort(np.bincount(which, long[next_to]), kind="stable")]     # of several, the longest border counts
        skin[meets // count] = meets % count
    skin[skin == count] = np.argmax(np.bincount(skin[~inner], area[~inner], count))
    old, used = list(broken.materials)[:count], np.unique(skin[inner])
    shades = layer = None
    if any(_pictured(old[number]) for number in used):
        shades = _soak(broken, ends, ~np.repeat(inner, totals), np.repeat(skin, totals), old)
        corners = _read(broken.loops, "vertex_index", np.int32)
        layer = _store(broken, shades[corners], np.repeat(inner, totals), old)
    new = []
    for number in used:
        if _pictured(old[number]):
            shade = shades[corners[np.repeat(inner & (skin == number), totals)]].mean(0)
        else:
            shade = _colour_of(old[number]).default_value[:3] if _colour_of(old[number]) else (0.5, 0.5, 0.5)
        new.append(_lining(old[number], shade, glow, layer))
    broken.materials.clear()
    for material in old + new:
        broken.materials.append(material)
    skin[inner] = count + np.searchsorted(used, skin[inner])
    broken.polygons.foreach_set("material_index", skin)


def _store(broken, shades, inner, materials):
    """Keep the colours of the inside on its corners. Returns the name of their layer, which is that of the outside if it has one, as a GLB holds only one."""
    nodes = [node for material in materials if _pictured(material) for node in material.node_tree.nodes]
    layer = next((broken.color_attributes[name] for name in map(_layer, nodes) if name in broken.color_attributes), None)
    if layer is None:
        layer = broken.color_attributes.new("inside", "FLOAT_COLOR", "CORNER")
    elif layer.domain != "CORNER":
        name, held = layer.name, _read(layer.data, "color", np.float32, 4)[_read(broken.loops, "vertex_index", np.int32)]
        broken.color_attributes.remove(layer)
        layer = broken.color_attributes.new(name, "FLOAT_COLOR", "CORNER")
        layer.data.foreach_set("color", held.ravel())
    held = _read(layer.data, "color", np.float32, 4)
    held[inner] = np.insert(shades[inner], 3, 1, 1)
    layer.data.foreach_set("color", held.ravel())
    return layer.name


def _layer(node):
    """The name of the colours on the corners that a node reads, if it does."""
    return getattr(node, {"VERTEX_COLOR": "layer_name", "ATTRIBUTE": "attribute_name"}.get(node.type, ""), "")


def _soak(broken, ends, outer, skin, materials):
    """The colour of every corner of the mesh: outside what its material shows there, and inside what seeps in from the outside."""
    corners, count = _read(broken.loops, "vertex_index", np.int32), len(broken.vertices)
    seen = np.full((len(corners), 3), 0.5)
    for number in np.unique(skin[outer]):
        here, colour = outer & (skin == number), _colour_of(materials[number])
        if colour:
            seen[here] = _shown(colour, broken, here)
    times = np.bincount(corners[outer], minlength=count)
    known = times > 0
    shades = np.stack([np.bincount(corners[outer], seen[outer, part], count) for part in range(3)], 1) / np.maximum(times, 1)[:, None]
    shades[~known] = shades[known].mean(0)
    one, two = np.append(ends[:, 0], ends[:, 1]), np.append(ends[:, 1], ends[:, 0])
    into = ~known[one]
    one, two, reached = one[into], two[into], known.copy()
    for step in range(200):
        from_there = reached[two]
        if step > 20 and from_there.all():
            break
        times = np.bincount(one[from_there], minlength=count)
        now = times > 0
        for part in range(3):
            shades[now, part] = np.bincount(one[from_there], shades[two[from_there], part], count)[now] / times[now]
        reached |= now
    return shades


def _shown(socket, broken, here):
    """The colours that arrive at a socket on these corners of the mesh."""
    if not socket.is_linked:
        return np.array(socket.default_value[:3])
    node = socket.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image and broken.uv_layers:
        picture = node.image.copy()
        width, height = (min(side, 1024) for side in picture.size)
        picture.scale(width, height)
        dots = np.empty(width * height * 4, np.float32)
        picture.pixels.foreach_get(dots)
        light = picture.is_float or picture.colorspace_settings.name != "sRGB"
        bpy.data.images.remove(picture)
        across, up = (_places(node, broken, here) * (width, height)).astype(int).T
        found = dots.reshape(height, width, 4)[np.minimum(up, height - 1), np.minimum(across, width - 1), :3].astype(np.float64)
        return found if light else np.where(found <= 0.04045, found / 12.92, ((found + 0.055) / 1.055) ** 2.4)
    if _layer(node) in broken.color_attributes:
        layer = broken.color_attributes[_layer(node)]
        return _read(layer.data, "color", np.float32, 4)[here if layer.domain == "CORNER" else _read(broken.loops, "vertex_index", np.int32)[here], :3]
    parts = [_shown(entry, broken, here) for entry in node.inputs if entry.type == "RGBA" and entry.enabled]
    return math.prod(parts) if parts else np.full(3, 0.5)


def _places(node, broken, here):
    """Where in a picture these corners of the mesh lie, from 0 to 1."""
    source, moves = node.inputs["Vector"], []
    while source.is_linked and source.links[0].from_node.type == "MAPPING":
        moves.append(source.links[0].from_node.inputs)
        source = moves[-1]["Vector"]
    name = source.links[0].from_node.uv_map if source.is_linked and source.links[0].from_node.type == "UVMAP" else ""
    places = _read((broken.uv_layers.get(name) or broken.uv_layers[0]).data, "uv", np.float32, 2)[here].astype(np.float64)
    for move in reversed(moves):
        turn = mathutils.Euler(move["Rotation"].default_value).to_matrix()
        places = places * move["Scale"].default_value[:2] @ np.array(turn)[:2, :2].T + move["Location"].default_value[:2]
    places = np.nan_to_num(places)
    if node.extension == "MIRROR":
        return 1 - np.abs(places % 2 - 1)
    return places % 1 if node.extension == "REPEAT" else places.clip(0, 1)


def _lining(material, shade, glow, layer):
    """The same material without its pictures."""
    lining = material.copy() if _body(material) else bpy.data.materials.new("inside")
    lining.name = f"inside of {material.name}" if material else "inside"
    nodes, body = lining.node_tree, _body(lining)
    for socket in body.inputs:
        for link in list(socket.links):
            nodes.links.remove(link)
            if socket.name == "Emission Color":
                body.inputs["Emission Strength"].default_value = 0
    _paint(lining, shade, glow)
    if _pictured(material):
        colours = nodes.nodes.new("ShaderNodeVertexColor")
        colours.layer_name = layer
        nodes.links.new(colours.outputs["Color"], body.inputs["Base Color"])
    return lining


def _body(material):
    return next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None) if material and material.node_tree else None


def _colour_of(material):
    """The input that holds the colour of a material, also of one that no light changes."""
    if _body(material):
        return _body(material).inputs["Base Color"]
    return next((node.inputs["Color"] for node in material.node_tree.nodes if node.type == "EMISSION"), None) if material and material.node_tree else None


def _pictured(material):
    return _colour_of(material) and _colour_of(material).is_linked


def _paint(material, colour, glow):
    body = _body(material).inputs
    body["Base Color"].default_value = *colour, 1
    if glow:
        body["Emission Color"].default_value, body["Emission Strength"].default_value = (*colour, 1), glow


def _sort_out(broken, middles):
    """The number of the piece that each face belongs to. What was cut from one cell stays together only where it touches."""
    points, swollen = _read(broken.vertices, "co", np.float32, 3).astype(np.float64), _swollen(broken, GAP * 2)
    starts, totals = _read(broken.polygons, "loop_start", np.int32), _read(broken.polygons, "loop_total", np.int32)
    corners = _read(broken.loops, "vertex_index", np.int32)
    bit = _connected(broken)
    count, of = bit.max() + 1, bit[corners[starts]]
    volume, centre = _weigh(broken, bit)
    crumb = volume.sum() / len(middles) / 200
    cell = np.zeros(count, np.int32)
    np.maximum.at(cell, of, _read(broken.attributes["piece"].data, "value", np.int32))
    for lone in np.flatnonzero(cell == 0):          # all of it lies in one cell, so there is no cut that knows which
        cell[lone] = np.argmin(((middles - centre[lone]) ** 2).sum(1)) + 1
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(low, bit, points - GAP)
    np.maximum.at(high, bit, points + GAP)
    rows = np.split(np.argsort(of, kind="stable"), np.cumsum(np.bincount(of, minlength=count))[:-1])

    @functools.cache
    def tree(part, grown=False):
        faces = [corners[starts[row]:starts[row] + totals[row]].tolist() for row in rows[part]]
        names = {corner: number for number, corner in enumerate(dict.fromkeys(itertools.chain.from_iterable(faces)))}
        return BVHTree.FromPolygons((swollen if grown else points)[list(names)].tolist(), [[names[corner] for corner in face] for face in faces])

    owner = np.arange(count)
    for one in np.unique(cell):
        bits = np.flatnonzero((cell == one) & (volume > crumb))
        meet = (low[bits][:, None] <= high[bits]).all(2)
        for a, b in np.argwhere(np.triu(meet & meet.T, 1)):
            a, b = bits[a], bits[b]
            if owner[a] != owner[b] and tree(a, True).overlap(tree(b)):
                owner[owner == owner[a]] = owner[b]
    size = np.bincount(owner, volume, count)
    kept = np.argsort(-size, kind="stable")[:len(middles) * 4]
    kept = kept[size[kept] > crumb]
    if not len(kept):
        raise Unbreakable
    for small in np.setdiff1d(np.unique(owner), kept):      # crumbs, or too many to move alone: they go with the nearest
        same = kept[cell[kept] == cell[small]]
        near = same if len(same) else kept
        owner[owner == small] = near[np.argmin(((centre[near] - centre[small]) ** 2).sum(1))]
    return np.unique(owner, return_inverse=True)[1][of]


def _weigh(mesh, group):
    """The volume and the centre of gravity of each group of corners."""
    mesh.calc_loop_triangles()
    rows = _read(mesh.loop_triangles, "vertices", np.int32, 3)
    points = _read(mesh.vertices, "co", np.float32, 3).astype(np.float64)
    first, second, third = (points[row] for row in rows.T)
    share, of, count = (first * np.cross(second, third)).sum(1) / 6, group[rows[:, 0]], group.max() + 1
    volume = np.bincount(of, share, count)
    centre = np.stack([np.bincount(of, share * (first + second + third)[:, n] / 4, count) for n in range(3)], 1)
    middle = np.stack([np.bincount(group, points[:, n], count) for n in range(3)], 1) / np.bincount(group, minlength=count)[:, None]
    heavy = volume > 1e-9
    middle[heavy] = centre[heavy] / volume[heavy, None]
    return volume, middle


def _take_apart(mesh, numbers):
    """A mesh for each number that the faces have."""
    if "piece" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["piece"])
    mesh.attributes.new("piece", "INT", "FACE").data.foreach_set("value", numbers.astype(np.int32))
    whole = _show("whole", mesh)
    group = bpy.data.node_groups.new("take apart", "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    start, end = group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")
    split, name = group.nodes.new("GeometryNodeSplitToInstances"), group.nodes.new("GeometryNodeInputNamedAttribute")
    split.domain, name.data_type, name.inputs["Name"].default_value = "FACE", "INT", "piece"
    group.links.new(start.outputs[0], split.inputs["Geometry"])
    group.links.new(name.outputs["Attribute"], split.inputs["Group ID"])
    group.links.new(split.outputs["Instances"], end.inputs[0])
    whole.modifiers.new("take apart", "NODES").node_group = group
    pieces = [_keep(item.object.data) for item in bpy.context.evaluated_depsgraph_get().object_instances if item.is_instance]
    bpy.data.objects.remove(whole)
    return pieces


def _corners(pieces, centres):
    """The outermost corners of each piece, seen from its middle."""
    turn, up = np.arange(256) * math.pi * (3 - math.sqrt(5)), 1 - (np.arange(256) + 0.5) / 128
    ways = np.stack([np.cos(turn) * np.sqrt(1 - up ** 2), np.sin(turn) * np.sqrt(1 - up ** 2), up], 1)
    found = []
    for piece, centre in zip(pieces, centres):
        points = _read(piece.vertices, "co", np.float32, 3).astype(np.float64) - centre
        found.append(points[np.unique((points @ ways.T).argmax(0))])
    return found


def _hulls(corners, centres, spots):
    """The shapes that the physics works with. No two overlap, or it would fling them apart before they move."""
    found = [points + centre for points, centre in zip(corners, centres)]
    cells = ((spots[:, None] - centres) ** 2).sum(2).argmin(0)
    middles = centres + np.arange(len(centres))[:, None] * (1e-6, 0, 0)       # a ring and what it is around have the same centre
    for number, (points, cell) in enumerate(zip(found, cells)):
        points = _between(points, spots[cell], np.delete(spots, cell, 0))
        others = (cells == cell) & (np.arange(len(cells)) != number)
        found[number] = (_between(points, middles[number], middles[others]) - centres[number]) * 0.98
    return found


def _between(points, middle, others):
    """Draws points towards their middle until they are nearer to it than to the others."""
    walls = (others - middle) / 2
    reach = ((points - middle) @ walls.T / (walls ** 2).sum(1)).max(1, initial=1)       # 1 on the wall
    return middle + (points - middle) / reach[:, None]


def _direct(corners, spots, weights, centres, settings, chance):
    """Where each piece is at every keyframe: its place, then its turn as a quaternion."""
    frames, still = round(settings["seconds"] * RATE), round(settings["hold"] * RATE)
    moving = frames - still
    if settings["play"] == "apart":
        path = _move(corners, spots, weights, centres, settings, moving, moving / RATE * settings["speed"], chance)
        return np.concatenate([path[:1].repeat(still, 0), path])
    if settings["play"] == "loop":
        moving = moving // 2
    # On the way back everything is slowest where it turns round, as a ball is that was thrown up.
    path = _move(corners, spots, weights, centres, settings, moving, moving / RATE * settings["speed"] / 2, chance)
    part = np.arange(moving + 1) / moving
    at = moving * (2 * part - part ** 2)
    before = np.minimum(at.astype(int), moving - 1)
    share = (at - before)[:, None, None]
    turned = np.sign((path[1:, :, 3:] * path[:-1, :, 3:]).sum(2, keepdims=True))
    after = path[1:].copy()
    after[:, :, 3:] *= np.where(turned == 0, 1, turned)
    path = path[before] * (1 - share) + after[before] * share
    path[:, :, 3:] /= np.linalg.norm(path[:, :, 3:], axis=2, keepdims=True)
    if settings["play"] == "together":
        return np.concatenate([path[::-1], path[:1].repeat(still, 0)])
    return np.concatenate([path[:1].repeat(frames - 2 * moving, 0), path, path[-2::-1]])


def _push(style, weights, centres, total, force, chance):
    """How long each piece waits before it moves, and how fast it starts and turns."""
    count, low, high = len(centres), centres.min(0), centres.max(0)
    middle, tall = weights @ centres / weights.sum(), np.maximum(high - low, 0.1)
    lot, spin, wait = chance.random_sample((count, 4)), chance.normal(size=(count, 3)) * force, np.zeros(count)
    if style == "burst":            # from a little behind and below the middle, so that it comes towards the viewer
        way = centres - middle - (0, 0.35, -0.25)
        far = np.linalg.norm(way, axis=1, keepdims=True)
        speed, spin = way / far * (2.5 + 1.7 * lot[:, :1]) / (0.6 + far) + np.array([0, -1, 1.5]) * lot[:, 1:2], spin * 3
    elif style == "drop":
        way = (centres - (middle[0], middle[1], low[2])) * (1, 1, 0.35)
        speed = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 0.2) * (0.75 + 2.4 * lot[:, :1]) * np.exp((low[2] - centres[:, 2:]) / 1.1)
        spin = spin * 2
    elif style == "crumble":        # from the top down
        wait = ((high - centres)[:, 2] / tall[2] * 0.45 + lot[:, 2] * 0.06) * total
        way = (centres - middle) * (1, 1, 0)
        speed = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 0.2) * (0.2 + 0.5 * lot[:, :1]) + chance.normal(size=(count, 3)) * 0.25 - (0, 0.35, 0)
    else:                           # wind from the left takes the right side first
        wait = ((high - centres)[:, 0] / tall[0] * 0.5 + lot[:, 2] * 0.08) * total
        speed, spin = np.array([1.2, -0.3, 0.9]) * (0.5 + lot[:, :1]) + chance.normal(size=(count, 3)) * 0.4, spin * 2.5
    return wait, speed * force, spin


def _move(corners, spots, weights, centres, settings, frames, total, chance):
    """Let Blender's physics move the pieces for so many seconds."""
    scene, down, step = bpy.context.scene, EARTH * settings["gravity"], total / frames
    scene.render.fps, scene.gravity = RATE, (0, 0, -down)
    wait, speed, spin = _push(settings["style"], weights, centres, total, settings["force"], chance)
    falling = 0
    if settings["style"] == "drop" and down:        # all in one piece, until it meets the ground
        falling = round(min(math.sqrt(2 * DEEP / down), 0.35 * total) / step)
        speed[:, 2] -= down * falling * step
    bpy.ops.rigidbody.world_add()
    world = scene.rigidbody_world
    world.substeps_per_frame, world.solver_iterations = max(1, math.ceil(step * 600)), 30
    scene.frame_start, scene.frame_end = 0, START + frames
    world.point_cache.frame_start, world.point_cache.frame_end = 0, START + frames
    for frame, pace in ((0, BLINK), (START, BLINK), (START + 1, 1)):        # the way to give a body a speed is to move it; so do it in no time
        world.time_scale = step * RATE * pace
        scene.keyframe_insert("rigidbody_world.time_scale", frame=frame)
    bodies = []
    for hull, centre in zip(_hulls(corners, centres, spots), centres):
        shape = bpy.data.meshes.new("hull")
        shape.from_pydata(hull.tolist(), [], [])
        bodies.append(_show("body", shape))
        bodies[-1].location, bodies[-1].rotation_mode = centre, "QUATERNION"
    ground = bpy.data.meshes.new("ground")          # a block; the physics takes its origin for its middle
    ground.from_pydata([(x * 200, y * 200, z * 5) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], [], [])
    ground = _show("ground", ground)
    floor = min((points + centre)[:, 2].min() for points, centre in zip(corners, centres)) - down / 2 * (falling * step) ** 2
    ground.location.z = floor - 5
    _embody(bodies + [ground] if down else bodies)
    if down:
        ground.rigid_body.type, ground.rigid_body.collision_shape = "PASSIVE", "BOX"
    if settings["style"] == "wind":
        _blow(settings["force"], settings["seed"])
    masses = 0.2 * np.sqrt(weights / weights.mean()).clip(0.5, 2)       # the wind is to carry a thin shell as far as a block
    for number, body in enumerate(bodies):
        solid = body.rigid_body
        solid.mass, solid.linear_damping, solid.angular_damping = masses[number], 0.02, 0.1
        way, turn = mathutils.Vector(spin[number]), np.linalg.norm(spin[number]) * step
        keys = [(START + frame, centres[number] - (0, 0, down / 2 * (frame * step) ** 2), 0) for frame in range(falling + 1)]
        go, place = START + falling + round(wait[number] / step), keys[-1][1]
        if go == START:
            keys = [(1 + frame, place + speed[number] * step * BLINK * frame, turn * BLINK * frame) for frame in range(3)]
        else:
            keys += [(go + frame, place + speed[number] * step * frame, turn * frame) for frame in range(go == keys[-1][0], 3)]
        for frame, place, angle in keys:        # what moves when the physics takes over goes on moving
            body.location, body.rotation_quaternion = place, mathutils.Quaternion(way, angle)
            body.keyframe_insert("location", frame=frame)
            body.keyframe_insert("rotation_quaternion", frame=frame)
        for frame, held in ((0, True), (keys[-1][0], False)):
            solid.kinematic = held
            solid.keyframe_insert("kinematic", frame=frame)
        for curve in _curves(body):
            if "kinematic" not in curve.data_path:
                curve.keyframe_points.foreach_set("interpolation", np.ones(len(curve.keyframe_points), np.int32))       # straight
    path = np.empty((frames + 1, len(bodies), 7))
    for frame in range(-START, frames + 1):
        scene.frame_set(START + frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for number, body in enumerate(bodies):
            place = body.evaluated_get(depsgraph).matrix_world
            path[max(frame, 0), number] = *place.translation, *place.to_quaternion()
    path[0] = np.concatenate([centres, np.tile((1, 0, 0, 0), (len(centres), 1))], 1)
    if down:
        for number, points in enumerate(corners):       # its real shape is a little larger; let none of it sink in
            w, x, y, z = path[:, number, 3:].T
            low = path[:, number, 2] + (np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1) @ points.T).min(1)
            path[:, number, 2] += np.maximum(floor - low, 0)
    bpy.ops.rigidbody.world_remove()
    scene.animation_data_clear()
    _clear()
    return path


def _embody(things):
    bpy.ops.object.select_all(action="DESELECT")
    for thing in things:
        thing.select_set(True)
    bpy.context.view_layer.objects.active = things[0]
    bpy.ops.rigidbody.objects_add(type="ACTIVE")
    for thing in things:
        solid = thing.rigid_body
        solid.collision_shape, solid.friction, solid.restitution = "CONVEX_HULL", 0.6, 0.3
        solid.use_margin, solid.collision_margin = True, 0


def _blow(force, seed):
    for kind, strength in (("WIND", 32), ("TURBULENCE", 20)):
        bpy.ops.object.effector_add(type=kind, rotation=(0, math.radians(62), 0))
        field = bpy.context.object.field
        field.strength, field.flow = strength * force, 0
        if kind == "TURBULENCE":
            field.size, field.seed = 1.2, seed % 128 + 1


def _curves(thing):
    return [curve for layer in thing.animation_data.action.layers for strip in layer.strips for bag in strip.channelbags for curve in bag.fcurves]


def _animate(pieces, centres, path, scale, middle):
    """One animation that moves all pieces, at the size and place that the model had."""
    action = bpy.data.actions.new("shatter")
    strip = action.layers.new("all").strips.new(type="KEYFRAME")
    path = path.copy()
    path[:, :, :3] = path[:, :, :3] / scale + middle
    for number, (piece, centre) in enumerate(zip(pieces, centres)):
        piece.transform(mathutils.Matrix.Scale(1 / scale, 4) @ mathutils.Matrix.Translation(-mathutils.Vector(centre)))
        thing = _show(f"piece {number + 1}", piece)
        thing.rotation_mode = "QUATERNION"
        thing.location, thing.rotation_quaternion = path[0, number, :3], path[0, number, 3:]
        turns = path[:, number, 3:]
        side = np.sign((turns[1:] * turns[:-1]).sum(1))
        turns[1:] *= np.cumprod(np.where(side == 0, 1, side))[:, None]      # the same turn has two names; keep to one
        data = thing.animation_data_create()
        data.action = action
        data.action_slot = action.slots.new(id_type="OBJECT", name=thing.name)
        curves = strip.channelbag(data.action_slot, ensure=True).fcurves
        for name, rows, least in (("location", path[:, number, :3], 1e-5 / scale), ("rotation_quaternion", turns, 1e-5)):
            rests = np.abs(np.diff(rows, axis=0)).max(1) < least
            frames = np.flatnonzero(~(np.append(True, rests) & np.append(rests, True)) | np.isin(np.arange(len(rows)), (0, len(rows) - 1)))
            for part in range(rows.shape[1]):
                points = curves.new(name, index=part).keyframe_points
                points.add(len(frames))
                points.foreach_set("co", np.stack([frames, rows[frames, part]], 1).astype(np.float32).ravel())
                points.foreach_set("interpolation", np.ones(len(frames), np.int32))
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 0, len(path) - 1
