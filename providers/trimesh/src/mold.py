"""Make a two-part mould around a model: where it splits, where to pour and where the air gets out."""
import json
import os
import zipfile

import manifold3d
import numpy as np
import trimesh

LEVELS = 80             # heights to try for the split
ROUGH = 0.03            # millimetres
GAP = 0.2               # millimetres of room around the keys that line up the halves
VENT = 2.0              # millimetres, the width of an air vent
BUBBLE = 0.5            # millimetres that a place has to rise above its surroundings to trap air
MOST_VENTS = 12
ROUND = 48
UPRIGHT = 1e-4          # a wall that leans less counts as upright: 0.03 mm over 300 mm
PULL = 0.3              # millimetres to pull the halves apart, to feel whether they catch
CAUGHT = 0.5            # cubic millimetres
STAMP = (2020, 1, 1, 0, 0, 0)


def _turned(solid, axis):
    """Turn the model so that an axis points up. The others follow in order, so nothing is mirrored."""
    return solid.transform(np.hstack([np.roll(np.eye(3), 2 - axis, axis=0), np.zeros((3, 1))]))


def _box(solid):
    return np.reshape(solid.bounding_box(), (2, 3))


def _mesh(solid):
    data = solid.to_mesh64()
    mesh = trimesh.Trimesh(np.asarray(data.vert_properties)[:, :3], np.asarray(data.tri_verts, np.int64), process=False)
    mesh.merge_vertices()
    return mesh


def _split(mesh):
    """The height to split at, and the share of the surface that would hold the casting in the mould.

    Above the split a surface must not face down, and below it must not face up: the mould would reach over it."""
    z, areas, slope = mesh.triangles[:, :, 2], mesh.area_faces, mesh.face_normals[:, 2]
    low, high = z.min(axis=1), z.max(axis=1)
    bottom, top = float(low.min()), float(high.max())
    up, down, same = slope > UPRIGHT, slope < -UPRIGHT, (top - bottom) * 1e-5
    levels, held = np.linspace(bottom, top, LEVELS + 1), []
    for level in levels:
        below = np.clip((level - low) / np.maximum(high - low, 1e-12), 0, 1)
        flat = high - low < same
        under, over = np.where(flat, low < level - same, below), np.where(flat, low > level + same, 1 - below)
        held.append(float((areas * under)[up].sum() + (areas * over)[down].sum()))
    held = np.array(held) / areas.sum()
    good = np.flatnonzero(held <= held.min() + 1e-5)
    runs = np.split(good, np.flatnonzero(np.diff(good) > 1) + 1)
    run = max(runs, key=len)
    if len(run) <= 3 and run[0] == 0:           # a flat underside: one half is a plain lid
        best = 0
    elif len(run) <= 3 and run[-1] == LEVELS:
        best = LEVELS
    else:
        best = int(run[len(run) // 2])
    return float(levels[best]), float(held[best])


def _peaks(mesh, level):
    """Where air is trapped while the mould fills: every summit, with how far it rises above its surroundings."""
    heights = mesh.vertices[:, 2]
    near = [[] for _ in heights]
    for one, two in mesh.edges_unique.tolist():
        near[one].append(two)
        near[two].append(one)
    owner, summits = {}, {}

    def root(n):
        while owner[n] != n:
            owner[n] = owner[owner[n]]
            n = owner[n]
        return n

    # Flood down from the top. Where two summits meet, the lower one ends.
    order = [n for n in np.argsort(-heights, kind="stable").tolist() if heights[n] > level]
    for n in order:
        owner[n] = n
        for other in near[n]:
            if other in owner:
                one, two = sorted((root(n), root(other)), key=lambda m: (-heights[m], m))
                if one != two:
                    summits[two] = float(heights[two] - heights[n])
                    owner[two] = one
    for n in order:
        if owner[n] == n:
            summits[n] = float(heights[n] - level)
    return sorted((n for n, rise in summits.items() if rise >= BUBBLE), key=lambda n: (-heights[n], n))


def _corners(face):
    return np.vstack(face.to_polygons())


def _inset(face, distance):
    """What is left of an area when its edge moves in, or None.

    A ring that vanishes can leave its grown hole behind as an area below zero, so being empty is not enough."""
    left = face.offset(-distance)
    return left if left.area() > 1e-6 else None


def _deepest(face):
    """The point of an area that is farthest from its edge."""
    low, high = 0.0, (face.area() / np.pi) ** 0.5       # no circle inside it is larger than one of the same area
    for _ in range(8):
        half = (low + high) / 2
        low, high = (half, high) if _inset(face, half) else (low, half)
    return _corners(_inset(face, low))[0] if low else _corners(face)[0]


def _pipe(place, width, start, top):
    return manifold3d.Manifold.cylinder(top - start + 1, width / 2, quality=ROUND).translate((*place, start))


def _pour_hole(layers, width):
    """Where to pour: the place where a pipe from above ends inside the model and covers the least of it.

    The end has to lie inside. A rim that sticks out would hold the casting in the mould."""
    best = None
    for n, (height, parts) in enumerate(layers):
        for part in parts:
            room = _inset(part, width / 2 + 0.05)
            if not room:
                continue
            edge = _corners(room)
            for place in [_deepest(room), *edge[:: max(1, len(edge) // 4)]]:
                pipe = manifold3d.CrossSection.circle(width / 2, 24).translate(tuple(place))
                if (pipe - part).area() > 1e-3:
                    continue
                covered = (n + 1) * 1e-6 + sum((other ^ pipe).area() for _, above in layers[:n] for other in above)
                if best is None or covered < best[0] * 0.999:
                    best = covered, place, height
    return best


def _channels(cast, level, top, pour):
    """The hole to pour into and its width, the air vents, and the number of vents that were left out."""
    (_, _, lowest), (_, _, summit) = _box(cast).tolist()
    best = None
    # With the split at the very top there is nothing above it, so look just inside the top face.
    level = min(level, summit - min(2 * BUBBLE, (summit - lowest) / 2))
    layers = [(float(height), cast.slice(float(height)).decompose()) for height in np.linspace(summit, level, 26)[1:-1]]
    while best is None:
        best = _pour_hole(layers, pour)
        if best is None:
            pour *= 0.75
            if pour < 2:
                return [], 0, 0
    _, hole, height = best
    made, places, left = [_pipe(hole, pour, height, top)], [], 0
    mesh = _mesh(cast)
    for peak in mesh.vertices[_peaks(mesh, level)]:
        # Go in from the summit until the vent ends inside the model, as far from the other holes as there is room.
        for share in np.linspace(0, 1, 16)[1:-1] ** 2:
            height = float(peak[2] + (level - peak[2]) * share)
            parts = cast.slice(height).decompose()
            near = min(parts, key=lambda part: np.linalg.norm(_corners(part) - peak[:2], axis=1).min(), default=None)
            room = _inset(near, VENT / 2 + 0.05) if near else None
            if room:
                break
        else:
            left += 1
            continue
        edge = _corners(room)
        edge = edge[[not (manifold3d.CrossSection.circle(VENT / 2, 24).translate(tuple(spot)) - near).area() > 1e-3 for spot in edge]]
        if not len(edge):
            left += 1
            continue
        spot = edge[np.linalg.norm(edge - hole, axis=1).argmax()]
        if np.linalg.norm(spot - hole) < (pour + VENT) / 2 + 1 or any(np.linalg.norm(spot - other) < 2 * VENT for other in places):
            continue            # the air gets out next to it
        if len(places) == MOST_VENTS:
            left += 1
            continue
        made.append(_pipe(spot, VENT, height, top))
        places.append(spot)
    return made, pour, left


def _stl(solid):
    """An STL rounds its numbers. Round them first and drop the triangles that vanish, or a seam can open."""
    mesh = _mesh(solid.translate(tuple(-_box(solid)[0])).simplify(1e-3))
    mesh.vertices = np.asarray(mesh.vertices, np.float32)
    mesh.merge_vertices()
    faces = np.sort(mesh.faces, axis=1)
    mesh.update_faces((np.diff(faces, axis=1) > 0).all(axis=1))
    return mesh.export(file_type="stl")


def _build(solid, wall, pour):
    """Both halves, or None when this direction leaves loose parts."""
    low, high = _box(solid)
    block = manifold3d.Manifold.cube(tuple(high - low + 2 * wall)).translate(tuple(low - wall))
    # A hollow inside the model cannot be cast. Its part of the mould would float there, so leave it out.
    parts = sorted((block - solid).decompose(), key=lambda part: -float(np.prod(np.ptp(_box(part), axis=0))))
    filled, mould = len(parts) > 1, parts[0]
    cast = block - mould
    loose = sum(part.volume() > 0.01 for part in cast.decompose())
    if pour and loose > 1:
        raise ValueError(f"the model has {loose} parts that do not touch, and one hole cannot fill them all. Make a mould for each: "
                         "3d.mesh.split-parts takes them apart")
    level, held = _split(_mesh(cast))           # the real surface: simplified, an upright wall leans a little
    # Details far below what a printer can make only slow the search for the holes.
    pipes, pour, left = _channels(cast.simplify(ROUGH), level, float(high[2] + wall), pour) if pour else ([], 0, 0)
    if pipes:
        mould = mould - manifold3d.Manifold.batch_boolean(pipes, manifold3d.OpType.Add)
        joined = cast + manifold3d.Manifold.batch_boolean(pipes, manifold3d.OpType.Add)
        if sum(part.volume() > 0.01 for part in joined.decompose()) > 1:
            return None         # a hole that misses the hollow is worse than no mould
    upper, lower = mould.split_by_plane((0, 0, 1), level)
    if any(sum(part.volume() > 0.01 for part in half.decompose()) != 1 for half in (upper, lower)):
        return None
    caught = max((upper.translate((0, 0, PULL)) ^ cast).volume(), (lower.translate((0, 0, -PULL)) ^ cast).volume()) > CAUGHT
    tall, wide = wall * 0.35, wall * 0.3

    def keys(more):
        cone = manifold3d.Manifold.cylinder(tall + more, wide + more, wide * 0.7 + more, quality=ROUND)
        corners = [(x, y) for x in (low[0] - wall / 2, high[0] + wall / 2) for y in (low[1] - wall / 2, high[1] + wall / 2)]
        return manifold3d.Manifold.batch_boolean([cone.translate((*corner, level)) for corner in corners[:3]]
                                                 # One key is smaller, so the halves only go together the right way round.
                                                 + [cone.scale((0.7, 0.7, 1)).translate((*corners[3], level))], manifold3d.OpType.Add)
    return {"lower": lower + keys(0), "upper": upper - keys(GAP), "held": held, "caught": caught, "filled": filled, "vents": max(0, len(pipes) - 1),
            "left": left, "hole": pour, "pour": float(cast.volume() + sum(((pipe ^ block) - cast).volume() for pipe in pipes)),
            "mould": [round(float(x), 2) for x in high - low + 2 * wall], "cast": [round(float(x), 2) for x in high - low]}


def write(solid, s, out):
    size, wall, pour, way = float(s.get("size", 0)), float(s.get("wall", 8)), float(s.get("pour", 8)), str(s.get("open", "auto"))
    if size:
        solid = solid.scale((size / float(np.ptp(_box(solid), axis=0).max()),) * 3)
    ways = ["xyz".index(way)] if way != "auto" else sorted((2, 1, 0), key=lambda axis: round(_split(_mesh(_turned(solid, axis)))[1], 5))
    for axis in ways:
        made = _build(_turned(solid, axis), wall, pour)
        if made:
            break
    else:
        raise ValueError("a mould in two halves would leave loose parts inside this model"
                         + (". Let open choose another direction" if way != "auto" else ", so it cannot be cast this way"))
    notes = []
    if made["caught"]:
        notes.append(f"The mould reaches over {max(made['held'] * 100, 0.1):.1f}% of the surface. A soft casting such as silicone bends out, but a "
                     "hard one such as plaster or chocolate gets stuck or breaks.")
    if pour and not made["hole"]:
        notes.append(f"At {max(made['cast']):g} mm the model has no room for a hole to pour into, so the mould has none. If it should be "
                     "larger, give its size in millimetres.")
    elif made["hole"] < pour:
        notes.append(f"There is no room for a hole of {pour:g} mm, so it is {made['hole']:.1f} mm wide.")
    if made["filled"]:
        notes.append("The model is hollow inside. A mould cannot make that, so the casting will be solid.")
    if made["left"]:
        notes.append(f"{made['left']} more places could trap air. Tap the mould while you pour.")
    report = {"pour_ml": round(made["pour"] / 1000, 2), "opens_along": "xyz"[axis], "surface_held_percent": round(made["held"] * 100, 2),
              "air_vents": made["vents"], "casting_size": made["cast"], "mould_size": made["mould"]}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        # Both halves lie on their flat outside, with the hollow side up.
        for name, data in (("mould-bottom.stl", _stl(made["lower"])), ("mould-top.stl", _stl(made["upper"].rotate((180, 0, 0)))),
                           ("manifest.json", json.dumps(report, indent=2))):
            archive.writestr(zipfile.ZipInfo(name, date_time=STAMP), data, zipfile.ZIP_DEFLATED)
    return {**{name: report[name] for name in ("pour_ml", "opens_along", "surface_held_percent", "air_vents")},
            "bytes": os.path.getsize(out), **({"warnings": notes} if notes else {})}
