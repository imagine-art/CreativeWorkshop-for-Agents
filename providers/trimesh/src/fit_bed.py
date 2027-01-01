"""Cut a model into pieces that fit a printer, with pegs to join them."""
import json
import math
import os
import zipfile

import manifold3d
import numpy as np
import trimesh

MOST_PIECES = 200       # boxes to cut into; more is a wrong unit, not a model to glue together
WALL = 1.2              # millimetres that stay around a hole
TOUCH = 1e-3            # millimetres to either side of a cut, to see what is there
TRIES = 60              # places to try for each peg
STAMP = (2020, 1, 1, 0, 0, 0)
ROUND = 48              # corners of a peg


def _turned(solid, axis):
    """Turn the model so that an axis points up. The others follow in order, so nothing is mirrored."""
    return solid.transform(np.hstack([np.roll(np.eye(3), 2 - axis, axis=0), np.zeros((3, 1))]))


def _size(solid):
    box = np.reshape(solid.bounding_box(), (2, 3))
    return box[0], box[1] - box[0]


def _joined(solids):
    return manifold3d.Manifold.batch_boolean(solids, manifold3d.OpType.Add)


def _cuts(size, bed):
    return [max(1, math.ceil(side / room - 1e-6)) for side, room in zip(size, bed)]


def _inside(points, rings):
    """Which points lie inside outlines: a line from them crosses an odd number of edges."""
    odd = np.zeros(len(points), dtype=bool)
    x, y = points[:, :1], points[:, 1:]
    for ring in rings:
        one, two = np.asarray(ring), np.roll(ring, -1, axis=0)
        crosses = (one[:, 1] > y) != (two[:, 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = one[:, 0] + (y - one[:, 1]) / (two[:, 1] - one[:, 1]) * (two[:, 0] - one[:, 0])
        odd ^= (crosses & (x < at)).sum(axis=1) % 2 == 1
    return odd


def _places(solid, face, level, radius, reach, drilled):
    """Up to two places for a peg in one cut face, far apart, where the hole stays inside the model."""
    room = face.offset(-(radius + WALL), manifold3d.JoinType.Round)
    if room.is_empty():
        return []
    rings = room.to_polygons()
    low, high = np.reshape(room.bounds(), (2, 2))
    grid = np.stack(np.meshgrid(*(np.linspace(a, b, 13) for a, b in zip(low, high))), axis=-1).reshape(-1, 2)
    spots = np.vstack([*rings, grid[_inside(grid, rings)]])
    x0, y0, x1, y1 = face.bounds()
    # Only the part around the cut matters, which keeps each try quick on a detailed model.
    near = solid ^ manifold3d.Manifold.cube((x1 - x0, y1 - y0, 2 * (reach + WALL))).translate((x0, y0, level - reach - WALL))
    probe = manifold3d.Manifold.cylinder(2 * (reach + WALL), radius + WALL * 0.95, quality=ROUND, center=True)
    near = near - _joined(drilled) if drilled else near
    found, start = [], spots.mean(axis=0)
    for _ in range(2):
        far = np.linalg.norm(spots - start, axis=1)
        for n in np.argsort(-far, kind="stable")[:: max(1, len(spots) // TRIES)]:
            if found and far[n] < 4 * radius:
                break
            hole = probe.translate((*spots[n], level))
            if (hole - near).volume() < 1e-6 * hole.volume():
                found.append(spots[n])
                start = spots[n]
                break
        else:
            break
    return found


def _drill(solid, low, size, counts, s):
    """Make the holes. Returns the model with them, the length of a peg, how many, and the faces without one."""
    radius, gap = float(s.get("peg_size", 6)) / 2, float(s.get("gap", 0.15))
    step = size / counts
    # A peg stays clear of the next cut, and is no higher than the printer.
    shortest = min(float(s.get("bed_height", 240)), *(step[axis] for axis in range(3) if counts[axis] > 1))
    half = min(3 * radius, shortest / 2 - WALL - gap)       # how far a peg goes into each piece
    holes, bare = [], 0
    for axis in range(3):
        across = [(axis + 1) % 3, (axis + 2) % 3]
        # Seen with this axis up; the holes made so far are turned along.
        turned, mine = _turned(solid, axis), [_turned(hole, axis) for hole in holes]
        for cut in range(1, counts[axis]):
            level = low[axis] + cut * step[axis]
            # Only where both sides meet: a part that merely ends at the cut has nothing to join.
            whole = turned.slice(level - TOUCH) ^ turned.slice(level + TOUCH)
            for m in range(counts[across[0]]):
                for n in range(counts[across[1]]):
                    corner = low[across] + np.array([m, n]) * step[across]
                    cell = manifold3d.CrossSection.square(tuple(step[across])).translate(tuple(corner))
                    for face in (whole ^ cell).decompose():
                        if face.area() < 0.01:          # square millimetres: an edge, not a face
                            continue
                        places = [] if half < radius else _places(turned, face, level, radius + gap, half + gap, mine)
                        bare += not places
                        for place in places:
                            mine.append(manifold3d.Manifold.cylinder(2 * (half + gap), radius + gap, quality=ROUND,
                                                                     center=True).translate((*place, level)))
        # Turned back: the turn for x undoes the one for y, and the other way round.
        holes = [_turned(hole, (1 - axis) % 3) if axis != 2 else hole for hole in mine]
    if holes:
        solid = solid - _joined(holes)
    return solid, 2 * half, len(holes), bare


def _pieces(solid, low, size, counts):
    """The model in each box of the grid, and its loose parts apart."""
    step, boxes = size / counts, [((), solid)]
    for axis in range(3):
        normal, parted = tuple(np.eye(3)[axis]), []
        for place, rest in boxes:
            for cut in range(1, counts[axis]):
                above, below = rest.split_by_plane(normal, float(low[axis] + cut * step[axis]))
                parted.append(((*place, cut), below))
                rest = above
            parted.append(((*place, counts[axis]), rest))
        boxes = parted
    for place, box in boxes:
        parts = [part for part in box.decompose() if part.volume() > 1e-3]        # cubic millimetres: crumbs of rounding
        parts.sort(key=lambda part: -part.volume())
        for n, part in enumerate(parts):
            yield "part-" + "-".join(map(str, place)) + (f"-loose-{n}" if n else ""), part


def _stl(solid):
    data = solid.to_mesh64()
    mesh = trimesh.Trimesh(np.asarray(data.vert_properties)[:, :3], np.asarray(data.tri_verts, np.int64), process=False)
    return mesh.export(file_type="stl")


def _pegs(count, length, radius, bed):
    """All pegs standing on the plate, on as many plates as they need."""
    edge = min(0.5, radius / 4)
    outline = [(0, 0), (radius - edge, 0), (radius, edge), (radius, length - edge), (radius - edge, length), (0, length)]
    peg = manifold3d.CrossSection([np.array(outline)]).revolve(ROUND)
    step = 2 * radius + 4
    columns, rows = (max(1, int((side - 2 * radius) // step) + 1) for side in bed[:2])
    for first in range(0, count, columns * rows):
        yield _joined([peg.translate((radius + step * (n % columns), radius + step * (n // columns), 0))
                       for n in range(min(count - first, columns * rows))])


def write(solid, up, s, out):
    bed = [float(s.get(name, usual)) for name, usual in (("bed_width", 210), ("bed_depth", 210), ("bed_height", 240))]
    solid = solid.rotate((90, 0, 0)) if up == 1 else _turned(solid, up)       # from y up, the left stays left
    size = _size(solid)[1]
    if float(s.get("height", 0)):
        solid = solid.scale((float(s["height"]) / size[2],) * 3)
    size = _size(solid)[1]
    quarter = math.prod(_cuts(size[[1, 0, 2]], bed)) < math.prod(_cuts(size, bed))
    if quarter:             # fewer pieces when the model stands the other way on the bed
        solid = solid.rotate((0, 0, 90))
    low, size = _size(solid)
    cuts = _cuts(size, bed)
    total = math.prod(cuts)
    if total > MOST_PIECES:
        raise ValueError(f"the model is {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm and would need {total} pieces, "
                         f"and {MOST_PIECES} is the most. Give its height in millimetres, as its unit may be another one")
    counts = np.array(cuts)
    count, bare, notes, files, rows = 0, 0, [], [], []
    if total == 1:
        notes.append("The model already fits the printer, so nothing was cut.")
    elif s.get("pegs", True):
        solid, length, count, bare = _drill(solid, low, size, counts, s)
        if bare:
            notes.append(f"{bare} of the cut faces have no room for a peg. Glue them flat, or make the pegs thinner with peg_size.")
    for name, piece in _pieces(solid, low, size, counts):
        start, extent = _size(piece)
        files.append((f"{name}.stl", _stl(piece.translate(tuple(-start)))))
        rows.append({"file": files[-1][0], "size": [round(float(x), 3) for x in extent],
                     "from": [round(float(x), 3) for x in start - low]})
    if count:
        sheets = list(_pegs(count, length, float(s.get("peg_size", 6)) / 2, bed))
        files += [(f"pegs{f'-{n}' if len(sheets) > 1 else ''}.stl", _stl(sheet)) for n, sheet in enumerate(sheets, 1)]
    report = {"pieces": rows, "pegs": count, "cut_faces_without_pegs": bare, "turned_on_the_bed": quarter,
              "finished_size": [round(float(x), 3) for x in size]}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in (*files, ("manifest.json", json.dumps(report, indent=2))):
            archive.writestr(zipfile.ZipInfo(name, date_time=STAMP), data, zipfile.ZIP_DEFLATED)
    return {"count": len(rows), "pegs": count, "bytes": os.path.getsize(out), **({"warnings": notes} if notes else {})}
