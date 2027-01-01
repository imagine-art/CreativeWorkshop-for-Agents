"""Lay the surface of a 3D model out flat, so that one picture can cover all of it."""
import collections
import functools
import heapq
import math
import os
import tempfile

import bpy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glb import Unreadable

LAYOUT = "Layout"           # the name of the new texture coordinates
ANGLES = {"few": 80, "medium": 66, "many": 45}       # how far a surface may bend, in degrees, before it is cut
CELLS = 4_000_000           # of the grid on which pieces that lie on themselves are found
# Surfaces that lie on each other by no more than this only touch: pieces tells places apart to half of it. The whole
# layout is about 1 wide, so it is a sixtieth of a pixel in a map of 8192.
TOUCH = 2e-6
# Pairs of triangles that are compared for that, in all pieces together. A pair counts once for each row in which it
# meets. Usual are 4 to 9 for each triangle. Where there are more in all, the pieces with the most stay as they are.
MOST_NEAR = 30_000_000
NEAR_AT_ONCE = 250_000      # About so many at a time: all would take gigabytes. What one triangle meets is not split.
MOST_OVER = 1_000_000       # pairs that lie on each other and are cut, 4 seconds: a stack of 1,400 has as many
HOLLOW = 0.4                # of its box: a piece that fills less is cut where it bends, if that makes room
MORE = 1.1                  # times as many pixels in each direction, for all surfaces: less is not worth the seams
MOST_OUTLINES = 256         # pieces that are packed by their outline: the more there are, the less that wins


class Shape:
    """The triangles of all parts as one mesh, one unit in size. Triangles without three different corners are left out."""

    def __init__(self, parts):
        points, corners, count = [], [], 0
        for part in parts:
            place = part.place if abs(np.linalg.det(part.place[:3, :3])) > 0 else np.eye(4)
            points.append(part.points @ place[:3, :3].T + place[:3, 3])
            corners.append(part.corners + count)
            count += len(part.points)
        self.points, self.corners = np.concatenate(points), np.concatenate(corners)
        a, b, c = self.corners.T
        self.whole = (a != b) & (b != c) & (a != c)
        self.corners = self.corners[self.whole]
        if len(self.corners):
            used = self.points[self.corners.ravel()]
            self.points = (self.points - used.min(0)) / max(np.ptp(used, 0).max(), 1e-300)
            self.corners = self._joined()

    def _joined(self):
        """Join points in the same place. Files repeat a point where the shading or a picture has a seam."""
        used, own = np.unique(self.corners, return_inverse=True)
        self.points = self.points[used]
        own = own.reshape(-1, 3)
        _, same = np.unique(np.round(self.points * 1e6).astype(np.int64), axis=0, return_inverse=True)
        first = np.full(same.max() + 1, len(self.points))
        np.minimum.at(first, same.ravel(), np.arange(len(self.points)))
        joined = first[same.ravel()][own]
        a, b, c = joined.T
        flat = (a == b) | (b == c) | (a == c)           # joining would leave these without a surface
        return np.where(flat[:, None], own, joined)

    def every(self, flat):
        """Places for the corners of all triangles, with those that were left out at the origin."""
        places = np.zeros((len(self.whole), 3, 2))
        places[self.whole] = flat
        return places

    def project(self, angle):
        """Cut the surface where it bends and press each piece flat. Returns the working copy and a place for each corner."""
        mesh, count = bpy.data.meshes.new("shape"), self.corners.size
        mesh.vertices.add(len(self.points))
        mesh.vertices.foreach_set("co", self.points.astype(np.float32).ravel())
        mesh.loops.add(count)
        mesh.loops.foreach_set("vertex_index", self.corners.astype(np.int32).ravel())
        mesh.polygons.add(count // 3)
        mesh.polygons.foreach_set("loop_start", np.arange(0, count, 3, np.int32))
        mesh.update(calc_edges=True)
        mesh.uv_layers.new(name=LAYOUT)
        thing = bpy.data.objects.new("shape", mesh)
        bpy.context.scene.collection.objects.link(thing)
        _only(thing)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(angle), island_margin=0, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        if not np.array_equal(_read(mesh.loops, "vertex_index", np.int32), self.corners.ravel()):
            raise RuntimeError("the surfaces came back in another order")
        return thing, _read(mesh.uv_layers[LAYOUT].uv, "vector", np.float32, 2).astype(np.float64).reshape(-1, 3, 2)

    def pieces(self, flat):
        """The number of the piece that each triangle belongs to: triangles that share an edge in the layout."""
        spots = np.c_[self.corners.ravel(), np.round(flat.reshape(-1, 2) * 1e6)].astype(np.int64)
        spot = np.unique(spots, axis=0, return_inverse=True)[1].reshape(-1, 3)
        edges = np.sort(np.stack((spot, np.roll(spot, -1, 1)), 2).reshape(-1, 2), 1)
        order = np.lexsort(edges.T)
        shared = (np.diff(edges[order], axis=0) == 0).all(1)
        pairs = np.c_[order[:-1][shared], order[1:][shared]] // 3
        return _groups(len(self.corners), pairs), pairs


def lay_out(shape, pieces, size, gap, thin=False):
    """Cut the model and pack its pieces. Returns the working copy, the places or None, the number of pieces and the gap
    kept.

    thin also cuts where surfaces lie on each other by less than _unstack sees. In a bake that can be a dark spot."""
    thing, flat = shape.project(ANGLES[pieces])
    label, pairs = shape.pieces(flat)
    label = _unstack(flat, label, pairs)
    if thin:
        label = _unfold(flat, label, pairs)
    flat, gap = _pack(flat, label, size, gap)
    if flat is not None:
        _write(thing.data.uv_layers[LAYOUT].uv, "vector", flat)
    return thing, flat, int(label.max()) + 1, gap


def _groups(count, pairs):
    """Number the connected groups: the smallest member names each one."""
    label = np.arange(count)
    while len(pairs):
        ends = label[pairs]
        ends = ends[ends[:, 0] != ends[:, 1]]
        if not len(ends):
            break
        np.minimum.at(label, ends.max(1), ends.min(1))
        while True:
            further = label[label]
            if np.array_equal(further, label):
                break
            label = further
    return np.unique(label, return_inverse=True)[1].ravel()


def _unstack(flat, label, pairs):
    """A spiral ramp seen from above lies on itself. Cut such pieces, so that no two surfaces share a place."""
    low, high = _boxes(flat, label)
    # Each piece gets a grid of its own. Their size, and that of all layers together, is limited.
    scale = math.sqrt(CELLS / max((high - low).prod(1).sum(), _areas(flat).sum(), 1e-12))
    scale = min(scale, CELLS / 100 / max((high - low).max(), 1e-12))        # a long thin piece needs few rows
    wide, tall = (np.ceil((high - low) * scale).astype(np.int64) + 1).T
    offset = np.r_[0, np.cumsum(wide * tall)]
    spots = (flat - low[label][:, None]) * scale
    times = np.zeros(offset[-1], np.int32)

    def cells(chosen):
        for number, x, y in _cover(spots[chosen]):
            piece = label[chosen[number]]
            yield chosen[number], offset[piece] + y * wide[piece] + x

    for _, cell in cells(np.arange(len(flat))):
        np.add.at(times, cell, 1)
    stacked = np.flatnonzero(np.bincount(np.searchsorted(offset, np.flatnonzero(times > 1), "right") - 1))
    if not len(stacked):
        return label
    mine, held = np.isin(label, stacked), {}
    for number, cell in cells(np.flatnonzero(mine)):
        owners, first = np.unique(number, return_index=True)
        held.update(zip(owners.tolist(), np.split(cell, first[1:])))
    touching = {}
    for one, other in pairs[mine[pairs[:, 0]]].tolist():
        touching.setdefault(one, []).append(other)
        touching.setdefault(other, []).append(one)
    label, following, nothing = label.copy(), label.max() + 1, np.zeros(0, np.int64)
    taken = np.full(offset[-1], -1)
    for piece in stacked.tolist():
        left = dict.fromkeys(np.flatnonzero(label == piece).tolist())
        while left:         # grow a piece from one triangle until it would lie on itself, then start the next
            start = next(iter(left))
            waiting, asked, at = [start], {start}, 0
            while at < len(waiting):
                one, at = waiting[at], at + 1
                own = held.get(one, nothing)
                if (taken[own] == following).any():
                    continue
                taken[own] = following
                label[one] = following
                del left[one]
                for other in touching.get(one, ()):
                    if other in left and other not in asked:
                        asked.add(other)
                        waiting.append(other)
            following += 1
    return np.unique(label, return_inverse=True)[1].ravel()


def _unfold(flat, label, pairs):
    """Cut what still lies on itself, however narrow: a thin fold slips between the points of the grid of _unstack.

    What lies on something is taken out. Then the largest part takes in what is beside it, over the longest border
    first, unless that would lie on something there, and so on with what is left. So the cut is short: it runs across
    the strip that goes under the rest. To cut the rest around the strip would leave a hole with the strip in it, and
    without any gap between them the shade of one would run into the other."""
    over = _overlaps(flat, label)[:MOST_OVER]
    if not len(over):
        return label
    pairs = pairs[label[pairs[:, 0]] == label[pairs[:, 1]]]         # what _unstack has cut stays so
    sheet = _sheets(len(flat), over)
    inner = sheet[pairs[:, 0]] == sheet[pairs[:, 1]]
    part, pairs = _groups(len(flat), pairs[inner]), pairs[~inner]
    one, two = flat[pairs[:, 0]], flat[pairs[:, 1]]
    # the corner that is farthest from those of the other triangle lies across from the side between them
    alone = abs(one[:, :, None] - two[:, None]).max(3).min(2).argmax(1)
    sides = one[np.arange(len(one)), alone - 1] - one[np.arange(len(one)), alone - 2]
    borders, own = np.unique(np.sort(part[pairs], 1), axis=0, return_inverse=True)
    beside, apart = collections.defaultdict(list), collections.defaultdict(set)
    # lengths and areas are rounded, so that equal ones keep their order on every system
    for (one, two), long in zip(borders.tolist(), np.bincount(own.ravel(), np.hypot(*sides.T)).round(9).tolist()):
        beside[one].append((-long, two))
        beside[two].append((-long, one))
    for one, two in part[over].tolist():
        apart[one].add(two)
        apart[two].add(one)
    areas = np.bincount(part, _areas(flat)).round(9)
    within, barred = [-1] * len(areas), [-1] * len(areas)       # for each part: what took it in, and what it lies on
    for start in np.argsort(-areas, kind="stable").tolist():
        waiting = [(0, start)]
        while waiting:
            _, one = heapq.heappop(waiting)
            if within[one] < 0 and barred[one] != start:
                within[one] = start
                for other in apart[one]:
                    barred[other] = start
                for border in beside[one]:
                    heapq.heappush(waiting, border)
    return np.unique(within, return_inverse=True)[1][part]


def _sheets(count, over):
    """Sort the triangles that lie on each other into an upper and a lower sheet, or into more where they lie deeper.

    Returns a number for each triangle: 0 for those that lie on nothing, and one of its own for each sheet of a fold."""
    apart, level = collections.defaultdict(list), {}
    for one, two in over.tolist():
        apart[one].append(two)
        apart[two].append(one)
    sheet, following = np.zeros(count, np.int64), 1
    for first in apart:
        if first in level:
            continue
        level[first], fold = 0, [first]
        for one in fold:            # it grows while it is gone through
            for two in apart[one]:
                if two not in level:
                    taken = {level[other] for other in apart[two] if other in level}
                    level[two] = min(set(range(len(taken) + 1)) - taken)
                    fold.append(two)
        sheet[fold] = [following + level[one] for one in fold]
        following = sheet[fold].max() + 1
    return sheet


def _overlaps(flat, label):
    """The pairs of triangles of one piece that lie on each other, each side reckoned and not looked at on a grid.

    Each piece is cut into rows as high as its triangles are on average, so most lie in one or two. Only triangles that
    meet in a row are compared. Where that is too much, as when thousands of needles meet in a point, the pieces with
    the most pairs are left out."""
    low, high, foot = flat.min(1), flat.max(1), _boxes(flat, label)[0][label, 1]        # of the whole piece
    step = np.bincount(label, high[:, 1] - low[:, 1]) / np.bincount(label)
    first, last = (((rows[:, 1] - foot) / np.maximum(step, TOUCH)[label]).astype(np.int64) for rows in (low, high))
    rows = np.zeros(len(step), np.int64)
    np.maximum.at(rows, label, last + 1)
    number, row = _repeat(np.arange(len(flat)), last - first + 1)
    first += (np.cumsum(rows) - rows)[label]            # the rows of all pieces lie one above the other
    row += first[number]
    # One long line of all rows, with room between them. A triangle meets those that begin on it before it ends.
    wide = 2 * np.ptp(flat[:, :, 0])
    begin = row * wide + low[number, 0]
    order = np.argsort(begin, kind="stable")
    begin, number, row = begin[order], number[order], row[order]
    met = np.searchsorted(begin, row * wide + high[number, 0]) - np.arange(len(begin)) - 1
    met = np.maximum(met, 0)            # below 0 where a triangle has no width
    many = np.bincount(label[number], met)
    order = np.argsort(many, kind="stable")
    good = np.zeros(len(many), bool)
    good[order] = np.cumsum(many[order]) <= MOST_NEAR
    met[~good[label[number]]] = 0
    cuts = np.searchsorted(np.cumsum(met), np.arange(NEAR_AT_ONCE, met.sum(), NEAR_AT_ONCE))
    found = []
    for start, end in zip([0, *cuts], [*cuts, len(met)]):
        place, step = _repeat(np.arange(start, end), met[start:end])
        one, two = number[place], number[place + step + 1]
        near = (np.minimum(high[one], high[two]) - np.maximum(low[one], low[two]) > TOUCH).all(1)
        near &= row[place] == np.maximum(first[one], first[two])        # once, and not in each row where they meet
        one, two = one[near], two[near]
        for _ in range(2):          # across the sides of the one, then across those of the other
            deep = _reach(flat[one], flat[two]) > TOUCH
            one, two = two[deep], one[deep]
        found.append(np.c_[one, two])
    return np.concatenate(found)


def _reach(these, others):
    """How wide each pair overlaps, across the side of the first triangle where it is least. Below 0 it does not."""
    least = np.full(len(these), np.inf)
    for k in range(3):
        start, side = these[:, k], these[:, k - 1] - these[:, k]
        across = np.c_[-side[:, 1], side[:, 0]] / np.maximum(np.hypot(*side.T), 1e-300)[:, None]
        own, other = (np.einsum("ijk,ik->ij", spots - start[:, None], across) for spots in (these, others))
        wide = np.minimum(own.max(1), other.max(1)) - np.maximum(own.min(1), other.min(1))
        np.minimum(least, wide, out=least)
    return least


def _boxes(flat, label):
    count = label.max() + 1
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, label, flat.min(1))
    np.maximum.at(high, label, flat.max(1))
    return low, high


def used(flat):
    """The share of the picture that the surface covers."""
    return _areas(flat).sum()


def _areas(flat):
    one, two = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    return np.abs(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]) / 2


def _cover(triangles, most=None):
    """Which grid points lie inside which triangle, a batch at a time: triangle numbers in rising order, x and y.

    All points of a triangle come in one batch, and one alone can have millions. With most, a batch is cut between two
    rows after about so many points, also within a triangle."""
    low = np.floor(triangles[:, :, 1].min(1)).astype(np.int64) + 1
    rows = np.ceil(triangles[:, :, 1].max(1)).astype(np.int64) - low
    able = np.flatnonzero((rows > 0) & (_areas(triangles) > 1e-9))
    guess = rows[able] + np.ceil(_areas(triangles[able])).astype(np.int64)
    for start, end in _batches(guess, 2_000_000):
        batch = able[start:end]
        number, step = _repeat(batch, rows[batch])
        y = low[number] + step
        left, right = np.full(len(y), -np.inf), np.full(len(y), np.inf)
        for side in range(3):       # where each side crosses this row
            a, b, c = (triangles[number, (side + k) % 3] for k in range(3))
            with np.errstate(divide="ignore", invalid="ignore"):
                slope = (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
                x = a[:, 0] + (y - a[:, 1]) * slope
                inward = c[:, 0] > a[:, 0] + (c[:, 1] - a[:, 1]) * slope        # the surface is on the right
            crossed = np.where(a[:, 1] < b[:, 1], (a[:, 1] < y) & (y <= b[:, 1]), (b[:, 1] < y) & (y <= a[:, 1]))
            left = np.where(crossed & inward, np.maximum(left, x), left)
            right = np.where(crossed & ~inward, np.minimum(right, x), right)
        inside = np.isfinite(left) & np.isfinite(right)
        begin = np.floor(np.where(inside, left, 0) + 1e-6).astype(np.int64) + 1          # a point on a side belongs to nobody
        until = np.ceil(np.where(inside, right, 0) - 1e-6).astype(np.int64)
        wide = np.maximum(until - begin, 0) * inside
        cuts = [] if most is None else np.searchsorted(np.cumsum(wide), np.arange(most, wide.sum(), most))
        for first, last in zip([0, *cuts], [*cuts, len(wide)]):
            row, step = _repeat(np.arange(first, last), wide[first:last])
            yield number[row], begin[row] + step, y[row]


def _repeat(values, times):
    """Each value as often as told, and a count from zero for each."""
    return np.repeat(values, times), np.arange(times.sum()) - np.repeat(np.cumsum(times) - times, times)


def _batches(sizes, most):
    start = total = 0
    for end, size in enumerate(sizes.tolist()):
        if total and total + size > most:
            yield start, end
            start, total = end, 0
        total += size
    if start < len(sizes):
        yield start, len(sizes)


def _turn(flat, label):
    """Turn each piece to its smallest box. Returns the places, the boxes, their lower left corners and the angles."""
    count = label.max() + 1
    best, angles = np.full(count, np.inf), np.zeros(count)
    turned, boxes, lows = flat.copy(), np.zeros((count, 2)), np.zeros((count, 2))
    for degrees in range(0, 90, 3):
        for extra in (0, 90):
            angle = math.radians(degrees + extra)
            spun = flat @ np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
            low, high = _boxes(spun, label)
            box = high - low
            better = (box.prod(1) < best * (1 - 1e-9)) & (box[:, 0] >= box[:, 1])
            best[better], boxes[better], lows[better] = box.prod(1)[better], box[better], low[better]
            turned[better[label]], angles[better] = spun[better[label]], angle
    return turned, boxes, lows, angles


def _pack(flat, label, size, gap):
    """Turn each piece to its smallest box and set the boxes in rows. The gap is exact, in pixels of the picture."""
    turned, boxes, lows, _ = _turn(flat, label)
    order = np.lexsort((-boxes[:, 0], -boxes[:, 1]))
    tightest = _fit(boxes[order], size, 1)
    if tightest is None:
        return None, 0
    # Thousands of tiny pieces with wide gaps would leave no room for the pieces.
    for space in sorted({gap, *(g for g in (16, 8, 4, 2, 1) if g < gap)}, reverse=True):
        found = _fit(boxes[order], size, space)
        if found and found[0] >= 0.7 * tightest[0]:
            break
    return _set(turned, label, lows, order, *found) / size, space


def _set(flat, label, lows, order, scale, places):
    """Put the pieces, whose boxes begin at lows, at these places, which are in this order."""
    spot = np.empty_like(places)
    spot[order] = places
    return (flat - lows[label][:, None]) * scale + spot[label][:, None]


def straighten(shape, flat, size, gap):
    """Cut long bent pieces, as frames and rims are, which leave their box nearly empty, and pack once more.

    flat and gap are what lay_out returned. Returns the new places, or None where that does not give all surfaces MORE
    times as many pixels in each direction. A piece is cut where it turns from one side of its box to the next. All are
    looked at together, so a thousand window frames take as long as one of as many triangles: at most nine calls of
    _turn, none of which sees more than the whole model."""
    label, pairs = shape.pieces(flat)
    flat, before, seen = flat * size, label.max(), 0            # from here on in pixels
    for _ in range(3):          # the parts of a strip with several bends can be bent themselves
        low, high = _boxes(flat, label)
        room, area = (high - low).prod(1), np.bincount(label, _areas(flat))
        waste = np.where(area < HOLLOW * room, room - area, 0)
        waste[:seen] = 0
        # Those that waste least stay whole, in each round up to a tenth of the surface in all. Pieces that
        # are equal up to a rounding go the same way.
        rising = np.append(np.sort(waste), np.inf)
        hollow = waste > 0.99 * rising[np.searchsorted(np.cumsum(rising), area.sum() / 10)]
        mine = np.flatnonzero(hollow[label])
        if not len(mine):
            break
        own, whole, beside = flat[mine], label[mine], np.searchsorted(mine, pairs[hollow[label[pairs[:, 0]]]])
        part, angle, least = whole.copy(), np.zeros(len(mine)), (high - low + gap).prod(1)
        for count in (4, 8, 16):
            cut, whose = _sides(own, whole, beside, area, count)
            _, boxes, _, angles = _turn(own, cut)
            takes = np.bincount(whose, (boxes + gap).prod(1), len(room))            # of the picture, as least
            better = takes < 0.6 * least            # each part more is a seam more, and has to be worth it
            least[better] = takes[better]
            good = better[whole]
            part[good], angle[good] = len(room) + count * len(mine) + cut[good], angles[cut[good]]
        (x, y), right, up = np.moveaxis(own, 2, 0), np.cos(angle)[:, None], np.sin(angle)[:, None]
        flat[mine] = np.stack((x * right - y * up, x * up + y * right), 2)
        label[mine] = part
        names, label = np.unique(label, return_inverse=True)
        seen = np.searchsorted(names, len(room))            # the parts come after these
        pairs = pairs[label[pairs[:, 0]] == label[pairs[:, 1]]]
    if label.max() == before:
        return None
    low, high = _boxes(flat, label)
    wide, tall = (high - low).round(6).T            # so that equal ones keep their order on every system
    order = np.lexsort((-wide, -tall))
    found = _fit((high - low)[order], size, gap)
    return _set(flat, label, low, order, *found) / size if found and found[0] >= MORE else None


def _sides(flat, label, pairs, area, count):
    """Part each piece by the nearest of so many lines around it. area is that of the pieces.

    Returns the part of each triangle and the piece of each part."""
    line, nearest = np.zeros(len(flat), np.int64), np.full(len(flat), np.inf)
    for k in range(count):          # one after the other, for all together would take much memory
        reach = flat @ (math.cos(2 * math.pi * k / count), math.sin(2 * math.pi * k / count))
        edge = np.full(len(area), -np.inf)
        np.maximum.at(edge, label, reach.max(1))
        # the middle between the nearest and the farthest corner: along a straight stretch both triangles have the same
        away = (edge[label] - (reach.min(1) + reach.max(1)) / 2).round(6)
        line[away < nearest] = k
        np.minimum(nearest, away, out=nearest)
    for _ in range(2):
        part = _groups(len(flat), pairs[line[pairs[:, 0]] == line[pairs[:, 1]]])
        whose, goes = np.zeros((2, part.max() + 1), np.int64)
        whose[part], goes[part] = label, line
        # the end of a strip is nearer to the line across it: what is so small goes with what is beside it
        small = (np.bincount(part, _areas(flat)) < area[whose] / 30)[part]
        for one, two in (pairs.T, pairs.T[::-1]):
            meet = small[one] & ~small[two]
            goes[part[one[meet]]] = line[two[meet]]
        line = goes[part]
    return part, whose


def _fit(boxes, size, gap):
    """The largest scale at which these boxes, the tallest first, fit into a square, and their places."""
    def place(scale):
        wide = (boxes[:, 0] * scale + gap).tolist()
        tall = (boxes[:, 1] * scale + gap).tolist()
        x = y = gap / 2
        row, places = tall[0], []
        for width, height in zip(wide, tall):
            if x + width > size - gap / 2:
                x, y, row = gap / 2, y + row, height
            if x + width > size - gap / 2 or y + row > size - gap / 2:
                return None
            places.append((x + gap / 2, y + gap / 2))
            x += width
        return np.array(places)

    low, high, found = 0.0, size / max(boxes.max(), 1e-12), None
    for _ in range(24):
        middle = (low + high) / 2
        places = place(middle)
        if places is None:
            high = middle
        else:
            low, found = middle, (middle, places)
    if found:       # a larger scale can break the rows at better places
        most = math.sqrt(size * size / max(boxes.prod(1).sum(), 1e-12))
        for step in range(100):
            scale = most * 0.99 ** step
            if scale <= found[0]:
                break
            places = place(scale)
            if places is not None:
                return scale, places
    return found


def pack(shape, copy, flat, size, gap, outlines):
    """Set the pieces closer with Blender's packer. Returns the fullest layout of the same pieces, or flat itself.

    copy, flat and gap are what lay_out returned. To pack the boxes of the pieces takes no time. To pack their outlines
    can take many seconds, even for four, so that is tried only on request and where the boxes are rather empty."""
    label = shape.pieces(flat)[0]
    count = label.max() + 1
    low, high = _boxes(flat, label)
    half = gap / 2 / size           # Blender leaves the margin on both sides of a piece
    found = [_repack(copy, flat, "AABB", "FRACTION", half)]
    if outlines and count <= MOST_OUTLINES and 0 < used(flat) < 0.75 * (high - low).prod(1).sum():
        # FRACTION keeps the gap exactly, but is many times slower here. ADD lets the margin grow with the pieces, so
        # the gap comes out too wide. The second margin is smaller by that, less a hair since the growth varies.
        margin = half
        for _ in range(2):
            new = _repack(copy, flat, "CONCAVE", "ADD", margin)
            grown = math.sqrt(used(new) / used(flat))
            if not grown > 0:       # an answer without any area, or with places that are no numbers
                break
            kept = margin * 2 * size * grown
            if kept >= gap - 0.01:
                found.append(new)
                # What is too wide lies about sqrt(count) times beside each other, across and down. Where that is less
                # than the hundredth that has to be won, a second call is not worth its time.
                if 2 * math.sqrt(count) * (kept - gap) / size < 0.01:
                    break
            margin = half / grown * 1.005
    best = flat
    for new in found:
        if used(new) > 1.01 * used(best) and new.min() >= 0 and new.max() <= 1:
            best = new
    return best


def _repack(copy, flat, how, method, margin):
    """The places of flat after one call of Blender's packer, which turns the pieces and makes all larger alike."""
    layer = copy.data.uv_layers[LAYOUT]
    _write(layer.uv, "vector", flat)
    copy.data.uv_layers.active = layer
    _only(copy)
    bpy.context.scene.tool_settings.use_uv_select_sync = True       # what is selected in the mesh is what is packed
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(shape_method=how, margin_method=method, margin=margin)
    bpy.ops.object.mode_set(mode="OBJECT")
    return _read(copy.data.uv_layers[LAYOUT].uv, "vector", np.float32, 2).astype(np.float64).reshape(-1, 3, 2)


def _read(rows, name, kind, width=1):
    values = np.empty(len(rows) * width, kind)
    rows.foreach_get(name, values)
    return values.reshape(-1, width) if width > 1 else values


def _write(rows, name, values):
    rows.foreach_set(name, np.asarray(values, np.float32).ravel())


def _only(thing):
    bpy.context.view_layer.update()
    for other in bpy.context.view_layer.objects:
        other.select_set(False)
    thing.select_set(True)
    bpy.context.view_layer.objects.active = thing


def redraw(shape, thing, model, size, margin):
    """Draw the colours that the model has now at their new places. Returns the colours, and the see-through parts or None."""
    mesh, spots, tints, skins, materials = thing.data, [], [], [], {}
    with tempfile.TemporaryDirectory() as work:
        for part in model.parts:
            number, places, tint = model.colour(part)
            spots.append((places if places is not None else np.zeros((len(part.points), 2)))[part.corners])
            clear = model.see_through(part.primitive)
            tint[:, 3] = tint[:, 3] if clear else 1
            tints.append(tint[part.corners])
            if (number, clear) not in materials:
                materials[number, clear] = len(materials), _material(None if number is None else model.picture(number), clear, work)
            skins.append(np.full(len(part.corners), materials[number, clear][0]))
        spots, tints = np.concatenate(spots)[shape.whole], np.concatenate(tints)[shape.whole]
        _write(mesh.uv_layers.new(name="before").uv, "vector", spots * (1, -1) + (0, 1))
        for name, rows in (("tint", tints[:, :, :3]), ("clear", np.repeat(tints[:, :, 3:], 3, 2))):
            _write(mesh.color_attributes.new(name, "FLOAT_COLOR", "CORNER").data, "color", np.pad(rows, ((0, 0), (0, 0), (0, 1)), constant_values=1))
        for _, material in materials.values():
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", np.concatenate(skins)[shape.whole].astype(np.int32))
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device, scene.cycles.samples, scene.cycles.seed, scene.cycles.use_denoising = "CPU", 4, 0, False
        colour = _bake(thing, "colour", "sRGB", size, margin)
        clear = _bake(thing, "clear", "Non-Color", size, margin)[:, :, 0] if any(clear for _, clear in materials) else None
    return colour, clear


def _material(picture, clear, work):
    """A material that shines with the picture times the tint, and another way out for how see-through it is."""
    material = bpy.data.materials.new("drawn")
    tree = material.node_tree
    tree.nodes.clear()
    exit = tree.nodes.new("ShaderNodeOutputMaterial")
    join = functools.partial(_join, tree)
    colour = join("ShaderNodeVertexColor", layer_name="tint")[0]
    alpha = join("ShaderNodeVertexColor", layer_name="clear")[0]
    if picture:
        image, ways, sharp = picture
        if not isinstance(image, bpy.types.Image):      # the bake hands over one that many materials share
            image = _load(image, work)
        image.alpha_mode = "CHANNEL_PACKED"         # the colour under a see-through part stays as it is
        drawn = _look_up(join, image, ways, sharp, "before")
        colour = join("ShaderNodeVectorMath", colour, drawn[0], operation="MULTIPLY")[0]
        if clear:
            alpha = join("ShaderNodeMath", alpha, drawn[1], operation="MULTIPLY")[0]
    for name, source in (("colour", colour), ("clear", alpha)):
        glow = tree.nodes.new("ShaderNodeEmission")
        glow.name = name
        tree.links.new(source, glow.inputs["Color"])
    exit.name = "exit"
    return material


def _join(tree, kind, *sources, **settings):
    """Add a node, fill its inputs with numbers or other outputs, and return its outputs."""
    node = tree.nodes.new(kind)
    for name, value in settings.items():
        setattr(node, name, value)
    inputs = [slot for slot in node.inputs if slot.enabled]
    for slot, source in zip(inputs, sources):
        if isinstance(source, (int, float)):
            slot.default_value = source
        elif source:
            tree.links.new(source, slot)
    return [slot for slot in node.outputs if slot.enabled]


def _load(content, work):
    """Open the file of a picture as colours. Whoever reads other values from it says so."""
    path = os.path.join(work, f"picture{len(os.listdir(work))}")
    with open(path, "wb") as f:
        f.write(content)
    try:
        image = bpy.data.images.load(path)
        image.colorspace_settings.name = "sRGB"     # glTF says so, and to ignore what a picture says of its colours
        image.pack()
    except RuntimeError:
        image = None
    if image is None or not image.size[0]:
        raise Unreadable("a picture of this model is missing or damaged", "model.missing-files",
                         "export it as glb with its pictures inside")
    return image


def _look_up(join, image, ways, sharp, layer):
    """The colour and the opacity of a picture at the places of this layer."""
    across, down = ways
    place = join("ShaderNodeUVMap", uv_map=layer)[0]
    if across != down:      # Blender knows only one way for both directions
        x, y, _ = join("ShaderNodeSeparateXYZ", place)
        place = join("ShaderNodeCombineXYZ", _go_on(join, x, across), _go_on(join, y, down))[0]
    kind = {33071: "EXTEND", 33648: "MIRROR"}.get(across, "REPEAT") if across == down else "EXTEND"
    return join("ShaderNodeTexImage", place, extension=kind, interpolation="Closest" if sharp else "Linear",
                image=image)


def _go_on(join, value, how):
    """How a picture goes on past its edge in one direction."""
    if how == 33071:
        return value
    return join("ShaderNodeMath", value, 1.0, operation="PINGPONG")[0] if how == 33648 else join("ShaderNodeMath", value, operation="FRACT")[0]


def _bake(thing, way, space, size, margin):
    """The light that comes out this way, drawn at the new places: rows from the top, 8 bits a value."""
    picture = bpy.data.images.new("picture", size, size)
    picture.colorspace_settings.name = space
    for material in thing.data.materials:
        tree = material.node_tree
        tree.links.new(tree.nodes[way].outputs[0], tree.nodes["exit"].inputs["Surface"])
        target = tree.nodes.new("ShaderNodeTexImage")
        target.image = picture
        tree.nodes.active = target
    _only(thing)
    bpy.ops.object.bake(type="EMIT", uv_layer=LAYOUT, margin=margin, margin_type="EXTEND", use_clear=True,
                        use_selected_to_active=False, target="IMAGE_TEXTURES", save_mode="INTERNAL")
    rows = np.empty(size * size * 4, np.float32)
    picture.pixels.foreach_get(rows)
    return np.rint(rows.reshape(size, size, 4)[::-1, :, :3] * 255).clip(0, 255).astype(np.uint8)


def draw_layout(flat, size):
    """The outlines of the pieces on a see-through picture, to lay over a painting. Finer lines show the triangles."""
    ends = np.rint(flat * [size, -size] + [0, size] - 0.5).astype(np.int64)
    lines = np.concatenate((ends, np.roll(ends, -1, 1)), 2).reshape(-1, 4)
    swap = (lines[:, 0] > lines[:, 2]) | ((lines[:, 0] == lines[:, 2]) & (lines[:, 1] > lines[:, 3]))
    lines[swap] = lines[swap][:, [2, 3, 0, 1]]
    lines, times = np.unique(lines, axis=0, return_counts=True)
    guide = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pen = ImageDraw.Draw(guide)
    if len(flat) < size * size / 200:        # more would only make it grey
        for line in lines[times > 1].tolist():
            pen.line(line, fill=(90, 90, 90, 110))
    for line in lines[times == 1].tolist():
        pen.line(line, fill=(0, 0, 0, 255), width=max(1, size // 1024))
    return guide


def draw_checker(size):
    """Numbered squares: on the model they show where the layout is stretched, turned or cut."""
    picture = Image.new("RGB", (size, size))
    pen, step = ImageDraw.Draw(picture), size / 8
    font = ImageFont.load_default(max(6, size // 24))
    for row in range(8):
        for column in range(8):
            light = (row + column) % 2
            shade = tuple(int(part) for part in np.array([(column + 1) * 28, (row + 1) * 28, 190]) * (1 if light else 0.6))
            box = [round(column * step), round(row * step), round((column + 1) * step), round((row + 1) * step)]
            pen.rectangle(box, fill=shade)
            pen.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), "ABCDEFGH"[row] + str(column + 1),
                     fill="black" if light else "white", font=font, anchor="mm")
    return picture
