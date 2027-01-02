"""One closed surface out of all depths, and only of the thing that was photographed."""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pycolmap

import cameras
import depth

KINDS = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4", "float32": "<f4"}
OPEN = 100              # degrees of the circle around a thing that may be without a photo
REACH = 0.06            # how far the surface may go on without any point, as a part of the size of the thing
HOLE = 0.2              # holes up to this size are closed
FINE = 128              # cubes along the longest side when looking which space is empty
WAVES = 0.02            # how far the floor may be from flat, as a part of all that can be seen
FILM = 3                # so many cubes above the ground cannot be told from the ground itself
DEEP = 5                # so many cubes behind a guess there must be no points; less than REACH, or there would be holes
EMPTY = 2               # so many photos must see past a place to prove that it is empty; one that tells it only by colours counts half
ALIKE = 0.7             # the colours tell the thing and its surroundings apart if they are right this often
SMALL = 400             # pixels along the longest side of a photo when telling the thing and its surroundings apart by colour
GRID = 60               # cubes along the longest side when looking which parts hang together
TOUCH = 15              # and when looking which of these parts almost touch each other


def read(path):
    """Points and triangles of a PLY file as COLMAP writes it: a dict of columns, and the corners of each triangle."""
    with open(path, "rb") as file:
        data = file.read()
    end = data.index(b"end_header\n") + 11
    columns, corners, lists = {}, np.zeros((0, 3), np.int64), None
    for line in data[:end].decode("ascii").splitlines():
        word = line.split()
        if word[0] == "element":
            lists = columns.setdefault(word[1], (int(word[2]), []))[1]
        elif word[0] == "property":
            lists.append((word[-1], KINDS[word[2]], KINDS[word[3]]) if word[1] == "list" else (word[-1], KINDS[word[1]]))
    points = np.zeros(0)
    for name, (count, kinds) in columns.items():
        if name == "face":
            kinds = [(kinds[0][0] + "_count", kinds[0][1]), (kinds[0][0], kinds[0][2], 3), *kinds[1:]]
        rows = np.frombuffer(data, np.dtype(kinds), count, end)
        end += rows.nbytes
        if name == "face":
            corners = rows[kinds[1][0]].astype(np.int64)
        elif name == "vertex":
            points = rows
    return points, corners


def write(path, places, facing, colours):
    rows = np.zeros(len(places), [(name, "<f4") for name in ("x", "y", "z", "nx", "ny", "nz")] + [(name, "u1") for name in ("red", "green", "blue")])
    for names, values in ((("x", "y", "z"), places), (("nx", "ny", "nz"), facing), (("red", "green", "blue"), colours)):
        for name, column in zip(names, values.T):
            rows[name] = column
    with open(path, "wb") as file:
        file.write(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(rows))
        for name in rows.dtype.names:
            file.write(f"property {'uchar' if rows.dtype[name] == np.uint8 else 'float'} {name}\n".encode())
        file.write(b"end_header\n" + rows.tobytes())


def columns(rows, *names):
    return np.stack([rows[name] for name in names], 1)


def join(folder, least=3):
    """All depths as one cloud of points: places, which way the surface looks there, and colours."""
    options = pycolmap.StereoFusionOptions()
    options.min_num_pixels, options.max_reproj_error, options.max_depth_error, options.max_normal_error = least, 2, 0.01, 30
    path = os.path.join(folder, "cloud.ply")
    pycolmap.stereo_fusion(path, folder, input_type="geometric", options=options, output_type="ply")
    rows, _ = read(path)
    return columns(rows, "x", "y", "z").astype(np.float64), columns(rows, "nx", "ny", "nz"), columns(rows, "red", "green", "blue")


def together(pairs, count):
    """Which things are connected: for each one the smallest number in its group."""
    group = np.arange(count)
    if len(pairs):
        while True:
            low = np.minimum(group[pairs[:, 0]], group[pairs[:, 1]])
            new = group.copy()
            np.minimum.at(new, group[pairs[:, 0]], low)
            np.minimum.at(new, group[pairs[:, 1]], low)
            while (new[new] != new).any():
                new = new[new]
            if (new == group).all():
                break
            group = new
    return group


def _cubes(places, size):
    """The cube that each point is in, as one number, and how to get to the cubes next to it."""
    cells = np.floor((places - places.min(0)) / size).astype(np.int64) + 5
    wide = cells.max(0) + 6
    return cells @ [wide[1] * wide[2], wide[2], 1], np.array([wide[1] * wide[2], wide[2], 1])


def _clusters(places, size):
    """Parts of a cloud that are at least about this far apart."""
    cubes, ways = _cubes(places, size)
    full, own = np.unique(cubes, return_inverse=True)
    pairs = []
    for x in (0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if (x, y, z) > (0, 0, 0):
                    other = full + ways @ (x, y, z)
                    at = np.searchsorted(full, other).clip(max=len(full) - 1)
                    here = np.flatnonzero(full[at] == other)
                    pairs.append(np.stack([here, at[here]], 1))
    return together(np.concatenate(pairs), len(full))[own]


def _ground(places, facing, up, size):
    """The table or floor that the thing stands on, as its upward direction and its height, or None."""
    lie = np.flatnonzero(facing @ up > 0.8)
    if len(lie) < 0.05 * len(places):
        return None
    chance = np.random.RandomState(0)
    lie = chance.permutation(lie)[:20000]
    some = places[chance.permutation(len(places))[:20000]]
    best, most = None, 0
    for _ in range(300):
        one, two, three = places[lie[chance.randint(0, len(lie), 3)]]
        way = np.cross(two - one, three - one)
        long = np.linalg.norm(way)
        if long < 1e-3 * size ** 2:
            continue
        way *= np.sign(way @ up) / long
        if way @ up < 0.9:
            continue
        above = (some - one) @ way
        on = np.abs(above) < 0.006 * size
        below = (above < -0.02 * size).mean()
        if below < 0.03 and on.mean() > most:
            best, most = (way, one @ way), on.mean()
    if best is None or most < 0.05:
        return None
    way, height = best
    on = lie[np.abs(places[lie] @ way - height) < 0.01 * size]
    middle = places[on].mean(0)
    way = np.linalg.svd(places[on] - middle, full_matrices=False)[2][2]
    way *= np.sign(way @ up)
    return way, middle @ way


class Floor:
    """What the thing stands on. It is almost flat, but a tablecloth or a lawn has waves."""

    def __init__(self, places, facing, up, height, size):
        self.up, self.height = up, height
        side = np.cross(up, [0, 0, 1] if abs(up[2]) < 0.9 else [1, 0, 0])
        side /= np.linalg.norm(side)
        self.across = np.stack([side, np.cross(up, side)])
        above = places @ up - height
        near = (np.abs(above) < WAVES * size) & (facing @ up > 0.7)
        flat, above = places[near] @ self.across.T, above[near]
        self.cell = 0.02 * size
        self.start = flat.min(0) - 3 * self.cell
        cells = ((flat - self.start) / self.cell).astype(int)
        total, count = np.zeros((2, *(cells.max(0) + 4)), np.float32)
        order = np.lexsort((above, *cells.T))           # the middle one of all heights in each square
        first = np.flatnonzero(np.r_[True, (np.diff(cells[order], axis=0) != 0).any(1)])
        many = np.diff(np.r_[first, len(order)])
        full = cells[order[first]].T
        total[tuple(full)], count[tuple(full)] = above[order[first + many // 2]], many >= 3
        total, count = (_soft(part) for part in (total * count, count))
        self.waves = total / (count + 0.02)             # back to flat where nothing of it can be seen

    def below(self, places):
        """How high the floor is under these places."""
        cells = ((places @ self.across.T - self.start) / self.cell).round().astype(int).clip(0, np.array(self.waves.shape) - 1)
        return self.height + self.waves[tuple(cells.T)]


def choose(cloud, views, up, middle, everything):
    """Leaves out what most photos do not show, and the ground. Returns the cloud, the way up, the floor or None, and which
    points surely belong to the thing that the cameras look at."""
    places = cloud[0]
    far = np.median([np.linalg.norm(view.place - middle) for view in views])
    seen = np.zeros(len(places))
    for view in views:
        spot, deep = view.look(places)
        seen += (deep > 0) & (spot > 0).all(1) & (spot < (view.width, view.height)).all(1)
    keep = seen >= (0.25 if everything else 0.6) * len(views)
    keep &= np.linalg.norm(places - middle, axis=1) < (3 if everything else 1.2) * far
    cloud = _only(cloud, keep)
    places, facing, _ = cloud
    if len(places) < 100:
        return cloud, up, None, np.zeros(len(places), bool)
    size = np.linalg.norm(np.percentile(places, 95, 0) - np.percentile(places, 5, 0))
    ground, floor = _ground(places, facing, up, size), None
    if ground is not None:
        up = ground[0]
        if not everything:
            floor = Floor(places, facing, *ground, size)
            cloud = _only(cloud, places @ up - floor.below(places) > np.where(facing @ up > 0.8, 0.01, 0.006) * size)
            places = cloud[0]
    if everything or len(places) < 100:
        return cloud, up, floor, np.ones(len(places), bool)
    size = (np.percentile(places, 99, 0) - np.percentile(places, 1, 0)).max()
    close = np.exp(-(np.linalg.norm(places - middle, axis=1) / (0.3 * far)) ** 2)       # the thing is what the cameras look at
    return cloud, up, floor, _main(places, size, close)


def _main(places, size, close):
    """The largest part of a cloud in the middle of the photos, with the others that almost touch it: a ball on a box is one thing."""
    _, own = np.unique(_clusters(places, size / GRID), return_inverse=True)
    count, sums = np.bincount(own), np.bincount(own, close)
    first = sums.argmax()
    part = (count > 0.02 * count[first]) & (sums / count > 0.5)
    part[first] = True
    some = np.flatnonzero(part[own])
    wide = _clusters(places[some], size / TOUCH)
    chosen = np.zeros(len(places), bool)
    chosen[some[wide == np.bincount(wide[own[some] == first]).argmax()]] = True
    return chosen


def _only(cloud, keep):
    return tuple(part[keep] for part in cloud)


def carve(cloud, sure, views, folder, up, floor):
    """The space that is not proven to be empty. Every photo that shows something behind a place proves that nothing is there.

    Returns the points of the thing, and which part of its surface they cover (None if nobody can tell). If the photos go
    all around it, there are more points where this space ends but no depth was found: on dark, plain or shiny parts, and
    on the underside, where no camera could look.
    """
    side = np.cross(up, [0, 0, 1] if abs(up[2]) < 0.9 else [1, 0, 0])
    side /= np.linalg.norm(side)
    axes = np.stack([side, np.cross(up, side), up])
    own = cloud[0] @ axes.T
    low, high = np.percentile(own[sure], 0.1, 0), np.percentile(own[sure], 99.9, 0)
    height = None if floor is None else np.median(floor.below(cloud[0][sure]))
    middle = cameras.target(views)
    open_, outside = cameras.gap(views, up, middle) > OPEN, [None] * len(views)
    # First coarsely in all the space that the photos show, because a plain lid or arm may have no points at all.
    reach = np.median([np.linalg.norm(view.place - middle) * max(view.width, view.height) / 2 / view.lens[0, 0] for view in views])
    least, last = np.minimum(low, axes @ middle - reach), np.maximum(high, axes @ middle + reach)
    wide = _bounds(least, last, (last - least).max() / FINE, height)
    start, cube, _ = wide
    solid, _ = _solid(views, folder, [None] * len(views), axes, *wide, floor, own[sure])
    if not open_:                   # from one side only nobody can tell where the thing ends
        inner = _inner(solid, (low - start) / cube - 2, (high - start) / cube + 2)
        near, some = _wider(inner), np.argwhere(inner)
        with ThreadPoolExecutor(os.cpu_count() or 1) as crew:
            outside = list(crew.map(lambda view: _outside(view, depth.load(folder, view), axes, start, cube, near, (high - low).max(), floor), views))
        outside = _agreeing(views, outside, ((some[::len(some) // 20_000 + 1] + 0.5) * cube + start) @ axes)
        _, solid = _solid(views, folder, outside, axes, *wide, floor, own[sure])
    filled = np.argwhere(_inner(solid, (low - start) / cube - 2, (high - start) / cube + 2))
    if len(filled):
        low, high = np.minimum(low, filled.min(0) * cube + start), np.maximum(high, (filled.max(0) + 1) * cube + start)
    start, cube, shape = _bounds(low, high, (high - low).max() / FINE, height, 4)
    space, solid = _solid(views, folder, outside, axes, start, cube, shape, floor, own[sure])
    cells = np.floor((own - start) / cube).astype(int)
    good = ((cells >= 0) & (cells < shape)).all(1)
    good[good] = _wider(space)[tuple(cells[good].T)]            # a point in empty space was a mistake
    places, facing, colours = _only(cloud, good)
    if open_:
        return (places, facing, colours), None
    extra, ways, out = _skin(_calm(solid))
    world = (extra + 0.5 + (out - 1.5)[:, None] * ways) * cube + start
    bare = ~_behind(cells[good], facing @ axes.T, shape, extra, ways)
    trust = np.zeros(len(extra), int)
    for view in views:
        look = view.place - world @ axes
        trust += (look / np.linalg.norm(look, axis=1, keepdims=True) * (ways @ axes)).sum(1) > 0.35
    measured = 1 - (bare & (trust >= 3)).sum() / max((trust >= 3).sum(), 1)
    bare &= (trust >= 3) & (extra[:, :2] > 0).all(1) & (extra < shape - 1).all(1)       # the space we look at ends there, not the thing
    if height is not None:
        bare |= (extra[:, 2] == 0) & (ways[:, 2] < -0.5)
    colour = np.median(colours, 0).astype(np.uint8) if len(colours) else np.zeros(3, np.uint8)
    cloud = (np.concatenate([places, world[bare] @ axes]), np.concatenate([facing, ways[bare] @ axes]),
             np.concatenate([colours, np.tile(colour, (bare.sum(), 1))]))
    return cloud, measured


def _bounds(low, high, cube, height, spare=0):
    low, high = low - spare * cube, high + spare * cube
    if height is not None:
        low = np.array([low[0], low[1], height])
    return low, cube, np.ceil((high - low) / cube).astype(int).clip(2)


def _outside(view, far, axes, start, cube, solid, size, floor):
    """Where a photo has no depth, its colours tell if that is the thing or what is around it. True where it is not the thing.

    What is known to be the thing is all that was measured in the space that is not proven to be empty.
    None if the colours of the two are too much alike.
    """
    less = -(-max(view.width, view.height) // SMALL)
    far, rays = far[::less, ::less], view.rays()[::less, ::less]
    places = (np.concatenate([rays, np.ones_like(rays[..., :1])], -1) * far[..., None] - view.shift) @ view.turn
    own, known = places @ axes.T, far > 0
    cells = np.floor((own - start) / cube).astype(int)
    thing = known & ((cells >= 0) & (cells < solid.shape)).all(2)
    thing[thing] = solid[tuple(cells[thing].T)]
    if floor is not None:
        above = own[..., 2] - floor.below(places.reshape(-1, 3)).reshape(far.shape)
        known &= ~thing | (above < 0.02 * size) | (above > 0.05 * size)
        thing &= above > 0.05 * size
    thing, other = known & thing, known & ~thing
    if min(thing.sum(), other.sum()) < 100:
        return None
    marks = np.full(far.shape, cv2.GC_PR_FGD, np.uint8)
    marks[thing], marks[other] = cv2.GC_FGD, cv2.GC_BGD
    picture = cv2.resize(view.picture, far.shape[::-1], interpolation=cv2.INTER_AREA)
    cv2.setRNGSeed(0)
    _, behind, front = cv2.grabCut(picture, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    fit = _likely(behind, picture)
    right = (_likely(front, picture) > fit) == thing
    if min(right[thing].mean(), right[other].mean()) < ALIKE:
        return None
    # A colour that was seen nowhere else may be a plain part of the thing. That is no proof.
    return (marks == cv2.GC_PR_BGD) & (fit > np.percentile(fit[other], 5)), less


def _agreeing(views, outside, places):
    """Without the photos whose colours take a large part of the thing away that most others show."""
    if not len(places):
        return outside
    asked = [number for number, around in enumerate(outside) if around is not None]
    says = np.zeros((len(asked), len(places)), bool)
    for row, number in zip(says, asked):
        spot, deep = views[number].look(places)
        row[:] = _marked(outside[number], spot, deep)
    while len(asked):
        part = says[:, says.mean(0) < 0.25].mean(1)
        if not part.max(initial=0) > 0.1:
            break
        says = np.delete(says, part.argmax(), 0)
        del asked[part.argmax()]
    return [around if number in asked else None for number, around in enumerate(outside)]


def _marked(around, spot, deep):
    """Which places lie where a photo shows what is around the thing."""
    mask, less = around
    across, down = (spot.round() // less).T
    inside = np.flatnonzero((deep > 0) & (across >= 0) & (down >= 0) & (across < mask.shape[1]) & (down < mask.shape[0]))
    found = np.zeros(len(spot), bool)
    found[inside] = mask[down[inside].astype(int), across[inside].astype(int)]
    return found


def _likely(model, picture):
    """How well colours fit to one of the two groups of colours that OpenCV found."""
    share, middle, spread = np.split(model.ravel(), [5, 20])
    fit = 0
    for part, one, wide in zip(share, middle.reshape(5, 3), spread.reshape(5, 3, 3)):
        if part > 0:
            away = picture - one
            fit = fit + part / np.sqrt(np.linalg.det(wide)) * np.exp(-0.5 * (away @ np.linalg.inv(wide) * away).sum(-1))
    return fit


def _solid(views, folder, outside, axes, start, cube, shape, floor, sure):
    """Which cubes no depth proves to be empty, and which of them may belong to the thing also by the colours of the photos."""

    def part(left):
        places = ((np.stack(np.unravel_index(left, shape), 1) + 0.5) * cube + start) @ axes
        past, other, looks = np.zeros((3, len(left)), np.int8)
        here = np.arange(len(left))
        for view, around in zip(views, outside):
            far = depth.load(folder, view)
            spot, deep = view.look(places)
            cells = spot.round()
            inside = np.flatnonzero((deep > 0) & (cells >= 0).all(1) & (cells < (view.width, view.height)).all(1))
            across, down = cells[inside].astype(int).T
            past[here[inside[deep[inside] + cube < 0.995 * far[down, across]]]] += 1
            if around is not None:
                other[here[_marked(around, spot, deep)]] += 1
            looks[here[inside]] += 1
            keep = past[here] < EMPTY
            here, places = here[keep], places[keep]
        return past, other, looks

    with ThreadPoolExecutor(os.cpu_count() or 1) as crew:
        past, other, looks = np.concatenate(list(crew.map(part, np.array_split(np.arange(shape.prod()), 32))), 1)
    solid = ((past < EMPTY) & (looks >= 3)).reshape(shape)
    cells = np.floor((sure - start) / cube).astype(int)
    cells = cells[((cells >= 0) & (cells < shape)).all(1)]
    if floor is not None:           # right above the floor it is hard to tell: there only what is below the thing itself
        flat = (np.stack(np.meshgrid(*[np.arange(count) for count in shape[:2]], indexing="ij"), -1).reshape(-1, 2) + 0.5) * cube + start[:2]
        first = np.ceil((floor.below(flat @ axes[:2]) - start[2]) / cube).astype(int) + FILM
        first = first.clip(1, shape[2] - 1).reshape(*shape[:2], 1)
        above = np.take_along_axis(solid, first, 2) | (_soft(_full(cells, shape).any(2).astype(np.float32)) > 0.6)[:, :, None]
        solid &= above | (np.arange(shape[2]) >= first)
    measured = _wider(_full(cells, shape))          # a measured point counts more than a colour
    likely = solid & ((past * 2 + other < np.maximum(EMPTY * 2, 0.15 * looks)).reshape(shape) | measured)
    return _holding(solid, cells), _holding(likely, cells)


def _inner(solid, low, high):
    """Without the parts outside of this box that go on to the edge of the space: there the photos show nothing behind the thing."""
    shape = np.array(solid.shape)
    low, high = low.round().astype(int).clip(0), np.minimum(high.round().astype(int), shape)
    outside = solid.copy()
    outside[tuple(slice(one, two) for one, two in zip(low, high))] = False
    full, group = _groups(outside)
    if not len(full):
        return solid
    cells = np.stack(np.unravel_index(full, shape), 1)
    edge = (cells[:, :2] == 0).any(1) | (cells == shape - 1).any(1)
    bad = np.isin(group, np.unique(group[edge]))
    solid = solid.copy()
    solid.ravel()[full[bad]] = False
    return solid


def _full(cells, shape):
    full = np.zeros(shape, bool)
    full[tuple(cells.T)] = True
    return full


def _wider(full):
    """One more cube on every side."""
    for axis in range(3):
        full = np.pad(full, [(1, 1) if axis == other else (0, 0) for other in range(3)])
        cut = [np.take(full, range(start, full.shape[axis] - 2 + start), axis) for start in range(3)]
        full = cut[0] | cut[1] | cut[2]
    return full


def _groups(solid):
    """The numbers of all full cubes, and for each one the group of cubes it hangs together with."""
    full = np.flatnonzero(solid)
    number = np.full(solid.size, -1)
    number[full] = np.arange(len(full))
    grid = number.reshape(solid.shape)
    pairs = []
    for axis in range(3):
        one, two = np.moveaxis(grid, axis, 0)[:-1], np.moveaxis(grid, axis, 0)[1:]
        both = (one >= 0) & (two >= 0)
        pairs.append(np.stack([one[both], two[both]], 1))
    return full, together(np.concatenate(pairs), len(full))


def _holding(solid, cells):
    """The connected part of the space that holds the most points."""
    full, group = _groups(solid)
    held = np.ravel_multi_index(tuple(cells.T), solid.shape)
    held = held[solid.ravel()[held]]
    if not len(held):
        return solid
    out = np.zeros(solid.size, bool)
    out[full[group == np.bincount(group[np.searchsorted(full, held)]).argmax()]] = True
    return out.reshape(solid.shape)


def _soft(values, times=2):
    for axis in range(values.ndim):
        for _ in range(times):
            values = (np.roll(values, 1, axis) + values + np.roll(values, -1, axis)) / 3
    return values


def _calm(solid):
    """Without thin sheets and ragged edges: those are only places that no photo could look past."""
    wide = np.pad(solid, 12)
    wide[:, :, :12] = wide[:, :, 13 + FILM:14 + FILM]       # the underside stays flat, but a sheet on the floor does not count as thick
    return (_soft(wide.astype(np.float32), 12) > 0.5)[12:-12, 12:-12, 12:-12]


def _behind(cells, facing, shape, places, ways):
    """Which of these places have points that look the same way right behind them. A guess in front of those would be wrong."""
    sums = np.zeros((*shape, 3), np.float32)
    np.add.at(sums, tuple(cells.T), facing)
    sums = np.stack([_soft(sums[..., axis], 3) for axis in range(3)], -1)
    found = _wider(_wider(_full(cells, shape)))[tuple(places.T)]
    for step in range(DEEP):
        at = (places - step * ways).round().astype(int)
        inside = ((at >= 0) & (at < shape)).all(1)
        found[inside] |= (sums[tuple(at[inside].T)] * ways[inside]).sum(1) > 0.05
    return found


def _skin(solid):
    """The outermost cubes, which way is out, and how many cubes further the smoothed surface is."""
    soft = _soft(np.pad(solid, 3).astype(np.float32))
    slope = np.stack([np.roll(soft, 1, axis) - np.roll(soft, -1, axis) for axis in range(3)], -1)[3:-3, 3:-3, 3:-3]
    inner = np.pad(solid, 1)
    inner = np.logical_and.reduce([np.roll(inner, step, axis) for axis in range(3) for step in (-1, 1)])[1:-1, 1:-1, 1:-1]
    cells = np.argwhere(solid & ~inner)
    ways = slope[tuple(cells.T)]
    steep = np.linalg.norm(ways, axis=1).clip(1e-9)
    return cells, ways / steep[:, None], ((soft[3:-3, 3:-3, 3:-3][tuple(cells.T)] - 0.5) / steep * 2).clip(-1, 1)


def cover(cloud, folder, detail, most):
    """A surface through the points. COLMAP closes every hole, which is right for small ones only."""
    places, facing, colours = cloud
    source, path = os.path.join(folder, "thing.ply"), os.path.join(folder, "surface.ply")
    write(source, places, facing, colours)
    options = pycolmap.PoissonMeshingOptions()
    options.depth, options.trim = detail, 0
    pycolmap.poisson_meshing(source, path, options)
    rows, corners = read(path)
    points = columns(rows, "x", "y", "z").astype(np.float64)
    size = np.ptp(places, 0).max() * REACH / 4
    low = np.minimum(places.min(0), points.min(0))
    cubes, ways = _cubes(np.concatenate([[low], places, points]), size)
    full = np.unique(cubes[1:len(places) + 1])
    ball = np.stack(np.meshgrid(*[range(-4, 5)] * 3), -1).reshape(-1, 3)
    near = np.unique((full[:, None] + ball[(ball ** 2).sum(1) <= 16] @ ways).ravel())
    good = np.isin(cubes[len(places) + 1:], near)
    good = good[corners].all(1)
    group = together(np.concatenate([corners[~good][:, :2], corners[~good][:, 1:]]), len(points))
    low, high = np.full((len(points), 3), np.inf), np.full((len(points), 3), -np.inf)
    np.minimum.at(low, group, points)
    np.maximum.at(high, group, points)
    corners = corners[good | ((high - low).max(1) < HOLE * np.ptp(places, 0).max())[group[corners[:, 0]]]]
    group = together(np.concatenate([corners[:, :2], corners[:, 1:]]), len(points))
    sizes = np.bincount(group[corners[:, 0]])
    corners = corners[sizes[group[corners[:, 0]]] >= 0.02 * sizes.max()]
    if len(corners) > most:
        points, corners = _fewer(points, corners, most, folder)
    used, corners = np.unique(corners, return_inverse=True)
    return points[used], corners.reshape(-1, 3)


def _fewer(points, corners, most, folder):
    source, path = os.path.join(folder, "many.ply"), os.path.join(folder, "few.ply")
    with open(source, "wb") as file:
        file.write(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n" % len(points))
        file.write(b"element face %d\nproperty list uchar int vertex_indices\nend_header\n" % len(corners))
        file.write(points.astype("<f4").tobytes())
        rows = np.zeros(len(corners), [("count", "u1"), ("corners", "<i4", 3)])
        rows["count"], rows["corners"] = 3, corners
        file.write(rows.tobytes())
    options = pycolmap.MeshSimplificationOptions()
    options.target_face_ratio = most / len(corners)
    options.interpolate_colors = False
    pycolmap.simplify_mesh(source, path, options)
    rows, corners = read(path)
    return columns(rows, "x", "y", "z").astype(np.float64), corners
