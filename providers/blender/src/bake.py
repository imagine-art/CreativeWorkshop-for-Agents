"""Draw what the surface of a 3D model is like into texture maps that share one layout."""
import collections
import functools
import io
import json
import struct
import tempfile
import warnings

import bpy
import numpy as np
from mathutils import Matrix
from PIL import Image

import glb
import unwrap

RAYS = {"draft": 8, "fast": 32, "clean": 64, "finest": 256}      # for each pixel of the shade in a map of 2048
# Blender gives a pixel to one triangle and stays inside it, so a border between two would be a row of steps with any
# number of rays. Each map is therefore drawn in several passes, each with the layout moved by a part of a pixel. This
# many in each direction, for the maps that only take over values:
PASSES = {"draft": 2, "fast": 4, "clean": 4, "finest": 4}
# Pixels to a side of the largest picture that Blender draws at once. A larger map is put together from tiles of this
# size, since a picture is held several times as floats: one of 4096 pixels takes 268 MB each time.
TILE = 2048
# One pass. move: how far the layout is moved, in pixels to the right and up, always less than half of one. rays: the
# first ray of this pass, how many it shoots, and how many all passes shoot together. layer: the group of surfaces that
# is drawn, see layers, or None for all.
Look = collections.namedtuple("Look", "move rays layer", defaults=[None])
THIN = 1e-6         # of the model's size: the step on which Shape joins points into one
SLIVER = 0.1        # of its longest side: a triangle that rounding made out of a line is lower
INSET = 0.01        # of a pixel: a middle that lies closer to a side may be left out by Blender, so it does not count
# Four points around a place, a quarter turn apart. They are uneven on purpose: a point on a side belongs to no
# triangle, and where a surface is cut into even cells, whole rows of evenly placed points lie on sides.
AROUND = np.array([(1, 0.8811), (-0.8811, 1), (-1, -0.8811), (0.8811, -1)])
# How far beside the place they lie, in pixels: to tell what is shared, and what a pass meets. Surfaces that overlap by
# up to half a pixel share nothing, since layouts often touch or are rounded. An overlap is surely seen from about one
# and a half pixels on. A narrower one can lie between two pixels, where it goes unseen.
BESIDE, NEAR = 0.2573, 0.0313
MOST_LAYERS = 16    # times that a kept layout may cover the picture
# Surfaces that share a place get the average of their shades. auto lets no more than this share of the surface get a
# shade that is off by more than so many steps of 255, and nobody asks where less than this share of it shares a place.
MOST_BORROWED, OFF = 0.02, 25
# One look for all takes no longer than a model that shares nothing. But it shows the surface that is drawn last, and
# that can be any of them. So it is enough only where the lightest and the darkest on a place are no more than so many
# steps apart, but for this share of the surface. The average does not tell: it lies near the many, and a single odd one
# goes unseen. The grain of the question stays below these steps.
MOST_FAINT, FAINT = 0.005, 24
MOST_DEEP = 32      # layers of such surfaces that are drawn one by one for the shade
MOST_HELD = 2 ** 25     # numbers in each of the two lists of mixed_pixels, 134 MB: 2 for each pixel of a map of 4096
MOST_RING = 2 ** 18     # pixels of a margin that are looked at together: with its neighbours each takes up to 1 KB
SAME = 1e-5         # of the model's size: rounding may put surfaces of the very same place this far apart
MOST_PICTURE = 8192 * 8192      # pixels of a picture in the model: memory follows their number, not the longer side
# The kinds of picture that are opened, besides PNG, which _measure reads itself. Pillow tells the size of these without
# decoding them, and Blender opens no more than that. Any other kind is refused, also a sound one: an AVIF, DDS or JPEG
# 2000 can say less than Blender then opens, and Pillow does not read an HDR or EXR.
MEASURED = ("JPEG", "WEBP", "BMP", "PSD", "SGI", "TGA", "TIFF")
SLIGHT = 0.0005     # of the surface: a smaller share reads as 0.0%, and is not worth a warning
MARK = -1.0         # no colour and no value is below zero, so what still holds it was not drawn


def covers(flat, size, inset=0.0):
    """How many triangles lie over each pixel's middle, rows from the top. Inset draws their sides in, in pixels."""
    times = np.zeros((size, size), np.int32)
    for _, x, y in _cover(_draw_in(flat * size, inset) - 0.5):
        np.add.at(times, (size - 1 - y, x), 1)
    return times


def _cover(spots):
    """What unwrap._cover gives, in another order: it goes along the shorter side of each triangle.

    That one takes time for each row that a triangle crosses, and thin upright strips cross thousands of them without
    a single pixel in most. So what is higher than wide is laid on its side."""
    high = np.ptp(spots[:, :, 1], 1) > np.ptp(spots[:, :, 0], 1)
    for chosen, turn in ((np.flatnonzero(~high), 1), (np.flatnonzero(high), -1)):
        # at most about a million pixels at a time: the lists of all pixels of a large triangle would take gigabytes
        for number, *places in unwrap._cover(spots[chosen][:, :, ::turn], 1_000_000):
            yield chosen[number], *places[::turn]


def _draw_in(spots, inset):
    """The triangles with each side moved inwards by inset. One that is too small for that becomes a point."""
    if not inset:
        return spots
    # towards the middle of the circle inside, which is equally far from all three sides
    sides = np.linalg.norm(np.roll(spots, -1, 1) - np.roll(spots, -2, 1), axis=2)
    around = np.maximum(sides.sum(1), 1e-300)
    middle = (spots * sides[:, :, None]).sum(1) / around[:, None]
    radius = 2 * unwrap._areas(spots) / around
    share = np.maximum(1 - inset / np.maximum(radius, 1e-300), 0)
    return middle[:, None] + (spots - middle[:, None]) * share[:, None, None]


def around(flat, size, far, least=1):
    """For each pixel the least number of triangles that lie over the four points around its middle, rows from the top.

    far is the distance of the points, in pixels. Where no pixel can have least triangles any more, it stops: the
    numbers may then be too high, but all of them are below least."""
    times = np.full((size, size), len(flat), np.int32)
    for way in AROUND:
        np.minimum(times, covers(flat + far * way / size, size), out=times)
        if times.max() < least:
            break
    return times


def meets(flat, size, looks):
    """Whether any of these passes finds a surface to draw."""
    # What meets a part of the surface meets the whole. So the largest triangle and those beside it in the file are
    # asked first, and that is nearly always all.
    first = max(int(unwrap._areas(flat).argmax()) - 500, 0)
    return any(around(spots + np.divide(look.move, size), size, NEAR).any()
               for spots in (flat[first:first + 1000], flat) for look in looks)


def own_layout(model, shape, size, keep=False, side=4, stays=({}, {})):
    """The file's own places for the corners, from the bottom left, and how many pixels more than one surface uses.

    None and the reason when the layout does not serve: where surfaces that look different share a pixel, one has no
    room, or none is met by the passes, side in each direction. That has no tolerance: a small share of a model can be
    its eye or its lettering. With keep, only a layout that nothing can be drawn on is turned down. stays is what the
    function of that name returned: what keeps its old picture is not in the maps, so it looks different there."""
    places = [model.spots(part, {}) for part in model.parts]
    if any(spots is None for spots in places):
        return None, "a part of this model has no layout to keep" if keep else "a part has no layout"
    flat = np.concatenate([spots[part.corners] for spots, part in zip(places, model.parts)])[shape.whole]
    outside = int((~((flat >= 0) & (flat <= 1)).all(2)).sum())          # a corner that is not a number is outside too
    if outside:
        kinds = [model.json["accessors"][part.primitive["attributes"]["TEXCOORD_0"]] for part in model.parts]
        # those that are meant as shares of 1 cannot be above it
        if any(glb.KINDS[kind["componentType"]] != "<f4" and spots.max() > 1 for spots, kind in zip(places, kinds)):
            return None, ("the places in the layout are packed as whole numbers, which only the transform of each "
                          "picture unpacks")
        why = _count(outside, "corner lies", "corners lie") + " outside the picture"
        return None, why + ", where nothing can be drawn" * keep
    flat = flat * (1, -1) + (0, 1)          # glTF counts from the top
    # Counting looks at each pixel of each triangle, which takes hours when every wall of a large model uses the whole
    # picture. The areas say beforehand how much that is, so the pixels are bounded here. At 4096 pixels, 16 layers take
    # 2.5 seconds as 32 triangles and 4.2 as a million. A triangle that is a line in space takes part, since its place
    # in the layout is looked at like any other.
    # _cover also pays for each row or column of pixels along the shorter side of a triangle, so long thin surfaces that
    # lie at a slant are dear: 100,000 such strips take 41 seconds at 4096 pixels, and half a second when they stand
    # upright. No layout is turned down for that, since a new one can have the same: it is the shape of the model.
    # All these are for one count. A bake makes 6 to 12, and up to 22 where surfaces share a place, besides the small
    # ones at 256 pixels. 16 more come where crossed looks for borders. Those of meets and crossed mostly go through few
    # of the triangles.
    if unwrap._areas(flat).sum() > MOST_LAYERS:
        return None, f"the surfaces of the layout add up to more than {MOST_LAYERS} times the picture"
    if not keep:
        bare = int((_has_surface(model, shape) & (unwrap._areas(flat * size) <= 1e-9)).sum())   # the limit of _cover
        if bare:
            return None, _count(bare, "surface has", "surfaces have") + " no room in the layout"
        drawn, spots = without_lines(model, shape, flat)
        if not meets(spots, size, picture_looks(side)):
            return None, "the layout is smaller than a pixel at this size"
    shared = _shared(flat, size)
    if not keep and shared.any():
        # with a line in the layout, which nobody draws, less is shared
        mixed = mixed_pixels(model, drawn, spots, size, stays, shared if len(spots) == len(flat) else None)
        if mixed:
            return None, _count(mixed, "pixel is", "pixels are") + " used by surfaces that look different there"
    return flat, int(shared.sum())


def _shared(flat, size):
    """Which pixels more than one surface uses. Two that only touch in a pixel do not share it, see BESIDE."""
    return around(flat, size, BESIDE, 2) > 1


def shared_pixels(flat, size):
    """How many pixels more than one surface uses."""
    return int(_shared(flat, size).sum())


def _seen(model, stays=({}, {})):
    """What the maps read at the corners of all triangles of the file: twenty numbers for each corner.

    The four of the tint, the place in the pictures of colour, shine, shade, glass, glow and bumps, and the four of
    _leans. What a part does not read is the same everywhere, since it makes no difference in the maps."""
    found, bumps = [], [_bumps(model, part, stays) for part in model.parts]
    for part, (glow, _), bent, lean in zip(model.parts, _glows(model, stays), bumps, _leans(model, bumps)):
        matter, (_, _, tint) = model.matter(part), model.colour(part)
        holder, picture, _ = glb._slot(model._material(part.primitive))
        if not model.see_through(part.primitive):
            tint = np.c_[tint[:, :3], np.ones(len(tint))]
        places = [np.zeros((len(part.own), 2)) if _way(model, part, info) is None else model.spots(part, info)
                  for info in (holder.get(picture), matter.shine, matter.shade, matter.glass, glow, bent)]
        found.append(np.dstack((np.concatenate((tint, *places), 1)[part.corners], lean)))
    return np.concatenate(found)


def _leans(model, bumps):
    """For each part how the frame in which the file holds its bumps lies in that of its own first layout.

    At each corner the three shares of the old tangent in the new frame, and 1, or -1 where one of the two frames is
    mirrored and the other is not. Two surfaces at one place of the picture and of the layout still get other numbers in
    the map where this differs, as where one of them is stretched. bumps are the pictures, or None."""
    found, standing = [], None
    for part, info in zip(model.parts, bumps):
        if info is None or _as_it_lies(info):       # its numbers come back as they are, so nobody asks for the frames
            found.append(np.broadcast_to((1, 0, 0, 1), (len(part.corners), 3, 4)))
            continue
        points, told = part.points[part.corners], model.normals(part)
        told = None if told is None else told[part.corners]
        old, one = own_frames(model, part, info)
        new, two = frames(points, told, model.spots(part, {})[part.corners] * (1, -1) + (0, 1))
        # Where _arrange bakes the part. Its size makes no difference here.
        standing = standing or _standing(model)
        place, held, _ = next(iter(standing[part.mesh]), (_place(part), False, None))
        turn = np.eye(3) if held else place[:3, :3]
        facing = _one_long(_sound(points, told) @ np.linalg.inv(turn))
        old, new = (_one_long(rows @ turn.T) for rows in (old, new))
        up = _one_long(np.cross(facing, new) * two[:, :, None]) * np.sign(np.linalg.det(turn))      # as in relief
        found.append(np.dstack([(old * way).sum(2) for way in (new, up, facing)] + [one * two]))
    return found


def mixed_pixels(model, drawn, flat, size, stays=({}, {}), shared=None):
    """How many pixels lie under triangles that look different there. Lines are not in flat and do not count.

    shared is what _shared says of flat, where that is known already."""
    shared = _shared(flat, size) if shared is None else shared
    if not shared.any():
        return 0
    looks = np.repeat(_drawn_looks(model, stays), [len(part.corners) for part in model.parts])[drawn]
    seen = np.dstack((np.repeat(looks[:, None], 3, 1), _seen(model, stays)[drawn]))
    # The look, the tint, the places and how the bumps lie, here about 6 degrees: more than 1 apart is different. Places
    # may differ by what rounding does to them, a sixth of a pixel in the largest picture.
    seen /= [0.5] + [1 / 512] * 4 + [2e-5] * 12 + [0.1] * 4
    seen = seen.clip(-1e30, 1e30)       # a place beyond all reason would not fit into the numbers of low and high
    # Of these 21 numbers mostly two are left: what is the same everywhere or equal to another says nothing new.
    rows = []
    for row in np.moveaxis(seen, 2, 0):
        if np.ptp(row) > 0 and not any(np.array_equal(row, other) for other in rows):
            rows.append(row)
    left, mixed = shared[::-1].ravel(), 0       # rows from the bottom, as _cover counts them
    spots = flat * size + BESIDE * AROUND[0] - 0.5      # one of the points around the middle, for all surfaces the same
    while rows and left.any():
        # Only so many numbers at a time as fit, since all 21 of a whole map would take gigabytes.
        most = max(MOST_HELD // int(left.sum()), 1)
        apart = _apart(rows[:most], spots, left, size)
        mixed += int(apart.sum())
        left, rows = left & ~apart, rows[most:]         # what is mixed already needs no second look
    return mixed


def _apart(rows, spots, chosen, size):
    """Which of the chosen pixels lie under triangles that are more than 1 apart in one of these numbers.

    Each row has three numbers for every triangle, one for a corner. Both lists of pixels are flat and start at the
    bottom."""
    where = np.cumsum(chosen, dtype=np.int32)
    low = np.full((len(rows), where[-1]), np.inf, np.float32)
    where[~chosen] = 0
    where -= 1              # the place of each chosen pixel in low and high, and -1 for the others
    high = -low
    a, b, c = spots.transpose(1, 0, 2)
    for number, x, y in _cover(spots):
        pixel = where[y * size + x]
        number, x, y, pixel = (values[pixel >= 0] for values in (number, x, y, pixel))
        # how near the point is to each corner, as shares of 1
        one, two, way = b[number] - a[number], c[number] - a[number], np.c_[x, y] - a[number]
        room = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
        second = (way[:, 0] * two[:, 1] - way[:, 1] * two[:, 0]) / room
        third = (one[:, 0] * way[:, 1] - one[:, 1] * way[:, 0]) / room
        for row, least, most in zip(rows, low, high):
            values = row[number, 0] * (1 - second - third) + row[number, 1] * second + row[number, 2] * third
            np.minimum.at(least, pixel, values.astype(np.float32))
            np.maximum.at(most, pixel, values.astype(np.float32))
    high -= low
    apart = np.zeros(len(where), bool)
    apart[chosen] = (high > 1).any(0)
    return apart


def _drawn_looks(model, stays=({}, {})):
    """A number for each part, the same for all whose materials give the same maps.

    Only what dress and matter read counts, with what the format says where a material is silent. A material also holds
    notes, which stay as they are for each part, and the strength of its glow, which is not in the map."""
    numbers, found = {}, []
    for part, (glow, light) in zip(model.parts, _glows(model, stays)):
        material, matter = model._material(part.primitive), model.matter(part)
        holder, picture, factor = glb._slot(material)
        colour, shade = holder.get(factor, [1, 1, 1, 1]), _way(model, part, matter.shade)
        bumps = _bumps(model, part, stays)
        look = [colour[:3], _way(model, part, holder.get(picture)),
                model.see_through(part.primitive) and [colour[3:], matter.cutoff],      # opacity counts nowhere else
                matter.glossy, matter.rough, matter.metal, _way(model, part, matter.shine),
                shade and [shade, matter.strength],
                matter.passes and [matter.passes, _way(model, part, matter.glass)],
                light, _way(model, part, glow),
                bumps and [_way(model, part, bumps), matter.height]]
        same = json.dumps(json.loads(json.dumps(look), parse_int=float))        # 1 is 1.0
        found.append(numbers.setdefault(same, len(numbers)))
    return found


def _glows(model, stays=({}, {})):
    """For each part the picture of its glow or None, and the light that this is multiplied by.

    A picture that the part cannot show, or that no light shines through, counts as not there. So does one whose places
    cannot be read, since nothing may be refused for it. stays is what the function of that name returned: a glow that
    keeps its old picture is black in the map."""
    parts, found = {part.primitive.get("material"): part for part in model.parts}, []
    lights = {number: (0, 0, 0) if number in stays[1] else model.lamp(part)[0]
              for number, part in parts.items()}        # thousands of parts can share one
    for part in model.parts:
        light, info = lights[part.primitive.get("material")], model.matter(part).glow
        found.append((info if any(light) and _shows(model, part, info) else None, light))
    return found


def _bumps(model, part, stays=({}, {})):
    """The picture of the bumps that the map shows on this part, or None.

    One that the part has no places for counts as not there. So does one whose places cannot be read, and one that
    stays in the file as it is. stays is what the function of that name returned."""
    info = model.matter(part).bumps
    return info if part.primitive.get("material") not in stays[0] and _shows(model, part, info) else None


def _way(model, part, info):
    """Which picture info names and how it goes on past its edges, or None when the part has no layout for it: then it
    is not read. Where the part lies in it is up to _seen."""
    if not info or info.get("index") is None or f"TEXCOORD_{glb._layer(info)}" not in part.primitive["attributes"]:
        return None
    texture = model.json["textures"][info["index"]]
    source, number = glb._source(texture), texture.get("sampler")
    files = [image.get("uri", image.get("bufferView")) for image in model.json.get("images", [])]
    sampler = {} if number is None else model.json["samplers"][number]
    return [None if source is None else files.index(files[source]), sampler.get("wrapS", 10497),
            sampler.get("wrapT", 10497), sampler.get("magFilter") == 9728]


def detail(model, drawn, flat, pictures, stays):
    """For each picture that a part shows in the maps, how many of its pixels the part shows, and its share of the maps.

    From sizes only: pictures is what check_pictures returned, and stays what the function of that name did. A pixel
    that is shown twice counts twice. A part that shows more than a number can hold is left out."""
    areas = np.zeros(len(drawn))
    areas[drawn] = unwrap._areas(flat)
    ends, found = np.cumsum([len(part.corners) for part in model.parts])[:-1], []
    rows = list(zip(model.parts, np.split(drawn, ends), np.split(areas, ends)))
    for way in ("colour", "values", "bumps", "glow"):
        for (part, own, room), infos in zip(rows, _shown(model, way, stays)):
            for info in infos:
                if _way(model, part, info) is None:
                    continue
                size, ways = pictures[info["index"]]
                spots = model.spots(part, info)
                spots = np.where(np.equal(ways, 33071), np.clip(spots, 0, 1), spots)    # past its edge it only goes on
                held = unwrap._areas(spots[part.corners[own]] * size).sum()
                if np.isfinite(held):
                    found.append((float(held), float(room[own].sum())))
    return found


def _more_than_lines(model, shape):
    """Which of the triangles that shape has kept are more than a line."""
    points, across = standing(model, shape)
    height, longest = _heights(points / across)
    return (height > THIN) | _stout(height, longest)        # one stray piece makes all others small


def _heights(points):
    """How high each triangle stands on its longest side, and how long that side is."""
    longest = np.linalg.norm(points - np.roll(points, 1, 1), axis=2).max(1)
    a, b, c = points.transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.maximum(longest, 1e-300), longest


def _stout(height, longest):
    """Which triangles are too high for their length to be a line that rounding has bent."""
    return height > SLIVER * longest


def _has_surface(model, shape):
    """Which triangles are more than a line that the rounding of the points in the file has bent."""
    # Rounding was seen to make a flat triangle 0.9 steps high at most, so a long one below two steps is no surface that
    # the file can hold. A short one is: the faces of a small box can be a single step wide.
    steps = _steps(model, shape) / standing(model, shape)[1]
    height, longest = _heights(shape.points[shape.corners])         # with the points that Shape joined into one
    return (height > THIN) & ((height > 2 * steps) | _stout(height, longest))


def _is_drawn(model, shape):
    """Which of the triangles that shape has kept go into the maps: all but those that are only a line.

    Not as _has_surface has it, which is about the room that a triangle needs: it passes over the strips of a sheet."""
    # The size of the model alone is no measure: a small first copy, or a large scene, makes a real strip look like a
    # line. So one that is higher than rounding can bend a line is drawn as well.
    return _more_than_lines(model, shape) | (_heights(standing(model, shape)[0])[0] > 2 * _steps(model, shape))


def _steps(model, shape):
    """The step of the file for each triangle that shape has kept, where it stands, in the units of the file."""
    steps = [np.linalg.norm(abs(_place(part)[:3, :3]) @ _step(model, part)) for part in model.parts]
    return np.repeat(steps, [len(part.corners) for part in model.parts])[shape.whole]


def _step(model, part):
    """How far apart two numbers are that the file can hold for the points of this part, along each axis."""
    stored = model.json["accessors"][part.primitive["attributes"]["POSITION"]]
    kind = np.dtype(glb.KINDS[stored["componentType"]])
    if kind.kind == "f":        # the steps grow with the distance from the origin
        return np.spacing(abs(part.points).max(0).astype(np.float32))
    return np.full(3, 1 / np.iinfo(kind).max if stored.get("normalized") else 1.0)


def _place(part):
    """Where the part stands, as Shape has it: one that is pressed flat or to a point is taken as it is stored."""
    return part.place if abs(np.linalg.det(part.place[:3, :3])) > 0 else np.eye(4)


def standing(model, shape):
    """The corners of the triangles that shape has kept, in its order, where they stand, and the model's longest side.

    Both are in the units of the file."""
    points = [(part.points @ _place(part)[:3, :3].T + _place(part)[:3, 3])[part.corners] for part in model.parts]
    points = np.concatenate(points)[shape.whole]
    return points, max(np.ptp(points, (0, 1)).max(), 1e-300)


def _count(number, one, many):
    return f"{number} {one if number == 1 else many}"


def _pictures(model, part, way="colour"):
    """What the material says about the pictures that this way out reads."""
    holder, picture, _ = glb._slot(model._material(part.primitive))
    matter = model.matter(part)
    return [info for info in ((matter.shine, matter.shade) if way == "values" else (holder.get(picture),)) if info]


def _shown(model, way, stays):
    """For each part a list of the pictures that this way out shows on it. It can hold None for the bumps and the glow.

    stays is what the function of that name returned: a picture that stays in the file is not in the maps."""
    return ([[info] for info, _ in _glows(model, stays)] if way == "glow" else
            [[_bumps(model, part, stays)] for part in model.parts] if way == "bumps" else
            [_pictures(model, part, way) for part in model.parts])


def tiny(model, shape, drawn, flat, size):
    """How many pieces have no pixel that the bake has to draw, and their share of the surface.

    Only the triangles that without_lines has left in drawn count: no size gives a line a pixel."""
    real = drawn[shape.whole]
    label, flat = shape.pieces(flat)[0][real], flat[real]
    seen = np.zeros(label.max() + 1, bool)
    # the second place is that of meets, for a surface in even cells, where all middles lie on a side
    for spots in (_draw_in(flat * size, INSET), flat * size + NEAR * AROUND[0]):
        for number, _, _ in _cover(spots - 0.5):
            seen[label[number]] = True
    points, across = standing(model, shape)
    height, longest = _heights(points[real] / across)
    areas, missed = height * longest, ~seen[label]
    return len(np.unique(label[missed])), round(float(areas[missed].sum() / areas.sum()), 4)


def without_lines(model, shape, flat):
    """The triangles that are drawn, as shape.whole has them for all triangles of the file, and their places in flat.

    A line cannot be seen, but Blender would draw it black in every map where it has room in the layout, and a pixel
    wider than it is: a dark seam in the middle of a piece. A pixel that nobody draws takes over its neighbours."""
    real, drawn = _is_drawn(model, shape), shape.whole.copy()
    drawn[drawn] = real
    return drawn, flat[real]


def stage(model, drawn, flat):
    """The model as one object for the bake, and around it the other copies of its meshes, which only shade it.

    Each triangle has three points of its own. Returns the object; order, which says for each triangle of flat which of
    its corners comes first, second and third; each Blender mesh with the triangles that it holds; and for each mesh of
    the file its triangles and the 3 by 3 that turns and stretches them to where they are baked."""
    local = np.concatenate([part.points[part.corners] for part in model.parts])[drawn]
    told = [model.normals(part) for part in model.parts]
    told = np.concatenate([np.zeros((len(part.corners), 3, 3)) if rows is None else rows[part.corners]
                           for part, rows in zip(model.parts, told)])[drawn]
    points, order = np.empty_like(local), np.tile(np.arange(3), (len(local), 1))
    copies, turns = [], []
    for own, place, others in _arrange(model, drawn, local):
        turns.append((own, place[:3, :3]))
        points[own] = local[own] @ place[:3, :3].T + place[:3, 3]
        told[own] = told[own] @ np.linalg.inv(place[:3, :3])        # a stretched surface faces another way than a point
        if np.linalg.det(place[:3, :3]) < 0:        # a mirrored triangle would face inwards
            order[own] = order[own][:, ::-1]
        if others:
            copies.append((own, others))
    points, told = (np.take_along_axis(rows, order[:, :, None], 1) for rows in (points, told))
    mesh = _loose("bake", points)
    mesh.uv_layers.new(name=unwrap.LAYOUT)
    # As a list of its own, since Blender's call for normals rounds them and is much slower.
    unwrap._write(mesh.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER").data, "vector", _facing(points, told))
    mesh.update()
    thing = bpy.data.objects.new("bake", mesh)
    lay(thing, flat, order)
    bpy.context.scene.collection.objects.link(thing)
    meshes = [(mesh, slice(None))]
    for own, others in copies:
        # From the points in the file: those of the first copy have lost their small steps when it is a tiny one.
        fit = _unit(local[own].min((0, 1)), local[own].max((0, 1)))
        rows = np.take_along_axis(local[own] @ fit[:3, :3].T + fit[:3, 3], order[own][:, :, None], 1)
        meshes.append((_loose("copy", rows), own))
        for place in others:
            other = bpy.data.objects.new("copy", meshes[-1][0])
            other.parent = thing            # which stands at the origin. Without a parent Blender drops a slant
            other.matrix_parent_inverse = Matrix(place @ np.linalg.inv(fit))
            bpy.context.scene.collection.objects.link(other)
    return thing, order, meshes, turns


def lay(thing, flat, order):
    """Write the places of the corners, flat, into the layout of the object that stage made with this order."""
    unwrap._write(thing.data.uv_layers[unwrap.LAYOUT].uv, "vector", np.take_along_axis(flat, order[:, :, None], 1))


def _arrange(model, drawn, local):
    """Where everything stands for the occlusion: for each mesh its triangles, the place of the copy that is baked, and
    the places of the copies that only shade.

    What the file shows together is one unit in size. That can differ from the size that standing gives, which knows
    only the first copy of each mesh and also counts what bones hold or another scene shows. A mesh that bones hold or
    that is not shown stands alone, one unit in size as well. Parts that go with different nodes that move stand
    apart too, at the same scale. A mesh in more than one such group is baked in that of its first copy."""
    standing, first = _standing(model), {part.mesh: _place(part) for part in model.parts}
    owner = np.repeat([part.mesh for part in model.parts], [len(part.corners) for part in model.parts])[drawn]
    numbers, starts = np.unique(owner, return_index=True)           # the triangles of a mesh follow each other
    meshes, boxes = [], []
    for number, start, end in zip(numbers, starts, [*starts[1:], len(owner)]):
        copies = standing[number]
        places = [(place, group) for place, held, group in copies if not held]
        # triangles, stored place, places of its copies, whether it is baked at the first of them, whether it is shown
        meshes.append((slice(start, end), first[number], places, bool(copies) and not copies[0][1], bool(copies)))
        for place, _ in places:
            stood = local[start:end] @ place[:3, :3].T + place[:3, 3]
            boxes.append((stood.min((0, 1)), stood.max((0, 1))))
    groups = list(dict.fromkeys(group for _, _, places, _, _ in meshes for _, group in places))
    whole = (np.min([low for low, _ in boxes], 0), np.max([high for _, high in boxes], 0)) if groups else ()
    alone = max(len(groups), 1)         # the first spot of the grid stays free also when nothing is shown together
    side = int(np.ceil((len(meshes) + alone) ** (1 / 3)))
    spots = 3.0 * np.argwhere(np.ones((side,) * 3))         # further apart than any reach
    wholes = {group: _unit(*whole, spot) for group, spot in zip(groups, spots)}
    for own, place, places, free, seen in meshes:
        places = [wholes[group] @ other for other, group in places]
        if free:
            yield own, places[0], places[1:]
            continue
        place = np.eye(4) if seen else place        # bones do not mind where the node stands
        stood = local[own] @ place[:3, :3].T + place[:3, 3]
        yield own, _unit(stood.min((0, 1)), stood.max((0, 1)), spots[alone]) @ place, places
        alone += 1


def _standing(model):
    """For each mesh with triangles its copies that the file shows: the place, whether bones hold it, and its group."""
    shown, groups = model.stands(shown=True), model.groups()
    # Pressed flat or to a point is no place, as in Shape: such a copy shows nothing, so it shades nothing either.
    return {part.mesh: [(place, held, groups[node]) for place, held, node in shown.get(part.mesh, [])
                        if held or abs(np.linalg.det(place[:3, :3])) > 0] for part in model.parts}


def moving_groups(model):
    """In how many groups the shown copies stand that no bones hold, and the numbers of the meshes in more than one."""
    groups = {number: {group for _, held, group in copies if not held} for number, copies in _standing(model).items()}
    return len(set().union(*groups.values())), {number for number, own in groups.items() if len(own) > 1}


def _unit(low, high, spot=0.0):
    """The move that makes this box one unit long and lets it begin at the spot."""
    move = np.eye(4) / ((high - low).max() or 1)
    move[:3, 3], move[3, 3] = spot - low * move[0, 0], 1
    return move


def _facing(points, told):
    """The direction at each corner: what the file has told, or that of the triangle where this cannot be used."""
    a, b, c = points.transpose(1, 0, 2)
    flat, told = _one_long(np.cross(b - a, c - a))[:, None], _one_long(told)
    # The rays start along this direction. One that points to the back would find the inside of the model.
    return np.where((told * flat).sum(2, keepdims=True) > 0, told, flat)


def _one_long(rows):
    """The directions with the length one. Those without a length stay as they are."""
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-300)


def _sound(points, told):
    """The normals of the file, and that of the triangle where there is none or a broken one."""
    a, b, c = points.transpose(1, 0, 2)
    flat = _one_long(np.cross(b - a, c - a))[:, None]
    # Not as _facing has it: a viewer also takes a normal that points to the back as it is.
    told = np.zeros_like(points) if told is None else np.where(np.isfinite(told).all(2, keepdims=True), told, 0)
    return np.where(told.any(2, keepdims=True), told, flat)


def _across(rows, facing):
    """These directions laid square to the normals, one long, or nothing where only rounding is left of them."""
    rows = _one_long(rows)
    rows = rows - facing * (facing * rows).sum(2, keepdims=True)
    return _one_long(np.where(np.linalg.norm(rows, axis=2, keepdims=True) > 1e-6, rows, 0))


def frames(points, told, places):
    """The frames that a normal map is stored in, as the standard MikkTSpace has them.

    For each corner its tangent, which is the direction in which the layout goes to the right, one long and at a right
    angle to the normal, and 1, or -1 where the layout is mirrored. points are the corners of the triangles, told their
    normals in the file, or None, and places those in the layout, counted from the bottom left."""
    # Not made by Blender: above 10,000 triangles the last digits of its tangents differ from run to run.
    a, b, c = points.transpose(1, 0, 2)
    told = _sound(points, told)
    facing = _one_long(told)
    even = places / (np.abs(places).max() or 1)         # or the product of two could be too large for a number
    one, two = even[:, 1] - even[:, 0], even[:, 2] - even[:, 0]
    room = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    # A layout that is turned rounds a triangle on one line to a little room, which is none.
    room = np.where(np.abs(room) > 1e-13 * (np.abs(one) + np.abs(two)).sum(1), room, 0)
    right = ((b - a) * two[:, 1:] - (c - a) * one[:, 1:]) * np.sign(room)[:, None]      # nothing without room
    ahead, behind = (_across(np.roll(points, step, 1) - points, facing) for step in (-1, 1))
    angles = np.arccos(np.clip((ahead * behind).sum(2), -1, 1))         # each corner counts by its angle
    shares = _across(right[:, None], facing) * angles[:, :, None]
    # Corners share a tangent if they have the same point, normal and place, and if their triangles meet in a side and
    # lie the same way round in the layout. Such a side runs from one spot to another here, and back there. Normals are
    # compared as they are stored, as other programs do. The last digits do not count: to turn a layout, or to work out
    # the direction of a flat triangle, can round the very same thing in two ways.
    rows = np.concatenate((points, told, even.round(7)), 2).reshape(-1, 8).astype(np.float32)
    spots = np.unique(rows, axis=0, return_inverse=True)[1].reshape(-1, 3)
    pressed = (points == np.roll(points, 1, 1)).all(2).any(1)       # to a line, as at a pole: it joins nothing
    total, signs = np.zeros_like(facing), np.repeat(np.where(room < 0, -1, 1)[:, None], 3, 1)
    for way in (-1, 1):
        own = np.nonzero((room * way >= 0) & ~pressed)[0]           # without room a triangle lies either way round
        start, end = spots[own].ravel(), np.roll(spots[own], -1, 1).ravel()
        out, back = start * spots.size + end, end * spots.size + start
        # Both ends of a side join a number that stands for it, if it also runs back in another triangle. So all that
        # meet there are joined, however many they are and whichever comes first.
        corners = np.arange(start.size)
        ends = np.r_[corners, np.roll(corners.reshape(-1, 3), -1, 1).ravel()]
        side = np.unique(np.r_[out, back], return_inverse=True)[1] + start.size
        label = unwrap._groups(3 * start.size, np.c_[ends, side][np.tile(np.isin(out, back), 2)])[:start.size]
        sums = np.stack([np.bincount(label, part) for part in shares[own].reshape(-1, 3).T], 1)[label].reshape(-1, 3, 3)
        found = sums.any(2)
        total[own] = np.where(found[:, :, None], sums, total[own])
        signs[own] = np.where(found, way, signs[own])
        # A pressed one takes what the others at its corners have, best from those that lie the same way round.
        beside = np.stack([np.bincount(start, part, spots.size) for part in sums.reshape(-1, 3).T], 1)[spots]
        fits = pressed[:, None] & beside.any(2) & ((room * way >= 0)[:, None] | ~total.any(2))
        total, signs = np.where(fits[:, :, None], beside, total), np.where(fits, way, signs)
    tangents = _across(total, facing)
    # Where nothing is left, as without room in the layout, any direction across the normal will do.
    other = _across(np.eye(3)[np.abs(facing).argmin(2)], facing)
    return np.where(tangents.any(2, keepdims=True), tangents, other), signs


def own_frames(model, part, info):
    """The frames, as frames has them, in which the bumps of the picture that info names are stored on this part.

    The tangents of the file count as they are, also when they stand at no right angle to the normal, since viewers read
    them so. Only where they are missing or broken are they made from the layout of the picture."""
    told = model.normals(part)
    stored = model.tangents(part)
    stored = (np.zeros((len(part.own), 4)) if stored is None else stored)[part.corners]
    sound = (np.isfinite(stored).all(2) & stored[:, :, :3].any(2)).all(1)
    stored[~sound] = 0
    tangents, signs = _one_long(stored[:, :, :3]), np.where(stored[:, :, 3] < 0, -1, 1)
    if not sound.all():
        made = frames(part.points[part.corners], None if told is None else told[part.corners],
                      model.spots(part, info)[part.corners] * (1, -1) + (0, 1))         # glTF counts from the top
        tangents[~sound], signs[~sound] = (rows[~sound] for rows in made)
    return tangents, signs


def poses(model):
    """The numbers of the meshes of which a copy is mirrored, and of those of which one is stretched otherwise than the
    first. Only shown copies count, and none that bones hold or that has no volume."""
    mirrored, stretched = set(), set()
    for number, copies in model.stands(shown=True).items():
        places = [copy[0][:3, :3] for copy in copies if not copy[1]]
        # Rounding can leave a little volume to one that is pressed flat, so the size of its three columns counts.
        places = [place for place in places
                  if abs(np.linalg.det(place)) > 1e-9 * np.prod(np.linalg.norm(place, axis=0))]
        # three.js makes the third direction of a frame from the turned normal and tangent, and leaves out that a
        # mirror turns their cross product round: the green of a normal map then points the wrong way.
        if any(np.linalg.det(place) < 0 for place in places):
            mirrored.add(number)
        shapes = [place.T @ place / np.trace(place.T @ place) for place in places]      # without turn, mirror and size
        if any(np.abs(shape - shapes[0]).max() > 1e-3 for shape in shapes):
            stretched.add(number)
    return mirrored, stretched


def relief(thing, order, model, drawn, places, turns, kept, stays, every=False):
    """Give the object of stage what the way out "bumps" reads at its corners: the frames in which the file holds its
    bumps, those in which the map will hold them, and how strong the bumps are.

    places are those that go into the file for each part, and kept says that they are its own first layout. turns is
    what stage returned, stays what the function of that name returned. Returns for each part what the writer does with
    its tangents: new rows (n, 3, 4) for the corners of its triangles, None to leave them as they are, or False to take
    them out.

    every says that parts without bumps get the map as well, as where materials become one. It is flat there, but a
    viewer still asks for tangents, and only parts with the same lists can be joined. So they get some if a part with
    bumps has any, new ones or those of the file."""
    tangents, mirrored = [None] * len(model.parts), poses(model)[0]
    flat, needed = [], False
    counts = [len(part.corners) for part in model.parts]
    # at each corner the normal, for each of the two frames its tangent and sign, and the strength in three directions
    corners = np.zeros((sum(counts), 3, 14))
    for n, (part, spots, rows) in enumerate(zip(model.parts, places, np.split(corners, np.cumsum(counts)[:-1]))):
        info = _bumps(model, part, stays)
        if info is None and (not every or part.primitive.get("material") in stays[0]):
            continue
        points, told = part.points[part.corners], model.normals(part)
        told = None if told is None else told[part.corners]
        old = new = None if info is None else own_frames(model, part, info)
        # Where the picture lies on the layout of the maps already, the map takes over the frames of the file, whatever
        # they are. So its numbers come back as they were.
        if info is None or told is None or not (kept and _as_it_lies(info)):
            new = frames(points, told, spots * (1, -1) + (0, 1))        # glTF counts from the top
            # The format allows no tangents without normals. Beside a mirrored copy a viewer has to make them itself,
            # see poses.
            tangents[n] = False if told is None or part.mesh in mirrored else np.dstack(new)
        if info is None:
            flat.append(n)
            continue
        needed |= "TANGENT" in part.primitive["attributes"] if tangents[n] is None else tangents[n] is not False
        # A stronger one looks the same, and its square would be too large for a number of the shader.
        height = np.clip(model.matter(part).height, -1e6, 1e6)
        rows[:] = np.dstack((_sound(points, told), *old, *new, np.broadcast_to((height, height, 1), points.shape)))
    if not needed:      # a viewer makes the directions of these bumps itself, and flat ones look the same with any
        for n in flat:
            tangents[n] = False
    if not corners.any():
        return tangents         # no bumps are drawn at all
    facing, *both, scale = np.split(corners[drawn], (3, 7, 11), 2)
    for own, turn in turns:
        facing[own] = facing[own] @ np.linalg.inv(turn)
        for frame in both:
            frame[own, :, :3] = frame[own, :, :3] @ turn.T
            if np.linalg.det(turn) < 0:         # a mirror turns round the cross product of the other two
                frame[own, :, 3] *= -1
    facing = _one_long(facing)
    given = {"bump scale": scale, "facing": facing}
    for name, frame in zip(("old", "new"), both):
        right = _one_long(frame[:, :, :3])
        given |= {f"{name} right": right, f"{name} up": _one_long(np.cross(facing, right) * frame[:, :, 3:])}
    for name, rows in given.items():
        rows = np.take_along_axis(rows, order[:, :, None], 1)
        unwrap._write(thing.data.attributes.new(name, "FLOAT_VECTOR", "CORNER").data, "vector", rows)
    return tangents


def _as_it_lies(info):
    """Whether a picture is read from the first layout as that is. A transform that moves nothing counts as none."""
    turn = info.get("extensions", {}).get("KHR_texture_transform", {})
    moves = turn.get("offset", [0, 0]), turn.get("rotation", 0), turn.get("scale", [1, 1])
    return not glb._layer(info) and moves == ([0, 0], 0, [1, 1])


def _loose(name, points):
    """A Blender mesh of triangles that share no points."""
    mesh, count = bpy.data.meshes.new(name), 3 * len(points)
    mesh.vertices.add(count)
    unwrap._write(mesh.vertices, "co", points)
    mesh.loops.add(count)
    mesh.loops.foreach_set("vertex_index", np.arange(count, dtype=np.int32))
    mesh.polygons.add(count // 3)
    mesh.polygons.foreach_set("loop_start", np.arange(0, count, 3, np.int32))
    mesh.update(calc_edges=True)
    return mesh


# What reading a damaged file can raise. Unreadable is a ValueError, and a number can be too large for an array.
DAMAGE = (ArithmeticError, AttributeError, LookupError, TypeError, ValueError)


def check_pictures(model):
    """Refuse a picture with too many pixels before dress opens it. Only the pictures that dress opens count.

    Returns for each its size and how it goes on past its edges. Bumps and glow can also stay as they are, so a picture
    that only they use refuses nothing: when it cannot be opened here, its number stands for None."""
    seen = {None: (None, None)}         # what a null stands for is up to dress
    for part in model.parts:
        matter, (holder, colour, _) = model.matter(part), glb._slot(model._material(part.primitive))
        for info in (holder.get(colour), matter.shine, matter.shade, matter.glass):
            if info is None or f"TEXCOORD_{glb._layer(info)}" not in part.primitive["attributes"]:
                continue        # without its layout a picture is not opened
            if info.get("index") not in seen:
                seen[info["index"]] = _check_picture(model, info["index"])
    # In a round of their own: else a bad picture of bumps would be let through where a later part has it as its colour.
    for part in model.parts:
        matter = model.matter(part)
        for info in (matter.bumps, matter.glow):
            if info is None or info["index"] in seen or not _shows(model, part, info):
                continue
            try:
                seen[info["index"]] = _check_picture(model, info["index"])
                _open_once(model.picture(info["index"])[0])
            except DAMAGE:
                seen[info["index"]] = None
    return seen


def _shows(model, part, info):
    """Whether the part has places in this picture of bumps or glow, or None when they cannot be read.

    Blender counts the pixels from the edge of the picture in 32 bits, which ends at this place for one of 8192 pixels.
    Beyond it gives numbers that are not in the picture."""
    try:
        spots = model.spots(part, info)
    except DAMAGE:
        return None
    return spots is not None and (bool(np.abs(spots).max() < 2 ** 31 / 8192) or None)


def _open_once(content):
    """Open a picture and forget it again. Its size was read from the first bytes, and the rest can still be damaged."""
    before = set(bpy.data.images)
    with tempfile.TemporaryDirectory() as work:
        try:
            unwrap._load(content, work)
        finally:
            for image in set(bpy.data.images) - before:
                bpy.data.images.remove(image)


def _check_picture(model, number):
    (content, ways, _), source = model.picture(number), glb._source(model.json["textures"][number])
    name = one_line(model.json["images"][source].get("name")) or f"picture {source + 1}"
    return _measure(io.BytesIO(content), name), ways


def stays(model, pictures):
    """Which materials keep their old picture of the bumps, and which that of the glow: the reason by their number.

    pictures is what check_pictures returned. The number is None for the parts that name no material. A part has one
    list of directions for the bumps of all its looks, so each look counts, also when the shown one has no bumps."""
    parts, looks, bumps, glow = {}, {}, {}, {}
    for part in model.parts:
        number = part.primitive.get("material")
        choices = ((part.primitive.get("extensions") or {}).get(glb.VARIANTS) or {}).get("mappings") or []
        parts.setdefault(number, []).append(part)
        looks.setdefault(number, set()).update(choice["material"] for choice in choices)
    for number, others in looks.items():
        shown = {} if number is None else model.json["materials"][number]
        rest = [model.json["materials"][other] for other in others - {number}]
        extras = [look.get("extensions") or {} for look in (shown, *rest)]
        coats = [(extra.get("KHR_materials_clearcoat") or {}).get("clearcoatNormalTexture") for extra in extras]
        old_bumps, old_glow = (glb._named(shown.get(name)) for name in ("normalTexture", "emissiveTexture"))
        moved = model.changes(number) if old_bumps or old_glow else ()
        of_bumps = (
            (any(glb._named(coat) for coat in coats), "a clear coat of it has bumps of its own"),
            (any(extra.get("KHR_materials_anisotropy") is not None for extra in extras),
             "it is brushed metal, which follows the old directions"),
            (any(glb._named(look.get("normalTexture")) for look in rest), "another look of it has bumps"),
            (_shut(model, parts[number], old_bumps, pictures), "its bump picture cannot be read here"),
            (old_bumps and any(name.startswith("normalTexture") for name in moved),
             "a movement or a click changes its bumps"))
        of_glow = (
            (_shut(model, parts[number], old_glow, pictures), "its glow picture cannot be read here"),
            (old_glow and any(name.startswith("emissiveTexture") for name in moved),
             "a movement or a click changes the place of its glow picture"))
        for kept, reasons in ((bumps, of_bumps), (glow, of_glow)):
            kept.update([(number, reason) for holds, reason in reasons if holds][:1])       # the first one counts
    return bumps, glow


def _shut(model, parts, info, pictures):
    """Whether one of the parts of a material shows a picture that cannot be opened, or shows it at broken places.

    A part without the layout shows nothing of it, which is no reason."""
    shown = [_shows(model, part, info) for part in parts]
    return None in shown or True in shown and pictures[info["index"]] is None


def check_files():
    """The same for the pictures next to an OBJ that was just opened. All count: _check_pictures opens them all.

    It serves a caller that hands over the folder of the OBJ. The engine hands over the file alone."""
    for image in bpy.data.images:
        name = one_line(image.name) or "a picture"
        try:
            with open(bpy.path.abspath(image.filepath), "rb") as file:
                if image.source != "FILE":      # a film, by its name: it can start behind the picture measured here
                    raise _unread(name)
                _measure(file, name)
        except OSError:
            if image.source != "FILE":          # _check_pictures passes over a film
                raise glb.Unreadable(f"these pictures of the model are missing or damaged: {name}",
                                     "model.missing-files", "export it as glb with its pictures inside") from None
            continue        # a missing file is reported with all the others


def one_line(name):
    """A name from the file as the reply tells it, or "" if nothing of it can be read.

    It may hold line breaks, codes that a terminal obeys and signs that turn the text around, and have any length."""
    text = "".join(letter if letter.isprintable() else "\n" for letter in str(name or ""))
    text = " ".join(filter(None, map(str.strip, text.split("\n"))))
    return text if len(text) <= 60 else text[:60] + "..."


def _unread(name):
    return glb.Unreadable(f"the size of {name} could not be read: it is damaged or of a kind that is not opened here",
                          "picture.unreadable", "save it as PNG, JPEG or WebP")


def _measure(file, name):
    """The size of a picture. Refused are too many pixels, and a size that cannot be told without opening it.

    Only its first bytes are read, since memory is what this protects."""
    head = file.read(24)
    file.seek(0)
    if len(head) == 24 and head.startswith(b"\x89PNG") and head[12:16] == b"IHDR":
        size = struct.unpack(">II", head[16:])      # always here in a PNG, also in one that Pillow does not open
    else:
        try:
            if head[4:8] == b"ftyp":        # an AVIF or HEIC can read as a TGA too, which has no mark of its own
                raise ValueError
            with warnings.catch_warnings():         # this one would print a path of this machine before our own words
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(file, formats=MEASURED) as picture:
                    size = picture.size
        except Image.DecompressionBombError:        # Pillow has a limit of its own and does not tell the size
            size = None
        except (OSError, ValueError, RuntimeError, OverflowError):      # the last for a damaged PSD
            raise _unread(name) from None
    if size and size[0] * size[1] <= MOST_PICTURE:
        return size
    size = f"{size[0]} by {size[1]} pixels" if size else "far too many pixels"
    raise glb.Unreadable(f"{name} is too large to open safely: {size}", "picture.too-large",
                         "make this picture smaller first")


def dress(meshes, order, model, drawn, work, near, reach, stays):
    """Give the meshes of stage their materials and the numbers at their corners.

    Surfaces closer together than near do not shade each other, and those as far apart as reach no longer do, both in
    units of stage. stays is what the function of that name returned: where a glow keeps its old picture, the map is
    black, and where bumps do, it is flat. Returns whether something is see-through, and the three numbers of each way
    out that gives the same ones on every triangle: "colour", "clear", "values", "glow" or "bumps", whose numbers are a
    direction. To bake such a map would only cost time."""
    materials, images, skins, see_through = {}, {}, [], False
    # places in the pictures of colour, metal, occlusion, glass, glow and bumps
    spots = {"before": [], "shine": [], "shade": [], "glass": [], "glow": [], "bumps": []}
    numbers = {"tint": [], "clear": [], "matter": [], "light": []}
    # for each way out what every part gives at its corners, or None where a picture has a say
    given = {"colour": [], "clear": [], "values": [], "glow": [], "bumps": []}

    @functools.cache
    def opened(number, values):
        """The picture of a texture, how it goes on past its edges and whether it stays sharp.

        Many materials and textures can share an image. It is opened once as colours and once as values, since Blender
        reads the same pixels differently for the two."""
        content, ways, sharp = model.picture(number)
        source = glb._source(model.json["textures"][number]), values
        if source not in images:
            images[source] = unwrap._load(content, work)
            # Else Blender darkens the colours of a glow by its opacity. What needs the opacity reads it by itself.
            images[source].alpha_mode = "CHANNEL_PACKED"
            if values:
                images[source].colorspace_settings.name = "Non-Color"
        return images[source], ways, sharp

    def find(name, part, info, values=True):
        """The picture that info names, opened, if the part has the layout for it."""
        places = model.spots(part, info)
        spots[name].append((np.zeros((len(part.own), 2)) if places is None else places)[part.corners])
        return None if places is None else opened(info["index"], values)

    for part, (glow, light) in zip(model.parts, _glows(model, stays)):
        number, places, tint = model.colour(part)
        spots["before"].append((np.zeros((len(part.own), 2)) if places is None else places)[part.corners])
        matter = model.matter(part)
        # What lies at the cutoff is solid, so one of 0 cuts nothing away and no opacity hides a colour. But a movement
        # or a click that raises it needs the opacity.
        raised = "alphaCutoff" in model.changes(part.primitive.get("material"))
        clear = model.see_through(part.primitive) and (matter.cutoff is None or matter.cutoff > 0 or raised)
        see_through |= clear
        tint = np.maximum(tint, 0)[part.corners]            # a value below zero could look like MARK
        solid = np.ones_like(tint[:, :, 3:])
        numbers["tint"].append(np.concatenate((tint[:, :, :3], solid), 2))
        # What passes as through glass rides beside the opacity: only the shade reads it, never the colour map.
        through = solid * np.clip(matter.passes, 0, 1)
        numbers["clear"].append(np.concatenate((np.repeat(tint[:, :, 3:] if clear else solid, 3, 2), through), 2))
        # A cutoff above 1 stays as it is: it cuts away even what is not see-through at all.
        values = [*np.clip([matter.rough, matter.metal, matter.strength], 0, 1), matter.cutoff or 0]
        numbers["matter"].append(np.tile(values, (len(part.corners), 3, 1)))
        shine, shade = find("shine", part, matter.shine), find("shade", part, matter.shade)
        glass, passes = find("glass", part, matter.glass), matter.passes > 0
        given["colour"].append(tint[:, :, :3] if number is None else None)
        given["clear"].append(numbers["clear"][-1][:, :, :3] if number is None else None)
        rough, metal = 1 - values[0] if matter.glossy else values[0], values[1]
        given["values"].append(None if shine or shade else np.tile((1, rough, metal), (len(part.corners), 3, 1)))
        glow = find("glow", part, glow, False)
        numbers["light"].append(np.tile((*light, 1), (len(part.corners), 3, 1)))
        given["glow"].append(None if glow else np.tile(light, (len(part.corners), 3, 1)))
        bumps = find("bumps", part, _bumps(model, part, stays))
        given["bumps"].append(None if bumps else np.tile((0, 0, 1), (len(part.corners), 3, 1)))
        # Only what changes the nodes makes another material: thousands of plain ones would take minutes to prepare.
        kind = number, shine, shade, matter.glossy, clear, matter.cutoff is not None, passes, glass, glow, bumps
        if kind not in materials:
            material = unwrap._material(None if number is None else opened(number, False), clear, work)
            metal = _add_values(material, shine, shade, matter.glossy)
            _add_shade(material, matter.cutoff is not None, near, passes, glass, metal, reach)
            _add_glow(material, glow)
            _add_bumps(material, bumps)
            materials[kind] = len(materials), material
        skins.append(np.full(len(part.corners), materials[kind][0]))
    for name, rows in spots.items():
        rows = np.take_along_axis(np.concatenate(rows)[drawn], order[:, :, None], 1)
        rows = rows * (1, -1) + (0, 1)      # glTF counts from the top
        for mesh, own in meshes:
            unwrap._write(mesh.uv_layers.new(name=name).uv, "vector", rows[own])
    for name, rows in numbers.items():      # 8 bits would round a factor
        rows = np.take_along_axis(np.concatenate(rows)[drawn], order[:, :, None], 1)
        for mesh, own in meshes:
            unwrap._write(mesh.color_attributes.new(name, "FLOAT_COLOR", "CORNER").data, "color", rows[own])
    skins = np.concatenate(skins)[drawn].astype(np.int32)
    for mesh, own in meshes:
        for _, material in materials.values():
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", skins[own])
    plain = {}
    for way, rows in given.items():
        if all(own is not None for own in rows):
            rows = np.concatenate(rows)[drawn]
            if (rows == rows[0, 0]).all():
                plain[way] = rows[0, 0]
    return see_through, plain


def _add_values(material, shine, shade, glossy):
    """One more way out of a material: its own occlusion in red, roughness in green and metallic in blue.

    Returns where the metallic comes out, since the shade needs it too."""
    tree = material.node_tree
    join = functools.partial(unwrap._join, tree)
    rough, metal, strength = join("ShaderNodeSeparateColor", join("ShaderNodeVertexColor", layer_name="matter")[0])
    if shine:
        colour, alpha = unwrap._look_up(join, *shine, "shine")
        _, green, blue = join("ShaderNodeSeparateColor", colour)
        rough = join("ShaderNodeMath", rough, alpha if glossy else green, operation="MULTIPLY")[0]
        metal = join("ShaderNodeMath", metal, blue, operation="MULTIPLY")[0]        # stays 0 when glossy
    if glossy:
        rough = join("ShaderNodeMath", 1.0, rough, operation="SUBTRACT")[0]
    own = 1.0
    if shade:
        red = join("ShaderNodeSeparateColor", unwrap._look_up(join, *shade, "shade")[0])[0]
        less = join("ShaderNodeMath", red, 1.0, operation="SUBTRACT")[0]
        own = join("ShaderNodeMath", strength, less, 1.0, operation="MULTIPLY_ADD")[0]
    glow = tree.nodes.new("ShaderNodeEmission")
    glow.name = "values"
    tree.links.new(join("ShaderNodeCombineColor", own, rough, metal)[0], glow.inputs["Color"])
    return metal


def _add_shade(material, cuts, near, glassy, glass, metal, reach):
    """One more way out of a material, for the shade: the surface that is baked is white, and what its rays meet gives
    off shade, the more the nearer it is, and none from the reach on. Where that is clear, the rays go on.

    It is shade and not light, since a smooth surface sends some rays below its true shape. Such a ray is lost, and lost
    light would leave dark rims on a model that nothing shades.

    glassy says that light also passes as through glass, and glass is the picture for that or None. metal is what
    _add_values returns."""
    tree = material.node_tree
    join = functools.partial(unwrap._join, tree)
    # Factor, corner colour and picture together: what unwrap._material links into its node "clear" is read here too.
    alpha = tree.nodes["clear"].inputs["Color"].links[0].from_socket
    if cuts:
        cutoff = join("ShaderNodeVertexColor", layer_name="matter")[1]
        passes = join("ShaderNodeMath", alpha, cutoff, operation="LESS_THAN")[0]
    else:
        passes = join("ShaderNodeMath", 1.0, alpha, operation="SUBTRACT")[0]
    if glassy:      # of the light that meets the surface, this share goes through it
        share = join("ShaderNodeVertexColor", layer_name="clear")[1]
        if glass:
            red = join("ShaderNodeSeparateColor", unwrap._look_up(join, *glass, "glass")[0])[0]
            share = join("ShaderNodeMath", share, red, operation="MULTIPLY")[0]
        other = join("ShaderNodeMath", 1.0, metal, operation="SUBTRACT")[0]     # the format: metal is never glass
        share = join("ShaderNodeMath", share, other, operation="MULTIPLY")[0]
        meets = join("ShaderNodeMath", 1.0, passes, operation="SUBTRACT")[0]
        passes = join("ShaderNodeMath", share, meets, passes, operation="MULTIPLY_ADD")[0]
    # How far the start of the ray lies from this surface, straight up from it: a slanted ray is longer than that.
    # Cycles turns the true normal towards the ray, so the product is never below zero.
    shape, path = tree.nodes.new("ShaderNodeNewGeometry"), tree.nodes.new("ShaderNodeLightPath")
    slant = join("ShaderNodeVectorMath", shape.outputs["Incoming"], shape.outputs["True Normal"],
                 operation="DOT_PRODUCT")[0]
    away = join("ShaderNodeMath", path.outputs["Ray Length"], slant, operation="MULTIPLY")[0]
    close = join("ShaderNodeMath", away, max(near, SAME), operation="LESS_THAN")[0]
    passes = join("ShaderNodeMath", passes, close, operation="MAXIMUM")[0]
    strength = join("ShaderNodeMath", path.outputs["Ray Length"], -1 / reach, 1.0, operation="MULTIPLY_ADD",
                    use_clamp=True)[0]
    met = join("ShaderNodeMixShader", passes, join("ShaderNodeEmission", None, strength)[0],
               join("ShaderNodeBsdfTransparent")[0])[0]
    white = join("ShaderNodeBsdfDiffuse")[0]
    white.node.inputs["Color"].default_value = (1, 1, 1, 1)         # it is grey by itself
    # Only what a ray meets gives off shade. The surface that is baked stays white, also where it is clear.
    join("ShaderNodeMixShader", path.outputs["Is Diffuse Ray"], white, met)[0].node.name = "shade"
    material.cycles.emission_sampling = "NONE"      # as lamps too, the surfaces would lose some of their shade


def _add_glow(material, picture):
    """One more way out of a material: what glows, the picture or None times the light of Model.lamp."""
    tree = material.node_tree
    join = functools.partial(unwrap._join, tree)
    light = join("ShaderNodeVertexColor", layer_name="light")[0]
    if picture:
        light = join("ShaderNodeVectorMath", light, unwrap._look_up(join, *picture, "glow")[0], operation="MULTIPLY")[0]
    join("ShaderNodeEmission", light)[0].node.name = "glow"


def _add_bumps(material, picture):
    """One more way out of a material: where its bumps point, as numbers from 0 to 1, in the frames that relief gave.

    picture is None where no bumps are drawn: there it gives flat ones."""
    tree = material.node_tree
    join = functools.partial(unwrap._join, tree)

    def vector(operation, *sources):
        return join("ShaderNodeVectorMath", *sources, operation=operation)[0]

    def same(number):
        return join("ShaderNodeCombineXYZ", number, number, number)[0]

    def corner(name):
        return join("ShaderNodeAttribute", attribute_name=name)[1]
    bumps = join("ShaderNodeCombineXYZ", 0.5, 0.5, 1)[0]
    if picture:
        # Between the corners they get shorter. A viewer makes each one long again before it uses them.
        facing, *old, right, up = (vector("NORMALIZE", corner(name))
                                   for name in ("facing", "old right", "old up", "new right", "new up"))
        bumps = vector("MULTIPLY_ADD", unwrap._look_up(join, *picture, "bumps")[0], same(2), same(-1))
        shares = join("ShaderNodeSeparateXYZ", vector("MULTIPLY", bumps, corner("bump scale")))
        aim = functools.reduce(functools.partial(vector, "ADD"),
                               [vector("SCALE", way, share) for way, share in zip((*old, facing), shares)])
        # Between the corners the three directions of a frame also lean towards each other, and a viewer adds them up as
        # they are. Only the exact inverse undoes that: these three products, and the sign of the determinant.
        ways = [vector("CROSS_PRODUCT", *two) for two in ((up, facing), (facing, right), (right, up))]
        side = join("ShaderNodeMath", vector("DOT_PRODUCT", right, ways[0]), operation="SIGN")[0]
        bumps = join("ShaderNodeCombineXYZ", *(vector("DOT_PRODUCT", aim, way) for way in ways))[0]
        bumps = vector("MULTIPLY_ADD", vector("NORMALIZE", vector("SCALE", bumps, side)), same(0.5), same(0.5))
    glow = tree.nodes.new("ShaderNodeEmission")
    glow.name = "bumps"
    tree.links.new(bumps, glow.inputs["Color"])


def _target(material, picture):
    """Tell a material which picture to draw on: that of its node which is active and selected."""
    nodes = material.node_tree.nodes
    node = nodes.get("target") or nodes.new("ShaderNodeTexImage")
    node.name, node.image, node.select = "target", picture, True
    nodes.active = node


def passes(model, pictures, size, way, most, stays=({}, {})):
    """How many passes in each direction this way out needs on the model's own layout: 1, 2 or 4, but not above most.

    Where every picture is 1, 2 or 4 times as wide and as high as the maps and lies on that layout as it is, this many
    look at the middles of its pixels, and it comes back as it was. More would only blur it. pictures is what
    check_pictures returned, and stays what the function of that name did."""
    sides, painted = set(), False
    for part, infos in zip(model.parts, _shown(model, way, stays)):
        painted |= way in ("colour", "clear") and "COLOR_0" in part.primitive["attributes"]
        for info in infos:
            if _way(model, part, info) is None or pictures[info["index"]] is None:      # such bumps or glow stay
                continue
            if not _as_it_lies(info):
                return most
            sides |= {max(length / size, 1) for length in pictures[info["index"]][0]}
    # Triangles side by side can have colours of their own at the corners. Without a picture nothing gets blurred, so
    # all passes make a smooth border of them.
    side = max(sides, default=most if painted else 1)
    return min(int(side), most) if len(sides) < 2 and side in (1, 2, 4) else most


def crossed(model, drawn, flat, size, looks, stays=({}, {})):
    """The pixels in which these passes meet parts that look different, rows from the top, or None where there are none.

    There a single pass would leave a border of steps."""
    kinds = np.repeat(_drawn_looks(model, stays), [len(part.corners) for part in model.parts])[drawn].astype(np.int32)
    if not np.ptp(kinds):
        return None
    near = _near_others(flat * size, kinds, size)
    spots, kinds = flat[near] * size, kinds[near]
    low, high = np.full((size, size), len(model.parts), np.int32), np.full((size, size), -1, np.int32)
    for look in looks:
        for number, x, y in _cover(spots + look.move - 0.5):
            np.minimum.at(low, (size - 1 - y, x), kinds[number])
            np.maximum.at(high, (size - 1 - y, x), kinds[number])
    return high > low if (high > low).any() else None


def _near_others(spots, kinds, size):
    """Which triangles have one of another kind in the same block of 32 by 32 pixels. No others can share a pixel.

    A triangle counts for all blocks that the box around it touches."""
    (x, y), (right, up) = (spots.min(1) // 32).astype(np.int64).T, (spots.max(1) // 32).astype(np.int64).T + 1
    side = size // 32 + 2
    looks = np.zeros((side, side), np.int64)
    for kind in np.unique(kinds):
        # How many boxes lie on each block. To go through the blocks of each box would take far longer: their corners,
        # summed up along both sides, give the same.
        own, boxes = kinds == kind, np.zeros((side, side), np.int64)
        for row, column, step in ((y, x, 1), (y, right, -1), (up, x, -1), (up, right, 1)):
            np.add.at(boxes, (row[own], column[own]), step)
        looks += boxes.cumsum(0).cumsum(1) > 0
    # the other way round: the sums from the first block on tell how many blocks of a box have several kinds
    several = np.pad(looks > 1, (1, 0)).cumsum(0).cumsum(1)
    return several[up, right] - several[y, right] - several[up, x] + several[y, x] > 0


def rays(quality, size):
    """How many rays each pixel of the shade gets. A smaller map gets more, since a pixel of it is seen larger.

    A larger one gets no fewer: who makes it goes nearer. Always a power of two, which spreads the rays best."""
    return RAYS[quality] * min(4, 2 ** max(0, round(np.log2(2048 / size))))


def picture_looks(side):
    """The passes of a map that only takes over values: side times side, evenly in the pixel, one ray in the middle."""
    steps = [(k + 0.5) / side - 0.5 for k in range(side)]
    return [Look(move=(right, up), rays=(0, 1, 1)) for up in steps for right in steps]


def stacked(flat, size):
    """Whether so much of the surface shares its place that the shade there matters."""
    times = around(flat, size, BESIDE)
    return bool(times[times > 1].sum() >= MOST_BORROWED * times.sum())


def sheets(shape, flat):
    """The number of the piece of each triangle that shape has kept. A piece that lies on itself is cut.

    Two mirrored halves that are joined at the seam are such a piece."""
    label, pairs = shape.pieces(flat)
    # This takes time for each row that a triangle crosses, so a layout of upright strips is laid on its side.
    wide, high = np.ptp(flat, 1).sum(0)
    return unwrap._unstack(flat[:, :, ::-1] if high > wide else flat, label, pairs)


def layers(piece, flat, size):
    """Sort the triangles into groups that are drawn one after the other, so that the shade of each surface is known.

    piece is what sheets returned: a triangle smaller than a pixel lies on no middle, so nobody could tell what it alone
    shares. Returns for each triangle the number of its group, or -1 if it need not be drawn, and for each group
    (k, of): it shoots the k-th of so many equal parts of the rays. Surfaces of one group share no pixel, except for
    those that are left after MOST_DEEP layers."""
    # In a mixed order, the same each time. Of hundreds on one place, those that are drawn then stand for all, and not
    # for the first ones in the file. And in a row where each lies a little over the next, none waits for all before it.
    count = piece.max() + 1
    piece = np.random.RandomState(1).permutation(count)[piece]
    shared = _shared(flat, size)[::-1].ravel()          # rows from the bottom, as _cover has them
    deep, found = np.zeros(size * size, np.int32), []
    lowest, highest = np.full(size * size, count, np.int32), np.full(size * size, -1, np.int32)
    for number, x, y in _cover(flat * size + BESIDE * AROUND[0] - 0.5):
        own, pixel = piece[number].astype(np.int32), (y * size + x).astype(np.int32)
        np.minimum.at(lowest, pixel, own)
        np.maximum.at(highest, pixel, own)
        own, pixel = own[shared[pixel]], pixel[shared[pixel]]
        np.add.at(deep, pixel, 1)
        found.append((own, pixel))
    alone = np.zeros(count, bool)           # whether a piece has a pixel that no other one uses
    alone[lowest[lowest == highest]] = True
    # How many lie on each other where the piece has the fewest beside it. What is too small for any pixel lies alone.
    least = np.full(count, len(flat) + 1, np.int32)
    for own, pixel in found:
        np.minimum.at(least, own, deep[pixel])
    alone |= least > len(flat)
    # Cycles shoots the same rays at the same pixel, so the layers share out one run of them. All together make the
    # average, so the deeper they lie, the fewer each one needs.
    of = np.select([alone, least >= 16, least >= 8, least >= 4], [1, 8, 4, 2], 1)
    layer, drawn = np.zeros(count, np.int64), np.zeros(size * size, bool)
    for k in range(1, MOST_DEEP + 1):       # a piece that is not the first one on all its pixels moves up
        first, late, left = np.full(size * size, count, np.int32), np.zeros(count, bool), []
        for own, pixel in found:
            np.minimum.at(first, pixel, own)
        for own, pixel in found:
            late[own[first[pixel] < own]] = True
        for own, pixel in found:
            up = late[own]
            drawn[pixel[~up]] = True
            left.append((own[up], pixel[up]))
        layer[late], found = k, left
        if not late.any():
            break
    # One place can hold a thousand screws, and a thousand layers would take hours. So all that is left now comes into
    # one more, and only if it has a pixel that nobody has drawn.
    for own, pixel in found:
        alone[own[~drawn[pixel]]] = True
    layer[(layer == MOST_DEEP) & ~alone] = -1
    kinds, groups = np.unique(np.c_[layer, of][layer >= 0], axis=0, return_inverse=True)
    group = np.full(count, -1)
    group[layer >= 0] = groups.ravel()
    return group[piece], [(int(k % n), int(n)) for k, n in kinds]


def shade_looks(rays, parts=((0, 1),)):
    """The passes of the shade, four for each group of layers: first the first pass of each group, then the second.

    They share out one run of rays: four runs of their own would leave more grain. parts is what layers returned."""
    looks, quarter = [], rays // 4
    for number, move in enumerate([(-0.25, -0.25), (0.25, 0.25), (0.25, -0.25), (-0.25, 0.25)]):
        for group, (k, of) in enumerate(parts):
            of = min(of, quarter)           # at least one ray in each pass
            looks.append(Look(move, (number * quarter + k % of * (quarter // of), quarter // of, rays), group))
    return looks


def borrowed(thing, group, count, plain):
    """How much of the surface the average shade of its place would be wrong for, and how much any one of them would be.

    As shares: the first is off by more than OFF, and the second lies where the lightest and the darkest of a place are
    more than FAINT apart. group says for each triangle of thing in which of so many groups layers has put it. plain is
    what dress returned."""
    def drawn(way, looks, *kind):
        found = [draw(thing, way, 256, [look._replace(layer=number) for look in looks], *kind, group=group)
                 for number in range(count)]
        rows, there = (np.stack(both) for both in zip(*found))
        return rows[:, :, :, 0].astype(np.float32), there
    # A small map tells enough. With 16 rays two dark halves that are alike seem to differ.
    shades, there = drawn("shade", shade_looks(32), "DIFFUSE")
    average = shades.sum(0) / np.maximum(there.sum(0), 1)           # what is not there is 0
    if "values" not in plain:       # where the model brings a shade of its own, the map holds the darker of the two
        own, _ = drawn("values", picture_looks(2))          # with the moves of the shade, so in the same pixels
        shades, average = np.minimum(shades, own), np.minimum(average, own)
    far = abs(shades - average)[there]
    apart = shades.max(0) - np.where(there, shades, 255).min(0)
    apart = np.broadcast_to(apart, there.shape)[there]          # for each surface on the place, as above
    return [float((far > OFF).mean()), float((apart > FAINT).mean())]


def unasked(piece, group, flat, size):
    """Whether borrowed, asked at this size, says nothing of surfaces that one look for all may show.

    That is so if layers has left out a piece, since it can be the one that is drawn last. Pieces that are too small for
    a pixel are not told apart either, nor are those that hide each other. They count from a share of MOST_FAINT of the
    surface on."""
    if (group < 0).any():
        return True
    # layers parts two surfaces only where they share a pixel. Thin strips on one place can lie on its point and share
    # none. Then they come into one group, where only the last is seen. So a piece counts as asked only where no other
    # one of its group lies on the same pixel.
    count = (group.max() + 1) * size * size
    lowest, highest = np.full(count, len(flat), np.int32), np.full(count, -1, np.int32)
    for number, x, y in _cover(flat * size + BESIDE * AROUND[0] - 0.5):
        pixel, own = (group[number] * size + y) * size + x, piece[number].astype(np.int32)
        np.minimum.at(lowest, pixel, own)
        np.maximum.at(highest, pixel, own)
    seen = np.zeros(piece.max() + 1, bool)
    seen[lowest[lowest == highest]] = True
    areas = unwrap._areas(flat)
    return bool(areas[~seen[piece]].sum() > MOST_FAINT * areas.sum())


def _pass(thing, way, picture, look, kind, seed=0):
    """One run of Blender's bake: numbers, rows from the top. MARK stays where nothing was drawn.

    The noise of the shade follows the seed and the number of the pixel."""
    size = picture.size[0]
    picture.pixels.foreach_set(np.full(size * size * 4, MARK, np.float32))
    for material in thing.data.materials:
        tree = material.node_tree
        tree.links.new(tree.nodes[way].outputs[0], tree.nodes["exit"].inputs["Surface"])
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cycles = scene.cycles
    cycles.device, cycles.seed = "CPU", seed
    cycles.sample_offset, cycles.sample_subset_length, cycles.samples = look.rays
    cycles.use_sample_subset = True
    cycles.use_adaptive_sampling = cycles.use_denoising = False
    cycles.transparent_max_bounces = 64         # after so many clear layers a ray ends and has found nothing
    unwrap._only(thing)
    # Blender's own margin would hide a material that was left out under the colours of its neighbours.
    bpy.ops.object.bake(type=kind, uv_layer=unwrap.LAYOUT, margin=0, use_clear=False,
                        use_selected_to_active=False, target="IMAGE_TEXTURES", save_mode="INTERNAL")
    rows = np.empty(size * size * 4, np.float32)
    picture.pixels.foreach_get(rows)
    if kind == "DIFFUSE":       # the surfaces gave off shade, and the map holds the light that is left
        rows = np.where(rows == MARK, rows, 1 - rows)
    return rows.reshape(size, size, 4)[::-1, :, :3]


def _nothing_shades(rows, drawn):
    """Whether no two of the drawn pixels side by side show any shade, not even one that is too light for the map.

    One alone is no shade: it comes from a ray that starts just at an edge."""
    dark = drawn & (rows[:, :, 0] < 1 - 1 / 510)
    return not ((dark[1:] & dark[:-1]).any() or (dark[:, 1:] & dark[:, :-1]).any())


def draw(thing, way, size, looks, kind="EMIT", how="plain", weight=None, stop=None, group=None):
    """The light that comes out this way, on average over these passes: bytes, rows from the top, and what was drawn.

    With the kind DIFFUSE it is the light that the shade leaves. how is that of _bytes. weight names another way out,
    drawn in the same passes: the more its red gives, the more a pass counts. Its own average comes back as a fourth
    channel. stop is a question about the numbers of a pass and what it drew. If the answer is yes for all passes of a
    tile that have the move of the first one, the others are left out, and what was drawn is 1. group is the number of
    each triangle in layers: a look draws only those of its layer, and the others still shade them."""
    def places():           # asked for each time, since Blender may move them in memory during a bake
        return thing.data.uv_layers[unwrap.LAYOUT].uv
    # As double numbers: the way into a tile then rounds nothing, and a map of one tile is drawn just at its places.
    flat = unwrap._read(places(), "vector", np.float32, 2).reshape(-1, 3, 2).astype(np.float64)
    tile = min(size, TILE)
    picture = bpy.data.images.new("picture", tile, tile, float_buffer=True)
    picture.colorspace_settings.name = "Non-Color"
    for material in thing.data.materials:
        _target(material, picture)
    must = {}           # for each group the pixels of the whole map that it has to draw, as bits, since it can be many
    result, there = np.zeros((size, size, 4 if weight else 3), np.uint8), np.zeros((size, size), bool)
    # The last tiles may reach past the map. What lies outside is cut off, so one picture serves them all.
    corners = [(top, left) for top in range(0, size, tile) for left in range(0, size, tile)]
    least, most = flat.min(1) * size, flat.max(1) * size
    for number, (top, left) in enumerate(corners):
        # A tile that no triangle reaches stays empty, since each pass would read the whole scene again for nothing.
        # None of them finds more: they move the layout by less than the half pixel from a border to the first middle.
        corner = np.array([left, size - top - tile])
        if not ((least < corner + tile) & (most > corner)).all(1).any():
            continue
        own = np.s_[top:top + tile, left:left + tile]
        high, wide = there[own].shape
        total, times = np.zeros((tile, tile, 4), np.float32), np.zeros((tile, tile, 1), np.uint8)
        # Whether so far each pass had the move of the first one, and a yes. In a tile of one, no pixel has a neighbour.
        enough = stop is not None and min(high, wide) > 1
        for look in looks:
            if enough and look.move != looks[0].move:
                total[:, :, :3] = total[:, :, 3:]
                break
            mine = np.ones(len(flat), bool) if group is None else group == look.layer
            # in pixels of the map, which a layout counts from the bottom, and then as a share of the tile
            spots = (flat * size + look.move - (left, size - top - tile)) / tile
            spots[~mine] = -9           # far outside the picture
            unwrap._write(places(), "vector", spots)
            rows = _pass(thing, way, picture, look, kind, number)         # else each tile has the same grain
            drawn = rows[:, :, :1] != MARK
            if look.move == looks[0].move:
                # Blender says that all went well even when it left out a material. So the first pass of each group is
                # compared with what it has to draw: a material left out of one pass is left out of all. One that lies
                # wholly under another is only noticed where the two are in different groups.
                if look.layer not in must:
                    moved = flat[mine] + np.divide(look.move, size)
                    must[look.layer] = np.packbits(covers(moved, size, INSET) > 0, axis=1)
                want = np.unpackbits(must[look.layer][top:top + tile], axis=1)[:, left:left + wide] > 0
                lost = int((want & ~drawn[:high, :wide, 0]).sum())
                if lost:
                    raise RuntimeError(f"{lost} of {int(want.sum())} pixels were not drawn")
            counts = drawn.astype(np.float32)
            if weight:      # never quite nothing: where all is clear, the colour is the average as without a weight
                counts *= _pass(thing, weight, picture, look, kind)[:, :, :1].clip(0, 1) + 1e-6
            # A map holds no more than 1, so nothing beyond that may outweigh what lies on the other side of a border.
            total[:, :, :3] += rows.clip(0, 1) * counts
            total[:, :, 3:] += counts
            times += drawn
            enough = enough and stop(rows, drawn[:, :, 0])
            del rows, drawn, counts         # Blender needs the most memory of all, so nothing waits for its next pass
        rows = total[:, :, :3] / np.maximum(total[:, :, 3:], 1e-6)
        rows = _bytes(rows * 2 - 1 if how == "bumps" else rows, how)        # a surface gives off 0 to 1, never less
        if weight:
            rows = np.dstack((rows, _bytes(total[:, :, 3:] / np.maximum(times, 1))))
        result[own], there[own] = rows[:high, :wide], times[:high, :wide, 0] > 0
    unwrap._write(places(), "vector", flat)
    bpy.data.images.remove(picture)
    return result, there


def grow(rows, there, rings, how="plain"):
    """Carry the values past the edges of the pieces, one ring of pixels after the other. Changes rows itself.

    there says which pixels hold a value. Returns the same for afterwards."""
    size, wide = len(rows), len(rows) + 2           # one more pixel on each side, so that each has eight neighbours
    there = np.pad(there, 1)
    near = there[:-2] | there[1:-1] | there[2:]
    near = near[:, :-2] | near[:, 1:-1] | near[:, 2:]
    ring, held = np.flatnonzero(np.pad(near & ~there[1:-1, 1:-1], 1)), there.ravel()
    steps = np.array([down * wide + right for down in (-1, 0, 1) for right in (-1, 0, 1) if down or right])
    for _ in range(rings):          # only the pixels of the ring are looked at: a map can have 16 million
        if not len(ring):
            break
        # With narrow strips and gaps the first ring can be half of the map. So it is looked at in portions.
        portions, later = np.array_split(ring, len(ring) // MOST_RING + 1), []
        for own in portions:
            beside = own[:, None] + steps
            known = held[beside]
            y, x = np.divmod(beside, wide)
            values = _numbers(rows[(y - 1).clip(0, size - 1), (x - 1).clip(0, size - 1)], how) * known[:, :, None]
            rows[own // wide - 1, own % wide - 1] = _bytes(values.sum(1) / known.sum(1)[:, None], how)
        held[ring] = True           # not before: no pixel takes over from another one of its own ring
        for own in portions:
            beside = own[:, None] + steps
            beside = np.unique(beside[~held[beside]])
            y, x = np.divmod(beside, wide)
            later.append(beside[(y > 0) & (y <= size) & (x > 0) & (x <= size)])
        ring = np.unique(np.concatenate(later))
    return there[1:-1, 1:-1]


def fill(rows, there, how="plain"):
    """Put the values of smaller copies of the map where nothing is there. Changes rows itself.

    From far away a viewer reads such copies, in which the empty area runs into the pieces. So each piece has to lie
    among its own colours. The map is halved until nothing is empty, then filled from the smallest copy upwards."""
    if not there.any():         # only a shade can be empty as a whole, and white says that nothing shades
        rows[:] = 255
        return rows
    copies = [(rows, there)]
    while not copies[-1][1].all():
        copies.append(_half(*copies[-1], how))
    while len(copies) > 1:
        small = copies.pop()[0]
        _fill_from(small, *copies[-1], how)
    return rows


def _strips(rows):
    """Some rows at a time: a whole map of 8192 pixels would take 800 MB as numbers. No block of two by two is cut."""
    return [np.s_[top:top + 128] for top in range(0, len(rows), 128)]


def _half(rows, there, how):
    """A copy half as large, as numbers: the average of what is there in each block of two by two, and where it is.

    rows are the bytes of the map itself, or the numbers of a copy. An odd side ends with a block that is cut."""
    high, wide = ((side + 1) // 2 for side in there.shape)
    small, held = np.empty((high, wide, rows.shape[2]), np.float32), np.empty((high, wide), bool)
    for strip in _strips(there):
        part, count = rows[strip], there[strip][:, :, None].astype(np.float32)
        part = (_numbers(part, how) if part.dtype == np.uint8 else part) * count
        for axis in (0, 1):
            part, count = (np.add.reduceat(one, range(0, one.shape[axis], 2), axis) for one in (part, count))
        part /= np.maximum(count, 1)
        own = np.s_[strip.start // 2:strip.stop // 2]
        # Else a copy of directions that lean apart would be short, and count less in the next one.
        small[own], held[own] = _outward(part) if how == "bumps" else part, count[:, :, 0] > 0
    return small, held


def _fill_from(small, rows, there, how):
    """Give each pixel that is empty the value of its block in the copy half as large. Changes rows itself."""
    for strip in _strips(there):
        part = small[strip.start // 2:strip.stop // 2]
        part = _bytes(part, how) if rows.dtype == np.uint8 else part
        high, wide = there[strip].shape
        np.copyto(rows[strip], part.repeat(2, 0).repeat(2, 1)[:high, :wide], where=~there[strip][:, :, None])


def maps(thing, size, margin, clear, plain, looks, rays, borders=None, group=None, parts=((0, 1),)):
    """The finished maps one after the other: a name and 8 bits a value.

    clear and plain are what dress returns, looks the passes of each way out but the shade, and rays the number of rays
    of the shade, 0 without a fresh one. borders are the pixels, if any, that take the average of looks["borders"]
    instead. group and parts are what layers returned, where each layer gets a shade of its own."""
    def drawn(way, how="plain", weight=None):
        if way in plain:
            return np.full((size, size, 3), _bytes(plain[way], how)), np.ones((size, size), bool)
        rows, there = draw(thing, way, size, looks[way], how=how, weight=weight)
        if borders is not None and len(looks[way]) < len(looks["borders"]):
            rows[borders] = draw(thing, way, size, looks["borders"], how=how, weight=weight)[0][borders]
        return rows, there

    def whole(way, how="plain"):
        rows, there = drawn(way, how)
        return fill(rows, grow(rows, there, margin, how), how)

    def colour():
        rows, there = drawn("colour", "light", "clear" if clear and "clear" not in plain else None)
        solid = there
        if clear:
            # a plain colour is not drawn, so its opacity did not come with it
            opacity, seen = (rows[:, :, 3:], there) if rows.shape[2] == 4 else drawn("clear")
            rows, opacity = rows[:, :, :3], opacity[:, :, :1]
            # A colour that is all clear is seen by nobody, and often black: it may not come into margin and rest.
            solid = there & (opacity[:, :, 0] > 0)
            fill(opacity, grow(opacity, seen, margin))
        fill(rows, grow(rows, solid if solid.any() else there, margin, "light"), "light")
        return np.dstack((rows, opacity)) if clear else rows
    yield "base_color", colour()
    values = whole("values")
    yield "occlusion", _occlusion(thing, size, margin, values[:, :, 0], rays, group, parts)
    yield "roughness", values[:, :, 1]
    yield "metallic", values[:, :, 2]
    del values              # a map that is done takes memory that Blender needs for the next one
    yield "normal", whole("bumps", "bumps")
    yield "emissive", whole("glow", "light")


def _occlusion(thing, size, margin, own, rays, group, parts):
    """The finished occlusion: the darker of own, the map of what the model brings, and a fresh shade if it has rays."""
    if not rays:
        return own
    looks = shade_looks(rays, parts)
    # Each pass sees as far as all of them, so one tells whether there is any shade, if it has enough rays to find it.
    stop = _nothing_shades if min(look.rays[1] for look in looks) >= 8 else None
    shade, there = draw(thing, "shade", size, looks, "DIFFUSE", stop=stop, group=group)
    shade = shade[:, :, :1]
    fill(shade, grow(shade, there, margin))
    # The darker one: a picture of the file mostly holds the same shade already, and twice would be too dark.
    return np.minimum(own, shade[:, :, 0])


def _numbers(rows, how):
    """Bytes as numbers from 0 to 1 that may be averaged. how is "light" for colours, which pictures store in steps that
    the eye sees as even, and "plain" for all that is stored as it is. "bumps" are directions, from -1 to 1."""
    rows = rows / np.float32(255)
    if how == "bumps":
        return rows * 2 - 1
    return np.where(rows <= 0.04045, rows / 12.92, ((rows + 0.055) / 1.055) ** 2.4) if how == "light" else rows


def _outward(rows):
    """The directions with the length one. Where they cancelled each other out, the one straight out of the surface."""
    long = np.linalg.norm(rows, axis=-1, keepdims=True)
    # Bytes hold no 0, so up to 0.007 is left of two that are opposite.
    return np.where(long > 0.01, rows / np.maximum(long, 0.01), np.float32([0, 0, 1]))


def _bytes(numbers, how="plain"):
    """The way back from _numbers. What lies outside 0 to 1 is held back."""
    if how == "bumps":
        numbers = (_outward(numbers) + 1) / 2
    rows = numbers.clip(0, 1)
    if how == "light":
        rows = np.where(rows <= 0.0031308, rows * 12.92, 1.055 * rows ** (1 / 2.4) - 0.055)
    # 0.1 is 25.5 of 255. Blender hands it back a hair too small in places, and the map may not be speckled for that.
    return np.floor(rows * 255 + 0.501).astype(np.uint8)
