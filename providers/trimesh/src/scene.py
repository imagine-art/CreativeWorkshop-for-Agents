"""Put every spot of a depth map back to where it was in front of the camera."""
import io
import math
import os

import numpy as np
import trimesh
from PIL import Image, ImageCms, ImageOps

STEP = 3.0          # a jump is a cut only when it is this many times steeper than the surface beside it, so floors stay whole
SPREAD = 3          # points: how wide an estimated map smears an edge
SHARP = 0.75        # least part of an edge's height between two neighbours when nothing is smeared
LEVEL = 0.35        # how much of an edge's height the surfaces beside it may rise over the same width
WAYS = (0, 1), (0, -1), (1, 0), (-1, 0)
RIM = 4             # points: how far a mask may reach past the edge of a cutout
THREAD = 3          # points: threads up to twice as wide that hang across a cut go too
CRUMB, SLIVER = 0.0004, 0.002   # pieces with less than this part of all points are dust from an edge, and so are slivers:
                        # pieces under three points wide. A longer one may be a wire and stays

PICTURE = 4096      # longest side of the photo in the model: more does not open on many phones and in browsers


class Unsuitable(ValueError):
    """A depth map, photo or setting that gives no scene."""


def _upright(path, what):
    try:
        with open(path, "rb") as handle, Image.open(handle) as picture:     # by its path, a raw TIFF would not be turned
            if getattr(picture, "n_frames", 1) > 1:             # the first picture that moves, not a poster in front of it
                picture.seek(1 if getattr(picture, "default_image", False) else 0)
            picture.load()
            return ImageOps.exif_transpose(picture)
    except Image.DecompressionBombError:
        raise Unsuitable(f"the {what} has too many pixels. Make it smaller first: more than detail points are not used") from None
    except (OSError, SyntaxError, ValueError):
        raise Unsuitable(f"the {what} cannot be read as a picture. The file may be damaged, or not be a picture at all") from None


def _photo(path):
    """(colours in sRGB, transparency or None)"""
    picture = _upright(path, "photo")
    cover = picture.convert("RGBA").getchannel("A") if picture.has_transparency_data else None
    if cover is not None and cover.getextrema()[0] == 255:
        cover = None
    if picture.mode == "F" or picture.mode.startswith("I"):         # Pillow would cut these off at 255
        values = np.nan_to_num(np.asarray(picture).astype(np.float64), posinf=0, neginf=0)
        most = values.max()
        full = (1 if most <= 1 else 255 if most <= 255 else 65535 if most <= 65535 else most) if picture.mode == "F" else 65535
        return Image.fromarray(np.rint(np.clip(values / full, 0, 1) * 255).astype(np.uint8)).convert("RGB"), cover
    profile = picture.info.get("icc_profile")
    if profile:                                                     # such as the wide colours of a phone
        try:
            plain = picture if picture.mode in ("RGB", "CMYK", "L") else picture.convert("RGB")
            return ImageCms.profileToProfile(plain, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                             ImageCms.createProfile("sRGB"), outputMode="RGB"), cover
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass                                                    # a broken profile, or one for another kind of picture
    return picture.convert("RGB"), cover


def _levels(path):
    """(values, known, step) of a depth map. step is the size of one grey level, or 0 for fine values."""
    picture = _upright(path, "depth map")
    known = None
    if picture.mode == "F" or picture.mode.startswith("I"):
        values = np.asarray(picture).astype(np.float64)
        known = np.isfinite(values)
        key = picture.info.get("transparency")
        if isinstance(key, (int, float)):
            known &= values != key
        levels = np.unique(values[known][::max(1, values.size // 500000)])
        step = float(np.diff(levels).min()) if 1 < len(levels) <= 256 else 0.0      # an 8-bit map in a finer file
    else:
        if picture.has_transparency_data:
            known = np.asarray(picture.convert("RGBA").getchannel("A")) >= 128
        colours = np.asarray(picture.convert("RGB")).astype(np.int16)
        if np.percentile(np.ptp(colours, axis=2), 95) > 24:
            raise Unsuitable("the depth map is in colour, but it has to be grey. Give the depth map first and the photo with "
                             "'photo'. A map drawn in rainbow colours has to be saved again in grey")
        values, step = colours.mean(axis=2), 1.0
    if known is None:
        known = np.ones(values.shape, bool)
    return np.where(known, values, 0.0), known, step


def _coarse(path):
    """Whether a picture has only 256 levels, or is read with as few."""
    with Image.open(path) as picture:
        return not (picture.mode == "F" or picture.mode.startswith("I"))


def _size(high, wide, s):
    """(rows, columns) of points, never more than the depth map has pixels"""
    scale = min(1.0, (int(s.get("detail", 600)) - 1) / (max(high, wide) - 1))
    return max(2, round((high - 1) * scale) + 1), max(2, round((wide - 1) * scale) + 1)


def _grid(values, known, size):
    """The middle one of the values around every point. A mean would put points in the air between two things."""
    high, wide = values.shape
    down, across = size
    rows = np.linspace(0, high - 1, down)
    columns = np.linspace(0, wide - 1, across)
    reach = max((high - 1) / max(down - 1, 1), (wide - 1) / max(across - 1, 1)) / 3
    if reach < 0.67:                                    # hardly smaller, or larger: read between the pixels
        top, left = np.floor(rows).astype(int), np.floor(columns).astype(int)
        low, right = np.minimum(top + 1, high - 1), np.minimum(left + 1, wide - 1)
        y, x = (rows - top)[:, None], (columns - left)[None]
        part = [(values[np.ix_(a, b)], known[np.ix_(a, b)], w) for a, b, w in
                ((top, left, (1 - y) * (1 - x)), (top, right, (1 - y) * x), (low, left, y * (1 - x)), (low, right, y * x))]
        weight = sum(k * w for _, k, w in part)
        found = sum(v * k * w for v, k, w in part) / np.maximum(weight, 1e-9)
        return found, weight > 0.5
    near = [np.clip(np.rint(rows + dy * reach), 0, high - 1).astype(int) for dy in (-1, 0, 1)]
    beside = [np.clip(np.rint(columns + dx * reach), 0, wide - 1).astype(int) for dx in (-1, 0, 1)]
    around = np.stack([np.where(known[np.ix_(a, b)], values[np.ix_(a, b)], np.nan) for a in near for b in beside])
    seen = np.isfinite(around).sum(axis=0)
    around.sort(axis=0)                                 # unknown ones go last
    middle = np.take_along_axis(around, np.maximum((seen - 1) // 2, 0)[None], axis=0)[0]
    return np.where(seen > 4, middle, 0.0), seen > 4


def _shift(field, dy, dx):
    """The field moved by one or more points, with its rim repeated."""
    rows = np.clip(np.arange(field.shape[0]) + dy, 0, field.shape[0] - 1)
    columns = np.clip(np.arange(field.shape[1]) + dx, 0, field.shape[1] - 1)
    return field[np.ix_(rows, columns)]


def _jump(cut, whole, near):
    """How large a step in nearness is a cut: a part of the whole range, or of the distance itself when that is known."""
    return cut * whole if whole else cut * near


def _unstep(near, known, step):
    """Turn the stairs of 256 grey levels into slopes. No point moves by more than half a level, so edges stay."""
    low, high = near - step / 2, near + step / 2
    for _ in range(60):
        total, count = near * known, known.astype(float)
        for dy, dx in ((0, 1), (1, 0)):                 # opposite pairs, so a slope stays a slope however steep it is
            one, other = _shift(near, dy, dx), _shift(near, -dy, -dx)
            use = _shift(known, dy, dx) & _shift(known, -dy, -dx) & (np.abs(one + other - 2 * near) <= 2.5 * step)
            for end in (0, -1):                         # the rim has no pair
                use[(end, slice(None)) if dy else (slice(None), end)] = False
            total = total + np.where(use, one + other, 0)
            count = count + 2 * use
        near = np.clip(total / np.maximum(count, 1), low, high)
    return near


def _sharpen(near, known, cut, whole):
    """Estimated maps and depth cameras smear an edge over a few points. Give each of them to the side it is closer to."""
    edge, span, side = np.zeros(near.shape, bool), np.zeros_like(near), near.copy()
    places = np.indices(near.shape)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        one, other = (_shift(near, SPREAD * way * dy, SPREAD * way * dx) for way in (1, -1))
        there = known & _shift(known, SPREAD * dy, SPREAD * dx) & _shift(known, -SPREAD * dy, -SPREAD * dx)
        step = np.abs(one - other)
        # An edge has a surface on both sides that goes on much more level. A slope or a round rim has not.
        for way, beside in ((2, one), (-2, other)):
            beyond = _shift(known, SPREAD * way * dy, SPREAD * way * dx)
            rise = np.abs(_shift(near, SPREAD * way * dy, SPREAD * way * dx) - beside)
            # At the border of the picture there is less room to look, so less rise is allowed.
            room = np.maximum(*(np.abs(_shift(place, SPREAD * way * dy, SPREAD * way * dx)
                                       - _shift(place, SPREAD * way // 2 * dy, SPREAD * way // 2 * dx)) for place in places))
            there &= ~beyond | (room == 0) | (rise < LEVEL * step * room / SPREAD)
        line = [_shift(near, way * dy, way * dx) for way in range(-SPREAD, SPREAD + 1)]
        abrupt = np.max([np.abs(b - a) for a, b in zip(line, line[1:])], axis=0)
        there &= abrupt < SHARP * step                  # an edge that is sharp already stays as it is
        here = there & (step > _jump(cut, whole, np.maximum(one, other))) & (step > span)
        edge |= here
        span = np.where(here, step, span)
        side = np.where(here, np.where(np.abs(near - one) < np.abs(near - other), one, other), side)
    tail = np.zeros_like(edge)                          # the faint end of the blur, one point further
    for way in WAYS:
        more = known & ~edge & ~tail & _shift(edge, *way)
        span = np.where(more, _shift(span, *way), span)
        tail |= more
    edge |= tail
    # Then carry on the surface beside the edge, step by step. Its lowest or highest point alone would leave spikes.
    result, done = np.where(edge, side, near), known & ~edge
    for _ in range(2 * SPREAD + 1):
        total, count = np.zeros_like(near), np.zeros_like(near)
        for way in WAYS:
            beside = _shift(result, *way)
            use = _shift(done, *way) & (np.abs(beside - side) < span / 2)
            total += np.where(use, beside, 0)
            count += use
        fresh = edge & ~done & (count > 0)
        result = np.where(fresh, total / np.maximum(count, 1), result)
        done |= fresh
    return result


def _joined(near, known, cut, whole, axis):
    """Whether each point is on one surface with the next one along the axis."""
    if axis:
        return _joined(near.T, known.T, cut, whole, 0).T
    step = np.abs(np.diff(near, axis=0))
    both = known[1:] & known[:-1]
    if not cut:
        return both
    before, after = np.vstack([step[1:2], step[:-1]]), np.vstack([step[1:], step[-2:-1]])      # the rim has one side only
    # On a flat surface in perspective, nearness changes evenly. So compare with the slope on both sides.
    return both & ~((step > _jump(cut, whole, np.maximum(near[1:], near[:-1]))) & (step > STEP * np.minimum(before, after)))


def _unthread(joined, near, cut, whole, axis):
    """Cut a steep link that has a cut beside it. Threads across a gap go, and a wide slope only loses its rim."""
    if axis:
        return _unthread(joined.T, near.T, cut, whole, 0).T
    steep = np.abs(np.diff(near, axis=0)) > _jump(cut, whole, np.maximum(near[1:], near[:-1])) / 3
    for _ in range(THREAD):
        joined = joined & ~(steep & ~(_shift(joined, 0, 1) & _shift(joined, 0, -1)))
    return joined


def _backdrop(near, known, along, across, clear):
    """What a loose mask leaves of the wall or floor behind a cutout: points at its rim, on the far side of a cut."""
    rim, behind = clear, np.zeros(near.shape, bool)
    for _ in range(RIM):
        rim = np.logical_or.reduce([rim] + [_shift(rim, *way) for way in WAYS])
    rim = rim & known
    cut = known[1:] & known[:-1] & ~along
    behind[1:] |= cut & (near[1:] < near[:-1])
    behind[:-1] |= cut & (near[:-1] < near[1:])
    cut = known[:, 1:] & known[:, :-1] & ~across
    behind[:, 1:] |= cut & (near[:, 1:] < near[:, :-1])
    behind[:, :-1] |= cut & (near[:, :-1] < near[:, 1:])
    behind &= rim
    for _ in range(RIM):
        grown = behind.copy()
        grown[1:] |= behind[:-1] & along
        grown[:-1] |= behind[1:] & along
        grown[:, 1:] |= behind[:, :-1] & across
        grown[:, :-1] |= behind[:, 1:] & across
        behind = grown & rim
    return behind


def _pieces(count, a, b):
    """A label per point: the lowest number that can be reached over the links a-b."""
    label = np.arange(count)
    while True:
        low = np.minimum(label[a], label[b])
        fresh = label.copy()
        np.minimum.at(fresh, label[a], low)
        np.minimum.at(fresh, label[b], low)
        while True:
            onward = fresh[fresh]
            if np.array_equal(onward, fresh):
                break
            fresh = onward
        if np.array_equal(fresh, label):
            return label
        label = fresh


def _triangles(near, along, across):
    """Two triangles for every square, or one where a corner belongs to something else."""
    down, wide = near.shape
    a = np.arange(down * wide).reshape(down, wide)[:-1, :-1]
    b, c, d = a + 1, a + wide, a + wide + 1
    top, low, left, right = across[:-1], across[1:], along[:, :-1], along[:, 1:]
    # Split along the flatter diagonal, unless the other one keeps more of a square that is cut.
    level = near.ravel()
    first = (top & left).astype(int) + (low & right)            # a c b and b c d
    second = (left & low).astype(int) + (top & right)           # a c d and a d b
    fall = (first > second) | ((first == second) & (np.abs(level[b] - level[c]) <= np.abs(level[a] - level[d])))
    return np.concatenate([np.stack([i, j, k], axis=-1)[keep] for i, j, k, keep in (
        (a, c, b, fall & top & left), (b, c, d, fall & low & right),
        (a, c, d, ~fall & left & low), (a, d, b, ~fall & top & right))])


def build(path, photo, s):
    """(mesh, what to tell) for a depth map and the photo that belongs to it."""
    kind = str(s.get("values", "bright-is-near"))
    nearest, farthest = float(s.get("near", 1)), float(s.get("far", 4))
    limit = bool(s.get("limit", False))
    measured = kind in ("millimetres", "metres")
    if (not measured or limit) and not nearest < farthest:
        raise Unsuitable("near has to be smaller than far")
    values, known, step = _levels(path)
    high, wide = values.shape
    if min(high, wide) < 2:
        raise Unsuitable("the depth map is too small")
    colours = cover = None
    if photo:
        colours, cover = _photo(photo)
        if abs(math.log(colours.width / colours.height * high / wide)) > 0.03:
            raise Unsuitable(f"the photo is {colours.width} by {colours.height} and the depth map {wide} by {high}, so they do "
                             "not show the same view. Use the depth map of this photo, not cropped or turned")
    if measured:
        if _coarse(path):
            raise Unsuitable(f"the depth map has 8 bits or is in colour, which cannot hold {kind}. Save it as a 16-bit grey PNG or "
                             "TIFF, or choose bright-is-near or dark-is-near")
        values = values / (1000 if kind == "millimetres" else 1)
        known = known & (values > 0)
        if limit:
            known = known & (values >= nearest) & (values <= farthest)
        if not known.any():
            raise Unsuitable("the depth map has no distances" + (" between near and far" if limit else ""))
        values, step = 1 / np.where(known, values, 1), 0.0
    elif not known.any():
        raise Unsuitable("the depth map holds no values: it is transparent or empty everywhere")
    elif np.ptp(values[known]) == 0:
        raise Unsuitable("the depth map has the same value everywhere, so there is no depth in it")
    else:
        low, top = np.percentile(values[known], (0.05, 99.95))      # a stray pixel does not set the scale
        if low == top:
            low, top = values[known].min(), values[known].max()
        values, step = (values - low) / (top - low), step / (top - low)
        if kind == "dark-is-near":      # work with nearness here too: in it a flat floor is straight, in distance it is a steep curve
            away = np.maximum(nearest + values * (farthest - nearest), nearest / 2)
            values = 1 / away
            step = _grid(step * (farthest - nearest) / away ** 2, known, _size(high, wide, s))[0] if step else 0.0

    size = _size(high, wide, s)
    near, known = _grid(values, known, size)
    cut = float(s.get("cut", 0.06))
    whole = 0.0 if measured else 1 / nearest - 1 / farthest if kind == "dark-is-near" else 1.0
    if np.any(step):
        near = _unstep(near, known, step)
    if cut:
        near = _sharpen(near, known, cut, whole)
    if cover is not None:       # only now, so that what was behind the rim of a cutout is told apart from it
        clear = np.asarray(cover.resize(size[::-1], Image.Resampling.BOX)) < 128
        known = known & ~clear
        if not known.any():
            raise Unsuitable("the photo is transparent everywhere the depth map has values")
    along, across = _joined(near, known, cut, whole, 0), _joined(near, known, cut, whole, 1)
    if cut and cover is not None:
        seen = known & ~_backdrop(near, known, along, across, clear)
        if seen.any():
            known = seen
            along, across = along & known[1:] & known[:-1], across & known[:, 1:] & known[:, :-1]
    if cut:
        along, across = _unthread(along, near, cut, whole, 0), _unthread(across, near, cut, whole, 1)

    # Leave out dust: loose points along the edges that belong to nothing.
    number = np.arange(near.size).reshape(near.shape)
    label = _pieces(near.size, np.concatenate([number[:-1][along], number[:, :-1][across]]),
                    np.concatenate([number[1:][along], number[:, 1:][across]]))
    count = np.bincount(label, minlength=near.size)
    body = np.zeros(near.shape, bool)
    body[1:-1, 1:-1] = along[:-1, 1:-1] & along[1:, 1:-1] & across[1:-1, :-1] & across[1:-1, 1:]
    stout = np.bincount(label, weights=body.ravel(), minlength=near.size) > 0
    # Around a cutout, a thin strip on its own is what was behind it.
    thin = np.inf if cover is not None and stout.any() else max(4, SLIVER * near.size)
    solid = (count >= np.where(stout, max(4, CRUMB * near.size), thin))[label].reshape(near.shape)
    along, across = along & solid[1:] & solid[:-1], across & solid[:, 1:] & solid[:, :-1]
    faces = _triangles(near, along, across)
    if not len(faces):
        raise Unsuitable("the depth map falls apart into single spots, so there is no surface in it. Raise cut, or use a larger "
                         "or smoother depth map")

    # near and far are the ends of what is left, not of a stray pixel or of the wall behind a cutout.
    left = np.zeros(near.size, bool)
    left[faces] = True
    left = left.reshape(near.shape)
    away = 1 / np.maximum(near, 1e-12) if measured or kind == "dark-is-near" else near
    if not measured:
        low, top = away[left].min(), away[left].max()
        part = np.clip((away - low) / (top - low), 0, 1) if top > low else np.full_like(away, kind != "dark-is-near")
        away = nearest + part * (farthest - nearest) if kind == "dark-is-near" else 1 / (
            1 / farthest + part * (1 / nearest - 1 / farthest))
    focus = max(high, wide) / 2 / math.tan(math.radians(float(s.get("view", 55))) / 2)
    y, x = np.meshgrid(np.linspace(0, high - 1, size[0]), np.linspace(0, wide - 1, size[1]), indexing="ij")
    points = np.stack([(x + 0.5 - wide / 2) / focus * away, (high / 2 - y - 0.5) / focus * away, -away], axis=-1).reshape(-1, 3)
    used, faces = np.unique(faces, return_inverse=True)
    faces = faces.reshape(-1, 3)
    mesh = trimesh.Trimesh(points[used], faces, process=False)
    u, v = ((x + 0.5) / wide).ravel()[used], ((y + 0.5) / high).ravel()[used]
    if colours is not None and str(s.get("format", "glb")) == "glb":
        colours.thumbnail((PICTURE, PICTURE), Image.Resampling.LANCZOS)
        colours.format = "JPEG"             # a PNG would make the file five times as large
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=np.column_stack([u, 1 - v]), material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=colours, metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True))
    elif colours is not None:
        small = np.asarray(colours.resize(size[::-1], Image.Resampling.BOX)).reshape(-1, 3)[used]
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.column_stack([small, np.full(len(small), 255)]).astype(np.uint8))
    ends = -points[used][:, 2]
    pieces = len(np.unique(label.reshape(near.shape)[solid]))
    return mesh, {"nearest": round(float(ends.min()), 4), "farthest": round(float(ends.max()), 4), "pieces": pieces,
                  "photo": os.path.basename(photo) if photo else None}
