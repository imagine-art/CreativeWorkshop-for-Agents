"""Puts the photos onto the surface. Each triangle takes its colours from the photo that shows it best. Where two photos
meet, their brightness is evened out, so that the seam does not show."""
import json
import struct

import cv2
import numpy as np

import surface

GAP = 3                 # pixels around every piece in the picture, so that no neighbour shines through
COARSE = 3              # the depth picture that tells what is hidden is this many times smaller than the photo


def _lattices(size):
    """Spots spread evenly over a triangle that is this many pixels wide, as shares of its three corners."""
    one, two = np.meshgrid(np.arange(size + 1), np.arange(size + 1))
    keep = one + two <= size
    return np.stack([size - one - two, one, two], -1)[keep] / size


def _nearest(view, points, corners):
    """For a smaller picture of the view: how far away the closest surface is at every pixel."""
    wide, high = view.width // COARSE + 1, view.height // COARSE + 1
    spot, far = view.look(points)
    spot, far = (spot / COARSE)[corners], far[corners]
    keep = (far > 0).all(1) & (spot > -50).all((1, 2)) & (spot < (wide + 50, high + 50)).all((1, 2))
    spot, far = spot[keep], far[keep]
    size = np.ceil(np.ptp(spot, 1).max(1) / 0.9).astype(int).clip(1, 400)
    size = np.where(size > 8, (size + 7) // 8 * 8, size)
    near = np.full(high * wide, np.inf, np.float32)
    for number in np.unique(size):
        shares = _lattices(number)
        for part in np.array_split(np.flatnonzero(size == number), 1 + (size == number).sum() * len(shares) // 2_000_000):
            at = np.einsum("sc,tcx->tsx", shares, spot[part]).round().astype(int)
            deep = np.einsum("sc,tc->ts", shares, far[part]).astype(np.float32)
            inside = (at >= 0).all(2) & (at < (wide, high)).all(2)
            np.minimum.at(near, at[inside] @ (1, wide), deep[inside])
    return near.reshape(high, wide)


def _shown(view, near, points, facing, size):
    """How directly each point is seen in this view, from 0 (not at all) to 1."""
    spot, far = view.look(points)
    ways = view.place - points
    direct = (ways * facing).sum(1) / np.linalg.norm(ways, axis=1)
    edge = np.minimum(spot, (view.width - 1, view.height - 1) - spot).min(1)
    good = (far > 0) & (edge > 2) & (direct > 0.1)
    cells = (spot[good] / COARSE).round().astype(int)
    hidden = np.stack([near[(cells[:, 1] + down).clip(0, near.shape[0] - 1), (cells[:, 0] + across).clip(0, near.shape[1] - 1)]
                       for down in (-1, 0, 1) for across in (-1, 0, 1)])
    closest = np.sort(np.where(np.isfinite(hidden), hidden, 0), 0)[4]
    good[good] = far[good] < closest + 0.01 * size
    return np.where(good, direct, 0), spot


def _colour(picture, spots):
    """The colours of a picture at these places."""
    count = len(spots)
    rows = np.resize(spots.clip(-1e4, 1e5).astype(np.float32), (count // 1000 + 1, 1000, 2))       # OpenCV takes no list longer than 32,766
    return cv2.remap(picture, rows, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:count]


def _facing(points, corners):
    """Which way the surface looks at each of its points, and the direction and size of every triangle."""
    flat = np.cross(points[corners[:, 1]] - points[corners[:, 0]], points[corners[:, 2]] - points[corners[:, 0]])
    smooth = np.zeros_like(points)
    flat = flat / max(np.abs(flat).max(), 1e-30)
    for column in corners.T:
        np.add.at(smooth, column, flat)
    long = np.linalg.norm(smooth, axis=1, keepdims=True)
    return np.where(long > 1e-12, smooth / long.clip(1e-12), [0, 1, 0]), flat        # two sides of a flat tip cancel each other out


def _beside(corners):
    """The three triangles next to each triangle, -1 at an edge of the surface."""
    sides = np.sort(corners[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    order = np.lexsort(sides.T)
    same = (sides[order[1:]] == sides[order[:-1]]).all(1)
    other = np.full(len(sides), -1)
    other[order[1:][same]], other[order[:-1][same]] = order[:-1][same] // 3, order[1:][same] // 3
    return other.reshape(-1, 3)


def _best(marks, beside):
    """Which photo each triangle is taken from: a good one, but the same as its neighbours have where possible."""
    count = len(marks)
    score = np.log(marks.clip(1e-6))
    chosen = score.argmax(1)
    chance, rows = np.random.RandomState(0), np.arange(count)
    for _ in range(60):
        around = np.where(beside >= 0, chosen[beside], chosen[:, None])
        choices = np.concatenate([chosen[:, None], around, score.argmax(1)[:, None]], 1)
        value = score[rows[:, None], choices] + 0.9 * (choices[:, :, None] == around[:, None]).sum(2)
        new = choices[rows, value.argmax(1)]
        new = np.where(chance.random_sample(count) < 0.5, new, chosen)
        if (new == chosen).all():
            break
        chosen = new
    chosen[marks.max(1) <= 0] = -1
    return chosen


def _arrange(sizes, width):
    """Places for rectangles in a picture of this width, in rows, the highest first. Returns them and the height they need."""
    places, left, top, row = np.zeros((len(sizes), 2), int), 0, 0, 0
    for number in np.lexsort((-sizes[:, 0], -sizes[:, 1])):
        wide, high = sizes[number]
        if left + wide > width:
            left, top, row = 0, top + row, 0
        places[number] = left, top
        left, row = left + wide, max(row, high)
    return places, top + row


def paint(points, corners, views, largest):
    """Returns the picture, and for each triangle the place of its corners in it (pixels)."""
    smooth, flat = _facing(points, corners)
    size = np.ptp(points, 0).max()
    middles, area = points[corners].mean(1), np.linalg.norm(flat, axis=1)
    straight = flat / area[:, None].clip(1e-20)
    marks, spots = np.zeros((len(corners), len(views)), np.float32), []
    colours, weights = np.zeros((len(points), len(views), 3), np.float32), np.zeros((len(points), len(views)), np.float32)
    for number, view in enumerate(views):
        near = _nearest(view, points, corners)
        direct, spot = _shown(view, near, points, smooth, size)
        centre, _ = _shown(view, near, middles, straight, size)
        whole = (direct[corners] > 0).all(1) & (centre > 0)
        one, two = spot[corners[:, 1]] - spot[corners[:, 0]], spot[corners[:, 2]] - spot[corners[:, 0]]
        marks[:, number] = np.where(whole, np.abs(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]) * centre, 0)
        spots.append(spot.astype(np.float32))
        soft = cv2.GaussianBlur(view.picture, (0, 0), max(view.width, view.height) / 250)
        colours[:, number] = _colour(soft, spot)
        weights[:, number] = direct ** 3
    spots = np.stack(spots, 1)
    chosen = _best(marks, _beside(corners))
    share = weights / weights.sum(1, keepdims=True).clip(1e-9)
    even = (colours * share[..., None]).sum(1)          # the soft colour of each point, as all photos together see it
    bare = weights.sum(1) <= 0
    even[bare] = np.median(even[~bare], 0) if (~bare).any() else 128
    even = _spread(even, bare, corners)
    return _lay_out(points, corners, chosen, spots, colours, even, views, largest)


def _spread(values, missing, corners):
    """Fills points without a colour from the points around them."""
    values, missing = values.copy(), missing.copy()
    for _ in range(200):
        if not missing.any():
            break
        total, count = np.zeros_like(values), np.zeros(len(values))
        for one, two in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
            known = ~missing[corners[:, two]]
            np.add.at(total, corners[known, one], values[corners[known, two]])
            np.add.at(count, corners[known, one], 1)
        new = missing & (count > 0)
        if not new.any():
            break
        values[new] = total[new] / count[new, None]
        missing &= ~new
    return values


def _lay_out(points, corners, chosen, spots, colours, even, views, largest):
    beside = _beside(corners)
    rows = np.repeat(np.arange(len(corners)), 3)
    other = beside.ravel()
    same = (other >= 0) & (chosen[rows] == chosen[other]) & (chosen[rows] >= 0)
    piece = surface.together(np.stack([rows[same], other[same]], 1), len(corners))
    _, piece = np.unique(piece, return_inverse=True)
    count = piece.max() + 1
    photo = np.zeros(count, int)
    photo[piece] = chosen
    at = np.where((chosen >= 0)[:, None, None], spots[corners, chosen.clip(0)[:, None]], np.array([[0, 0], [3, 0], [0, 3]], np.float32))
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, piece, at.min(1))
    np.maximum.at(high, piece, at.max(1))
    low, high = np.floor(low), np.ceil(high)
    scale = 1.0
    while True:
        sizes = np.ceil((high - low) * scale).astype(int) + 2 * GAP + 1
        width = int(np.ceil(max(np.sqrt(sizes.prod(1).sum() * 1.08), sizes[:, 0].max()) / 256)) * 256
        places, height = _arrange(sizes, width)
        if max(width, height) <= largest:
            break
        scale *= min(0.97, 1.01 * largest / max(width, height))
    height = int(np.ceil(height / 4)) * 4
    flat = (at - low[piece][:, None]) * scale + places[piece][:, None] + GAP
    seen = np.full((height, width), -1, np.int32)
    drawn = (flat * 16).round().astype(np.int32)
    for number, outline in enumerate(drawn):
        cv2.fillConvexPoly(seen, outline, number, lineType=8, shift=4)
    picture = np.zeros((height, width, 3), np.float32)
    shift = np.where((chosen >= 0)[:, None, None], even[corners] - colours[corners, chosen.clip(0)[:, None]], 0)
    for number in range(count):
        left, top = places[number]
        wide, high_ = sizes[number]
        box = np.s_[top:top + high_, left:left + wide]
        if photo[number] >= 0:
            ways = np.array([[1 / scale, 0, low[number, 0] - GAP / scale], [0, 1 / scale, low[number, 1] - GAP / scale]])
            how = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            picture[box] = cv2.warpAffine(views[photo[number]].picture, ways, (int(wide), int(high_)), flags=how, borderMode=cv2.BORDER_REPLICATE)
    filled = np.argwhere(seen >= 0)
    for part in np.array_split(filled, 1 + len(filled) // 1_000_000):
        number = seen[part[:, 0], part[:, 1]]
        corner = flat[number]
        one, two, here = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0], part[:, ::-1] - corner[:, 0]
        whole = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
        whole = np.where(np.abs(whole) < 1e-6, 1e-6, whole)
        second = (here[:, 0] * two[:, 1] - here[:, 1] * two[:, 0]) / whole
        third = (one[:, 0] * here[:, 1] - one[:, 1] * here[:, 0]) / whole
        shares = np.stack([1 - second - third, second, third], 1).clip(0, 1)
        shares /= shares.sum(1, keepdims=True)
        plain = chosen[number] < 0
        change = np.where(plain[:, None, None], even[corners[number]], shift[number])
        picture[part[:, 0], part[:, 1]] += (change * shares[..., None]).sum(1)
    empty = seen < 0
    return _bleed(picture.clip(0, 255), ~empty), flat, (width, height)


def _bleed(picture, filled):
    """Colours reach a little past the edge of each piece."""
    filled = filled.astype(np.float32)
    for _ in range(GAP + 1):
        total = cv2.blur(picture * filled[..., None], (3, 3), borderType=cv2.BORDER_CONSTANT)
        count = cv2.blur(filled, (3, 3), borderType=cv2.BORDER_CONSTANT)
        new = (filled == 0) & (count > 1e-6)
        picture[new] = total[new] / count[new, None]
        filled[new] = 1
    picture[filled == 0] = picture[filled > 0].mean(0) if (filled > 0).any() else 128
    return picture.round().astype(np.uint8)


def save(path, points, corners, picture, flat, size):
    """Write a GLB. Corners with different places in the picture become points of their own."""
    smooth, _ = _facing(points, corners)
    keys = np.concatenate([corners.reshape(-1, 1), (flat.reshape(-1, 2) * 64).round().astype(np.int64)], 1)
    _, first, number = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    number = number.reshape(-1, 3)
    source = corners.ravel()[first]
    places = (flat.reshape(-1, 2)[first] + 0.5) / size
    done, image = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not done:
        raise RuntimeError("the picture of the surface could not be saved")
    lists = [(points[source].astype("<f4"), "VEC3", 34962), (smooth[source].astype("<f4"), "VEC3", 34962), (places.astype("<f4"), "VEC2", 34962),
             (number.astype("<u4").reshape(-1, 1), "SCALAR", 34963)]
    parts, chunks, accessors, where = [], [], [], 0
    for values, kind, target in lists:
        data = values.tobytes()
        parts.append({"buffer": 0, "byteOffset": where, "byteLength": len(data), "target": target})
        accessors.append({"bufferView": len(accessors), "componentType": 5125 if kind == "SCALAR" else 5126, "count": len(values), "type": kind})
        chunks.append(data)
        where += len(data)
    accessors[0].update(min=lists[0][0].min(0).tolist(), max=lists[0][0].max(0).tolist())
    image = image.tobytes()
    parts.append({"buffer": 0, "byteOffset": where, "byteLength": len(image)})
    chunks.append(image + bytes(-len(image) % 4))
    where += len(chunks[-1])
    model = {
        "asset": {"version": "2.0", "generator": "CreativeWorkshop"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "Model", "mesh": 0}],
        "meshes": [{"name": "Model", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "materials": [{"name": "Photos", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 1}}],
        "textures": [{"sampler": 0, "source": 0}], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"mimeType": "image/jpeg", "bufferView": 4}], "accessors": accessors, "bufferViews": parts, "buffers": [{"byteLength": where}]}
    text = json.dumps(model, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as file:
        file.write(struct.pack("<4sIIII", b"glTF", 2, 12 + 8 + len(text) + 8 + where, len(text), 0x4E4F534A) + text)
        file.write(struct.pack("<II", where, 0x004E4942) + b"".join(chunks))
