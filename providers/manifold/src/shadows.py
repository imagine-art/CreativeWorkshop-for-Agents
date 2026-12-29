"""One solid whose shadows are two or three given pictures.

Every picture is pushed through space along its own direction, and the object is what all of them share. This is
the largest object whose shadows stay inside the pictures, so whatever its shadows miss, no other object can add
in the same arrangement.

The object stands on z = 0. The front picture is seen along +y, the side picture from the right along -x, and the
top picture from above, with its lower edge towards the front.
"""
import itertools
import math

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

import artwork
import solid

VIEWS = ("front", "side", "top")
FLAT = {                # turns the object so that a view looks straight down on it: (across, up, towards the viewer)
    "front": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0]], dtype=float),
    "side": np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], dtype=float),
    "top": np.eye(3, 4),
}
GRID = 128              # cells along each side of the small copies that compare arrangements
WORTH = 0.01            # a new arrangement has to keep this much more of the pictures
MOST_PIECES = 400
WHITE = 0.95


def silhouette(path, folder, white="open"):
    """(area, finest detail, notes) of a picture, with y up."""
    areas, tolerance, notes = artwork.read(path, folder)
    if white == "open":
        dark = [area for area in areas if min(area[1]) < WHITE * 255]
        if dark:
            areas = dark
        else:
            notes = [*notes, "The whole picture is white, so its white shapes cast the shadow"]
    area = artwork.join(area for area, _, _ in areas).transform(((1, 0, 0), (0, -1, 0)))
    area = solid.clean(solid.closed(area, tolerance / 4), tolerance)
    if area.is_empty():
        raise ValueError("every shape in this picture is too thin to cast a shadow")
    return area, tolerance, notes


def _extent(area):
    x0, y0, x1, y1 = area.bounds()
    return x1 - x0, y1 - y0


def _fit(area, width, height):
    """The area moved and stretched into a box whose lower left corner is 0, 0."""
    x0, y0, x1, y1 = area.bounds()
    across, up = width / (x1 - x0), height / (y1 - y0)
    return area.transform(((across, 0, -x0 * across), (0, up, -y0 * up)))


def _mirror(area):
    return area.transform(((-1, 0, 0), (0, 1, 0)))


def _turn(area, quarters):
    """Whole quarter turns, without the rounding of a rotation by an angle."""
    c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[quarters % 4]
    return area.transform(((c, -s, 0), (s, c, 0)))


def _cells(area):
    """The area on a small grid: cells[across, up]."""
    unit = _fit(area, GRID, GRID)
    centers = np.arange(GRID) + 0.5
    inside = np.zeros((GRID, GRID), dtype=int)
    for edge in unit.to_polygons():
        start = np.asarray(edge, dtype=float)
        for (x0, y0), (x1, y1) in zip(start, np.roll(start, -1, axis=0)):
            if y0 == y1:
                continue
            rows = np.nonzero((centers >= min(y0, y1)) & (centers < max(y0, y1)))[0]
            crossing = x0 + (centers[rows] - y0) * (x1 - x0) / (y1 - y0)
            inside[:, rows] += np.where(centers[:, None] > crossing, 1 if y1 > y0 else -1, 0)
    return inside != 0


def _kept(front, side, top):
    """The smallest share of a picture that is left, and the mean share, from the small copies."""
    f, s, t = (cells.astype(float) for cells in (front, side, top))
    left = [front & (t @ s > 0), side & (t.T @ f > 0), top & (f @ s.T > 0)]
    shares = [part.sum() / max(whole.sum(), 1) for part, whole in zip(left, (front, side, top))]
    return min(shares), sum(shares) / 3


def arrange(pictures):
    """Mirror and turn three pictures so that they cost each other the least. Returns the pictures and what was done.

    With two pictures nothing is gained: they only meet along one direction, which mirroring does not change.
    """
    cells = {(name, 0): _cells(pictures[name]) for name in VIEWS}
    cells.update({(name, 1): cells[name, 0][::-1] for name in ("front", "side")})
    cells.update({("top", turn): _cells(_turn(pictures["top"], turn)) for turn in (1, 2, 3)})
    scores = {}
    for front, side, top in itertools.product((0, 1), (0, 1), range(4)):
        worst, mean = _kept(cells["front", front], cells["side", side], cells["top", top])
        scores[front, side, top] = (worst + mean) / 2
    best = max(scores, key=lambda key: (round(scores[key], 6), -sum(key)))
    if scores[best] < scores[0, 0, 0] + WORTH:
        return pictures, {}
    front, side, top = best
    done, changed = {}, dict(pictures)
    for name, flip in (("front", front), ("side", side)):
        if flip:
            changed[name], done[name] = _mirror(pictures[name]), "mirrored"
    if top:
        changed["top"], done["top"] = _turn(pictures["top"], top), f"turned {90 * top} degrees"
    return changed, done


def place(pictures, size):
    """The pictures in millimetres, matching where they meet, the object's size, and the stretch of the top picture."""
    width, height = _extent(pictures["front"])
    width, height, stretch = width / height, 1.0, 1.0
    if "side" in pictures:
        across, up = _extent(pictures["side"])
        depth = across / up
        if "top" in pictures:
            across, up = _extent(pictures["top"])
            stretch = (width / across) / (depth / up)
    else:
        across, up = _extent(pictures["top"])
        depth = up * width / across
    scale = size / max(width, depth, height)
    width, depth, height = width * scale, depth * scale, height * scale
    boxes = {"front": (width, height), "side": (depth, height), "top": (width, depth)}
    return {name: _fit(area, *boxes[name]) for name, area in pictures.items()}, (width, depth, height), stretch


def _back(name):
    """From the plane of a picture into space, the opposite of FLAT."""
    turn = FLAT[name][:, :3].T
    return np.hstack([turn, np.zeros((3, 1))])


def shared(pictures, box):
    """What all pictures have in common once each is pushed through the whole object."""
    reach = max(box)
    beams = [Manifold.extrude(area, 4 * reach).translate((0, 0, -2 * reach)).transform(_back(name))
             for name, area in pictures.items()]
    return Manifold.batch_boolean(beams, OpType.Intersect)


def cast(body, name):
    """The exact shadow of a solid in one of the views."""
    return body.transform(FLAT[name]).project()


def needed(pieces, names, fine):
    """Leave out loose pieces, the smallest first, while the others still cast every shadow without them."""
    pieces = sorted(pieces, key=lambda piece: piece.volume())
    if len(pieces) > MOST_PIECES:
        return pieces
    casts = {name: [cast(piece, name) for piece in pieces] for name in names}
    keep = list(range(len(pieces)))
    for index in range(len(pieces)):
        others = [i for i in keep if i != index]
        if others and all(_covered(casts[name][index], [casts[name][i] for i in others], fine) for name in names):
            keep = others
    return [pieces[i] for i in keep]


def _covered(area, others, fine):
    bare = area - artwork.join(others)
    return bare.is_empty() or solid.clean(bare, fine).is_empty()


def plate(body, box, depth):
    """A slab under the object. It reaches a little into it, so that round letters stand on more than a line."""
    width, across, height = box
    margin, sink = 0.05 * max(width, across), min(0.01 * height, depth / 2)
    slab = Manifold.cube((width + 2 * margin, across + 2 * margin, depth + sink))
    return body + slab.translate((-margin, -margin, -depth))


def _path(area):
    return "".join("M" + "L".join(f"{x:.3f} {-y:.3f}" for x, y in edge) + "Z" for edge in area.to_polygons())


def sheet(path, pictures, shadows, box, fine):
    """An SVG with every measured shadow side by side, and in red what is missing from the picture."""
    gap = 0.12 * max(box)
    left, parts = gap, []
    tall = max(_extent(area)[1] for area in pictures.values())
    for name, area in pictures.items():
        lost = solid.clean(area - shadows[name], fine)     # without the slivers that rounding leaves
        parts.append(f'<g id="{name}" transform="translate({left:.3f} {gap + tall:.3f})">'
                     f'<path class="shadow" fill="#1c1c22" fill-rule="evenodd" d="{_path(shadows[name])}"/>'
                     + (f'<path class="missing" fill="#e5383b" fill-rule="evenodd" d="{_path(lost)}"/>'
                        if not lost.is_empty() else "") + "</g>")
        left += _extent(area)[0] + gap
    height = tall + 2 * gap
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{left:.3f}mm" height="{height:.3f}mm" '
                f'viewBox="0 0 {left:.3f} {height:.3f}"><rect width="100%" height="100%" fill="#ffffff"/>'
                + "".join(parts) + "</svg>\n")


def share(area, shadow):
    """How much of a picture is in the shadow, in percent, rounded down so that 100 means all of it."""
    return math.floor(min((area ^ shadow).area() / area.area(), 1) * 1000 + 1e-3) / 10
