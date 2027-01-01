"""Turn flat artwork into a cookie cutter and a stamp for the lines inside it. All lengths are millimetres."""
from manifold3d import CrossSection, JoinType, Manifold, OpType

import artwork
import solid

SOFT = 1.0          # corners get this radius: dough tears in sharp ones
SLIM = 5.0          # dough narrower than this tends to break
RIM = (4.0, 2.4)    # width and height of the flat rim that the hand presses on
SHARP = 4.0         # the wall thins out over this height below the cutting edge
LOOSE = 0.6         # room between the stamp and the cutter
PLATE, RIDGE = 3.0, 2.5     # thickness of the stamp and height of its lines
APART = 6.0         # between the two on the printer's plate


def _grown(shape, by):
    return shape.offset(by, JoinType.Round, 2.0, 96)


def outline(whole, border, fine):
    """One closed line around everything, with corners that dough can follow."""
    shape = solid.plate(solid.outer(whole), "contour", border, fine)
    shape = _grown(_grown(shape, SOFT), -SOFT)                  # inner corners
    rounded = _grown(_grown(shape, -SOFT), SOFT)                # outer corners
    # A narrow stem can disappear without splitting the outline. Keep it if rounding reaches past the corner radius.
    if len(rounded.decompose()) == 1 and (shape - _grown(rounded, SOFT)).is_empty():
        shape = rounded
    return solid.clean(solid.outer(shape), fine)


def slim(shape):
    """Whether a part of the cookie is so narrow that it may break off."""
    lost = shape - _grown(_grown(shape, -SLIM / 2), SLIM / 2 + 0.05)
    return any(part.area() > SLIM ** 2 / 2 for part in lost.decompose())


def cutter(shape, height, wall, edge, fine):
    """A rim to press on, a wall, and a thin edge on top. The inside is straight, so the cookie has the size of the shape."""
    tiers = [(wall + RIM[0], RIM[1]), (wall, height - SHARP), ((wall + edge) / 2, height - SHARP / 2), (edge, height)]
    body = Manifold.batch_boolean([solid.extrude(solid.clean(solid.outer(_grown(shape, wide)), fine), 0, top) for wide, top in tiers], OpType.Add)
    return body - solid.extrude(shape, -1, height + 1)


def ridges(areas, shape, style, line, fine):
    """What the stamp presses into the dough, a little inside its own edge."""
    if style == "shapes":
        lowest = min(layer for _, _, layer in areas)
        drawn = artwork.join(area for area, _, layer in areas if layer > lowest)
    else:
        colors = {}
        for area, color, _ in areas:
            colors.setdefault(color, []).append(area)
        rings = []
        for parts in colors.values():
            area = solid.closed(artwork.join(parts), fine)
            rings.append(_grown(area, line / 2) - _grown(area, -line / 2))
        drawn = artwork.join(rings)
        drawn = _grown(_grown(drawn, line / 2), -line / 2)      # both sides of a thin stroke become one line
    drawn = drawn ^ _grown(shape, -LOOSE - line / 2)
    # Lines thinner than a printer can draw would only leave crumbs.
    kept = [part for part in drawn.decompose() if not part.offset(-0.2, JoinType.Miter).is_empty()]
    return solid.clean(artwork.join(kept), fine) if kept else CrossSection()


def stamp(shape, drawn, fine):
    plate = solid.clean(_grown(shape, -LOOSE), fine)
    # The lines begin inside the plate, so that both are one solid.
    return solid.extrude(plate, 0, PLATE) + solid.extrude(drawn, PLATE / 2, PLATE + RIDGE)


def beside(first, second):
    """Both on the printer's plate, side by side around the middle."""
    a, b = first.bounding_box(), second.bounding_box()
    wide = a[3] - a[0] + APART + b[3] - b[0]
    return (first.translate((-wide / 2 - a[0], 0, 0)), second.translate((wide / 2 - b[3], 0, 0)))
