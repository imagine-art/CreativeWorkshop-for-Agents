"""Turn the shapes of a drawing into the lines that a pen or a beam follows, one list for each colour."""
import numpy as np
import shapely
import vpype
import vpype_cli
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Polygon

import artwork
from stop import Stop

FINE = 0.02                     # millimetres that a line may stray from the drawing
JOIN = 0.03                     # line ends that are closer than this are one
PALE = 0.97                     # as light as this counts as paper
MOST_POINTS = 2_000_000


class Line:
    def __init__(self, points, closed):
        self.points, self.closed = np.asarray(points, dtype=float), closed


def _hex(color):
    return "#{:02x}{:02x}{:02x}".format(*color)


def _colour(shape, area):
    """The colour to follow a shape in: that of its line, or that of its fill when the line is white and the fill is not."""
    if shape.stroke and shape.fill and not area.is_empty and shape.fill[1] >= 0.1 and artwork.light(shape.stroke[0]) >= PALE > artwork.light(shape.fill[0]):
        return shape.fill[0]
    return shape.color


def _edges(area):
    return [Line(ring.coords, True) for part in artwork.polygons(area) for ring in (part.exterior, *part.interiors)]


def _cut(line, area, inside=False):
    """What is left of a line outside of an area, or inside of it."""
    shape = LineString(line.points)
    if not area.intersects(shape):
        return [] if inside else [line]
    rest = shape.intersection(area) if inside else shape.difference(area)
    if rest.length > shape.length - 1e-6:
        return [line]
    merged = shapely.line_merge(MultiLineString([part for part in shapely.get_parts(rest) if part.geom_type == "LineString"]))
    return [Line(part.coords, False) for part in shapely.get_parts(merged) if part.length > JOIN]


def _holes(n, lines, areas, tree, solid, ink):
    """[(the shape below, line)]: where a white shape lies on a coloured one, its edge is a hole in that one."""
    below = sorted((solid[k] for k in tree.query(areas[n], predicate="intersects") if solid[k] < n), reverse=True)
    seen = areas[n]
    for m in below:
        if ink[m]:
            # A little larger, because the edge of a hole may touch the edge of what it is cut out of.
            touched = shapely.intersection(areas[m], seen)
            if touched.area:
                yield from ((m, piece) for line in lines for piece in _cut(line, touched.buffer(JOIN / 3), True))
        seen = seen.difference(areas[m])
        if seen.is_empty:
            return


def _hatch(area, spacing, angle):
    """Parallel lines inside of an area. They lie on one grid, so that neighbours of one colour match."""
    flat = affinity.rotate(area, -angle, origin=(0, 0))
    if flat.is_empty:
        return []
    x0, y0, x1, y1 = flat.bounds
    rows = np.arange(np.ceil(y0 / spacing), np.floor(y1 / spacing) + 1) * spacing
    if len(rows) > MOST_POINTS / 10:
        raise Stop("drawing.too-large", "the fill needs too many lines", "use a larger spacing")
    if not len(rows):
        return []
    lines = shapely.linestrings([[(x0 - 1, y), (x1 + 1, y)] for y in rows])
    pieces = [part for part in shapely.get_parts(shapely.get_parts(shapely.intersection(lines, flat))) if part.geom_type == "LineString" and part.length > JOIN]
    return [Line(affinity.rotate(piece, angle, origin=(0, 0)).coords, False) for piece in pieces]


def read(path, folder, scale_to, fill, spacing, angle, hide):
    """({colour: [Line]} in the order of the drawing, (width, height) of the page in millimetres, notes). y points down."""
    try:
        root, names = artwork.simplify(path, folder), artwork.labels(path)
        scale = artwork.MM
        if scale_to:
            scale = scale_to / float(root.get("width"))
        drawing = artwork.Drawing(root, names, scale, FINE)
        shapes = drawing.shapes
        areas = [shape.fill_area(FINE) if shape.fill else Polygon() for shape in shapes]
        areas = [artwork.area_of(area & shape.visible) if shape.visible is not None and not area.is_empty else area for area, shape in zip(areas, shapes)]
        colours = [_colour(shape, area) for shape, area in zip(shapes, areas)]
        for n, shape in enumerate(shapes):                  # only what a white outline leaves of a dark shape is seen
            if colours[n] != shape.color and shape.stroke[1] >= 0.5 and not shape.element.get("paint-order", "").startswith("stroke"):
                areas[n] = artwork.area_of(areas[n] - shape.stroke_area(FINE))
        lines = [_edges(areas[n]) if colours[n] != shape.color else [Line(points, closed) for points, closed in shape.lines(FINE) if len(points) > 1] for n, shape in enumerate(shapes)]
    except ValueError as exc:
        raise Stop("drawing.unreadable", str(exc), "save the drawing again as SVG, with text turned into outlines") from exc
    solid = [n for n, shape in enumerate(shapes) if shape.fill and shape.fill[1] >= 0.5 and not areas[n].is_empty]
    tree = shapely.STRtree([areas[n] for n in solid])
    ink = [artwork.light(colour) < PALE for colour in colours]
    everything = not any(ink)                       # a white drawing on a dark page
    layers, unseen = {}, 0
    for n, shape in enumerate(shapes):
        reach = shapely.union_all([areas[n], *(LineString(line.points) for line in lines[n])]) if lines[n] else areas[n]
        above = [areas[solid[k]] for k in tree.query(reach) if solid[k] > n] if hide and solid and not reach.is_empty else []
        cover = shapely.union_all(above) if above else Polygon()
        if cover.area:
            shapely.prepare(cover)
        if ink[n] or everything:
            found = [piece for line in lines[n] for piece in (_cut(line, cover) if cover.area else [line])]
            layers.setdefault(_hex(colours[n]), []).extend(found)
        elif solid and n in solid:
            for m, line in _holes(n, lines[n], areas, tree, solid, ink):
                layers.setdefault(_hex(colours[m]), []).extend(_cut(line, cover) if cover.area else [line])
        elif lines[n]:
            unseen += 1
        if fill != "none" and shape.fill and shape.fill[1] >= 0.1 and (artwork.light(shape.fill[0]) < PALE or everything):
            area = areas[n].buffer(-spacing / 2)
            area = area.difference(cover) if cover.area else area
            for turn in (angle, angle + 90)[:2 if fill == "cross" else 1]:
                layers.setdefault(_hex(shape.fill[0]), []).extend(_hatch(area, spacing, turn))
    layers = {color: found for color, found in layers.items() if found}
    if sum(len(line.points) for found in layers.values() for line in found) > MOST_POINTS:
        raise Stop("drawing.too-large", "this drawing has more than two million points", "simplify it first, or use a larger spacing")
    notes = list(drawing.notes) + ([f"{unseen} white line{'s were' if unseen > 1 else ' was'} left out"] if unseen else [])
    return layers, tuple(float(side) for side in drawing.page), notes


def _complex(points):
    return points[:, 0] + 1j * points[:, 1]


def _sorted(lines, page, merge):
    """Joined at their ends and in an order with short ways between them. vpype does the work."""
    document = vpype.Document(vpype.LineCollection([_complex(line.points) for line in lines]))
    steps = f"linemerge --tolerance {JOIN} " if merge else ""
    # vpype takes numbers as pixels, and the numbers here are millimetres, so they need no unit.
    document = vpype_cli.execute(f"crop 0 0 {page[0]} {page[1]} {steps}linesimplify --tolerance {FINE / 2} filter --min-length {FINE} linesort", document)
    return [np.column_stack([line.real, line.imag]) for layer in document.layers.values() for line in layer]


def order(lines, page, inner_first):
    """The lines of one colour. For a cutter, holes come before the shape around them, because that falls out."""
    if not inner_first:
        return _sorted(lines, page, True)
    closed = [line for line in lines if len(line.points) > 3 and np.allclose(line.points[0], line.points[-1], atol=JOIN)]
    known = {id(line) for line in closed}
    loose = [line for line in lines if id(line) not in known]
    rings = [Polygon(line.points) for line in closed]
    depth = np.zeros(len(rings), dtype=int)
    if rings:
        inner, outer = shapely.STRtree(rings).query([shapely.Point(line.points[0]) for line in closed], predicate="within")
        for a, b in zip(inner.tolist(), outer.tolist()):
            depth[a] += a != b and rings[a].area < rings[b].area
    out = _sorted(loose, page, True) if loose else []
    for level in sorted(set(depth.tolist()), reverse=True):
        out += _sorted([line for line, at in zip(closed, depth) if at == level], page, False)
    return out
