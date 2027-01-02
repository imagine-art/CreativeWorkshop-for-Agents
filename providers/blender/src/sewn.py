"""Products that are sewn: a shirt and two bags. They are cut to the sizes in which they are made, and their folds come from how fabric falls."""
import math

import bmesh
import bpy
import numpy as np
from PIL import Image, ImageDraw

import cloth
from products import DARK, _block, _place, skin

COTTON = 241, 235, 222          # not bleached
SPACING = 0.0125                # between the corners of the fabric


def _within(x, z, width, height):
    """The outline of an area of this size around a place."""
    corners = [(x + a * width / 2, z + b * height / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    return cloth.along(corners, SPACING)


def _shirt(artwork):
    """A shirt in size M, 20 by 29 inches, sewn from a front and a back around a body that is then taken out."""
    fabric, neck, shoulder = {"rough": 0.95}, 0.088, 0.742
    ratio = artwork.shape(0.5, 3, 1)
    width = min(0.305, 0.38 * ratio)            # a print is up to 12 inches wide and starts 2.5 inches below the collar
    height, top = width / ratio, 0.573
    drawn, plain = artwork.skin("artwork", width, height, **fabric), skin("collar", artwork.colour, **fabric)
    side = [(0.254, 0), (0.254, 0.476), (0.334, 0.432), (0.424, 0.574), (0.235, 0.700), (0.107, 0.7365), (neck, shoulder)]
    half, hem = cloth.along(side, SPACING), cloth.along([(-0.254, 0), (0.254, 0)], SPACING)
    mesh, rims = bmesh.new(), []
    for y, drop in ((-0.17, 0.085), (0.17, 0.022)):         # the front has the deeper neckline
        arcs = [[(reach * math.cos(angle), level - deep * math.sin(angle)) for angle in np.linspace(0, math.pi, 27)]
                for reach, level, deep in ((neck, shoulder, drop), (0.107, 0.7365, drop + 0.0145))]
        outline = [*half, *arcs[0], *((-x, z) for x, z in half[:0:-1]), *hem]
        areas = [(2, arcs[0] + arcs[1][::-1])]
        if y < 0:
            areas.append((1, _within(0, top - height / 2, width, height)))
        rims.append((outline, cloth.cut(mesh, outline, y, SPACING, areas)))
    behind = {(round(x, 6), round(z, 6)): corner for (x, z), corner in zip(*rims[1])}
    seams = []
    for (x, z), corner in zip(*rims[0]):
        x, z = round(x, 6), round(z, 6)
        cuff = (abs(x) - 0.334) / 0.090          # the end of the sleeve stays open, and so does the hem
        if (x, z) in behind and (z > 0 or abs(x) > 0.253) and not (0.02 < cuff < 0.98 and abs(z - 0.432 - 0.142 * cuff) < 0.001):
            seams.append((corner, behind[x, z]))
    mesh = cloth.drape(mesh, seams, _body(), 60, keep=True)
    band = cloth.part(mesh, 2)
    stitches = [[(-0.254, z), (0.254, z)] for z in (0.019, 0.025)]
    for way in (-1, 1):
        stitches += [[(way * x, z) for x, z in line] for line in (
            [(0.317, 0.4412), (0.407, 0.5837)], [(0.312, 0.4438), (0.402, 0.5866)],
            [(0.235 - 0.026 * math.sin(math.pi * far) + 0.019 * far, 0.700 - 0.224 * far) for far in np.linspace(0, 1, 20)])]
    body = cloth.stitched("cotton", artwork, (0.848, shoulder), stitches, [[(way * x, z) for x, z in side[:6]] for way in (-1, 1)], **fabric)
    cloth.finish(_place("shirt", mesh, [body, drawn], 80), 0.0014, -1)
    cloth.finish(_place("collar", band, [plain], 80), 0.0030, 0.2)
    _stand()
    return -12, 5


def _stand():
    """Put the finished product on the ground, straps and seams included."""
    bpy.context.view_layer.update()
    seen, things = bpy.context.evaluated_depsgraph_get(), bpy.context.scene.objects
    low = min((thing.matrix_world @ corner.co).z for thing in things for corner in thing.evaluated_get(seen).data.vertices)
    for thing in things:
        thing.location.z -= low


def _body():
    """Someone to wear the shirt: a chest, a neck, shoulders that slope and arms a little away from the sides."""
    levels = -0.10, 0.15, 0.30, 0.45, 0.56, 0.62, 0.66
    wide, deep = (0.176, 0.172, 0.178, 0.186, 0.172, 0.130, 0.085), (0.120, 0.114, 0.120, 0.128, 0.108, 0.085, 0.066)
    balls = [((0, 0, level), (np.interp(level, levels, wide), np.interp(level, levels, deep), 0.05)) for level in np.arange(-0.1, 0.67, 0.03)]
    balls += [((0, 0.012, level), (0.060, 0.060, 0.030)) for level in np.arange(0.66, 0.8, 0.02)]
    for way in (-1, 1):
        balls += [((way * x, 0.008, 0.6795 - 0.3133 * x), (0.045,) * 3) for x in np.linspace(0.04, 0.19, 8)]
        balls += [((way * (0.18 + 0.19 * far), 0, 0.60 - 0.17 * far), (0.048 - 0.005 * far,) * 3) for far in np.linspace(0, 1, 16)]
    return cloth.figure("body", balls)


def _tote(artwork):
    """A cotton bag of 15 by 16 inches with straps one inch wide, sewn on three sides, a little filled and hanging by its straps."""
    width, height, apart, strap, sewn_on = 0.381, 0.406, 0.090, 0.0254, 0.045
    fabric = {"rough": 0.95}
    if artwork.bare and artwork.free and artwork.colour == (255, 255, 255):
        artwork.colour = COTTON
    ratio = artwork.shape(0.6, 1.6, 1)
    wide = min(0.280, 0.290 * ratio)
    high, middle = wide / ratio, 0.180
    drawn = artwork.skin("artwork", wide, high, **fabric)
    turn = [(width / 2 - 0.010 + 0.010 * math.cos(angle), 0.010 - 0.010 * math.sin(angle)) for angle in np.linspace(0, math.pi / 2, 4)]
    corners = [(width / 2, height), *turn, *((-x, z) for x, z in turn[::-1]), (-width / 2, height)]
    outline = cloth.along([*corners, corners[0]], SPACING)
    mesh = bmesh.new()
    rims = [cloth.cut(mesh, outline, y, SPACING, [(1, _within(0, middle, wide, high))] if y < 0 else ()) for y in (-0.018, 0.018)]
    seams = [pair for pair, (x, z) in zip(zip(*rims), outline) if abs(x) > width / 2 - 1e-6 or z < 0.0101]
    for corner in mesh.verts:           # sewn from the start, and a little open
        corner.co.y *= max(0, 1 - (2 * corner.co.x / width) ** 2) * min(1, corner.co.z / 0.05)
    bmesh.ops.weld_verts(mesh, targetmap={far: near for near, far in seams})
    held = [corner for corner in mesh.verts if corner.co.z > height - 0.028]            # the hem is folded and stiff
    filling = cloth.figure("filling", [((x, 0, z), (0.05, 0.030, 0.05)) for x in np.linspace(-0.1, 0.1, 7) for z in np.linspace(0.085, 0.2, 5)])
    mesh = cloth.drape(mesh, [], filling, 50, 5, held, bend=1.0)
    cloth.smooth(mesh, [corner for corner in mesh.verts if abs(corner.co.x) > 0.155 and corner.co.z < height - 0.06], 8)
    stitches = [[(-width / 2, z), (width / 2, z)] for z in (height - 0.025, height - 0.003)]
    body = cloth.stitched("canvas", artwork, (width, height), stitches, [corners], **fabric)
    long, web = 0.70, None
    for way in (-1, 1):
        ends = []
        for x in (-apart, apart):
            near = [corner.co.y for corner in mesh.verts if abs(corner.co.x - x) < 0.02 and abs(corner.co.z - height + 0.02) < 0.03 and corner.co.y * way > 0]
            ends.append(np.array((x, np.mean(near) + way * 0.0028, height)))
        web = web or cloth.webbing("strap", artwork, artwork.colour, strap, long, [(0.002, 0.026), (long - 0.026, long - 0.002)])
        down, side = np.array((0, 0, sewn_on)), (0, way, 0)
        peak = (0, way * 0.012, height + 0.235), (0.060, 0, 0), (0, way * 0.35, 1)
        cloth.ribbon("strap", [(ends[0] - down, (0, 0, 0.015), side), (ends[0], (0, 0, 0.09), side), peak,
                               (ends[1], (0, 0, -0.09), side), (ends[1] - down, (0, 0, -0.015), side)], strap, 0.0022, web)
    cloth.finish(_place("tote", mesh, [body, drawn], 80), 0.0012, -1)
    _stand()
    return 16, 7


def _duffel(artwork):
    """A sports bag, 20 inches long between its seams and 11 inches high: a round body with a zip on top, piping at both ends, and
    straps that run all the way round and end in a grip."""
    long, radius, strap, apart, zipper = 0.50, 0.140, 0.038, 0.115, 0.10
    fabric, dark = {"rough": 0.7}, DARK if sum(artwork.colour) > 240 else "#5b5864"
    ratio = artwork.shape(0.7, 3, 1.1)
    wide = min(0.182, 0.170 * ratio)
    high = wide / ratio
    drawn, body = artwork.skin("artwork", wide, high, **fabric), skin("fabric", artwork.colour, **fabric)
    # A round body, whose lines run along the edges of the design, the straps and the zip. A quarter turn leads from the front to the top.
    middle, half, top = 0.12, high / 2 / radius, math.pi / 2
    xs = sorted({way * x for way in (-1, 1) for x in (long / 2, apart + strap / 2, apart - strap / 2, wide / 2)})
    xs = [*(x for x, _ in cloth.along([(x, 0) for x in xs], 0.011)), long / 2]
    borders = middle - half, middle + half, top - zipper, top + zipper, middle - half + math.tau
    turns = [turn for turn, _ in cloth.along([(turn, 0) for turn in borders], 0.011 / radius)]
    mesh = bmesh.new()
    flat = mesh.loops.layers.uv.new("UVMap")
    rows = [[mesh.verts.new((x, -radius * math.cos(turn), radius * math.sin(turn))) for x in xs] for turn in turns]
    for turn, above, low, high_ in zip(turns, [*turns[1:], turns[0] + math.tau], rows, [*rows[1:], rows[0]]):
        for step, (x, after) in enumerate(zip(xs, xs[1:])):
            face = mesh.faces.new([low[step], low[step + 1], high_[step + 1], high_[step]])
            spots, here, level = ((x, turn), (after, turn), (after, above), (x, above)), abs(x + after) / 2, (turn + above) / 2
            if abs(level - top) < zipper:
                face.material_index, places = 3, [(a / long + 0.5, (b - top) / zipper / 2 + 0.5) for a, b in spots]
            elif abs(here - apart) < strap / 2:
                face.material_index, places = 2, [((abs(a) - apart) / strap + 0.5, b / math.tau) for a, b in spots]
            elif here < wide / 2 and abs(level - middle) < half:
                face.material_index, places = 1, [(a / wide + 0.5, (b - middle) / half / 2 + 0.5) for a, b in spots]
            else:
                places = [(0, 0)] * 4
            for corner, place in zip(face.loops, places):
                corner[flat].uv = place
    for way, step in ((-1, 0), (1, -1)):
        outer = [row[step] for row in rows]
        for share in (*np.linspace(1, 0.1, 11)[1:], 0):
            inner = [mesh.verts.new((way * long / 2, row[step].co.y * share, row[step].co.z * share)) for row in rows[:len(rows) if share else 1]]
            for number in range(len(rows)):
                mesh.faces.new([outer[number - 1], outer[number], *([inner[number], inner[number - 1]] if share else inner)][::-way])
            outer = inner
    mesh.verts.index_update()
    rims = [[row[step].index for row in rows] for step in (0, -1)]
    floor = bpy.data.objects.new("floor", bpy.data.meshes.new("floor"))
    floor.data.from_pydata([(x, y, -radius - 0.004) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [], [(0, 1, 2, 3)])
    bpy.context.scene.collection.objects.link(floor)
    mesh = cloth.drape(mesh, [], floor, 45, 5, mass=0.08, stiff=30, bend=1.0, air=60)
    cloth.smooth(mesh, [corner for corner in mesh.verts if abs(corner.co.x) > apart + 0.04], 20)
    mesh.verts.ensure_lookup_table()
    web = cloth.webbing("webbing", artwork, dark, strap, 0.9)
    for rim in rims:
        cloth.cord("piping", [mesh.verts[number].co for number in rim], 0.0028, skin("piping", dark, 0.6))
    low, tall = (choose(corner.co.z for corner in mesh.verts) for choose in (min, max))
    ends = {}
    for way in (-1, 1):         # where the straps leave the body to become the grip
        for x in (-apart, apart):
            near = [corner.co for corner in mesh.verts if abs(corner.co.x - x) < 0.012 and corner.co.y * way > 0]
            close = sorted((abs(spot.z - low - (tall - low) * 0.8), *spot) for spot in near)
            ends[way, x] = np.mean(close[:4], 0)[1:] + (0, way * 0.003, 0)
    bands, closing = cloth.part(mesh, 2), cloth.part(mesh, 3)
    cloth.finish(_place("body", mesh, [body, drawn], 50), 0.0015, -1)
    cloth.finish(_place("straps", bands, [web], 50), 0.0022, 1)
    cloth.finish(_place("zip", closing, [_teeth(artwork, long)], 50), 0.0012, 1)
    peak = tall + 0.115
    for way in (-1, 1):
        cloth.ribbon("strap", [(ends[way, -apart], (0, -way * 0.03, 0.05), (0, way, 0.6)), ((-0.055, way * 0.012, peak), (0.045, 0, 0.006), (0, way * 0.8, 1)),
                               ((0.055, way * 0.012, peak), (0.045, 0, -0.006), (0, way * 0.8, 1)), (ends[way, apart], (0, way * 0.03, -0.05), (0, way, 0.6))],
                     strap * 0.8, 0.0024, web)
    _place("grip", _block((-0.058, -0.024, peak - 0.014), (0.058, 0.024, peak + 0.016), 0.012, 4), [skin("grip", dark, 0.9)])
    _stand()
    return -24, 10


def _teeth(artwork, long):
    """A closed zip: dark tape with a row of teeth."""
    sheet = Image.new("RGB", (2048, 112), DARK)
    pen, wide = ImageDraw.Draw(sheet), 2048 * 0.0025 / long
    for number in range(int(2048 / wide)):
        up = 6 if number % 2 else -6
        pen.rectangle((number * wide, 42 + up, (number + 0.75) * wide, 70 + up), (118, 116, 126))
    sheet.save(f"{artwork.folder}/zip.png")
    return skin("zip", rough=0.45, picture=f"{artwork.folder}/zip.png")


PRODUCTS = {"shirt": _shirt, "tote": _tote, "duffel": _duffel}
