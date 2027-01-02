"""Fabric for products that are sewn. Flat pieces are cut out, sewn together around a body and fall into place, so their folds are real ones."""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from PIL import Image, ImageColor, ImageDraw, ImageFilter

import products

LONG = "long"       # how long each edge of the fabric was when it was cut


def along(corners, spacing):
    """Places at even distances along a line through these corners, without the last one."""
    places = []
    for start, end in zip(corners, corners[1:]):
        count = max(1, round(math.dist(start, end) / spacing))
        places += [tuple(np.add(start, np.subtract(end, start) * step / count)) for step in range(count)]
    return places


def _within(places, outline):
    """Which of these places are inside the closed outline."""
    x, z = np.asarray(places, float).T[:, :, None]
    start, end = np.asarray(outline, float), np.roll(outline, -1, 0)
    level = end[:, 1] - start[:, 1]
    crossing = start[:, 0] + (z - start[:, 1]) * (end[:, 0] - start[:, 0]) / np.where(level, level, 1)
    return (((start[:, 1] > z) != (end[:, 1] > z)) & (x < crossing)).sum(1) % 2 == 1


def cut(mesh, outline, y, spacing, areas=()):
    """Cut a piece of fabric with this outline of (x, z). Areas inside have a closed outline each, and
    the number of the material for their faces. Returns the rim."""
    lines = [outline, *(area for _, area in areas)]
    fixed = [place for line in lines for place in line]
    low, high = np.min(outline, 0), np.max(outline, 0)
    rows = np.arange(low[1], high[1], spacing * math.sqrt(0.75))
    inner = np.array([(x + row % 2 * spacing / 2, z) for row, z in enumerate(rows) for x in np.arange(low[0], high[0], spacing)])
    far = np.min(np.hypot(*(inner[:, None] - np.array(fixed)[None]).transpose(2, 0, 1)), 1) > spacing * 0.6
    inner = inner[_within(inner, outline) & far]
    edges, start = [], len(outline)
    for _, area in areas:
        edges += [(start + step, start + (step + 1) % len(area)) for step in range(len(area))]
        start += len(area)
    places, _, faces, spots, *_ = delaunay_2d_cdt([Vector(place) for place in (*fixed, *map(tuple, inner))], edges, [list(range(len(outline)))], 1, 1e-6)
    verts = [mesh.verts.new((place.x, y, place.y)) for place in places]
    where = {first: number for number, spot in enumerate(spots) for first in spot}
    faces = [face if y < 0 else face[::-1] for face in faces]
    middles = np.array([np.mean([places[corner] for corner in face], 0) for face in faces])
    kinds = sum((kind * _within(middles, area) for kind, area in areas), np.zeros(len(faces), int))
    flat = mesh.loops.layers.uv.verify()
    frames = {0: (low, high), **{kind: (np.min(area, 0), np.max(area, 0)) for kind, area in areas}}        # a picture fills its own area
    for corners, kind in zip(faces, kinds):
        face = mesh.faces.new([verts[corner] for corner in corners])
        face.material_index = int(kind)
        first, last = frames[int(kind)]
        for loop, corner in zip(face.loops, corners):
            loop[flat].uv = np.subtract(places[corner], first) / (last - first)
    return [verts[where[number]] for number in range(len(outline))]


def drape(mesh, seams, body, frames, sewn=25, held=(), mass=0.12, stiff=25, bend=0.1, air=0, keep=False):
    """Sew these pairs of corners together around a body and let the fabric fall. Returns the finished shape, without the body, and
    if asked with the size in which it was cut."""
    scene = bpy.context.scene
    if keep:
        long = mesh.edges.layers.float.new(LONG)
        for edge in mesh.edges:
            edge[long] = edge.calc_length()
    for pair in seams:
        mesh.edges.new(pair)
    mesh.verts.index_update()
    seams, held = [(first.index, second.index) for first, second in seams], [corner.index for corner in held]
    data = bpy.data.meshes.new("fabric")
    mesh.to_mesh(data)
    mesh.free()
    thing = bpy.data.objects.new("fabric", data)
    scene.collection.objects.link(thing)
    body.modifiers.new("body", "COLLISION")
    body.collision.thickness_outer, body.collision.cloth_friction = 0.003, 8
    cloth = thing.modifiers.new("cloth", "CLOTH")
    feel, touch = cloth.settings, cloth.collision_settings
    feel.quality, feel.mass, feel.air_damping = 6, mass, 1.5
    feel.tension_stiffness = feel.compression_stiffness = stiff
    feel.shear_stiffness, feel.bending_stiffness = 8, bend
    feel.use_sewing_springs, feel.sewing_force_max = True, 12
    if held:                    # these corners stay where they are
        thing.vertex_groups.new(name="held").add(held, 1.0, "REPLACE")
        feel.vertex_group_mass = "held"
    if air:                     # filled, like a bag that is packed
        feel.use_pressure, feel.uniform_pressure_force = True, air
    touch.collision_quality, touch.distance_min = 3, 0.003
    scene.frame_start, scene.frame_end = 1, frames
    cloth.point_cache.frame_start, cloth.point_cache.frame_end = 1, frames
    for pull, frame in ((0, 1), (0, sewn), (-9.81, sewn + 10)):         # sewn first, only then it falls
        scene.gravity = 0, 0, pull
        scene.keyframe_insert("gravity", frame=frame)
    for frame in range(1, frames + 1):
        scene.frame_set(frame)
    fallen = bpy.data.meshes.new_from_object(thing.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    for done in (thing, body):
        bpy.data.objects.remove(done)
    mesh = bmesh.new()
    mesh.from_mesh(fallen)
    bpy.data.meshes.remove(fallen)
    mesh.verts.ensure_lookup_table()
    seams = [(mesh.verts[first], mesh.verts[second]) for first, second in seams]
    for first, second in seams:
        second.co = (first.co + second.co) / 2
    bmesh.ops.weld_verts(mesh, targetmap=dict(seams))
    for _ in range(6):          # takes out the small bumps, but moves nothing sideways, which would bend the print
        mesh.normal_update()
        moves = [(corner.normal, sum((edge.other_vert(corner).co for edge in corner.link_edges), Vector()) / len(corner.link_edges) - corner.co)
                 for corner in mesh.verts]
        for corner, (way, move) in zip(mesh.verts, moves):
            corner.co += way * move.dot(way) * 0.5
    bmesh.ops.delete(mesh, geom=[edge for edge in mesh.edges if not edge.link_faces], context="EDGES")
    if keep:
        _regain(mesh)
    return mesh


def _regain(mesh):
    """Give the fabric the size again in which it was cut. The fall squeezes it, and on each computer in other places, but cotton folds
    instead, and a print on it keeps its shape."""
    long, count = mesh.edges.layers.float[LONG], len(mesh.verts)
    mesh.verts.index_update()
    edges = [edge for edge in mesh.edges if edge[long] > 0]
    first, second = np.array([[corner.index for corner in edge.verts] for edge in edges]).T
    lengths, places = np.array([edge[long] for edge in edges]), np.array([corner.co for corner in mesh.verts])
    shared = np.bincount(np.r_[first, second], minlength=count).clip(1)[:, None]
    for _ in range(600):        # each edge pulls or pushes both its ends
        ways = places[second] - places[first]
        away = np.linalg.norm(ways, axis=1)
        ways *= ((away - lengths) / away.clip(1e-9) / 2)[:, None]
        places += 1.6 / shared * np.stack([np.bincount(first, way, count) - np.bincount(second, way, count) for way in ways.T], 1)
    for corner, place in zip(mesh.verts, places):
        corner.co = place
    mesh.edges.layers.float.remove(long)


def figure(name, balls):
    """A soft body grown together from round ones, each given with its place and its size."""
    ball = bmesh.new()
    bmesh.ops.create_uvsphere(ball, u_segments=24, v_segments=14, radius=1)
    spots = np.array([corner.co for corner in ball.verts])
    faces = [[corner.index for corner in face.verts] for face in ball.faces]
    ball.free()
    data = bpy.data.meshes.new(name)
    data.from_pydata(np.concatenate([spots * size + place for place, size in balls]).tolist(), [],
                     [[corner + number * len(spots) for corner in face] for number in range(len(balls)) for face in faces])
    thing = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(thing)
    grown = thing.modifiers.new("grown", "REMESH")
    grown.mode, grown.voxel_size = "VOXEL", 0.016
    soft = thing.modifiers.new("soft", "SMOOTH")
    soft.iterations, soft.factor = 7, 0.6
    thing.data = bpy.data.meshes.new_from_object(thing.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    thing.modifiers.clear()
    bpy.data.meshes.remove(data)
    return thing


def stitched(name, artwork, size, stitches, seams, **look):
    """Fabric in the colour of the product with its stitches, two dashes to a centimetre, and with a shade where two pieces meet."""
    sharp, (width, height) = 2048 / size[0], size
    spot = (lambda place: ((place[0] + width / 2) * sharp, (height - place[1]) * sharp))
    shade = Image.new("L", (2048, round(height * sharp)), 0)
    pen = ImageDraw.Draw(shade)
    for line in seams:
        pen.line([spot(place) for place in line], 120, round(0.004 * sharp), "curve")
    for line in stitches:
        pen.line([spot(place) for place in line], 70, round(0.003 * sharp), "curve")
    shade = shade.filter(ImageFilter.GaussianBlur(0.0016 * sharp))
    pen = ImageDraw.Draw(shade)
    for line in stitches:
        dots = along(line, 0.0015)
        for step in range(0, len(dots) - 2, 3):
            pen.line([spot(dots[step]), spot(dots[step + 2])], 150, max(1, round(0.0008 * sharp)))
    dark = products.darker(artwork.colour)
    sheet = Image.composite(Image.new("RGB", shade.size, dark), Image.new("RGB", shade.size, tuple(artwork.colour)), shade)
    path = f"{artwork.folder}/{name}.png"
    sheet.save(path)
    return products.skin(name, picture=path, **look)


def smooth(mesh, corners, times):
    """Even out these corners."""
    for _ in range(times):
        bmesh.ops.smooth_vert(mesh, verts=corners, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)


def cord(name, places, radius, material):
    """A closed round cord through these places."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions, curve.bevel_depth, curve.bevel_resolution = "3D", radius, 4
    line = curve.splines.new("POLY")
    line.points.add(len(places) - 1)
    line.use_cyclic_u = True
    for point, place in zip(line.points, places):
        point.co = (*place, 1)
    drawn = bpy.data.objects.new(name, curve)
    data = bpy.data.meshes.new_from_object(drawn)
    bpy.data.objects.remove(drawn)
    data.shade_smooth()
    data.materials.clear()
    data.materials.append(material)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, data))


def finish(thing, thick, side):
    """Smooth fabric of this thickness, on the inner side (-1), on the outer side (1) or on both."""
    mesh = bmesh.new()
    mesh.from_mesh(thing.data)
    firm, still = mesh.edges.layers.float.new("crease_edge"), mesh.verts.layers.float.new("crease_vert")
    for edge in mesh.edges:     # the border of the design and the seams of a flat bag stay clean lines
        if len(edge.link_faces) == 2 and (edge.link_faces[0].material_index != edge.link_faces[1].material_index or edge.calc_face_angle() > 1.7):
            edge[firm] = 1
    for corner in mesh.verts:   # and so do its corners
        ways = [(edge.other_vert(corner).co - corner.co).normalized() for edge in corner.link_edges if edge[firm]]
        corner[still] = len(ways) == 2 and ways[0].dot(ways[1]) > -0.6
    mesh.to_mesh(thing.data)
    mesh.free()
    thing.modifiers.clear()
    fine = thing.modifiers.new("fine", "SUBSURF")
    fine.levels = fine.render_levels = 1
    fine.uv_smooth = "PRESERVE_BOUNDARIES"
    wall = thing.modifiers.new("wall", "SOLIDIFY")
    wall.thickness, wall.offset = thick, side


def ribbon(name, spots, wide, thick, material):
    """A flat strap through these places, each given with the way it runs there and the side it shows."""
    line = []
    for (start, away, side), (end, into, turned) in zip(spots, spots[1:]):
        start, away, side, end, into, turned = map(np.array, (start, away, side, end, into, turned))
        for share in np.linspace(0, 1, 13)[bool(line):]:
            a, b, c, d = (1 - share) ** 3, 3 * share * (1 - share) ** 2, 3 * share ** 2 * (1 - share), share ** 3
            place = a * start + b * (start + away) + c * (end - into) + d * end
            course = 3 * ((1 - share) ** 2 * away + 2 * share * (1 - share) * (end - into - start - away) + share ** 2 * into)
            line.append((place, course / np.linalg.norm(course), side * (1 - share) + turned * share))
    mesh = bmesh.new()
    flat, rows = mesh.loops.layers.uv.new("UVMap"), []
    far = np.cumsum([0, *(np.linalg.norm(after[0] - before[0]) for before, after in zip(line, line[1:]))])
    for place, way, side in line:
        across = np.cross(way, side)
        across /= np.linalg.norm(across)
        face = np.cross(across, way)
        rows.append([mesh.verts.new(place + across * x * wide / 2 + face * y * thick / 2) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    for step, (first, second) in enumerate(zip(rows, rows[1:])):
        for number in range(4):
            face = mesh.faces.new((first[number - 1], first[number], second[number], second[number - 1]))
            for corner, x, y in zip(face.loops, ((0, 1, 1, 0) if number == 3 else (1, 0, 0, 1) if number == 1 else (0, 0, 0, 0)), (0, 0, 1, 1)):
                corner[flat].uv = x, far[step + y] / far[-1]
    for end in (rows[0], rows[-1]):
        mesh.faces.new(end)
    bmesh.ops.recalc_face_normals(mesh, faces=mesh.faces)
    return products._place(name, mesh, [material], 40)


def webbing(name, artwork, colour, wide, long, boxes=()):
    """The look of a strap of this size: a line of stitches along both edges, and a box with a cross where it is sewn on, from one height to another."""
    sharp = 96 / wide
    sheet = Image.new("RGB", (96, round(long * sharp)), colour)
    shade = products.darker(ImageColor.getrgb(colour) if isinstance(colour, str) else colour)
    pen, high = ImageDraw.Draw(sheet), sheet.height
    lines = [[(x, 0), (x, long)] for x in (0.09 * wide, 0.91 * wide)]
    for low, top in boxes:
        lines += [[(0.09 * wide, end), (0.91 * wide, end)] for end in (low, top)]
        lines += [[(0.09 * wide, low), (0.91 * wide, top)], [(0.91 * wide, low), (0.09 * wide, top)]]
    for line in lines:
        dots = along(line, 0.0015)
        for step in range(0, len(dots) - 2, 3):
            pen.line([(x * sharp, high - z * sharp) for x, z in (dots[step], dots[step + 2])], shade, 3)
    path = f"{artwork.folder}/{name}.png"
    sheet.save(path)
    return products.skin(name, rough=0.85, picture=path)


def part(mesh, kind):
    """Take the faces with this material out of the shape, as a shape of their own."""
    data, taken = bpy.data.meshes.new("part"), bmesh.new()
    mesh.to_mesh(data)
    taken.from_mesh(data)
    bpy.data.meshes.remove(data)
    bmesh.ops.delete(taken, geom=[face for face in taken.faces if face.material_index != kind], context="FACES")
    bmesh.ops.delete(mesh, geom=[face for face in mesh.faces if face.material_index == kind], context="FACES")
    for face in taken.faces:
        face.material_index = 0
    return taken
