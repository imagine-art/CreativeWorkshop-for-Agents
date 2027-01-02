"""Products that carry an artwork, built in Blender from their real sizes in metres. They stand on the ground and their front faces -y."""
import math
import os
import random

import bmesh
import bpy
import numpy as np
from PIL import Image

SIDES = 180                     # around a round product; two degrees each
STEEL, DARK, GLASS = "#dcdee2", "#232227", "#050506"
HEAVY = 3_000_000               # bytes for one picture in the 3D model
NEARLY = 0.95                   # a design that covers this share of an area nearly fits
ROUND = ("mug", "cup", "can", "bottle")
FLOATING = {"shirt": 0.10, "tote": 0.08}         # so far above the ground, as a share of their size


class Artwork:
    """The picture to show, how it sits on its area, and the colour of the product around it."""

    def __init__(self, picture, product, colour, fit, size, folder):
        self.fit, self.folder, self.continues = fit, folder, not colour
        self.bare = picture.mode == "RGBA" and np.mean(np.asarray(picture.getchannel("A")) < 250) > 0.02      # a logo without a background
        if self.bare and fit in ("auto", "whole"):
            picture = picture.crop(picture.getchannel("A").getbbox())
        self.picture, self.ratio, self.free = picture, picture.width / picture.height, not colour
        pixels = np.asarray(picture.convert("RGB"))
        edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]]).astype(float)
        middle = np.median(edge, 0)
        self.logo = self.bare or product in ROUND and np.mean(np.abs(edge - middle).max(1) < 8) > 0.95         # or one on a plain background
        self.colour = colour or (self._contrast() if self.bare else tuple(int(value) for value in middle.round()))
        self.size, self.asked = size or (0.7 if self.logo else 1.0), size > 0

    def _small(self, most):
        size = [max(1, min(side, most)) for side in self.picture.size]
        return np.asarray(self.picture.convert("RGBA").resize(size, Image.Resampling.BOX), float).reshape(-1, 4)

    def _contrast(self):
        """White, unless the logo itself is light."""
        pixels = self._small(256)
        light = (pixels[:, :3] @ (0.299, 0.587, 0.114) * pixels[:, 3]).sum() / max(pixels[:, 3].sum(), 1)
        return (255, 255, 255) if light < 170 else (34, 32, 40)

    def tint(self):
        """A pale background that goes with the design."""
        pixels = self._small(128) / 255
        vivid = np.ptp(pixels[:, :3], 1) * pixels[:, 3]
        if vivid.mean() < 0.02:
            return 232, 232, 235
        main = (pixels[:, :3] * vivid[:, None]).sum(0)
        hue = (main - main.min()) / max(np.ptp(main), 1e-6)
        return tuple(int(value) for value in (214 + 24 * hue).round())

    def shape(self, least, most, usual):
        """The proportions, width by height, of a product that adapts to its design."""
        return usual if self.bare and self.fit != "fill" else min(max(self.ratio, least), most)

    def goes_around(self, whole):
        """Whether the design goes all the way around a round product, whose side has these proportions."""
        return self.fit == "around" or self.fit == "auto" and not self.asked and not self.logo and self.ratio >= whole * NEARLY

    def lay_out(self, width, height):
        """The share of an area of this size that the design takes, as width and height. Above 1 it is cut."""
        across, down = self.ratio * height / width, 1.0         # as high as the area
        whole, fill = 1 / max(across, down), 1 / min(across, down)
        if self.fit == "around":
            return 1.0, down / across
        if self.fit == "fill":
            return across * fill, down * fill
        return across * whole * self.size, down * whole * self.size

    def skin(self, name, width, height, **look):
        """A material that shows the artwork on an area of this size."""
        across, down = self.lay_out(width, height)
        sharp = max(self.picture.width / across / width, self.picture.height / down / height)          # pixels for each metre
        sharp = min(max(sharp, 1024 / max(width, height)), 4096 / max(width, height))
        area = max(1, round(width * sharp)), max(1, round(height * sharp))
        size = max(1, round(area[0] * across)), max(1, round(area[1] * down))
        sheet = Image.new("RGBA", area, (*self.colour, 255))
        box = None
        if size[0] > area[0] or size[1] > area[1]:              # only what stays is made larger
            keep = min(1, 1 / across) * self.picture.width, min(1, 1 / down) * self.picture.height
            left, top = (self.picture.width - keep[0]) / 2, (self.picture.height - keep[1]) / 2
            box, size = (left, top, left + keep[0], top + keep[1]), (min(size[0], area[0]), min(size[1], area[1]))
        drawn = self.picture.resize(size, Image.Resampling.LANCZOS, box)
        sheet.paste(drawn, ((area[0] - size[0]) // 2, (area[1] - size[1]) // 2), drawn if drawn.mode == "RGBA" else None)
        sheet = sheet.convert("RGB")
        if self.continues and not self.logo and not self.asked and NEARLY <= min(across, down) < 1:     # each line of the edge goes on, no bar shows
            left, top = (area[0] - size[0]) // 2, (area[1] - size[1]) // 2
            design = np.asarray(sheet.crop((left, top, left + size[0], top + size[1])))
            sheet = Image.fromarray(np.pad(design, ((top, area[1] - size[1] - top), (left, area[0] - size[0] - left), (0, 0)), "edge"))
        path = f"{self.folder}/{name}.png"
        sheet.save(path)
        if os.path.getsize(path) > HEAVY:           # photos are lighter as JPEG
            path = f"{self.folder}/{name}.jpg"
            sheet.save(path, quality=95, subsampling=0)
        return skin(name, picture=path, **look)


def skin(name, colour=(255, 255, 255), rough=0.4, metal=0.0, coat=0.0, picture=None, glow=0.0):
    material = bpy.data.materials.new(name)
    nodes, link = material.node_tree.nodes, material.node_tree.links.new
    look = nodes["Principled BSDF"].inputs
    if isinstance(colour, str):
        colour = tuple(bytes.fromhex(colour[1:]))
    light = [value / 255 / 12.92 if value <= 10 else ((value / 255 + 0.055) / 1.055) ** 2.4 for value in colour]
    look["Base Color"].default_value = (*light, 1)
    look["Roughness"].default_value, look["Metallic"].default_value, look["Coat Weight"].default_value = rough, metal, coat
    if picture:
        drawn = nodes.new("ShaderNodeTexImage")
        drawn.image, drawn.extension = bpy.data.images.load(picture), "EXTEND"
        link(drawn.outputs["Color"], look["Emission Color" if glow else "Base Color"])
    if glow:
        look["Base Color"].default_value, look["Emission Strength"].default_value = (0, 0, 0, 1), glow
    return material


def darker(colour):
    """The shade of a seam in this colour, or a light one on what is almost black."""
    return tuple(round(value * 0.45) for value in colour) if sum(colour) > 150 else tuple(min(255, value + 70) for value in colour)


# Shapes

def _place(name, mesh, skins, sharp=30):
    """Put a shape into the scene. Edges below this angle look round."""
    mesh.normal_update()
    data = bpy.data.meshes.new(name)
    mesh.to_mesh(data)
    mesh.free()
    data.shade_smooth()
    data.set_sharp_from_angle(angle=math.radians(sharp))
    for one in skins:
        data.materials.append(one)
    if data.uv_layers and not any(node.type == "TEX_IMAGE" for one in skins for node in one.node_tree.nodes):
        data.uv_layers.remove(data.uv_layers[0])        # it carries no picture
    thing = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(thing)
    evener = thing.modifiers.new("evener", "WEIGHTED_NORMAL")       # large flat sides stay flat beside a rounded edge
    evener.keep_sharp = True
    return thing


def _turned(outline, area=None, reach=360):
    """Turn an outline of (radius, height) around the upright axis. The ring from one height to the next, this many degrees wide, takes the artwork."""
    mesh = bmesh.new()
    flat, rings = mesh.loops.layers.uv.new("UVMap"), []
    first = (360 - reach) / 720 * SIDES
    half, middle = SIDES / 2 - first, 0 if area is None else (outline[area][0] + outline[area + 1][0]) / 2
    for number, (radius, height) in enumerate(outline):
        sides = np.arange(SIDES if radius else 1) - SIDES / 2
        if area in (number, number - 1) and first:          # as wide above as below, also on a cone
            edge = half * middle / radius
            sides = np.interp(sides, (-SIDES / 2, -half, half, SIDES / 2), (-SIDES / 2, -edge, edge, SIDES / 2))
        rings.append([mesh.verts.new((radius * math.sin(angle), -radius * math.cos(angle), height)) for angle in math.tau * sides / SIDES])
    for number, (low, high) in enumerate(zip(rings, rings[1:])):
        for side in range(SIDES):
            after = (side + 1) % SIDES
            if len(low) == 1 or len(high) == 1:
                face = mesh.faces.new([low[0], high[after], high[side]] if len(low) == 1 else [low[side], low[after], high[0]])
                continue
            face = mesh.faces.new([low[side], low[after], high[after], high[side]])
            if area == number and first <= side < SIDES - first:
                face.material_index = 1
                across = [(side + step - first) / (SIDES - 2 * first) for step in (0, 1, 1, 0)]
                for corner, x, y in zip(face.loops, across, (0, 0, 1, 1)):
                    corner[flat].uv = x, y
    return mesh


def _rounded(width, height, radius, steps=10):
    """The corners of a rounded rectangle around the origin, against the clock."""
    radius, spots = min(radius, width / 2, height / 2), []
    for x, y, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for step in range(steps + 1):
            angle = math.radians(start + 90 * step / steps)
            spots.append((x * (width / 2 - radius) + radius * math.cos(angle), y * (height / 2 - radius) + radius * math.sin(angle)))
    return spots


def _slab(outline, near, far, edge=0.0, steps=4, shown=False):
    """An upright plate with this outline of (x, z), from y = near to y = far, with rounded edges. If shown, its front takes the artwork."""
    mesh = bmesh.new()
    flat = mesh.loops.layers.uv.new("UVMap")
    front = [mesh.verts.new((x, near, z)) for x, z in outline]
    face = mesh.faces.new(front)
    if far is not None:
        back = [mesh.verts.new((x, far, z)) for x, z in outline]
        mesh.faces.new(back[::-1])
        for number in range(len(outline)):
            mesh.faces.new((front[number - 1], back[number - 1], back[number], front[number]))
        if edge:
            rims = [rim for rim in mesh.edges if len({round(corner.co.y, 9) for corner in rim.verts}) == 1]
            bmesh.ops.bevel(mesh, geom=rims, offset=edge, segments=steps, profile=0.5, affect="EDGES")
        bmesh.ops.recalc_face_normals(mesh, faces=mesh.faces)
        face = max((face for face in mesh.faces if face.normal.y < -0.99), key=lambda face: face.calc_area())
    if shown:
        face.material_index = 1
        wide, high = (np.ptp([corner.vert.co[axis] for corner in face.loops]) for axis in (0, 2))
        left, low = (min(corner.vert.co[axis] for corner in face.loops) for axis in (0, 2))
        for corner in face.loops:
            corner[flat].uv = (corner.vert.co.x - left) / wide, (corner.vert.co.z - low) / high
    return mesh


def _block(low, high, edge=0.0, steps=3):
    """A box between two corners, with rounded edges."""
    mesh = bmesh.new()
    mesh.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cube(mesh, size=1)
    low, high = np.array(low), np.array(high)
    for corner in mesh.verts:
        corner.co = (np.array(corner.co) + 0.5) * (high - low) + low
    if edge:
        bmesh.ops.bevel(mesh, geom=mesh.edges[:], offset=edge, segments=steps, profile=0.5, affect="EDGES")
    return mesh


def _tube(name, spots, radius, material, squash=1.0):
    """A bent round bar through these places, each given with the way it runs there."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions, curve.bevel_depth, curve.bevel_resolution = "3D", radius, 8
    line = curve.splines.new("BEZIER")
    line.bezier_points.add(len(spots) - 1)
    line.resolution_u = 24
    for point, (place, way) in zip(line.bezier_points, spots):
        point.co = place
        point.handle_left, point.handle_right = (tuple(np.subtract(place, way)), tuple(np.add(place, way)))
    drawn = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(drawn)
    data = bpy.data.meshes.new_from_object(drawn.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(drawn)
    data.shade_smooth()
    data.materials.clear()
    data.materials.append(material)
    thing = bpy.data.objects.new(name, data)
    thing.scale.y = squash
    bpy.context.scene.collection.objects.link(thing)
    return thing


# Products

def _mug(artwork):
    radius, height, low, high = 0.041, 0.095, 0.011, 0.086
    around = artwork.goes_around(2.86)
    glaze = {"rough": 0.12, "coat": 0.6}
    reach = 300 if around else 104
    drawn = artwork.skin("artwork", math.tau * radius * reach / 360, high - low, **glaze)
    body = skin("glaze", artwork.colour, **glaze)
    outline = [(0, 0.003), (0.030, 0.003), (0.032, 0), (0.036, 0.0008), (0.0395, 0.004), (radius, 0.009), (radius, low), (radius, high), (radius, 0.0923),
               (radius - 0.0006, 0.0943), (radius - 0.0018, height), (radius - 0.0032, 0.0943), (radius - 0.0038, 0.0925), (radius - 0.0038, 0.012),
               (radius - 0.006, 0.0075), (radius - 0.011, 0.006), (0, 0.006)]
    _place("mug", _turned(outline, 6, reach), [body, drawn], 40)
    bend = [((radius - 0.002, 0, 0.0765), (0.017, 0, 0.002)), ((0.0705, 0, 0.0520), (0, 0, -0.0135)), ((radius - 0.002, 0, 0.0230), (-0.016, 0, -0.004))]
    grip = _tube("handle", bend, 0.0056, body, 1.3)
    if around:
        grip.rotation_euler.z = math.pi / 2         # the artwork goes from one side of it to the other
        return 50, 14
    return 9, 14


def _cup(artwork):
    height, low, high, paper = 0.108, 0.018, 0.090, {"rough": 0.55}
    wide = (lambda level: 0.0295 + 0.0135 * level / height)      # the radius at this height
    middle = wide((low + high) / 2)
    around = artwork.goes_around(3.2)
    reach = 360 if around else 116
    drawn = artwork.skin("artwork", math.tau * middle * reach / 360, high - low, **paper)
    body, lid = skin("paper", artwork.colour, **paper), skin("lid", DARK, 0.35)
    outline = [(0, 0.006), (0.0275, 0.006), (0.0278, 0.0004), (0.0284, 0), (0.0293, 0.0004), (wide(0.002), 0.002), (wide(low), low), (wide(high), high),
               (wide(0.107), 0.107), (wide(0.107), 0.110)]
    _place("cup", _turned(outline, 6, reach), [body, drawn], 40)
    lip = [(0.0425, 0.1050), (0.0452, 0.1050), (0.0457, 0.1056), (0.0457, 0.1096), (0.0451, 0.1104), (0.0440, 0.1108), (0.0428, 0.1165), (0.0420, 0.1176),
           (0.0408, 0.1180), (0.0396, 0.1172), (0.0388, 0.1150), (0.0376, 0.1142), (0, 0.1142)]
    _place("lid", _turned(lip), [lid], 40)
    return -8, 14


def _can(artwork):
    radius, low, high = 0.029, 0.011, 0.128
    around = artwork.goes_around(1.56)
    area = (low, high) if around else (0.026, 0.113)
    reach = 360 if around else 116
    drawn = artwork.skin("artwork", math.tau * radius * reach / 360, area[1] - area[0], rough=0.28, metal=0.25)
    steel, body = skin("metal", STEEL, 0.25, 1), skin("print", artwork.colour, 0.28, 0.25)
    bottom = [(0, 0.008), (0.015, 0.0065), (0.0215, 0.001), (0.0228, 0), (0.0240, 0.0008), (0.0275, 0.0065), (0.0286, 0.009), (radius, low)]
    top = [(radius, high), (0.0287, 0.1305), (0.0262, 0.1375), (0.0256, 0.1395), (0.0256, 0.1408), (0.0264, 0.1420), (0.0268, 0.1435), (0.0264, 0.1449),
           (0.0256, 0.1453), (0.0249, 0.1446), (0.0244, 0.1420), (0.0238, 0.1400), (0.0230, 0.1396), (0.0222, 0.1404), (0.0214, 0.1412), (0, 0.1412)]
    _place("bottom", _turned(bottom), [steel], 40)
    _place("top", _turned(top), [steel], 40)
    label = [(radius, low), (radius, high)] if around else [(radius, low), (radius, area[0]), (radius, area[1]), (radius, high)]
    _place("label", _turned(label, 0 if around else 1, reach), [body, drawn], 40)
    tab = _lying(_rounded(0.0125, 0.021, 0.006), 0.1418, 0.1430, 0.0004)
    _place("tab", tab, [steel])
    _place("rivet", _turned([(0.0026, 0.1410), (0.0026, 0.1434), (0.0020, 0.1438), (0, 0.1438)]), [steel], 40)
    return -8, 12


def _lying(outline, low, high, edge=0.0, shown=False):
    """The same plate as above, but lying: outline of (x, y) between two heights, with the artwork on top."""
    mesh = _slab(outline, -high, -low, edge, 3, shown)
    for corner in mesh.verts:
        corner.co = corner.co.x, corner.co.z, -corner.co.y
    return mesh


def _bottle(artwork):
    radius, low, high = 0.0365, 0.045, 0.165
    around = artwork.goes_around(1.91)
    reach = 360 if around else 112
    paint = {"rough": 0.45}
    drawn = artwork.skin("artwork", math.tau * radius * reach / 360, high - low, **paint)
    body, steel, cap = skin("paint", artwork.colour, **paint), skin("metal", STEEL, 0.25, 1), skin("cap", DARK, 0.5)
    outline = [(0, 0.004), (0.030, 0.004), (0.032, 0.001), (0.0335, 0), (0.0355, 0.0012), (radius, 0.004), (radius, low), (radius, high), (radius, 0.186)]
    outline += [(0.0245 + 0.012 * math.cos(math.radians(angle)), 0.186 + 0.020 * math.sin(math.radians(angle))) for angle in range(10, 91, 10)]
    _place("bottle", _turned(outline, 6, reach), [body, drawn], 40)
    _place("neck", _turned([(0.0245, 0.2055), (0.0245, 0.2100), (0.0225, 0.2100)]), [steel], 40)
    lid = [(0.0225, 0.2085), (0.0262, 0.2085), (0.0268, 0.2091), (0.0268, 0.2360), (0.0262, 0.2378), (0.0250, 0.2385), (0, 0.2385)]
    _place("cap", _turned(lid), [cap], 40)
    bend = [((-0.019, 0, 0.2375), (0, 0, 0.006)), ((-0.008, 0, 0.2540), (0.007, 0, 0)),
            ((0.008, 0, 0.2540), (0.007, 0, 0)), ((0.019, 0, 0.2375), (0, 0, -0.006))]
    _tube("loop", bend, 0.0032, cap, 1.8)
    return -8, 10


def _box(artwork):
    ratio = artwork.shape(0.45, 2.2, 0.75)
    width, height = 0.2 * min(ratio, 1), 0.2 / max(ratio, 1)
    depth = 0.02 + 0.22 * min(width, height)
    card = {"rough": 0.42}
    drawn, body = artwork.skin("artwork", width, height, **card), skin("card", artwork.colour, **card)
    _place("box", _slab(_rounded(width, height, 0.0004, 3), -depth / 2, depth / 2, 0.0004, 3, True), [body, drawn]).location.z = height / 2
    # The flap that closes it from above: its edge and the two slits beside it.
    line = skin("slit", tuple(round(value * 0.45) for value in artwork.colour), 0.8)
    top = height + 0.00004
    _place("flap", _block((-width / 2 + 0.002, depth / 2 - 0.0016, top - 0.0001), (width / 2 - 0.002, depth / 2 - 0.0012, top)), [line])
    for side in (-1, 1):
        x = side * (width / 2 - 0.0018)
        _place("flap", _block((x - 0.0002, -depth / 2 + 0.003, top - 0.0001), (x + 0.0002, depth / 2 - 0.0012, top)), [line])
    return 32, 14


def _bag(artwork):
    ratio = artwork.shape(0.6, 1.4, 0.8)
    height = 0.30 if ratio <= 1 else 0.24
    width = height * ratio
    depth, thick = 0.1, 0.0008
    paper = {"rough": 0.6}
    drawn, body = artwork.skin("artwork", width, height, **paper), skin("paper", artwork.colour, **paper)
    front = _slab([(width / 2, height), (-width / 2, height), (-width / 2, 0), (width / 2, 0)], -depth / 2, -depth / 2 + thick, shown=True)
    _place("front", front, [body, drawn])
    _place("back", _block((-width / 2, depth / 2 - thick, 0), (width / 2, depth / 2, height)), [body])
    _place("floor", _block((-width / 2 + thick, -depth / 2 + thick, 0), (width / 2 - thick, depth / 2 - thick, thick)), [body])
    for side in (-1, 1):        # the sides are folded inwards, more so towards the top
        mesh = bmesh.new()
        mesh.loops.layers.uv.new("UVMap")
        fold, x = 0.028, side * width / 2
        rows = [[(x, -depth / 2, 0), (x, 0, 0), (x, depth / 2, 0)], [(x, -depth / 2, depth / 2), (x - side * 0.001, 0, depth / 2), (x, depth / 2, depth / 2)],
                [(x, -depth / 2, height), (x - side * fold, 0, height), (x, depth / 2, height)]]
        rows = [[mesh.verts.new(spot) for spot in row] for row in rows]
        for low, high in zip(rows, rows[1:]):
            for near in (0, 1):
                corners = [low[near], low[near + 1], high[near + 1], high[near]]
                mesh.faces.new(corners if side > 0 else corners[::-1])
        thing = _place("side", mesh, [body], 5)
        wall = thing.modifiers.new("wall", "SOLIDIFY")
        wall.thickness, wall.offset = thick, -1
    rope = skin("rope", (250, 250, 250) if sum(artwork.colour) < 690 else (120, 116, 112), 0.8)
    for side in (-1, 1):
        y, apart = side * (depth / 2 + 0.0004), width * 0.17
        bend = [((-apart, y - side * 0.004, height - 0.03), (0, side * 0.006, 0.004)), ((-apart * 0.9, y + side * 0.002, height + 0.045), (0, 0, 0.03)),
                ((0, y - side * 0.006, height + 0.09), (apart * 0.55, 0, 0)), ((apart * 0.9, y + side * 0.002, height + 0.045), (0, 0, -0.03)),
                ((apart, y - side * 0.004, height - 0.03), (0, -side * 0.006, -0.004))]
        _tube("handle", bend, 0.0024, rope)
    return 28, 12


def _book(artwork):
    ratio = artwork.shape(0.55, 1.5, 0.7)
    height = 0.21 if ratio <= 1 else 0.17
    spine, thick, board, over = 0.003, 0.026, 0.0024, 0.003         # the front starts beside the spine
    width = spine + height * ratio
    cloth = {"rough": 0.38}
    drawn, body = artwork.skin("artwork", width - spine, height, **cloth), skin("cover", artwork.colour, **cloth)
    half, dent = thick / 2, 0.0009
    fold = [math.radians(angle) for angle in range(180, -1, -30)]
    line = [(width, 0), *((0.0105 - 0.0035 * math.cos(angle), dent * math.sin(angle)) for angle in fold), (spine, 0)]
    outer = [(x, -half + deep) for x, deep in line]
    outer += [(spine - 0.0055 * math.cos(math.radians(angle)), half * math.sin(math.radians(angle))) for angle in range(-80, 81, 10)]
    outer += [(x, half - deep) for x, deep in reversed(line)]
    inner = [(x, min(max(y, board - half), half - board)) if x > 0.001 else (x + board, y * (half - board) / half) for x, y in outer]
    mesh = bmesh.new()
    flat = mesh.loops.layers.uv.new("UVMap")
    wall = [[mesh.verts.new((x, y, z)) for x, y in path] for path in (outer, inner) for z in (0, height)]
    for step in range(len(outer) - 1):
        face = mesh.faces.new([wall[0][step + 1], wall[0][step], wall[1][step], wall[1][step + 1]])
        if step < len(line) - 1:
            face.material_index = 1
            for corner in face.loops:
                corner[flat].uv = (corner.vert.co.x - spine) / (width - spine), corner.vert.co.z / height
        mesh.faces.new([wall[2][step], wall[2][step + 1], wall[3][step + 1], wall[3][step]])
        mesh.faces.new([wall[0][step], wall[0][step + 1], wall[2][step + 1], wall[2][step]])
        mesh.faces.new([wall[1][step + 1], wall[1][step], wall[3][step], wall[3][step + 1]])
    for end in (0, -1):
        mesh.faces.new([wall[0][end], wall[2][end], wall[3][end], wall[1][end]][::1 if end else -1])
    bmesh.ops.recalc_face_normals(mesh, faces=mesh.faces)
    _place("cover", mesh, [body, drawn])
    pages = _block((0.001, -half + board, over), (width - over, half - board, height - over))
    chance, sheets = random.Random(7), 220
    edges = Image.new("L", (sheets, 1))
    edges.putdata([chance.choice((214, 232, 240, 244, 247)) for _ in range(sheets)])
    edges = Image.merge("RGB", [edges, edges.point(lambda value: value - 4), edges.point(lambda value: value - 16)])
    edges.resize((sheets * 4, 4), Image.Resampling.NEAREST).save(f"{artwork.folder}/pages.png")
    flat = pages.loops.layers.uv.active
    for face in pages.faces:
        for corner in face.loops:
            corner[flat].uv = (corner.vert.co.y + half) / thick, 0.5
    _place("pages", pages, [skin("pages", rough=0.9, picture=f"{artwork.folder}/pages.png")])
    return 32, 20


def _cards(artwork):
    ratio = artwork.shape(1.4, 1.8, 85 / 55) if artwork.ratio >= 1 or artwork.bare else artwork.shape(1 / 1.8, 1 / 1.4, 55 / 85)
    width, height = (0.085, 0.085 / ratio) if ratio > 1 else (0.085 * ratio, 0.085)
    card, chance = {"rough": 0.5}, random.Random(3)
    drawn, body = artwork.skin("artwork", width, height, **card), skin("card", artwork.colour, **card)
    outline, thick, count = _rounded(width, height, 0.0006, 3), 0.00042, 26
    for number in range(count):
        top = number == count - 1
        thing = _place("card", _lying(outline, 0, thick - 0.00005, 0, top), [body, drawn] if top else [body])
        thing.location = chance.uniform(-0.0006, 0.0006), chance.uniform(-0.0006, 0.0006), number * thick
        thing.rotation_euler.z = math.radians(chance.uniform(-1, 1) if not top else 0)
    for number, (x, y, turn) in enumerate(((0.42, -1.22, 8), (0.52, -1.16, -9))):
        thing = _place("card", _lying(outline, 0, thick - 0.00005, 0, number == 0), [body, drawn] if number == 0 else [body])
        thing.location, thing.rotation_euler.z = (x * width, y * height, (1 - number) * thick), math.radians(turn)
    return -18, 38


def _phone(artwork):
    width, height, deep, edge = 0.0715, 0.1475, 0.0078, 0.0031
    frame, glass = skin("frame", "#3a383f", 0.3, 1), skin("glass", GLASS, 0.08, 0, 0.5)
    lying = artwork.ratio > 1.15 and not artwork.bare       # a wide picture turns the phone
    screen = (height, width) if lying else (width, height)
    drawn = artwork.skin("artwork", screen[0] - 2 * edge, screen[1] - 2 * edge, rough=0.12, glow=1.0)
    outline = (lambda wide, high, radius: _rounded(high, wide, radius) if lying else _rounded(wide, high, radius))
    things = [_place("phone", _slab(outline(width, height, 0.0125), -deep / 2, deep / 2, 0.0021, 5), [frame]),
              _place("glass", _slab(outline(width - 0.0030, height - 0.0030, 0.0112), -deep / 2 - 0.0001, None), [glass]),
              _place("back", _slab(outline(width - 0.0040, height - 0.0040, 0.0107), deep / 2 + 0.0001, deep / 2), [skin("back", "#4b4852", 0.45, 0.3)]),
              _place("screen", _slab(outline(width - 2 * edge, height - 2 * edge, 0.0098), -deep / 2 - 0.0002, None, shown=True), [glass, drawn])]
    along = (lambda x, z: (-z, x)) if lying else (lambda x, z: (x, z))

    def add(name, x, z, wide, high, near, far, radius, material, edge=0.0):
        x, z = along(x, z)
        mesh = _slab([(x + a, z + b) for a, b in outline(wide, high, radius)], near, far, edge)
        things.append(_place(name, mesh, [material]))

    lens = skin("camera", "#2b3142", 0.1)
    add("camera", 0, height / 2 - edge * 0.62, 0.0013, 0.0013, -deep / 2 - 0.0002, None, 0.00065, lens)       # not on the screen, which it would hide
    for x, z, long in ((1, 0.024, 0.015), (-1, 0.030, 0.0095), (-1, 0.017, 0.0095), (-1, 0.044, 0.005)):
        add("button", x * width / 2, z, 0.0008, long, -0.0013, 0.0013, 0.0003, frame)
    add("bump", 0.0185, height / 2 - 0.0205, 0.029, 0.029, deep / 2 + 0.0001, deep / 2 + 0.0016, 0.008, skin("bump", "#4b4852", 0.3, 0.3), 0.0005)
    for x, z in ((0.0122, 0.0142), (0.0122, 0.0268), (0.0252, 0.0205)):
        add("lens", x, height / 2 - z, 0.0098, 0.0098, deep / 2 + 0.0015, deep / 2 + 0.0026, 0.0049, glass, 0.0003)
    holder = bpy.data.objects.new("phone", None)
    bpy.context.scene.collection.objects.link(holder)
    for thing in things:
        thing.parent = holder
    holder.location.z = screen[1] / 2
    return (-22 if lying else 24), 8


def _laptop(artwork):
    width, deep, high, lid, screen = 0.312, 0.221, 0.0125, 0.0048, (0.300, 0.1875)
    metal, keys, glass = skin("metal", "#b9bbc2", 0.35, 1), skin("keys", "#1c1b20", 0.6), skin("glass", GLASS, 0.1, 0, 0.5)
    drawn = artwork.skin("artwork", *screen, rough=0.12, glow=1.0)
    _place("base", _lying(_rounded(width, deep, 0.011), 0.0015, high, 0.0016), [metal])
    for x in (-1, 1):
        for y in (-1, 1):
            _place("foot", _lying([(x * 0.125 + a, y * 0.085 + b) for a, b in _rounded(0.012, 0.012, 0.006)], 0, 0.0016), [keys])
    _place("well", _lying([(a, 0.040 + b) for a, b in _rounded(0.276, 0.104, 0.004)], high, high + 0.00012), [keys])
    board = bmesh.new()
    rows = [[1] * 14, [1] * 13 + [1.5], [1.5] + [1] * 13, [1.8] + [1] * 11 + [1.8], [2.3] + [1] * 10 + [2.3], [1, 1, 1, 1.25, 5, 1.25, 1, 1, 1, 1]]
    for row, widths in enumerate(rows):
        tall, y = (0.0165 if row else 0.0095), 0.0865 - (0.0025 + 0.0170 * row if row else -0.0010)
        unit, x = (0.270 - 0.0025 * (len(widths) - 1)) / sum(widths), -0.135
        for wide in (unit * share for share in widths):
            key = _lying([(x + wide / 2 + a, y + b) for a, b in _rounded(wide, tall - 0.0025, 0.0018, 3)], high, high + 0.0011, 0.0003)
            part = bpy.data.meshes.new("key")
            key.to_mesh(part)
            key.free()
            board.from_mesh(part)
            bpy.data.meshes.remove(part)
            x += wide + 0.0025
    _place("keys", board, [keys])
    _place("pad", _lying([(a, -0.060 + b) for a, b in _rounded(0.118, 0.074, 0.004)], high, high + 0.00015), [skin("pad", "#aeb0b8", 0.3, 1)])
    tall = deep - 0.008
    cover = [_place("lid", _slab(_rounded(width, tall, 0.011), 0, lid, 0.0012), [metal]),
             _place("glass", _slab(_rounded(width - 0.004, tall - 0.004, 0.0095), -0.0001, None), [glass]),
             _place("screen", _slab([(a, 0.0035 + b) for a, b in _rounded(*screen, 0.004)], -0.0002, None, shown=True), [glass, drawn])]
    hinge = bpy.data.objects.new("hinge", None)
    bpy.context.scene.collection.objects.link(hinge)
    for thing in cover:
        thing.parent, thing.location.z = hinge, tall / 2
    hinge.location, hinge.rotation_euler.x = (0, deep / 2 - 0.006, high - 0.0005), math.radians(-18)
    return -24, 14


def _poster(artwork):
    ratio = artwork.shape(0.4, 2.5, 0.7)
    width, height = 0.7 * min(ratio, 1), 0.7 / max(ratio, 1)
    wood, rim, deep, lip = skin("frame", "#1d1b1f", 0.45), 0.014, 0.024, 0.004
    drawn = artwork.skin("artwork", width, height, rough=0.55)
    corners = [(width / 2, height / 2), (-width / 2, height / 2), (-width / 2, -height / 2), (width / 2, -height / 2)]
    mesh = bmesh.new()
    mesh.loops.layers.uv.new("UVMap")
    loops = [[mesh.verts.new((x + math.copysign(grow, x), y, z + math.copysign(grow, z))) for x, z in corners]
             for grow, y in ((0, 0), (rim, 0), (rim, deep), (0, deep))]
    for first, second in zip(loops, loops[1:] + loops[:1]):
        for number in range(4):
            mesh.faces.new((first[number - 1], first[number], second[number], second[number - 1]))
    bmesh.ops.recalc_face_normals(mesh, faces=mesh.faces)
    bmesh.ops.bevel(mesh, geom=[edge for edge in mesh.edges if edge.verts[0] in loops[0] + loops[1] and edge.verts[1] in loops[0] + loops[1]],
                    offset=0.0008, segments=3, profile=0.5, affect="EDGES")
    things = [_place("frame", mesh, [wood]), _place("artwork", _slab(corners, lip, deep - 0.002, shown=True), [wood, drawn])]
    holder = bpy.data.objects.new("poster", None)
    bpy.context.scene.collection.objects.link(holder)
    for thing in things:
        thing.parent, thing.location.z = holder, height / 2 + rim
    holder.rotation_euler.x = math.radians(-5)          # it leans back a little
    return 24, 6


def _monitor(artwork):
    """A 27 inch screen, whose picture is 597 by 336 mm."""
    screen, side, below, deep, lift = (0.5967, 0.3357), 0.0075, 0.0150, 0.0125, 0.125
    wide, tall = screen[0] + 2 * side, screen[1] + side + below
    metal, glass = skin("metal", "#c3c5cb", 0.32, 1), skin("glass", GLASS, 0.1, 0, 0.5)
    drawn = artwork.skin("artwork", *screen, rough=0.12, glow=1.0)
    middle = lift + tall / 2
    things = [_place("case", _slab([(x, middle + z) for x, z in _rounded(wide, tall, 0.009)], 0, deep, 0.0022), [metal]),
              _place("glass", _slab([(x, middle + z) for x, z in _rounded(wide - 0.004, tall - 0.004, 0.0075)], -0.0006, None), [glass]),
              _place("screen", _slab([(x, lift + below + screen[1] / 2 + z) for x, z in _rounded(*screen, 0.0015, 3)], -0.0012, None, shown=True),
                     [glass, drawn]),
              _place("back", _slab([(x, middle + 0.01 + z) for x, z in _rounded(0.30, 0.20, 0.03)], deep - 0.001, deep + 0.020, 0.008), [metal])]
    panel = bpy.data.objects.new("panel", None)
    bpy.context.scene.collection.objects.link(panel)
    for thing in things:
        thing.parent = panel
    _place("base", _lying([(x, 0.045 + y) for x, y in _rounded(0.235, 0.185, 0.014)], 0, 0.0066, 0.0018), [metal])
    _place("neck", _slab([(x, 0.147 + z) for x, z in _rounded(0.062, 0.280, 0.006)], deep + 0.030, deep + 0.040, 0.002), [metal])
    _place("joint", _slab([(x, middle + 0.01 + z) for x, z in _rounded(0.062, 0.070, 0.006)], deep + 0.015, deep + 0.035, 0.002), [metal])
    return -20, 7


def _billboard(artwork):
    """A single-column billboard with 18 square metres, 6 by 3 m if the design does not ask for another shape."""
    ratio = artwork.shape(1.5, 4, 2)
    height = math.sqrt(18 / ratio)
    width, low, deep = height * ratio, 3.0, 0.42
    middle = low + height / 2
    steel, frame, dark = skin("steel", "#8e939b", 0.5, 0.6), skin("frame", "#33333b", 0.5, 0.3), skin("grate", "#4a4d55", 0.6, 0.6)
    drawn = artwork.skin("artwork", width, height, rough=0.6)
    face = [(x * width / 2, middle + z * height / 2) for x, z in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    _place("sheet", _slab(face, 0, 0.05, shown=True), [frame, drawn])
    half, high, rim = width / 2, low + height, 0.09
    for name, corners in (("top", (-half - rim, high, half + rim, high + rim)), ("bottom", (-half - rim, low - rim, half + rim, low)),
                          ("left", (-half - rim, low, -half, high)), ("right", (half, low, half + rim, high))):
        _place(name, _block((corners[0], -0.05, corners[1]), (corners[2], 0.16, corners[3]), 0.012), [frame])
    beams = bmesh.new()

    def beam(*corners):
        part = bpy.data.meshes.new("beam")
        one = _block(*corners, 0.006, 1)
        one.to_mesh(part)
        one.free()
        beams.from_mesh(part)
        bpy.data.meshes.remove(part)

    for share in (0.12, 0.5, 0.88):             # rails across the back, and posts that carry them
        beam((-width / 2, 0.05, low + share * height - 0.06), (width / 2, 0.17, low + share * height + 0.06))
    posts = max(4, round(width / 1.2))
    for number in range(posts):
        x = width * (0.46 - 0.92 * number / (posts - 1))
        beam((x - 0.05, 0.17, low - 0.30), (x + 0.05, 0.29, low + height - 0.05))
    beam((-width * 0.46 - 0.05, 0.29, low + 0.30), (width * 0.46 + 0.05, 0.62, low + 0.64))
    for x in np.arange(-width / 2, width / 2 + 0.01, width / 6):        # what the walkway lies on
        beam((x - 0.03, -0.95, low - 0.36), (x + 0.03, 0.29, low - 0.30))
    _place("beams", beams, [steel])
    _place("walkway", _block((-width / 2 - 0.05, -0.95, low - 0.30), (width / 2 + 0.05, -0.25, low - 0.26), 0.008), [dark])
    column = _turned([(0, 0), (0.52, 0), (0.52, 0.05), (0.2286, 0.05), (0.2286, low + 0.62), (0, low + 0.62)])
    _place("column", column, [steel], 40).location.y = 0.455
    for number in range(8):
        turn = math.tau * number / 8
        bolt = _place("bolt", _turned([(0, 0.05), (0.035, 0.05), (0.035, 0.11), (0, 0.11)]), [dark], 40)
        bolt.location = 0.40 * math.cos(turn), 0.455 + 0.40 * math.sin(turn), 0
    lamps = max(2, round(width / 1.8))
    for number in range(lamps):
        x = width * ((number + 0.5) / lamps - 0.5)
        _tube("arm", [((x, -0.90, low - 0.28), (0, -0.12, 0)), ((x, -1.32, low - 0.20), (0, -0.05, 0.10))], 0.022, frame)
        lamp = _place("lamp", _block((-0.17, -0.09, -0.05), (0.17, 0.09, 0.05), 0.02), [frame])
        lamp.location, lamp.rotation_euler.x = (x, -1.33, low - 0.10), math.radians(-35)
    return 22, 2


PRODUCTS = {"mug": _mug, "cup": _cup, "can": _can, "bottle": _bottle, "box": _box, "bag": _bag, "book": _book, "card": _cards, "phone": _phone,
            "laptop": _laptop, "monitor": _monitor, "poster": _poster, "billboard": _billboard}


def build(product, artwork):
    """Put the product into the empty scene. Returns the side and the height, in degrees, from which it looks best."""
    import sewn     # which builds on this file
    return {**PRODUCTS, **sewn.PRODUCTS}[product](artwork)
