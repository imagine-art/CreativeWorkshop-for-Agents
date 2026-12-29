"""Lay the surface of a 3D model out flat, so that one picture can cover all of it."""
import math
import os
import tempfile

import bpy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glb import Unreadable

LAYOUT = "Layout"           # the name of the new texture coordinates
ANGLES = {"few": 80, "medium": 66, "many": 45}       # how far a surface may bend, in degrees, before it is cut
CELLS = 4_000_000           # of the grid on which pieces that lie on themselves are found


class Shape:
    """The triangles of all parts as one mesh, one unit in size. Triangles without three different corners are left out."""

    def __init__(self, parts):
        points, corners, count = [], [], 0
        for part in parts:
            place = part.place if abs(np.linalg.det(part.place[:3, :3])) > 0 else np.eye(4)
            points.append(part.points @ place[:3, :3].T + place[:3, 3])
            corners.append(part.corners + count)
            count += len(part.points)
        self.points, self.corners = np.concatenate(points), np.concatenate(corners)
        a, b, c = self.corners.T
        self.whole = (a != b) & (b != c) & (a != c)
        self.corners = self.corners[self.whole]
        if len(self.corners):
            used = self.points[self.corners.ravel()]
            self.points = (self.points - used.min(0)) / max(np.ptp(used, 0).max(), 1e-300)
            self.corners = self._joined()

    def _joined(self):
        """Join points in the same place. Files repeat a point where the shading or a picture has a seam."""
        used, own = np.unique(self.corners, return_inverse=True)
        self.points = self.points[used]
        own = own.reshape(-1, 3)
        _, same = np.unique(np.round(self.points * 1e6).astype(np.int64), axis=0, return_inverse=True)
        first = np.full(same.max() + 1, len(self.points))
        np.minimum.at(first, same.ravel(), np.arange(len(self.points)))
        joined = first[same.ravel()][own]
        a, b, c = joined.T
        flat = (a == b) | (b == c) | (a == c)           # joining would leave these without a surface
        return np.where(flat[:, None], own, joined)

    def every(self, flat):
        """Places for the corners of all triangles, with those that were left out at the origin."""
        places = np.zeros((len(self.whole), 3, 2))
        places[self.whole] = flat
        return places

    def project(self, angle):
        """Cut the surface where it bends and press each piece flat. Returns the working copy and a place for each corner."""
        mesh, count = bpy.data.meshes.new("shape"), self.corners.size
        mesh.vertices.add(len(self.points))
        mesh.vertices.foreach_set("co", self.points.astype(np.float32).ravel())
        mesh.loops.add(count)
        mesh.loops.foreach_set("vertex_index", self.corners.astype(np.int32).ravel())
        mesh.polygons.add(count // 3)
        mesh.polygons.foreach_set("loop_start", np.arange(0, count, 3, np.int32))
        mesh.update(calc_edges=True)
        mesh.uv_layers.new(name=LAYOUT)
        thing = bpy.data.objects.new("shape", mesh)
        bpy.context.scene.collection.objects.link(thing)
        _only(thing)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(angle), island_margin=0, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        if not np.array_equal(_read(mesh.loops, "vertex_index", np.int32), self.corners.ravel()):
            raise RuntimeError("the surfaces came back in another order")
        return thing, _read(mesh.uv_layers[LAYOUT].uv, "vector", np.float32, 2).astype(np.float64).reshape(-1, 3, 2)

    def pieces(self, flat):
        """The number of the piece that each triangle belongs to: triangles that share an edge in the layout."""
        spots = np.c_[self.corners.ravel(), np.round(flat.reshape(-1, 2) * 1e6)].astype(np.int64)
        spot = np.unique(spots, axis=0, return_inverse=True)[1].reshape(-1, 3)
        edges = np.sort(np.stack((spot, np.roll(spot, -1, 1)), 2).reshape(-1, 2), 1)
        order = np.lexsort(edges.T)
        shared = (np.diff(edges[order], axis=0) == 0).all(1)
        pairs = np.c_[order[:-1][shared], order[1:][shared]] // 3
        return _groups(len(self.corners), pairs), pairs


def lay_out(shape, pieces, size, gap):
    """Cut the model and pack its pieces. Returns the working copy, the places or None, the number of pieces and the gap kept."""
    thing, flat = shape.project(ANGLES[pieces])
    label, pairs = shape.pieces(flat)
    label = _unstack(flat, label, pairs)
    flat, gap = _pack(flat, label, size, gap)
    if flat is not None:
        _write(thing.data.uv_layers[LAYOUT].uv, "vector", flat)
    return thing, flat, int(label.max()) + 1, gap


def _groups(count, pairs):
    """Number the connected groups: the smallest member names each one."""
    label = np.arange(count)
    while len(pairs):
        ends = label[pairs]
        ends = ends[ends[:, 0] != ends[:, 1]]
        if not len(ends):
            break
        np.minimum.at(label, ends.max(1), ends.min(1))
        while True:
            further = label[label]
            if np.array_equal(further, label):
                break
            label = further
    return np.unique(label, return_inverse=True)[1].ravel()


def _unstack(flat, label, pairs):
    """A spiral ramp seen from above lies on itself. Cut such pieces, so that no two surfaces share a place."""
    low, high = _boxes(flat, label)
    # Each piece gets a grid of its own. Their size, and that of all layers together, is limited.
    scale = math.sqrt(CELLS / max((high - low).prod(1).sum(), _areas(flat).sum(), 1e-12))
    scale = min(scale, CELLS / 100 / max((high - low).max(), 1e-12))        # a long thin piece needs few rows
    wide, tall = (np.ceil((high - low) * scale).astype(np.int64) + 1).T
    offset = np.r_[0, np.cumsum(wide * tall)]
    spots = (flat - low[label][:, None]) * scale
    times = np.zeros(offset[-1], np.int32)

    def cells(chosen):
        for number, x, y in _cover(spots[chosen]):
            piece = label[chosen[number]]
            yield chosen[number], offset[piece] + y * wide[piece] + x

    for _, cell in cells(np.arange(len(flat))):
        np.add.at(times, cell, 1)
    stacked = np.flatnonzero(np.bincount(np.searchsorted(offset, np.flatnonzero(times > 1), "right") - 1))
    if not len(stacked):
        return label
    mine, held = np.isin(label, stacked), {}
    for number, cell in cells(np.flatnonzero(mine)):
        owners, first = np.unique(number, return_index=True)
        held.update(zip(owners.tolist(), np.split(cell, first[1:])))
    touching = {}
    for one, other in pairs[mine[pairs[:, 0]]].tolist():
        touching.setdefault(one, []).append(other)
        touching.setdefault(other, []).append(one)
    label, following, nothing = label.copy(), label.max() + 1, np.zeros(0, np.int64)
    taken = np.full(offset[-1], -1)
    for piece in stacked.tolist():
        left = dict.fromkeys(np.flatnonzero(label == piece).tolist())
        while left:         # grow a piece from one triangle until it would lie on itself, then start the next
            start = next(iter(left))
            waiting, asked, at = [start], {start}, 0
            while at < len(waiting):
                one, at = waiting[at], at + 1
                own = held.get(one, nothing)
                if (taken[own] == following).any():
                    continue
                taken[own] = following
                label[one] = following
                del left[one]
                for other in touching.get(one, ()):
                    if other in left and other not in asked:
                        asked.add(other)
                        waiting.append(other)
            following += 1
    return np.unique(label, return_inverse=True)[1].ravel()


def _boxes(flat, label):
    count = label.max() + 1
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, label, flat.min(1))
    np.maximum.at(high, label, flat.max(1))
    return low, high


def used(flat):
    """The share of the picture that the surface covers."""
    return _areas(flat).sum()


def _areas(flat):
    one, two = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    return np.abs(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]) / 2


def _cover(triangles):
    """Which grid points lie inside which triangle, a batch at a time: triangle numbers in rising order, x and y."""
    low = np.floor(triangles[:, :, 1].min(1)).astype(np.int64) + 1
    rows = np.ceil(triangles[:, :, 1].max(1)).astype(np.int64) - low
    able = np.flatnonzero((rows > 0) & (_areas(triangles) > 1e-9))
    guess = rows[able] + np.ceil(_areas(triangles[able])).astype(np.int64)
    for start, end in _batches(guess, 2_000_000):
        batch = able[start:end]
        number, step = _repeat(batch, rows[batch])
        y = low[number] + step
        left, right = np.full(len(y), -np.inf), np.full(len(y), np.inf)
        for side in range(3):       # where each side crosses this row
            a, b, c = (triangles[number, (side + k) % 3] for k in range(3))
            with np.errstate(divide="ignore", invalid="ignore"):
                slope = (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
                x = a[:, 0] + (y - a[:, 1]) * slope
                inward = c[:, 0] > a[:, 0] + (c[:, 1] - a[:, 1]) * slope        # the surface is on the right
            crossed = np.where(a[:, 1] < b[:, 1], (a[:, 1] < y) & (y <= b[:, 1]), (b[:, 1] < y) & (y <= a[:, 1]))
            left = np.where(crossed & inward, np.maximum(left, x), left)
            right = np.where(crossed & ~inward, np.minimum(right, x), right)
        inside = np.isfinite(left) & np.isfinite(right)
        begin = np.floor(np.where(inside, left, 0) + 1e-6).astype(np.int64) + 1          # a point on a side belongs to nobody
        until = np.ceil(np.where(inside, right, 0) - 1e-6).astype(np.int64)
        row, step = _repeat(np.arange(len(number)), np.maximum(until - begin, 0) * inside)
        yield number[row], begin[row] + step, y[row]


def _repeat(values, times):
    """Each value as often as told, and a count from zero for each."""
    return np.repeat(values, times), np.arange(times.sum()) - np.repeat(np.cumsum(times) - times, times)


def _batches(sizes, most):
    start = total = 0
    for end, size in enumerate(sizes.tolist()):
        if total and total + size > most:
            yield start, end
            start, total = end, 0
        total += size
    if start < len(sizes):
        yield start, len(sizes)


def _pack(flat, label, size, gap):
    """Turn each piece to its smallest box and set the boxes in rows. The gap is exact, in pixels of the picture."""
    count = label.max() + 1
    best = np.full(count, np.inf)
    turned, boxes, lows = flat.copy(), np.zeros((count, 2)), np.zeros((count, 2))
    for degrees in range(0, 90, 3):
        for extra in (0, 90):
            angle = math.radians(degrees + extra)
            spun = flat @ np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
            low, high = _boxes(spun, label)
            box = high - low
            better = (box.prod(1) < best * (1 - 1e-9)) & (box[:, 0] >= box[:, 1])
            best[better], boxes[better], lows[better] = box.prod(1)[better], box[better], low[better]
            turned[better[label]] = spun[better[label]]
    order = np.lexsort((-boxes[:, 0], -boxes[:, 1]))
    tightest = _fit(boxes[order], size, 1)
    if tightest is None:
        return None, 0
    # Thousands of tiny pieces with wide gaps would leave no room for the pieces.
    for space in sorted({gap, *(g for g in (16, 8, 4, 2, 1) if g < gap)}, reverse=True):
        found = _fit(boxes[order], size, space)
        if found and found[0] >= 0.7 * tightest[0]:
            break
    scale, places = found
    spot = np.empty_like(places)
    spot[order] = places
    return ((turned - lows[label][:, None]) * scale + spot[label][:, None]) / size, space


def _fit(boxes, size, gap):
    """The largest scale at which these boxes, the tallest first, fit into a square, and their places."""
    def place(scale):
        wide = (boxes[:, 0] * scale + gap).tolist()
        tall = (boxes[:, 1] * scale + gap).tolist()
        x = y = gap / 2
        row, places = tall[0], []
        for width, height in zip(wide, tall):
            if x + width > size - gap / 2:
                x, y, row = gap / 2, y + row, height
            if x + width > size - gap / 2 or y + row > size - gap / 2:
                return None
            places.append((x + gap / 2, y + gap / 2))
            x += width
        return np.array(places)

    low, high, found = 0.0, size / max(boxes.max(), 1e-12), None
    for _ in range(24):
        middle = (low + high) / 2
        places = place(middle)
        if places is None:
            high = middle
        else:
            low, found = middle, (middle, places)
    if found:       # a larger scale can break the rows at better places
        most = math.sqrt(size * size / max(boxes.prod(1).sum(), 1e-12))
        for step in range(100):
            scale = most * 0.99 ** step
            if scale <= found[0]:
                break
            places = place(scale)
            if places is not None:
                return scale, places
    return found


def _read(rows, name, kind, width=1):
    values = np.empty(len(rows) * width, kind)
    rows.foreach_get(name, values)
    return values.reshape(-1, width) if width > 1 else values


def _write(rows, name, values):
    rows.foreach_set(name, np.asarray(values, np.float32).ravel())


def _only(thing):
    bpy.context.view_layer.update()
    for other in bpy.context.view_layer.objects:
        other.select_set(False)
    thing.select_set(True)
    bpy.context.view_layer.objects.active = thing


def redraw(shape, thing, model, size, margin):
    """Draw the colours that the model has now at their new places. Returns the colours, and the see-through parts or None."""
    mesh, spots, tints, skins, materials = thing.data, [], [], [], {}
    with tempfile.TemporaryDirectory() as work:
        for part in model.parts:
            number, places, tint = model.colour(part)
            spots.append((places if places is not None else np.zeros((len(part.points), 2)))[part.corners])
            clear = model.see_through(part.primitive)
            tint[:, 3] = tint[:, 3] if clear else 1
            tints.append(tint[part.corners])
            if (number, clear) not in materials:
                materials[number, clear] = len(materials), _material(None if number is None else model.picture(number), clear, work)
            skins.append(np.full(len(part.corners), materials[number, clear][0]))
        spots, tints = np.concatenate(spots)[shape.whole], np.concatenate(tints)[shape.whole]
        _write(mesh.uv_layers.new(name="before").uv, "vector", spots * (1, -1) + (0, 1))
        for name, rows in (("tint", tints[:, :, :3]), ("clear", np.repeat(tints[:, :, 3:], 3, 2))):
            _write(mesh.color_attributes.new(name, "FLOAT_COLOR", "CORNER").data, "color", np.pad(rows, ((0, 0), (0, 0), (0, 1)), constant_values=1))
        for _, material in materials.values():
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", np.concatenate(skins)[shape.whole].astype(np.int32))
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device, scene.cycles.samples, scene.cycles.seed, scene.cycles.use_denoising = "CPU", 4, 0, False
        colour = _bake(thing, "colour", "sRGB", size, margin)
        clear = _bake(thing, "clear", "Non-Color", size, margin)[:, :, 0] if any(clear for _, clear in materials) else None
    return colour, clear


def _material(picture, clear, work):
    """A material that shines with the picture times the tint, and another way out for how see-through it is."""
    material = bpy.data.materials.new("drawn")
    tree = material.node_tree
    tree.nodes.clear()
    exit = tree.nodes.new("ShaderNodeOutputMaterial")

    def join(kind, *sources, **settings):
        node = tree.nodes.new(kind)
        for name, value in settings.items():
            setattr(node, name, value)
        inputs = [slot for slot in node.inputs if slot.enabled]
        for slot, source in zip(inputs, sources):
            if isinstance(source, (int, float)):
                slot.default_value = source
            elif source:
                tree.links.new(source, slot)
        return [slot for slot in node.outputs if slot.enabled]

    colour = join("ShaderNodeVertexColor", layer_name="tint")[0]
    alpha = join("ShaderNodeVertexColor", layer_name="clear")[0]
    if picture:
        content, (across, down), sharp = picture
        path = os.path.join(work, f"picture{len(os.listdir(work))}")
        with open(path, "wb") as f:
            f.write(content)
        try:
            image = bpy.data.images.load(path)
            image.pack()
        except RuntimeError:
            image = None
        if image is None or not image.size[0]:
            raise Unreadable("a picture of this model is missing or damaged", "model.missing-files", "export it as glb with its pictures inside")
        image.alpha_mode = "CHANNEL_PACKED"         # the colour under a see-through part stays as it is
        place = join("ShaderNodeUVMap", uv_map="before")[0]
        if across != down:      # Blender knows only one way for both directions
            x, y, _ = join("ShaderNodeSeparateXYZ", place)
            place = join("ShaderNodeCombineXYZ", _go_on(join, x, across), _go_on(join, y, down))[0]
        kind = {33071: "EXTEND", 33648: "MIRROR"}.get(across, "REPEAT") if across == down else "EXTEND"
        drawn = join("ShaderNodeTexImage", place, extension=kind, interpolation="Closest" if sharp else "Linear", image=image)
        colour = join("ShaderNodeVectorMath", colour, drawn[0], operation="MULTIPLY")[0]
        if clear:
            alpha = join("ShaderNodeMath", alpha, drawn[1], operation="MULTIPLY")[0]
    for name, source in (("colour", colour), ("clear", alpha)):
        glow = tree.nodes.new("ShaderNodeEmission")
        glow.name = name
        tree.links.new(source, glow.inputs["Color"])
    exit.name = "exit"
    return material


def _go_on(join, value, how):
    """How a picture goes on past its edge in one direction."""
    if how == 33071:
        return value
    return join("ShaderNodeMath", value, 1.0, operation="PINGPONG")[0] if how == 33648 else join("ShaderNodeMath", value, operation="FRACT")[0]


def _bake(thing, way, space, size, margin):
    """The light that comes out this way, drawn at the new places: rows from the top, 8 bits a value."""
    picture = bpy.data.images.new("picture", size, size)
    picture.colorspace_settings.name = space
    for material in thing.data.materials:
        tree = material.node_tree
        tree.links.new(tree.nodes[way].outputs[0], tree.nodes["exit"].inputs["Surface"])
        target = tree.nodes.new("ShaderNodeTexImage")
        target.image = picture
        tree.nodes.active = target
    _only(thing)
    bpy.ops.object.bake(type="EMIT", uv_layer=LAYOUT, margin=margin, margin_type="EXTEND", use_clear=True,
                        use_selected_to_active=False, target="IMAGE_TEXTURES", save_mode="INTERNAL")
    rows = np.empty(size * size * 4, np.float32)
    picture.pixels.foreach_get(rows)
    return np.rint(rows.reshape(size, size, 4)[::-1, :, :3] * 255).clip(0, 255).astype(np.uint8)


def draw_layout(flat, size):
    """The outlines of the pieces on a see-through picture, to lay over a painting. Finer lines show the triangles."""
    ends = np.rint(flat * [size, -size] + [0, size] - 0.5).astype(np.int64)
    lines = np.concatenate((ends, np.roll(ends, -1, 1)), 2).reshape(-1, 4)
    swap = (lines[:, 0] > lines[:, 2]) | ((lines[:, 0] == lines[:, 2]) & (lines[:, 1] > lines[:, 3]))
    lines[swap] = lines[swap][:, [2, 3, 0, 1]]
    lines, times = np.unique(lines, axis=0, return_counts=True)
    guide = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pen = ImageDraw.Draw(guide)
    if len(flat) < size * size / 200:        # more would only make it grey
        for line in lines[times > 1].tolist():
            pen.line(line, fill=(90, 90, 90, 110))
    for line in lines[times == 1].tolist():
        pen.line(line, fill=(0, 0, 0, 255), width=max(1, size // 1024))
    return guide


def draw_checker(size):
    """Numbered squares: on the model they show where the layout is stretched, turned or cut."""
    picture = Image.new("RGB", (size, size))
    pen, step = ImageDraw.Draw(picture), size / 8
    font = ImageFont.load_default(max(6, size // 24))
    for row in range(8):
        for column in range(8):
            light = (row + column) % 2
            shade = tuple(int(part) for part in np.array([(column + 1) * 28, (row + 1) * 28, 190]) * (1 if light else 0.6))
            box = [round(column * step), round(row * step), round((column + 1) * step), round((row + 1) * step)]
            pen.rectangle(box, fill=shade)
            pen.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), "ABCDEFGH"[row] + str(column + 1),
                     fill="black" if light else "white", font=font, anchor="mm")
    return picture
