"""Give a still figure a skeleton, and tie each point of its surface to the bones that move it."""
import copy

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

import glb
import joints

# Each bone: the one that holds it, the joint where it starts and the one it points to.
BONES = {"Hips": (None, "hips", "spine"), "Spine": ("Hips", "spine", "chest"), "Chest": ("Spine", "chest", "neck"),
         "Neck": ("Chest", "neck", "head"), "Head": ("Neck", "head", "headEnd")}
for _side in ("Left", "Right"):
    for _name, _holder, _next in (("Shoulder", "Chest", "UpperArm"), ("UpperArm", "Shoulder", "LowerArm"), ("LowerArm", "UpperArm", "Hand"),
                                  ("Hand", "LowerArm", "HandEnd"), ("UpperLeg", "Hips", "LowerLeg"), ("LowerLeg", "UpperLeg", "Foot"),
                                  ("Foot", "LowerLeg", "Toes"), ("Toes", "Foot", "ToesEnd")):
        BONES[_side + _name] = (_holder if _holder in BONES else _side + _holder, _side.lower() + _name, _side.lower() + _next)
NAMES = list(BONES)
SMOOTH = 8       # rounds of blending each cell with those beside it
COLOURS, PAPER = {"Left": "#d55e00", "Right": "#0072b2", "Middle": "#222222"}, "#f4f4f2"


class Rig(glb.Model):
    """A model that gets bones. Everything that is not the shape or the order of its parts stays as it is in the file."""

    def __init__(self, path):
        super().__init__(path)
        if self.json.get("skins"):
            raise joints.Unclear("this model already has a skeleton", "model.has-bones", "animate it as it is, or export it without its armature first")
        if "EXT_mesh_gpu_instancing" in self.json.get("extensionsUsed", []):
            raise joints.Unclear("this model is a scene of many copies, not one figure", "figure.no-legs", "export the figure alone")
        self.shown = self._shown()
        self._gather()

    def _gather(self):
        """All points where the file shows them, and the triangles between them. Parts that share one list of points get it once."""
        parts = {id(part.primitive): part for part in self.parts}
        points, corners, self.starts, size = [], [], {}, 0
        for mesh, place, _ in self.shown:
            for primitive in self.json["meshes"][mesh]["primitives"]:
                number = primitive["attributes"]["POSITION"]
                key = number, place.tobytes()
                if key not in self.starts:
                    points.append(self.values(number) @ place[:3, :3].T + place[:3, 3])
                    self.starts[key] = size
                    size += len(points[-1])
                if id(primitive) in parts:
                    part = parts[id(primitive)]
                    corners.append(part.own[part.corners] + self.starts[key])
        self.points = np.concatenate(points) if points else np.zeros((0, 3))
        self.corners = np.concatenate(corners) if corners else np.zeros((0, 3), int)

    def stand_up(self):
        """Some programs count height along z. In other files the figure then lies on its back."""
        up = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        self.shown = [(mesh, up @ place, name) for mesh, place, name in self.shown]
        self._gather()

    def _shown(self):
        """Each mesh that the file shows, once for every place where it stands, and what it is called there."""
        nodes, scenes = self.json.get("nodes", []), self.json.get("scenes", [])
        below = {child for node in nodes for child in node.get("children", [])}
        first = scenes[self.json.get("scene", 0)].get("nodes", []) if scenes else [number for number in range(len(nodes)) if number not in below]
        waiting, found, seen = [(number, np.eye(4)) for number in reversed(first)], [], set()
        while waiting:
            number, place = waiting.pop()
            if number in seen:
                raise glb.Unreadable("the parts of this model are fastened to each other in a circle")
            seen.add(number)
            node = nodes[number]
            place = place @ glb._matrix(node)
            if "mesh" in node:
                found.append((node["mesh"], place, node.get("name") or self.json["meshes"][node["mesh"]].get("name", "Figure")))
            waiting += [(child, place) for child in reversed(node.get("children", []))]
        return found

    def write(self, path, skeleton):
        """Save as GLB with these bones."""
        model = self.json
        before, self.added = len(model["bufferViews"]), []
        nodes, inverse = _nodes(skeleton.places, skeleton.turn)
        meshes, tied, settled = [], {}, {}
        for number, place, name in self.shown:
            mesh = copy.deepcopy(model["meshes"][number])
            for primitive in mesh["primitives"]:
                attributes, key = primitive["attributes"], (primitive["attributes"]["POSITION"], place.tobytes())
                if key not in tied:
                    start = self.starts[key]
                    which, shares = _strongest(skeleton.weights[start:start + model["accessors"][key[0]]["count"]])
                    tied[key] = {"JOINTS_0": self._list(which.astype("u1"), {"componentType": 5121, "type": "VEC4"}),
                                 "WEIGHTS_0": self._list(shares.astype("<f4"), {"componentType": 5126, "type": "VEC4"})}
                self._settle(primitive, place, settled)
                kept = {other: value for other, value in attributes.items() if not other.startswith(("JOINTS_", "WEIGHTS_"))}
                primitive["attributes"] = {**kept, **tied[key]}
            nodes.append({"name": name, "mesh": len(meshes), "skin": 0})
            meshes.append(mesh)
        matrices = self._list(inverse.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), {"componentType": 5126, "type": "MAT4"}, None)
        model["skins"] = [{"name": "Skeleton", "joints": list(range(len(NAMES))), "skeleton": 0, "inverseBindMatrices": matrices}]
        model["meshes"], model["nodes"] = meshes, nodes
        model["scene"], model["scenes"] = 0, [{"nodes": [0, *range(len(NAMES), len(nodes))]}]
        for gone in ("animations", "cameras"):
            model.pop(gone, None)
        lights = "KHR_lights_punctual"
        model["extensions"] = {name: value for name, value in model.get("extensions", {}).items() if name != lights}
        for key in ("extensionsUsed", "extensionsRequired"):
            model[key] = [name for name in model.get(key, []) if name != lights]
        for key in ("extensions", "extensionsUsed", "extensionsRequired"):
            if not model[key]:
                del model[key]
        self._save(path, keep=0 if all(name.startswith("KHR_") or name in glb.KNOWN for name in model.get("extensionsUsed", [])) else before)

    def _settle(self, primitive, place, settled):
        """Put the shape where it stands, because a mesh that follows bones has no place of its own."""
        if np.array_equal(place, np.eye(4)):
            return
        turn = place[:3, :3]
        for attributes in (primitive["attributes"], *primitive.get("targets", [])):
            change = attributes is not primitive["attributes"]      # a shape the figure can take is saved as the way each point goes
            for name, number in attributes.items():
                if name not in ("POSITION", "NORMAL", "TANGENT"):
                    continue
                key = number, name, change, place.tobytes()
                if key not in settled:
                    rows = self.values(number)
                    rows[:, :3] = rows[:, :3] @ (np.linalg.inv(turn) if name == "NORMAL" else turn.T)
                    if name == "POSITION":
                        rows += 0 if change else place[:3, 3]
                    elif not change:
                        rows[:, :3] = _unit(rows[:, :3])
                    rows[:, 3:] *= np.sign(np.linalg.det(turn))
                    settled[key] = self._list(rows.astype("<f4"), {"componentType": 5126, "type": f"VEC{rows.shape[1]}"}, limits=name == "POSITION")
                attributes[name] = settled[key]
        mode = primitive.get("mode", glb.TRIANGLES)
        if np.linalg.det(turn) < 0 and mode in (glb.TRIANGLES, glb.STRIP, glb.FAN):      # or a mirrored part would show its back
            count = self.json["accessors"][primitive["attributes"]["POSITION"]]["count"]
            order = self.raw(primitive["indices"]).ravel().astype(np.int64) if "indices" in primitive else np.arange(count)
            order = glb._triangles(order, mode)[:, ::-1].reshape(-1, 1).astype("<u4")
            primitive["indices"] = self._list(order, {"componentType": 5125, "type": "SCALAR"}, 34963)
            primitive.pop("mode", None)


def _unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def _nodes(places, turn):
    """The bones as nodes, and for each the matrix that brings the figure into its space. Every bone points along y and bends around x."""
    front, nodes, worlds = turn[2], [], {}
    for name, (holder, start, end) in BONES.items():
        along = _unit((places[end] - places[start])[None])[0]
        ahead = front if abs(along @ front) < 0.9 else turn[1]
        ahead = _unit((ahead - along * (ahead @ along))[None])[0]
        world = np.eye(4)
        world[:3, :3] = np.stack([np.cross(along, ahead), along, ahead], 1)
        world[:3, 3] = places[start]
        worlds[name] = world
        own = np.linalg.inv(worlds[holder]) @ world if holder else world
        nodes.append({"name": name, "translation": own[:3, 3].tolist(), "rotation": _quaternion(own[:3, :3])})
        if holder:
            nodes[NAMES.index(holder)].setdefault("children", []).append(len(nodes) - 1)
    return nodes, np.linalg.inv(np.stack([worlds[name] for name in NAMES]))


def _quaternion(turn):
    """x, y, z and w of a turn, from the largest of them for the best precision."""
    a = turn
    four = np.array([[1 + a[0, 0] - a[1, 1] - a[2, 2], a[0, 1] + a[1, 0], a[0, 2] + a[2, 0], a[2, 1] - a[1, 2]],
                     [a[0, 1] + a[1, 0], 1 - a[0, 0] + a[1, 1] - a[2, 2], a[1, 2] + a[2, 1], a[0, 2] - a[2, 0]],
                     [a[0, 2] + a[2, 0], a[1, 2] + a[2, 1], 1 - a[0, 0] - a[1, 1] + a[2, 2], a[1, 0] - a[0, 1]],
                     [a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1], 1 + a[0, 0] + a[1, 1] + a[2, 2]]])
    row = four[np.diag(four).argmax()]
    return (row / np.linalg.norm(row)).tolist()


def _strongest(weights):
    """The four bones that count most for each point, and their shares, which add up to one."""
    numbers = np.argsort(-weights, axis=1)[:, :4]
    shares = np.take_along_axis(weights, numbers, 1)
    shares[shares < 0.01] = 0
    shares /= shares.sum(1, keepdims=True)
    numbers[shares == 0] = 0
    return numbers, shares


def tie(figure, points, corners):
    """How much each point follows each bone. Ways are measured through the inside of the figure, so that an arm does not pull at the hip it hangs
    next to, and a bone reaches as far as the part around it is thick."""
    solid = figure.solid
    full = np.flatnonzero(solid.full)
    lines, least = _lines(figure)
    far = np.stack([solid.reach(cells).ravel()[full].astype(np.float32) for cells in lines])
    far = np.maximum(np.where(far < 0, 1e4, far), 0.5)
    # Legs that touch each other stay two legs: below the crotch a cell follows the leg whose foot is nearer.
    right, left = (solid.reach(cells).ravel()[full] for cells in figure.feet)
    under = np.clip((figure.crotch - np.argwhere(solid.full)[:, 1]) / (0.03 * joints.FINE), 0, 1) * 20
    for side, other in (("Left", left > right), ("Right", right > left)):
        legs = [number for number, name in enumerate(BONES) if name.startswith(side) and name.endswith(("Leg", "Foot", "Toes"))]
        far[legs] *= 1 + under * other
    thick = _thickness(solid, far, full, least)
    past = far - thick[:, None]         # how far outside the usual surface around each bone
    nearest = past.argmin(0)
    past -= past.min(0)
    pull = (1 + 2 * past / np.minimum(thick[:, None], thick[nearest])) ** -3
    pull /= pull.sum(0)
    where = np.full(solid.full.size, -1)
    where[full] = own = np.arange(len(full))
    beside = []
    for axis in range(3):
        stride = int(np.prod(solid.shape[axis + 1:]))
        for way in (stride, -stride):
            other = where[full + way]
            beside.append(np.where(other < 0, own, other))
    for row in pull:
        for _ in range(SMOOTH):
            row[:] = (row + sum(row[other] for other in beside)) / (len(beside) + 1)
    weights = _part_ways(_sample(solid, pull, where, points), points, corners)
    return _leg_ways(weights, points, corners, figure)


def _leg_ways(weights, points, corners, figure):
    """Below the place where the legs come apart each is a part of its own, so that one does not pull at the other where they touch."""
    legs = [[number for number, name in enumerate(NAMES) if name.startswith(side) and name.endswith(("Leg", "Foot", "Toes"))] for side in ("Left", "Right")]
    height = (points[:, 1] - figure.solid.low[1]) / figure.solid.step - figure.low
    for share in (0.97, 0.9, 0.8, 0.7, 0.6, 0.5):
        low = corners[(height < share * (figure.crotch - figure.low))[corners].all(1)]
        if not len(low):
            break
        own, part = _loose_parts(points, low)
        both = np.stack([np.bincount(part, weights[own][:, leg].sum(1)) for leg in legs])
        if (both.min(0) < 0.3 * both.max(0))[both.sum(0).argmax()]:
            return _part_ways(weights, points, low)
    return weights          # a long dress


def _surface(solid):
    return solid.full & ~np.logical_and.reduce([np.roll(solid.full, way, axis) for axis in range(3) for way in (1, -1)])


def _lines(figure):
    """The cells along each bone, and how far it is from there to the surface at least. Where a thick part meets a thin one, as the chest
    meets the neck, the bone of the thick part stops earlier. Otherwise the chin would follow the chest."""
    solid, spots = figure.solid, figure.joints
    places = np.argwhere(_surface(solid))

    def depth(line):
        return np.median([np.sqrt(((places + 0.5 - spot) ** 2).sum(1).min()) for spot in line[::len(line) // 9 + 1]])

    lines = []
    for name, (_, start, end) in BONES.items():
        one = np.array([spots[start][0], figure.crotch + 2, spots[start][2]]) if name == "Hips" else spots[start]
        lines.append(one + (spots[end] - one) * np.linspace(0, 1, int(np.linalg.norm(spots[end] - one) * 2) + 2)[:, None])
    least = np.array([max(1, depth(line)) for line in lines])
    found, inside = [], np.argwhere(solid.full)
    for name, line, own in zip(BONES, lines, least):
        holder, _, end = BONES[name]
        after = next((other for other, (_, start, _) in BONES.items() if start == end), None)
        first, last = (2.6 * max(0, own - least[NAMES.index(other)]) if other else 0 for other in (holder, after))      # two places to a cell
        most = int(0.3 * len(line))
        line = line[min(int(first), most):len(line) - min(int(last), most)]
        cells = np.unique(np.clip(line, 0, np.array(solid.shape) - 1).astype(int), axis=0)
        cells = cells[solid.full[tuple(cells.T)]]
        found.append(cells if len(cells) else inside[((inside - line.mean(0)) ** 2).sum(1).argmin()][None])
    return found, least


def _thickness(solid, far, full, least):
    """How thick the body is around each bone: the usual way to the surface there, but never much more than the shortest,
    because a cape or a stick in the hand is no part of the body."""
    far = far[:, _surface(solid).ravel()[full]]
    thick = least
    for _ in range(3):
        nearest = (far - thick[:, None]).argmin(0)
        usual = np.array([np.median(far[number][nearest == number]) if (nearest == number).any() else 0 for number in range(len(BONES))])
        thick = np.clip(usual, least, 1.6 * least)
    return thick.astype(np.float32)


def _part_ways(weights, points, corners):
    """A loose part, such as a hat or a belt, does not follow a bone far away in the skeleton that it only happens to touch."""
    if not len(corners):
        return weights
    own, part = _loose_parts(points, corners)
    sides = points[corners]
    area = np.linalg.norm(np.cross(sides[:, 1] - sides[:, 0], sides[:, 2] - sides[:, 0]), axis=1) / 6
    share = np.bincount(corners.ravel(), np.repeat(area, 3), len(points))[own]
    some = weights[own]
    held = np.stack([np.bincount(part, some[:, number] * share) for number in range(len(BONES))], 1)        # of each part, how much follows each bone
    first = np.arange(len(BONES)) == held.argmax(1)[:, None]        # the bone that the part follows most
    home = first | (held > 0.5 * held.sum(0))       # and those that have most of their surface in it
    keep = (home[:, :, None] & (_steps() <= 2)).any(1)
    usual = held * keep + 1e-9 * first
    usual /= usual.sum(1, keepdims=True)
    some = some * keep[part]
    weights = weights.copy()
    weights[own] = some + (1 - some.sum(1, keepdims=True)) * usual[part]        # in place of what was taken, what the whole part follows
    return weights


def _loose_parts(points, corners):
    """The points that these triangles use, and for each the number of its part. All that triangles join is one part, also across
    a seam, where a point is in the file twice."""
    own, corners = np.unique(corners, return_inverse=True)
    spots = points[own]
    _, same = np.unique(np.round(spots / max(np.ptp(spots, 0).max(), 1e-9) * 1e5).astype(np.int64), axis=0, return_inverse=True)
    same = same.ravel()
    corners = same[corners.reshape(-1, 3)]
    group = np.arange(same.max() + 1)
    while True:
        new = group.copy()
        lowest = group[corners].min(1)
        for corner in corners.T:
            np.minimum.at(new, corner, lowest)
            np.minimum.at(new, group[corner], lowest)
        new = new[new]
        if (new == group).all():
            return own, np.unique(group, return_inverse=True)[1][same]
        group = new


def _steps():
    """How many bones lie between each two in the skeleton."""
    far = np.where(np.eye(len(BONES)) > 0, 0, 99)
    for number, (holder, _, _) in enumerate(BONES.values()):
        if holder:
            far[number, NAMES.index(holder)] = far[NAMES.index(holder), number] = 1
    for middle in range(len(BONES)):
        far = np.minimum(far, far[:, [middle]] + far[[middle]])
    side = np.array([name.startswith("Left") * 1 - name.startswith("Right") for name in NAMES])
    return far + 2 * (side[:, None] * side < 0)         # the other arm or leg is further away than it looks


def _sample(solid, pull, where, points):
    """The values at these points, from the cells around each."""
    spots = (points - solid.low) / solid.step - 0.5
    low = np.floor(spots).astype(int)
    rest = spots - low
    found, sure = np.zeros((len(points), len(pull)), np.float32), np.full(len(points), 1e-9)
    for corner in np.ndindex(2, 2, 2):
        cells = np.clip(low + corner, 0, np.array(solid.shape) - 1)
        number = where[np.ravel_multi_index(tuple(cells.T), solid.shape)]
        share = np.abs(1 - np.array(corner) - rest).prod(1) * (number >= 0) + 1e-6 * (number >= 0)
        found += pull[:, number].T * share[:, None]
        sure += share
    found /= sure[:, None]
    return found / np.maximum(found.sum(1, keepdims=True), 1e-9)


class Skeleton:
    """What was found out about a figure: where its joints are, which way it looks and how its points follow the bones."""

    def __init__(self, model, flip=False):
        self.warnings = []
        try:
            self.turn, figure = joints.find(model.points, model.corners, flip)
        except joints.Unclear as problem:
            wide, tall, deep = np.ptp(model.points, 0)
            if problem.code == "figure.four-legs" or tall > 0.6 * deep:
                raise
            model.stand_up()
            try:
                self.turn, figure = joints.find(model.points, model.corners, flip)
            except joints.Unclear:
                raise problem from None
            self.warnings.append("the figure was lying on its back, so it was stood up")
        self.weights = tie(figure, model.points @ self.turn.T, model.corners)
        self.places = {name: figure.solid.place(spot - 0.5) @ self.turn for name, spot in figure.joints.items()}
        if figure.copied:
            other = {"left": "right", "right": "left"}[figure.copied]
            self.warnings.append(f"the {figure.copied} hand holds something or touches the body, so the joints of that arm were placed like those of the "
                                 f"{other} arm; check them in the picture")


def draw(model, skeleton, height=900):
    """The figure from its front and from its left side, with its bones drawn in."""
    middle, tall = (model.points.min(0) + model.points.max(0)) / 2, np.ptp(model.points[:, 1])
    points, step = (model.points - middle) @ skeleton.turn.T, tall / (0.9 * height)
    corners = points[model.corners]
    normal = _unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    views = []
    for name, across, ahead in (("front", [1, 0, 0], [0, 0, 1]), ("its left side", [0, 0, -1], [1, 0, 0])):
        flat = np.array([across, [0, -1, 0], ahead], float)
        half = int(np.abs(points @ flat[0]).max() / step) + height // 20
        picture, scale = _shade(corners @ flat.T, normal @ flat.T, half, height, step), 2
        picture = picture.resize((picture.width * scale, height * scale), Image.Resampling.BICUBIC)
        pen = ImageDraw.Draw(picture)
        spots = {joint: tuple((((place - middle) @ skeleton.turn.T @ flat.T)[:2] / step + (half, height / 2)) * scale)
                 for joint, place in skeleton.places.items()}
        for wide, paint in ((11, None), (6, COLOURS)):
            for bone, (_, start, end) in BONES.items():
                if name != "front" and bone.startswith("Right"):
                    continue
                side = next((side for side in ("Left", "Right") if bone.startswith(side)), "Middle")
                pen.line([spots[start], spots[end]], paint[side] if paint else "white", wide)
                x, y = spots[start]
                pen.ellipse([x - wide, y - wide, x + wide, y + wide], paint[side] if paint else "white")
        picture = picture.resize((picture.width // scale, height), Image.Resampling.LANCZOS)
        ImageDraw.Draw(picture).text((height // 50, height // 50), name, "#444444", ImageFont.load_default(height // 36))
        views.append(picture)
    sheet = Image.new("RGB", (sum(view.width for view in views), height), PAPER)
    for number, view in enumerate(views):
        sheet.paste(view, (sum(other.width for other in views[:number]), 0))
    return sheet


def _shade(corners, normal, half, height, step):
    """The surface in light grey, lit from where it is seen. Nearer points are painted over those further away."""
    picture = np.full((height, 2 * half, 3), ImageColor.getrgb(PAPER), np.uint8)
    nearest = np.full(height * 2 * half, -np.inf)
    light = (np.abs(normal @ _unit(np.array([[-0.3, -0.5, 0.8]]))[0]) * 90 + 130).astype(np.uint8)      # a surface may be inside out
    shown = np.zeros(height * 2 * half, np.uint8)
    for spots, numbers in joints.spread_out(corners / step, 0.7):
        place = np.rint(spots[:, 1] + height / 2).astype(int) * 2 * half + np.rint(spots[:, 0] + half).astype(int)
        np.maximum.at(nearest, place, spots[:, 2])
        seen = spots[:, 2] == nearest[place]
        shown[place[seen]] = light[numbers[seen]]
    hit = np.isfinite(nearest).reshape(height, 2 * half)
    picture[hit] = shown.reshape(height, 2 * half)[hit][:, None]
    return Image.fromarray(picture)
