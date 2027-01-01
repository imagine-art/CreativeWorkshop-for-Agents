"""Bend a drawn character like a puppet: bones carry the parts, and the paper between them gives way without tearing.

The shape is covered with small squares. Squares near a bone follow that bone, the rest stay as rigid as they can (Sorkine
and Alexa, "As-Rigid-As-Possible Surface Modeling", 2007). Where two parts touch without being connected, such as legs
drawn close together, the square is there twice, once for each part (Molino, Bao and Fedkiw, "A Virtual Node Algorithm",
2004), so the parts can move away from each other.
"""
import math

import cv2
import numpy as np

import figure

CELL = 11               # side of a square, in pixels of the shape
HOLD = 6.0              # how firmly a bone holds the squares around it
ROUNDS = 6              # rounds of settling per frame
ORDER = ("left leg", "right leg", "body", "left arm", "right arm")      # from back to front


def turn(degrees):
    """Rotation of the picture plane, clockwise as seen."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s], [s, c]])


def carry(matrix, start, end):
    """The move that turns by a matrix and brings one point to another."""
    return np.c_[matrix, end - matrix @ start]


def along(move, point):
    return move[:, :2] @ point + move[:, 2]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Mesh:
    """The squares that cover a shape: corners `at`, the corners `near` each of them, triangles, and the piece of shape that each
    pixel belongs to."""

    def __init__(self, mask):
        height, width = mask.shape
        rows, columns = math.ceil(height / CELL), math.ceil(width / CELL)
        self.piece = np.full(mask.shape, -1, np.int32)
        spots, count = [], 0
        for row in range(rows):
            for column in range(columns):
                tile = np.s_[row * CELL:(row + 1) * CELL, column * CELL:(column + 1) * CELL]
                if not mask[tile].any():
                    continue
                parts, labels = cv2.connectedComponents(mask[tile], connectivity=8)
                for part in range(1, parts):
                    self.piece[tile][labels == part] = count
                    spots.append((column, row))
                    count += 1
        self.spots = np.array(spots)
        # Every piece starts with four corners of its own. Pieces that touch across an edge share the two on that edge.
        leader = list(range(4 * count))

        def find(n):
            while leader[n] != n:
                leader[n] = leader[leader[n]]
                n = leader[n]
            return n

        self.touching = set()
        for first, second, mine, other in ((self.piece[:, CELL - 1:-1:CELL], self.piece[:, CELL::CELL], (1, 2), (0, 3)),
                                           (self.piece[CELL - 1:-1:CELL], self.piece[CELL::CELL], (3, 2), (0, 1))):
            both = (first >= 0) & (second >= 0)
            for a, b in set(zip(first[both].tolist(), second[both].tolist())):
                self.touching.add((a, b))
                for one, two in zip(mine, other):
                    leader[find(4 * a + one)] = find(4 * b + two)
        names = np.array([find(n) for n in range(4 * count)])
        used, corners = np.unique(names, return_inverse=True)
        self.corners = corners.reshape(count, 4)
        offsets = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
        self.at = ((self.spots[used // 4] + offsets[used % 4]) * CELL).astype(float) - .5
        c = self.corners
        self.triangles = np.concatenate([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])
        edges = np.concatenate([c[:, [0, 1]], c[:, [1, 2]], c[:, [2, 3]], c[:, [3, 0]], c[:, [0, 2]], c[:, [1, 3]]])
        self.edges = np.unique(np.sort(edges, 1), axis=0)

        self.near = [[] for _ in self.at]
        for (a, b), size in zip(self.edges.tolist(), np.linalg.norm(self.at[self.edges[:, 0]] - self.at[self.edges[:, 1]], axis=1)):
            self.near[a].append((b, size))
            self.near[b].append((a, size))


def skeleton(joints):
    """({bone: lines that it carries}, {bone: points where it bends}). The body also has lines to the parts that hang on it."""
    hips, chest = joints["hips"], joints["chest"]
    middle = (hips + chest) / 2
    lines = {"pelvis": [(hips, middle)], "chest": [(middle, chest)]}
    bends = {"pelvis": [middle], "chest": [middle]}
    if "head" in joints:
        lines["chest"].append((chest, joints["neck"]))
        lines["head"], bends["head"] = [(joints["neck"], joints["head"])], [joints["neck"]]
    for side in ("left", "right"):
        if f"{side}_hand" in joints:
            shoulder, elbow, hand = (joints[f"{side}_{name}"] for name in ("shoulder", "elbow", "hand"))
            lines["chest"].append((chest, shoulder))
            lines[f"{side} upper arm"], bends[f"{side} upper arm"] = [(shoulder, elbow)], [shoulder, elbow]
            lines[f"{side} lower arm"], bends[f"{side} lower arm"] = [(elbow, hand)], [elbow]
        if f"{side}_foot" in joints:
            hip, knee, foot = (joints[f"{side}_{name}"] for name in ("hip", "knee", "foot"))
            ankle = foot + (knee - foot) * .22
            lines["pelvis"].append((hips, hip))
            lines[f"{side} thigh"], bends[f"{side} thigh"] = [(hip, knee)], [hip, knee]
            lines[f"{side} shin"], bends[f"{side} shin"] = [(knee, foot + (knee - foot) * .3)], [knee, ankle]
            lines[f"{side} foot"], bends[f"{side} foot"] = [(foot, foot)], [ankle]
    return lines, bends


class Puppet:
    """A character with bones. Everything is measured in pixels of its picture, from the top left of the character's box."""

    def __init__(self, character):
        origin, scale = np.array(character.box[:2]), character.scale
        grown = cv2.dilate(character.mask, figure.disc(2))
        mesh = self.mesh = Mesh(grown)
        thick = figure.depth(character.mask)
        joints = {name: (point - origin) * scale - .5 for name, point in character.joints.items()}
        self._bones(joints, thick)
        self._settle()

        self.at = (mesh.at + .5) / scale
        self.rest = {name: (point + .5) / scale for name, point in joints.items()}
        self.thick = {name: self._thick(thick, point) / scale for name, point in joints.items()}
        ys = np.flatnonzero(character.mask.any(1))
        self.floor, self.tall = (ys[-1] + 1) / scale, (ys[-1] + 1 - ys[0]) / scale
        self.offset = origin.astype(float)

    def has(self, part):
        return all(joint in self.rest for joint in figure.PARTS[part])

    @staticmethod
    def _thick(thick, point):
        x, y = np.clip(point.round().astype(int), 0, np.array(thick.shape[::-1]) - 1)
        return max(1.5, float(thick[max(0, y - 3):y + 4, max(0, x - 3):x + 4].max()))

    def _bones(self, joints, thick):
        """Which bone each corner follows, and how firmly."""
        (lines, bends), mesh = skeleton(joints), self.mesh
        self.bones = list(lines)
        # A limb is as thick as its middle joint. Where it grows out of the body, the body's thickness is not its own.
        most = dict.fromkeys(self.bones, np.inf)
        for bone in self.bones:
            if " " in bone:
                most[bone] = 1.25 * self._thick(thick, joints[f"{bone.split()[0]}_{'elbow' if 'arm' in bone else 'knee'}"])
        far = []
        for bone in self.bones:
            starts = []
            for a, b in lines[bone]:
                for share in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 4) + 1)):
                    spot = a + (b - a) * share
                    x, y = np.clip(spot.round().astype(int), 0, np.array(thick.shape[::-1]) - 1)
                    if mesh.piece[y, x] >= 0:
                        starts += [(np.linalg.norm(mesh.at[corner] - spot) - min(most[bone], thick[y, x]), corner)
                                   for corner in mesh.corners[mesh.piece[y, x]].tolist()]
            far.append(figure.walk(mesh.near, starts)[0])
        self.owner, beyond = np.argmin(far, 0), np.min(far, 0)
        hold = np.ones(len(mesh.at))

        def loosen(bone, point, free, fade):
            """Let go of a bone's squares that are so near to a point, and bit by bit less of the ones behind them."""
            mine = self.owner == self.bones.index(bone)
            hold[mine] *= smooth((np.linalg.norm(mesh.at[mine] - point, axis=1) - free) / fade)

        for bone in self.bones:
            for point in bends[bone]:
                size = max(CELL * .6, min(most[bone], self._thick(thick, point)))
                loosen(bone, point, .3 * size, .9 * size)
            if bone.endswith(("upper arm", "thigh")):                   # the body around it gives way too, about as far as it is thick
                loosen("chest" if "arm" in bone else "pelvis", bends[bone][0], .5 * most[bone], most[bone])
        size = np.array([min(most[bone], max(self._thick(thick, a) for a, _ in lines[bone])) for bone in self.bones])[self.owner]
        self.hold = HOLD * hold * np.clip(1 - np.maximum(beyond, 0) / (1.5 * size), 0, 1) + 1e-4

    def _settle(self):
        count = len(self.mesh.at)
        system = np.diag(self.hold)
        a, b = self.mesh.edges.T
        np.add.at(system, (a, a), 1)
        np.add.at(system, (b, b), 1)
        np.add.at(system, (a, b), -1)
        np.add.at(system, (b, a), -1)
        self.solve = np.linalg.inv(system).astype(np.float32)
        self.pair = np.concatenate([a, b]), np.concatenate([b, a])
        # How much each corner belongs to each bone. It changes smoothly, which makes a good first guess for a bend.
        self.share = self.solve @ np.where(self.owner[:, None] == np.arange(len(self.bones)), self.hold[:, None], 0).astype(np.float32)
        self.count = count

    def bend(self, moves):
        """Where the corners go when each bone makes its move."""
        moves = np.array([moves[bone] for bone in self.bones])
        goals = np.einsum("bij,nj->bni", moves[:, :, :2], self.at) + moves[:, None, :, 2]
        now = np.einsum("nb,bni->ni", self.share, goals).astype(np.float32)
        held = (goals[self.owner, np.arange(self.count)] * self.hold[:, None]).astype(np.float32)
        a, b = self.pair
        x, y = (self.at[a] - self.at[b]).T
        for _ in range(ROUNDS):
            u, v = (now[a] - now[b]).T
            c, s = np.bincount(a, x * u + y * v, self.count), np.bincount(a, x * v - y * u, self.count)
            size = np.hypot(c, s) + 1e-9
            c, s = c / size, s / size
            c, s = (c[a] + c[b]) / 2, (s[a] + s[b]) / 2
            pull = np.stack([np.bincount(a, c * x - s * y, self.count), np.bincount(a, s * x + c * y, self.count)], 1)
            now = self.solve @ (pull.astype(np.float32) + held)
        return now

    def grow(self, now, moves, bone, start, end, size):
        """Make a bent limb thicker from the start of its bone to the end, and all that is beyond the end this many times larger."""
        n = self.bones.index(bone)
        mine = self.owner == n
        way = end - start
        share = np.clip((self.at[mine] - start) @ way / max(way @ way, 1e-6), 0, 1)[:, None]
        middle = (start + share * way) @ moves[bone][:, :2].T + moves[bone][:, 2]
        now[mine] += (now[mine] - middle) * (size - 1) * share


def unbend(source, goal):
    """(for each bent triangle the matrix that leads back to the flat paper, as a row; how large it is, below 0 when turned over)."""
    to, back = (np.stack([at[:, 1] - at[:, 0], at[:, 2] - at[:, 0]], 2) for at in (goal, source))
    size = to[:, 0, 0] * to[:, 1, 1] - to[:, 0, 1] * to[:, 1, 0]
    size = np.where(np.abs(size) < 1e-6, 1e-6, size)
    undo = np.stack([to[:, 1, 1], -to[:, 0, 1], -to[:, 1, 0], to[:, 0, 0]], 1).reshape(-1, 2, 2) / size[:, None, None]
    matrix = back @ undo
    start = source[:, 0] - np.einsum("nij,nj->ni", matrix, goal[:, 0])
    return np.concatenate([matrix, start[..., None] - .5], 2).reshape(-1, 6).astype(np.float32), size


def pile(points, order, shape):
    """Which triangle is on top at each pixel, or -1, when they are laid down in this order. Points are in sixteenths of a pixel."""
    top = np.full(shape, -1, np.int32)
    for n in order:
        cv2.fillConvexPoly(top, points[n], n, cv2.LINE_8, 4)
    return top


def pick(ink, rows, x, y):
    """The colours that these pixels had before the bend. `rows` are the matrices of their triangles."""
    a, b, c, d, e, f = rows.T
    maps = np.full((math.ceil(len(x) / 1024) * 1024 or 1024, 2), -9, np.float32)        # OpenCV wants a picture, not a list
    maps[:len(x)] = np.stack([a * x + b * y + c, d * x + e * y + f], 1)
    return cv2.remap(ink, maps.reshape(-1, 1024, 2), None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 4)[:len(x)]


class Skin:
    """The colours of a puppet at the size of the film, cut into layers that pass over each other."""

    def __init__(self, puppet, character, zoom, turns=False):
        """`zoom` is the size of the film against the picture. `turns` says that the back of the character is needed too."""
        self.zoom, unit, mesh = zoom, zoom / character.scale, puppet.mesh
        self.at, self.square = puppet.at * zoom, (CELL * unit) ** 2
        size = tuple(max(1, round(n * zoom)) for n in character.solid.shape[::-1])
        solid, inks = character.solid[..., None], []
        for colour in (character.colour, *([character.behind()] if turns else [])):
            ink = np.dstack([colour * solid, 255 * solid]).astype(np.float32)
            ink = np.clip(cv2.resize(ink, size, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC), 0, 255)
            ink[..., :3] = np.minimum(ink[..., :3], ink[..., 3:])
            inks.append(ink)
        part = [f"{bone.split()[0]} {'arm' if 'arm' in bone else 'leg'}" if " " in bone else "body" for bone in puppet.bones]
        layer = np.array([ORDER.index(name) for name in part])[puppet.owner]
        pieces = np.array([np.bincount(layer[corners], minlength=len(ORDER)).argmax() for corners in mesh.corners])
        lower = np.array([bone.endswith(("lower arm", "shin", "foot")) for bone in puppet.bones])[puppet.owner]
        lower = lower[mesh.corners].sum(1) > 2
        count = len(pieces)
        full = np.bincount(mesh.piece[mesh.piece >= 0], character.mask[mesh.piece >= 0], count) / CELL ** 2
        xs, ys = (np.clip(((np.arange(n) + .5) / unit).astype(int), 0, most - 1) for n, most in zip(size, mesh.piece.shape[::-1]))
        piece = mesh.piece[ys][:, xs]
        self.layers = {}
        for n, name in enumerate(ORDER):
            mine = np.flatnonzero(pieces == n)
            if not len(mine):
                continue
            # A layer keeps a rim of the pieces it hangs on to, so that no gap shows at the cut.
            inside, near = np.zeros(count + 1, bool), np.zeros(count + 1, bool)
            inside[mine] = True
            for a, b in mesh.touching:
                near[a] |= inside[b]
                near[b] |= inside[a]
            core = inside[piece].astype(np.uint8)
            keep = core | (cv2.dilate(core, figure.disc(2)) & near[piece])
            # In a bent arm or leg the lower half goes over the upper one, and full squares over half empty ones.
            mine = mine[np.lexsort((full[mine], lower[mine]))]
            both = np.concatenate([mine, mine + count]).reshape(2, -1).T.ravel()
            self.layers[name] = mesh.triangles[both], [np.round(ink * keep[..., None]).astype(np.uint8) for ink in inks]

    def draw(self, corners, canvas, shift, order=ORDER, turn=1):
        """Paint the puppet, with its corners bent, over a float picture. `shift` is where its box starts on the canvas, and
        `order` names its layers from back to front. `turn` is how wide it is, below 0 when its back shows."""
        placed = corners * self.zoom + shift
        for name in order:
            if name not in self.layers:
                continue
            triangles, inks = self.layers[name]
            goal = placed[triangles]
            x0, y0 = np.maximum(np.floor(goal.min((0, 1))).astype(int) - 1, 0)
            x1, y1 = np.minimum(np.ceil(goal.max((0, 1))).astype(int) + 2, canvas.shape[1::-1])
            if x1 <= x0 or y1 <= y0:
                continue
            paint = self._layer(inks[turn < 0], self.at[triangles], goal, (x0, y0), (y1 - y0, x1 - x0), turn).astype(np.float32)
            under = canvas[y0:y1, x0:x1]
            under *= 1 - paint[..., 3:] / 255
            under[..., :3] += np.minimum(paint[..., :3], paint[..., 3:])
            if canvas.shape[2] == 4:
                under[..., 3:] += paint[..., 3:]

    def _layer(self, ink, source, goal, corner, shape, turn):
        """One bent layer: the part of it that starts at this corner and has this shape."""
        rows, size = unbend(source, goal)
        points = np.round((goal - np.add(corner, .5)) * 16).astype(np.int32)            # a pixel's middle is at half
        # Where the paper is folded over or squeezed flat, what lies whole on top hides it.
        whole = size / turn > .3 * self.square
        folded, whole = np.flatnonzero(~whole).tolist(), np.flatnonzero(whole).tolist()
        top, other = pile(points, folded + whole, shape), pile(points, folded + whole[::-1], shape)
        paint = np.zeros((*shape, 4), np.uint8)

        def look(ys, xs, of):
            return pick(ink, rows[of], xs.astype(np.float32) + corner[0] + .5, ys.astype(np.float32) + corner[1] + .5)

        ys, xs = np.nonzero(top >= 0)
        paint[ys, xs] = look(ys, xs, top[ys, xs])
        # What lies on top can be empty at its rim: then the part below it shows.
        ys, xs = np.nonzero((other >= 0) & (other != top) & (paint[..., 3] < 250))
        below = look(ys, xs, other[ys, xs])
        more = below[:, 3] > paint[ys, xs, 3]
        paint[ys[more], xs[more]] = below[more]
        return paint
