"""Turns the shaky points of one person into the movement of a skeleton whose bones keep their length.

Directions of the bones are smoothed, not places, and as seen from the chest: an arm that is hidden for a moment goes on with the body.
Axes of the scene: x to the right of the picture, y up, z towards the camera. Lengths are in metres."""
import math

import cv2
import numpy as np

BALANCE = 0.6                       # how much the balance of the body says about the tilt of the camera, beside what the picture says
SIDES = ("Left", "Right")
ARMS, LEGS = ((11, 13, 15), (12, 14, 16)), ((23, 25, 27), (24, 26, 28))
HEELS, TOES, KNUCKLES = (29, 30), (31, 32), ((19, 17), (20, 18))
FINGERS = (("Thumb", (1, 2, 3, 4)), ("Index", (5, 6, 7, 8)), ("Middle", (9, 10, 11, 12)), ("Ring", (13, 14, 15, 16)), ("Pinky", (17, 18, 19, 20)))
STATURE = 0.779                     # thigh, shin and trunk together, as a part of the height of a person
CALM, QUICK = 1.6, 7.0              # movements a second that stay when the body is slow, and when it is fast
OTHER = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, *(n + 1 if n % 2 else n - 1 for n in range(11, 33))]       # the same point on the other side
EVERYWHERE = list(range(1, 33))
LIMBS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
HIDDEN = 0.5                        # seen less well than this is a guess
STANDS, LEAVES = 0.35, 0.7          # metres a second below which a foot begins to stand, and above which it has left
SHORTEST_STAND = 0.12               # seconds
PALM = 0.36                         # from the wrist to the knuckles, as a part of the forearm
LONGEST_JUMP = 0.8                  # seconds
BLINK = 0.3                         # seconds
SPLAYED = math.radians(25)           # most that a foot turns sideways from where its knee points
TILTED = math.radians(45)            # a foot that seems to stand more steeply than this is partly believed
SOLE = 0.02                         # metres from the ball of the foot down to the floor


# ------------------------------------------------------------------ small tools

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def axes(**given):
    """Turned axes from two directions: the first is kept, the second only as far as it is square to the first."""
    (first, a), (second, b) = given.items()
    a = unit(a)
    b = unit(b - dot(a, b) * a)
    order = "xyz"
    third = (set(order) - {first, second}).pop()
    c = np.cross(a, b) if (order.index(second) - order.index(first)) % 3 == 1 else np.cross(b, a)
    found = {first: a, second: b, third: c}
    return np.stack([found[name] for name in order], -1)


def least_turn(a, b):
    """The smallest turn that takes direction a to direction b."""
    a, b = np.broadcast_arrays(unit(a), unit(b))
    v, c = np.cross(a, b), dot(a, b)[..., None]
    zero = np.zeros(v.shape[:-1])
    k = np.stack([np.stack([zero, -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], zero, -v[..., 0]], -1), np.stack([-v[..., 1], v[..., 0], zero], -1)], -2)
    return np.eye(3) + k + k @ k / np.maximum(1 + c, 1e-6)


def turn(matrices, vectors):
    return (matrices @ vectors[..., None])[..., 0]


def settle(y, w, bend, step=None, hold=None):
    """The calmest path near the values y with the weights w. `hold` is how firmly the path has to move by `step` from one picture to the next."""
    count, width = y.shape
    w, bend = np.broadcast_to(w, y.shape), np.broadcast_to(bend, y.shape)
    middle, next1, next2, right = w.copy() + 1e-9, np.zeros((count, width)), np.zeros((count, width)), w * y
    b = bend[1:-1]
    middle[:-2] += b
    middle[1:-1] += 4 * b
    middle[2:] += b
    next1[:-2] -= 2 * b
    next1[1:-1] -= 2 * b
    next2[:-2] += b
    if hold is not None:
        h = np.broadcast_to(hold, (count - 1, width))
        middle[:-1] += h
        middle[1:] += h
        next1[:-1] -= h
        right[:-1] -= h * step
        right[1:] += h * step
    d, e, f, z = np.zeros_like(middle), np.zeros_like(middle), np.zeros_like(middle), np.zeros_like(middle)
    for i in range(count):
        d[i] = middle[i] - (d[i - 1] * e[i - 1] ** 2 if i > 0 else 0) - (d[i - 2] * f[i - 2] ** 2 if i > 1 else 0)
        e[i] = (next1[i] - (d[i - 1] * e[i - 1] * f[i - 1] if i > 0 else 0)) / d[i]
        f[i] = next2[i] / d[i]
        z[i] = right[i] - (e[i - 1] * z[i - 1] if i > 0 else 0) - (f[i - 2] * z[i - 2] if i > 1 else 0)
    x = z / d
    for i in range(count - 2, -1, -1):
        x[i] -= e[i] * x[i + 1] + (f[i] * x[i + 2] if i + 2 < count else 0)
    return x


class Calm:
    def __init__(self, fps, smoothness):
        """smoothness 0 leaves nearly all, 0.5 is usual, 1 is very smooth."""
        self.fps, self.factor = fps, 4 ** (1 - 2 * smoothness)

    def bend(self, rate):
        return (self.fps / (2 * math.pi * rate * self.factor)) ** 4

    def __call__(self, y, w, rest=None, least=3e-4):
        """Values y of shape (pictures, n), calm where they are slow. Where w is 0, the path goes on, and after a second it nears `rest`."""
        w = np.broadcast_to(np.asarray(w, float).reshape(len(y), -1), y.shape)
        y = np.where(w > 0, np.nan_to_num(y), 0)
        faint = 0 if rest is None else least
        rest = np.zeros_like(y) if rest is None else np.broadcast_to(rest, y.shape)
        target = lambda weight: ((weight * y + faint * rest) / (weight + faint + 1e-12), weight + faint)
        middle = settle(*target(w), self.bend(3.5))
        off = np.linalg.norm(np.where(w > 0, y - middle, 0), axis=1, keepdims=True)         # a jump of one picture counts little
        usual = np.median(off[w.max(1) > 0.2]) if (w.max(1) > 0.2).any() else 1
        w = w / (1 + (off / (4 * max(usual, 0.02))) ** 4)
        slow, quick = (settle(*target(w), self.bend(rate)) for rate in (CALM, QUICK))
        speed = np.linalg.norm(np.gradient(middle, axis=0), axis=1, keepdims=True) * self.fps
        part = speed ** 2 / (speed ** 2 + 1.5 ** 2)
        part = settle(part, np.ones_like(part), self.bend(3.5)).clip(0, 1)
        return slow + part * (quick - slow)


def spans(flags, least=1):
    """[(first, after the last)] of the stretches where the flags are set."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= least]


# ------------------------------------------------------------------ from the pictures to the scene

def camera_turns(moves, size, focal):
    """How the camera has turned since the first picture, from the movement of the whole picture.

    A picture that moves can mean a camera that turns or one that is carried past something flat. Of the explanations that fit,
    take the one in which that is the floor or a wall, and which goes on from the picture before."""
    k = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]])
    turns, last = [], np.eye(3)
    for move in moves:
        if np.abs(move - np.eye(3))[:2].max() < 0.5 and np.abs(move[2, :2]).max() * max(size) < 1e-3:
            turns.append(last)          # not moved by even half a pixel
            continue
        _, found, _, normals = cv2.decomposeHomographyMat(move, k)
        choices = []
        for turned, normal in zip(found, normals):
            normal = normal.ravel()
            flat = max(normal[1], normal[2], -1)
            jump = math.acos(np.clip((np.trace(turned @ last.T) - 1) / 2, -1, 1))
            choices.append((jump + 0.3 * (1 - flat), turned))
        last = min(choices, key=lambda choice: choice[0])[1]
        turns.append(last)
    return np.array(turns)


def _keep_sides(shots, when, group, turned=False):
    """Seen from the side, the network sometimes takes the left leg for the right one, and from afar the back of a person for
    the front. Swap them back where they would otherwise jump: the way with the steadiest movement over the whole video wins."""
    if len(shots) < 4:
        return
    swapped = [OTHER[n] for n in group]
    points = np.array([[shot["points"][group], shot["points"][swapped]] for shot in shots])
    points = points / np.median([shot["side"] for shot in shots])
    steps = np.maximum(np.diff(when), 1e-3)
    own = np.array([0.0, 0.02])            # without a reason, the network is right
    total, came = np.add.outer(own, own), []
    for n in range(2, len(shots)):
        speed = (points[n - 1][None] - points[n - 2][:, None]) / steps[n - 2]           # before, last
        ahead = points[n - 1][None] + speed * min(steps[n - 1], 0.1)
        miss = np.linalg.norm(points[n][None, None] - ahead[:, :, None], axis=-1).mean(-1)          # before, last, now
        costs = total[:, :, None] + np.minimum(miss, 0.2) + own
        came.append(costs.argmin(0))
        total = costs.min(0)
    last, now = np.unravel_index(total.argmin(), (2, 2))
    ways = [now, last]
    for back in reversed(came):
        ways.append(back[ways[-1], ways[-2]])
    for shot, way in zip(shots, reversed(ways)):
        if way:
            _swap(shot, group, turned)


def _swap(shot, group, turned):
    swapped = [OTHER[n] for n in group]
    for name in ("points", "world", "seen"):
        shot[name] = shot[name].copy()
        shot[name][group] = shot[name][swapped]
    if turned:          # who is seen from the other side bends the other way
        shot["world"][:, 2] *= -1
        shot["hands"] = shot["hands"][::-1]


def _no_blink(shots, when):
    """Nobody turns their back and is in front again within a moment. The network can believe it, and pass through half-turned poses on the way."""
    across = np.array([shot["world"][11] - shot["world"][12] + shot["world"][23] - shot["world"][24] for shot in shots])
    across = unit(across * (1, 0, 1))
    usual = np.array([across[np.abs(when - now) < 3 * BLINK].mean(0) for now in when])
    clear = np.linalg.norm(usual, axis=1) > 0.3             # not while the person really turns
    for a, b in spans(clear & (dot(across, usual)[:, 0] < 0)):
        if when[b - 1] - when[a] < BLINK:
            for shot in shots[a:b]:
                _swap(shot, EVERYWHERE, True)


class Seen:
    """What the networks said about one person, on even times and along the axes of the scene."""

    def __init__(self, track, film, times, focal, turns, fps, down=None):
        numbers = np.array(sorted(track.seen_in))
        shots, when = [dict(track.seen_in[n]) for n in numbers], film["times"][numbers]
        near = np.abs(times[:, None] - when[None]).argmin(1)
        close = max(0.06, 0.75 * float(np.median(np.diff(when)))) if len(when) > 1 else 0.06
        self.there = np.abs(times - when[near]) < close
        _keep_sides(shots, when, EVERYWHERE, turned=True)
        _no_blink(shots, when)
        _keep_sides(shots, when, list(range(25, 33)))
        flat = lambda values: np.stack([np.interp(times, when, column) for column in np.asarray(values, float).reshape(len(when), -1).T], 1)
        points = flat([shot["points"] for shot in shots]).reshape(-1, 33, 2)
        world = flat([shot["world"] for shot in shots]).reshape(-1, 33, 3)
        self.sure = flat([shot["seen"] for shot in shots]) * self.there[:, None]
        turns = turns[numbers][near]
        # The feet where they would be had the camera stayed: what lies on the floor then keeps its place.
        back = np.linalg.inv(film["background"])[numbers][near]
        feet = np.concatenate([points[:, [*TOES, *HEELS]], np.ones((len(times), 4, 1))], -1) @ back.transpose(0, 2, 1)
        self.feet = (feet[..., :2] / feet[..., 2:] - np.array(film["size"]) / 2) / focal
        rays = np.concatenate([(points - np.array(film["size"]) / 2) / focal, np.ones((*points.shape[:2], 1))], -1)
        # The network sees the person in the middle of a picture of their own. Beside the middle of the video, the camera looks at them from the side.
        aside = least_turn(np.array([0, 0, 1.0]), rays[:, [23, 24]].mean(1))
        self.down = self._looks_down(world, aside, rays) if down is None else down
        turns, aside = turns @ nod(self.down), aside @ nod(self.down)
        world = world @ aside.transpose(0, 2, 1)
        world, place = deepen(world, rays, self.sure, fps)
        flip = np.array([1, -1, -1.0])
        back = turns.transpose(0, 2, 1)
        self.world = (world @ turns) * flip         # the axes of the first picture, but level
        self.place = turn(back, place) * flip
        self.rays = (rays @ turns) * flip
        self.eyes, self.level = rays[..., :2], nod(self.down).T * flip[:, None]       # as the camera itself saw it, and from its axes to those of the scene
        self.hands = []
        for side in (0, 1):
            found = [n for n, shot in enumerate(shots) if shot["hands"][side]]
            points, sure = np.zeros((len(times), 21, 3)), np.zeros(len(times))
            if found:
                index = np.abs(times[:, None] - when[found][None]).argmin(1)
                picked = [shots[found[i]]["hands"][side] for i in index]
                sure = np.array([p[1] for p in picked]) * (np.abs(times - when[found][index]) < close)
                wrist = ARMS[side][2]
                palm = PALM * usual_length(world, self.sure, [chain[1:] for chain in ARMS])
                size = np.maximum(world[:, wrist, 2] + place[:, 2], 0.1) / focal         # metres in one pixel
                points = (_deep_hand(np.array([p[0] for p in picked]) * size[:, None, None], palm) @ aside.transpose(0, 2, 1) @ turns) * flip
            self.hands.append((points, sure))

    def _looks_down(self, world, aside, rays):
        """How far the camera looks down, in radians. The network gives an upright person whatever the camera does, so the tilt is
        the one with which that person fits the picture best."""
        best = []
        for angle in np.radians(np.arange(-20, 41, 2)):
            tilted = world @ (aside @ nod(angle)).transpose(0, 2, 1)
            there = tilted + self._place(tilted, rays, self.sure)[:, None]
            miss = there[..., :2] / np.maximum(there[..., 2:], 0.1) - rays[..., :2]
            w = (self.sure[:, LIMBS] ** 2)[..., None]
            best.append((float((miss[:, LIMBS] ** 2 * w).sum() / w.sum()) + 2e-6 * math.degrees(angle) ** 2 / 100, angle))
        return min(best)[1] + BALANCE * self._leans_back(world)

    def _leans_back(self, world):
        """By how much the person seems to lean away from the camera on average. Nobody stands like that for long: the body is above the feet."""
        ankles, hips, top = world[:, [27, 28]].mean(1), world[:, [23, 24]].mean(1), world[:, [11, 12]].mean(1)
        straight = dot(unit(top - hips), unit(hips - ankles))[:, 0].clip(0, 1) ** 20 * self.sure[:, [11, 12, 23, 24, 27, 28]].min(1)
        if straight.sum() < 3:
            return 0.0
        up = (unit(hips * 0.5 + top * 0.5 - ankles) * straight[:, None]).sum(0)
        return float(np.clip(math.atan2(-up[2], -up[1]), -0.3, 0.3))

    @staticmethod
    def _place(world, rays, sure):
        """Where the middle of the hips has to be for the points to appear where they do."""
        w = sure * np.isin(np.arange(33), [0, 7, 8, 11, 12, 13, 14, 23, 24, 25, 26, 27, 28])
        w = np.maximum(w, 1e-6) ** 2
        x, y = rays[..., 0], rays[..., 1]
        zero, one = np.zeros_like(x), np.ones_like(x)
        rows = np.concatenate([np.stack([one, zero, -x], -1), np.stack([zero, one, -y], -1)], 1)
        values = np.concatenate([x * world[..., 2] - world[..., 0], y * world[..., 2] - world[..., 1]], 1)
        w = np.concatenate([w, w], 1)[..., None]
        return np.linalg.solve(rows.transpose(0, 2, 1) @ (w * rows), (rows.transpose(0, 2, 1) @ (w * values[..., None])))[..., 0]


def nod(angle):
    """The turn of a camera that looks down by this angle."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def deepen(world, rays, sure, fps):
    """Correct the depth of elbows, hands, knees and feet, and say where the hips are.

    The network knows well where a joint is in the picture and poorly how far away it is. But a bone keeps its length: when it looks
    short, it points towards the camera or away from it, and by how much follows. Which of the two is decided for the whole video
    at once, by what the network says and by what moves least abruptly."""
    place = Seen._place(world, rays, sure)
    points = world + place[:, None]
    for number in (11, 12, 23, 24):
        points[:, number] = rays[:, number] * points[:, number, 2:]
    for chains in (ARMS, LEGS):
        lengths = [max(usual_length(world, sure, [chain[n:n + 2] for chain in chains]),
                       longest_look(points, rays, sure, [chain[n:n + 2] for chain in chains])) for n in (0, 1)]
        for chain in chains:
            _lift(points, world, rays, sure, chain, lengths, fps, knee=chains is LEGS)
    for side in (0, 1):         # the feet go along with their ankles
        for number in (HEELS[side], TOES[side]):
            points[:, number] = points[:, LEGS[side][2]] + world[:, number] - world[:, LEGS[side][2]]
        for number in (17 + side, 19 + side, 21 + side):
            points[:, number] = points[:, ARMS[side][2]] + world[:, number] - world[:, ARMS[side][2]]
    middle = points[:, [23, 24]].mean(1)
    return points - middle[:, None], middle


def _deep_hand(points, palm):
    """The network sees too little depth in a hand that points towards the camera. A palm that looks short says how much is missing."""
    along = points[:, [5, 9, 13, 17]].mean(1) - points[:, 0]
    flat = np.linalg.norm(along[:, :2], axis=1)
    deep = np.sqrt(np.maximum(palm ** 2 - flat ** 2, 0))
    more = (deep / np.maximum(np.abs(along[:, 2]), 0.08 * palm)).clip(1, 6)
    return points * np.stack([np.ones_like(more), np.ones_like(more), more], 1)[:, None]


def usual_length(world, sure, pairs):
    """The middle one of the lengths that a bone seems to have, where a clear view counts more."""
    values = np.concatenate([np.linalg.norm(world[:, a] - world[:, b], axis=1) for a, b in pairs])
    weights = np.concatenate([sure[:, [a, b]].min(1) ** 2 + 1e-4 for a, b in pairs])
    order = values.argsort()
    total = weights[order].cumsum()
    return float(values[order][np.searchsorted(total, total[-1] / 2)])


def longest_look(points, rays, sure, pairs):
    """A bone is at least as long as it looks when it lies across the picture."""
    looks = [np.linalg.norm((rays[:, a] - rays[:, b])[:, :2], axis=1) * points[:, a, 2] for a, b in pairs]
    clear = [sure[:, [a, b]].min(1) > 0.8 for a, b in pairs]
    looks = np.concatenate([look[ok] for look, ok in zip(looks, clear)])
    return float(np.percentile(looks, 95)) * 0.97 if len(looks) > 10 else 0.0


def _lift(points, world, rays, sure, chain, lengths, fps, knee):
    """Find the two bones of one limb in every picture among the four ways in which they can point."""
    count = len(points)
    start = points[:, chain[0]]
    ways = np.zeros((count, 4, 2, 3))           # picture, way, bone: its direction
    cost = np.zeros((count, 4))
    for way in range(4):
        holder = start
        for bone, near in enumerate((way & 1, way >> 1)):
            a, b = chain[bone:bone + 2]
            ray, told = rays[:, b], world[:, b, 2] - world[:, a, 2]
            length = lengths[bone]
            # Where the ray to the joint meets the ball around the joint before it.
            far = dot(ray, ray)[:, 0]
            middle = dot(ray, holder)[:, 0] / far
            room = length ** 2 - (dot(holder, holder)[:, 0] - middle ** 2 * far)
            half = np.sqrt(np.maximum(room, 0) / far)
            exact = middle + (-half if near else half) - holder[:, 2]
            slack = 0.03 * length / np.maximum(half, 0.15 * length) * 2 + 0.02             # an exact answer is only exact when the bone is far from lying across
            told_slack = 0.1
            depth = (exact / slack ** 2 + told / told_slack ** 2) / (1 / slack ** 2 + 1 / told_slack ** 2)
            bones = unit(ray * (holder[:, 2] + depth)[:, None] - holder)
            ways[:, way, bone] = bones
            cost[:, way] += ((exact - told) / 0.25) ** 2 * sure[:, [a, b]].min(1)
            holder = holder + bones * length
        if knee:
            hips = unit(points[:, 23] - points[:, 24])
            cost[:, way] += 40 * np.maximum(-dot(np.cross(ways[:, way, 0], ways[:, way, 1]), hips)[:, 0] - 0.1, 0)
    jump = (4.0 * 30 / fps) ** 2
    total, came = cost[0].copy(), np.zeros((count, 4), int)
    for n in range(1, count):
        change = ((ways[n][:, None] - ways[n - 1][None]) ** 2).sum((2, 3)) * 1 / (30 / fps) ** 2 * 12
        together = total[None] + np.minimum(change, jump)
        came[n] = together.argmin(1)
        total = together.min(1) + cost[n]
    way = int(total.argmin())
    for n in range(count - 1, -1, -1):
        for bone in (0, 1):
            points[n, chain[bone + 1]] = points[n, chain[bone]] + ways[n, way, bone] * lengths[bone]
        way = came[n, way]


def upright(seen):
    """The turn that takes out a camera held askew: on average, a person does not lean to one side."""
    w, s = seen.world, seen.sure
    ankles, hips, top = w[:, [27, 28]].mean(1), w[:, [23, 24]].mean(1), w[:, [11, 12]].mean(1)
    straight = dot(unit(top - hips), unit(hips - ankles))[:, 0].clip(0, 1) ** 20 * s[:, [11, 12, 23, 24, 27, 28]].min(1)
    if straight.sum() < 3:
        return np.eye(3)
    up = unit((unit(top - ankles) * straight[:, None]).sum(0))
    up[2] = 0
    if up[1] < math.cos(math.radians(30)):
        return np.eye(3)
    return least_turn(up, np.array([0, 1.0, 0]))


# ------------------------------------------------------------------ the skeleton

class Skeleton:
    """Joints with the joint that holds each and where it sits on it, standing with the arms held out to the sides."""

    def __init__(self, sizes, fingers):
        self.names, self.holders, self.offsets, self.ends = [], [], [], {}
        trunk, chest, hip, head = sizes["trunk"], sizes["shoulders"] / 2, sizes["hips"] / 2, sizes["trunk"] * 0.42
        self._add("Hips", None, (0, 0, 0))
        self._add("Spine", "Hips", (0, 0.2 * trunk, 0))
        self._add("Spine1", "Spine", (0, 0.25 * trunk, 0))
        self._add("Spine2", "Spine1", (0, 0.25 * trunk, 0))
        self._add("Neck", "Spine2", (0, 0.36 * trunk, 0))
        self._add("Head", "Neck", (0, 0.4 * head, 0), (0, 0.9 * head, 0))
        for side, way in zip(SIDES, (1, -1)):
            self._add(f"{side}Shoulder", "Spine2", (way * 0.15 * chest, 0.3 * trunk, 0))
            self._add(f"{side}Arm", f"{side}Shoulder", (way * 0.85 * chest, 0, 0))
            self._add(f"{side}ForeArm", f"{side}Arm", (way * sizes["upper arm"], 0, 0))
            hand = sizes["forearm"] * PALM
            self._add(f"{side}Hand", f"{side}ForeArm", (way * sizes["forearm"], 0, 0), (way * hand, 0, 0))
            for finger, numbers in FINGERS if fingers else ():
                first = {"Thumb": (0.28, -0.05, 0.3), "Index": (1, 0, 0.27), "Middle": (1.02, 0, 0), "Ring": (0.97, 0, -0.24), "Pinky": (0.88, 0, -0.45)}[finger]
                bones = {"Thumb": (0.42, 0.34, 0.28), "Index": (0.46, 0.27, 0.22), "Middle": (0.5, 0.31, 0.23), "Ring": (0.46, 0.3, 0.23), "Pinky": (0.36, 0.22, 0.2)}[finger]
                holder, place = f"{side}Hand", np.array(first) * (way, 1, 1) * hand
                for number, length in enumerate(bones, 1):
                    along = finger_rest(finger, way) * length * hand
                    self._add(f"{side}Hand{finger}{number}", holder, place, along if number == 3 else None)
                    holder, place = f"{side}Hand{finger}{number}", along
        for side, way in zip(SIDES, (1, -1)):
            self._add(f"{side}UpLeg", "Hips", (way * hip, 0, 0))
            self._add(f"{side}Leg", f"{side}UpLeg", (0, -sizes["thigh"], 0))
            self._add(f"{side}Foot", f"{side}Leg", (0, -sizes["shin"], 0))
            self._add(f"{side}ToeBase", f"{side}Foot", (0, -sizes["sole"], sizes["toes"]), (0, 0, 0.3 * sizes["foot"]))

    def _add(self, name, holder, offset, end=None):
        self.holders.append(-1 if holder is None else self.names.index(holder))
        self.names.append(name)
        self.offsets.append(np.array(offset, float))
        if end is not None:
            self.ends[name] = np.array(end, float)

    def places(self, turns, root):
        """Where every joint is, from the turn of each bone as seen from the scene."""
        places = np.zeros((len(root), len(self.names), 3))
        for n, (holder, offset) in enumerate(zip(self.holders, self.offsets)):
            places[:, n] = root if holder < 0 else places[:, holder] + turns[:, holder] @ offset
        return places


def finger_rest(finger, way):
    return unit(np.array([0.65, 0, 0.76])) * (way, 1, 1) if finger == "Thumb" else np.array([float(way), 0, 0])


def measure(seen, height):
    """The length of each bone: the usual one over the whole video, the same left and right, for a person of this height."""
    length = lambda pairs: usual_length(seen.world, seen.sure, pairs)
    middle = lambda a, b: seen.world[:, [a, b]].mean(1)
    sizes = {"upper arm": length([(11, 13), (12, 14)]), "forearm": length([(13, 15), (14, 16)]), "thigh": length([(23, 25), (24, 26)]),
             "shin": length([(25, 27), (26, 28)]), "shoulders": length([(11, 12)]), "hips": length([(23, 24)]), "foot": length([(29, 31), (30, 32)]),
             "trunk": float(np.median(np.linalg.norm(middle(11, 12) - middle(23, 24), axis=1)))}
    scale = height / 100 * STATURE / (sizes["thigh"] + sizes["shin"] + sizes["trunk"])
    sizes = {name: value * scale for name, value in sizes.items()}
    sizes["sole"], sizes["toes"] = _foot(seen, sizes["foot"] / scale)
    sizes["sole"] = float(np.clip(sizes["sole"] * scale, 0.03 * height / 100, 0.05 * height / 100))
    sizes["toes"] = float(np.clip(sizes["toes"] * scale, 0.075 * height / 100, 0.11 * height / 100))
    return sizes, scale


def _ahead(sole):
    """A foot can hardly turn sideways from where its knee points, so more than a little of that is an error of the depth."""
    side = np.arctan2(sole[:, 0], sole[:, 2])
    flat = np.hypot(sole[:, 0], sole[:, 2])
    side = SPLAYED * np.tanh(side / SPLAYED)
    return np.stack([flat * np.sin(side), sole[:, 1], flat * np.cos(side)], 1)


def _foot(seen, long):
    """How far the ball of the foot is below and in front of the ankle, when the foot stands flat."""
    w, below, ahead = seen.world, [], []
    for side in (0, 1):
        ankle, heel, toe = w[:, LEGS[side][2]], w[:, HEELS[side]], w[:, TOES[side]]
        sole = unit(toe - heel)
        along = dot(toe - ankle, sole)[:, 0]
        ahead.append(along)
        below.append(np.linalg.norm(toe - ankle - along[:, None] * sole, axis=1))
    return float(np.clip(np.median(below), 0.2 * long, 0.6 * long)), float(np.clip(np.median(ahead), 0.3 * long, long))


class Movement:
    """The finished movement of one person: a skeleton, the turn of each bone in the scene, and the way of the hips."""

    def __init__(self, seen, calm, up, height, fingers, moving, steady_feet=True):
        for name in ("world", "rays"):
            setattr(seen, name, getattr(seen, name) @ up.T)
        seen.place = seen.place @ up.T
        seen.hands = [(points @ up.T, sure) for points, sure in seen.hands]
        self.seen, self.calm, self.fps, self.moving = seen, calm, calm.fps, moving
        self.sizes, self.scale = measure(seen, height)
        self.skeleton = Skeleton(self.sizes, fingers)
        self.turns = np.zeros((len(seen.world), len(self.skeleton.names), 3, 3))
        self._trunk()
        self._limbs()
        self._hands(fingers)
        self._stand()
        if steady_feet:
            self._keep_feet()

    def part(self, name):
        return self.skeleton.names.index(name)

    def set(self, name, turns):
        self.turns[:, self.part(name)] = turns

    def get(self, name):
        return self.turns[:, self.part(name)]

    def _way(self, a, b):
        """The direction from one point to another, and how well both are seen."""
        w = self.seen.world
        first, last = (w[:, list(p)].mean(1) if isinstance(p, tuple) else w[:, p] for p in (a, b))
        flat = [q for p in (a, b) for q in (p if isinstance(p, tuple) else (p,))]
        return unit(last - first), trust(self.seen.sure[:, flat].min(1))

    def _trunk(self):
        calm = self.calm
        (spine, s1), (across, s2), (hips, s3) = self._way((23, 24), (11, 12)), self._way(12, 11), self._way(24, 23)
        spine, across, hips = calm(spine, s1), calm(across, s2), calm(hips, s3)
        chest, pelvis = axes(y=spine, x=across), axes(y=spine, x=hips)
        self.chest, self.pelvis = chest, pelvis
        ears, s4 = self._way(8, 7)
        nose, s5 = self._way((7, 8), 0)
        local = lambda v: turn(chest.transpose(0, 2, 1), v)
        ears, nose = calm(local(ears), s4, rest=(1, 0, 0)), calm(local(nose), s5, rest=(0, 0, 1))
        head = chest @ axes(x=ears, z=nose)
        self.set("Hips", pelvis)
        for name, part in (("Spine", 0.3), ("Spine1", 0.7), ("Spine2", 1)):
            self.set(name, between(pelvis, chest, part))
        self.set("Neck", between(chest, head, 0.4))
        self.set("Head", head)

    def _limbs(self):
        for side, way in enumerate((1, -1)):
            self.set(f"{SIDES[side]}Shoulder", self.chest)
            arm = self._limb(ARMS[side], self.chest, rest=unit(np.array([0.15 * way, -1, 0.05])), rest2=unit(np.array([0.1 * way, -1, 0.3])),
                             stand=np.array([way, 0, 0.0]), hinge=np.array([0, -way, 0.0]))
            down = np.array([0, -1.0, 0])
            leg = self._limb(LEGS[side], self.pelvis, rest=down, rest2=down, stand=down, hinge=np.array([1.0, 0, 0]))
            for names, turns in (((f"{SIDES[side]}Arm", f"{SIDES[side]}ForeArm"), arm), ((f"{SIDES[side]}UpLeg", f"{SIDES[side]}Leg"), leg)):
                for name, value in zip(names, turns):
                    self.set(name, value)
            sole, sure = self._way(HEELS[side], TOES[side])
            shin = self.get(f"{SIDES[side]}Leg")
            sole = self.calm(_ahead(turn(shin.transpose(0, 2, 1), sole)), sure, rest=(0, 0, 1))
            sole = turn(shin, unit(sole))
            foot = axes(z=sole, x=shin[..., 0])
            self.set(f"{SIDES[side]}Foot", foot)
            self.set(f"{SIDES[side]}ToeBase", foot)

    def _limb(self, points, holder, rest, rest2, stand, hinge):
        """The turns of two bones with an elbow or a knee between them."""
        inward = holder.transpose(0, 2, 1)
        (upper, s1), (lower, s2) = self._way(points[0], points[1]), self._way(points[1], points[2])
        upper = unit(self.calm(turn(inward, upper), s1, rest=rest))
        lower = unit(self.calm(turn(inward, lower), s2, rest=rest2))
        usual = turn(least_turn(stand, upper), np.broadcast_to(hinge, upper.shape))
        bent = np.cross(upper, lower)
        if stand[1]:                # a knee does not bend forwards
            bent = np.where(dot(bent, usual) > 0, bent, 0)
        sine = np.linalg.norm(bent, axis=1)
        axis = self.calm(unit(bent), (sine / 0.5).clip(0, 1) ** 2 * np.minimum(s1, s2), rest=usual, least=0.05)
        axis = np.where(np.linalg.norm(axis, axis=1, keepdims=True) > 0.1, axis, usual)
        # Axes of a bone: along it, and the axis of its hinge.
        base = axes(x=stand, y=hinge) if stand[0] else axes(y=stand, x=hinge)
        turns = [(axes(x=bone, y=axis) if stand[0] else axes(y=bone, x=axis)) @ base.T for bone in (upper, lower)]
        return [holder @ t for t in turns]

    def _hands(self, fingers):
        for side, way in enumerate((1, -1)):
            name, fore = SIDES[side], self.get(f"{SIDES[side]}ForeArm")
            inward = fore.transpose(0, 2, 1)
            points, sure = self.seen.hands[side]
            world, wrist = self.seen.world, ARMS[side][2]
            index, little = KNUCKLES[side]
            along, across = unit(world[:, [index, little]].mean(1) - world[:, wrist]), unit(world[:, index] - world[:, little])
            weight = 0.1 * trust(self.seen.sure[:, [index, little, wrist]].min(1))
            clear = sure > 0.5
            along = np.where(clear[:, None], unit(points[:, [5, 9, 13, 17]].mean(1) - points[:, 0]), along)
            across = np.where(clear[:, None], unit(points[:, 5] - points[:, 17]), across)
            weight = np.where(clear, 1, weight)
            along = unit(self.calm(turn(inward, along), weight, rest=(way, 0, 0), least=0.01))
            across = self.calm(turn(inward, across), weight, rest=(0, 0, 1), least=0.01)
            hand = axes(x=along * way, z=across)
            twist = least_turn(np.array([1.0, 0, 0]), hand[..., 0]).transpose(0, 2, 1) @ hand          # only the part around the forearm
            self.set(f"{name}ForeArm", fore @ between(np.broadcast_to(np.eye(3), twist.shape), twist, 0.5))
            self.set(f"{name}Hand", fore @ hand)
            for finger, numbers in FINGERS if fingers else ():
                self._finger(name, way, finger, numbers, points, np.where(clear, 1.0, 0))

    def _finger(self, name, way, finger, numbers, points, weight):
        """Bends of one finger as seen from the palm; a hand that is not seen is relaxed."""
        ok = weight > 0
        palm = axes(x=np.where(ok[:, None], points[:, [5, 9, 13, 17]].mean(1) - points[:, 0], (1, 0, 0)) * way,
                    z=np.where(ok[:, None], points[:, 5] - points[:, 17], (0, 0, 1)))
        holder, straight, curl = self.get(f"{name}Hand"), finger_rest(finger, way), 0.0
        before = np.broadcast_to(np.eye(3), holder.shape)
        for number, (a, b) in enumerate(zip(numbers, numbers[1:]), 1):
            curl += 0.1 if finger == "Thumb" else 0.3
            relaxed = unit(straight * (math.cos(curl), 1, math.cos(curl)) - (0, math.sin(curl), 0))
            bone = np.where(ok[:, None], turn(palm.transpose(0, 2, 1), unit(points[:, b] - points[:, a])), relaxed)
            bone = unit(self.calm(bone, weight, rest=relaxed))
            # Turn on from the bone before, so that a bent finger does not twist.
            before = least_turn(turn(before, np.broadcast_to(straight, bone.shape)), bone) @ before
            self.set(f"{name}Hand{finger}{number}", holder @ before)

    # -------------------------------------------------------------- on the floor

    def _stand(self):
        """Put the person into the scene so that a foot that stands does not slide, nor go into the floor."""
        seen, fps, count = self.seen, self.fps, len(self.turns)
        place = seen.place * self.scale
        sure = trust(np.sort(seen.sure[:, [11, 12, 23, 24, 25, 26]], axis=1)[:, 2]) * seen.there
        rough = settle(place, (sure + 1e-4)[:, None], self.calm.bend(2.0))
        depth = np.maximum(-rough[:, 2], 0.3)
        joints = self.skeleton.places(self.turns, np.zeros((count, 3)))
        feet = np.stack([joints[:, self.part(f"{side}ToeBase")] for side in SIDES], 1)
        self.stands = np.stack([self._standing(side, depth, feet, rough) for side in (0, 1)], 1)
        self._lay_flat()
        joints = self.skeleton.places(self.turns, np.zeros((count, 3)))
        feet = np.stack([joints[:, self.part(f"{side}ToeBase")] for side in SIDES], 1)
        # Along the floor: near to where the camera sees the person, but with the standing foot at rest.
        steps, firm = np.zeros((count - 1, 3)), np.zeros(count - 1)
        both = self.stands[1:] & self.stands[:-1]
        weight = both * 1.0
        firm = weight.sum(1)
        steps = -((feet[1:] - feet[:-1]) * weight[..., None]).sum(1) / np.maximum(firm, 1)[:, None]
        trusted = np.array([0.02, 1, 0.01]) * (0.02 if self.moving else 1)
        path = settle(place, (sure + 1e-3)[:, None] * trusted, self.calm.bend(3.0) * 0.02, steps, (firm * 20)[:, None])
        # Up and down: a standing foot is on the floor. In a jump the camera tells the height.
        level = SOLE - feet[..., 1]
        on = self.stands.any(1)
        low = np.where(on[:, None], np.where(self.stands, level, -np.inf), level).max(1)
        for a, b in spans(~on, round(LONGEST_JUMP * fps)):          # nobody is in the air for so long: the lower foot is on the floor
            on[a:b] = True
        if on.any():
            floor = np.interp(np.arange(count), np.flatnonzero(on), (rough[:, 1] - low)[on]) if on.sum() > 1 else (rough[:, 1] - low)[on][0]
            air = place[:, 1] - floor
        else:
            air = place[:, 1] - np.percentile(place[:, 1] + feet[..., 1].min(1), 10) + SOLE
        height = settle(np.where(on, low, air)[:, None], np.where(on, 3.0, sure * 0.5 + 1e-3)[:, None], self.calm.bend(4.0))[:, 0]
        root = np.stack([path[:, 0], height, path[:, 2]], 1)
        self.root = root

    def _lay_flat(self):
        """A foot lies flat for most of the time it stands. How far it seems to tilt then is an error of the depth, which is taken out.

        What differs from that, such as the heel that lifts at the end of a step, stays."""
        for side, name in enumerate(SIDES):
            foot = self.get(f"{name}Foot")
            ahead = axes(y=np.broadcast_to([0, 1.0, 0], foot[..., 2].shape), z=foot[..., 2])
            up = (ahead.transpose(0, 2, 1) @ foot)[..., 1]
            when, tilts = [], []
            for a, b in spans(self.stands[:, side], max(2, round(0.2 * self.fps))):
                when.extend([a, b - 1])
                tilts.extend([np.median(up[a:b], axis=0)] * 2)
            if not when:
                continue
            usual = unit(np.stack([np.interp(np.arange(len(up)), when, column) for column in np.array(tilts).T], 1))
            level = np.broadcast_to([0, 1.0, 0], usual.shape)
            angle = np.arccos(usual[:, 1:2].clip(-1, 1))
            part = np.minimum(1, TILTED / np.maximum(angle, 1e-6))
            flat = ahead @ least_turn(usual, unit(usual + (level - usual) * part)) @ ahead.transpose(0, 2, 1) @ foot
            self.set(f"{name}Foot", flat)
            self.set(f"{name}ToeBase", flat)

    def _standing(self, side, depth, feet, rough):
        """Whether the foot rests, in each picture, going by how fast it moves in the picture itself."""
        sure = trust(self.seen.sure[:, [TOES[side], HEELS[side]]].min(1))
        speeds = []
        for number in (side, 2 + side):
            flat = settle(self.seen.feet[:, number], (sure + 1e-3)[:, None], self.calm.bend(6.0))
            speeds.append(np.linalg.norm(np.gradient(flat, axis=0), axis=1) * depth * self.fps)
        speed = np.minimum(*speeds)
        if not self.moving:         # a step towards the camera hardly shows in the picture
            away = settle((rough[:, 2] + feet[:, side, 2])[:, None], np.ones((len(speed), 1)), self.calm.bend(4.0))[:, 0]
            speed = np.maximum(speed, 0.3 * np.abs(np.gradient(away)) * self.fps)
        lower = feet[:, side, 1] < feet[:, 1 - side, 1] + 0.14
        stands, now = np.zeros(len(speed), bool), False
        for n in range(len(speed)):
            now = bool(lower[n] and speed[n] < (LEAVES if now else STANDS))
            stands[n] = now
        kept = np.zeros_like(stands)
        for a, b in spans(stands, max(2, round(SHORTEST_STAND * self.fps))):
            kept[a:b] = True
        return kept

    def _keep_feet(self):
        """Hold each standing foot at one place and bend the leg to reach it."""
        joints = self.skeleton.places(self.turns, self.root)
        soft = max(1, round(0.1 * self.fps))
        for side, name in enumerate(SIDES):
            hip, ankle, toe = (joints[:, self.part(f"{name}{part}")] for part in ("UpLeg", "Foot", "ToeBase"))
            shift, weight = np.zeros_like(toe), np.zeros(len(toe))
            for a, b in spans(self.stands[:, side]):
                target = np.median(toe[a:b], axis=0)
                target[1] = SOLE
                shift[a:b], weight[a:b] = target - toe[a:b], 1
            known = np.flatnonzero(weight)
            if len(known):              # ease into and out of each stand
                away = np.abs(np.arange(len(toe))[:, None] - known[None])
                near = known[away.argmin(1)]
                fade = (1 - away.min(1) / (soft + 1)).clip(0, 1)
                fade = fade * fade * (3 - 2 * fade)
                shift = shift[near] * fade[:, None]
            under = (SOLE * 0.6 - (toe + shift)[:, 1]).clip(0)
            shift[:, 1] += under
            self._reach(name, hip, ankle + shift)

    def _reach(self, name, hip, target):
        """Turn thigh and shin so that the ankle gets to its place; the knee stays on its side."""
        thigh, shin = self.sizes["thigh"], self.sizes["shin"]
        way = target - hip
        far = np.linalg.norm(way, axis=1)
        reach = far.clip(abs(thigh - shin) + 1e-3, (thigh + shin) * 0.9995)
        way = unit(way)
        old, foot = self.get(f"{name}UpLeg"), self.get(f"{name}Foot")
        hinge = unit(old[..., 0] - dot(old[..., 0], way) * way)
        ahead = np.cross(way, hinge)          # the side on which the knee is
        ahead *= np.where(dot(ahead, turn(old, np.broadcast_to([0, -1.0, 0], way.shape))) < 0, -1, 1)
        cosine = ((thigh ** 2 + reach ** 2 - shin ** 2) / (2 * thigh * reach)).clip(-1, 1)[:, None]
        knee = way * cosine + ahead * np.sqrt(1 - cosine ** 2)
        lower = unit(way * reach[:, None] - knee * thigh)
        self.set(f"{name}UpLeg", axes(y=-knee, x=hinge))
        self.set(f"{name}Leg", axes(y=-lower, x=hinge))
        self.set(f"{name}Foot", foot)


def trust(sure):
    """0 for a guess, 1 for a point that is clearly seen."""
    return ((np.asarray(sure) - 0.3) / 0.5).clip(0, 1) ** 2


def between(first, last, part):
    """The turn that lies a part of the way from one to another."""
    step = first.transpose(0, 2, 1) @ last
    angle = np.arccos(((np.trace(step, axis1=1, axis2=2) - 1) / 2).clip(-1, 1))
    axis = np.stack([step[:, 2, 1] - step[:, 1, 2], step[:, 0, 2] - step[:, 2, 0], step[:, 1, 0] - step[:, 0, 1]], 1)
    axis = unit(axis)
    k = np.zeros_like(step)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(0, 2, 1)
    angle = (angle * part)[:, None, None]
    return first @ (np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k)
