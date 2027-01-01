"""Find where the joints of a standing figure are, from nothing but its shape."""
import numpy as np

FINE = 180          # cells over the height of the figure
NEAR = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]


class Unclear(ValueError):
    """This is no standing figure with arms and legs that can be told apart."""

    def __init__(self, message, code, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


class Solid:
    """The figure as a block of small cubes, full inside, also when its surface has holes or many loose parts."""

    def __init__(self, points, triangles, fine=FINE):
        low, high = points.min(0), points.max(0)
        wide, tall, deep = high - low
        if max(wide, deep) > 3 * tall or wide * deep > 4.5 * tall ** 2:
            raise Unclear("this model is much wider than it is tall, so it is no standing figure", "figure.not-standing",
                          "stand the figure up and export it alone, without its surroundings")
        self.step = step = (high[1] - low[1]) / fine
        self.low = low - 2.5 * step
        self.shape = tuple(np.ceil((high - self.low) / step).astype(int) + 3)
        skin = np.zeros(self.shape, bool)
        for spots, _ in spread_out(points[triangles], step * 0.6):
            skin[tuple(self.cell(spots).T)] = True
        full = skin | self._enclosed(skin)
        if full.sum() > 0.35 * fine ** 3:       # a ball as high as the figure would fill half of that cube
            raise Unclear("this model is one thick block, without arms and legs that stand out", "figure.no-body",
                          "use a figure with a body, two arms and two legs")
        self.full = self._join(full)
        self.skin = skin

    def cell(self, points):
        return np.floor((points - self.low) / self.step).astype(int)

    def place(self, cells):
        return (np.asarray(cells) + 0.5) * self.step + self.low

    @staticmethod
    def _enclosed(skin):
        """A cell is inside if nearly every straight way out of it meets the surface. That also fills what has a hole."""
        met = np.zeros(skin.shape, np.int8)
        for axis in range(3):
            for way in (1, -1):
                seen = np.flip(skin, axis) if way < 0 else skin
                seen = np.logical_or.accumulate(seen, axis)
                met += np.flip(seen, axis) if way < 0 else seen
        return met >= 5

    def _join(self, full):
        """Bridge the gaps between loose parts, the narrowest first, so that there is a way from each part to the rest. Crumbs are left alone."""
        label, sizes = pieces(full)
        label = np.where(np.r_[False, sizes >= max(4, sizes.sum() * 1e-4)][label], label, 0).ravel()
        group = np.arange(len(sizes) + 1)
        edge = np.flatnonzero(label)
        source = np.full(label.size, -1, np.int32)      # the cell of a part that is nearest to each cell outside
        source[edge] = edge
        left = len(np.unique(label)) - 2
        inside = np.zeros(full.shape, bool)
        inside[1:-1, 1:-1, 1:-1] = True
        inside = inside.ravel()
        while left > 0:         # let all parts grow until they meet
            met, new = [], []
            for axis in range(3):
                for way in (1, -1):
                    there = edge + way * int(np.prod(full.shape[axis + 1:]))
                    free = (source[there] < 0) & inside[there]
                    source[there[free]] = source[edge[free]]
                    new.append(there[free])
                    one, other = source[edge], source[there]
                    apart = other >= 0
                    apart[apart] = group[label[one[apart]]] != group[label[other[apart]]]
                    met.append(np.c_[one[apart], other[apart]])
            met = np.unique(np.concatenate(met), axis=0)
            ends = np.stack(np.unravel_index(met, full.shape), 2)
            far = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
            for number in np.argsort(far, kind="stable"):
                one, other = group[label[met[number]]]
                if one != other:
                    group[group == other] = one
                    left -= 1
                    for t in np.linspace(0, 1, int(far[number] * 2) + 2):
                        spot = np.rint(ends[number, 0] + (ends[number, 1] - ends[number, 0]) * t).astype(int)
                        full[tuple(slice(max(0, v - 1), v + 2) for v in spot)] = True
            edge = np.concatenate(new)
        return full

    def reach(self, seeds):
        """How far each cell is from the seeds, going through the figure only, in steps. Cells that cannot be reached stay at -1."""
        stride = np.array([self.shape[1] * self.shape[2], self.shape[2], 1])
        far = np.where(self.full.ravel(), np.int32(2 ** 30), np.int32(-1))
        moves = [(int(np.dot(way, stride)), int(round(10 * np.linalg.norm(way)))) for way in NEAR]
        last = np.zeros(len(far), np.int32)
        edge, now = np.unique(np.asarray(seeds) @ stride), 0
        far[edge] = 0
        while len(edge):        # every move is 10 long or more, so the cells of one round cannot bring each other nearer
            now += 10
            cells, waiting = edge[far[edge] < now], [edge[far[edge] >= now]]
            for move, cost in moves:
                there, new = cells + move, far[cells] + cost
                nearer = far[there] > new
                there = there[nearer]
                far[there] = new[nearer]
                waiting.append(there)
            edge = np.concatenate(waiting)
            last[edge] = np.arange(len(edge))
            edge = edge[last[edge] == np.arange(len(edge))]         # each cell once
        far[far == 2 ** 30] = -1
        return far.reshape(self.shape) / 10


def spread_out(corners, gap):
    """Points all over these triangles, at most this far from each other, and the number of the triangle that each lies on."""
    waiting = [(corners, np.arange(len(corners)))]
    while waiting:
        corners, numbers = waiting.pop()
        if len(corners) > 200_000:
            waiting += zip(np.array_split(corners, 2), np.array_split(numbers, 2))
            continue
        sides = np.linalg.norm(np.roll(corners, -1, 1) - corners, axis=2)
        long = sides.max(1) > 20 * gap
        if long.any():      # cut in two at the longest side, so that long thin ones do not get far too many points
            row, side = np.flatnonzero(long), sides[long].argmax(1)
            a, b, c = (corners[row, (side + step) % 3] for step in range(3))
            half = (a + b) / 2
            waiting.append((np.concatenate([np.stack([a, half, c], 1), np.stack([half, b, c], 1)]), np.tile(numbers[row], 2)))
        parts = np.where(long, 0, np.maximum(1, np.ceil(sides.max(1) / gap))).astype(int)
        for count in np.unique(parts[parts > 0]):
            a, b = np.meshgrid(np.arange(count + 1), np.arange(count + 1), indexing="ij")
            keep = a + b <= count
            a, b = a[keep] / count, b[keep] / count
            few = np.flatnonzero(parts == count)
            for some in np.array_split(few, len(few) * len(a) // 2_000_000 + 1):
                yield np.einsum("kc,tcx->tkx", np.c_[1 - a - b, a, b], corners[some]).reshape(-1, 3), np.repeat(numbers[some], len(a))


def pieces(full):
    """Number the separate pieces of a block. Each run of cells along the last axis is one thing; touching runs belong together."""
    deep = full.shape[2]
    edge = np.zeros((*full.shape[:2], deep + 1), bool)
    edge[:, :, 0], edge[:, :, 1:-1], edge[:, :, -1] = full[:, :, 0], full[:, :, 1:] != full[:, :, :-1], full[:, :, -1]
    places = np.flatnonzero(edge)
    row = places[::2] // (deep + 1)
    first, last = places[::2] % (deep + 1), places[1::2] % (deep + 1)
    pairs = []
    wide = deep + 2
    begins, ends = row * wide + first, row * wide + last
    for across in (1, full.shape[1] - 1, full.shape[1], full.shape[1] + 1):
        # runs in a neighbouring row that overlap this one, or touch it at a corner
        low = np.searchsorted(ends, begins + across * wide)
        high = np.searchsorted(begins, ends + across * wide, side="right")
        count = np.maximum(high - low, 0)
        mine = np.repeat(np.arange(len(row)), count)
        other = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + np.repeat(low, count)
        pairs.append(np.c_[mine, other])
    group = np.arange(len(row))
    pairs = np.concatenate(pairs)
    while True:
        lowest = np.minimum(group[pairs[:, 0]], group[pairs[:, 1]])
        new = group.copy()
        np.minimum.at(new, pairs[:, 0], lowest)
        np.minimum.at(new, pairs[:, 1], lowest)
        np.minimum.at(new, group, new.copy())
        new = new[new]
        if (new == group).all():
            break
        group = new
    _, group = np.unique(group, return_inverse=True)
    label = np.zeros(full.shape, np.int32)
    label[full] = np.repeat(group + 1, last - first)
    return label, np.bincount(group, last - first)


class Limb:
    """An arm, or the head with the neck, as seen from its tip: how thick it is and where its middle runs, the further one goes up."""

    def __init__(self, solid, tip, wide=2.0):
        self.wide = wide
        self.far = solid.reach(tip)
        cells = np.argwhere(self.far >= 0)
        ring = (self.far[tuple(cells.T)] / wide).astype(int)
        count = np.maximum(np.bincount(ring), 1)
        self.middle = np.stack([np.bincount(ring, cells[:, axis]) for axis in range(3)], 1) / count[:, None]
        self.thick = np.sqrt(_smooth(count / wide) / np.pi)

    def trunk(self, start, more=1.45):
        """How far from the tip the limb ends and the trunk begins: from there on it is much thicker than before."""
        for ring in range(max(3, int(start / self.wide)), len(self.thick) - 3):
            usual = np.median(self.thick[ring // 3:ring])
            if (self.thick[ring:ring + 3] > more * usual).all():
                return ring * self.wide
        return None

    def at(self, far):
        place = np.clip(far / self.wide - 0.5, 0, len(self.middle) - 1)
        low = int(place)
        high = min(low + 1, len(self.middle) - 1)
        return self.middle[low] + (self.middle[high] - self.middle[low]) * (place - low)


def _smooth(values):
    padded = np.pad(values.astype(float), 1, mode="edge")
    return (padded[:-2] + padded[1:-1] * 2 + padded[2:]) / 4


def find(points, triangles, flip=False):
    """The joints of a standing figure, in cells of its block. The turn brings the points into that block, with x to the left of the figure and z to its front.
    The feet tell where the front is; flip takes the other side."""
    problem = None
    for first in np.radians((0, 30, 60)):       # a narrow gap between two legs can only be seen when looking along it
        solid = Solid(points @ _turned(first).T, triangles)
        try:
            angle, middle = _sides(solid)
            break
        except Unclear as exc:
            problem = problem or exc
    else:
        raise problem
    turn = _turned(first + angle)
    if angle:
        solid = Solid(points @ turn.T, triangles)
    if _looks_back(solid) != flip:
        turn, middle = np.diag([-1, 1, -1]) @ turn, middle * (-1, 1, -1)
        solid = Solid(points @ turn.T, triangles)
    return turn, Figure(solid, (middle[0] - solid.low[0]) / solid.step)


def _turned(angle):
    return np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]) if angle else np.eye(3)


def _sides(solid):
    """Where the left and the right of the figure are: they mirror each other, and there is a foot on each. Returns the angle that
    brings them along x, and a place in the middle after that turn."""
    feet = np.array([cells.mean(0) for cells in soles(solid)])
    first = np.arctan2(feet[1, 2] - feet[0, 2], feet[1, 0] - feet[0, 0])
    spots = np.argwhere(solid.skin)
    spots = spots[::len(spots) // 6000 + 1]
    near = solid.skin.copy()
    for axis in range(3):
        near = near | np.roll(near, 1, axis) | np.roll(near, -1, axis)

    def match(angle, shift):
        """Which share of the surface is there again when it is mirrored at an upright plane between the feet."""
        across = np.array([np.cos(angle), 0, np.sin(angle)])
        there = spots - 2 * ((spots - feet.mean(0)) @ across - shift)[:, None] * across
        there = np.rint(there).astype(int)
        inside = ((there >= 0) & (there < solid.shape)).all(1)
        return near[tuple(there[inside].T)].sum() / len(spots)

    shifts = np.arange(-6, 7, 1.5)
    best = max(((match(angle, shift), angle, shift) for angle in first + np.radians(np.arange(-30, 31, 2)) for shift in shifts))
    angles, shifts = best[1] + np.radians(np.arange(-1.5, 1.6, 0.5)), best[2] + np.arange(-1, 1.1, 0.5)
    best = max(((match(angle, shift), angle, shift) for angle in angles for shift in shifts))
    straight = np.radians(np.round(np.degrees(best[1]) / 90) * 90)
    if abs(best[1] - straight) < np.radians(30):        # most figures stand straight, and a pose that is not quite even should not turn them
        plain = max((match(straight, shift), straight, shift) for shift in np.arange(-6, 7, 0.5))
        if plain[0] > best[0] - 0.04:
            best = plain
    _, angle, shift = best
    angle = (angle + np.pi / 2) % np.pi - np.pi / 2
    c, s = np.cos(angle), np.sin(angle)
    shift *= np.sign(np.cos(best[1] - angle))
    place = solid.place(feet.mean(0) - 0.5)
    return angle, np.array([c * place[0] + s * place[2] + shift * solid.step, 0, 0])


def _looks_back(solid):
    """Feet are longer in front of the leg than behind it."""
    ahead = 0
    for feet in soles(solid):
        low = feet[feet[:, 1] <= feet[:, 1].min() + FINE * 0.03]
        x = int(round(low[:, 0].mean()))
        above = np.argwhere(solid.full[x - 2:x + 3, int(FINE * 0.1) + 2])[:, 1]
        above = above[(above >= low[:, 2].min() - 2) & (above <= low[:, 2].max() + 2)]
        if len(above):
            ahead += low[:, 2].max() + low[:, 2].min() - above.max() - above.min()
    return bool(ahead < -FINE * 0.02)


def soles(solid):
    """The cells of the surface of both feet, from the lower x to the higher."""
    many = pieces(solid.skin[:, :int(FINE * 0.12) + 3])[1]
    if (many > 0.5 * many.max()).sum() == 4:
        raise Unclear("this model stands on four feet, so it is an animal or more than one figure", "figure.four-legs",
                      "use one figure that stands on two legs, like a person")
    for share in (0.03, 0.06, 0.1, 0.15):
        label, sizes = pieces(solid.skin[:, :int(FINE * share) + 3])
        if len(sizes) < 2:
            continue
        one, two = np.argsort(-sizes)[:2]
        if sizes[two] > 0.3 * sizes[one]:
            feet = [np.argwhere(label == number + 1) for number in (one, two)]
            along = 0 if abs(np.subtract(*[cells.mean(0) for cells in feet])[0]) > FINE * 0.02 else 2
            return sorted(feet, key=lambda cells: cells[:, along].mean())
    for height in range(4, int(FINE * 0.25), 2):        # shoes that touch: look for two legs above them
        label, sizes = pieces(solid.full[:, height:height + 2])
        if len(sizes) < 2:
            continue
        one, two = np.argsort(-sizes)[:2]
        ground = np.argwhere(solid.skin[:, :height + 2])
        if sizes[two] > 0.5 * sizes[one] and solid.full[:, :height].any(1).sum() < 2.5 * (sizes[one] + sizes[two]) / 2:
            legs = np.array([np.argwhere(label == number + 1).mean(0) for number in (one, two)])[:, [0, 2]]
            nearer = ((ground[:, None, [0, 2]] - legs) ** 2).sum(2).argmin(1)
            along = 0 if abs(legs[0, 0] - legs[1, 0]) > FINE * 0.02 else 1
            return [ground[nearer == number] for number in np.argsort(legs[:, along])]
    raise _no_legs()


class Figure:
    """Finds one part of the body after the other. All measures are in cells."""

    def __init__(self, solid, middle):
        self.solid, self.full, self.joints, self.copied = solid, solid.full, {}, None
        self.feet = soles(solid)
        self.middle = middle        # x of the plane between left and right
        self.low = int(min(cells[:, 1].min() for cells in self.feet))
        self.crotch = self._crotch()
        arms = self._arms()
        shoulder = np.mean([arm["shoulder"][1] for arm in arms])
        self._legs(shoulder)
        for side, arm in zip(("right", "left"), arms):
            for name, place in (("UpperArm", "shoulder"), ("LowerArm", "elbow"), ("Hand", "wrist"), ("HandEnd", "tip")):
                self.joints[side + name] = arm[place]
        self._trunk(shoulder)

    def _crotch(self):
        """The lowest height at which the body is as deep in the middle as where the legs are."""
        x = int(round(self.middle))
        front, back = (pick(pick(cells[:, 2]) for cells in self.feet) for pick in (max, min))
        front, back = front + 3, max(back - 3, 0)
        middle = self.full[x - 1:x + 2, :, back:front].all(0).sum(1)
        legs = np.max([self.full[int(round(cells[:, 0].mean())), :, back:front].sum(1) for cells in self.feet], 0)
        whole = (middle > 0.8 * legs) & (middle > 2)
        for height in range(self.low + 3, len(whole) - 4):
            if whole[height:height + 4].all():
                return height
        raise Unclear("the legs of this figure do not meet in a body", "figure.no-body", "export it as one whole figure")

    def _arms(self):
        """The right arm, on the lower side of x, and the left one."""
        x = int(round(self.middle))
        core = np.argwhere(self.full[x - 1:x + 2]) + (x - 1, 0, 0)
        out = self.solid.reach(core[core[:, 1] >= self.crotch])
        arms = []
        for side in (-1, 1):
            tip = self._hand(out, side)
            limb = Limb(self.solid, tip)
            reach = out[tuple(tip[0])]
            arms.append(self._arm(limb, limb.trunk(reach * 0.45) or reach * 0.8))
        right, left = arms
        other = self._mirrored(left)
        apart = np.abs(other["shoulder"] - right["shoulder"])
        if max(left["length"], right["length"]) > 1.25 * min(left["length"], right["length"]) or max(apart[:2]) > 0.07 * FINE:
            # Something in one hand, or a hand that touches the body, misleads on that side only. The other side shows how it should be.
            fits = [arm for arm in arms if self._inside(self._mirrored(arm)) and self._likely(arm)]
            if not fits:
                raise _no_arms()
            best = max(fits, key=lambda arm: arm["shoulder"][1])
            self.copied = "right" if best is left else "left"
            right, left = (self._mirrored(left), left) if best is left else (right, self._mirrored(right))
        if not self._likely(left) or not self._likely(right):
            raise _no_arms()
        return [right, left]

    def _mirrored(self, arm):
        return {name: value if name == "length" else np.array([2 * self.middle - value[0], *value[1:]]) for name, value in arm.items()}

    def _inside(self, arm):
        """Whether the joints of this arm are in the figure, give or take four cells."""
        for name in ("shoulder", "elbow", "wrist"):
            x, y, z = (max(0, int(v)) for v in arm[name])
            if not self.full[max(0, x - 4):x + 5, max(0, y - 4):y + 5, max(0, z - 4):z + 5].any():
                return False
        return True

    def _likely(self, arm):
        """Arms start in the upper part of the body and are not much longer than the body is high up to there."""
        high = arm["shoulder"][1] - self.low
        return 0.25 * high < arm["length"] < 1.3 * high and arm["shoulder"][1] > self.crotch + 0.08 * FINE

    def _hand(self, out, side):
        """The tip of the arm on one side: of everything that sticks out far enough, the part that starts lowest and is no leg."""
        half = np.where(out > 0, out, -1)
        half[:, :self.crotch][self._below()] = -1
        x = int(self.middle) + 1
        start = x if side > 0 else 0
        half = half[start:] if side > 0 else half[:x]
        most = half.max()
        best = []
        level = most - 1
        open_ = []      # parts that stick out: farthest cell, where it is
        while level > most * 0.15:
            label, sizes = pieces(half > level)
            tops = {}
            for top in open_:
                number = label[tuple(top["tip"])]
                tops.setdefault(number, []).append(top)
            for number, some in tops.items():
                some.sort(key=lambda top: -top["far"])
                for top in some[1:]:
                    top["until"] = level
                    open_ = [other for other in open_ if other is not top]
            new = set(range(1, len(sizes) + 1)) - set(tops)
            for number in new:
                cells = np.argwhere(label == number)
                far = half[tuple(cells.T)]
                top = {"tip": cells[far.argmax()], "far": far.max(), "until": level}
                open_.append(top)
                best.append(top)
            level -= max(2.0, most * 0.04)
        for top in open_:
            top["until"] = level
        if not best:
            raise _no_arms()
        long = [top for top in best if top["far"] - top["until"] > max(FINE * 0.07, 0.4 * max(t["far"] - t["until"] for t in best))]
        if not long:
            raise _no_arms()
        return [min(long, key=lambda top: top["tip"][1])["tip"] + (start, 0, 0)]

    def _below(self):
        """The cells of both legs up to the crotch."""
        label, _ = pieces(self.full[:, :self.crotch])
        numbers = {number for cells in self.feet for number in label[tuple(cells[cells[:, 1] < self.crotch].T)]} - {0}
        return np.isin(label, list(numbers))

    def _arm(self, limb, length):
        """Divide an arm. The hand is about as long as in people, and the wrist is at the thinnest place near there."""
        usual = (0.115 * FINE + 0.3 * length) / 2
        places = np.arange(0.75 * usual, 1.3 * usual)
        thick = np.interp(places / limb.wide - 0.5, np.arange(len(limb.thick)), limb.thick)
        wrist = places[np.argmin(thick / thick.mean() + 0.6 * np.abs(places / usual - 1))]
        # Where the arm joins the trunk its middle is pulled towards the trunk. A straight arm can be carried on from further out.
        near, before = limb.at(length * 0.78), limb.at(length * 0.58)
        shoulder, straight = limb.at(length), near + (near - before) * 0.22 / 0.2
        if np.linalg.norm(straight - shoulder) < 0.06 * FINE:
            shoulder = (shoulder + straight) / 2
        return {"shoulder": shoulder, "elbow": _bend(limb, shoulder, length, wrist), "wrist": limb.at(wrist), "tip": limb.at(0), "length": length}

    def _legs(self, shoulder):
        high = shoulder - self.low
        hip = self.crotch + 0.04 * FINE
        if hip - self.low < 0.36 * high:        # a robe or a long coat hides where the legs begin
            hip = self.low + 0.6 * high
        hip = min(hip, self.low + 0.75 * high)
        self.hip = hip
        for side, feet in zip(("right", "left"), self.feet):
            line, low = self._leg(feet), feet[:, 1].min()
            if hip - low < 0.07 * FINE:
                raise _no_legs()
            ankle = low + 0.062 * FINE
            x, z = line(max(ankle, low + 0.09 * FINE))
            self.joints[f"{side}UpperLeg"] = np.array([line(hip)[0], hip, line(hip)[1]])
            self.joints[f"{side}Foot"] = np.array([x, ankle, z])
            knee = low + 0.575 * (hip - low)
            self.joints[f"{side}LowerLeg"] = np.array([line(knee)[0], knee, line(knee)[1]])
            tip = feet[feet[:, 1] <= ankle][:, 2].max()
            self.joints[f"{side}Toes"] = np.array([x, low + 0.018 * FINE, z + 0.6 * (tip - z)])
            self.joints[f"{side}ToesEnd"] = np.array([x, low + 0.018 * FINE, tip])

    def _leg(self, feet):
        """The middle of a leg at each height, by following its slices up from the foot. What hangs next to it is no part of it."""
        side = np.sign(feet[:, 0].mean() - self.middle)
        now, known, middle = feet[:, [0, 2]].mean(0), [], []
        for height in range(self.low, max(self.crotch - int(0.03 * FINE), self.low + 6)):
            label, sizes = pieces(self.full[:, height:height + 1])
            cells = np.argwhere(label[:, 0])
            cells = cells[(cells[:, 0] - self.middle) * side > 0]
            if not len(cells):
                continue
            number = label[:, 0][tuple(cells[((cells - now) ** 2).sum(1).argmin()])]
            now = cells[label[:, 0][tuple(cells.T)] == number].mean(0)
            known.append(height)
            middle.append(now)
        known, middle = np.array(known), np.array(middle)

        def line(height):
            return np.array([np.interp(height, known, values) for values in middle.T])
        return line

    def _trunk(self, shoulder):
        """Hips, spine, neck and head, along the middle of the body."""
        x = int(round(self.middle))
        long = shoulder - self.hip
        hips = self.hip + 0.15 * long

        def depth(height):
            row = np.flatnonzero(self.full[x - 2:x + 3, int(height)].any(0))
            runs = np.split(row, np.flatnonzero(np.diff(row) > 1) + 1)
            widest = max(runs, key=len)
            return widest.mean() if len(widest) else np.mean([self.joints[name][2] for name in ("leftUpperLeg", "rightUpperLeg")])
        top = np.argwhere(self.full[x - 3:x + 4]) + (x - 3, 0, 0)
        top = top[top[:, 1] > top[:, 1].max() - 2]
        top = top[np.abs(top[:, 2] - np.median(top[:, 2])).argmin()]
        head = Limb(self.solid, [top])
        height = head.middle[:, 1]
        below = np.flatnonzero(height < shoulder + 0.02 * FINE)
        last = below[0] if len(below) else len(height) - 1
        first = head.thick[:last].argmax() if last > 3 else 0
        neck = None
        if last - first > 3:
            thin = first + head.thick[first:last + 1].argmin()
            if head.thick[thin] < 0.75 * head.thick[first]:
                neck = head.at((thin - 0.5) * head.wide)
        if neck is None:
            neck = head.at(np.interp(-(shoulder + 0.06 * FINE), -height[:last + 1], np.arange(last + 1) + 0.5) * head.wide)
        self.joints["head"] = np.array([self.middle, neck[1], neck[2]])
        self.joints["headEnd"] = np.array([self.middle, top[1], top[2]])
        self.joints["hips"] = np.array([self.middle, hips, depth(hips)])
        for name, share in (("spine", 0.2), ("chest", 0.5), ("neck", None)):
            y = hips + share * (shoulder - hips) if share else shoulder + 0.4 * (neck[1] - shoulder)
            z = depth(y) if share else (depth(shoulder - 0.03 * FINE) + neck[2]) / 2
            self.joints[name] = np.array([self.middle, y, z])
        for side in ("left", "right"):
            arm = self.joints[f"{side}UpperArm"]
            self.joints[f"{side}Shoulder"] = np.array([self.middle + 0.25 * (arm[0] - self.middle), arm[1], (arm[2] + depth(shoulder - 0.03 * FINE)) / 2])


def _bend(limb, start, far, near):
    """The joint between two bones: half way, or where the line bends most."""
    places = np.linspace(near, far, 41)[8:30]
    line = np.array([limb.at(place) for place in places])
    end = limb.at(near)
    along = (end - start) / max(np.linalg.norm(end - start), 1e-9)
    off = np.linalg.norm((line - start) - np.outer((line - start) @ along, along), axis=1)
    usual = near + 0.49 * (far - near)
    if off.max() > 0.12 * (far - near):
        return limb.at(places[off.argmax()])
    return limb.at(usual)


def _no_legs():
    return Unclear("the two legs of this figure cannot be told apart", "figure.no-legs",
                   "use a figure that stands on two separate feet, and remove a base or a long robe that reaches the ground")


def _no_arms():
    return Unclear("the arms of this figure cannot be told from its body", "figure.no-arms",
                   "use a figure with empty hands that holds its arms away from its body, straight out or slanting down")
