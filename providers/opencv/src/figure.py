"""Find the character in a picture of a drawing, and where its head, arms and legs are.

No model is involved. The ink is told from the paper and its outline is filled. The middle line of that shape is a small
tree: legs, arms and head are its long branches, and joints sit where a branch leaves the body or bends.
"""
import heapq
import json
import math

import cv2
import numpy as np

LARGEST = 2400          # long side of the picture that is worked on
COARSE = 640            # long side of the picture while looking for the character
TALL = 420              # height of the character while reading its shape
PARTS = {"head": ("neck", "head"),
         "left arm": ("left_shoulder", "left_elbow", "left_hand"), "right arm": ("right_shoulder", "right_elbow", "right_hand"),
         "left leg": ("left_hip", "left_knee", "left_foot"), "right leg": ("right_hip", "right_knee", "right_foot")}
JOINTS = ("hips", "chest", *(joint for part in PARTS.values() for joint in part))


class Unclear(ValueError):
    """The picture does not show one character that stands out from its paper."""


class BadJoints(ValueError):
    pass


def disc(radius):
    side = 2 * max(1, round(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))


def within(shape, longest, least=1):
    """(the scale at which a picture is at most this long, its width and height at that scale)."""
    scale = min(1.0, longest / max(shape[:2]))
    return scale, (max(least, round(shape[1] * scale)), max(least, round(shape[0] * scale)))


def depth(mask):
    """How far each pixel of a shape is from its edge. The rim of the picture is an edge too."""
    return cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def nearest(values, known):
    """The value of the nearest known pixel, for every pixel."""
    _, labels = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    table = np.zeros((labels.max() + 1, *values.shape[2:]), values.dtype)
    table[labels[known]] = values[known]
    return table[labels]


def on_white(picture, clear):
    return np.round(255 + (picture - 255.0) * clear[..., None]).astype(np.uint8)


def walk(near, starts):
    """The distance from the nearest start to every point, and the point before it on that way (Dijkstra). `near` has the
    (neighbour, distance) pairs of each point, `starts` has (distance so far, point) pairs."""
    far, back, line = [math.inf] * len(near), [-1] * len(near), []
    for distance, point in starts:
        if distance < far[point]:
            far[point] = distance
            line.append((distance, point))
    heapq.heapify(line)
    while line:
        now, here = heapq.heappop(line)
        if now > far[here]:
            continue
        for other, step in near[here]:
            if now + step < far[other]:
                far[other], back[other] = now + step, here
                heapq.heappush(line, (now + step, other))
    return far, back


def paper_of(lab, sheet=None):
    """The colour of the empty paper at every pixel. Light that falls off across a photo is smooth, so a curved sheet fits it.
    `sheet` marks the pixels that are on the paper, if there is also a desk in the picture."""
    height, width = lab.shape[:2]
    y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j]
    shape = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1).reshape(-1, 6)
    pixels = lab.reshape(-1, 3)
    # Begin with the colour that is most common, counting the rim double: a drawing rarely reaches it.
    rim = np.ones((height, width), np.float32)
    band = max(2, round(.04 * max(height, width)))
    rim[band:-band, band:-band] = .5
    if sheet is not None:
        rim = (sheet > 0).astype(np.float32)
    cells = np.clip((pixels / 12).round().astype(int), -12, 12) + 12
    votes = np.bincount(cells @ (625, 25, 1), rim.ravel(), minlength=15625).reshape(25, 25, 25)
    votes = cv2.GaussianBlur(votes.astype(np.float32), (3, 3), .7)
    peak = np.array(np.unravel_index(votes.argmax(), votes.shape)) * 12 - 144
    flat = np.broadcast_to(np.float32(peak), pixels.shape)
    step = max(1, len(pixels) // 20000)
    for reach in (30, 26, 22, 18, 15, 12, 12):
        # Light changes how bright the paper is, hardly its tint. A brown desk differs in tint.
        near = np.linalg.norm((pixels[::step] - flat[::step]) * (.8, 2, 2), axis=1) < reach
        near &= rim.ravel()[::step] > 0
        if near.sum() < 50:
            break
        fit = np.linalg.lstsq(shape[::step][near], pixels[::step][near], rcond=None)[0]
        flat = shape @ fit
    return flat.reshape(lab.shape).astype(np.float32)


def to_lab(picture):
    return cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def ink_of(picture, sheet=None):
    """(how far each pixel is from the paper, the distance from which it counts as drawn)."""
    lab = to_lab(cv2.GaussianBlur(picture, (3, 3), 0))
    off = lab - paper_of(lab, sheet)
    # Light and shadow on the paper are a little lighter or darker, have no colour of their own, and are wider than a stroke.
    dark, bright = (cv2.morphologyEx(off[..., 0], how, disc(.03 * max(lab.shape))) for how in (cv2.MORPH_CLOSE, cv2.MORPH_OPEN))
    light = np.minimum(dark, 0) + np.maximum(bright, 0)
    tint = cv2.blur(np.linalg.norm(off[..., 1:], axis=2), (5, 5))
    off[..., 0] -= light * np.clip((10 - tint) / 5, 0, 1) * np.clip((45 - abs(light)) / 10, 0, 1)
    away = np.linalg.norm(off * (1, 1.3, 1.3), axis=2).astype(np.float32)
    calm = away[away < 14]
    if sheet is not None:
        away[sheet == 0] = 0
        calm = away[(away < 14) & (sheet > 0)]
    noise = float(np.median(calm)) if len(calm) else 5.0
    base = max(5.0, 3.2 * noise)
    drawn = away[away > base]
    strong = float(np.percentile(drawn, 90)) if len(drawn) else 0.0
    return away, float(np.clip(.22 * strong, base, 26))


def rules_of(ink, sheet=None):
    """Where the lines of ruled or squared paper run, across and down, or None for plain paper. They are thin, they go all the
    way over the sheet, and there are at least three. In a photo they slope a little."""
    thin = ink & (1 - cv2.morphologyEx(ink, cv2.MORPH_OPEN, disc(.007 * max(ink.shape))))
    page = np.ones_like(ink) if sheet is None else sheet
    found = np.zeros((*ink.shape, 2), np.uint8)
    thin = cv2.dilate(thin, np.ones((3, 3), np.uint8))
    for way in (0, 1):
        lines, paper, band = (one.T if way else one for one in (thin, page, found[..., way]))
        height, width = lines.shape
        across, rows = np.arange(width), np.arange(height)[:, None]
        slopes = [np.rint(math.tan(math.radians(angle)) * (across - width / 2)).astype(int) for angle in np.arange(-8, 8.1, .5)]
        left, right = np.flatnonzero(paper.any(0))[[0, -1]]
        ends = (across < left + .15 * (right - left)) | (across > right - .15 * (right - left))
        share = []
        for slope in slopes:
            at = (rows + slope).clip(0, height - 1), across
            line, room = lines[at], paper[at]
            share.append(np.minimum(line.sum(1) / np.maximum(room.sum(1), .4 * width),
                                    line[:, ends].sum(1) / np.maximum(room[:, ends].sum(1), .1 * width)))
        share = np.array(share)
        full = share.max(0) > .5
        if np.count_nonzero(np.diff(full.astype(int)) == 1) + full[0] >= 3:
            for row in np.flatnonzero(full):
                for near in (-1, 0, 1):
                    band[(row + near + slopes[share[:, row].argmax()]).clip(0, height - 1), across] = 1
    return found if found.any() else None


def without_rules(ink, rules, away):
    """The drawing without the printed lines. Where a stroke crosses a line, the ink reaches further than the line is thick, and
    where a stroke runs along a line, it is darker."""
    if rules is None:
        return ink
    for way in (0, 1):
        line = ink & rules[..., way]
        line &= away < 1.4 * np.percentile(away[line > 0], 75) if line.any() else line
        starts = np.count_nonzero(np.diff(line.astype(int), axis=way) == 1)
        if starts:
            reach = np.ones((2 * round(line.sum() / starts) + 1, 1), np.uint8)
            reach = reach.T if way else reach
            ink = ink & (1 - line) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, reach)
            ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, reach)
    return ink


def fill(mask):
    """The mask without holes."""
    room = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    outside = room.copy()
    cv2.floodFill(outside, None, (0, 0), 1)
    return (room | (1 - outside))[1:-1, 1:-1]


def without_edges(mask):
    """Drop what runs along a side of the picture, such as the table under the sheet or a line for the floor.
    A character that fills the whole picture touches the sides too, so something else must remain, unless a side is covered."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = mask.shape
    wide, high = stats[:, 2], stats[:, 3]
    along = np.max([np.bincount(side, minlength=len(stats)) / len(side)
                    for side in (labels[0], labels[-1], labels[:, 0], labels[:, -1])], axis=0)
    along[0] = 0
    drop = (wide == width) | (high == height) | (along > .25)
    drop[0] = False
    rest = np.maximum(wide, high) * ~drop
    rest[0] = 0
    if rest.max() < .25 * max(mask.shape) and rest[rest > .03 * max(mask.shape)].sum() < .6 * max(mask.shape):
        drop = along > .9
    return np.where(drop[labels], 0, mask).astype(np.uint8)


def solid(piece):
    """One drawn piece, filled. Outlines are rarely closed, so a room whose doors are narrow for its size counts too."""
    size, whole = max(cv2.boundingRect(piece)[2:]), fill(piece)
    for gap in (.01, .03, .05, .08):
        kernel = disc(gap * size)
        room = kernel.shape[0]
        wide = cv2.copyMakeBorder(whole, room, room, room, room, cv2.BORDER_CONSTANT, value=0)
        shut = cv2.dilate(wide, kernel)                                 # thick lines shut the doors
        core = fill(shut) - shut
        if not core.any():
            continue
        near = cv2.dilate(core, disc(room // 2 + 1)) & (1 - wide)       # and thin lines give the rooms their size back
        count, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
        rooms = np.bincount(labels[core > 0], minlength=count) > 0
        for n in range(1, count):
            one = (labels == n).astype(np.uint8)
            doors = cv2.connectedComponentsWithStats(cv2.dilate(one, disc(1)) & (1 - one) & (1 - wide), connectivity=8)[2][1:, 4]
            large = stats[n, 4] ** .5
            if rooms[n] and large ** 2 > .002 * size * size and max(doors, default=0) < .2 * large and doors.sum() < .5 * large:
                wide |= one
        whole = fill(wide[room:-room, room:-room])
    return whole


def shapes(ink):
    """Every drawn piece, filled one by one, so that eyes and a mouth do not get in the way of their open face."""
    ink = fill(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, disc(1)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    whole = ink.copy()
    for n in range(1, count):
        x, y, wide, high, _ = stats[n]
        if max(wide, high) > .1 * max(ink.shape):
            whole[y:y + high, x:x + wide] |= solid((labels[y:y + high, x:x + wide] == n).astype(np.uint8))
    return whole


def biggest(mask):
    """(its largest piece, that piece's area)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count == 1:
        return mask, 0
    chosen = 1 + int(stats[1:, 4].argmax())
    return (labels == chosen).astype(np.uint8), int(stats[chosen, 4])


def gather(mask, whole, reach=.1):
    """One piece and the pieces drawn close to it, such as a head without a neck, tied together."""
    whole = whole.copy()
    for _ in range(20):
        x, _, wide, high = cv2.boundingRect(whole)
        near = max(3.0, reach * max(wide, high))
        rest = mask & (1 - whole)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(rest, connectivity=8)
        away = cv2.distanceTransform(1 - whole, cv2.DIST_L2, 5)
        for piece in sorted(range(1, count), key=lambda n: -stats[n, 4]):
            long = max(stats[piece, 2:4])
            if not .03 * max(wide, high) < long < 1.5 * max(wide, high) or (labels[0] == piece).any():
                continue
            place = np.where(labels == piece, away, np.inf)
            closest = np.unravel_index(place.argmin(), place.shape)
            if place[closest] > min(near, .7 * long) or not x - near < centers[piece][0] < x + wide + near:
                continue
            points = np.argwhere(whole)
            other = points[np.linalg.norm(points - closest, axis=1).argmin()]
            thick = max(2, round(.35 * min(stats[piece, 2], stats[piece, 3], .25 * max(wide, high))))
            whole |= (labels == piece).astype(np.uint8)
            cv2.line(whole, tuple(int(n) for n in closest[::-1]), tuple(int(n) for n in other[::-1]), 1, thick)
            break
        else:
            break
    return whole


def character(mask):
    """The piece that looks most like a body, when there is also a sun, a house or a name on the page."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count == 1:
        raise Unclear("nothing drawn stands out from the paper")
    height, width = mask.shape
    order = sorted(range(1, count), key=lambda n: -max(stats[n, 2], stats[n, 3]) * stats[n, 4] ** .5)[:6]
    size = max(max(stats[n, 2], stats[n, 3]) for n in order)
    order = [n for n in order if max(stats[n, 2], stats[n, 3]) > .3 * size]
    best, seen = None, np.zeros_like(mask)
    for whole in sorted((solid(gather(mask, (labels == n).astype(np.uint8))) for n in order), key=np.sum, reverse=True):
        if seen[whole > 0].mean() > .9:                                 # a part of a body that was looked at already
            continue
        seen |= whole
        x, y, wide, high = cv2.boundingRect(whole)
        score = 0.0
        if len(order) > 1:
            part, scale = whole[y:y + high, x:x + wide], 240 / high
            if wide > 5 * high:
                continue
            part = cv2.resize(part, (max(8, round(wide * scale)), 240), interpolation=cv2.INTER_LINEAR)
            try:
                found = body_of(part)
            except Unclear:
                continue
            score = sum(all(joint in found for joint in joints) for joints in PARTS.values())
            score -= 1.5 * ((x == 0) + (y == 0) + (x + wide == width) + (y + high == height))
        score += 1.5 * max(wide, high) / size
        if best is None or score > best[0]:
            best = score, whole
    if best is None:
        raise Unclear("no single character stands out from the paper")
    return best[1]


def _table(turn):
    """For each of the 256 surroundings of a pixel, whether this half step of the thinning removes it."""
    gone = np.zeros(256, np.uint8)
    for code in range(256):
        n = [code >> bit & 1 for bit in range(8)]                       # clockwise from the pixel above
        steps = sum(a == 0 and b == 1 for a, b in zip(n, n[1:] + n[:1]))
        up, right, down, left = n[0], n[2], n[4], n[6]
        ends = (up & right & down, right & down & left) if turn == 0 else (up & right & left, up & down & left)
        gone[code] = 2 <= sum(n) <= 6 and steps == 1 and not any(ends)
    return gone


TABLES = _table(0), _table(1)
AROUND = np.float32([[128, 1, 2], [64, 0, 4], [32, 16, 8]])


def thin(mask):
    """The one pixel wide middle line of a shape (Zhang and Suen, 1984)."""
    line = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    while True:
        before = cv2.countNonZero(line)
        for table in TABLES:
            line &= 1 - cv2.LUT(cv2.filter2D(line, cv2.CV_8U, AROUND, borderType=cv2.BORDER_CONSTANT), table)
        if cv2.countNonZero(line) == before:
            return line[1:-1, 1:-1]


class Tree:
    """The middle line as points that know their neighbours."""

    def __init__(self, mask):
        mask = fill(mask | cv2.dilate(mask & (1 - cv2.morphologyEx(mask, cv2.MORPH_OPEN, disc(2))), disc(1)))   # thin lines hold
        smooth = (cv2.GaussianBlur(mask * 255, (0, 0), max(1.0, .004 * max(mask.shape))) > 127).astype(np.uint8)
        smooth = biggest(fill(smooth | cv2.erode(mask, disc(1))))[0]    # legs that touch at the knees are no ring
        rows, columns = np.nonzero(thin(smooth))
        self.at = np.stack([columns, rows], 1).astype(float)
        self.radius = depth(smooth)[rows, columns]
        number = {(int(x), int(y)): n for n, (x, y) in enumerate(self.at)}
        around = [(a, b, math.hypot(a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
        self.next = [[(number[x + a, y + b], far) for a, b, far in around if (x + a, y + b) in number] for x, y in number]
        self.tips = [n for n, near in enumerate(self.next) if len(near) <= 1 or
                     (len(near) == 2 and any(other == near[1][0] for other, _ in self.next[near[0][0]]))]

    def walk(self, start):
        """Distance along the line from one point to all others, and the way back."""
        return walk(self.next, [(0.0, start)])

    def path(self, back, tip):
        """Points from the start of a walk to a tip."""
        way = [tip]
        while back[way[-1]] >= 0:
            way.append(back[way[-1]])
        return way[::-1]


def along(points, share):
    steps = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.array([np.interp(share * steps[-1], steps, points[:, axis]) for axis in (0, 1)])


def bend(points):
    """Where a limb bends most, looked for around its middle. A straight limb bends in the middle."""
    steps = np.array([along(points, share) for share in np.linspace(0, 1, 41)])
    turns = []
    for n in range(14, 27):
        before, after = steps[n] - steps[n - 12 if n >= 12 else 0], steps[min(40, n + 12)] - steps[n]
        turns.append(abs((math.atan2(after[1], after[0]) - math.atan2(before[1], before[0]) + math.pi) % (2 * math.pi) - math.pi))
    best = int(np.argmax(turns))
    return steps[14 + best] if turns[best] > .45 else along(points, .5)


def limb(tree, way, leg=False):
    """Three joints of the limb on a way from the body to its tip: where it leaves the body, its bend, its end."""
    points, thick = tree.at[way], tree.radius[way]
    # The body is thicker than the limb. The limb starts where the thickness gets nearer to its own.
    own = float(np.median(thick[len(way) // 2:]))
    share = .5 if leg else .3                                          # a thigh is thicker for its leg than a shoulder
    slim = np.flatnonzero(thick < max(1.3 * own, own ** (1 - share) * thick[0] ** share))
    points = points[min(slim[0] if len(slim) else 0, 3 * len(way) // 4):]
    if len(points) < 4:
        points = tree.at[way]
    if leg:
        # A shoe points to the side. The leg ends where the shoe starts.
        steps = np.array([along(points, share) for share in np.linspace(0, 1, 41)])
        over, down = np.abs(steps[24:] - steps[20:-4]).T
        shoe = np.flatnonzero(over > down)
        if len(shoe):
            points = steps[:22 + shoe[0]]
    return points[0], bend(points), along(points, .97)


def legs_of(tree, mask, top, tall):
    """(the highest point between the legs, the ways from there to the left and the right foot), or None for a shape that does
    not stand on two legs. The feet are the two low tips with the longest way between them."""
    at, best, found = tree.at, 0, None
    low = [tip for tip in tree.tips if at[tip][1] > top + .68 * tall]
    for one, tip in enumerate(low):
        far, back = tree.walk(tip)
        for other in low[one + 1:]:
            if far[other] == math.inf:
                continue
            way = tree.path(back, other)
            crotch = way[int(np.argmin(at[way, 1]))]
            lengths, ends = (far[crotch], far[other] - far[crotch]), (at[tip][1], at[other][1])
            if min(lengths) - tree.radius[crotch] < .04 * tall or min(ends) - at[crotch][1] < .06 * tall:
                continue
            # A hand can hang as low as a foot. Then one way goes sideways, or is thin while the other goes through the body.
            if min((end - at[crotch][1]) / length for end, length in zip(ends, lengths)) < .35:
                continue
            middle = way.index(crotch)
            thick = np.median(tree.radius[way[:middle + 1]]), np.median(tree.radius[way[middle:]])
            if max(thick) > 2.5 * min(thick):
                continue
            # Legs have air between them and nothing that reaches lower. The corners of a ghost and arms beside a dress do not.
            between = slice(*sorted((int(at[tip][0]), int(at[other][0]) + 1)))
            under = top + tall - np.argmax(mask[top:top + tall][::-1, between], axis=0)
            soles = [at[foot][1] + tree.radius[foot] for foot in (tip, other)]
            if len(under) < 3 or min(soles) - under.min() < .1 * tall or under.max() > max(soles) + .1 * tall:
                continue
            score = far[other] - .5 * abs(lengths[1] - lengths[0]) - 2 * abs(ends[0] - ends[1]) - 2 * (top + tall - 1) + sum(ends)
            if score > best:
                best, found = score, (crotch, (tip, other))
    if found:
        hips, feet = found
        back = tree.walk(hips)[1]
        return hips, sorted((tree.path(back, foot) for foot in feet), key=lambda way: at[way[-1]][0])


def branches_of(tree, hips, legs, far, back, tall):
    """The ways from the hips to all that grows from the body above the legs: the head, the arms, ears and a tail."""
    at, taken, ways = tree.at, {n for way in legs for n in way} - {hips}, []
    for tip in tree.tips:
        if far[tip] == math.inf:
            continue
        way = tree.path(back, tip)
        # An arm can hang below the hips, but it comes down from a shoulder. The corner of a ghost is not as thin as an arm.
        slim = np.median(tree.radius[way[len(way) // 2:]]) < max(.02 * tall, .2 * tree.radius[way].max())
        hangs = (legs or slim) and at[way, 1].min() < at[hips][1] - .12 * tall
        low = at[tip][1] > at[hips][1] + (.25 if hangs else .05 if legs else -.1) * tall
        if not low and len(taken.intersection(way)) <= max(4, .1 * len(way)):
            ways.append(way)
    return ways


def neck_of(wide, tall):
    """Where on the way to the head the shape is thinner than the body before it and the head behind it, or None."""
    share = np.ones(len(wide))
    for n in range(2, len(wide) - 2):
        if wide[n + 1:].max() > .05 * tall:
            share[n] = wide[n] / min(wide[:n].max(), wide[n + 1:].max())
    if share.min() >= .88:
        return None
    # The whole body of a stick figure is that thin. Its neck is where the head starts.
    return int(np.flatnonzero((share < .88) & (wide <= max(1.1 * wide[share.argmin()], .02 * tall)))[-1])


def arms_of(tree, upper, head, neck, far, tall):
    """{side: (length, where it starts, its way)} for the pair of branches that reach out furthest and match each other best."""
    at, place, sides = tree.at, {n: i for i, n in enumerate(head)}, {"left": [None], "right": [None]}
    start, line = (neck, at[head[neck]][1] - .03 * tall) if neck else (.8 * len(head), at[head[-1]][1] - tree.radius[head[-1]])
    for way in upper:
        fork = max((i for i, n in enumerate(way) if n in place), default=0)
        root, tip = way[fork], way[-1]
        reach = far[tip] - far[root] - tree.radius[root]
        if way is head or reach < .05 * tall:
            continue
        # Ears, horns and hair grow from the head and end above the neck. Long hair can touch an arm, which ends lower.
        reach -= .35 * tall * (place[root] > start and at[tip][1] < line)
        sides["left" if at[tip][0] < at[root][0] else "right"].append((reach, root, way[fork:]))
    best, arms = 0, {}
    for one in sides["left"]:
        for other in sides["right"]:
            pair = {side: arm for side, arm in (("left", one), ("right", other)) if arm}
            if len(pair) == 2:
                score = one[0] + other[0] - .8 * abs(one[0] - other[0]) - .5 * abs(at[one[1]][1] - at[other[1]][1])
            else:
                score = max((.8 * arm[0] for arm in pair.values() if arm[0] >= .16 * tall), default=0)
            if score > best:
                best, arms = score, pair
    return arms


def body_of(mask):
    """{joint: (x, y)} for every part that sticks out of the shape far enough to move by itself."""
    tree = Tree(mask)
    if len(tree.at) < 8:
        raise Unclear("the drawing has no arms, legs or head that stand apart")
    rows = np.flatnonzero(mask.any(1))
    top, tall = rows[0], rows[-1] - rows[0] + 1
    at, joints = tree.at, {}

    hips, legs = legs_of(tree, mask, top, tall) or (None, [])
    for side, way in zip(("left", "right"), legs):
        joints[f"{side}_hip"], joints[f"{side}_knee"], joints[f"{side}_foot"] = limb(tree, way, leg=True)
    if not legs:
        # Nothing to stand on by itself: a ghost, a fish, a long skirt. The body stands on its lower end.
        low = top + .75 * tall
        across = np.flatnonzero(mask[int(low)])
        aim = across.mean() if len(across) else mask.shape[1] / 2, low
        hips = int(np.linalg.norm(at - aim, axis=1).argmin())
    joints["hips"] = at[hips]

    far, back = tree.walk(hips)
    upper = branches_of(tree, hips, legs, far, back, tall)

    # Head: the tip that is high above the hips and not far to a side.
    head = max(upper, default=None, key=lambda way: (at[hips][1] - at[way[-1]][1]) - 1.3 * abs(at[way[-1]][0] - at[hips][0])
               + .8 * tree.radius[way[-max(2, len(way) // 4):]].max())
    if head is None or at[hips][1] - at[head[-1]][1] < .15 * tall:
        head = [hips]
    wide = tree.radius[head]
    neck = neck_of(wide, tall)
    if neck and at[head[neck + 1 + int(wide[neck + 1:].argmax())]][1] > at[head[neck]][1]:
        neck = None                                                     # a head is above its neck
    arms = arms_of(tree, upper, head, neck, far, tall)
    for side, (_, _, way) in arms.items():
        joints[f"{side}_shoulder"], joints[f"{side}_elbow"], joints[f"{side}_hand"] = limb(tree, way)

    # The spine runs from between the legs to between the shoulders.
    if legs:
        joints["hips"] = (joints["left_hip"] + joints["right_hip"]) / 2
    if neck:
        joints["neck"], joints["head"] = at[head[neck]], at[head[neck + 1 + int(wide[neck + 1:].argmax())]]
    if len(arms) == 2:
        joints["chest"] = (joints["left_shoulder"] + joints["right_shoulder"]) / 2
    elif arms:
        joints["chest"] = at[next(iter(arms.values()))[1]]
    else:
        end = joints["neck"] if neck else np.array([joints["hips"][0], top + .3 * tall])
        joints["chest"] = joints["hips"] + (end - joints["hips"]) * .75
    if joints["hips"][1] - joints["chest"][1] < .06 * tall:
        joints["chest"] = joints["hips"] - (0, .06 * tall)
    return joints


def cutout(picture, mask, away, level):
    """(colours without paper at their edge, how solid each pixel is) for the picture's own pixels.

    At its edge a line fades into the paper. How far a pixel is from the paper, against the strongest ink beside it, tells
    how much of it is ink, and that ink gives it its colour. On the inner side of an outline everything is solid."""
    reach = max(2, .006 * max(mask.shape))
    away = away * mask
    ink = np.maximum(cv2.dilate(away, disc(reach)), 1.35 * level)
    floor = .4 * level
    solid = np.clip((away - floor) / (.85 * ink - floor), 0, 1) * mask
    ridge = (away >= .85 * ink) & (mask > 0)
    deep = depth(mask)
    solid[(deep > nearest(deep, ridge) + .5) | (deep > 2 * reach) & (mask > 0)] = 1
    return np.where((solid >= .995)[..., None], picture, nearest(picture, ridge)), solid.astype(np.float32)


def sheet_in(shape, covered=.93):
    """The inside of a sheet of paper, if that is what stands out in a photo of a desk. Four straight sides give it away.
    `covered` is how much of the sheet has to be there: a drawing that touches its side cuts a piece out of it."""
    outline = max(cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    hull = cv2.convexHull(outline)
    area, around = cv2.contourArea(hull), cv2.arcLength(hull, True)
    corners = cv2.approxPolyDP(hull, .04 * around, True)
    if area < .12 * shape.size or cv2.contourArea(outline) < covered * area:
        return None
    if len(corners) != 4 or cv2.contourArea(corners) < .92 * area:
        return None
    sheet = cv2.copyMakeBorder(cv2.fillConvexPoly(np.zeros_like(shape), hull, 1), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.erode(sheet, disc(.012 * around / 4 + 2))[1:-1, 1:-1]


def plain_part(lab, inside, deep, spot, tall, head):
    """A face without its outline, or a shirt: (the piece of one colour around this spot with all that is drawn inside it, what
    has that colour anywhere, what has it in the piece, how thick the outline is), or None."""
    thick = deep[spot[1], spot[0]]
    if thick < .03 * tall:                                              # a single line
        return None
    ys, xs = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
    away = np.hypot(xs - spot[0], ys - spot[1])
    near = (away < .85 * thick) & (inside > 0)
    _, which, count = np.unique((lab[near] / (14, 10, 10)).round(), axis=0, return_inverse=True, return_counts=True)
    main = np.median(lab[near][which.ravel() == count.argmax()], 0)
    same = (np.linalg.norm((lab - main) * (.6, 1, 1), axis=2) < 16) & (inside > 0)
    pieces = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_OPEN, disc(.007 * tall))
    if head:                                                            # the frame of glasses must not cut it in two
        pieces = cv2.morphologyEx(pieces, cv2.MORPH_CLOSE, disc(.012 * tall))
        pieces[away > 1.4 * thick] = 0
    pieces = cv2.connectedComponents(pieces, connectivity=4)[1]
    if not pieces[near].any():
        return None
    piece = (pieces == np.bincount(pieces[near & (pieces > 0)]).argmax()).astype(np.uint8)
    face = fill(piece)
    line = np.percentile(deep[(face & ~cv2.erode(face, disc(1))) > 0], 15)
    line = np.clip(line, .004 * tall, .02 * tall)
    plain = cv2.erode(same & piece, disc(.7 * line)) > 0
    return (face, same, plain, line) if plain.any() else None


def hair_around(face, colour, other, line, thick):
    """The colour of the hair beside a face, or else above it, or None. `other` marks what does not have the colour of the face."""
    top, bottom = np.flatnonzero(face.any(1))[[0, -1]]
    ring = cv2.dilate(face, disc(1.6 * line + .13 * thick)) & ~cv2.dilate(face, disc(1.6 * line))
    hair = (ring > 0) & other
    for start, end in ((.1, .55), (-1, .4)):
        rows = slice(max(0, round(top + start * (bottom - top))), round(top + end * (bottom - top)))
        if hair[rows].sum() > .3 * ring[rows].sum():
            return np.median(colour[rows][hair[rows]], 0)
    return None


class Figure:
    """The character of one picture: its shape, its colours without the paper, and its joints in picture pixels."""

    def __init__(self, picture, clear=None, given=None):
        """`clear` is how solid each pixel is, for a picture without paper. `given` are joints that somebody placed by eye."""
        self.picture = picture if clear is None else on_white(picture, clear)
        self.sheet = self.rules = None                                  # the sheet, when the picture shows more, and its lines
        height, width = picture.shape[:2]
        if min(height, width) < 32:
            raise Unclear("the picture is too small to read")
        small, size = within(picture.shape, COARSE)
        rough = self._find(size, clear)
        if rough.mean() > .8 or rough.sum() < .004 * rough.size:
            raise Unclear("no single character stands out from the paper")

        # Look again at the character alone, always at about the same size.
        x, y, wide, high = cv2.boundingRect(rough)
        room = .1 * max(wide, high)
        left, top = max(0, int((x - room) / small)), max(0, int((y - room) / small))
        right, bottom = min(width, math.ceil((x + wide + room) / small)), min(height, math.ceil((y + high + room) / small))
        self.box, self.tall = (left, top, right, bottom), high / small
        self.scale = TALL / max(self.tall, .5 * wide / small)           # a caterpillar is small but not endless
        part = np.s_[top:bottom, left:right]
        rough_part = np.s_[int(top * small):math.ceil(bottom * small), int(left * small):math.ceil(right * small)]
        near, rules = (None if what is None else what[rough_part] for what in (rough, self.rules))
        picture, clear, on = (None if what is None else what[part] for what in (picture, clear, self.sheet))
        self.mask = self._shape(picture, clear, on, near, rules)
        self.joints = {name: (point + .5) / self.scale + (left, top) for name, point in body_of(self.mask).items()}
        if given:
            self.joints = merge(self.joints, given, (width, height))

        full = cv2.resize(self.mask * 255, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
        full = (cv2.GaussianBlur(full, (0, 0), max(.6, .5 / self.scale)) > 100).astype(np.uint8)
        if clear is not None:
            self.colour, self.solid = picture, clear * cv2.dilate(full, disc(.01 * self.tall))
        else:
            self.colour, self.solid = cutout(picture, cv2.dilate(full, disc(max(1, .004 * self.tall))), *ink_of(picture, on))

    def _find(self, size, clear):
        """Roughly where the character is, in the picture at this small size. This also finds the sheet of paper."""
        if clear is not None:
            return character((cv2.resize(clear, size, interpolation=cv2.INTER_AREA) > .4 * clear.max()).astype(np.uint8))
        look = cv2.resize(self.picture, size, interpolation=cv2.INTER_AREA)

        def drawn(sheet=None):
            away, level = ink_of(look, sheet)
            ink = (away > level).astype(np.uint8)
            self.rules = rules_of(ink, sheet)
            return without_rules(ink, self.rules, away)

        ink = drawn()
        kept = without_edges(ink)
        # When most of the rim is not paper, a desk goes all around. The paper is then the largest clean part.
        desk = np.r_[ink[0], ink[-1], ink[:, 0], ink[:, -1]].mean() > .5
        sheet = sheet_in(biggest(1 - ink)[0], .5) if desk and not ink.all() else None
        if sheet is None and (kept.any() or not ink.any()):
            rough = character(shapes(kept))
            sheet = sheet_in(rough)
        if sheet is None and (ink > kept).any():
            sheet = 1 - cv2.morphologyEx(cv2.dilate(ink - kept, disc(3)), cv2.MORPH_CLOSE, disc(5))
        if sheet is not None:                                           # without the desk, faint lines count too
            rough = character(shapes(drawn(sheet)))
            self.sheet = cv2.resize(sheet, self.picture.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        return rough

    def _shape(self, picture, clear, sheet, near, rules):
        """The filled shape of the character, TALL pixels high. `near` says roughly where it is."""
        size = tuple(max(8, round(n * self.scale)) for n in picture.shape[1::-1])
        how = cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR
        rough = cv2.resize(near, size, interpolation=cv2.INTER_NEAREST)
        near = cv2.dilate(rough, disc(.03 * TALL))
        if clear is not None:
            mask = (cv2.resize(clear, size, interpolation=how) > .4 * clear.max()).astype(np.uint8) & near
        else:
            sheet = None if sheet is None else cv2.resize(sheet, size, interpolation=cv2.INTER_NEAREST)
            away, level = ink_of(cv2.resize(picture, size, interpolation=how), sheet)
            rules = None if rules is None else cv2.resize(rules, size, interpolation=cv2.INTER_NEAREST)
            mask = shapes(without_rules((away > level).astype(np.uint8), rules, away) & near) & near
            mask |= solid(mask)                                         # an outline can be in many pieces
            lost = cv2.erode(rough, disc(.015 * TALL)) & (1 - mask)      # thin lines fall apart from close by
            lost = cv2.morphologyEx(lost, cv2.MORPH_OPEN, disc(.02 * TALL))
            mask |= cv2.dilate(lost, disc(.06 * TALL)) & cv2.erode(rough, disc(.015 * TALL))
        # Whiskers and dust thinner than a pencil line are not part of the shape.
        if mask.sum() > .12 * TALL ** 2:
            firm = cv2.morphologyEx(mask, cv2.MORPH_OPEN, disc(1))
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask & (1 - firm), connectivity=8)
            firm |= mask & cv2.dilate(cv2.erode(mask, disc(1)), disc(3))
            long = stats[:, 2:4].max(1) > .05 * TALL                    # but the arm of a stick figure is
            long[0] = False
            mask = firm | cv2.dilate(long[labels].astype(np.uint8), disc(1))
        body, area = biggest(mask)
        if not area:
            raise Unclear("no single character stands out from the paper")
        return gather(mask, body, .2)                                   # the first look left nothing else here

    def parts(self):
        return [name for name, joints in PARTS.items() if all(joint in self.joints for joint in joints)]

    def behind(self):
        """The colours of the character for when it shows its back: nothing inside the face or the shirt, and hair all over the
        back of the head."""
        scale = min(1.0, 2 * TALL / self.tall)
        def small(values):
            return cv2.resize(values, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        height, width = self.colour.shape[:2]
        def large(values):
            return cv2.resize(values.astype(np.float32), (width, height)).reshape(height, width, -1)
        tall = self.tall * scale
        def light(values):
            return cv2.GaussianBlur(values.astype(np.float32), (0, 0), .05 * tall)
        calm = cv2.medianBlur(small(self.colour), 2 * max(1, round(.005 * tall)) + 1)   # without the strokes of a crayon
        colour, lab, inside = self.colour.astype(np.float32), to_lab(calm), (small(self.solid) > .5).astype(np.uint8)
        strokes, deep = colour - large(calm), depth(inside)
        for name in ("head", "chest"):
            if name not in self.joints:
                continue
            spot = ((self.joints[name] - self.box[:2]) * scale).astype(int).clip(0, (lab.shape[1] - 1, lab.shape[0] - 1))
            found = plain_part(lab, inside, deep, spot, tall, name == "head")
            if not found:
                continue
            face, same, plain, line = found
            new = np.median(calm[plain], 0)
            shade = light((calm - new) * plain[..., None]) / (light(plain) + .02)[..., None]
            if name == "head":
                hair = hair_around(face, calm, (inside > 0) & (deep > 1.4 * line) & ~same, line, deep[spot[1], spot[0]])
                new = new if hair is None else hair
                face = cv2.dilate(face, disc(2 * line)) & (deep > 1.1 * line)
            soft = large(cv2.GaussianBlur(face.astype(np.float32), (0, 0), max(.6, .25 * line)))
            colour = colour * (1 - soft) + (large(new + shade) + strokes * large(plain)) * soft
        return colour.clip(0, 255)


def merge(joints, given, size):
    """Joints with the ones that a person or an agent placed by eye. A whole part is left out with null."""
    joints = dict(joints)
    for name, place in given.items():
        if name not in JOINTS:
            raise BadJoints(f"{name!r} is not a joint. Use: {', '.join(JOINTS)}")
        if place is None:
            if name in ("hips", "chest"):
                raise BadJoints(f"every body has {name}, so this joint cannot be left out")
            joints.pop(name, None)
            continue
        shares = isinstance(place, list) and all(type(n) in (int, float) and 0 <= n <= 1 for n in place)
        if not shares or len(place) != 2:
            raise BadJoints(f"{name} must be two numbers from 0 to 1, across and down the picture")
        joints[name] = np.array(place, float) * size
    for part in PARTS.values():
        there = [joint for joint in part if joint in joints]
        if there and len(there) < len(part):
            if any(given.get(joint) is not None for joint in part):
                raise BadJoints(f"{', '.join(part)} belong together: give all of them")
            for joint in there:
                del joints[joint]
    return joints


def read_joints(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            given = json.load(f)
    except (ValueError, RecursionError) as exc:
        raise BadJoints(f"the joints are not valid JSON: {exc}") from exc
    given = given.get("joints", given) if isinstance(given, dict) else given
    if not isinstance(given, dict):
        raise BadJoints("the joints must be a JSON object with a place for each joint")
    return given


def read(path):
    """(picture as viewers show it, how solid each pixel is or None). Large photos come back smaller."""
    data, clear = np.fromfile(path, np.uint8), None
    stored = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if len(data) else None
    if stored is None:
        raise Unclear("the file is not a picture that can be read")
    if stored.shape[2:] == (4,) and stored.dtype in (np.uint8, np.uint16):
        most = np.iinfo(stored.dtype).max
        clear = stored[..., 3].astype(np.float32) / most
        # What cannot be seen may have any colour: it must not show up anywhere.
        picture = nearest(cv2.convertScaleAbs(stored[..., :3], alpha=255 / most), clear > 0)
        if (clear < .5).mean() < .01:                                   # a whole page, perhaps with round corners
            picture, clear = on_white(picture, clear), None
    else:
        picture = cv2.imdecode(data, cv2.IMREAD_COLOR)
    scale, size = within(picture.shape, LARGEST)
    if scale < 1:
        picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        clear = None if clear is None else cv2.resize(clear, size, interpolation=cv2.INTER_AREA)
    return picture, clear
