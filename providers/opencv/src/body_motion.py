"""Read how a person moves in a video, and turn it into poses for a drawn character.

The two models are BlazePose from Google's MediaPipe, as published by OpenCV: one finds a person, the other places 33 points
on the body and says where to look in the next frame.
"""
import math
import os
import sys
from contextlib import closing

import cv2
import numpy as np

import animate_drawing
import figure
import moves
import puppet
import surface

LONGEST = 60            # seconds
LARGE = 960             # long side of the frames that the person is looked for in
LEAST = .5              # certainty from which a body counts as found
SEEN = .5               # certainty from which a point on it does
NEAR = .6               # how much larger a hand gets when the whole arm points at the camera
STRETCH = 1.5           # how much longer a raised arm may get, so that a hand above the head is there on a big drawn head too
TURN = .09              # a drawing turns round in about four times these seconds
FLAT = 8                # up to this difference between light and dark, of 255, somebody is only a shadow
SHORT = .25             # the least length of a part that points at the camera
TOP = .1                # the model marks the top of a shoulder; the arm turns this share of the trunk below it
# The points that move a character. The numbers are BlazePose's, for the left and the right of the person.
POINTS = {"ear": (7, 8), "shoulder": (11, 12), "elbow": (13, 14), "wrist": (15, 16), "hand": (19, 20), "hip": (23, 24),
          "knee": (25, 26), "ankle": (27, 28)}
# The same 33 points for somebody in a mirror, and the 6 that only say where the body is.
SWAPPED = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, *(n + 1 if n % 2 else n - 1 for n in range(11, 33)), *range(33, 39)]


class Nobody(Exception):
    pass


class NoModel(Exception):
    pass


def _model(name):
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), name)
    if not os.path.isfile(path):
        raise NoModel("the models that read a body are not downloaded yet")
    # Read here instead of by OpenCV, which cannot open paths with letters outside the system's code page.
    return cv2.dnn.readNetFromONNX(np.fromfile(path, np.uint8))


def _spots():
    """The middle of each place in the picture where the first model looks for a person."""
    spots = []
    for step, count in ((8, 2), (16, 2), (32, 6)):
        side = 224 // step
        y, x = np.mgrid[0:side, 0:side]
        spots.append(np.repeat(np.stack([(x.ravel() + .5) / side, (y.ravel() + .5) / side], 1), count, 0))
    return np.concatenate(spots)


class Reader:
    """Finds the 33 points of one person in one picture after another."""

    def __init__(self):
        self.finder, self.reader, self.spots = _model("person.onnx"), _model("pose.onnx"), _spots()
        self.names = self.reader.getUnconnectedOutLayersNames()
        self.around = None                                              # where the body was: middle of the hips, and a point above it
        self.last = None
        self.faces = 0                                                  # how far the left shoulder is to the right of the other one

    def _find(self, picture):
        height, width = picture.shape[:2]
        side = max(height, width)
        square = cv2.copyMakeBorder(picture, (side - height) // 2, side - height - (side - height) // 2, (side - width) // 2,
                                    side - width - (side - width) // 2, cv2.BORDER_CONSTANT)
        self.finder.setInput(cv2.dnn.blobFromImage(square, 1 / 127.5, (224, 224), (127.5, 127.5, 127.5), swapRB=True))
        outputs = sorted(self.finder.forward(self.finder.getUnconnectedOutLayersNames()), key=lambda out: -out.shape[-1])
        boxes, sure = outputs[0][0], 1 / (1 + np.exp(-np.clip(outputs[1][0, :, 0], -50, 50)))
        good = np.flatnonzero(sure > LEAST)
        if not len(good):
            return None
        shift = np.array([(side - width) // 2, (side - height) // 2])
        hips = (boxes[good, 4:6] / 224 + self.spots[good]) * side - shift
        above = (boxes[good, 6:8] / 224 + self.spots[good]) * side - shift
        # Of several people, take the one that fills most of the picture.
        best = (np.linalg.norm(above - hips, axis=1) * sure[good]).argmax()
        return hips[best], above[best]

    def read(self, picture):
        """33 rows of x, y, z and certainty, or None."""
        for fresh in (self.around is None, True):
            if fresh:
                self.around, self.last = self._find(picture), None
                if self.around is None:
                    return None
            points = self._read(picture, *self.around)
            if points is not None:
                return points
            if fresh:
                break
        self.around = None
        return None

    def _read(self, picture, hips, above):
        radius = 1.25 * np.linalg.norm(above - hips)
        if radius < 8:
            return None
        up = (above - hips) / np.linalg.norm(above - hips)
        across = np.array([-up[1], up[0]])
        # The person stands upright in a square of 256 pixels.
        corners = np.float32([hips + radius * (up - across), hips + radius * (up + across), hips - radius * (up + across)])
        to_square = cv2.getAffineTransform(corners, np.float32([[0, 0], [256, 0], [0, 256]]))
        square = cv2.warpAffine(picture, to_square, (256, 256), flags=cv2.INTER_AREA if radius < 128 else cv2.INTER_LINEAR)
        (points, sure), (other, also) = self._look(square), self._look(cv2.flip(square, 1))
        if sure < LEAST:
            return None
        back = cv2.invertAffineTransform(to_square)
        def place(points):
            return np.column_stack([points[:, :2] @ back[:, :2].T + back[:, 2], points[:, 2] * radius / 128, points[:, 3]])
        points = place(points)
        def wide(points):
            return points[11, 0] - points[12, 0]
        self.faces = wide(points)
        if self.last is not None:
            points = same_sides(points, self.last)
        if also >= LEAST:                                               # two looks, one in a mirror, make smaller mistakes than one
            other = place(other[SWAPPED] * (-1, 1, 1, 1) + (256, 0, 0, 0))
            self.faces = (self.faces + wide(other)) / 2
            other = same_sides(other, points)
            points = points + (other - points) * other[:, 3:] / (points[:, 3:] + other[:, 3:] + 1e-6)
        self.last, self.around = points, (points[33, :2], points[34, :2])
        return points[:33]

    def _look(self, square):
        """(39 rows of x, y, z and certainty in this square, how sure it is that somebody is there)."""
        self.reader.setInput(cv2.cvtColor(square, cv2.COLOR_BGR2RGB)[None].astype(np.float32) / 255)
        outputs = self.reader.forward(self.names)
        points = next(out for out in outputs if out.size == 195).reshape(39, 5)
        sure = 1 / (1 + np.exp(-np.clip(points[:, 3:4], -50, 50)))
        return np.column_stack([points[:, :3], sure]), next(out for out in outputs if out.size == 1).item()


def same_sides(points, others):
    """These points, with left and right exchanged if they lie much closer to the others that way. From the outline alone a model
    can take a back for a front, and nobody turns round from one picture to the next."""
    swapped = points[SWAPPED[:len(points)]]
    sure = np.minimum(points[11:33, 3], others[11:33, 3])
    def away(these):
        return (np.linalg.norm(these[11:33, :2] - others[11:33, :2], axis=1) * sure).sum()
    return swapped if away(swapped) < .6 * away(points) else points


def settled(points, found, fps):
    """The points over time, without moments when left and right are mixed up. When the model changes its mind between a front and
    a back, it also puts both arms on the body for a moment. The moments around it replace that one."""
    points, reach = points.copy(), max(1, round(.1 * fps))
    wide = np.where(found, np.linalg.norm(points[:, 11, :2] - points[:, 12, :2], axis=1), 0)
    def most(start, end):
        return wide[max(0, start):end].max(initial=0)
    clear = found & np.array([wide[n] >= .6 * min(most(n - reach, n), most(n + 1, n + reach + 1)) for n in range(len(wide))])
    known = np.flatnonzero(clear)
    for before, after in zip(known, known[1:]):
        if after - before > 2 * reach:
            continue
        points[after] = same_sides(points[after], points[before])
        for n in range(before + 1, after):
            if found[n]:
                points[n, :, :3] = points[before, :, :3] + (points[after, :, :3] - points[before, :, :3]) * (n - before) / (after - before)
    return points


def inside(picture, points):
    """The difference between the light and the dark parts within a body. In a shadow it is 0, and front and back look the same."""
    chest, head = points[[11, 12, 24, 23], :2], points[[7, 8], :2].mean(0)
    mask, middle = np.zeros(picture.shape[:2], np.uint8), chest.mean(0)
    cv2.fillConvexPoly(mask, (middle + .7 * (chest - middle)).astype(np.int32), 1)
    cv2.circle(mask, head.astype(int).tolist(), max(2, round(.12 * np.linalg.norm(chest[:2].mean(0) - chest[2:].mean(0)))), 1, -1)
    shades = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)[mask > 0]
    return float(np.subtract(*np.percentile(shades, [90, 10]))) if len(shades) else 0.0


def watch(pictures):
    """(33 points for every picture, which pictures show somebody, how far the left shoulder is to the right of the other one).
    That is below 0 for who shows the back, and never for a shadow, which could be either."""
    reader, seen, found, faces, shades = Reader(), [], [], [], []
    for picture in pictures:
        points = reader.read(picture)
        if points is not None and cut_off(points, picture.shape[0]):
            points = np.where(np.arange(33)[:, None] < 23, points * (1, 1, 1, 0), points)
        found.append(points is not None)
        seen.append(np.zeros((33, 4)) if points is None else points)
        faces.append(0 if points is None else reader.faces)
        if points is not None:
            shades.append(inside(picture, points))
    if shades and np.median(shades) < FLAT:
        faces = np.abs(faces)
    return np.array(seen), np.array(found), np.array(faces)


def cut_off(points, height):
    """Whether the head is above the picture. The model then squeezes a body into what it sees, and only the legs are true."""
    head, chest, hips, feet = (points[part, :2].mean(0) for part in ([0, 7, 8], [11, 12], [23, 24], [27, 28]))
    upper = np.linalg.norm(head - chest) + np.linalg.norm(chest - hips)     # usually as long as a leg
    return points[:11, 1].min() < .25 * height and upper < .65 * np.linalg.norm(feet - hips)


def rolling(values, reach, what):
    """What this function makes of the moments around each moment."""
    return np.array([what(values[max(0, n - reach):n + reach + 1]) for n in range(len(values))])


def share_below(share):
    """The value below which this share of some values lies."""
    return lambda values: np.percentile(values, share)


def without(flags, longest):
    """Flags over time, where runs of True that are not longer than this are False."""
    flags = np.array(flags, bool)
    edges = np.flatnonzero(np.diff(np.r_[0, flags, 0]))
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start <= longest:
            flags[start:end] = False
    return flags


def switched(values, limit, fps):
    """Whether values over time are above 0. They have to pass this limit to switch, and to stay there for .2 seconds."""
    clear = np.flatnonzero(np.abs(values) > limit)
    if not len(clear):
        return np.zeros(len(values), bool)
    last = clear[np.maximum(np.searchsorted(clear, np.arange(len(values)), "right") - 1, 0)]
    states = without(values[last] > 0, .2 * fps)
    return ~without(~states, .2 * fps)


def turned(wide, fps, seconds=.06):
    """How much somebody shows the back at every moment, from 0 to 1. `wide` is how far the left shoulder or hip is to the right
    of the other one. Turning round takes about four times these seconds."""
    wide = steady(wide, fps, .05)
    always = np.full(len(wide), wide.sum() < 0)
    backs = switched(-wide, .15, fps) if (np.abs(wide) > .15).any() else always
    return steady(backs.astype(float), fps, seconds)


def steady(values, fps, seconds, sure=None):
    """Values over time without jitter. Moments when a point is not sure lean on the moments around them."""
    spread, count = max(.3, seconds * fps), len(values)
    reach = max(1, math.ceil(3 * spread))
    window = np.exp(-.5 * (np.arange(-reach, reach + 1) / spread) ** 2)
    flat, weight = values.reshape(count, -1), (np.ones(count) if sure is None else np.maximum(sure, 0)) + 1e-6
    # A point that jumps away for a frame or two is a mistake: replace it by the middle of its neighbours.
    around = np.stack([flat[np.clip(np.arange(count) + n, 0, count - 1)] for n in range(-2, 3)])
    middle = np.median(around, 0)
    usual = np.median(np.abs(np.diff(flat, axis=0)), 0) if count > 1 else 1
    flat = np.where(np.abs(flat - middle) > 6 * usual + 1e-6, middle, flat)
    def spread_out(column):
        return np.convolve(column, window)[reach:reach + count]
    result = np.stack([spread_out(column * weight) for column in flat.T], 1) / spread_out(weight)[:, None]
    return result.reshape(values.shape)


def placed(points, sure, fps):
    """Where a point is over time. While it is hidden the model guesses, and then it moves more calmly."""
    hidden = 1 - puppet.smooth(steady(sure, fps, .05) / SEEN)
    now, calm = (steady(points, fps, seconds, sure ** 2) for seconds in (.035, .25))
    return now + (calm - now) * hidden[:, None]


def ground(lowest, reach):
    """Where the floor is under the feet. Before and after a jump the feet are on it. Who only walks away from the camera, whose
    feet rise in the picture as well, does not come back down."""
    before = [lowest[max(0, n - reach):n + 1].max() for n in range(len(lowest))]
    after = [lowest[n:n + reach + 1].max() for n in range(len(lowest))]
    return np.minimum(before, after)


def nearness(lengths, fps):
    """How large the person is in the picture at every moment, 1 when close. A part that points at the camera looks short, so
    the part that looks longest counts."""
    shares = np.max([length / max(np.percentile(length, 90), 1e-6) for length in lengths], 0)
    shares = steady(rolling(shares, round(.3 * fps), share_below(50)), fps, .15)
    return np.clip(shares / np.percentile(shares, 90), .4, 1.3)


def not_faster(angles, most):
    """Angles that turn at most so many degrees from one moment to the next, without coming too late."""
    def follow(angles, most):
        result = angles.copy()
        for n in range(1, len(result)):
            result[n] = result[n - 1] + np.clip(angles[n] - result[n - 1], -most[n], most[n])
        return result

    return (follow(angles, most) + follow(angles[::-1], most[::-1])[::-1]) / 2


def gap(a, b):
    """How far two points are apart at every moment."""
    return np.linalg.norm(b - a, axis=-1)


class Body:
    """Where the parts of a person are at every moment. `at`, `depth` and `trust` have a pair for each part: first the one at the
    left of the picture. Who faces the camera has the left arm at the right, and who turns round slowly has it at the left."""

    def __init__(self, points, found, fps, mirror, faces=None):
        if found.mean() < .2 or found.sum() < 3:
            raise Nobody
        # Who is seen for a moment between gaps was not read well.
        sound = without(found, .25 * fps) & (rolling(found, round(.5 * fps), np.mean) >= .6)
        found = sound if sound.sum() >= 3 else found
        faces = points[:, 11, 0] - points[:, 12, 0] if faces is None else faces
        points, known = settled(points, found, fps), np.flatnonzero(found)
        sure = points[..., 3] * found[:, None]

        def between(values):                                # for moments without a person
            return np.interp(np.arange(len(values)), known, values[known])
        points[..., :3] = np.apply_along_axis(between, 0, points[..., :3])
        scale = max(np.percentile(gap(points[found, 11, :2], points[found, 23, :2]), 80), 1e-6)
        # Without the head or for a long time without the person, the body stands as drawn.
        blind = rolling(found & (sure[:, 11:13].max(1) == 0), round(.4 * fps), np.mean) > .5
        blind = ~without(~(blind | without(~found, .5 * fps)), .25 * fps)
        self.fps, self.sure, self.upper = fps, sure, steady((~blind).astype(float), fps, .1)
        self.faces = np.where(blind, np.abs(between(faces)), between(faces)) / scale

        clear = found & ~blind if (found & ~blind).any() else found
        self._sides(points, scale, clear, -1 if mirror else 1)
        self._measure()

    def _sides(self, points, scale, clear, order):
        """Put what is at the left of the picture first. `order` is -1 when the picture is seen in a mirror."""
        backs = [turned((points[:, a, 0] - points[:, b, 0]) / scale, self.fps) for a, b in (POINTS["shoulder"], POINTS["hip"])]
        core = points[:, [11, 12, 23, 24], 2].mean(1)
        self.at, self.depth, self.trust = {}, {}, {}
        for name, (a, b) in POINTS.items():
            back = backs[name in ("hip", "knee", "ankle")]
            def sides(left, right, back=back):
                return [right + (left - right) * back, left + (right - left) * back][::order]
            places = sides(*(placed(points[:, n, :2], self.sure[:, n], self.fps).T for n in (a, b)))
            self.at[name] = [place.T * (order, 1) for place in places]
            self.depth[name] = sides(*((points[:, n, 2] - core) / scale for n in (a, b)))
            self.trust[name] = [np.percentile(sure[clear], 90) for sure in sides(self.sure[:, a], self.sure[:, b])]

    def _measure(self):
        """The trunk and the lengths of arms and legs. What points at the camera looks short, so the longest moments count."""
        at = self.at
        self.hips, self.chest = (sum(at[name]) / 2 for name in ("hip", "shoulder"))
        trunk = gap(self.hips, self.chest)
        legs = np.maximum(*(gap(at["hip"][n], at["knee"][n]) + gap(at["knee"][n], at["ankle"][n]) for n in (0, 1)))
        near = nearness([trunk, gap(*at["shoulder"]), legs], self.fps)
        self.torso = np.percentile(trunk / near, 80) * near
        self.down = (self.hips - self.chest) / np.maximum(trunk, 1e-6)[:, None]
        at["shoulder"] = [point + TOP * self.torso[:, None] * self.down for point in at["shoulder"]]
        self.lean = self.upper * np.degrees(np.arctan2(*(self.chest - self.hips).T * np.array([[1], [-1]])))
        # A leg is as long as it gets in this video, or as its two halves together if it never gets straight.
        longest = np.maximum(*(gap(at["hip"][n], at["ankle"][n]) for n in (0, 1)))
        self.leg = near * max(np.percentile(longest / near, 92), .9 * np.percentile(legs / near, 92))
        # Both arms are equally long, also when one of them points at the camera all the time.
        self.palms = [(at["wrist"][n] + at["hand"][n]) / 2 for n in (0, 1)]
        self.arms = [[at["elbow"][n] - at["shoulder"][n], self.palms[n] - at["elbow"][n]] for n in (0, 1)]
        self.seen = [n for n in (0, 1) if min(self.trust[name][n] for name in ("shoulder", "elbow", "wrist")) >= .3]
        self.long = [max([np.percentile(np.linalg.norm(self.arms[n][half], axis=1) / near, 90) for n in self.seen], default=1) * near
                     for half in (0, 1)]


def trunk_of(body):
    """How a person turns round, leans, and tilts the head and the hips."""
    # Like paper, the drawing gets narrow when the person turns round, and then shows its other side.
    turn = 1 - 2 * turned(body.faces, body.fps, TURN)
    def slope(vector, more):
        return np.degrees(np.arctan2(vector[:, 1], np.abs(vector[:, 0]) + more))
    ears = body.at["ear"][1] - body.at["ear"][0]
    sure = np.linalg.norm(ears, axis=1) * np.maximum(body.sure[:, POINTS["ear"]], 0).min(1)
    head = np.clip(body.upper * steady(slope(ears, 1e-6), body.fps, .08, sure) - .4 * body.lean, -40, 40)
    hips = np.clip(.6 * slope(body.at["hip"][1] - body.at["hip"][0], .3 * body.torso), -15, 15)
    return {"turn": np.where(turn < 0, -1, 1) * np.maximum(np.abs(turn), .06),
            "lean": np.clip(body.lean, -100, 100),
            "head": head if min(body.trust["ear"]) > SEEN else 0 * head,
            "hips": hips + np.sign(body.lean) * np.clip(np.abs(body.lean) - 30, 0, 60)}        # who lies down takes the hips along


def arm_of(body, actor, n, side):
    """Where an arm points, how long its halves look, and how much larger its hand gets."""
    rest, fps, outward = actor.body.rest, body.fps, -1 if side == "left" else 1
    joints = [rest[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "hand")]
    angles, reach, closer = [], [], 0
    for half, (start, end) in enumerate((("shoulder", "elbow"), ("elbow", "wrist"))):
        vector = body.arms[n][half]
        share = np.linalg.norm(vector, axis=1) / np.maximum(body.long[half], 1e-6)
        # What looks short comes towards the camera or goes away from it.
        ahead = steady(body.depth[start][n] - body.depth[end][n], fps, .06, body.sure[:, POINTS[end]].max(1))
        closer = closer + np.sqrt(np.clip(1 - share ** 2, 0, 1)) * np.clip(ahead / .3, -1, 1) / 2
        # An arm that points at the camera is short in the picture and has no clear angle: lean on the moments around it.
        vector = vector + (steady(vector, fps, .03, .05 + share ** 2) - vector) * puppet.smooth((.8 - share) / .4)[:, None]
        angle = np.degrees(np.unwrap(np.arctan2(outward * vector[:, 0], vector[:, 1])))
        angle = not_faster(angle, (30 + 95 * share ** 2) * 30 / fps)
        angle = angle - 360 * round((np.median(angle) - 60) / 360)
        to_drawn = (actor.drawn[f"{side}_arm"][half] - angle + 180) % 360 - 180
        angles.append(angle + to_drawn * (1 - body.upper))
        # Thick paper cannot be squeezed as far as a thin line.
        least = np.clip(actor.body.thick[f"{side}_elbow"] / gap(joints[half], joints[half + 1]), SHORT, .6)
        reach.append(np.clip(share, least, 1.1))
    if actor.body.has("head") and min(body.trust["ear"]) > SEEN:
        reach = reach * longer(body, n, joints, rest["head"], outward, angles, reach)
    return {f"{side}_near": 1 + NEAR * steady(np.maximum(closer, 0), fps, .05) * body.upper,
            f"{side}_arm": np.transpose(angles), f"{side}_reach": np.transpose(reach)}


def longer(body, n, joints, head, outward, angles, reach):
    """How much longer a raised arm has to get, so that a hand beside or above the head is there on a big drawn head too."""
    def up(point):
        return -((point - body.at["shoulder"][n]) * body.down).sum(1)
    high = np.clip(up(body.palms[n]) / np.maximum(up(sum(body.at["ear"]) / 2), .25 * body.torso), 0, 2.2)     # 1 beside the ears
    def pointing(degrees, side=1):
        return np.stack([side * np.sin(np.radians(degrees)), np.cos(np.radians(degrees))], 1)
    axis = pointing(body.lean) * (1, -1)
    drawn = sum(gap(joints[half], joints[half + 1]) * reach[half] * (pointing(angles[half], outward) * axis).sum(1) for half in (0, 1))
    wanted = high * (joints[0] - head)[1]
    share = np.clip(wanted / np.maximum(drawn, 1e-6), 1, STRETCH)
    return steady(1 + (share - 1) * puppet.smooth(high / .8) * body.upper, body.fps, .06)


def orders(body):
    """The layers of the drawing from back to front at every moment."""
    def calm(name):
        return [steady(depth, body.fps, .06) for depth in body.depth[name]]
    knees, feet = calm("knee"), calm("ankle")
    right_behind = switched((knees[1] + feet[1]) / 2 - (knees[0] + feet[0]) / 2, .25, body.fps)
    # Who shows the back holds the arms and knees behind the body, as seen from here, and not in front of it.
    backs = turned(body.faces, body.fps) > .5
    hidden = [switched(hand - .25, .25, body.fps) & backs for hand in calm("wrist")]
    result = []
    for n in range(len(backs)):
        legs = ("right leg", "left leg") if right_behind[n] else ("left leg", "right leg")
        behind = [name for name, arm in zip(("left arm", "right arm"), hidden) if arm[n]]
        result.append((*behind, *legs, "body", *(name for name in ("left arm", "right arm") if name not in behind)))
    return result


def to_poses(points, found, fps, actor, mirror, faces=None):
    """(poses for a character, notes about what could not be read)."""
    body, notes = Body(points, found, fps, mirror, faces), []
    across, height = body.hips[:, 0] - np.median(body.hips[:, 0]), body.hips[:, 1]
    channels = {"order": orders(body), **trunk_of(body)}
    for n, side in enumerate(("left", "right")):
        if side in actor.arms and n in body.seen:
            channels |= arm_of(body, actor, n, side)
        elif side in actor.arms:
            notes.append(f"the arm on the {side} of the picture was hidden, so it stays as drawn")
    walks = actor.legs and min(body.trust["ankle"]) >= .3
    if walks:
        # Knees and feet go where they are in the picture. A thigh that points at the camera is short there, and so it is here.
        for n, side in enumerate(("left", "right")):
            if side in actor.legs:
                ways = [(body.at[joint][n] - body.at["hip"][n]) / body.leg[:, None] for joint in ("knee", "ankle")]
                channels[f"{side}_leg"] = np.stack(ways, 1)
        # The lowest part is on the floor, unless somebody jumps. That is a foot, or in a breakdance a hip or a hand.
        lowest = np.max([*(point[:, 1] for name in ("ankle", "knee", "hip") for point in body.at[name]),
                         *(point[:, 1] - .12 * body.leg for point in body.at["wrist"])], 0)
        floor = steady(ground(lowest, round(.7 * fps)), fps, .1)
        channels |= {"side": across / body.leg, "air": body.upper * np.maximum(0, (floor - lowest) / body.leg - .05)}
    else:
        if actor.legs:
            notes.append("the feet were not in the video, so the legs stay as drawn")
        leg = 2.2 * body.torso
        sink = (height - rolling(height, round(1.5 * fps), share_below(30))) / leg
        channels |= {"side": np.clip(across / leg, -1.5, 1.5), "air": np.maximum(0, -sink - .05), "dip": np.clip(sink, 0, .5)}
    poses = [{**moves.REST, **actor.drawn, **dict(zip(channels, moment))} for moment in zip(*channels.values())]
    if walks:
        for pose in poses:
            pose["dip"] = -actor.lowest(pose)
    return poses, notes


def part_of(clip, start, end):
    """(which frames to use, one of so many is kept, frames a second). A clip with more than 30 a second gives every second one."""
    if not 0 <= start < (end or math.inf):
        raise ValueError("'start' must come before 'end'")
    step = max(1, round(clip.fps / 30))
    first = round(start * clip.fps)
    last = round((min(end, start + LONGEST) if end else start + LONGEST) * clip.fps)
    return range(first, last, step), clip.fps / step


def pictures_of(clip, use, size):
    """The frames that are used, at this size."""
    with closing(iter(clip)) as frames:
        for number, frame in enumerate(frames):
            if number >= use.stop:
                break
            if number in use:
                yield cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def copy(path, settings, out_dir, dance, joints=None):
    """Make a drawn character do what the person in a video does."""
    background, transparent = animate_drawing.background_of(settings)
    if transparent and settings.get("beside"):
        raise animate_drawing.BadSetting("the person beside the character has a background, so it cannot be transparent")
    character = animate_drawing.read_character(path, joints)
    actor = moves.Actor(puppet.Puppet(character), clear=False)
    clip = surface.Clip(dance)
    use, fps = part_of(clip, float(settings.get("start", 0)), float(settings.get("end", 0)))
    wide, high = clip.display_width, clip.size[1]
    points, found, faces = watch(pictures_of(clip, use, figure.within((high, wide), LARGE)[1]))
    if not len(found):
        raise ValueError(f"the video ends before {settings.get('start', 0):g} seconds")
    poses, notes = to_poses(points, found, fps, actor, bool(settings.get("mirror", False)), faces)
    if found.mean() < .9:
        notes.append(f"nobody could be seen for {round(100 * (1 - found.mean()))}% of the time, so the moves in between were guessed")

    shape = settings.get("shape", "video")
    share = wide / high if shape == "video" else animate_drawing.SHAPES[shape]
    film = animate_drawing.Film(character, actor, poses, share, int(settings.get("size", 1080)), background, transparent)
    pictures, size = film, film.size
    if settings.get("beside"):
        person = 2 * round(size[1] * wide / high / 2), size[1]
        pictures = (np.hstack(pair) for pair in zip(pictures_of(clip, use, person), film))
        size = person[0] + size[0], size[1]
    sound = ("-ss", f"{use.start / clip.fps:.6f}", "-i", dance)
    video = animate_drawing.save(pictures, size, len(film), fps, transparent, out_dir, sound)
    if notes := animate_drawing.missing(character) + notes:
        video["props"]["warnings"] = notes
    return {"video": video, "joints": animate_drawing.write_joints(character, out_dir)}
