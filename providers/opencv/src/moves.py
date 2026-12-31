"""Ready-made moves for a drawn character, and the way from a pose to its bones.

A pose is a few plain numbers, so a new move is a few lines:

  left_arm, right_arm    where the upper and the lower arm point: 0 down, 90 out to the side, 180 up, below 0 across the body
  left_reach, ..._reach  how long the upper and the lower arm look, below 1 when they point at the viewer
  left_near, right_near  how much larger the hand looks because it is close to the viewer, 1 for as drawn
  left_foot, right_foot  how far a foot is from where it was drawn, outward and up, as a share of the leg
  left_leg, right_leg    instead of the foot: how far the knee and the foot are from the hip, to the right and down, as shares of
                         the leg. This is for poses of a real person, whose knees may point anywhere
  side, dip              how far the hips move to the right and down, as a share of the leg
  hips, lean, head       degrees that the hips, the chest and the head tilt to the right
  air                    how far the whole character is above the floor, as a share of the leg
  stretch                how much taller it gets, below 0 for shorter
  turn                   which way it faces: 1 to the viewer, 0 to the side and as narrow as paper, -1 away from the viewer. The other
                         numbers always say what the viewer sees, so the left arm is the one at the left of the picture
"""
import math
import re

import numpy as np

import puppet

REST = {"left_arm": None, "right_arm": None, "left_reach": (1, 1), "right_reach": (1, 1), "left_near": 1, "right_near": 1,
        "left_foot": (0, 0), "right_foot": (0, 0), "side": 0, "dip": 0, "hips": 0, "lean": 0, "head": 0, "air": 0, "stretch": 0, "turn": 1}
LATE = {"head": .1, "lean": .04, "left_arm": (0, .09), "right_arm": (0, .09)}       # beats that a part drags behind the hips


def opposite(name):
    """The name of the same part on the other side."""
    return re.sub("^(left|right)", lambda side: "right" if side[0] == "left" else "left", name)


def mirror(pose):
    """The same pose to the other side."""
    turned = {}
    for name, value in pose.items():
        if name.endswith("_leg"):
            turned[opposite(name)] = [(-across, down) for across, down in value]
        elif opposite(name) != name:
            turned[opposite(name)] = value
        elif name == "order":
            turned[name] = [opposite(part) for part in value]
        else:
            turned[name] = -value if name in ("side", "hips", "lean", "head") else value
    return turned


def both(*poses):
    """Poses followed by the same poses to the other side."""
    return [*poses, *(mirror(pose) for pose in poses)]


# name: (beats per pose, poses, how deep the knees give way on every beat)
MOVES = {
    "idle": (1, both({"side": .02, "lean": 1.5, "head": 3, "stretch": .012}, {"side": .0, "stretch": -.012}), 0),
    "wave": (.5, [{"right_arm": (125, 190), "lean": -4, "head": -5, "side": -.03},
                  {"right_arm": (130, 125), "lean": -3, "head": 4, "side": -.03}], .05),
    "cheer": (.5, [{"left_arm": (70, 120), "right_arm": (70, 120), "dip": .22, "stretch": -.05},
                   {"left_arm": (145, 165), "right_arm": (145, 165), "air": .32, "stretch": .06,
                    "left_foot": (.04, 0), "right_foot": (.04, 0)}], 0),
    "jump": (.5, [{"left_arm": (20, 5), "right_arm": (20, 5), "dip": .34, "stretch": -.09},
                  {"left_arm": (120, 140), "right_arm": (120, 140), "air": .6, "stretch": .09,
                   "left_foot": (.08, .1), "right_foot": (.08, .1)},
                  {"left_arm": (95, 80), "right_arm": (95, 80), "dip": .3, "stretch": -.08},
                  {"left_arm": (40, 35), "right_arm": (40, 35), "dip": .04}], 0),
    "jacks": (1, [{"left_arm": (25, 20), "right_arm": (25, 20), "dip": .06},
                  {"left_arm": (140, 160), "right_arm": (140, 160), "left_foot": (.3, 0), "right_foot": (.3, 0), "dip": .1}], 0),
    "march": (1, both({"left_foot": (.0, .34), "right_arm": (50, 100), "left_arm": (20, 5), "side": .06, "lean": 3, "head": -2}), .04),
    "groove": (1, both({"side": .16, "hips": 5, "lean": -7, "head": 8, "left_arm": (55, 125), "right_arm": (40, 95)},
                       {"side": .10, "hips": 3, "lean": -3, "head": -2, "left_arm": (45, 85), "right_arm": (50, 130)}), .10),
    "disco": (1, [{"right_arm": (142, 146), "left_arm": (38, -28), "side": -.12, "hips": -5, "lean": 8, "head": 8},
                  {"right_arm": (30, -48), "left_arm": (52, -20), "side": .10, "hips": 5, "lean": -5, "head": -6}], .09),
    "floss": (.5, both({"left_arm": (52, 48), "right_arm": (-30, -42), "side": .15, "hips": 7, "lean": -4, "head": 3},
                       {"left_arm": (52, 48), "right_arm": (-30, -42), "side": -.15, "hips": -7, "lean": 4, "head": -3}), .03),
    "robot": (1, both({"left_arm": (90, 178), "right_arm": (90, 5), "head": 10},
                      {"left_arm": (90, 90), "right_arm": (90, 5), "lean": 6, "head": -10, "dip": .08}), 0),
    "flap": (.5, [{"left_arm": (95, -5), "right_arm": (95, -5), "dip": .16, "stretch": -.03},
                  {"left_arm": (35, -30), "right_arm": (35, -30), "dip": .02, "stretch": .02}], 0),
}
SWING = 95              # degrees that a thick arm can turn at the shoulder. A thin one can turn twice as far
PULL = .75              # share of a beat that a slow move takes to reach its next pose, so that it lands on the beat


def pose_at(name, beat, drawn):
    """The pose of a move at a moment, in beats. `drawn` holds the angles of the arms as they were drawn."""
    step, poses, bounce = MOVES[name]
    pull = {"robot": .22}.get(name, 1 if step < 1 else PULL)
    filled = [{**REST, **drawn, **pose} for pose in poses]

    def value(channel, late, pick=None):
        at = (beat - late) / step
        number = math.floor(at)
        share = float(puppet.smooth((at - number - 1 + pull) / pull))
        a, b = (filled[n % len(poses)][channel] for n in (number, number + 1))
        if pick is not None:
            a, b = a[pick], b[pick]
        return a + (b - a) * share

    pose = {}
    for channel, usual in {**REST, **drawn}.items():
        late = LATE.get(channel, 0)
        if isinstance(usual, tuple):
            late = late if isinstance(late, tuple) else (late, late)
            pose[channel] = tuple(value(channel, late[n], n) for n in (0, 1))
        else:
            pose[channel] = value(channel, late)
    pose["dip"] += bounce * (.5 + .5 * math.cos(2 * math.pi * beat))
    return pose


def beats_of(name):
    """After how many beats a move starts over."""
    return MOVES[name][0] * len(MOVES[name][1])


def bone_move(a, b, new_a, new_b):
    """The move that lays the bone from a to b on its new place: it turns, and gets longer or shorter but not thicker."""
    old, new = b - a, new_b - new_a
    size, long = np.linalg.norm(old), np.linalg.norm(new)
    if size < 1e-6 or long < 1e-6:
        return puppet.carry(np.eye(2), a, new_a)
    u, v = old / size, new / long
    matrix = long / size * np.outer(v, u) + np.outer((-v[1], v[0]), (-u[1], u[0]))
    return puppet.carry(matrix, a, new_a)


def pointing(angle, outward):
    return np.array([outward * math.sin(math.radians(angle)), math.cos(math.radians(angle))])


def angle_of(vector, outward):
    """The other way round, from -90 to 270 degrees."""
    return (math.degrees(math.atan2(outward * vector[0], vector[1])) + 90) % 360 - 90


class Actor:
    """Turns poses into bones for one puppet."""

    def __init__(self, body, clear=True):
        """`clear` keeps raised arms beside the head. Somebody else's moves may well go across the face."""
        self.body, self.clear, rest = body, clear, body.rest
        self.arms = [side for side in ("left", "right") if body.has(f"{side} arm")]
        self.legs = [side for side in ("left", "right") if body.has(f"{side} leg")]
        self.leg = np.mean([np.linalg.norm(rest[f"{s}_foot"] - rest[f"{s}_hip"]) for s in self.legs]) if self.legs else .3 * body.tall
        self.drawn = {}
        for side in ("left", "right"):
            angles = (15.0, 15.0)
            if side in self.arms:
                outward = -1 if side == "left" else 1
                points = [rest[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "hand")]
                angles = tuple(angle_of(b - a, outward) for a, b in zip(points, points[1:]))
            self.drawn[f"{side}_arm"] = angles

    def _beside_head(self, start, angle, outward, thick, chest):
        """The angle, or the highest one at which an arm from this point still passes beside the head."""
        if not self.clear or "head" not in self.body.rest:
            return angle
        middle = puppet.along(chest, self.body.rest["head"])
        away = np.linalg.norm(middle - start)
        size = self.body.thick["head"] + thick
        if away <= size:
            return angle
        limit = angle_of(middle - start, outward) - math.degrees(math.asin(size / away))
        return min(angle, max(limit, 60))

    def bones(self, pose):
        rest, body, moves = self.body.rest, self.body, {}
        dip, stretch = pose["dip"], pose["stretch"]
        if not self.legs:                                               # without knees the body itself gives way
            dip, stretch = 0, stretch - .3 * dip
        hips = rest["hips"] + np.array([pose["side"], dip]) * self.leg
        pelvis = moves["pelvis"] = puppet.carry(puppet.turn(pose["hips"]), rest["hips"], hips)
        middle = (rest["hips"] + rest["chest"]) / 2
        chest = moves["chest"] = puppet.carry(puppet.turn(pose["lean"]), middle, puppet.along(pelvis, middle))
        if body.has("head"):
            moves["head"] = puppet.carry(puppet.turn(pose["head"] + .4 * pose["lean"]), rest["neck"], puppet.along(chest, rest["neck"]))
        for side in self.arms:
            moves |= self._arm(side, pose, chest)
        for side in self.legs:
            moves |= self._leg(side, pose, pelvis)
        return moves, hips[0], 1 + stretch, pose["air"] * self.leg

    def _arm(self, side, pose, chest):
        """The moves of an arm that hangs on a moved chest."""
        outward = -1 if side == "left" else 1
        shoulder, elbow, hand = (self.body.rest[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "hand"))
        thick, (upper, lower), drawn = self.body.thick[f"{side}_elbow"], pose[f"{side}_arm"], self.drawn[f"{side}_arm"][0]
        start, longer = puppet.along(chest, shoulder), pose[f"{side}_reach"]
        if self.clear:
            # Paper creases when an arm swings right round. The lower arm makes up for it.
            swing = SWING * (2 - min(1, 4 * thick / np.linalg.norm(elbow - shoulder)))
            far = abs(upper - drawn) / swing
            upper = drawn + math.copysign(swing * (far if far < .6 else .6 + .4 * math.tanh((far - .6) / .4)), upper - drawn)
        upper = self._beside_head(start, upper, outward, thick, chest)
        bent = start + pointing(upper, outward) * np.linalg.norm(elbow - shoulder) * longer[0]
        lower = self._beside_head(bent, lower, outward, thick, chest)
        end = bent + pointing(lower, outward) * np.linalg.norm(hand - elbow) * longer[1]
        return {f"{side} upper arm": bone_move(shoulder, elbow, start, bent), f"{side} lower arm": bone_move(elbow, hand, bent, end)}

    def _leg(self, side, pose, pelvis):
        """The moves of a leg that hangs on a moved pelvis."""
        outward = -1 if side == "left" else 1
        hip, knee, foot = (self.body.rest[f"{side}_{joint}"] for joint in ("hip", "knee", "foot"))
        start, level = puppet.along(pelvis, hip), 0
        if f"{side}_leg" in pose:
            bent, end = (start + np.array(way) * self.leg for way in pose[f"{side}_leg"])
            # A foot stands flat until the shin lies down.
            level = (angle_of(end - bent, -1) - angle_of(foot - knee, -1) + 180) % 360 - 180
            level *= puppet.smooth((abs(level) - 35) / 40)
        else:
            out, up = pose[f"{side}_foot"]
            end = foot + np.array([outward * out, -up]) * self.leg
            bent = self._knee(hip, knee, foot, start, end, outward)
        return {f"{side} thigh": bone_move(hip, knee, start, bent), f"{side} shin": bone_move(knee, foot, bent, end),
                f"{side} foot": puppet.carry(puppet.turn(level), foot, end)}

    def lowest(self, pose):
        """How far the lowest part of a pose is below the floor that the character was drawn on, as a share of the leg."""
        moves, rest, thick = self.bones(pose)[0], self.body.rest, self.body.thick
        level = [puppet.along(moves["pelvis"], rest["hips"])[1] + thick["hips"] - self.body.floor]
        for side in self.legs:
            level.append(puppet.along(moves[f"{side} foot"], rest[f"{side}_foot"])[1] - rest[f"{side}_foot"][1])
            level.append(puppet.along(moves[f"{side} thigh"], rest[f"{side}_knee"])[1] + thick[f"{side}_knee"] - self.body.floor)
        for side in self.arms:
            level.append(puppet.along(moves[f"{side} lower arm"], rest[f"{side}_hand"])[1] + thick[f"{side}_hand"] - self.body.floor)
        return max(level) / self.leg

    @staticmethod
    def _knee(hip, knee, foot, start, end, outward):
        """Where the knee goes when the hip and the foot are given. It bends the way it was drawn, or outward."""
        thigh, shin, straight = np.linalg.norm(knee - hip), np.linalg.norm(foot - knee), np.linalg.norm(foot - hip)
        def across(way):
            return np.array([-way[1], way[0]]) / max(np.linalg.norm(way), 1e-6)
        drawn = (knee - hip) @ across(foot - hip)
        to_side = np.sign(drawn) if abs(drawn) > .1 * straight else -outward

        def bent(start, end):
            way = end - start
            far = max(np.linalg.norm(way), 1e-6)
            # Paper legs may also get a little shorter. That looks better than knees far out to the sides.
            size = max(.88, 1 - .4 * max(0.0, 1 - far / straight))
            upper, lower = thigh * size, shin * size
            if far >= upper + lower:
                return start + way * upper / (upper + lower)
            share = np.clip((upper ** 2 - lower ** 2 + far ** 2) / (2 * far), -upper, upper)
            return start + way / far * share + across(way) * to_side * math.sqrt(max(0.0, upper ** 2 - share ** 2))

        # A leg that stands as it was drawn is exactly the drawn one, even if its knee is a little to the other side.
        same = max(0.0, 1 - abs(np.linalg.norm(end - start) / straight - 1) / .15)
        def axes(way):
            return np.array([way / max(np.linalg.norm(way), 1e-6), across(way)])
        return bent(start, end) + same * axes(end - start).T @ axes(foot - hip) @ (knee - bent(hip, foot))

    def corners(self, pose):
        """The bent character, standing on its floor or in the air. It turns round like a paper puppet: it gets narrow and then
        wide again the other way round."""
        turn, place = pose["turn"], self.body.rest["hips"][0] + pose["side"] * self.leg
        if turn < 0:
            pose = mirror(pose)
        moves, middle, tall, air = self.bones(pose)
        at = self.body.bend(moves)
        for side in self.arms:
            if pose[f"{side}_near"] != 1:
                elbow, hand = (self.body.rest[f"{side}_{joint}"] for joint in ("elbow", "hand"))
                self.body.grow(at, moves, f"{side} lower arm", elbow, hand, pose[f"{side}_near"])
        return np.stack([place + turn * (at[:, 0] - middle) / tall, self.body.floor + (at[:, 1] - self.body.floor) * tall - air], 1)
