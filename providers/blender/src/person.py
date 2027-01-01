"""Finds the parts of a person in a skeleton, whatever program made it and however its bones are called.

Names tell most of it. Where they do not, the shape of the skeleton does: two legs go down, two arms go out, a head is on top."""
import re

import numpy as np

SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "little")
# The first word that a name contains decides. Bones that only help others, or show where one ends, are none of the parts.
HELPERS = {"twist", "roll", "ik", "fk", "pole", "target", "ctrl", "control", "helper", "end", "nub", "tip", "sec", "share", "socket",
           "attach", "weapon", "prop", "site"}
WORDS = (("thumb", "thumb"), ("index", "index"), ("middle", "middle"), ("mid", "middle"), ("ring", "ring"), ("pinky", "little"), ("pinkie", "little"),
         ("little", "little"), ("finger", "finger"), ("toe", "toes"), ("ball", "toes"), ("foot", "foot"), ("ankle", "foot"),
         ("shin", "shin"), ("calf", "shin"), ("lowerleg", "shin"), ("lowleg", "shin"), ("knee", "shin"),
         ("thigh", "thigh"), ("upleg", "thigh"), ("upperleg", "thigh"),
         ("forearm", "forearm"), ("lowerarm", "forearm"), ("lowarm", "forearm"), ("elbow", "forearm"),
         ("upperarm", "upper arm"), ("uparm", "upper arm"), ("shldr", "upper arm"), ("hand", "hand"), ("wrist", "hand"),
         ("collar", "collar"), ("clavicle", "collar"), ("head", "head"), ("neck", "neck"))
PALM = re.compile(r"(?i:carpal|palm)|In[ _]?Hand|(?<![A-Za-z])in[ _]?hand")       # a bone inside the palm, before the first joint of a finger
CERTAIN = ("shin", "thigh", "forearm", "upper arm")         # a bone of these that is cut in two keeps its name


class Unclear(ValueError):
    """This skeleton is not that of a person, or a part of it cannot be told."""


class Person:
    """The bones of one person by number. Lists begin next to the hips and end at the far end; missing parts are None or empty."""

    def __init__(self):
        self.hips, self.spine, self.neck, self.head = None, [], [], None        # the last bone of the spine carries the arms
        self.legs, self.arms = {}, {}       # for each side: thigh, shin, foot, toes and collars, upper arm, forearm, hand, fingers

    def limbs(self):
        return [*((side, "leg", self.legs[side]) for side in SIDES), *((side, "arm", self.arms[side]) for side in SIDES)]


class Tree:
    """Bones with their names, the number of the bone that holds each (or -1), and where they are. Only `bones` can be parts;
    the others show where the last ones end."""

    def __init__(self, names, holders, points, bones=None):
        self.names, self.holders, self.points = names, list(holders), np.asarray(points, float)
        self.bones = set(range(len(names)) if bones is None else bones)
        self.below = [[] for _ in names]
        for number, holder in enumerate(self.holders):
            if holder >= 0:
                self.below[holder].append(number)
        self.said = [_words(name) for name in names]

    def up(self, number):
        """This bone and those that hold it, up to the first."""
        way = []
        while number >= 0:
            way.append(number)
            number = self.holders[number]
        return way

    def under(self, number):
        """This bone and all that hang on it, the nearest first."""
        found = [number]
        for one in found:
            found += self.below[one]
        return found

    def shared(self, numbers):
        """The last bone that holds all of these."""
        ways = [self.up(number)[::-1] for number in numbers]
        last = -1
        for step in zip(*ways):
            if len(set(step)) > 1:
                break
            last = step[0]
        return last

    def between(self, first, last):
        """The bones after the first, up to and with the last."""
        way = self.up(last)
        return way[:way.index(first)][::-1] if first in way else []


def _words(name):
    """The side and the part that a name tells, and whether it is a helper."""
    name = re.split(r"[:|]", name)[-1]
    words = [word.lower() for word in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)]
    text = "".join(word for word in words if not word.isdigit())
    side = next((side for side in SIDES if side in words or side[0] in words), None) or next((side for side in SIDES if side in text), None)
    for own in SIDES:
        text = text.replace(own, "")
    if side:
        words = [word for word in words if word not in (side, side[0])]
        text = "".join(word for word in words if not word.isdigit()).replace(side, "")
    helper = any(word in HELPERS for word in words)
    part = next((part for word, part in WORDS if word in text), None)
    if part is None:
        part = next((word for word in ("arm", "leg", "shoulder", "hip") if word in text), None)
    return side, part, helper


def find(tree):
    """The person in this tree. The points have to show it standing, with y up and its left side towards x."""
    person, ends = Person(), None
    for limb, build in (("leg", _leg), ("arm", _arm)):
        for side in SIDES:
            found = build(tree, side)
            if not found:
                ends = ends or _ends(tree)
                found = _by_shape(tree, limb, ends[limb][side], ends["hips"] if limb == "leg" else ends["chest"])
            (person.legs if limb == "leg" else person.arms)[side] = found
    thighs, arms = ([limbs[side][first] for side in SIDES] for limbs, first in ((person.legs, "thigh"), (person.arms, "upper arm")))
    if len({*thighs, *arms}) < 4:
        raise Unclear("the left and right side of this skeleton cannot be told apart")
    person.hips, chest = tree.shared(thighs + arms), tree.shared(arms)
    if person.hips < 0 or person.hips in thighs + arms:
        raise Unclear("its arms and legs do not hang on one body")
    person.spine = tree.between(person.hips, chest)
    for side in SIDES:
        person.arms[side]["collars"] = [bone for bone in tree.between(chest, person.arms[side]["upper arm"])[:-1] if bone in tree.bones]
    limbs = {bone for start in thighs + arms for bone in tree.under(start)}
    own = [bone for bone in tree.under(chest) if bone not in limbs and bone in tree.bones and not tree.said[bone][2]]
    person.head = next((bone for bone in own if tree.said[bone][1] == "head"), None)
    if person.head is None:
        necks = [bone for bone in own if tree.said[bone][1] == "neck"]
        above = [bone for bone in own if tree.said[bone][0] is None and bone != chest and tree.points[bone][1] > tree.points[arms].mean(0)[1]]
        if necks:
            person.head = necks[-1]
        elif above:
            person.head = max(above, key=lambda bone: tree.points[bone][1])
    if person.head is not None:
        person.neck = tree.between(chest, person.head)[:-1]
    return person


def _merge(tree, bone):
    """The first of the bones that together are one part, such as an upper arm cut in two."""
    while tree.said[bone][1] in CERTAIN and tree.holders[bone] in tree.bones and tree.said[tree.holders[bone]] == tree.said[bone]:
        bone = tree.holders[bone]
    return bone


def _holder(tree, bone):
    """The nearest bone that holds this one and is not just a helper."""
    bone = tree.holders[bone]
    while bone in tree.bones and tree.said[bone][2]:
        bone = tree.holders[bone]
    return _merge(tree, bone) if bone in tree.bones else None


def _named(tree, side, *parts):
    found = [bone for bone in tree.bones if tree.said[bone][0] == side and tree.said[bone][1] in parts and not tree.said[bone][2]]
    return sorted(found, key=lambda bone: (len(tree.up(bone)), bone))


def _next(tree, bone, *parts):
    return next((other for other in tree.under(bone)[1:] if other in tree.bones and tree.said[other][1] in parts and not tree.said[other][2]), None)


def _leg(tree, side):
    shins, feet = _named(tree, side, "shin"), _named(tree, side, "foot")
    thighs = _named(tree, side, "thigh")
    shins = shins or [bone for bone in _named(tree, side, "leg") if _holder(tree, bone) in thighs]
    shin = shins[0] if shins else next((bone for bone in (_holder(tree, foot) for foot in feet) if bone is not None and tree.said[bone][0] == side), None)
    thigh = _holder(tree, shin) if shin is not None else None
    if thigh is None or tree.said[thigh][0] != side:
        return None
    foot = _next(tree, shin, "foot")
    loose = foot is None and bool(feet)         # some rigs for games hold the feet apart from the legs
    foot = feet[0] if loose else foot
    toes = _next(tree, foot, "toes") if foot is not None else _next(tree, shin, "toes")
    return {"thigh": thigh, "shin": shin, "foot": foot, "toes": toes, "loose": loose}


def _arm(tree, side):
    lower, hands = _named(tree, side, "forearm"), _named(tree, side, "hand")
    forearm = lower[0] if lower else next((bone for bone in (_holder(tree, hand) for hand in hands) if bone is not None and tree.said[bone][0] == side), None)
    upper = _holder(tree, forearm) if forearm is not None else None
    if upper is None or tree.said[upper][0] != side:
        return None
    hand = _next(tree, forearm, "hand")
    return {"upper arm": upper, "forearm": forearm, "hand": hand, "fingers": _fingers(tree, forearm if hand is None else hand)}


def _fingers(tree, hand):
    """Up to three bones for each finger, the first next to the palm."""
    found = {}
    for finger in FINGERS:
        chain, bone = [], _next(tree, hand, finger)
        while bone is not None:
            chain.append(bone)
            bone = _next(tree, bone, finger)
        joints = [bone for bone in chain if not PALM.search(tree.names[bone])]
        if len(joints) >= (3 if finger == "thumb" else 1):      # the bone that a thumb has in the palm can be its first joint
            chain = joints
        if chain:
            found[finger] = chain[:3]
    return found


def _ends(tree):
    """Where the feet, the hands and the body are, by shape alone or by what little the names tell."""
    last = [bone for bone in tree.bones if not any(other in tree.bones for other in tree.below[bone])]
    sides = {side: [bone for bone in last if (tree.said[bone][0] or side) == side and (tree.points[bone][0] > 0) == (side == "left")] for side in SIDES}
    if not all(sides.values()):
        raise Unclear("it has no left and right side")
    feet = {side: min(sides[side], key=lambda bone: tree.points[bone][1]) for side in SIDES}
    hips = tree.shared(feet.values())
    if hips < 0:
        raise Unclear("its legs do not hang on one body")
    legs = {bone for side in SIDES for bone in tree.under(tree.between(hips, feet[side])[0])} if hips not in feet.values() else set()
    hands = {}
    for side in SIDES:
        others = [bone for bone in sides[side] if bone not in legs]
        if not others:
            raise Unclear(f"no {side} arm was found")
        hands[side] = max(others, key=lambda bone: abs(tree.points[bone][0]))
    return {"leg": feet, "arm": hands, "hips": hips, "chest": tree.shared(hands.values())}


def _by_shape(tree, limb, end, body):
    """The three bones of a limb that lie furthest apart in a row: hip, knee and ankle, or shoulder, elbow and wrist."""
    way = tree.between(body, end)
    if len(way) < 2:
        raise Unclear(f"no {limb} with a joint in the middle was found")
    points = tree.points[way]
    long = np.linalg.norm(np.diff(points, axis=0), axis=1)
    first = int(np.argmax(np.minimum(long[:-1], long[1:]))) if len(way) > 2 else 0
    one, two, three = (*way[first:first + 3], None)[:3]
    if limb == "leg":
        toes = way[first + 3] if len(way) > first + 3 else None
        return {"thigh": one, "shin": two, "foot": three, "toes": toes, "loose": False}
    return {"upper arm": one, "forearm": two, "hand": three, "fingers": {}}
