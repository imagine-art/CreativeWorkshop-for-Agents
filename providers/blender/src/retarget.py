"""Puts the recorded movement of a person on the skeleton of another character. Everything else in its file stays as it is.

Two skeletons differ in the names, directions and lengths of their bones and in the pose they rest in. So only directions are taken over,
measured from one common pose: standing straight, arms out to the sides. Then the legs are bent until the feet are where the recorded feet
are, at the size of the character. So a foot that stands still in the recording does not slide."""
import os
import re
import sys
import tempfile

import numpy as np

import glb
import person

UP, LEFT, FRONT = np.eye(3)[1], np.eye(3)[0], np.eye(3)[2]
AXES = [sign * axis for axis in np.eye(3)[[2, 1, 0]] for sign in (1, -1)]       # Blender stands files up with z on top, if they say how
UPRIGHT = 0.6                   # how straight someone has to stand to be measured: every part within some 50 degrees
RATE = 60                       # how often a second a recording is looked at
MOST = 36_000                   # moments of a recording that are read: 10 minutes
STANDS, WALKS = 0.2, 0.6        # a foot that covers less than this share of a leg in a second stands; one that covers more than the second is on its way
LEVEL = np.tan(np.radians(10))  # a floor that leans less than this was measured badly; one that leans more is a slope or a staircase
NOT_A_PERSON = "export the model with its bones named in the way of Mixamo, such as Hips, LeftUpLeg, LeftLeg, LeftFoot, LeftArm, LeftForeArm and LeftHand"


class Problem(ValueError):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


class Body:
    """A person in a pose from which its movement is measured, seen from its front: x is its left, y is up."""

    def __init__(self, who, turns, points, tips, soles=None):
        """turns and points are where each bone is in this pose; tips are where the bones without a next one end, if that is known.
        soles hold, for each side, what touches the ground: pairs of a bone and points of the surface that go along with it."""
        self.who, self.turns, self.points, self.tips, self.soles = who, turns, points, tips, soles or {}
        legs, arms = ([limbs[side] for side in person.SIDES] for limbs in (who.legs, who.arms))
        self.straight = {}      # for each bone of a limb, how it turns from this pose to the common one
        for leg in legs:
            thigh = self._straighten(leg["thigh"], leg["shin"], -UP, np.eye(3))
            self._straighten(leg["shin"], leg["foot"], -UP, thigh)
            if leg["foot"] is not None:         # a foot stands flat in both, it only turns to the front
                way = self._way(leg["foot"], leg["toes"])
                way = None if way is None else way * (1, 0, 1)
                self.straight[leg["foot"]] = np.eye(3) if way is None or np.linalg.norm(way) < 0.5 else _between(way, FRONT)
                if leg["toes"] is not None:
                    self.straight[leg["toes"]] = self.straight[leg["foot"]]
        for arm, out in zip(arms, (LEFT, -LEFT)):
            upper = self._straighten(arm["upper arm"], arm["forearm"], out, np.eye(3))
            lower = self._straighten(arm["forearm"], arm["hand"], out, upper)
            if arm["hand"] is not None:
                middle = next((arm["fingers"][name][0] for name in ("middle", "ring", "index") if name in arm["fingers"]), None)
                lower = self._straighten(arm["hand"], middle, out, lower)
            for name, chain in arm["fingers"].items():
                turn = lower
                for bone, following in zip(chain, (*chain[1:], None)):
                    turn = self.straight[bone] = lower if name == "thumb" else self._straighten(bone, following, out, turn)

    def _way(self, bone, following):
        end = self.points[following] if following is not None else self.tips.get(bone)
        way = None if end is None else end - self.points[bone]
        size = 0 if way is None else np.linalg.norm(way)
        return way / size if size > 1e-6 * self.tall() else None

    def _straighten(self, bone, following, to, before):
        """Turn a bone along with the one before it, and then straight. A bone that shows no direction keeps to the one before."""
        way = self._way(bone, following)
        self.straight[bone] = before if way is None else _between(before @ way, to) @ before
        return self.straight[bone]

    def tall(self):
        used = [limb.get(part) for _, _, limb in self.who.limbs() for part in ("thigh", "shin", "foot", "upper arm")]
        return float(np.ptp(self.points[[bone for bone in used if bone is not None]], 0).max())

    def leg(self):
        """The length of a leg from hip to ankle, or to where the shin ends."""
        long = []
        for leg in self.who.legs.values():
            hip, knee, ankle = self.points[leg["thigh"]], self.points[leg["shin"]], self.ankle(leg)
            long.append(np.linalg.norm(knee - hip) + np.linalg.norm(ankle - knee))
        return float(np.mean(long))

    def ankle(self, leg):
        if leg["foot"] is not None and not leg["loose"]:
            return self.points[leg["foot"]]
        if leg["shin"] in self.tips:
            return self.tips[leg["shin"]]
        return self.points[leg["foot"]] if leg["foot"] is not None else 2 * self.points[leg["shin"]] - self.points[leg["thigh"]]

    def toe(self, leg):
        """Where the foot bends or ends in front."""
        if leg["foot"] is None:
            return None
        if leg["toes"] is not None:
            return self.points[leg["toes"]]
        side = "left" if leg is self.who.legs["left"] else "right"
        points = [points for _, points in self.soles.get(side, [])]
        if points:
            points = np.concatenate(points)
            front = np.quantile(points[:, 2], 0.9)
            return points[points[:, 2] >= front].mean(0)
        return self.tips.get(leg["foot"])

    def pelvis(self):
        return np.mean([self.points[leg["thigh"]] for leg in self.who.legs.values()], 0)


def stands(who, points, up=UP):
    """How well a person stands straight in this pose, from -1 to 1. Works for many poses at once, whose points are (pose, bone, 3)."""
    way = lambda a, b: _unit(points[..., b, :] - points[..., a, :])  # noqa: E731
    hips = np.mean([points[..., who.legs[side]["thigh"], :] for side in person.SIDES], 0)
    arms = np.mean([points[..., who.arms[side]["upper arm"], :] for side in person.SIDES], 0)
    signs = [_unit(arms - hips) @ up]
    for leg in who.legs.values():
        signs.append(-way(leg["thigh"], leg["shin"]) @ up)
        if leg["foot"] is not None and not leg["loose"]:
            signs.append(-way(leg["shin"], leg["foot"]) @ up)
    return np.min(signs, 0)


# --- the character -----------------------------------------------------------------------------------------------------------------------------


class Character(glb.Model):
    """A model with bones. Its movements, surfaces and materials are not read, only kept."""
    packed = ("EXT_meshopt_compression", "KHR_meshopt_compression")     # Draco packs only surfaces, which stay as they are

    def _parts(self):
        return []

    def people(self):
        """Each skeleton of a person in this file: its tree, the person and the body in the pose in which it was fastened to its bones."""
        nodes = self.json.get("nodes", [])
        self.holders = [-1] * len(nodes)
        for number, node in enumerate(nodes):
            for child in node.get("children", []):
                self.holders[child] = number
        self.places = self._everywhere()
        if not self.json.get("skins"):
            raise Problem("model.no-skeleton", "this model has no bones that could move it",
                          "give it a skeleton first, for example with the auto-rigger of Mixamo or in Blender")
        found, problems = [], []
        for bones, bound in self._skeletons():
            try:
                found.append(self._person(bones, bound))
            except person.Unclear as exc:
                problems.append(str(exc))
        if not found:
            raise Problem("model.not-a-person", f"no person was found in the skeleton of this model: {problems[0]}", NOT_A_PERSON)
        return found

    def way(self, number):
        """This node and those that hold it, up to the first."""
        found = []
        while number >= 0:
            found.append(number)
            number = self.holders[number]
        return found

    def _everywhere(self):
        """The place of every node, as the file shows it at rest."""
        places = [None] * len(self.holders)
        for number in range(len(places)):
            way = []
            while number >= 0 and places[number] is None:
                if number in way:
                    raise glb.Unreadable("the parts of this model are fastened to each other in a circle")
                way.append(number)
                number = self.holders[number]
            for one in reversed(way):
                own, above = glb._matrix(self.json["nodes"][one]), self.holders[one]
                places[one] = own if above < 0 else places[above] @ own
        return places

    def _skeletons(self):
        """The bones of each skeleton with their places when the surface was fastened to them. Clothes often have a skin of their own on the same bones."""
        groups = []
        for skin in self.json["skins"]:
            joints = skin["joints"]
            top = self._top(joints)
            holder = [group for group in groups if top in group[2] or group[0] in self.family(top)]
            bones, bound = {bone: None for bone in joints}, self._bound(skin)
            if holder:
                holder[0][1].update({bone: place for bone, place in bound.items() if holder[0][1].get(bone) is None})
                holder[0][2].update(self.family(top))
            else:
                groups.append((top, {**bones, **bound}, set(self.family(top))))
        for _, bones, _ in groups:
            yield list(bones), {bone: place for bone, place in bones.items() if place is not None}

    def family(self, top):
        found = [top]
        for one in found:
            found += self.json["nodes"][one].get("children", [])
        return found

    def _top(self, joints):
        shared = -1
        for step in zip(*(self.way(joint)[::-1] for joint in joints)):
            if len(set(step)) > 1:
                break
            shared = step[0]
        return shared if shared >= 0 else joints[0]

    def _bound(self, skin):
        """Where the bones were when the surface was fastened to them. The file says so only up to a turn and a size, which are found by trying."""
        if "inverseBindMatrices" not in skin:
            return {}
        rows = self.values(skin["inverseBindMatrices"])
        if len(rows) < len(skin["joints"]) or not np.isfinite(rows).all():
            raise glb.Unreadable("the skeleton of this model is damaged", fix="download or export it again")
        rows = rows[:len(skin["joints"])].reshape(-1, 4, 4).transpose(0, 2, 1)
        if (np.abs(np.linalg.det(rows)) < 1e-30).any():
            return {}
        bound, now = np.linalg.inv(rows), np.array([self.places[bone] for bone in skin["joints"]])
        wearers = [number for number, node in enumerate(self.json["nodes"]) if node.get("skin") is not None and self.json["skins"][node["skin"]] is skin]
        top = self.holders[self._top(skin["joints"])]
        tries = [np.eye(4), *(self.places[number] for number in wearers), *([self.places[top]] if top >= 0 else [])]
        misses = [np.median(np.linalg.norm((move @ bound)[:, :3, 3] - now[:, :3, 3], axis=1)) for move in tries]
        return dict(zip(skin["joints"], tries[int(np.argmin(misses))] @ bound))

    def _person(self, bones, bound):
        nodes = self.json["nodes"]
        tips = [number for number, node in enumerate(nodes) if "mesh" not in node and "camera" not in node and number not in set(bones)]
        names = [str(node.get("name") or number) for number, node in enumerate(nodes)]
        told = None
        # The pose at the time of fastening is nearly always the straight one. If not, the file may show it.
        for places in ([bound.get(number, None) for number in range(len(nodes))] if bound else None, self.places):
            if places is None:
                continue
            places = self._fill(places)
            points = np.array([place[:3, 3] for place in places])
            try:
                who = person.find(person.Tree(names, self.holders, points, bones))
                ends = _ends(who, points, self.holders, set(bones) | set(tips))
                if stands(who, points) < UPRIGHT:
                    raise person.Unclear("it does not stand upright on two legs")
                facing = _facing(_leftwards(who, points))
                turns = np.array([facing.T @ _turn(place) for place in places])
                return who, facing, Body(who, turns, points @ facing, {bone: end @ facing for bone, end in ends.items()}, self._soles(who, places, facing))
            except person.Unclear as exc:
                told = told or exc
        raise told

    def _soles(self, who, places, facing):
        """The outermost points of each foot below, taken from the surface that its bones carry. Empty where the file does not show it."""
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        below = np.array([-UP, *(steep * (np.cos(angle) * LEFT + np.sin(angle) * FRONT) - UP for steep in (0.3, 1, 3) for angle in angles)])
        found = {}
        for side, leg in who.legs.items():
            if leg["foot"] is None:
                continue
            toes = set(self.family(leg["toes"])) if leg["toes"] is not None else set()
            for bone, points in self._carried(set(self.family(leg["foot"])) | toes, places):
                points = points @ facing
                found.setdefault(side, []).append((leg["toes"] if bone in toes else leg["foot"], points[np.unique((points @ below.T).argmax(0))]))
        return found

    def _carried(self, bones, places):
        """The points of the surface that go along with these bones, each with its bone."""
        for number, node in enumerate(self.json["nodes"]):
            if "mesh" not in node or number not in bones and "skin" not in node:
                continue
            for part in self.json["meshes"][node["mesh"]].get("primitives", []):
                names = part.get("attributes", {})
                if "KHR_draco_mesh_compression" in part.get("extensions", {}) or "POSITION" not in names:
                    continue
                points = self.values(names["POSITION"]).astype(float)
                if "skin" not in node:
                    yield number, points @ places[number][:3, :3].T + places[number][:3, 3]
                elif "JOINTS_0" in names and "WEIGHTS_0" in names and "inverseBindMatrices" in self.json["skins"][node["skin"]]:
                    skin = self.json["skins"][node["skin"]]
                    rows = self.values(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                    weights = self.values(names["WEIGHTS_0"])
                    strongest = np.take_along_axis(self.values(names["JOINTS_0"]).astype(int), weights.argmax(1)[:, None], 1)[:, 0]
                    for joint, bone in enumerate(skin["joints"]):
                        own = points[strongest == joint] if bone in bones else []
                        if len(own):
                            place = places[bone] @ rows[joint]
                            yield bone, own @ place[:3, :3].T + place[:3, 3]

    def _fill(self, places):
        """Places for the nodes that no surface is fastened to: as far from their holder as the file shows."""
        places = list(places)
        for number in range(len(places)):
            way = []
            while number >= 0 and places[number] is None:
                way.append(number)
                number = self.holders[number]
            for one in reversed(way):
                above = self.holders[one]
                places[one] = self.places[one] if above < 0 else places[above] @ glb._matrix(self.json["nodes"][one])
        return places

    def add(self, path, name, times, moves):
        """Save the file with one more movement, as its first. moves holds, for each node, its turns as quaternions and its places or None."""
        self.added = []
        before = len(self.json.setdefault("bufferViews", []))
        number = {"componentType": 5126}
        clock = self._list(times.astype("<f4")[:, None], {**number, "type": "SCALAR"}, None, limits=True)
        start = self._list(times[:1].astype("<f4")[:, None], {**number, "type": "SCALAR"}, None, limits=True)
        channels, samplers = [], []
        for node, tracks in moves.items():
            self._loosen(self.json["nodes"][node])
            for path_, rows, kind in zip(("rotation", "translation"), tracks, ("VEC4", "VEC3")):
                if rows is None:
                    continue
                rows = rows.astype("<f4")
                still = len(rows) > 1 and np.ptp(rows, 0).max() <= 1e-6 * max(1, np.abs(rows).max())
                channels.append({"sampler": len(samplers), "target": {"node": node, "path": path_}})
                samplers.append({"input": start if still else clock, "output": self._list(rows[:1] if still else rows, {**number, "type": kind}, None)})
        self.json["animations"] = [{"name": name, "channels": channels, "samplers": samplers}, *self.json.get("animations", [])]
        self._save(path, keep=before)

    def _loosen(self, node):
        """A node can only be moved if its turn, place and size are written one by one."""
        if "matrix" in node:
            place = np.array(node.pop("matrix"), float).reshape(4, 4).T
            size = np.linalg.norm(place[:3, :3], axis=0)
            node["translation"], node["scale"] = place[:3, 3].tolist(), size.tolist()
            node["rotation"] = _quaternions(place[None, :3, :3] / size)[0].tolist()


def _ends(who, points, holders, known):
    """Where the last bone of each limb ends, if something hangs on it."""
    ends = {}
    for _, kind, limb in who.limbs():
        if kind == "leg":
            last = [limb["foot"] if limb["toes"] is None else limb["toes"], limb["shin"]]
        else:
            last = [limb["hand"], limb["forearm"], *(chain[-1] for chain in limb["fingers"].values())]
        for bone in last:
            under = [number for number, holder in enumerate(holders) if holder == bone and number in known] if bone is not None else []
            if under:
                ends[bone] = points[under].mean(0)
    return ends


# --- the recording -----------------------------------------------------------------------------------------------------------------------------


class Recording:
    """What the bones of a recorded person do: turns (moment, bone, 3, 3) and points (moment, bone, 3) at a steady rate."""

    def __init__(self, names, holders, turns, points, tips, rest, rate):
        self.names, self.holders, self.turns, self.points, self.tips, self.rest, self.rate = names, holders, turns, points, tips, rest, rate
        self.skipped = 0        # seconds before the first moment that was read


def read(path, wanted, bpy, start=0, seconds=0):
    """Open a recording with Blender. Of several movements in one file, one is chosen by its name or number. Of a very long one, only the
    part from start on is read."""
    kind = os.path.splitext(path)[1].lower()
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = RATE, 1
    readers = {".bvh": lambda: bpy.ops.import_anim.bvh(filepath=path, update_scene_fps=True, rotate_mode="QUATERNION"),
               ".fbx": lambda: bpy.ops.wm.fbx_import(filepath=path),
               ".glb": lambda: bpy.ops.import_scene.gltf(filepath=path), ".gltf": lambda: bpy.ops.import_scene.gltf(filepath=path)}
    if kind not in readers:
        raise Problem("movement.unknown-kind", f"a movement cannot be read from {kind or 'this kind of'} files",
                      "use a BVH, FBX or GLB file with the movement of a person")
    with tempfile.TemporaryDirectory() as work:
        if kind == ".bvh":
            path = _check_bvh(path, work)
        said = None
        try:
            readers[kind]()
        except Exception as exc:        # each of these readers fails in its own way
            said = [line for line in str(exc).splitlines() if line.strip() and not line.startswith("Location:")] or [type(exc).__name__]
        if said:
            # Python remembers the last error, and with it the file that Blender had open. Windows cannot delete an open file.
            sys.last_exc = sys.last_value = sys.last_traceback = None
            raise Problem("movement.unreadable", f"this recording is damaged: {said[-1][:200]}", "download or export it again")
    skeletons = [thing for thing in scene.objects if thing.type == "ARMATURE"]
    actions = [action for action in bpy.data.actions if _curves(action)]
    if not skeletons or not actions:
        raise Problem("movement.missing", "this file holds no movement of a skeleton", "export the recording with its animation, as BVH, FBX or GLB")
    skeleton = max(skeletons, key=lambda thing: len(thing.data.bones))
    actions = [action for action in actions if any('pose.bones["' in path for path in _curves(action))] or actions
    _choose(skeleton, actions, wanted)
    first, last = map(float, skeleton.animation_data.action.frame_range)
    rate = scene.render.fps / scene.render.fps_base
    if kind == ".bvh" and not 1 <= rate <= 1000:
        raise Problem("movement.unreadable", "the time between two frames of this recording makes no sense", "correct the line Frame Time")
    each = max(1, int(rate // RATE))
    count = int(round(last - first)) // each + 1
    if count < 2:
        raise Problem("movement.missing", "nothing moves in this recording", "choose a recording with more than one frame")
    skip = 0
    if count > MOST:
        skip, part = int(start * rate / each), int(np.ceil(seconds * rate / each)) + 2 if seconds else count
        whole, count = count, min(count - skip, part)
        if count > MOST + 2:
            raise Problem("movement.too-long", f"this recording is {(whole - 1) * each / rate / 60:.0f} minutes long",
                          "choose up to 10 minutes of it with seconds")
        if count < 2:
            raise Problem("movement.too-short", f"this recording ends after {(whole - 1) * each / rate:.4g} seconds", "choose an earlier start")
    found = _sample(scene, skeleton, round(first) + skip * each, count, each, rate / each, kind == ".bvh")
    found.skipped = skip * each / rate
    return found


def _curves(action):
    return [curve.data_path for layer in action.layers for strip in layer.strips for bag in strip.channelbags for curve in bag.fcurves]


def _choose(skeleton, actions, wanted):
    names = [action.name for action in actions]
    plain = [name.rsplit("|", 1)[-1] for name in names]
    own = skeleton.animation_data.action if skeleton.animation_data else None
    number = names.index(own.name) if own and own.name in names else 0
    if wanted:
        match = [n for n, both in enumerate(zip(names, plain)) if wanted in both] or \
                [n for n, both in enumerate(zip(names, plain)) if wanted.lower() in map(str.lower, both)]
        if not match and wanted.isdecimal() and 0 < int(wanted) <= len(names):
            match = [int(wanted) - 1]
        if not match:
            raise Problem("movement.unknown", f"this file has no movement called {wanted!r}", f"choose one of these: {', '.join(plain[:40])}")
        number = match[0]
    data = skeleton.animation_data or skeleton.animation_data_create()
    for track in data.nla_tracks:
        track.mute = True
    data.action = actions[number]
    if data.action_slot is None and data.action_suitable_slots:
        data.action_slot = data.action_suitable_slots[0]


def _sample(scene, skeleton, first, count, each, rate, ends):
    posed = skeleton.pose.bones
    names = [bone.name for bone in posed]
    holders = [names.index(bone.parent.name) if bone.parent else -1 for bone in posed]
    rows, buffer = np.empty((count, len(posed), 4, 4), np.float32), np.empty(len(posed) * 16, np.float32)
    for moment in range(count):
        scene.frame_set(first + moment * each)
        posed.foreach_get("matrix", buffer)
        rows[moment] = np.array(skeleton.matrix_world) @ buffer.reshape(-1, 4, 4).transpose(0, 2, 1)
    still = np.array(skeleton.matrix_world) @ np.array([np.array(bone.matrix_local) for bone in skeleton.data.bones]).reshape(-1, 4, 4)
    long = [bone.length for bone in skeleton.data.bones]
    if not np.isfinite(rows).all():
        raise Problem("movement.unreadable", "some places in this recording are not numbers", "export it again")
    last = [number for number in range(len(names)) if ends and number not in holders]       # only a BVH says where its last bones end
    tips = {number: still[number, :3, 3] + still[number, :3, 1] * long[number] for number in last}
    return Recording(names, holders, _turn(rows), rows[..., :3, 3], tips, (_turn(still), still[:, :3, 3]), rate)


def _check_bvh(path, work):
    """Blender takes a recording that was cut short as if the rest had never been there, and stops at bone names in an older encoding."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    text = "\n".join(text.splitlines())
    head, _, rest = text.partition("MOTION")
    lines = [line for line in rest.splitlines() if line.strip()]
    channels = sum(map(int, re.findall(r"^\s*CHANNELS\s+(\d+)", head, re.MULTILINE)))
    said = lines[0].split()[-1] if lines else ""
    if not channels or len(lines) < 2 or not said.isdecimal():
        raise Problem("movement.unreadable", "this is not a complete BVH recording", "download or export it again")
    numbers = sum(len(line.split()) for line in lines[2:])
    if numbers < int(said) * channels:
        raise Problem("movement.unreadable", f"this recording was cut short: it says {said} frames but holds {numbers // channels}", "download it again")
    copy = os.path.join(work, os.path.basename(path))
    with open(copy, "w", encoding="utf-8") as f:
        f.write(text)
    return copy


class Actor:
    """The person in a recording. turns tell how each bone has turned since the body stood in its pose, points where it is; y is up in both."""

    def __init__(self, recording):
        still = recording.rest
        self.rate = recording.rate
        who, up, told = None, None, None
        for up in AXES:         # the pose without movement nearly always shows someone standing, but which way is up differs
            try:
                found = person.find(person.Tree(recording.names, recording.holders, still[1] @ _facing(_across(up), up)))
            except person.Unclear as exc:
                told = told or exc
                continue
            who = who or found
            if stands(found, still[1], up) > UPRIGHT:
                who = found
                break
        else:
            if who is None:
                raise Problem("movement.not-a-person", f"no person was found in this recording: {told}",
                              "use a recording of one person, with bones for arms and legs")
            still, up = self._standing(who, recording)
        tips = {bone: still[1][bone] + still[0][bone] @ recording.rest[0][bone].T @ (end - recording.rest[1][bone])
                for bone, end in recording.tips.items()}
        facing = _facing(_leftwards(who, still[1]), up)
        self.body = Body(who, facing.T @ still[0], still[1] @ facing, {bone: end @ facing for bone, end in tips.items()})
        high = _unit(_middle(who.arms, "upper arm", recording.points) - _middle(who.legs, "shin", recording.points)).mean(0)
        if high @ up < 0.3:     # the pose and the movement can disagree about it
            best = max(AXES, key=lambda axis: high @ axis)
            up = best if high @ best > 0.6 else up
        ground = _facing(_across(up), up)
        self.turns = ground.T @ recording.turns @ np.linalg.inv(still[0]) @ facing
        self.points = recording.points @ ground
        self._flatten()
        self._level()
        self._flatten()         # a floor that leaned made the feet seem to lean

    def _flatten(self):
        """Learn from the movement how feet stand flat. In the pose they may stand on their edges, as the legs are often spread there. Some programs
        save the first moment as the pose, so that a foot can be in the middle of a step."""
        body, legs = self.body, [leg for leg in self.body.who.legs.values() if leg["foot"] is not None]
        ways, heights = [body._way(leg["foot"], leg["toes"]) for leg in legs], [body.ankle(leg)[1] for leg in legs]
        stepping = len(legs) == 2 and all(way is not None for way in ways) and (
            abs(ways[0][1] - ways[1][1]) > 0.1 or abs(heights[0] - heights[1]) > 0.05 * body.leg())
        for leg, way in zip(legs, ways):
            ankle = _ankle(body, leg, self.turns, self.points)
            stands = (_speed(ankle, self.rate) < STANDS / 2 * body.leg()) & (_unit(self.points[:, leg["shin"]] - ankle)[:, 1] > UPRIGHT)
            for bone in (leg["foot"], leg["toes"]) if stands.sum() >= 10 else ():
                if bone is None:
                    continue
                flat = self.turns[stands, bone] @ body.straight[bone].T
                rise = np.median(flat[:, 1, 2]) if stepping else 0          # someone who dances on the toes does not stand flat
                side = np.median(flat[:, 1, 0])
                forwards, sideways = ((np.sqrt(1 - share ** 2), share) for share in np.clip((rise, side), -0.9, 0.9))
                body.straight[bone] = _between(FRONT, (0, forwards[1], forwards[0])) @ _between(LEFT, (*sideways, 0)) @ body.straight[bone]
            ahead = None if way is None else body.straight[leg["foot"]] @ way * (1, 0, 1)
            if ahead is not None and np.linalg.norm(ahead) > 0.5:       # a foot on its edge did not show well where it points
                for bone in {leg["foot"], leg["toes"]} - {None}:
                    body.straight[bone] = _between(ahead, FRONT) @ body.straight[bone]

    def _level(self):
        """Find the floor under the feet that stand. Many recordings have one that leans, above all those made from a video, so that the person
        walks into the ground."""
        long, steps = self.body.leg(), []
        for leg in self.body.who.legs.values():
            ankle = _ankle(self.body, leg, self.turns, self.points)
            flat = (self.turns[:, leg["foot"]] @ self.body.straight[leg["foot"]].T @ FRONT)[:, 1] if leg["foot"] is not None else np.zeros(len(ankle))
            steps.append(ankle[(_speed(ankle, self.rate) < STANDS * long) & (np.abs(flat) < 0.2)])
        steps = np.concatenate(steps) / long
        self.floor = None
        if len(steps) < 10:
            return
        near = np.ones(len(steps), bool)
        for _ in range(3):              # what does not lie on it, such as a foot on a chair, does not count
            middle = steps[near].mean(0)
            rows = (steps[near] - middle)[:, [0, 2]]
            lean = np.linalg.solve(rows.T @ rows / len(rows) + 0.005 * np.eye(2), rows.T @ (steps[near] - middle)[:, 1] / len(rows))
            away = (steps - middle)[:, 1] - (steps - middle)[:, [0, 2]] @ lean
            near = np.abs(away) <= max(0.02, 2 * np.median(np.abs(away)))
        plain = np.percentile(np.abs(away), 90) < 0.03
        if plain and np.linalg.norm(lean) < LEVEL:
            turn = _between((-lean[0], 1, -lean[1]), UP)
            self.turns, self.points, steps = turn @ self.turns, self.points @ turn.T, steps @ turn.T
        heights = np.sort(steps[:, 1])          # of the ankles while the feet stand
        self.floor = float(np.percentile(heights, 10)) * long
        if not plain:           # the lowest height at which there is a lot of standing
            count = np.searchsorted(heights, heights + 0.03, "right") - np.arange(len(heights))
            first = np.flatnonzero(count > 0.7 * count.max())[0]
            self.floor = float(np.median(heights[first:first + count[first]])) * long

    @staticmethod
    def _standing(who, recording):
        """Some programs save a pose that nobody could take. Then the moment counts in which the person stands straightest."""
        best = (UPRIGHT, None, None)
        for up in AXES:
            points = recording.points
            left = _unit(_leftwards(who, points))
            front = np.cross(left, up)
            reach = [np.abs((_unit(points[:, arm["forearm"]] - points[:, arm["upper arm"]]) * front).sum(-1)) for arm in who.arms.values()]
            score = stands(who, points, up) - 0.2 * np.mean(reach, 0) - 0.5 * np.abs(left @ up)
            moment = int(score.argmax())
            if score[moment] > best[0]:
                best = float(score[moment]), moment, up
        if best[1] is None:
            raise Problem("movement.no-standing", "the person in this recording never stands upright, so its movement cannot be measured",
                          "use a recording that begins with the person standing or in a T-pose")
        return (recording.turns[best[1]], recording.points[best[1]]), best[2]

    def begins(self):
        """The first moment that belongs to the movement. Recordings often start with a single T-pose, from which the person jumps into place."""
        limbs = [limb.get(part) for _, _, limb in self.body.who.limbs() for part in ("thigh", "upper arm", "forearm")]
        limbs = [self.body.who.hips, *(bone for bone in limbs if bone is not None)]
        steps = np.linalg.norm(np.diff(self.turns[:, limbs], axis=0), axis=(-1, -2)).max(1)
        soon = int(np.ceil(self.rate / 10))
        jumps = [moment for moment in range(min(soon, len(steps) - 2 * soon)) if steps[moment] > max(0.3, 4 * steps[moment + 1:moment + 1 + soon].max())]
        return jumps[-1] + 1 if jumps else 0

    def at(self, times):
        """Turns and points at these times, in seconds from the first moment. From there on, the person faces the front."""
        spots = (times * self.rate).clip(0, len(self.turns) - 1)
        before = np.floor(spots).astype(int).clip(max=max(0, len(self.turns) - 2))
        share = spots - before
        turns = _mix(self.turns[before], self.turns[before + 1], share[:, None])
        points = self.points[before] + (self.points[before + 1] - self.points[before]) * share[:, None, None]
        left = turns[0, self.body.who.hips] @ LEFT
        if np.hypot(left[0], left[2]) > 0.5:
            straight = _between(left * (1, 0, 1), LEFT)
            turns, points = straight @ turns, points @ straight.T
        return turns, points


def _across(up):
    return LEFT if abs(up[0]) < 0.5 else UP


def _middle(limbs, part, points):
    return np.mean([points[..., limbs[side][part], :] for side in person.SIDES], 0)


def _leftwards(who, points):
    """From the right to the left side of a person."""
    return sum(points[..., limbs["left"][part], :] - points[..., limbs["right"][part], :] for limbs, part in ((who.legs, "thigh"), (who.arms, "upper arm")))


# --- from one to the other ---------------------------------------------------------------------------------------------------------------------


def perform(recording, model, people, settings):
    """Let every person in the model do what the recording shows. Returns the times, the moves of the nodes and what there is to tell."""
    actor = Actor(recording)
    first = actor.begins() / actor.rate if settings["start"] == 0 else settings["start"] - recording.skipped
    whole = (len(actor.turns) - 1) / actor.rate
    if first >= whole:
        raise Problem("movement.too-short", f"this recording ends after {whole + recording.skipped:.4g} seconds", "choose an earlier start")
    long = min(settings["seconds"] or whole, whole - first)
    times = np.arange(int(long * settings["fps"] + 1e-6) + 1) / settings["fps"]
    if len(times) < 2:
        raise Problem("movement.too-short", "this part of the recording is shorter than one frame", "choose more seconds or a higher fps")
    moves, props = {}, {"seconds": round(float(times[-1]), 3), "frames": len(times), "fps": settings["fps"]}
    for found in people:
        moves.update(transfer(actor, model, found, first + times, settings["travel"]))
    if any(arm["fingers"] for who, _, _ in people for arm in who.arms.values()) and not any(arm["fingers"] for arm in actor.body.who.arms.values()):
        props["warnings"] = ["this recording does not show what the fingers do, so they stay as they are"]
    return times, moves, {**props, "bones": len(moves), "people": len(people)}


def transfer(actor, model, found, times, travel):
    """The turns, and for some also the places, of the nodes of one character at these times."""
    who, facing, body = found
    own, source = actor.body.who, actor.body
    turns, points = actor.at(times)
    moved, missing = {who.hips: turns[:, own.hips] @ body.turns[who.hips]}, set()

    def follow(chain, base, others, start, last):
        """Spread the bend of one row of bones over another with more or fewer bones."""
        if not chain:
            return
        steps, wanted = _spread(source.points, (start, *others)), _spread(body.points, (last, *chain))[1:]
        rows = np.stack([base, *(turns[:, bone] for bone in others)], 1)
        for bone, spot in zip(chain, wanted):
            after = int(np.searchsorted(steps, spot - 1e-9).clip(1, len(steps) - 1)) if others else 0
            if others:
                gap = steps[after] - steps[after - 1]
                turn = _mix(rows[:, after - 1], rows[:, after], np.full(len(times), (spot - steps[after - 1]) / gap if gap > 0 else 1.0))
            else:
                turn = base
            moved[bone] = turn @ body.turns[bone]

    follow(who.spine, turns[:, own.hips], own.spine, own.hips, who.hips)
    chest, carrier = own.spine[-1] if own.spine else own.hips, who.spine[-1] if who.spine else who.hips
    if who.head is not None:
        follow([*who.neck, who.head], turns[:, chest], [*own.neck, own.head] if own.head is not None else [], chest, carrier)

    def limb(bone, other):
        if bone is None:
            return
        if other is None:
            missing.add(bone)       # keeps to the bone that holds it
        else:
            moved[bone] = turns[:, other] @ source.straight[other].T @ body.straight[bone] @ body.turns[bone]

    for side in person.SIDES:
        arm, other = who.arms[side], own.arms[side]
        for collar in arm["collars"]:
            moved[collar] = turns[:, other["collars"][-1] if other["collars"] else chest] @ body.turns[collar]
        for part in ("upper arm", "forearm", "hand"):
            limb(arm[part], other[part])
        for finger, chain in arm["fingers"].items():
            for number, bone in enumerate(chain):
                if number < len(other["fingers"].get(finger, ())):
                    limb(bone, other["fingers"][finger][number])
        leg, other = who.legs[side], own.legs[side]
        for part in ("thigh", "shin", "foot", "toes"):
            limb(leg[part], other[part])

    rig = _Rig(model, body, facing, moved, missing)
    hung = _Hung(rig, who)
    rig.stand(who, hung, _Ways(actor, turns, points, hung, times, travel))
    return rig.tracks(who)


def _spread(points, chain):
    """How far along a row of bones each of them is, from 0 to 1."""
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[list(chain)], axis=0), axis=1))]
    return long / long[-1] if long[-1] > 0 else np.linspace(0, 1, len(long))


class _Ways:
    """Where the middle between the hips and each ankle have to be. Feet that stand are where the recorded ones stood, at the size of the
    character. Feet in the air follow the recorded legs. Between the two, the hips give way, so that the knees bend like the recorded ones."""

    def __init__(self, actor, turns, points, hung, times, travel):
        source, body, own, who = actor.body, hung.body, actor.body.who, hung.who
        size, rate = body.leg() / source.leg(), 1 / (times[1] - times[0])
        pelvis = _middle(own.legs, "thigh", points)
        ankles = {side: _ankle(source, leg, turns, points) for side, leg in own.legs.items()}
        rest = body.pelvis()
        low = np.mean([body.ankle(leg)[1] for leg in who.legs.values()])
        floor = actor.floor if actor.floor is not None else np.percentile(np.min([ankle[:, 1] for ankle in ankles.values()], 0), 5)

        def place(rows):
            return (rows - (pelvis[0, 0], floor, pelvis[0, 2])) * size + (rest[0], low, rest[2])

        self.pelvis, self.ankles, stands, wanted = place(pelvis), {}, {}, {}
        widths = [abs(np.diff([one.points[limbs[side]["thigh"]][0] for side in person.SIDES])[0]) for one, limbs in ((source, own.legs), (body, who.legs))]
        across = _unit(turns[:, own.hips] @ LEFT * (1, 0, 1))
        lowest = np.min([ankle[:, 1] for ankle in ankles.values()], 0)
        for side, sign in zip(person.SIDES, (1, -1)):
            leg, other, ankle = who.legs[side], own.legs[side], ankles[side]
            ends = [one.toe(limb) for one, limb in ((body, leg), (source, other))]
            speeds = [_speed(ankle, rate) / source.leg()]
            if None not in (leg["foot"], other["foot"]) and ends[1] is not None:
                foot = turns[:, other["foot"]]
                speeds.append(_speed(ankle + foot @ (ends[1] - source.ankle(other)), rate) / source.leg())
            raised = (ankle[:, 1] - lowest) / source.leg()
            stand = _ease((WALKS - np.min(speeds, 0)) / (WALKS - STANDS)) * _ease((0.4 - raised) / 0.15)
            stands[side] = _smooth(_widest(stand, 0.06 * rate), 0.04 * rate)
            still = stands[side] > 0.5
            goal = place(ankle) + sign * (widths[1] - widths[0] * size) / 2 * _unit(_held(across, still))
            if len(speeds) > 1 and ends[0] is not None:
                longer = body.straight[leg["foot"]] @ (ends[0] - body.ankle(leg)) - size * source.straight[other["foot"]] @ (ends[1] - source.ankle(other))
                goal += _pivot(foot @ source.straight[other["foot"]].T, longer, speeds, still)
            above = hung.above(side, goal)      # a sole that stands just over the ground belongs on it
            goal[:, 1] -= _smooth(above * stands[side] * _ease(2 - above / (0.07 * body.leg())), 0.02 * rate)
            self.ankles[side] = goal
            wanted[side] = np.linalg.norm(ankle - points[:, other["thigh"]], axis=1) / source.leg() * hung.long(side)
        self.pelvis += _smooth(self._give(hung, stands, wanted), 0.1 * rate)
        for side, stand in stands.items():
            free = self.pelvis + hung.hips[side] + hung.thighs[side] + hung.shins[side]
            goal = free + stand[:, None] * (self.ankles[side] - free)
            goal[:, 1] += _smooth(np.maximum(0, -hung.above(side, goal)), 0.02 * rate)
            hip = self.pelvis + hung.hips[side]
            away = np.minimum(np.linalg.norm(goal - hip, axis=1), hung.long(side))
            self.ankles[side] = hip + _unit(goal - hip) * _smooth(away, 0.02 * rate)[:, None]       # evenly, or a knee that is almost straight snaps
        if not travel:
            drift = _calm(self.pelvis * (1, 0, 1), rate / 2) - rest * (1, 0, 1)
            self.pelvis = self.pelvis - drift
            self.ankles = {side: goal - drift for side, goal in self.ankles.items()}

    def _give(self, hung, stands, wanted):
        """How far the hips have to move so that each leg that stands is as long as the recorded one. Bent knees can give way themselves."""
        moved = np.zeros_like(self.pelvis)
        for turn in range(4):
            rows, sides = np.tile(0.1 * np.eye(3), (len(moved), 1, 1)), np.zeros_like(moved)
            for side, stand in stands.items():
                way = self.ankles[side] - self.pelvis - moved - hung.hips[side]
                away = np.linalg.norm(way, axis=1)
                if turn == 0:
                    stands = {**stands, side: stand * _ease((np.maximum(away, wanted[side]) / hung.long(side) - 0.9) / 0.07)}
                ways = _unit(way)
                rows += stands[side][:, None, None] * ways[:, :, None] * ways[:, None, :]
                sides += (stands[side] * (away - wanted[side]))[:, None] * ways
            moved += np.linalg.solve(rows, sides[..., None])[..., 0]
        return moved


def _ankle(source, leg, turns, points):
    if leg["foot"] is not None and not leg["loose"]:
        return points[:, leg["foot"]]
    return points[:, leg["shin"]] + turns[:, leg["shin"]] @ (source.ankle(leg) - source.points[leg["shin"]])


def _speed(points, rate):
    if len(points) < 3:
        return np.zeros(len(points))
    return np.linalg.norm(np.gradient(_smooth(points, 0.02 * rate), axis=0), axis=1) * rate


def _ease(share):
    share = np.clip(share, 0, 1)
    return share ** 2 * (3 - 2 * share)


def _smooth(rows, width):
    """Each moment mixed with its neighbours. width is how many moments that reaches."""
    reach = int(np.ceil(3 * width))
    if width < 0.2 or len(rows) < 2:
        return rows
    weights = np.exp(-(np.arange(-reach, reach + 1) / width) ** 2 / 2)
    full = np.convolve(np.ones(len(rows)), weights)[reach:reach + len(rows)]
    flat = rows.reshape(len(rows), -1)
    return np.stack([np.convolve(row, weights)[reach:reach + len(rows)] / full for row in flat.T], 1).reshape(rows.shape)


def _held(ways, still):
    """These values, but steady while a foot stands, and changing evenly from one stand to the next."""
    edges = np.flatnonzero(np.diff(np.r_[False, still, False].astype(int))).reshape(-1, 2)
    if not len(edges):
        return ways
    spots = np.stack([edges[:, 0], edges[:, 1] - 1], 1).ravel()
    rows = np.repeat([ways[first:last].mean(0) for first, last in edges], 2, 0)
    moments = np.arange(len(ways))
    after = np.searchsorted(spots, moments).clip(1, len(spots) - 1)
    share = _ease((moments - spots[after - 1]) / np.maximum(1, spots[after] - spots[after - 1]))[:, None]
    return rows[after - 1] * (1 - share) + rows[after] * share


def _pivot(foot, longer, speeds, still):
    """How much further the ankle has to go when a foot of another length turns or rolls on its toes, so that these stay where they are."""
    front = foot @ FRONT
    flat = _facing(np.cross(UP, front * (1, 0, 1)))
    rise = _ease(-front[:, 1] / 0.1) * ((flat - foot) @ longer)[:, 1]
    on_toes = _ease((speeds[0] / (speeds[0] + speeds[1] + 1e-9) - 0.3) / 0.4)
    steps = np.diff(foot @ longer, axis=0) * ((on_toes[1:] + on_toes[:-1]) / 2)[:, None]
    way = -np.concatenate([np.zeros((1, 3)), np.cumsum(steps, 0)])
    return (way - _held(way, still)) * (1, 0, 1) + rise[:, None] * UP


def _widest(rows, width):
    """The highest value around each moment."""
    return np.max([np.interp(np.arange(len(rows)) + step, np.arange(len(rows)), rows) for step in np.linspace(-width, width, 5)], 0)


def _calm(rows, width):
    """The way without its small swings: a straight line through what is near each moment."""
    count = np.arange(len(rows))
    reach = int(np.ceil(4 * width))
    calmed = np.empty_like(rows)
    for moment in count:
        near = count[max(0, moment - reach):moment + reach + 1] - moment
        weight = np.exp(-(near / width) ** 2 / 2)
        total, lean, spread = weight.sum(), (weight * near).sum(), (weight * near ** 2).sum()
        own = rows[near + moment]
        across = total * spread - lean ** 2
        calmed[moment] = (spread * (weight @ own) - lean * ((weight * near) @ own)) / across if across > 1e-9 else weight @ own / total
    return calmed


class _Rig:
    """The bones of a character while it moves: how they are turned and where that puts them."""

    def __init__(self, model, body, facing, moved, missing):
        self.model, self.body, self.facing, self.moved, self.places = model, body, facing, dict(moved), {}
        for bone in [*moved, *missing]:         # what lies between two moved bones, or has nothing to follow, keeps to its holder
            for between in model.way(bone)[::-1]:
                if between not in self.moved and any(above in self.moved for above in model.way(between)[1:]):
                    self.moved[between] = self.moved[model.holders[between]] @ np.linalg.inv(body.turns[model.holders[between]]) @ body.turns[between]

    def _reach(self, first, last):
        """From one bone to another that hangs on it, seen from the first."""
        way, end = [], last
        while end != first:
            way.append(end)
            end = self.model.holders[end]
        total, turn = np.zeros(3), np.eye(3)
        for bone in way[::-1]:
            holder = self.model.holders[bone]
            step = self.model.places[bone][:3, 3] - self.model.places[holder][:3, 3]
            total = total + turn @ np.linalg.inv(_turn(self.model.places[holder])) @ step
            turn = turn @ np.linalg.inv(self.body.turns[holder]) @ self.body.turns[bone]
        return total

    def stand(self, who, hung, ways):
        """Put the body where it belongs and bend the legs until the feet are, too."""
        middle = ways.pelvis - self.moved[who.hips] @ hung.middle
        self.places[who.hips] = middle
        for side, leg in who.legs.items():
            knee_axis = self.moved[leg["thigh"]] @ np.linalg.inv(self.body.turns[leg["thigh"]]) @ self.body.straight[leg["thigh"]].T @ LEFT
            one, two, ankle = _bend(ways.pelvis + hung.hips[side], hung.thighs[side], hung.shins[side], ways.ankles[side], knee_axis)
            for bone, turn in ((leg["thigh"], one), (leg["shin"], two)):
                self.moved[bone] = turn @ self.moved[bone]
                for between in self.model.family(bone):         # the parts of a bone that is cut in two
                    if between in self.moved and between != bone and self._keeps(between, bone, who):
                        self.moved[between] = turn @ self.moved[between]
            if leg["foot"] is not None and leg["loose"]:
                away = self.body.points[leg["foot"]] - self.body.ankle(leg)
                self.places[leg["foot"]] = ankle + self.moved[leg["foot"]] @ np.linalg.inv(self.body.turns[leg["foot"]]) @ away

    def _keeps(self, between, bone, who):
        """Whether a bone just goes along with this one, without a part of its own in between."""
        parts = {part for _, _, limb in who.limbs() for part in limb.values() if isinstance(part, int)}
        for one in self.model.way(between):
            if one == bone:
                return True
            if one in parts:
                return False
        return False

    def tracks(self, who):
        """Turns and places of each moved node, seen from the node that holds it."""
        found = {}
        for node, turns in self.moved.items():
            holder = self.model.holders[node]
            if holder in self.moved:
                above = self.moved[holder]
            else:
                above = self.facing.T @ _turn(self.model.places[holder]) if holder >= 0 else self.facing.T
            signs = np.sign(self.model.json["nodes"][node].get("scale", [1, 1, 1]))
            local = np.linalg.inv(above) @ turns * np.where(signs == 0, 1, signs)
            if (np.linalg.det(local) < 0.9).any():
                raise Problem("model.skewed", f"the bone {self.model.json['nodes'][node].get('name', node)!r} of this model is squeezed or mirrored unevenly",
                              "apply the scale of the skeleton in a 3D program and export it again")
            spots = None
            if node in self.places:
                spots = self.places[node] @ self.facing.T
                if holder >= 0:
                    back = np.linalg.inv(self.model.places[holder])
                    spots = spots @ back[:3, :3].T + back[:3, 3]
            found[node] = _quaternions(local), spots
        return found


class _Hung:
    """The legs of a character in the recorded pose: for each side the way from the middle between the hips to the hip, to the knee and to the ankle."""

    def __init__(self, rig, who):
        self.body, moved, body = rig.body, rig.moved, rig.body
        self.who = who
        legs = {side: rig._reach(who.hips, leg["thigh"]) for side, leg in who.legs.items()}
        self.middle = np.mean(list(legs.values()), 0)
        self.hips, self.thighs, self.shins, self.soles = {}, {}, {}, {}
        for side, leg in who.legs.items():
            joined = leg["foot"] is not None and not leg["loose"]
            shin = rig._reach(leg["shin"], leg["foot"]) if joined else np.linalg.inv(body.turns[leg["shin"]]) @ (body.ankle(leg) - body.points[leg["shin"]])
            self.hips[side] = moved[who.hips] @ (legs[side] - self.middle)
            self.thighs[side], self.shins[side] = moved[leg["thigh"]] @ rig._reach(leg["thigh"], leg["shin"]), moved[leg["shin"]] @ shin
            self.soles[side] = list(self._sole(rig, leg, body.soles.get(side, [])))

    def long(self, side):
        """The length of this leg."""
        return float(np.linalg.norm(self.thighs[side][0]) + np.linalg.norm(self.shins[side][0]))

    def _sole(self, rig, leg, soles):
        """How far each point of the sole is below the ankle at each moment, and how far it may be."""
        if leg["foot"] is None:
            return
        ankle, foot, toes = self.body.ankle(leg), leg["foot"], leg["toes"]
        if not soles and toes is not None:      # the surface is not shown, so the joints have to do
            end = self.body.points[toes]
            soles = [(foot, np.array([end, ankle * (1, 0, 1) + end * (0, 1, 0)]))]
        ground = min((points[:, 1].min() for _, points in soles), default=0)
        turn = lambda bone: rig.moved[bone] @ np.linalg.inv(self.body.turns[bone])  # noqa: E731
        for bone, points in soles:
            joint = self.body.points[toes] if bone == toes else ankle
            above = turn(foot) @ (joint - ankle) if bone == toes else np.zeros((1, 3))
            yield above[:, 1:2] + turn(bone)[:, 1] @ (points - joint).T, ground

    def above(self, side, ankles):
        """How far the sole would be above the ground if the ankle was there."""
        if not self.soles[side]:
            return np.zeros(len(ankles))
        return np.min([ankles[:, 1] + below.min(1) - ground for below, ground in self.soles[side]], 0)


def _bend(hip, thigh, shin, goal, knee_axis):
    """How far to turn a thigh and a shin, given as ways from joint to joint, so that the ankle comes as close to its goal as the leg allows."""
    long, longer = np.linalg.norm(thigh, axis=-1), np.linalg.norm(shin, axis=-1)
    one, two = _unit(thigh), _unit(shin)
    way = goal - hip
    away = np.linalg.norm(way, axis=-1)
    whole = long + longer
    begins, rest = 0.997 * whole, 0.0029 * whole
    away = np.where(away > begins, begins + rest * (1 - np.exp(-(away - begins) / rest)), away)      # slow down before the leg is straight, or the knee snaps
    away = np.maximum(away, np.abs(long - longer) * 1.001 + 1e-9)
    towards = np.where(np.linalg.norm(way, axis=-1, keepdims=True) > 1e-9, _unit(way), _unit(thigh + shin))
    # The knee stays in the plane in which it bends now. A straight leg shows none; then it bends as knees do.
    axis = np.cross(one, two) + 0.15 * knee_axis
    across = _unit(axis - (axis * towards).sum(-1, keepdims=True) * towards)
    cos = ((long ** 2 + away ** 2 - longer ** 2) / (2 * long * away)).clip(-1, 1)[:, None]
    new = towards * cos - np.cross(across, towards) * np.sqrt(1 - cos ** 2)
    knee = hip + new * long[:, None]
    ankle = hip + towards * away[:, None]
    other = _unit(ankle - knee)
    return _frame(new, across) @ np.swapaxes(_frame(one, axis), -1, -2), _frame(other, across) @ np.swapaxes(_frame(two, axis), -1, -2), ankle


def _frame(way, axis):
    side = _unit(axis - (axis * way).sum(-1, keepdims=True) * way)
    return np.stack([way, side, np.cross(way, side)], -1)


# --- arithmetic --------------------------------------------------------------------------------------------------------------------------------


def _unit(rows):
    size = np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / np.where(size > 1e-12, size, 1)


def _turn(places):
    """Only the turn in these places, without size. A mirrored bone keeps its directions."""
    turns = np.asarray(places, float)[..., :3, :3]
    return turns / np.linalg.norm(turns, axis=-2, keepdims=True).clip(1e-30)


def _facing(left, up=UP):
    """The directions left, up and front as columns, for someone whose left side is there."""
    left = _unit(left - (left @ up)[..., None] * up)
    return np.stack([left, np.broadcast_to(up, left.shape), np.cross(left, up)], -1)


def _between(one, two):
    """The shortest turn from one direction to another."""
    one, two = _unit(np.asarray(one, float)), _unit(np.asarray(two, float))
    axis, cos = np.cross(one, two), float(one @ two)
    if cos < -0.999999:         # any way round is as short; go around the front
        axis = _unit(np.cross(one, FRONT if abs(one @ FRONT) < 0.9 else UP))
        return 2 * np.outer(axis, axis) - np.eye(3)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + cross + cross @ cross / (1 + cos)


def _quaternions(turns):
    """x, y, z, w for each turn, next to each other without jumps."""
    m = np.asarray(turns, float)
    trace = np.einsum("...ii", m)
    four = np.stack([1 + 2 * m[..., 0, 0] - trace, 1 + 2 * m[..., 1, 1] - trace, 1 + 2 * m[..., 2, 2] - trace, 1 + trace], -1)
    which = four.argmax(-1)
    xy, xz, yz = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    x, y, z = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    table = np.stack([np.stack([four[..., 0], xy, xz, x], -1), np.stack([xy, four[..., 1], yz, y], -1),
                      np.stack([xz, yz, four[..., 2], z], -1), np.stack([x, y, z, four[..., 3]], -1)], -2)
    rows = _unit(np.take_along_axis(table, which[..., None, None], -2)[..., 0, :])
    if rows.ndim > 1:
        signs = np.sign((rows[1:] * rows[:-1]).sum(-1, keepdims=True))
        rows[1:] *= np.cumprod(np.where(signs == 0, 1, signs), 0)
    return rows


def _matrices(rows):
    x, y, z, w = np.moveaxis(_unit(rows), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _mix(one, two, share):
    """Between two turns, at an even speed. share is 0 at the first and 1 at the second."""
    way = _quaternions(np.swapaxes(one, -1, -2) @ two)
    way = np.where(way[..., 3:] < 0, -way, way)
    half = np.arccos(way[..., 3].clip(-1, 1)) * share
    return one @ _matrices(np.concatenate([_unit(way[..., :3]) * np.sin(half)[..., None], np.cos(half)[..., None]], -1))
