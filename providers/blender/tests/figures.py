"""Makes what the tests of moving characters need: a figure of boxes with bones, and recordings whose movement is known exactly.

    .cw/envs/blender/bin/python -I providers/blender/tests/figures.py
writes the two files that conformance uses. Lengths are in metres, y is up, the left side is towards x and the front towards z."""
import json
import os
import struct

import numpy as np

SIDES = {"left": 1, "right": -1}
# Where each part of the figure begins, and the part that holds it. Those of the left side are mirrored for the right one.
MIDDLE = {"hips": (None, (0, 0.96, 0)), "spine": ("hips", (0, 1.08, 0)), "chest": ("spine", (0, 1.25, 0)), "neck": ("chest", (0, 1.5, 0)),
          "head": ("neck", (0, 1.6, 0))}
SIDE = {"thigh": ("hips", (0.1, 0.92, 0)), "shin": ("thigh", (0.1, 0.5, 0)), "foot": ("shin", (0.1, 0.09, 0)), "toes": ("foot", (0.1, 0.03, 0.13)),
        "collar": ("chest", (0.04, 1.44, 0)), "upper arm": ("collar", (0.18, 1.44, 0)), "forearm": ("upper arm", (0.46, 1.44, 0)),
        "hand": ("forearm", (0.72, 1.44, 0))}
FINGERS = {"index 1": ("hand", (0.8, 1.44, 0.02)), "index 2": ("index 1", (0.84, 1.44, 0.02)), "index 3": ("index 2", (0.87, 1.44, 0.02)),
           "thumb 1": ("hand", (0.75, 1.43, 0.04)), "thumb 2": ("thumb 1", (0.78, 1.42, 0.07)), "thumb 3": ("thumb 2", (0.8, 1.42, 0.09))}
PALM = {"index 0": ("hand", (0.74, 1.44, 0.01)), "index 1": ("index 0", FINGERS["index 1"][1])}         # some hands have a bone inside the palm
# The box around each part, from its beginning.
BOXES = {"hips": ((-0.14, -0.08, -0.09), (0.14, 0.12, 0.09)), "spine": ((-0.12, 0, -0.08), (0.12, 0.17, 0.08)), "chest": ((-0.16, 0, -0.1), (0.16, 0.25, 0.1)),
         "neck": ((-0.04, 0, -0.04), (0.04, 0.1, 0.04)), "head": ((-0.09, 0, -0.1), (0.09, 0.24, 0.12)), "thigh": ((-0.07, -0.42, -0.07), (0.07, 0, 0.07)),
         "shin": ((-0.05, -0.41, -0.05), (0.05, 0, 0.05)), "foot": ((-0.05, -0.09, -0.07), (0.05, 0, 0.13)), "toes": ((-0.05, -0.03, 0), (0.05, 0.02, 0.07)),
         "collar": ((0, -0.04, -0.04), (0.14, 0.04, 0.04)), "upper arm": ((0, -0.045, -0.045), (0.28, 0.045, 0.045)),
         "forearm": ((0, -0.035, -0.035), (0.26, 0.035, 0.035)), "hand": ((0, -0.02, -0.045), (0.09, 0.02, 0.045))}


def bones(fingers=False, legs=1.0, hips=1.0, feet=1.0, arms_down=0):
    """Each bone as (part, side), with the one that holds it and where it begins. The numbers change the build of the figure, and fingers can be
    "palm" for a hand with a bone inside the palm."""
    found = {(part, None): ((above, None) if above else None, np.array(place, float)) for part, (above, place) in MIDDLE.items()}
    more = {**PALM, **FINGERS, **PALM} if fingers == "palm" else FINGERS if fingers else {}
    for side, sign in SIDES.items():
        for part, (above, place) in {**SIDE, **more}.items():
            place = np.array(place, float)
            if "arm" in part or part == "hand" or part in FINGERS or part in PALM:      # an A-pose lets the arms hang a little
                shoulder = np.array(SIDE["upper arm"][1], float)
                place = shoulder + (place - shoulder) @ turned("z", -arms_down).T
            holder = (above, side) if above in SIDE or above in FINGERS or above in PALM else (above, None)
            found[part, side] = holder, place * (sign, 1, 1)
    up = (legs - 1) * (0.92 - 0.09)
    for (part, side), (_, place) in found.items():
        if part in ("shin", "thigh") or part not in ("foot", "toes"):
            place[1] += {"shin": (legs - 1) * (0.5 - 0.09)}.get(part, up)
        if part in ("thigh", "shin", "foot", "toes"):
            place[0] *= hips
        if part == "toes":
            place[2] *= feet
    return found


def turned(axis, degrees):
    """The turn around an axis by an angle, or by one for each moment."""
    angle = np.radians(np.asarray(degrees, float))
    c, s, o, i = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
    rows = {"x": [i, o, o, o, c, -s, o, s, c], "y": [c, o, s, o, i, o, -s, o, c], "z": [c, -s, o, s, c, o, o, o, i]}[axis]
    return np.stack(rows, -1).reshape(*angle.shape, 3, 3)


# --- the figure ---------------------------------------------------------------------------------------------------------------------------------

MIXAMO = {"hips": "Hips", "spine": "Spine", "chest": "Spine2", "neck": "Neck", "head": "Head", "thigh": "UpLeg", "shin": "Leg", "foot": "Foot",
          "toes": "ToeBase", "collar": "Shoulder", "upper arm": "Arm", "forearm": "ForeArm", "hand": "Hand", "index 0": "InHandIndex",
          **{f"index {n}": f"HandIndex{n}" for n in (1, 2, 3)}, **{f"thumb {n}": f"HandThumb{n}" for n in (1, 2, 3)}}


def mixamo(part, side):
    return "mixamorig:" + (side or "").title() + MIXAMO[part]


def corners(low, high):
    return np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * np.subtract(high, low) + low


FACES = np.array([(0, 1, 3, 0, 3, 2), (4, 6, 7, 4, 7, 5), (0, 4, 5, 0, 5, 1), (2, 3, 7, 2, 7, 6), (0, 2, 6, 0, 6, 4), (1, 5, 7, 1, 7, 3)])


class Glb:
    """Collects the parts of a GLB file."""

    def __init__(self):
        self.json, self.data = {"asset": {"version": "2.0"}, "bufferViews": [], "accessors": []}, b""

    def add(self, rows, kind, **more):
        rows = np.ascontiguousarray(rows)
        self.json["bufferViews"].append({"buffer": 0, "byteOffset": len(self.data), "byteLength": rows.nbytes})
        code = {"f": 5126, "H": 5123, "B": 5121}[rows.dtype.char]
        self.json["accessors"].append({"bufferView": len(self.json["bufferViews"]) - 1, "componentType": code, "count": len(rows), "type": kind, **more})
        self.data += rows.tobytes() + b"\0" * (-rows.nbytes % 4)
        return len(self.json["accessors"]) - 1

    def save(self, path):
        self.json["buffers"] = [{"byteLength": len(self.data)}]
        text = json.dumps(self.json).encode()
        text += b" " * (-len(text) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<4s4I", b"glTF", 2, 28 + len(text) + len(self.data), len(text), 0x4E4F534A) + text)
            f.write(struct.pack("<I4s", len(self.data), b"BIN\0") + self.data)
        return path


def figure(path, name=mixamo, turns=None, unit=1.0, lying=False, split=(), place=(0, 0, 0), start=None, **build):
    """Save the figure. name gives each bone its name; turns are how the bones are turned at rest, which should not matter; unit is how many
    metres one unit is; lying is the way many programs hold a skeleton that has z up; split cuts arms or legs in two bones."""
    file = start or Glb()
    parts = bones(**build)
    nodes, meshes = file.json.setdefault("nodes", []), file.json.setdefault("meshes", [])
    first = len(nodes)
    size = 1 / unit
    holder = np.eye(4)          # what holds the skeleton: a size and a turn
    holder[:3, :3] = (turned("x", -90) if lying else np.eye(3)) / size
    holder[:3, 3] = place
    nodes.append({"name": "Armature", "children": [], "scale": [unit] * 3, "rotation": [-np.sqrt(0.5), 0, 0, np.sqrt(0.5)] if lying else [0, 0, 0, 1],
                  "translation": list(place)})
    places, number = {}, {}
    for bone, (above, point) in parts.items():
        world = np.eye(4)
        world[:3, :3] = turns(bone) if turns else np.eye(3)
        world[:3, 3] = point
        world[:3, :3] /= size
        world[:3, 3] += place
        places[bone] = world
        if bone[0] in split:        # the first half keeps the joint, the second begins in the middle and carries what follows
            after = next(end for end, (up, _) in parts.items() if up == bone)
            half = world.copy()
            half[:3, 3] = (point + parts[after][1]) / 2 + place
            places[bone + ("half",)] = half
    for bone, world in places.items():
        above = bone[:2] if len(bone) > 2 else parts[bone][0]
        if above and above + ("half",) in places and len(bone) == 2:
            above += ("half",)
        local = np.linalg.inv(places[above] if above else holder) @ world
        number[bone] = len(nodes)
        nodes.append({"name": name(*bone[:2]) + (".001" if len(bone) > 2 else ""), "translation": local[:3, 3].tolist(),
                      "rotation": quaternion(local[:3, :3]).tolist()})
        nodes[number[above] if above else first].setdefault("children", []).append(number[bone])
    points, joints, order = [], [], []
    for bone in places:
        low, high = BOXES.get(bone[0], ((-0.01, -0.01, -0.01), (0.03, 0.01, 0.01)))
        low, high = np.array(low), np.array(high)
        if bone[0] == "foot":
            high[2] *= build.get("feet", 1)
        box = corners(low, high)
        if bone[0] in ("thigh", "shin"):
            box[:, 1] *= build.get("legs", 1)
        if bone[0] in ("collar", "upper arm", "forearm", "hand", *FINGERS, *PALM):
            box = box @ (turned("z", -build.get("arms_down", 0)) if bone[0] != "collar" else np.eye(3)).T * (SIDES[bone[1]], 1, 1)
        order.append((FACES + 8 * len(points)).ravel())
        points.append(box + parts[bone[:2]][1] + place)
        joints += [list(places).index(bone)] * 8
    points = np.concatenate(points).astype("<f4")
    inverse = np.array([np.linalg.inv(world).T for world in places.values()]).astype("<f4")
    used = np.zeros((len(points), 4), np.uint8)
    used[:, 0] = joints
    weights = np.zeros((len(points), 4), "<f4")
    weights[:, 0] = 1
    names = {"POSITION": file.add(points, "VEC3", min=points.min(0).tolist(), max=points.max(0).tolist()), "JOINTS_0": file.add(used, "VEC4"),
             "WEIGHTS_0": file.add(weights, "VEC4")}
    file.json.setdefault("materials", [{"name": "clay", "pbrMetallicRoughness": {"baseColorFactor": [0.95, 0.45, 0.2, 1], "metallicFactor": 0}}])
    meshes.append({"primitives": [{"attributes": names, "indices": file.add(np.concatenate(order).astype("<u2")[:, None], "SCALAR"), "material": 0}]})
    file.json.setdefault("skins", []).append({"joints": [number[bone] for bone in places], "inverseBindMatrices": file.add(inverse.reshape(-1, 16), "MAT4")})
    nodes.append({"name": "Figure", "mesh": len(meshes) - 1, "skin": len(file.json["skins"]) - 1})
    scene = file.json.setdefault("scenes", [{"nodes": []}])[0]["nodes"]
    scene += [first, len(nodes) - 1]
    file.json["scene"] = 0
    file.number = number
    if path:
        file.save(path)
    return file


def turn_of(rotation):
    """The turn that x, y, z and w stand for, or one for each row of them."""
    x, y, z, w = np.moveaxis(rotation / np.linalg.norm(rotation, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def quaternion(turn):
    """The way back."""
    turn = turn / np.linalg.norm(turn, axis=0)
    values, vectors = np.linalg.eigh(np.array([[turn[0, 0] - turn[1, 1] - turn[2, 2], 0, 0, 0],
                                               [turn[1, 0] + turn[0, 1], turn[1, 1] - turn[0, 0] - turn[2, 2], 0, 0],
                                               [turn[2, 0] + turn[0, 2], turn[2, 1] + turn[1, 2], turn[2, 2] - turn[0, 0] - turn[1, 1], 0],
                                               [turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1], np.trace(turn)]]) / 3)
    return vectors[:, -1]


# --- the recordings -----------------------------------------------------------------------------------------------------------------------------


def legs_to(hip, ankle, long=(0.42, 0.41)):
    """How thigh and shin are turned forwards, in degrees, for an ankle straight in front of, below or behind the hip."""
    way = ankle - hip
    away = np.linalg.norm(way[:, 1:], axis=1).clip(max=sum(long) * 0.9999)
    lean = np.degrees(np.arctan2(way[:, 2], -way[:, 1]))
    at_hip = np.degrees(np.arccos((long[0] ** 2 + away ** 2 - long[1] ** 2) / (2 * long[0] * away)))
    at_knee = 180 - np.degrees(np.arccos((long[0] ** 2 + long[1] ** 2 - away ** 2) / (2 * long[0] * long[1])))
    return lean + at_hip, lean + at_hip - at_knee


def walk(seconds=3.0, fps=60, stride=0.44, pace=0.5, roll=30):
    """Someone who walks straight on. Each foot stands exactly still for a pace and more, and rolls over its toes before it leaves the ground.
    Returns how each bone is turned at each moment, where the hips are, and when each foot stands."""
    parts, times = bones(), np.arange(int(seconds * fps) + 1) / fps
    turns, stands = {}, {}
    hips = np.stack([np.zeros(len(times)), 0.885 + 0.012 * np.cos(4 * np.pi * times / (2 * pace)), stride * times / pace], 1)
    for side, sign in SIDES.items():
        round_ = times / (2 * pace) + (0 if sign > 0 else 0.5)         # one round is a step with each foot
        number, share = np.floor(round_), round_ % 1
        swing = ((share - 0.6) / 0.4).clip(0, 1)
        ease = swing ** 2 * (3 - 2 * swing)
        pitch = roll * (np.sin(np.pi / 2 * ((share - 0.35) / 0.25).clip(0, 1)) ** 2 - ease)
        start = 0 if sign > 0 else 0.5
        toe = np.stack([np.full(len(times), sign * 0.1), 0.03 + 0.1 * np.sin(np.pi * swing) ** 2,
                        (number - start + ease) * 2 * stride + 0.3 * 2 * stride - 0.02 + 0.13], 1)
        foot = turned("x", pitch)
        ankle = toe - np.einsum("tij,j->ti", foot, parts["toes", side][1] - parts["foot", side][1])
        thigh, shin = legs_to(hips + (parts["thigh", side][1] - parts["hips", None][1]), ankle)
        turns.update({("thigh", side): turned("x", -thigh), ("shin", side): turned("x", -shin), ("foot", side): foot,
                      ("toes", side): turned("x", 0 * times)})
        back = -20 * np.sin(2 * np.pi * round_)
        arm = turned("x", back) @ turned("z", -75 * sign)
        turns.update({("upper arm", side): arm, ("forearm", side): turned("x", back - 20) @ turned("z", -80 * sign)})
        turns["hand", side] = turns["forearm", side]
        stands[side] = share < 0.6
    turns["chest", None] = turned("y", 6 * np.sin(np.pi * times / pace))
    return turns, hips, stands


def jump(seconds=2.0, fps=60, high=0.4):
    """Someone who bends the knees, jumps up and lands on the same spot."""
    times = np.arange(int(seconds * fps) + 1) / fps
    share = ((times - 0.8) / 0.55).clip(0, 1)
    air = 4 * high * share * (1 - share)
    bend = 0.18 * np.exp(-((times - 0.55) / 0.13) ** 2) + 0.15 * np.exp(-((times - 1.5) / 0.1) ** 2)
    hips = np.stack([0 * times, 0.955 - bend + air, 0 * times], 1)
    parts, turns = bones(), {}
    for side, sign in SIDES.items():
        ankle = np.tile(parts["foot", side][1], (len(times), 1)) + air[:, None] * (0, 1, 0)
        thigh, shin = legs_to(hips + (parts["thigh", side][1] - parts["hips", None][1]), ankle)
        turns.update({("thigh", side): turned("x", -thigh), ("shin", side): turned("x", -shin), ("foot", side): turned("x", 0 * times),
                      ("upper arm", side): turned("z", sign * (-75 + 120 * share * (1 - share) * 4))})
    return turns, hips, {side: air == 0 for side in SIDES}


def bvh(path, movement, name=None, fps=60, unit=0.01, turn=np.eye(3), still=False, fingers=False):
    """Save a movement as BVH. turn turns the whole scene, still puts a T-pose in front, as many recordings have it."""
    turns, hips, _ = movement
    parts, count = bones(fingers=fingers), len(hips)
    name = name or (lambda part, side: mixamo(part, side).split(":")[1])
    holds = {}
    for bone, (above, _) in parts.items():
        holds.setdefault(above, []).append(bone)
    whole, lines, rows = {}, ["HIERARCHY"], []

    def write(bone, depth):
        above, point = parts[bone]
        tab = "\t" * depth
        offset = turn @ (point - (parts[above][1] if above else point)) / unit
        lines.extend([f"{tab}{'JOINT' if above else 'ROOT'} {name(*bone)}", tab + "{", f"{tab}\tOFFSET {offset[0]:.5f} {offset[1]:.5f} {offset[2]:.5f}",
                      f"{tab}\tCHANNELS {3 if above else 6} {'' if above else 'Xposition Yposition Zposition '}Zrotation Xrotation Yrotation"])
        before = whole[above] if above else np.tile(np.eye(3), (count, 1, 1))
        whole[bone] = turns.get(bone, before)
        local = turn @ np.swapaxes(before, 1, 2) @ whole[bone] @ turn.T
        if not above:
            rows.append(hips @ turn.T / unit)
        x = np.arcsin(local[:, 2, 1].clip(-1, 1))
        rows.append(np.degrees(np.stack([np.arctan2(-local[:, 0, 1], local[:, 1, 1]), x, np.arctan2(-local[:, 2, 0], local[:, 2, 2])], 1)))
        for other in holds.get(bone, []):
            write(other, depth + 1)
        if bone not in holds:
            low, high = BOXES.get(bone[0], ((0, 0, 0), (0.02, 0, 0)))
            end = {"head": (0, 0.2, 0), "toes": (0, 0, 0.07)}.get(bone[0], (high[0] * SIDES.get(bone[1], 1), 0, 0))
            end = turn @ np.array(end, float) / unit
            lines.extend([tab + "\tEnd Site", tab + "\t{", f"{tab}\t\tOFFSET {end[0]:.5f} {end[1]:.5f} {end[2]:.5f}", tab + "\t}"])
        lines.append(tab + "}")

    write(("hips", None), 0)
    rows = np.concatenate(rows, 1)
    if still:
        first = np.zeros(rows.shape[1])
        first[:3] = turn @ parts["hips", None][1] / unit
        rows = np.concatenate([first[None], rows])
    lines += ["MOTION", f"Frames: {len(rows)}", f"Frame Time: {1 / fps:.7f}"]
    lines += [" ".join(f"{value:.4f}".rstrip("0").rstrip(".") for value in row) for row in rows]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "conformance", "fixtures")
    figure(os.path.join(FIXTURES, "mesh", "figure.glb"), legs=0.8, feet=1.3)
    bvh(os.path.join(FIXTURES, "animation", "walk.bvh"), walk(2.0, 30), fps=30)
