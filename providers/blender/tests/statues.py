"""Makes what the tests of giving bones need: still figures of rounded parts whose joints are known exactly, and a way to bend the result.

    .cw/envs/blender/bin/python -I providers/blender/tests/statues.py
writes the figure that conformance uses. Lengths are in metres, y is up, the left side is towards x and the front towards z."""
import json
import os
import struct

import numpy as np

# The joints of the left side and of the middle. The right side mirrors the left.
JOINTS = {"Hips": (0, 1.0, 0), "Spine": (0, 1.09, 0), "Chest": (0, 1.22, 0), "Neck": (0, 1.48, 0), "Head": (0, 1.57, 0), "HeadEnd": (0, 1.82, 0),
          "UpperArm": (0.19, 1.44, 0), "LowerArm": (0.46, 1.44, 0), "Hand": (0.71, 1.44, 0), "HandEnd": (0.89, 1.44, 0),
          "UpperLeg": (0.1, 0.92, 0), "LowerLeg": (0.1, 0.5, 0), "Foot": (0.1, 0.1, 0), "Toes": (0.1, 0.04, 0.12), "ToesEnd": (0.1, 0.04, 0.2)}
SIDED = [name for name, place in JOINTS.items() if place[0]]
ARM, LEG = ("LowerArm", "Hand", "HandEnd"), ("LowerLeg", "Foot", "Toes", "ToesEnd")
# The rounded parts: from where to where, how thick at both ends, and how much flatter from front to back.
PARTS = {"trunk": ("Hips", "Neck", 0.135, 0.13, 0.75), "neck": ("Neck", "Head", 0.055, 0.055, 1), "head": ("Head", "HeadEnd", 0.1, 0.1, 1),
         "upper arm": ("UpperArm", "LowerArm", 0.055, 0.045, 1), "forearm": ("LowerArm", "Hand", 0.045, 0.032, 1), "hand": ("Hand", "HandEnd", 0.04, 0.04, 1),
         "thigh": ("UpperLeg", "LowerLeg", 0.085, 0.06, 1), "shin": ("LowerLeg", "Foot", 0.06, 0.045, 1), "foot": ("Foot", "ToesEnd", 0.045, 0.035, 1)}


def joints(arms_down=0, legs=1.0, arms=1.0, head=1.0):
    """Where the joints are, for a figure with other proportions or with its arms hanging by some degrees."""
    places = {name: np.array(place, float) for name, place in JOINTS.items()}
    for name in ARM:
        places[name] = places["UpperArm"] + (places[name] - places["UpperArm"]) * arms @ turned("z", -arms_down).T
    lower = (places["UpperLeg"][1] - places["Foot"][1]) * (1 - legs)
    for name, place in places.items():
        place[1] -= lower * (0.5 if name == "LowerLeg" else 0 if name in ("Foot", "Toes", "ToesEnd") else 1)
    places["HeadEnd"] = places["Head"] + (places["HeadEnd"] - places["Head"]) * head
    found = {name: place for name, place in places.items() if name not in SIDED}
    for side, sign in (("Left", 1), ("Right", -1)):
        found.update({side + name: places[name] * (sign, 1, 1) for name in SIDED})
    return found


def figure(places=None, head=1.0, around=12):
    """The rounded parts of a figure as {name: (points, triangles)}."""
    places, parts = places or joints(head=head), {}
    for name, (start, end, thick, thin, flat) in PARTS.items():
        for side in ("Left", "Right") if start in SIDED else ("",):
            a, b = places[side + start], places[side + end]
            if name == "head":
                thick = thin = 0.1 * head
            if name in ("hand", "foot", "head"):        # these end at the tip
                b = b - (b - a) / np.linalg.norm(b - a) * thin
            points, triangles = tube(a, b, thick, thin, around)
            parts[f"{side} {name}".strip()] = points * (1, 1, flat), triangles
    return parts


def tube(a, b, thick, thin, around=12):
    """A closed part between two places, round at both ends."""
    a, b = np.array(a, float), np.array(b, float)
    along = (b - a) / np.linalg.norm(b - a)
    across = np.cross(along, (0, 0, 1) if abs(along[2]) < 0.9 else (0, 1, 0))
    across /= np.linalg.norm(across)
    bend = np.radians([-90, -60, -30, 0])
    rings = [(a + along * thick * np.sin(up), thick * np.cos(up)) for up in bend]
    rings += [(a + (b - a) * t, thick + (thin - thick) * t) for t in (0.25, 0.5, 0.75)]
    rings += [(b + along * thin * np.sin(up), thin * np.cos(up)) for up in -bend[::-1]]
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    circle = np.outer(np.cos(turn), across) + np.outer(np.sin(turn), np.cross(along, across))
    points = np.concatenate([[rings[0][0]], *(middle + circle * size for middle, size in rings[1:-1]), [rings[-1][0]]])
    last, here = len(points) - 1, np.arange(around)
    there = (here + 1) % around
    triangles = [np.c_[np.zeros(around, int), 1 + there, 1 + here]]
    for ring in range(len(rings) - 3):
        low, high = 1 + ring * around, 1 + (ring + 1) * around
        triangles += [np.c_[low + here, low + there, high + here], np.c_[low + there, high + there, high + here]]
    high = 1 + (len(rings) - 3) * around
    triangles.append(np.c_[high + here, high + there, np.full(around, last)])
    return points, np.concatenate(triangles)


def box(low, high):
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    sides = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return np.array(low) + corners * np.subtract(high, low), np.array([three for a, b, c, d in sides for three in ((a, b, c), (a, c, d))])


def joined(parts):
    points, triangles, start = [], [], 0
    for some, corners in parts:
        points.append(some)
        triangles.append(corners + start)
        start += len(some)
    return np.concatenate(points), np.concatenate(triangles)


def turned(axis, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def save(path, parts, change=None):
    """Write {name: (points, triangles)} as GLB with one node for each. change gets the description before it is written."""
    blob, views, accessors, meshes, nodes = b"", [], [], [], []
    for name, (points, triangles) in parts.items():
        rows = []
        for values, kind, target in ((np.asarray(points, "<f4"), {"componentType": 5126, "type": "VEC3"}, 34962),
                                     (np.asarray(triangles, "<u2").reshape(-1, 1), {"componentType": 5123, "type": "SCALAR"}, 34963)):
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": values.nbytes, "target": target})
            rows.append(len(accessors))
            accessors.append({"bufferView": len(views) - 1, "count": len(values), **kind, "min": values.min(0).tolist(), "max": values.max(0).tolist()})
            blob += values.tobytes() + b"\0" * (-values.nbytes % 4)
        nodes.append({"name": name, "mesh": len(meshes)})
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": rows[0]}, "indices": rows[1]}]})
    model = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "accessors": accessors,
             "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    if change:
        blob = change(model, blob) or blob
        model["buffers"][0]["byteLength"] = len(blob)
    text = json.dumps(model, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4s4I", b"glTF", 2, 28 + len(text) + len(blob), len(text), 0x4E4F534A) + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    return path


class Opened:
    """A GLB with bones, read without any part of the tool."""

    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        length = struct.unpack_from("<I", data, 12)[0]
        self.json, self.blob = json.loads(data[20:20 + length]), data[28 + length:]
        nodes, self.above, self.world = self.json["nodes"], {}, {}
        for number, node in enumerate(nodes):
            self.above.update({child: number for child in node.get("children", [])})
        for number in range(len(nodes)):
            self.world[number] = self._place(number)
        skin = self.json["skins"][0]
        self.joints = skin["joints"]
        self.names = [nodes[number]["name"] for number in self.joints]
        self.inverse = self.values(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        self.starts = {name: self.world[number][:3, 3] for name, number in zip(self.names, self.joints)}
        self.points, self.weights, self.triangles, self.where, start = [], [], [], {}, 0
        for node in nodes:
            if "mesh" not in node:
                continue
            for primitive in self.json["meshes"][node["mesh"]]["primitives"]:
                points = self.values(primitive["attributes"]["POSITION"])
                weights = np.zeros((len(points), len(self.joints)))
                for which, share in zip(self.values(primitive["attributes"]["JOINTS_0"]).T.astype(int), self.values(primitive["attributes"]["WEIGHTS_0"]).T):
                    np.add.at(weights, (np.arange(len(points)), which), share)
                self.points.append(points)
                self.weights.append(weights)
                if "indices" in primitive:
                    self.triangles.append(self.values(primitive["indices"]).astype(int).reshape(-1, 3) + start)
                self.where.setdefault(node["name"], []).extend(range(start, start + len(points)))
                start += len(points)
        self.points, self.weights = np.concatenate(self.points), np.concatenate(self.weights)
        self.triangles = np.concatenate(self.triangles) if self.triangles else np.zeros((0, 3), int)

    def _place(self, number):
        node = self.json["nodes"][number]
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        place = np.eye(4)
        place[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        place[:3, 3] = node.get("translation", (0, 0, 0))
        return self._place(self.above[number]) @ place if number in self.above else place

    def values(self, number):
        accessor = self.json["accessors"][number]
        view = self.json["bufferViews"][accessor["bufferView"]]
        kind = np.dtype({5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[accessor["type"]]
        start, step = view.get("byteOffset", 0) + accessor.get("byteOffset", 0), view.get("byteStride", kind.itemsize * width)
        rows = [np.frombuffer(self.blob, kind, width, start + step * row) for row in range(accessor["count"])]
        return np.array(rows, float)

    def bent(self, turns=None):
        """The points after turning some bones, {name: matrix}, around the place where each begins."""
        world = {number: self.world[number].copy() for number in self.joints}
        for name, turn in (turns or {}).items():
            number = self.joints[self.names.index(name)]
            move = np.eye(4)
            move[:3, :3] = turn
            move[:3, 3] = world[number][:3, 3] - turn @ world[number][:3, 3]
            for other in self.joints:
                up = other
                while up != number and up in self.above:
                    up = self.above[up]
                if up == number:
                    world[other] = move @ world[other]
        every = np.stack([world[number] for number in self.joints]) @ self.inverse
        return np.einsum("pj,jab,pb->pa", self.weights, every, np.c_[self.points, np.ones(len(self.points))])[:, :3]


if __name__ == "__main__":
    import bpy      # joins the parts to one skin, as most figures have

    bpy.ops.wm.read_factory_settings(use_empty=True)
    shape = bpy.data.meshes.new("figure")
    some, corners = joined(figure(joints(arms_down=25), around=24).values())
    shape.from_pydata(some.tolist(), [], corners.tolist())
    thing = bpy.data.objects.new("figure", shape)
    bpy.context.collection.objects.link(thing)
    for kind, more in (("REMESH", {"mode": "VOXEL", "voxel_size": 0.014}), ("SMOOTH", {"iterations": 4}), ("DECIMATE", {"ratio": 0.09})):
        change = thing.modifiers.new(kind, kind)
        for key, value in more.items():
            setattr(change, key, value)
    made = thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    made.calc_loop_triangles()
    some, corners = np.array([point.co for point in made.vertices]), np.array([three.vertices for three in made.loop_triangles])
    fixtures = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "conformance", "fixtures", "mesh")
    print(len(some), len(corners), os.path.getsize(save(os.path.join(fixtures, "statue.glb"), {"Figure": (some, corners)})))
