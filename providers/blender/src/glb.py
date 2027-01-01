"""Read a glTF or GLB file, give its triangles new texture coordinates and pictures, and leave all else as it is."""
import base64
import collections
import copy
import functools
import itertools
import json
import os
import re
import struct
import sys
from urllib.parse import unquote_to_bytes

import numpy as np

KINDS = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
TRIANGLES, STRIP, FAN = 4, 5, 6
PACKED = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression")
# Nobody sees a movement smaller than this: a share of the model's longest side, degrees, a share of the scale.
STILL_MOVE, STILL_TURN, STILL_SCALE = 1e-4, 0.1, 0.001
UNMOVED = {"translation": (0, 0, 0), "rotation": (0, 0, 0, 1), "scale": (1, 1, 1)}     # for a node that is silent
# Extensions in which every number that points to a picture or to data is found below. Others may hold more of them.
KNOWN = ("EXT_texture_webp", "EXT_texture_avif", "EXT_mesh_gpu_instancing")
VARIANTS, OLD_KIND = "KHR_materials_variants", "KHR_materials_pbrSpecularGlossiness"
GLASS = "KHR_materials_transmission"
LAMP = "KHR_materials_emissive_strength"
MOST_POWER = float(np.finfo(np.float32).max)        # of a lamp: other programs read it as a number of 32 bits

# What the format says where a material is silent, so saying it as well sets no material apart.
SILENT = {"alphaMode": "OPAQUE", "doubleSided": False, "alphaCutoff": 0.5, "emissiveFactor": [0, 0, 0], "extras": {}}
# In what two materials can differ after a bake, in words for the user. An extension has its own name.
WORDS = {"alphaCutoff": "where a cut-out is cut", "doubleSided": "one- or two-sided",
         "normalTexture": "bumps that keep their old picture", "emissiveTexture": "the glow",
         "emissiveFactor": "the glow", LAMP: "the glow", "extras": "notes"}

# What a material says about its surface besides its colour. With glossy, the old kind of material, rough and shine tell
# how glossy it is instead. shine and shade point to pictures or are None, cutoff is None unless it cuts holes.
# passes is the share of the light that goes through it as through glass, and glass a picture for that or None.
# bumps and glow point to pictures or are None, and height is the scale of the bumps. light is what the picture of the
# glow is multiplied by, and power the strength that stays in the material, or None where the file names none.
Matter = collections.namedtuple("Matter", "rough metal strength shine shade glossy cutoff passes glass "
                                          "bumps height glow light power")


class Unreadable(ValueError):
    """Say what is wrong with the file, and which kind of problem it is."""

    def __init__(self, message, code="model.unreadable", fix="export it again, best as glb"):
        super().__init__(message)
        self.code, self.fix = code, fix


class Part:
    """The triangles of one primitive: the points they use, the point at each corner, and where the first copy of the part stands.

    mesh is the number of the mesh that the part belongs to. Many parts can share one long list of points, so each
    remembers only which ones are its own."""

    def __init__(self, primitive, corners, points, place, mesh):
        self.primitive, self.place, self.mesh = primitive, place, mesh
        self.own, corners = np.unique(corners, return_inverse=True)
        self.corners, self.points = corners.reshape(-1, 3), points[self.own]


class Model:
    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        block = None
        if data[:4] == b"glTF":
            if len(data) < 20 or len(data) < struct.unpack_from("<I", data, 8)[0]:
                raise Unreadable("this GLB file is damaged or was cut short", fix="download or export it again")
            length = struct.unpack_from("<I", data, 12)[0]
            rest = data[20 + length:]
            block = rest[8:8 + struct.unpack_from("<I", rest)[0]] if len(rest) >= 8 and rest[4:8] == b"BIN\0" else None
            data = data[20:20 + length]
        self.json = json.loads(data)
        if not isinstance(self.json, dict):
            raise Unreadable("this file does not describe a model")
        if any(name in self.json.get("extensionsUsed", []) for name in PACKED):
            raise Unreadable("this model is packed with mesh compression, which cannot be opened here", "model.compressed",
                             "export it again without mesh compression")
        self.buffers = [block if "uri" not in buffer else self._inside(buffer["uri"]) for buffer in self.json.get("buffers", [])]
        for buffer, content in zip(self.json.get("buffers", []), self.buffers):
            if content is None or len(content) < buffer["byteLength"]:
                raise Unreadable("a part of the data of this model is missing", fix="download or export it again")
        for image in self.json.get("images", []):
            if "uri" in image:
                self._inside(image["uri"])
        self.occlusion = True       # with False, matter says nothing of the pictures that the file has of it
        self.shaded = True          # with False, matter says nothing of glass, which only a fresh shade looks through
        self.parts = self._parts()

    @staticmethod
    def _inside(uri):
        found = re.match(r"data:[^,]*?(;base64)?,", uri)
        if not found:
            raise Unreadable(f"the model needs {uri[:80]}, a file next to it", "model.missing-files", "export it as glb, which holds everything inside")
        content = uri[found.end():]
        return base64.b64decode(unquote_to_bytes(content)) if found[1] else unquote_to_bytes(content)

    def _view(self, number):
        view = self.json["bufferViews"][number]
        start = view.get("byteOffset", 0)
        content = self.buffers[view["buffer"]][start:start + view["byteLength"]]
        if len(content) < view["byteLength"]:
            raise Unreadable("a part of the data of this model is missing", fix="download or export it again")
        return content

    def raw(self, number):
        """The values of an accessor as they are stored, one row for each element."""
        accessor = self.json["accessors"][number]
        kind, width = np.dtype(KINDS[accessor["componentType"]]), WIDTHS[accessor["type"]]
        rows = self._rows(accessor, _whole(accessor["count"]), kind, width)
        if "sparse" in accessor:
            sparse = accessor["sparse"]
            count, rows = _whole(sparse["count"]), rows.copy()
            where = self._rows(sparse["indices"], count, np.dtype(KINDS[sparse["indices"]["componentType"]]), 1).ravel()
            if ((where < 0) | (where >= len(rows))).any():      # below zero would count from the end without a word
                raise Unreadable("a list in this model is shorter than it says", fix="download or export it again")
            rows[where] = self._rows(sparse["values"], count, kind, width)
        return rows

    def _rows(self, source, count, kind, width):
        if "bufferView" not in source:
            return np.zeros((count, width), kind)
        size = kind.itemsize * width
        step = self.json["bufferViews"][source["bufferView"]].get("byteStride", size)
        content = np.frombuffer(self._view(source["bufferView"]), np.uint8, offset=source.get("byteOffset", 0))
        if count and len(content) < step * (count - 1) + size:
            raise Unreadable("a list in this model is shorter than it says", fix="download or export it again")
        rows = np.lib.stride_tricks.as_strided(content, (count, size), (step, 1), writeable=False)
        return np.ascontiguousarray(rows).view(kind).reshape(count, width)

    def values(self, number):
        rows, accessor = self.raw(number), self.json["accessors"][number]
        if not accessor.get("normalized") or rows.dtype.kind == "f":
            return rows.astype(np.float64)
        return np.maximum(rows / np.iinfo(rows.dtype).max, -1.0)

    def _places(self):
        """Where the first copy of each mesh stands. One that bones place has no place of its own."""
        first = {mesh: copies[0] for mesh, copies in self.stands().items()}
        return {mesh: np.eye(4) if held else place for mesh, (place, held, _) in first.items()}

    def stands(self, shown=False):
        """For each mesh every node that shows the mesh: where the node stands, whether bones place it instead, and its
        number.

        With shown, only the nodes in the scene that the file opens with."""
        nodes, scenes, copies, inside = self.json.get("nodes", []), self.json.get("scenes"), {}, {}
        # A file without scenes does not say what to show, so everything counts.
        opened = set(scenes[self.json.get("scene", 0)].get("nodes", []) if shown and scenes else range(len(nodes)))
        for number, above, place in self._downwards():
            node, inside[number] = nodes[number], inside.get(above) or number in opened
            if "mesh" in node and inside[number]:
                copies.setdefault(node["mesh"], []).append((place, "skin" in node, number))
        return copies

    def _downwards(self):
        """Every node, each after the one above it: its number, that of the one above or None, and where it stands."""
        nodes = self.json.get("nodes", [])
        below = {child for node in nodes for child in node.get("children", [])}
        waiting = [(number, None, np.eye(4)) for number in range(len(nodes)) if number not in below][::-1]
        seen = set()
        while waiting:
            number, above, place = waiting.pop()
            if number in seen:
                raise Unreadable("the parts of this model are fastened to each other in a circle")
            seen.add(number)
            place = place @ _matrix(nodes[number])
            yield number, above, place
            waiting += [(child, number, place) for child in reversed(nodes[number].get("children", []))]

    def groups(self):
        """For each node the nearest one, itself or above it, that a movement turns, moves or scales, or None.

        Parts that go with different nodes can come apart, so none may leave its shade on another. Only parts below one
        node that moves are known to stay together: those that move alike, each by a node of its own, count as apart."""
        groups, moves = dict.fromkeys(range(len(self.json.get("nodes", [])))), collections.defaultdict(list)
        for movement in self.json.get("animations", []):
            for channel in movement.get("channels", []):
                target = channel.get("target", {})      # a file names a value in one of two ways
                pointer = (target.get("extensions", {}).get("KHR_animation_pointer", {}).get("pointer")
                           or f"/nodes/{_whole(target.get('node'))}/{target.get('path')}")
                named = re.fullmatch(f"/nodes/([0-9]+)/({'|'.join(UNMOVED)})", pointer)
                if named:
                    moves[int(named[1])].append((named[2], movement["samplers"], channel.get("sampler")))
        if not moves:
            return groups
        shown, corners, places = self.stands(shown=True), [], {None: np.eye(4)}
        for part in self.parts:
            for place, held, _ in shown.get(part.mesh, []):
                if not held and abs(np.linalg.det(place[:3, :3])) > 0:      # pressed flat, it shows nothing
                    stood = part.points @ place[:3, :3].T + place[:3, 3]
                    corners += [stood.min(0), stood.max(0)]
        size = np.ptp(corners, axis=0).max() if corners else 0
        for number, above, place in self._downwards():
            places[number] = place
            moved = any(self._moves(number, *move, places[above], size) for move in moves[number])
            groups[number] = number if moved else groups.get(above)
        return groups

    def _moves(self, number, path, samplers, sampler, above, size):
        """Whether these values of a movement take the node away from where it is stored, as far as anybody can see.

        above is the place of the node above, and size the longest side of what is shown."""
        node = self.json["nodes"][number]
        try:
            rows, curve = self.values(samplers[sampler]["output"]), samplers[sampler].get("interpolation")
        except (ValueError, LookupError, TypeError):
            return True         # nothing else reads such a list, so it is no reason to refuse the model
        stored = np.array([node.get(path, UNMOVED[path])], np.float64)
        if "matrix" in node or rows.shape[1:] != stored.shape[1:] or not np.isfinite(rows).all():
            return True
        if curve == "CUBICSPLINE":      # for each key the slope before it, the value and the slope behind it
            if rows[3::3].any() or rows[2:-1:3].any():      # no viewer uses the first of all and the last
                return True         # between two equal values it swings out
            rows = rows[1::3]
        rows = np.concatenate((stored, rows))
        if path == "translation":
            return np.linalg.norm((rows - stored) @ above[:3, :3].T, axis=1).max() > STILL_MOVE * size
        if path == "scale":
            return (abs(rows - stored) > STILL_SCALE * abs(stored)).any()       # a thin side can shrink by itself
        rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-300)
        # q and -q are the same turn. An arccos would lose a tenth of a degree in the rounding of the file.
        off = np.minimum(*(np.linalg.norm(rows - way * rows[0], axis=1) for way in (1, -1)))
        return np.degrees(4 * np.arcsin(off.max() / 2)) > STILL_TURN

    def _parts(self):
        places, parts = self._places(), []
        for number, mesh in enumerate(self.json.get("meshes", [])):
            for primitive in mesh["primitives"]:
                if primitive.get("mode", TRIANGLES) not in (TRIANGLES, STRIP, FAN) or "POSITION" not in primitive["attributes"]:
                    continue
                points = self.values(primitive["attributes"]["POSITION"])
                order = self.raw(primitive["indices"]).ravel().astype(np.int64) if "indices" in primitive else np.arange(len(points))
                corners = _triangles(order, primitive.get("mode", TRIANGLES))
                # below zero would count from the end without a word
                if len(corners) and (corners.min() < 0 or corners.max() >= len(points)):
                    raise Unreadable("some surfaces of this model use corners that are not in the file", fix="download or export it again")
                if len(corners):
                    parts.append(Part(primitive, corners, points, places.get(number, np.eye(4)), number))
                    if not np.isfinite(parts[-1].points).all():
                        raise Unreadable("some corners of this model have no place")
        return parts

    def colour(self, part):
        """How this part gets its colour now: its picture or None, places in the picture, and a tint for each point."""
        primitive = part.primitive
        material = self._material(primitive)
        holder, picture, factor = _slot(material)
        tint = np.tile(np.array(_factor(holder, factor, [1, 1, 1, 1], 4), np.float64), (len(part.own), 1))
        if "COLOR_0" in primitive["attributes"]:
            own = self.values(primitive["attributes"]["COLOR_0"])[part.own]
            if not np.isfinite(own).all():
                raise Unreadable("some corners of this model have a broken colour, which should be finite numbers")
            tint[:, :own.shape[1]] *= own
        info = holder.get(picture)
        spots = self.spots(part, info)
        return (None, None, tint) if spots is None else (info["index"], spots, tint)

    def spots(self, part, info):
        """The places of the part's points in the picture of info, or None when the part has no such layout.

        An empty info asks for the first layout itself, which no picture has to be read from."""
        number = None if info is None else part.primitive["attributes"].get(f"TEXCOORD_{_layer(info)}")
        if number is None:
            return None
        turn = info.get("extensions", {}).get("KHR_texture_transform", {})
        angle, spots = turn.get("rotation", 0), self.values(number)[part.own, :2]
        sound = np.isfinite(spots).all()
        if sound:       # numpy warns of a product with infinity, and prints a path of this machine
            with np.errstate(over="ignore", invalid="ignore"):      # the transform may hold one, or lead to one
                spots = spots * turn.get("scale", [1, 1])
                spots = spots @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                spots = spots + turn.get("offset", [0, 0])
            sound = np.isfinite(spots).all()
        if info and not sound:      # they would be drawn black, or in a mix of colours
            raise Unreadable("some corners of this model have a broken place in a picture, "
                             "which should be finite numbers")
        return spots

    def normals(self, part):
        """The direction that the surface faces at each point of the part, or None when the file does not say."""
        number = part.primitive["attributes"].get("NORMAL")
        return None if number is None else self.values(number)[part.own]

    def matter(self, part):
        """What the material of this part says besides its colour, or what the format says where it is silent."""
        material = self._material(part.primitive)
        holder, shade = _slot(material)[0], material.get("occlusionTexture") if self.occlusion else None
        glossy = material.get("extensions", {}).get(OLD_KIND) is not None
        rough, shine = (("glossinessFactor", "specularGlossinessTexture") if glossy else
                        ("roughnessFactor", "metallicRoughnessTexture"))
        glass = material.get("extensions", {}).get(GLASS) or {}
        passes = _factor(glass, "transmissionFactor", 0) * self.shaded      # with 0 its picture says nothing either
        strength = _factor(shade or {}, "strength", 1, whose=" of its occlusionTexture")
        bumps = _named(material.get("normalTexture"))
        light, power = _glow(material)
        return Matter(rough=_factor(holder, rough, 1), metal=0 if glossy else _factor(holder, "metallicFactor", 1),
                      strength=strength, shine=holder.get(shine), shade=shade, glossy=glossy,
                      cutoff=_factor(material, "alphaCutoff", 0.5) if material.get("alphaMode") == "MASK" else None,
                      passes=passes, glass=glass.get("transmissionTexture") if passes else None,
                      bumps=bumps, height=_factor(bumps or {}, "scale", 1, whose=" of its normalTexture"),
                      glow=_named(material.get("emissiveTexture")), light=light, power=power)

    def tangents(self, part):
        """The stored direction of the bumps at each point of the part, or None when it has none that count.

        A viewer ignores them on a part without normals, as the format asks."""
        attributes = part.primitive["attributes"]
        if "TANGENT" not in attributes or "NORMAL" not in attributes:
            return None
        rows = self.values(attributes["TANGENT"])[part.own]
        return rows if rows.shape[1] == 4 else None

    def changes(self, number):
        """What a movement, a graph of clicks or an extension goes on changing in the material of this number, such as
        normalTexture/scale, or "" where a path names all of it. None is the number of a part that names no material."""
        return set() if number is None else self._paths.get(str(number), set()) | self._paths.get("", set())

    def _told(self):
        """All of the file that can hold a path to one of its things, such as /materials/3/emissiveFactor, as text."""
        places = [self.json.get(name) for name in ("animations", "extensions", "nodes", "scenes")]
        places += [holder["extensions"] for mesh in self.json["meshes"] for holder in (mesh, *mesh["primitives"])
                   if "extensions" in holder]       # not their lists: no path is in there, and parts can be many
        return json.dumps(places)

    @functools.cached_property
    def _paths(self):
        """What the paths of the file name in each material, by the number of the material as text.

        A graph can hold {a name} there and fill the number in later. Then it may be any, and the number is ""."""
        paths = collections.defaultdict(set)
        for number, value in re.findall(r'/materials/(?:(\d+)|\{[^/"]*)/?([\w/{}]*)', self._told()):
            paths[number].add(value)
        return paths

    def lamp(self, part):
        """How the glow of a part is shared out between its map and its material: (light, factor, power).

        light is what the picture is multiplied by in the map. factor and power are the colour and the strength that the
        material has afterwards, each None if it stays as it is."""
        matter, moved = self.matter(part), self.changes(part.primitive.get("material"))
        # A movement or a click goes on setting the material's own values, so they may not be in the map as well.
        if any(name.startswith(("emissiveFactor", f"extensions/{LAMP}/")) for name in moved):
            return (1, 1, 1), None, None
        if not any(matter.light):
            return (0, 0, 0), None, None
        return matter.light, (1, 1, 1), matter.power

    def picture(self, number):
        """The file of a texture, how it goes on past its edges (across, down), and whether its pixels stay sharp."""
        texture = self.json["textures"][number]
        source = _source(texture)
        if source is None:
            raise Unreadable("the pictures of this model are packed for graphics cards, which cannot be opened here", "model.compressed",
                             "export it again with PNG or JPEG pictures")
        image = self.json["images"][source]
        sampler = self.json["samplers"][texture["sampler"]] if "sampler" in texture else {}
        content = self._inside(image["uri"]) if "uri" in image else self._view(image["bufferView"])
        return content, (sampler.get("wrapS", 10497), sampler.get("wrapT", 10497)), sampler.get("magFilter") == 9728

    def see_through(self, primitive):
        return self._material(primitive).get("alphaMode", "OPAQUE") != "OPAQUE"

    def _material(self, primitive):
        return {} if primitive.get("material") is None else self.json["materials"][primitive["material"]]

    def vet(self):
        """Refuse a file naming a list, material or picture it lacks, before a layout is made and the writer trusts it.

        The writer adds lists and pictures behind those of the file. A number just past the last one would then point
        to something new without a word, and one further out would end as provider.failed. So every list that a part to
        be rewritten names is checked, also one that is then left out, and its rows have to fit its data. Of a list that
        only stays in the file, just the numbers are checked, since its rows may be of a kind that is not known here.
        Two things are left to the writer, which reads the lists: a layout or colour with too few rows for its part
        (see _pick), and a sparse row outside its list (see raw). This reads only sizes, so it costs little."""
        accessors = len(self.json.get("accessors", []))
        for part in self.parts:
            primitive = part.primitive
            top = int(part.own[-1])     # the part's highest point; a carried list needs a row for it
            named = list(primitive["attributes"].items())
            named += [("indices", primitive["indices"])] if "indices" in primitive else []
            named += [(name, number) for target in primitive.get("targets", []) for name, number in target.items()]
            for name, number in named:
                # a layout or colour is row-checked in _pick where it is used; each path carries its own
                carried = name != "indices" and not re.fullmatch(r"(TEXCOORD|COLOR)_\d+", name)
                self._names_list(number, accessors, top if carried else None)
        for number in _accessors(self.json) if self.parts else ():      # also points, bones, movements and copies
            if number is not None:
                self._names_kept_list(number, accessors)
        materials = len(self.json.get("materials", []))
        for mesh in self.json["meshes"] if self.parts else ():      # also points and lines, whose material stays
            for primitive in mesh["primitives"]:
                self._names_materials(primitive, materials)
        pictures, images, samplers = (len(self.json.get(name, [])) for name in ("textures", "images", "samplers"))
        # the writer tidies the pictures only when every extension is known, and then it follows every number
        whole = all(_known(name) for name in self.json.get("extensionsUsed", []))
        if not whole:       # every picture stays in the file, also one that only an unknown extension uses
            for number in range(images):
                self._names_image(number, images)
        # every picture a material names; a null is no picture
        for info in _infos(_understood(self.json.get("materials", []), whole)):
            self._names_picture(info["index"], pictures, images, samplers, whole)
        for name, extension in (self.json.get("extensions") or {}).items():     # and a picture an extension names
            if _known(name):        # the writer tidies only extensions it knows, and leaves the rest untouched
                extension = _understood(extension, whole)
                for info in _infos(extension):
                    self._names_picture(info["index"], pictures, images, samplers, whole)
                for holder in _holders(extension, "source"):        # a source the extension holds of its own
                    self._names_image(holder["source"], images)

    def vet_moving(self, baked=False, bumps=False, glow=False, stays=({}, {})):
        """Refuse a broken texCoord that a new layout makes the writer read, before anything is drawn.

        bumps and glow say whether write gets such a file, and stays is what it gets.

        It takes the steps of _dress on copies, so that nothing is refused here that the writer would take."""
        look, chosen = len(self.json.get("textures", [])), set()
        new = self._new_pictures(look, look + 1 if baked else None, look + 2 if bumps else None,
                                 look + 3 if glow else None, stays)
        for primitive in (part.primitive for part in self.parts):
            choices = ((primitive.get("extensions") or {}).get(VARIANTS) or {}).get("mappings") or []
            numbers = {primitive.get("material"), *(choice["material"] for choice in choices)} - {None}
            chosen |= {(number, number == primitive.get("material")) for number in numbers}
        for number, shown in chosen:
            material = copy.deepcopy(self.json["materials"][number])
            if shown:
                _paint(material, *new[number])
            for info in _moving(material, look):
                _layer(info)

    def _names_list(self, number, count, top=None):
        """A number names a list the file has; one every path carries also has a row for each of its points."""
        if not _is_index(number, count):
            raise Unreadable("this model points to a list of numbers that is not in it")
        self._fits(self.json["accessors"][number], top)

    def _names_kept_list(self, number, count):
        """A list that stays as it is: its number and those of its data are in the file, whatever its rows hold."""
        number = _whole(number)
        if not _is_index(number, count):
            raise Unreadable("this model points to a list of numbers that is not in it")
        accessor = self.json["accessors"][number]
        sparse = accessor.get("sparse") or {}
        for source in (accessor, sparse.get("indices") or {}, sparse.get("values") or {}):
            if source.get("bufferView") is not None:
                self._names_view(source["bufferView"])

    def _fits(self, accessor, top=None):
        """The rows of an accessor lie inside their buffer view, judged from the sizes alone so nothing is read."""
        for holder in (accessor, accessor["sparse"]) if "sparse" in accessor else (accessor,):
            if not _is_index(_whole(holder.get("count")), float("inf")):        # any whole number from zero up
                raise Unreadable("a part of the data of this model is missing", fix="download or export it again")
        kind, width = np.dtype(KINDS[accessor["componentType"]]), WIDTHS[accessor["type"]]
        if top is not None and accessor["count"] <= top:        # _pick reads the row at the part's highest point
            raise Unreadable("a list in this model is shorter than it says", fix="download or export it again")
        self._within(accessor, accessor["count"], kind, width)
        if "sparse" in accessor:
            sparse = accessor["sparse"]
            self._within(sparse["indices"], sparse["count"], np.dtype(KINDS[sparse["indices"]["componentType"]]), 1)
            self._within(sparse["values"], sparse["count"], kind, width)

    def _within(self, source, count, kind, width):
        if "bufferView" not in source:
            return
        view = self._names_view(source["bufferView"])
        size = kind.itemsize * width
        inside = view["byteLength"] - source.get("byteOffset", 0)
        if count and inside < view.get("byteStride", size) * (count - 1) + size:
            raise Unreadable("a list in this model is shorter than it says", fix="download or export it again")

    def _names_materials(self, primitive, count):
        """The material of a part and those of its variants are in the file. A part that names none is sound."""
        choices = ((primitive.get("extensions") or {}).get(VARIANTS) or {}).get("mappings") or []
        for holder in [primitive, *choices] if primitive.get("material") is not None else choices:
            number = _whole(holder.get("material"))
            if not _is_index(number, count):
                raise Unreadable("this model points to a material that is not in it")
            holder["material"] = number     # the writer looks the material up by it, which 1.0 cannot do

    def _names_view(self, number):
        """The buffer view of this number, which the file has and which lies inside its buffer."""
        views = self.json.get("bufferViews", [])
        if not _is_index(number, len(views)):
            raise Unreadable("a part of the data of this model is missing", fix="download or export it again")
        view = views[number]
        start = view.get("byteOffset", 0)
        buffer = view.get("buffer", -1)
        if not _is_index(buffer, len(self.buffers)) or len(self.buffers[buffer]) < start + view["byteLength"]:
            raise Unreadable("a part of the data of this model is missing", fix="download or export it again")
        return view

    def _names_image(self, number, images):
        """A number names an image the file has, and a buffer view that the image names is there as well."""
        if not _is_index(number, images):
            raise Unreadable("this model points to a picture that is not in it")
        view = self.json["images"][number].get("bufferView")
        if view is not None:
            self._names_view(view)

    def _names_picture(self, number, pictures, images, samplers, whole):
        """A number names a picture the file has, and so do its sources and sampler."""
        if not _is_index(number, pictures):
            raise Unreadable("this model points to a picture that is not in it")
        texture = self.json["textures"][number]
        source = _source(texture)
        if source is not None and not _is_index(source, images):        # a None source is packed for a card, read later
            raise Unreadable("this model points to a picture that is not in it")
        # A texture can name more than one image, such as a plain one beside a webp, and the writer renumbers them all.
        # What only an unknown extension names it leaves alone.
        for holder in _holders(_understood(texture, whole), "source"):
            self._names_image(holder["source"], images)
        if texture.get("sampler") is not None and not _is_index(texture["sampler"], samplers):
            raise Unreadable("this model points to a sampler that is not in it")

    def write(self, path, places, picture, packed=None, kept=False, bumps=None, glow=None, tangents=None,
              stays=({}, {}), merge=False, occlusion=True):
        """Save as GLB. places holds the new texture coordinates of the corners of each part, picture is a PNG file.

        packed is a PNG file as well: occlusion in red, roughness in green, metallic in blue. With it, the layouts of
        the file keep their numbers, since a viewer may read a light map or data of its own from one by its number.

        kept goes with packed and says that places are those of the file's own first layout, so nothing has to move, and
        what moves a layout still fits it.

        bumps and glow are PNG files too, for the materials that have any. stays holds the numbers of those that keep
        their old bumps, and of those that keep their old glow, None for the parts that name no material.

        tangents says for each part what becomes of its directions of the bumps: new rows (n, 3, 4) for the corners of
        its triangles, None to keep those of the file, or False to leave them out.

        merge gives parts whose materials say the same afterwards one material. For that each gets all the maps, where a
        plain part has flat bumps and a black glow. Returns how many materials the parts have, and with merge in what
        those of one kind still differ, in words.

        Without occlusion the materials of the parts name none any more, and the program that shows the model makes its
        own."""
        model = self.json
        before = len(model.setdefault("bufferViews", []))
        model.setdefault("materials", []), model.setdefault("textures", []), model.setdefault("images", [])
        self.added = []
        sampler = {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}
        model.setdefault("samplers", []).append(sampler)
        new = []        # the number of each picture, or None where there is none
        for content in (picture, packed, bumps, glow):
            new.append(None if content is None else len(model["textures"]))
            if content is not None:
                model["images"].append({"mimeType": "image/png", "bufferView": self._add(content)})
                model["textures"].append({"source": len(model["images"]) - 1, "sampler": len(model["samplers"]) - 1})
        look, pack, *others = new
        # A part that has had no bumps so far gets flat ones. Nobody has read its directions, so they may be broken.
        unread = [merge and bumps is not None and part.primitive.get("material") not in stays[0]
                  and self.matter(part).bumps is None for part in self.parts]
        layers, again = self._dress(look, pack, kept, *others, stays, merge, occlusion)
        shown = {part.primitive["material"] for part in self.parts}
        left = self._merge(shown) if merge else (len(shown), [])
        old = set()
        for part, spots, turned, drop in zip(self.parts, places, tangents or (None,) * len(self.parts), unread,
                                             strict=True):
            old.update(self._rewrite(part, spots, layers, again.get(id(part.primitive), ()), kept, packed is not None,
                                     False if drop and turned is None else turned))
        # An unfamiliar extension may still refer to an original accessor by number.
        known = all(_known(name) for name in model.get("extensionsUsed", []))
        if known:
            if merge and "/primitives" not in self._told():     # a path can name a part by its place, or count them
                old |= self._join_parts({id(part.primitive) for part, flat in zip(self.parts, unread) if flat})
            used = set(_accessors(model))
            for number in old - used:       # nothing uses the old lists any more; an entry without data keeps the numbers of the others
                for key in ("bufferView", "byteOffset", "sparse"):
                    model["accessors"][number].pop(key, None)
            _drop_pictures(model)
        self._save(path, keep=0 if known else before)
        return left

    def _new_pictures(self, look, pack, bumps, glow, stays, merge=False):
        """What _paint is to put into each shown material, by its number, or None for the parts that name none.

        This is asked for all of them before the first is painted, since painting overwrites what it reads."""
        new = {}
        for number, part in {part.primitive.get("material"): part for part in self.parts}.items():
            bumpy = bumps is not None and number not in stays[0] and (merge or self.matter(part).bumps is not None)
            lamp = self.lamp(part) if glow is not None and number not in stays[1] else None
            if merge and lamp and not any(lamp[0]):     # black in the map, so its strength would change nothing
                lamp = (1, 1, 1), (1, 1, 1), None if self.matter(part).power is None else 1
            new[number] = look, pack, bumps if bumpy else None, (glow, *lamp) if lamp else None
        return new

    def _dress(self, look, pack=None, kept=False, bumps=None, glow=None, stays=({}, {}), merge=False,
               occlusion=True):
        """Put the new pictures into the materials by their numbers: look has the colour, the others may be None.

        Returns the new number of each old layout that is kept, and more numbers for the old first one (see _settle)."""
        model = self.json
        materials, new = model["materials"], self._new_pictures(look, pack, bumps, glow, stays, merge)
        own = [part.primitive for part in self.parts]
        first, plain = {id(primitive) for primitive in own}, None
        for primitive in own:
            if primitive.get("material") is None:
                if plain is None:
                    plain = len(materials)
                    new[plain] = new[None]
                    materials.append({"pbrMetallicRoughness": {"metallicFactor": 0}})
                primitive["material"] = plain
        shown = {primitive["material"] for primitive in own}
        # The look that the file opens with is painted, also when it is chosen by its name.
        choices = [choice for primitive in own for choice in primitive.get("extensions", {}).get(VARIANTS, {}).get("mappings", [])
                   if choice["material"] != primitive["material"]]
        # Lines and points are not baked, so they keep their old look, and each of their variants does.
        lines = [holder for mesh in model["meshes"] for primitive in mesh["primitives"] if id(primitive) not in first
                 for holder in (primitive, *_choices(primitive))]
        others = {holder.get("material") for holder in lines}
        before = {number: copy.deepcopy(materials[number]) for number in shown | {choice["material"] for choice in choices}}
        for number in sorted(shown):
            _paint(materials[number], *new[number], occlusion)
        moved = {number: _moving(materials[number], look) for number in shown}
        # A material that lines, points or another variant use as well needs a copy that still has its own colour.
        for holder in lines:
            if holder.get("material") in shown:
                holder["material"] = self._copy(before, holder["material"], "kept")
        for choice in choices:
            number = choice["material"]
            if number in shown | others:
                choice["material"] = self._copy(before, number, "variant")
                moved[choice["material"]] = _moving(materials[choice["material"]], look)
            else:
                moved[number] = _moving(materials[number], look)
        self._move_copies()
        if pack is not None:
            return self._settle({} if kept else moved)      # what uses a kept first layout still finds it there
        layers = {old: new for new, old in enumerate(sorted({_layer(info) for infos in moved.values() for info in infos}), 1)}
        for info in (info for infos in moved.values() for info in infos):
            turn = info.get("extensions", {}).get("KHR_texture_transform", {})
            info["texCoord"] = layers[_layer(info)]
            turn.pop("texCoord", None)
        return layers, {}

    def _merge(self, shown):
        """Give the parts whose materials say the same one material, so that a program can draw them together.

        shown holds the numbers of the materials of all parts, which have their new pictures. Returns how many of them
        are left, and in what those of one kind differ, in words. Solid, cut out, see-through and glass are kinds that
        nobody expects in one material, so nothing is said of those."""
        model = self.json
        materials, first, into, kinds = model["materials"], {}, {}, {}
        for number in sorted(shown):
            material = materials[number]
            rest = _rest(material)
            if self.changes(number):        # the movement or the click may change no other part
                rest |= {("a movement or a click", number)}
            into[number] = first.setdefault(rest, number)
            if into[number] == number:
                kind = material.get("alphaMode") or "OPAQUE", GLASS in material.get("extensions", {})
                kinds.setdefault(kind, []).append(rest)
            else:
                materials[into[number]]["name"] = "baked"
        # An extension that is not known here may name a material by its number, as a path does. Then no number may
        # change, and the materials that nothing uses any more stay in the list.
        fixed = self._paths or not all(_known(name) for name in model.get("extensionsUsed", []))
        left = [number for number in range(len(materials)) if fixed or into.get(number, number) == number]
        now = {number: place for place, number in enumerate(left)}
        for primitive in (primitive for mesh in model["meshes"] for primitive in mesh["primitives"]):
            for holder in (primitive, *_choices(primitive)):
                number = holder.get("material")
                if number is not None:
                    holder["material"] = now[into.get(number, number)]
        model["materials"] = [materials[number] for number in left]
        words = set()
        for rests in kinds.values():
            words |= {word for word, *_ in frozenset().union(*rests) - rests[0].intersection(*rests)}
        return len(first), sorted(words)

    def _settle(self, moved):
        """Make room for the new first layout and leave all others under their numbers.

        moved holds what points to an old picture, for each material that has been looked at.
        Returns each number that stays, and for each primitive the numbers under which it gets its old first layout."""
        has, users = {}, {}         # the layouts of each primitive, and the primitives that use each material
        for primitive in (part.primitive for part in self.parts):
            found = (re.fullmatch(r"TEXCOORD_(\d+)", name) for name in primitive["attributes"])
            has[id(primitive)] = {int(layer[1]) for layer in found if layer}
            choices = primitive.get("extensions", {}).get(VARIANTS, {}).get("mappings", [])
            for material in {primitive["material"], *(choice["material"] for choice in choices)}:
                users.setdefault(material, []).append(id(primitive))
        needs = {key: set() for key in has}
        for material, infos in moved.items():
            for info in infos:      # a viewer that does not know the transform reads the number outside it
                info["texCoord"] = _layer(info)
            infos = [info for info in infos if _layer(info) == 0]
            if not infos:
                continue
            taken = set().union(*(has[key] for key in users[material]))
            free = min(set(range(1, len(taken) + 2)) - taken)
            for info in infos:
                info["texCoord"] = free
                info.get("extensions", {}).get("KHR_texture_transform", {}).pop("texCoord", None)
            for key in users[material]:
                needs[key].add(free)
        # A new number may leave no hole below it, so the old first layout goes there as well. A hole that the file had
        # above it stays: filled, it would look like a layout that the file never had.
        again = {key: sorted(set(range(1, max(needs[key]) + 1)) - has[key])
                 for key in has if needs[key] and 0 in has[key]}
        return {number: number for numbers in has.values() for number in numbers if number}, again

    def _copy(self, before, number, kind):
        copies = self.__dict__.setdefault("copies", {})
        if (number, kind) not in copies:
            self.json["materials"].append(copy.deepcopy(before[number]))
            copies[number, kind] = len(self.json["materials"]) - 1
        return copies[number, kind]

    def _move_copies(self):
        """Let what moves a material move its copies too: a movement names it by its number, and they have their own."""
        copies, kind = collections.defaultdict(list), "KHR_animation_pointer"
        for (number, _), new in self.__dict__.get("copies", {}).items():
            copies[f"/materials/{number}"].append(f"/materials/{new}")
        for channels in (movement.get("channels") or [] for movement in self.json.get("animations") or []):
            for channel in channels[:]:
                extensions = (channel.get("target") or {}).get("extensions") or {}
                path = str((extensions.get(kind) or {}).get("pointer"))
                named = re.match("/materials/[0-9]+", path)
                for new in copies[named[0]] if named else ():
                    channels.append(copy.deepcopy(channel))
                    channels[-1]["target"]["extensions"][kind]["pointer"] = new + path[named.end():]

    def _rewrite(self, part, spots, layers, again, kept=False, baked=False, tangents=None):
        """Give one primitive its new places. A point on a cut gets one copy for each side.

        layers holds the new number of each old layout that is kept, again more numbers for the old first one. In a bake
        (baked) a shape key's layouts follow the part's, and corner colours past the first stay; the unwrap leaves
        both out. tangents is what write has for this part."""
        primitive, corners, spots = part.primitive, part.own[part.corners.ravel()], spots.reshape(-1, 2).astype("<f4")
        columns = {"point": corners, "spot": spots.view("<i8").ravel()}
        fresh = tangents is not None and tangents is not False
        if fresh:
            tangents = np.ascontiguousarray(tangents, "<f4").reshape(-1, 4)
            columns["tangent xy"], columns["tangent zw"] = tangents.view("<i8").T
        rows = np.empty(len(corners), [(name, "<i8") for name in columns])
        for name, column in columns.items():
            rows[name] = column
        _, first, order = np.unique(rows, return_index=True, return_inverse=True)
        points = corners[first]

        def carry(name):        # the new name of a carried list, or None to leave it out; the first layout is set apart
            layer = re.fullmatch(r"TEXCOORD_(\d+)", name)
            if layer:
                return f"TEXCOORD_{layers[int(layer[1])]}" if int(layer[1]) in layers else None
            if name.startswith("COLOR_"):       # COLOR_0 is in the picture now; a bake keeps the rest, the unwrap none
                return name if baked and name != "COLOR_0" else None
            if name == "TANGENT" and tangents is not None:      # what moves the old ones would not fit new ones
                return None
            return name

        def key(name):          # the same for a shape key, whose first layout rides the kept layout or the moved copies
            if not baked:
                return None if name.startswith(("TEXCOORD_", "COLOR_")) else carry(name)
            return ("TEXCOORD_0" if kept else None) if name == "TEXCOORD_0" else carry(name)

        old = list(primitive["attributes"].values()) + ([primitive["indices"]] if "indices" in primitive else [])
        attributes = {out: self._pick(number, points) for name, number in primitive["attributes"].items()
                      if (out := carry(name))}
        if again:       # one list can stand under many numbers
            attributes.update(dict.fromkeys((f"TEXCOORD_{number}" for number in again),
                                            self._pick(primitive["attributes"]["TEXCOORD_0"], points)))
        # A bake keeps COLOR_1 up; glTF wants numbers from 0, so a white COLOR_0 (it tints no pixel) fills the gap.
        if any(name.startswith("COLOR_") for name in attributes):
            attributes["COLOR_0"] = self._list(np.full((len(points), 4), 255, np.uint8),
                                               {"componentType": 5121, "type": "VEC4", "normalized": True})
        attributes["TEXCOORD_0"] = self._list(spots[first], {"componentType": 5126, "type": "VEC2"})
        if fresh:
            attributes["TANGENT"] = self._list(tangents[first], {"componentType": 5126, "type": "VEC4"})
        primitive["attributes"] = attributes
        for target in primitive.get("targets", []):
            old += target.values()
            moves = {out: self._pick(number, points) for name, number in target.items() if (out := key(name))}
            if baked and again and "TEXCOORD_0" in target:
                moves.update(dict.fromkeys((f"TEXCOORD_{number}" for number in again),
                                           self._pick(target["TEXCOORD_0"], points)))
            if not moves:       # an empty shape key is not allowed, and without it the weights would not fit
                moves["POSITION"] = self._list(np.zeros((len(points), 3), "<f4"),
                                               {"componentType": 5126, "type": "VEC3"}, limits=True)
            target.clear()
            target.update(moves)
        primitive["indices"] = self._order(order, len(points))
        primitive.pop("mode", None)
        return old

    def _join_parts(self, flat):
        """Make one part of those that follow each other in a mesh and differ in nothing but their points.

        Only the plain case: solid parts of one material, whose lists are of the same kinds, and nothing else is said of
        them. So the same triangles are drawn in the same order. flat holds the ids of the parts whose bumps are flat.
        Returns the numbers of the lists that are left over."""
        lists, views, old = self.json["accessors"], self.json["bufferViews"], set()
        baked = {id(part.primitive) for part in self.parts}

        def kind(primitive):        # equal for parts that can be one, and else a number of its own
            if id(primitive) in baked and primitive.keys() == {"attributes", "indices", "material"}:
                material = self.json["materials"][primitive["material"]]
                # A viewer makes the directions for bumps and for brushed metal where the file has none. In one part it
                # would mix those on both sides of a seam.
                ready = ("TANGENT" in primitive["attributes"] or id(primitive) in flat
                         or not re.search("[nN]ormalTexture|anisotropy", json.dumps(material)))
                glass = GLASS in material.get("extensions", {})
                if (material.get("alphaMode") or "OPAQUE") == "OPAQUE" and not glass and ready:
                    own = {"bufferView": 0, "count": 0, "name": "", "max": 0}       # what may differ in a list
                    return primitive["material"], {
                        name: {"normalized": False, **lists[number], **own, "min": "min" in lists[number]}
                        for name, number in primitive["attributes"].items()}
            return id(primitive)

        def content(number):
            return self.added[-1 - views[lists[number]["bufferView"]]["buffer"]]

        for mesh in self.json["meshes"]:
            if "extensions" in mesh:        # it may name a part by its place in the mesh
                continue
            runs = [list(run) for _, run in itertools.groupby(mesh["primitives"], kind)]
            mesh["primitives"] = [run[0] for run in runs]
            for run in (run for run in runs if len(run) > 1):
                old.update(number for part in run for number in (*part["attributes"].values(), part["indices"]))
                starts = np.cumsum([0] + [lists[part["attributes"]["POSITION"]]["count"] for part in run])
                order = [np.frombuffer(content(part["indices"]), KINDS[lists[part["indices"]]["componentType"]]) + start
                         for part, start in zip(run, starts)]
                attributes = {}
                for name in run[0]["attributes"]:
                    numbers = [part["attributes"][name] for part in run]
                    first, view = lists[numbers[0]], views[lists[numbers[0]]["bufferView"]]
                    limits = {key: [pick(column) for column in zip(*(lists[number][key] for number in numbers))]
                              for key, pick in (("min", min), ("max", max)) if key in first}
                    lists.append({**first, **limits, "count": int(starts[-1]), "bufferView": self._add(
                        b"".join(map(content, numbers)), target=view["target"], byteStride=view["byteStride"])})
                    attributes[name] = len(lists) - 1
                run[0].update(attributes=attributes, indices=self._order(np.concatenate(order), starts[-1]))
        return old

    def _order(self, corners, count):
        """Store which of count points the corners are, in two bytes each where that is enough."""
        wide = count > 65535
        return self._list(corners.ravel().astype("<u4" if wide else "<u2")[:, None],
                          {"componentType": 5125 if wide else 5123, "type": "SCALAR"}, 34963)

    def _pick(self, number, points):
        accessor = self.json["accessors"][number]
        kept = {key: value for key, value in accessor.items() if key not in ("bufferView", "byteOffset", "sparse", "count", "min", "max")}
        rows = self.raw(number)
        if len(points) and points.max() >= len(rows):       # a carried layout or colour has no row for this point
            raise Unreadable("a list in this model is shorter than it says", fix="download or export it again")
        return self._list(rows[points], kept, limits="min" in accessor)

    def _list(self, rows, accessor, target=34962, limits=False):
        if limits:
            accessor = {**accessor, "min": rows.min(0).tolist(), "max": rows.max(0).tolist()}
        size, content, view = rows.dtype.itemsize * rows.shape[1], rows, {"target": target}
        if target == 34962 and size % 4:        # each element starts at a multiple of four
            content = np.zeros((len(rows), size + -size % 4), np.uint8)
            content[:, :size] = np.ascontiguousarray(rows).view(np.uint8).reshape(len(rows), size)
            view["byteStride"] = content.shape[1]
        elif target == 34962:
            view["byteStride"] = size
        self.json["accessors"].append({"bufferView": self._add(content.tobytes(), **view), "count": len(rows), **accessor})
        return len(self.json["accessors"]) - 1

    def _add(self, content, **more):
        self.json["bufferViews"].append({"buffer": -1 - len(self.added), "byteLength": len(content), **more})
        self.added.append(content)
        return len(self.json["bufferViews"]) - 1

    def _save(self, path, keep):
        """Only data that something in the file still points to is written, and the first lists if they have to keep their numbers."""
        model, chunks, size, numbers, views = self.json, [], 0, {}, []
        for holder in [{"bufferView": number} for number in range(keep)] + list(_holders(model, "bufferView")):
            number = holder["bufferView"]
            if number not in numbers:
                view = dict(model["bufferViews"][number])
                content = self.added[-1 - view["buffer"]] if view["buffer"] < 0 else self._view(number)
                view.update(buffer=0, byteOffset=size, byteLength=len(content))
                numbers[number] = len(views)
                views.append(view)
                chunks.append(content + b"\0" * (-len(content) % 4))
                size += len(chunks[-1])
            holder["bufferView"] = numbers[number]
        model["bufferViews"], model["buffers"] = views, [{"byteLength": size}]
        text = json.dumps(model, separators=(",", ":"), ensure_ascii=False).encode()
        text += b" " * (-len(text) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<4s4I", b"glTF", 2, 28 + len(text) + size, len(text), 0x4E4F534A) + text)
            f.write(struct.pack("<I4s", size, b"BIN\0"))
            f.writelines(chunks)


def is_gltf(path):
    return os.path.splitext(path)[1].lower() in (".glb", ".gltf")


def _matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    place = np.eye(4)
    place[:3, :3], place[:3, 3] = turn * node.get("scale", [1, 1, 1]), node.get("translation", [0, 0, 0])
    return place


def _triangles(order, mode):
    if mode == TRIANGLES:
        return order[:len(order) // 3 * 3].reshape(-1, 3)
    if len(order) < 3:
        return np.zeros((0, 3), np.int64)
    if mode == FAN:
        return np.c_[order[1:-1], order[2:], np.full(len(order) - 2, order[0])]
    corners = np.c_[order[:-2], order[1:-1], order[2:]]
    corners[1::2] = corners[1::2][:, [1, 0, 2]]
    a, b, c = corners.T
    return corners[(a != b) & (b != c) & (a != c)]       # strips jump with triangles that have no surface


def _choices(primitive):
    """The other looks of a primitive, each with the number of its material."""
    return ((primitive.get("extensions") or {}).get(VARIANTS) or {}).get("mappings") or []


def _slots(material):
    """Each place where a material holds its colour: the object, the name of the picture and of the plain colour."""
    old = material.get("extensions", {}).get(OLD_KIND)
    if old is not None:
        yield old, "diffuseTexture", "diffuseFactor"
    yield material.setdefault("pbrMetallicRoughness", {}), "baseColorTexture", "baseColorFactor"


def _paint(material, look, pack=None, bumps=None, glow=None, occlusion=True):
    """Put the new pictures into a material by their numbers: look has the colour, pack the packed values if any.

    bumps is None for a material that has none or keeps its own. So is glow, which else is the number of the picture and
    what Model.lamp says. Without occlusion the material names none, also not its old one."""
    for holder, picture, factor in _slots(material):
        holder[picture] = {"index": look}
        holder[factor] = [1, 1, 1, 1]
    if pack is not None:        # the picture holds the final values, so nothing may scale them again
        material["pbrMetallicRoughness"].update(
            metallicRoughnessTexture={"index": pack}, metallicFactor=1, roughnessFactor=1)
        material["occlusionTexture"] = {"index": pack, "strength": 1}
    if not occlusion:
        material.pop("occlusionTexture", None)
    if bumps is not None:
        material["normalTexture"] = {"index": bumps}        # their scale is in the picture
    if glow is not None:
        number, light, factor, power = glow
        if any(light):
            material["emissiveTexture"] = {"index": number}
        else:       # nobody sees this picture, and it would keep an old layout in the file
            material.pop("emissiveTexture", None)
        if factor is not None:
            material["emissiveFactor"] = list(factor)
        if power is not None:
            material["extensions"][LAMP]["emissiveStrength"] = power


def _slot(material):
    return next(_slots(dict(material)))


def _rest(material):
    """What a material says without its name: two that say the same can be one.

    Each thing is told as the word for it, its place in the material and its value as text. Left out is what only
    repeats the format."""
    rest = json.loads(json.dumps(material), parse_float=lambda text: _whole(float(text)))       # 1.0 is 1
    rest.pop("name", None)
    if rest.get("alphaMode") != "MASK":
        rest.pop("alphaCutoff", None)       # nothing is cut
    extensions = rest.pop("extensions", {})
    if extensions.get(LAMP) in ({}, {"emissiveStrength": 1}):
        del extensions[LAMP]
    said = [(WORDS.get(key, "their values"), key, value) for key, value in rest.items()
            if value not in (None, SILENT.get(key))]
    said += [(WORDS.get(name, name), f"extensions/{name}", value) for name, value in extensions.items()]
    return frozenset((word, key, json.dumps(value, sort_keys=True)) for word, key, value in said)


def _named(info):
    """info if it names a picture. A null in place of the number names none."""
    return info if info and info.get("index") is not None else None


def _glow(material):
    """What the picture of the glow is multiplied by, and the strength that stays in the material or None."""
    light = [max(part, 0) for part in _factor(material, "emissiveFactor", [0, 0, 0], 3)]
    lamp = material.get("extensions", {}).get(LAMP)
    if lamp is None:
        return tuple(min(part, 1) for part in light), None
    # A weak colour would use few of the 256 steps of a picture, and a strong lamp shows them. So the colour is made as
    # bright as it can be, and the strength is lowered to match.
    power, most = max(_factor(lamp, "emissiveStrength", 1), 0), max(light)
    if most:
        light, power = [part / most for part in light], power * most
    return tuple(light), float(min(power, MOST_POWER))


def _factor(holder, name, silent, count=1, whose=""):
    """What a material says under this name, or silent when it says nothing: one number, or a list of count of them.

    whose tells in the refusal what the name belongs to, where the name alone does not.
    A file can hold NaN and infinity, which spoil the pixels around them too. A number outside the range that the format
    allows is not refused here, only held back where it is used."""
    value = holder.get(name, silent)
    numbers = [value] if count == 1 else value
    if not (isinstance(numbers, list) and len(numbers) == count
            and all(isinstance(number, (int, float)) and abs(number) <= sys.float_info.max for number in numbers)):
        raise Unreadable(f"a material of this model has a broken {name}{whose}, which should be "
                         + ("one finite number" if count == 1 else f"{count} finite numbers"))
    return value


def _is_index(value, count):
    """Whether value is a whole number, not a bool, that names one of count things."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < count


def _whole(value):
    """A number without a fraction as a whole number, since glTF lets a file write 6 as 6.0; all else as it is."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _known(name):
    """Whether the provider understands an extension by its name, so the writer tidies its pictures."""
    return name.startswith("KHR_") or name in KNOWN


def _understood(value, whole):
    """value without the extensions that the provider does not know, at any depth: their numbers may mean anything.

    With whole nothing is taken out, since the writer then follows every number."""
    if whole:
        return value
    if isinstance(value, list):
        return [_understood(inner, whole) for inner in value]
    if not isinstance(value, dict):
        return value
    kept = {key: inner for key, inner in value.items() if key != "extras"}      # nobody looks for a number in there
    if isinstance(kept.get("extensions"), dict):
        kept["extensions"] = {name: inner for name, inner in kept["extensions"].items() if _known(name)}
    return {key: _understood(inner, whole) for key, inner in kept.items()}


def _source(texture):
    """The image a texture reads: its webp or avif source if it names one, else its plain source."""
    return next((texture["extensions"][name]["source"] for name in ("EXT_texture_webp", "EXT_texture_avif")
                 if name in (texture.get("extensions") or {})), texture.get("source"))


def _infos(value):
    """Everything in a material that points to a texture, also in extensions. A null in place of a number does not."""
    found = []
    if isinstance(value, dict):
        for key, inner in value.items():
            if key.endswith("Texture") and isinstance(inner, dict) and "index" in inner:
                if inner["index"] is not None:
                    found.append(inner)
            elif key != "extras":
                found += _infos(inner)
    elif isinstance(value, list):
        for inner in value:
            found += _infos(inner)
    return found


def _moving(material, count):
    """What in a material names one of the count pictures of the file, also in an extension that is not known here.

    Read through a new layout, the picture would be wrong. An extension can use such a name for something else, so what
    holds any other number stays as it is."""
    return [info for info in _infos(material) if _is_index(_whole(info["index"]), count)]


def _layer(info):
    """The number of the layout that a picture is read from. One in its transform counts before the one beside it."""
    turn = info.get("extensions", {}).get("KHR_texture_transform", {})
    number = _whole(turn.get("texCoord", info.get("texCoord", 0)))
    if not _is_index(number, float("inf")):     # no part has such a layout: the picture would be lost without a word
        raise Unreadable("a picture of this model has a broken texCoord, which should be a whole number from 0 up")
    return number


def _holders(value, name):
    if isinstance(value, dict):
        if isinstance(value.get(name), int):
            yield value
        for key, inner in value.items():
            if key != "extras":
                yield from _holders(inner, name)
    elif isinstance(value, list):
        for inner in value:
            yield from _holders(inner, name)


def _accessors(model):
    for mesh in model["meshes"]:
        for primitive in mesh["primitives"]:
            yield from primitive["attributes"].values()
            yield from (number for target in primitive.get("targets", []) for number in target.values())
            yield primitive.get("indices")
    for skin in model.get("skins", []):
        yield skin.get("inverseBindMatrices")
    for movement in model.get("animations", []):
        for sampler in movement["samplers"]:
            yield from (sampler["input"], sampler["output"])
    for node in model.get("nodes", []):
        yield from (node.get("extensions") or {}).get("EXT_mesh_gpu_instancing", {}).get("attributes", {}).values()


def _drop_pictures(model):
    """Leave out the textures and images that no material uses any more."""
    infos = _infos(model["materials"]) + _infos(model.get("extensions", {}))
    for info, name, key in ((infos, "textures", "index"), (None, "images", "source")):
        holders = info if info is not None else list(_holders(model["textures"], "source")) + list(_holders(model.get("extensions", {}), "source"))
        used = sorted({holder[key] for holder in holders})
        for holder in holders:
            holder[key] = used.index(holder[key])
        model[name] = [model[name][number] for number in used]
