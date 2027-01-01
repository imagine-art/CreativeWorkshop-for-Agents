"""Read a glTF or GLB file, give its triangles new texture coordinates and one picture, and leave everything else as it is."""
import base64
import copy
import json
import os
import re
import struct
from urllib.parse import unquote_to_bytes

import numpy as np

KINDS = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
TRIANGLES, STRIP, FAN = 4, 5, 6
PACKED = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression")
# Extensions in which every number that points to a picture or to data is found below. Others may hold more of them.
KNOWN = ("EXT_texture_webp", "EXT_texture_avif", "EXT_mesh_gpu_instancing")
VARIANTS, OLD_KIND = "KHR_materials_variants", "KHR_materials_pbrSpecularGlossiness"


class Unreadable(ValueError):
    """Say what is wrong with the file, and which kind of problem it is."""

    def __init__(self, message, code="model.unreadable", fix="export it again, best as glb"):
        super().__init__(message)
        self.code, self.fix = code, fix


class Part:
    """The triangles of one primitive: the points they use, the point at each corner, and where the first copy of the part stands.

    Many parts can share one long list of points, so each remembers only which ones are its own."""

    def __init__(self, primitive, corners, points, place):
        self.primitive, self.place = primitive, place
        self.own, corners = np.unique(corners, return_inverse=True)
        self.corners, self.points = corners.reshape(-1, 3), points[self.own]


class Model:
    packed = PACKED         # what keeps the data from being read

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
        if any(name in self.json.get("extensionsUsed", []) for name in self.packed):
            raise Unreadable("this model is packed with mesh compression, which cannot be opened here", "model.compressed",
                             "export it again without mesh compression")
        self.buffers = [block if "uri" not in buffer else self._inside(buffer["uri"]) for buffer in self.json.get("buffers", [])]
        for buffer, content in zip(self.json.get("buffers", []), self.buffers):
            if content is None or len(content) < buffer["byteLength"]:
                raise Unreadable("a part of the data of this model is missing", fix="download or export it again")
        for image in self.json.get("images", []):
            if "uri" in image:
                self._inside(image["uri"])
        self.parts = self._parts()

    def _inside(self, uri):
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
        rows = self._rows(accessor, accessor["count"], kind, width)
        if "sparse" in accessor:
            sparse = accessor["sparse"]
            rows = rows.copy()
            where = self._rows(sparse["indices"], sparse["count"], np.dtype(KINDS[sparse["indices"]["componentType"]]), 1).ravel()
            rows[where] = self._rows(sparse["values"], sparse["count"], kind, width)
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
        """Where the first copy of each mesh stands."""
        nodes, places = self.json.get("nodes", []), {}
        below = {child for node in nodes for child in node.get("children", [])}
        waiting = [(number, np.eye(4)) for number in range(len(nodes)) if number not in below][::-1]
        seen = set()
        while waiting:
            number, place = waiting.pop()
            if number in seen:
                raise Unreadable("the parts of this model are fastened to each other in a circle")
            seen.add(number)
            node = nodes[number]
            place = place @ _matrix(node)
            if "mesh" in node:
                places.setdefault(node["mesh"], np.eye(4) if "skin" in node else place)        # bones place it instead
            waiting += [(child, place) for child in reversed(node.get("children", []))]
        return places

    def _parts(self):
        places, parts = self._places(), []
        for number, mesh in enumerate(self.json.get("meshes", [])):
            for primitive in mesh["primitives"]:
                if primitive.get("mode", TRIANGLES) not in (TRIANGLES, STRIP, FAN) or "POSITION" not in primitive["attributes"]:
                    continue
                points = self.values(primitive["attributes"]["POSITION"])
                order = self.raw(primitive["indices"]).ravel().astype(np.int64) if "indices" in primitive else np.arange(len(points))
                corners = _triangles(order, primitive.get("mode", TRIANGLES))
                if len(corners) and corners.max() >= len(points):
                    raise Unreadable("some surfaces of this model use corners that are not in the file", fix="download or export it again")
                if len(corners):
                    parts.append(Part(primitive, corners, points, places.get(number, np.eye(4))))
                    if not np.isfinite(parts[-1].points).all():
                        raise Unreadable("some corners of this model have no place")
        return parts

    def colour(self, part):
        """How this part gets its colour now: its picture or None, places in the picture, and a tint for each point."""
        primitive = part.primitive
        material = self._material(primitive)
        holder, picture, factor = _slot(material)
        tint = np.tile(np.array(holder.get(factor, [1, 1, 1, 1]), np.float64), (len(part.own), 1))
        if "COLOR_0" in primitive["attributes"]:
            own = self.values(primitive["attributes"]["COLOR_0"])[part.own]
            tint[:, :own.shape[1]] *= own
        info = holder.get(picture)
        if info is None:
            return None, None, tint
        turn = info.get("extensions", {}).get("KHR_texture_transform", {})
        layer = f"TEXCOORD_{turn.get('texCoord', info.get('texCoord', 0))}"
        if layer not in primitive["attributes"]:
            return None, None, tint
        spots = self.values(primitive["attributes"][layer])[part.own, :2] * turn.get("scale", [1, 1])
        angle = turn.get("rotation", 0)
        spots = spots @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) + turn.get("offset", [0, 0])
        return info["index"], spots, tint

    def picture(self, number):
        """The file of a texture, how it goes on past its edges (across, down), and whether its pixels stay sharp."""
        texture = self.json["textures"][number]
        source = next((texture["extensions"][name]["source"] for name in ("EXT_texture_webp", "EXT_texture_avif")
                       if name in texture.get("extensions", {})), texture.get("source"))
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
        return self.json["materials"][primitive["material"]] if "material" in primitive else {}

    def write(self, path, places, picture):
        """Save as GLB. places holds the new texture coordinates of the corners of each part, picture is a PNG file."""
        model = self.json
        before = len(model.setdefault("bufferViews", []))
        model.setdefault("materials", []), model.setdefault("textures", []), model.setdefault("images", [])
        self.added = []
        look = len(model["textures"])
        sampler = {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}
        model.setdefault("samplers", []).append(sampler)
        model["images"].append({"mimeType": "image/png", "bufferView": self._add(picture)})
        model["textures"].append({"source": len(model["images"]) - 1, "sampler": len(model["samplers"]) - 1})
        layers = self._dress(look)
        old = set()
        for part, spots in zip(self.parts, places):
            old.update(self._rewrite(part, spots, layers))
        # An unfamiliar extension may still refer to an original accessor by number.
        known = all(name.startswith("KHR_") or name in KNOWN for name in model.get("extensionsUsed", []))
        if known:
            used = set(_accessors(model))
            for number in old - used:       # nothing uses the old lists any more; an entry without data keeps the numbers of the others
                for key in ("bufferView", "byteOffset", "sparse"):
                    model["accessors"][number].pop(key, None)
            _drop_pictures(model)
        self._save(path, keep=0 if known else before)

    def _dress(self, look):
        """Put the new picture into the materials. Returns the new number of each old layout that other pictures still use."""
        model = self.json
        materials = model["materials"]
        own = [part.primitive for part in self.parts]
        first, plain = {id(primitive) for primitive in own}, None
        for primitive in own:
            if "material" not in primitive:
                if plain is None:
                    plain = len(materials)
                    materials.append({"pbrMetallicRoughness": {"metallicFactor": 0}})
                primitive["material"] = plain
        shown = {primitive["material"] for primitive in own}
        # The look that the file opens with is painted, also when it is chosen by its name.
        choices = [choice for primitive in own for choice in primitive.get("extensions", {}).get(VARIANTS, {}).get("mappings", [])
                   if choice["material"] != primitive["material"]]
        others = {primitive["material"] for mesh in model["meshes"] for primitive in mesh["primitives"]
                  if id(primitive) not in first and "material" in primitive}
        before = {number: copy.deepcopy(materials[number]) for number in shown | {choice["material"] for choice in choices}}
        for number in sorted(shown):
            for holder, picture, factor in _slots(materials[number]):
                holder[picture] = {"index": look}
                holder[factor] = [1, 1, 1, 1]
        moved = {number: _infos(materials[number], look) for number in shown}
        # A material that lines, points or another variant use as well needs a copy that still has its own colour.
        for primitive in (primitive for mesh in model["meshes"] for primitive in mesh["primitives"]):
            if id(primitive) not in first and primitive.get("material") in shown & others:
                primitive["material"] = self._copy(before, primitive["material"], "kept")
        for choice in choices:
            number = choice["material"]
            if number in shown | others:
                choice["material"] = self._copy(before, number, "variant")
                moved[choice["material"]] = _infos(materials[choice["material"]])
            else:
                moved[number] = _infos(materials[number])
        layers = {old: new for new, old in enumerate(sorted({_layer(info) for infos in moved.values() for info in infos}), 1)}
        for info in (info for infos in moved.values() for info in infos):
            turn = info.get("extensions", {}).get("KHR_texture_transform", {})
            info["texCoord"] = layers[_layer(info)]
            turn.pop("texCoord", None)
        return layers

    def _copy(self, before, number, kind):
        copies = self.__dict__.setdefault("copies", {})
        if (number, kind) not in copies:
            self.json["materials"].append(copy.deepcopy(before[number]))
            copies[number, kind] = len(self.json["materials"]) - 1
        return copies[number, kind]

    def _rewrite(self, part, spots, layers):
        """Give one primitive its new places. A point on a cut gets one copy for each side."""
        primitive, corners, spots = part.primitive, part.own[part.corners.ravel()], spots.reshape(-1, 2).astype("<f4")
        rows = np.empty(len(corners), [("point", "<i8"), ("spot", "<i8")])
        rows["point"], rows["spot"] = corners, spots.view("<i8").ravel()
        _, first, order = np.unique(rows, return_index=True, return_inverse=True)
        points = corners[first]
        attributes, old = {}, list(primitive["attributes"].values()) + ([primitive["indices"]] if "indices" in primitive else [])
        for name, number in primitive["attributes"].items():
            layer = re.fullmatch(r"TEXCOORD_(\d+)", name)
            if layer:
                name = f"TEXCOORD_{layers[int(layer[1])]}" if int(layer[1]) in layers else None
            elif name.startswith("COLOR_"):
                name = None         # it is in the picture now, and would tint it a second time
            if name:
                attributes[name] = self._pick(number, points)
        attributes["TEXCOORD_0"] = self._list(spots[first], {"componentType": 5126, "type": "VEC2"})
        primitive["attributes"] = attributes
        for target in primitive.get("targets", []):
            old += target.values()
            for name in [name for name in target if name.startswith(("TEXCOORD_", "COLOR_"))]:
                del target[name]
            target.update({name: self._pick(number, points) for name, number in target.items()})
        wide = len(points) > 65535
        primitive["indices"] = self._list(order.ravel().astype("<u4" if wide else "<u2")[:, None],
                                          {"componentType": 5125 if wide else 5123, "type": "SCALAR"}, 34963)
        primitive.pop("mode", None)
        return old

    def _pick(self, number, points):
        accessor = self.json["accessors"][number]
        kept = {key: value for key, value in accessor.items() if key not in ("bufferView", "byteOffset", "sparse", "count", "min", "max")}
        return self._list(self.raw(number)[points], kept, limits="min" in accessor)

    def _list(self, rows, accessor, target=34962, limits=False):
        if limits:
            accessor = {**accessor, "min": rows.min(0).tolist(), "max": rows.max(0).tolist()}
        size, content, view = rows.dtype.itemsize * rows.shape[1], rows, {"target": target} if target else {}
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


def _slots(material):
    """Each place where a material holds its colour: the object, the name of the picture and of the plain colour."""
    old = material.get("extensions", {}).get(OLD_KIND)
    if old is not None:
        yield old, "diffuseTexture", "diffuseFactor"
    yield material.setdefault("pbrMetallicRoughness", {}), "baseColorTexture", "baseColorFactor"


def _slot(material):
    return next(_slots(dict(material)))


def _infos(value, but=None):
    """Everything in a material that points to a texture, also in extensions."""
    found = []
    if isinstance(value, dict):
        for key, inner in value.items():
            if key.endswith("Texture") and isinstance(inner, dict) and "index" in inner:
                if inner["index"] != but:
                    found.append(inner)
            elif key != "extras":
                found += _infos(inner, but)
    elif isinstance(value, list):
        for inner in value:
            found += _infos(inner, but)
    return found


def _layer(info):
    return info.get("extensions", {}).get("KHR_texture_transform", {}).get("texCoord", info.get("texCoord", 0))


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
        yield from node.get("extensions", {}).get("EXT_mesh_gpu_instancing", {}).get("attributes", {}).values()


def _drop_pictures(model):
    """Leave out the textures and images that no material uses any more."""
    infos = _infos(model["materials"]) + _infos(model.get("extensions", {}))
    for info, name, key in ((infos, "textures", "index"), (None, "images", "source")):
        holders = info if info is not None else list(_holders(model["textures"], "source")) + list(_holders(model.get("extensions", {}), "source"))
        used = sorted({holder[key] for holder in holders})
        for holder in holders:
            holder[key] = used.index(holder[key])
        model[name] = [model[name][number] for number in used]
