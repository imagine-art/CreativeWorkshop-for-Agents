"""gltfpack provider: optimise and compress 3D models and their textures with the prebuilt gltfpack binary."""
import json
import os
import re
import struct
import subprocess
import sys

PROVIDER = "gltfpack"


class Unsupported(LookupError):
    """The requested operation is not registered here."""


def _binary():
    name = "gltfpack.exe" if os.name == "nt" else "gltfpack"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(sys.prefix, "bin")
    found = os.path.join(bin_dir, name)
    if not os.path.isfile(found):
        raise ValueError("the verified 3D converter is missing. Prepare the tool again")
    return found


def _glb(document, data):
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    data += b"\0" * (-len(data) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(data), len(text), b"JSON") + text
            + struct.pack("<I4s", len(data), b"BIN\0") + data)


def _glb_document(path):
    with open(path, "rb") as f:
        header = f.read(20)
        if len(header) == 20:
            magic, version, size, length, kind = struct.unpack("<4sIII4s", header)
            if (magic == b"glTF" and version == 2 and size == os.path.getsize(path)
                    and kind == b"JSON" and length <= size - 20):
                return json.loads(f.read(length))
    raise ValueError("expected a complete GLB 2.0 file")


def _document(path):
    if path.lower().endswith(".glb"):
        return _glb_document(path)
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def _check_embedded(path):
    # Only the input file travels through storage. Do not silently discard linked materials.
    if path.lower().endswith(".obj"):
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            external = any(line.split(None, 1)[:1] == ["mtllib"] for line in f)
    else:
        model = _document(path)
        external = any("uri" in part and not part["uri"].lower().startswith("data:")
                       for key in ("buffers", "images") for part in model.get(key, []))
    if external:
        raise ValueError("this model links to other files. Export a self-contained GLB with embedded textures first")


def _run(inputs, out_dir, extra, losses=None):
    source = inputs["mesh"]["path"]
    if not source.lower().endswith((".glb", ".gltf", ".obj")):
        raise ValueError("gltfpack reads GLB, glTF or OBJ: convert with 3d.format.convert first")
    _check_embedded(source)
    out = os.path.join(out_dir, "mesh.glb")
    # -kn and -km keep node and material names, which game and web code look up
    done = subprocess.run([_binary(), "-i", source, "-o", out, "-kn", "-km", *extra],
                          capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    if done.returncode or not os.path.isfile(out):
        raise ValueError((done.stderr or done.stdout).strip() or "gltfpack failed")
    # gltfpack reports parts it had to leave out as warnings and still succeeds
    lost = losses and losses.search(done.stdout + done.stderr)
    if lost:
        raise ValueError("part of the model would be lost: " + lost.group(1))
    if not _glb_document(out).get("meshes"):
        raise ValueError("the result contains no mesh geometry")
    return {"mesh": {"path": out, "format": "glb",
                     "props": {"bytes": os.path.getsize(out), "source_bytes": os.path.getsize(source)}}}


def optimize(inputs, s, out_dir):
    return _run(inputs, out_dir, ["-noq"])


def compress(inputs, s, out_dir):
    return _run(inputs, out_dir, ["-cc" if s.get("level") == "high" else "-c"])


LOSSES = re.compile(r"^Warning: ((?:unable to|required extension|ignoring primitive) .*)", re.MULTILINE)
# UASTC output depends on the number of threads, so it is fixed to give the same file on every computer
TEXTURES = {"webp": ["-tw"], "ktx2": ["-tc"], "ktx2-detailed": ["-tu", "-tj", "4"]}


def _size_limit(s):
    """gltfpack rounds each side up to a multiple of 4 after it scales, so a limit in between would be passed."""
    limit = s.get("max_size") or 0
    if 0 < limit < 4:
        raise ValueError("the sides of these textures are multiples of 4 pixels. Use a max_size of 4 or more")
    return ["-tl", str(limit - limit % 4)] if limit else []


def _texture_kinds(model):
    return {image.get("mimeType") or image.get("uri", "")[5:].split(";")[0] for image in model.get("images", [])}


def _texture_bytes(model):
    views = model.get("bufferViews", [])
    return sum(views[image["bufferView"]]["byteLength"] if "bufferView" in image
               else len(image.get("uri", "").partition(",")[2].rstrip("=")) * 3 // 4
               for image in model.get("images", []))


def _vertex_data(model):
    """What the vertices of each part that is in use hold: [(name of the material, {attribute or morph attribute})]."""
    used = {node["mesh"] for node in model.get("nodes", []) if "mesh" in node}
    found = []
    for index in sorted(used):
        for part in model["meshes"][index]["primitives"]:
            names = set(part["attributes"])
            for number, target in enumerate(part.get("targets", []), 1):
                names |= {f"{name} of morph target {number}" for name in target}
            material = model["materials"][part["material"]].get("name") if "material" in part else None
            found.append((material, names))
    return found


def _lost_vertex_data(before, after):
    """The names in a part that no part of the result with the same material has all of."""
    kept, lost = _vertex_data(after), set()
    for material, names in _vertex_data(before):
        if (material, names) not in kept:
            lost |= min((names - others for other, others in kept if other == material), key=len, default=names)
    return sorted(lost)


def _mend_morphed_tangents(path):
    """gltfpack writes four numbers for each morphed tangent, and glTF allows three. The fourth is always 0, so skip it."""
    model = _glb_document(path)
    parts = [part for mesh in model["meshes"] for part in mesh["primitives"]]
    morphed = {target["TANGENT"] for part in parts for target in part.get("targets", []) if "TANGENT" in target}
    wrong = [model["accessors"][index] for index in morphed if model["accessors"][index]["type"] == "VEC4"]
    if not wrong:
        return
    for accessor in wrong:
        accessor["type"] = "VEC3"
        model["bufferViews"][accessor["bufferView"]].setdefault("byteStride", 16)
        for limit in ("min", "max"):
            if limit in accessor:
                accessor[limit] = accessor[limit][:3]
    with open(path, "rb") as f:
        f.seek(12)
        f.seek(28 + struct.unpack("<I", f.read(4))[0])
        data = f.read()
    with open(path, "wb") as f:
        f.write(_glb(model, data))


def compress_textures(inputs, s, out_dir):
    source = inputs["mesh"]["path"]
    if not source.lower().endswith((".glb", ".gltf")):
        raise ValueError("only GLB and glTF models hold their textures inside. Export a GLB with embedded textures first")
    model = _document(source)
    kinds = _texture_kinds(model)
    if not kinds:
        raise ValueError("this model has no textures to compress. Use 3d.format.compress to shrink its shape")
    if kinds & {"image/webp", "image/ktx2"}:
        # gltfpack would pass these through at their old size and quality
        raise ValueError("this model already has WebP or KTX2 textures. Start from the version with PNG or JPEG textures")
    # -kv keeps what no material uses, such as spare UV sets and tangents
    extra = ["-noq", "-ke", "-ac", "-af", "0", "-kv", *TEXTURES[s.get("format", "webp")],
             "-tq", str(max(1, round(s.get("quality", 80) / 10)))]
    extra += _size_limit(s)
    result = _run(inputs, out_dir, extra, LOSSES)
    out = result["mesh"]["path"]
    _mend_morphed_tangents(out)
    packed = _glb_document(out)
    lost = sorted(set(model.get("extensions", {})) - set(packed.get("extensions", {}))) + _lost_vertex_data(model, packed)
    if lost:
        os.remove(out)
        raise ValueError("this model holds extra data that would be lost: " + ", ".join(lost))
    result["mesh"]["props"]["bytes"] = os.path.getsize(out)
    before, after = _texture_bytes(model), _texture_bytes(packed)
    if s.get("format", "webp") == "webp" and after >= before:
        raise ValueError(f"the textures are already small: {before} bytes would become {after}. "
                         "Try a lower quality or a max_size")
    result["mesh"]["props"].update(texture_bytes=after, source_texture_bytes=before)
    return result


HANDLERS = {
    "3d.format.optimize": optimize,
    "3d.format.compress": compress,
    "3d.texture.compress": compress_textures,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise Unsupported(cap)
    return {"outputs": HANDLERS[cap](params["inputs"], params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": "1.3",
            "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        rid = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("expected a request object")
            rid = req.get("id")
            method = METHODS.get(req.get("method"))
            if method is None:
                resp = _error(rid, "protocol.unknown-method", "unknown method", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except Unsupported as exc:
            resp = _error(rid, "provider.unsupported", f"gltfpack does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid 3D model")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
