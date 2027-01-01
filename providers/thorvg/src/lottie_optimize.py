"""Shrink a Lottie animation without changing what it shows.

The animation is read as JSON (or taken out of a .lottie package, with its pictures embedded), checked
to be a real Lottie file, and written again with fewer bytes: long decimal numbers are rounded, editor
names and metadata are dropped, hidden layers and the assets nothing shows any more are removed, and
the JSON is written without spaces. Timing, layer order and every visible shape stay as they were.
"""
import base64
import binascii
import io
import json
import math
import os
import posixpath
import zipfile

from lottie_file import Stop

MAX_BYTES = 50 * 1024 * 1024
REQUIRED = ("v", "fr", "ip", "op", "w", "h", "layers")
NUMBERS = ("fr", "ip", "op", "w", "h")
# Keys whose numbers are types, indexes, flags or counts: they are never rounded.
WHOLE = {"ty", "ind", "parent", "ix", "cix", "bm", "tt", "tp", "td", "sr", "st", "ddd", "ao", "np", "nm",
         "d", "t", "e", "j", "tr", "sy", "f", "m", "pt", "r", "mode", "inv", "hd", "cp", "pe", "sc"}
# Keys that hold text, where a number-looking value is still text and lists are left alone.
TEXT = {"nm", "mn", "ln", "cl", "id", "refId", "u", "ch", "fName", "fFamily", "fStyle", "matchName"}
NAMES = ("nm", "mn", "ln", "cl")
EDITOR = ("meta",)
# Static transform values that every player assumes when the property is missing.
DEFAULTS = {"o": [100], "r": [0], "rx": [0], "ry": [0], "rz": [0], "sk": [0], "sa": [0],
            "s": [100, 100, 100], "a": [0, 0, 0]}


def optimize(path, settings, out_dir):
    raw = _read_bytes(path)
    lottie = _load(raw)
    _check_lottie(lottie)
    before = _count_layers(lottie)
    assets_before = len(lottie.get("assets") or [])

    if settings["remove_hidden"]:
        _drop_hidden(lottie)
    if settings["strip_names"]:
        _strip(lottie, NAMES)
    if settings["strip_metadata"]:
        _strip(lottie, EDITOR)
    if settings["strip_markers"]:
        lottie.pop("markers", None)
    _drop_empty(lottie)
    _drop_unused_assets(lottie)
    _tidy_transforms(lottie)
    if settings["recompress_images"]:
        _recompress_images(lottie)
    _round(lottie, int(settings["precision"]), None)

    data = json.dumps(lottie, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    out = os.path.join(out_dir, "optimized.json")
    with open(out, "wb") as f:
        f.write(data)
    saved = len(raw) - len(data)
    props = {
        "input_bytes": len(raw),
        "output_bytes": len(data),
        "saved_bytes": saved,
        "saved_percent": round(100.0 * saved / len(raw), 2) if raw else 0.0,
        "layers_removed": before - _count_layers(lottie),
        "assets_removed": assets_before - len(lottie.get("assets") or []),
        "width": lottie["w"],
        "height": lottie["h"],
        "frame_rate": lottie["fr"],
    }
    return {"animation": {"path": out, "format": "json", "props": props}}


def _read_bytes(path):
    try:
        size = os.path.getsize(path)
    except OSError:
        raise Stop("animation.unreadable", "the animation file could not be read", "check the file path") from None
    if size > MAX_BYTES:
        raise Stop("animation.too-large", f"the animation is {size // (1024 * 1024)} MB, larger than 50 MB",
                   "split the animation, or remove large embedded pictures first")
    with open(path, "rb") as f:
        return f.read()


def _load(raw):
    """The animation as a dict, from Lottie JSON or from the first animation of a .lottie package."""
    try:
        if zipfile.is_zipfile(io.BytesIO(raw)):
            return _from_package(raw)
        return json.loads(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise Stop("animation.unreadable", "this file is not text, so it is not Lottie JSON",
                   "export the animation again as Lottie JSON or .lottie") from None
    except (ValueError, RecursionError):
        raise Stop("animation.unreadable", "this file is not valid JSON, so it is not a Lottie animation",
                   "export the animation again as Lottie JSON or .lottie") from None
    except (zipfile.BadZipFile, KeyError, IndexError, TypeError, AttributeError):
        raise Stop("animation.unreadable", "this .lottie package does not hold a readable animation",
                   "export it again as .lottie, or unpack it and pass the Lottie JSON") from None


def _from_package(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as package:
        manifest = json.loads(package.read("manifest.json"))
        animations = manifest.get("animations") or []
        first = (manifest.get("activeAnimationId") or (manifest.get("initial") or {}).get("animation")
                 or animations[0]["id"])
        names = {name: posixpath.split(name) for name in package.namelist()}
        chosen = next((name for name, (folder, file) in names.items()
                       if folder in ("animations", "a") and file == f"{first}.json"), None)
        if chosen is None:
            chosen = next(name for name, (folder, file) in names.items()
                          if folder in ("animations", "a") and file.endswith(".json"))
        lottie = json.loads(package.read(chosen))
        pictures = {file: package.read(name) for name, (folder, file) in names.items()
                    if folder in ("images", "i") and file}
    if isinstance(lottie, dict):
        for asset in lottie.get("assets") or []:
            if not isinstance(asset, dict) or "layers" in asset or not isinstance(asset.get("p"), str):
                continue
            name = posixpath.basename(asset["p"])
            if name in pictures and not asset["p"].startswith("data:"):
                mime = "image/" + os.path.splitext(name)[1].lstrip(".").lower().replace("jpg", "jpeg")
                asset["p"] = f"data:{mime};base64," + base64.b64encode(pictures[name]).decode("ascii")
                asset["u"] = ""
                asset["e"] = 1
    return lottie


def _check_lottie(lottie):
    if not isinstance(lottie, dict):
        raise Stop("animation.not-lottie", "this JSON is not a Lottie animation: it is not an object",
                   "pass a Lottie animation exported from an animation tool")
    missing = [key for key in REQUIRED if key not in lottie]
    if missing:
        raise Stop("animation.not-lottie",
                   f"this JSON is not a Lottie animation: it has no {', '.join(missing)}",
                   "pass a Lottie animation, which has v, fr, ip, op, w, h and layers")
    for key in NUMBERS:
        value = lottie[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise Stop("animation.not-lottie", f"this JSON is not a Lottie animation: {key} is not a number",
                       "export the animation again as Lottie JSON")
    if not isinstance(lottie["layers"], list) or not all(isinstance(layer, dict) for layer in lottie["layers"]):
        raise Stop("animation.not-lottie", "this JSON is not a Lottie animation: layers is not a list of layers",
                   "export the animation again as Lottie JSON")
    if lottie["op"] <= lottie["ip"] or lottie["fr"] <= 0 or lottie["w"] <= 0 or lottie["h"] <= 0:
        raise Stop("animation.not-lottie", "this Lottie animation has no size or no length",
                   "export the animation again with a width, a height and an end frame after the start")
    if "assets" in lottie and not isinstance(lottie["assets"], list):
        raise Stop("animation.not-lottie", "this Lottie animation has an assets value that is not a list",
                   "export the animation again as Lottie JSON")
    _check_finite(lottie)


def _check_finite(value, depth=0):
    if depth > 200:
        raise Stop("animation.unreadable", "this animation is nested too deeply to read",
                   "export the animation again as Lottie JSON")
    if isinstance(value, float) and not math.isfinite(value):
        raise Stop("animation.unreadable", "this animation holds a number that is not finite",
                   "export the animation again as Lottie JSON")
    if isinstance(value, dict):
        for item in value.values():
            _check_finite(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_finite(item, depth + 1)


def _walk(value, visit, key=None):
    visit(value, key)
    if isinstance(value, dict):
        for name, item in list(value.items()):
            _walk(item, visit, name)
    elif isinstance(value, list) and key not in TEXT:
        for item in value:
            _walk(item, visit, key)


def _layer_lists(lottie):
    """The top-level layers and the layers of every precomposition."""
    lists = [lottie["layers"]]
    for asset in lottie.get("assets") or []:
        if isinstance(asset, dict) and isinstance(asset.get("layers"), list):
            lists.append(asset["layers"])
    return lists


def _count_layers(lottie):
    return sum(len(layers) for layers in _layer_lists(lottie))


def _drop_hidden(lottie):
    for layers in _layer_lists(lottie):
        # A hidden layer can still position a visible child, including through other parents.
        indexed = {layer["ind"]: layer for layer in layers
                   if isinstance(layer, dict) and isinstance(layer.get("ind"), int)}
        needed = set()
        for layer in layers:
            if not isinstance(layer, dict) or layer.get("hd") is True:
                continue
            parent = layer.get("parent")
            while isinstance(parent, int) and parent in indexed and parent not in needed:
                needed.add(parent)
                parent = indexed[parent].get("parent")
        layers[:] = [layer for layer in layers
                     if not isinstance(layer, dict) or layer.get("hd") is not True
                     or (isinstance(layer.get("ind"), int) and layer["ind"] in needed)]
    _drop_hidden_shapes(lottie)


def _drop_hidden_shapes(value):
    if isinstance(value, dict):
        for name, item in value.items():
            if name in ("shapes", "it") and isinstance(item, list):
                item[:] = [shape for shape in item if not (isinstance(shape, dict) and shape.get("hd") is True)]
            _drop_hidden_shapes(item)
    elif isinstance(value, list):
        for item in value:
            _drop_hidden_shapes(item)


def _strip(value, keys):
    if isinstance(value, dict):
        for key in keys:
            if key in EDITOR and key in value:
                del value[key]
            elif isinstance(value.get(key), str):
                del value[key]
        for item in value.values():
            _strip(item, keys)
    elif isinstance(value, list):
        for item in value:
            _strip(item, keys)


def _drop_empty(value):
    """Remove empty effect, mask and style lists, which change nothing when drawn."""
    if isinstance(value, dict):
        for key in ("ef", "masksProperties", "sy"):
            if key in value and value[key] == []:
                del value[key]
        for item in value.values():
            _drop_empty(item)
    elif isinstance(value, list):
        for item in value:
            _drop_empty(item)


def _refs(layers, found):
    for layer in layers:
        if isinstance(layer, dict) and isinstance(layer.get("refId"), str):
            found.add(layer["refId"])


def _drop_unused_assets(lottie):
    assets = lottie.get("assets")
    if not isinstance(assets, list):
        return
    by_id = {asset["id"]: asset for asset in assets if isinstance(asset, dict) and isinstance(asset.get("id"), str)}
    used, todo = set(), set()
    _refs(lottie["layers"], todo)
    while todo:
        name = todo.pop()
        if name in used:
            continue
        used.add(name)
        asset = by_id.get(name)
        if asset and isinstance(asset.get("layers"), list):
            nested = set()
            _refs(asset["layers"], nested)
            todo |= nested - used
    kept = [asset for asset in assets
            if not (isinstance(asset, dict) and isinstance(asset.get("id"), str)) or asset["id"] in used]
    lottie["assets"] = kept


def _is_default(prop, default):
    if not isinstance(prop, dict) or prop.get("a", 0) != 0 or "x" in prop:
        return False
    value = prop.get("k")
    values = value if isinstance(value, list) else [value]
    if not values or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return False
    return all(float(v) == float(d) for v, d in zip(values, default)) and len(values) <= len(default)


def _tidy_transforms(value):
    """Drop static transform parts that equal the default, unless an expression drives them."""
    if isinstance(value, dict):
        transforms = [value["ks"]] if isinstance(value.get("ks"), dict) else []
        if value.get("ty") == "tr":
            transforms.append(value)
        for transform in transforms:
            for part, default in DEFAULTS.items():
                if part in transform and _is_default(transform[part], default):
                    del transform[part]
        for item in value.values():
            _tidy_transforms(item)
    elif isinstance(value, list):
        for item in value:
            _tidy_transforms(item)


def _round(value, precision, key):
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if key in WHOLE and value.is_integer():
            return int(value)
        rounded = round(value, precision)
        if rounded == 0:
            return 0
        return int(rounded) if rounded.is_integer() and abs(rounded) < 1e15 else rounded
    if isinstance(value, dict):
        for name, item in value.items():
            value[name] = _round(item, precision, name)
        return value
    if isinstance(value, list):
        if key in TEXT:
            return value
        return [_round(item, precision, key) for item in value]
    return value


def _recompress_images(lottie):
    """Save embedded PNG pictures again with the smallest lossless compression, when that is smaller."""
    from PIL import Image

    for asset in lottie.get("assets") or []:
        if not isinstance(asset, dict) or not isinstance(asset.get("p"), str) or not asset["p"].startswith("data:"):
            continue
        head, _, payload = asset["p"].partition(",")
        if not head.lower().endswith(";base64"):
            continue
        try:
            data = base64.b64decode(payload)
        except (binascii.Error, ValueError):
            continue
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            continue
        try:
            with Image.open(io.BytesIO(data)) as picture:
                picture.load()
                saved = io.BytesIO()
                picture.save(saved, "PNG", optimize=True, compress_level=9)
        except Exception:
            continue
        smaller = saved.getvalue()
        if len(smaller) < len(data):
            mime = head[5:].split(";")[0] or "image/png"
            asset["p"] = f"data:{mime};base64," + base64.b64encode(smaller).decode("ascii")
