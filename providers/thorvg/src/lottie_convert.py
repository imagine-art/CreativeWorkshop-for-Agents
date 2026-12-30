"""Put a Lottie animation in another kind of file without changing what it says.

The three kinds hold the same JSON: plain, zipped with its pictures (.lottie), or gzipped (a Telegram sticker).
So the JSON is moved as it is, and only a sticker is changed, to the size and speed Telegram asks for.
"""
import base64
import binascii
import gzip
import io
import json
import os
import posixpath
import re
import shutil
import urllib.parse
import zipfile

import lottie_file
from lottie_file import Stop

KINDS = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif",
         "svg": "image/svg+xml", "mp3": "audio/mpeg", "wav": "audio/wav"}
ENDINGS = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp", "image/gif": "gif",
           "image/svg+xml": "svg"}
EMBEDDED = re.compile(r"data:([^;,]+);base64,(.*)", re.DOTALL)

# What Telegram accepts: https://core.telegram.org/stickers#animated-stickers-and-emoji
SIDE, SPEED, LONGEST, LARGEST = 512, 60, 3, 64 * 1024
SCENE, NOTHING, SHAPES = 0, 3, 4
LAYERS = {1: "solids", 2: "pictures", 5: "text", 13: "3D layers"}
SHAPE_KINDS = {"mm": "merged paths", "sr": "stars", "gs": "gradient strokes", "rp": "repeaters"}


def convert(path, settings, out_dir):
    wanted = settings["format"]
    lottie, files = lottie_file.load(path)
    out = os.path.join(out_dir, f"animation.{wanted}")
    props = {}
    try:
        if wanted == "lottie" and zipfile.is_zipfile(path):
            shutil.copyfile(path, out)      # a package already, with everything it holds
        else:
            _embed(lottie, files)
            if wanted == "tgs":
                lottie = _sticker(lottie)
            data = {"lottie": _package, "json": _json, "tgs": _compressed}[wanted](lottie)
            with open(out, "wb") as f:
                f.write(data)
            left = _left_behind(path)
            if left:
                props["warnings"] = [f"Only the first animation was converted. The package also holds {left}."]
    except lottie_file.DAMAGED:
        raise lottie_file.damaged() from None
    props.update(width=lottie["w"], height=lottie["h"], fps=lottie["fr"],
                 duration_sec=round((lottie["op"] - lottie["ip"]) / lottie["fr"], 3))
    return {"animation": {"path": out, "format": wanted, "props": props}}


def _layers(lottie):
    """Every layer, also hidden ones and those inside scenes."""
    scenes = [asset["layers"] for asset in lottie.get("assets") or [] if "layers" in asset]
    return [layer for layers in [lottie["layers"], *scenes] for layer in layers]


def _embed(lottie, files):
    """Write the pictures and sounds of a package into the animation itself."""
    layers = _layers(lottie)
    used = {layer.get("refId") for layer in layers}
    pictures = {asset.get("id") for asset in lottie.get("assets") or [] if asset.get("p")}
    missing = [str(layer.get("refId", "?")) for layer in layers
               if layer.get("ty") == 2 and layer.get("refId") not in pictures]
    for asset in lottie.get("assets") or []:
        if "layers" in asset or not asset.get("p") or asset["p"].startswith("data:"):
            continue
        name = posixpath.basename(asset["p"])
        if name in files:
            kind = KINDS.get(posixpath.splitext(name)[1][1:].lower(), "application/octet-stream")
            asset.update(u="", p=f"data:{kind};base64,{base64.b64encode(files[name]).decode('ascii')}", e=1)
        elif asset.get("id") in used:
            missing.append(name)
    if missing:
        raise Stop("animation.missing-pictures", f"the animation needs files that are not in it: {', '.join(missing)}",
                   "export it again with its images included, or as .lottie")


def _left_behind(path):
    """The parts of a package that a single animation has no place for, in words."""
    if not zipfile.is_zipfile(path):
        return ""
    with zipfile.ZipFile(path) as package:
        names = [name for name in package.namelist() if not name.endswith("/")]
    count = {word: sum(name.startswith(folders) for name in names) for word, folders in {
        "animation": ("a/", "animations/"), "theme": ("t/", "themes/"),
        "interaction": ("s/", "states/"), "font": ("f/", "fonts/")}.items()}
    count["animation"] -= 1
    found = [f"{n} {word}{'s' * (n > 1)}" for word, n in count.items() if n > 0]
    return " and ".join([", ".join(found[:-1]), found[-1]] if len(found) > 1 else found)


def _json(lottie):
    return json.dumps(lottie, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _package(lottie):
    """A version 1 package, which every player reads. Version 2 only adds themes and interactions."""
    pictures = {}
    for asset in lottie.get("assets") or []:
        embedded = EMBEDDED.fullmatch(asset.get("p") or "") if "layers" not in asset else None
        ending = ENDINGS.get(embedded[1].lower()) if embedded else None
        if ending:
            try:
                data = base64.b64decode(urllib.parse.unquote_to_bytes(embedded[2]))
            except binascii.Error:
                continue        # leave it as it was found
            name = pictures.setdefault(data, f"image_{len(pictures)}.{ending}")
            asset.update(u="images/", p=name, e=0)
    manifest = {"version": "1", "generator": "CreativeWorkshop", "animations": [{"id": "animation"}]}
    files = {"manifest.json": _json(manifest), "animations/animation.json": _json(lottie),
             **{f"images/{name}": data for data, name in pictures.items()}}
    return _zip(files)


def _zip(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in files.items():
            archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)     # no date, so equal input gives equal files
    return out.getvalue()


def _compressed(lottie):
    data = gzip.compress(_json(lottie), 9, mtime=0)
    if len(data) > LARGEST:
        raise Stop("sticker.too-large", f"the sticker is {len(data) / 1024:.0f} KB, and Telegram takes 64 KB at most",
                   "use fewer shapes and keyframes, then export it again")
    return data


def _sticker(lottie):
    used = _not_allowed(lottie)
    if used:
        raise Stop("sticker.not-allowed", f"Telegram stickers cannot have {', '.join(used)}",
                   "remove them or turn them into plain shapes, then export the animation again")
    seconds = (lottie["op"] - lottie["ip"]) / lottie["fr"]
    if seconds > LONGEST + 0.001:
        raise Stop("sticker.too-long", f"the animation takes {seconds:.1f} seconds, and Telegram takes 3 at most",
                   "shorten it, then export it again")
    if lottie["fr"] != SPEED:
        _retime(lottie, SPEED / lottie["fr"])
    if (lottie["w"], lottie["h"]) != (SIDE, SIDE):
        lottie = _fit(lottie)
    return {"tgs": 1, **lottie}


def _not_allowed(lottie):
    found = {"theme values (slots)"} if lottie.get("slots") else set()
    for layer in _layers(lottie):
        if layer["ty"] not in (SCENE, NOTHING, SHAPES):
            found.add(LAYERS.get(layer["ty"], "sound, video or other special layers"))
        found.update(name for name, used in {
            "3D layers": layer.get("ddd"), "auto-oriented layers": layer.get("ao"),
            "time remapping": layer.get("tm"), "time stretching": layer.get("sr", 1) != 1,
            "effects": layer.get("ef") or layer.get("sy"), "masks": layer.get("masksProperties"),
        }.items() if used)
        for part in _parts(layer):
            if isinstance(part.get("x"), str) and "k" in part:
                found.add("expressions")
        for part in _parts(layer.get("shapes")):
            if isinstance(part.get("ty"), str) and part["ty"] in SHAPE_KINDS:
                found.add(SHAPE_KINDS[part["ty"]])
    return sorted(found)


def _parts(value):
    """Every object inside a value, and the value itself."""
    if isinstance(value, dict):
        yield value
    for item in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        yield from _parts(item)


def _retime(lottie, factor):
    """Count in other frames, so that everything still happens at the same second."""
    def scale(part, *keys):
        for key in keys:
            if key in part:
                part[key] = _tidy(part[key] * factor)

    for layer in _layers(lottie):
        scale(layer, "ip", "op", "st")
        for part in _parts(layer):
            if isinstance(part.get("k"), list):
                for key in part["k"]:
                    if isinstance(key, dict):
                        scale(key, "t")
    for marker in lottie.get("markers") or []:
        scale(marker, "tm", "dr")
    for asset in lottie.get("assets") or []:
        scale(asset, "fr")
    start, end = round(lottie["ip"] * factor), round(lottie["op"] * factor)
    lottie.update(fr=SPEED, ip=start, op=max(start + 1, end))


def _tidy(number):
    number = round(number, 3)
    return int(number) if number == int(number) else number


def _fit(lottie):
    """Show the whole animation as one scene, in the middle of a square canvas."""
    width, height = lottie["w"], lottie["h"]
    size = 100 * SIDE / max(width, height)
    assets = lottie.get("assets") or []
    name = "animation"
    while any(asset.get("id") == name for asset in assets):
        name += "_"
    place = {"o": 100, "r": 0, "p": [SIDE / 2, SIDE / 2, 0], "a": [width / 2, height / 2, 0], "s": [size, size, 100]}
    scene = {"ty": SCENE, "refId": name, "ind": 1, "w": width, "h": height, "ddd": 0, "sr": 1, "bm": 0, "ao": 0,
             "ip": lottie["ip"], "op": lottie["op"], "st": 0, "ks": {key: {"a": 0, "k": value} for key, value in place.items()}}
    return {**lottie, "w": SIDE, "h": SIDE, "assets": [*assets, {"id": name, "layers": lottie["layers"]}], "layers": [scene]}
