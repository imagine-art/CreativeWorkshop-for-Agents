"""ImageHash provider: speaks provider-protocol@1 for perceptual image hashing."""
import hashlib
import json
import math
import os
import sys
import zipfile
from array import array

import imagehash
from PIL import Image, ImageChops, ImageOps, ImageStat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
import duplicates as album  # noqa: E402
import mosaic  # noqa: E402

# A phone photo can have 200 million pixels (16320 x 12240). Pillow refuses anything over 179 million as a possible
# decompression bomb, so such photos failed before any work was done; a real bomb is still refused over 420 million.
Image.MAX_IMAGE_PIXELS = 210_000_000

PROVIDER = "imagehash"


def _to_8bit(image):
    """Scale deep grays to 8-bit; Pillow's own convert() clips them, and every such picture hashes alike."""
    if image.mode == "F":
        low, high = image.getextrema()
        # The extrema skip values that are not a number; one of those spoils the sum.
        if not (math.isfinite(sum(array("f", image.tobytes()))) and low >= -0.125 and high <= 2.0):
            raise ValueError("this picture's float values are not all between -0.125 and 2: 0 is black and 1 is "
                             "white. Save it with values from 0 to 1, or as a 16-bit TIFF")
        return image.point(lambda value: value * 255 + 0.5).convert("L")       # the conversion clips
    if image.mode == "I":
        low, high = image.getextrema()
        if low < 0 or high > 65535:
            raise ValueError("this picture has whole-number values outside 0 to 65535, so it cannot be read as a "
                             "16-bit gray. Save it as an unsigned 16-bit TIFF")
    elif not image.mode.startswith("I;16"):
        return image
    samples = image.convert("I")
    transparent = samples.info.pop("transparency", None)
    image = samples.point(lambda value: (value + 128) / 257).convert("L")
    if transparent is not None:
        alpha = [255] * 65536
        alpha[transparent] = 0
        image.putalpha(samples.point(alpha, "L"))
    return image


def _visible_image(im, flatten=True):
    im.load()
    im = _to_8bit(ImageOps.exif_transpose(im))      # hash a photo the way viewers show it
    if flatten and (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
        # hashing drops alpha, so flatten onto grey to keep black and white artwork visible
        rgba = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", rgba.size, (128, 128, 128, 255)), rgba)
    return im


def _refuse_sequence(im):
    """Hashes describe one still picture, so do not pass off the first frame of a sequence as the whole file."""
    frames = getattr(im, "n_frames", 1)
    # Phone and camera photos (MPO) keep a preview or depth map as a second picture; viewers show the first one.
    if frames <= 1 or im.format == "MPO":
        return
    kind = "pages" if im.format == "TIFF" else "frames"
    raise ValueError(f"this file has {frames} {kind}, and a perceptual hash describes one still picture. "
                     "Use a single frame or page, for example one frame saved from the animation")


def perceptual_hash(inp, s, out_dir):
    size = int(s.get("hash_size", 8))
    if size not in (4, 8, 16, 32):
        raise ValueError("hash_size must be 4, 8, 16 or 32 for wavelet hashing")
    with Image.open(inp) as im:
        _refuse_sequence(im)
        im = _visible_image(im)
        data = {
            "hash_size": size,
            "phash": str(imagehash.phash(im, hash_size=size)),
            "dhash": str(imagehash.dhash(im, hash_size=size)),
            "ahash": str(imagehash.average_hash(im, hash_size=size)),
            "whash": str(imagehash.whash(im, hash_size=size)),
        }
    out = os.path.join(out_dir, "hashes.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"hashes": {"path": out, "format": "json", "props": data}}


def _photo_signature(archive, entry):
    with archive.open(entry) as stream, Image.open(stream, formats=album.PHOTO_FORMATS) as source:
        if not album.is_photo(source):
            raise ValueError("expected a single still photo up to 50 megapixels")
        image = _visible_image(source).convert("RGB")
        size = image.size
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        fingerprint = int(str(imagehash.phash(image)), 16)
        preview = image.resize((16, 16), Image.Resampling.BOX)
    with archive.open(entry) as stream:
        digest = hashlib.file_digest(stream, "sha256").digest()
    return {"name": entry.filename, "size": size, "hash": fingerprint, "preview": preview, "digest": digest}


def _photo_match(reference, other, distance):
    if reference["digest"] == other["digest"]:
        return "identical"
    if (reference["hash"] ^ other["hash"]).bit_count() > distance:
        return None
    w, h = reference["size"]
    x, y = other["size"]
    if abs(w * y - x * h) > 0.03 * max(w * y, x * h):
        return None
    # Grayscale hashes alone can match unrelated colors, especially on plain backgrounds.
    difference = ImageChops.difference(reference["preview"], other["preview"])
    if max(ImageStat.Stat(difference).rms) <= 20:
        return "similar"
    return None


def duplicates(inp, s, out_dir):
    distance = s.get("distance", 6)
    if type(distance) is not int or not 0 <= distance <= 16:
        raise ValueError("distance must be a whole number between 0 and 16")
    photos, skipped = [], []
    with zipfile.ZipFile(inp) as archive:
        entries = album.entries(archive)
        for entry in entries:
            if entry.flag_bits & 1 or entry.file_size > 100 * 1024 ** 2:
                skipped.append(entry.filename)
                continue
            try:
                photos.append(_photo_signature(archive, entry))
            except album.UNREADABLE:
                skipped.append(entry.filename)
    if not photos:
        raise ValueError("no readable still photos found in the ZIP")

    # Compare each candidate directly with the largest reference, avoiding chains of weak matches.
    photos.sort(key=lambda p: (-p["size"][0] * p["size"][1], p["name"]))
    groups, unique, assigned = [], [], set()
    for index, reference in enumerate(photos):
        if reference["name"] in assigned:
            continue
        matches = []
        for other in photos[index + 1:]:
            if other["name"] in assigned:
                continue
            match = _photo_match(reference, other, distance)
            if match:
                assigned.add(other["name"])
                matches.append({"file": other["name"], "match": match, "size": other["size"]})
        if matches:
            groups.append({"reference": reference["name"], "size": reference["size"], "matches": matches})
        else:
            unique.append(reference["name"])
    report = {"images": len(photos), "groups": groups, "unique": sorted(unique), "skipped": sorted(skipped)}
    path = os.path.join(out_dir, "duplicates.json")
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    return {"report": {"path": path, "format": "json", "props": {"images": len(photos), "groups": len(groups)}}}


def find_duplicates(inp, s, out_dir):
    report, unique = album.find(inp, s, out_dir, _visible_image)
    out = os.path.join(out_dir, "duplicates.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    numbers = {key: report[key] for key in ("photos", "unique", "copies", "bytes_saved")}
    return {"report": {"path": out, "format": "json", "props": numbers},
            "unique": {"path": unique, "format": "zip", "props": {"files": report["unique"]}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap == "image.analyze.duplicates":
        return {"outputs": duplicates(params["inputs"]["archive"]["path"], params.get("settings") or {}, params["output_dir"])}
    if cap == "image.organize.deduplicate":
        return {"outputs": find_duplicates(params["inputs"]["photos"]["path"], params.get("settings") or {},
                                           params["output_dir"])}
    if cap == "image.composite.photo-mosaic":
        inputs = params["inputs"]
        return {"outputs": {"image": mosaic.build(inputs["image"]["path"], inputs["photos"]["path"],
                                                  params.get("settings") or {}, params["output_dir"], _visible_image)}}
    if cap != "image.analyze.perceptual-hash":
        raise LookupError(cap)
    return {"outputs": perceptual_hash(params["inputs"]["image"]["path"],
                                       params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(imagehash, "__version__", "5.0.3"),
            "bindings": ["image.organize.deduplicate@1", "image.analyze.perceptual-hash@1", "image.analyze.duplicates@1",
                         "image.composite.photo-mosaic@1"]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"imagehash does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            fix = "check that the input is a valid image"
            if req.get("params", {}).get("capability", "").split("@")[0] in ("image.analyze.duplicates", "image.organize.deduplicate"):
                fix = "use a ZIP of still photos with unique names and no password"
            if req.get("params", {}).get("capability", "").startswith("image.composite.photo-mosaic@"):
                fix = "use a picture, and a ZIP of still photos with unique names and no password"
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", fix)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
