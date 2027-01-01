"""pi-heif provider: speaks provider-protocol@1 and opens HEIC photos.

A HEIC file says how to turn the photo in its own way, next to the note in the EXIF block, and the library follows it.
HDR photos keep light above the white of a screen, so they are brought into its range here.
"""
import io
import json
import os
import sys

import numpy as np
import pi_heif
from PIL import ExifTags, Image, UnidentifiedImageError

PROVIDER, VERSION = "pi-heif", "1.4.0"
CAPABILITY = "image.format.open-heic"
WHITE = 203                         # nits of plain white in an HDR picture (ITU-R BT.2408)
KNEE = 0.8                          # light above this share of white is pressed together instead of cut off
STRIP = 256                         # rows worked on at once, so that a large photo does not take gigabytes
SRGB, WIDE, P3 = 1, 9, 12           # numbers for the primaries and curves in ITU-T H.273
PQ, HLG = 16, 18
SHARES = {                  # how much each colour adds to the brightness, in the order red, green, blue
    SRGB: [0.2126, 0.7152, 0.0722], WIDE: [0.2627, 0.6780, 0.0593], P3: [0.2290, 0.6917, 0.0793]}
TO_SRGB = {
    WIDE: [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]],
    P3: [[1.2249, -0.2247, 0.0], [-0.0420, 1.0419, 0.0], [-0.0197, -0.0786, 1.0979]],
}


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _light(values, curve, primaries):
    """Linear light from stored values between 0 and 1, where 1 is the white of a screen."""
    if curve == PQ:
        root = values ** (1 / 78.84375)
        return (np.maximum(root - 0.8359375, 0) / (18.8515625 - 18.6875 * root)) ** (1 / 0.1593017578125) * 10000 / WHITE
    if curve == HLG:
        scene = np.where(values <= 0.5, values ** 2 / 3, (np.exp((values - 0.55991073) / 0.17883277) + 0.28466892) / 12)
        brightness = scene @ np.float32(SHARES.get(primaries, SHARES[SRGB]))
        return scene * brightness[..., None] ** 0.2 * 1000 / WHITE         # as shown on a screen of 1,000 nits
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def _to_screen(pixels, curve, primaries):
    """sRGB bytes from pixels in wide or HDR colours."""
    made = np.empty(pixels.shape, np.uint8)
    most = np.iinfo(pixels.dtype).max
    for top in range(0, len(pixels), STRIP):
        light = _light(pixels[top:top + STRIP, :, :3].astype(np.float32) / most, curve, primaries)
        if primaries in TO_SRGB:
            light = light @ np.float32(TO_SRGB[primaries]).T
        light = np.maximum(light, 0)
        if curve in (PQ, HLG):
            peak = light.max(2, keepdims=True)          # all three colours by the same share, so that none changes hue
            pressed = 1 - (1 - KNEE) * np.exp(-(np.maximum(peak, KNEE) - KNEE) / (1 - KNEE))
            light *= np.where(peak > KNEE, pressed / np.maximum(peak, KNEE), 1)
        light = np.minimum(light, 1)
        made[top:top + STRIP, :, :3] = np.rint(255 * np.where(
            light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055))
        if pixels.shape[2] == 4:
            made[top:top + STRIP, :, 3] = np.rint(pixels[top:top + STRIP, :, 3] * (255 / most))
    return made


def _is_cut_short(path):
    """Whether the last box of the file runs past its end. An iPhone photo is stored as many tiles, and the library
    leaves the missing ones green without a word."""
    size, at = os.path.getsize(path), 0
    with open(path, "rb") as f:
        while at + 8 <= size:
            f.seek(at)
            head = f.read(16)
            length = int.from_bytes(head[:4], "big")
            if length == 1:                 # the real length follows, as it needs more than four bytes
                length = int.from_bytes(head[8:], "big")
            if length == 0:                 # up to the end of the file
                return False
            if length < 8 or at + length > size:
                return True
            at += length
    return False


def _open_heic(path):
    """(picture, colour profile, EXIF, how many pictures the file holds)"""
    if _is_cut_short(path):
        raise Stop("input.unreadable", "this HEIC photo is not complete", "copy it from the phone again")
    try:
        file = pi_heif.open_heif(path, convert_hdr_to_8bit=False)
        photo = file[file.primary_index]
        pixels = np.array(photo)            # a copy, as the library frees its memory together with the photo
        pixels = pixels.reshape(*pixels.shape[:2], -1)[:, :photo.size[0]]
    except (OSError, ValueError, SyntaxError, RuntimeError, EOFError, LookupError) as exc:
        raise Stop("input.unreadable", f"this HEIC photo cannot be read: {exc}",
                   "copy it from the phone again, as it may be cut short or damaged") from exc
    pi_heif.set_orientation(photo.info)             # the pixels are turned already, so the EXIF note must not say so again
    colours = photo.info.get("nclx_profile") or {}
    curve, primaries = colours.get("transfer_characteristics"), colours.get("color_primaries")
    if curve in (PQ, HLG) or primaries in TO_SRGB:          # the library gives these only if there is no profile
        if pixels.shape[2] < 3:
            pixels = pixels[:, :, [0, 0, 0, 1][:pixels.shape[2] + 2]]
        if primaries not in SHARES:
            primaries = WIDE                # not said, and nearly all HDR photos use these
        pixels = _to_screen(pixels, curve, primaries)
    elif pixels.dtype != np.uint8:
        pixels = ((pixels.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
    mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}[pixels.shape[2]]
    picture = Image.fromarray(pixels[:, :, 0] if mode == "L" else pixels)
    if mode == "RGBA" and photo.premultiplied_alpha:
        picture = Image.frombytes("RGBa", picture.size, picture.tobytes()).convert("RGBA")
    return picture, photo.info.get("icc_profile"), photo.info.get("exif"), len(file)


def _without_key(image, stored):
    """The picture with real transparency, if it is a PNG that names one gray or colour as the see-through one.

    The PNG gives it as stored in the file, with 2, 4 or 16 bits, and Pillow opens those pictures with 8 bits. Of 16 bits
    for each of three colours only the upper 8 are left to compare.
    """
    key = image.info.get("transparency")
    if key is None or image.mode not in ("L", "RGB", "I;16"):
        return image
    pixels = np.asarray(image)
    if image.mode == "RGB":
        key = [value >> 8 for value in key] if stored == "RGB;16B" else key
        alpha = ~(pixels == np.array(key)).all(2)
    else:
        alpha = pixels != key * {"L;2": 85, "L;4": 17}.get(stored, 1)
    if image.mode == "I;16":
        pixels = (pixels / 257 + 0.5).astype(np.uint8)
    return Image.fromarray(np.dstack([pixels, alpha * np.uint8(255)]))


def _open_other(path):
    """A photo that only has the name of a HEIC file, as some apps save a JPEG under the old name."""
    try:
        with Image.open(path, formats=("JPEG", "PNG", "WEBP", "AVIF", "TIFF")) as image:
            stored = image.tile[0].args if image.format == "PNG" and image.tile else None
            image.load()
            icc, exif = image.info.get("icc_profile"), image.getexif()
            image = _without_key(image, stored)
            turn = {2: 0, 3: 3, 4: 1, 5: 5, 6: 4, 7: 6, 8: 2}.get(exif.pop(ExifTags.Base.Orientation, 1))
            picture = image if turn is None else image.transpose(Image.Transpose(turn))
            if picture.mode.startswith("I;16"):
                picture = Image.fromarray((np.asarray(picture) / 257 + 0.5).astype(np.uint8))
            if picture.mode not in ("L", "LA", "RGB", "RGBA"):
                picture = picture.convert("RGBA" if picture.has_transparency_data else "RGB")
                icc = icc if icc and icc[16:20] == b"RGB " else None
            picture.info = {}               # comments and other texts, which Pillow would write into the new file
            return picture, icc, exif.tobytes() if len(exif) else None, 1
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise Stop("input.unreadable", "this is not a HEIC photo, or it is damaged",
                   "check the file, or copy it from the phone again") from exc


def _exif_for_jpeg(exif):
    """The EXIF block as a JPEG needs it. If it is too long, only what most people look for: date, camera and place."""
    if not exif.startswith(b"Exif\0\0"):
        exif = b"Exif\0\0" + exif
    if len(exif) <= 65533:
        return exif
    try:
        old, new = Image.Exif(), Image.Exif()
        old.load(exif)
        for tag in ("Make", "Model", "DateTime", "Artist", "Copyright"):
            if ExifTags.Base[tag] in old:
                new[ExifTags.Base[tag]] = old[ExifTags.Base[tag]]
        taken, kept = old.get_ifd(ExifTags.IFD.Exif), new.get_ifd(ExifTags.IFD.Exif)
        for tag in ("DateTimeOriginal", "OffsetTimeOriginal", "ExposureTime", "FNumber", "ISOSpeedRatings",
                    "FocalLength", "LensModel"):
            if ExifTags.Base[tag] in taken:
                kept[ExifTags.Base[tag]] = taken[ExifTags.Base[tag]]
        new.get_ifd(ExifTags.IFD.GPSInfo).update(old.get_ifd(ExifTags.IFD.GPSInfo))
        exif = new.tobytes()
    except Exception:           # damaged details are no reason to refuse the photo
        return None
    return exif if len(exif) <= 65533 else None


def convert(path, settings, out_dir):
    with open(path, "rb") as f:
        head = f.read(4096)
    # An AVIF photo has the same kind of container, but the library cannot read what is inside. Pillow can.
    heic = pi_heif.is_supported(io.BytesIO(head)) and head[8:12] not in (b"avif", b"avis")
    picture, icc, exif, pictures = (_open_heic if heic else _open_other)(path)
    kind = "png" if settings.get("format") == "png" else "jpg"
    if kind == "jpg" and picture.mode in ("RGBA", "LA"):
        plain = picture.mode[:-1]           # a gray picture stays gray, as its profile is for gray
        paper = Image.new(plain, picture.size, "white")
        paper.paste(picture.convert(plain), mask=picture.getchannel("A"))
        picture = paper
    options = {"icc_profile": icc} if icc else {}
    if exif and settings.get("keep_details", True):
        exif = _exif_for_jpeg(exif) if kind == "jpg" else exif
        options |= {"exif": exif} if exif else {}
    if kind == "jpg":
        options["quality"] = int(settings.get("quality", 92))
    out = os.path.join(out_dir, f"photo.{kind}")
    picture.save(out, **options)
    return {"path": out, "format": kind, "props": {"width": picture.width, "height": picture.height, "format": kind,
                                                   "pictures_in_file": pictures}}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [CAPABILITY + "@1"]}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability != CAPABILITY:
        raise Stop("provider.unsupported", f"pi-heif does not implement {capability}", "check the bindings in machine.yaml")
    return {"outputs": {"image": convert(params["inputs"]["image"]["path"], params.get("settings") or {},
                                         params["output_dir"])}}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def _reply(line):
    request = json.loads(line)
    request_id, method = request.get("id"), METHODS.get(request.get("method"))
    if method is None:
        return _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}",
                      "use describe or invoke")
    try:
        return {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
    except Stop as exc:
        return _error(request_id, exc.code, str(exc), exc.fix)
    except Exception as exc:
        return _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a HEIC photo")


def main():
    for line in sys.stdin:
        if line.strip():
            print(json.dumps(_reply(line)), flush=True)


if __name__ == "__main__":
    main()
