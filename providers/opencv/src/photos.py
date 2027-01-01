"""Read photos the way viewers show them, and keep their colour profile, which OpenCV drops."""
import os
import struct
import zlib

import cv2
import numpy as np


class Unreadable(ValueError):
    """A file that is not a picture, or is damaged."""


def _segments(data):
    """The marker segments of a JPEG up to its picture data."""
    at = 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        marker, size = data[at + 1], struct.unpack(">H", data[at + 2:at + 4])[0]
        if marker == 0xDA:
            return
        yield marker, data[at + 4:at + 2 + size]
        at += 2 + size


def _chunks(data):
    at = 8
    while at + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        yield kind, data[at + 8:at + 8 + size]
        at += 12 + size


def profile(data):
    """The colour profile inside a JPEG or PNG, or None. Phones store wide colours that look dull without it."""
    if data[:2] == b"\xff\xd8":
        parts = {body[12]: body[14:] for marker, body in _segments(data)
                 if marker == 0xE2 and body[:12] == b"ICC_PROFILE\0" and len(body) > 14}
        return b"".join(parts[n] for n in sorted(parts)) or None
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        for kind, body in _chunks(data):
            if kind == b"iCCP":
                try:
                    decoder = zlib.decompressobj()
                    raw = decoder.decompress(body.split(b"\0", 1)[1][1:], 16 * 1024 * 1024)
                    return raw if decoder.eof else None
                except (zlib.error, IndexError):
                    return None
    return None


def _tag(block, wanted):
    """A number from the first list of tags in a TIFF file or an Exif note, or None."""
    order = {b"II*\0": "<", b"MM\0*": ">"}.get(block[:4])
    if order is None:
        return None
    try:
        at = struct.unpack_from(order + "I", block, 4)[0]
        for entry in range(struct.unpack_from(order + "H", block, at)[0]):
            tag, _, _, value = struct.unpack_from(order + "HHIH", block, at + 2 + 12 * entry)
            if tag == wanted:
                return value
    except struct.error:                    # cut short or damaged
        pass
    return None


def _upright(picture, turn):
    """Turn a picture as its Exif note says, from 1 (not at all) to 8."""
    if turn in (2, 4, 5, 7):
        picture = cv2.flip(picture, 1)
    rotation = {3: cv2.ROTATE_180, 4: cv2.ROTATE_180, 5: cv2.ROTATE_90_COUNTERCLOCKWISE, 6: cv2.ROTATE_90_CLOCKWISE,
                7: cv2.ROTATE_90_CLOCKWISE, 8: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(turn)
    return picture if rotation is None else cv2.rotate(picture, rotation)


def _see_through(data):
    """The picture as 8-bit BGRA, upright, or None when nothing in it is see-through.

    Colour and transparency come from one decoding and are turned together, so they can never come apart."""
    png, tiff = data[:8] == b"\x89PNG\r\n\x1a\n", data[:4] in (b"II*\0", b"MM\0*")
    notes = {}
    if png:
        for kind, body in _chunks(data):
            if kind in (b"tRNS", b"eXIf", b"IEND"):
                notes.setdefault(kind, body)
            if kind == b"IEND":
                break
        if data[25:26] not in (b"\4", b"\6") and b"tRNS" not in notes:
            return None                     # a PNG without transparency is not worth decoding twice
    elif data[:2] == b"\xff\xd8":
        return None                         # nor is a JPEG, which is always solid
    whole = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if whole is None or whole.dtype not in (np.uint8, np.uint16):
        return None
    deep = whole.dtype == np.uint16
    if png and whole.ndim == 2 and len(notes.get(b"tRNS", b"")) == 2:
        # OpenCV leaves out the one grey that a grey PNG can make see-through
        level = struct.unpack(">H", notes[b"tRNS"])[0] * {1: 255, 2: 85, 4: 17}.get(data[24], 1)
        cover = np.where(whole == level, 0, 65535 if deep else 255).astype(whole.dtype)
        whole = cv2.merge([whole, whole, whole, cover])
    if whole.ndim != 3 or whole.shape[2] != 4:
        return None
    if deep:
        whole = cv2.convertScaleAbs(whole, alpha=1 / 257)
    cover = whole[..., 3]
    least, most = int(cover.min()), int(cover.max())
    kind = _tag(data, 338) if tiff else None            # what a TIFF says about its fourth channel
    unsure = data[:2] == b"BM" or tiff and kind not in (1, 2)
    if least == 255 or most == 0 and unsure:            # a fourth channel that nobody uses is all 0
        return None
    if kind == 1 or kind == 2 and not deep:             # the colours are already darkened by the transparency: undo it
        solid = np.maximum(cover, 1).astype(np.float32)[..., None]
        whole[..., :3] = np.rint(np.minimum(whole[..., :3] * (255 / solid), 255))
    return _upright(whole, _tag(notes[b"eXIf"], 0x0112)) if b"eXIf" in notes else whole


def on_paper(picture, level=255):
    """The colours of a picture as they look on white paper, or on another grey. What lies under see-through pixels is
    often black."""
    if picture.shape[2] == 3:
        return picture
    cover = picture[..., 3:].astype(np.uint16)
    return ((picture[..., :3] * cover + level * (255 - cover) + 127) // 255).astype(np.uint8)


def read(path, see_through=False):
    """(picture as BGR, colour profile). A photo taken with the phone upright comes back upright.

    See-through parts are put on white. With see_through they stay, and such a picture comes back as BGRA."""
    if not os.path.isfile(path):
        raise Unreadable(f"photo not found: {path}")
    with open(path, "rb") as f:
        data = f.read()
    picture = _see_through(data) if data else None
    if picture is not None:
        return picture if see_through else on_paper(picture), profile(data)
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if picture is None:
        raise Unreadable(f"{os.path.basename(path)} is not a picture that can be read. Save it as JPEG or PNG first")
    return picture, profile(data)


def write(path, picture, icc=None):
    done, data = cv2.imencode(".png", picture)
    if not done:
        raise OSError("the picture could not be written as PNG")
    data = data.tobytes()
    if icc and icc[16:20] == b"RGB ":
        body = b"icc\0\0" + zlib.compress(icc)
        chunk = struct.pack(">I", len(body)) + b"iCCP" + body + struct.pack(">I", zlib.crc32(b"iCCP" + body))
        data = data[:33] + chunk + data[33:]        # right after the header, before any pixels
    with open(path, "wb") as f:
        f.write(data)


def split_paths(value):
    """Names from a comma-separated list. A comma inside an existing file name is part of the name."""
    pieces, paths, start = str(value or "").split(","), [], 0
    while start < len(pieces):
        end = next((e for e in range(len(pieces), start, -1) if os.path.isfile(",".join(pieces[start:e]).strip())),
                   start + 1)
        name = ",".join(pieces[start:end]).strip()
        if name:
            paths.append(name)
        start = end
    return paths
