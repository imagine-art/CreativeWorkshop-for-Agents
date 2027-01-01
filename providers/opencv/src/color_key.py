"""Turn one colour of a picture into transparency, with soft edges that carry none of that colour.

A pixel on the edge of a subject is a mix of the subject's colour and the background's. How far it is from the
background colour says how much of it is subject, its alpha, and taking the background's share out of it again gives
the subject's own colour. So the edge leaves no pale rim on a dark page, and on the old background it looks as before."""
import os
import re
import struct

import cv2
import numpy as np

import photos

MOST = 100_000_000                  # pixels: more than a 61-megapixel camera
STRIP = 1_000_000                   # pixels worked on at a time, so a large picture needs little more than itself
NAMES = {"white": "#ffffff", "black": "#000000"}
RIM = np.ones((5, 5), np.uint8)     # two pixels around the background: the soft edge of a subject
FAINT, SPECK = 51, 64               # a patch smaller than SPECK pixels with nothing above FAINT of 255 is noise


class Unsuitable(ValueError):
    """A picture that cannot be keyed: it moves, has several pages, or holds none or nothing but the colour."""


def colour(value):
    """The colour to remove as (blue, green, red), each from 0 to 1."""
    name = str(value if value is not None else "white").strip().lower()
    name = NAMES.get(name, name)
    if not re.fullmatch(r"#[0-9a-f]{6}", name):
        raise ValueError(f"color {value!r} is not white, black or a colour such as #00ff00")
    return np.array([int(name[at:at + 2], 16) / 255 for at in (5, 3, 1)], np.float32)


def _gif_frames(data):
    """How many pictures a GIF holds."""
    at = 13 + (3 << ((data[10] & 7) + 1) if data[10] & 0x80 else 0)
    frames = 0
    while at < len(data) and data[at] != 0x3B:
        if data[at] == 0x2C:                        # a picture: its box, its own palette, then its data
            frames += 1
            packed = data[at + 9]
            at += 10 + (3 << ((packed & 7) + 1) if packed & 0x80 else 0) + 1
        else:                                       # an extension: its label
            at += 2
        while at < len(data) and data[at]:          # sub-blocks, each with its length, ended by an empty one
            at += data[at] + 1
        at += 1
    return frames


def _tiff(data):
    """(pages, pixels of the largest page) of a TIFF. Reduced copies of a page, such as thumbnails, are no page."""
    order = "<" if data[:2] == b"II" else ">"
    at, seen, pages, largest = struct.unpack(order + "I", data[4:8])[0], set(), 0, 0
    while at and at not in seen and at + 2 <= len(data):
        seen.add(at)
        count = struct.unpack(order + "H", data[at:at + 2])[0]
        tags = {}
        for entry in range(at + 2, at + 2 + 12 * count, 12):
            tag, kind = struct.unpack(order + "HH", data[entry:entry + 4])
            form = {3: "H", 4: "I"}.get(kind)
            if form:
                tags[tag] = struct.unpack(order + form, data[entry + 8:entry + 8 + struct.calcsize(form)])[0]
        if not tags.get(254, 0) & 1:
            pages += 1
            largest = max(largest, tags.get(256, 0) * tags.get(257, 0))
        at = struct.unpack(order + "I", data[at + 2 + 12 * count:at + 6 + 12 * count])[0]
    return pages, largest


def _grey_tiff_with_alpha(data):
    """True for a two-channel TIFF, whose transparency OpenCV drops without a word."""
    if data[:4] not in (b"II*\0", b"MM\0*"):
        return False
    order = "<" if data[:2] == b"II" else ">"
    try:
        at = struct.unpack(order + "I", data[4:8])[0]
        for entry in range(at + 2, at + 2 + 12 * struct.unpack(order + "H", data[at:at + 2])[0], 12):
            if struct.unpack(order + "H", data[entry:entry + 2])[0] == 277:      # samples per pixel
                return struct.unpack(order + "H", data[entry + 8:entry + 10])[0] == 2
    except struct.error:
        pass
    return False


def look(data):
    """(how many frames or pages, pixels in one) from a file's headers, without unpacking the picture.

    Pixels is 0 where the header does not say; the unpacked picture is measured then."""
    frames, pixels = 1, 0
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            pixels = int.from_bytes(data[16:20], "big") * int.from_bytes(data[20:24], "big")
            for kind, body in photos._chunks(data):
                if kind == b"acTL":
                    frames = int.from_bytes(body[:4], "big")
                if kind == b"IDAT":
                    break
        elif data[:2] == b"\xff\xd8":               # an MPO phone photo is one picture with copies of it behind
            for marker, body in photos._segments(data):
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    pixels = int.from_bytes(body[1:3], "big") * int.from_bytes(body[3:5], "big")
                    break
        elif data[:6] in (b"GIF87a", b"GIF89a"):
            frames = _gif_frames(data)
            pixels = int.from_bytes(data[6:8], "little") * int.from_bytes(data[8:10], "little")
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP" and data[12:16] == b"VP8X":
            frames = 2 if data[20] & 0x02 else 1
            pixels = (int.from_bytes(data[24:27], "little") + 1) * (int.from_bytes(data[27:30], "little") + 1)
        elif data[:4] in (b"II*\0", b"MM\0*"):
            frames, pixels = _tiff(data)
    except (IndexError, struct.error):
        pass                                        # a damaged header: the decoder says what is wrong
    return frames, pixels


def _see_through(data, picture):
    """The alpha a grey PNG gives one of its greys, which OpenCV drops. None when it gives none."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or picture.ndim != 2 or data[25] != 0:
        return None
    for kind, body in photos._chunks(data):
        if kind == b"tRNS":
            grey = int.from_bytes(body[:2], "big")
            if data[24] < 8:                        # 1, 2 and 4 bit greys are stretched to 8 bits when read
                grey = grey * 255 // (2 ** data[24] - 1)
            return np.where(picture == grey, 0, np.iinfo(picture.dtype).max).astype(picture.dtype)
        if kind == b"IDAT":
            break
    return None


def read(path):
    """(picture as BGRA in its own depth, colour profile). A phone photo comes back upright."""
    if not os.path.isfile(path):
        raise photos.Unreadable(f"picture not found: {path}")
    with open(path, "rb") as f:
        data = f.read()
    name = os.path.basename(path)
    frames, pixels = look(data)
    if frames > 1:
        raise Unsuitable(f"{name} holds {frames} frames or pages, and only one picture can be keyed. "
                         "Save the one you want as a PNG first")
    too_large = f"{name} has more than {MOST // 1_000_000} million pixels. Make it smaller first"
    if pixels > MOST:
        raise ValueError(too_large)
    if _grey_tiff_with_alpha(data):
        raise Unsuitable(f"{name} is a grey TIFF with transparency, which cannot be read whole. Save it as PNG first")
    # a JPEG has no transparency, and reading it in colour turns it the way the camera was held
    how = cv2.IMREAD_COLOR if data[:2] == b"\xff\xd8" else cv2.IMREAD_UNCHANGED
    try:
        picture = cv2.imdecode(np.frombuffer(data, np.uint8), how) if data else None
    except cv2.error:
        picture = None
    if picture is None or picture.dtype not in (np.uint8, np.uint16):
        raise photos.Unreadable(f"{name} is not an 8 or 16 bit picture that can be read. Save it as PNG first")
    if picture.shape[0] * picture.shape[1] > MOST:
        raise ValueError(too_large)
    alpha = _see_through(data, picture)
    icc = photos.profile(data)
    del data
    if picture.ndim == 2:
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGRA)
        if alpha is not None:
            picture[..., 3] = alpha
    elif picture.shape[2] == 3:
        picture = cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA)
    return picture, icc


def key(part, color, tolerance, solid_at):
    """How much of each pixel of a strip is not the colour, from 0 (it is the colour) to 1.

    Each channel says how far the pixel went from the colour, of the way it could have gone that way; the channel
    that went farthest decides. Up to tolerance counts as the colour itself, from solid_at on as none of it."""
    value = part[..., :3].astype(np.float32) / np.iinfo(part.dtype).max
    alpha = np.zeros(part.shape[:2], np.float32)
    for channel in range(3):
        step = value[..., channel] - color[channel]
        room = np.where(step > 0, 1 - color[channel], color[channel]).astype(np.float32)
        far = np.minimum(np.abs(step, out=step), solid_at, out=step)
        reach = np.maximum(np.minimum(room, solid_at, out=room) - tolerance, 1e-6, out=room)
        np.maximum(alpha, np.clip((far - tolerance) / reach, 0, 1), out=alpha)
    return alpha


def unmix(part, alpha, color):
    """Give a strip its alpha, and take the colour's share out of every pixel that is partly see-through."""
    most = np.iinfo(part.dtype).max
    steps = np.ceil(alpha * most - 1e-3)            # rounded up, so no channel is pushed past black or white
    soft = (steps > 0) & (steps < most)
    own = color * most
    mixed = part[..., :3][soft].astype(np.float32)
    part[..., :3][soft] = np.clip(np.rint(own + (mixed - own) * (most / steps[soft])[:, None]), 0, most)
    keep = part[..., 3].astype(np.float32) / most   # what was see-through already stays so
    part[..., 3] = np.rint(steps * keep)


def background(amounts):
    """The pixels of the colour that are joined to the edge of the picture, as 0 and 1."""
    count, labels = cv2.connectedComponents((amounts == 0).view(np.uint8), connectivity=4, ltype=cv2.CV_32S)
    border = np.zeros(count, np.uint8)
    for side in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        border[side] = 1
    border[0] = 0                                   # label 0 is every pixel that is not of the colour
    return border[labels]


def specks(amounts, outside):
    """Faint marks with no solid patch or strong pixel beside them, such as JPEG noise, as True and False.

    Measuring them against their own strongest pixel would turn them solid."""
    solid = cv2.morphologyEx((outside == 0).view(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    held = cv2.dilate(np.where(solid == 1, 0, amounts).astype(np.uint8), RIM) <= FAINT
    count, labels, stats, _ = cv2.connectedComponentsWithStats((outside == 0).view(np.uint8), connectivity=8,
                                                               ltype=cv2.CV_32S)
    small = stats[:, cv2.CC_STAT_AREA] < SPECK
    small[labels[amounts > FAINT]] = False
    small[0] = False                                # label 0 is the background itself
    beside = cv2.dilate(solid, RIM)               # the soft edge of a subject is left to the measure above
    return small[labels] | (held & (beside == 0) & (outside == 0))


def strips(height, width):
    """Rows of a picture, a strip at a time."""
    rows = max(1, STRIP // width)
    return [(top, min(height, top + rows)) for top in range(0, height, rows)]


def key_everywhere(picture, color, tolerance, solid_at):
    for top, bottom in strips(*picture.shape[:2]):
        unmix(picture[top:bottom], key(picture[top:bottom], color, tolerance, solid_at), color)


def key_outside(picture, color, tolerance, solid_at):
    """Remove the background around the subject and soften its edge; colour inside the subject is left as it is.

    An edge pixel is measured against the subject beside it, not against pure black or white, so a grey or pastel
    subject keeps a solid edge in its own colour."""
    height, width = picture.shape[:2]
    amounts = np.empty((height, width), np.uint8)   # 0 for the colour itself, within tolerance, and clear pixels
    for top, bottom in strips(height, width):
        part = key(picture[top:bottom], color, 0.0, solid_at)
        part[key(picture[top:bottom], color, tolerance, solid_at) == 0] = 0
        part[picture[top:bottom, :, 3] == 0] = 0
        amounts[top:bottom] = np.ceil(part * 255 - 1e-3)    # rounded up, so only those are 0
    outside = background(amounts)
    if not outside.any():
        raise Unsuitable("the colour is nowhere on the edge of the picture. Set color to the background's colour, "
                         "raise tolerance, or set area to everywhere")
    near = cv2.dilate(outside, RIM)
    noise = specks(amounts, outside)
    for top, bottom in strips(height, width):
        above, below = max(0, top - 2), min(height, bottom + 2)
        peak = cv2.dilate(amounts[above:below], RIM)[top - above:bottom - above].astype(np.float32) / 255
        alpha = key(picture[top:bottom], color, 0.0, solid_at)     # tolerance finds the background, no more
        np.minimum(alpha / np.maximum(peak, 1 / 255), 1, out=alpha)
        alpha[near[top:bottom] == 0] = 1            # away from the background nothing changes
        alone = noise[top:bottom]
        alpha[alone] = key(picture[top:bottom], color, tolerance, solid_at)[alone]
        alpha[outside[top:bottom] == 1] = 0
        unmix(picture[top:bottom], alpha, color)


def bleed(picture):
    """Carry the colour of the edges a few pixels into the clear area, and empty the rest of it.

    Apps that resize or smooth a picture mix in the colour of clear pixels, which would bring a fringe back."""
    height, width = picture.shape[:2]
    most = np.iinfo(picture.dtype).max
    for top, bottom in strips(height, width):
        above, below = max(0, top - 2), min(height, bottom + 2)
        around = picture[above:below].astype(np.float32)
        weight = around[..., 3] / most
        total = cv2.boxFilter(weight, -1, (5, 5), normalize=False)[top - above:bottom - above]
        spread = cv2.boxFilter(around[..., :3] * weight[..., None], -1, (5, 5),
                               normalize=False)[top - above:bottom - above]
        part = picture[top:bottom]
        clear = part[..., 3] == 0
        near = total[clear] > 0.5 / most
        part[..., :3][clear] = np.where(near[:, None],
                                        np.rint(spread[clear] / np.maximum(total[clear], 1e-9)[:, None]), 0)


def remove(path, settings, out_dir):
    color = colour(settings.get("color"))
    tolerance = float(settings.get("tolerance", 0.02))
    solid_at = float(settings.get("solid_at", 1.0))
    if not 0.0 <= tolerance < solid_at <= 1.0:
        raise ValueError("tolerance and solid_at must be from 0 to 1, with tolerance the smaller")
    area = str(settings.get("area") or "everywhere").strip().lower()
    if area not in ("everywhere", "outside"):
        raise ValueError(f"area {area!r} is not everywhere or outside")
    picture, icc = read(path)
    (key_outside if area == "outside" else key_everywhere)(picture, color, tolerance, solid_at)
    alpha = picture[..., 3]
    clear = 1.0 - cv2.countNonZero(alpha) / alpha.size
    if clear == 1.0:
        raise Unsuitable("the whole picture is that colour, so nothing would be left. Check color and tolerance")
    bleed(picture)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "transparent.png")
    photos.write(out, picture, icc)
    return {"path": out, "format": "png", "props": {
        "format": "png", "width": int(picture.shape[1]), "height": int(picture.shape[0]),
        "bits": int(picture.dtype.itemsize * 8), "clear": round(clear, 4)}}
