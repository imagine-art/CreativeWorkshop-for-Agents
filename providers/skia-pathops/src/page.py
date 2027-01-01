"""Panels on a page, and which part of a picture each one shows."""
import io
import itertools
import math
import re
import zipfile

import numpy as np
from PIL import Image, ImageOps

from stop import Stop

PAPERS = {"comic": (6.625, 10.25), "a4": (8.268, 11.693), "letter": (8.5, 11), "manga": (5.04, 7.17), "square": (8, 8), "wide": (13.333, 7.5)}   # inches
MOST = 16                       # pictures on one page
MOST_BYTES = 400_000_000


def _eight_bit(image, name):
    """A gray picture of 16 or 32 bits with 8, as it looks. Pillow's own convert() makes nearly all of it white, or black."""
    levels = np.asarray(image)
    if image.mode.startswith("I;16"):
        gray = Image.fromarray((levels >> 8).astype(np.uint8))
        # A PNG transparency key names an exact 16-bit sample. Nearby shades can share its high byte.
        if "transparency" in image.info:
            opaque = levels != image.info["transparency"]
            gray.putalpha(Image.fromarray(opaque.astype(np.uint8) * 255))
        return gray
    # The same limits as the other picture tools: whole numbers are 16-bit grays, and decimals go a little past black and white.
    low, high, white = (0, 65535, 65535) if image.mode == "I" else (-0.125, 2.0, 1)
    if not (levels.min() >= low and levels.max() <= high):          # also when some are not numbers
        raise Stop("pictures.unknown-brightness", f"the gray values of {name} do not say what is black and what is white",
                   "save it again as an ordinary PNG with 8 or 16 bits")
    return Image.fromarray(np.rint(np.clip(levels / white, 0, 1) * 255).astype(np.uint8))


def pictures(path):
    """The pictures of a ZIP in the order of their names, 2 before 10."""
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise Stop("pictures.not-zip", "the pictures are not a ZIP file", "put them into a ZIP, named in their order") from exc
    with archive:
        entries = [e for e in archive.infolist() if re.search(r"\.(jpe?g|png|webp|gif|bmp|tiff?)$", e.filename, re.I)
                   and "__MACOSX" not in e.filename and not e.filename.rsplit("/", 1)[-1].startswith(".")]
        if not entries:
            raise Stop("pictures.none", "the ZIP holds no pictures", "put JPEG, PNG or WebP pictures into it")
        if len(entries) > MOST:
            raise Stop("pictures.too-many", f"the ZIP holds {len(entries)} pictures, and a page has room for {MOST}", "make a ZIP for each page")
        if sum(e.file_size for e in entries) > MOST_BYTES:
            raise Stop("pictures.too-large", "the pictures are larger than 400 MB in total", "make them smaller first")
        entries.sort(key=lambda e: [(1, int(part), "") if part.isdigit() else (0, 0, part.lower()) for part in re.split(r"(\d+)", e.filename) if part])
        out = []
        for entry in entries:
            try:
                with Image.open(io.BytesIO(archive.read(entry))) as image:
                    image = ImageOps.exif_transpose(image)
                    if image.mode.startswith(("I", "F")):
                        image = _eight_bit(image, entry.filename)
                    if image.mode not in ("RGB", "RGBA"):
                        image = image.convert("RGBA" if "transparency" in image.info or "A" in image.mode else "RGB")
                    if image.mode == "RGBA":
                        white = Image.new("RGBA", image.size, "white")
                        image = Image.alpha_composite(white, image).convert("RGB")
                    out.append(image.copy())
            except Stop:
                raise
            except Exception as exc:
                raise Stop("pictures.unreadable", f"{entry.filename} cannot be read as a picture", "save it again as PNG or JPEG") from exc
    return out


def detail(image):
    """How much there is to see at each point, on a small copy: edges, and colours that stand out."""
    small = image.copy()
    small.thumbnail((160, 160))
    a = np.asarray(small.convert("RGB"), dtype=np.float32) / 255
    grey = a.mean(axis=2)
    edges = np.zeros_like(grey)
    edges[:, 1:] += np.abs(np.diff(grey, axis=1))
    edges[1:, :] += np.abs(np.diff(grey, axis=0))
    odd = np.sqrt(((a - np.median(a.reshape(-1, 3), axis=0)) ** 2).sum(axis=2))
    found = edges * 3 + odd * 0.35
    return found / max(float(found.max()), 1e-6)


def crop(image, seen, aspect, speakers=()):
    """The box of this shape with the speakers and the most to see. A little rather from the middle and the top, where heads are."""
    width, height = image.size
    seen = seen.copy()
    rows, columns = seen.shape
    every = float(seen.sum()) or 1.0
    for x, y in speakers:                       # with some room around them
        top, left = max(0, round(((0.5 if y is None else y) - 0.1) * rows)), max(0, round((x - 0.1) * columns))
        around = seen[top:top + max(1, round(rows * 0.2)), left:left + max(1, round(columns * 0.2))]
        around += 3 * every / around.size       # more than all the rest of the picture
    if width / height > aspect:
        size = (height * aspect, height)
        line, room = seen.sum(axis=0), width
    else:
        size = (width, width / aspect)
        line, room = seen.sum(axis=1), height
    length = size[0] if width / height > aspect else size[1]
    count = max(1, round(len(line) * length / room))
    total = np.concatenate([[0], np.cumsum(line)])
    sums = total[count:] - total[:-count] if count < len(total) else total[-1:]
    middle = (len(sums) - 1) * (0.5 if width / height > aspect else 0.35)
    score = sums / max(float(total[-1]), 1e-6) - 0.25 * np.abs(np.arange(len(sums)) - middle) / max(1, len(sums))
    at = float(np.argmax(score)) / len(line) * room
    at = min(at, room - length)
    return (at, 0.0, at + size[0], size[1]) if width / height > aspect else (0.0, at, size[0], at + size[1])


def rows(wanted, aspects, width, height, gap):
    """How many pictures stand in each row: as asked, or so that the least is cut off."""
    count = len(aspects)
    wanted = str(wanted).strip().lower()
    if wanted != "auto":
        try:
            found = [int(part) for part in wanted.split(",")]
        except ValueError as exc:
            raise Stop("setting.invalid", f"rows has {wanted!r}", "write how many pictures each row has, such as 2,1,3, or auto") from exc
        if min(found) < 1 or sum(found) != count:
            raise Stop("setting.invalid", f"rows {wanted} is for {sum(found)} pictures, and there are {count}", f"the numbers must add up to {count}")
        return found
    if height is None:
        return [1] * count
    best = None
    for cuts in itertools.product((0, 1), repeat=count - 1):
        found = [1]
        for cut in cuts:
            if cut:
                found.append(1)
            else:
                found[-1] += 1
        if max(found) > 4:
            continue
        natural, at = [], 0
        for number in found:
            natural.append((width - gap * (number - 1)) / sum(aspects[at:at + number]))
            at += number
        room = height - gap * (len(found) - 1)
        if room <= 0:
            continue
        cost = abs(math.log(room / sum(natural))) + 0.02 * (max(found) - min(found)) + 0.1 * sum(number > 3 for number in found)
        if best is None or cost < best[0] - 1e-9:
            best = cost, found
    return best[1]


def layout(wanted, aspects, box, gap, mirrored):
    """The panels as (left, top, right, bottom) in reading order. A box without a bottom is as high as the pictures need."""
    left, top, right, bottom = box
    width, height = right - left, None if bottom is None else bottom - top
    found = rows(wanted, aspects, width, height, gap)
    # Very flat and very tall pictures do not get all of the room they ask for.
    shapes = [min(2.4, max(0.55, aspect)) for aspect in aspects]
    groups, at = [], 0
    for number in found:
        groups.append(shapes[at:at + number])
        at += number
    natural = [(width - gap * (len(group) - 1)) / sum(group) for group in groups]
    scale = 1.0 if height is None else (height - gap * (len(groups) - 1)) / sum(natural)
    if scale <= 0:
        raise Stop("setting.invalid", "the panels have no room on this page", "use a smaller gap or margin")
    panels, y = [], top
    for group, tall in zip(groups, natural):
        tall *= scale
        x, room = left, width - gap * (len(group) - 1)
        for aspect in group:
            wide = room * aspect / sum(group)
            panels.append((left + right - x - wide, y, left + right - x, y + tall) if mirrored else (x, y, x + wide, y + tall))
            x += wide + gap
        y += tall + gap
    return panels, y - gap
