"""Turn the outline of a shape into a numbered dot-to-dot page and its answer."""
import io
import json
import math
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage
from skimage import filters, measure

DPI = 200
PAPER = {"a4": (1654, 2339), "letter": (1700, 2200)}
LOOK = 1200                    # the picture is traced at this long side
APART = 4.0                    # millimetres between neighbouring dots, so numbers stay readable
SMALL = 0.0005                 # outlines under this share of the picture are specks
MARGIN = 15.0                  # millimetres
TOP = 24.0                     # millimetres kept for the instructions


class Unsuitable(ValueError):
    pass


def _colours(image):
    """RGB values from 0 to 255, with anything clear shown as white paper."""
    if image.mode.startswith(("I", "F")):              # more than 8 bits: scale, a plain conversion clips
        values = np.asarray(image, dtype=float)
        top = 65535.0 if values.max() > 255 else 255.0
        return np.repeat((values * (255.0 / top))[..., None], 3, axis=2)
    if image.has_transparency_data:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return np.asarray(image.convert("RGB"), dtype=float)


def _border(values):
    return np.concatenate((values[0], values[-1], values[:, 0], values[:, -1]))


def silhouette(image):
    """True where the shape is: what is not transparent, or what differs from the border."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("P", "PA"):
        image = image.convert("RGBA")
    if max(image.size) > LOOK:
        scale = LOOK / max(image.size)
        size = tuple(max(1, round(side * scale)) for side in image.size)
        image = image.resize(size, Image.Resampling.NEAREST if image.mode.startswith("I") else Image.Resampling.LANCZOS)
    if image.has_transparency_data:
        alpha = np.asarray(image.convert("RGBA"))[..., 3]
        # Only a clear background says where the shape is; a stray clear pixel or rounded corners do not.
        if alpha.max() and np.mean(_border(alpha) < alpha.max() / 2) > 0.5:
            # Smoothed like the colours below, so the same shape traces the same either way.
            return ndimage.binary_fill_holes(ndimage.median_filter(alpha, size=3) >= alpha.max() / 2)
    colours = ndimage.median_filter(_colours(image), size=(3, 3, 1))
    edge = _border(colours)
    paper = np.median(edge, axis=0)
    if np.median(np.abs(edge - paper).max(axis=1)) > 16:
        raise Unsuitable("the background is not plain")
    difference = np.abs(colours - paper).max(axis=2)
    if difference.max() < 24:
        raise Unsuitable("no shape stands out from the background")
    mask = difference > max(12.0, filters.threshold_otsu(difference))
    if difference[mask].mean() - difference[~mask].mean() < 40:
        raise Unsuitable("no shape stands out from the background")
    filled = ndimage.binary_fill_holes(mask)
    # A drawn outline with hairline breaks only encloses its inside once they are closed. Solid shapes
    # are left alone, so that neighbours do not merge and narrow notches stay.
    closed = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(mask, 4), iterations=2)[4:-4, 4:-4])
    return closed if closed.sum() > 1.5 * filled.sum() else filled


def outlines(mask, shapes):
    """The largest outer outlines as closed (x, y) loops, biggest first."""
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    regions = sorted(measure.regionprops(labels), key=lambda r: -r.area)
    loops = []
    for region in regions[:shapes]:
        if region.area < SMALL * mask.size:
            break
        top, left = region.bbox[:2]
        found = max(measure.find_contours(np.pad(region.image_filled.astype(float), 1), 0.5), key=len)
        loops.append(found[:, ::-1] + (left - 1, top - 1))
    if not loops:
        raise Unsuitable("the shapes are too small to trace")
    return loops


def length(loop):
    return float(np.linalg.norm(np.diff(loop, axis=0), axis=1).sum())


def place_dots(loop, count, apart, others=()):
    """Positions along a closed loop: its corners first, then evenly into the longest gaps.

    No dot is closer than `apart` to another one, on this loop or among `others`, even across a thin part.
    """
    loop = measure.approximate_polygon(loop, apart * 0.12)      # pixel steps, enlarged, count as extra length
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))))
    total = along[-1]
    count = max(3, min(count, int(total / apart)))
    low, high = 0.0, total
    for _ in range(30):
        middle = (low + high) / 2
        if len(measure.approximate_polygon(loop, middle)) - 1 > count:
            low = middle
        else:
            high = middle

    def point(place):
        return np.array([np.interp(place, along, loop[:, axis]) for axis in (0, 1)])

    taken = [np.asarray(other) for other in others]
    at = []

    def add(place):
        spot = point(place)
        if len(at) >= count or any(np.linalg.norm(spot - other) < apart for other in taken):
            return False
        taken.append(spot)
        at.append(float(place))
        return True

    for corner in measure.approximate_polygon(loop, high)[:-1]:
        add(along[int(np.argmin(np.linalg.norm(loop - corner, axis=1)))] % total)
    if not at:
        add(0.0)
    full = set()                     # gaps that have no room for another dot
    while at and len(at) < count:
        at.sort()
        gaps = [((b - a) % total or total, a) for a, b in zip(at, at[1:] + at[:1])]
        free = [(gap, start) for gap, start in gaps if gap >= 2 * apart and (start, gap) not in full]
        if not free:
            break
        gap, start = max(free)
        if not any(add((start + gap * share) % total) for share in (0.5, 0.4, 0.6, 0.3, 0.7)):
            full.add((start, gap))
    return np.array([point(place) for place in sorted(at)]).reshape(-1, 2)


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _labels(draw, groups, font, radius, page):
    """A spot beside each dot, outside the shape where there is room."""
    taken = [(x - radius, y - radius, x + radius, y + radius) for group in groups for x, y in group]
    spots = []
    for group in groups:
        middle = np.mean(group, axis=0)
        for x, y in group:
            number = str(len(spots) + 1)
            box = draw.textbbox((0, 0), number, font=font, anchor="mm")
            away = math.atan2(y - middle[1], x - middle[0])
            best = None
            for reach in (1.0, 1.6):
                for turn in (0, 45, -45, 90, -90, 135, -135, 180):
                    angle = away + math.radians(turn)
                    gap = (radius + (box[2] - box[0]) / 2 + 3) * reach
                    cx, cy = x + gap * math.cos(angle), y + gap * math.sin(angle)
                    area = (cx + box[0] - 2, cy + box[1] - 2, cx + box[2] + 2, cy + box[3] + 2)
                    inside = area[0] >= 0 and area[1] >= 0 and area[2] <= page[0] and area[3] <= page[1]
                    cost = sum(_overlap(area, other) for other in taken) + (0 if inside else 1e9)
                    own = math.dist((cx, cy), (x, y))
                    # A number nearer to another dot than to its own would be read as that dot's.
                    cost += 500 * sum(math.dist((cx, cy), other) < own for g in groups for other in map(tuple, g))
                    if best is None or cost < best[0]:
                        best = (cost, cx, cy, area)
                if best[0] == 0:
                    break
            taken.append(best[3])
            spots.append((best[1], best[2], number))
    return spots


def _page(groups, size, answer):
    mm = DPI / 25.4
    page = Image.new("L", size, 255)
    draw = ImageDraw.Draw(page)
    font, title = ImageFont.load_default(size=round(2.9 * mm)), ImageFont.load_default(size=round(4 * mm))
    radius = round(0.8 * mm)
    words = "Join the dots in number order. A ringed dot starts a shape: end each shape back at its ring."
    draw.text((size[0] / 2, MARGIN * mm), words, font=ImageFont.load_default(size=round(3.4 * mm)), fill=0,
              anchor="mm")
    if answer:
        draw.text((size[0] / 2, (MARGIN + 7) * mm), "Answer", font=title, fill=0, anchor="mm")
        for group in groups:
            draw.line([*map(tuple, group), tuple(group[0])], fill=60, width=round(0.5 * mm), joint="curve")
    for group in groups:
        for x, y in group:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=0)
        x, y = group[0]
        draw.ellipse((x - radius * 2, y - radius * 2, x + radius * 2, y + radius * 2), outline=0, width=2)
    for x, y, number in _labels(draw, groups, font, radius * 2, size):
        draw.text((x, y), number, font=font, fill=0, anchor="mm")
    return page


def _png(page):
    held = io.BytesIO()
    page.save(held, "PNG", dpi=(DPI, DPI))
    return held.getvalue()


def write(path, settings, out):
    """Write the puzzle ZIP and return how many dots it has."""
    count, shapes, paper = int(settings.get("dots", 40)), int(settings.get("shapes", 1)), settings.get("paper", "a4")
    with Image.open(path) as image:
        loops = outlines(silhouette(image), shapes)
    size, mm = PAPER[paper], DPI / 25.4
    low = np.min([loop.min(axis=0) for loop in loops], axis=0)
    extent = np.max([loop.max(axis=0) for loop in loops], axis=0) - low
    room = np.array([size[0] - 2 * MARGIN * mm, size[1] - (2 * MARGIN + TOP) * mm])
    scale = float(min(room / np.maximum(extent, 1)))
    start = np.array([MARGIN * mm, (MARGIN + TOP) * mm]) + (room - extent * scale) / 2
    loops = [(loop - low) * scale + start for loop in loops]
    around = sum(map(length, loops))
    groups, taken = [], []
    for loop in loops:
        group = place_dots(loop, round(count * length(loop) / around), APART * mm, taken)
        if len(group) >= 3:          # fewer cannot make a shape
            groups.append(group)
            taken.extend(group)
    if not groups:
        raise Unsuitable("the shapes are too thin or small for separate dots")
    puzzle, answer = _page(groups, size, False), _page(groups, size, True)
    dots = [{"number": 0, "shape": shape, "x_mm": round(float(x) / mm, 2), "y_mm": round(float(y) / mm, 2)}
            for shape, group in enumerate(groups, 1) for x, y in group]
    for number, dot in enumerate(dots, 1):
        dot["number"] = number
    pdf = io.BytesIO()
    # Pure black and white, so the file holds the edges exactly; grey pages are stored as blurry JPEG.
    puzzle.point(lambda v: 255 if v > 160 else 0, mode="1").save(pdf, "PDF", resolution=DPI, creationDate=None, modDate=None)
    files = {"puzzle.pdf": pdf.getvalue(), "puzzle.png": _png(puzzle), "answer.png": _png(answer),
             "dots.json": json.dumps({"paper": paper, "dots": dots}, indent=2).encode()}
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in files.items():
            # A fixed date keeps the same request giving the same bytes.
            archive.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    return len(dots)
