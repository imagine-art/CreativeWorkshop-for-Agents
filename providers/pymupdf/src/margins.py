"""Cut the empty margins off the pages of a PDF, so that the text is larger on a small screen.

A page is drawn as a reader shows it, and the margin is the plain border around what it draws. Only the frame of the
page changes (its crop box). Nothing is taken out of the file, and links, bookmarks and form fields stay where they are.
"""
import os
import re
import shutil
import statistics

import fitz
from PIL import Image, ImageChops, ImageFilter, ImageStat

DOTS = 2            # dots per point when a page is drawn to be measured: half a point is the finest step
FAINT = 3           # a drawn dot this far from the colour of the border is no longer border (of 255)
INK = 40            # on a scan, a dot this much darker than the paper around it is ink (of 255)
SHADE = 0.75        # on a scan, paper in a shadow is at least this bright, compared with the rest of the paper
NEAR = 12           # on a scan, ink counts when a square this many dots to each side of it ...
ENOUGH = 20         # ... holds this many dots of ink. A page number does, and a speck of dust does not
MOST = 0.8          # a page is a scan when one picture covers this much of it
LARGEST = 16_000_000    # dots in the drawing of one page; a poster is measured with fewer dots per point
FRAMES = ("each", "same", "left-right")


def chosen(spec, total):
    """The chosen pages, counted from 0, in the words the other PDF utilities understand."""
    text = re.sub("[\u2010-\u2015]", "-", str(spec or "").strip().lower())     # phones and word processors change the dash
    if not text:
        return list(range(total))
    picked = set()
    for part in (part.strip() for part in text.split(",")):
        if part in ("odd", "even"):
            picked.update(range(part == "even", total, 2))
            continue
        found = re.fullmatch(r"(\d+|l)?(?:\s*(-)\s*(\d+|l)?)?", part)
        if not found or not (found[1] or found[3]):
            raise ValueError(f"cannot read the page selection {part!r}. Write pages and ranges with commas, such as 1,3-5. "
                             "4- means page 4 to the end, l means the last page, and odd or even work too")
        first, last = (total if end == "l" else int(end) if end else None for end in found.group(1, 3))
        low = 1 if first is None else first
        high = (total if last is None else last) if found[2] else low
        if not 1 <= low <= high <= total:
            raise ValueError(f"page selection {part!r} is out of range: this PDF has {total} page{'s' * (total != 1)}")
        picked.update(range(low - 1, high))
    return sorted(picked)


def _is_scan(page):
    """Whether the page is a picture of a page: one image that covers nearly all of it."""
    whole = page.rect.get_area()
    unit = (whole / page.cropbox.get_area()) ** 0.5     # a page can count in a unit of its own, and is turned in it
    unrotated = page.rect * (fitz.Matrix(1 / unit, 1 / unit) * page.derotation_matrix * fitz.Matrix(unit, unit))
    return any((fitz.Rect(image["bbox"]) & unrotated).get_area() >= MOST * whole for image in page.get_image_info())


def _drawn(page, dots):
    """Where the page draws something, in dots of its drawing, or None when it draws nothing."""
    pix = page.get_pixmap(matrix=fitz.Matrix(dots, dots), colorspace=fitz.csRGB, alpha=False)
    picture = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if _is_scan(page):
        red, green, blue = picture.split()      # coloured ink is dark in at least one of the three
        return _scanned(ImageChops.darker(ImageChops.darker(red, green), blue))
    wide, high = picture.size
    edge = Image.new("RGB", (2 * (wide + high), 1))
    for place, strip in ((0, picture.crop((0, 0, wide, 1))), (wide, picture.crop((0, high - 1, wide, high))),
                         (2 * wide, picture.crop((0, 0, 1, high)).rotate(90, expand=True)),
                         (2 * wide + high, picture.crop((wide - 1, 0, wide, high)).rotate(90, expand=True))):
        edge.paste(strip, (place, 0))
    border = max(edge.getcolors(edge.width), key=lambda found: found[0])[1]     # the colour most of the border has
    apart = ImageChops.difference(picture, Image.new("RGB", picture.size, border))
    red, green, blue = apart.split()
    most = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return most.point(lambda value: 255 if value > FAINT else 0).getbbox()


def _scanned(gray):
    """Where a scanned page has ink. Paper is rarely even and never clean, so ink is judged against the paper around
    it, and a mark only counts with enough ink near it."""
    paper = gray.copy()
    paper.thumbnail((600, 600))
    paper = paper.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3))
    # A shadow darkens the paper, but a black edge left by the scanner is not paper: it stays, like anything drawn.
    least = int(ImageStat.Stat(paper).median[0] * SHADE)
    paper = paper.point(lambda value: max(value, least)).resize(gray.size, Image.Resampling.BILINEAR)
    ink = ImageChops.subtract(paper, gray).point(lambda value: 255 if value >= INK else 0)
    window = (2 * NEAR + 1) ** 2
    crowded = ink.filter(ImageFilter.BoxBlur(NEAR)).point(lambda value: 255 if value * window >= ENOUGH * 255 else 0)
    return ImageChops.darker(ink, crowded).getbbox()


def _content(page):
    """The part of the page, as it is shown, that holds what it draws: left, top, right, bottom in points."""
    dots = min(DOTS, (LARGEST / max(page.rect.get_area(), 1)) ** 0.5)
    box = _drawn(page, dots)
    found = fitz.Rect() if box is None else fitz.Rect(*(value / dots for value in box))
    for field in page.widgets():        # an empty form field draws nothing, but it is there to be filled in
        found |= (field.rect * page.rotation_matrix).normalize() & page.rect
    return None if found.is_empty else tuple(found)


def _frames(doc, numbers, found, frame):
    """The frame of each page. Pages of one size can share a frame, so the text does not jump from page to page."""
    if frame == "each":
        return dict(found)
    groups = {}
    for number in numbers:
        size = (round(doc[number].rect.width), round(doc[number].rect.height))
        groups.setdefault(size + ((number % 2,) if frame == "left-right" else ()), []).append(number)
    frames = {}
    for members in groups.values():
        boxes = [found[number] for number in members if found[number]]
        shared = None if not boxes else (min(box[0] for box in boxes), min(box[1] for box in boxes),
                                         max(box[2] for box in boxes), max(box[3] for box in boxes))
        frames.update((number, shared) for number in members)
    return frames


def _trim(page, box, margin):
    """Give the page its new frame. Returns how much larger it is then shown on a screen that it fills, and on a
    screen that is as wide as the page, or None if the frame did not change."""
    shown = page.rect
    kept = fitz.Rect(max(box[0] - margin, 0), max(box[1] - margin, 0),
                     min(box[2] + margin, shown.width), min(box[3] + margin, shown.height))
    if kept.width >= shown.width - 1 / DOTS and kept.height >= shown.height - 1 / DOTS:
        return None
    # The frame is stored as the page lies in the file: in its own unit, not turned, and counted from the left edge
    # of its sheet and down from its top edge, wherever the sheet itself starts.
    unit = (shown.get_area() / page.cropbox.get_area()) ** 0.5
    flat = (fitz.Rect(*(value / unit for value in kept)) * page.derotation_matrix).normalize()
    start, sheet = page.cropbox_position, page.mediabox
    page.set_cropbox(fitz.Rect(flat.x0 + start.x, flat.y0 + start.y, flat.x1 + start.x, flat.y1 + start.y)
                     & fitz.Rect(sheet.x0, 0, sheet.x1, sheet.height))
    return min(shown.width / kept.width, shown.height / kept.height), shown.width / kept.width


def write(inp, s, out_dir):
    margin, frame = s.get("margin", 10), s.get("frame", "each")
    if type(margin) not in (int, float) or not 0 <= margin <= 200:
        raise ValueError("margin must be between 0 and 200 points")
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of: {', '.join(FRAMES)}")
    out = os.path.join(out_dir, "trimmed.pdf")
    with fitz.open(inp) as doc:
        if not doc.is_pdf:
            raise ValueError("this file is not a PDF")
        if doc.needs_pass:
            raise ValueError("this PDF is password-protected; run document.pdf.decrypt on it first")
        numbers = chosen(s.get("pages", ""), len(doc))
        signed = doc.get_sigflags() == 3
        found = {number: _content(doc[number]) for number in numbers}
        frames = _frames(doc, numbers, found, frame)
        gains = [_trim(doc[number], frames[number], margin) for number in numbers if frames[number]]
        gains = [gain for gain in gains if gain]
        empty = [number + 1 for number in numbers if not found[number]]
        if gains:
            doc.save(out, encryption=fitz.PDF_ENCRYPT_KEEP, no_new_id=True)
        else:
            shutil.copyfile(inp, out)  # Rewriting the same pages can invalidate a signature.
        pages = len(doc)
    warnings = []
    if not gains and len(empty) < len(numbers):
        warnings.append("Nothing was trimmed: what the pages show already reaches their edges.")
    if empty and (frame == "each" or not gains):
        many = len(empty) > 1
        warnings.append(f"{'Pages' if many else 'Page'} {', '.join(map(str, empty))} {'show' if many else 'shows'} "
                        f"nothing but {'their' if many else 'its'} background and kept {'their' if many else 'its'} size.")
    if signed and gains:
        warnings.append("This PDF was signed. The signature no longer holds, because the pages have changed.")
    whole, across = ([round(statistics.median(gain), 2) for gain in zip(*gains)] if gains else [1.0, 1.0])
    props = {"format": "pdf", "pages": pages, "trimmed": len(gains), "zoom": whole, "zoom_width": across,
             "bytes": os.path.getsize(out)}
    if warnings:
        props["warnings"] = warnings
    return {"document": {"path": out, "format": "pdf", "props": props}}
