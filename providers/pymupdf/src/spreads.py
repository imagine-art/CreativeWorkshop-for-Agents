"""Cut the double pages of a PDF into single pages: a book scanned two pages at a time, or a printout with two pages
on each sheet.

Each half becomes a page of its own, in reading order. Nothing is drawn again: both halves show the page they came
from through a frame of their own, so pictures are stored once and stay as sharp as they were. Text that can be
selected is divided between the two, so that a search or a copy on one page does not find the words of the other.
"""
import os
import re
import shutil

import fitz

HEAD = 72.5         # a place this close to the top left corner of a sheet, in points, means the sheet and not a spot on it
PLACES = {"XYZ": (0, 1), "FitR": (0, 3), "FitH": (None, 0), "FitBH": (None, 0), "FitV": (0, None), "FitBV": (0, None)}


def _refs(doc, xref, key):
    """The objects an array names, or None if it holds something other than names of objects."""
    kind, value = doc.xref_get_key(xref, key)
    if kind == "null":
        return []
    if kind == "xref":
        value = doc.xref_object(int(value.split()[0]), compressed=True)
    if not value.startswith("[") or re.sub(r"\d+ 0 R|[\[\]\s]", "", value):
        return None
    return [int(number) for number in re.findall(r"(\d+) 0 R", value)]


def _turn(page, back=False):
    """From the page as it lies in the file to the page as it is shown, or back. The file keeps a page unturned, and
    the two ways of turning it count in the unit of the page, which is not always a point."""
    unit = (page.rect.get_area() / page.cropbox.get_area()) ** 0.5
    turn = page.derotation_matrix if back else page.rotation_matrix
    return fitz.Matrix(1 / unit, 1 / unit) * turn * fitz.Matrix(unit, unit)


def _beside(page, cut):
    """What lies on the page besides its drawing: the links, notes and form fields right of the cut, and how far the
    letters that stand on the cut reach to each side of it."""
    # A link is told as it is shown, a note and a field as the library turns them back, a letter as it lies in the file.
    boxes = {link["xref"]: fitz.Rect(link["from"]) for link in page.get_links()}
    if 0 in boxes:
        # An unreadable link can leave every readable link without its object number.
        doc, start = page.parent, page.cropbox_position
        unit = (page.rect.get_area() / page.cropbox.get_area()) ** 0.5
        frame = fitz.Matrix(unit, 0, 0, -unit, -start.x * unit, (page.mediabox.y1 - start.y) * unit)
        for xref in _refs(doc, page.xref, "Annots") or ():
            if doc.xref_get_key(xref, "Subtype")[1] != "/Link":
                continue
            kind, rect = doc.xref_get_key(xref, "Rect")
            if kind == "xref":
                rect = doc.xref_object(int(rect.split()[0]), compressed=True)
            try:
                box = fitz.Rect(*map(float, rect.strip("[]").split())).normalize()
            except (TypeError, ValueError):
                continue
            boxes[xref] = (box * frame * _turn(page)).normalize()
    for note in page.annots():
        boxes[note.xref] = (note.rect * page.rotation_matrix).normalize()
        if note.popup_xref:
            boxes[note.popup_xref] = boxes[note.xref]
    boxes.update((field.xref, (field.rect * page.rotation_matrix).normalize()) for field in page.widgets())
    turn = _turn(page)
    right = {xref for xref, box in boxes.items() if (box.x0 + box.x1) / 2 > cut}
    over = [cut, cut]
    for block in page.get_text("rawdict", flags=0)["blocks"]:
        for row in block.get("lines", ()):
            for span in row["spans"]:
                for letter in span["chars"]:
                    box = (fitz.Rect(letter["bbox"]) * turn).normalize()
                    if box.x0 < cut < box.x1:
                        over = [min(over[0], box.x0), max(over[1], box.x1)]
    return right, over


def _show(page, part, hidden):
    """Make the page show only this part of what it shows now, and take the words out of the part it is to hide.

    The frame is stored as the page lies in the file: not turned, in its own unit, and counted from the left edge of
    the sheet and down from its top edge.
    """
    doc, xref, back = page.parent, page.xref, _turn(page, back=True)
    hidden = (hidden * back).normalize()
    if page.get_text(clip=hidden).strip():
        page.add_redact_annot(hidden)
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                              text=fitz.PDF_REDACT_TEXT_REMOVE)
    flat = (part * back).normalize()
    unit = (page.rect.get_area() / page.cropbox.get_area()) ** 0.5
    start, sheet = page.cropbox_position, page.mediabox
    page.set_cropbox(fitz.Rect(flat.x0 / unit + start.x, flat.y0 / unit + start.y, flat.x1 / unit + start.x,
                               flat.y1 / unit + start.y) & fitz.Rect(sheet.x0, 0, sheet.x1, sheet.height))
    frame = doc.xref_get_key(xref, "CropBox")[1]
    doc.xref_set_key(xref, "MediaBox", frame)       # for the programs that read the size of a page from its sheet
    for box in ("TrimBox", "BleedBox", "ArtBox"):   # they described the double page
        doc.xref_set_key(xref, box, "null")
    across, upright = (sorted(map(float, frame.strip("[]").split()[first::2])) for first in (0, 1))
    return across[0], upright[0], across[1], upright[1]


def _halve(doc, number, cut, left_first):
    """Put the second half of a double page after it as a page of its own. Returns the object of each half, where each
    lies on the sheet, and how the sheet is turned when it is shown."""
    page = doc[number]
    wide, high, turned = page.rect.width, page.rect.height, page.rotation % 360
    right, over = _beside(page, cut)
    first = page.xref
    notes, written = _refs(doc, first, "Annots"), doc.xref_get_key(first, "Annots")[1]
    del page
    # Taking words out of a page takes the links over them along, so the links wait outside until that is done.
    doc.xref_set_key(first, "Annots", "null")
    doc.fullcopy_page(number, number + 1 if number + 1 < len(doc) else -1)
    second = doc[number + 1].xref
    later = left_first                      # whether the second half is the right one
    # A letter on the cut shows on both pages, so it stays in both.
    halves = {False: (fitz.Rect(0, 0, cut, high), fitz.Rect(over[1] + 0.1, 0, wide, high)),
              True: (fitz.Rect(cut, 0, wide, high), fitz.Rect(0, 0, over[0] - 0.1, high))}
    frames = [_show(doc[number + place], *halves[later == bool(place)]) for place in (0, 1)]
    for xref, home in ((first, not later), (second, later)):
        if notes is None:                   # they cannot be told apart, so they stay where they were
            mine = written if xref == first else "null"
        else:
            kept = [note for note in notes if (note in right) == home]
            mine = "[" + " ".join(f"{note} 0 R" for note in kept) + "]" if kept else "null"
            for note in kept if xref == second else ():
                if doc.xref_get_key(note, "P")[0] != "null":        # a note that names its page
                    doc.xref_set_key(note, "P", f"{second} 0 R")
        doc.xref_set_key(xref, "Annots", mine)
    return first, second, frames[0], frames[1], turned


def _corner(frame, turned):
    """The corner of a frame that is at the top left when the page is shown."""
    left, bottom, right, top = frame
    return {0: (left, top), 90: (left, bottom), 180: (right, bottom), 270: (right, top)}[turned]


def _aim(doc, halves):
    """Point what leads into the second half of a double page at the page it has become: bookmarks, links and named
    places. Wherever a place in the file is written down, it is a page and a corner on it. A place in the top left
    inch of the sheet, where a bookmark made for a page points, or no place across the sheet at all, means the sheet:
    it leads to its first page in reading order."""
    # xref_object escapes parentheses inside PDF strings. Leave text such as a title showing a destination alone.
    literal = r"\((?:\\.|[^()\\])*\)"
    place = re.compile(literal + r"|\[\s*(\d+) 0 R\s*/(%s)\b([^\[\]<>()/]*)\]" % "|".join(PLACES))

    def moved(found):
        if found[1] is None or int(found[1]) not in halves:
            return found[0]
        second, own, (left, bottom, right, top), turned = halves[int(found[1])]
        numbers = found[3].split()
        try:
            x, y = (None if at is None or numbers[at] == "null" else float(numbers[at]) for at in PLACES[found[2]])
        except (IndexError, ValueError):
            return found[0]
        sheet = (min(own[0], left), min(own[1], bottom), max(own[2], right), max(own[3], top))
        start = _corner(sheet, turned)
        if (x if turned % 180 == 0 else y) is None or all(
                at is None or abs(at - corner) <= HEAD for at, corner in zip((x, y), start)):
            if (x is None or own[0] <= x <= own[2]) and (y is None or own[1] <= y <= own[3]):
                return found[0]
            # The first page is the right half of the sheet here, and begins at a corner of its own.
            for at, value in zip(PLACES[found[2]], _corner(own, turned)):
                if at is not None and numbers[at] != "null":
                    numbers[at] = f"{value:g}"
            return f"[{found[1]} 0 R /{found[2]} {' '.join(numbers)}]"
        # The corner named is the top left one of what the reader then shows.
        if not (x is None or left <= x + 0.01 < right) or not (y is None or bottom < y - 0.01 <= top):
            return found[0]
        return found[0].replace(f"{found[1]} 0 R", f"{second} 0 R", 1)

    for xref in range(1, doc.xref_length()):
        if doc.xref_is_stream(xref):
            continue
        written = doc.xref_object(xref, compressed=True)
        if "/Fit" in written or "/XYZ" in written:
            aimed = place.sub(moved, written)
            if aimed != written:
                doc.update_object(xref, aimed)


def _settings(s):
    """Where to cut, whether the right half comes first, and whether a cover stays whole."""
    percent = s.get("split_percent", 50)
    if type(percent) not in (int, float) or not 1 <= percent <= 99:
        raise ValueError("split_percent must be between 1 and 99")
    for name in ("right_to_left", "keep_cover"):
        if type(s.get(name, False)) is not bool:
            raise ValueError(f"{name} must be true or false")
    return percent, s.get("right_to_left", False), s.get("keep_cover", False)


def write(inp, s, out_dir, tidy=None):
    """Cut every page at split_percent of its width. `tidy(doc)` is run on the cut document before it is saved."""
    percent, right_first, cover = _settings(s)
    out = os.path.join(out_dir, "pages.pdf")
    with fitz.open(inp) as doc:
        if not doc.is_pdf:
            raise ValueError("this file is not a PDF")
        if doc.needs_pass:
            raise ValueError("this PDF is password-protected; run document.pdf.decrypt on it first")
        if doc.get_ocgs():
            raise ValueError("this PDF has layers. Export a flat copy to preserve layer visibility")
        numbers = list(range(1 if cover else 0, len(doc)))
        signed = doc.get_sigflags() == 3
        halves = {}
        for number in reversed(numbers):
            first, second, own, frame, turned = _halve(doc, number, doc[number].rect.width * percent / 100, not right_first)
            halves[first] = (second, own, frame, turned)
        if halves:
            _aim(doc, halves)
            if tidy:
                tidy(doc)
            doc.save(out, garbage=1, deflate=True, encryption=fitz.PDF_ENCRYPT_KEEP, no_new_id=True)
        pages = len(doc)
    warnings = []
    if not numbers:
        # Nothing changed, so the file goes back as it came: writing it again would undo a signature all the same.
        shutil.copyfile(inp, out)
        warnings.append("Nothing was cut: the only page is the cover, and keep_cover leaves it whole.")
    if signed and numbers:
        warnings.append("This PDF was signed. The signature no longer holds, because the pages have changed.")
    props = {"format": "pdf", "pages": pages, "bytes": os.path.getsize(out)}
    if warnings:
        props["warnings"] = warnings
    return {"document": {"path": out, "format": "pdf", "props": props}}
