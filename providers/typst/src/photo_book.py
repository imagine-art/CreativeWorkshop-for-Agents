"""Arrange the photos of a ZIP on the pages of a book. Nothing is cropped, and the order of the photos stays."""
import csv
import io
import math
import os
import re
import tempfile
import unicodedata
import zipfile
from functools import lru_cache

import typst
from PIL import Image, ImageOps

from photo_calendar import PAPERS, _quoted

PICTURE = re.compile(r"\.(jpe?g|png|webp|gif|tiff?|bmp)$", re.I)
UNREADABLE = re.compile(r"\.(hei[cf]|avif|dng|cr[23]|nef|arw|raf|orf|rw2)$", re.I)
MOST_PHOTOS, MOST_BYTES = 1000, 4_000_000_000
MOST_ON_A_PAGE = 6
CAPTION, LINE, ABOVE = 9, 9 * 1.3 * 0.3528, 1.5        # points; the height of a line and the space over the words in mm
HEADING = 18                                # mm for the name of a chapter
SMALLEST = 15                               # mm; no side of a photo gets shorter
POOR = 150                                  # dots per inch, below which a print looks soft
# The words have a fixed place. If they need more, the book stops and names the photo, so that no word is lost.
WORDS = """#let words(name, width, height, body) = context {
  let size = measure(width: width, body)
  if size.height > height + 0.1mm { panic("does-not-fit " + name) }
  block(width: width, height: height, body)
}"""


def _in_order(name):
    return [(1, int(part), "") if part.isdigit() else (0, 0, part.lower()) for part in re.split(r"(\d+)", name) if part]


class Photo:
    """One photo: where it is in the ZIP, its shape as it is seen, and the words under it."""

    def __init__(self, entry, archive):
        self.entry, self.name, self.caption = entry, entry.filename, ""
        try:
            with archive.open(entry) as f, Image.open(f) as image:
                turned = image.getexif().get(0x0112) in (5, 6, 7, 8)
                self.size = image.size[::-1] if turned else image.size
                taken = image.getexif().get_ifd(0x8769).get(0x9003) or ""
        except Image.DecompressionBombError:
            raise ValueError(f"{self.name} has too many pixels. Make it smaller first") from None
        except (OSError, SyntaxError, ValueError):
            raise ValueError(f"{self.name} is damaged, or not a picture") from None
        self.taken = taken if re.match(r"(?!0000)\d{4}:\d\d:\d\d", str(taken)) else ""
        self.shape = self.size[0] / self.size[1]

    def save(self, archive, folder, number, width, dpi):
        """Write the photo for a width in mm, with no more pixels than the print needs."""
        data = archive.read(self.entry)
        try:
            with Image.open(io.BytesIO(data)) as image:
                kind, icc, upright = image.format, image.info.get("icc_profile"), image.getexif().get(0x0112, 1) == 1
                wanted = math.ceil(width / 25.4 * dpi)
                image.load()
                # CMYK and 16-bit pictures are left as they are, because a change would shift their colours.
                plain = image.mode in ("RGB", "L", "RGBA", "LA", "P", "1")
                if kind in ("JPEG", "PNG", "GIF", "WEBP") and (not plain or upright and self.size[0] <= wanted * 1.2):
                    made, ending = data, {"JPEG": "jpg"}.get(kind, kind.lower())
                else:
                    image = ImageOps.exif_transpose(image)
                    if image.mode.startswith("I"):      # a 16-bit scan
                        image = image.convert("I").point(lambda value: value * (1 / 257)).convert("L")
                    if image.mode not in ("RGB", "L"):
                        image = image.convert("RGBA" if image.has_transparency_data else "RGB")
                    if image.width > wanted:
                        image = image.resize((wanted, max(1, round(wanted / self.shape))), Image.Resampling.LANCZOS)
                    if icc and icc[16:20] != (b"GRAY" if image.mode == "L" else b"RGB "):
                        icc = None
                    made, ending = io.BytesIO(), "png" if image.mode == "RGBA" or kind in ("PNG", "GIF") else "jpg"
                    image.save(made, {"png": "PNG", "jpg": "JPEG"}[ending], icc_profile=icc, **({"quality": 93, "subsampling": 0} if ending == "jpg" else {}))
                    made = made.getvalue()
        except (OSError, SyntaxError):
            raise ValueError(f"{self.name} is damaged") from None
        name = f"photo{number:04d}.{ending}"
        with open(os.path.join(folder, name), "wb") as f:
            f.write(made)
        return name


def _chapters(archive, order):
    """[(name, photos)] with a chapter for each folder, and the files that were left out."""
    found, left_out = {}, []
    entries = [e for e in archive.infolist() if not e.is_dir() and "__MACOSX" not in e.filename and not os.path.basename(e.filename).startswith(".")]
    if sum(e.file_size for e in entries) > MOST_BYTES:
        raise ValueError("the photos are larger than 4 GB in total. Make them smaller first")
    chosen = sorted((e for e in entries if PICTURE.search(e.filename)), key=lambda e: _in_order(e.filename))
    left_out = [e.filename for e in entries if UNREADABLE.search(e.filename)]
    if not chosen:
        raise ValueError("the ZIP holds no photos that can be read" + (", only HEIC, AVIF or raw ones. Save them as JPEG first" if left_out else ""))
    if len(chosen) > MOST_PHOTOS:
        raise ValueError(f"the ZIP holds {len(chosen)} photos, and a book takes {MOST_PHOTOS} at most. Make two books")
    folders = [os.path.dirname(e.filename) for e in chosen]
    shared = os.path.commonpath(folders).replace("\\", "/") if all(folders) else ""     # the folder that was zipped
    for entry, folder in zip(chosen, folders):
        found.setdefault(folder[len(shared):].strip("/"), []).append(Photo(entry, archive))
    if order == "date":
        for photos in found.values():
            photos.sort(key=lambda photo: (not photo.taken, photo.taken))
    # A number in front only keeps the folders in order: "02 - Rome" or "02 Rome", but not "10 days in Rome".
    return [(" / ".join(re.sub(r"^(\d{1,3}\s*[-_.]\s*(?=\D)|0\d*\s+)", "", part).replace("_", " ") or part for part in folder.split("/")), photos)
            for folder, photos in found.items()], left_out


def _caption(text, photos):
    """Give each photo its words from rows of a file name and a caption."""
    if "\0" in text or text.startswith(("%PDF", "PK")):
        raise ValueError("the captions are not a list. Save the table as CSV, with a file name and a caption in each row")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    mark = max(",;\t", key=text.split("\n", 1)[0].count)
    known = {}
    for photo in photos:
        for name in {photo.name.lower(), os.path.basename(photo.name).lower()}:
            known.setdefault(name, []).append(photo)
    for number, row in enumerate(csv.reader(io.StringIO(text), delimiter=mark), 1):
        cells = [unicodedata.normalize("NFC", cell.strip()) for cell in row]
        if not any(cells):
            continue
        name = cells[0].replace("\\", "/").lower()
        meant = known.get(name) or known.get(unicodedata.normalize("NFD", name)) or [
            photo for photo in photos if photo.name.lower().endswith("/" + name)]
        if not meant:
            if number == 1 and not PICTURE.search(name):
                continue                # the headings
            raise ValueError(f"row {number} of the captions is for {cells[0]!r}, and the ZIP has no photo with that name")
        if len(meant) > 1:
            raise ValueError(f"row {number} of the captions is for {cells[0]!r}, which is in several folders. Write the folder too, such as {meant[0].name}")
        # Words with a comma and no quotes end up in several cells.
        meant[0].caption = f"{mark} ".join(cells[1:]).strip(mark + " ") if mark == "," else cells[1] if len(cells) > 1 else ""


def _wide(word):
    """The width of a word in letter sizes, on the safe side."""
    return sum(1.0 if unicodedata.east_asian_width(char) in "WF" else 0.68 if char.isupper() or char in "mwMW@%" else 0.53 for char in word)


def _breakable(text, width):
    """A word that is wider than its photo, such as a web address, may go on in the next line."""
    room = width / (CAPTION * 0.3528)
    return " ".join("\u200b".join(word) if _wide(word) > room else word for word in text.split())


def _lines(text, width):
    """How many lines some words need, counted on the safe side."""
    room, count, used = width / (CAPTION * 0.3528), 1, 0.0
    for word in text.split():
        size = _wide(word)
        if used and used + 0.3 + size > room:
            count, used = count + 1, 0.0
        used += size + (0.3 if used else 0)
        if used > room:                 # a long word, or a language without spaces
            count, used = count + int(used // room), used % room
    return count


@lru_cache(maxsize=None)
def _trees(count):
    """Every way to divide a page among this many photos in their order, as rows of columns of rows and so on."""
    def split(first, last, across):
        if last - first == 1:
            return [first]
        return [(across, parts) for parts in groups(first, last, across, True)]

    def groups(first, last, across, whole):
        """Two or more neighbours that fill a range. Each is one photo or is divided the other way."""
        made = [] if whole else [(part,) for part in split(first, last, not across)]
        for middle in range(first + 1, last):
            made += [(part, *rest) for part in split(first, middle, not across) for rest in groups(middle, last, across, False)]
        return made
    return split(0, count, True) + (split(0, count, False) if count > 1 else [])


def _arrange(shapes, words, width, height, gap):
    """Place photos on a page: (how bad it looks, [(x, y, width, height)]), or nothing.

    The width of any part is a * height + b. So the sizes at which all edges meet follow without trying.
    """
    best = None

    def measure(tree):
        if isinstance(tree, int):
            return shapes[tree], -shapes[tree] * words[tree]
        parts = [measure(part) for part in tree[1]]
        if tree[0]:
            return sum(a for a, _ in parts), sum(b for _, b in parts) + gap * (len(parts) - 1)
        a = 1 / sum(1 / a for a, _ in parts)
        return a, a * (sum(b / a_ for a_, b in parts) - gap * (len(parts) - 1))

    def place(tree, x, y, w, h, boxes):
        if isinstance(tree, int):
            boxes[tree] = (x, y, w, h - words[tree])
            return
        for part in tree[1]:
            a, b = measure(part)
            if tree[0]:
                place(part, x, y, a * h + b, h, boxes)
                x += a * h + b + gap
            else:
                place(part, x, y, w, (w - b) / a, boxes)
                y += (w - b) / a + gap

    for tree in _trees(len(shapes)):
        a, b = measure(tree)
        h = min(height, (width - b) / a)
        w = a * h + b
        boxes = [None] * len(shapes)
        place(tree, (width - w) / 2, (height - h) / 2, w, h, boxes)
        if min(min(box[2:]) for box in boxes) < min(SMALLEST, 0.2 * min(width, height)) and len(shapes) > 1 or min(min(box[2:]) for box in boxes) <= 1:
            continue
        areas = [box[2] * box[3] for box in boxes]
        bad = 1 - sum(areas) / (width * height) + 0.7 * (1 - min(areas) * len(areas) / sum(areas))
        if best is None or bad < best[0] - 1e-9:
            best = bad, boxes
    return best


def _page(photos, width, height, gap):
    """Like _arrange, with room under each photo for as many lines as its words need there."""
    lines = [1 if photo.caption else 0 for photo in photos]
    while True:
        words = [ABOVE + count * LINE if count else 0 for count in lines]
        found = _arrange([photo.shape for photo in photos], words, width, height, gap)
        if not found:
            return None
        needed = [max(had, _lines(photo.caption, box[2])) if had else 0 for had, photo, box in zip(lines, photos, found[1])]
        if needed == lines:
            return found[0], [(*box, high) for box, high in zip(found[1], words)]
        lines = needed
        if max(lines) > 40:
            return None


def _pages(photos, about, width, height, gap, heading):
    """Divide a chapter into pages so that they look best together: [(photos, boxes)]."""
    best = [(0.0, None, None)]
    for end in range(1, len(photos) + 1):
        options = []
        for start in range(max(0, end - min(MOST_ON_A_PAGE, 2 * about)), end):
            if best[start] is None:
                continue
            found = _page(photos[start:end], width, height - (heading if start == 0 else 0), gap)
            if found:
                # The weight of a page is its photos, so that pages with few of them are not a cheap way out.
                options.append((best[start][0] + (found[0] + 2 * ((end - start - about) / about) ** 2) * (end - start), start, found[1]))
        best.append(min(options, key=lambda option: option[0]) if options else None)
    if best[-1] is None:
        long = max(photos, key=lambda photo: len(photo.caption))
        raise ValueError(f"the words under {long.name} do not fit on a page with it. Use fewer words, a larger paper or a smaller margin" if long.caption
                         else "the photos do not fit on the page. Use a larger paper or a smaller margin")
    made, end = [], len(photos)
    while end:
        _, start, boxes = best[end]
        made.append((photos[start:end], boxes))
        end = start
    return made[::-1]


def write(path, captions, s, out_dir, undated, language):
    width, height = PAPERS[str(s.get("paper", "a4"))]
    if str(s.get("orientation", "landscape")) == "landscape":
        width, height = height, width
    margin, gap, dpi = float(s.get("margin", 12)), float(s.get("gap", 4)), int(s.get("dpi", 300))
    background = str(s.get("background", "#ffffff")).strip()
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", background):
        raise ValueError("background must be a colour such as #ffffff")
    red, green, blue = (int(background[n:n + 2], 16) for n in (1, 3, 5))
    ink = "luma(25)" if 0.299 * red + 0.587 * green + 0.114 * blue > 140 else "luma(240)"
    title, subtitle = str(s.get("title", "")).strip(), str(s.get("subtitle", "")).strip()
    order, numbers = str(s.get("order", "name")), bool(s.get("page_numbers", False))
    inner = (width - 2 * margin, height - 2 * margin)
    if not zipfile.is_zipfile(path):
        raise ValueError("the photos must be in a ZIP file")
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(dir=out_dir) as folder:
        chapters, left_out = _chapters(archive, order)
        photos = [photo for _, group in chapters for photo in group]
        _caption(captions, photos)
        # A picture called cover is for the cover only.
        front = next((photo for photo in photos if re.match(r"cover\.", os.path.basename(photo.name), re.I)), None) if title and len(photos) > 1 else None
        if front:
            chapters = [(name, [photo for photo in group if photo is not front]) for name, group in chapters]
            chapters = [(name, group) for name, group in chapters if group]
        pages, poor, number = [], [], 0

        def spoken(text, kind="", centered=False):
            """Words in their language, at the side where it is read from."""
            code, words = language(text), f"{kind}({_quoted(text)})"
            if not code:
                return words
            return f"{{ set text(lang: {_quoted(code)}); {words if centered else f'align(right, {words})'} }}"

        def picture(photo, x, y, w, h):
            nonlocal number
            number += 1
            if photo.size[0] / (w / 25.4) < POOR and photo.name not in poor:
                poor.append(photo.name)
            name = photo.save(archive, folder, number, w, dpi)
            alt = photo.caption or os.path.splitext(os.path.basename(photo.name))[0]
            return f"#place(top + left, dx: {x:.3f}mm, dy: {y:.3f}mm, image({_quoted(name)}, width: {w:.3f}mm, height: {h:.3f}mm, fit: \"stretch\", alt: {_quoted(alt)}))"

        if title:
            first = front or photos[0]
            most = inner[1] * 0.74
            w = min(inner[0], most * first.shape)
            h = w / first.shape
            size = min(34, inner[1] * 0.2)
            pages.append("\n".join([
                picture(first, (inner[0] - w) / 2, (most - h) / 2, w, h),
                f"#place(bottom + center, block(width: 100%, height: {inner[1] * 0.26:.2f}mm, align(center + horizon, layout(room => {{",
                f"  let body(size) = {{ text(size: size, weight: \"bold\", {spoken(title, centered=True)}); {f'parbreak(); text(size: size * 0.5, {spoken(subtitle, centered=True)})' if subtitle else ''} }}",
                f"  let size = {size:.2f}pt",
                "  while size > 8pt and (measure(width: room.width, body(size)).height > room.height or measure(body(size)).width > room.width * 2) { size = size * 0.9 }",
                "  if measure(width: room.width, body(size)).height > room.height { panic(\"does-not-fit cover\") }",
                "  body(size)", "}))))"]))
        count = 0
        for name, group in chapters:
            for turn, (shown, boxes) in enumerate(_pages(group, int(s.get("photos_per_page", 3)), *inner, gap, HEADING if name else 0)):
                down = HEADING if name and turn == 0 else 0
                parts = [f"#place(top + left, block(width: 100%, height: {HEADING - 4}mm, align(horizon, {spoken(name, 'heading')})))"] if down else []
                for photo, (x, y, w, h, high) in zip(shown, boxes):
                    parts.append(picture(photo, x, y + down, w, h))
                    if high:
                        parts.append(f"#place(top + left, dx: {x:.3f}mm, dy: {y + down + h + ABOVE:.3f}mm, words({_quoted(photo.name)}, {w:.3f}mm, {high - ABOVE:.3f}mm, {spoken(_breakable(photo.caption, w))}))")
                pages.append("\n".join(parts))
                count += 1
        footer = (f", footer: context {{ let n = counter(page).get().first() - {int(bool(title))}; if n > 0 {{ align(center + horizon, text(size: 8pt, str(n))) }} }}, footer-descent: 0pt"
                  if numbers else "")
        source = os.path.join(folder, "book.typ")
        with open(source, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join([undated, f"#set page(width: {width:g}mm, height: {height:g}mm, margin: {margin:g}mm, fill: rgb({_quoted(background)}){footer})",
                               f"#set document(title: {_quoted(title)})" if title else "",
                               f'#set text(size: {CAPTION}pt, fill: {ink})', "#set par(leading: 0.5em)",
                               "#show heading: set text(size: 20pt)", WORDS, "#pagebreak()\n".join(page + "\n" for page in pages)]))
        try:
            made = typst.compile(source)
        except typst.TypstError as exc:
            full = re.search(r"does-not-fit (.+?)\"?\s*$", str(exc).split("\n")[0])
            if not full:
                raise
            raise ValueError("the title does not fit on the cover. Use fewer words" if full[1] == "cover" else
                             f"the words under {full[1]} do not fit. Use fewer words, or fewer photos on a page") from None
    out = os.path.join(out_dir, "photo-book.pdf")
    with open(out, "wb") as f:
        f.write(made)
    props = {"pages": len(pages), "photos": len(photos), "chapters": sum(bool(name) for name, _ in chapters), "bytes": len(made)}
    warnings = []

    def some(names):
        return ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
    if left_out:
        warnings.append(f"Not in the book, because HEIC, AVIF and raw photos cannot be read: {some(left_out)}. Save them as JPEG first.")
    if poor:
        warnings.append(f"Too few pixels for a sharp print at this size: {some(poor)}.")
    undated_photos = [photo.name for photo in photos if not photo.taken] if order == "date" else []
    if undated_photos:
        warnings.append(f"Without a date, so they come last, by name: {some(undated_photos)}.")
    if warnings:
        props["warnings"] = warnings
    return {"document": {"path": out, "format": "pdf", "props": props}}
