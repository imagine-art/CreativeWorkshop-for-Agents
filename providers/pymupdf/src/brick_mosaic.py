"""Turn a picture into a mosaic of toy building bricks: a plan for every base plate and a list of the pieces."""
import collections
import csv
import os
import re

import fitz
from PIL import Image, ImageDraw, ImageOps

PLATE = 16                  # studs along one side of a base plate
STUD_CM = 0.8
MM = 72 / 25.4
MARGIN = 14 * MM
SHAPES = [(2, 4), (2, 3), (2, 2), (1, 4), (1, 3), (1, 2), (1, 1)]
# Names that shops use, with screen colours close to the plastic. The first four are the grays, the first twelve the basic ones.
COLORS = [
    ("White", "#f4f4f4"), ("Black", "#05131d"), ("Light bluish gray", "#a0a5a9"), ("Dark bluish gray", "#6c6e68"),
    ("Red", "#c91a09"), ("Blue", "#0055bf"), ("Yellow", "#f2cd37"), ("Green", "#237841"), ("Orange", "#fe8a18"),
    ("Tan", "#e4cd9e"), ("Reddish brown", "#582a12"), ("Medium blue", "#5a93db"),
    ("Dark tan", "#958a73"), ("Dark brown", "#352100"), ("Dark red", "#720e0f"), ("Dark blue", "#0a3463"),
    ("Dark green", "#184632"), ("Bright green", "#4b9f4a"), ("Lime", "#bbe90b"), ("Sand green", "#a0bcac"),
    ("Sand blue", "#6074a1"), ("Bright light blue", "#9fc3e9"), ("Dark azure", "#078bc9"), ("Medium azure", "#36aebf"),
    ("Dark purple", "#3f3691"), ("Magenta", "#923978"), ("Bright pink", "#e4adc8"), ("Dark orange", "#a95500"),
    ("Medium nougat", "#aa7d55"), ("Nougat", "#d09168"), ("Light nougat", "#f6d7b3"),
    ("Bright light orange", "#f8bb3d"), ("Bright light yellow", "#fff03a")]
PALETTES = {"full": len(COLORS), "basic": 12, "grays": 4}
RGB = [tuple(int(value[n:n + 2], 16) for n in (1, 3, 5)) for _, value in COLORS]


def _lab(color):
    """CIE Lab, where equal distances look about equally different."""
    light = [value / 255 for value in color]
    light = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in light]
    r, g, b = light
    xyz = ((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505, 0.2126 * r + 0.7152 * g + 0.0722 * b, (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089)
    x, y, z = (value ** (1 / 3) if value > 0.008856 else 7.787 * value + 16 / 116 for value in xyz)
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


LAB = [_lab(color) for color in RGB]


def _nearest(color, allowed):
    lab = _lab(color)
    return min(allowed, key=lambda n: (sum((a - b) ** 2 for a, b in zip(lab, LAB[n])), n))


def _opened(path, background):
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", background):
        raise ValueError(f"background {background!r} is not a hex colour such as #ffffff")
    # Opening a stream avoids memory mapping raw TIFF pixels before their orientation is applied.
    with open(path, "rb") as stream, Image.open(stream) as source:
        # A phone photo (MPO) may hold a preview or a depth map as a second picture.
        if source.format != "MPO" and getattr(source, "n_frames", 1) > 1:
            raise ValueError("this file has several frames or pages. Save the one to build as its own picture")
        # RGB16 is reduced on load. A nearby opaque colour could become part of the background.
        if (source.format == "PNG" and source.mode == "RGB" and "transparency" in source.info
                and any(tile.args == "RGB;16B" for tile in source.tile)):
            raise ValueError("a 16-bit RGB transparency key can hide other colours. Export the original as RGBA first")
        picture = ImageOps.exif_transpose(source)
    if picture.mode.startswith("I;16"):         # convert() would clip 16-bit grays to white
        picture = picture.convert("I").point(lambda value: (value + 128) / 257).convert("L")
    elif picture.mode in ("I", "F"):
        raise ValueError("its pixels are measurements, not a picture. Save it as an ordinary PNG first")
    picture = picture.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", picture.size, background), picture).convert("RGB")


def _matched(pixels, wide, allowed, dither):
    """The colour number for every stud."""
    known = {}

    def nearest(color):
        if color not in known:
            known[color] = _nearest(color, allowed)
        return known[color]

    if not dither:
        return [nearest(color) for color in pixels]
    left, chosen, high = [list(color) for color in pixels], [], len(pixels) // wide
    for at in range(len(left)):
        color = tuple(min(255, max(0, round(value))) for value in left[at])
        number = nearest(color)
        chosen.append(number)
        row, column = divmod(at, wide)
        for down, right, part in ((0, 1, 7), (1, -1, 3), (1, 0, 5), (1, 1, 1)):     # Floyd-Steinberg
            if row + down < high and 0 <= column + right < wide:
                other = left[at + down * wide + right]
                for channel in range(3):
                    other[channel] += (color[channel] - RGB[number][channel]) * part / 16
    return chosen


def studs(path, s):
    """Rows of colour numbers, one for each stud, in whole base plates."""
    picture = _opened(path, str(s.get("background", "#ffffff")))
    across = int(s.get("plates_across", 3))
    down = max(1, round(across * picture.height / picture.width))
    if down > 24:
        raise ValueError(f"this picture would be {down} base plates high. Crop it, or use fewer plates_across")
    size = (across * PLATE, down * PLATE)
    # Studs are averages of the area they cover, so a small picture is enlarged without smoothing first.
    if picture.width < size[0] or picture.height < size[1]:
        factor = max(-(-size[0] // picture.width), -(-size[1] // picture.height))
        picture = picture.resize((picture.width * factor, picture.height * factor), Image.Resampling.NEAREST)
    pixels = list(ImageOps.fit(picture, size, Image.Resampling.BOX).get_flattened_data())
    allowed = list(range(PALETTES[str(s.get("palette", "full"))]))
    most, dither = int(s.get("most_colors", 16)), bool(s.get("dither", False))
    # Leave out the colour that is missed least, until few enough are left.
    # A colour used in a mixture need not be any pixel's closest match.
    flat = _matched(pixels, size[0], allowed, dither)
    counts = collections.Counter(flat)
    used = sorted(counts)
    while len(used) > most:
        def loss(number):
            return counts[number] * min(sum((a - b) ** 2 for a, b in zip(LAB[number], LAB[other])) for other in used if other != number)
        gone = min(used, key=lambda number: (loss(number), number))
        used.remove(gone)
        counts[_nearest(RGB[gone], used)] += counts.pop(gone, 0)
    if len(set(flat)) > most:
        flat = _matched(pixels, size[0], used, dither)
    return [flat[row * size[0]:(row + 1) * size[0]] for row in range(size[1])]


def pieces(grid, single):
    """(row, column, high, wide, colour) for every piece. No piece crosses from one base plate to the next."""
    high, wide = len(grid), len(grid[0])
    free = [[True] * wide for _ in range(high)]
    found = []
    ways = [(1, 1)] if single else list(dict.fromkeys(way for a, b in SHAPES for way in ((a, b), (b, a))))
    for tall, broad in ways:
        for row in range(high - tall + 1):
            for column in range(wide - broad + 1):
                if row % PLATE + tall > PLATE or column % PLATE + broad > PLATE:
                    continue
                cells = [(r, c) for r in range(row, row + tall) for c in range(column, column + broad)]
                color = grid[row][column]
                if all(free[r][c] and grid[r][c] == color for r, c in cells):
                    for r, c in cells:
                        free[r][c] = False
                    found.append((row, column, tall, broad, color))
    return sorted(found)


def look(grid, placed, longest=1920):
    """The finished mosaic, with a shine on every stud."""
    size = max(8, min(24, longest // max(len(grid), len(grid[0]))))
    image = Image.new("RGB", (len(grid[0]) * size, len(grid) * size))
    draw = ImageDraw.Draw(image)

    def shade(color, by):
        return tuple(round(value * by) if by <= 1 else round(255 - (255 - value) * (2 - by)) for value in color)

    for row, column, tall, broad, number in placed:
        color = RGB[number]
        box = (column * size, row * size, (column + broad) * size - 1, (row + tall) * size - 1)
        draw.rectangle(box, fill=color, outline=shade(color, 0.75))
        rim = size * 0.2
        for r in range(row, row + tall):
            for c in range(column, column + broad):
                x, y = c * size, r * size
                draw.ellipse((x + rim + 1, y + rim + 1, x + size - rim + 1, y + size - rim + 1), fill=shade(color, 0.7))
                draw.ellipse((x + rim, y + rim, x + size - rim - 1, y + size - rim - 1), fill=shade(color, 1.18))
                draw.ellipse((x + rim + 1, y + rim + 1, x + size - rim - 1, y + size - rim - 1), fill=color)
    return image


def _ink(number):
    return (0, 0, 0) if LAB[number][0] > 55 else (1, 1, 1)


def _fill(number):
    return [value / 255 for value in RGB[number]]


def _centered(page, x, y, text, size, color=(0, 0, 0)):
    page.insert_text((x - fitz.get_text_length(text, "hebo", size) / 2, y + size * 0.36), text, fontsize=size, fontname="hebo", color=color)


def _plate_page(page, placed, order, at, plates):
    """One base plate, large enough to put the pieces on the paper."""
    number = at[0] * plates[1] + at[1] + 1
    page.insert_text((MARGIN, MARGIN + 6), f"Base plate {number}", fontsize=16, fontname="hebo")
    page.insert_text((MARGIN, MARGIN + 21), f"row {at[0] + 1}, number {at[1] + 1} from the left", fontsize=9)
    small = min(9.0, 90 / plates[1], 36 / plates[0])           # where this plate goes in the whole
    x0 = page.rect.width - MARGIN - plates[1] * small
    for r in range(plates[0]):
        for c in range(plates[1]):
            here = (r, c) == at
            page.draw_rect(fitz.Rect(x0 + c * small, MARGIN - 8 + r * small, x0 + (c + 1) * small, MARGIN - 8 + (r + 1) * small),
                           color=(0.5,) * 3, fill=(0.85, 0.1, 0.1) if here else None, width=0.4)
    cell = (page.rect.width - 2 * MARGIN) / PLATE
    top = MARGIN + 36
    shape = page.new_shape()
    for row, column, tall, broad, color in placed:
        x, y = MARGIN + column % PLATE * cell, top + row % PLATE * cell
        shape.draw_rect(fitz.Rect(x, y, x + broad * cell, y + tall * cell))
        shape.finish(color=(0.45,) * 3, fill=_fill(color), width=0.8)
    shape.commit()
    for row, column, tall, broad, color in placed:
        _centered(page, MARGIN + (column % PLATE + broad / 2) * cell, top + (row % PLATE + tall / 2) * cell, str(order[color]), 9, _ink(color))
    counts = collections.Counter((order[color], color, *sorted((tall, broad))) for _, _, tall, broad, color in placed)
    y, x = top + PLATE * cell + 18, MARGIN
    page.insert_text((x, y), "Pieces for this plate", fontsize=9, fontname="hebo")
    lines = collections.defaultdict(list)
    for (place, color, a, b), count in sorted(counts.items()):
        lines[place, color].append(f"{count} of {a}x{b}")
    rows = int((page.rect.height - MARGIN - y) // 11)
    columns = -(-len(lines) // rows)
    broad = (page.rect.width - 2 * MARGIN) / columns
    size = 8 if columns < 3 else 5.5
    for n, ((place, color), parts) in enumerate(lines.items()):
        left, base = x + n // rows * broad, y + 12 + n % rows * 11
        page.draw_rect(fitz.Rect(left, base - 7, left + 14, base + 2), color=(0.45,) * 3, fill=_fill(color), width=0.4)
        _centered(page, left + 7, base - 2.6, str(place), 6.5, _ink(color))
        page.insert_text((left + 18, base), ", ".join(parts), fontsize=size)


def write(path, s, out_dir):
    grid = studs(path, s)
    placed = pieces(grid, s.get("sizes", "mixed") == "single")
    high, wide = len(grid), len(grid[0])
    plates = (high // PLATE, wide // PLATE)
    covered = collections.Counter(cell for line in grid for cell in line)
    order = {color: n + 1 for n, color in enumerate(sorted(covered, key=lambda color: (-covered[color], color)))}
    needed = collections.Counter((color, *sorted((tall, broad))) for _, _, tall, broad, color in placed)
    shapes = [shape for shape in SHAPES if any(key[1:] == shape for key in needed)]
    centimetres = [round(length * STUD_CM, 1) for length in (wide, high)]

    preview, table, out = (os.path.join(out_dir, name) for name in ("mosaic.png", "pieces.csv", "plan.pdf"))
    image = look(grid, placed)
    image.save(preview)
    with open(table, "w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["number", "color", "hex", "piece", "count"])
        for color in order:
            for shape in shapes:
                if needed[color, *shape]:
                    rows.writerow([order[color], COLORS[color][0], COLORS[color][1], f"{shape[0]}x{shape[1]}", needed[color, *shape]])

    size = fitz.paper_size("letter" if s.get("paper", "a4") == "letter" else "a4")
    with fitz.open() as doc:
        page = doc.new_page(width=size[0], height=size[1])
        page.insert_text((MARGIN, MARGIN + 8), "Brick mosaic", fontsize=20, fontname="hebo")
        for n, line in enumerate((
                f"{wide} x {high} studs, {centimetres[0]} x {centimetres[1]} cm",
                f"{plates[0] * plates[1]} base plates with {PLATE} x {PLATE} studs, {plates[1]} across and {plates[0]} down",
                f"{len(placed)} pieces in {len(order)} colours",
                "Put the pieces on each base plate as its page shows, then join the plates in the order of their numbers.")):
            page.insert_text((MARGIN, MARGIN + 27 + 13 * n), line, fontsize=9.5)
        top = MARGIN + 78
        scale = min((size[0] - 2 * MARGIN) / image.width, (size[1] - MARGIN - top) / image.height)
        page.insert_image(fitz.Rect(MARGIN, top, MARGIN + image.width * scale, top + image.height * scale), filename=preview)

        page = doc.new_page(width=size[0], height=size[1])
        page.insert_text((MARGIN, MARGIN + 8), "Pieces to buy", fontsize=16, fontname="hebo")
        page.insert_text((MARGIN, MARGIN + 22), "Flat plates or tiles, by colour and size in studs. Colours on paper and screen differ a little from the plastic.", fontsize=8.5)
        across = [MARGIN + 178 + n * 40 for n in range(len(shapes) + 1)]
        head = MARGIN + 44
        page.insert_text((MARGIN + 24, head), "Colour", fontsize=9, fontname="hebo")
        for x, text in zip(across, [f"{a}x{b}" for a, b in shapes] + ["All"]):
            page.insert_text((x, head), text, fontsize=9, fontname="hebo")
        for n, color in enumerate([*order, None]):
            y = head + 18 + n * 18
            counts = [sum(count for key, count in needed.items() if key[1:] == shape and color in (None, key[0])) for shape in shapes]
            if color is not None:
                page.draw_rect(fitz.Rect(MARGIN, y - 10, MARGIN + 18, y + 4), color=(0.45,) * 3, fill=_fill(color), width=0.4)
                _centered(page, MARGIN + 9, y - 3, str(order[color]), 8, _ink(color))
            font = "helv" if color is not None else "hebo"
            page.insert_text((MARGIN + 24, y), COLORS[color][0] if color is not None else "All colours", fontsize=9, fontname=font)
            for x, count in zip(across, [*counts, sum(counts)]):
                if count:
                    page.insert_text((x, y), str(count), fontsize=9, fontname=font)
        by_plate = collections.defaultdict(list)
        for piece in placed:
            by_plate[piece[0] // PLATE, piece[1] // PLATE].append(piece)
        for at, there in sorted(by_plate.items()):
            _plate_page(doc.new_page(width=size[0], height=size[1]), there, order, at, plates)
        doc.save(out, garbage=3, deflate=True, no_new_id=True)
        pages = len(doc)
    return {"document": {"path": out, "format": "pdf", "props": {
                "format": "pdf", "pages": pages, "studs": [wide, high], "size_cm": centimetres, "base_plates": plates[0] * plates[1],
                "pieces": len(placed), "colors": len(order), "bytes": os.path.getsize(out)}},
            "preview": {"path": preview, "format": "png", "props": {"width": image.width, "height": image.height, "format": "png"}},
            "pieces": {"path": table, "format": "csv", "props": {"format": "csv", "rows": sum(1 for count in needed.values() if count)}}}
