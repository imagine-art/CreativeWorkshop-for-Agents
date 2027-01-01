"""Turn a picture into a cross-stitch pattern: a grid of thread colours, a chart to read and a shopping list."""
import collections
import io
import math
import os

import fitz
from PIL import Image, ImageCms, ImageDraw, ImageOps

import deep_gray

# Signs that stay apart from each other at the size of a stitch.
SIGNS = "XO+SAZ=T#HV3ENL7K%U2CP4WJ&6RY<M5D>8G?9BQF@"
MM = 72 / 25.4
MARGIN = 14 * MM
CELL = 3.3 * MM             # one stitch on the chart, large enough to read
SHARED = 2                  # rows and columns repeated on the next page
SKEIN_MM = 8000 * 6         # an ordinary skein holds 8 m of six strands


def _light(color):
    return (0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]) / 255


def _around(row, column, wide, high):
    return [(r, c) for r in range(max(0, row - 1), min(high, row + 2)) for c in range(max(0, column - 1), min(wide, column + 2))
            if (r, c) != (row, column)]


def _merged(colors, counts):
    """For each colour the one to stitch instead: two threads this close look like one on the fabric."""
    kept, instead = [], {}
    for color in sorted(colors, key=lambda color: (-counts[color], color)):
        instead[color] = next((other for other in kept if math.dist(color, other) < 14), color)
        if instead[color] == color:
            kept.append(color)
    return instead


def _tidy(grid):
    """A stitch that touches none of its own colour, corners included, takes the most common colour around it."""
    high, wide = len(grid), len(grid[0])
    changed = 0
    for row in range(high):
        for column in range(wide):
            own = grid[row][column]
            near = [grid[r][c] for r, c in _around(row, column, wide, high)]
            if own is None or own in near:
                continue
            counts = collections.Counter(near)
            best, times = min(counts.items(), key=lambda item: (-item[1], item[0] is None, item[0] or 0))
            if times >= 4:          # an eye or a star stands among many colours or few, a speck in one
                grid[row][column] = best
                changed += 1
    return changed


def _drop_background(grid, pixels):
    """Empty the colour that covers most of the border, as far as it reaches in from the edges."""
    high, wide = len(grid), len(grid[0])
    border = [(r, c) for r in range(high) for c in range(wide) if r in (0, high - 1) or c in (0, wide - 1)]
    counts = collections.Counter(grid[r][c] for r, c in border if grid[r][c] is not None)
    if not counts:
        return
    main = pixels[counts.most_common(1)[0][0]]
    alike = {index for index, color in enumerate(pixels) if math.dist(color, main) <= 24}
    todo = [place for place in border if grid[place[0]][place[1]] in alike]
    while todo:
        row, column = todo.pop()
        if grid[row][column] not in alike:
            continue
        grid[row][column] = None
        todo += [(r, c) for r, c in ((row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1)) if 0 <= r < high and 0 <= c < wide]


def pattern(path, s):
    """The stitches as rows of colour numbers, None for bare fabric, and the colours from most to least used."""
    with Image.open(path) as source:
        # A phone photo (MPO) may hold a preview or a depth map as a second picture.
        if source.format != "MPO" and getattr(source, "n_frames", 1) > 1:
            raise ValueError("this file has several frames or pages. Save the one to stitch as its own picture")
        picture = ImageOps.exif_transpose(source)
    if picture.mode.startswith(("I", "F")):
        picture = deep_gray.eight_bit(picture)
    profile = picture.info.get("icc_profile")
    opacity = picture.convert("RGBA").getchannel("A") if picture.has_transparency_data else None
    if picture.mode not in ("L", "RGB", "CMYK"):
        picture = picture.convert("RGBA").convert("L" if picture.mode == "LA" else "RGB")       # a gray profile fits gray pixels only
    if profile:         # threads are bought by the colours that viewers show
        try:
            picture = ImageCms.profileToProfile(picture, io.BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB")
        except ImageCms.PyCMSError:
            pass        # a damaged profile: viewers show the colours as they are
    picture = picture.convert("RGBA")
    if opacity:
        picture.putalpha(opacity)
    wide = int(s.get("width_stitches", 80))
    high = round(wide * picture.height / picture.width)
    if not 1 <= high <= 600:
        raise ValueError(f"this picture would be {high} stitches high. Crop it, or use fewer stitches")
    if wide > picture.width or high > picture.height:
        picture = picture.resize((max(wide, picture.width), max(high, picture.height)), Image.Resampling.NEAREST)
    # Colours are averaged with their opacity, so what hides behind a see-through edge does not leak in.
    small = picture.convert("RGBa").resize((wide, high), Image.Resampling.BOX).convert("RGBA")
    solid = [alpha >= 128 for alpha in small.getchannel("A").get_flattened_data()]
    if not any(solid):
        raise ValueError("the whole picture is see-through, so there is nothing to stitch")
    colors = list(small.convert("RGB").get_flattened_data())
    seen = [color for color, there in zip(colors, solid) if there]
    strip = Image.new("RGB", (len(seen), 1))
    strip.putdata(seen)
    reduced = strip.quantize(int(s.get("colors", 16)), method=Image.Quantize.MEDIANCUT, kmeans=8, dither=Image.Dither.NONE)
    palette = reduced.getpalette()
    chosen = [tuple(palette[n:n + 3]) for n in range(0, len(palette), 3)]
    numbers = iter(reduced.get_flattened_data())
    flat = [next(numbers) if there else None for there in solid]
    counts = collections.Counter(chosen[number] for number in flat if number is not None)
    instead = _merged(counts, counts)
    first = {color: chosen.index(color) for color in instead.values()}
    flat = [None if number is None else first[instead[chosen[number]]] for number in flat]
    grid = [flat[row * wide:(row + 1) * wide] for row in range(high)]
    if s.get("leave_background", False):
        _drop_background(grid, chosen)
    moved = _tidy(grid) if s.get("tidy", True) else 0
    counts = collections.Counter(chosen[cell] for line in grid for cell in line if cell is not None)
    if not counts:
        raise ValueError("nothing is left without the background. Turn leave_background off")
    order = sorted(counts, key=lambda color: (-counts[color], color))
    place = {color: number for number, color in enumerate(order)}
    grid = [[None if cell is None else place[chosen[cell]] for cell in line] for line in grid]
    return grid, order, [counts[color] for color in order], moved


def skeins(stitches, count, strands):
    """Skeins to buy: two slanting threads in front and two short ones behind each stitch, and a fifth for the ends."""
    cell = 25.4 / count
    return max(1, math.ceil(stitches * cell * (2 * math.sqrt(2) + 2) * strands * 1.2 / SKEIN_MM))


def picture(grid, colors, longest=1600):
    """What the finished work looks like: a small cross for every stitch on light fabric."""
    size = max(4, min(16, longest // max(len(grid), len(grid[0]))))
    image = Image.new("RGB", (len(grid[0]) * size, len(grid) * size), "#f6f1e6")
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(grid):
        for column, cell in enumerate(line):
            if cell is None:
                continue
            x, y, end = column * size, row * size, size - 1
            color = colors[cell]
            shade = tuple(int(value * 0.82) for value in color)
            draw.rectangle((x, y, x + end, y + end), fill=shade)
            draw.line((x, y, x + end, y + end), fill=color, width=max(2, size // 3))
            draw.line((x, y + end, x + end, y), fill=color, width=max(2, size // 3))
    return image


def _spans(length, room):
    """First and last stitch for each page; pages share a few stitches so that the eye finds its way."""
    if length <= room:
        return [(0, length)]
    starts = range(0, length - SHARED, room - SHARED)
    return [(start, min(length, start + room)) for start in starts]


def _chart(doc, grid, colors, rows, columns, name, size, plain):
    page = doc.new_page(width=size[0], height=size[1])
    page.insert_text((MARGIN, MARGIN - 8), name, fontsize=9)
    left, top = MARGIN + 14, MARGIN + 14
    high, wide = len(grid), len(grid[0])
    fills, bold = page.new_shape(), fitz.Font("hebo")
    writers = {shade: fitz.TextWriter(page.rect) for shade in (0, 1)}
    letter = CELL * 0.78
    for row in range(*rows):
        # Neighbours of one colour become one rectangle, which keeps the file small.
        run = columns[0]
        for column in range(*columns):
            cell = grid[row][column]
            x, y = left + (column - columns[0]) * CELL, top + (row - rows[0]) * CELL
            if cell is not None:
                sign = SIGNS[cell]
                dark = plain or _light(colors[cell]) > 0.5
                at = (x + (CELL - bold.text_length(sign, letter)) / 2, y + CELL * 0.78)
                writers[0 if dark else 1].append(at, sign, font=bold, fontsize=letter)
            if column + 1 == columns[1] or grid[row][column + 1] != cell:
                if cell is not None and not plain:
                    fills.draw_rect(fitz.Rect(left + (run - columns[0]) * CELL, y, x + CELL, y + CELL))
                    fills.finish(color=None, fill=[value / 255 for value in colors[cell]])
                run = column + 1
    fills.commit()
    for shade, writer in writers.items():
        writer.write_text(page, color=(shade,) * 3)
    lines = page.new_shape()
    right, bottom = left + (columns[1] - columns[0]) * CELL, top + (rows[1] - rows[0]) * CELL
    for heavy in (False, True):
        for column in range(columns[0], columns[1] + 1):
            if (column % 10 == 0 or column in (0, wide)) == heavy:
                x = left + (column - columns[0]) * CELL
                lines.draw_line((x, top), (x, bottom))
        for row in range(rows[0], rows[1] + 1):
            if (row % 10 == 0 or row in (0, high)) == heavy:
                y = top + (row - rows[0]) * CELL
                lines.draw_line((left, y), (right, y))
        lines.finish(color=(0.1,) * 3 if heavy else (0.6,) * 3, width=0.9 if heavy else 0.25)
    # Stitching begins in the middle of the fabric, so small arrows show it on the edge.
    for middle, first, last, across in ((wide / 2, *columns, True), (high / 2, *rows, False)):
        if first <= middle <= last:
            at = (left if across else top) + (middle - first) * CELL
            tip = [(at, top - 1), (at - 3, top - 6), (at + 3, top - 6)] if across else [(left - 1, at), (left - 6, at - 3), (left - 6, at + 3)]
            lines.draw_polyline(tip + tip[:1])
            lines.finish(color=None, fill=(0.8, 0.1, 0.1))
    lines.commit()
    for column in range(-(-columns[0] // 10) * 10, columns[1] + 1, 10):
        if column:
            text = str(column)
            page.insert_text((left + (column - columns[0]) * CELL - fitz.get_text_length(text, fontsize=6) - 1, top - 7), text, fontsize=6)
    for row in range(-(-rows[0] // 10) * 10, rows[1] + 1, 10):
        if row:
            text = str(row)
            page.insert_text((left - 8 - fitz.get_text_length(text, fontsize=6), top + (row - rows[0]) * CELL - 1), text, fontsize=6)


def write(path, s, out_dir):
    grid, colors, counts, moved = pattern(path, s)
    high, wide = len(grid), len(grid[0])
    count, strands = int(s.get("fabric_count", 14)), int(s.get("strands", 2))
    size = fitz.paper_size("letter" if s.get("paper", "a4") == "letter" else "a4")
    finished = [round(length * 2.54 / count, 1) for length in (wide, high)]
    look = os.path.join(out_dir, "stitched.png")
    image = picture(grid, colors)
    image.save(look)
    needed = [skeins(number, count, strands) for number in counts]
    room = (int((size[0] - 2 * MARGIN - 14) // CELL), int((size[1] - 2 * MARGIN - 14) // CELL))
    down, across = _spans(high, room[1]), _spans(wide, room[0])
    out = os.path.join(out_dir, "pattern.pdf")
    with fitz.open() as doc:
        page = doc.new_page(width=size[0], height=size[1])
        page.insert_text((MARGIN, MARGIN + 8), "Cross-stitch pattern", fontsize=18, fontname="hebo")
        facts = [f"{wide} x {high} stitches, {sum(counts)} in total, {len(colors)} colours",
                 f"{finished[0]} x {finished[1]} cm on {count} count fabric",
                 f"Cut the fabric at least {finished[0] + 15:.0f} x {finished[1] + 15:.0f} cm, for a border of 7.5 cm",
                 f"{strands} strand{'s' if strands > 1 else ''} in the needle. Red arrows on the chart mark the middle.",
                 f"The chart has {len(down) * len(across)} page{'s' if len(down) * len(across) > 1 else ''}."
                 + (f" Pages share {SHARED} stitches; do not stitch them twice." if len(down) * len(across) > 1 else "")]
        for number, line in enumerate(facts):
            page.insert_text((MARGIN, MARGIN + 28 + 13 * number), line, fontsize=9.5)
        scale = min((size[0] - 2 * MARGIN) / image.width, (size[1] - 2 * MARGIN - 100) / image.height)
        page.insert_image(fitz.Rect(MARGIN, MARGIN + 100, MARGIN + image.width * scale, MARGIN + 100 + image.height * scale), filename=look)
        line_high, table_top = 17, MARGIN + 44
        fit = int((size[1] - MARGIN - table_top) // line_high)
        for number, color in enumerate(colors):
            if number % fit == 0:
                page = doc.new_page(width=size[0], height=size[1])
                page.insert_text((MARGIN, MARGIN + 8), "Thread list", fontsize=14, fontname="hebo")
                for x, text in ((0, "Sign"), (40, "Colour"), (150, "Stitches"), (220, "Skeins of 8 m")):
                    page.insert_text((MARGIN + x, MARGIN + 34), text, fontsize=9, fontname="hebo")
            y = table_top + number % fit * line_high
            page.draw_rect(fitz.Rect(MARGIN, y, MARGIN + 14, y + 14), color=(0.4,) * 3, width=0.4)
            page.insert_text((MARGIN + 7 - fitz.get_text_length(SIGNS[number], "hebo", 10) / 2, y + 10.5), SIGNS[number], fontsize=10, fontname="hebo")
            page.draw_rect(fitz.Rect(MARGIN + 40, y, MARGIN + 76, y + 14), color=(0.4,) * 3, fill=[value / 255 for value in color], width=0.4)
            for x, text in ((82, "#%02x%02x%02x" % color), (150, str(counts[number])), (220, str(needed[number]))):
                page.insert_text((MARGIN + x, y + 10.5), text, fontsize=9)
        for r, rows in enumerate(down):
            for c, columns in enumerate(across):
                name = f"Chart {r * len(across) + c + 1} of {len(down) * len(across)}: columns {columns[0] + 1} to {columns[1]}, rows {rows[0] + 1} to {rows[1]}"
                _chart(doc, grid, colors, rows, columns, name, size, s.get("chart", "color") == "black-and-white")
        doc.save(out, garbage=3, deflate=True, no_new_id=True)
        pages = len(doc)
    return {"document": {"path": out, "format": "pdf", "props": {
                "format": "pdf", "pages": pages, "stitches": [wide, high], "stitches_total": sum(counts), "colors": len(colors),
                "finished_cm": finished, "skeins": sum(needed), "tidied": moved, "bytes": os.path.getsize(out)}},
            "preview": {"path": look, "format": "png", "props": {"width": image.width, "height": image.height, "format": "png"}}}
