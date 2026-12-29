"""Repeat one photo on a sheet of photo paper in its exact size, ready to print and cut."""
import math

from PIL import Image, ImageDraw, ImageOps

INCH = 25.4
SIZES = {"35x45": (35, 45), "2x2in": (50.8, 50.8), "33x48": (33, 48), "50x70": (50, 70), "wallet": (63.5, 88.9)}
PAPERS = {"10x15cm": (100, 150), "4x6in": (101.6, 152.4), "13x18cm": (130, 180), "5x7in": (127, 177.8),
          "a4": (210, 297), "letter": (215.9, 279.4)}
MARK, OFF = 3.0, 0.7        # length of a cut mark and its distance from the photo, in millimetres


def _fits(space, size, gap):
    return int((space + gap + 1e-6) // (size + gap))


def _layout(paper, photo, gap, margin):
    """(paper, columns, rows) with the paper upright or lying, whichever holds more photos."""
    ways = []
    for width, height in (paper, paper[::-1]):
        columns, rows = (_fits(space - 2 * margin, size, gap) for space, size in zip((width, height), photo))
        ways.append((max(columns, 0) * max(rows, 0), (width, height), columns, rows))
    return max(ways, key=lambda way: way[0])


def print_sheet(image, s):
    width, height = float(s.get("width", 0)), float(s.get("height", 0))
    if bool(width) != bool(height):
        raise ValueError("give both width and height for your own size, or neither of them")
    name = str(s.get("size", "35x45"))
    photo = (width, height) if width else SIZES[name]
    paper, dpi = PAPERS[str(s.get("paper", "10x15cm"))], int(s.get("dpi", 300))
    gap, margin, marks = float(s.get("gap", 3)), float(s.get("margin", 4)), bool(s.get("cut_marks", True))
    if marks:
        margin = max(margin, MARK + OFF)
    most, paper, columns, rows = _layout(paper, photo, gap, margin)
    if not most:
        raise ValueError(f"a photo of {photo[0]:g} x {photo[1]:g} mm does not fit on this paper with a margin of "
                         f"{margin:g} mm. Choose larger paper or a smaller margin")
    copies = int(s.get("copies", 0)) or most
    if copies > most:
        raise ValueError(f"{copies} photos do not fit: this paper holds {most} of them. Choose larger paper or a smaller gap")
    columns = min(columns, copies)
    rows = math.ceil(copies / columns)

    def px(mm):
        return round(mm / INCH * dpi)

    size = (px(photo[0]), px(photo[1]))
    if min(size) < 2:
        raise ValueError("the photo would be smaller than two pixels. Give the size in millimetres")
    if copies > 500:
        raise ValueError("more than 500 photos would fit. Choose a larger photo or set copies to 500 or fewer")
    focus = {"top": 0.0, "center": 0.5, "bottom": 1.0}[str(s.get("keep", "center"))]
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", image.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    image = image.convert("RGB")
    share = max(size[0] / image.width, size[1] / image.height)
    print_ = ImageOps.fit(image, size, Image.Resampling.LANCZOS, centering=(0.5, focus))
    sheet = Image.new("RGB", (px(paper[0]), px(paper[1])), "white")
    draw = ImageDraw.Draw(sheet)
    # The whole block stands in the middle, where every printer can print.
    left = (paper[0] - columns * photo[0] - (columns - 1) * gap) / 2
    top = (paper[1] - rows * photo[1] - (rows - 1) * gap) / 2
    places = [(left + n % columns * (photo[0] + gap), top + n // columns * (photo[1] + gap)) for n in range(copies)]
    corners = [(px(x), px(y)) for x, y in places]
    if marks:           # outside the block only, in line with every edge, so a ruler reaches across the sheet
        ends = [min(x for x, _ in corners), min(y for _, y in corners),
                max(x for x, _ in corners) + size[0], max(y for _, y in corners) + size[1]]
        line, off, long = max(1, px(0.1)), px(OFF), px(MARK)
        for x in sorted({edge for x, _ in corners for edge in (x, x + size[0] - 1)}):
            draw.line((x, ends[1] - off - long, x, ends[1] - off), "black", line)
            draw.line((x, ends[3] + off, x, ends[3] + off + long), "black", line)
        for y in sorted({edge for _, y in corners for edge in (y, y + size[1] - 1)}):
            draw.line((ends[0] - off - long, y, ends[0] - off, y), "black", line)
            draw.line((ends[2] + off, y, ends[2] + off + long, y), "black", line)
    for corner in corners:
        sheet.paste(print_, corner)
    return sheet, dpi, {"copies": copies, "columns": columns, "rows": rows, "paper_mm": list(paper), "photo_mm": list(photo),
                        "photo_detail_dpi": round(dpi / share)}
