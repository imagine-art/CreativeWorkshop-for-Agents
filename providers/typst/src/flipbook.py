"""Lay the frames of a film on sheets of paper, as leaves to cut out and staple."""
import os
import struct
import tempfile

import typst

from photo_calendar import PAPERS, _photos, _quoted

EDGE = 8            # millimetres that most printers leave white

# Words in bold, made smaller until they and the longest of them fit the leaf.
FITTED = """#let fitted(words, wide, high, size) = context {
  let longest = words.split().sorted(key: word => word.len()).last()
  let size = size
  while size > 2pt and (measure(block(width: wide, text(size: size, weight: "bold", words))).height > high or measure(text(size: size, weight: "bold", longest)).width > wide) { size *= 0.92 }
  text(size: size, weight: "bold", words)
}"""


def _shape(path):
    """Width and height of a JPEG or PNG picture, the way it is shown."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"\x89PNG":
        return struct.unpack(">II", data[16:24])
    turned, at = False, 2
    while data[:2] == b"\xff\xd8" and at + 9 < len(data):
        if data[at] != 0xFF:
            break
        kind = data[at + 1]
        if kind == 0xFF:                    # padding before a marker
            at += 1
            continue
        length = struct.unpack(">H", data[at + 2:at + 4])[0]
        if kind == 0xE1 and data[at + 4:at + 10] == b"Exif\0\0":
            turned = _turned(data[at + 10:at + 2 + length])
        if 0xC0 <= kind <= 0xCF and kind not in (0xC4, 0xC8, 0xCC):
            high, wide = struct.unpack(">HH", data[at + 5:at + 9])
            return (high, wide) if turned else (wide, high)
        at += 2 + length
    raise ValueError("a picture is damaged or not a JPEG or PNG. Extract the frames again as PNG")


def _turned(exif):
    """Whether a camera stored this picture lying on its side."""
    order = {b"II": "<", b"MM": ">"}.get(exif[:2])
    if order is None or len(exif) < 10:
        return False
    start = struct.unpack(order + "I", exif[4:8])[0]
    if start + 2 > len(exif):
        return False
    for n in range(struct.unpack(order + "H", exif[start:start + 2])[0]):
        entry = exif[start + 2 + 12 * n:start + 14 + 12 * n]
        if len(entry) == 12 and struct.unpack(order + "H", entry[:2])[0] == 0x0112:
            return struct.unpack(order + "H", entry[8:10])[0] in (5, 6, 7, 8)
    return False


def _chosen(names, most):
    """At most this many pictures at even distances, with the first and the last."""
    if len(names) <= most:
        return names
    return [names[round(n * (len(names) - 1) / (most - 1))] for n in range(most)]


def _placed(leaves, columns, rows, order):
    """The leaf for every place on every sheet; None where the paper stays empty."""
    places = columns * rows
    sheets = -(-leaves // places)
    if order == "rows":
        return [[n if n < leaves else None for n in range(sheet * places, (sheet + 1) * places)] for sheet in range(sheets)]
    # Leaf after leaf goes down through the sheets, so each pile is in order when the sheets are cut together.
    return [[n if n < leaves else None for n in range(sheet, places * sheets, sheets)] for sheet in range(sheets)]


def write(frames, s, out_dir, undated):
    width, binding = float(s.get("leaf_width", 95)), float(s.get("binding", 20))
    if binding > width - 20:
        raise ValueError("the strip leaves less than 20 mm for the picture. Make the leaf wider or the strip narrower")
    out = os.path.join(out_dir, "flipbook.pdf")
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        names = _photos(frames, folder)
        if len(names) < 2:
            raise ValueError("a flipbook needs at least two pictures")
        title = " ".join(str(s.get("title", "")).split())
        chosen = _chosen(names, int(s.get("most_leaves", 120)))
        wide, high = _shape(os.path.join(folder, chosen[0]))
        height = (width - binding) * high / wide
        paper = PAPERS[str(s.get("paper", "a4"))]
        # Turn the paper the way that holds more leaves.
        ways = [(int((w - 2 * EDGE + 1e-6) // width), int((h - 2 * EDGE + 1e-6) // height), w, h) for w, h in (paper, paper[::-1])]
        columns, rows, page_w, page_h = max(ways, key=lambda way: way[0] * way[1])
        if columns * rows == 0:
            raise ValueError(f"a leaf of {width:.0f} by {height:.0f} mm does not fit on this paper. Choose a smaller leaf_width or larger paper")
        leaves = ([None] if title else []) + chosen
        left, top = (page_w - columns * width) / 2, (page_h - rows * height) / 2
        parts = [undated, f"#set page(width: {page_w}mm, height: {page_h}mm, margin: 0mm)", "#set text(size: 7pt)", FITTED]

        def put(x, y, what):
            return f"#place(dx: {x:.3f}mm, dy: {y:.3f}mm, {what})"

        sheets = _placed(len(leaves), columns, rows, str(s.get("order", "stack")))
        for number, sheet in enumerate(sheets):
            if number:
                parts.append("#pagebreak()")
            for place, leaf in enumerate(sheet):
                if leaf is None:
                    continue
                x, y = left + place % columns * width, top + place // columns * height
                if leaves[leaf] is None:
                    parts.append(put(x + binding, y, f"box(width: {width - binding:.3f}mm, height: {height:.3f}mm, inset: 3mm, clip: true, "
                                                     f"align(center + horizon, fitted({_quoted(title)}, {width - binding - 6:.3f}mm, {height - 6:.3f}mm, {min(width - binding, height) * 0.4:.1f}pt)))"))
                else:
                    parts.append(put(x + binding, y, f"image({_quoted(leaves[leaf])}, width: {width - binding:.3f}mm, height: {height:.3f}mm, fit: \"cover\")"))
                if s.get("numbers", True):
                    parts.append(put(x + 2, y + height - 5, f"text(fill: luma(120), {_quoted(leaf + 1)})"))
            # Lines from edge to edge, so that a paper cutter can follow them.
            for n in range(columns + 1):
                parts.append(put(left + n * width, 0, f"line(length: {page_h}mm, angle: 90deg, stroke: 0.3pt + luma(170))"))
            for n in range(rows + 1):
                parts.append(put(0, top + n * height, f"line(length: {page_w}mm, stroke: 0.3pt + luma(170))"))
        source = os.path.join(folder, "flipbook.typ")
        with open(source, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(parts) + "\n")
        made = typst.compile(source)
    with open(out, "wb") as f:
        f.write(made)
    return {"document": {"path": out, "format": "pdf", "props": {
        "pages": len(sheets), "leaves": len(leaves), "pictures_given": len(names), "leaves_on_a_sheet": columns * rows,
        "leaf_mm": [round(width, 1), round(height, 1)], "bytes": len(made)}}}
