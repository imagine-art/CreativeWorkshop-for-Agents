"""Print a list onto sheets of sticky labels, such as addresses, names or price tags, each one in its place."""
import csv
import io
import json
import os
import re
import shutil
import unicodedata
import zlib

import typst

MOST = 20_000
SMALLEST = 5        # points: the smallest size that is still read on a label
INCH = 25.4
A4, LETTER = (210, 297), (215.9, 279.4)
PAPERS = {"a4": A4, "letter": LETTER}
# Paper, columns, rows, the width and height of a label, and the step from one label to the next, in millimetres.
# The labels sit in the middle of the paper, as on the sheets sold with these sizes (the numbers are Avery's).
SHEETS = {
    "a4-21": (A4, 3, 7, 63.5, 38.1, 66.04, 38.1),                                   # L7160
    "a4-14": (A4, 2, 7, 99.1, 38.1, 101.6, 38.1),                                   # L7163
    "a4-16": (A4, 2, 8, 99.1, 33.9, 101.6, 33.9),                                   # L7162
    "a4-18": (A4, 3, 6, 63.5, 46.6, 66.04, 46.6),                                   # L7161
    "a4-24": (A4, 3, 8, 63.5, 33.9, 66.04, 33.9),                                   # L7159
    "a4-8": (A4, 2, 4, 99.1, 67.7, 101.6, 67.7),                                    # L7165
    "a4-4": (A4, 2, 2, 99.1, 139, 101.6, 139),                                      # L7169
    "a4-65": (A4, 5, 13, 38.1, 21.2, 40.64, 21.2),                                  # L7651
    "letter-30": (LETTER, 3, 10, 2.625 * INCH, INCH, 2.75 * INCH, INCH),            # 5160
    "letter-20": (LETTER, 2, 10, 4 * INCH, INCH, 4.1875 * INCH, INCH),              # 5161
    "letter-14": (LETTER, 2, 7, 4 * INCH, 4 / 3 * INCH, 4.1875 * INCH, 4 / 3 * INCH),      # 5162
    "letter-10": (LETTER, 2, 5, 4 * INCH, 2 * INCH, 4.1875 * INCH, 2 * INCH),       # 5163
    "letter-6": (LETTER, 2, 3, 4 * INCH, 10 / 3 * INCH, 4.1875 * INCH, 10 / 3 * INCH),     # 5164
    "letter-80": (LETTER, 4, 20, 1.75 * INCH, INCH / 2, 2.0625 * INCH, INCH / 2),   # 5167
    "letter-4": (LETTER, 2, 2, 3.5 * INCH, 5 * INCH, 4 * INCH, 5 * INCH),           # 5168
    "letter-8": (LETTER, 2, 4, 3.375 * INCH, 7 / 3 * INCH, 3.75 * INCH, 2.5 * INCH),       # 5395 name badges
}

# After the main font, fonts that join and shape Arabic, Urdu, Devanagari and Chinese writing well, on Windows,
# macOS and Linux. Typst takes the first one that is installed and has a letter; its own last choice may not join them.
WRITINGS = ["Noto Naskh Arabic", "Geeza Pro", "Segoe UI", "Arial", "FreeSerif", "Noto Sans Devanagari", "Nirmala UI",
            "Kohinoor Devanagari", "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", "WenQuanYi Zen Hei"]
# The words of every label arrive as data, never as markup, so a name such as "#1 @shop" is printed as it is.
SOURCE = r"""
#let data = json("labels.json")
#set text(font: data.fonts, top-edge: "ascender", bottom-edge: "descender")
#set par(leading: 0.3em)
// The largest size up to the one asked for at which every line fits on one line of the label.
#let fit(body, width, height, biggest, smallest, row) = context {
  let fits(size) = {
    let seen = measure(text(size: size * 1pt, body))
    seen.width <= width and seen.height <= height
  }
  let size = biggest
  if not fits(size) {
    if not fits(smallest) { panic("does-not-fit " + str(row)) }
    let (low, high) = (smallest, biggest)
    while high - low > 0.05 {
      let middle = (low + high) / 2
      if fits(middle) { low = middle } else { high = middle }
    }
    size = low
  }
  text(size: size * 1pt, body)
}
#let (width, height, pad) = (data.width * 1mm, data.height * 1mm, data.padding * 1mm)
#for sheet in data.sheets {
  page(width: data.paper.at(0) * 1mm, height: data.paper.at(1) * 1mm, margin: 0mm, {
    for label in sheet {
      let body = label.lines.map(line => [#line]).join(linebreak())
      let shown = fit(body, width - 2 * pad, height - 2 * pad, data.size, data.smallest, label.row)
      if label.lang != "" { shown = text(lang: label.lang, shown) }
      place(top + left, dx: label.x * 1mm, dy: label.y * 1mm,
        block(width: width, height: height, inset: pad, stroke: if data.outlines { 0.25pt + luma(140) } else { none },
          align((if data.center { center } else { start }) + horizon, shown)))
    }
  })
}
"""
# Every letter on its own, one point further to the right than the one before, to see which a font has.
PROBE = """#set page(width: %dpt, height: 40pt, margin: 0pt)
#set text(font: json("fonts.json"))
#for (n, letter) in json("letters.json").enumerate() { place(top + left, dx: n * 1pt, letter) }
"""


def _rows(text, headings):
    """The headings and the numbered rows of a list. A cell can hold several lines, as spreadsheets save an address."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    first = next((line for line in text.split("\n") if line.strip()), None)
    if first is None:
        raise ValueError("the list is empty")
    reader = csv.reader(io.StringIO(text), delimiter=max(",;\t", key=first.count), strict=True)
    try:
        # numbered as a spreadsheet numbers its rows, with the headings in row 1
        found = [(number, row) for number, row in enumerate(([cell.strip() for cell in row] for row in reader), 1)
                 if any(row)]
    except csv.Error as exc:
        raise ValueError(f"the list cannot be read near line {reader.line_num}: {exc}") from None
    if not found:
        raise ValueError("the list is empty")
    if headings:
        head = found.pop(0)[1]
        if not all(head) or len({name.lower() for name in head}) < len(head):
            raise ValueError("every column needs a heading of its own in the first row; "
                             "for a list without headings, set headings to false")
    else:
        head = [str(n) for n in range(1, max(len(row) for _, row in found) + 1)]
    if not found:
        raise ValueError("the list has headings but no rows")
    rows = []
    for number, cells in found:
        if any(cells[len(head):]):
            raise ValueError(f"row {number} has {len(cells)} cells, but there are {len(head)} headings")
        rows.append((number, dict(zip(head, cells + [""] * len(head)))))
    return rows


def _lines(template, row, number):
    """The lines of a label. A line whose columns are all empty, such as a missing company, is left out."""
    if not template:
        texts = [cell for cell in row.values() if cell]
    else:
        def value(match):
            key = match[1].strip()
            found = next((cell for name, cell in row.items() if name.lower() == key.lower()), None)
            if found is None and key.lower() == "row":
                return str(number)
            if found is None:
                raise ValueError(f"there is no column named {key}. The list has: {', '.join(row)}")
            return found
        texts = [re.sub(r"\{([^{}]+)\}", value, template.replace("\\n", "\n"))]
    return [line.strip() for text in texts for line in text.split("\n") if line.strip()]


def _right_to_left(lines, language):
    """The language of a label written mostly from right to left, and its lines. A line in other writing, such as a
    postcode, is kept in its own order so that the digits are not turned around."""
    code = language(" ".join(lines))
    if code:
        lines = [line if any(unicodedata.bidirectional(char) in ("R", "AL") for char in line) else f"\u2066{line}\u2069"
                 for line in lines]
    return code, lines


def _sheet(s):
    name = s.get("sheet", "a4-21")
    if name == "custom":
        paper, columns, rows = PAPERS[s.get("paper", "a4")], int(s.get("columns", 3)), int(s.get("rows", 7))
        width, height = float(s.get("label_width_mm", 63.5)), float(s.get("label_height_mm", 38.1))
        step_x, step_y = width + float(s.get("gap_x_mm", 2.54)), height + float(s.get("gap_y_mm", 0))
    elif name in SHEETS:
        paper, columns, rows, width, height, step_x, step_y = SHEETS[name]
    else:
        raise ValueError(f"there is no sheet named {name}. Choose one of {', '.join(SHEETS)} or custom")
    across, down = (columns - 1) * step_x + width, (rows - 1) * step_y + height
    if across > paper[0] + 1e-9 or down > paper[1] + 1e-9:
        raise ValueError(f"{columns} by {rows} labels of {width:g} by {height:g} mm take {across:g} by {down:g} mm, "
                         f"more than the {paper[0]:g} by {paper[1]:g} mm paper")
    return {"name": name, "paper": paper, "columns": columns, "rows": rows, "width": width, "height": height,
            "step_x": step_x, "step_y": step_y, "left": (paper[0] - across) / 2, "top": (paper[1] - down) / 2}


def plan(text, s, language=lambda _text: ""):
    """The sheet, every label with its page, place in millimetres and lines, and how many rows gave no label."""
    sheet = _sheet(s)
    rows = _rows(text, bool(s.get("headings", True)))
    copies, start = int(s.get("copies", 1)), int(s.get("start", 1))
    each = sheet["columns"] * sheet["rows"]
    if not 1 <= start <= each:
        raise ValueError(f"this sheet has {each} labels, so start can be 1 to {each}")
    if len(rows) * copies > MOST:
        raise ValueError(f"that makes {len(rows) * copies} labels, more than the {MOST} printed at once. "
                         "Split the list or make fewer copies")
    shift_x, shift_y = float(s.get("shift_x_mm", 0)), float(s.get("shift_y_mm", 0))
    labels, empty = [], 0
    for number, row in rows:
        lines = _lines(str(s.get("text", "")), row, number)
        if not lines:
            empty += 1
            continue
        code, lines = _right_to_left(lines, language)
        for _ in range(copies):
            page, place = divmod(start - 1 + len(labels), each)
            down, across = divmod(place, sheet["columns"])
            labels.append({"row": number, "page": page, "lines": lines, "lang": code,
                           "x": sheet["left"] + across * sheet["step_x"] + shift_x,
                           "y": sheet["top"] + down * sheet["step_y"] + shift_y})
    if not labels:
        raise ValueError("every row is empty for this text, so there is nothing to print")
    return sheet, labels, empty


def _fonts(font, folder):
    """The folders typst reads fonts from, and the fonts to write in, the given one first."""
    if not font:
        return [], ["Libertinus Serif", *WRITINGS]
    own = os.path.join(folder, "font")
    os.makedirs(own, exist_ok=True)
    shutil.copyfile(font, os.path.join(own, "font" + os.path.splitext(font)[1].lower()))
    found = typst.Fonts(include_system_fonts=False, include_embedded_fonts=False, font_paths=[own]).fonts()
    if not found:
        raise ValueError("the font cannot be read: it is damaged, or it has no family and PostScript name stored for "
                         "Windows, as nearly every font has. Give another TrueType or OpenType font (TTF, OTF or TTC)")
    return [own], [found[0].family, "Libertinus Serif", *WRITINGS]


def _letters(texts):
    """Every letter of the texts once, with the accents written after it."""
    found = {}
    for text in texts:
        letter = ""
        for char in text + " ":
            kind = unicodedata.category(char)
            if kind.startswith("M") and letter:
                letter += char
                continue
            if letter:
                found[letter] = True
            # spaces, line ends, controls and invisible marks such as the ones that keep a postcode in order
            letter = "" if kind in ("Zs", "Zl", "Zp", "Cc", "Cf") else char
    return list(found)


def _strings(run):
    """The bytes of the strings a PDF text run shows, written as (literal) or <hex>."""
    found, at = [], 0
    while at < len(run):
        if run[at:at + 1] == b"<":
            end = run.index(b">", at)
            found.append(bytes.fromhex(run[at + 1:end].decode("ascii")))
            at = end
        elif run[at:at + 1] == b"(":
            data, depth, at = bytearray(), 1, at + 1
            while True:
                char = run[at:at + 1]
                if char == b"\\":
                    octal = re.match(rb"[0-7]{1,3}", run[at + 1:at + 4])
                    if octal:
                        data.append(int(octal[0], 8) & 255)
                        at += 1 + len(octal[0])
                        continue
                    following = run[at + 1:at + 2]
                    data += {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f",
                             b"\n": b"", b"\r": b""}.get(following, following)
                    at += 2
                    continue
                depth += char == b"("
                depth -= char == b")"
                if not depth:
                    break
                data += char
                at += 1
            found.append(bytes(data))
        at += 1
    return found


def _blanks(pdf):
    """Where, in points from the left, a text run shows the empty glyph 0 that a font draws for a letter it lacks."""
    fonts = {number: (kind, name) for number, kind, name in
             re.findall(rb"(\d+) 0 obj\s*<<\s*/Type\s*/Font\s*/Subtype\s*/(\w+)\s*/BaseFont\s*/([^/\s]*)", pdf)}
    named = {name: fonts.get(number, (b"", b"")) for table in re.findall(rb"/Font\s*<<(.*?)>>", pdf, re.S)
             for name, number in re.findall(rb"/([^\s/]+)\s+(\d+) 0 R", table)}
    places = set()
    for stream in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.S):
        try:
            content = zlib.decompress(stream)
        except zlib.error:
            continue
        for x, run in re.findall(rb"q 1 0 0 -1 (-?[\d.]+) -?[\d.]+ cm(.*?)\bET\b", content, re.S):
            font = re.search(rb"/(\S+)\s+[\d.]+\s+Tf", run)
            kind, name = named.get(font[1] if font else b"", (b"", b""))
            # Type 3 fonts, such as colour emoji, number their glyphs from 0. A last-resort font draws a box for all.
            codes = b"".join(_strings(re.sub(rb"<<.*?>>\s*BDC", b"", run, flags=re.S)))   # not the marked text
            empty = kind == b"Type0" and any(codes[n:n + 2] == b"\0\0" for n in range(0, len(codes) - 1, 2))
            if empty or b"LastResort" in name:
                places.add(round(float(x)))
    return places


def _missing(letters, fonts, font_paths, folder):
    """The letters no font has, neither the ones asked for nor any on this computer."""
    missing = []
    with open(os.path.join(folder, "fonts.json"), "w", encoding="utf-8") as f:
        json.dump(fonts, f)
    for at in range(0, len(letters), 10_000):
        part = letters[at:at + 10_000]
        with open(os.path.join(folder, "letters.json"), "w", encoding="utf-8") as f:
            json.dump(part, f, ensure_ascii=False)
        with open(os.path.join(folder, "letters.typ"), "w", encoding="utf-8") as f:
            f.write(PROBE % (len(part) + 20))
        missing += [part[n] for n in sorted(_blanks(typst.compile(os.path.join(folder, "letters.typ"),
                                                                  font_paths=font_paths))) if n < len(part)]
    for name in ("fonts.json", "letters.json", "letters.typ"):
        os.remove(os.path.join(folder, name))
    return missing


def write(text, s, out_dir, font=None, undated="", language=lambda _text: ""):
    sheet, labels, empty = plan(text, s, language)
    font_paths, fonts = _fonts(font, out_dir)
    missing = _missing(_letters(line for label in labels for line in label["lines"]), fonts, font_paths, out_dir)
    if missing:
        shown = " ".join(missing[:20]) + (f" and {len(missing) - 20} more" if len(missing) > 20 else "")
        raise ValueError(f"no font on this computer has these letters, so they would print as empty boxes: {shown}. "
                         "Give a font that has them with --font")
    size = float(s.get("size", 12))
    pages = labels[-1]["page"] + 1
    data = {"fonts": fonts, "paper": sheet["paper"], "width": sheet["width"], "height": sheet["height"],
            "padding": float(s.get("padding_mm", 2)), "size": size, "smallest": min(SMALLEST, size),
            "outlines": bool(s.get("outlines", False)), "center": s.get("align", "left") == "center",
            "sheets": [[{k: label[k] for k in ("row", "x", "y", "lines", "lang")} for label in labels
                        if label["page"] == page] for page in range(pages)]}
    if 2 * data["padding"] >= min(sheet["width"], sheet["height"]):
        raise ValueError(f"padding_mm {data['padding']:g} leaves no room on a label of {sheet['width']:g} by "
                         f"{sheet['height']:g} mm")
    with open(os.path.join(out_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    source = os.path.join(out_dir, "labels.typ")
    with open(source, "w", encoding="utf-8") as f:
        f.write(undated + SOURCE)
    try:
        pdf = typst.compile(source, font_paths=font_paths)
    except typst.TypstError as exc:
        row = re.search(r"does-not-fit (\d+)", str(exc))
        if not row:
            raise
        raise ValueError(f"row {row[1]} does not fit on a label even at {data['smallest']:g} points. Shorten it, "
                         "choose larger labels or make padding_mm smaller") from None
    out = os.path.join(out_dir, "labels.pdf")
    with open(out, "wb") as f:
        f.write(pdf)
    return {"document": {"path": out, "format": "pdf", "props": {
        "format": "pdf", "sheet": sheet["name"], "labels": len(labels), "sheets": pages, "rows_left_out": empty,
        "bytes": len(pdf)}}}
