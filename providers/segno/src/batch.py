"""One QR code for every row of a list, as files with names and as a sheet to print."""
import csv
import html
import io
import json
import os
import re
import unicodedata
import zipfile

import segno

MOST = 5000
STAMP = (2020, 1, 1, 0, 0, 0)
RESERVED = {"con", "prn", "aux", "nul", *(f"{port}{n}" for port in ("com", "lpt") for n in range(1, 10))}
PAPERS = {"a4": (210, 297), "letter": (215.9, 279.4)}


def _rows(text, templates):
    """The list as dictionaries. A plain list of links has one column without a heading."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    first = next((line for line in text.split("\n") if line.strip()), None)
    if first is None:
        raise ValueError("the list is empty")
    text = text[text.index(first):]
    mark = max(",;\t", key=first.count)
    plain = not first.count(mark) or re.match(r"\s*(https?://|WIFI:|mailto:|tel:)", first, re.I)
    if plain:
        mark = "\t"
    reader = csv.reader(io.StringIO(text), delimiter=mark, strict=True)
    head = [name.strip() for name in next(reader)]
    if plain or len(head) == 1:
        # Read the complete first record, including quoted commas and line breaks.
        # Plain lists can contain unquoted commas in the following links.
        reader = csv.reader(io.StringIO(text), delimiter="\t", strict=True)
        values = []
        for number, row in enumerate(reader, 1):
            if not any(cell.strip() for cell in row):
                continue
            if row[0].strip() and any(cell.strip() for cell in row[1:]):
                raise ValueError(f"row {number} has several cells, but the list has only one column")
            values.append(row[0].strip())
        if not values:
            raise ValueError("the list is empty")
        lone = values[0].lower()
        named = lone in ("text", "url", "link", "code", "number", "id") or "{" + lone + "}" in templates.lower()
        column = lone if named else "text"
        return [column], [{column: value} for value in values[int(named):]]
    if len(set(head)) < len(head) or not all(head):
        raise ValueError("every column needs a heading of its own in the first row")
    rows = []
    for number, cells in enumerate(reader, 2):
        if not any(cell.strip() for cell in cells):
            continue            # spreadsheets leave rows of nothing but commas behind
        if len(cells) > len(head) and any(cell.strip() for cell in cells[len(head):]):
            raise ValueError(f"row {number} has {len(cells)} cells, but there are {len(head)} headings")
        rows.append({name: cell.strip() for name, cell in zip(head, cells + [""] * len(head))})
    return head, rows


def _fill(pattern, row, number):
    def value(match):
        key = match[1]
        if key == "row":
            return str(number)
        found = next((cell for name, cell in row.items() if name.lower() == key.lower()), None)
        if found is None:
            raise ValueError(f"there is no column named {key}. The list has: {', '.join(row)}")
        return found
    return re.sub(r"\{([^{}]+)\}", value, pattern)


def _words(text, also):
    """The text, cut at every sign that is no letter or digit. Vowel signs and joiners, as in Hindi, stay with their letter."""
    kept, letter = "", False
    for c in text:
        letter = c.isalpha() or letter and (unicodedata.category(c)[0] == "M" or c in "\u200c\u200d")
        kept += c if letter or c.isalnum() or c in also else " "
    return kept.split()


def _file_name(text, number, used):
    name = "-".join(_words(unicodedata.normalize("NFC", text), "_.-")).strip("-._")[:80] or f"{number:04d}"
    if name.lower().split(".")[0] in RESERVED:
        name = f"code-{name}"
    base, turn = name, 2
    while name.lower() in used:
        name, turn = f"{base}-{turn}", turn + 1
    used.add(name.lower())
    return name


def _column(head, *wanted):
    return next((name for want in wanted for name in head if name.lower() == want), None)


def colours(s):
    dark = str(s.get("dark", "#000000"))
    light = str(s.get("light", "#ffffff"))
    if light.strip().lower() in ("transparent", "none"):
        light = None
    # Compare the colours as Segno interprets them, including the opacity omitted from SVG colour attributes.
    ink = segno.writers._color_to_rgba(dark, alpha_float=False)
    paper = segno.writers._color_to_rgba(light, alpha_float=False) if light is not None else None
    if not ink[3] or ink == paper or (paper and paper[3] == 255 and ink[:3] == paper[:3]):
        raise ValueError("choose visible, distinct dark and light colours to avoid a blank square")
    return dark, light


def write(text, s, out_dir):
    head, rows = _rows(text, str(s.get("content", "")) + " " + str(s.get("label", "")))
    if not rows:
        raise ValueError("the list has headings but no rows")
    if len(rows) > MOST:
        raise ValueError(f"the list has {len(rows)} rows, and {MOST} is the most. Split it")
    source = _column(head, "text", "url", "link", "code") or (head[0] if len(head) == 1 else head[-1])
    content = str(s.get("content", "")).strip() or "{" + source + "}"
    title = _column(head, "name", "title", "label", "id", "number") or (head[0] if len(head) > 1 else None)
    label = str(s.get("label", "")).strip() or ("{" + title + "}" if title else "")
    err = str(s.get("error_correction", "M"))
    dark, light = colours(s)
    fmt, border = str(s.get("format", "svg")), int(s.get("border", 4))
    codes, used, seen, twice = [], set(), {}, []
    for number, row in enumerate(rows, 1):
        data = _fill(content, row, number)
        if not data.strip():
            raise ValueError(f"entry {number} is empty, so its code would hold nothing. Fill it in or take the row out")
        try:
            code = segno.make_qr(data, error=err)
        except segno.DataOverflowError:
            raise ValueError(f"entry {number} is too long for a QR code ({len(data)} characters)") from None
        words = _fill(label, row, number) if label else ""
        if data in seen:
            twice.append(number)
        seen.setdefault(data, number)
        codes.append((number, _file_name(words, number, used), words, data, code))
    out = os.path.join(out_dir, "qr-codes.zip")
    size, (wide, high) = float(s.get("size_mm", 30)), PAPERS[str(s.get("paper", "a4"))]
    if size > wide - 20:
        raise ValueError(f"size_mm {size:g} does not fit on the paper")
    cells, listing = [], []
    with zipfile.ZipFile(out, "w") as archive:
        def store(name, body):
            archive.writestr(zipfile.ZipInfo(name, date_time=STAMP), body, zipfile.ZIP_DEFLATED)
        for number, name, words, data, code in codes:
            kinds = ("svg", "png") if fmt == "both" else (fmt,)
            for kind in kinds:
                body = io.BytesIO()
                code.save(body, kind=kind, border=border, dark=dark, light=light, scale=1 if kind == "svg" else int(s.get("scale", 16)),
                          **({"xmldecl": False, "svgns": True, "nl": False, "omitsize": True} if kind == "svg" else {}))
                store(f"{name}.{kind}", body.getvalue())
            drawn = io.BytesIO()
            code.save(drawn, kind="svg", border=border, dark=dark, light=light, xmldecl=False, svgns=True, nl=False, omitsize=True)
            caption = f"<figcaption>{html.escape(words)}</figcaption>" if words else ""
            cells.append(f"<figure>{drawn.getvalue().decode()}{caption}</figure>")
            listing.append({"file": f"{name}.{kinds[0]}", "label": words, "content": data})
        store("sheet.html", f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>{len(codes)} QR codes</title>
<style>
@page {{ size: {wide:g}mm {high:g}mm; margin: 10mm }}
body {{ margin: 0; font: 9pt/1.2 system-ui, sans-serif; display: flex; flex-wrap: wrap; gap: 6mm }}
figure {{ margin: 0; width: {size:g}mm; text-align: center; break-inside: avoid }}
figure svg {{ display: block; width: {size:g}mm; height: {size:g}mm }}
figcaption {{ margin-top: 1mm; overflow-wrap: anywhere }}
</style>
{chr(10).join(cells)}
</html>
""")
        store("codes.json", json.dumps(listing, indent=2, ensure_ascii=False))
    props = {"codes": len(codes), "different": len(seen), "bytes": os.path.getsize(out)}
    if twice:
        props["same_as_an_earlier_entry"] = twice[:100]
    return {"archive": {"path": out, "format": "zip", "props": props}}
