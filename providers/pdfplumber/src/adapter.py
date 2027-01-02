"""pdfplumber provider: read PDF tables and named page regions."""
import csv
import importlib.metadata
import json
import os
import re
import sys
import unicodedata
from collections import Counter

import pdfplumber
from pdfminer.layout import LTChar
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.utils import decode_text
from pdfplumber import page as library_page
from pdfplumber.utils.exceptions import PdfminerException
from pdfplumber.table import Table
from pdfplumber.utils import extract_text

PROVIDER = "pdfplumber"
DEFAULT_REGIONS = "header=0,0,100,20 | footer=0,80,100,100"


def _parse_pages(spec, total):
    """The chosen pages, counted from 1. Understands the same words as the utilities that change a PDF."""
    text = re.sub("[\u2010-\u2015]", "-", str(spec or "").strip().lower())     # phones and word processors change the dash
    if not text:
        return list(range(1, total + 1))
    picked = []
    for part in text.split(","):
        part = part.strip()
        if part in ("odd", "even"):
            start = 0 if part == "odd" else 1
            picked.extend(range(start + 1, total + 1, 2))
            continue
        found = re.fullmatch(r"(\d+|l)?(?:\s*(-)\s*(\d+|l)?)?", part)
        if not found or not (found[1] or found[3]):
            what = f"cannot read the page {'range' if '-' in part else 'selection'} {part!r}" if part else "there is an empty page in the selection"
            raise ValueError(f"{what}. Write pages and ranges with commas, such as 1,3-5. "
                             "4- means page 4 to the end, l means the last page, and odd or even work too")
        first, last = (total if end == "l" else int(end) if end else None for end in found.group(1, 3))
        low = 1 if first is None else first
        high = (total if last is None else last) if found[2] else low
        if not 1 <= low <= high <= total:
            raise ValueError(f"page selection {part!r} is out of range: this PDF has {total} page{'s' * (total != 1)}")
        picked.extend(range(low, high + 1))
    if not picked:
        raise ValueError(f"page selection {str(spec)!r} matches no page: this PDF has {total} page{'s' * (total != 1)}")
    return picked


def _open(path):
    try:
        return pdfplumber.open(path)
    except PdfminerException as exc:
        if any(isinstance(arg, PDFPasswordIncorrect) for arg in exc.args):
            raise ValueError("this PDF is password-protected. Run document.pdf.decrypt on it first") from exc
        raise


class _LetterReader(library_page.PDFPageAggregatorWithMarkedContent):
    """Reads the letters of a page with the notes about them.

    Browsers note which letter they draw with some shapes, as many Arabic fonts put a letter together from several.
    The library does not read these notes, so letters are missing or stand there as signs without a meaning.
    """

    def begin_page(self, page, ctm):
        self.notes = []
        super().begin_page(page, ctm)

    def begin_tag(self, tag, props=None):
        super().begin_tag(tag, props)
        note = props.get("ActualText") if isinstance(props, dict) else None
        text = decode_text(note) if isinstance(note, bytes) else ""
        self.notes.append((text, self.cur_item, len(getattr(self.cur_item, "_objs", ()))))

    def end_tag(self):
        super().end_tag()
        text, item, start = self.notes.pop() if self.notes else ("", None, 0)
        if item is not self.cur_item or not _usable(text):
            return
        shapes = item._objs[start:]
        if shapes and all(isinstance(shape, LTChar) for shape in shapes) and _touching(shapes):
            # A span can repeat the decoded letters across a cell boundary. Keep their individual positions.
            if len(shapes) > 1 and "".join(shape.get_text() for shape in shapes) == text:
                return
            sideways = abs(shapes[0].matrix[1]) > abs(shapes[0].matrix[0])
            char = max(shapes, key=lambda shape: shape.height if sideways else shape.width)
            char._text = text
            if sideways:
                char.set_bbox((char.x0, min(shape.y0 for shape in shapes), char.x1, max(shape.y1 for shape in shapes)))
            else:
                char.set_bbox((min(shape.x0 for shape in shapes), char.y0, max(shape.x1 for shape in shapes), char.y1))
            item._objs[start:] = [char]


def _usable(note):
    """Whether a note tells a letter. Long ones can go over several lines, and other scripts are read well without."""
    return 0 < len(note) < 9 and any("\u0590" <= c < "\u0900" for c in note) and not any(
        c < " " or c == "\ufffd" or unicodedata.category(c) == "Cs" for c in note)


def _touching(shapes):
    """Whether shapes can be parts of one letter. A note can also be about letters in several cells."""
    return all(
        max(shape.x0 - other.x1, other.x0 - shape.x1, shape.y0 - other.y1, other.y0 - shape.y1)
        < 0.15 * max(shape.width, shape.height)
        for shape, other in zip(shapes, shapes[1:]))


# pdfplumber 0.11 has no setting for this, so all pages in this process are read this way.
library_page.PDFPageAggregatorWithMarkedContent = _LetterReader


def _single_letters(page):
    """Many PDFs make text bold by drawing it twice, slightly shifted. Read each letter once.

    The shift is far smaller than the narrowest letter, so real double letters such as "ll" stay.
    """
    sizes = [max(char["width"], char["height"]) for char in page.chars if char["text"].strip()]
    # Horizontal scaling can make the advance much smaller than the height.
    advances = [abs(c["adv"]) for c in page.chars if c["adv"] and c["text"].strip()]
    tolerance = min(1, min(sizes, default=10) / 10, min(advances, default=2) * 0.6)
    return page.dedupe_chars(tolerance=tolerance) if sizes else page


def _turns(char):
    """The quarter turns clockwise that make this character upright."""
    a, b, _, d = char["matrix"][:4]
    if abs(b) > abs(a):
        return 1 if b > 0 else 3
    return 2 if a < 0 and d < 0 else 0


def _turn(box, turns):
    x0, top, x1, bottom = box
    for _ in range(turns):
        x0, top, x1, bottom = -bottom, x0, -top, x1
    return x0, top, x1, bottom


def _turn_char(char, turns):
    x0, top, x1, bottom = _turn((char["x0"], char["top"], char["x1"], char["bottom"]), turns)
    return {**char, "x0": x0, "top": top, "x1": x1, "bottom": bottom, "doctop": top, "upright": True}


def _inside(char, box):
    x, y = (char["x0"] + char["x1"]) / 2, (char["top"] + char["bottom"]) / 2
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def _direction(text):
    """The Unicode class that decides which way a letter is read: L, R or AL, EN and AN for numbers, and so on."""
    return next((k for k in map(unicodedata.bidirectional, text) if k not in ("", "NSM", "BN")), "ON")


def _right_to_left(chars):
    return any(_direction(c["text"]) in RIGHT for c in chars)


def _letter(text):
    """A letter as it is typed. Fonts have another code for every shape that an Arabic letter takes in a word."""
    if "\ufb00" <= text[:1] <= "\ufdef" or "\ufe70" <= text[:1] <= "\ufefe":
        return unicodedata.normalize("NFKC", text).strip()      # a vowel sign on its own comes with a space
    return text


RIGHT, NUMBER = ("R", "AL"), ("EN", "AN")
MIRRORED = dict(zip("()[]{}<>\u00ab\u00bb", ")(][}{><\u00bb\u00ab"))


def _number_start(kinds, end, after):
    """Where the number that ends here starts: 12.50 and 01/02/2024 are one number each.

    After an Arabic letter or in Arabic digits, 50% and 10-20 are drawn as separate pieces. After a Hebrew letter they
    are not.
    """
    signs = after != "AL" and next((k for k in reversed(kinds[:end]) if k != "ET"), "") == "EN"
    start = end
    while start and signs and kinds[start - 1] == "ET":
        start -= 1
    while start:
        if kinds[start - 1] in NUMBER:
            start -= 1
        elif start > 1 and start < end and kinds[start - 2] in NUMBER and kinds[start] in NUMBER and (
                kinds[start - 1] == "CS" or signs and kinds[start - 1] == "ES"):
            start -= 2
        else:
            break
    while start and signs and kinds[start - 1] == "ET":
        start -= 1
    return start


def _in_pairs(line):
    """Whether every bracket opens before it closes."""
    depth = 0
    for text in line:
        depth += (text in "([{\u00ab") - (text in ")]}\u00bb")
        if depth < 0:
            return False
    return depth == 0


def _from_the_right(line):
    """The letters of a right-to-left line as they are typed.

    Brackets in it look mirrored. Some programs store how a bracket looks, and others which one it is.
    """
    as_stored, turned = _typed(line, {}), _typed(line, MIRRORED)
    return as_stored if _in_pairs(as_stored) and not _in_pairs(turned) else turned


def _kinds(line):
    """The directions of the letters of a right-to-left line, given from left to right.

    Brackets after a Latin word belong to it, as in Word (2019), unless there are right-to-left letters in them.
    """
    kinds = [_direction(text) for text in line]
    opening = next((text for text in line if text in tuple("()")), "(")     # how brackets look or which ones they are
    waiting = []
    for i, text in enumerate(line):
        if text not in tuple("()"):
            continue
        if text == opening:
            waiting.append(i)
        elif waiting:
            start = waiting.pop()
            before = next((kind for kind in reversed(kinds[:start]) if kind in ("L", "AN", "bracket", *RIGHT)), "")
            latin = before == "L" and not any(kind in ("AN", *RIGHT) for kind in kinds[start + 1:i])
            kinds[start] = kinds[i] = "L" if latin else "bracket"
    return kinds


def _typed(line, mirrored):
    """The letters of a right-to-left line in the order of reading. Numbers and Latin words in it run to the right."""
    kinds = _kinds(line)
    typed, after, end = [], "R", len(line)
    while end:
        start = end - 1
        last = start
        while last and kinds[last] == "ET":
            last -= 1
        if kinds[last] in ("L", *NUMBER):
            # 15 belongs to iPhone 15. Arabic digits never belong to a Latin word.
            left = next((i for i in range(last, -1, -1) if kinds[i] in (*RIGHT, "AN", "bracket")), -1) + 1
            latin = [i for i in range(left, last + 1) if kinds[i] == "L"]
            if latin and (kinds[last] != "L" or last == end - 1):
                start, after = latin[0], "L"
                if start > left and kinds[start - 1] in NUMBER:     # 3x
                    start = _number_start(kinds, start, "AL")
            elif last == end - 1 or kinds[last] == "EN" and after != "AL":
                start = _number_start(kinds, end, after)
        elif kinds[start] in RIGHT:
            after = kinds[start]
        typed += line[start:end] if end - start > 1 else [mirrored.get(line[start], line[start])]
        end = start
    return typed


def _from_the_left(line):
    """The letters of a left-to-right line as they are typed. Arabic or Hebrew words in it run to the left."""
    kinds = [_direction(text) for text in line]
    arabic = (*RIGHT, "AN")
    typed, start = [], 0
    while start < len(line):
        end = start + 1
        if kinds[start] in arabic:
            stop = next((i for i in range(start, len(line)) if kinds[i] == "L"), len(line))
            end = max(i for i in range(start, stop) if kinds[i] in arabic) + 1
        typed += _from_the_right(line[start:end]) if kinds[start] in arabic else line[start:end]
        start = end
    return typed


# A sign that stands before its word, as in ".Name" or "%5", tells that the line was read from the wrong side.
MISPLACED = re.compile(r"(?:^|\s)[.,:;!?\u060c\u061b\u061f]|(?:^|[\s(])[%\u066a]\d")


def _as_typed(line, to_the_left):
    """The letters of a line, given from left to right, in the order of typing."""
    kinds = set(map(_direction, line))
    if not kinds.intersection(RIGHT):
        return "".join(line)
    ways = ["".join(_from_the_right(line)), "".join(_from_the_left(line))]
    if not to_the_left:
        ways.reverse()
    return min(ways, key=lambda text: len(MISPLACED.findall(text)))


def _baseline(char):
    x, y = char["matrix"][4:]
    return (-y, x, y, -x)[_turns(char)]


def _height(char):
    return char["bottom"] - char["top"]


def _lines(chars):
    """The letters of every line of a cell, from left to right.

    Letters belong together if they stand next to each other at about the same level. The letters of an Urdu word step
    down to the line, so a letter is compared with its neighbours and not with the line. In Nastaliq fonts a step can be
    almost as high as a line, so it only counts between letters that are drawn one after the other.
    """
    ordered = sorted(enumerate(chars), key=lambda item: _left_edge(item[1]))
    groups = {number: [(number, char)] for number, char in ordered}
    levels, largest = {}, max(map(_height, chars), default=1)
    for number, char in ordered:
        level = int(_baseline(char) // largest)
        for other, near in [item for i in (level - 1, level, level + 1) for item in levels.get(i, ())]:
            large, step = max(_height(char), _height(near)), 0.9 if abs(number - other) < 3 else 0.5
            middle = (char["x0"] + char["x1"]) / 2
            if middle < near["x1"] or char["x0"] - near["x0"] < 0.1:      # under each other, as in a list of letters
                large, step = min(_height(char), _height(near)), 0.5
            if groups[number] is not groups[other] and char["x0"] - near["x1"] < large and abs(
                    _baseline(char) - _baseline(near)) < step * large:
                small, group = sorted((groups[number], groups[other]), key=len)
                group += small
                groups.update((member, group) for member, _ in small)
        beside = [item for item in levels.get(level, ()) if char["x0"] - item[1]["x1"] < largest]
        levels[level] = [*beside, (number, char)]
    lines = []      # words of a line can be far from each other
    for group in sorted({id(group): [c for _, c in group] for group in groups.values()}.values(), key=_level):
        if lines and _level(group) - _level(lines[-1]) < 0.2 * _height(group[0]):
            lines[-1] += group
        else:
            lines.append(group)
    return [sorted(line, key=_left_edge) for line in lines]


def _level(group):
    return Counter(round(_baseline(char), 1) for char in group).most_common(1)[0][0]


def _left_edge(char):
    """Where a letter starts. The sign in Persian words that parts two letters lies on the one before it."""
    return char["x0"] - 0.1 * (unicodedata.category(char["text"][0]) == "Cf")


def _right_to_left_text(chars, to_the_left):
    """The text of a cell with Arabic, Urdu or Hebrew. A PDF only says where each letter is, so the library reads it
    backwards."""
    text = []
    for line in _lines([c for c in chars if c["text"] > "\x1f"]):
        letters, marks, said, reached, last = [], [], [], None, None
        spaced = any(char["text"] == " " for char in line)
        for char in line:
            letter = _letter(char["text"])
            signs = [unicodedata.category(c) == "Mn" for c in letter]
            if signs and (all(signs) or any(signs) and char["x1"] - char["x0"] < 0.1):
                marks.append((char, letter))
            else:
                # Where the PDF has spaces, a small gap is only the shape of the letters.
                joined = spaced and last and last.get("fontname") == char.get("fontname") and all(
                    _direction(other["text"]) in RIGHT for other in (last, char))
                if reached is not None and char["x0"] - reached > (max(3, 0.5 * _height(char)) if joined else 3):
                    letters.append(None)
                    said.append(" ")
                letters.append(char)
                said.append(letter)
                last = char
            reached = max(char["x1"], reached or char["x1"])
        places = [i for i, letter in enumerate(letters) if letter and unicodedata.category(said[i][:1] or " ")[0] == "L"]
        for mark, sign in marks:      # vowel signs belong to the letter that they stand on
            middle = (mark["x0"] + mark["x1"]) / 2
            if places:
                below = min(places, key=lambda i: max(letters[i]["x0"] - middle, middle - letters[i]["x1"]))
                if mark["text"] != letters[below]["text"]:      # some programs name the letter again for its sign
                    said[below] += sign
        text.append(" ".join(_as_typed(said, to_the_left).split()))
    return "\n".join(filter(None, text))


def _runs_to_the_left(chars, cells):
    """Whether a table is laid out from right to left: its Arabic or Hebrew cells then start at their right edge."""
    votes = Counter()
    for box in cells:
        inside = [c for c in chars if c["text"].strip() and _inside(c, box)]
        if _right_to_left(inside):
            space = min(c["x0"] for c in inside) - box[0] - box[2] + max(c["x1"] for c in inside)
            votes[(space > 3) - (space < -3)] += 1
    if votes[1] != votes[-1]:
        return votes[1] > votes[-1]
    directions = Counter(_direction(c["text"]) for c in chars)
    return directions["R"] + directions["AL"] > directions["L"]


def _cell_text(chars, to_the_left=False):
    by_turns = {}
    for char in chars:
        by_turns.setdefault(_turns(char), []).append(char)
    texts = []
    for turns, group in by_turns.items():
        upright = [_turn_char(c, turns) for c in group] if turns else group
        texts.append(_right_to_left_text(upright, to_the_left) if _right_to_left(group) else extract_text(upright))
    return "\n".join(texts)


def _table_rows(table):
    """The table as it is read. The library reads every cell as if its text were upright."""
    chars = [c for c in table.page.chars if _inside(c, table.bbox)]
    if not any(map(_turns, chars)) and not _right_to_left(chars):
        return table.extract()
    to_the_left = _right_to_left(chars) and _runs_to_the_left(chars, table.cells)
    text, votes = {}, Counter()
    for cell in table.cells:
        inside = [c for c in chars if _inside(c, cell)]
        text[cell] = _cell_text(inside, to_the_left)
        votes.update(turns for turns, _ in Counter(map(_turns, inside)).most_common(1))
    # Sideways headings leave most cells upright; a sideways table does not.
    turns = next((t for t, count in votes.items() if count * 2 > votes.total()), 0)
    turned = {_turn(cell, turns): cell for cell in table.cells}
    return [[cell and text[turned[cell]] for cell in row.cells] for row in Table(table.page, list(turned)).rows]


def extract_tables(inp, s, out_dir):
    fmt = str(s.get("format", "json")).lower()
    tables_out = []
    total_rows = 0
    with _open(inp) as pdf:
        pages = _parse_pages(s.get("pages", ""), len(pdf.pages))
        for page_num in pages:
            page = _single_letters(pdf.pages[page_num - 1])
            extracted = [_table_rows(table) for table in page.find_tables()]
            for idx, rows in enumerate(extracted, start=1):
                clean_rows = [["" if cell is None else str(cell).strip() for cell in row] for row in rows]
                tables_out.append({"page": page_num, "table_index": idx, "rows": clean_rows})
                total_rows += len(clean_rows)

    if fmt == "csv":
        out = os.path.join(out_dir, "tables.csv")
        with open(out, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            for table in tables_out:
                for row in table["rows"]:
                    writer.writerow(row)
    else:
        out = os.path.join(out_dir, "tables.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"table_count": len(tables_out), "row_count": total_rows, "tables": tables_out}, f, indent=2)

    return {"tables": {"path": out, "format": fmt,
                       "props": {"format": fmt, "table_count": len(tables_out), "row_count": total_rows,
                                 "bytes": os.path.getsize(out)}}}


def _parse_regions(spec):
    """Keep field names in the order supplied and reject ambiguous layouts."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("give at least one region, for example number=60,0,100,20")
    regions = {}
    for part in spec.split("|"):
        name, _, coords = part.partition("=")
        name = name.strip()
        if not name or name in regions:
            raise ValueError("give each region a distinct, non-empty name")
        try:
            left, top, right, bottom = map(float, coords.split(","))
        except ValueError as exc:
            raise ValueError(f"write {name}=left,top,right,bottom using four percentages") from exc
        if not (0 <= left < right <= 100 and 0 <= top < bottom <= 100):
            raise ValueError(f"region {name!r} must have positive width and height inside 0 to 100 percent")
        regions[name] = (left, top, right, bottom)
    return regions


def _visible_box(page):
    """Rotate the crop insets into the same top-left coordinate system as the letters."""
    x0, y0, x1, y1 = page.page_obj.mediabox
    a, b, c, d = page.page_obj.cropbox
    insets = [max(0, min(a, c) - x0), max(0, y1 - max(b, d)),
              max(0, x1 - max(a, c)), max(0, min(b, d) - y0)]
    if page.rotation % 90:
        raise ValueError(f"page {page.page_number} has an invalid rotation")
    turns = page.rotation // 90
    left, top, right, bottom = insets[-turns:] + insets[:-turns]
    x0, top0, x1, bottom0 = page.mediabox
    box = (x0 + left, top0 + top, x1 - right, bottom0 - bottom)
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"page {page.page_number} has no visible area inside its crop")
    return box


def extract_regions(inp, s, out_dir):
    regions = _parse_regions(s.get("regions", DEFAULT_REGIONS))
    records, without_text = [], []
    with _open(inp) as pdf:
        pages = _parse_pages(s.get("pages", ""), len(pdf.pages))
        for number in dict.fromkeys(pages):
            page = pdf.pages[number - 1]
            visible = _visible_box(page)
            x0, y0, x1, y1 = visible
            dx, dy = (x1 - x0) / 100, (y1 - y0) / 100
            chars = [c for c in _single_letters(page).chars if _inside(c, visible)]
            if not any(c["text"].strip() for c in chars):
                without_text.append(number)
            fields = {}
            for name, (left, top, right, bottom) in regions.items():
                box = (x0 + left * dx, y0 + top * dy, x0 + right * dx, y0 + bottom * dy)
                letters = [c for c in chars if _inside(c, box)]
                fields[name] = _cell_text(letters, _right_to_left(letters)).strip()
            records.append({"page": number, "fields": fields})
            page.close()

    out = os.path.join(out_dir, "regions.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"regions_percent": regions, "pages_without_text": without_text, "pages": records},
                  f, indent=2, ensure_ascii=False)
    return {"report": {"path": out, "format": "json",
                       "props": {"pages": len(records), "regions": len(regions), "bytes": os.path.getsize(out)}}}


HANDLERS = {"document.extract.tables": extract_tables, "document.extract.regions": extract_regions}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["document"]["path"],
                                    params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("pdfplumber")
    except Exception:
        ver = "0.11.11"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": [f"{cap}@1" for cap in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"pdfplumber does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid PDF")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
