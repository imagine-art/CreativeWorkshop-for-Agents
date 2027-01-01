"""markitdown provider: extract structured Markdown and convert spreadsheets/office formats offline."""
import csv
import datetime
import io
import json
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ElementTree
import zipfile
from collections import Counter

import openpyxl
from mammoth.docx import office_xml
from mammoth.docx.xmlparser import XmlElement, element, text as xml_text
from markitdown import MarkItDown, StreamInfo
from markitdown._exceptions import ResourceLimitExceeded
from markitdown.converter_utils._pdf import open_pdf
from markitdown.converters._markdownify import _CustomMarkdownify
from markitdown.converters._pdf_converter import _extract_form_content_from_words, _merge_partial_numbering_lines
from openpyxl.formula.tokenizer import TokenizerError
from openpyxl.formula.translate import Translator, TranslatorError
from openpyxl.styles.numbers import STRIP_RE
from openpyxl.utils.cell import coordinate_to_tuple, get_column_letter
from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import (IndexAssigner, LAParams, LTAnno, LTChar, LTContainer, LTText, LTTextBox,
                             LTTextLineHorizontal)
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.utils import decode_text

_MD = None
csv.field_size_limit(2 ** 31 - 1)       # a cell can hold a whole article


_escape = _CustomMarkdownify.escape


def _escape_table_text(self, text, parent_tags):
    # Markdown removes a backslash before punctuation in prose, but not inside
    # inline code. The converter calls escape only on ordinary text nodes.
    text = _escape(self, text, parent_tags)
    if "|" in text and ("td" in parent_tags or "th" in parent_tags):
        text = re.sub(r"(?<!\\)(\\+)\|", lambda match: match[1] * 2 + "|", text)
    return text


def _escaping_pipes(cell):
    """A | inside a table cell would end the cell, and markdownify leaves it bare."""
    def convert(self, el, text, parent_tags):
        # A nested table is flattened into its outer cell. Escape its pipes only once.
        if "|" in text and el.find_parent(["td", "th"]) is None:
            text = text.replace("|", r"\|")
        return cell(self, el, text, parent_tags)
    return convert


_CustomMarkdownify.escape = _escape_table_text
_CustomMarkdownify.convert_td = _escaping_pipes(_CustomMarkdownify.convert_td)
_CustomMarkdownify.convert_th = _escaping_pipes(_CustomMarkdownify.convert_th)


def _whole_fields(node, opened, whole):
    """The marks that begin the fields of a Word file, without those of a damaged file that never end."""
    if isinstance(node, XmlElement):
        kind = node.attributes.get("w:fldCharType") if node.name == "w:fldChar" else None
        if kind == "begin":
            opened.append(id(node))
        elif kind == "end" and opened:
            whole.add(opened.pop())
        for child in node.children:
            _whole_fields(child, opened, whole)
    return whole


SHOWN = ("w:t", "w:tab", "w:br", "w:sym", "w:noBreakHyphen", "w:softHyphen", "w:drawing", "w:pict", "w:object",
         "w:footnoteReference", "w:endnoteReference")


def _with_all_text(node, in_code, whole):
    """The parts of a Word file that the library reads instead of this one. It skips some that hold text.

    A field has a code, such as MERGEFIELD Name, and a result, which is what the reader sees. `in_code` tells for each
    field that is open here whether its code is still going on. Fields in a code have results too, which Word hides.
    """
    if not isinstance(node, XmlElement):
        return [node]
    if node.name in SHOWN and any(in_code):
        return []
    if node.name == "w:fldChar":
        kind = node.attributes.get("w:fldCharType")
        if kind == "begin":
            in_code.append(id(node) in whole)       # the code of one that never ends would hide the rest of the text
        elif in_code and kind == "separate":
            in_code[-1] = False
        elif in_code and kind == "end":
            in_code.pop()
    node.children = [part for child in node.children for part in _with_all_text(child, in_code, whole)]
    if node.name in ("w:bdo", "w:dir"):         # text with a direction of its own
        return node.children
    if node.name == "w:ruby":                   # text with its pronunciation in small letters above it
        base, reading = (node.find_child_or_null(name).children for name in ("w:rubyBase", "w:rt"))
        return [*base, *([_word_text("("), *reading, _word_text(")")] if reading else [])]
    if node.name != "w:fldSimple" or any(in_code):
        return [node]
    code = node.attributes.get("w:instr", "")
    if not code.strip().startswith("HYPERLINK"):
        return node.children
    # the library finds the address when the field is written in the long way
    begin, separate, end = (element("w:r", children=[element("w:fldChar", {"w:fldCharType": kind})])
                            for kind in ("begin", "separate", "end"))
    return [begin, element("w:r", children=[element("w:instrText", children=[xml_text(code)])]), separate, *node.children, end]


def _word_text(text):
    return element("w:t", children=[xml_text(text)])


_read_word_part = office_xml.read


def _read_all_text(file):
    part = _read_word_part(file)
    return _with_all_text(part, [], _whole_fields(part, [], set()))[0]


office_xml.read = _read_all_text


def _converter():
    global _MD
    if _MD is None:
        _MD = MarkItDown(enable_plugins=False)
    return _MD


def _shown(value):
    """A cell as text. Excel adds up hours past a day, so 30 hours is 30:00:00 and not "1 day, 6:00:00"."""
    if not isinstance(value, datetime.timedelta):
        return "" if value is None else str(value)
    milliseconds = round(value / datetime.timedelta(milliseconds=1))
    seconds, rest = divmod(abs(milliseconds), 1000)
    text = f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}" + (f".{rest:03d}" if rest else "")
    return "-" + text if milliseconds < 0 else text


def _one_line(value):
    """A cell as it fits in a format where a line break would end the row."""
    return re.sub(r"\r\n|\r|\n", " ", _shown(value))


def _rows_to_markdown(rows):
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [[_one_line(v).replace("|", "\\|") for v in list(r) + [""] * (width - len(r))] for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    for r in norm[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _sheet_markdown(name, rows):
    rows = [r for r in rows if any(c is not None and c != "" for c in r)]
    return f"## {name}\n\n{_rows_to_markdown(rows)}"


def _shows_only_a_date(number_format):
    """openpyxl's own check takes HH for part of a date, and YYYY for no date at all."""
    codes = re.sub(r"\\.|_.", "", STRIP_RE.sub("", number_format).split(";")[0]).lower()
    return bool(re.search("[dmy]", codes)) and not re.search(r"[hs]|am/pm|a/p|\[m", codes)


def _cell_value(cell):
    """Excel has no plain dates, only midnights. Leave out the time where the sheet does not show one."""
    value = cell.value
    if type(value) is datetime.datetime and value.time() == datetime.time():
        try:
            return value.date() if _shows_only_a_date(cell.number_format) else value
        except IndexError:      # the file refers to a format it does not define
            pass
    return value


def _formulas(path, part):
    """The formulas in a sheet that have no result yet, by cell, so that they are not taken for empty cells.

    A formula that returned empty text has both a text type and an empty value element.
    """
    found, shared = {}, {}
    row = 0
    with zipfile.ZipFile(path) as package, package.open(part.lstrip("/")) as sheet:
        for _, element in ElementTree.iterparse(sheet):
            if element.tag.rpartition("}")[2] != "row":
                continue
            row = int(float(element.get("r"))) if element.get("r") is not None else row + 1
            column = 0
            for cell in element:
                if cell.tag.rpartition("}")[2] != "c":
                    continue
                if cell.get("r"):
                    cell_row, column = coordinate_to_tuple(cell.get("r"))
                else:
                    cell_row, column = row, column + 1
                place = f"{get_column_letter(column)}{cell_row}"
                parts = {child.tag.rpartition("}")[2]: child for child in cell}
                formula = parts.get("f")
                if formula is None:
                    continue
                text = f"={formula.text}" if formula.text else ""
                first, at = shared.setdefault(formula.get("si"), (text, place)) if formula.get("t") == "shared" else ("", "")
                if "v" in parts and (parts["v"].text or cell.get("t") == "str"):
                    continue
                if not text and first:      # only the first cell of a group has the text
                    try:
                        text = Translator(first, at).translate_formula(place)
                    except (ValueError, TokenizerError, TranslatorError):       # openpyxl cannot move it
                        text = first
                if text:
                    found[place] = text
            element.clear()
    return found


def _sheet_rows(ws, path):
    # The stored sheet size can be stale, and read-only mode would cut the data to it.
    ws.reset_dimensions()
    formulas = _formulas(path, ws._worksheet_path)
    rows = [[formulas.get(cell.coordinate) if formulas and cell.value is None and hasattr(cell, "coordinate") else _cell_value(cell)
             for cell in row] for row in ws.iter_rows()]
    width = max((len(r) for r in rows), default=0)
    return [list(r) + [None] * (width - len(r)) for r in rows]


def _xlsx_to_markdown(path):
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        sections = []
        for name in [ws.title for ws in wb.worksheets]:  # chart sheets have no cells
            ws = wb[name]
            sections.append(_sheet_markdown(name, _sheet_rows(ws, path)))
        return "\n\n".join(sections).strip() + "\n"
    finally:
        wb.close()


def _markdown_text(path):
    """Markdown is mostly UTF-8, but Notepad and older editors also save UTF-16 and Windows-1252."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16", errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    return re.sub(r"\r\n?", "\n", text)


def _csv_text(path):
    with open(path, "rb") as f:
        data = f.read()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"      # Excel saves "Unicode Text" as UTF-16
    try:
        return data.decode(encoding)
    except UnicodeDecodeError:
        raise ValueError("could not read the CSV because it is not UTF-8: save it as UTF-8 and try again") from None


def _csv_rows(text):
    """Rows of a CSV, whichever separator it uses. Excel writes semicolons where the comma is the decimal mark."""
    def read(separator):
        # a line with nothing on it is spacing, not a record
        return [row for row in csv.reader(io.StringIO(text, newline=""), delimiter=separator) if row]

    named = re.match(r"sep=([^\r\n])\r?\n", text, re.IGNORECASE)       # a note to Excel, not a row
    if named:
        text = text[named.end():]
        return read(named[1])
    rows = read(",")
    if len({len(row) for row in rows}) == 1 and len(rows[0]) > 1:
        return rows
    for separator in (";", "\t"):
        others = read(separator)
        # every row must agree, or the character is only part of the text
        if others and len(others[0]) > 1 and len({len(row) for row in others}) == 1:
            return others
    return rows


def _load_tabular(path, sheet=""):
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext == "xlsx":
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            target = sheet or wb.worksheets[0].title
            if target in [chart.title for chart in wb.chartsheets]:
                raise ValueError(f"{target!r} is a chart sheet and has no cells to convert")
            ws = wb[target]
            return target, _sheet_rows(ws, path)
        finally:
            wb.close()
    if ext == "csv":
        return "Sheet1", _csv_rows(_csv_text(path))
    return None, None


def _direction(text):
    """The Unicode class that decides which way a letter is read: L, R or AL, EN and AN for numbers, and so on."""
    return next((k for k in map(unicodedata.bidirectional, text) if k not in ("", "NSM", "BN")), "ON")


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


def _misplaced(text):
    return len(MISPLACED.findall(text))


def _as_typed(line, to_the_left):
    """The letters of a line, given from left to right, in the order of typing."""
    kinds = set(map(_direction, line))
    if not kinds.intersection(RIGHT):
        return "".join(line)
    ways = ["".join(_from_the_right(line)), "".join(_from_the_left(line))]
    if not to_the_left:
        ways.reverse()
    return min(ways, key=_misplaced)


def _lines(chars):
    """The letters of every line, from left to right.

    Letters belong together if they stand next to each other at about the same level. The letters of an Urdu word step
    down to the line, so a letter is compared with its neighbours and not with the line. In Nastaliq fonts a step can be
    almost as high as a line, so it only counts between letters that are drawn one after the other.
    """
    chars = sorted(chars, key=_left_edge)
    groups = {id(char): [char] for char in chars}
    levels = {}
    for char in chars:
        size, level = char.height or 1, char.matrix[5]
        for near in [other for step in range(int(level // 5 - size // 5) - 1, int(level // 5 + size // 5) + 2)
                     for other in levels.get(step, ())]:
            step = 0.9 if abs(char.number - near.number) < 3 else 0.5
            large = max(size, near.height)
            if groups[id(char)] is not groups[id(near)] and char.x0 - near.x1 < large and abs(
                    level - near.matrix[5]) < step * large:
                small, group = sorted((groups[id(char)], groups[id(near)]), key=len)
                group += small
                groups.update((id(other), group) for other in small)
        levels.setdefault(level // 5, []).append(char)
    lines = []      # parts of a line that are far from each other, such as the cells of a table
    for group in sorted({id(group): group for group in groups.values()}.values(), key=_level, reverse=True):
        if lines and _level(lines[-1]) - _level(group) < 0.2 * group[0].height:
            lines[-1] += group
        else:
            lines.append(list(group))
    return [sorted(line, key=_left_edge) for line in lines]


def _level(group):
    return Counter(round(char.matrix[5], 1) for char in group).most_common(1)[0][0]


def _left_edge(char):
    """Where a letter starts. The sign in Persian words that parts two letters lies on the one before it."""
    return char.x0 - 0.1 * (unicodedata.category(char.get_text()[0]) == "Cf")


def _once(chars):
    """The letters without those that are drawn again to look bold or to have a shadow.

    A letter next to the same one, as in "all", is no copy: the PDF draws them one after the other, with their full
    width between them.
    """
    kept, places, changes, before = [], {}, 0, None
    for char in chars:
        text, size = char.get_text(), char.height
        changes += text != before
        before = text
        copies = [first for first in places.get(text, ()) if abs(char.x0 - first[0].x0) < 0.15 * size
                  and abs(char.matrix[5] - first[0].matrix[5]) < 0.15 * size
                  and (first[1] < changes - 1 or abs(char.x0 - first[0].x0) < 0.5 * char.width)]
        if copies and text.strip():
            min(copies, key=lambda first: (first[2], abs(char.x0 - first[0].x0)))[2] += 1
        else:
            kept.append(char)
            places.setdefault(text, []).append([char, changes, 0])
    return kept


def _pieces(line, gap):
    """The letters of a line, cut where there is more room before a letter than `gap` allows for it."""
    pieces, reached = [], None
    for char in line:
        if reached is None or char.x0 - reached > gap(char):
            pieces.append([])
        pieces[-1].append(char)
        reached = max(char.x1, reached or char.x1)
    return pieces


def _text(chars, to_the_left):
    """What a piece of a line says. A PDF only tells where each letter is, so the library reads Arabic backwards."""
    # A shape without a name within a word is often the stroke that makes the word longer.
    chars = [char for i, char in enumerate(chars) if not (
        re.fullmatch(r"\(cid:\d+\)", char.get_text()) and 0 < i < len(chars) - 1
        and all(_direction(other.get_text()) in RIGHT for other in (chars[i - 1], chars[i + 1])))]
    letters, marks, said, reached, last = [], [], [], None, None
    # Where the PDF has spaces, a small gap is only the shape of the letters.
    spaced = any(char.get_text() == " " for char in chars)
    for char in chars:
        letter = _letter(char.get_text())
        signs = [unicodedata.category(c) == "Mn" for c in letter]
        if signs and (all(signs) or any(signs) and char.width < 0.1):
            marks.append((char, letter))
        else:
            joined = spaced and last and last.fontname == char.fontname and all(
                _direction(other.get_text()) in RIGHT for other in (last, char))
            if reached is not None and char.x0 - reached > (0.5 if joined else 0.2) * char.height:
                letters.append(None)
                said.append(" ")
            letters.append(char)
            said.append(letter)
            last = char
        reached = max(char.x1, reached or char.x1)
    places = [i for i, letter in enumerate(letters) if letter]
    for mark, sign in marks if places else []:      # vowel signs belong to the letter that they stand on
        middle = (mark.x0 + mark.x1) / 2
        below = min(places, key=lambda i: max(letters[i].x0 - middle, middle - letters[i].x1))
        if mark.get_text() != letters[below].get_text():      # some programs name the letter again for its sign
            said[below] += sign
    text = _as_typed(said, to_the_left)
    if to_the_left and not any(_direction(letter) in RIGHT for letter in said):
        # "1234567 0300" can be a number that is read from the right. The PDF tells, if it draws 0300 first.
        other = "".join(_from_the_right(said))
        drawn = "".join(char.get_text() for char in sorted(chars, key=lambda char: char.number))
        if "".join(drawn.split()) == "".join(other.split()) or _misplaced(other) < _misplaced(text):
            text = other
    return " ".join(text.split())


class _Page:
    """A page with right-to-left text. If most of it is, it is looked at in a mirror, so that it runs to the right."""

    def __init__(self, page, chars):
        kinds = Counter(_direction(char.get_text()) for char in chars)
        self.width, self.height, self.page = page.width, page.height, page
        self.to_the_left = kinds["R"] + kinds["AL"] > kinds["L"]
        self.lines = _lines(chars)

    def pieces(self, gap):
        for line in self.lines:
            pieces = [(_text(piece, self.to_the_left), min(char.x0 for char in piece), max(char.x1 for char in piece))
                      for piece in _pieces(line, gap)]
            bottom, top = min(char.y0 for char in line), max(char.y1 for char in line)
            for text, left, right in pieces:
                if text and self.to_the_left:
                    left, right = self.width - right, self.width - left
                if text:
                    yield text, left, bottom, right, top

    def extract_words(self, **_):
        """The pieces of text as pdfplumber gives them."""
        return [{"text": text, "x0": left, "x1": right, "top": self.height - top, "bottom": self.height - bottom}
                for text, left, bottom, right, top in self.pieces(lambda char: 3)]

    def paragraphs(self):
        """The text column by column. The library finds them from the places of the lines."""
        lines = []
        for text, *box in self.pieces(lambda char: char.height):
            line = LTTextLineHorizontal(LAYOUT.word_margin)
            LTContainer.add(line, LTAnno(text))
            line.set_bbox(tuple(box))
            lines.append(line)
        boxes = list(self.page.group_textlines(LAYOUT, lines))
        number = IndexAssigner()
        for group in self.page.group_textboxes(LAYOUT, boxes):
            group.analyze(LAYOUT)
            number.run(group)
        return "\n".join(box.get_text() for box in sorted(boxes, key=lambda box: box.index))


LAYOUT = LAParams()


class _LetterReader(PDFPageAggregator):
    """Collects the letters of a page.

    Browsers note which letters they draw with some shapes, as many Arabic fonts put a letter together from several.
    The library passes these notes on but does not read them.
    """

    def begin_page(self, page, ctm):
        self.notes = []
        super().begin_page(page, ctm)

    def begin_tag(self, tag, props=None):
        note = props.get("ActualText") if isinstance(props, dict) else None
        self.notes.append((decode_text(note) if isinstance(note, bytes) else "", self.cur_item, len(self.cur_item)))

    def end_tag(self):
        text, item, start = self.notes.pop() if self.notes else ("", None, 0)
        if item is not self.cur_item or text in MIRRORED or not 0 < len(text) < 9:     # long ones can go over lines
            return
        shapes = item._objs[start:]
        if shapes and all(isinstance(shape, LTChar) for shape in shapes):
            char = max(shapes, key=lambda shape: shape.width)
            char._text = text
            char.set_bbox((min(shape.x0 for shape in shapes), char.y0, max(shape.x1 for shape in shapes), char.y1))
            item._objs[start:] = [char]


def _pages_of_letters(pdf):
    """The pages with their letters as they are, before the library puts them together."""
    resources = PDFResourceManager()
    device = _LetterReader(resources, laparams=None)
    interpreter = PDFPageInterpreter(resources, device)
    for page in pdf.pages:
        interpreter.process_page(page.page_obj)
        yield page, device.get_result()


def _letters(item):
    """All letters of a page. Those that say nothing, such as the parts of a letter in some Urdu fonts, are left out."""
    if isinstance(item, LTChar):
        return [item] if item.get_text() > "\x1f" else []
    return [char for part in item for char in _letters(part)] if isinstance(item, LTContainer) else []


def _plain_text(page):
    """The text of a page as the library gives it for pages without tables."""
    def write(item):
        if isinstance(item, LTContainer):
            return "".join(map(write, item)) + "\n" * isinstance(item, LTTextBox)
        return item.get_text() if isinstance(item, LTText) else ""

    page.analyze(LAYOUT)
    return write(page)


def _pdf_markdown(path):
    """Read a PDF with Arabic, Urdu or Hebrew. The library reads all lines from the left, so they come out backwards."""
    pages = []
    with open(path, "rb") as f, open_pdf(io.BytesIO(f.read())) as pdf:
        for page, layout in _pages_of_letters(pdf):
            letters = _letters(layout)
            for number, char in enumerate(letters):
                char.number = number
            chars = [char for char in letters if char.matrix[0] > 0 and char.matrix[1] == 0]
            if any(_direction(char.get_text()) in RIGHT for char in chars):
                seen = _Page(layout, _once(chars))
                text = _extract_form_content_from_words(seen) or seen.paragraphs()
                if len(chars) < len(letters):       # sideways text
                    upright = set(map(id, chars))
                    layout._objs = [char for char in letters if id(char) not in upright]
                    text += "\n" + _plain_text(layout)
            else:
                text = _extract_form_content_from_words(page) or _plain_text(layout)
            page.close()
            pages.append(text.strip())
    return "\n\n".join(filter(None, pages))


def _extract_markdown(src):
    ext = os.path.splitext(src)[1].lower().lstrip(".")
    if ext == "xlsx":
        return _xlsx_to_markdown(src)
    if ext in ("md", "markdown"):
        return _markdown_text(src)
    if ext == "csv":
        _, rows = _load_tabular(src)
        return _rows_to_markdown(rows) + "\n"
    info = None
    if ext in ("html", "htm"):
        with open(src, "rb") as f:
            if f.read(2) == b"<\x00":  # UTF-16 without a byte order mark is otherwise read byte by byte
                info = StreamInfo(charset="utf-16-le")
    res = _converter().convert(src, stream_info=info)
    text = res.text_content or ""
    if ext == "pdf" and any(_direction(letter) in RIGHT for letter in text):
        try:
            text = _merge_partial_numbering_lines(_pdf_markdown(src))
        except ResourceLimitExceeded:
            raise
        except Exception:       # a damaged page: the library has another way to get the text, and that worked
            pass
    return text.strip() + "\n"


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["document"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

    if cap == "document.extract.markdown@1":
        text = _extract_markdown(src)
        max_chars = int(s.get("max_chars", 0))
        if max_chars > 0 and len(text) > max_chars:
            text = text[:max_chars]
        out = os.path.join(out_dir, "document.md")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return {"outputs": {"document": {"path": out, "format": "md",
                                         "props": {"characters": len(text), "lines": text.count("\n")}}}}

    if cap == "document.convert.office-format@1":
        to = str(s.get("to", "csv")).lower()
        sheet_name, rows = _load_tabular(src, s.get("sheet", ""))

        if to == "csv":
            out = os.path.join(out_dir, "converted.csv")
            if rows is None:
                text = _extract_markdown(src)
                rows = [[line] for line in text.splitlines() if line.strip()]
            with open(out, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                for row in rows:
                    writer.writerow([_shown(v) if isinstance(v, datetime.timedelta) else v for v in row])
            return {"outputs": {"document": {"path": out, "format": "csv", "props": {"rows": len(rows)}}}}

        if to == "xlsx":
            out = os.path.join(out_dir, "converted.xlsx")
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = (sheet_name or "Sheet1")[:31]
            if rows is None:
                text = _extract_markdown(src)
                rows = [[line] for line in text.splitlines() if line.strip()]
            for i, row in enumerate(rows, 1):
                for j, value in enumerate(row, 1):
                    cell = ws.cell(i, j)
                    if isinstance(value, str) and len(value) > 32767:
                        raise ValueError(f"Cell {cell.coordinate} exceeds the XLSX limit of 32767 characters")
                    cell.value = value
                    if isinstance(value, str):
                        cell.data_type = "s"
            wb.save(out)
            return {"outputs": {"document": {"path": out, "format": "xlsx", "props": {"rows": len(rows)}}}}

        if to == "json":
            out = os.path.join(out_dir, "converted.json")
            if rows:
                headers = [f"col_{i}" if h in (None, "") else str(h) for i, h in enumerate(rows[0])]
                if len(set(headers)) != len(headers) or any(len(r) > len(headers) for r in rows[1:]):
                    raise ValueError("JSON export requires a unique column name for every column")
                # a short row still has every column, and an empty one is spacing
                records = [dict(zip(headers, list(r) + [None] * (len(headers) - len(r))))
                           for r in rows[1:] if any(v is not None for v in r)]
                payload = {"sheet": sheet_name, "rows": records}
            elif rows is not None:
                payload = {"sheet": sheet_name, "rows": rows}
            else:
                payload = {"markdown": _extract_markdown(src)}
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False, default=_shown)
            return {"outputs": {"document": {"path": out, "format": "json", "props": {"bytes": os.path.getsize(out)}}}}

        if to == "md":
            if os.path.splitext(src)[1].lower() == ".xlsx":
                text = _sheet_markdown(sheet_name, rows).strip() + "\n"
            elif rows is not None:
                text = _rows_to_markdown(rows) + "\n"
            else:
                text = _extract_markdown(src)
            out = os.path.join(out_dir, "converted.md")
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            return {"outputs": {"document": {"path": out, "format": "md", "props": {"characters": len(text)}}}}

        if to == "txt":
            if rows is not None:
                buf = io.StringIO()
                for row in rows:
                    buf.write("\t".join(_one_line(v).replace("\t", " ") for v in row) + "\n")
                text = buf.getvalue()
            else:
                text = _extract_markdown(src)
            out = os.path.join(out_dir, "converted.txt")
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            return {"outputs": {"document": {"path": out, "format": "txt", "props": {"characters": len(text)}}}}

        raise ValueError(f"unsupported output format: {to}")

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'markitdown', "upstream_version": '0.1.10', "bindings": ['document.extract.markdown@1', 'document.convert.office-format@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "markitdown.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
