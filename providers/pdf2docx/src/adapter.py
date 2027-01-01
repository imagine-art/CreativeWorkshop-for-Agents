"""pdf2docx provider: speaks provider-protocol@1 for PDF to editable Word (DOCX) conversion."""
import contextlib
import importlib.metadata
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import unicodedata
import zipfile
from collections import Counter

import fitz
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.run import Run
from pdf2docx import Converter
from pdf2docx.common import constants
from pdf2docx.common import docx as library_docx
from pdf2docx.converter import ConversionException, MakedocxException
from pdf2docx.page.RawPageFactory import RawPageFactory
from pdf2docx.page.RawPageFitz import RawPageFitz
from pdf2docx.text.Lines import Lines
from pdf2docx.text.TextBlock import TextBlock
from pdf2docx.text.TextSpan import TextSpan

PROVIDER = "pdf2docx"
SLANTED = 10  # degrees away from the rest of the page
RIGHT, DOWN, LEFT, UP = range(4)  # reading directions, in quarter turns clockwise
# pdf2docx hands the flags of a piece of text on until it writes the Word file. The lowest bits say bold, italic etc.
IN_RTL_LINE, RTL_WORDS = 1 << 20, 1 << 21
INVISIBLE = 3  # how a PDF says that text is not painted


def _visible_text(page):
    """The page's text blocks, without the invisible text that OCR puts over a scan."""
    flags = fitz.TEXT_MEDIABOX_CLIP | fitz.TEXT_CID_FOR_UNKNOWN_UNICODE
    blocks = []
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        lines = []
        for line in block["lines"]:
            spans = [span for span in line["spans"] if span["chars"]
                     and span["char_flags"] & (fitz.mupdf.FZ_STEXT_FILLED | fitz.mupdf.FZ_STEXT_STROKED)]
            if spans:
                lines.append({**line, "spans": spans})
        if lines:
            blocks.append({**block, "lines": lines})
    return blocks


def _angle(line, rotation):
    """How far a line is turned clockwise on the page as shown, in degrees."""
    x, y = line["dir"]
    return math.degrees(math.atan2(y, x)) + rotation


def _length(line):
    return sum(len(span["chars"]) for span in line["spans"])


def _off_axis(angle):
    return angle - 90 * round(angle / 90)


def _turn_upright(page):
    """Turn a page whose text mostly reads sideways or upside down, so that it becomes normal paragraphs in Word."""
    turns = Counter()
    for block in _visible_text(page):
        for line in block["lines"]:
            turns[round(_angle(line, page.rotation) / 90) % 4] += _length(line)
    if not turns:
        return
    turn, letters = turns.most_common(1)[0]
    # A few words next to a picture, such as a photo credit, say nothing about which way up the picture is.
    if turn != RIGHT and (letters >= 100 or not page.get_images()):
        page.set_rotation((page.rotation - 90 * turn) % 360)


def _blank(span):
    return not any(char["c"].strip() for char in span["chars"])


def _keep_spaces(line):
    """Give spaces between words to the piece of text before them.

    A space in another font than its neighbours is a piece of its own, and pdf2docx leaves out blank pieces. The space
    gets the height of the words, for a larger one would push the lines apart.
    """
    level = abs(line["dir"][0]) > 0.5
    spans, spaces = [], []
    for span in line["spans"]:
        if _blank(span):
            spaces += span["chars"]
            continue
        if spaces and spans:
            words = _box({"spans": spans[-1:]})
            for char in spaces:
                x0, y0, x1, y1 = char["bbox"]
                char["bbox"] = (x0, words.y0, x1, words.y1) if level else (words.x0, y0, words.x1, y1)
            spans[-1] = {**spans[-1], "chars": spans[-1]["chars"] + spaces}
        spans.append(span)
        spaces = []
    line["spans"] = spans or line["spans"]


def _direction(text):
    """The Unicode class that decides which way a letter is read: L, R or AL, EN and AN for numbers, and so on."""
    return next((k for k in map(unicodedata.bidirectional, text) if k not in ("", "NSM", "BN")), "ON")


ARABIC, NUMBER = ("R", "AL"), ("EN", "AN")      # Arabic, Urdu, Hebrew and so on
MIRRORED = dict(zip("()[]{}<>\u00ab\u00bb", ")(][}{><\u00bb\u00ab"))


def _right_to_left(line):
    return any(_direction(char["c"]) in ARABIC for span in line["spans"] for char in span["chars"])


def _letter(text):
    """A letter as it is typed. Fonts have another code for every shape that an Arabic letter takes in a word."""
    if "\ufb00" <= text[:1] <= "\ufdef" or "\ufe70" <= text[:1] <= "\ufefe":
        return unicodedata.normalize("NFKC", text).strip()      # a vowel sign on its own comes with a space
    return text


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


# The functions below put the letters of a line, given as texts from left to right, in the order of typing. They return
# (place in the line, text, whether it belongs to right-to-left words) for every letter.

def _in_pairs(typed):
    """Whether every bracket opens before it closes."""
    depth = 0
    for _, text, _ in typed:
        depth += (text in tuple("([{\u00ab")) - (text in tuple(")]}\u00bb"))
        if depth < 0:
            return False
    return depth == 0


def _from_the_right(line, first=0):
    """The letters of a right-to-left line as they are typed.

    Brackets in it look mirrored. Some programs store how a bracket looks, and others which one it is.
    """
    as_stored, turned = _typed(line, first, {}), _typed(line, first, MIRRORED)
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
            before = next((kind for kind in reversed(kinds[:start]) if kind in ("L", "AN", "bracket", *ARABIC)), "")
            latin = before == "L" and not any(kind in ("AN", *ARABIC) for kind in kinds[start + 1:i])
            kinds[start] = kinds[i] = "L" if latin else "bracket"
    return kinds


def _typed(line, first, mirrored):
    """The letters of a right-to-left line in the order of reading. Numbers and Latin words in it run to the right."""
    kinds = _kinds(line)
    typed, after, end = [], "R", len(line)
    while end:
        start = end - 1
        last, latin = start, []
        while last and kinds[last] == "ET":
            last -= 1
        if kinds[last] in ("L", *NUMBER):
            # 15 belongs to iPhone 15. Arabic digits never belong to a Latin word.
            left = next((i for i in range(last, -1, -1) if kinds[i] in (*ARABIC, "AN", "bracket")), -1) + 1
            latin = [i for i in range(left, last + 1) if kinds[i] == "L"]
            if latin and (kinds[last] != "L" or last == end - 1):
                start, after = latin[0], "L"
                if start > left and kinds[start - 1] in NUMBER:     # 3x
                    start = _number_start(kinds, start, "AL")
            else:
                latin = []
                if last == end - 1 or kinds[last] == "EN" and after != "AL":
                    start = _number_start(kinds, end, after)
        elif kinds[start] in ARABIC:
            after = kinds[start]
        alone = end - start == 1 and not latin
        typed += [(first + i, mirrored.get(line[i], line[i]) if alone else line[i], not latin)
                  for i in range(start, end)]
        end = start
    return typed


def _from_the_left(line):
    """The letters of a left-to-right line as they are typed. Arabic or Hebrew words in it run to the left."""
    kinds = [_direction(text) for text in line]
    arabic = (*ARABIC, "AN")
    typed, start = [], 0
    while start < len(line):
        end = start + 1
        if kinds[start] in arabic:
            stop = next((i for i in range(start, len(line)) if kinds[i] == "L"), len(line))
            end = max(i for i in range(start, stop) if kinds[i] in arabic) + 1
            typed += _from_the_right(line[start:end], start)
        else:
            typed.append((start, line[start], False))
        start = end
    return typed


# A sign that stands before its word, as in ".Name" or "%5", tells that the line was read from the wrong side.
MISPLACED = re.compile(r"(?:^|\s)[.,:;!?\u060c\u061b\u061f\u06d4]|(?:^|[\s(])[%\u066a]\d")


def _misplaced(typed):
    return len(MISPLACED.findall("".join(text for _, text, _ in typed)))


def _move_patterns(pdf, number, matrix):
    """Patterned fills are placed on the page itself, whatever the page sets up before it draws. Move them along.
    Other pages can share them, so this page gets its own."""
    mu = fitz.mupdf
    page = mu.pdf_lookup_page_obj(pdf, number)
    resources = mu.pdf_dict_get_inheritable(page, mu.pdf_new_name("Resources"))
    patterns = mu.pdf_dict_gets(resources, "Pattern")
    if not mu.pdf_dict_len(patterns):
        return
    resources, moved = mu.pdf_copy_dict(resources), mu.pdf_new_dict(pdf, mu.pdf_dict_len(patterns))
    for place in range(mu.pdf_dict_len(patterns)):
        name, pattern = mu.pdf_dict_get_key(patterns, place), mu.pdf_dict_get_val(patterns, place)
        placed = mu.pdf_dict_gets(pattern, "Matrix")
        before = fitz.Matrix(*(mu.pdf_array_get_real(placed, side) for side in range(6))) if mu.pdf_array_len(placed) == 6 \
            else fitz.Matrix(1, 1)
        own = mu.pdf_add_object(pdf, mu.pdf_copy_dict(pattern))
        if mu.pdf_is_stream(pattern):
            mu.pdf_update_stream(pdf, own, mu.pdf_load_raw_stream(pattern), 1)
        mu.pdf_dict_puts(own, "Matrix", mu.pdf_new_matrix(pdf, mu.FzMatrix(*(before * matrix))))
        mu.pdf_dict_put(moved, name, own)
    mu.pdf_dict_puts(resources, "Pattern", moved)
    mu.pdf_dict_puts(page, "Resources", resources)


def _lay_flat(doc, numbers):
    """Draw the turned pages as they are shown, with no rotation left. pdf2docx compares the lines and pictures of a
    page before it turns them with the size of the page after it, so a table lost its borders and its cells."""
    turned = [number for number in numbers if doc[number].rotation]
    if any(next(doc[number].annots(), None) or next(doc[number].widgets(), None) for number in turned):
        doc.bake()      # notes and form fields become part of the page, and turn with it
    pdf = fitz.mupdf.pdf_document_from_fz_document(doc.this)
    for number in turned:
        page = doc[number]
        crop, top = page.cropbox, page.mediabox.y1      # the crop box counts from the top of the media box
        wide, high = crop.width, crop.height
        turn = {90: (0, -1, 1, 0, 0, wide), 180: (-1, 0, 0, -1, wide, high), 270: (0, 1, -1, 0, high, 0)}[page.rotation]
        matrix = fitz.Matrix(1, 0, 0, 1, -crop.x0, crop.y1 - top) * fitz.Matrix(turn)
        # Links can be objects of their own or stand in the list itself, so go through the list.
        notes = fitz.mupdf.pdf_dict_gets(fitz.mupdf.pdf_lookup_page_obj(pdf, number), "Annots")
        for place in range(fitz.mupdf.pdf_array_len(notes)):
            note = fitz.mupdf.pdf_array_get(notes, place)
            sides = fitz.mupdf.pdf_dict_gets(note, "Rect")
            if fitz.mupdf.pdf_array_len(sides) == 4:
                moved = fitz.Rect([fitz.mupdf.pdf_array_get_real(sides, side) for side in range(4)]) * matrix
                fitz.mupdf.pdf_dict_puts(note, "Rect", fitz.mupdf.pdf_new_rect(pdf, fitz.mupdf.FzRect(*moved)))
        # page.rect has the unit of the page worked in already, which the boxes must not hold twice
        width, height = (high, wide) if page.rotation % 180 else (wide, high)
        _move_patterns(pdf, number, matrix)
        contents = doc.get_new_xref()
        doc.update_object(contents, "<<>>")
        doc.update_stream(contents, b"q %f %f %f %f %f %f cm\n" % tuple(matrix) + page.read_contents() + b"\nQ")
        page.set_contents(contents)
        for name in ("MediaBox", "CropBox"):        # both, because a page inherits the box that it does not have
            doc.xref_set_key(page.xref, name, f"[0 0 {width:g} {height:g}]")
        page.set_rotation(0)


class _NoteReader(fitz.mupdf.FzDevice2):
    """Collects the notes about letters, one for every piece of text in the order of drawing.

    Browsers note which letter they draw with some shapes, as many Arabic fonts put a letter together from several.
    """

    def __init__(self):
        super().__init__()
        self.notes, self.open, self.outer = [], [], set()       # `outer` are notes with another one inside
        for name in ("fill_text", "stroke_text", "ignore_text", "begin_metatext", "end_metatext"):
            getattr(self, f"use_virtual_{name}")()

    def begin_metatext(self, _, kind, text):
        if kind == fitz.mupdf.FZ_METATEXT_ACTUALTEXT:
            self.outer |= {(words, number) for other, words, number in self.open if other == kind}
        self.open.append((kind, text, len(self.notes)))

    def end_metatext(self, _):
        self.open.pop()

    def _add(self, text):
        note = next(((words, number) for kind, words, number in reversed(self.open)
                     if kind == fitz.mupdf.FZ_METATEXT_ACTUALTEXT), None)
        piece = text.head
        while piece:
            self.notes.append(note)
            piece = piece.next

    def fill_text(self, _, text, *more):
        self._add(text)

    def stroke_text(self, _, text, *more):
        self._add(text)

    def ignore_text(self, _, text, *more):
        self._add(text)


class _Letter:
    """A letter with its place on the page as shown.

    `points` are the places in the PDF where its shapes start.
    """

    def __init__(self, text, box, size, level, font, points):
        self.text, self.box, self.size, self.level, self.font, self.points = text, box, size, level, font, points
        self.number, self.widest = 0, box.width


def _usable(note):
    """Whether a note tells a letter. Long ones can go over several lines, and damaged ones make no sense."""
    return 0 < len(note) < 9 and note not in MIRRORED and not any(
        c < " " or unicodedata.category(c) == "Cs" for c in note)


def _apart(shapes):
    """Whether the shapes under one note, given as (box, size), are spread too far to be one letter or a short word."""
    size = max(size for _, size in shapes)
    middles = [(box.y0 + box.y1) / 2 for box, _ in shapes]
    boxes = sorted((box.x0, box.x1) for box, _ in shapes)
    reached = boxes[0][1]
    for left, right in boxes:
        if left - reached > 0.5 * size:
            return True
        reached = max(reached, right)
    return max(middles) - min(middles) > 1.1 * size


def _drawn_letters(page):
    """The upright letters of a page in the order of drawing.

    The library's own text leaves some letters out, and does not know the width of others.
    """
    trace = page.get_texttrace()
    reader = _NoteReader()
    fitz.mupdf.fz_run_page(page.this, reader, fitz.mupdf.FzMatrix(), fitz.mupdf.FzCookie())
    fitz.mupdf.fz_close_device(reader)
    # Both list the same pieces of text. Should that change, a note must not get to another letter.
    notes = reader.notes if len(reader.notes) == len(trace) else [None] * len(trace)
    shown = page.rotation_matrix
    turn = fitz.Matrix(shown.a, shown.b, shown.c, shown.d, 0, 0)
    # A note that cannot be used must not cost the letters under it, so this is known before the first one is read.
    shapes = {}
    for text, note in zip(trace, notes):
        if note and text["type"] != INVISIBLE:
            shapes.setdefault(note, []).extend((fitz.Rect(char[3]) * shown, text["size"]) for char in text["chars"])
    useful = {note for note, own in shapes.items() if own and note not in reader.outer
              and _usable(note[0]) and not _apart(own)}
    letters, noted = [], None
    for text, note in zip(trace, notes):
        note = note if note in useful else None
        along = fitz.Point(text["dir"]) * turn
        if text["type"] == INVISIBLE or along.x < 0.9999:
            continue
        for code, glyph, origin, box in text["chars"]:
            name = _letter(chr(code)) if code >= 32 and code != 0xfffd else ""
            box = fitz.Rect(box) * shown
            if glyph < 0 and letters:       # the second letter of a shape such as \u0644\u0627
                if note is None:
                    letters[-1].text += name
                continue
            if note and note == noted:      # another shape of the same letter
                whole = letters[-1].box
                whole.x0, whole.x1 = min(whole.x0, box.x0), max(whole.x1, box.x1)
                letters[-1].points.append(origin)
                if box.width > letters[-1].widest:
                    letters[-1].widest, letters[-1].level = box.width, (fitz.Point(origin) * shown).y
                continue
            noted = note
            words = note[0] if note else name
            letters.append(_Letter(words, box, text["size"], (fitz.Point(origin) * shown).y, text["font"], [origin]))
    for number, letter in enumerate(letters):
        letter.number = number
    return letters


def _place(point):
    return round(point[0], 1), round(point[1], 1)


def _near(places, point):
    """What is kept for a point, or for one that only differs by rounding."""
    x, y = _place(point)
    return next((places[key] for i in (0, -0.1, 0.1) for j in (0, -0.1, 0.1)
                 if (key := (round(x + i, 1), round(y + j, 1))) in places), [])


def _is_sign(letter):
    """Whether this is a vowel sign, which stands on a letter."""
    signs = [unicodedata.category(c) == "Mn" for c in letter.text]
    return all(signs) or any(signs) and letter.box.width < 0.1


def _once(letters):
    """The letters without those that are drawn again to look bold or to have a shadow.

    A letter next to the same one, as in "all", is no copy: the PDF draws them one after the other, with their full
    width between them.
    """
    kept, places, changes, before = [], {}, 0, None
    for letter in letters:
        changes += letter.text != before
        before = letter.text
        near, column = 0.15 * letter.size, int(letter.box.x0 // 10)
        around = int(near // 10) + 1
        copies = [first for i in range(column - around, column + around + 1) for first in places.get((before, i), ())
                  if abs(letter.box.x0 - first[0].box.x0) < near and abs(letter.level - first[0].level) < near
                  and (first[1] < changes - 1 or abs(letter.box.x0 - first[0].box.x0) < 0.5 * letter.box.width)]
        if copies:
            first = min(copies, key=lambda first: (first[2], abs(letter.box.x0 - first[0].box.x0)))
            first[2] += 1
            first[0].points += letter.points
        else:
            kept.append(letter)
            places.setdefault((before, column), []).append([letter, changes, 0])
    return kept


def _left_edge(letter):
    """Where a letter starts. The sign in Persian words that parts two letters lies on the one before it."""
    return letter.box.x0 - 0.1 * (unicodedata.category(letter.text[0]) == "Cf")


def _rows(letters, rules):
    """Letters that stand next to each other at about the same level, from left to right.

    The letters of an Urdu word step down to the line, so a letter is compared with its neighbours and not with the
    line. In Nastaliq fonts a step can be almost as high as a line, so it only counts between letters that are drawn one
    after the other.
    """
    letters = sorted(letters, key=_left_edge)
    groups = {id(letter): [letter] for letter in letters}
    levels, largest = {}, max((letter.size for letter in letters), default=0)
    for letter in letters:
        size, level = letter.size, letter.level
        for near in [other for step in range(int(level // 5 - size // 5) - 1, int(level // 5 + size // 5) + 2)
                     for other in levels.get(step, ())]:
            step = 0.9 if abs(letter.number - near.number) < 3 else 0.5
            large = max(size, near.size)
            if groups[id(letter)] is not groups[id(near)] and letter.box.x0 - near.box.x1 < large and abs(
                    level - near.level) < step * large and not _ruled(near.box, letter.box, rules):
                small, group = sorted((groups[id(letter)], groups[id(near)]), key=len)
                group += small
                groups.update((id(other), group) for other in small)
        beside = [other for other in levels.get(level // 5, ()) if letter.box.x0 - other.box.x1 < largest]
        levels[level // 5] = [*beside, letter]
    return [sorted(group, key=_left_edge) for group in {id(group): group for group in groups.values()}.values()]


def _ruled(box, other, rules):
    """Whether a line is drawn between two boxes that stand next to each other, such as the border of a table."""
    y = (max(box.y0, other.y0) + min(box.y1, other.y1)) / 2
    left, right = (box.x0 + box.x1) / 2, (other.x0 + other.x1) / 2
    return any(rule.y0 <= y <= rule.y1 and rule.x1 - rule.x0 < 1 and min(left, right) < rule.x0 < max(left, right)
               for rule in rules)


def _spaced(row):
    """The letters of a row with their vowel signs, and with spaces where the PDF only has gaps."""
    letters, signs, reached = [], [], None
    spaced = any(letter.text == " " for letter in row)
    for letter in row:
        if _is_sign(letter):
            signs.append(letter)
            continue
        if reached is not None:
            # Where the PDF has spaces, a small gap is only the shape of the letters.
            joined = spaced and letters[-1].font == letter.font and all(
                _direction(other.text) in ARABIC for other in (letters[-1], letter))
            if letter.box.x0 - reached > (0.5 if joined else 0.2) * letter.size and " " not in (
                    letters[-1].text, letter.text):
                box = fitz.Rect(reached, letter.box.y0, letter.box.x0, letter.box.y1)
                letters.append(_Letter(" ", box, letter.size, letter.level, letter.font, letter.points))
        letters.append(letter)
        reached = max(letter.box.x1, reached or letter.box.x1)
    places = [letter for letter in letters if unicodedata.category(letter.text[0])[0] == "L"]
    for sign in signs if places else []:      # vowel signs belong to the letter that they stand on
        middle = (sign.box.x0 + sign.box.x1) / 2
        below = min(places, key=lambda letter: max(letter.box.x0 - middle, middle - letter.box.x1))
        if sign.text != below.text:     # some programs name the letter again for its sign
            below.text += sign.text
    return letters


def _line(row, typed, spans, shown, to_the_left):
    """A line for pdf2docx with these letters in the order of typing. `spans` are the pieces of text they come from."""
    parts, before, spaces = [], None, []
    for place, text, right_to_left in typed:
        letter = row[place]
        span, height = spans[id(letter)]
        box = fitz.Rect(letter.box.x0, letter.level - height[0], letter.box.x1, letter.level + height[1]) * ~shown
        char = {"c": text, "bbox": tuple(box), "origin": letter.points[0]}
        if text == " ":
            spaces.append(char)     # pdf2docx leaves out a piece of text that is only a space
            continue
        if before is None or before[1] != right_to_left or before[0] != id(span):
            if before and before[1] == right_to_left:
                parts[-1]["chars"] += spaces
                spaces = []
            flags = span["flags"] | IN_RTL_LINE * to_the_left | RTL_WORDS * right_to_left
            parts.append({**span, "flags": flags, "chars": []})
            before = id(span), right_to_left
        parts[-1]["chars"] += [*spaces, char]
        spaces = []
    return parts


def _texts(block):
    return (char["c"] for line in block["lines"] for span in line["spans"] for char in span["chars"])


def _mostly_latin(texts):
    kinds = Counter(map(_direction, texts))
    return kinds["L"] > kinds["R"] + kinds["AL"]


def _in_reading_order(rows, shown, latin, edges):
    """Lines for pdf2docx from the rows of a paragraph or a cell."""
    ways = [_ways(row) for row, _, _ in rows]
    # A line alone may not show which way it is read, so the lines of a paragraph decide together.
    wrong = [sum(map(_misplaced, way)) for way in zip(*ways)]
    if wrong[0] == wrong[1] and not latin and _mostly_latin(letter.text for row, _, _ in rows for letter in row):
        # English lines with a few Arabic words start at the left edge and end before the right one.
        left, right = min(row[0].box.x0 for row, _, _ in rows), max(row[-1].box.x1 for row, _, _ in rows)
        latin = left - edges[0] < rows[0][0][0].size < edges[1] - right
    to_the_left = wrong[0] < wrong[1] or wrong[0] == wrong[1] and not latin
    lines = []
    for (row, pieces, home), (right, left) in zip(rows, ways):
        if not any(letter.text.strip() for letter in row):
            continue
        spans, last = {}, home
        for letter in row:
            last = pieces.get(id(letter)) or last
            _, _, span, char = last
            box, level = fitz.Rect(char["bbox"]) * shown, (fitz.Point(char["origin"]) * shown).y
            spans[id(letter)] = span, (level - box.y0, box.y1 - level)
        if any(_direction(letter.text) in ARABIC for letter in row):
            from_right = to_the_left
        else:
            from_right = not latin and _misplaced(right) < _misplaced(left)
        lines.append({**home[1], "spans": _line(row, right if from_right else left, spans, shown, from_right)})
    return lines


def _ways(row):
    """The letters of a row in the order of typing, if it is read from the right and if it is read from the left."""
    texts = [letter.text for letter in row]
    return _from_the_right(texts), _from_the_left(texts)


def _box(line):
    box = fitz.Rect(line["spans"][0]["chars"][0]["bbox"])
    for span in line["spans"]:
        for char in span["chars"]:
            box |= fitz.Rect(char["bbox"])
    return box


def _middle(box):
    return (box.tl + box.br) / 2


def _straighten(line, tilt, angle, middle):
    """Turn a line back by its tilt around a point, and give each letter an upright box again.

    PDF readers report the box around a tilted letter, which is larger than the letter.
    """
    back = fitz.Matrix(-tilt)
    direction = math.radians(angle - tilt)
    along = fitz.Point(round(math.cos(direction)), round(math.sin(direction)))
    up = fitz.Point(along.y, -along.x)
    cos, sin = math.cos(math.radians(tilt)), abs(math.sin(math.radians(tilt)))
    for span in line["spans"]:
        top, bottom = span["ascender"] * span["size"], span["descender"] * span["size"]
        for char in span["chars"]:
            origin = (fitz.Point(char["origin"]) - middle) * back + middle
            outer = fitz.Rect(char["bbox"])
            width = max(0.1, ((outer.width if along.x else outer.height) - (top - bottom) * sin) / cos)
            char["origin"] = tuple(origin)
            char["bbox"] = tuple(fitz.Rect(origin + up * top, origin + up * top).include_point(
                origin + along * width + up * bottom))


def _half_turn(lines):
    """Turn lines that belong together upside down, so that they keep their order."""
    box = _box(lines[0])
    for line in lines[1:]:
        box |= _box(line)
    double = box.tl + box.br
    for line in lines:
        for span in line["spans"]:
            for char in span["chars"]:
                x0, y0, x1, y1 = char["bbox"]
                char["bbox"] = (double.x - x1, double.y - y1, double.x - x0, double.y - y0)


def _rules(page):
    """The straight lines drawn on a page, such as the borders of a table."""
    rules = []
    for drawing in page.get_cdrawings():
        for item in drawing["items"]:
            if item[0] == "l":
                rules.append(fitz.Rect(item[1], item[1]).include_point(item[2]))
            elif item[0] == "re":
                x0, y0, x1, y1 = item[1]
                rules += [fitz.Rect(x0, y0, x1, y0), fitz.Rect(x0, y1, x1, y1),
                          fitz.Rect(x0, y0, x0, y1), fitz.Rect(x1, y0, x1, y1)]
    return rules


def _belong_together(line, other, rules):
    """Whether two lines follow each other closely, with no table border between them."""
    a, b = _box(line), _box(other)
    gap = max(max(a.x0, b.x0) - min(a.x1, b.x1), max(a.y0, b.y0) - min(a.y1, b.y1))
    if gap > line["spans"][0]["size"] / 2:
        return False
    path = fitz.Rect(_middle(a), _middle(a)).include_point(_middle(b))
    return not any(rule.x0 <= path.x1 and rule.x1 >= path.x0 and rule.y0 <= path.y1 and rule.y1 >= path.y0
                   for rule in rules)


class _Page(RawPageFitz):
    """pdf2docx keeps only the lines that run exactly to the right or upwards, so all others are turned first."""

    def _preprocess_text(self, **settings):
        page = self.page_engine
        blocks, rotation = _visible_text(page), page.rotation
        tilts = Counter()
        for block in blocks:
            for line in block["lines"]:
                tilts[round(_off_axis(_angle(line, rotation)), 2)] += _length(line)
        page_tilt = tilts.most_common(1)[0][0] if tilts else 0
        turned, slanted, upright = {DOWN: [], LEFT: []}, [], set()
        for block in blocks:
            for line in block["lines"]:
                angle = _angle(line, rotation)
                tilt = _off_axis(angle - page_tilt) + page_tilt
                if abs(tilt - page_tilt) > SLANTED:
                    slanted.append((block, line, angle))
                    continue
                if abs(tilt) < 1e-6 and round(angle / 90) % 4 == RIGHT:
                    upright.add(id(line))
                if abs(tilt) > 1e-6:
                    level = abs(tilt - page_tilt) < 0.05
                    around = page.rect * page.derotation_matrix if level else _box(line)
                    _straighten(line, tilt, angle - rotation, _middle(around))
                turn = round((angle - tilt) / 90) % 4
                if turn in turned:
                    turned[turn].append(line)
                self._point(line, UP if turn in (DOWN, UP) else RIGHT)
        self._turn_back(turned)
        self._keep_slanted(blocks, slanted)
        self._read_from_the_right(blocks, upright)
        for block in blocks:
            for line in block["lines"]:
                _keep_spaces(line)
                for span in line["spans"]:
                    span["bbox"] = tuple(_box({"spans": [span]}))
        return [block for block in blocks if block["lines"]]

    def _point(self, line, turn):
        """Set the reading direction. pdf2docx adds the rotation of the page to it."""
        turn -= self.page_engine.rotation // 90
        line["dir"] = ((1, 0), (0, 1), (-1, 0), (0, -1))[turn % 4]

    def _turn_back(self, turned):
        rules = _rules(self.page_engine) if any(turned.values()) else []
        for lines in turned.values():
            group = []
            for line in lines:
                if group and not _belong_together(group[-1], line, rules):
                    _half_turn(group)
                    group = []
                group.append(line)
            if group:
                _half_turn(group)

    def _read_from_the_right(self, blocks, upright):
        """Put lines with right-to-left letters in the order of typing. The library mixes up their words."""
        shown, letters = self.page_engine.rotation_matrix, _drawn_letters(self.page_engine)
        # Not from the library's lines: of a phrase with one note, it can keep nothing but the full stop.
        if not any(_direction(letter.text) in ARABIC for letter in letters) and not any(
                id(line) in upright and _right_to_left(line) for block in blocks for line in block["lines"]):
            return
        named, known = {}, {}       # letters and the library's lines by their places
        for letter in letters:
            for point in letter.points:
                named.setdefault(_place(point), []).append(letter)
        texts = []
        for block in blocks:
            for line in block["lines"]:
                for span in line["spans"]:
                    for char in span["chars"]:
                        texts.append(char["c"])
                        if char.get("synthetic"):
                            continue
                        # the library turns brackets near right-to-left words
                        drawn = [letter.text for letter in _near(named, char["origin"])]
                        if MIRRORED.get(char["c"]) in drawn and char["c"] not in drawn:
                            char["c"] = MIRRORED[char["c"]]
                        if id(line) in upright:
                            known.setdefault(_place(char["origin"]), []).append((block, line, span, char))
        for letter in letters:
            if not letter.text:     # the library may still know a sign for a letter without a name
                signs = [char["c"] for *_, char in _near(known, letter.points[0]) if char["c"] >= " "]
                letter.text = signs[0] if signs else ""
        letters = [letter for letter in letters if letter.text]
        for letter in letters:      # a PDF can give letters other widths than their font does
            widths = [(fitz.Rect(char["bbox"]) * shown).width for *_, char in _near(known, letter.points[0])
                      if len(letter.points) == 1 and _letter(char["c"]) == letter.text]
            if widths and max(widths) > 0.1:
                letter.box.x1 = letter.box.x0 + max(widths)
        rules = [rule * shown for rule in _rules(self.page_engine)]
        rows = []
        for row in _rows(_once(letters), rules):
            pieces = {id(letter): next((piece for point in letter.points for piece in _near(known, point)), None)
                      for letter in row}
            if any(pieces.values()):
                rows.append((row, pieces))
        # Text that a PDF only uses to cut out a picture is not among the drawn letters. It stays as it is.
        found = {id(piece[1]) for row, _ in rows for letter in row for point in letter.points
                 for piece in _near(known, point)}
        upright = upright & found
        if not upright:
            return
        latin = _mostly_latin(texts)
        moved, count = set(), -1
        for block in blocks:
            own = not _mostly_latin(_texts(block))
            for line in block["lines"]:
                signs = not latin and MISPLACED.search("".join(_texts({"lines": [line]})))
                if id(line) in upright and (own or signs or _right_to_left(line)):
                    moved.add(id(line))
        while len(moved) > count:      # lines can go through several cells, and cells can have parts of several lines
            count = len(moved)
            for row, pieces in rows:
                ids = {id(piece[1]) for piece in pieces.values() if piece}
                if ids & moved or any(_direction(letter.text) in ARABIC for letter in row):
                    moved |= ids
        paragraphs = {}
        for row, pieces in rows:
            home = next(piece for piece in pieces.values() if piece)
            if id(home[1]) in moved:
                y = (row[0].box.y0 + row[0].box.y1) / 2
                in_table = any(rule.x1 - rule.x0 < 1 and rule.y0 <= y <= rule.y1 for rule in rules)
                key = id(row) if in_table else id(home[0])
                paragraphs.setdefault(key, (home[0], []))[1].append((_spaced(row), pieces, home))
        for block in blocks:
            block["lines"] = [line for line in block["lines"] if id(line) not in moved]
        edges = min(row[0].box.x0 for row, _ in rows), max(row[-1].box.x1 for row, _ in rows)
        for block, own in paragraphs.values():
            block["lines"] += _in_reading_order(own, shown, latin, edges)

    def _keep_slanted(self, blocks, slanted):
        """Level slanted labels. One lying across other text, such as a watermark, would break that text up."""
        rotation = self.page_engine.rotation
        ids = {id(line) for _, line, _ in slanted}
        taken = [_box(line) for block in blocks for line in block["lines"] if id(line) not in ids]
        for block, line, angle in slanted:
            _straighten(line, angle, angle - rotation, _middle(_box(line)))
            box = _box(line)
            if any(box.intersects(other) for other in taken):
                block["lines"] = [kept for kept in block["lines"] if kept is not line]
            else:
                taken.append(box)
                self._point(line, RIGHT)


RawPageFactory.MAP["PYMUPDF"] = _Page
constants.SENTENCE_END_PUNC += "\u06d4\u061f"      # the full stop of Urdu and the question mark of Arabic


def _to_the_left(lines):
    """Whether most of these lines are read from right to left."""
    votes = Counter()
    for line in lines:
        for span in line.spans:
            if isinstance(span, TextSpan):
                votes[bool(span.flags & IN_RTL_LINE)] += len(span.text.strip())
    return votes[True] > votes[False]


def _beside(box, other):
    """Whether two boxes stand next to each other. The lines of tall letters can overlap."""
    return box.x1 < other.x0 + 1 or other.x1 < box.x0 + 1


class _Lines:
    """What pdf2docx does with lines, also for right-to-left ones. It only knows lines that run to the right."""

    split_vertically_by_text = Lines.split_vertically_by_text
    adjust_last_word = Lines.adjust_last_word

    def split_into_paragraphs(self, *args):
        """A paragraph has one direction in Word, so another one starts where the direction changes."""
        paragraphs = _Lines.split_vertically_by_text(self, *args)
        if not any(_to_the_left([line]) for line in self):
            return paragraphs
        parts = []
        for paragraph in paragraphs:
            side = None
            for row in sorted(paragraph.group_by_physical_rows(), key=lambda row: row.bbox.y0):
                row.sort_in_line_order()
                if side != _to_the_left(row):
                    side = _to_the_left(row)
                    parts.append(Lines())
                parts[-1].extend(row)
        return parts

    def add_spaces(self, *args):
        """Put a space between the last word of a line and the first one of the next, which it only does in English."""
        _Lines.adjust_last_word(self, *args)
        for line, following in zip(self, self[1:]):
            ends = [span for span in (line.spans[-1], following.spans[0]) if isinstance(span, TextSpan) and span.chars]
            if len(ends) == 2 and any(span.flags & RTL_WORDS for span in ends) and not (
                    line.in_same_row(following) and _beside(line.bbox, following.bbox)):
                last = ends[0].chars[-1]
                if last.c.strip() and ends[1].chars[0].c.strip():
                    last.c += " "


class _TextBlock:
    parse_horizontal_spacing = TextBlock.parse_horizontal_spacing
    make_docx = TextBlock.make_docx

    def set_horizontal_spacing(self, bbox, *args):
        """In a right-to-left paragraph Word measures from the right edge, so work out its spacing in a mirror."""
        lines = list(self.lines)
        if not self.is_horizontal_text or not _to_the_left(lines):
            return _TextBlock.parse_horizontal_spacing(self, bbox, *args)
        boxes = [(item, fitz.Rect(item.bbox)) for item in (self, *lines)]
        edges = bbox[0] + bbox[2]
        ordered = []
        for row in sorted(self.lines.group_by_physical_rows(), key=lambda row: row.bbox.y0):
            ordered += sorted(row, key=lambda line: -line.bbox.x1)
        self.lines.reset(ordered)
        for item, box in boxes:
            item.update_bbox((edges - box.x1, box.y0, edges - box.x0, box.y1))
        _TextBlock.parse_horizontal_spacing(self, bbox, *args)
        for item, box in boxes:
            item.update_bbox(box)

    def write(self, paragraph):
        _TextBlock.make_docx(self, paragraph)
        if self.is_horizontal_text and _to_the_left(self.lines):
            settings = paragraph._p.get_or_add_pPr()
            following = [qn(f"w:{name}") for name in ("adjustRightInd", "snapToGrid", "spacing", "ind",
                                                      "contextualSpacing", "jc", "textDirection", "rPr", "sectPr")]
            place = next((i for i, item in enumerate(settings) if item.tag in following), len(settings))
            settings.insert(place, OxmlElement("w:bidi"))
        return paragraph


class _TextSpan:
    split = TextSpan.split
    set_text_format = TextSpan._set_text_format

    def split_by_shape(self, *args):
        spans = _TextSpan.split(self, *args)
        if self.flags & RTL_WORDS and len(spans) > 1:      # the first letters are on the right
            for span in spans:
                span.update_bbox(span.cal_bbox())
        return spans

    def format(self, run):
        """Word has settings of their own for the font, size and weight of right-to-left letters."""
        _TextSpan.set_text_format(self, run)
        if not self.flags & RTL_WORDS:
            return
        run.font.rtl = True
        for inner in run._r.iter(qn("w:r")):
            Run(inner, run._parent).font.rtl = True
        run.font.cs_bold, run.font.cs_italic = run.font.bold, run.font.italic
        settings = run._r.rPr
        settings.rFonts.set(qn("w:cs"), self.font)
        size = OxmlElement("w:szCs")
        size.set(qn("w:val"), settings.find(qn("w:sz")).get(qn("w:val")))
        settings.find(qn("w:sz")).addnext(size)


Lines.split_vertically_by_text = _Lines.split_into_paragraphs
Lines.adjust_last_word = _Lines.add_spaces
TextBlock.parse_horizontal_spacing = _TextBlock.set_horizontal_spacing
TextBlock.make_docx = _TextBlock.write
TextSpan.split = _TextSpan.split_by_shape
TextSpan._set_text_format = _TextSpan.format


def _add_hyperlink(paragraph, url, text):
    """Add a link to a paragraph and return its text, to be formatted.

    pdf2docx puts the link inside a piece of text, where Word files cannot have one, so its words do not show.
    """
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    link.set(qn("w:history"), "1")
    paragraph._p.append(link)
    run = Run(OxmlElement("w:r"), paragraph)
    link.append(run._r)
    run.text = text
    return run


def convert_pdf_to_docx(inp, s, out_dir):
    start_page = int(s.get("start_page", 0))
    end_page = int(s.get("end_page", 0))
    out = os.path.join(out_dir, "document.docx")
    # Redirect library progress logs off stdout so JSON-RPC stdio stays clean.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cv = Converter(inp)
        try:
            if cv.fitz_doc.needs_pass:
                raise ValueError("this PDF is password-protected. Run document.pdf.decrypt on it first")
            end = end_page if end_page > 0 else None
            pages = len(cv.fitz_doc)
            if not range(pages)[start_page:end]:
                raise ValueError(f"start_page {start_page} and end_page {end_page} select nothing from a "
                                 f"{pages}-page PDF: start_page counts from 0 and end_page is not included")
            for number in range(pages)[start_page:end]:
                _turn_upright(cv.fitz_doc[number])
            _lay_flat(cv.fitz_doc, range(pages)[start_page:end])
            # by default a page that fails is left out without a word
            original = library_docx.add_hyperlink
            try:
                library_docx.add_hyperlink = _add_hyperlink
                cv.convert(out, start=start_page, end=end, ignore_page_error=False)
            finally:
                library_docx.add_hyperlink = original
            _undate_parts(out)
        except (ConversionException, MakedocxException) as exc:
            raise ValueError(f"{exc}. Use start_page and end_page to convert the other pages") from exc
        finally:
            cv.close()
    return {"document": {"path": out, "format": "docx",
                         "props": {"format": "docx", "bytes": os.path.getsize(out)}}}


def _undate_parts(path):
    """Word files are ZIP archives, and every part was stamped with the time it was written."""
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as tmp:
        dest = os.path.join(tmp, "document.docx")
        with zipfile.ZipFile(path) as src, zipfile.ZipFile(dest, "w") as dst:
            for info in src.infolist():
                part = zipfile.ZipInfo(info.filename)
                part.compress_type, part.external_attr = info.compress_type, info.external_attr
                with src.open(info) as source, dst.open(part, "w") as target:
                    shutil.copyfileobj(source, target)
        os.replace(dest, path)


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "document.convert.pdf-to-docx":
        raise LookupError(cap)
    return {"outputs": convert_pdf_to_docx(params["inputs"]["document"]["path"],
                                           params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("pdf2docx")
    except Exception:
        ver = "0.5.13"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["document.convert.pdf-to-docx@1"]}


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
            resp = _error(rid, "provider.unsupported", f"pdf2docx does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid PDF")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
