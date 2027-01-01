"""PyMuPDF provider: speaks provider-protocol@1 for permanent PDF redaction."""
import csv
import functools
import hashlib
import html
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
import zlib
from collections import Counter
from pathlib import PureWindowsPath
from urllib.parse import unquote, unquote_plus

import fitz
import pymupdf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deep_gray  # noqa: E402
import table_of_contents  # noqa: E402
from fitz import mupdf
from PIL import Image, ImageChops, ImageCms, ImageFilter, ImageMath, ImageOps, ImageSequence, ImageStat

PROVIDER = "pymupdf"
fitz.set_messages(stream=sys.stderr)    # MuPDF prints warnings about damaged files, which must not mix with the replies


def _parse_rgb(hex_color):
    h = str(hex_color or "#000000").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        raise ValueError(f"fill must be a hex colour such as #000000, got {hex_color!r}")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _drop(first, delete, match):
    """Delete every annotation or form field in the chain that matches, returning how many."""
    item, dropped = first, 0
    while item:
        if match(item):
            item, dropped = delete(item), dropped + 1
        else:
            item = item.next
    return dropped


def _clear_value(doc, xref):
    """Empty a form field's value, including on parent fields that outlive the deleted widget."""
    visited = set()
    while xref and xref not in visited:
        visited.add(xref)
        for key in ("V", "DV", "RV", "Opt", "TU"):
            if doc.xref_get_key(xref, key)[0] != "null":
                doc.xref_set_key(xref, key, "null")
        kind, value = doc.xref_get_key(xref, "Parent")
        xref = int(value.split()[0]) if kind == "xref" else 0


def _texts(obj, seen):
    """Every piece of text in a PDF object and what it refers to, stopping at pages, notes and form fields."""
    number = mupdf.pdf_to_num(obj)
    if number in seen:
        return
    if number:
        seen.add(number)
    if mupdf.pdf_is_string(obj):
        yield mupdf.pdf_to_text_string(obj)
    elif mupdf.pdf_is_array(obj):
        for i in range(mupdf.pdf_array_len(obj)):
            yield from _texts(mupdf.pdf_array_get(obj, i), seen)
    elif mupdf.pdf_is_dict(obj):
        if any(mupdf.pdf_dict_gets(obj, key).m_internal for key in ("Parent", "Rect", "MediaBox", "FT")):
            return
        if mupdf.pdf_is_stream(obj):   # a long script is stored as a stream
            yield mupdf.pdf_load_stream(obj).fz_buffer_extract().decode("latin-1")
        for i in range(mupdf.pdf_dict_len(obj)):
            value = mupdf.pdf_dict_get_val(obj, i)
            if mupdf.pdf_is_name(value) and mupdf.pdf_to_name(mupdf.pdf_dict_get_key(obj, i)) == "D":
                yield mupdf.pdf_to_name(value)
            else:
                yield from _texts(value, seen)


def _target_texts(obj):
    """What a link or bookmark says and where it leads, also decoded: an address may be written jane%20roe or jane+roe."""
    seen, found = set(), []
    for key in ("A", "PA", "AA", "Dest", "Contents"):
        value = mupdf.pdf_dict_gets(obj, key)
        if value.m_internal:
            found += [mupdf.pdf_to_name(value)] if mupdf.pdf_is_name(value) else _texts(value, seen)
    return found + [decode(text) for text in found for decode in (unquote, unquote_plus)]


def _drop_links(pdf, page, mentions):
    """Delete the links that mention a term, returning how many. page.delete_link skips links written inside the page."""
    annots, dropped = mupdf.pdf_dict_gets(mupdf.pdf_load_object(pdf, page.xref), "Annots"), 0
    for i in reversed(range(mupdf.pdf_array_len(annots))):
        link = mupdf.pdf_array_get(annots, i)
        if mupdf.pdf_to_name(mupdf.pdf_dict_gets(link, "Subtype")) == "Link" and mentions(*_target_texts(link)):
            # Empty it as well: the structure of a tagged PDF can still refer to the link.
            while mupdf.pdf_dict_len(link):
                mupdf.pdf_dict_del(link, mupdf.pdf_dict_get_key(link, 0))
            mupdf.pdf_array_delete(annots, i)
            dropped += 1
    return dropped


# Programs swap these for what was typed: O'Brien becomes O\u2019Brien, and a phone number gets a longer dash.
SAME_CHARACTER = {**dict.fromkeys("\u2018\u2019\u201a\u201b\u2032\u00b4`\u02bc", "'"), **dict.fromkeys("\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb", '"'),
                  **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")}
UNSEEN = set("\u00ad\u200b\u200c\u200d\u200e\u200f\u2060\ufeff")


@functools.lru_cache(maxsize=None)
def _letters(character):
    """What a character says, however it is written: ligatures, accents, quotes, dashes and spaces have many forms."""
    if character in UNSEEN:
        return ""
    if character.isspace():
        return " "
    character = SAME_CHARACTER.get(character, character)
    # A small raised 2 or a half is not the same as the digits in it.
    form = "NFD" if unicodedata.decomposition(character).startswith(("<super>", "<sub>", "<fraction>")) else "NFKD"
    return "".join(SAME_CHARACTER.get(c, c) for c in unicodedata.normalize(form, character).casefold())


def _plain_text(text):
    return re.sub(" +", " ", "".join(map(_letters, text)))


# Jose is not a part of José.
WHOLE_LETTER = "(?![\u0300-\u036f])"


def _pattern(term):
    """Match a term also where a line ends inside it: _read writes \r after a line that was full, and \n after others."""
    words = []
    for word in _plain_text(term).split():
        pattern = re.escape(word[0])
        for before, after in zip(word, word[1:]):
            if before == "-":
                pattern += r"(?: ?[\n\r])?"
            elif len(word) >= 8 or min(before, after) >= "\u2e80":
                # A long address or number, and Chinese or Japanese, goes on in the next line without a hyphen.
                pattern += r"(?:-? ?\r|- ?\n)?" if before.isalpha() and after.isalpha() else r"(?: ?\r)?"
            elif before.isalpha() and after.isalpha():
                pattern += r"(?:- ?[\n\r])?"
            pattern += re.escape(after)
        words.append(pattern)
    return re.compile(r"[ \n\r]+".join(words) + WHOLE_LETTER) if words else None


def _breaks(block):
    """What follows each line of a block: \r if the next letter had no room in it, so not after a cell or a list entry."""
    spans = []
    for line in block:
        (right, down), letters = line["dir"], [c["bbox"] for span in line["spans"] for c in span["chars"] if not c["c"].isspace()]
        # How far the first letter, the last one and the whole line reach along the line, and how far down it is.
        along = [sorted((x0 * right + y0 * down, x1 * right + y1 * down)) for x0, y0, x1, y1 in letters]
        spans.append((len(along), along[0], max(end for _, end in along),
                      letters[0][1] * right - letters[0][0] * down) if along else None)
    edge = max((span[2] for span in spans if span), default=0)
    for span, following in zip(spans, [*spans[1:], None]):
        if not span or not following or span[0] < 8:
            yield "\n"
            continue
        start, end = following[1]
        yield "\r" if following[3] > span[3] and start < span[2] and span[2] + end - start > edge - 0.5 else "\n"


def _read(page):
    """The text of a page, also outside the visible area, and the place of every letter in it."""
    text = page.get_textpage(clip=fitz.INFINITE_RECT(), flags=(fitz.TEXTFLAGS_SEARCH | fitz.TEXT_IGNORE_ACTUALTEXT) & ~fitz.TEXT_MEDIABOX_CLIP)
    said, places = [], []
    for block in page.get_text("rawdict", textpage=text)["blocks"]:
        lines = block.get("lines", ())
        for line, after in zip(lines, _breaks(lines)):
            # A soft hyphen is invisible inside a word. At a line break it
            # marks a split word even on a short line. Keep its box too.
            last = next((char for span in reversed(line["spans"]) for char in reversed(span["chars"])
                         if char["c"] == "\u00ad" or _letters(char["c"]).strip()), None)
            for char in (char for span in line["spans"] for char in span["chars"]):
                plain = "-" if char is last and char["c"] == "\u00ad" else _letters(char["c"])
                if plain != " " or said and said[-1] not in " \n\r":
                    said += plain
                    places += [char["bbox"]] * len(plain)
            said.append(after)
            places.append(None)
    return text, "".join(said), places


def _find(page, term, read):
    """Where the page says a term."""
    text, said, places = read
    hits = page.search_for(term, textpage=text)
    pattern = _pattern(term)
    for match in pattern.finditer(said) if pattern else ():
        row = None
        for place in [*places[match.start():match.end()], None]:
            if place is not None:
                row = fitz.Rect(place) if row is None else row | place
            elif row is not None:
                if not any(hit.contains(row + (0.1, 0.1, -0.1, -0.1)) for hit in hits):
                    hits.append(row)
                row = None
    return hits


def _remove_words(page, hits, places, fill):
    """Cover the words and remove them, but not the letters of the lines around them.

    MuPDF removes every letter that a box touches, and the boxes of letters overlap when lines are close. So the
    letters go with a spot in the middle of each. Pictures and drawings go below the whole box.
    """
    if next(page.annots(types=[fitz.PDF_ANNOT_REDACT]), None):
        page.apply_redactions()  # Marks that somebody else left in the file go with all that is below them.
    for hit in hits:
        page.add_redact_annot(hit, fill=fill)
    page.apply_redactions(text=fitz.PDF_REDACT_TEXT_NONE)
    letters = [((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 10, (y1 - y0) / 10) for x0, y0, x1, y1 in filter(None, places)]
    for left, top, right, bottom in hits:
        spots = [(x - w, y - h, x + w, y + h) for x, y, w, h in letters if left <= x <= right and top <= y <= bottom]
        strip = [side(numbers) for side, numbers in zip((min, min, max, max), zip(*spots))]
        # One strip does for a straight word.
        if spots and min(strip[2] - strip[0], strip[3] - strip[1]) < 0.5 * min(right - left, bottom - top):
            spots = [strip]
        for spot in spots:
            page.add_redact_annot(spot, fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)


def _stream_mentions(obj, mentions):
    if mupdf.pdf_is_array(obj):     # a form's XML may come in parts
        return any(_stream_mentions(mupdf.pdf_array_get(obj, i), mentions) for i in range(mupdf.pdf_array_len(obj)))
    if not mupdf.pdf_is_stream(obj):
        return False
    data = mupdf.pdf_load_stream(obj).fz_buffer_extract()
    for code in ("utf-8", "utf-16-le", "utf-16-be"):
        decoded = data.decode(code, "replace")
        if mentions(decoded, html.unescape(decoded)):
            return True
    return False


def _spoken_text(data, pdf):
    """Read marked-content properties as PDF tokens, including quoted strings and intervening comments."""
    if not re.search(rb"/(?:ActualText|Alt|E)\b|/[^\s/]*#[0-9A-Fa-f]{2}", data):
        return
    source = mupdf.fz_open_buffer(mupdf.fz_new_buffer_from_copied_data(data))
    lex = mupdf.PdfLexbuf(mupdf.PDF_LEXBUF_SMALL)
    while mupdf.fz_tell(source) < len(data):
        token = mupdf.pdf_lex(source, lex)
        if token == mupdf.PDF_TOK_EOF:
            break
        if token == mupdf.PDF_TOK_KEYWORD:
            pos = mupdf.fz_tell(source)
            if data[pos - lex.m_internal.len:pos] == b"ID":   # skip inline picture bytes
                end = re.compile(rb"\sEI(?=\s|$)").search(data, pos)
                if not end:
                    raise ValueError("cannot read the end of an inline PDF picture")
                mupdf.fz_seek(source, end.end(), 0)
        if token != mupdf.PDF_TOK_OPEN_DICT:
            continue
        start = mupdf.fz_tell(source) - 2
        props = mupdf.pdf_parse_dict(pdf, source, lex)
        end = mupdf.fz_tell(source)
        if mupdf.pdf_lex(source, lex) != mupdf.PDF_TOK_KEYWORD:
            continue
        pos = mupdf.fz_tell(source)
        if data[pos - lex.m_internal.len:pos] in (b"BDC", b"DP"):
            yield start, end, props


def _drop_spoken_text(doc, pdf, xrefs, terms):
    """Remove matching descriptions, including a phrase split across consecutive marked spans."""
    if not terms:
        return 0
    changed, streams = {}, {}
    words = {key: [] for key in ("ActualText", "Alt", "E")}
    for xref in dict.fromkeys(xrefs):
        data = doc.xref_stream(xref) or b""
        for start, end, props in _spoken_text(data, pdf):
            for key, pieces in words.items():
                obj = mupdf.pdf_dict_gets(props, key)
                if mupdf.pdf_is_string(obj):
                    pieces.append((_plain_text(mupdf.pdf_to_text_string(obj)), xref, start, end, props))
                    streams[xref] = data
    for key, pieces in words.items():
        text = "".join(piece[0] for piece in pieces)
        for term in terms:
            needle = _plain_text(term)
            if not needle or needle not in text:
                continue
            match, offset = text.find(needle), 0
            for piece, xref, start, end, props in pieces:
                while match != -1 and match + len(needle) <= offset:
                    match = text.find(needle, match + 1)
                offset += len(piece)
                if match == -1:
                    break
                if match < offset:
                    mupdf.pdf_dict_dels(props, key)
                    changed.setdefault(xref, {})[start] = (end, props)
    for xref, edits in changed.items():
        data, parts, done = streams[xref], [], 0
        for start, (end, props) in sorted(edits.items()):
            parts.extend((data[done:start], fitz.JM_object_to_buffer(props, 1, 1).fz_buffer_extract()))
            done = end
        doc.update_stream(xref, b"".join(parts) + data[done:])
    return sum(map(len, changed.values()))


def _drop_destinations(pdf, mentions):
    """Remove matching destination keys without blanking or reordering the names used by other links."""
    catalog = mupdf.pdf_dict_gets(mupdf.pdf_trailer(pdf), "Root")
    legacy = mupdf.pdf_dict_gets(catalog, "Dests")
    removed, seen = 0, set()
    for i in reversed(range(mupdf.pdf_dict_len(legacy))):
        key = mupdf.pdf_dict_get_key(legacy, i)
        if mentions(mupdf.pdf_to_name(key)):
            mupdf.pdf_dict_del(legacy, key)
            removed += 1

    def prune(node):
        nonlocal removed
        number = mupdf.pdf_to_num(node)
        if number:
            if number in seen:
                raise ValueError("the PDF has a repeated destination tree node")
            seen.add(number)
        names, kids = (mupdf.pdf_dict_gets(node, key) for key in ("Names", "Kids"))
        for i in reversed(range(0, mupdf.pdf_array_len(names), 2)):
            if mentions(mupdf.pdf_to_text_string(mupdf.pdf_array_get(names, i))):
                mupdf.pdf_array_delete(names, i + 1)
                mupdf.pdf_array_delete(names, i)
                removed += 1
        first = last = None
        if mupdf.pdf_array_len(names):
            first = mupdf.pdf_array_get(names, 0)
            last = mupdf.pdf_array_get(names, mupdf.pdf_array_len(names) - 2)
        for i in reversed(range(mupdf.pdf_array_len(kids))):
            child = prune(mupdf.pdf_array_get(kids, i))
            if child:
                first = child[0]
                if last is None:
                    last = child[1]
            else:
                mupdf.pdf_array_delete(kids, i)
        if first is None:
            return None
        bounds = mupdf.pdf_dict_gets(node, "Limits")
        if mupdf.pdf_array_len(bounds) == 2:
            mupdf.pdf_array_put(bounds, 0, first)
            mupdf.pdf_array_put(bounds, 1, last)
        return first, last

    dictionary = mupdf.pdf_dict_gets(catalog, "Names")
    tree = mupdf.pdf_dict_gets(dictionary, "Dests")
    if tree.m_internal and not prune(tree):
        mupdf.pdf_dict_dels(dictionary, "Dests")
    return removed


def _blank_texts(pdf, mentions):
    """Visit the live object graph once, so unused slots and circular page references are harmless."""
    trailer = mupdf.pdf_trailer(pdf)
    pending = [mupdf.pdf_dict_gets(trailer, key) for key in ("Root", "Info")]
    blanked, seen = 0, set()
    while pending:
        obj = pending.pop()
        number = mupdf.pdf_to_num(obj)
        if number:
            if number in seen:
                continue
            seen.add(number)
        if mupdf.pdf_is_array(obj):
            for i in range(mupdf.pdf_array_len(obj)):
                value = mupdf.pdf_array_get(obj, i)
                if mupdf.pdf_is_string(value):
                    if mentions(mupdf.pdf_to_text_string(value)):
                        mupdf.pdf_array_put(obj, i, mupdf.pdf_new_text_string(""))
                        blanked += 1
                else:
                    pending.append(value)
        elif mupdf.pdf_is_dict(obj):
            for i in reversed(range(mupdf.pdf_dict_len(obj))):
                key = mupdf.pdf_dict_get_key(obj, i)
                value = mupdf.pdf_dict_get(obj, key)
                name = mupdf.pdf_to_name(key)
                if mupdf.pdf_is_string(value):
                    if mentions(mupdf.pdf_to_text_string(value)):
                        mupdf.pdf_dict_put(obj, key, mupdf.pdf_new_text_string(""))
                        blanked += 1
                elif name in ("Metadata", "JS", "XFA", "RC", "RV", "V", "DV", "Private") and _stream_mentions(value, mentions):
                    mupdf.pdf_dict_del(obj, key)
                    blanked += 1
                else:
                    pending.append(value)
    return blanked


def _picture_pages(doc):
    """Notice rotated and tiled scans too. A printed page number does not make the image searchable."""
    pages = []
    for n, page in enumerate(doc, start=1):
        area = page.rect * page.derotation_matrix
        boxes = {tuple(fitz.Rect(info["bbox"]) & area) for info in page.get_image_info()}
        if sum(abs(fitz.Rect(box)) for box in boxes) <= abs(area) / 2:
            continue
        if not any(span["type"] == 3 and span["chars"] and any(fitz.Rect(box).intersects(span["bbox"]) for box in boxes)
                   for span in page.get_texttrace()):
            pages.append(n)
    return pages


def _has_attachments(doc):
    owners = [doc.pdf_catalog()] + [doc.page_xref(i) for i in range(len(doc))]
    return (doc.embfile_count() > 0
            or any(doc.xref_get_key(xref, "AF")[0] != "null" for xref in owners)
            or any(a.type[0] == fitz.PDF_ANNOT_FILE_ATTACHMENT for page in doc for a in page.annots()))


class PasswordProtected(ValueError):
    """The PDF needs a password before its pages can be read."""


def _require_unlocked(doc):
    if doc.needs_pass:
        raise PasswordProtected("this PDF is password-protected; run document.pdf.decrypt on it first")


def _shapes(page):
    """The lines, rectangles and outlines of every drawing on a page. One drawing often holds many, such as all letters of a line.
    Each shape is (corners of each piece, whether it is plain). A curve counts with its control points."""
    for drawing in page.get_drawings(extended=True):
        if drawing["type"] != "group":
            yield drawing["type"], drawing.get("width") or 0, list(_split(drawing))


def _split(drawing):
    shape = []
    for kind, *points in drawing.get("items", ()):
        if kind in ("re", "qu"):
            quad = points[0].quad if kind == "re" else points[0]
            corners = [quad.ul, quad.ur, quad.lr, quad.ll]
            yield [(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], kind == "re"
            continue
        if shape and abs(shape[-1][-1] - points[0]) > 1e-3:
            yield shape, len(shape) == 1 and len(shape[0]) == 2
            shape = []
        shape.append(tuple(points))
    if shape:
        yield shape, len(shape) == 1 and len(shape[0]) == 2


def _enters(piece, area):
    """Whether a straight line or a curve comes into an area."""
    if len(piece) > 2:
        # A curve stays between its points, but may not come near them. So halve it until the points are close to it.
        parts = [[tuple(point) for point in piece]]
        while parts:
            a, b, c, d = parts.pop()
            xs, ys = zip(a, b, c, d)
            if min(xs) > area.x1 or max(xs) < area.x0 or min(ys) > area.y1 or max(ys) < area.y0:
                continue
            if max(max(xs) - min(xs), max(ys) - min(ys)) < 0.1 or (area.x0 <= a[0] <= area.x1 and area.y0 <= a[1] <= area.y1):
                return True
            ab, bc, cd = (((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for p, q in ((a, b), (b, c), (c, d)))
            abc, bcd = (((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for p, q in ((ab, bc), (bc, cd)))
            middle = (abc[0] + bcd[0]) / 2, (abc[1] + bcd[1]) / 2
            parts += [a, ab, abc, middle], [middle, bcd, cd, d]
        return False
    (x0, y0), (x1, y1) = piece
    first, last = 0.0, 1.0
    for start, way, low, high in ((x0, x1 - x0, area.x0, area.x1), (y0, y1 - y0, area.y0, area.y1)):
        if not way:
            if not low <= start <= high:
                return False
            continue
        near, far = sorted(((low - start) / way, (high - start) / way))
        first, last = max(first, near), min(last, far)
    return first <= last


class _ShapeFilter(mupdf.PdfSanitizeFilterOptions2):
    """Asks about every shape that MuPDF writes back to the page. MuPDF only says how far a shape reaches."""
    def __init__(self, remove):
        super().__init__()
        self.use_virtual_culler()
        self.remove = remove

    def culler(self, _, box, kind):
        # The redaction itself takes care of letters, pictures and shadings. Without its mask, a colour would flood the page.
        if kind not in (mupdf.FZ_CULL_PATH_FILL, mupdf.FZ_CULL_PATH_STROKE, mupdf.FZ_CULL_PATH_FILL_STROKE):
            return 0
        return int(bool(self.remove((fitz.Rect(box.x0, box.y0, box.x1, box.y1), kind))))


def _filter_shapes(page, remove, **options):
    pdf_page = page._pdf_page()
    mupdf.pdf_filter_page_contents(pdf_page.doc(), pdf_page, pymupdf._make_PdfFilterOptions(
        recurse=1, instance_forms=1, sanitize=1, sopts=_ShapeFilter(remove), **options))


def _same(box, shape, room=math.inf):
    """Whether MuPDF's box is that of a shape. It is wider by the same amount on every side, for the line and its corners."""
    gaps = shape.x0 - box.x0, shape.y0 - box.y0, box.x1 - shape.x1, box.y1 - shape.y1
    return min(gaps) >= -0.1 and max(gaps) - min(gaps) <= 0.2 and max(gaps) <= room


def _pair(boxes, drawings):
    """Whether to remove each of MuPDF's boxes, or None if they do not belong to the drawings one by one."""
    verdicts, left = [], iter(boxes)
    for kind, _, shapes in drawings:
        again = kind == "fs"        # PyMuPDF counts filling a shape and then drawing its line as one, MuPDF as two
        while shapes:
            for shape, told in shapes:
                box, painted = next(left, (None, None))
                if box is None:
                    return verdicts     # notes and form fields come last, and are not part of the page
                if not _same(box, shape):
                    return None
                verdicts.append(told)
            if not again or painted == mupdf.FZ_CULL_PATH_FILL_STROKE:
                break
            again = False
    return verdicts if next(left, None) is None else None


def _frame(pieces):
    """The rectangle that a shape draws, also as a straight line or with round corners, or None for any other shape."""
    xs, ys = zip(*(point for piece in pieces for point in piece))
    frame, sides = (min(xs), min(ys), max(xs), max(ys)), set()
    for piece in pieces:
        on = [{side for side in range(4) if abs(point[side % 2] - frame[side]) < 0.01} for point in piece]
        along = set.intersection(*on)
        if not all(on) or (len(piece) == 2 and not along):
            return None
        sides |= along
    if any(len(piece) > 2 for piece in pieces):
        return fitz.Rect(frame) if len(sides) == 4 else None    # curves only round off its corners
    return fitz.Rect(frame) if len(pieces) == 1 or len(sides) > 2 else None


def _hides_end(frame, near, others, contents, visible):
    """Whether the box hides where a rectangle or a straight line ends. Returns "told" when the rest does not show it,
    "kept" when it must stay all the same, because it is the ground of what is next to the box, and None if nothing is hidden."""
    left, right = (near.x0 <= x <= near.x1 for x in (frame.x0, frame.x1))
    top, bottom = (near.y0 <= y <= near.y1 for y in (frame.y0, frame.y1))
    if (left + right) * (top + bottom) < 2:
        return None         # two sides that are still seen point at a hidden corner
    if left and right and top and bottom:
        return "told"
    if frame.width > 0.95 * visible.width or frame.height > 0.95 * visible.height:
        return None         # the ground or a band of the whole page
    across = 0 if left + right == 1 else 1      # the hidden end is at this x or y
    end = frame[across + 2 * (right if across == 0 else bottom)]
    low, high = frame[1 - across], frame[3 - across]
    for other in others:    # a line of a table ends at another line, which goes on outside the box
        if other is not frame and min(abs(other[across] - end), abs(other[across + 2] - end)) < 1.5 \
                and other[1 - across] < low + 1.5 and other[3 - across] > high - 1.5 \
                and (other[1 - across] < near[1 - across] or other[3 - across] > near[3 - across]):
            return None
    return "kept" if any((frame + (-1, -1, 1, 1)).contains(content) and not near.intersects(content) for content in contents) else "told"


def _remove_cut_shapes(page, area):
    """Remove the drawings that go on outside the area of an unturned page, such as a signature: a redaction only removes those inside it.

    What a line that passes through does below the box, or a background around it, can be seen from the rest. So
    these stay, and with them the tables, frames and coloured pages. Returns whether a mask with a shape of its own stays
    below the box, and whether the end of a frame does.
    """
    shown = mupdf.FzMatrix()
    mupdf.pdf_page_transform(page._pdf_page(), mupdf.FzRect(), shown)
    # From the page as PyMuPDF counts it to the file's own places. page.transformation_matrix forgets a cropped page.
    stored = ~fitz.Matrix(shown)
    found = [(kind, width, [(pieces, plain, _frame(pieces)) for pieces, plain in shapes]) for kind, width, shapes in _shapes(page)]
    frames = [frame for kind, _, shapes in found if kind != "clip" for _, _, frame in shapes if frame]
    contents = [fitz.Rect(block[:4]) for block in page.get_text("words")] + [fitz.Rect(image["bbox"]) for image in page.get_image_info()]
    contents += [frame for frame in frames if min(frame.width, frame.height) > 0]
    drawings, masked, ended = [], False, False
    for kind, width, shapes in found:
        near, placed = area + (-width / 2, -width / 2, width / 2, width / 2), []
        for pieces, plain, frame in shapes:
            points = [point for piece in pieces for point in piece]
            if frame:
                end = _hides_end(frame, near, frames, contents, page.rect)
                told = end == "told"
                ended |= end == "kept" and kind != "clip"
            elif plain:
                told = any(near.x0 <= x <= near.x1 and near.y0 <= y <= near.y1 for x, y in points)
            else:
                told = any(_enters(piece, near) for piece in pieces)
            if kind == "clip":
                masked |= told and not plain
                continue
            xs, ys = zip(*points)
            placed.append(((fitz.Rect(min(xs), min(ys), max(xs), max(ys)) * stored).normalize(), told))
        drawings.append((kind, width, placed))
    if not any(told for _, _, shapes in drawings for _, told in shapes):
        return masked, ended
    boxes = []
    _filter_shapes(page, boxes.append, no_update=1)
    verdicts = _pair(boxes, drawings)
    if verdicts is None:        # go by size
        near, verdicts = (area * stored).normalize(), []
        for box, _ in boxes:
            found = {told for _, width, shapes in drawings for shape, told in shapes if _same(box, shape, math.inf if told else 0.1 + 10 * width)}
            below = box.x0 <= near.x1 and box.x1 >= near.x0 and box.y0 <= near.y1 and box.y1 >= near.y0
            if below and len(found) != 1:
                raise ValueError(f"page {page.number + 1} has drawings below the box that cannot be told from those around it. "
                                 "Turn the page into a picture first, and redact that")
            verdicts.append(below and found == {True})
    verdict = iter(verdicts)
    _filter_shapes(page, lambda _: next(verdict))
    return masked, ended


def pdf_redact(inp, s, out_dir):
    terms = [t.strip() for t in str(s.get("terms") or "").split(",") if t.strip()]
    box_str = str(s.get("box") or "").strip()
    page_num = int(s.get("page", 0))
    fill = _parse_rgb(s.get("fill", "#000000"))

    rect = None
    if box_str:
        parts = [float(x.strip()) for x in box_str.split(",")]
        if len(parts) != 4 or not all(math.isfinite(v) for v in parts):
            raise ValueError("box must contain four finite coordinates (x0,y0,x1,y1)")
        rect = fitz.Rect(parts)

    plain_terms = [re.compile(re.escape(plain) + WHOLE_LETTER) for plain in map(_plain_text, terms) if plain.strip()]

    def mentions(*values):
        return any(plain.search(text) for text in (_plain_text(str(v)) for v in values if v) for plain in plain_terms)

    out = os.path.join(out_dir, "redacted.pdf")
    redactions, unseen, drawn, masked, ended = 0, list(terms), [], [], []
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        page_count = len(doc)
        if rect is not None and not 0 <= page_num <= page_count:
            raise ValueError(f"box page {page_num} out of bounds for {page_count}-page PDF")
        if terms and _has_attachments(doc):
            raise ValueError("this PDF has files attached, which cannot be searched for the terms; "
                             "remove the attachments and try again")
        pdf = mupdf.pdf_document_from_fz_document(doc.this)
        for layer in range(mupdf.pdf_count_layers(pdf)):
            mupdf.pdf_enable_layer(pdf, layer, 1)   # hidden layers are not searched; the file keeps its own setting
        unsearchable = _picture_pages(doc) if terms else []
        missing = [n for n in unsearchable if rect is None or page_num not in (0, n)]
        if missing:
            where = f"page {missing[0]} is a picture" if len(missing) == 1 else f"pages {', '.join(map(str, missing))} are pictures"
            raise ValueError(f"{where} whose words cannot be searched; cover them with box instead")
        for idx, page in enumerate(doc, start=1):
            changed = boxed = False
            # Work on the page as it is stored: PyMuPDF covers the wrong place on a page that is both turned and cropped.
            turn, visible, upright = page.rotation, page.rect, page.derotation_matrix
            if turn:
                page.set_rotation(0)
                unit = page.rect.width / page.cropbox.width     # the matrix forgets that a file can count in larger units
                upright = fitz.Matrix(*upright[:4], upright.e * unit, upright.f * unit)
            spoken_terms = list(terms)
            read = _read(page) if terms else None
            hits = []
            for term in terms:
                found = _find(page, term, read)
                hits += found
                if found and term in unseen:
                    unseen.remove(term)
            if terms and not read[1].strip() and (rect is None or page_num not in (0, idx)) and page.get_cdrawings():
                drawn.append(idx)
            if hits:
                _remove_words(page, hits, read[2], fill)
                read = _read(page)
                left = [hit for term in terms for hit in _find(page, term, read)]
                for hit in left:
                    page.add_redact_annot(hit, fill=fill)
                if left:
                    page.apply_redactions()
                redactions += len(hits)
                changed = True
            if rect is not None and (page_num == 0 or page_num == idx):
                # The box is meant on the page as it is shown. A page can be stored turned, and everything below counts from there.
                area = (rect * upright).normalize()
                if rect.is_empty or not rect.intersects(visible):
                    raise ValueError(f"box must cover a nonempty area on page {idx}")
                # Include the underlying glyphs and their accessibility text where the box cuts through a word.
                for flags in (fitz.TEXTFLAGS_WORDS, fitz.TEXTFLAGS_WORDS | fitz.TEXT_IGNORE_ACTUALTEXT):
                    spoken_terms.extend(word[4] for word in page.get_text("words", flags=flags)
                                        if area.intersects(fitz.Rect(word[:4])))
                for left, pages in zip(_remove_cut_shapes(page, area), (masked, ended)):
                    if left:
                        pages.append(idx)
                page.add_redact_annot(area, fill=fill)
                page.apply_redactions()
                redactions += 1
                changed = boxed = True
            contents = page.get_contents() + [form[0] for form in page.get_xobjects()]
            hidden = _drop_spoken_text(doc, pdf, contents, spoken_terms)
            if not changed:
                redactions += hidden
            if changed or hidden:
                for copy in ("Thumb", "PieceInfo"):  # a small picture of the page, and an app's private copy
                    mupdf.pdf_dict_dels(mupdf.pdf_load_object(pdf, page.xref), copy)
            redactions += _drop_links(pdf, page, mentions)
            # Notes and form values are stored outside the page text, so redaction marks leave them in place.
            redactions += _drop(page.first_annot, page.delete_annot, lambda a: (
                mentions(*a.info.values()) or (boxed and area.intersects(a.rect))))
            doomed = {w.xref for w in page.widgets()
                      if mentions(w.field_value, w.field_label, w.choice_values) or (boxed and area.intersects(w.rect))}
            for xref in doomed:
                _clear_value(doc, xref)
            redactions += _drop(page.first_widget, page.delete_widget, lambda w: w.xref in doomed)
            if turn:
                page.set_rotation(turn)
        for i, (entry, xref) in enumerate(zip(doc.get_toc(), doc.get_outline_xrefs())):
            if mentions(entry[1]):
                doc.set_toc_item(i, title="[redacted]")
                redactions += 1
            if mentions(*_target_texts(mupdf.pdf_load_object(pdf, xref))):
                doc.set_toc_item(i, kind=fitz.LINK_NONE)
                redactions += 1
        hidden = {k: "" for k, v in doc.metadata.items() if k not in ("format", "encryption") and mentions(v)}
        if hidden:
            doc.set_metadata({**doc.metadata, **hidden})
            redactions += len(hidden)
        if mentions(doc.get_xml_metadata()):
            doc.del_xml_metadata()
            redactions += 1
        if terms:
            # Picture descriptions, field names, scripts, custom properties and so on
            redactions += _drop_destinations(pdf, mentions)
            redactions += _blank_texts(pdf, mentions)
        for idx, page in enumerate(doc if terms else (), start=1):
            read = _read(page)
            if mentions(page.get_text()) or any(_find(page, term, read) for term in terms):
                raise ValueError(f"page {idx} still has a term that could not be removed; cover it with box instead")
        doc.save(out, garbage=4, deflate=True, no_new_id=True)
    props = {"format": "pdf", "pages": page_count, "redactions": redactions, "unsearchable_pages": unsearchable,
             "bytes": os.path.getsize(out)}
    if rect is not None and terms == ["Confidential"]:
        unseen = []         # the default: only the box was asked for
    warnings = [f"{term!r} is not in the text of any page, so nothing was covered for it. Words in pictures or drawn as "
                "shapes cannot be found: look at the pages, and cover such words with box" for term in unseen]
    warnings += [f"Page {n} has drawings but no text. If it shows words, they are drawn as shapes and were not searched: "
                 "cover them with box" for n in drawn]
    warnings += [f"A shape that cuts out a drawing on page {n} is still in the file below the box. If that shape is "
                 "private, turn the page into a picture first" for n in masked]
    warnings += [f"A frame or coloured area on page {n} ends below the box and holds other things, so it was kept. Where it ends "
                 "can still be read from the file. If that is private, turn the page into a picture first" for n in ended]
    if warnings:
        props["warnings"] = warnings
    return {"document": {"path": out, "format": "pdf", "props": props}}


def _picture_usage(doc):
    """Find each picture's lowest displayed resolution and the masks shared by several pictures.
    Pictures with the same pixel size count as one: telling them apart means decoding every one of them."""
    pictures, lowest, owners = {}, {}, {}
    for page in doc:
        for image in page.get_images(full=True):
            xref, mask = image[:2]
            pictures[xref] = image[2:4]
            if mask:
                owners.setdefault(mask, set()).add(xref)
        for info in page.get_image_info():
            a, b, c, d = info["transform"][:4]
            across, down = math.hypot(a, b), math.hypot(c, d)
            if across and down:
                size = info["width"], info["height"]
                lowest[size] = min(lowest.get(size, math.inf), 72 * size[0] / across, 72 * size[1] / down)
    resolutions = {xref: lowest[size] for xref, size in pictures.items() if size in lowest}
    return resolutions, {mask for mask, refs in owners.items() if len(refs) > 1 or mask in pictures}


def _can_shrink(doc, xref):
    """Leave pictures alone when averaging their pixels would change what they mean: scans in pure black and
    white, stencils, and pictures where one exact color is see-through or the numbers are read in a special way.
    Decode may turn a picture into its negative, which is how Photoshop stores print photos."""
    def key(name):
        return doc.xref_get_key(xref, name)
    space = key("ColorSpace")[1]
    if key("ColorSpace")[0] == "xref":
        space = doc.xref_object(int(space.split()[0]), compressed=True)
    usual_range = re.fullmatch(r"null|\[\s*(0(\.0*)? 1(\.0*)?\s*)+\]|\[\s*(1(\.0*)? 0(\.0*)?\s*)+\]", key("Decode")[1])
    return (key("BitsPerComponent")[1] == "8" and key("ImageMask")[1] != "true" and key("Mask")[0] != "array" and usual_range
            and re.match(r"/Device(Gray|RGB|CMYK)|\[\s*/ICCBased|\[\s*/Cal(Gray|RGB)", space))


def _shrink_picture(doc, xref, scale, quality, shared_masks):
    """Replace a picture's pixels and nothing else, so the page around it cannot change."""
    kind, value = doc.xref_get_key(xref, "SMask")
    mask = int(value.split()[0]) if kind == "xref" else 0
    if not _can_shrink(doc, xref) or (mask and doc.xref_get_key(mask, "Matte")[0] != "null"):
        return      # with a matte, the picture and its see-through layer must stay the same size
    _replace_pixels(doc, xref, scale, lambda picture: picture.tobytes("jpeg", jpg_quality=quality), "/DCTDecode")
    # A shared mask would be scaled repeatedly, even when its other owner needs full resolution.
    if mask and mask not in shared_masks and _can_shrink(doc, mask):
        # JPEG would leave specks around the edges, so the see-through layer is stored exactly.
        _replace_pixels(doc, mask, scale, lambda picture: zlib.compress(picture.samples, 9), "/FlateDecode")


def _replace_pixels(doc, xref, scale, encode, name):
    try:
        picture = fitz.Pixmap(doc, xref)
    except Exception:       # a damaged picture: keep it as it is, like the readers that skip it
        return
    if picture.alpha:       # its own transparency would be lost
        return
    width, height = (max(1, round(side * scale)) for side in (picture.width, picture.height))
    data = encode(fitz.Pixmap(picture, width, height, None))
    if len(data) < len(doc.xref_stream_raw(xref)):
        doc.update_stream(xref, data, compress=False)
        # Decode is dropped because the pixels read above already have it applied
        for key, value in (("Filter", name), ("DecodeParms", "null"), ("Decode", "null"),
                           ("Width", str(width)), ("Height", str(height))):
            doc.xref_set_key(xref, key, value)


def pdf_compress(inp, s, out_dir):
    dpi = int(s.get("dpi", 144))
    quality = int(s.get("jpeg_quality", 75))
    deflate = bool(s.get("deflate", True))
    out = os.path.join(out_dir, "compressed.pdf")
    bytes_in = os.path.getsize(inp)
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        page_count = len(doc)
        resolutions, shared_masks = _picture_usage(doc)
        for xref, shown in resolutions.items():
            if xref not in shared_masks and shown > dpi + 18:    # a smaller gain is not worth the lost detail
                _shrink_picture(doc, xref, dpi / shown, quality, shared_masks)
        doc.save(out, garbage=4, deflate=deflate, no_new_id=True)
    if os.path.getsize(out) > bytes_in:
        shutil.copyfile(inp, out)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "pages": page_count,
                                   "bytes_in": bytes_in, "bytes": os.path.getsize(out)}}}


def _bake_for_print(doc):
    # show_pdf_page imports page content only. Bake appearances on the in-memory
    # source, excluding screen-only notes and fields that bake would also draw.
    pdf = mupdf.pdf_document_from_fz_document(doc.this)
    printable = False
    for index in range(len(doc)):
        page = mupdf.pdf_load_object(pdf, doc.page_xref(index))
        annots = mupdf.pdf_dict_gets(page, "Annots")
        for i in reversed(range(mupdf.pdf_array_len(annots))):
            annot = mupdf.pdf_array_get(annots, i)
            flags = mupdf.pdf_to_int(mupdf.pdf_dict_gets(annot, "F"))
            if flags & fitz.PDF_ANNOT_IS_PRINT and not flags & fitz.PDF_ANNOT_IS_HIDDEN:
                printable = True
            else:
                mupdf.pdf_array_delete(annots, i)
    if printable:
        doc.bake(annots=True, widgets=True)


def _insert_pages(result, source, start=0, stop=None):
    """Copy a page range, translating internal links into the destination's page numbers."""
    if stop is None:
        stop = len(source)
    offset = len(result) - start
    result.insert_pdf(source, from_page=start, to_page=stop - 1)
    # insert_pdf translates the destination with the matrix of the linking page.
    # Retain the PDF coordinates and fit mode from the original target instead.
    for index in range(start, stop):
        originals = [link for link in source[index].get_links() if link["kind"] == fitz.LINK_GOTO
                     and start <= link["page"] < stop]
        if not originals:
            continue
        copied = [link for link in result[offset + index].get_links() if link["kind"] == fitz.LINK_GOTO]
        for original, link in zip(originals, copied, strict=True):
            if not link.get("xref"):
                continue
            target = result[offset + original["page"]]
            destination = None
            if original.get("xref"):
                for key in ("Dest", "A/D"):
                    kind, value = source.xref_get_key(original["xref"], key)
                    if kind == "array":
                        destination = re.match(r"^\[\s*\d+\s+\d+\s+R\b(.*)\]$", value, re.DOTALL)
                        if destination:
                            break
            if destination:
                tail = destination[1]
            else:
                ctm = mupdf.FzMatrix()
                mupdf.pdf_page_transform(fitz._as_pdf_page(target), mupdf.FzRect(0), ctm)
                point = original["to"] * fitz.Matrix(mupdf.fz_invert_matrix(ctm))
                tail = f" /XYZ {point.x:.8f} {point.y:.8f} {original['zoom']:.8f}"
            result.xref_set_key(link["xref"], "A/D", f"[{target.xref} 0 R{tail}]")


def _clear_split_claims(doc):
    """Redrawn pages do not inherit the source's tags or output intents."""
    from xml.dom import minidom
    from xml.parsers.expat import ExpatError

    namespaces = ("http://www.aiim.org/pdfa/ns/id/", "http://www.aiim.org/pdfua/ns/id/")
    print_namespaces = ("http://www.npes.org/pdfx/ns/id/", "http://ns.adobe.com/pdfx/1.3/")

    def is_claim(field):
        # The Adobe PDF/X namespace also carries user-defined properties.
        return field.namespaceURI in namespaces or (
            field.namespaceURI in print_namespaces and field.localName in ("GTS_PDFXVersion", "GTS_PDFXConformance"))

    xref = doc.xref_xml_metadata()
    if not xref:
        return
    xml = doc.xref_stream(xref)
    # A UTF-16 packet also has zero bytes between the letters of its namespace.
    if not xml:
        return
    plain = xml.replace(b"\0", b"")
    if not any(ns.encode() in plain for ns in namespaces + print_namespaces):
        return
    try:
        tree = minidom.parseString(xml)
    except (ExpatError, LookupError, ValueError):
        return  # leave unrecognised metadata as supplied
    with tree:
        changed = False
        for node in tree.getElementsByTagName("*"):
            if is_claim(node):
                node.parentNode.removeChild(node)
                changed = True
            else:
                for attr in list(node.attributes.values()):
                    if is_claim(attr):
                        node.removeAttributeNode(attr)
                        changed = True
        if changed:
            doc.set_xml_metadata(tree.toxml())


def _copy_files_and_xmp(source, target):
    """Copy the attached files and the XML metadata as they are stored, with their dates and both of their names."""
    from pymupdf import mupdf
    name = mupdf.pdf_new_name
    pdfs = [mupdf.pdf_specifics(doc.this) for doc in (source, target)]
    roots = [mupdf.pdf_dict_get(mupdf.pdf_trailer(pdf), name("Root")) for pdf in pdfs]
    copies = mupdf.pdf_new_graft_map(pdfs[1])                       # a file listed twice is copied once
    for key in ("Metadata", "AF"):
        value = mupdf.pdf_dict_get(roots[0], name(key))
        if value.m_internal:
            mupdf.pdf_dict_put(roots[1], name(key), mupdf.pdf_graft_mapped_object(copies, value))
    tree = mupdf.pdf_dict_get(mupdf.pdf_dict_get(roots[0], name("Names")), name("EmbeddedFiles"))
    if not tree.m_internal:
        return
    listed, pending, seen = mupdf.pdf_new_array(pdfs[1], 2), [tree], set()
    while pending:                                                  # in the order of the tree, which is sorted
        node = pending.pop(0)
        number = mupdf.pdf_to_num(node)
        if number:
            if number in seen:
                continue
            seen.add(number)
        pairs = mupdf.pdf_dict_get(node, name("Names"))
        for i in range(mupdf.pdf_array_len(pairs)):
            mupdf.pdf_array_push(listed, mupdf.pdf_graft_mapped_object(copies, mupdf.pdf_array_get(pairs, i)))
        kids = mupdf.pdf_dict_get(node, name("Kids"))
        pending[:0] = [mupdf.pdf_array_get(kids, i) for i in range(mupdf.pdf_array_len(kids))]
    files = mupdf.pdf_new_dict(pdfs[1], 1)
    mupdf.pdf_dict_put(files, name("Names"), listed)
    names = mupdf.pdf_dict_get(roots[1], name("Names"))
    if not names.m_internal:
        names = mupdf.pdf_new_dict(pdfs[1], 1)
        mupdf.pdf_dict_put(roots[1], name("Names"), names)
    mupdf.pdf_dict_put(names, name("EmbeddedFiles"), files)


def pdf_split_spreads(inp, s, out_dir):
    fraction = s.get("split_percent", 50)
    if type(fraction) not in (float, int) or not 1 <= fraction <= 99:
        raise ValueError("split_percent must be between 1 and 99")
    path = os.path.join(out_dir, "pages.pdf")
    with fitz.open(inp) as source, fitz.open() as result:
        _require_unlocked(source)
        if not source.is_pdf or not len(source):
            raise ValueError("supply a scanned PDF")
        if source.get_ocgs():
            raise ValueError("this PDF has layers. Export a flat copy to preserve layer visibility")
        starts = []                     # where each sheet's first page went
        for index, page in enumerate(source):
            starts.append(len(result))
            if index == 0 and s.get("keep_cover"):
                result.insert_pdf(source, from_page=0, to_page=0)
                continue
            # Split in display coordinates, even when the scanner stored a rotated page.
            box = page.rect
            rotation = page.rotation
            unrotate = fitz.Matrix(-rotation)
            if rotation:
                # Use the visible box in points, including the page's custom unit scale.
                offset = (box * unrotate).top_left
                unrotate.e -= offset.x
                unrotate.f -= offset.y
                page.set_rotation(0)
            fold = box.width * fraction / 100
            sides = [fitz.Rect(0, 0, fold, box.height), fitz.Rect(fold, 0, box.width, box.height)]
            if s.get("right_to_left"):
                sides.reverse()
            for side in sides:
                target = result.new_page(width=side.width, height=side.height)
                if page.get_contents():
                    target.show_pdf_page(target.rect, source, index, clip=side * unrotate, rotate=-rotation)
        # The pages are drawn anew, so what belongs to the whole document has to be carried over.
        result.set_metadata(source.metadata)
        bookmarks = []
        for level, title, number, dest in source.get_toc(simple=False):
            if dest.get("kind") == fitz.LINK_URI:
                bookmarks.append([level, title, -1, dest])
            else:
                bookmarks.append([level, title, starts[number - 1] + 1 if number > 0 else -1])
        result.set_toc(bookmarks)
        _copy_files_and_xmp(source, result)
        _clear_split_claims(result)
        result.save(path, garbage=3, deflate=True, no_new_id=True)
        props = {"pages": len(result), "format": "pdf", "bytes": os.path.getsize(path)}
    return {"document": {"path": path, "format": "pdf", "props": props}}


def pdf_interleave(inp, s, out_dir, backs):
    order = s.get("back_order", "same")
    if order not in ("same", "reversed"):
        raise ValueError("back_order must be same or reversed")
    out = os.path.join(out_dir, "interleaved.pdf")
    with fitz.open(inp) as front, fitz.open(backs) as back, fitz.open() as result:
        for side, doc in (("fronts", front), ("backs", back)):
            _require_unlocked(doc)
            if not doc.is_pdf or not len(doc):
                raise ValueError(f"{side} must be a PDF with at least one page")
            if doc.get_ocgs():
                raise ValueError(f"the {side} PDF has layers. Export a flat copy to preserve visibility")
        if len(front) - len(back) not in (0, 1):
            raise ValueError(f"Found {len(front)} front pages and {len(back)} back pages. "
                             "Check for missed scans. Only the last front may lack a back")

        # Copy each whole scan before rearranging pages so its internal links keep their targets.
        _insert_pages(result, front)
        _insert_pages(result, back)
        pages = []
        for i in range(len(front)):
            pages.append(i)
            if i < len(back):
                j = len(back) - 1 - i if order == "reversed" else i
                pages.append(len(front) + j)
        result.select(pages)
        result.save(out, deflate=True, garbage=3, no_new_id=True)
        props = {"format": "pdf", "pages": len(result), "front_pages": len(front),
                 "back_pages": len(back), "bytes": os.path.getsize(out)}
    return {"document": {"path": out, "format": "pdf", "props": props}}


def _level_scan(image):
    # When lines of type are level, ink concentrates in fewer horizontal rows.
    sample = image.copy()
    sample.thumbnail((800, 800))
    ink = sample.point(lambda v: 255 if v < 160 else 0)
    if not ink.getbbox():
        return image

    def score(angle):
        rotated = ink.rotate(angle, expand=True)
        rows = rotated.resize((1, rotated.height), Image.Resampling.BOX)
        return sum(value * value for value in rows.tobytes()) * rotated.width ** 2

    coarse = max(range(-7, 8), key=score)
    angle = max((coarse + offset / 4 for offset in range(-2, 3)), key=score)
    if not angle or score(angle) < 1.12 * score(0):
        return image
    # Fit the expanded image back on the same sheet without clipping the corners.
    return ImageOps.pad(image.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor=255),
                        image.size, method=Image.Resampling.LANCZOS, color=255)


def _clean_scan(image):
    # Estimate paper brightness at a smaller scale so letters disappear but shadows remain.
    paper = image.copy()
    paper.thumbnail((600, 600))
    paper = paper.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3))
    paper = paper.resize(image.size, Image.Resampling.BILINEAR)
    return ImageMath.lambda_eval(lambda a: a["ink"] * 255 / a["paper"],
                                 ink=image, paper=paper.point(lambda v: max(1, v))).convert("L")


def scan_cleanup(inp, s, out_dir):
    dpi = s.get("dpi", 200)
    if type(dpi) is not int or not 72 <= dpi <= 300:
        raise ValueError("dpi must be an integer between 72 and 300")
    out = os.path.join(out_dir, "cleaned.pdf")
    with fitz.open(inp) as source, fitz.open() as cleaned:
        _require_unlocked(source)
        if not source.is_pdf or not len(source):
            raise ValueError("provide a scanned PDF with at least one page")
        if source.is_form_pdf or source.get_ocgs() or _has_attachments(source) or source.get_toc():
            raise ValueError("provide an image-only scan without forms, layers, attachments or bookmarks")
        pdf = mupdf.pdf_document_from_fz_document(source.this)
        for page in source:
            # The page dictionary includes widgets and links whose actions MuPDF does not expose.
            annots = mupdf.pdf_dict_gets(mupdf.pdf_load_object(pdf, page.xref), "Annots")
            if mupdf.pdf_array_len(annots) or page.get_texttrace() or page.get_drawings():
                raise ValueError(f"page {page.number + 1} is not an image-only scan. "
                                 "Use the original scan before adding text or annotations")
            rect = page.rect
            target = cleaned.new_page(width=rect.width, height=rect.height)
            if math.ceil(rect.width * dpi / 72) * math.ceil(rect.height * dpi / 72) > 25_000_000:
                raise ValueError(f"page {page.number + 1} exceeds 25 million pixels. Lower the dpi")
            pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
            image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            if image.getextrema() == (255, 255):
                continue
            result = _clean_scan(image)
            if s.get("deskew", True):
                result = _level_scan(result)
            target.insert_image(target.rect, pixmap=fitz.Pixmap(fitz.csGRAY, *result.size, result.tobytes(), False))
        cleaned.save(out, deflate=True, garbage=3, no_new_id=True)
        props = {"format": "pdf", "pages": len(cleaned), "bytes": os.path.getsize(out)}
    return {"document": {"path": out, "format": "pdf", "props": props}}


def _keep_description(source, made):
    """Give a new layout of a document the title, author, subject and keywords of the original."""
    told = {key: source.metadata[key] for key in ("title", "author", "subject", "keywords") if source.metadata.get(key)}
    if told:
        made.set_metadata(told)


def pdf_booklet(inp, s, out_dir):
    paper = s.get("paper", "a4")
    binding = s.get("binding", "left")
    margin_mm = s.get("margin_mm", 5)
    if paper not in ("a3", "a4", "a5", "us-letter", "us-legal"):
        raise ValueError("paper must be a3, a4, a5, us-letter or us-legal")
    if binding not in ("left", "right"):
        raise ValueError("binding must be left or right")
    if type(margin_mm) not in (int, float) or not 0 <= margin_mm <= 50:
        raise ValueError("margin_mm must be a number between 0 and 50")

    width, height = fitz.paper_size(paper.removeprefix("us-") + "-l")
    margin = margin_mm * 72 / 25.4
    half = width / 2
    slots = [fitz.Rect(x + margin, margin, x + half - margin, height - margin)
             for x in (0, half)]
    if binding == "right":
        slots.reverse()

    out = os.path.join(out_dir, "booklet.pdf")
    with fitz.open(inp) as source, fitz.open() as booklet:
        _require_unlocked(source)
        if not source.is_pdf or not len(source):
            raise ValueError("a booklet needs a PDF with at least one page")
        # show_pdf_page copies the artwork without the document's layer visibility settings.
        if source.get_ocgs():
            raise ValueError("this PDF has layers that could reveal hidden artwork when printed. "
                             "Export a flat PDF with only the artwork you want to print")
        _bake_for_print(source)
        blanks = -len(source) % 4
        total = len(source) + blanks
        # Work inwards from the covers. Each sheet has a front and a back.
        for low in range(0, total // 2, 2):
            high = total - 1 - low
            for pair in ((high, low), (low + 1, high - 1)):
                side = booklet.new_page(width=width, height=height)
                for slot, index in zip(slots, pair):
                    if index >= len(source):
                        continue
                    page = source[index]
                    # Import the unrotated crop box, then apply the clockwise
                    # display rotation in the placement (positive is counterclockwise).
                    rotation = page.rotation
                    if rotation:
                        page.set_rotation(0)
                    side.show_pdf_page(slot, source, index, rotate=-rotation)
        _keep_description(source, booklet)
        booklet.save(out, deflate=True, no_new_id=True)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "pages": total // 2, "sheets": total // 4,
                                   "blank_pages": blanks, "bytes": os.path.getsize(out)}}}


# One-sheet mini-zine. Each entry is (row, column, upside down) on the landscape
# sheet for pages 1 to 8, spine on the left. The sheet folds into four leaves,
# 1|2, 3|4, 5|6 and 7|8. Leaves 1|2 and 5|6 fold over the long centre line, so
# their second page is printed upside down; 3|4 and 7|8 fold over the short
# centre line across the cut, so both their pages face the same way. Consecutive leaves
# meet at the spine folds on either side of the outer columns.
_ZINE_SLOTS = ((1, 3, False), (0, 3, True), (0, 2, True), (0, 1, True),
               (0, 0, True), (1, 0, False), (1, 1, False), (1, 2, False))


def _zine_guides(sheet, width, height):
    fold = {"color": (0.55, 0.55, 0.55), "width": 0.5, "dashes": "[1 2] 0"}
    middle = height / 2
    for column in (1, 2, 3):
        x = width * column / 4
        sheet.draw_line((x, 0), (x, height), **fold)
    for start, stop in ((0, width / 4), (width * 3 / 4, width)):
        sheet.draw_line((start, middle), (stop, middle), **fold)
    sheet.draw_line((width / 4, middle), (width * 3 / 4, middle),
                    color=(0, 0, 0), width=0.75, dashes="[6 3] 0")


def pdf_mini_zine(inp, s, out_dir):
    paper = s.get("paper", "a4")
    binding = s.get("binding", "left")
    margin_mm = s.get("margin_mm", 4)
    guides = s.get("guides", True)
    if paper not in ("a3", "a4", "a5", "us-letter", "us-legal"):
        raise ValueError("paper must be a3, a4, a5, us-letter or us-legal")
    if binding not in ("left", "right"):
        raise ValueError("binding must be left or right")
    if type(margin_mm) not in (int, float) or not 0 <= margin_mm <= 20:
        raise ValueError("margin_mm must be a number between 0 and 20")
    if type(guides) is not bool:
        raise ValueError("guides must be true or false")

    width, height = fitz.paper_size(paper.removeprefix("us-") + "-l")
    margin = margin_mm * 72 / 25.4
    cell_width, cell_height = width / 4, height / 2
    if min(cell_width, cell_height) <= 2 * margin:
        raise ValueError("margin_mm leaves no room for the pages. Reduce margin_mm or choose larger paper")

    out = os.path.join(out_dir, "mini-zine.pdf")
    with fitz.open(inp) as source, fitz.open() as zine:
        _require_unlocked(source)
        if not source.is_pdf or not len(source):
            raise ValueError("a mini-zine needs a PDF with at least one page")
        if len(source) > 8:
            raise ValueError(f"a mini-zine holds at most 8 pages and this PDF has {len(source)}. "
                             "Pick 8 pages with document.pdf.extract-pages, or print a longer "
                             "document with document.pdf.booklet")
        # show_pdf_page copies the artwork without the document's layer visibility settings.
        if source.get_ocgs():
            raise ValueError("this PDF has layers that could reveal hidden artwork when printed. "
                             "Export a flat PDF with only the artwork you want to print")
        displays = [page.rect for page in source]
        _bake_for_print(source)
        sheet = zine.new_page(width=width, height=height)
        for index, page in enumerate(source):
            if displays[index].is_empty or displays[index].is_infinite:
                raise ValueError(f"page {index + 1} has invalid dimensions and cannot fit on the sheet")
            row, column, upside_down = _ZINE_SLOTS[index]
            if binding == "right":
                column = 3 - column
            slot = fitz.Rect(column * cell_width + margin, row * cell_height + margin,
                             (column + 1) * cell_width - margin, (row + 1) * cell_height - margin)
            if not page.get_contents():
                continue
            # Import the unrotated crop box and apply the display rotation in
            # the placement (positive is counterclockwise), plus a half turn
            # for the row that folds behind. show_pdf_page keeps the aspect
            # ratio and centres the page in its slot.
            angle = page.rotation
            if angle:
                page.set_rotation(0)
            sheet.show_pdf_page(slot, source, index, rotate=(180 * upside_down - angle) % 360)
        if guides:
            _zine_guides(sheet, width, height)
        _keep_description(source, zine)
        zine.save(out, deflate=True, no_new_id=True)
        blanks = 8 - len(source)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "pages": 1, "sheets": 1, "zine_pages": 8,
                                   "blank_pages": blanks, "bytes": os.path.getsize(out)}}}


def _visible_pdf_links(page):
    hidden = fitz.PDF_ANNOT_IS_HIDDEN | fitz.PDF_ANNOT_IS_NO_VIEW | fitz.PDF_ANNOT_IS_INVISIBLE
    for link in page.get_links():
        if link.get("xref", 0) > 0:
            kind, flags = page.parent.xref_get_key(link["xref"], "F")
            if kind == "int" and int(flags) & hidden:
                continue
        yield link


def _copy_imposed_links(output, page_links, placements):
    for (bounds, links), (sheet_number, transform) in zip(page_links, placements, strict=True):
        sheet = output[sheet_number]
        for link in links:
            area = link["from"] & bounds
            if area.is_empty:
                continue
            kind = link["kind"]
            placed = {"kind": kind, "from": area * transform}
            if kind == fitz.LINK_URI:
                placed["uri"] = link["uri"]
            elif kind == fitz.LINK_GOTO and 0 <= link["page"] < len(placements):
                target_sheet, target_transform = placements[link["page"]]
                placed.update(page=target_sheet, to=link["to"] * target_transform)
            else:
                continue
            sheet.insert_link(placed)


def pdf_impose(inp, s, out_dir):
    pages_per_sheet = s.get("pages_per_sheet", 2)
    paper = s.get("paper", "a4").removeprefix("us-")
    orientation = s.get("orientation", "landscape")
    width, height = fitz.paper_size(f"{paper}-{orientation[0]}")
    margin = s.get("margin_mm", 5) * 72 / 25.4
    columns = (0, 1) if s.get("binding", "left") == "left" else (1, 0)
    rows = pages_per_sheet // 2
    cell_width, cell_height = width / 2, height / rows
    if min(cell_width, cell_height) <= 2 * margin:
        raise ValueError("the margins leave no room for pages. Reduce margin_mm or choose larger paper")
    slots = [fitz.Rect(col * cell_width + margin, row * cell_height + margin,
                       (col + 1) * cell_width - margin, (row + 1) * cell_height - margin)
             for row in range(rows) for col in columns]

    out = os.path.join(out_dir, "imposed.pdf")
    with fitz.open(inp) as source, fitz.open() as output:
        _require_unlocked(source)
        if not source.is_pdf or not len(source):
            raise ValueError("provide a PDF with at least one page")
        # Importing page content would discard the document's layer visibility settings.
        if source.get_ocgs():
            raise ValueError("this PDF has layers that could reveal hidden artwork when printed. "
                             "Export a flat PDF with only the artwork you want to print")

        # Read links in the displayed crop's coordinates before baking print
        # appearances or clearing the source rotations for show_pdf_page.
        page_links = [(page.rect, list(_visible_pdf_links(page))) for page in source]
        _bake_for_print(source)

        placements = []
        for index, page in enumerate(source):
            sheet_number, slot_number = divmod(index, pages_per_sheet)
            if slot_number == 0:
                sheet = output.new_page(width=width, height=height)
            slot = slots[slot_number]
            display, _ = page_links[index]
            if display.is_empty or display.is_infinite:
                raise ValueError(f"page {index + 1} has invalid dimensions and cannot fit on the sheet")
            scale = min(slot.width / display.width, slot.height / display.height)
            center = (slot.tl + slot.br) / 2
            half = fitz.Point(display.width * scale / 2, display.height * scale / 2)
            placed = fitz.Rect(center - half, center + half)
            placements.append((sheet_number, display.torect(placed)))
            if page.get_contents():
                angle = page.rotation
                if angle:
                    page.set_rotation(0)
                sheet.show_pdf_page(placed, source, index, rotate=-angle)

        _copy_imposed_links(output, page_links, placements)
        _keep_description(source, output)
        output.save(out, deflate=True, no_new_id=True)
        count = len(output)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "pages": count, "bytes": os.path.getsize(out)}}}


def _split_paths(value):
    """Prefer the shortest existing name that leaves a valid list, including empty slots."""
    pieces = value.split(",")
    count = len(pieces)

    def name(start, end):
        return ",".join(pieces[start:end]).strip()

    def file_end(start, ends):
        for end in ends:
            path = name(start, end)
            if not path or os.path.isfile(path):
                return end

    # Build valid suffixes backwards. Try the nearest boundary first, as in the original list.
    whole = {count: count}
    for start in reversed(range(count)):
        end = file_end(start, reversed(whole))
        if end:
            whole[start] = end

    paths, start = [], 0
    while start < count:
        end = whole.get(start) or file_end(start, range(start + 1, count + 1))
        if not end:
            # Report the first missing name, without splitting an existing folder at a dot.
            limit = next(e for e in reversed(whole) if e > start)
            folder = os.path.dirname(name(start, limit))
            first = start + (folder.count(",") if folder and os.path.isdir(folder) else 0)
            end = next((e for e in range(first + 1, limit)
                        if os.path.splitext(pieces[e - 1].strip())[1][1:].isalnum()), limit)
            paths.append(name(start, end))
            break
        if path := name(start, end):
            paths.append(path)
        start = end
    return paths


def _bare_jpeg(data):
    """The same compressed picture without camera notes such as the place, comments, previews and hidden pictures.
    Only the colour profile and what a decoder needs stay, so no pixel is compressed again."""
    kept, at = [data[:2]], 2
    while at + 4 <= len(data):
        if data[at] != 0xFF:
            break
        marker = data[at + 1]
        if marker == 0xFF:                      # padding before a marker
            at += 1
            continue
        if marker == 0xD9:                      # phones store more pictures, with their own notes, after the end
            return b"".join(kept) + b"\xff\xd9"
        end = at + 2 + int.from_bytes(data[at + 2:at + 4], "big")
        if marker == 0xDA:                      # then the pixels, up to the next real marker
            while (end := data.find(b"\xff", end)) >= 0 and data[end + 1:end + 2] in PIXEL_MARKERS:
                end += 2
            if end < 0:
                break
        part = data[at:end]
        notes = 0xE0 <= marker <= 0xEF or marker == 0xFE
        if marker == 0xE0 and part[4:9] == b"JFIF\0" and len(part) >= 18:
            kept.append(b"\xff\xe0\x00\x10" + part[4:16] + b"\0\0")       # its header, without the small preview
        elif not notes or marker == 0xEE or part[4:16] == b"ICC_PROFILE\0":
            kept.append(part)
        at = end
    return b"".join(kept) + b"\xff\xd9"


PIXEL_MARKERS = {bytes([n]) for n in (0, *range(0xD0, 0xD8))}


def _plain_picture(image):
    """Upright 8-bit gray or RGB on white, as PNG data, and its size."""
    image = ImageOps.exif_transpose(image)
    profile = image.info.get("icc_profile")
    if image.mode.startswith(("I", "F")):
        image = deep_gray.eight_bit(image)
    elif image.mode == "CMYK" and profile:
        image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                          ImageCms.createProfile("sRGB"), outputMode="RGB")
        profile = None
    if image.has_transparency_data:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    if image.mode not in ("L", "RGB"):
        image = image.convert("L" if image.mode == "1" else "RGB")
    space = profile and ImageCms.ImageCmsProfile(io.BytesIO(profile)).profile.xcolor_space.strip()
    buf = io.BytesIO()
    image.save(buf, "PNG", icc_profile=profile if space == {"L": "GRAY", "RGB": "RGB"}[image.mode] else None)
    return buf.getvalue(), image.size


def _pictures(path):
    """The pictures of a file as (data, shown size, turn). A photo keeps its own compressed pixels."""
    with Image.open(path) as image:
        if image.format in ("JPEG", "MPO"):
            turn = {None: 0, 1: 0, 3: 180, 6: 90, 8: 270}.get(image.getexif().get(0x0112))
            image.load()                        # finds a photo that was cut short
            if turn is not None and image.mode in ("L", "RGB"):
                with open(path, "rb") as f:
                    size = image.size[::-1] if turn in (90, 270) else image.size
                    yield _bare_jpeg(f.read()), size, turn
                return
            yield *_plain_picture(image), 0
            return
        if image.format != "TIFF" and getattr(image, "n_frames", 1) > 1:
            raise ValueError("it is an animation; extract the frames first and choose the ones you need")
        for frame in ImageSequence.Iterator(image):         # a scanner can save many pages in one TIFF
            yield *_plain_picture(frame), 0


def images_to_pdf(inp, s, out_dir):
    paper, orientation = s.get("paper", "a4"), s.get("orientation", "auto")
    margin_mm = s.get("margin_mm", 10)
    if paper not in ("a3", "a4", "a5", "us-letter", "us-legal", "picture"):
        raise ValueError("paper must be a3, a4, a5, us-letter, us-legal or picture")
    if orientation not in ("auto", "portrait", "landscape"):
        raise ValueError("orientation must be auto, portrait or landscape")
    if type(margin_mm) not in (int, float) or not 0 <= margin_mm <= 50:
        raise ValueError("margin_mm must be a number between 0 and 50")
    margin = margin_mm * 72 / 25.4
    paths = [inp] + _split_paths(str(s.get("extra_images") or ""))
    for path in paths:
        if not os.path.isfile(path):
            raise ValueError(f"picture not found: {path}")
    out = os.path.join(out_dir, "pictures.pdf")
    with fitz.open() as doc:
        for number, path in enumerate(paths, 1):
            try:
                for data, (wide, high), turn in _pictures(path):
                    if paper == "picture":      # as long as an A4 sheet, in the shape of the picture
                        scale = fitz.paper_size("a4")[1] / max(wide, high)
                        width, height = wide * scale + 2 * margin, high * scale + 2 * margin
                    else:
                        width, height = fitz.paper_size(paper.removeprefix("us-"))
                        if orientation == "landscape" or orientation == "auto" and wide > high:
                            width, height = height, width
                    page = doc.new_page(width=width, height=height)
                    space = page.rect + (margin, margin, -margin, -margin)
                    page.insert_image(space, stream=data, rotate=-turn)
            except Exception as exc:
                raise ValueError(f"picture {number} ({os.path.basename(path)}) could not be added: {exc}") from exc
        doc.save(out, garbage=3, deflate=True, no_new_id=True)
        props = {"format": "pdf", "pages": len(doc), "pictures": len(paths), "bytes": os.path.getsize(out)}
    return {"document": {"path": out, "format": "pdf", "props": props}}


def vector_to_svg(inp, s, out_dir):
    page_num = max(1, int(s.get("page", 1)))
    text_as_path = bool(s.get("text_as_path", True))
    out = os.path.join(out_dir, "page.svg")
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        if page_num > len(doc):
            raise ValueError(f"PDF has only {len(doc)} page(s); requested page {page_num}")
        svg = doc[page_num - 1].get_svg_image(text_as_path=text_as_path)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    return {"vector": {"path": out, "format": "svg",
                       "props": {"format": "svg", "page": page_num, "bytes": os.path.getsize(out)}}}


def _attachment_key(name):
    """The name as a file system that ignores case, Unicode form and trailing dots or spaces sees it."""
    return unicodedata.normalize("NFC", name).rstrip(" .").casefold()


def _attachments(doc):
    """Each embedded file as (name, description, page or None, contents): the document's own first, then page notes.

    The file specification is read directly because PyMuPDF's embfile_info and file_info misread Unicode names."""
    pdf = mupdf.pdf_document_from_fz_document(doc.this)
    tree = mupdf.pdf_load_name_tree(pdf, mupdf.pdf_new_name("EmbeddedFiles"))
    found = [(None, mupdf.pdf_to_name(mupdf.pdf_dict_get_key(tree, i)), mupdf.pdf_dict_get_val(tree, i))
             for i in range(mupdf.pdf_dict_len(tree))]
    for number in range(len(doc)):
        annots = mupdf.pdf_dict_gets(mupdf.pdf_load_object(pdf, doc.page_xref(number)), "Annots")
        for i in range(mupdf.pdf_array_len(annots)):
            annot = mupdf.pdf_array_get(annots, i)
            if mupdf.pdf_to_name(mupdf.pdf_dict_gets(annot, "Subtype")) == "FileAttachment":
                found.append((number + 1, "", mupdf.pdf_dict_gets(annot, "FS")))
    for page, key, spec in found:
        if not mupdf.pdf_is_embedded_file(spec):
            continue    # a link to a file outside the PDF has nothing to extract
        name = next((text for text in (mupdf.pdf_to_text_string(mupdf.pdf_dict_gets(spec, k)) for k in ("UF", "F"))
                     if text), key)
        description = mupdf.pdf_to_text_string(mupdf.pdf_dict_gets(spec, "Desc"))
        yield name, description, page, mupdf.pdf_load_embedded_file_contents(spec).fz_buffer_extract()


def extract_attachments(inp, s, out_dir):
    out = os.path.join(out_dir, "attachments.zip")
    files, taken = [], {_attachment_key("manifest.json"): ("manifest.json", None)}
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        if not doc.is_pdf:
            raise ValueError("attached files can only be extracted from a PDF")
        for name, description, page, data in _attachments(doc):
            key = _attachment_key(name)
            if not key or re.search(r"[/\\:\x00-\x1f\x7f]", name):
                raise ValueError(f"the attached file {name!r} has a name that could be saved outside the folder "
                                 "it is extracted to. Rename it in a PDF editor and try again")
            digest = hashlib.sha256(data).hexdigest()
            if key in taken:
                first, first_digest = taken[key]
                if digest == first_digest:
                    continue    # the same file attached twice
                if first_digest is None:
                    raise ValueError(f"the attached file {name!r} would overwrite manifest.json, which lists the "
                                     "extracted files. Rename it in a PDF editor and try again")
                raise ValueError(f"the attached files {first!r} and {name!r} would overwrite each other once "
                                 "extracted. Rename one of them in a PDF editor and try again")
            # Windows ZIP extraction replaces illegal characters with underscores,
            # so even two different member names may target the same file.
            if re.search(r'[<>"|?*]', name) or name.endswith((" ", ".")) or PureWindowsPath(name).is_reserved():
                raise ValueError(f"the attached file {name!r} cannot keep its name on Windows. "
                                 "Rename it in a PDF editor and try again")
            taken[key] = (name, digest)
            files.append({"name": name, "bytes": len(data), "sha256": digest, "description": description,
                          "page": page, "data": data})
    if not files and not s.get("allow_empty", False):
        raise ValueError("this PDF has no embedded files to extract")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for entry in files:
            archive.writestr(zipfile.ZipInfo(entry["name"], date_time=(2020, 1, 1, 0, 0, 0)), entry.pop("data"),
                             compress_type=zipfile.ZIP_DEFLATED)
        manifest = json.dumps({"files": files}, ensure_ascii=False, indent=2).encode("utf-8")
        archive.writestr(zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0)), manifest,
                         compress_type=zipfile.ZIP_DEFLATED)
    return {"archive": {"path": out, "format": "zip",
                        "props": {"format": "zip", "count": len(files), "bytes": os.path.getsize(out)}}}


def _draw_position(doc, page, ocgs):
    """Layer name → where it is first drawn in the page: earlier means lower in the stack."""
    props = doc.xref_get_key(page.xref, "Resources/Properties")
    refs = re.findall(r"/([^\s/<>]+)\s+(\d+)\s+0\s+R", props[1]) if props[0] == "dict" else []
    stream = page.read_contents()
    first = {}
    for tag, xref in refs:
        at = stream.find(f"/{tag} BDC".encode())
        name = ocgs.get(int(xref), {}).get("name")
        if name is not None and at >= 0:
            first[name] = min(at, first.get(name, at))
    return first, len(stream)


def layers_to_psd(inp, s, out_dir):
    """An Illustrator file (its PDF-compatible part) becomes a PSD with one pixel layer per Illustrator layer,
    exactly what After Effects would see. A PSD passes through untouched."""
    stem = os.path.splitext(os.path.basename(inp))[0]
    out = os.path.join(out_dir, f"{stem}.psd")
    with open(inp, "rb") as f:
        head = f.read(4)
    if head == b"8BPS":
        shutil.copyfile(inp, out)
        return {"layered": {"path": out, "format": "psd", "props": {"converted": False}}}
    from PIL import Image
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import Compression
    from psd_tools.psd.image_data import ImageData
    doc = fitz.open(inp, filetype="pdf")
    if head != b"%PDF" or not doc.page_count:
        raise ValueError("this Illustrator file has no PDF-compatible copy; in Illustrator use Save As, "
                         "keep 'Create PDF Compatible File' on, and try again")
    page = doc[0]
    ocgs = doc.get_ocgs()
    layers = [u for u in doc.layer_ui_configs() if u.get("depth", 0) == 0 and u.get("type") == "checkbox"]
    if len(layers) < 2:
        raise ValueError("found no separate layers; put each body part on its own top-level Illustrator layer")
    dpi = int(s.get("dpi", 144))
    first, end = _draw_position(doc, page, ocgs)
    layers.sort(key=lambda u: first.get(u["text"], end))     # bottom of the stack first
    size = None
    psd = None
    for layer in layers:
        for u in layers:
            doc.set_layer_ui_config(u["number"], action=0 if u is layer else 2)
        pix = doc[0].get_pixmap(dpi=dpi, alpha=True)
        image = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
        if psd is None:
            size = (pix.width, pix.height)
            psd = PSDImage.new("RGBA", size)
        box = image.getbbox()
        if not box:
            continue
        psd.append(PixelLayer.frompil(image.crop(box), psd, layer["text"], box[1], box[0]))
    psd._record.image_data = ImageData.new(psd._record.header, color=0, compression=Compression.RLE)
    psd.save(out)
    return {"layered": {"path": out, "format": "psd",
                        "props": {"converted": True, "width": size[0], "height": size[1], "layers": len(psd)}}}


def _unique_answers(pairs):
    result = {}
    for name, value in pairs:
        # JSON distinguishes booleans from numbers, including inside multi-select lists.
        if name in result and json.dumps(result[name], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"field {name!r} has more than one answer")
        result[name] = value
    return result


def _answers(path):
    """Accept named answers or an edited export. An omitted answer leaves the field alone."""
    try:
        with open(path, "rb") as f:         # json finds out by itself whether it is UTF-8 or UTF-16
            # Keep the supplied digits for form text, including trailing zeros and exponents.
            data = json.load(f, object_pairs_hook=_unique_answers, parse_float=str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"the data file is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError('the data file must map field names to values, such as {"full_name": "Jane Roe"}')
    forms = data.get("forms")
    if isinstance(forms, list) and (forms or "header" in data) and all(isinstance(form, dict) for form in forms):
        fields = (field for form in forms for group in form.values() if isinstance(group, list) for field in group)
        data = _unique_answers((field["name"], field.get("values", field.get("value"))) for field in fields
                               if isinstance(field, dict) and field.get("name") and ("values" in field or "value" in field))
    if not data:
        raise ValueError("the data file has no values to fill in")
    return data


def _text_value(name, value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"field {name!r} takes text or a number, got {json.dumps(value, ensure_ascii=False)}")
    return str(value)


def _load_options(doc, page, field):
    """PyMuPDF loses label/value pairs when the widget inherits its choices."""
    if doc.xref_get_key(field.xref, "Opt")[0] != "null":
        return
    owner = _owner(doc, field)
    kind, options = doc.xref_get_key(owner, "Opt")
    if kind != "null":
        doc.xref_set_key(field.xref, "Opt", options)
        try:
            field.choice_values = page.load_widget(field.xref).choice_values
        finally:
            doc.xref_set_key(field.xref, "Opt", "null")


def _choice_value(name, field, value):
    """The chosen row numbers and the values to store; a choice may be named by its label or its stored value."""
    values = value if isinstance(value, list) else [] if value == "" else [value]
    values = [_text_value(name, v) for v in values]
    options = [(o, o) if isinstance(o, str) else tuple(o) for o in field.choice_values or []]
    if len(values) > 1 and not field.field_flags & fitz.PDF_CH_FIELD_IS_MULTI_SELECT:
        raise ValueError(f"field {name!r} takes one choice, got {len(values)}")
    rows = []
    for v in values:
        matches = [i for i, option in enumerate(options) if v in option]
        if len(matches) > 1:
            raise ValueError(f"field {name!r} has more than one choice matching {v!r}")
        row = matches[0] if matches else None
        if row is None:
            if field.field_type == fitz.PDF_WIDGET_TYPE_COMBOBOX and field.field_flags & fitz.PDF_CH_FIELD_IS_EDIT:
                return [], [v]
            raise ValueError(f"field {name!r} has no choice {v!r}. Its choices are: {', '.join(o[1] for o in options)}")
        if row not in rows:
            rows.append(row)
    rows.sort()
    return rows, [options[row][0] for row in rows]


def _plain(name):
    """A state's name as people read it: a space is stored as #20."""
    return re.sub("#([0-9a-fA-F]{2})", lambda m: chr(int(m[1], 16)), str(name))


def _state(button):
    """The name of a button's on state, which is Yes for a box that has no drawing yet."""
    return _plain(button.on_state()) if (button.button_states() or {}).get("normal") else "Yes"


def _button_value(name, fields, value, *, csv_values=False):
    """The state to switch on, or False for none."""
    states = list(dict.fromkeys(_state(f) for f in fields))
    if value is False or value == "" or value == "Off":
        return False
    if isinstance(value, str) and value in states:
        return value
    if fields[0].field_type == fitz.PDF_WIDGET_TYPE_CHECKBOX:
        if csv_values and value == "false":
            return False
        if len(states) == 1:
            if value is True or (csv_values and value == "true"):
                return states[0]
            raise ValueError(f"field {name!r} is a checkbox: use true or false, got {value!r}")
    raise ValueError(f"field {name!r} has no choice {value!r}. Its choices are: {', '.join(map(str, states))}")


def _owner(doc, field):
    """The object that holds the field's value: boxes that share one name keep it on their parent."""
    xref, seen = field.xref, set()
    while doc.xref_get_key(xref, "T")[0] == "null" and doc.xref_get_key(xref, "Parent")[0] == "xref":
        if xref in seen:
            raise ValueError("the PDF form has a circular field reference")
        seen.add(xref)
        xref = int(doc.xref_get_key(xref, "Parent")[1].split()[0])
    return xref


def _switch(doc, field, on):
    """Turn a button on or off. PyMuPDF stores the choice as text, but readers expect the name of a state."""
    if doc.xref_get_key(field.xref, "AP/N")[0] == "null":    # no tick was ever drawn for this box
        field.field_value = on
        field.update()
    pdf = fitz._as_pdf_document(doc)
    button = mupdf.pdf_new_indirect(pdf, field.xref, 0)
    owner = mupdf.pdf_new_indirect(pdf, _owner(doc, field), 0)
    looks = mupdf.pdf_dict_getp(button, "AP/N")
    names = [mupdf.pdf_dict_get_key(looks, i) for i in range(mupdf.pdf_dict_len(looks))]
    state = next((n for n in names if mupdf.pdf_to_name(n) != "Off"), None) if on else None
    state = state or mupdf.pdf_new_name("Off")
    mupdf.pdf_dict_puts(button, "AS", state)
    mupdf.pdf_dict_dels(button, "V")
    mupdf.pdf_dict_puts(owner, "V", state)


def _look(doc, field):
    kind, value = doc.xref_get_key(field.xref, "AP/N")
    return int(value.split()[0]) if kind == "xref" else 0


def _size(doc, field):
    """The width and height the text runs in. On the page the two are swapped when the field is turned sideways."""
    left, bottom, right, top = map(float, re.findall(r"-?[\d.]+", doc.xref_get_key(_look(doc, field), "BBox")[1]))
    return right - left, top - bottom


def _by_fallback(doc, field):
    """Whether MuPDF had to fetch another font for some letters, which it lays out in its own way."""
    return b"\n1 0 0 -1 " in doc.xref_stream(_look(doc, field))


def _keep_style(doc, field, flags, size):
    """Leave the field as its author made it, so that it behaves the same when someone types in it."""
    doc.xref_set_key(field.xref, "Ff", str(flags))
    style = doc.xref_get_key(field.xref, "DA")[1]
    doc.xref_set_key(field.xref, "DA", fitz.get_pdf_str(re.sub(r"\S+ Tf", f"{size:g} Tf", style)))


def _spills(doc, field):
    """Whether some of the drawn text falls outside the field, where readers cut it off without a word."""
    width, _ = _size(doc, field)
    # MuPDF can use a second, narrower clip inside the field for fallback fonts.
    # Both rectangles share the same horizontal axis in the upright appearance.
    left, right = 1, width - 1
    stream = doc.xref_stream(_look(doc, field))
    for x, w in re.findall(rb"(-?[\d.]+) -?[\d.]+ ([\d.]+) [\d.]+ re\s+W\s+n", stream):
        # Right-to-left glyph positioning can round a few hundredths of a point below the inset.
        left = max(left, float(x) - 0.05)
        right = min(right, float(x) + float(w))
    deep = 0.45 if _by_fallback(doc, field) else 0.22       # how far letters reach below their line, as a part of the size
    with fitz.open() as scratch:        # on a page of its own the text is upright, and nothing is cut off
        page = scratch.new_page()
        pdf = fitz._as_pdf_document(scratch)
        look = mupdf.pdf_graft_object(pdf, mupdf.pdf_new_indirect(fitz._as_pdf_document(doc), _look(doc, field), 0))
        mupdf.pdf_dict_dels(look, "Matrix")
        scratch.xref_set_key(page.xref, "Resources", f"<</XObject<</Look {mupdf.pdf_to_num(look)} 0 R>>>>")
        contents = scratch.get_new_xref()
        scratch.update_object(contents, "<<>>")
        scratch.update_stream(contents, b"/Look Do", new=True)
        scratch.xref_set_key(page.xref, "Contents", f"{contents} 0 R")
        for span in scratch[0].get_texttrace():
            for code, _, (x, y), box in span["chars"]:
                if not chr(code).isspace() and (min(x, box[0]) < left or max(x, box[2]) > right
                                                or page.rect.height - y < 1 + deep * span["size"]):
                    return True
    return False


def _center_single_line(doc, field):
    """Center a fallback line after layout. A wrapped answer still needs a smaller font."""
    look = _look(doc, field)
    stream = doc.xref_stream(look)
    if len(set(re.findall(rb"1 0 0 -1 \S+ (\S+) Tm", stream))) > 1:
        return False
    height = _size(doc, field)[1]
    up = (height - 1.35 * field.text_fontsize) / 2 - 2
    doc.update_stream(look, re.sub(rb"(\n1 0 0 -1 \S+) \S+ cm", lambda m: b"%s %.3f cm" % (m[1], height - up),
                                   stream, count=1))
    return True


def _shrink_to_fit(doc, field, *, center=False):
    while (center and not _center_single_line(doc, field)) or _spills(doc, field):
        if field.text_fontsize and field.text_fontsize <= 4:
            raise ValueError(f"the answer for {field.field_name!r} cannot fit. Use shorter text, or more lines if the field allows them")
        field.text_fontsize = max(4, (field.text_fontsize or 12) * 0.9)
        field.update()


def _draw_text(doc, field, value):
    """With a fallback font MuPDF draws one line too low, or at size 0, but it lays out several lines well."""
    field.field_value = value
    field.update()
    flags, size, (width, height) = field.field_flags, field.text_fontsize, _size(doc, field)
    several, fallback = flags & fitz.PDF_TX_FIELD_IS_MULTILINE, _by_fallback(doc, field)
    if value.encode("cp1252", "ignore").decode("cp1252") == value:
        if several:
            _shrink_to_fit(doc, field)
            _keep_style(doc, field, flags, size)
        elif value:
            # Leave room for the inset on both sides. Restore the original style for subsequent typing.
            try:
                length = fitz.get_text_length(value, fontname=field.text_font or "Helv", fontsize=1)
            except ValueError:  # a custom font has no built-in metrics
                length = fitz.get_text_length(value, fontsize=1)
            fit = min((width - 4) / max(length, 1), (height - 2.5) / 1.35)
            if fit < min(4, size or 4):
                raise ValueError(f"the answer for {field.field_name!r} cannot fit. Use shorter text")
            if size and fit < size:
                field.text_fontsize = fit
                field.update()
            # Font metrics can underestimate the actual width, especially for accents.
            _shrink_to_fit(doc, field)
            _keep_style(doc, field, flags, size)
        return
    # letters reach about 0.9 of the size above the line they stand on and 0.45 below it
    field.text_fontsize = size or 12 if several else max(4, min(size or 12, (height - 2.5) / 1.35))
    if fallback:
        field.field_flags = flags | fitz.PDF_TX_FIELD_IS_MULTILINE
    field.update()
    _shrink_to_fit(doc, field, center=fallback and not several)
    _keep_style(doc, field, flags, size)


def _draw_list(doc, field, rows, values):
    """MuPDF draws a list from its first row and marks nothing, so draw the part with the choice and mark it."""
    choices, size, flags = field.choice_values, field.text_fontsize, field.field_flags
    options = doc.xref_get_key(field.xref, "Opt")
    field.field_value = values[0] if values else ""
    field.text_fontsize = size or 12
    field.update()
    width, height = _size(doc, field)
    step = field.text_fontsize * (1.2 if _by_fallback(doc, field) else 1.116)
    first = max(0, rows[0] - max(1, int((height - 2) / step)) + 1) if rows else 0
    field.choice_values = choices[first:]
    field.update()
    fallback = _by_fallback(doc, field)
    step = field.text_fontsize * (1.2 if fallback else 1.116)
    top = height - 2 - (0 if fallback else step * 0.25)
    marks = b"".join(b"%.3f %.3f %.3f %.3f re f\n" % (1, top - step * (row - first + 1), width - 2, step) for row in rows)
    look = _look(doc, field)
    doc.update_stream(look, doc.xref_stream(look).replace(b"\nW\nn\n", b"\nW\nn\nq .6 .757 .855 rg\n" + marks + b"Q\n", 1))
    field.choice_values = choices
    doc.xref_set_key(field.xref, "Opt", options[1])
    _keep_style(doc, field, flags, size)
    stored, owner = [fitz.get_pdf_str(v) for v in values], _owner(doc, field)
    doc.xref_set_key(owner, "V", stored[0] if len(stored) == 1 else f"[{''.join(stored)}]" if stored else "null")
    doc.xref_set_key(owner, "I", f"[{' '.join(map(str, rows))}]" if rows else "null")
    doc.xref_set_key(owner, "TI", str(first))


def _formula(doc, field):
    """The script that works out a field from the others, or None."""
    for xref in (field.xref, _owner(doc, field)):
        if doc.xref_get_key(xref, "AA/C")[0] != "null":
            kind, script = doc.xref_get_key(xref, "AA/C/JS")
            return doc.xref_stream(int(script.split()[0])).decode("utf-8", "replace") if kind == "xref" else script
    return None


def _uses(formula, changed):
    """Whether a formula reads one of the changed fields. One that cannot be followed is assumed to."""
    text = r"""("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')"""
    formula = re.sub(r"/\*.*?\*/", " ", formula, flags=re.S)
    names = [name[1:-1] for name in re.findall(rf"getField\(\s*{text}\s*\)", formula)]
    rest = re.sub(rf"getField\(\s*{text}\s*\)", " ", formula)
    simple = rf"AFSimple_Calculate\(\s*{text}\s*,\s*(?:new\s+Array\s*\(\s*|\[\s*)?({text}(?:\s*,\s*{text})*)\s*[)\]]?\s*\)"
    for call in re.finditer(simple, rest):
        for quoted in re.findall(text, call[2]):
            names += [quoted[1:-1], *(name.strip() for name in quoted[1:-1].split(","))]
    rest = re.sub(simple, " ", rest)
    if "\\" in "".join(names) or set(re.findall(r"[^\W\d]\w*|[\"']", rest)) - {"event", "value", "this", "AFMakeNumber", "Number"}:
        return True
    return any(field == name or field.startswith(name + ".") for name in names for field in changed)


def _outdated(formulas, changed):
    """The totals that the changed answers make wrong, also through other totals, unless they have a new value too."""
    reached, before = set(changed), None
    while before != reached:
        before = set(reached)
        reached |= {name for name, formula in formulas.items() if name not in reached and _uses(formula, reached)}
    return [name for name in formulas if name in reached and name not in changed]


def _check_form(doc):
    """Refuse a rewrite if it would invalidate a signature or split two representations of a form."""
    catalog = doc.pdf_catalog()
    if doc.xref_get_key(catalog, "AcroForm/XFA")[0] != "null":
        raise ValueError("this form has XFA data. Use a PDF with only AcroForm fields to preserve the other answers")
    if doc.xref_get_key(catalog, "Perms/DocMDP")[0] != "null":
        raise ValueError("this PDF is signed, and editing it would break the signature")
    pdf = mupdf.pdf_document_from_fz_document(doc.this)
    fields = mupdf.pdf_dict_getp(mupdf.pdf_load_object(pdf, catalog), "AcroForm/Fields")
    # A signature can be on a parent or have no page annotation at all.
    pending, seen = [(fields, "")], set()
    while pending:
        group, inherited = pending.pop()
        for i in range(mupdf.pdf_array_len(group)):
            field = mupdf.pdf_array_get(group, i)
            xref = mupdf.pdf_to_num(field)
            if xref:
                if xref in seen:
                    raise ValueError("the PDF form has repeated or circular field references")
                seen.add(xref)
            kind = mupdf.pdf_to_name(mupdf.pdf_dict_gets(field, "FT")) or inherited
            if kind == "Sig" and mupdf.pdf_dict_gets(field, "V").m_internal:
                raise ValueError("this PDF is signed, and editing it would break the signature")
            kids = mupdf.pdf_dict_gets(field, "Kids")
            if kids.m_internal:
                pending.append((kids, kind))


def _goes_on(line, following, width):
    """Whether a heading goes on in the next line of its block. width is that of the text on the page.

    Then its size stays, and the next word had no room in this line. In a list of short headings it had.
    """
    box, title, size = line["box"], following["title"], line["size"]
    after = following["box"]
    if size != following["size"] or re.match(r"(?:\d+(?:\.\d+)*[.)]|[^\w\s])\s", title):
        return False
    if abs(after.y0 - box.y0) < size / 2:           # a number apart from its heading, on the same line
        return bool(re.fullmatch(r"\d{1,2}(?:\.\d+)*[.)]?", line["title"]) and re.search(r"[^\W\d]", title)
                    and 0 <= after.x0 - box.x1 < 3 * size)
    word = after.width * (len(title.split()[0]) + 1) / len(title)
    return box.y0 < after.y0 < box.y0 + 2 * size and box.width + 1.1 * word > width


def _joined(title, following):
    # A word can go on in the next line. A hyphen that is only there for the break goes.
    if title.endswith("\u2010"):
        return title + following
    if title.endswith("\u00ad"):
        return title[:-1] + following
    return title + (" " if re.search(r"[^\w]-$|[^-]$", title) else "") + following


def _heading_outline(doc, minimum):
    sizes, margins, lines = Counter(), Counter(), []
    for page in doc:
        for field in page.widgets(types=[fitz.PDF_WIDGET_TYPE_SIGNATURE]):
            if doc.xref_get_key(field.xref, "V")[0] != "null":
                raise ValueError("this PDF is signed, and editing it would break the signature")
        flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        for block, content in enumerate(page.get_text("dict", flags=flags, sort=True)["blocks"]):
            for line in content.get("lines", []):
                # Invisible OCR and other unpainted text must not become visible bookmark titles.
                spans = [s for s in line["spans"] if s["char_flags"] & 24 and s["alpha"]]
                title = " ".join("".join(s["text"] for s in spans).split())
                if not title:
                    continue
                size = round(max(spans, key=lambda s: len(s["text"].strip()))["size"], 1)
                sizes[size] += len(title)
                box = fitz.Rect(line["bbox"]) * page.rotation_matrix
                margin = box.y1 < page.rect.height * 0.1 or box.y0 > page.rect.height * 0.9
                if margin:
                    margins[title] += 1
                lines.append({"page": page.number, "block": block, "box": box, "title": title, "size": size, "margin": margin})

    if not minimum and sizes:
        minimum = sizes.most_common(1)[0][0] * 1.15
    edges = {}
    for line in lines:
        left, right = edges.get(line["page"], (line["box"].x0, line["box"].x1))
        edges[line["page"]] = min(left, line["box"].x0), max(right, line["box"].x1)
    headings, last = [], None
    for line in lines:
        if line["size"] < minimum or len(line["title"]) > 150 or (line["margin"] and margins[line["title"]] > 1):
            last = None
            continue
        left, right = edges[line["page"]]
        if last and (last["page"], last["block"]) == (line["page"], line["block"]) and _goes_on(last, line, right - left):
            headings[-1][3] = _joined(headings[-1][3], line["title"])
        else:
            headings.append([line["page"], line["box"].y0, line["box"].x0, line["title"], line["size"]])
        last = line
    outline, parents = [], []
    for number, top, _, title, size in sorted(headings):
        if title.isdecimal():
            continue
        # A smaller heading nests under the previous larger one, even when a level is skipped.
        while parents and size >= parents[-1]:
            parents.pop()
        parents.append(size)
        page = doc[number]
        target = fitz.Point(0, max(0, top - 12))
        # set_toc flips the y axis then rotates. Account for the crop origin and rotated sheets.
        point = target * page.derotation_matrix
        pdf_point = fitz.Point(point.x + page.cropbox.x0, page.mediabox.y1 - page.cropbox.y0 - point.y)
        point = pdf_point * page.derotation_matrix
        point.y = page.cropbox.height - point.y
        outline.append([len(parents), title, number + 1, {"kind": fitz.LINK_GOTO, "to": point}])
    return outline


def _chapter_filename(index, digits, titles):
    # Keep the original title in the manifest. The numeric prefix also disambiguates repeats.
    title = titles[0] if titles else "Front matter"
    title = unicodedata.normalize("NFC", title)
    words = re.sub(r"[^\w -]+", " ", title).split()
    label = " ".join(words).encode("utf-8")[:120].decode("utf-8", "ignore").strip()
    return f"{index:0{digits}d} - {label or 'Chapter'}.pdf"


def _chapter_ranges(doc, depth):
    # Page numbers in the outline and the exported manifest are one-based.
    starts = {1: []}
    entries = []
    for level, title, page, destination in doc.get_toc(simple=False):
        if destination["kind"] != fitz.LINK_GOTO or not 1 <= page <= len(doc):
            continue
        entries.append((page, level, title))
        if level <= depth:
            starts.setdefault(page, []).append(title)
    if len(starts) == 1:
        raise ValueError("no chapter breaks after page one. Check the PDF bookmarks or increase depth")
    pages = sorted(starts)
    digits = max(4, len(str(len(pages))))
    entries.sort(key=lambda item: item[0])
    cursor = 0
    for index, first in enumerate(pages, 1):
        last = pages[index] - 1 if index < len(pages) else len(doc)
        chapter = {"file": _chapter_filename(index, digits, starts[first]), "titles": starts[first],
                   "first_page": first, "last_page": last}
        # Promote children whose parent is outside this chapter to the nearest available level.
        outline, parents = [], []
        while cursor < len(entries) and entries[cursor][0] <= last:
            page, level, title = entries[cursor]
            while parents and parents[-1] >= level:
                parents.pop()
            parents.append(level)
            outline.append([len(parents), title, page - first + 1])
            cursor += 1
        yield chapter, outline


def pdf_split_bookmarks(inp, s, out_dir):
    depth = s.get("depth", 1)
    if type(depth) is not int or not 1 <= depth <= 10:
        raise ValueError("depth must be a whole number from 1 to 10")
    out = os.path.join(out_dir, "chapters.zip")
    with fitz.open(inp) as doc, tempfile.TemporaryDirectory(dir=out_dir) as work:
        _require_unlocked(doc)
        if not doc.is_pdf:
            raise ValueError("choose a PDF with chapter bookmarks")
        _check_form(doc)
        if doc.get_ocgs() or doc.is_form_pdf or _has_attachments(doc):
            raise ValueError("export a flat PDF without layers, forms or attachments before splitting")
        chapters = []
        staged = os.path.join(work, "chapters.zip")
        with zipfile.ZipFile(staged, "w") as archive:
            for chapter, outline in _chapter_ranges(doc, depth):
                with fitz.open() as part:
                    _insert_pages(part, doc, chapter["first_page"] - 1, chapter["last_page"])
                    if outline:
                        part.set_toc(outline)
                    path = os.path.join(work, "part.pdf")
                    part.save(path, garbage=3, deflate=True, no_new_id=True)
                entry = zipfile.ZipInfo(chapter["file"])
                entry.file_size = os.path.getsize(path)
                with open(path, "rb") as source, archive.open(entry, "w") as output:
                    shutil.copyfileobj(source, output)
                chapters.append(chapter)
            manifest = json.dumps({"chapters": chapters}, indent=2, ensure_ascii=False)
            archive.writestr(zipfile.ZipInfo("manifest.json"), manifest.encode("utf-8"))
        os.replace(staged, out)
        props = {"format": "zip", "count": len(chapters), "pages": len(doc), "bytes": os.path.getsize(out)}
    return {"archive": {"path": out, "format": "zip", "props": props}}


def pdf_bookmarks(inp, s, out_dir):
    minimum = s.get("min_size", 0)
    if type(minimum) not in (int, float) or not 0 <= minimum <= 200:
        raise ValueError("min_size must be between 0 and 200 points")
    out = os.path.join(out_dir, "bookmarked.pdf")
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        if not doc.is_pdf:
            raise ValueError("provide a PDF with selectable headings")
        _check_form(doc)
        if doc.get_toc():
            raise ValueError("this PDF already has bookmarks. Use a copy without an outline")
        outline = _heading_outline(doc, minimum)
        if not outline:
            raise ValueError("no headings found. Use a PDF with visible text or set min_size to the heading size in points")
        doc.set_toc(outline)
        doc.save(out, encryption=fitz.PDF_ENCRYPT_KEEP, no_new_id=True)
        props = {"format": "pdf", "pages": len(doc), "bookmarks": len(outline), "bytes": os.path.getsize(out)}
    return {"document": {"path": out, "format": "pdf", "props": props}}


def pdf_fill_form(inp, s, out_dir, data):
    out = os.path.join(out_dir, "document.pdf")
    props = _fill_form(inp, s, out, _answers(data))
    return {"document": {"path": out, "format": "pdf", "props": props}}


def _fill_form(inp, s, out, answers, *, csv_values=False):
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        _check_form(doc)
        choices = (fitz.PDF_WIDGET_TYPE_COMBOBOX, fitz.PDF_WIDGET_TYPE_LISTBOX)
        fields = {}
        pages = list(doc)    # a field stops working once its page is let go
        for page in pages:
            for field in page.widgets():
                if field.field_type == fitz.PDF_WIDGET_TYPE_SIGNATURE:
                    if doc.xref_get_key(field.xref, "V")[0] != "null":
                        raise ValueError("this PDF is signed, and editing it would break the signature")
                elif field.field_type != fitz.PDF_WIDGET_TYPE_BUTTON:
                    if field.field_name in answers and field.field_type in choices:
                        _load_options(doc, page, field)
                    fields.setdefault(field.field_name, []).append(field)
        if not fields:
            raise ValueError("this PDF has no form fields to fill in")
        unknown = [name for name in answers if name not in fields]
        if unknown:
            raise ValueError(f"this form has no field named {', '.join(map(repr, unknown))}. "
                             f"Its fields are: {', '.join(fields)}")
        buttons = (fitz.PDF_WIDGET_TYPE_CHECKBOX, fitz.PDF_WIDGET_TYPE_RADIOBUTTON)
        texts = (fitz.PDF_WIDGET_TYPE_TEXT, fitz.PDF_WIDGET_TYPE_COMBOBOX)
        formulas = {name: next(filter(None, (_formula(doc, f) for f in group)), None)
                    for name, group in fields.items() if group[0].field_type in texts}
        formulas = {name: formula for name, formula in formulas.items() if formula is not None}
        plan, changed = [], []
        for name, value in answers.items():
            group = fields[name]
            field, rows = group[0], []
            if any(f.field_type != field.field_type for f in group):
                raise ValueError(f"field {name!r} has copies of different types")
            if field.field_type in buttons:
                value = _button_value(name, group, value, csv_values=csv_values)
                same = all((_plain(f.field_value) == _state(f)) == (value == _state(f)) for f in group)
            elif field.field_type in choices:
                rows, value = _choice_value(name, field, value)
                for other in group[1:]:
                    if other.choice_values != field.choice_values or _choice_value(name, other, value) != (rows, value):
                        raise ValueError(f"field {name!r} has copies with different choices")
                current = [f.field_value for f in group]
                same = all(value == (v if isinstance(v, list) else [v] if v else []) for v in current)
            else:
                value = _text_value(name, value)
                same = all(value == (f.field_value or "") for f in group)
                for copy in group:
                    if copy.text_maxlen and len(value) > copy.text_maxlen:
                        raise ValueError(f"field {name!r} holds {copy.text_maxlen} characters at most, got {len(value)}")
            if field.field_type == fitz.PDF_WIDGET_TYPE_TEXT and any(f.field_flags & fitz.PDF_TX_FIELD_IS_PASSWORD for f in group):
                if same:
                    continue
                raise ValueError(f"field {name!r} is a password, which anyone could read in the filled PDF. Leave it out")
            if any(f.field_flags & fitz.PDF_FIELD_IS_READ_ONLY for f in group):
                if same:
                    continue
                if name not in formulas:    # people cannot type in a total, but the form itself changes it
                    raise ValueError(f"field {name!r} is read-only in this form")
            plan.append((name, group, rows, value))
            if not same:
                changed.append(name)
        outdated = _outdated(formulas, changed)
        if outdated and s.get("totals", "check") != "leave":
            raise ValueError(f"this form works out {', '.join(map(repr, outdated))} from other answers, which is not done here, so "
                             "the old value would be wrong. Give the new value as well, or set totals to leave")
        for name, group, rows, value in plan:
            # switch the old button off before the new one on: they share one stored value
            for field in sorted(group, key=lambda f: f.field_type in buttons and _state(f) == value):
                if field.field_type in buttons:
                    _switch(doc, field, value is not False and _state(field) == value)
                elif field.field_type == fitz.PDF_WIDGET_TYPE_LISTBOX:
                    _draw_list(doc, field, rows, value)
                elif field.field_type == fitz.PDF_WIDGET_TYPE_COMBOBOX:
                    # the page shows the choice's label, which may differ from the value the form stores
                    label = field.choice_values[rows[0]] if rows else value[0] if value else ""
                    owner = _owner(doc, field)
                    options = doc.xref_get_key(field.xref, "Opt")[1]
                    _draw_text(doc, field, label if isinstance(label, str) else label[1])
                    doc.xref_set_key(field.xref, "Opt", options)
                    doc.xref_set_key(owner, "V", fitz.get_pdf_str(value[0]) if value else "null")
                    doc.xref_set_key(owner, "I", f"[{rows[0]}]" if rows else "null")
                else:
                    _draw_text(doc, field, value)
        doc.save(out, garbage=3, deflate=True, encryption=fitz.PDF_ENCRYPT_KEEP, no_new_id=True)
        count = len(doc)
    props = {"format": "pdf", "pages": count, "filled": len(plan), "bytes": os.path.getsize(out)}
    if outdated:
        props["totals_not_updated"] = outdated
    return props


def _csv_rows(path):
    """The rows of a CSV as Excel saves it: semicolons where the comma is the decimal mark, or tabs in UTF-16."""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("the CSV is not UTF-8, so its letters would be damaged. Save it as CSV UTF-8 and try again") from None

    def read(separator):
        return csv.reader(io.StringIO(text, newline=""), strict=True, delimiter=separator)

    # A quoted semicolon or tab header can be invalid under the comma dialect.
    for separator in ",;\t":
        try:
            header = next(read(separator), [])
        except csv.Error:
            continue
        if len(header) > 1:
            return read(separator)
    return read(",")


def pdf_mail_merge(inp, s, out_dir, data):
    out = os.path.join(out_dir, "forms.zip")
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        rows = _csv_rows(data)
        headers = next(rows, [])
        if not headers or any(not name.strip() for name in headers):
            raise ValueError("provide a CSV header with a PDF field name for each column")
        if len(set(headers)) != len(headers):
            raise ValueError("duplicate CSV headers would give one field multiple answers")
        staged = os.path.join(work, "forms.zip")
        pdf = os.path.join(work, "form.pdf")
        count = 0
        with zipfile.ZipFile(staged, "w") as archive:
            while True:
                line = rows.line_num + 1
                try:
                    row = next(rows, None)
                    if row is None:
                        break
                    if not any(cell.strip() for cell in row):       # spreadsheets add rows of only commas at the end
                        continue
                    if len(row) != len(headers):
                        raise ValueError(f"expected {len(headers)} columns, got {len(row)}")
                    _fill_form(inp, s, pdf, dict(zip(headers, row)), csv_values=True)
                except (csv.Error, ValueError) as exc:
                    raise ValueError(f"CSV row {line}: {exc}") from exc
                count += 1
                with open(pdf, "rb") as filled, archive.open(f"{count:04d}.pdf", "w") as entry:
                    shutil.copyfileobj(filled, entry)
        if not count:
            raise ValueError("CSV has no data rows")
        os.replace(staged, out)
    return {"archive": {"path": out, "format": "zip", "props": {"documents": count, "bytes": os.path.getsize(out)}}}


def _compare_image(page, dpi, size):
    # Render the displayed crop, including rotation, annotations and form values.
    # Align the top left corners without stretching either page.
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False, annots=True)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if image.size == size:
        return image
    padded = Image.new("RGB", size, "white")
    padded.paste(image)
    return padded


def _highlight(before, after, tolerance):
    # Compare all three channels so a colour change at equal brightness still shows.
    red, green, blue = ImageChops.difference(before, after).split()
    delta = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    changed = delta.point(lambda value: 255 if value > tolerance else 0)
    if not changed.getbbox():
        return after, False
    old, new = before.convert("L"), after.convert("L")
    # Keep the surrounding page readable. Blue marks lighter pixels (ink removed),
    # orange marks darker pixels (ink added), and purple marks a change of colour.
    result = ImageOps.colorize(new, "#777777", "#ffffff")
    result.paste("#7629a5", mask=changed)
    for lighter, darker, colour in ((new, old, "#005dc2"), (old, new, "#c54d00")):
        mask = ImageChops.subtract(lighter, darker).point(lambda value: 255 if value > tolerance else 0)
        result.paste(colour, mask=ImageChops.darker(mask, changed))
    return result, True


def _comparison_page(report, number, before, after, dpi, tolerance, changed_only):
    boxes = [page.rect for page in (before, after) if page is not None]
    width, height = max(box.width for box in boxes), max(box.height for box in boxes)
    bounds = (fitz.Rect(0, 0, width, height) * fitz.Matrix(dpi / 72, dpi / 72)).irect
    size = (bounds.width, bounds.height)
    if min(size) < 1 or max(size) > 16000 or size[0] * size[1] > 16000000:
        raise ValueError(f"page {number} is too large to compare at {dpi} dpi; lower the dpi")
    if before is None or after is None:
        status = "Added" if before is None else "Removed"
        image = _compare_image(after if before is None else before, dpi, size)
        legend = "Revised page" if before is None else "Original page"
    else:
        old = _compare_image(before, dpi, size)
        new = _compare_image(after, dpi, size)
        image, changed = _highlight(old, new, tolerance)
        resized = before.rect != after.rect
        if not changed and not resized and changed_only:
            return False
        status = "Changed" if changed or resized else "Unchanged"
        legend = "Blue: lighter   Orange: darker   Purple: colour change" if changed else "No ink changes"
        if resized:
            legend += f"   |   Size: {before.rect.width:g} x {before.rect.height:g} to {after.rect.width:g} x {after.rect.height:g} pt"
    page = report.new_page(width=max(560, width), height=height + 46)
    page.insert_text((12, 17), f"Page {number} - {status}", fontname="hebo", fontsize=12)
    page.insert_text((12, 34), legend, fontsize=9)
    png = io.BytesIO()
    image.save(png, format="PNG")
    page.insert_image(fitz.Rect(0, 46, width, height + 46), stream=png.getvalue(), keep_proportion=False)
    return status != "Unchanged"


def pdf_compare(inp, s, out_dir, revised):
    pages, dpi, tolerance = s.get("pages", "all"), s.get("dpi", 144), s.get("tolerance", 0)
    if pages not in ("all", "changed"):
        raise ValueError("pages must be all or changed")
    for name, value, low, high in (("dpi", dpi, 72, 300), ("tolerance", tolerance, 0, 255)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high}")
    out = os.path.join(out_dir, "comparison.pdf")
    with fitz.open(inp) as original, fitz.open(revised) as updated, fitz.open() as report:
        for doc in (original, updated):
            _require_unlocked(doc)
            if not doc.is_pdf or not len(doc):
                raise ValueError("both inputs must be PDFs with at least one page")
        count = max(len(original), len(updated))
        changed = 0
        for i in range(count):
            before = original[i] if i < len(original) else None
            after = updated[i] if i < len(updated) else None
            changed += _comparison_page(report, i + 1, before, after, dpi, tolerance, pages == "changed")
        if not len(report):
            page = report.new_page(width=560, height=90)
            subject = "1 page" if count == 1 else f"{count} pages"
            page.insert_text((12, 30), f"No visual differences across {subject}.", fontsize=12)
        props = {"format": "pdf", "pages": len(report), "compared_pages": count, "changed_pages": changed,
                 "added_pages": max(0, len(updated) - len(original)),
                 "removed_pages": max(0, len(original) - len(updated))}
        report.save(out, deflate=True, garbage=3, no_new_id=True)
    props["bytes"] = os.path.getsize(out)
    return {"document": {"path": out, "format": "pdf", "props": props}}


def pdf_compare_text(inp, s, out_dir, revised):
    with fitz.open(inp) as original, fitz.open(revised) as updated:
        for document in (original, updated):
            _require_unlocked(document)
            if not document.is_pdf:
                raise ValueError("both inputs must be PDFs")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
        import text_compare
        return text_compare.write(original, updated, s, out_dir)


def _ink(page):
    """The share of a page that is written on. Paper may be yellow or gray, and scans have specks, shadows along
    their edges and pale writing that shines through from the other side: none of that counts."""
    picture = page.get_pixmap(dpi=72, colorspace=fitz.csRGB, alpha=False)
    image = Image.frombytes("RGB", (picture.width, picture.height), picture.samples_mv)
    del picture
    x, y = max(1, round(image.width * 0.03)), max(1, round(image.height * 0.03))
    if image.width > 4 * x and image.height > 4 * y:
        image = image.crop((x, y, image.width - x, image.height - y))
    if ImageStat.Stat(image.convert("L")).median[0] < 100:
        return 1.0                         # a dark page is printed all over, not empty
    # Light lettering and coloured ink can be as bright as the paper or brighter.
    # Measure contrast in both directions against the median of each paper channel.
    marks = Image.new("L", image.size)
    for band, paper in zip(image.getbands(), ImageStat.Stat(image).median):
        contrast = image.getchannel(band).point(lambda value: 255 if abs(value - paper) > 45 else 0)
        marks = ImageChops.lighter(marks, contrast)
    solid = marks.filter(ImageFilter.MinFilter(3)).histogram()[255] * 9     # wider than two dots
    lines = marks.filter(ImageFilter.BoxBlur(1)).histogram()
    drawn = sum(lines[85:])                 # at least three marks close together, such as letters and thin lines
    return max(solid, drawn) / (image.width * image.height)


def _untouched(page):
    """Whether the page has one even shade up to its edges. The strictest look: a speck or the palest word is content."""
    picture = page.get_pixmap(dpi=144, colorspace=fitz.csRGB, alpha=False)
    shades = Image.frombytes("RGB", (picture.width, picture.height), picture.samples).getextrema()
    return all(low == high for low, high in shades) and min(low for low, _ in shades) >= 100      # dark all over is printed


def pdf_remove_blank_pages(inp, s, out_dir):
    least = float(s.get("tolerance", 0.002)) / 100
    out = os.path.join(out_dir, "document.pdf")
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        if not doc.is_pdf or not len(doc):
            raise ValueError("needs a PDF with at least one page")
        empty = []
        for page in doc:
            # Include notes, widgets and links even when the viewer cannot
            # resolve their action (for example, a named Print command).
            if page.annot_xrefs():
                continue
            if _ink(page) <= least if least else _untouched(page):
                empty.append(page.number)
        count = len(doc)
        if len(empty) == count:
            raise ValueError("every page is empty, so nothing would be left. If they hold very faint writing, set "
                             "tolerance to 0")
        if s.get("keep_pairs", False):      # a sheet of paper goes only when both of its sides are empty
            gone = set(empty)
            empty = [n for n in empty if (n ^ 1) in gone or (n ^ 1) >= count]
        if empty:
            doc.delete_pages(empty)
        doc.save(out, garbage=3, deflate=True, no_new_id=True)
        left = len(doc)
    return {"document": {"path": out, "format": "pdf", "props": {
        "format": "pdf", "pages": left, "removed": len(empty), "removed_pages": [n + 1 for n in empty],
        "bytes": os.path.getsize(out)}}}


def _print_boxes(page, obj, min_bleed, issues):
    """Compare boxes in unrotated PDF coordinates, then size the finished sheet."""
    unit = mupdf.pdf_dict_gets(obj, "UserUnit")
    scale = mupdf.pdf_to_real(unit) if unit.m_internal else 1
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid UserUnit on page {page.number + 1}")
    mm = scale * 25.4 / 72

    def box(name, missing_code):
        value = mupdf.pdf_dict_gets(obj, name)
        if not value.m_internal:
            if min_bleed:
                issues.append({"code": missing_code})
            return crop, False
        if mupdf.pdf_array_len(value) == 4:
            coords = [mupdf.pdf_array_get(value, i) for i in range(4)]
            if all(mupdf.pdf_is_number(c) for c in coords):
                rect = fitz.Rect([mupdf.pdf_to_real(c) for c in coords]).normalize()
                if not rect.is_empty and not rect.is_infinite and all(map(math.isfinite, rect)):
                    return rect, True
        issues.append({"code": "invalid_box", "box": name})
        return None, True

    media = page.mediabox
    crop = page.cropbox
    # PyMuPDF exposes CropBox from the top, but MediaBox uses the PDF origin.
    crop = fitz.Rect(crop.x0, media.y1 - crop.y1, crop.x1, media.y1 - crop.y0)
    trim, has_trim = box("TrimBox", "missing_trim_box")
    bleed, has_bleed = box("BleedBox", "missing_bleed_box")
    for name, rect in (("TrimBox", trim), ("BleedBox", bleed)):
        if rect is not None and not media.contains(rect):
            issues.append({"code": "box_outside_media", "box": name})
    if trim is None:
        return None, None
    size = [trim.width * mm, trim.height * mm]
    if page.rotation in (90, 270):
        size.reverse()
    if bleed is None:
        return size, None
    edges = {"left": trim.x0 - bleed.x0, "bottom": trim.y0 - bleed.y0,
             "right": bleed.x1 - trim.x1, "top": bleed.y1 - trim.y1}
    margins = {edge: round(points * mm, 3) for edge, points in edges.items()}
    outside = [edge for edge, margin in margins.items() if margin < 0]
    if outside:
        issues.append({"code": "trim_outside_bleed", "edges": outside})
    elif min_bleed and has_trim and has_bleed:
        short = [edge for edge, margin in margins.items() if margin < min_bleed]
        if short:
            issues.append({"code": "insufficient_bleed", "edges": short})
    return size, margins


def _print_fonts(page, issues):
    # Font resources include those in nested forms. Type 3 embeds glyphs as page instructions.
    fonts = []
    seen = set()
    for xref, extension, kind, name, resource, _ in page.get_fonts():
        key = xref or (resource, name)
        if key in seen:
            continue
        seen.add(key)
        embedded = kind == "Type3" or extension != "n/a"
        fonts.append({"name": name or resource, "embedded": embedded})
        if not embedded:
            issues.append({"code": "font_not_embedded", "font": name or resource})
    return fonts


def _print_images(page, min_dpi, issues):
    images = page.get_image_info()
    for number, image in enumerate(images, 1):
        # The two vectors are the placed image axes, even when rotated or skewed.
        a, b, c, d = image["transform"][:4]
        width, height = math.hypot(a, b), math.hypot(c, d)
        if not width or not height or not math.isfinite(width + height):
            issues.append({"code": "unknown_image_dpi", "image": number})
            continue
        dpi = [72 * image["width"] / width, 72 * image["height"] / height]
        if min(dpi) < min_dpi:
            # Keep near-threshold failures distinguishable from a passing value.
            shown = [v if v < min_dpi <= round(v, 2) else round(v, 2) for v in dpi]
            issues.append({"code": "low_image_dpi", "image": number, "dpi": shown,
                           "pixels": [image["width"], image["height"]]})
    return len(images)


def pdf_preflight(inp, s, out_dir):
    min_dpi, min_bleed = s.get("min_dpi", 300), s.get("min_bleed_mm", 0)
    if type(min_dpi) is not int or not 1 <= min_dpi <= 9600:
        raise ValueError("min_dpi must be an integer from 1 to 9600")
    if type(min_bleed) not in (int, float) or not 0 <= min_bleed <= 100:
        raise ValueError("min_bleed_mm must be from 0 to 100")
    pages, flagged = [], []
    reference = None
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        if not doc.is_pdf or not len(doc):
            raise ValueError("supply a PDF with at least one page")
        pdf = mupdf.pdf_document_from_fz_document(doc.this)
        for number, page in enumerate(doc, 1):
            issues = []
            obj = mupdf.pdf_load_object(pdf, page.xref)
            size, margins = _print_boxes(page, obj, min_bleed, issues)
            if size:
                if reference is None:
                    reference = size
                elif any(abs(a - b) > 0.1 for a, b in zip(size, reference)):
                    issues.append({"code": "page_size_mismatch", "expected_mm": [round(v, 3) for v in reference]})
            fonts = _print_fonts(page, issues)
            count = _print_images(page, min_dpi, issues)
            pages.append({"page": number, "trim_size_mm": [round(v, 3) for v in size] if size else None,
                          "bleed_mm": margins, "fonts": fonts, "image_count": count, "issues": issues})
            if issues:
                flagged.append(number)
    out = os.path.join(out_dir, "preflight.json")
    with open(out, "w", encoding="utf-8", newline="\n") as stream:
        json.dump({"min_dpi": min_dpi, "min_bleed_mm": min_bleed, "pages_with_issues": flagged,
                   "pages": pages}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return {"report": {"path": out, "format": "json",
                       "props": {"pages": len(pages), "pages_with_issues": len(flagged)}}}



def _mark_box(value, name, page_number):
    """Read the PDF's own unrotated bottom-left coordinates, without silent box defaults."""
    if mupdf.pdf_array_len(value) == 4:
        coords = [mupdf.pdf_array_get(value, i) for i in range(4)]
        if all(mupdf.pdf_is_number(c) for c in coords):
            rect = fitz.Rect([mupdf.pdf_to_real(c) for c in coords]).normalize()
            if not rect.is_empty and not rect.is_infinite and all(map(math.isfinite, rect)):
                return rect
    raise ValueError(f"page {page_number} has an invalid {name}")


def _pdf_numbers(values):
    # PDF numbers do not allow exponential notation. Keep the existing raw coordinates
    # and enough fractional digits for millimetre-sized marks even with UserUnit.
    return " ".join(f"{value:.10f}".rstrip("0").rstrip(".") or "0" for value in values)


def _new_pdf_stream(doc, contents):
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, contents.encode("ascii"))
    return xref


def _mark_page(doc, page, length_mm, gap_mm):
    number = page.number + 1
    pdf = mupdf.pdf_document_from_fz_document(doc.this)
    obj = mupdf.pdf_load_object(pdf, page.xref)

    def box(name, fallback=None, inherited=False):
        value = (mupdf.pdf_dict_get_inheritable(obj, mupdf.pdf_new_name(name))
                 if inherited else mupdf.pdf_dict_gets(obj, name))
        return _mark_box(value, name, number) if value.m_internal else fallback

    media = box("MediaBox", inherited=True)
    if media is None:
        raise ValueError(f"page {number} has no MediaBox")
    crop = box("CropBox", media, inherited=True)
    trim, bleed = box("TrimBox", crop), box("BleedBox", crop)
    if not (media.contains(crop) and crop.contains(bleed) and bleed.contains(trim)):
        raise ValueError(f"page {number} needs valid TrimBox and BleedBox inside its visible CropBox. "
                         "Export a PDF with the full artwork and bleed visible first")
    unit = mupdf.pdf_dict_gets(obj, "UserUnit")
    scale = mupdf.pdf_to_real(unit) if unit.m_internal and mupdf.pdf_is_number(unit) else 1
    if unit.m_internal and (not mupdf.pdf_is_number(unit) or not math.isfinite(scale) or not 0 < scale <= 75000):
        raise ValueError(f"page {number} has an invalid UserUnit")
    length, gap, padding = (mm * 72 / (25.4 * scale) for mm in (length_mm, gap_mm, 0.5))
    margin = length + gap + padding
    expanded = fitz.Rect(crop.x0 - margin, crop.y0 - margin, crop.x1 + margin, crop.y1 + margin)
    if not all(map(math.isfinite, expanded)) or not (
            expanded.x0 < crop.x0 < crop.x1 < expanded.x1
            and expanded.y0 < crop.y0 < crop.y1 < expanded.y1):
        raise ValueError(f"page {number} cannot be enlarged safely")

    # Annotations are outside the page content stream. Expanding the visible crop
    # could expose previously clipped annotations, so reject those rather than moving them.
    annots = mupdf.pdf_dict_gets(obj, "Annots")
    for i in range(mupdf.pdf_array_len(annots)):
        annotation = mupdf.pdf_array_get(annots, i)
        rect = _mark_box(mupdf.pdf_dict_gets(annotation, "Rect"), "annotation rectangle", number)
        if not crop.contains(rect):
            raise ValueError(f"page {number} has an annotation outside its visible page. "
                             "Move or remove it before adding print marks")

    # All original content remains in its original coordinate system. Clip it to
    # the old visible page so enlarging the crop cannot reveal off-page artwork.
    # Balance its graphics state first, then add a separate clip and mark stream.
    page.wrap_contents()
    contents = page.get_contents()
    prefix = _new_pdf_stream(doc, "q\n" + _pdf_numbers((crop.x0, crop.y0, crop.width, crop.height)) + " re W n\n")
    lines = ["Q", "q", "0 0 0 1 K", _pdf_numbers((0.25 / scale,)) + " w", "0 J", "[] 0 d"]
    for x in (trim.x0, trim.x1):
        for start, end in ((crop.y0 - gap - length, crop.y0 - gap), (crop.y1 + gap, crop.y1 + gap + length)):
            lines.append(f"{_pdf_numbers((x, start))} m {_pdf_numbers((x, end))} l")
    for y in (trim.y0, trim.y1):
        for start, end in ((crop.x0 - gap - length, crop.x0 - gap), (crop.x1 + gap, crop.x1 + gap + length)):
            lines.append(f"{_pdf_numbers((start, y))} m {_pdf_numbers((end, y))} l")
    lines += ["S", "Q", ""]
    suffix = _new_pdf_stream(doc, "\n".join(lines))
    doc.xref_set_key(page.xref, "Contents", "[" + " ".join(f"{xref} 0 R" for xref in [prefix, *contents, suffix]) + "]")

    # Set the dictionary boxes directly; set_mediabox() would delete the other
    # page boxes. Materialize the old effective trim/bleed defaults before
    # enlarging the visible page, which would otherwise change their meaning.
    for name, rect in (("MediaBox", media | expanded), ("CropBox", expanded),
                       ("TrimBox", trim), ("BleedBox", bleed)):
        doc.xref_set_key(page.xref, name, "[" + _pdf_numbers(rect) + "]")


def pdf_print_marks(inp, s, out_dir):
    length, gap = s.get("length_mm", 5), s.get("gap_mm", 2)
    for name, value, minimum in (("length_mm", length, 1), ("gap_mm", gap, 0.5)):
        if type(value) not in (int, float) or not minimum <= value <= 30:
            raise ValueError(f"{name} must be a number from {minimum} to 30")
    out = os.path.join(out_dir, "print-marks.pdf")
    with fitz.open(inp) as doc:
        _require_unlocked(doc)
        if not doc.is_pdf or not len(doc):
            raise ValueError("provide a PDF with at least one page")
        if doc.metadata.get("encryption"):
            raise ValueError("decrypt this PDF before adding print marks")
        _check_form(doc)
        for page in doc:
            _mark_page(doc, page, length, gap)
        pages = len(doc)
        doc.save(out, deflate=True, garbage=3, no_new_id=True)
    return {"document": {"path": out, "format": "pdf", "props": {"format": "pdf", "pages": pages,
                                                               "marks": pages * 8, "bytes": os.path.getsize(out)}}}


def image_to_cross_stitch(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import cross_stitch
    return cross_stitch.write(inp, s, out_dir)


def pdf_trim_margins(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import margins
    return margins.write(inp, s, out_dir)


def pdf_grayscale(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import grayscale
    return grayscale.write(inp, s, out_dir)


HANDLERS = {
    "image.convert.cross-stitch": image_to_cross_stitch,
    "image.convert.pdf": images_to_pdf,
    "image.layers.to-psd": layers_to_psd,
    "document.pdf.redact": pdf_redact,
    "document.pdf.fill-form": pdf_fill_form,
    "document.pdf.mail-merge": pdf_mail_merge,
    "document.pdf.compress": pdf_compress,
    "document.pdf.grayscale": pdf_grayscale,
    "document.pdf.compare": pdf_compare,
    "document.compare.text": pdf_compare_text,
    "document.pdf.preflight": pdf_preflight,
    "document.pdf.print-marks": pdf_print_marks,
    "document.pdf.booklet": pdf_booklet,
    "document.pdf.trim-margins": pdf_trim_margins,
    "document.pdf.impose": pdf_impose,
    "document.pdf.mini-zine": pdf_mini_zine,
    "document.pdf.interleave": pdf_interleave,
    "document.pdf.remove-blank-pages": pdf_remove_blank_pages,
    "document.pdf.split-spreads": pdf_split_spreads,
    "document.pdf.bookmarks": pdf_bookmarks,
    "document.pdf.split-bookmarks": pdf_split_bookmarks,
    "document.pdf.table-of-contents": table_of_contents.build,
    "document.scan.cleanup": scan_cleanup,
    "vector.convert.to-svg": vector_to_svg,
    "document.extract.attachments": extract_attachments,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    inputs = params["inputs"]
    args = [(inputs.get("document") or next(iter(inputs.values())))["path"],
            params.get("settings") or {}, params["output_dir"]]
    if cap in ("document.pdf.fill-form", "document.pdf.mail-merge"):
        args.append(inputs["data"]["path"])
    elif cap in ("document.pdf.compare", "document.compare.text", "document.pdf.interleave"):
        port = "backs" if cap == "document.pdf.interleave" else "revised"
        if not inputs.get(port, {}).get("path"):
            raise ValueError(f"supply a second PDF as {port}")
        args.append(inputs[port]["path"])
    return {"outputs": HANDLERS[cap](*args)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(fitz, "version", ("1.27.2.3",))[0],
            "bindings": [f"{k}@1" for k in HANDLERS]}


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
            resp = _error(rid, "provider.unsupported", f"pymupdf does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            fix = "check that the input is a valid PDF"
            capability = (req.get("params") or {}).get("capability", "").split("@")[0]
            if capability == "document.pdf.mail-merge":
                fix = "check the fillable PDF and match the UTF-8 CSV headers and values to its fields"
            elif capability == "document.extract.attachments":
                fix = "use a PDF with files attached, each under its own plain file name"
            elif (req.get("params") or {}).get("capability", "").split("@")[0] == "image.convert.pdf":
                fix = "open the named picture in an image viewer, save it again as JPEG or PNG and retry"
            elif capability in ("document.pdf.grayscale", "document.pdf.trim-margins"):
                fix = "use a PDF that opens without a password, and write pages as in 1,3-5"
            elif capability == "document.pdf.mini-zine":
                fix = "use an unlocked PDF with 1 to 8 pages and no layers, and change the setting that the message names"
            elif capability == "image.convert.cross-stitch":
                fix = "use an ordinary picture such as a PNG or JPEG, and change the setting that the message names"
            elif isinstance(exc, PasswordProtected):
                fix = "run document.pdf.decrypt with its password, then run this again on the unlocked copy"
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", fix)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
