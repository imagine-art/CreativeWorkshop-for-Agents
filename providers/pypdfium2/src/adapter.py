"""pypdfium2 provider: speaks provider-protocol@1 for PDF text extraction and page rendering."""
import ctypes
import json
import os
import re
import sys
import unicodedata

from PIL import Image
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # tools run isolated: name our own folder
import word_count  # noqa: E402

PROVIDER = "pypdfium2"
NONSPACE = re.compile(r"\S")
RIGHT_TO_LEFT = ("R", "AL")


def _parse_pages(spec, total):
    """The chosen pages, counted from 0. Understands the same words as the utilities that change a PDF."""
    text = re.sub("[\u2010-\u2015]", "-", str(spec or "").strip().lower())     # phones and word processors change the dash
    if not text:
        return list(range(total))
    picked = []
    for part in text.split(","):
        part = part.strip()
        if part in ("odd", "even"):
            start = 0 if part == "odd" else 1
            picked.extend(range(start, total, 2))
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
        picked.extend(range(low - 1, high))
    if not picked:
        raise ValueError(f"page selection {str(spec)!r} matches no page: this PDF has {total} page{'s' * (total != 1)}")
    return picked


def _open(path):
    try:
        return pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        if "password" in str(exc).lower():
            raise ValueError("this PDF is password-protected. Run document.pdf.decrypt on it first") from exc
        raise


def _clean(text):
    """PDFium ends lines with CRLF, and puts a control character where a hyphen ends a line."""
    return text.replace("\r\n", "\n").replace("\x02", "-\n").strip()


def _flipped(textpage, characters, word, start, end):
    """Whether PDFium gives the letters of an Arabic, Urdu or Hebrew word from left to right.

    characters has the PDFium index of every letter of the page's text. Where they do not fit, the word stays as it is.
    """
    indices = characters[start:end]
    if [pdfium_c.FPDFText_GetUnicode(textpage, index) for index in indices] != [ord(letter) for letter in word]:
        return False
    line = pdfium_c.FS_MATRIX()       # also says how the text is turned on the page
    if not pdfium_c.FPDFText_GetMatrix(textpage, indices[0], line):
        return False
    pens, middles = [], []       # how far along the line
    for index in indices:
        x, y = ctypes.c_double(), ctypes.c_double()
        pdfium_c.FPDFText_GetCharOrigin(textpage, index, x, y)
        left, bottom, right, top = textpage.get_charbox(index, loose=True)
        pens.append(x.value * line.a + y.value * line.b)
        middles.append((left + right) / 2 * line.a + (bottom + top) / 2 * line.b)
    if sum(middles) < sum(pens):
        return False        # a letter lies ahead of the pen, so in a page inside a page PDFium does not give its real place
    # Two letters in one shape have the same pen position, but each has its part of the box.
    steps = [pen_step if abs(pen_step) > 0.001 else middle_step for pen_step, middle_step in (
        (pens[n] - pens[n - 1], middles[n] - middles[n - 1]) for n in range(1, len(pens)))]
    return sum(step > 0 for step in steps) > sum(step < 0 for step in steps)


def _marked_word(textpage, indices, run):
    # PDFium can reverse parts of a word independently. A leading vowel lost its base.
    matrix = pdfium_c.FS_MATRIX()
    if len(indices) != len(run) or not pdfium_c.FPDFText_GetMatrix(textpage, indices[0], matrix):
        return run

    def along(n):
        x, y = ctypes.c_double(), ctypes.c_double()
        pdfium_c.FPDFText_GetCharOrigin(textpage, indices[n], x, y)
        return x.value * matrix.a + y.value * matrix.b

    return _reverse_clusters("".join(run[n] for n in sorted(range(len(run)), key=along)))


def _reverse_clusters(run):
    """Keep each vowel mark with its base when reversing the letters."""
    clusters = []
    for char in run:
        if clusters and unicodedata.bidirectional(char) == "NSM":
            clusters[-1] += char
        else:
            clusters.append(char)
    return "".join(reversed(clusters))


def _turn_words(textpage, text, places, drawn):
    """Put the letters of flipped words in the order of reading. places and drawn have the index of every letter in text
    and on the whole page."""
    characters = [n for n in range(textpage.count_chars()) if pdfium_c.FPDFText_GetUnicode(textpage, n)]
    letters, start = list(text), 0
    while start < len(places):
        end = start + 1
        first = unicodedata.bidirectional(text[places[start]])
        if first in RIGHT_TO_LEFT or first == "NSM":
            while end < len(places) and places[end] == places[end - 1] + 1 and drawn[end] == drawn[end - 1] + 1 and (
                    unicodedata.bidirectional(text[places[end]]) in (*RIGHT_TO_LEFT, "NSM")):
                end += 1
            word = slice(places[start], places[end - 1] + 1)
            run = text[word]
            lo, hi = drawn[start], drawn[end - 1] + 1
            if first == "NSM" and any(unicodedata.bidirectional(c) in RIGHT_TO_LEFT for c in run):
                letters[word] = _marked_word(textpage, characters[lo:hi], run)
            elif first in RIGHT_TO_LEFT and end - start > 1 and _flipped(textpage, characters, run, lo, hi):
                letters[word] = _reverse_clusters(run)
        start = end
    return "".join(letters)


def _page_text(textpage):
    """The text on a page, with a space between table cells. PDFium leaves it out when text is read by area.

    Read as a whole the text has a break there, but also inside words with a raised or lowered letter, so the gap decides.
    """
    text = textpage.get_text_bounded()
    if not text:
        return ""
    full = textpage.get_text_range().replace("\ufffe", "\x02")
    turn = any(unicodedata.bidirectional(letter) in RIGHT_TO_LEFT for letter in text)
    if full == text and not turn:
        return _clean(text)
    # The index API refers to UTF-16 code units.
    if not full.isascii() and len(full.encode("utf-16-le")) != 2 * len(full):
        return _clean(text)

    visible = "".join(text.split())
    drawn = list(NONSPACE.finditer(full))
    if visible != "".join(full.split()):
        # Bounded extraction omits glyphs entirely outside the page or crop box.
        left, bottom, right, top = textpage.page.get_bbox()
        visible_glyphs = []
        for match in drawn:
            index = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, match.start())
            if index >= 0:
                x0, y0, x1, y1 = textpage.get_charbox(index)
                if x1 >= left and x0 <= right and y1 >= bottom and y0 <= top:
                    visible_glyphs.append(match)
        drawn = visible_glyphs
        if visible != "".join(match.group() for match in drawn):
            return _clean(text)

    places = [match.start() for match in NONSPACE.finditer(text)]
    if turn:
        text = _turn_words(textpage, text, places, [match.start() for match in drawn])
    parts, start = [], 0
    for n in range(1, len(places)):
        before, after = drawn[n - 1].start(), drawn[n].start()
        if places[n] == places[n - 1] + 1 and after > before + 1 and full[before + 1:after].isspace():
            before = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, before)
            after = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, after)
            if before < 0 or after < 0:
                continue
            _, low, right, high = textpage.get_charbox(before, loose=True)
            if textpage.get_charbox(after, loose=True)[0] - right > (high - low) / 2:
                parts.append(text[start:places[n]])
                start = places[n]
    return _clean(" ".join([*parts, text[start:]]))


def _upright(pdf, index):
    """The page, turned in memory so that most of its text is upright. PDFium mixes up the lines of other text.

    The page's own rotation does not tell: some pages are shown turned to make sideways text upright, others hold upright text.
    """
    page = pdf[index]
    textpage, line, turns = page.get_textpage(), pdfium_c.FS_MATRIX(), [0] * 4
    for n in range(textpage.count_chars()):
        if pdfium_c.FPDFText_GetMatrix(textpage, n, line) and (line.a or line.b):
            sideways = abs(line.b) > abs(line.a)
            turns[sideways + 2 * ((line.b if sideways else line.a) < 0)] += 1
    textpage.close()
    turn = turns.index(max(turns))      # in quarters, against the clock
    if turn:
        left, bottom, right, top = page.get_bbox()
        width, height = (top - bottom, right - left) if turn % 2 else (right - left, top - bottom)
        back = {1: (0, -1, 1, 0, -bottom, right), 2: (-1, 0, 0, -1, right, top), 3: (0, 1, -1, 0, top, -left)}[turn]
        pdfium_c.FPDFPage_TransFormWithClip(page, pdfium_c.FS_MATRIX(*back), None)
        page.set_mediabox(0, 0, width, height)
        page.set_cropbox(0, 0, width, height)
    if turn or page.get_rotation():
        page.set_rotation(0)
        page.close()
        page = pdf[index]       # PDFium only sees the change in a page it opens again
    return page


def _texts(inp, pages):
    """The text of each chosen page and its number, from 1."""
    pdf = _open(inp)
    try:
        total = len(pdf)
        indices = _parse_pages(pages, total)
        chunks = []
        for idx in indices:
            page = _upright(pdf, idx)
            tp = page.get_textpage()
            try:
                chunks.append(_page_text(tp))
            finally:
                tp.close()
                page.close()
    finally:
        pdf.close()
    return chunks, [idx + 1 for idx in indices]


def analyze_words(inp, s, out_dir):
    texts, numbers = _texts(inp, s.get("pages", ""))
    found = word_count.report(texts, numbers, int(s.get("words_per_minute", 230)),
                              int(s.get("spoken_words_per_minute", 130)))
    out = os.path.join(out_dir, "word-count.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(found, f, indent=2)
    return {"report": {"path": out, "format": "json", "props": {"words": found["words"], "pages": found["pages"]}}}


def extract_text(inp, s, out_dir):
    chunks, numbers = _texts(inp, s.get("pages", ""))
    text = "\n\n".join(chunks) + "\n"
    out = os.path.join(out_dir, "extracted.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return {"text": {"path": out, "format": "txt", "props": {"pages": len(numbers), "characters": len(text)}}}


def render_pages(inp, s, out_dir):
    page_num = int(s.get("page", 1))
    dpi = int(s.get("dpi", 150))
    fmt = s.get("format", "png")
    scale = dpi / 72.0

    pdf = _open(inp)
    try:
        pdf.init_forms()  # without this PDFium leaves filled form fields blank
        total = len(pdf)
        if total == 0:
            raise ValueError("PDF has no pages")
        if page_num == 0:
            indices = list(range(total))
        else:
            if page_num < 1 or page_num > total:
                raise ValueError(f"page {page_num} out of range (PDF has {total} pages)")
            indices = [page_num - 1]
        imgs = []
        for idx in indices:
            page = pdf[idx]
            try:
                bitmap = page.render(scale=scale)
                imgs.append(bitmap.to_pil().convert("RGB"))
            finally:
                page.close()
    finally:
        pdf.close()

    if len(imgs) == 1:
        final = imgs[0]
    else:
        w = max(im.width for im in imgs)
        h = sum(im.height for im in imgs)
        final = Image.new("RGB", (w, h), (255, 255, 255))
        y = 0
        for im in imgs:
            final.paste(im, (0, y))
            y += im.height

    ext = "jpg" if fmt == "jpeg" else fmt
    out = os.path.join(out_dir, f"page.{ext}")
    if fmt == "jpeg" and max(final.size) > 65500:
        raise ValueError(f"{final.width}x{final.height} is over JPEG's 65500 pixel limit; "
                         "use format png, a lower dpi or a single page")
    final.save(out, fmt.upper(), dpi=(dpi, dpi))  # so it prints at the size of the page
    return {"image": {"path": out, "format": fmt,
                      "props": {"width": final.width, "height": final.height, "dpi": dpi,
                                "pages_rendered": len(imgs), "format": fmt}}}


HANDLERS = {
    "document.analyze.word-count": analyze_words,
    "document.extract.text": extract_text,
    "document.render.pages": render_pages,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["document"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(pdfium, "__version__", "5.15.2"),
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
            resp = _error(rid, "provider.unsupported", f"pypdfium2 does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid PDF")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
