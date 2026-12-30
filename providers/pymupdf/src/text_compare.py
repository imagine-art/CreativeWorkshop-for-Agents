"""Word-by-word comparison of two PDF versions. Pages and line breaks do not count, only the wording."""
import difflib
import html
import io
import json
import os
import re
import unicodedata

import fitz

MM = 72 / 25.4
MOST_WORDS = 60_000           # of one version: the time grows with the square, about 15 seconds at this size
BREAK = "\ue000"             # where a line was broken at a hyphen
LONGEST = 60                  # characters kept together; MuPDF drops what runs past the edge of the page
CHARACTER = "\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uff65\U00020000-\U0002ffff"
CJK = re.compile(f"[{CHARACTER}]")
PARTS = re.compile(f"[{CHARACTER}]|[^{CHARACTER}]+")
STYLE = """
body { font-family: sans-serif; font-size: 11px; line-height: 1.45; }
h1 { font-size: 15px; }
p { margin: 0 0 8px 0; }
.page { color: #666666; font-size: 8px; margin: 10px 0 2px 0; }
.del { color: #b00020; text-decoration: line-through; }
.ins { color: #0b6b2f; text-decoration: underline; }
"""


def words(document, margin):
    """Every word as (text, page number, paragraph), in reading order. Chinese and Japanese are read by character."""
    found = []
    broken = None  # A word can continue in another text block or on the next page.
    for number, page in enumerate(document, 1):
        keep = page.rect + (0, margin, 0, -margin)
        # Joined letters such as "ff" are read as separate ones, or typesetting alone would look like a change.
        flags = fitz.TEXTFLAGS_WORDS & ~fitz.TEXT_PRESERVE_LIGATURES
        lines = page.get_text("words", flags=flags)
        for i, (x0, y0, x1, y1, text, block, line, _) in enumerate(lines):
            # get_text reports unrotated places; the margin is that of the page as it is shown.
            if margin and not (fitz.Rect(x0, y0, x1, y1) * page.rotation_matrix).intersects(keep):
                continue
            ends_line = i + 1 == len(lines) or lines[i + 1][5:7] != (block, line)
            cut = ends_line and len(text) > 1 and text[-1] in "-\u00ad" and not CJK.search(text)
            text = unicodedata.normalize("NFC", text)
            start = (number, block)
            if broken and text[:1].islower():
                head, start, soft = broken
                # A broken word is kept as "infor<BREAK>mation" until both versions are read: only they can tell
                # whether that hyphen belongs to the word. A soft hyphen never does.
                text = head + ("" if soft else BREAK) + text
                found.pop()
            broken = (text[:-1], start, text[-1] == "\u00ad") if cut else None
            found.extend((part, start[0], start) for part in PARTS.findall(text.replace("\u00ad", "")))
        if len(found) > MOST_WORDS:
            raise ValueError(f"a version has more than {MOST_WORDS} words; compare it in parts with "
                             "document.pdf.extract-pages")
    if not found:
        raise ValueError("a version has no text to compare. For a scanned document, run document.ocr.searchable-pdf first")
    return found


def mend(versions):
    """Settle each word broken across lines: hyphenated if either version writes it so, else joined."""
    written = {word[0].rstrip(".,;:!?)").casefold() for version in versions for word in version}

    def settle(text):
        if BREAK not in text:
            return text
        hyphenated = text.replace(BREAK, "-")
        return hyphenated if hyphenated.rstrip(".,;:!?)").casefold() in written else text.replace(BREAK, "")

    return [[(settle(text), page, paragraph) for text, page, paragraph in version] for version in versions]


def joined(parts):
    """Words as one line of text: a space between them, but none between Chinese or Japanese characters."""
    text = ""
    for part in parts:
        if text and not (CJK.match(text[-1]) and CJK.match(part[0])):
            text += " "
        text += part
    return text


def differences(old, new, ignore_case):
    def key(word):
        return word[0].casefold() if ignore_case else word[0]

    matcher = difflib.SequenceMatcher(None, [key(w) for w in old], [key(w) for w in new], autojunk=False)
    return matcher.get_opcodes()


def change_list(old, new, opcodes):
    changes = []
    for tag, a, b, c, d in opcodes:
        if tag == "equal":
            continue
        changes.append({
            "type": {"insert": "added", "delete": "removed", "replace": "replaced"}[tag],
            "old": joined(w[0] for w in old[a:b]), "new": joined(w[0] for w in new[c:d]),
            # Where nothing stands on one side, the page where it would be.
            "old_page": old[min(a, len(old) - 1)][1], "new_page": new[min(c, len(new) - 1)][1]})
    return changes


def counterparts(old, new, opcodes):
    """For each word of the old version, the new paragraph that its own paragraph lives on in, or None."""
    matched = {a + i: new[c + i][2] for tag, a, b, c, _ in opcodes if tag == "equal" for i in range(b - a)}
    found = [None] * len(old)
    for order in (range(len(old) - 1, -1, -1), range(len(old))):    # the next matched word first, then the last one
        near = {}
        for i in order:
            paragraph = old[i][2]
            if i in matched:
                near[paragraph] = matched[i]
            found[i] = found[i] or near.get(paragraph)
    return found


def paragraphs(old, new, opcodes):
    """The merged text as (page label, [(style, word)]), following the new version's paragraphs.

    Removed words stay with their paragraph; one that is gone altogether is shown where it was.
    """
    merged, survivors = {}, counterparts(old, new, opcodes)

    def add(key, label, style, text):
        merged.setdefault(key, (label, []))[1].append((style, text))

    for tag, a, b, c, d in opcodes:
        if tag != "equal":
            for i in range(a, b):
                text, page, paragraph = old[i]
                if survivors[i]:
                    add(("new", survivors[i]), f"page {survivors[i][0]}", "del", text)
                else:
                    add(("old", paragraph), f"removed from page {page}", "del", text)
        for text, page, paragraph in new[c:d]:
            add(("new", paragraph), f"page {page}", "" if tag == "equal" else "ins", text)
    return list(merged.values())


def markup(merged, show):
    parts, last = ["<h1>Changes in wording</h1>",
                   '<p><span class="del">removed</span> &#160; <span class="ins">added</span></p>'], None
    changed = [(label, run) for label, run in merged if any(style for style, _ in run)]
    if not changed:
        parts.append("<p>No differences in wording.</p>")
    for label, run in (changed if show == "changes" else merged):
        if label != last:
            parts.append(f'<p class="page">{label}</p>')
            last = label
        spans, start = [], 0
        for i in range(1, len(run) + 1):
            if i == len(run) or run[i][0] != run[start][0]:
                text = joined(word for _, word in run[start:i])
                text = html.escape(re.sub(rf"(\S{{{LONGEST}}})(?=\S)", r"\1 ", text) if not CJK.search(text) else text)
                space = "" if not spans or CJK.match(run[start - 1][1][-1]) and CJK.match(run[start][1][0]) else " "
                spans.append(space + (f'<span class="{run[start][0]}">{text}</span>' if run[start][0] else text))
                start = i
        parts.append(f"<p>{''.join(spans)}</p>")
    return "".join(parts)


def render(body, out):
    page = fitz.paper_rect("a4")
    story, held = fitz.Story(body, user_css=STYLE), io.BytesIO()
    writer = fitz.DocumentWriter(held)
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(page + (48, 48, -48, -48))
        story.draw(device)
        writer.end_page()
    writer.close()
    with fitz.open("pdf", held.getvalue()) as document:
        document.set_metadata({})
        document.subset_fonts()
        document.save(out, deflate=True, garbage=3, no_new_id=True)
        return len(document)


def write(first, second, settings, out_dir):
    show, ignore_case = settings.get("show", "changes"), bool(settings.get("ignore_case", False))
    margin = float(settings.get("ignore_margin", 0))
    if show not in ("changes", "all"):
        raise ValueError("show must be changes or all")
    if not 0 <= margin <= 60:
        raise ValueError("ignore_margin must be from 0 to 60 millimetres")
    old, new = mend([words(first, margin * MM), words(second, margin * MM)])
    opcodes = differences(old, new, ignore_case)
    changes = change_list(old, new, opcodes)
    counts = {"changes": len(changes),
              "added_words": sum(d - c for tag, _, _, c, d in opcodes if tag != "equal"),
              "removed_words": sum(b - a for tag, a, b, _, _ in opcodes if tag != "equal")}
    report_path, out = os.path.join(out_dir, "changes.json"), os.path.join(out_dir, "changes.pdf")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({**counts, "changes": changes}, f, indent=2, ensure_ascii=False)
    pages = render(markup(paragraphs(old, new, opcodes), show), out)
    return {"document": {"path": out, "format": "pdf", "props": {"format": "pdf", "pages": pages, **counts}},
            "report": {"path": report_path, "format": "json", "props": counts}}
