"""List the tracked changes and comments of a Word file.

Pandoc reads the text, the edits and the comments. It leaves out page headers and footers, the paragraph a text box is
attached to, how comments answer each other, and that a deletion and an insertion can be one move. Those are added here.
Edits without text, such as an empty paragraph or a table row, are counted in the file itself. At the end every edited
letter of the file is compared with what was read.
"""
import html
import json
import os
import re
import subprocess
import zipfile
import zlib
from collections import Counter
from xml.etree import ElementTree

MOVED = "\ue000"      # a private character: put before the author of moved text, and taken off again
REMOVED = ("deletion", "moved-from")
CONTEXT = 80
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"      # a second copy for old versions of Word
W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"
W15 = "{http://schemas.microsoft.com/office/word/2012/wordml}"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
EDITS = tuple(W + tag for tag in ("ins", "del", "moveFrom", "moveTo"))
CELL_EDITS = tuple(W + tag for tag in ("cellIns", "cellDel", "cellMerge"))
SHOWN = {W + tag for tag in ("tab", "br", "sym", "noBreakHyphen", "softHyphen")} | {M + "t"}      # Pandoc makes text of these
DRAWN = {W + tag for tag in ("drawing", "pict", "object", "cr", "ptab")}
WRITTEN = re.compile(r"word/(document|header|footer|footnotes|endnotes)\d*\.xml")
EDITED = re.compile(rb"<w:(?:ins|del|moveFrom|moveTo)\s")
FORMATTING = re.compile(rb"<w:(?:rPr|pPr|tblPr|tblPrEx|trPr|tcPr|tblGrid|sectPr)Change[\s>]")
# Pandoc takes paragraphs in these styles out of the text, or keeps them without their edits.
SPECIAL = re.compile(rb"""(?i)(<w:name\s+w:val=["'])(?=(?:Title|Subtitle|Author|Date|Abstract|Abstract Title|Source Code|Definition Term|Definition)["'])""")
BOXES = re.compile(rb"<(/?)(mc:AlternateContent|w:pict)(?=[\s>])[^>]*?(/?)>|</w:p>")
SHELL = {
    "[Content_Types].xml": (
        '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'),
    "_rels/.rels": (
        '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Type="{OFFICE}officeDocument" Target="word/document.xml"/></Relationships>'),
}


class NotReadable(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _open(path):
    """The parts of a Word file, by name."""
    with open(path, "rb") as f:
        head = f.read(8)
    if head == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise NotReadable("the Word file is protected with a password, or was saved by a version of Word before 2007",
                          "open it in Word, remove the password, and save it as .docx")
    try:
        with zipfile.ZipFile(path) as package:
            parts = {info.filename: package.read(info) for info in package.infolist()
                     if info.filename.endswith((".xml", ".rels"))}
    except (zipfile.BadZipFile, EOFError, zlib.error):
        parts = {}
    if not any(name.startswith("word/") for name in parts):
        raise NotReadable("only Word files (.docx) keep tracked changes and comments that this can read",
                          "pass a .docx file. For the notes in a PDF, use document.extract.annotations")
    return parts


def _xml(data):
    if b"<!DOCTYPE" in data:
        raise NotReadable("the Word file has a document type declaration, which Word never writes",
                          "open the file in Word and save it again")
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError:
        raise NotReadable("the Word file is damaged", "open the file in Word, let it repair the file, and save it again") from None


def _part(parts, ending):
    return next((data for name, data in parts.items() if re.fullmatch(r"word/" + ending + r"\d*\.xml", name)), None)


def _mark_moves(data):
    return re.sub(rb"""(<w:move(?:From|To)\s[^>]*?w:author=["'])""", lambda m: m[1] + MOVED.encode(), data)


def _box_texts(drawing):
    """The paragraphs of every text box in a drawing. A group of shapes has several, and a box can hold another."""
    fallback = drawing.rfind(b"<mc:Fallback")
    drawing = drawing[:fallback] if fallback > 0 else drawing
    depth = start = 0
    for tag in re.finditer(rb"<(/?)w:txbxContent[^>]*>", drawing):
        if not tag[1]:
            start = start if depth else tag.end()
            depth += 1
        elif depth:
            depth -= 1
            if not depth:
                yield _lift_boxes(drawing[start:tag.start()])


def _lift_boxes(data):
    """Put the text of each text box after the paragraph it is attached to. Pandoc would keep the box and drop the paragraph."""
    if b"<w:txbxContent" not in data:
        return data
    out, boxes, at, depth, start = [], [], 0, 0, 0
    for tag in BOXES.finditer(data):
        if tag[2] is None:                          # the end of a paragraph
            if not depth and boxes:
                out += [data[at:tag.end()], *boxes]
                at, boxes = tag.end(), []
        elif not tag[1] and not tag[3]:
            start = start if depth else tag.start()
            depth += 1
        elif tag[1]:
            depth -= 1
            found = [] if depth else list(_box_texts(data[start:tag.end()]))
            if found:
                out.append(data[at:start])
                boxes += found
                at = tag.end()
    return b"".join([*out, data[at:]])


def _read(pandoc, path):
    """What Pandoc makes of the text, as its tree of blocks."""
    proc = subprocess.run([pandoc, "--sandbox", "--track-changes=all", "-f", "docx", "-t", "json", os.path.basename(path)],
                          capture_output=True, cwd=os.path.dirname(path))
    if proc.returncode:
        raise NotReadable("the Word file is damaged: " + proc.stderr.decode("utf-8", "replace").strip()[-300:],
                          "open the file in Word, let it repair the file, and save it again")
    return json.loads(proc.stdout)["blocks"]


def _plain(inlines):
    """The text of a comment."""
    out = []
    for node in inlines:
        kind, content = node["t"], node.get("c")
        if kind in ("Str", "Code", "Math"):
            out.append(content if kind == "Str" else content[1])
        elif kind == "LineBreak":
            out.append("\n")
        elif kind in ("Space", "SoftBreak"):
            out.append(" ")
        elif kind == "Image":
            out.append("[picture]")
        elif kind in ("Span", "Link", "Quoted", "Cite"):
            out.append(_plain(content[1]))
        elif isinstance(content, list) and kind not in ("Note", "RawInline"):
            out.append(_plain(content))
    return "".join(out)


class _Reader:
    """Walks through the text and collects paragraphs, each a list of pieces: plain text, or text with its edit."""

    def __init__(self):
        self.paragraphs, self.comments, self.open = [], {}, {}
        self.heading, self.pictures = "", 0

    def blocks(self, node, where):
        if isinstance(node, list):
            for child in node:
                self.blocks(child, where)
        elif isinstance(node, dict):
            kind, content = node.get("t"), node.get("c")
            if kind in ("Para", "Plain", "Header"):
                self.paragraph(content[2] if kind == "Header" else content, where, kind == "Header")
            elif kind == "LineBlock":
                for line in content:
                    self.paragraph(line, where)
            elif kind == "CodeBlock":
                self.paragraph([{"t": "Str", "c": content[1]}], where)
            elif content is not None:
                self.blocks(content, where)

    def paragraph(self, inlines, where, heading=False):
        paragraph = {"where": where, "heading": self.heading, "pieces": []}
        self.paragraphs.append(paragraph)
        notes = []
        self.inlines(inlines, None, paragraph, notes)
        for comment in self.open.values():
            comment["on"] += "\n"
        if heading:
            self.heading = " ".join("".join(p["text"] for p in paragraph["pieces"]
                                            if not (p["edit"] and p["edit"]["kind"] in REMOVED)).split())
        for note in notes:
            held, self.open = self.open, {}
            self.blocks(note, "note")
            self.open = held

    def text(self, text, edit, paragraph):
        pieces = paragraph["pieces"]
        same = pieces and (pieces[-1]["edit"] is edit or edit and pieces[-1]["edit"] and all(
            pieces[-1]["edit"][key] == edit[key] for key in ("kind", "author", "date")))
        if same:            # Word splits one edit into many when the person pauses
            pieces[-1]["text"] += text
        else:
            pieces.append({"text": text, "edit": edit})
        for comment in self.open.values():
            comment["on_removed" if edit and edit["kind"] in REMOVED else "on"] += text

    def inlines(self, inlines, edit, paragraph, notes):
        for node in inlines:
            kind, content = node["t"], node.get("c")
            if kind == "Str":
                self.text(content, edit, paragraph)
            elif kind in ("Code", "Math"):
                self.text(content[1], edit, paragraph)
            elif kind in ("Space", "SoftBreak", "LineBreak"):
                self.text(" ", edit, paragraph)
            elif kind == "Image":
                self.pictures += edit is not None
                self.text("[picture]", edit, paragraph)
            elif kind == "Note":
                notes.append(content)
            elif kind == "Span":
                self.span(content, edit, paragraph, notes)
            elif kind in ("Link", "Quoted", "Cite"):
                self.inlines(content[1], edit, paragraph, notes)
            elif isinstance(content, list) and kind != "RawInline":
                self.inlines(content, edit, paragraph, notes)

    def span(self, content, edit, paragraph, notes):
        (_, classes, attributes), inside = content
        attributes = dict(attributes)
        label = classes[0] if classes else ""
        if label == "comment-start":
            comment = {"kind": "comment", "id": attributes.get("comment-id", ""), "author": attributes.get("author", ""),
                       "date": attributes.get("date", ""), "text": _plain(inside).strip(), "on": "", "on_removed": "",
                       "where": paragraph["where"], "heading": paragraph["heading"]}
            self.comments[comment["id"]] = self.open[comment["id"]] = comment
            paragraph["pieces"].append({"text": "", "edit": comment})
            return
        if label == "comment-end":
            self.open.pop(attributes.get("comment-id", ""), None)
        elif label in ("insertion", "deletion"):
            author = attributes.get("author", "")
            kind = label
            if author.startswith(MOVED):
                author, kind = author[1:], "moved-to" if kind == "insertion" else "moved-from"
            edit = {"kind": kind, "author": author, "date": attributes.get("date", "")}
        self.inlines(inside, edit, paragraph, notes)


def _threads(parts):
    """Which comment answers which, and which are resolved. Also the text of every comment, in case it is attached to nothing."""
    data = _part(parts, "comments")
    if data is None:
        return {}
    found, by_paragraph = {}, {}
    for node in _xml(data).iter(W + "comment"):
        paragraphs = list(node.iter(W + "p"))
        found[node.get(W + "id", "")] = {
            "author": node.get(W + "author", ""), "date": node.get(W + "date", ""),
            "text": "\n".join("".join(t.text or "" for t in p.iter(W + "t")) for p in paragraphs).strip(),
            "reply_to": None, "resolved": False}
        for paragraph in paragraphs:
            by_paragraph[paragraph.get(W14 + "paraId")] = node.get(W + "id", "")
    extended = _part(parts, "commentsExtended")
    for node in _xml(extended).iter(W15 + "commentEx") if extended else ():
        comment = found.get(by_paragraph.get(node.get(W15 + "paraId")))
        if comment:
            comment["reply_to"] = by_paragraph.get(node.get(W15 + "paraIdParent")) if node.get(W15 + "paraIdParent") else None
            comment["resolved"] = node.get(W15 + "done") in ("1", "true")
    return found


def _margins(pandoc, parts, folder):
    """Page headers and footers with edits, each read as if it were a document of its own."""
    for name in sorted(parts):
        kind = re.fullmatch(r"word/(header|footer)\d*\.xml", name)
        if not kind or not EDITED.search(parts[name]):
            continue
        body = re.sub(rb"<w:(?:hdr|ftr)([\s>])", rb"<w:document\1", _lift_boxes(_mark_moves(parts[name])), count=1)
        body = re.sub(rb"(<w:document[^>]*>)", rb"\1<w:body>", body, count=1)
        body = re.sub(rb"</w:(?:hdr|ftr)>", b"</w:body></w:document>", body)
        path = os.path.join(folder, "margin.docx")
        with zipfile.ZipFile(path, "w") as package:
            for part, data in SHELL.items():
                package.writestr(part, data)
            package.writestr("word/document.xml", body)
            rels = parts.get(f"word/_rels/{os.path.basename(name)}.rels")
            if rels:
                package.writestr("word/_rels/document.xml.rels", rels)
        yield kind[1], _read(pandoc, path)


def _written(parts):
    """How often each letter occurs in the added and in the removed text of the file."""
    letters = {False: Counter(), True: Counter()}
    for name, data in parts.items():
        if not WRITTEN.fullmatch(name) or not EDITED.search(data):
            continue
        waiting = [(_xml(data), None)]
        while waiting:
            node, removed = waiting.pop()
            if node.tag == FALLBACK:
                continue
            if node.tag in (W + "ins", W + "moveTo", W + "del", W + "moveFrom"):
                removed = node.tag in (W + "del", W + "moveFrom")
            elif node.tag in (W + "t", W + "delText") and removed is not None:
                letters[removed].update("".join((node.text or "").split()))
            waiting.extend((child, removed) for child in node)
    return letters


def _has(node, path, tags):
    found = node.find(path)
    return found is not None and any(child.tag in tags for child in found)


def _without_text(parts, pictures):
    """How many edits have no text to list: paragraphs that were split or are empty, table rows and cells, objects and fields.

    Some drawings are pictures that were read and are listed. Any other drawing counts as an object.
    """
    counts = Counter()
    for name, data in parts.items():
        if not WRITTEN.fullmatch(name) or not re.search(rb"<w:(?:ins|del|moveFrom|moveTo|cellIns|cellDel|cellMerge)\s", data):
            continue
        paragraphs = [{}]
        waiting = [(_xml(data), paragraphs[0], False, False)]
        while waiting:
            node, paragraph, edited, new_row = waiting.pop()
            if node.tag in (FALLBACK, W + "pPr", W + "rPr", W + "trPr", W + "tcPr"):
                continue
            if node.tag == W + "p":
                # The cells of a row that was added are full of new paragraphs. They are part of the row.
                paragraph = {"break": not new_row and _has(node, f"{W}pPr/{W}rPr", EDITS)}
                paragraphs.append(paragraph)
                counts["formatting"] += _has(node, f"{W}pPr/{W}numPr", EDITS)
            elif node.tag == W + "tr" and _has(node, W + "trPr", EDITS):
                new_row = True
                counts["table_rows"] += 1
            elif node.tag == W + "tc":
                counts["table_cells"] += _has(node, W + "tcPr", CELL_EDITS)
            elif node.tag in EDITS:
                edited = True
            elif edited and (node.tag in SHOWN or node.tag in (W + "t", W + "delText") and node.text):
                paragraph["text"] = True
            elif edited and node.tag in (W + "instrText", W + "delInstrText"):
                paragraph["field"] = True
            elif edited and node.tag in DRAWN:
                if node.find(f".//{W}txbxContent") is None:
                    paragraph["text"] = True
                    counts["objects"] += 1
                    continue
            waiting.extend((child, paragraph, edited, new_row) for child in node)
        for paragraph in paragraphs:
            if not paragraph.get("text"):
                counts["paragraph_breaks"] += paragraph.get("break", False)
                counts["fields"] += paragraph.get("field", False)
    counts["objects"] = max(0, counts["objects"] - pictures) + counts["fields"]
    return counts


def _clip(text, end):
    """The words next to an edit. A space at the edge stays: it tells a new word from the rest of the same one."""
    text = re.sub(r"\s+", " ", text)
    if len(text) <= CONTEXT:
        return text
    return "\u2026" + text[-CONTEXT:] if end else text[:CONTEXT] + "\u2026"


def _entries(reader, threads):
    """Every change and comment in reading order."""
    entries, numbers = [], {}
    for paragraph in reader.paragraphs:
        pieces = paragraph["pieces"]
        kept = ["" if p["edit"] and p["edit"]["kind"] in REMOVED else p["text"] for p in pieces]
        for i, piece in enumerate(pieces):
            edit = piece["edit"]
            if not edit or edit["kind"] != "comment" and not piece["text"]:
                continue
            entry = {"number": len(entries) + 1, "kind": edit["kind"], "author": edit["author"], "date": edit["date"]}
            if edit["kind"] == "comment":
                thread = threads.get(edit["id"], {})
                numbers[edit["id"]] = entry["number"]
                entry.update(text=edit["text"], on=edit["on"].strip() or edit["on_removed"].strip(), reply_to=thread.get("reply_to"),
                             resolved=thread.get("resolved", False))
            else:
                entry.update(text=piece["text"], before=_clip("".join(kept[:i]), True), after=_clip("".join(kept[i + 1:]), False))
            piece["entry"] = {**entry, "where": paragraph["where"], "heading": paragraph["heading"]}
            entries.append(piece["entry"])
    for key, thread in threads.items():
        if key not in reader.comments:
            numbers[key] = len(entries) + 1
            entries.append({"number": len(entries) + 1, "kind": "comment", "author": thread["author"], "date": thread["date"],
                            "text": thread["text"], "on": "", "reply_to": thread["reply_to"], "resolved": thread["resolved"],
                            "where": "body", "heading": ""})
    for entry in entries:
        if entry.get("reply_to") is not None:
            entry["reply_to"] = numbers.get(entry["reply_to"])
    return entries


STYLE = """body{font:16px/1.6 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1a1a1a;background:#fff}
h1{font-size:1.5rem}article{border-top:1px solid #ddd;padding:.8rem 0;break-inside:avoid}p{margin:.3rem 0}
.place,li{color:#555;font-size:.85rem}ul{margin:.3rem 0;padding:0;list-style:none}q,.said{color:#1a1a1a;white-space:pre-line}
ins{color:#0b6b2e;background:#e6f5ea}del{color:#a31515;background:#fdeaea}sup{color:#555}"""
NAMES = {"insertion": "Added", "deletion": "Removed", "moved-from": "Moved from here", "moved-to": "Moved to here", "comment": "Comment"}
PLACES = {"header": "Page header", "footer": "Page footer", "note": "Footnote or endnote"}


def _report(reader, entries, counts, notes):
    """Each changed paragraph once, with all its edits marked, and below it who made them."""
    shown = {e["number"] for e in entries}
    cell = html.escape

    def marked(piece):
        edit, text = piece["edit"], cell(piece["text"])
        gone = edit and edit["kind"] in REMOVED
        number = piece.get("entry", {}).get("number")
        if number not in shown:
            return "" if gone else text
        if edit["kind"] == "comment":
            return f"<sup>[{number}]</sup>"
        return f"<del>{text}</del>" if gone else f"<ins>{text}</ins>"

    def fact(e):
        name = NAMES[e["kind"]]
        if e["kind"] == "comment":
            name = (f"Reply to {e['reply_to']}" if e["reply_to"] else name) + (" (resolved)" if e["resolved"] else "")
        date = e["date"].replace("T", " ")[:16]
        line = " \u00b7 ".join(f"<bdi>{cell(f)}</bdi>" for f in (f"{e['number']}. {name}", e["author"], date) if f)
        if e["kind"] != "comment":
            return f"<li>{line}</li>"
        about = f' on <q dir="auto">{cell(e["on"])}</q>' if e["on"] else ""
        return f'<li>{line}{about}<p class="said" dir="auto">{cell(e["text"])}</p></li>'

    count = ", ".join(f"{n} {name[:-1] if n == 1 else name}" for name, n in counts.items() if n) or "none"
    out = ["<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8"><title>Tracked changes and comments</title>',
           f"<style>{STYLE}</style></head><body>", "<h1>Tracked changes and comments</h1>", f"<p>Found: {count}.</p>"]
    out += [f"<p><strong>Note:</strong> {cell(note)}.</p>" for note in notes]
    listed = set()
    for paragraph in reader.paragraphs:
        here = [p["entry"] for p in paragraph["pieces"] if p.get("entry", {}).get("number") in shown]
        if not here:
            continue
        listed.update(e["number"] for e in here)
        place = " \u00b7 ".join(f"<bdi>{cell(f)}</bdi>" for f in (PLACES.get(paragraph["where"], ""), paragraph["heading"]) if f)
        out += ["<article>", *([f'<p class="place">{place}</p>'] if place else []),
                f'<p dir="auto">{"".join(map(marked, paragraph["pieces"]))}</p>', "<ul>", *map(fact, here), "</ul>", "</article>"]
    loose = [e for e in entries if e["number"] not in listed]
    if loose:
        out += ["<article>", '<p class="place">Comments attached to no text</p>', "<ul>", *map(fact, loose), "</ul>", "</article>"]
    return "\n".join([*out, "</body></html>", ""])


def extract(pandoc, inp, settings, out_dir, folder):
    parts = _open(inp)
    marked = os.path.join(folder, "marked.docx")
    with zipfile.ZipFile(inp) as source, zipfile.ZipFile(marked, "w", zipfile.ZIP_DEFLATED) as package:
        for info in source.infolist():
            data = parts.get(info.filename)
            package.writestr(info.filename, source.read(info) if data is None else _lift_boxes(_mark_moves(SPECIAL.sub(rb"\1Plain ", data))))
    reader = _Reader()
    reader.blocks(_read(pandoc, marked), "body")
    for where, blocks in _margins(pandoc, parts, folder):
        reader.heading, reader.open = "", {}
        reader.blocks(blocks, where)
    entries = _entries(reader, _threads(parts))

    notes = []
    lost = _written(parts)
    for piece in (piece for paragraph in reader.paragraphs for piece in paragraph["pieces"]):
        if piece["edit"]:
            lost[piece["edit"]["kind"] in REMOVED].subtract("".join(piece["text"].split()))
    lost = sum(n for letters in lost.values() for n in letters.values() if n > 0)
    if lost:
        notes.append(f"{lost} {'letter' if lost == 1 else 'letters'} of changed text could not be read, so check the document in Word")
    loose = _without_text(parts, reader.pictures)
    for name, one, many in (
            ("paragraph_breaks", "place where a paragraph was only split, joined or left empty", "places where a paragraph was only split, joined or left empty"),
            ("table_rows", "table row was added or removed", "table rows were added or removed"),
            ("table_cells", "table cell was added, removed or merged", "table cells were added, removed or merged"),
            ("objects", "object, drawing or field was added or removed", "objects, drawings or fields were added or removed")):
        if loose[name]:
            notes.append(f"{loose[name]} {one if loose[name] == 1 else many}, counted but not listed")
    formatting = loose["formatting"] + sum(len(FORMATTING.findall(data)) for name, data in parts.items() if name.startswith("word/"))
    if formatting:
        notes.append("changes to the look of the text, such as bold or spacing, are counted but not listed")

    show = settings.get("show", "all")
    entries = [e for e in entries if show == "all" or (e["kind"] == "comment") == (show == "comments")]
    counts = {name: sum(e["kind"] == kind for e in entries) for name, kind in (
        ("insertions", "insertion"), ("deletions", "deletion"), ("moves", "moved-to"), ("comments", "comment"))}
    data = {"counts": {**counts, "formatting": formatting, **{name: loose[name] for name in ("paragraph_breaks", "table_rows", "table_cells", "objects")},
                       "unread_letters": lost},
            "about": {"paragraph_breaks": "places where a paragraph was only split, joined or left empty. One that also has "
                                          "changed text is not counted here, because that text is a change of its own",
                      "table_rows": "rows that were added or removed. Their text is only listed where it is marked as changed too, "
                                    "and their empty paragraphs are not counted in paragraph_breaks"},
            "authors": sorted({e["author"] for e in entries if e["author"]}), "changes": entries}
    changes, report = os.path.join(out_dir, "changes.json"), os.path.join(out_dir, "report.html")
    with open(changes, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with open(report, "w", encoding="utf-8", newline="\n") as f:
        f.write(_report(reader, entries, counts, notes))
    props = {**data["counts"], "authors": len(data["authors"])}
    if notes:
        props["warnings"] = notes
    return {"changes": {"path": changes, "format": "json", "props": props},
            "report": {"path": report, "format": "html", "props": {"entries": len(entries)}}}
