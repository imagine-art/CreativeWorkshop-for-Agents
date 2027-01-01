"""Generate clickable Table of Contents pages at the front of a PDF."""
import math
import os
import fitz
from pymupdf import mupdf


def _fallback_entries(doc):
    """Extract one heading per page when a PDF has no outline bookmarks."""
    entries = []
    for idx, page in enumerate(doc, start=1):
        best_text = ""
        best_size = 0.0
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                size = max(float(sp.get("size", 0.0)) for sp in spans)
                text = " ".join(sp.get("text", "").strip() for sp in spans).strip()
                if text and len(text) <= 120 and size > best_size:
                    best_size = size
                    best_text = text
        entries.append([1, best_text or f"Page {idx}", idx])
    return entries


def _clean_title(text, max_chars=78):
    one_line = " ".join((text or "").split())
    if len(one_line) > max_chars:
        return one_line[: max_chars - 3].rstrip() + "..."
    return one_line or "Untitled"


def _bookmark_entries(doc):
    """Number only bookmarks with a resolvable destination inside this PDF."""
    entries = []
    for level, label, pg, info in doc.get_toc(simple=False):
        if not 1 <= pg <= len(doc):
            continue
        xref = info.get("xref", 0)
        if xref and doc.xref_get_key(xref, "Dest")[0] == "null":
            if doc.xref_get_key(xref, "A/S")[1] != "/GoTo":
                continue
        entries.append([level, label, pg, xref])
    return entries


def _copy_destination(doc, page, bookmark):
    """Copy the PDF destination, not its action or transformed coordinates."""
    if not bookmark:
        return
    path = "Dest"
    kind, _ = doc.xref_get_key(bookmark, path)
    if kind == "null":
        path = "A/D"
        kind, _ = doc.xref_get_key(bookmark, path)
    if kind in ("array", "name", "string", "xref"):
        # Serialize the original object, retaining PDF name escapes and string
        # bytes. Sharing a direct array with the outline can make MuPDF's
        # garbage collection renumber it twice, so parse a separate copy.
        m = fitz.mupdf
        pdf = m.pdf_document_from_fz_document(doc.this)
        obj = m.pdf_dict_getp(m.pdf_load_object(pdf, bookmark), path)
        value = m.pdf_sprint_obj(None, 0, obj, 1, 1)[0]
        link = page.annot_xrefs()[-1][0]
        doc.xref_set_key(link, "A", f"<</S/GoTo/D {value}>>")


def _add_contents_bookmark(doc, title, entries, toc_pages):
    """Prepend a bookmark, leaving the existing outline and all its targets intact."""
    catalog = doc.pdf_catalog()
    root_kind, root_ref = doc.xref_get_key(catalog, "Outlines")
    first_kind, first_ref = doc.xref_get_key(catalog, "Outlines/First")
    last_kind, last_ref = doc.xref_get_key(catalog, "Outlines/Last")
    if first_kind == "null" and last_kind == "null":
        # No original outline entries to preserve: create heading bookmarks as before.
        doc.set_toc([[1, title, 1]] + [[level, label, pg + toc_pages]
                                    for level, label, pg, _ in entries])
        return
    if root_kind != "xref" or first_kind != "xref" or last_kind != "xref":
        raise ValueError("cannot add a contents bookmark to a damaged PDF outline")
    root = int(root_ref.split()[0])
    first, last = int(first_ref.split()[0]), int(last_ref.split()[0])
    for xref, boundary in ((first, "Prev"), (last, "Next")):
        if (not 0 < xref < doc.xref_length()
                or doc.xref_get_key(xref, "Title")[0] != "string"
                or doc.xref_get_key(xref, "Parent") != ("xref", root_ref)
                or doc.xref_get_key(xref, boundary)[0] != "null"):
            raise ValueError("cannot add a contents bookmark to a damaged PDF outline")
    contents = doc.get_new_xref()
    doc.update_object(
        contents,
        f"<</Title{fitz.get_pdf_str(title)}/Parent {root_ref}/Next {first_ref}"
        f"/Dest[{doc.page_xref(0)} 0 R/XYZ 0 {doc[0].rect.height:.4f} 0]>>",
    )
    doc.xref_set_key(first, "Prev", f"{contents} 0 R")
    doc.xref_set_key(root, "First", f"{contents} 0 R")
    count_kind, count = doc.xref_get_key(root, "Count")
    if count_kind == "int" and int(count) >= 0:
        doc.xref_set_key(root, "Count", str(int(count) + 1))


def _label_rules(doc):
    """(first page, label dictionary) of each numbering range, sorted. The dictionaries are the document's own."""
    pdf = mupdf.pdf_specifics(doc.this)
    trailer = mupdf.pdf_trailer(pdf)
    root = mupdf.pdf_dict_get(trailer, mupdf.pdf_new_name("Root"))
    pending, rules, seen = [mupdf.pdf_dict_get(root, mupdf.pdf_new_name("PageLabels"))], [], set()
    while pending:
        node = pending.pop()
        number = mupdf.pdf_to_num(node)
        if number:
            if number in seen:
                continue
            seen.add(number)
        nums = mupdf.pdf_dict_get(node, mupdf.pdf_new_name("Nums"))
        for i in range(0, mupdf.pdf_array_len(nums) - 1, 2):
            rules.append((mupdf.pdf_to_int(mupdf.pdf_array_get(nums, i)), mupdf.pdf_array_get(nums, i + 1)))
        kids = mupdf.pdf_dict_get(node, mupdf.pdf_new_name("Kids"))
        pending.extend(mupdf.pdf_array_get(kids, i) for i in range(mupdf.pdf_array_len(kids)))
    return sorted(rules, key=lambda rule: rule[0])


def _roman(number):
    text = ""
    for value, letters in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
                           (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        count, number = divmod(number, value)
        text += letters * count
    return text


def _label(rules, index):
    """The label of a page as readers show it, or nothing when no range covers the page."""
    covering = [rule for rule in rules if rule[0] <= index]
    if not covering:
        return ""
    first, rule = covering[-1]
    get = lambda key: mupdf.pdf_dict_get(rule, mupdf.pdf_new_name(key))
    text = mupdf.pdf_to_text_string(get("P"))
    style = mupdf.pdf_to_name(get("S"))
    start = get("St")
    number = index - first + (mupdf.pdf_to_int(start) if mupdf.pdf_is_int(start) else 1)
    if style == "D":
        return text + str(number)
    if style in ("R", "r"):
        return text + (_roman(number).upper() if style == "R" else _roman(number))
    if style in ("A", "a"):     # a to z, then aa to zz
        letter = chr(ord(style) + (number - 1) % 26) * ((number - 1) // 26 + 1)
        return text + letter
    return text


def _move_labels(doc, rules, added):
    """Number the new pages toc-i, toc-ii and so on, and move the document's own ranges along unchanged."""
    pdf = mupdf.pdf_specifics(doc.this)
    nums = mupdf.pdf_new_array(pdf, 2 * len(rules) + 2)
    front = mupdf.pdf_new_dict(pdf, 2)
    mupdf.pdf_dict_put(front, mupdf.pdf_new_name("P"), mupdf.pdf_new_text_string("toc-"))
    mupdf.pdf_dict_put(front, mupdf.pdf_new_name("S"), mupdf.pdf_new_name("r"))
    for start, rule in [(0, front)] + [(start + added, rule) for start, rule in rules]:
        mupdf.pdf_array_push(nums, mupdf.pdf_new_int(start))
        mupdf.pdf_array_push(nums, rule)
    tree = mupdf.pdf_new_dict(pdf, 1)
    mupdf.pdf_dict_put(tree, mupdf.pdf_new_name("Nums"), nums)
    root = mupdf.pdf_dict_get(mupdf.pdf_trailer(pdf), mupdf.pdf_new_name("Root"))
    mupdf.pdf_dict_put(root, mupdf.pdf_new_name("PageLabels"), tree)


def build(inp, settings, out_dir):
    title = str(settings.get("title", "Table of Contents") or "Table of Contents").strip()
    max_depth = int(settings.get("max_depth", 3))
    dot_leaders = bool(settings.get("dot_leaders", True))
    page_offset = bool(settings.get("page_offset", True))
    font_size = float(settings.get("font_size", 11.0))

    if not (1 <= max_depth <= 6):
        raise ValueError("max_depth must be between 1 and 6")
    if not (8.0 <= font_size <= 18.0):
        raise ValueError("font_size must be between 8.0 and 18.0")

    doc = fitz.open(inp)
    try:
        if doc.needs_pass:
            raise ValueError("this PDF is password-protected; run document.pdf.decrypt on it first")
        if len(doc) == 0:
            raise ValueError("cannot build a Table of Contents for an empty PDF")

        raw_toc = _bookmark_entries(doc)
        source = "bookmarks"
        if not raw_toc:
            raw_toc = [[*entry, None] for entry in _fallback_entries(doc)]
            source = "headings"

        entries = [
            (int(level), _clean_title(label), int(pg), bookmark)
            for level, label, pg, bookmark in raw_toc
            if 1 <= int(level) <= max_depth
        ]
        if not entries:
            entries = [(1, _clean_title(label), int(pg), bookmark) for _, label, pg, bookmark in raw_toc]

        first_rect = doc[0].rect
        page_w = float(first_rect.width) if first_rect.width > 100 else 595.0
        page_h = float(first_rect.height) if first_rect.height > 100 else 842.0
        margin_x = max(36.0, min(64.0, page_w * 0.09))
        margin_top = 56.0
        margin_bottom = 52.0
        line_h = font_size * 1.75
        title_block = font_size * 2.8 + 18.0

        # A short slide may fit neither the title nor even one clickable row.
        # Only the inserted contents pages need extra room.
        if page_h < margin_top + title_block + line_h + margin_bottom:
            page_h = 842.0

        # Paginate entries across 1+ TOC pages
        pages_entries = []
        idx = 0
        while idx < len(entries):
            usable_h = page_h - margin_top - margin_bottom - (title_block if not pages_entries else 0.0)
            per_page = max(1, int(math.floor(usable_h / line_h)))
            pages_entries.append(entries[idx : idx + per_page])
            idx += per_page
        toc_pages = len(pages_entries)

        rules = _label_rules(doc)
        labels = [_label(rules, index) for index in range(len(doc))]

        # Insert blank TOC pages at the front
        for p_idx in range(toc_pages):
            doc.new_page(pno=p_idx, width=page_w, height=page_h)

        if rules:       # the document's own numbering moves along, and the new pages get their own
            _move_labels(doc, rules, toc_pages)

        # Draw each TOC page with clickable GOTO links
        right_x = page_w - margin_x
        for p_idx, chunk in enumerate(pages_entries):
            page = doc[p_idx]
            y = margin_top
            if p_idx == 0:
                page.insert_text(
                    fitz.Point(margin_x, y + font_size * 1.4),
                    title,
                    fontname="hebo",
                    fontsize=font_size * 1.55,
                    color=(0.08, 0.10, 0.16),
                )
                rule_y = y + font_size * 1.95
                page.draw_line(
                    fitz.Point(margin_x, rule_y),
                    fitz.Point(right_x, rule_y),
                    color=(0.25, 0.35, 0.55),
                    width=1.0,
                )
                y += title_block

            for level, label, orig_page, bookmark in chunk:
                target_zero = orig_page - 1 + toc_pages
                shown_page = orig_page + toc_pages if page_offset else orig_page
                indent = (level - 1) * 16.0
                row_size = max(8.0, font_size - (level - 1) * 0.6)
                font_name = "hebo" if level == 1 else "helv"
                text_x = margin_x + indent
                baseline = y + row_size

                num_str = labels[orig_page - 1] or str(shown_page)
                # the plain fonts only have Western letters; a label such as a chapter in Chinese needs another
                num_font = font_name if all(ord(c) < 256 for c in num_str) else "china-s"
                num_w = fitz.get_text_length(num_str, fontname=num_font, fontsize=row_size)
                avail_w = max(40.0, right_x - text_x - num_w - 14.0)

                # Trim label if wider than available space
                shown_label = label
                while len(shown_label) > 6 and fitz.get_text_length(shown_label, fontname=font_name, fontsize=row_size) > avail_w:
                    shown_label = shown_label[:-4].rstrip() + "..."
                label_w = fitz.get_text_length(shown_label, fontname=font_name, fontsize=row_size)

                page.insert_text(
                    fitz.Point(text_x, baseline),
                    shown_label,
                    fontname=font_name,
                    fontsize=row_size,
                    color=(0.10, 0.12, 0.18),
                )

                if dot_leaders:
                    dot_start = text_x + label_w + 6.0
                    dot_end = right_x - num_w - 6.0
                    if dot_end - dot_start > 10.0:
                        dot_w = fitz.get_text_length(" .", fontname="helv", fontsize=row_size)
                        count = max(2, int((dot_end - dot_start) / max(dot_w, 2.0)))
                        page.insert_text(
                            fitz.Point(dot_start, baseline),
                            " ." * count,
                            fontname="helv",
                            fontsize=row_size,
                            color=(0.55, 0.58, 0.65),
                        )

                page.insert_text(
                    fitz.Point(right_x - num_w, baseline),
                    num_str,
                    fontname=num_font,
                    fontsize=row_size,
                    color=(0.15, 0.25, 0.50),
                )

                link_rect = fitz.Rect(text_x, y, right_x, y + line_h * 0.92)
                page.insert_link({"kind": fitz.LINK_GOTO, "from": link_rect, "page": target_zero})
                _copy_destination(doc, page, bookmark)
                y += line_h

        _add_contents_bookmark(doc, title, raw_toc, toc_pages)

        out_path = os.path.join(out_dir, "table-of-contents.pdf")
        doc.save(out_path, deflate=True, garbage=3)
        props = {
            "pages": len(doc),
            "toc_pages": toc_pages,
            "entries": len(entries),
            "source": source,
            "format": "pdf",
        }
    finally:
        doc.close()

    return {"document": {"path": out_path, "format": "pdf", "props": props}}
