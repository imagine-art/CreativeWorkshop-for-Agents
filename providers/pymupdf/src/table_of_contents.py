"""Generate clickable Table of Contents pages at the front of a PDF."""
import math
import os
import fitz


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
        if len(doc) == 0:
            raise ValueError("cannot build a Table of Contents for an empty PDF")

        raw_toc = doc.get_toc(simple=True)
        source = "bookmarks"
        if not raw_toc:
            raw_toc = _fallback_entries(doc)
            source = "headings"

        entries = [
            (int(level), _clean_title(label), max(1, min(len(doc), int(pg))))
            for level, label, pg in raw_toc
            if 1 <= int(level) <= max_depth
        ]
        if not entries:
            entries = [(1, _clean_title(label), max(1, min(len(doc), int(pg)))) for _, label, pg in raw_toc]

        first_rect = doc[0].rect
        page_w = float(first_rect.width) if first_rect.width > 100 else 595.0
        page_h = float(first_rect.height) if first_rect.height > 100 else 842.0
        margin_x = max(36.0, min(64.0, page_w * 0.09))
        margin_top = 56.0
        margin_bottom = 52.0
        line_h = font_size * 1.75
        title_block = font_size * 2.8 + 18.0

        # Paginate entries across 1+ TOC pages
        pages_entries = []
        idx = 0
        while idx < len(entries):
            usable_h = page_h - margin_top - margin_bottom - (title_block if not pages_entries else 0.0)
            per_page = max(1, int(math.floor(usable_h / line_h)))
            pages_entries.append(entries[idx : idx + per_page])
            idx += per_page
        toc_pages = len(pages_entries)

        rules = doc.get_page_labels()
        labels = [page.get_label() for page in doc] if rules else []

        # Insert blank TOC pages at the front
        for p_idx in range(toc_pages):
            doc.new_page(pno=p_idx, width=page_w, height=page_h)

        if rules:       # the document's own numbering moves along, and the new pages get their own
            doc.set_page_labels([{"startpage": 0, "prefix": "toc-", "style": "r", "firstpagenum": 1}]
                                + [{**rule, "startpage": rule["startpage"] + toc_pages} for rule in rules])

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

            for level, label, orig_page in chunk:
                target_zero = orig_page - 1 + toc_pages
                shown_page = orig_page + toc_pages if page_offset else orig_page
                indent = (level - 1) * 16.0
                row_size = max(8.0, font_size - (level - 1) * 0.6)
                font_name = "hebo" if level == 1 else "helv"
                text_x = margin_x + indent
                baseline = y + row_size

                num_str = labels[orig_page - 1] if labels and labels[orig_page - 1] else str(shown_page)
                num_w = fitz.get_text_length(num_str, fontname=font_name, fontsize=row_size)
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
                    fontname=font_name,
                    fontsize=row_size,
                    color=(0.15, 0.25, 0.50),
                )

                link_rect = fitz.Rect(text_x, y, right_x, y + line_h * 0.92)
                page.insert_link({"kind": fitz.LINK_GOTO, "from": link_rect, "page": target_zero})
                y += line_h

        # Shift existing outline bookmarks forward and prepend TOC bookmark
        shifted_toc = [[1, title, 1]] + [
            [int(lvl), lbl, max(1, min(len(doc), int(pg) + toc_pages))]
            for lvl, lbl, pg in raw_toc
        ]
        doc.set_toc(shifted_toc)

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
