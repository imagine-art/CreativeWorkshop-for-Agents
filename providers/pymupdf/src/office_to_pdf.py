"""Convert DOCX, XLSX, PPTX, ODT, and RTF documents into deterministic PDFs."""
import base64
import html as html_lib
import io
import math
import os
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

import fitz

PAPER_SIZES_PT = {
    "a4": (595.276, 841.890),
    "us-letter": (612.0, 792.0),
    "legal": (612.0, 1008.0),
    "a3": (841.890, 1190.551),
}

MM_TO_PT = 72.0 / 25.4
SUPPORTED_FORMATS = ("docx", "xlsx", "pptx", "odt", "rtf")

IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P_NS = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
S_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
OD_TEXT_NS = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
OD_TABLE_NS = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"


def _local(tag):
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _detect_format(path):
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head.startswith(b"{\\rtf"):
        return "rtf"
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "word/document.xml" in names:
                return "docx"
            if "xl/workbook.xml" in names:
                return "xlsx"
            if "ppt/presentation.xml" in names:
                return "pptx"
            if "content.xml" in names and "mimetype" in names:
                mime = zf.read("mimetype").decode("utf-8", errors="ignore").strip()
                if "opendocument" in mime:
                    return "odt"
            if "content.xml" in names:
                return "odt"
    if ext in SUPPORTED_FORMATS:
        return ext
    raise ValueError(
        f"unsupported office document format for {os.path.basename(path)!r}; expected one of {', '.join(SUPPORTED_FORMATS)}"
    )


def _read_rels(zf, rels_path):
    rels = {}
    if rels_path not in zf.namelist():
        return rels
    root = ET.fromstring(zf.read(rels_path))
    for rel in root:
        rid = rel.attrib.get("Id")
        target = rel.attrib.get("Target")
        if rid and target:
            rels[rid] = target
    return rels


def _resolve_part(base_dir, target):
    """Resolve an OOXML relationship Target against the package."""
    raw = (target or "").replace("\\", "/").strip()
    if not raw:
        return ""
    if raw.startswith("/"):
        return posixpath.normpath(raw.lstrip("/"))
    return posixpath.normpath(posixpath.join(base_dir, raw))


def _data_uri(zf, zip_path):
    norm = posixpath.normpath(zip_path).lstrip("/")
    if norm not in zf.namelist():
        return None
    ext = os.path.splitext(norm)[1].lower()
    mime = IMAGE_MIMES.get(ext)
    if not mime:
        return None
    encoded = base64.b64encode(zf.read(norm)).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _render_docx_html(path, include_images):
    parts = []
    with zipfile.ZipFile(path, "r") as zf:
        rels = _read_rels(zf, "word/_rels/document.xml.rels")
        root = ET.fromstring(zf.read("word/document.xml"))
        body = root.find(f"{W_NS}body")
        if body is None:
            raise ValueError("DOCX file is missing word/document.xml body")

        def render_paragraph(p_el):
            ppr = p_el.find(f"{W_NS}pPr")
            style_val = ""
            if ppr is not None:
                pstyle = ppr.find(f"{W_NS}pStyle")
                if pstyle is not None:
                    style_val = pstyle.attrib.get(f"{W_NS}val", "")

            fragments = []
            for child in p_el:
                lname = _local(child.tag)
                if lname == "r":
                    rpr = child.find(f"{W_NS}rPr")
                    bold = rpr is not None and rpr.find(f"{W_NS}b") is not None
                    italic = rpr is not None and rpr.find(f"{W_NS}i") is not None
                    underline = rpr is not None and rpr.find(f"{W_NS}u") is not None
                    color = None
                    if rpr is not None:
                        c_el = rpr.find(f"{W_NS}color")
                        if c_el is not None:
                            cval = c_el.attrib.get(f"{W_NS}val", "")
                            if re.fullmatch(r"[0-9a-fA-F]{6}", cval):
                                color = f"#{cval}"

                    for sub in child:
                        sub_name = _local(sub.tag)
                        if sub_name == "t" and sub.text:
                            txt = html_lib.escape(sub.text)
                            if bold:
                                txt = f"<strong>{txt}</strong>"
                            if italic:
                                txt = f"<em>{txt}</em>"
                            if underline:
                                txt = f"<u>{txt}</u>"
                            if color:
                                txt = f'<span style="color:{color}">{txt}</span>'
                            fragments.append(txt)
                        elif sub_name == "tab":
                            fragments.append("&emsp;")
                        elif sub_name == "br":
                            fragments.append("<br/>")
                        elif sub_name == "drawing" and include_images:
                            for blip in sub.iter(f"{A_NS}blip"):
                                rid = blip.attrib.get(f"{R_NS}embed")
                                if rid and rid in rels:
                                    uri = _data_uri(zf, _resolve_part("word", rels[rid]))
                                    if uri:
                                        fragments.append(f'<div class="img-wrap"><img src="{uri}"/></div>')

            content = "".join(fragments).strip()
            if not content:
                return ""
            m_head = re.match(r"Heading([1-6])", style_val, re.IGNORECASE)
            if style_val.lower() == "title":
                return f"<h1 class=\"doc-title\">{content}</h1>"
            if m_head:
                lvl = m_head.group(1)
                return f"<h{lvl}>{content}</h{lvl}>"
            return f"<p>{content}</p>"

        for el in body:
            lname = _local(el.tag)
            if lname == "p":
                rendered = render_paragraph(el)
                if rendered:
                    parts.append(rendered)
            elif lname == "tbl":
                rows_html = []
                for idx_r, tr in enumerate(el.findall(f"{W_NS}tr")):
                    cells_html = []
                    tag = "th" if idx_r == 0 else "td"
                    for tc in tr.findall(f"{W_NS}tc"):
                        cell_parts = [render_paragraph(p) for p in tc.findall(f"{W_NS}p")]
                        cell_body = "".join(cell_parts) or "&nbsp;"
                        cells_html.append(f"<{tag}>{cell_body}</{tag}>")
                    if cells_html:
                        rows_html.append("<tr>" + "".join(cells_html) + "</tr>")
                if rows_html:
                    parts.append("<table>" + "".join(rows_html) + "</table>")

    if not parts:
        parts.append("<p>(Empty document)</p>")
    return "\n".join(parts), False, 1


def _col_to_index(ref):
    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _render_xlsx_html(path, sheet_filter):
    sections = []
    max_cols = 1
    with zipfile.ZipFile(path, "r") as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{S_NS}si"):
                text = "".join(t.text or "" for t in si.iter(f"{S_NS}t"))
                shared.append(text)

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = _read_rels(zf, "xl/_rels/workbook.xml.rels")
        sheets_el = wb_root.find(f"{S_NS}sheets")
        sheet_entries = []
        if sheets_el is not None:
            for sh in sheets_el.findall(f"{S_NS}sheet"):
                name = sh.attrib.get("name", "Sheet")
                rid = sh.attrib.get(f"{R_NS}id")
                target = _resolve_part("xl", rels.get(rid, ""))
                sheet_entries.append((name, target))

        if sheet_filter:
            matched = [e for e in sheet_entries if e[0] == sheet_filter]
            if not matched:
                avail = ", ".join(n for n, _ in sheet_entries) or "(none)"
                raise ValueError(f"worksheet {sheet_filter!r} not found; available sheets: {avail}")
            sheet_entries = matched

        for s_idx, (name, target) in enumerate(sheet_entries):
            if not target or target not in zf.namelist():
                raise ValueError(f"worksheet {name!r} is missing from the workbook package")
            ws_root = ET.fromstring(zf.read(target))
            sdata = ws_root.find(f"{S_NS}sheetData")
            rows = []
            if sdata is not None:
                for row_el in sdata.findall(f"{S_NS}row"):
                    row_map = {}
                    for c_el in row_el.findall(f"{S_NS}c"):
                        ref = c_el.attrib.get("r", "")
                        col_idx = _col_to_index(ref) if ref else len(row_map)
                        ctype = c_el.attrib.get("t", "")
                        val = ""
                        if ctype == "s":
                            v_el = c_el.find(f"{S_NS}v")
                            if v_el is not None and v_el.text and v_el.text.isdigit():
                                s_i = int(v_el.text)
                                val = shared[s_i] if 0 <= s_i < len(shared) else ""
                        elif ctype == "inlineStr":
                            val = "".join(t.text or "" for t in c_el.iter(f"{S_NS}t"))
                        elif ctype == "b":
                            v_el = c_el.find(f"{S_NS}v")
                            val = "TRUE" if (v_el is not None and v_el.text == "1") else "FALSE"
                        else:
                            v_el = c_el.find(f"{S_NS}v")
                            val = v_el.text if (v_el is not None and v_el.text is not None) else ""
                        row_map[col_idx] = val
                    if row_map:
                        width = max(row_map.keys()) + 1
                        max_cols = max(max_cols, width)
                        rows.append([row_map.get(i, "") for i in range(width)])

            norm_width = max((len(r) for r in rows), default=0)
            pb = ' style="page-break-before: always;"' if s_idx > 0 else ""
            block = [f"<h2{pb}>{html_lib.escape(name)}</h2>"]
            if rows and norm_width > 0:
                tr_html = []
                for r_i, r in enumerate(rows):
                    tag = "th" if r_i == 0 else "td"
                    padded = r + [""] * (norm_width - len(r))
                    tds = "".join(f"<{tag}>{html_lib.escape(str(c))}</{tag}>" for c in padded)
                    tr_html.append(f"<tr>{tds}</tr>")
                block.append("<table>" + "".join(tr_html) + "</table>")
            else:
                block.append("<p>(Empty worksheet)</p>")
            sections.append("\n".join(block))

    if not sections:
        sections.append("<p>(Empty workbook)</p>")
    return "\n".join(sections), max_cols >= 6, len(sections)


def _render_pptx_html(path, include_images):
    slides_html = []
    with zipfile.ZipFile(path, "r") as zf:
        slide_files = []
        if "ppt/presentation.xml" in zf.namelist():
            pres = ET.fromstring(zf.read("ppt/presentation.xml"))
            rels = _read_rels(zf, "ppt/_rels/presentation.xml.rels")
            sld_lst = pres.find(f"{P_NS}sldIdLst")
            if sld_lst is not None:
                for sld in sld_lst.findall(f"{P_NS}sldId"):
                    rid = sld.attrib.get(f"{R_NS}id")
                    target = _resolve_part("ppt", rels.get(rid, ""))
                    if not target or target not in zf.namelist():
                        raise ValueError("presentation slide list points at a missing slide")
                    slide_files.append(target)
        if not slide_files:
            slide_files = sorted(
                (n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)),
            )
        if not slide_files:
            raise ValueError("PPTX archive contains no slides")

        for idx, sfile in enumerate(slide_files, start=1):
            base = os.path.basename(sfile)
            rels = _read_rels(zf, f"ppt/slides/_rels/{base}.rels")
            root = ET.fromstring(zf.read(sfile))
            pb = ' style="page-break-before: always;"' if idx > 1 else ""
            parts = [f'<div class="slide"{pb}><div class="slide-num">Slide {idx}</div>']

            for sp in root.iter(f"{P_NS}sp"):
                nv = sp.find(f"{P_NS}nvSpPr")
                is_title = False
                if nv is not None:
                    ph = nv.find(f".//{P_NS}ph")
                    if ph is not None and ph.attrib.get("type", "") in ("title", "ctrTitle"):
                        is_title = True
                tx = sp.find(f"{P_NS}txBody")
                if tx is None:
                    continue
                for p_el in tx.findall(f"{A_NS}p"):
                    text = "".join(t.text or "" for t in p_el.iter(f"{A_NS}t")).strip()
                    if not text:
                        continue
                    escaped = html_lib.escape(text)
                    if is_title:
                        parts.append(f"<h1>{escaped}</h1>")
                        is_title = False
                    else:
                        parts.append(f"<p>{escaped}</p>")

            for tbl in root.iter(f"{A_NS}tbl"):
                rows = []
                for r_i, tr in enumerate(tbl.findall(f"{A_NS}tr")):
                    tag = "th" if r_i == 0 else "td"
                    cells = []
                    for tc in tr.findall(f"{A_NS}tc"):
                        ctext = " ".join(
                            "".join(t.text or "" for t in p.iter(f"{A_NS}t")).strip()
                            for p in tc.iter(f"{A_NS}p")
                        ).strip()
                        cells.append(f"<{tag}>{html_lib.escape(ctext)}</{tag}>")
                    if cells:
                        rows.append("<tr>" + "".join(cells) + "</tr>")
                if rows:
                    parts.append("<table>" + "".join(rows) + "</table>")

            if include_images:
                for blip in root.iter(f"{A_NS}blip"):
                    rid = blip.attrib.get(f"{R_NS}embed")
                    if rid and rid in rels:
                        uri = _data_uri(zf, _resolve_part("ppt/slides", rels[rid]))
                        if uri:
                            parts.append(f'<div class="img-wrap"><img src="{uri}"/></div>')

            parts.append("</div>")
            slides_html.append("\n".join(parts))

    return "\n".join(slides_html), True, len(slides_html)


def _render_odt_html(path):
    parts = []
    with zipfile.ZipFile(path, "r") as zf:
        root = ET.fromstring(zf.read("content.xml"))
        for el in root.iter():
            if el.tag == f"{OD_TEXT_NS}h":
                lvl = min(6, max(1, int(el.attrib.get(f"{OD_TEXT_NS}outline-level", "1"))))
                txt = "".join(el.itertext()).strip()
                if txt:
                    parts.append(f"<h{lvl}>{html_lib.escape(txt)}</h{lvl}>")
            elif el.tag == f"{OD_TEXT_NS}p":
                txt = "".join(el.itertext()).strip()
                if txt:
                    parts.append(f"<p>{html_lib.escape(txt)}</p>")
            elif el.tag == f"{OD_TABLE_NS}table":
                rows = []
                for r_i, tr in enumerate(el.findall(f"{OD_TABLE_NS}table-row")):
                    tag = "th" if r_i == 0 else "td"
                    cells = []
                    for tc in tr.findall(f"{OD_TABLE_NS}table-cell"):
                        ctxt = "".join(tc.itertext()).strip()
                        cells.append(f"<{tag}>{html_lib.escape(ctxt)}</{tag}>")
                    if cells:
                        rows.append("<tr>" + "".join(cells) + "</tr>")
                if rows:
                    parts.append("<table>" + "".join(rows) + "</table>")
    if not parts:
        parts.append("<p>(Empty document)</p>")
    return "\n".join(parts), False, 1


def _render_rtf_html(path):
    with open(path, "rb") as fh:
        raw = fh.read().decode("latin-1", errors="ignore")

    # Strip header groups like fonttbl, colortbl, stylesheet, info
    cleaned = re.sub(r"\{\\\*?\\(?:fonttbl|colortbl|stylesheet|info|pict)[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", raw)

    def _hex_repl(m):
        return bytes([int(m.group(1), 16)]).decode("cp1252", errors="replace")

    cleaned = re.sub(r"\\'([0-9a-fA-F]{2})", _hex_repl, cleaned)
    cleaned = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) & 0xFFFF), cleaned)
    cleaned = re.sub(r"\\(?:par|line)\b\s?", "\n", cleaned)
    cleaned = re.sub(r"\\tab\b\s?", "    ", cleaned)
    cleaned = re.sub(r"\\[a-zA-Z]+-?\d*\s?", "", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "").replace("\r", "")

    paras = [f"<p>{html_lib.escape(line.strip())}</p>" for line in cleaned.split("\n") if line.strip()]
    if not paras:
        paras.append("<p>(Empty RTF document)</p>")
    return "\n".join(paras), False, 1


def _build_pdf_from_html(body_html, paper, orientation, margin_mm, prefer_landscape):
    pw, ph = PAPER_SIZES_PT[paper]
    use_landscape = (orientation == "landscape") or (orientation == "auto" and prefer_landscape)
    if use_landscape:
        pw, ph = ph, pw

    margin_pt = margin_mm * MM_TO_PT
    if margin_pt * 2 >= min(pw, ph) - 36:
        raise ValueError(f"margin_mm ({margin_mm}) is too large for {paper}")

    user_css = """
    body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1b1f23; }
    h1 { font-size: 20pt; color: #111827; margin: 0 0 10pt 0; }
    h1.doc-title { font-size: 24pt; border-bottom: 1.5pt solid #d1d5db; padding-bottom: 6pt; }
    h2 { font-size: 15pt; color: #1f2937; margin: 14pt 0 8pt 0; }
    h3 { font-size: 12.5pt; color: #374151; margin: 10pt 0 6pt 0; }
    p { margin: 0 0 7pt 0; }
    table { width: 100%; border-collapse: collapse; margin: 10pt 0 12pt 0; font-size: 9.5pt; }
    th, td { border: 0.75pt solid #cbd5e1; padding: 5pt 7pt; text-align: left; vertical-align: top; }
    th { background-color: #f1f5f9; font-weight: bold; }
    .slide { border: 1pt solid #e2e8f0; padding: 18pt; background-color: #ffffff; }
    .slide-num { font-size: 8.5pt; color: #64748b; margin-bottom: 10pt; text-transform: uppercase; }
    .img-wrap { margin: 8pt 0; }
    img { max-width: 100%; height: auto; }
    """
    full_html = f"<!doctype html><html><head><meta charset=\"utf-8\"></head><body>{body_html}</body></html>"
    story = fitz.Story(html=full_html, user_css=user_css)

    mediabox = fitz.Rect(0, 0, pw, ph)
    where = fitz.Rect(margin_pt, margin_pt, pw - margin_pt, ph - margin_pt)

    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    try:
        more = 1
        pages_written = 0
        while more and pages_written < 500:
            device = writer.begin_page(mediabox)
            more, _filled = story.place(where)
            story.draw(device)
            writer.end_page()
            pages_written += 1
        if more:
            raise ValueError(
                "conversion stopped after 500 pages with content still remaining; "
                "split the document or raise the page limit"
            )
    finally:
        writer.close()

    # Normalize metadata and trailer ID for byte-identical deterministic PDFs.
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    try:
        doc.set_metadata({})
        doc.scrub(metadata=True, xml_metadata=True, reset_fields=False, reset_responses=False)
        pdf_bytes = doc.tobytes(garbage=3, deflate=True, clean=True)
        page_count = len(doc)
    finally:
        doc.close()
    return pdf_bytes, page_count, ("landscape" if use_landscape else "portrait")


def office_to_pdf(inp, settings, out_dir):
    """Convert DOCX, XLSX, PPTX, ODT, or RTF to a deterministic PDF document."""
    if not inp or not os.path.isfile(inp):
        raise ValueError(f"input office document not found: {inp}")

    s = settings or {}
    paper = str(s.get("paper", "a4")).strip().lower()
    if paper not in PAPER_SIZES_PT:
        raise ValueError(f"paper must be one of {', '.join(PAPER_SIZES_PT)}; got {paper!r}")

    orientation = str(s.get("orientation", "auto")).strip().lower()
    if orientation not in ("auto", "portrait", "landscape"):
        raise ValueError(f"orientation must be auto, portrait, or landscape; got {orientation!r}")

    margin_mm = s.get("margin_mm", 18)
    if isinstance(margin_mm, bool) or not isinstance(margin_mm, (int, float)) or not math.isfinite(float(margin_mm)):
        raise ValueError("margin_mm must be a number between 5 and 50")
    margin_mm = float(margin_mm)
    if margin_mm < 5 or margin_mm > 50:
        raise ValueError(f"margin_mm must be between 5 and 50, got {margin_mm}")

    include_images = bool(s.get("include_images", True))
    sheet = str(s.get("sheet", "") or "").strip()

    src_fmt = _detect_format(inp)
    if src_fmt == "docx":
        body_html, prefer_landscape, sections = _render_docx_html(inp, include_images)
    elif src_fmt == "xlsx":
        body_html, prefer_landscape, sections = _render_xlsx_html(inp, sheet)
    elif src_fmt == "pptx":
        body_html, prefer_landscape, sections = _render_pptx_html(inp, include_images)
    elif src_fmt == "odt":
        body_html, prefer_landscape, sections = _render_odt_html(inp)
    elif src_fmt == "rtf":
        body_html, prefer_landscape, sections = _render_rtf_html(inp)
    else:
        raise ValueError(f"unsupported office format: {src_fmt}")

    pdf_bytes, page_count, resolved_orientation = _build_pdf_from_html(
        body_html, paper, orientation, margin_mm, prefer_landscape
    )

    stem = os.path.splitext(os.path.basename(inp))[0] or "document"
    out_path = os.path.join(out_dir, f"{stem}.pdf")
    with open(out_path, "wb") as fh:
        fh.write(pdf_bytes)

    return {
        "document": {
            "path": out_path,
            "format": "pdf",
            "props": {
                "format": "pdf",
                "source_format": src_fmt,
                "pages": page_count,
                "paper": paper,
                "orientation": resolved_orientation,
                "sections": sections,
                "bytes": len(pdf_bytes),
            },
        }
    }
