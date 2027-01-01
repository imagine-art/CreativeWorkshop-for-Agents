"""Lay out a one-page certificate PDF from a JSON spec."""
import json
import os

import fitz

PAPERS = {
    "a4": (595.0, 842.0),
    "letter": (612.0, 792.0),
}
BORDERS = ("classic", "double", "ornate", "plain")


def parse_hex(value, fallback):
    text = str(value or fallback).strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        raise ValueError("colour must be a hex value")
    return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def read_spec(path):
    with open(path, encoding="utf-8-sig") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("certificate spec must be a JSON object")
    return {key: value for key, value in data.items() if value is not None}


def page_size(paper, orientation):
    if paper not in PAPERS:
        raise ValueError("paper must be a4 or letter")
    if orientation not in ("landscape", "portrait"):
        raise ValueError("orientation must be landscape or portrait")
    short, long = PAPERS[paper]
    if orientation == "landscape":
        return long, short
    return short, long


def draw_border(page, width, height, accent, style):
    margin = 36
    outer = fitz.Rect(margin, margin, width - margin, height - margin)
    inner = fitz.Rect(margin + 10, margin + 10, width - margin - 10, height - margin - 10)
    if style == "plain":
        page.draw_rect(outer, color=accent, width=1.5)
        return
    page.draw_rect(outer, color=accent, width=3)
    if style in ("classic", "double", "ornate"):
        page.draw_rect(inner, color=accent, width=1)
    if style == "ornate":
        inset = 18
        page.draw_rect(
            fitz.Rect(margin + inset, margin + inset, width - margin - inset, height - margin - inset),
            color=accent, width=0.6,
        )
        for x, y in (
            (margin + 8, margin + 8),
            (width - margin - 16, margin + 8),
            (margin + 8, height - margin - 16),
            (width - margin - 16, height - margin - 16),
        ):
            page.draw_rect(fitz.Rect(x, y, x + 8, y + 8), color=accent, fill=accent)


def place_logo(page, logo_path, width):
    if not logo_path:
        return 0
    if not os.path.isfile(logo_path):
        raise ValueError("logo image is missing")
    box = fitz.Rect(width / 2 - 36, 52, width / 2 + 36, 124)
    page.insert_image(box, filename=logo_path, keep_proportion=True)
    return 70


def draw_seal(page, width, height, accent):
    cx, cy, radius = width / 2, height - 168, 16
    page.draw_circle(fitz.Point(cx, cy), radius, color=accent, width=1.2)
    page.draw_circle(fitz.Point(cx, cy), radius - 4, color=accent, width=0.6)


def font_covers(font, text):
    return all(ch.isspace() or font.has_glyph(ord(ch)) for ch in text)


def choose_font(text, builtin_name):
    builtin = fitz.Font(builtin_name)
    # The built-in Latin fonts use a single-byte encoding for text insertion.
    if all(ord(ch) < 256 for ch in text) and font_covers(builtin, text):
        return builtin_name, None
    # Use the same embedded font on every platform, including headless installs.
    fallback = fitz.Font("cjk")
    if font_covers(fallback, text):
        return "CertFallback", fallback.buffer
    missing = "".join(ch for ch in text if not ch.isspace() and not fallback.has_glyph(ord(ch)))
    raise ValueError(f"certificate font cannot draw these characters: {missing}")


def place_text(page, rect, text, builtin_name, fontsize, color, shrink=False, min_size=10):
    if not text:
        return
    fontname, fontbuffer = choose_font(text, builtin_name)
    if fontbuffer:
        page.insert_font(fontname=fontname, fontbuffer=fontbuffer)
    # A negative result leaves the page untouched, so a smaller size can be tried in place.
    size = fontsize
    while page.insert_textbox(rect, text, fontsize=size, fontname=fontname, color=color, align=1) < 0:
        if not shrink or size <= min_size:
            raise ValueError("certificate text does not fit on the page")
        size -= 1


def signature_block(page, width, height, ink, left_label, right_label):
    y = height - 92
    left = fitz.Rect(90, y, width / 2 - 40, y + 18)
    right = fitz.Rect(width / 2 + 40, y, width - 90, y + 18)
    page.draw_line(fitz.Point(left.x0, y), fitz.Point(left.x1, y), color=ink, width=0.8)
    page.draw_line(fitz.Point(right.x0, y), fitz.Point(right.x1, y), color=ink, width=0.8)
    place_text(page, fitz.Rect(left.x0, y + 4, left.x1, y + 24), left_label, "Times-Roman", 10, ink)
    place_text(page, fitz.Rect(right.x0, y + 4, right.x1, y + 24), right_label, "Times-Roman", 10, ink)


def write_pdf(doc, out):
    doc.set_metadata({})
    doc.subset_fonts()
    pdf_bytes = doc.tobytes(garbage=4, deflate=True, clean=True, no_new_id=True)
    pages = len(doc)
    doc.close()
    with open(out, "wb") as fh:
        fh.write(pdf_bytes)
    return pages


def certificate(spec_path, settings, out_dir, logo=None):
    spec = read_spec(spec_path)
    merged = dict(settings or {})
    merged.update(spec)
    name = str(merged.get("name", "")).strip()
    if not name:
        raise ValueError("certificate spec needs a name")
    title = str(merged.get("title", "Certificate of Completion")).strip()
    line = str(merged.get("line", "has completed the workshop")).strip()
    footer = str(merged.get("footer", "")).strip()
    date = str(merged.get("date", "")).strip()
    issuer = str(merged.get("issuer", "")).strip()
    paper = str(merged.get("paper", "a4") or "a4").lower()
    orientation = str(merged.get("orientation", "landscape") or "landscape").lower()
    border = str(merged.get("border", "classic") or "classic").lower()
    if border not in BORDERS:
        raise ValueError("border must be classic, double, ornate, or plain")
    width, height = page_size(paper, orientation)
    bg = parse_hex(merged.get("background", "#fffaf0"), "#fffaf0")
    ink = parse_hex(merged.get("ink", "#1f2933"), "#1f2933")
    accent = parse_hex(merged.get("accent", "#8a5a2b"), "#8a5a2b")
    left_sign = str(merged.get("sign_left", "Instructor") or "Instructor")
    right_sign = str(merged.get("sign_right", "Director") or "Director")
    doc = fitz.open()
    page = doc.new_page(width=width, height=height)
    page.draw_rect(page.rect, color=bg, fill=bg)
    draw_border(page, width, height, accent, border)
    top = 78 + place_logo(page, logo, width)
    place_text(page, fitz.Rect(80, top, width - 80, top + 70), title, "Times-Bold", 28, accent, shrink=True)
    place_text(page, fitz.Rect(80, top + 90, width - 80, top + 130), "This certifies that",
               "Times-Italic", 14, ink)
    place_text(page, fitz.Rect(80, top + 130, width - 80, top + 200), name, "Times-Bold", 32, ink, shrink=True)
    place_text(page, fitz.Rect(100, top + 205, width - 100, top + 260), line, "Times-Roman", 16, ink, shrink=True)
    if issuer:
        place_text(page, fitz.Rect(100, top + 262, width - 100, top + 292), issuer, "Times-Italic", 13, accent, shrink=True)
    if date:
        place_text(page, fitz.Rect(80, height - 150, width - 80, height - 124), date, "Times-Italic", 12, ink)
    draw_seal(page, width, height, accent)
    signature_block(page, width, height, ink, left_sign, right_sign)
    if footer:
        place_text(page, fitz.Rect(80, height - 58, width - 80, height - 36), footer, "Times-Roman", 11, ink)
    out = os.path.join(out_dir, "certificate.pdf")
    pages = write_pdf(doc, out)
    return {"document": {"path": out, "format": "pdf", "props": {
        "pages": pages, "paper": paper, "orientation": orientation, "name": name,
        "width": width, "height": height, "border": border, "date": date,
    }}}


def certificate_fields(spec_path):
    data = read_spec(spec_path)
    return {
        "name": str(data.get("name", "")).strip(),
        "title": str(data.get("title", "Certificate of Completion")).strip(),
        "line": str(data.get("line", "")).strip(),
        "footer": str(data.get("footer", "")).strip(),
        "date": str(data.get("date", "")).strip(),
        "issuer": str(data.get("issuer", "")).strip(),
    }
