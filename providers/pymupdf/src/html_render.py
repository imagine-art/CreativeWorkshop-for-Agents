"""Render HTML and CSS layouts to exact-size PNG, JPEG, or WebP images."""
import html as html_lib
import io
import math
import os
import re

import fitz
from PIL import Image

HEX_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
TAG_RE = re.compile(r"<[a-zA-Z][^>]*>")
STYLE_TAG_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.IGNORECASE | re.DOTALL)
BODY_RE = re.compile(r"<body\b[^>]*>(.*?)</body>", re.IGNORECASE | re.DOTALL)
HEAD_END_RE = re.compile(r"</head\s*>", re.IGNORECASE)


def _parse_int(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    num = int(value)
    if num < minimum or num > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {num}")
    return num


def _parse_float(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between {minimum} and {maximum}")
    num = float(value)
    if not math.isfinite(num) or num < minimum or num > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return num


def parse_background(raw):
    """Return (rgba_tuple, normalized_label, is_transparent)."""
    text = str(raw if raw is not None else "#ffffff").strip().lower()
    if text in ("transparent", "none"):
        return (0, 0, 0, 0), "transparent", True
    match = HEX_COLOR_RE.match(text)
    if not match:
        raise ValueError(
            f"background must be 'transparent' or a hex color (#RGB, #RRGGBB, #RRGGBBAA), got {raw!r}"
        )
    digits = match.group(1)
    if len(digits) == 3:
        r, g, b = (int(ch * 2, 16) for ch in digits)
        a = 255
    elif len(digits) == 6:
        r, g, b = int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)
        a = 255
    else:
        r, g, b, a = (
            int(digits[0:2], 16),
            int(digits[2:4], 16),
            int(digits[4:6], 16),
            int(digits[6:8], 16),
        )
    label = f"#{r:02x}{g:02x}{b:02x}" if a == 255 else f"#{r:02x}{g:02x}{b:02x}{a:02x}"
    return (r, g, b, a), label, a < 255


def _prepare_html(raw_text, extra_css, bg_label, transparent):
    """Normalize raw HTML or plain text into a complete HTML document plus user CSS."""
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("input HTML document is empty")

    if not TAG_RE.search(stripped):
        escaped = html_lib.escape(raw_text)
        doc_html = (
            "<!doctype html><html><head><meta charset=\"utf-8\"></head>"
            f"<body><pre style=\"white-space:pre-wrap;font-family:sans-serif;\">{escaped}</pre></body></html>"
        )
    elif "<html" not in stripped.lower():
        doc_html = f"<!doctype html><html><head><meta charset=\"utf-8\"></head><body>{raw_text}</body></html>"
    else:
        doc_html = raw_text

    embedded_css = "\n".join(m.group(1) for m in STYLE_TAG_RE.finditer(doc_html))
    bg_css = "transparent" if transparent else bg_label
    base_css = (
        "* { box-sizing: border-box; }\n"
        f"html, body {{ margin: 0; padding: 0; background-color: {bg_css}; "
        "font-family: sans-serif; color: #111111; }\n"
    )
    user_css = "\n".join(part for part in (base_css, embedded_css, extra_css or "") if part.strip())

    # Strip inline <style> blocks after lifting them into user_css so Story applies them reliably.
    cleaned_html = STYLE_TAG_RE.sub("", doc_html)
    if HEAD_END_RE.search(cleaned_html):
        cleaned_html = HEAD_END_RE.sub("</head>", cleaned_html, count=1)
    return cleaned_html, user_css


def _render_story_to_pdf(doc_html, user_css, page_w_pt, page_h_pt, margin_pt, base_dir):
    archive = fitz.Archive(base_dir) if base_dir and os.path.isdir(base_dir) else None
    story = fitz.Story(html=doc_html, user_css=user_css, archive=archive)

    mediabox = fitz.Rect(0, 0, page_w_pt, page_h_pt)
    inner_w = max(1.0, page_w_pt - 2.0 * margin_pt)
    inner_h = max(1.0, page_h_pt - 2.0 * margin_pt)
    where = fitz.Rect(margin_pt, margin_pt, margin_pt + inner_w, margin_pt + inner_h)

    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    try:
        device = writer.begin_page(mediabox)
        placed = story.place(where)
        more = placed[0] if isinstance(placed, tuple) else placed
        if more:
            raise ValueError(
                "the HTML layout does not fit in the requested canvas; "
                "increase height or width, reduce margin, or shorten the document"
            )
        story.draw(device)
        writer.end_page()
    finally:
        writer.close()
    return buf.getvalue()


def render_html(inp, settings, out_dir):
    """Render an HTML/CSS document to PNG, JPEG, or WebP at exact pixel dimensions."""
    if not inp or not os.path.isfile(inp):
        raise ValueError(f"input HTML file not found: {inp}")

    s = settings or {}
    width = _parse_int(s.get("width", 1200), "width", 32, 8192)
    height = _parse_int(s.get("height", 630), "height", 32, 8192)
    fmt = str(s.get("format", "png")).strip().lower()
    if fmt not in ("png", "jpeg", "webp"):
        raise ValueError(f"format must be one of png, jpeg, webp; got {fmt!r}")
    scale = _parse_float(s.get("scale", 1.0), "scale", 0.5, 4.0)
    margin = _parse_int(s.get("margin", 0), "margin", 0, 256)
    quality = _parse_int(s.get("quality", 92), "quality", 1, 100)
    extra_css = str(s.get("css", "") or "")

    bg_rgba, bg_label, is_transparent = parse_background(s.get("background", "#ffffff"))
    if fmt == "jpeg" and is_transparent:
        raise ValueError("JPEG output does not support a transparent background; choose png, webp, or an opaque hex color")

    max_margin = min(width, height) // 2 - 4
    if margin > max_margin:
        raise ValueError(f"margin ({margin}px) is too large for {width}x{height} canvas")

    with open(inp, encoding="utf-8-sig") as fh:
        raw_text = fh.read()

    doc_html, user_css = _prepare_html(raw_text, extra_css, bg_label, is_transparent)

    # CSS pixels map at 96 dpi (0.75 pt per CSS px); applying scale adjusts logical viewport density.
    pt_per_px = 0.75 / scale
    page_w_pt = max(16.0, width * pt_per_px)
    page_h_pt = max(16.0, height * pt_per_px)
    margin_pt = margin * pt_per_px

    base_dir = os.path.dirname(os.path.abspath(inp))
    pdf_bytes = _render_story_to_pdf(doc_html, user_css, page_w_pt, page_h_pt, margin_pt, base_dir)

    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = pdf[0]
        zoom_x = width / page.rect.width
        zoom_y = height / page.rect.height
        # Always keep alpha so unpainted PDF areas stay clear and the requested
        # background can be composited afterwards. An opaque pixmap fills those
        # areas with white and drops the background colour.
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom_x, zoom_y), alpha=True)
    finally:
        pdf.close()

    img = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)

    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (width, height), bg_rgba)
    canvas = Image.alpha_composite(canvas, img)
    if is_transparent:
        final_img = canvas
    else:
        final_img = Image.new("RGB", (width, height), bg_rgba[:3])
        final_img.paste(canvas, (0, 0), canvas.split()[3])

    ext = "jpg" if fmt == "jpeg" else fmt
    out_path = os.path.join(out_dir, f"layout.{ext}")
    if fmt == "png":
        final_img.save(out_path, format="PNG", optimize=True)
    elif fmt == "jpeg":
        final_img.save(out_path, format="JPEG", quality=quality, optimize=True)
    else:
        final_img.save(out_path, format="WEBP", quality=quality, method=4)

    return {
        "image": {
            "path": out_path,
            "format": fmt,
            "props": {
                "width": final_img.width,
                "height": final_img.height,
                "format": fmt,
                "scale": scale,
                "background": bg_label,
                "bytes": os.path.getsize(out_path),
            },
        }
    }
