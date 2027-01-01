"""Generate a self-contained SVG glyph contact sheet from a font using fontTools."""
import html
import math
import os
import re

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

THEMES = {
    "light": {
        "bg": "#f8fafc",
        "card": "#ffffff",
        "border": "#cbd5e1",
        "title": "#0f172a",
        "subtitle": "#475569",
        "glyph": "#0f172a",
        "code": "#2563eb",
        "name": "#64748b",
        "guide": "#e2e8f0",
        "baseline": "#93c5fd",
    },
    "dark": {
        "bg": "#0b1120",
        "card": "#111827",
        "border": "#1f2937",
        "title": "#f8fafc",
        "subtitle": "#94a3b8",
        "glyph": "#f8fafc",
        "code": "#60a5fa",
        "name": "#94a3b8",
        "guide": "#1e293b",
        "baseline": "#2563eb",
    },
}

RANGE_RE = re.compile(r"^(?:U\+)?([0-9A-Fa-f]{1,6})(?:-(?:U\+)?([0-9A-Fa-f]{1,6}))?$")


def _parse_unicode_filter(spec):
    """Parse comma-separated Unicode ranges like 'U+0020-007E, U+00A0' into (lo, hi) pairs."""
    text = str(spec or "").strip()
    if not text:
        return None
    ranges = []
    for raw in text.split(","):
        token = raw.strip()
        if not token:
            continue
        m = RANGE_RE.match(token)
        if not m:
            raise ValueError(
                f"invalid Unicode range {token!r}; expected forms like U+0020-007E or U+0041"
            )
        lo = int(m.group(1), 16)
        hi = int(m.group(2), 16) if m.group(2) else lo
        if lo > hi or hi > 0x10FFFF:
            raise ValueError(f"Unicode range out of bounds: {token!r}")
        ranges.append((lo, hi))
    if not ranges:
        return None
    return ranges


def _matches_ranges(cp, ranges):
    if ranges is None:
        return True
    return any(lo <= cp <= hi for lo, hi in ranges)


def _font_label(font):
    table = font.get("name")
    if not table:
        return "Untitled Font", ""
    family = table.getDebugName(16) or table.getDebugName(1) or "Untitled Font"
    subfamily = table.getDebugName(17) or table.getDebugName(2) or ""
    return family, subfamily


def render_glyph_sheet(inp, settings, output_dir, symbol_table):
    columns = int(settings.get("columns", 16))
    if not (4 <= columns <= 32):
        raise ValueError("columns must be between 4 and 32")

    cell_size = int(settings.get("cell_size", 72))
    if not (40 <= cell_size <= 160):
        raise ValueError("cell_size must be between 40 and 160")

    max_glyphs = int(settings.get("max_glyphs", 256))
    if not (1 <= max_glyphs <= 2048):
        raise ValueError("max_glyphs must be between 1 and 2048")

    theme_name = str(settings.get("theme", "light"))
    if theme_name not in THEMES:
        raise ValueError(f"theme must be one of {', '.join(THEMES)}")
    pal = THEMES[theme_name]

    show_names = bool(settings.get("show_names", True))
    show_metrics = bool(settings.get("show_metrics", False))
    ranges = _parse_unicode_filter(settings.get("unicodes", ""))

    with TTFont(inp) as font:
        symbols = symbol_table(font)
        cmap = symbols.cmap if symbols else font.getBestCmap() or {}
        if not cmap:
            raise ValueError("font has no Unicode character map (cmap)")

        # In a symbol font the glyph for A is at U+F041. The filter can name it either way.
        all_items = sorted((cp, gname) for cp, gname in cmap.items() if _matches_ranges(cp, ranges)
                           or symbols and 0xF020 <= cp <= 0xF0FF and _matches_ranges(cp - 0xF000, ranges))
        if not all_items:
            raise ValueError("no encoded glyphs matched the requested Unicode filter")

        total_matched = len(all_items)
        items = all_items[:max_glyphs]
        truncated = total_matched > len(items)

        family, subfamily = _font_label(font)
        upem = float(font["head"].unitsPerEm or 1000)
        hhea = font.get("hhea")
        ascender = float(hhea.ascender) if hhea else upem * 0.8
        descender = float(hhea.descender) if hhea else -upem * 0.2
        hmtx = font.get("hmtx")
        glyph_set = font.getGlyphSet()

        span_y = max(ascender - descender, upem * 0.5)
        pad = 24
        gap = 8
        header_h = 64
        cols_used = min(columns, len(items))
        rows = math.ceil(len(items) / columns)
        grid_cols = columns if rows > 1 else cols_used

        width = pad * 2 + grid_cols * cell_size + max(0, grid_cols - 1) * gap
        height = pad * 2 + header_h + rows * cell_size + max(0, rows - 1) * gap

        # Inner box inside each cell dedicated to the glyph outline.
        top_label_h = max(14.0, cell_size * 0.20)
        bot_label_h = max(14.0, cell_size * 0.20) if show_names else max(6.0, cell_size * 0.08)
        avail_h = max(12.0, cell_size - top_label_h - bot_label_h)
        avail_w = max(12.0, cell_size * 0.78)
        scale = min(avail_h / span_y, avail_w / upem)

        title_text = f"{family} {subfamily}".strip()
        meta_text = f"{len(items)} of {total_matched} glyphs shown · {int(upem)} UPEM"
        if truncated:
            meta_text += " (truncated by max_glyphs)"

        code_fs = max(8, min(11, int(cell_size * 0.13)))
        name_fs = max(7, min(10, int(cell_size * 0.12)))
        max_name_chars = max(6, int(cell_size / (name_fs * 0.62)))

        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'  <rect width="{width}" height="{height}" fill="{pal["bg"]}"/>',
            f'  <text x="{pad}" y="{pad + 22}" font-family="ui-sans-serif, system-ui, sans-serif" '
            f'font-size="20" font-weight="700" fill="{pal["title"]}">{html.escape(title_text)}</text>',
            f'  <text x="{pad}" y="{pad + 44}" font-family="ui-monospace, SFMono-Regular, monospace" '
            f'font-size="12" fill="{pal["subtitle"]}">{html.escape(meta_text)}</text>',
            '  <g id="glyph-grid">',
        ]

        baseline_offset = top_label_h + (avail_h - span_y * scale) / 2.0 + ascender * scale
        asc_offset = baseline_offset - ascender * scale
        desc_offset = baseline_offset - descender * scale

        for idx, (cp, gname) in enumerate(items):
            r = idx // columns
            c = idx % columns
            x0 = pad + c * (cell_size + gap)
            y0 = pad + header_h + r * (cell_size + gap)
            cp_label = f"U+{cp:04X}"

            pen = SVGPathPen(glyph_set)
            if gname in glyph_set:
                glyph_set[gname].draw(pen)
            path_d = pen.getCommands()

            adv = float(hmtx.metrics[gname][0]) if (hmtx and gname in hmtx.metrics) else upem * 0.5
            tx = x0 + (cell_size - adv * scale) / 2.0
            ty = y0 + baseline_offset

            lines.append(f'    <g data-codepoint="{cp_label}" data-glyph="{html.escape(gname, quote=True)}">')
            lines.append(f'      <title>{cp_label} {html.escape(gname)}</title>')
            lines.append(
                f'      <rect x="{x0}" y="{y0}" width="{cell_size}" height="{cell_size}" '
                f'rx="6" fill="{pal["card"]}" stroke="{pal["border"]}" stroke-width="1"/>'
            )
            if show_metrics:
                lines.append(
                    f'      <line x1="{x0 + 4}" y1="{y0 + asc_offset:.2f}" x2="{x0 + cell_size - 4}" '
                    f'y2="{y0 + asc_offset:.2f}" stroke="{pal["guide"]}" stroke-width="0.75" stroke-dasharray="2,2"/>'
                )
                lines.append(
                    f'      <line x1="{x0 + 4}" y1="{y0 + baseline_offset:.2f}" x2="{x0 + cell_size - 4}" '
                    f'y2="{y0 + baseline_offset:.2f}" stroke="{pal["baseline"]}" stroke-width="0.85"/>'
                )
                lines.append(
                    f'      <line x1="{x0 + 4}" y1="{y0 + desc_offset:.2f}" x2="{x0 + cell_size - 4}" '
                    f'y2="{y0 + desc_offset:.2f}" stroke="{pal["guide"]}" stroke-width="0.75" stroke-dasharray="2,2"/>'
                )

            lines.append(
                f'      <text x="{x0 + cell_size / 2:.1f}" y="{y0 + top_label_h * 0.78:.1f}" '
                f'text-anchor="middle" font-family="ui-monospace, SFMono-Regular, monospace" '
                f'font-size="{code_fs}" fill="{pal["code"]}">{cp_label}</text>'
            )

            if path_d:
                lines.append(
                    f'      <path d="{path_d}" fill="{pal["glyph"]}" '
                    f'transform="translate({tx:.2f},{ty:.2f}) scale({scale:.5f},{-scale:.5f})"/>'
                )

            if show_names:
                short_name = gname if len(gname) <= max_name_chars else gname[: max_name_chars - 1] + "…"
                lines.append(
                    f'      <text x="{x0 + cell_size / 2:.1f}" y="{y0 + cell_size - 5}" '
                    f'text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" '
                    f'font-size="{name_fs}" fill="{pal["name"]}">{html.escape(short_name)}</text>'
                )
            lines.append("    </g>")

        lines.append("  </g>")
        lines.append("</svg>")

    out_path = os.path.join(output_dir, "glyph-sheet.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {
        "vector": {
            "path": out_path,
            "format": "svg",
            "props": {
                "family": family,
                "glyphs_rendered": len(items),
                "total_matched": total_matched,
                "truncated": truncated,
                "columns": grid_cols,
                "rows": rows,
                "width": width,
                "height": height,
                "theme": theme_name,
                "bytes": os.path.getsize(out_path),
            },
        }
    }
