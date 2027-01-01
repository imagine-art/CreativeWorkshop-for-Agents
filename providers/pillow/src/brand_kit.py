"""Extract a palette and export a design token archive or a branded layout."""
import codecs
import colorsys
import io
import json
import math
import os
import unicodedata
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

from image_inputs import _open, _optimize_color_mode_losslessly, _text_font, _to_8bit


_BRAND_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_BRAND_LAYOUTS = {
    "social-card": (1200, 1200),
    "og-banner": (1200, 630),
    "poster": (1080, 1350),
    "slide": (1600, 900),
}


def _rgb_to_hex(rgb):
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgb_to_hsl(rgb):
    hue, lightness, saturation = colorsys.rgb_to_hls(*(channel / 255 for channel in rgb))
    return hue * 360, saturation, lightness


def _hsl_to_rgb(h, s, lightness):
    rgb = colorsys.hls_to_rgb(h / 360, lightness, s)
    return tuple(round(channel * 255) for channel in rgb)


def _rel_luminance(rgb):
    def chan(c):
        v = c / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (chan(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(rgb1, rgb2):
    l1, l2 = _rel_luminance(rgb1), _rel_luminance(rgb2)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _mix_rgb(c1, c2, t):
    return tuple(int(round(c1[i] * (1.0 - t) + c2[i] * t)) for i in range(3))


def _rgb_dist(c1, c2):
    return math.sqrt(sum((c1[i] - c2[i]) ** 2 for i in range(3)))


def _hue_dist(h1, h2):
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _best_on_color(bg_rgb):
    white = (255, 255, 255)
    ink = (0, 0, 0)
    cw = _contrast_ratio(white, bg_rgb)
    ci = _contrast_ratio(ink, bg_rgb)
    return white if cw >= ci else ink


def _ensure_contrast(fg_rgb, bg_rgb, min_ratio=4.6):
    if _contrast_ratio(fg_rgb, bg_rgb) >= min_ratio:
        return fg_rgb
    target = _best_on_color(bg_rgb)
    for step in range(1, 25):
        t = step / 24.0
        cand = _mix_rgb(fg_rgb, target, t)
        if _contrast_ratio(cand, bg_rgb) >= min_ratio:
            return cand
    return target


def _color_entry(rgb):
    h, s, l = _rgb_to_hsl(rgb)
    return {
        "hex": _rgb_to_hex(rgb),
        "rgb": [rgb[0], rgb[1], rgb[2]],
        "hsl": [round(h, 1), round(s * 100.0, 1), round(l * 100.0, 1)],
    }


def _contrast_entry(fg_rgb, bg_rgb):
    ratio = _contrast_ratio(fg_rgb, bg_rgb)
    return {
        "foreground": _rgb_to_hex(fg_rgb),
        "background": _rgb_to_hex(bg_rgb),
        "ratio": ratio,
        "aa_normal": ratio >= 4.5,
        "aa_large": ratio >= 3.0,
        "aaa_normal": ratio >= 7.0,
    }


def _brand_clean_text(text):
    if text is None:
        return ""
    cleaned = " ".join(unicodedata.normalize("NFC", str(text)).split())
    if len(cleaned) > 4096:
        raise ValueError("Shorten this text to 4096 characters or fewer")
    _text_font(16, cleaned)     # refuses what no font here can draw
    return cleaned


def _brand_font(size):
    return ImageFont.load_default(size=max(8, int(round(size))))


def _brand_wrap(text, font, max_width):
    words = text.split()
    if not words:
        return []
    lines = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if font.getlength(candidate) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _brand_fit_text(text, max_width, max_lines, start_size, min_size=14):
    clean = _brand_clean_text(text)
    if not clean:
        return (_brand_font(start_size), [])
    font = _text_font(start_size, clean)
    for size in range(start_size, min_size - 1, -2):
        font = font.font_variant(size=size)
        lines = _brand_wrap(clean, font, max_width)
        if len(lines) <= max_lines and all(font.getlength(ln) <= max_width + 2 for ln in lines):
            return (font, lines)
    raise ValueError("The text does not fit in this layout. Shorten it or choose a larger layout.")


def _extract_brand_dna(image, brand_name="", mode="auto"):
    src_w, src_h = image.size
    rgba = _optimize_color_mode_losslessly(image).convert("RGBA")
    scale = min(1.0, 180.0 / max(src_w, src_h, 1))
    sw, sh = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
    small = rgba.resize((sw, sh), Image.Resampling.LANCZOS)
    pixels = small.get_flattened_data()

    # Bucket opaque pixels into 32x32x32 bins for 100% deterministic clustering
    bins = {}
    border_lums = []
    all_lums = []
    bw = max(1, int(round(sw * 0.08)))
    bh = max(1, int(round(sh * 0.08)))
    for idx, (r, g, b, a) in enumerate(pixels):
        if a < 128:
            continue
        x = idx % sw
        y = idx // sw
        lum = _rel_luminance((r, g, b))
        all_lums.append(lum)
        if x < bw or x >= sw - bw or y < bh or y >= sh - bh:
            border_lums.append(lum)
        key = (r >> 3, g >> 3, b >> 3)
        entry = bins.get(key)
        if entry is None:
            bins[key] = [1, r, g, b]
        else:
            entry[0] += 1
            entry[1] += r
            entry[2] += g
            entry[3] += b

    total_opaque = sum(v[0] for v in bins.values())
    if not total_opaque:
        raise ValueError("The image is too transparent to sample. Choose a more opaque image.")
    raw = []
    for count, sr, sg, sb in bins.values():
        rgb = (int(round(sr / count)), int(round(sg / count)), int(round(sb / count)))
        raw.append((count, rgb))
    raw.sort(key=lambda item: (-item[0], item[1]))
    merged = []
    for count, rgb in raw[:96]:
        placed = False
        for m in merged:
            if _rgb_dist(rgb, m[1]) < 28.0:
                tc = m[0] + count
                m[1] = tuple(int(round((m[1][i] * m[0] + rgb[i] * count) / tc)) for i in range(3))
                m[0] = tc
                placed = True
                break
        if not placed:
            merged.append([count, rgb])
    merged.sort(key=lambda item: (-item[0], item[1]))
    clusters = [(m[1], m[0] / total_opaque) for m in merged[:16]]
    mean_border_lum = (sum(border_lums) / len(border_lums)) if border_lums else (sum(all_lums) / len(all_lums))

    if mode in ("light", "dark"):
        default_theme = mode
    else:
        default_theme = "dark" if mean_border_lum < 0.34 else "light"

    # Score chromatic candidates for primary / secondary / accent
    scored = []
    for rgb, share in clusters:
        h, s, l = _rgb_to_hsl(rgb)
        if s >= 0.14 and 0.08 <= l <= 0.90:
            score = (share ** 0.55) * (0.35 + 1.85 * s) * (1.0 - 0.85 * abs(l - 0.48))
            scored.append((score, rgb, h, s, l, share))
    scored.sort(key=lambda item: (-item[0], item[1]))

    if scored:
        primary = scored[0][1]
    else:
        # Monochrome / neutral image: choose strongest non-white or non-black tone
        non_extreme = [rgb for rgb, _ in clusters if 0.06 <= _rgb_to_hsl(rgb)[2] <= 0.88]
        primary = non_extreme[0] if non_extreme else clusters[0][0]

    ph, ps, pl = _rgb_to_hsl(primary)

    secondary = None
    for _, rgb, h, s, l, _ in scored[1:]:
        if _rgb_dist(rgb, primary) >= 48.0 and _hue_dist(h, ph) >= 22.0:
            secondary = rgb
            break
    if secondary is None:
        secondary = _hsl_to_rgb((ph + 34.0) % 360.0, max(0.32, min(0.85, ps * 0.88 + 0.08)), max(0.26, min(0.62, pl)))

    accent = None
    for _, rgb, h, s, l, _ in scored[1:]:
        if _rgb_dist(rgb, primary) >= 52.0 and _rgb_dist(rgb, secondary) >= 48.0:
            accent = rgb
            break
    if accent is None:
        accent = _hsl_to_rgb((ph + 155.0) % 360.0, max(0.55, min(0.92, ps + 0.18)), 0.52)

    # Tune foreground colors against each theme background.
    light_bg = _mix_rgb((250, 251, 252), primary, 0.04)
    light_surface = (255, 255, 255)
    light_surface_alt = _mix_rgb((244, 246, 249), primary, 0.07)
    light_border = _mix_rgb((226, 232, 240), primary, 0.14)
    light_ink = _ensure_contrast(_mix_rgb((15, 23, 42), primary, 0.12), light_bg, 11.0)
    light_muted = _ensure_contrast(_mix_rgb((71, 85, 105), primary, 0.10), light_bg, 4.8)

    dark_bg = _mix_rgb((10, 13, 20), primary, 0.09)
    dark_surface = _mix_rgb((19, 24, 35), primary, 0.12)
    dark_surface_alt = _mix_rgb((28, 35, 50), primary, 0.15)
    dark_border = _mix_rgb((46, 56, 76), primary, 0.18)
    dark_ink = _ensure_contrast((248, 250, 252), dark_bg, 12.0)
    dark_muted = _ensure_contrast(_mix_rgb((168, 179, 198), primary, 0.08), dark_bg, 5.0)

    on_primary = _best_on_color(primary)
    on_secondary = _best_on_color(secondary)
    on_accent = _best_on_color(accent)

    # Mood classification
    if ps < 0.14:
        mood = "dark-luxury" if default_theme == "dark" else "minimal-monochrome"
    elif default_theme == "dark" and pl < 0.55:
        mood = "dark-luxury"
    elif ps >= 0.62:
        mood = "bold-vibrant"
    elif 70.0 <= ph <= 165.0:
        mood = "fresh-organic"
    elif 170.0 <= ph <= 265.0:
        mood = "cool-technical"
    else:
        mood = "warm-editorial"

    clean_name = _brand_clean_text(brand_name) or "Brand System"

    extracted_swatches = [
        {**_color_entry(rgb), "share": round(share, 4)}
        for rgb, share in clusters[:6]
    ]

    contrast_checks = {
        "ink_on_light_bg": _contrast_entry(light_ink, light_bg),
        "muted_on_light_bg": _contrast_entry(light_muted, light_bg),
        "ink_on_dark_bg": _contrast_entry(dark_ink, dark_bg),
        "muted_on_dark_bg": _contrast_entry(dark_muted, dark_bg),
        "on_primary": _contrast_entry(on_primary, primary),
        "on_secondary": _contrast_entry(on_secondary, secondary),
        "on_accent": _contrast_entry(on_accent, accent),
        "primary_on_light_surface": _contrast_entry(primary, light_surface),
        "primary_on_dark_surface": _contrast_entry(primary, dark_surface),
    }

    return {
        "schema_version": "1.0.0",
        "brand_name": clean_name,
        "default_theme": default_theme,
        "mood": mood,
        "source": {"width": src_w, "height": src_h},
        "colors": {
            "primary": _color_entry(primary),
            "secondary": _color_entry(secondary),
            "accent": _color_entry(accent),
            "on_primary": _color_entry(on_primary),
            "on_secondary": _color_entry(on_secondary),
            "on_accent": _color_entry(on_accent),
            "light": {
                "background": _color_entry(light_bg),
                "surface": _color_entry(light_surface),
                "surface_alt": _color_entry(light_surface_alt),
                "ink": _color_entry(light_ink),
                "muted": _color_entry(light_muted),
                "border": _color_entry(light_border),
            },
            "dark": {
                "background": _color_entry(dark_bg),
                "surface": _color_entry(dark_surface),
                "surface_alt": _color_entry(dark_surface_alt),
                "ink": _color_entry(dark_ink),
                "muted": _color_entry(dark_muted),
                "border": _color_entry(dark_border),
            },
        },
        "extracted_palette": extracted_swatches,
        "contrast": contrast_checks,
        "typography": {
            "scale_px": {
                "display": 56,
                "h1": 40,
                "h2": 28,
                "h3": 20,
                "body": 16,
                "caption": 13,
                "eyebrow": 12,
            },
            "line_height": {"tight": 1.12, "normal": 1.45, "relaxed": 1.65},
        },
        "layout": {
            "radius_px": {"sm": 8, "md": 16, "lg": 24, "pill": 999},
            "spacing_px": {"xs": 8, "sm": 16, "md": 24, "lg": 40, "xl": 64},
        },
    }


def _brand_tokens_css(kit):
    c = kit["colors"]
    lt = c["light"]
    dk = c["dark"]
    rad = kit["layout"]["radius_px"]
    sp = kit["layout"]["spacing_px"]
    ts = kit["typography"]["scale_px"]
    lines = [
        "/* Brand colors, spacing and type sizes */",
        ":root {",
        f"  --brand-primary: {c['primary']['hex']};",
        f"  --brand-secondary: {c['secondary']['hex']};",
        f"  --brand-accent: {c['accent']['hex']};",
        f"  --brand-on-primary: {c['on_primary']['hex']};",
        f"  --brand-on-secondary: {c['on_secondary']['hex']};",
        f"  --brand-on-accent: {c['on_accent']['hex']};",
        f"  --brand-bg: {lt['background']['hex']};",
        f"  --brand-surface: {lt['surface']['hex']};",
        f"  --brand-surface-alt: {lt['surface_alt']['hex']};",
        f"  --brand-ink: {lt['ink']['hex']};",
        f"  --brand-muted: {lt['muted']['hex']};",
        f"  --brand-border: {lt['border']['hex']};",
        f"  --brand-radius-sm: {rad['sm']}px;",
        f"  --brand-radius-md: {rad['md']}px;",
        f"  --brand-radius-lg: {rad['lg']}px;",
        f"  --brand-radius-pill: {rad['pill']}px;",
        f"  --brand-space-xs: {sp['xs']}px;",
        f"  --brand-space-sm: {sp['sm']}px;",
        f"  --brand-space-md: {sp['md']}px;",
        f"  --brand-space-lg: {sp['lg']}px;",
        f"  --brand-space-xl: {sp['xl']}px;",
        f"  --brand-text-display: {ts['display']}px;",
        f"  --brand-text-h1: {ts['h1']}px;",
        f"  --brand-text-h2: {ts['h2']}px;",
        f"  --brand-text-body: {ts['body']}px;",
        f"  --brand-text-caption: {ts['caption']}px;",
        "}",
        "",
        '[data-theme="dark"] {',
        f"  --brand-bg: {dk['background']['hex']};",
        f"  --brand-surface: {dk['surface']['hex']};",
        f"  --brand-surface-alt: {dk['surface_alt']['hex']};",
        f"  --brand-ink: {dk['ink']['hex']};",
        f"  --brand-muted: {dk['muted']['hex']};",
        f"  --brand-border: {dk['border']['hex']};",
        "}",
        "",
    ]
    return "\n".join(lines)


def _brand_tokens_dtcg(kit):
    """Export sRGB colors and pixel dimensions in the DTCG 2025.10 format."""
    def color(entry):
        return {"$type": "color", "$value": {
            "colorSpace": "srgb", "components": [v / 255 for v in entry["rgb"]], "hex": entry["hex"],
        }}

    def dimensions(values):
        return {key: {"$type": "dimension", "$value": {"value": n, "unit": "px"}} for key, n in values.items()}

    colors = kit["colors"]
    brand = {}
    for name in ("primary", "secondary", "accent"):
        brand[name] = color(colors[name])
        brand["on" + name.title()] = color(colors["on_" + name])
    return {
        "$description": f"Design tokens for {kit['brand_name']}",
        "color": {
            "brand": brand,
            "light": {k: color(v) for k, v in colors["light"].items()},
            "dark": {k: color(v) for k, v in colors["dark"].items()},
        },
        "radius": dimensions(kit["layout"]["radius_px"]),
        "spacing": dimensions(kit["layout"]["spacing_px"]),
        "fontSize": dimensions(kit["typography"]["scale_px"]),
    }


def _render_brand_sheet(kit):
    w, h = 1200, 800
    c = kit["colors"]
    theme_key = kit["default_theme"]
    th = c[theme_key]
    other_th = c["dark" if theme_key == "light" else "light"]

    bg = tuple(th["background"]["rgb"])
    surface = tuple(th["surface"]["rgb"])
    surface_alt = tuple(th["surface_alt"]["rgb"])
    ink = tuple(th["ink"]["rgb"])
    muted = tuple(th["muted"]["rgb"])
    border = tuple(th["border"]["rgb"])
    primary = tuple(c["primary"]["rgb"])
    secondary = tuple(c["secondary"]["rgb"])
    accent = tuple(c["accent"]["rgb"])
    on_primary = tuple(c["on_primary"]["rgb"])
    on_secondary = tuple(c["on_secondary"]["rgb"])

    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)

    # Top brand accent strip
    draw.rectangle([0, 0, w, 10], fill=primary)
    draw.rectangle([w - 280, 0, w - 120, 10], fill=secondary)
    draw.rectangle([w - 120, 0, w, 10], fill=accent)

    # Header
    pad = 48
    f_eyebrow = _brand_font(14)
    f_title = _brand_font(36)
    f_sub = _brand_font(16)
    f_label = _brand_font(14)
    f_small = _brand_font(13)

    draw.text((pad, 34), "BRAND SPECIMEN SHEET", font=f_eyebrow, fill=muted)
    title_font, title_lines = _brand_fit_text(kit["brand_name"], 680, 1, 36, 22)
    draw.text((pad, 56), title_lines[0] if title_lines else "Brand System", font=title_font, fill=ink)

    # Right header badges (mood + default theme)
    badge_text = f"{kit['mood'].upper()}  |  {theme_key.upper()}"
    bw = int(f_small.getlength(badge_text)) + 28
    bx = w - pad - bw
    draw.rounded_rectangle([bx, 50, bx + bw, 84], radius=17, fill=surface_alt, outline=border, width=1)
    draw.text((bx + 14, 59), badge_text, font=f_small, fill=ink)

    # Divider
    draw.line([(pad, 114), (w - pad, 114)], fill=border, width=1)

    # Row 1: 6 Color Swatches with Hex + WCAG badge
    draw.text((pad, 130), "COLOR PALETTE & WCAG 2.1 CONTRAST", font=f_eyebrow, fill=muted)
    swatches = [
        ("Primary", primary, tuple(c["on_primary"]["rgb"]), kit["contrast"]["on_primary"]["ratio"]),
        ("Secondary", secondary, tuple(c["on_secondary"]["rgb"]), kit["contrast"]["on_secondary"]["ratio"]),
        ("Accent", accent, tuple(c["on_accent"]["rgb"]), kit["contrast"]["on_accent"]["ratio"]),
        ("Light Surface", tuple(c["light"]["surface"]["rgb"]), tuple(c["light"]["ink"]["rgb"]),
         _contrast_ratio(tuple(c["light"]["ink"]["rgb"]), tuple(c["light"]["surface"]["rgb"]))),
        ("Dark Surface", tuple(c["dark"]["surface"]["rgb"]), tuple(c["dark"]["ink"]["rgb"]),
         _contrast_ratio(tuple(c["dark"]["ink"]["rgb"]), tuple(c["dark"]["surface"]["rgb"]))),
        ("Primary Ink", ink, bg, _contrast_ratio(ink, bg)),
    ]
    gap = 16
    card_w = (w - 2 * pad - gap * 5) // 6
    card_y = 158
    card_h = 204
    for i, (role, col, fg, ratio) in enumerate(swatches):
        x0 = pad + i * (card_w + gap)
        x1 = x0 + card_w
        draw.rounded_rectangle([x0, card_y, x1, card_y + card_h], radius=14, fill=surface, outline=border, width=1)
        draw.rounded_rectangle([x0 + 8, card_y + 8, x1 - 8, card_y + 114], radius=10, fill=col)
        grade = "AAA" if ratio >= 7.0 else ("AA" if ratio >= 4.5 else "AA-L" if ratio >= 3.0 else "LOW")
        chip = f"{grade} {ratio:.1f}:1"
        cw = int(f_small.getlength(chip)) + 14
        draw.rounded_rectangle([x0 + 16, card_y + 82, x0 + 16 + cw, card_y + 104], radius=8, fill=fg)
        draw.text((x0 + 23, card_y + 86), chip, font=f_small, fill=col)
        draw.text((x0 + 12, card_y + 126), role, font=f_label, fill=ink)
        draw.text((x0 + 12, card_y + 150), _rgb_to_hex(col).upper(), font=f_small, fill=muted)
        draw.text((x0 + 12, card_y + 172), f"RGB {col[0]},{col[1]},{col[2]}", font=f_small, fill=muted)

    # Row 2: Left Typography Specimen, Right UI Component & Theme Preview
    row2_y = 392
    col_gap = 24
    col_w = (w - 2 * pad - col_gap) // 2
    col_h = 336

    # Left Card: Typography Hierarchy
    lx0, lx1 = pad, pad + col_w
    draw.rounded_rectangle([lx0, row2_y, lx1, row2_y + col_h], radius=16, fill=surface, outline=border, width=1)
    draw.text((lx0 + 24, row2_y + 20), "TYPOGRAPHY SCALE", font=f_eyebrow, fill=muted)
    draw.line([(lx0 + 24, row2_y + 46), (lx1 - 24, row2_y + 46)], fill=border, width=1)

    draw.text((lx0 + 24, row2_y + 62), "Display 56px", font=_brand_font(40), fill=ink)
    draw.text((lx0 + 24, row2_y + 118), "Heading H1 40px", font=_brand_font(28), fill=ink)
    draw.text((lx0 + 24, row2_y + 160), "Section Heading H2 28px", font=_brand_font(22), fill=primary if _contrast_ratio(primary, surface) >= 3.0 else ink)
    draw.text((lx0 + 24, row2_y + 198), "Body 16px: Crisp, high-contrast copy built for readability", font=_brand_font(16), fill=ink)
    draw.text((lx0 + 24, row2_y + 224), "across social cards, slide decks, and product interfaces.", font=_brand_font(16), fill=muted)

    # Radius / Spacing tokens strip
    draw.line([(lx0 + 24, row2_y + 266), (lx1 - 24, row2_y + 266)], fill=border, width=1)
    draw.text((lx0 + 24, row2_y + 282), "RADII: 8 / 16 / 24 / 999px    SPACING: 8 / 16 / 24 / 40 / 64px", font=f_small, fill=muted)

    # Right Card: Live UI Components & Alternate Theme Preview
    rx0, rx1 = pad + col_w + col_gap, w - pad
    draw.rounded_rectangle([rx0, row2_y, rx1, row2_y + col_h], radius=16, fill=surface, outline=border, width=1)
    draw.text((rx0 + 24, row2_y + 20), "COMPONENTS & SURFACE PREVIEW", font=f_eyebrow, fill=muted)
    draw.line([(rx0 + 24, row2_y + 46), (rx1 - 24, row2_y + 46)], fill=border, width=1)

    # Primary & Secondary buttons
    draw.rounded_rectangle([rx0 + 24, row2_y + 66, rx0 + 204, row2_y + 110], radius=12, fill=primary)
    draw.text((rx0 + 48, row2_y + 79), "Primary Action", font=_brand_font(16), fill=on_primary)

    draw.rounded_rectangle([rx0 + 220, row2_y + 66, rx0 + 392, row2_y + 110], radius=12, fill=secondary)
    draw.text((rx0 + 244, row2_y + 79), "Secondary CTA", font=_brand_font(16), fill=on_secondary)

    draw.rounded_rectangle([rx0 + 408, row2_y + 66, rx1 - 24, row2_y + 110], radius=22, fill=accent)
    draw.text((rx0 + 430, row2_y + 79), "Accent", font=_brand_font(16), fill=tuple(c["on_accent"]["rgb"]))

    # Mini card inside alternate theme
    alt_bg = tuple(other_th["background"]["rgb"])
    alt_surf = tuple(other_th["surface"]["rgb"])
    alt_ink = tuple(other_th["ink"]["rgb"])
    alt_muted = tuple(other_th["muted"]["rgb"])
    alt_border = tuple(other_th["border"]["rgb"])
    alt_label = "DARK MODE PREVIEW" if theme_key == "light" else "LIGHT MODE PREVIEW"

    draw.rounded_rectangle([rx0 + 24, row2_y + 132, rx1 - 24, row2_y + 308], radius=14, fill=alt_bg, outline=alt_border, width=1)
    draw.rounded_rectangle([rx0 + 40, row2_y + 148, rx1 - 40, row2_y + 292], radius=10, fill=alt_surf, outline=alt_border, width=1)
    draw.rounded_rectangle([rx0 + 40, row2_y + 148, rx0 + 48, row2_y + 292], radius=4, fill=primary)
    draw.text((rx0 + 64, row2_y + 162), alt_label, font=f_small, fill=alt_muted)
    sample = kit["brand_name"]
    sample_font, _ = _brand_fit_text(sample, rx1 - rx0 - 126, 1, 22, 12)
    draw.text((rx0 + 64, row2_y + 186), sample, font=sample_font, fill=alt_ink)
    draw.text((rx0 + 64, row2_y + 220), "Verified foreground/background contrast pairs ready for", font=_brand_font(14), fill=alt_muted)
    draw.text((rx0 + 64, row2_y + 240), "CSS custom properties and DTCG design tokens.", font=_brand_font(14), fill=alt_muted)

    # Footer
    draw.text((pad, h - 42), "Includes brand-kit.json  |  tokens.css  |  tokens.json (DTCG 2025.10)  |  brand-sheet.png", font=f_small, fill=muted)
    draw.text((w - pad - 180, h - 42), f"Source {kit['source']['width']}x{kit['source']['height']}px", font=f_small, fill=muted)

    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def design_brand_extract_kit(image, s, output_dir):
    brand_name = s.get("brand_name", "")
    mode = s.get("mode", "auto")
    kit = _extract_brand_dna(image, brand_name=brand_name, mode=mode)

    entries = {
        "brand-kit.json": (json.dumps(kit, indent=2, sort_keys=False) + "\n").encode("utf-8"),
        "brand-sheet.png": _render_brand_sheet(kit),
        "tokens.css": _brand_tokens_css(kit).encode("utf-8"),
        "tokens.json": (json.dumps(_brand_tokens_dtcg(kit), indent=2, sort_keys=False) + "\n").encode("utf-8"),
    }

    out_path = os.path.join(output_dir, "brand-kit.zip")
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=_BRAND_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, entries[name])

    return {
        "path": out_path,
        "format": "zip",
        "props": {
            "brand_name": kit["brand_name"],
            "default_theme": kit["default_theme"],
            "mood": kit["mood"],
            "primary": kit["colors"]["primary"]["hex"],
            "secondary": kit["colors"]["secondary"]["hex"],
            "accent": kit["colors"]["accent"]["hex"],
            "files": sorted(entries),
        },
    }


def _load_brand_kit_from_input(kit_path):
    if zipfile.is_zipfile(kit_path):
        with zipfile.ZipFile(kit_path, "r") as zf:
            if "brand-kit.json" not in zf.namelist():
                raise ValueError("Brand kit archive is missing brand-kit.json")
            if zf.getinfo("brand-kit.json").file_size > 1024 * 1024:
                raise ValueError("brand-kit.json exceeds 1 MB")
            data = json.loads(zf.read("brand-kit.json").decode("utf-8"))
            if "colors" not in data or "primary" not in data["colors"]:
                raise ValueError("Invalid brand-kit.json: missing colors.primary")
            return data
    # Otherwise try loading as a reference brand image and extract on the fly
    try:
        im = _open({"path": kit_path})
        im = ImageOps.exif_transpose(im)
        im = _to_8bit(im)
        return _extract_brand_dna(im)
    except Exception as exc:
        raise ValueError(f"kit input must be a brand-kit ZIP archive or a valid image: {exc}") from exc


def _load_brand_source(source_path):
    """Returns (brief_dict, featured_image_or_None)."""
    # A JSON brief must be an object.
    ext = os.path.splitext(source_path)[1].lower()
    if ext == ".json":
        if os.path.getsize(source_path) > 1024 * 1024:
            raise ValueError("The brief exceeds 1 MB")
        with open(source_path, "rb") as f:      # json finds out by itself whether it is UTF-8 or UTF-16
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("JSON brief must be a JSON object")
        return (data, None)

    # Try opening as an image
    try:
        im = ImageOps.exif_transpose(_open({"path": source_path}))
    except (OSError, ValueError):
        pass                        # not a picture: read it as a text brief
    else:
        return ({}, _optimize_color_mode_losslessly(_to_8bit(im)))   # outside the try, so a picture that cannot be read says why

    if os.path.getsize(source_path) > 1024 * 1024:
        raise ValueError("The brief exceeds 1 MB")
    with open(source_path, "rb") as f:
        raw = f.read()
    raw = raw.decode("utf-16" if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig").strip()
    if raw.startswith("{"):
        data = json.loads(raw)
        if isinstance(data, dict):
            return (data, None)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    brief = {}
    if lines:
        brief["headline"] = lines[0]
    if len(lines) > 1:
        brief["subhead"] = lines[1]
    return (brief, None)


def _paste_featured_image(canvas, draw, featured, box, border_col, surface_col, radius=18):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=surface_col, outline=border_col, width=2)
    pad = 16
    inner_w, inner_h = max(1, bw - 2 * pad), max(1, bh - 2 * pad)
    rgba = featured.convert("RGBA")
    contained = ImageOps.contain(rgba, (inner_w, inner_h), Image.Resampling.LANCZOS)
    px = x0 + (bw - contained.width) // 2
    py = y0 + (bh - contained.height) // 2
    canvas.paste(contained, (px, py), contained)


def design_brand_apply_kit(source_path, kit_path, s, output_dir):
    kit = _load_brand_kit_from_input(kit_path)
    brief, featured = _load_brand_source(source_path)

    layout = s.get("layout", "social-card")
    if layout not in _BRAND_LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}")
    w, h = _BRAND_LAYOUTS[layout]

    theme_req = s.get("theme", "auto")
    theme_key = kit.get("default_theme", "light") if theme_req == "auto" else theme_req
    if theme_key not in ("light", "dark"):
        theme_key = "light"

    c = kit["colors"]
    th = c[theme_key]
    bg = tuple(th["background"]["rgb"])
    surface = tuple(th["surface"]["rgb"])
    surface_alt = tuple(th["surface_alt"]["rgb"])
    ink = tuple(th["ink"]["rgb"])
    muted = tuple(th["muted"]["rgb"])
    border = tuple(th["border"]["rgb"])
    primary = tuple(c["primary"]["rgb"])
    secondary = tuple(c["secondary"]["rgb"])
    accent = tuple(c["accent"]["rgb"])
    on_primary = tuple(c["on_primary"]["rgb"])

    brand_name = _brand_clean_text(kit.get("brand_name") or "Brand System")
    eyebrow = _brand_clean_text(s.get("eyebrow") or brief.get("eyebrow") or brand_name.upper())
    headline = _brand_clean_text(s.get("headline") or brief.get("headline") or f"{brand_name} Visual Identity")
    subhead = _brand_clean_text(s.get("subhead") or brief.get("subhead") or "Consistent typography, accessible contrast, and cohesive brand tokens across every channel.")
    cta = _brand_clean_text(brief.get("cta") or "")
    stats = brief.get("stats") if isinstance(brief.get("stats"), list) else []
    footer_text = _brand_clean_text(brief.get("footer") or f"{brand_name}  |  {c['primary']['hex'].upper()}")

    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)

    # Top accent bar + subtle geometric brand decoration
    bar_h = 12
    draw.rectangle([0, 0, w, bar_h], fill=primary)
    draw.rectangle([int(w * 0.72), 0, int(w * 0.88), bar_h], fill=secondary)
    draw.rectangle([int(w * 0.88), 0, w, bar_h], fill=accent)

    # Subtle decorative corner accent shape
    deco_col = _mix_rgb(bg, primary, 0.10 if theme_key == "light" else 0.18)
    deco_col2 = _mix_rgb(bg, accent, 0.08 if theme_key == "light" else 0.14)
    draw.ellipse([w - 260, -110, w + 90, 240], fill=deco_col)
    draw.ellipse([-120, h - 220, 180, h + 80], fill=deco_col2)

    pad = 64 if w >= 1200 else 56

    def draw_eyebrow(x, y, width):
        f_eb, _ = _brand_fit_text(eyebrow, width - 44, 1, 16, 12)
        ew = int(f_eb.getlength(eyebrow)) + 42
        draw.rounded_rectangle([x, y, x + ew, y + 36], radius=18, fill=surface_alt, outline=border, width=1)
        draw.ellipse([x + 12, y + 13, x + 22, y + 23], fill=primary)
        draw.text((x + 28, y + 9), eyebrow, font=f_eb, fill=ink)
        return y + 54

    def draw_cta(x, y, width):
        f_cta, _ = _brand_fit_text(cta, width - 50, 1, 20, 14)
        cw = int(f_cta.getlength(cta)) + 48
        draw.rounded_rectangle([x, y, x + cw, y + 54], radius=14, fill=primary)
        draw.text((x + 24, y + 15), cta, font=f_cta, fill=on_primary)
        return y + 70

    def draw_stats_row(x0, y0, max_w, count_limit=3):
        items = [st for st in stats[:count_limit] if isinstance(st, dict) and (st.get("value") or st.get("label"))]
        if not items:
            return y0
        gap = 18
        cw = (max_w - gap * (len(items) - 1)) // len(items)
        ch = 116
        for idx, st in enumerate(items):
            sx0 = x0 + idx * (cw + gap)
            sx1 = sx0 + cw
            draw.rounded_rectangle([sx0, y0, sx1, y0 + ch], radius=16, fill=surface, outline=border, width=1)
            draw.rounded_rectangle([sx0, y0 + 18, sx0 + 6, y0 + ch - 18], radius=3, fill=primary if idx == 0 else (secondary if idx == 1 else accent))
            val_txt = _brand_clean_text(st.get("value", ""))
            lbl_txt = _brand_clean_text(st.get("label", ""))
            vf, vlines = _brand_fit_text(val_txt, cw - 36, 1, 34, 18)
            lf, llines = _brand_fit_text(lbl_txt, cw - 36, 2, 15, 12)
            if vlines:
                draw.text((sx0 + 20, y0 + 20), vlines[0], font=vf, fill=ink)
            if llines:
                draw.text((sx0 + 20, y0 + 66), llines[0], font=lf, fill=muted)
        return y0 + ch + 24

    def draw_intro(y, width, heading_size, body_size, wide):
        y = draw_eyebrow(pad, y, width)
        heading, lines = _brand_fit_text(headline, width, 3, heading_size, 26)
        for line in lines:
            draw.text((pad, y), line, font=heading, fill=ink)
            y += int(heading.size * 1.18)
        y += 16 if wide else 20
        body, lines = _brand_fit_text(subhead, width, 3, body_size)
        for line in lines:
            draw.text((pad, y), line, font=body, fill=muted)
            y += int(body.size * 1.42)
        return y + (26 if wide else 32)

    def draw_color_dots_footer():
        fy = h - 54
        draw.line([(pad, fy - 18), (w - pad, fy - 18)], fill=border, width=1)
        f_ft, _ = _brand_fit_text(footer_text, w - 2 * pad - 100, 1, 15, 11)
        draw.text((pad, fy), footer_text, font=f_ft, fill=muted)
        for idx, col in enumerate((primary, secondary, accent)):
            cx = w - pad - (3 - idx) * 26 + 6
            draw.ellipse([cx, fy + 2, cx + 16, fy + 18], fill=col, outline=border, width=1)

    if layout in ("og-banner", "slide"):
        # Widescreen 2-column editorial layout
        is_slide = layout == "slide"
        left_w = int((w - 2 * pad) * (0.56 if featured is not None else 0.62))
        y = draw_intro(pad + (16 if is_slide else 6), left_w, 60 if is_slide else 48, 24 if is_slide else 20, True)
        if cta:
            draw_cta(pad, y, left_w)

        # Right column: featured image OR stat stack OR brand swatch showcase
        rx0 = pad + left_w + 44
        rx1 = w - pad
        ry0 = pad + 10
        ry1 = h - 96
        if featured is not None:
            _paste_featured_image(im, draw, featured, (rx0, ry0, rx1, ry1), border, surface, radius=20)
        elif stats:
            cur_y = ry0 + 10
            for idx, st in enumerate(stats[:3]):
                if not isinstance(st, dict):
                    continue
                sh = min(132, (ry1 - ry0 - 36) // max(1, min(3, len(stats))))
                draw.rounded_rectangle([rx0, cur_y, rx1, cur_y + sh], radius=16, fill=surface, outline=border, width=1)
                draw.rounded_rectangle([rx0, cur_y + 16, rx0 + 8, cur_y + sh - 16], radius=4,
                                       fill=primary if idx == 0 else (secondary if idx == 1 else accent))
                vf, vlines = _brand_fit_text(st.get("value", ""), rx1 - rx0 - 44, 1, 38, 20)
                lf, llines = _brand_fit_text(st.get("label", ""), rx1 - rx0 - 44, 1, 16, 12)
                if vlines:
                    draw.text((rx0 + 26, cur_y + 18), vlines[0], font=vf, fill=ink)
                if llines:
                    draw.text((rx0 + 26, cur_y + 68), llines[0], font=lf, fill=muted)
                cur_y += sh + 16
        else:
            # Brand palette showcase card
            draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=20, fill=surface, outline=border, width=1)
            sw_pad = 24
            sw_h = (ry1 - ry0 - sw_pad * 4) // 3
            for idx, (lbl, col, on_col) in enumerate((
                ("PRIMARY", primary, on_primary),
                ("SECONDARY", secondary, tuple(c["on_secondary"]["rgb"])),
                ("ACCENT", accent, tuple(c["on_accent"]["rgb"])),
            )):
                sy0 = ry0 + sw_pad + idx * (sw_h + sw_pad)
                draw.rounded_rectangle([rx0 + sw_pad, sy0, rx1 - sw_pad, sy0 + sw_h], radius=14, fill=col)
                draw.text((rx0 + sw_pad + 18, sy0 + 16), lbl, font=_brand_font(14), fill=on_col)
                draw.text((rx0 + sw_pad + 18, sy0 + 38), _rgb_to_hex(col).upper(), font=_brand_font(22), fill=on_col)

        draw_color_dots_footer()
    else:
        # Vertical / square layout: social-card (1200x1200) or poster (1080x1350)
        is_poster = layout == "poster"
        content_w = w - 2 * pad
        y = draw_intro(pad + 18, content_w, 64 if is_poster else 58, 24, False)

        bottom_limit = h - (168 if cta else 96)
        if featured is not None and bottom_limit - y >= 200:
            _paste_featured_image(im, draw, featured, (pad, y, w - pad, bottom_limit), border, surface, radius=22)
            y = bottom_limit + 20
        elif stats:
            y = draw_stats_row(pad, y, content_w, count_limit=3)
            # Fill remaining space with a clean brand color showcase bar
            if bottom_limit - y >= 140:
                draw.rounded_rectangle([pad, y + 8, w - pad, bottom_limit], radius=20, fill=surface, outline=border, width=1)
                band_w = (content_w - 64) // 3
                for idx, (lbl, col, on_col) in enumerate((
                    ("PRIMARY", primary, on_primary),
                    ("SECONDARY", secondary, tuple(c["on_secondary"]["rgb"])),
                    ("ACCENT", accent, tuple(c["on_accent"]["rgb"])),
                )):
                    bx0 = pad + 20 + idx * (band_w + 12)
                    draw.rounded_rectangle([bx0, y + 28, bx0 + band_w, bottom_limit - 20], radius=14, fill=col)
                    draw.text((bx0 + 18, y + 46), lbl, font=_brand_font(14), fill=on_col)
                    draw.text((bx0 + 18, y + 70), _rgb_to_hex(col).upper(), font=_brand_font(20), fill=on_col)
                y = bottom_limit + 20
        else:
            # Clean brand composition card
            if bottom_limit - y >= 160:
                draw.rounded_rectangle([pad, y, w - pad, bottom_limit], radius=22, fill=surface, outline=border, width=1)
                band_w = (content_w - 64) // 3
                for idx, (lbl, col, on_col) in enumerate((
                    ("PRIMARY", primary, on_primary),
                    ("SECONDARY", secondary, tuple(c["on_secondary"]["rgb"])),
                    ("ACCENT", accent, tuple(c["on_accent"]["rgb"])),
                )):
                    bx0 = pad + 20 + idx * (band_w + 12)
                    draw.rounded_rectangle([bx0, y + 24, bx0 + band_w, bottom_limit - 24], radius=16, fill=col)
                    draw.text((bx0 + 20, y + 46), lbl, font=_brand_font(15), fill=on_col)
                    draw.text((bx0 + 20, y + 72), _rgb_to_hex(col).upper(), font=_brand_font(24), fill=on_col)
                y = bottom_limit + 20

        if cta:
            draw_cta(pad, h - 140, content_w)

        draw_color_dots_footer()

    out_path = os.path.join(output_dir, "image.png")
    im.save(out_path, format="PNG", compress_level=6)
    return {
        "path": out_path,
        "format": "png",
        "props": {
            "width": w,
            "height": h,
            "layout": layout,
            "theme": theme_key,
            "brand_name": brand_name,
        },
    }
