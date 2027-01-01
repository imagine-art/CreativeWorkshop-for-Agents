"""Editorial duotone and tritone luminance colour mapping for Pillow."""
import math
import re

from PIL import Image

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

PRESETS = {
    "cyber-cobalt": ("#07090f", "#1d4ed8", "#93c5fd"),
    "spotify-green": ("#121212", "", "#1ed760"),
    "sunset-coral": ("#1a103d", "#c93b6b", "#ffd180"),
    "noir-gold": ("#0d0b09", "#7c5c27", "#f8e3a3"),
    "teal-amber": ("#09232c", "", "#ffb347"),
    "violet-mint": ("#1e1038", "", "#6ee7b7"),
    "sepia-editorial": ("#1f140d", "#8b5e3c", "#f3e5d0"),
}


def _parse_hex(value, label):
    text = str(value or "").strip()
    m = _HEX_RE.match(text)
    if not m:
        raise ValueError(f"invalid {label} hex colour: {value!r}")
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _contrast_curve(t, contrast):
    if abs(contrast - 1.0) < 1e-6:
        return t
    # Smooth power S-curve centred at 0.5
    if t <= 0.5:
        return 0.5 * ((2.0 * t) ** contrast)
    return 1.0 - 0.5 * ((2.0 * (1.0 - t)) ** contrast)


def _build_lut(shadow, midtone, highlight, mid_pos, contrast):
    lut_r, lut_g, lut_b = [], [], []
    for i in range(256):
        t = _contrast_curve(i / 255.0, contrast)
        if midtone is None:
            r = shadow[0] + (highlight[0] - shadow[0]) * t
            g = shadow[1] + (highlight[1] - shadow[1]) * t
            b = shadow[2] + (highlight[2] - shadow[2]) * t
        else:
            if t <= mid_pos:
                u = t / mid_pos if mid_pos > 1e-6 else 0.0
                c0, c1 = shadow, midtone
            else:
                u = (t - mid_pos) / (1.0 - mid_pos) if mid_pos < 1.0 - 1e-6 else 1.0
                c0, c1 = midtone, highlight
            r = c0[0] + (c1[0] - c0[0]) * u
            g = c0[1] + (c1[1] - c0[1]) * u
            b = c0[2] + (c1[2] - c0[2]) * u
        lut_r.append(max(0, min(255, int(round(r)))))
        lut_g.append(max(0, min(255, int(round(g)))))
        lut_b.append(max(0, min(255, int(round(b)))))
    return lut_r, lut_g, lut_b


def apply_duotone(image, settings, in_image_colors):
    preset = str(settings.get("preset", "cyber-cobalt")).strip().lower()
    if preset != "custom":
        if preset not in PRESETS:
            raise ValueError(f"unknown duotone preset: {preset!r}")
        sh_hex, mid_hex, hi_hex = PRESETS[preset]
    else:
        sh_hex = settings.get("shadow_color", "#07090f")
        mid_hex = settings.get("midtone_color", "")
        hi_hex = settings.get("highlight_color", "#93c5fd")

    shadow = _parse_hex(sh_hex, "shadow_color")
    highlight = _parse_hex(hi_hex, "highlight_color")
    midtone = _parse_hex(mid_hex, "midtone_color") if str(mid_hex or "").strip() else None

    mid_pos = float(settings.get("midtone_position", 0.5))
    mid_pos = max(0.1, min(0.9, mid_pos))
    contrast = float(settings.get("contrast", 1.15))
    contrast = max(0.5, min(2.5, contrast))
    strength = float(settings.get("strength", 1.0))
    strength = max(0.0, min(1.0, strength))

    has_alpha = image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info)
    alpha = image.convert("RGBA").getchannel("A") if has_alpha else None
    src_rgb = image.convert("RGB")

    # Compute Rec.709 perceptual luminance
    r_ch, g_ch, b_ch = src_rgb.split()
    lum = Image.merge("RGB", (r_ch, g_ch, b_ch)).convert("L")

    lut_r, lut_g, lut_b = _build_lut(shadow, midtone, highlight, mid_pos, contrast)
    out_rgb = in_image_colors(Image.merge("RGB", (lum.point(lut_r), lum.point(lut_g), lum.point(lut_b))))

    if strength < 1.0:
        out_rgb = Image.blend(src_rgb, out_rgb, strength)

    if alpha is not None:
        out_rgba = out_rgb.convert("RGBA")
        out_rgba.putalpha(alpha)
        return out_rgba
    return out_rgb
