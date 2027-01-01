"""Cinematic split toning: independent shadow and highlight tinting for Pillow."""
import re

from PIL import Image

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

PRESETS = {
    "teal-orange": ("#164e63", "#f59e0b"),
    "warm-cool": ("#1e3a8a", "#fcd34d"),
    "golden-hour": ("#3b1f2b", "#ffb703"),
    "moonlight": ("#0f172a", "#93c5fd"),
    "vintage-fade": ("#2d4a3e", "#f4d58d"),
    "noir-cyan": ("#0d2b38", "#d9f0ff"),
}


def _parse_hex(value, label):
    text = str(value or "").strip()
    match = _HEX_RE.match(text)
    if not match:
        raise ValueError(f"invalid {label} hex colour: {value!r}")
    raw = match.group(1)
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    return int(raw[0:2], 16) / 255.0, int(raw[2:4], 16) / 255.0, int(raw[4:6], 16) / 255.0


def _soft_light_channel(base, blend):
    """W3C Pegtop soft-light blend keeps smooth gradients and never clips midtones harshly."""
    return (1.0 - 2.0 * blend) * base * base + 2.0 * blend * base


def _smoothstep(x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


def _tone_weights(lum, balance):
    """Return smooth (shadow_weight, highlight_weight) in [0, 1] around a balanced pivot."""
    # balance in [-1, 1] shifts pivot between 0.2 and 0.8.
    pivot = 0.5 + 0.3 * balance
    shadow_w = _smoothstep((pivot - lum) / max(pivot, 1e-6)) if lum < pivot else 0.0
    highlight_w = _smoothstep((lum - pivot) / max(1.0 - pivot, 1e-6)) if lum > pivot else 0.0
    return shadow_w, highlight_w


def _luma(r, g, b):
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _restore_luminance(r, g, b, target_luma):
    """Adjust tinted RGB back toward original Rec.709 luminance while staying inside [0, 1]."""
    cur = _luma(r, g, b)
    delta = target_luma - cur
    r += delta
    g += delta
    b += delta
    lo = min(r, g, b)
    hi = max(r, g, b)
    if lo < 0.0 and (target_luma - lo) > 1e-6:
        scale = target_luma / (target_luma - lo)
        r = target_luma + (r - target_luma) * scale
        g = target_luma + (g - target_luma) * scale
        b = target_luma + (b - target_luma) * scale
    if hi > 1.0 and (hi - target_luma) > 1e-6:
        scale = (1.0 - target_luma) / (hi - target_luma)
        r = target_luma + (r - target_luma) * scale
        g = target_luma + (g - target_luma) * scale
        b = target_luma + (b - target_luma) * scale
    return r, g, b


def _clamp_u8(v):
    iv = int(round(v * 255.0))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def apply_split_tone(image, settings):
    preset = str(settings.get("preset", "teal-orange")).strip().lower()
    if preset != "custom":
        if preset not in PRESETS:
            raise ValueError(f"unknown split-tone preset: {preset!r}")
        sh_hex, hi_hex = PRESETS[preset]
    else:
        sh_hex = settings.get("shadow_color", "#1b4d6e")
        hi_hex = settings.get("highlight_color", "#f4a261")

    sh_r, sh_g, sh_b = _parse_hex(sh_hex, "shadow_color")
    hi_r, hi_g, hi_b = _parse_hex(hi_hex, "highlight_color")

    sh_str = max(0.0, min(1.0, float(settings.get("shadow_strength", 0.45))))
    hi_str = max(0.0, min(1.0, float(settings.get("highlight_strength", 0.45))))
    balance = max(-1.0, min(1.0, float(settings.get("balance", 0.0))))
    preserve_luma = bool(settings.get("preserve_luminance", True))

    has_alpha = image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info)
    alpha = image.convert("RGBA").getchannel("A") if has_alpha else None
    src_rgb = image.convert("RGB")

    if sh_str == 0.0 and hi_str == 0.0:
        if alpha is not None:
            out = src_rgb.convert("RGBA")
            out.putalpha(alpha)
            return out
        return src_rgb.copy()

    # Precompute shadow/highlight weights per 8-bit luma bucket (0..255) for speed.
    weight_lut = [_tone_weights(i / 255.0, balance) for i in range(256)]
    src_bytes = src_rgb.tobytes()
    alpha_bytes = alpha.tobytes() if alpha is not None else None
    out_bytes = bytearray(len(src_bytes))

    for idx in range(src_rgb.width * src_rgb.height):
        off = idx * 3
        if alpha_bytes is not None and alpha_bytes[idx] == 0:
            # Leave fully transparent pixels zeroed so hidden RGB never matters.
            continue
        r = src_bytes[off] / 255.0
        g = src_bytes[off + 1] / 255.0
        b = src_bytes[off + 2] / 255.0

        orig_luma = _luma(r, g, b)
        luma_idx = int(orig_luma * 255.0 + 0.5)
        if luma_idx > 255:
            luma_idx = 255
        sw, hw = weight_lut[luma_idx]
        sw *= sh_str
        hw *= hi_str

        tr, tg, tb = r, g, b
        if sw > 0.0:
            tr = tr + (_soft_light_channel(tr, sh_r) - tr) * sw
            tg = tg + (_soft_light_channel(tg, sh_g) - tg) * sw
            tb = tb + (_soft_light_channel(tb, sh_b) - tb) * sw
        if hw > 0.0:
            tr = tr + (_soft_light_channel(tr, hi_r) - tr) * hw
            tg = tg + (_soft_light_channel(tg, hi_g) - tg) * hw
            tb = tb + (_soft_light_channel(tb, hi_b) - tb) * hw

        if preserve_luma:
            tr, tg, tb = _restore_luminance(tr, tg, tb, orig_luma)

        out_bytes[off] = _clamp_u8(tr)
        out_bytes[off + 1] = _clamp_u8(tg)
        out_bytes[off + 2] = _clamp_u8(tb)

    out_rgb = Image.frombytes("RGB", src_rgb.size, bytes(out_bytes))
    if alpha is not None:
        out_rgba = out_rgb.convert("RGBA")
        out_rgba.putalpha(alpha)
        return out_rgba
    return out_rgb
