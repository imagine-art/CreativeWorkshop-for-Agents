"""Perceptual dark-mode / light-mode palette derivation in OKLCH."""
import math
from coloraide import Color

NEUTRAL_CHROMA = 0.035


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


def _fit_srgb(oklch_color):
    fitted = oklch_color.convert("srgb").fit("srgb", method="oklch-chroma")
    # Judge the colour that is saved, after it was rounded to a hex code.
    return Color(fitted.to_string(hex=True))


def _surface_reference(direction, surface_lightness):
    if direction == "to-dark":
        l_surf = _clamp(surface_lightness, 0.08, 0.30)
    else:
        # Mirror default dark surface_lightness (0.16 -> 0.96) if caller left default
        l_surf = _clamp(1.0 - surface_lightness if surface_lightness < 0.5 else surface_lightness, 0.85, 0.99)
    return _fit_srgb(Color("oklch", [l_surf, 0.0, 0.0]))


def _tune_contrast(l_init, c_val, h_val, alpha, surface, min_contrast, direction):
    """Adjust OKLCH lightness so the sRGB-fitted colour reaches min_contrast against surface."""
    def make(lightness):
        cand = Color("oklch", [_clamp(lightness, 0.0, 1.0), c_val, h_val], alpha)
        return _fit_srgb(cand)

    current = make(l_init)
    if current.contrast(surface, method="wcag21") >= min_contrast:
        return current

    # Search toward lighter (in dark mode) or darker (in light mode)
    go_lighter = direction == "to-dark"
    lo = l_init if go_lighter else 0.02
    hi = 0.98 if go_lighter else l_init
    best = make(hi if go_lighter else lo)
    if best.contrast(surface, method="wcag21") < min_contrast:
        return best

    for _ in range(18):
        mid = (lo + hi) / 2.0
        cand = make(mid)
        ratio = cand.contrast(surface, method="wcag21")
        if ratio >= min_contrast:
            best = cand
            if go_lighter:
                hi = mid
            else:
                lo = mid
        else:
            if go_lighter:
                lo = mid
            else:
                hi = mid
    return best


def convert_palette(
    entries,
    *,
    direction="to-dark",
    surface_lightness=0.16,
    min_contrast=4.5,
    desaturate=0.15,
    preserve_names=True,
):
    """Convert [(Color, meta_dict|None), ...] to dark or light mode swatches."""
    if direction not in ("to-dark", "to-light"):
        raise ValueError(f"direction must be 'to-dark' or 'to-light', got {direction!r}")
    if not (0.05 <= surface_lightness <= 0.99):
        raise ValueError("surface_lightness must be between 0.05 and 0.99")
    if not (1.0 <= min_contrast <= 21.0):
        raise ValueError("min_contrast must be between 1.0 and 21.0")
    if not (0.0 <= desaturate <= 0.6):
        raise ValueError("desaturate must be between 0.0 and 0.6")

    surface = _surface_reference(direction, surface_lightness)
    l_surf = surface.convert("oklch")["lightness"]
    swatches = []

    for color, meta in entries:
        ok = color.convert("oklch")
        l_in = float(ok["lightness"])
        c_in = float(ok["chroma"])
        h_in = float(ok["hue"]) if not math.isnan(ok["hue"]) else 0.0
        alpha = float(color["alpha"])
        src_hex = color.convert("srgb").fit("srgb").to_string(hex=True)

        is_neutral = c_in < NEUTRAL_CHROMA or (direction == 'to-dark' and l_in >= 0.88 and c_in < 0.06) or (direction == 'to-light' and l_in <= 0.25 and c_in < 0.06)
        if is_neutral:
            if direction == "to-dark":
                if l_in >= 0.85:
                    role = "surface"
                    # Map [0.85, 1.0] -> [l_surf + 0.08, l_surf]
                    t = (l_in - 0.85) / 0.15
                    l_out = _clamp(l_surf + (1.0 - t) * 0.08, 0.08, 0.32)
                    out_color = _fit_srgb(Color("oklch", [l_out, c_in * 0.8, h_in], alpha))
                else:
                    role = "neutral"
                    l_out = _clamp(1.0 - l_in * 0.9 + 0.04, 0.35, 0.96)
                    out_color = _tune_contrast(l_out, c_in * 0.8, h_in, alpha, surface, min_contrast, direction)
            else:
                if l_in <= 0.25:
                    role = "surface"
                    t = l_in / 0.25
                    l_out = _clamp(l_surf - t * 0.08, 0.82, 0.99)
                    out_color = _fit_srgb(Color("oklch", [l_out, c_in * 0.8, h_in], alpha))
                else:
                    role = "neutral"
                    l_out = _clamp(1.0 - l_in * 0.95, 0.12, 0.65)
                    out_color = _tune_contrast(l_out, c_in * 0.8, h_in, alpha, surface, min_contrast, direction)
        else:
            role = "accent"
            if direction == "to-dark":
                c_out = c_in * (1.0 - desaturate)
                # Lift dark accents for dark surfaces, gently hold already bright accents
                l_out = _clamp(0.58 + (0.75 - l_in) * 0.35, 0.56, 0.86)
            else:
                c_out = min(0.32, c_in * (1.0 + desaturate * 0.5))
                l_out = _clamp(0.48 - (l_in - 0.50) * 0.35, 0.28, 0.58)
            out_color = _tune_contrast(l_out, c_out, h_in, alpha, surface, min_contrast, direction)

        rgb = [int(round(_clamp(ch, 0.0, 1.0) * 255)) for ch in out_color.coords()]
        hex_code = out_color.to_string(hex=True)
        ratio = round(float(out_color.contrast(surface, method="wcag21")), 2)
        swatch = {
            "hex": hex_code,
            "rgb": rgb,
            "role": role,
            "source_hex": src_hex,
            "contrast": ratio,
        }
        if alpha < 0.999:
            swatch["alpha"] = round(alpha, 4)
        if preserve_names and isinstance(meta, dict):
            if "name" in meta:
                swatch["name"] = meta["name"]
            if "share" in meta:
                swatch["share"] = meta["share"]
        swatches.append(swatch)

    return swatches, surface.to_string(hex=True)
