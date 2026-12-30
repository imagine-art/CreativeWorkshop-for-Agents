"""Pencil sketch: turns a photo into a realistic graphite, charcoal or coloured pencil drawing.

Combines multi-scale colour-dodge contours (including colour-boundary edges so iso-luminant shapes keep
their form), directional pencil hatching and cross-hatching in midtones and shadows, and cold-press
sketchbook paper tooth that breaks up light strokes while letting heavy strokes fill the grain.
"""
import math

import numpy as np
from scipy import ndimage
from skimage import color

STYLES = ("graphite", "charcoal", "colored")
PAPERS = ("none", "smooth", "textured", "warm")

# Per-style drawing parameters:
# (fine_sigma, broad_sigma, stroke_gain, max_darkness, soft_weight, hatch_weight, shadow_gamma)
STYLE_PARAMS = {
    "graphite": (2.2, 9.0, 1.35, 0.87, 0.40, 0.60, 1.35),
    "charcoal": (3.4, 13.5, 1.65, 0.96, 0.52, 0.48, 1.12),
    "colored":  (2.2, 9.0, 1.25, 0.82, 0.42, 0.58, 1.38),
}

# Per-paper parameters: (bg_variation, tooth_strength, tint_rgb_or_none)
PAPER_PARAMS = {
    "none":     (0.000, 0.00, None),
    "smooth":   (0.018, 0.14, None),
    "textured": (0.040, 0.34, None),
    "warm":     (0.040, 0.34, (0.976, 0.953, 0.902)),
}

TILE = 512
_TILE_CACHE = {}


def _choice(settings, name, options, default):
    raw = settings.get(name, default)
    if not isinstance(raw, str):
        raise ValueError(f"{name} must be one of {', '.join(options)}, not {raw!r}")
    value = raw.strip().lower()
    if value not in options:
        raise ValueError(f"{name} must be one of {', '.join(options)}, not {raw!r}")
    return value


def _number(settings, name, low, high, default):
    raw = settings.get(name, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} must be a number between {low} and {high}, not {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val < low or val > high:
        raise ValueError(f"{name} must be between {low} and {high}, not {raw!r}")
    return val


def _periodic_hatch_tile(angle_deg, seed, stroke_len=28.0, stroke_width=1.4):
    """A 512x512 seamless tile of parallel hand-drawn pencil strokes at angle_deg, in [0, 1]."""
    key = ("hatch", angle_deg, seed, stroke_len, stroke_width)
    if key in _TILE_CACHE:
        return _TILE_CACHE[key]
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((TILE, TILE)).astype(np.float32)
    fy = np.fft.fftfreq(TILE).astype(np.float32)[:, None]
    fx = np.fft.fftfreq(TILE).astype(np.float32)[None, :]
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Frequency coordinates parallel (u) and perpendicular (v) to stroke direction.
    u = fx * ca + fy * sa
    v = -fx * sa + fy * ca
    # Anisotropic band-pass: narrow in u (long strokes), band-limited in v (pencil lead spacing).
    env_u = np.exp(-2.0 * (math.pi * stroke_len * u) ** 2)
    env_v = np.exp(-2.0 * (math.pi * stroke_width * v) ** 2) * (1.0 - np.exp(-2.0 * (math.pi * 6.0 * v) ** 2))
    field = np.fft.ifft2(np.fft.fft2(noise) * (env_u * env_v)).real.astype(np.float32)
    lo, hi = np.percentile(field, (3, 97))
    tile = np.clip((field - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    _TILE_CACHE[key] = tile
    return tile


def _periodic_paper_tile(seed=13372026):
    """A 512x512 seamless cold-press sketchbook paper tooth tile in [0, 1] (1 = raised peak)."""
    key = ("paper", seed)
    if key in _TILE_CACHE:
        return _TILE_CACHE[key]
    rng = np.random.default_rng(seed)
    fine = rng.standard_normal((TILE, TILE)).astype(np.float32)
    coarse = rng.standard_normal((TILE, TILE)).astype(np.float32)
    fine_s = ndimage.gaussian_filter(fine, sigma=0.9, mode="wrap")
    coarse_s = ndimage.gaussian_filter(coarse, sigma=3.2, mode="wrap")
    # Subtle laid-paper horizontal fibre bias.
    fibre = ndimage.gaussian_filter(fine, sigma=(0.8, 4.5), mode="wrap")
    combined = 0.50 * fine_s + 0.35 * coarse_s + 0.15 * fibre
    lo, hi = np.percentile(combined, (2, 98))
    tile = np.clip((combined - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    _TILE_CACHE[key] = tile
    return tile


def _sample_tile(tile, height, width, scale):
    """Sample a seamless periodic tile onto (height, width) with resolution-aware stride."""
    # Keep stroke/grain physical size proportional to image size for large photos,
    # while staying crisp (stride <= 1) on smaller images.
    step = 1.0 / max(1.0, scale ** 0.65)
    ys = (np.arange(height, dtype=np.float32) * step) % TILE
    xs = (np.arange(width, dtype=np.float32) * step) % TILE
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = (y0 + 1) % TILE
    x1 = (x0 + 1) % TILE
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = tile[y0[:, None], x0[None, :]] * (1.0 - wx) + tile[y0[:, None], x1[None, :]] * wx
    bot = tile[y1[:, None], x0[None, :]] * (1.0 - wx) + tile[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _over_paper(rgb, alpha):
    if alpha is None:
        return rgb
    a = alpha[..., None]
    return rgb * a + (1.0 - a)


def _chroma_and_alpha_edges(rgb, alpha, sigma):
    """Soft edge strength from colour differences (iso-luminant shapes) and cutout boundaries."""
    c1 = rgb[..., 0] - rgb[..., 1]
    c2 = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    edges = np.zeros(rgb.shape[:2], dtype=np.float32)
    for chan, weight in ((c1, 0.55), (c2, 0.55)):
        if float(np.ptp(chan)) > 1e-4:
            sm = ndimage.gaussian_filter(chan, sigma=sigma, mode="nearest")
            gx = ndimage.sobel(sm, axis=1, mode="nearest")
            gy = ndimage.sobel(sm, axis=0, mode="nearest")
            edges = np.maximum(edges, np.hypot(gx, gy) * weight)
    if alpha is not None and float(np.ptp(alpha)) > 1e-4:
        sm = ndimage.gaussian_filter(alpha.astype(np.float32), sigma=max(0.8, sigma * 0.8), mode="nearest")
        gx = ndimage.sobel(sm, axis=1, mode="nearest")
        gy = ndimage.sobel(sm, axis=0, mode="nearest")
        edges = np.maximum(edges, np.hypot(gx, gy) * 1.1)
    return np.clip(edges, 0.0, 1.0)


def draw(rgb, alpha, settings):
    """Render a pencil sketch as an 8-bit numpy array (L or RGB), plus warnings and props."""
    style = _choice(settings, "style", STYLES, "graphite")
    stroke = _number(settings, "stroke", 0.0, 1.0, 0.55)
    shading = _number(settings, "shading", 0.0, 1.0, 0.55)
    paper = _choice(settings, "paper", PAPERS, "textured")
    color_strength = _number(settings, "color_strength", 0.0, 1.0, 0.65)

    height, width = rgb.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("picture has zero size")
    if alpha is not None and not (alpha > 0.02).any():
        raise ValueError("nothing to draw: the picture is fully transparent")

    rgb_f = np.clip(_over_paper(rgb.astype(np.float32, copy=False), alpha), 0.0, 1.0)
    lum = (0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]).astype(np.float32)

    has_alpha_edge = alpha is not None and float(np.ptp(alpha)) > 0.02
    is_flat = float(np.ptp(rgb_f)) < 1e-4 and not has_alpha_edge

    # Gentle contrast stretch so dim or hazy photos still produce crisp graphite range.
    p_lo, p_hi = np.percentile(lum, (1, 99))
    if p_hi - p_lo > 0.04:
        stretched = np.clip((lum - p_lo) / (p_hi - p_lo), 0.0, 1.0)
        lum_work = (0.60 * stretched + 0.40 * lum).astype(np.float32)
    else:
        lum_work = lum

    scale = max(0.5, max(height, width) / 1000.0)
    fine_s, broad_s, stroke_gain, max_dark, soft_w, hatch_w, shadow_gamma = STYLE_PARAMS[style]

    # 1. Multi-scale colour-dodge contour layer.
    contour_ink = np.zeros((height, width), dtype=np.float32)
    if stroke > 0.0:
        inv = 1.0 - lum_work
        s_fine = max(0.8, fine_s * scale)
        s_broad = max(1.8, broad_s * scale)
        blur_fine = ndimage.gaussian_filter(inv, sigma=s_fine, mode="nearest")
        blur_broad = ndimage.gaussian_filter(inv, sigma=s_broad, mode="nearest")
        dodge_fine = np.clip(lum_work / np.maximum(1.0 - blur_fine, 1e-4), 0.0, 1.0)
        dodge_broad = np.clip(lum_work / np.maximum(1.0 - blur_broad, 1e-4), 0.0, 1.0)
        dodge = 0.65 * dodge_fine + 0.35 * dodge_broad

        chroma_edge = _chroma_and_alpha_edges(rgb_f, alpha, sigma=max(0.8, 1.2 * scale))
        raw_contour = np.clip((1.0 - dodge) + 0.35 * chroma_edge, 0.0, 1.0)
        # Apply stroke strength with a gentle power curve so fine lines stay crisp without muddying highlights.
        contour_ink = np.clip((raw_contour ** 0.85) * stroke_gain * stroke, 0.0, 1.0)

    # 2. Tonal shading + directional pencil hatching and cross-hatching.
    shade_ink = np.zeros((height, width), dtype=np.float32)
    if shading > 0.0:
        lum_smooth = ndimage.gaussian_filter(lum_work, sigma=max(0.6, 1.1 * scale), mode="nearest")
        darkness = np.clip(1.0 - lum_smooth, 0.0, 1.0)
        soft_tone = darkness ** shadow_gamma

        hatch1 = _sample_tile(_periodic_hatch_tile(-42.0, seed=20261230), height, width, scale)
        hatch2 = _sample_tile(_periodic_hatch_tile(48.0, seed=20261231), height, width, scale)

        # Midtones get primary diagonal hatching; deeper shadows add cross-hatching.
        mid_mask = np.clip((darkness - 0.14) / 0.62, 0.0, 1.0)
        deep_mask = np.clip((darkness - 0.44) / 0.50, 0.0, 1.0)
        stroke_pattern = 0.68 * (mid_mask * (0.25 + 0.75 * hatch1)) + 0.32 * (deep_mask * (0.20 + 0.80 * hatch2))
        shade_ink = np.clip(shading * (soft_w * soft_tone + hatch_w * stroke_pattern), 0.0, 1.0)

    # 3. Combine graphite layers (physical overlapping deposition).
    ink = np.clip(1.0 - (1.0 - contour_ink) * (1.0 - shade_ink), 0.0, 1.0)

    # 4. Paper surface & tooth interaction.
    bg_var, tooth_str, tint = PAPER_PARAMS[paper]
    if paper != "none":
        tooth = _sample_tile(_periodic_paper_tile(), height, width, scale)
        # Light-to-mid strokes catch on paper peaks; heavy pressure fills the valleys.
        ink_on_paper = ink * (1.0 - tooth_str * (1.0 - ink * 0.75) * (1.0 - tooth))
        paper_base = 1.0 - bg_var * (1.0 - tooth)
    else:
        ink_on_paper = ink
        paper_base = np.ones((height, width), dtype=np.float32)

    tone = np.clip(paper_base - ink_on_paper * max_dark, 0.0, 1.0)

    # 5. Optional coloured pencil or warm paper tint -> RGB; otherwise grayscale L.
    if style == "colored":
        # Smooth the photo's colour slightly so pigment reads like pencil wax rather than sensor noise.
        rgb_soft = np.empty_like(rgb_f)
        c_sigma = max(0.7, 1.5 * scale)
        for ch in range(3):
            rgb_soft[..., ch] = ndimage.gaussian_filter(rgb_f[..., ch], sigma=c_sigma, mode="nearest")
        hsv = color.rgb2hsv(np.clip(rgb_soft, 0.0, 1.0))
        # Coloured-pencil pigment is slightly muted and shows strongest where pencil touches paper.
        pigment_mask = np.clip(0.18 + 0.82 * np.maximum(ink_on_paper, (1.0 - lum_work) * 0.55), 0.0, 1.0)
        hsv[..., 1] = np.clip(hsv[..., 1] * color_strength * 0.88 * pigment_mask, 0.0, 1.0)
        hsv[..., 2] = tone
        out_rgb = color.hsv2rgb(hsv).astype(np.float32)
        if tint is not None:
            tint_arr = np.array(tint, dtype=np.float32)[None, None, :]
            out_rgb = np.clip(out_rgb * tint_arr, 0.0, 1.0)
        image = np.round(out_rgb * 255.0).astype(np.uint8)
        mean_tone = float(tone.mean())
        dark_share = float((tone < 0.5).mean())
    elif tint is not None:
        tint_arr = np.array(tint, dtype=np.float32)[None, None, :]
        out_rgb = np.clip(tone[..., None] * tint_arr, 0.0, 1.0)
        image = np.round(out_rgb * 255.0).astype(np.uint8)
        mean_tone = float(tone.mean())
        dark_share = float((tone < 0.5).mean())
    else:
        image = np.round(tone * 255.0).astype(np.uint8)
        mean_tone = float(tone.mean())
        dark_share = float((tone < 0.5).mean())

    notes = []
    if is_flat:
        notes.append("the picture is a single flat colour with no edges or tonal variation to sketch")
    if max(height, width) < 128:
        notes.append(f"the photo is only {width} x {height} pixels, so pencil strokes are coarse; a larger photo gives finer detail")

    details = {
        "style": style,
        "paper": paper,
        "mean_tone": round(mean_tone, 4),
        "dark_share": round(dark_share, 4),
    }
    return image, notes, details
