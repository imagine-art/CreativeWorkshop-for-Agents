"""Warhol-style pop art: subject/background separation, bold flat per-panel palettes, optional ink outlines."""
import numpy as np
from scipy import ndimage
from skimage import color, filters, morphology, transform

# Each panel is a dict with RGB 0..255 tuples:
#   bg: flat background colour
#   tones: 4-step subject ink ramp from darkest shadow to brightest highlight
#   ink: dark outline ink colour
# Every palette provides 9 visibly distinct panels (used as 1, 4, or 9 for 1x1, 2x2, 3x3).
PALETTES = {
    "warhol": [
        # 1. Classic Marilyn: hot pink bg, electric yellow & cyan subject
        {"bg": (255, 42, 133), "tones": ((22, 16, 48), (0, 175, 239), (255, 230, 0), (255, 252, 210)), "ink": (18, 12, 36)},
        # 2. Turquoise bg, vermilion & lemon subject
        {"bg": (0, 200, 190), "tones": ((32, 14, 42), (235, 48, 36), (255, 198, 20), (255, 248, 220)), "ink": (24, 10, 32)},
        # 3. Sunshine yellow bg, cobalt & magenta subject
        {"bg": (255, 218, 10), "tones": ((20, 18, 62), (26, 86, 219), (242, 46, 138), (255, 240, 248)), "ink": (16, 14, 48)},
        # 4. Tangerine orange bg, deep violet & lime subject
        {"bg": (255, 106, 20), "tones": ((34, 12, 58), (124, 42, 214), (168, 238, 36), (245, 255, 212)), "ink": (24, 8, 42)},
        # 5. Electric blue bg, coral red & mint subject
        {"bg": (24, 98, 240), "tones": ((24, 12, 36), (240, 56, 78), (110, 242, 188), (244, 255, 246)), "ink": (16, 8, 28)},
        # 6. Acid lime bg, royal purple & hot orange subject
        {"bg": (158, 234, 28), "tones": ((28, 12, 48), (108, 28, 184), (255, 118, 32), (255, 246, 218)), "ink": (20, 8, 38)},
        # 7. Crimson red bg, teal & butter yellow subject
        {"bg": (226, 32, 52), "tones": ((18, 18, 34), (0, 158, 178), (255, 226, 82), (255, 252, 232)), "ink": (14, 14, 26)},
        # 8. Vivid violet bg, chartreuse & bubblegum pink subject
        {"bg": (132, 38, 218), "tones": ((22, 14, 38), (255, 88, 168), (218, 245, 42), (252, 255, 224)), "ink": (18, 10, 30)},
        # 9. Sky cyan bg, scarlet & warm gold subject
        {"bg": (44, 182, 252), "tones": ((30, 14, 30), (216, 34, 62), (255, 186, 38), (255, 248, 226)), "ink": (22, 10, 24)},
    ],
    "neon": [
        {"bg": (14, 12, 34), "tones": ((46, 0, 96), (255, 0, 153), (0, 245, 255), (235, 255, 255)), "ink": (8, 6, 22)},
        {"bg": (255, 0, 144), "tones": ((18, 6, 38), (110, 0, 255), (176, 255, 0), (246, 255, 210)), "ink": (12, 4, 28)},
        {"bg": (0, 238, 255), "tones": ((20, 8, 44), (255, 28, 124), (255, 234, 0), (255, 255, 224)), "ink": (14, 6, 32)},
        {"bg": (162, 255, 0), "tones": ((22, 8, 42), (186, 0, 255), (0, 210, 255), (238, 255, 255)), "ink": (14, 6, 30)},
        {"bg": (118, 0, 255), "tones": ((16, 8, 32), (255, 68, 0), (58, 255, 162), (235, 255, 244)), "ink": (10, 4, 22)},
        {"bg": (255, 76, 0), "tones": ((20, 10, 40), (0, 118, 255), (222, 255, 36), (250, 255, 220)), "ink": (14, 6, 28)},
        {"bg": (0, 255, 156), "tones": ((26, 8, 44), (255, 0, 102), (255, 204, 0), (255, 250, 216)), "ink": (18, 4, 30)},
        {"bg": (255, 230, 0), "tones": ((24, 6, 48), (0, 96, 255), (255, 38, 186), (255, 234, 248)), "ink": (16, 4, 34)},
        {"bg": (18, 64, 255), "tones": ((18, 8, 32), (255, 0, 180), (144, 255, 48), (242, 255, 224)), "ink": (12, 4, 24)},
    ],
    "pastel": [
        {"bg": (255, 184, 206), "tones": ((58, 48, 86), (112, 188, 226), (255, 236, 156), (255, 252, 238)), "ink": (46, 38, 72)},
        {"bg": (168, 236, 214), "tones": ((64, 46, 78), (242, 132, 146), (255, 214, 158), (255, 248, 238)), "ink": (50, 36, 64)},
        {"bg": (204, 186, 250), "tones": ((52, 54, 88), (118, 210, 184), (255, 198, 172), (255, 248, 240)), "ink": (40, 42, 72)},
        {"bg": (255, 232, 158), "tones": ((68, 46, 82), (168, 138, 232), (255, 156, 180), (255, 244, 248)), "ink": (54, 36, 68)},
        {"bg": (176, 218, 255), "tones": ((66, 44, 72), (244, 148, 118), (248, 234, 152), (255, 252, 236)), "ink": (52, 34, 58)},
        {"bg": (255, 198, 168), "tones": ((46, 58, 84), (118, 178, 232), (178, 236, 196), (242, 255, 246)), "ink": (36, 46, 68)},
        {"bg": (212, 242, 172), "tones": ((72, 46, 84), (222, 126, 182), (168, 216, 252), (244, 250, 255)), "ink": (56, 36, 68)},
        {"bg": (248, 178, 236), "tones": ((48, 62, 78), (108, 196, 186), (255, 224, 148), (255, 250, 234)), "ink": (38, 48, 62)},
        {"bg": (186, 240, 246), "tones": ((76, 48, 66), (236, 136, 154), (218, 196, 252), (250, 246, 255)), "ink": (60, 38, 52)},
    ],
    "retro": [
        {"bg": (224, 168, 42), "tones": ((42, 28, 24), (28, 122, 128), (218, 78, 42), (248, 236, 206)), "ink": (32, 22, 18)},
        {"bg": (34, 132, 136), "tones": ((44, 26, 22), (210, 82, 46), (238, 188, 64), (250, 240, 214)), "ink": (34, 20, 16)},
        {"bg": (206, 74, 44), "tones": ((32, 34, 44), (58, 132, 118), (236, 192, 92), (250, 242, 218)), "ink": (24, 26, 34)},
        {"bg": (118, 142, 62), "tones": ((48, 26, 30), (196, 68, 56), (238, 184, 78), (248, 238, 212)), "ink": (36, 20, 24)},
        {"bg": (58, 86, 136), "tones": ((46, 26, 22), (218, 116, 48), (232, 198, 96), (250, 242, 216)), "ink": (34, 20, 18)},
        {"bg": (198, 118, 54), "tones": ((30, 38, 48), (44, 118, 142), (176, 196, 98), (246, 242, 218)), "ink": (22, 28, 36)},
        {"bg": (146, 56, 86), "tones": ((36, 28, 24), (62, 144, 132), (236, 184, 76), (250, 240, 216)), "ink": (26, 20, 18)},
        {"bg": (188, 172, 118), "tones": ((40, 26, 28), (168, 52, 58), (48, 128, 138), (244, 242, 228)), "ink": (30, 20, 22)},
        {"bg": (76, 128, 102), "tones": ((48, 26, 24), (214, 92, 54), (238, 196, 88), (250, 242, 218)), "ink": (36, 20, 18)},
    ],
    "monochrome": [
        # Each panel has a distinct single-hue ink family so 2x2 and 3x3 panels stay visibly distinct
        {"bg": (236, 236, 236), "tones": ((18, 18, 18), (78, 78, 78), (156, 156, 156), (248, 248, 248)), "ink": (12, 12, 12)},
        {"bg": (244, 216, 224), "tones": ((56, 10, 26), (146, 26, 62), (222, 92, 128), (254, 238, 244)), "ink": (40, 6, 18)},
        {"bg": (212, 232, 248), "tones": ((10, 32, 68), (24, 92, 168), (94, 168, 230), (236, 248, 255)), "ink": (6, 22, 48)},
        {"bg": (248, 236, 196), "tones": ((58, 38, 6), (152, 104, 16), (224, 174, 52), (255, 248, 224)), "ink": (42, 26, 4)},
        {"bg": (210, 242, 222), "tones": ((10, 52, 32), (24, 128, 78), (92, 196, 138), (236, 252, 242)), "ink": (6, 38, 22)},
        {"bg": (230, 216, 248), "tones": ((40, 14, 68), (104, 42, 168), (168, 112, 228), (246, 238, 255)), "ink": (28, 8, 50)},
        {"bg": (248, 222, 206), "tones": ((64, 24, 8), (166, 68, 22), (232, 136, 78), (255, 242, 232)), "ink": (46, 16, 4)},
        {"bg": (208, 242, 244), "tones": ((8, 52, 58), (20, 128, 140), (88, 196, 206), (236, 252, 254)), "ink": (4, 38, 42)},
        {"bg": (238, 224, 212), "tones": ((48, 30, 18), (118, 78, 52), (186, 144, 112), (250, 242, 234)), "ink": (34, 20, 12)},
    ],
}

GRID_DIMS = {"1x1": (1, 1), "2x2": (2, 2), "3x3": (3, 3)}
MAX_CANVAS_SIDE = 4800


def _luma(rgb):
    """ITU-R BT.709 perceptual luminance in [0, 1]."""
    return np.clip(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2], 0.0, 1.0)


def _kmeans_3d(points, k=3, iters=12):
    """Deterministic lightweight k-means for Lab border colours."""
    n = len(points)
    if n == 0:
        return np.zeros((1, 3), dtype=np.float64)
    k = min(k, n)
    # Deterministic spread initialization along L* channel
    order = np.argsort(points[:, 0])
    idx = np.linspace(0, n - 1, k).round().astype(int)
    centers = points[order[idx]].copy()
    for _ in range(iters):
        dists = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for c in range(k):
            mask = labels == c
            if mask.any():
                new_centers[c] = points[mask].mean(axis=0)
        if np.allclose(new_centers, centers, atol=1e-3):
            break
        centers = new_centers
    return centers


def _segment_subject(rgb, alpha):
    """Return (soft_subject_mask in [0, 1], warnings_list).

    Uses alpha directly for transparent cutouts, preserves uniform translucency by segmenting RGB,
    and otherwise separates subject from background using border-seeded CIELAB distance,
    border-connected flood suppression, spatial center prior, and hole filling.
    """
    h, w = rgb.shape[:2]
    notes = []

    if alpha is not None:
        if float(alpha.max()) <= 1e-4:
            notes.append("Input image is completely transparent; panels show flat background colours.")
            return np.zeros((h, w), dtype=np.float64), notes
        transparent_share = float((alpha < 0.05).mean())
        opaque_share = float((alpha >= 0.05).mean())
        if transparent_share >= 0.02 and opaque_share >= 0.01:
            # Cutout image: alpha directly defines the subject silhouette
            return np.clip(alpha.astype(np.float64), 0.0, 1.0), notes

    # Very small or 1-pixel thin images: luma-based split so morphology never collapses
    if min(h, w) < 6:
        y = _luma(rgb)
        if float(y.max() - y.min()) < 1e-4:
            notes.append("Input image is nearly flat; showing subject tint over the whole frame.")
            return np.ones((h, w), dtype=np.float64), notes
        thr = float(np.median(y))
        return (y <= thr).astype(np.float64), notes

    # Downsample to <= 320px on longest side for fast, clean segmentation
    scale = min(1.0, 320.0 / max(h, w))
    sh = max(6, int(round(h * scale)))
    sw = max(6, int(round(w * scale)))
    small = transform.resize(rgb, (sh, sw), anti_aliasing=True, preserve_range=True) if scale < 1.0 else rgb

    lab = color.rgb2lab(np.clip(small, 0.0, 1.0))
    if float(lab.std()) < 0.35:
        notes.append("Input image has almost no colour or brightness variation; rendering uniform subject tones.")
        return np.ones((h, w), dtype=np.float64), notes

    # Sample top border and upper 65% of left/right borders (including top corners).
    # Excluding the bottom edge preserves portrait shoulders/torsos and foreground landscapes.
    bw = max(1, min(sh, sw) // 16)
    upper_h = max(bw + 1, int(round(sh * 0.65)))
    border_mask = np.zeros((sh, sw), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[:upper_h, :bw] = True
    border_mask[:upper_h, -bw:] = True
    border_pts = lab[border_mask]
    if len(border_pts) > 2000:
        step = len(border_pts) // 2000
        border_pts = border_pts[::step]

    centers = _kmeans_3d(border_pts, k=2)
    # Minimum Euclidean Delta-E from each pixel to the upper/side background clusters
    d2 = ((lab[:, :, None, :] - centers[None, None, :, :]) ** 2).sum(axis=3)
    dist_bg = np.sqrt(d2.min(axis=2))

    # Normalize distance robustly
    p95 = float(np.percentile(dist_bg, 95))
    norm_dist = np.clip(dist_bg / max(p95, 1e-4), 0.0, 1.0)

    # Gentle center-lower prior (favours subjects in center/lower-center without erasing off-center ones)
    yy, xx = np.ogrid[:sh, :sw]
    cy = (yy - (sh - 1) * 0.56) / max(sh / 2.0, 1.0)
    cx = (xx - (sw - 1) / 2.0) / max(sw / 2.0, 1.0)
    center_prior = np.exp(-0.5 * (cx * cx + cy * cy) / 0.95)

    score = 0.86 * norm_dist + 0.14 * center_prior

    # Otsu threshold on score
    if float(score.max() - score.min()) > 1e-4:
        thr = float(filters.threshold_otsu(score))
        fg = score >= thr
    else:
        fg = np.ones((sh, sw), dtype=bool)

    # Border-connected background propagation seeded from top and upper sides (plus any bottom pixels matching bg)
    bg_seed = np.zeros((sh, sw), dtype=bool)
    bg_seed[0, :] = True
    bg_seed[:upper_h, 0] = True
    bg_seed[:upper_h, -1] = True
    bg_seed[-1, :] = norm_dist[-1, :] < 0.18
    bg_candidate = (~fg) | (norm_dist < 0.20)
    connected_bg = ndimage.binary_propagation(bg_seed & bg_candidate, mask=bg_candidate)
    fg = ~connected_bg

    # Morphological cleanup: close small gaps, fill interior holes (eyes/highlights), remove tiny specks
    rad = max(1, min(sh, sw) // 90)
    selem = morphology.disk(rad)
    fg = ndimage.binary_closing(fg, structure=selem)
    fg = ndimage.binary_fill_holes(fg)
    min_area = max(8, int(sh * sw * 0.004))
    labeled, count = ndimage.label(fg)
    if count > 0:
        sizes = np.bincount(labeled.ravel())
        keep = sizes >= min_area
        keep[0] = False
        fg = keep[labeled]

    cov = float(fg.mean())
    if cov < 0.04 or cov > 0.96:
        # Fallback to luma Otsu when image has no clean border-vs-center contrast (e.g. half-and-half split)
        y_small = _luma(small)
        if float(y_small.max() - y_small.min()) > 1e-4:
            y_thr = float(filters.threshold_otsu(y_small))
            # Pick the darker or minority side as subject
            dark = y_small <= y_thr
            fg = dark if 0.05 <= float(dark.mean()) <= 0.95 else (y_small <= float(np.median(y_small)))
        else:
            fg = np.ones((sh, sw), dtype=bool)

    soft = ndimage.gaussian_filter(fg.astype(np.float64), sigma=max(0.8, min(sh, sw) / 180.0))
    soft = np.clip((soft - 0.15) / 0.70, 0.0, 1.0)
    if scale < 1.0:
        soft = transform.resize(soft, (h, w), order=1, anti_aliasing=False, preserve_range=True)
    return np.clip(soft, 0.0, 1.0), notes


def _outline_width(panel_h, panel_w, style):
    """Strictly distinct stroke widths for none < thin < medium < bold at every image size."""
    if style == "none":
        return 0
    s = min(panel_h, panel_w)
    w_thin = max(1, int(round(s / 240.0)))
    if style == "thin":
        return w_thin
    w_med = max(w_thin + 1, int(round(s / 130.0)))
    if style == "medium":
        return w_med
    return max(w_med + 2, int(round(s / 70.0)))


def _compute_outlines(rgb, subject_mask, stroke_px):
    """Compute crisp ink outlines: subject silhouette contour plus strong interior edges."""
    h, w = rgb.shape[:2]
    if stroke_px <= 0 or min(h, w) < 3:
        return np.zeros((h, w), dtype=np.float64)

    # 1. Subject silhouette boundary
    binary = subject_mask >= 0.5
    eroded = ndimage.binary_erosion(binary)
    dilated = ndimage.binary_dilation(binary)
    silhouette = dilated ^ eroded

    # 2. Major interior contours inside the subject using colour-aware gradient
    sigma = max(0.8, min(h, w) / 220.0)
    smooth_y = ndimage.gaussian_filter(_luma(rgb), sigma=sigma)
    grad_y = filters.sobel(smooth_y)
    # Also include chroma edges so isoluminant colour boundaries get ink lines
    r_g = ndimage.gaussian_filter(rgb[:, :, 0] - rgb[:, :, 1], sigma=sigma)
    b_y = ndimage.gaussian_filter(rgb[:, :, 2] - smooth_y, sigma=sigma)
    grad = np.hypot(grad_y, 0.55 * np.hypot(filters.sobel(r_g), filters.sobel(b_y)))

    interior_vals = grad[binary]
    if interior_vals.size > 0 and float(interior_vals.max()) > 0.04:
        thr = max(0.06, float(np.percentile(interior_vals, 86)))
        interior = (grad >= thr) & binary
        # Drop tiny isolated noise dots
        min_edge = max(3, int(round(min(h, w) / 80.0)))
        lbl, cnt = ndimage.label(interior)
        if cnt > 0:
            sz = np.bincount(lbl.ravel())
            keep = sz >= min_edge
            keep[0] = False
            interior = keep[lbl]
    else:
        interior = np.zeros((h, w), dtype=bool)

    edges = silhouette | interior
    if not edges.any():
        return np.zeros((h, w), dtype=np.float64)

    # Dilate to exact requested stroke width (2px uses 2x2 kernel so thin=1 and medium=2 always differ)
    if stroke_px == 2:
        edges = ndimage.binary_dilation(edges, structure=np.ones((2, 2), dtype=bool))
    elif stroke_px >= 3:
        radius = (stroke_px - 1) / 2.0
        r_int = int(np.ceil(radius))
        yy, xx = np.ogrid[-r_int:r_int + 1, -r_int:r_int + 1]
        disk = (xx * xx + yy * yy) <= (radius + 0.25) ** 2
        edges = ndimage.binary_dilation(edges, structure=disk)

    return ndimage.gaussian_filter(edges.astype(np.float64), sigma=0.45)


def _tone_ramp(four_tones, n_tones):
    """Sample n_tones (2..5) flat RGB colours in [0, 1] from a panel's 4-step ramp."""
    base = np.array(four_tones, dtype=np.float64) / 255.0
    if n_tones == 4:
        return base
    if n_tones == 2:
        return np.array([base[0], base[2]], dtype=np.float64)
    if n_tones == 3:
        return np.array([base[0], base[1], base[3]], dtype=np.float64)
    # n_tones == 5: interpolate an extra midtone between mid_dark and mid_light
    mid = 0.5 * (base[1] + base[2])
    return np.array([base[0], base[1], mid, base[2], base[3]], dtype=np.float64)


def _quantize_tones(rgb, subject_mask, n_tones):
    """Quantize subject luma into n_tones crisp flat bands (0..n_tones-1).

    Flat dark regions landing on a boundary stay at the darkest ink level (0),
    and smooth pre-filtering turns photographic noise into clean silkscreen planes.
    """
    h, w = rgb.shape[:2]
    sigma = max(0.5, min(h, w) / 260.0) if min(h, w) >= 8 else 0.0
    y = _luma(rgb)
    y_smooth = ndimage.gaussian_filter(y, sigma=sigma) if sigma > 0 else y

    subj = subject_mask >= 0.3
    vals = y_smooth[subj] if subj.any() else y_smooth.ravel()
    lo = float(np.percentile(vals, 2))
    hi = float(np.percentile(vals, 98))
    if hi - lo > 0.05:
        norm = np.clip((y_smooth - lo) / (hi - lo), 0.0, 1.0)
    else:
        # Nearly flat subject: keep true luma so dark regions stay dark and bright stay bright
        norm = np.clip(y_smooth, 0.0, 1.0)

    # Exact boundary rule: values at or below k/n_tones map to the darker band (never jumping up)
    idx = np.floor(np.nextafter(norm, -1.0) * n_tones).astype(np.int32)
    idx = np.clip(idx, 0, n_tones - 1)
    return idx, norm


def _resolve_gap_rgb(gap_color, palette_name):
    if gap_color == "black":
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)
    if gap_color == "white":
        return np.array([1.0, 1.0, 1.0], dtype=np.float64)
    # auto: dark gallery frame for neon, crisp off-white for pastel/retro/warhol/monochrome
    if palette_name == "neon":
        return np.array([10.0 / 255.0, 10.0 / 255.0, 18.0 / 255.0], dtype=np.float64)
    return np.array([250.0 / 255.0, 248.0 / 255.0, 244.0 / 255.0], dtype=np.float64)


def render(rgb, alpha, settings):
    """Turn an RGB [0, 1] image (with optional alpha [0, 1]) into Warhol-style pop art.

    Returns (out_rgb, out_alpha, props_dict, warnings_list).
    """
    grid = str(settings.get("grid", "2x2"))
    if grid not in GRID_DIMS:
        raise ValueError(f"Unsupported grid {grid!r}; choose 1x1, 2x2 or 3x3")
    palette_name = str(settings.get("palette", "warhol"))
    if palette_name not in PALETTES:
        raise ValueError(f"Unsupported palette {palette_name!r}")
    outlines_mode = str(settings.get("outlines", "medium"))
    if outlines_mode not in ("none", "thin", "medium", "bold"):
        raise ValueError(f"Unsupported outlines {outlines_mode!r}")
    n_tones = int(settings.get("tones", 4))
    if not (2 <= n_tones <= 5):
        raise ValueError("tones must be between 2 and 5")
    gap = int(settings.get("gap", 12))
    if not (0 <= gap <= 100):
        raise ValueError("gap must be between 0 and 100")
    gap_color = str(settings.get("gap_color", "white"))
    if gap_color not in ("white", "black", "auto"):
        raise ValueError(f"Unsupported gap_color {gap_color!r}")
    vibrance = float(settings.get("vibrance", 1.0))
    if not (0.0 <= vibrance <= 1.0):
        raise ValueError("vibrance must be between 0 and 1")

    rows, cols = GRID_DIMS[grid]
    h, w = rgb.shape[:2]

    # Determine panel size: preserve exact size for 1x1, cap huge multi-panel grids cleanly at MAX_CANVAS_SIDE
    panel_h, panel_w = h, w
    if rows > 1 or cols > 1:
        max_w = cols * w + (cols + 1) * gap
        max_h = rows * h + (rows + 1) * gap
        if max(max_w, max_h) > MAX_CANVAS_SIDE:
            avail = MAX_CANVAS_SIDE - (max(rows, cols) + 1) * gap
            scale = min(avail / float(cols * w), avail / float(rows * h))
            panel_w = max(1, int(round(w * scale)))
            panel_h = max(1, int(round(h * scale)))

    if (panel_h, panel_w) != (h, w):
        work_rgb = transform.resize(rgb, (panel_h, panel_w), anti_aliasing=True, preserve_range=True)
        work_alpha = None if alpha is None else transform.resize(alpha, (panel_h, panel_w), anti_aliasing=True, preserve_range=True)
    else:
        work_rgb = rgb
        work_alpha = alpha

    # Detect whether input is uniformly translucent artwork (preserve alpha) vs cutout (fill bg) vs opaque
    preserve_alpha = False
    if work_alpha is not None and float(work_alpha.max()) > 1e-4:
        transparent_share = float((work_alpha < 0.05).mean())
        translucent_share = float(((work_alpha >= 0.05) & (work_alpha < 0.99)).mean())
        if transparent_share < 0.02 and translucent_share > 0.01:
            preserve_alpha = True

    subject_mask, notes = _segment_subject(work_rgb, work_alpha)
    tone_idx, _ = _quantize_tones(work_rgb, subject_mask, n_tones)
    stroke_px = _outline_width(panel_h, panel_w, outlines_mode)
    edge_mask = _compute_outlines(work_rgb, subject_mask, stroke_px)

    # Neutral luma-based posterized reference used when vibrance < 1.0 (guarantees R == G == B and BT.709 luma at 0)
    raw_y = _luma(work_rgb)
    # Quantize raw luma into n_tones neutral grey levels so blue (luma 0.072) and white (luma 1.0) stay far apart
    grey_levels = np.linspace(0.08, 0.96, n_tones)
    grey_idx = np.clip(np.floor(np.nextafter(raw_y, -1.0) * n_tones).astype(np.int32), 0, n_tones - 1)
    grey_val = grey_levels[grey_idx]
    if stroke_px > 0:
        grey_val = grey_val * (1.0 - edge_mask) + 0.04 * edge_mask
    neutral_panel = np.repeat(grey_val[:, :, None], 3, axis=2)

    palette = PALETTES[palette_name]
    total_h = rows * panel_h + ((rows + 1) * gap if gap > 0 else 0)
    total_w = cols * panel_w + ((cols + 1) * gap if gap > 0 else 0)

    border_rgb = _resolve_gap_rgb(gap_color, palette_name)
    if vibrance < 1.0:
        border_luma = float(0.2126 * border_rgb[0] + 0.7152 * border_rgb[1] + 0.0722 * border_rgb[2])
        border_rgb = border_rgb * vibrance + np.array([border_luma, border_luma, border_luma]) * (1.0 - vibrance)

    canvas = np.empty((total_h, total_w, 3), dtype=np.float64)
    canvas[:, :] = border_rgb
    out_alpha = np.ones((total_h, total_w), dtype=np.float64) if preserve_alpha else None

    mask3 = subject_mask[:, :, None]
    edge3 = edge_mask[:, :, None]

    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            spec = palette[idx % len(palette)]
            bg_col = np.array(spec["bg"], dtype=np.float64) / 255.0
            ramp = _tone_ramp(spec["tones"], n_tones)
            ink_col = np.array(spec["ink"], dtype=np.float64) / 255.0

            subj_rgb = ramp[tone_idx]
            panel = bg_col * (1.0 - mask3) + subj_rgb * mask3
            if stroke_px > 0:
                panel = panel * (1.0 - edge3) + ink_col * edge3

            if vibrance < 1.0:
                panel = neutral_panel * (1.0 - vibrance) + panel * vibrance

            y0 = (gap if gap > 0 else 0) + r * (panel_h + gap)
            x0 = (gap if gap > 0 else 0) + c * (panel_w + gap)
            canvas[y0:y0 + panel_h, x0:x0 + panel_w] = np.clip(panel, 0.0, 1.0)
            if preserve_alpha:
                out_alpha[y0:y0 + panel_h, x0:x0 + panel_w] = np.clip(work_alpha, 0.0, 1.0)

    props = {
        "grid": grid,
        "panels": rows * cols,
        "panel_width": int(panel_w),
        "panel_height": int(panel_h),
        "palette": palette_name,
        "tones": int(n_tones),
        "outline_width": int(stroke_px),
        "gap": int(gap),
        "subject_coverage": round(float(subject_mask.mean()), 4),
        "color_space": "sRGB",
    }
    return canvas, out_alpha, props, notes
