"""Alpha matte refinement and foreground colour decontamination for cutouts.

Turns a rough cutout or trimap into a detailed soft alpha matte aligned to fine
edges such as hair and fur, then recovers clean foreground colours along
semi-transparent borders so no background halo remains when composited onto a
new backdrop.

Algorithms:
  - Closed-form matting Laplacian (Levin, Lischinski & Weiss, TPAMI 2008)
  - Colour guided filter (He, Sun & Tang, TPAMI 2013)
  - Multi-level foreground estimation (Germer et al., 2020)
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import LinearOperator, cg, spsolve

_CHUNK_WINDOWS = 25000
_DIRECT_SOLVE_LIMIT = 20000
_COARSE_WARMSTART_THRESHOLD = 90000


def refine(rgb, mask, edge_width=10, method="balanced", defringe=0.85, tightness=0.0, feather=0.0, fixed_empty=None):
    """Refine a rough cutout mask against an RGB image.

    Parameters
    ----------
    rgb : ndarray (H, W, 3), float in [0, 1]
    mask : ndarray (H, W), float in [0, 1]
    edge_width : int in [1, 60]
    method : "balanced" | "detailed" | "fast"
    defringe : float in [0, 1]
    tightness : float in [-1, 1]
    feather : float in [0, 10]
    fixed_empty : optional bool ndarray (H, W) marking input pixels that are fully transparent
        (alpha == 0) in the source image and therefore hold no visible colour data.

    Returns
    -------
    out_rgb : ndarray (H, W, 3), float32 in [0, 1]
    out_alpha : ndarray (H, W), float32 in [0, 1]
    info : dict of plain summary properties
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    mask = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    h, w = mask.shape
    if fixed_empty is not None:
        fixed_empty = np.asarray(fixed_empty, dtype=bool)
        if fixed_empty.any():
            mask = np.where(fixed_empty, 0.0, mask)
        else:
            fixed_empty = None

    if float(mask.max()) <= 0.004:
        return rgb.copy(), np.zeros((h, w), dtype=np.float32), {
            "changed": False, "unknown_pixels": 0, "refined_ratio": 0.0,
        }
    if float(mask.min()) >= 0.996:
        return rgb.copy(), np.ones((h, w), dtype=np.float32), {
            "changed": False, "unknown_pixels": 0, "refined_ratio": 0.0,
        }

    if h < 3 or w < 3:
        alpha = _apply_post(mask.copy(), None, tightness, feather)
        out_rgb = _defringe(rgb, alpha, defringe) if defringe > 0 else rgb.copy()
        return out_rgb, alpha, {
            "changed": bool(np.any(np.abs(alpha - mask) > 1e-4)),
            "unknown_pixels": int(np.count_nonzero((mask > 0.02) & (mask < 0.98))),
            "refined_ratio": 0.0,
        }

    sure_fg, sure_bg, unknown = _build_trimap(mask, edge_width)
    if fixed_empty is not None:
        sure_bg = sure_bg | fixed_empty
        sure_fg = sure_fg & ~fixed_empty
        unknown = ~(sure_fg | sure_bg)
    unknown_count = int(np.count_nonzero(unknown))
    if unknown_count == 0:
        alpha = _apply_post(mask.copy(), None, tightness, feather)
        out_rgb = _defringe(rgb, alpha, defringe) if defringe > 0 else rgb.copy()
        return out_rgb, alpha, {
            "changed": bool(np.any(np.abs(alpha - mask) > 1e-4)),
            "unknown_pixels": 0,
            "refined_ratio": 0.0,
        }

    # Preserve non-zero / non-one boundary opacity when the input mask does not reach 0 or 1.
    known_alpha = np.where(
        sure_fg,
        np.where(mask >= 0.95, 1.0, mask),
        np.where(sure_bg, np.where(mask <= 0.05, 0.0, mask), mask),
    ).astype(np.float32)

    guided = _guided_matte(rgb, mask, sure_fg, sure_bg, unknown, known_alpha, edge_width)

    if method == "fast":
        alpha = guided
    else:
        eps = 1e-6 if method == "detailed" else 1e-5
        alpha = _solve_closed_form(rgb, sure_fg, sure_bg, unknown, guided, known_alpha, eps=eps)

    alpha = _apply_post(alpha, unknown, tightness, feather)
    out_rgb = _defringe(rgb, alpha, defringe) if defringe > 0 else rgb.copy()

    changed = bool(np.any(np.abs(alpha - mask) > 1.0 / 255.0) or np.any(np.abs(out_rgb - rgb) > 1.0 / 255.0))
    return out_rgb, alpha, {
        "changed": changed,
        "unknown_pixels": unknown_count,
        "refined_ratio": round(unknown_count / float(h * w), 4),
    }


def _build_trimap(mask, edge_width):
    """Build (sure_fg, sure_bg, unknown) boolean masks from a rough mask or trimap."""
    fg_core = mask >= 0.95
    bg_core = mask <= 0.05
    if not fg_core.any():
        fg_core = mask >= max(0.5, float(mask.max()) * 0.9)
    if not bg_core.any():
        bg_core = mask <= min(0.5, float(mask.min()) + 0.1)

    # Measure distance from the 0.5 boundary so an explicit grey trimap is not eroded twice.
    fg_half = mask >= 0.5
    if not fg_half.any():
        fg_half = fg_core
    elif fg_half.all():
        fg_half = ~bg_core

    d_fg = ndimage.distance_transform_edt(fg_half)
    d_bg = ndimage.distance_transform_edt(~fg_half)

    max_fg = float(d_fg[fg_core].max()) if fg_core.any() else 0.0
    max_bg = float(d_bg[bg_core].max()) if bg_core.any() else 0.0

    r_fg = min(float(edge_width), max(0.5, max_fg * 0.6)) if max_fg > 0 else 0.0
    r_bg = min(float(edge_width), max(0.5, max_bg * 0.6)) if max_bg > 0 else 0.0

    sure_fg = (d_fg > r_fg) & fg_core
    sure_bg = (d_bg > r_bg) & bg_core

    # Safeguard for thin subjects or narrow margins so known seeds never vanish.
    if not sure_fg.any() and fg_core.any():
        sure_fg = fg_core & (d_fg >= max_fg * 0.5)
    if not sure_bg.any() and bg_core.any():
        sure_bg = bg_core & (d_bg >= max_bg * 0.5)

    unknown = ~(sure_fg | sure_bg)
    return sure_fg, sure_bg, unknown


def _box(arr, radius):
    return ndimage.uniform_filter(arr, size=2 * radius + 1, mode="nearest")


def _guided_filter_rgb(guide, src, radius, eps):
    """3-channel RGB guided filter (He, Sun & Tang 2013) using exact 3x3 cofactor inversion."""
    r = guide[..., 0].astype(np.float64)
    g = guide[..., 1].astype(np.float64)
    b = guide[..., 2].astype(np.float64)
    p = src.astype(np.float64)

    mr, mg, mb, mp = _box(r, radius), _box(g, radius), _box(b, radius), _box(p, radius)

    vrr = _box(r * r, radius) - mr * mr + eps
    vrg = _box(r * g, radius) - mr * mg
    vrb = _box(r * b, radius) - mr * mb
    vgg = _box(g * g, radius) - mg * mg + eps
    vgb = _box(g * b, radius) - mg * mb
    vbb = _box(b * b, radius) - mb * mb + eps

    cr = _box(r * p, radius) - mr * mp
    cg_ = _box(g * p, radius) - mg * mp
    cb = _box(b * p, radius) - mb * mp

    # Cofactors of the symmetric 3x3 covariance matrix.
    c00 = vgg * vbb - vgb * vgb
    c01 = vgb * vrb - vrg * vbb
    c02 = vrg * vgb - vgg * vrb
    c11 = vrr * vbb - vrb * vrb
    c12 = vrg * vrb - vrr * vgb
    c22 = vrr * vgg - vrg * vrg

    det = vrr * c00 + vrg * c01 + vrb * c02
    inv_det = 1.0 / np.maximum(det, 1e-18)

    ar = (c00 * cr + c01 * cg_ + c02 * cb) * inv_det
    ag = (c01 * cr + c11 * cg_ + c12 * cb) * inv_det
    ab = (c02 * cr + c12 * cg_ + c22 * cb) * inv_det
    bias = mp - (ar * mr + ag * mg + ab * mb)

    out = _box(ar, radius) * r + _box(ag, radius) * g + _box(ab, radius) * b + _box(bias, radius)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _guided_matte(rgb, mask, sure_fg, sure_bg, unknown, known_alpha, edge_width):
    """Two-pass RGB guided filter matte inside the unknown band."""
    known_mask = sure_fg | sure_bg
    seed = np.where(known_mask, known_alpha, mask).astype(np.float32)
    wide = max(2, min(int(edge_width), 20))
    pass1 = _guided_filter_rgb(rgb, seed, radius=wide, eps=1e-4)
    tight = max(1, wide // 2)
    pass2 = _guided_filter_rgb(rgb, np.where(known_mask, known_alpha, pass1), radius=tight, eps=5e-5)
    alpha = np.where(known_mask, known_alpha, pass2).astype(np.float32)
    return alpha


def _solve_closed_form(rgb, sure_fg, sure_bg, unknown, init_alpha, known_alpha, eps=1e-5):
    """Solve Levin et al. closed-form matting Laplacian on the unknown band only."""
    h, w = unknown.shape
    u_count = int(np.count_nonzero(unknown))

    # For very large unknown bands (for example 4K photos with wide bands), warm-start
    # from a half-resolution closed-form solve so full-res CG converges quickly.
    x0 = init_alpha[unknown].astype(np.float64)
    if u_count > _COARSE_WARMSTART_THRESHOLD and min(h, w) >= 64:
        coarse = _solve_coarse_warmstart(rgb, sure_fg, sure_bg, init_alpha, known_alpha, eps)
        if coarse is not None:
            x0 = coarse[unknown].astype(np.float64)

    # Index unknown pixels 0..u_count-1, known pixels -1.
    u_map = np.full((h, w), -1, dtype=np.int32)
    u_map[unknown] = np.arange(u_count, dtype=np.int32)
    known64 = known_alpha.astype(np.float64)

    # Only 3x3 windows overlapping at least one unknown pixel contribute to L_uu or L_uk.
    active = ndimage.binary_dilation(unknown, structure=np.ones((3, 3), dtype=bool))[1:-1, 1:-1]
    wy, wx = np.nonzero(active)
    if len(wy) == 0:
        return init_alpha.copy()
    cy = wy + 1
    cx = wx + 1

    offsets = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], dtype=np.int32)
    eye9 = np.eye(9, dtype=np.float64)
    eye3 = (eps / 9.0) * np.eye(3, dtype=np.float64)

    rgb64 = rgb.astype(np.float64)
    l_uu = sparse.csr_matrix((u_count, u_count), dtype=np.float64)
    rhs = np.zeros(u_count, dtype=np.float64)

    for start in range(0, len(cy), _CHUNK_WINDOWS):
        end = min(start + _CHUNK_WINDOWS, len(cy))
        ys = cy[start:end, None] + offsets[None, :, 0]     # (K, 9)
        xs = cx[start:end, None] + offsets[None, :, 1]     # (K, 9)

        win_rgb = rgb64[ys, xs]                            # (K, 9, 3)
        mu = win_rgb.mean(axis=1, keepdims=True)
        centered = win_rgb - mu
        cov = np.einsum("kni,knj->kij", centered, centered) / 9.0 + eye3
        inv_cov = _inv3x3_batch(cov)
        affinity = (1.0 + np.einsum("kni,kij,kmj->knm", centered, inv_cov, centered)) / 9.0
        lap = eye9[None, :, :] - affinity                  # (K, 9, 9)

        u_idx = u_map[ys, xs]                              # (K, 9)
        k_val = known64[ys, xs]                            # (K, 9)

        row_u = np.broadcast_to(u_idx[:, :, None], lap.shape)
        col_u = np.broadcast_to(u_idx[:, None, :], lap.shape)

        # Unknown-to-unknown matrix entries.
        uu_mask = (row_u >= 0) & (col_u >= 0)
        if uu_mask.any():
            l_uu = l_uu + sparse.coo_matrix(
                (lap[uu_mask], (row_u[uu_mask], col_u[uu_mask])),
                shape=(u_count, u_count),
                dtype=np.float64,
            ).tocsr()

        # Unknown-to-known right-hand side: -sum_j L_ij * alpha_j.
        uk_mask = (row_u >= 0) & (col_u < 0)
        if uk_mask.any():
            k_col = np.broadcast_to(k_val[:, None, :], lap.shape)
            contrib = -lap[uk_mask] * k_col[uk_mask]
            np.add.at(rhs, row_u[uk_mask], contrib)

    # Gentle prior guarantees strict positive definiteness even for isolated unknown islands.
    prior_weight = 1e-4
    l_uu = l_uu + sparse.diags(np.full(u_count, prior_weight, dtype=np.float64), format="csr")
    rhs = rhs + prior_weight * init_alpha[unknown].astype(np.float64)

    if u_count <= _DIRECT_SOLVE_LIMIT:
        sol = spsolve(l_uu, rhs)
    else:
        diag = l_uu.diagonal()
        inv_diag = 1.0 / np.maximum(diag, 1e-12)
        precond = LinearOperator(l_uu.shape, matvec=lambda v: inv_diag * v, dtype=np.float64)
        sol, _ = cg(l_uu, rhs, x0=x0, rtol=1e-4, maxiter=400, M=precond)

    out = known_alpha.astype(np.float32, copy=True)
    out[unknown] = np.clip(sol, 0.0, 1.0).astype(np.float32)
    return out


def _solve_coarse_warmstart(rgb, sure_fg, sure_bg, init_alpha, known_alpha, eps):
    """Half-resolution closed-form solve used only as a warm start for very large images."""
    h, w = sure_fg.shape
    sh, sw = h // 2, w // 2
    if sh < 8 or sw < 8:
        return None
    rgb_c = _downsample_2x(rgb)
    fg_c = sure_fg[:sh * 2, :sw * 2].reshape(sh, 2, sw, 2).all(axis=(1, 3))
    bg_c = sure_bg[:sh * 2, :sw * 2].reshape(sh, 2, sw, 2).all(axis=(1, 3))
    unk_c = ~(fg_c | bg_c)
    if not (fg_c.any() and bg_c.any() and unk_c.any()):
        return None
    init_c = _downsample_2x(init_alpha)
    known_c = _downsample_2x(known_alpha)
    coarse_alpha = _solve_closed_form(rgb_c, fg_c, bg_c, unk_c, init_c, known_c, eps=eps)
    return _upsample_to(coarse_alpha, (h, w))


def _inv3x3_batch(m):
    """Invert a batch of symmetric positive-definite 3x3 matrices (K, 3, 3)."""
    a00, a01, a02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    a11, a12, a22 = m[:, 1, 1], m[:, 1, 2], m[:, 2, 2]

    c00 = a11 * a22 - a12 * a12
    c01 = a12 * a02 - a01 * a22
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01

    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = 1.0 / np.maximum(det, 1e-18)

    inv = np.empty_like(m)
    inv[:, 0, 0] = c00 * inv_det
    inv[:, 0, 1] = inv[:, 1, 0] = c01 * inv_det
    inv[:, 0, 2] = inv[:, 2, 0] = c02 * inv_det
    inv[:, 1, 1] = c11 * inv_det
    inv[:, 1, 2] = inv[:, 2, 1] = c12 * inv_det
    inv[:, 2, 2] = c22 * inv_det
    return inv


def _apply_post(alpha, unknown, tightness, feather):
    """Apply optional edge tightness shift and Gaussian feathering."""
    out = alpha.astype(np.float32, copy=True)
    if tightness != 0.0:
        t = float(np.clip(tightness, -1.0, 1.0))
        if t < 0.0:
            shifted = np.power(np.clip(out, 0.0, 1.0), 1.0 - 1.5 * t)
        else:
            shifted = 1.0 - np.power(np.clip(1.0 - out, 0.0, 1.0), 1.0 + 1.5 * t)
        if unknown is not None:
            out = np.where(unknown, shifted, out)
        else:
            out = shifted
    if feather > 0.0:
        out = ndimage.gaussian_filter(out, sigma=float(feather), mode="nearest")
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _defringe(rgb, alpha, strength):
    """Multi-level foreground estimation (Germer et al. 2020) to remove background colour spill."""
    fg = _estimate_foreground_multilevel(rgb, alpha)
    strength = float(np.clip(strength, 0.0, 1.0))
    # Keep definite opaque foreground pixels bit-exact; decontaminate edge and transparent pixels.
    edge_or_bg = alpha < 0.995
    blended = np.clip(rgb + strength * (fg - rgb), 0.0, 1.0)
    return np.where(edge_or_bg[..., None], blended, rgb).astype(np.float32)


def _nearest_fill(img, mask):
    """Fill every pixel with the colour of the nearest True pixel in mask."""
    if not mask.any():
        return img.copy()
    if mask.all():
        return img.copy()
    idx = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return img[tuple(idx)].copy()


def _estimate_foreground_multilevel(rgb, alpha, reg=1.0):
    """Solve min ||I - (a F + (1 - a) B)||^2 + reg (||grad F||^2 + ||grad B||^2) coarse-to-fine.

    Uses red-black Gauss-Seidel iterations across an image pyramid (Germer et al., 2020),
    initialized from nearest definite foreground/background colours at the coarsest scale
    and clamping known foreground (alpha >= 0.995) and background (alpha <= 0.005) pixels.
    """
    levels = [(rgb.astype(np.float32), alpha.astype(np.float32))]
    cur_rgb, cur_a = levels[0]
    while min(cur_a.shape) > 16:
        cur_rgb = _downsample_2x(cur_rgb)
        cur_a = _downsample_2x(cur_a)
        levels.append((cur_rgb, cur_a))

    coarse_img, coarse_a = levels[-1]
    fg_seed = coarse_a >= 0.95
    if not fg_seed.any():
        fg_seed = coarse_a >= max(0.5, float(coarse_a.max()) * 0.9)
    bg_seed = coarse_a <= 0.05
    if not bg_seed.any():
        bg_seed = coarse_a <= min(0.5, float(coarse_a.min()) + 0.1)
    fg = _nearest_fill(coarse_img, fg_seed)
    bg = _nearest_fill(coarse_img, bg_seed)

    for depth in range(len(levels) - 1, -1, -1):
        img, a = levels[depth]
        if fg.shape[:2] != a.shape:
            fg = _upsample_to(fg, a.shape)
            bg = _upsample_to(bg, a.shape)

        h, w = a.shape
        a3 = a[..., None]
        one_minus_a = 1.0 - a3
        a00 = a3 * a3 + reg
        a01 = a3 * one_minus_a
        a11 = one_minus_a * one_minus_a + reg
        inv_det = 1.0 / (a00 * a11 - a01 * a01)
        ai = a3 * img
        bi = one_minus_a * img

        known_fg = (a >= 0.995)[..., None]
        known_bg = (a <= 0.005)[..., None]
        checker = ((np.arange(h)[:, None] + np.arange(w)[None, :]) & 1) == 0
        even_mask = checker[..., None]
        odd_mask = ~even_mask

        n_iter = 4 if depth == 0 else (6 if depth == 1 else 12)
        for _ in range(n_iter):
            for half in (even_mask, odd_mask):
                f_avg = _neighbor_mean(fg)
                b_avg = _neighbor_mean(bg)
                rhs0 = ai + reg * f_avg
                rhs1 = bi + reg * b_avg
                f_new = np.clip((a11 * rhs0 - a01 * rhs1) * inv_det, 0.0, 1.0)
                b_new = np.clip((a00 * rhs1 - a01 * rhs0) * inv_det, 0.0, 1.0)
                fg = np.where(known_fg, img, np.where(half, f_new, fg))
                bg = np.where(known_bg, img, np.where(half, b_new, bg))

    return fg.astype(np.float32)


def _neighbor_mean(arr):
    """4-neighbor average with edge clamping, in pure NumPy."""
    pad = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return 0.25 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])


def _downsample_2x(arr):
    """2x box downsample, handling odd dimensions cleanly."""
    h, w = arr.shape[:2]
    sh, sw = h // 2, w // 2
    cropped = arr[:sh * 2, :sw * 2]
    if arr.ndim == 3:
        return cropped.reshape(sh, 2, sw, 2, arr.shape[2]).mean(axis=(1, 3)).astype(np.float32)
    return cropped.reshape(sh, 2, sw, 2).mean(axis=(1, 3)).astype(np.float32)


def _upsample_to(arr, shape):
    """Bilinear resize to (H, W) for a 2D or 3D float32 array."""
    th, tw = shape
    sh, sw = arr.shape[:2]
    if (sh, sw) == (th, tw):
        return arr.astype(np.float32, copy=False)
    zoom = (th / sh, tw / sw, 1.0) if arr.ndim == 3 else (th / sh, tw / sw)
    return ndimage.zoom(arr, zoom, order=1, mode="nearest").astype(np.float32)
