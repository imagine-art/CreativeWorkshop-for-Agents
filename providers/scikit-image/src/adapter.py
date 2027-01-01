"""scikit-image provider: speaks provider-protocol@1 for classical vision filters & metrics."""
import io as memory
import glob
import json
import math
import os
import re
import sys
import warnings

import numpy as np
import skimage
from PIL import ExifTags, Image, ImageCms
from scipy import ndimage
from skimage import color, exposure, feature, filters, io, measure, metrics, restoration, transform, util

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # it runs isolated: name our own folder
import coloring_page  # noqa: E402
import depth  # noqa: E402
import connect_dots  # noqa: E402
import low_light  # noqa: E402
import screen_print  # noqa: E402
import string_art  # noqa: E402
import surface_maker  # noqa: E402



def _find_picture_readers():
    """skimage.io looks its readers up with glob and does not escape its own folder, so a [ in the path,
    as in "Projects [old]", hides every one of them and no picture can be read. Look again, escaped."""
    plugins = getattr(io, "manage_plugins", None)          # scikit-image 0.27 has no plugins to look for
    if plugins is None or plugins.plugin_meta_data:
        return
    search = plugins.glob
    plugins.glob = lambda pattern: glob.glob(os.path.join(glob.escape(os.path.dirname(os.path.dirname(pattern))),
                                                          "_plugins", os.path.basename(pattern)))
    try:
        plugins._scan_plugins()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # the plugin calls are deprecated
            plugins._available_plugins = plugins.find_available_plugins()
            plugins.reset_plugins()                        # register the readers just found
    finally:
        plugins.glob = search


_find_picture_readers()

PROVIDER = "scikit-image"
# Phones often store a photo sideways with an EXIF orientation tag; these turn it the way viewers show it.
UPRIGHT = {
    2: lambda a: a[:, ::-1],
    3: lambda a: a[::-1, ::-1],
    4: lambda a: a[::-1],
    5: lambda a: a.swapaxes(0, 1),
    6: lambda a: np.rot90(a, 3),
    7: lambda a: a.swapaxes(0, 1)[::-1, ::-1],
    8: lambda a: np.rot90(a),
}


def _read(path):
    """The pixels, or those of the first picture when the file holds an animation or several pages."""
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) > 1:
            if im.mode in ("P", "PA") or "transparency" in im.info:
                im = im.convert("RGBA" if im.has_transparency_data else "RGB")
            return np.asarray(im), True
    try:
        arr = io.imread(path)
    except ValueError:
        # The TIFF reader needs an extra package for LZW and JPEG compression. Pillow reads both by itself.
        with Image.open(path) as im:
            if im.format != "TIFF":
                raise
            turn = im.getexif().get(ExifTags.Base.Orientation)      # read first: Pillow turns a TIFF as it loads
            if im.mode in ("P", "PA"):
                im = im.convert("RGBA" if im.has_transparency_data else "RGB")
            arr = np.asarray(im)
        if turn in UPRIGHT:        # _load_rgb turns every picture itself, so hand this one back as it is stored
            arr = {5: UPRIGHT[5], 6: UPRIGHT[8], 7: UPRIGHT[7], 8: UPRIGHT[6]}.get(turn, UPRIGHT[turn])(arr)
    return (arr[0] if arr.ndim == 4 else arr), False     # every GIF comes as a stack of frames, even with one


def _load_rgb(path):
    arr, several = _read(path)
    alpha = turn = None
    if arr.ndim == 2 or (arr.ndim == 3 and arr.dtype == np.uint8):
        with Image.open(path) as im:
            if im.mode == "CMYK":  # four channels, but the last is black ink, not alpha
                arr = np.asarray(im.convert("RGB"))
            elif "transparency" in im.info and not several:
                if im.format == "PNG" and im.mode in ("L", "I;16"):
                    # Pillow expands 2/4-bit gray pixels to bytes, but leaves the key unscaled.
                    scale = {"L;2": 85, "L;4": 17}.get(im.png.im_rawmode, 1)
                    alpha = arr != im.info["transparency"] * scale
                else:
                    arr = np.asarray(im.convert("RGBA"))
            turn = UPRIGHT.get(im.getexif().get(ExifTags.Base.Orientation))
    if arr.ndim == 2:
        rgb = color.gray2rgb(arr)
    elif arr.shape[2] == 2:
        rgb = color.gray2rgb(arr[:, :, 0])
        alpha = arr[:, :, 1]
    elif arr.shape[2] == 4:
        alpha = arr[:, :, 3]
        rgb = arr[:, :, :3]
    else:
        rgb = arr[:, :, :3]
    if turn:
        rgb, alpha = turn(rgb), None if alpha is None else turn(alpha)
    return depth.unit(rgb), None if alpha is None else depth.unit(alpha)


def _spread(rgb, alpha):
    """Continue the visible colours under fully transparent pixels, whose hidden colour must not reach the result."""
    if alpha is None or alpha.min() > 0:
        return rgb
    if not alpha.any():
        return np.zeros_like(rgb)
    nearest = ndimage.distance_transform_edt(alpha == 0, return_distances=False, return_indices=True)
    return rgb[tuple(nearest)]


def _profile(path):
    """The colour profile to keep with the result. Only an RGB one describes the pixels these filters return."""
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
    return icc if icc and icc[16:20] == b"RGB " else None


def _resolution(path):
    """The pixels per inch across and down, so that the result prints as large as the original. None if the file does not say."""
    with Image.open(path) as im:
        dpi = im.info.get("dpi")
        turned = im.getexif().get(ExifTags.Base.Orientation) in (5, 6, 7, 8)
    try:
        across, down = (float(n) for n in dpi)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not (1 < across < 100000 and 1 < down < 100000):     # 0 or 1 stands for "unknown" in many files
        return None
    return (down, across) if turned else (across, down)


def _save_png(arr, alpha, out_dir, name="image", icc=None, dpi=None):
    if alpha is not None:
        arr = np.dstack([arr, alpha])
    u8 = util.img_as_ubyte(np.clip(arr, 0.0, 1.0))
    out = os.path.join(out_dir, f"{name}.png")
    Image.fromarray(u8).save(out, icc_profile=icc, **({"dpi": dpi} if dpi else {}))
    h, w = u8.shape[:2]
    return {"image": {"path": out, "format": "png", "props": {"width": int(w), "height": int(h), "format": "png"}}}


def analyze_sharpness(inp, s, out_dir):
    rgb = _spread(*_load_rgb(inp))
    gray = color.rgb2gray(rgb)
    with np.errstate(invalid="ignore"):
        blur_score = float(measure.blur_effect(gray))
    if not np.isfinite(blur_score):
        blur_score = 1.0
    sharpness = round(max(0.0, min(1.0, 1.0 - blur_score)), 4)
    label = "sharp" if sharpness >= 0.7 else ("moderate" if sharpness >= 0.4 else "blurry")
    report = {
        "blur_score": round(blur_score, 4),
        "sharpness_score": sharpness,
        "assessment": label,
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
    }
    out = os.path.join(out_dir, "sharpness.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"report": {"path": out, "format": "json",
                       "props": {"sharpness_score": sharpness, "blur_score": report["blur_score"], "assessment": label}}}


def filter_denoise(inp, s, out_dir):
    rgb, alpha = _load_rgb(inp)
    rgb = _spread(rgb, alpha)
    method = s.get("method", "tv")
    strength = float(s.get("strength", 0.1))
    if method == "bilateral":
        res = restoration.denoise_bilateral(rgb, sigma_color=max(0.02, strength * 0.5),
                                            sigma_spatial=max(1.0, strength * 8.0), channel_axis=-1)
    elif method == "wavelet":
        res = restoration.denoise_wavelet(rgb, sigma=strength * 0.25, channel_axis=-1, rescale_sigma=True)
    elif method == "nl-means":
        sigma_est = float(np.mean(restoration.estimate_sigma(rgb, channel_axis=-1)))
        res = restoration.denoise_nl_means(rgb, h=max(0.01, strength * max(0.05, sigma_est)),
                                           fast_mode=True, patch_size=5, patch_distance=6, channel_axis=-1)
    else:
        res = restoration.denoise_tv_chambolle(rgb, weight=max(0.01, strength), channel_axis=-1)
    return _save_png(res, alpha, out_dir, icc=_profile(inp), dpi=_resolution(inp))


def filter_edge_detect(inp, s, out_dir):
    rgb, alpha = _load_rgb(inp)
    # A cutout has two kinds of edge: those between its colours, and its own outline.
    gray = color.rgb2gray(_spread(rgb, alpha))
    method = s.get("method", "canny")
    if method == "sobel":
        edges = filters.sobel(gray)
        if alpha is not None:
            # Extended colours can meet in a transparent gap. Only the outline belongs there.
            edges = np.maximum(edges * alpha, filters.sobel(alpha))
        mx = float(edges.max())
        if mx > 0:
            edges = edges / mx
    else:
        sigma = float(s.get("sigma", 1.5))
        edges = feature.canny(gray, sigma=sigma)
        if alpha is not None:
            edges = (edges & (alpha > 0)) | feature.canny(alpha, sigma=sigma)
        edges = edges.astype(np.float64)
    return _save_png(edges, None, out_dir, name="edges", dpi=_resolution(inp))


def geometry_perspective(inp, s, out_dir):
    rgb, alpha = _load_rgb(inp)
    h, w = rgb.shape[:2]
    out_w = int(s.get("width") or 0) or w
    out_h = int(s.get("height") or 0) or h
    raw = str(s.get("corners", "")).strip()
    if raw:
        src, _ = _marked(raw, (w, h), flat=True)
    else:
        dx, dy = w * 0.05, h * 0.05
        src = np.array([[dx, dy], [w - dx, dy], [w - dx, h - dy], [dx, h - dy]], dtype=np.float64)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float64)
    tform = transform.ProjectiveTransform()
    if not tform.estimate(dst, src):
        raise ValueError("could not estimate perspective transform from corners")
    if alpha is not None:
        # weight colours by opacity while pixels are mixed, or hidden colours show along every edge
        rgb = np.dstack([rgb * alpha[..., None], alpha])
    warped = transform.warp(rgb, tform, output_shape=(out_h, out_w), preserve_range=True)
    if alpha is not None:
        opacity = warped[..., 3:]
        warped[..., :3] = np.divide(warped[..., :3], opacity, out=np.zeros_like(warped[..., :3]), where=opacity > 1e-6)
    return _save_png(warped, None, out_dir, icc=_profile(inp), dpi=_resolution(inp))


def _marked(text, size, flat=False):
    """The four corners clockwise from the top left, and the middles of the top and bottom edge if six points are given."""
    decimal = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    pair = rf"{decimal}\s*,\s*{decimal}"
    if not re.fullmatch(rf"{pair}(?:(?:\s+|\s*;\s*){pair})*\s*;?", text.strip()):
        raise ValueError("corners must be x,y pairs separated by spaces or semicolons")
    numbers = re.findall(decimal, text)
    if flat and len(numbers) != 8:
        raise ValueError(f"corners must be exactly 4 points: x1,y1;x2,y2;x3,y3;x4,y4. Got {len(numbers) // 2}")
    if len(numbers) not in (8, 12):
        raise ValueError(f"corners must be 4 points, or 6 for a round product, as x,y pairs. Got {len(numbers)} numbers")
    points = np.array(numbers, dtype=float).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("corners must contain finite coordinates")
    if np.abs(points).max() <= 1:
        # Perspective maps the first and last pixel centres. Mockups use outer edges.
        points *= np.subtract(size, 1) if flat else size
    quad, middles = (points[[0, 2, 3, 5]], points[[1, 4]]) if len(points) == 6 else (points, None)
    side = np.roll(quad, -1, 0) - quad
    after = np.roll(side, -1, 0)
    if (side[:, 0] * after[:, 1] - side[:, 1] * after[:, 0]).min() <= 0:
        raise ValueError("corners must go clockwise from the top left around the area")
    x, y = quad.T
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    if area < 0.0002 * size[0] * size[1]:
        raise ValueError("the marked area is too small")
    # A tilted selection can miss a photo even when the bounding boxes overlap.
    # Test the separating axes of the rectangle and of the four clockwise edges.
    w, h = size
    box = np.array([[0, 0], [w, 0], [w, h], [0, h]])
    normals = np.column_stack((-side[:, 1], side[:, 0]))
    beyond = (box @ normals.T).max(axis=0) <= (quad * normals).sum(axis=1)
    if quad.max(0).min() <= 0 or (quad.min(0) >= size).any() or beyond.any():
        raise ValueError("the marked area is outside the photo")
    return quad, middles


def _place(quad, middles, wrap):
    """A function from places in the photo to places in the design, where 0 to 1 is inside."""
    flat = transform.ProjectiveTransform()
    if not flat.estimate(quad, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)):
        raise ValueError("corners do not describe a surface")
    if middles is None:
        return lambda points: flat(points).T
    top, bottom = flat(middles)[:, 1] - (0, 1)
    if max(abs(top), abs(bottom)) > 0.6 or 1 + bottom - top < 0.2:
        raise ValueError("the middle points are too far from the edges between the corners; check the order of the six points")
    half = math.radians(wrap / 2)

    def around(points):
        """Seen from the side a cylinder squeezes the design towards its edges and bends straight lines into arcs."""
        u, v = flat(points).T
        across = np.clip(2 * u - 1, -1, 1) * math.sin(half)
        arc = (np.sqrt(1 - across ** 2) - math.cos(half)) / (1 - math.cos(half))
        bent = (np.arcsin(across) / half + 1) / 2
        return np.where(np.abs(2 * u - 1) <= 1, bent, u), (v - top * arc) / (1 + (bottom - top) * arc)
    return around


def _in_colours_of(rgb, path, icc):
    """The design in the colour space of the photo, so that the photo can keep its profile."""
    return _convert_profile(rgb, _profile(path) or SRGB, icc or SRGB)


def _convert_profile(rgb, own, icc):
    if own == icc:
        return rgb
    picture = Image.fromarray(util.img_as_ubyte(np.clip(rgb, 0, 1)))
    source, target = (ImageCms.ImageCmsProfile(memory.BytesIO(data)) for data in (own, icc))
    return util.img_as_float(np.asarray(ImageCms.profileToProfile(picture, source, target)))


def _light(linear, seen, region, inside):
    """The light on the product as colours to multiply the design with. The lightest part of the area counts as lit."""
    luma = linear @ LUMA
    part = ndimage.gaussian_filter(luma[region], 0.7)
    lit = np.percentile(part[inside], 90)
    # a dark product does not make the ink dark: then the lightest things in the photo show how bright white is
    white = max(lit, 0.7 * np.percentile(luma[seen], 98))
    if lit < 1e-4:
        # With no measurable light on the product, use neutral light from the rest of the photo.
        return white / 0.85 if white >= 1e-4 else 1.0
    bright = inside & (part >= lit)
    tint = linear[region][bright].mean(0) / max(luma[region][bright].mean(), 1e-4)
    paper = (lit / white) ** 2 * np.clip((0.6 - np.abs(tint - 1).max()) / 0.3, 0, 1)     # a red box is not in red light
    return np.minimum(part / lit, 1.6)[..., None] * white / 0.85 * (1 + (tint - 1) * paper)


def composite_mockup(inp, s, out_dir, artwork):
    photo, photo_alpha = _load_rgb(inp)
    height, width = photo.shape[:2]
    quad, middles = _marked(s.get("corners") or "0.3,0.3 0.7,0.3 0.7,0.7 0.3,0.7", (width, height))
    place = _place(quad, middles, int(s.get("wrap", 100)))
    icc = _profile(inp)
    design, alpha = _load_rgb(artwork)
    design = _in_colours_of(_spread(design, alpha), artwork, icc) ** GAMMA
    alpha = np.ones(design.shape[:2]) if alpha is None else alpha
    # weight colours by opacity while pixels are mixed, or hidden colours show along every edge
    design = np.dstack([design * alpha[..., None], alpha])

    points = quad if middles is None else np.vstack([quad, middles])
    room = 2 if middles is None else 2 + 0.1 * np.ptp(points, axis=0).max()       # an arc can pass its middle point
    left, top = np.maximum(np.floor(points.min(0) - room), 0).astype(int)
    right, bottom = np.minimum(np.ceil(points.max(0) + room), (width, height)).astype(int)
    region = np.s_[top:bottom, left:right]
    tall, wide = bottom - top, right - left

    # A design larger than the area is softened first, and every pixel looks at several places, so thin lines stay whole.
    looks = max(1, min(4, int(math.sqrt(MOST_LOOKS / (tall * wide)))))
    sides = np.linalg.norm(np.roll(quad, -1, 0) - quad, axis=1).reshape(2, 2).max(0)[::-1]
    shrink = np.array(design.shape[:2]) / (sides * looks)
    soften = 0.5 * np.sqrt(np.maximum(shrink ** 2 - 1, 0))
    if soften.any():
        design = ndimage.gaussian_filter(design, (*soften, 0), mode="nearest")
    layer = np.zeros((tall, wide, 4))
    ys, xs = np.mgrid[top:bottom, left:right]
    # pixel centres are half a pixel in, and one transparent pixel around the design makes its edge smooth
    design = np.pad(design, ((1, 1), (1, 1), (0, 0)))
    for n in range(looks * looks):
        shift = (np.array(divmod(n, looks)) + 0.5) / looks
        u, v = place(np.column_stack([(xs + shift[0]).ravel(), (ys + shift[1]).ravel()]))
        spots = np.array([v * (design.shape[0] - 2) + 0.5, u * (design.shape[1] - 2) + 0.5])
        for channel in range(4):
            layer[..., channel] += ndimage.map_coordinates(design[..., channel], spots, order=1).reshape(tall, wide)
    layer /= looks * looks

    linear = photo ** GAMMA
    under, ink, cover = linear[region], layer[..., :3], layer[..., 3:]
    if s.get("match_light", True):
        seen = np.ones((height, width), bool) if photo_alpha is None else photo_alpha > 0.5
        inside = measure.grid_points_in_poly((tall, wide), (quad - (left, top))[:, ::-1]) & seen[region]
        if not inside.any():
            raise ValueError("the marked area holds nothing but transparency")
        ink = ink * _light(linear, seen, region, inside) * float(s.get("brightness", 1))
    result = photo.copy()
    changed = cover[..., 0] > 0
    result[region][changed] = (np.clip(under * (1 - cover) + ink, 0, 1) ** (1 / GAMMA))[changed]
    return _save_png(result, photo_alpha, out_dir, name="mockup", icc=icc, dpi=_resolution(inp))


GAMMA = 2.2
LUMA = np.array([0.2126, 0.7152, 0.0722])
MOST_LOOKS = 24_000_000
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _root(matrix, power):
    """A power of a symmetric matrix, such as its square root."""
    values, axes = np.linalg.eigh(matrix)
    return axes @ np.diag(np.maximum(values, 1e-6) ** power) @ axes.T


def color_match(inp, s, out_dir, reference):
    rgb, alpha = _load_rgb(inp)
    icc = _profile(inp)
    wanted, cover = _load_rgb(reference)
    # rgb2lab and lab2rgb work in sRGB, independently of the input profiles.
    original = rgb
    rgb = _convert_profile(original, icc or SRGB, SRGB)
    wanted = _in_colours_of(wanted, reference, SRGB)
    # Colours under fully transparent pixels are never seen, so they must not sway the match.
    visible = np.ones(rgb.shape[:2], bool) if alpha is None else alpha > 0
    shown = np.ones(wanted.shape[:2], bool) if cover is None else cover > 0
    if not visible.any() or not shown.any():
        raise ValueError("one of the pictures is completely transparent, so it has no colours to match")
    lab = color.rgb2lab(np.clip(rgb[visible], 0, 1))
    samples = wanted[shown]
    exact = s.get("method", "balanced") == "exact"
    if not exact and len(samples) > 2_000_000:
        # A fixed stride can skip a whole colour in a striped or dithered reference.
        indices = np.random.default_rng(0).integers(len(samples), size=2_000_000)
        samples = samples[indices]
    samples = np.clip(samples, 0, 1)
    goal = color.rgb2lab(samples)
    if exact:
        near = exposure.match_histograms(np.clip(rgb[visible], 0, 1), samples, channel_axis=-1)
        moved = color.rgb2lab(near)
    else:
        # The straight change of colour that gives both pictures one average and one spread (Monge-Kantorovich).
        here, there = np.cov(lab.T, ddof=0), np.cov(goal.T, ddof=0)
        half, back = _root(here, 0.5), _root(here, -0.5)
        turn = back @ _root(half @ there @ half, 0.5) @ back
        # A nearly plain picture would turn its noise into loud colour, so its spread grows at most threefold.
        values, axes = np.linalg.eigh(turn)
        turn = axes @ np.diag(np.minimum(values, 3)) @ axes.T
        moved = (lab - lab.mean(axis=0)) @ turn + goal.mean(axis=0)
    if s.get("keep_brightness", False):
        moved[:, 0] = lab[:, 0]
    strength = float(s.get("strength", 1))
    moved = lab + (moved - lab) * strength
    result = rgb.copy()
    result[visible] = np.clip(color.lab2rgb(np.clip(moved, (0, -128, -128), (100, 127, 127))), 0, 1)
    result = _convert_profile(result, SRGB, icc or SRGB) if strength else original
    result[~visible] = original[~visible]
    made = _save_png(result, alpha, out_dir, icc=icc, dpi=_resolution(inp))
    # Compare the rounded, in-gamut pixels a reader actually sees.
    saved = util.img_as_float(util.img_as_ubyte(np.clip(result, 0, 1)))
    after = color.rgb2lab(_convert_profile(saved, icc or SRGB, SRGB)[visible])
    # How far apart the average colours are, in steps that people can just about see.
    made["image"]["props"]["difference_before"] = round(float(np.linalg.norm(lab.mean(axis=0) - goal.mean(axis=0))), 2)
    made["image"]["props"]["difference_after"] = round(float(np.linalg.norm(after.mean(axis=0) - goal.mean(axis=0))), 2)
    return made


def enhance_low_light(inp, s, out_dir):
    rgb, alpha = _load_rgb(inp)
    if alpha is not None and not alpha.any():
        made = _save_png(rgb, alpha, out_dir, icc=_profile(inp), dpi=_resolution(inp))
        made["image"]["props"].update(changed=False, brightness_before=0.0, brightness_after=0.0)
        return made
    seen = hidden = None
    if alpha is not None and alpha.min() < 1:
        # Use nearby colours for filtering, but leave the original hidden pixels in the file.
        if alpha.min() == 0:
            hidden = rgb[alpha == 0]
            rgb = _spread(rgb, alpha)
        seen = alpha > (0.5 if alpha.max() > 0.5 else 0)
    # The photo stays in its own colour space, as sRGB cannot hold all colours of a phone or a camera.
    rgb = rgb.astype(np.float32)
    result = low_light.brighten(rgb, seen, float(s.get("strength", 1)), float(s.get("clean", 0.5)))
    if hidden is not None:
        rgb[alpha == 0] = hidden
        if result is not None:
            result[alpha == 0] = hidden
    changed = result is not None and float(np.abs(result - rgb).max()) >= 0.5 / 255
    result = result if changed else rgb
    made = _save_png(result, alpha, out_dir, icc=_profile(inp), dpi=_resolution(inp))
    # The average of the pixels that show, from 0 for black to 100 for white.
    for name, picture in (("brightness_before", rgb), ("brightness_after", result)):
        shown = (picture @ low_light.LUMA) if seen is None else (picture @ low_light.LUMA)[seen]
        made["image"]["props"][name] = round(100 * float(shown.mean(dtype=np.float64)), 1)
    made["image"]["props"]["changed"] = changed
    return made


def analyze_compare(inp, s, out_dir):
    rgb1, alpha1 = _load_rgb(inp)
    ref_path = str(s.get("reference") or "").strip()
    rgb2, alpha2 = _load_rgb(ref_path) if ref_path else (rgb1, alpha1)
    if any(a is not None and a.min() < 1 for a in (alpha1, alpha2)):
        # compare what is visible: alpha itself, and colour weighted by it
        rgb1, rgb2 = (np.dstack([c, np.ones(c.shape[:2])]) if a is None else np.dstack([c * a[..., None], a])
                      for c, a in ((rgb1, alpha1), (rgb2, alpha2)))
    same_size = rgb2.shape[:2] == rgb1.shape[:2]
    if not same_size:
        rgb2 = transform.resize(rgb2, rgb1.shape[:2], anti_aliasing=True, preserve_range=True)
    mse = float(metrics.mean_squared_error(rgb1, rgb2))
    psnr = float(metrics.peak_signal_noise_ratio(rgb1, rgb2, data_range=1.0)) if mse > 0 else 100.0
    win = min(7, rgb1.shape[0], rgb1.shape[1])
    win -= 1 - win % 2  # odd, and no larger than the image
    ssim = float(metrics.structural_similarity(rgb1, rgb2, data_range=1.0, channel_axis=-1, win_size=win,
                                               use_sample_covariance=win > 1))  # one pixel has no sample variance
    report = {
        "ssim": round(ssim, 6),
        "psnr_db": round(psnr, 4),
        "mse": round(mse, 8),
        "identical": same_size and mse == 0.0,
        "width": int(rgb1.shape[1]),
        "height": int(rgb1.shape[0]),
    }
    out = os.path.join(out_dir, "compare.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"report": {"path": out, "format": "json",
                       "props": {"ssim": report["ssim"], "psnr_db": report["psnr_db"],
                                 "mse": report["mse"], "identical": report["identical"]}}}


def texture_maps(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import surface_maps
    rgb, _ = _load_rgb(inp)
    return surface_maps.write(rgb, s, out_dir)


def _plate_strip(a, b, c, tolerance):
    """Select an observed RGB triple before smoothing out small exposure differences."""
    def distance(x, y):
        return np.mean(np.abs(x - y), axis=-1)

    # The medoid of three samples is opposite the longest edge of their distance triangle.
    # Resolve ties in input order. Independent channel medians can invent a fourth colour.
    opposite = np.stack([distance(b, c), distance(a, c), distance(a, b)])
    which = opposite.argmax(axis=0)[..., None]
    center = np.where(which == 0, a, np.where(which == 1, b, c))
    if tolerance == 0:
        return center

    total = np.zeros_like(center)
    count = np.zeros(center.shape[:2], dtype=np.uint8)
    for sample in (a, b, c):
        close = distance(sample, center) <= tolerance
        np.add(total, sample, out=total, where=close[..., None])
        count += close
    # Two identical readings establish the background even if the obstruction is a similar colour.
    exact_pair = (opposite == 0).any(axis=0)
    return np.where(exact_pair[..., None], center, total / count[..., None])


class SingleFrameRequired(ValueError):
    """A still-image operation would discard other frames, pages or views."""


def _several_frames(image):
    """Whether using only the first picture would lose a frame, a page or a view.

    Many phones add previews and depth maps to a JPEG, which Pillow then calls an MPO. So it does the two views of a
    stereo photo. An extra picture only belongs to the photo if the file calls it a preview, or says nothing about it
    and it is smaller on both sides.
    """
    if getattr(image, "n_frames", 1) == 1:
        return False
    if image.format != "MPO":
        return True
    width, height = image.size
    kinds = [entry["Attribute"]["MPType"] for entry in image.mpinfo.get(0xB002, ())]
    try:
        for n in range(1, image.n_frames):
            try:
                image.seek(n)
            except (OSError, ValueError, SyntaxError, EOFError):
                continue                    # listed, but cut off: there is nothing to lose
            kind = kinds[n] if n < len(kinds) else "Unknown"
            smaller = image.width < width and image.height < height
            if not (kind.startswith("Large Thumbnail") or kind == "Undefined" and smaller):
                return True
        return False
    finally:
        image.seek(0)


def composite_clean_plate(inp, s, out_dir, middle, last):
    """Build a still plate where each background pixel is clear in at least two frames."""
    tolerance = s.get("tolerance", 0.035)
    icc = _profile(inp)

    def read(path, shape=None):
        with Image.open(path) as frame:
            if _several_frames(frame):
                raise ValueError("Choose one still image from each moment")
        rgb, alpha = _load_rgb(path)
        if alpha is not None and alpha.min() < 1:
            raise ValueError("Flatten all three frames before making a plate")
        if shape is not None and rgb.shape != shape:
            raise ValueError("Use three aligned images of the same dimensions")
        return _in_colours_of(rgb, path, icc).astype(np.float32)

    first = read(inp)
    second = read(middle, first.shape)
    third = read(last, first.shape)
    # Reuse the first frame and bound temporary distance buffers on large photos.
    height, width = first.shape[:2]
    rows = max(1, 262144 // width)
    for top in range(0, height, rows):
        band = slice(top, top + rows)
        first[band] = _plate_strip(first[band], second[band], third[band], tolerance)
    return _save_png(first, None, out_dir, icc=icc, dpi=_resolution(inp))


def restore_deblur(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import deblur
    rgb, alpha = _load_rgb(inp)
    result = deblur.sharpen(rgb if alpha is None else _spread(rgb, alpha), s)
    return _save_png(result, alpha, out_dir, icc=_profile(inp), dpi=_resolution(inp))


def restore_dust(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import dust
    arr, several = _read(inp)
    if several:
        with Image.open(inp) as im:
            if im.format != "MPO":      # a phone photo holds a small second picture; the first one is the photo
                raise ValueError("this file holds an animation or several pages; give one picture")
    deep, gray = arr.dtype.itemsize > 1, arr.ndim == 2
    del arr
    rgb, alpha = _load_rgb(inp)
    if deep and not gray:  # _load_rgb already orients 8-bit and single-channel scans
        with Image.open(inp) as im:
            if im.format == "TIFF":
                turn = UPRIGHT.get(im.getexif().get(ExifTags.Base.Orientation))
                if turn:
                    rgb = turn(rgb)
                    alpha = None if alpha is None else turn(alpha)
    result, marks, found = dust.clean(rgb if alpha is None else _spread(rgb, alpha), s)
    if alpha is not None:       # hidden pixels keep their own colour
        result = np.where(marks[..., None], result, rgb)
    icc, dpi = _profile(inp), _resolution(inp)
    if gray and alpha is None:      # a gray scan stays gray
        out = os.path.join(out_dir, "image.png")
        Image.fromarray(util.img_as_ubyte(np.clip(result[..., 0], 0, 1))).save(out, **({"dpi": dpi} if dpi else {}))
        outputs = {"image": {"path": out, "format": "png",
                             "props": {"width": int(marks.shape[1]), "height": int(marks.shape[0]), "format": "png"}}}
    else:
        outputs = _save_png(result, alpha, out_dir, icc=icc, dpi=dpi)
    mask = os.path.join(out_dir, "defects.png")
    Image.fromarray((marks * 255).astype(np.uint8)).save(mask)
    outputs["image"]["props"].update(found)
    if deep:
        outputs["image"]["props"]["warnings"] = ["The result has 8 bits per colour; the input has 16."]
    outputs["mask"] = {"path": mask, "format": "png",
                       "props": {"width": int(marks.shape[1]), "height": int(marks.shape[0]), "format": "png"}}
    return outputs


def geometry_straighten(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import straighten
    rgb, alpha = _load_rgb(inp)
    corners = str(s.get("corners", "crop"))
    found = straighten.lean(color.rgb2gray(_spread(rgb, alpha)), float(s.get("max_tilt", 15)), str(s.get("lines", "both")))
    turned = round(found, 2) if found is not None else 0.0
    if turned:
        rgb, opacity = straighten.level(rgb, alpha, found, corners)
        alpha = opacity if alpha is not None or corners == "transparent" else None
    result = _save_png(rgb, alpha, out_dir, icc=_profile(inp), dpi=_resolution(inp))
    # Counter-clockwise, as image.geometry.rotate counts, so the same number repeats the turn by hand.
    result["image"]["props"].update({"turned": turned + 0.0, "lines_found": found is not None})
    if found is None:
        result["image"]["props"]["warnings"] = ["No clear level or upright lines were found, so the picture was left as it is."]
    return result


def convert_paint_by_numbers(inp, s, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))    # python -I leaves the adapter's own folder out
    import paint_by_numbers
    rgb, alpha = _load_rgb(inp)
    # Turned into bytes in strips, as copies of a large photo in decimal numbers would take gigabytes.
    picture = Image.fromarray(np.concatenate(
        [util.img_as_ubyte(np.clip(strip, 0, 1)) for strip in np.array_split(rgb, min(64, len(rgb)))]))
    del rgb
    if alpha is not None:
        paper = Image.new("RGB", picture.size, "white")
        paper.paste(picture, mask=Image.fromarray(util.img_as_ubyte(np.clip(alpha, 0, 1))))
        picture = paper
    icc = _profile(inp)
    if icc:
        try:
            picture = ImageCms.profileToProfile(picture, memory.BytesIO(icc), ImageCms.createProfile("sRGB"))
        except ImageCms.PyCMSError:
            pass            # a damaged profile: viewers show the colours as they are
    return {"vector": paint_by_numbers.draw(picture, s, out_dir)}


def convert_coloring_page(inp, s, out_dir):
    rgb, alpha = _load_rgb(inp)
    page, dpi, notes, details = coloring_page.draw(rgb, alpha, s)
    out = os.path.join(out_dir, "page.png")
    dpi = dpi or _resolution(inp)
    Image.fromarray(page, "L").save(out, **({"dpi": dpi} if dpi else {}))
    h, w = page.shape
    props = {"width": int(w), "height": int(h), "format": "png", **details}
    if notes:
        props["warnings"] = notes
    return {"image": {"path": out, "format": "png", "props": props}}


HANDLERS = {
    "image.composite.clean-plate": composite_clean_plate,
    "image.convert.connect-the-dots": connect_dots.make,
    "image.analyze.compare": analyze_compare,
    "image.analyze.sharpness": analyze_sharpness,
    "image.color.match": color_match,
    "image.composite.mockup": composite_mockup,
    "image.convert.coloring-page": convert_coloring_page,
    "image.convert.paint-by-numbers": convert_paint_by_numbers,
    "image.convert.screen-print": screen_print.separate,
    "image.filter.denoise": filter_denoise,
    "image.restore.deblur": restore_deblur,
    "image.restore.dust-scratches": restore_dust,
    "image.convert.string-art": string_art.make,
    "image.filter.edge-detect": filter_edge_detect,
    "image.geometry.perspective": geometry_perspective,
    "image.geometry.straighten": geometry_straighten,
    "material.texture.maps": texture_maps,
    "material.generate.procedural": surface_maker.make,
    "image.enhance.low-light": enhance_low_light,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    first = "palette" if cap == "material.generate.procedural" else "image"
    # Measurements deliberately read the first picture. Clean-plate already checks its three
    # moments, and procedural material generation takes a palette rather than an image.
    if cap not in ("image.analyze.compare", "image.analyze.sharpness",
                   "image.composite.clean-plate", "material.generate.procedural"):
        # Check every input, including references and artwork, before a handler writes anything.
        for name, item in params["inputs"].items():
            with Image.open(item["path"]) as im:
                if _several_frames(im):
                    raise SingleFrameRequired(
                        f"This operation requires a single-frame image for {name!r} to avoid losing pages, frames or views")
    others = {name: item["path"] for name, item in params["inputs"].items() if name != first}
    return {"outputs": HANDLERS[cap](params["inputs"][first]["path"],
                                     params.get("settings") or {}, params["output_dir"], **others)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": skimage.__version__,
            "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"scikit-image does not implement {exc}", "check machine.yaml bindings")
        except SingleFrameRequired as exc:
            resp = _error(rid, "provider.failed", str(exc), "choose one still frame, page or view for the indicated input")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid image")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
