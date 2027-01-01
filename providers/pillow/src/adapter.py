"""Pillow provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

The adapter handles the protocol and keeps image processing local to this provider.
"""
import bisect
import codecs
import io
import json
import math
import os
import random
import re
import struct
import sys
import tempfile
import unicodedata
import zipfile
from pathlib import PurePosixPath, PureWindowsPath

import PIL
from PIL import (
    Image,
    ImageChops,
    ImageCms,
    ImageColor,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageMath,
    ImageFont,
    ImageOps,
    ImageStat,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dither as dither_mod  # noqa: E402
import duotone as duotone_mod  # noqa: E402
from image_inputs import _float_to_16bit, _int_to_16bit, _open, _plain_16bit, _reading, _several_frames, _text_font, _to_8bit  # noqa: E402
from brand_kit import design_brand_apply_kit, design_brand_extract_kit  # noqa: E402
import jigsaw  # noqa: E402
from print_sheet import print_sheet  # noqa: E402
from sheet_panels import panel_rectangles  # noqa: E402

PROVIDER = "pillow"


# ---------------------------------------------------------------- helpers

def _has_alpha(image):
    return image.has_transparency_data


def _to_rgb(image):
    """Expand palette, 1-bit and CMYK pixels, which many operations and PNG cannot handle."""
    if image.mode in ("P", "PA"):
        return image.convert("RGBA" if _has_alpha(image) else "RGB")
    if image.mode == "1" and not _has_alpha(image):
        return image.convert("L")
    if image.mode != "CMYK":
        return image
    result = _convert_to_srgb_losslessly(image)
    if result.mode == "CMYK":  # no usable profile
        result = result.convert("RGB")
    result.info.pop("icc_profile", None)
    return result


def _props(image, fmt):
    return {"width": image.width, "height": image.height, "mode": image.mode,
            "has_alpha": _has_alpha(image), "format": fmt}


def _for_export(image, fmt):
    if fmt == "webp" and image.mode == "RGB" and _has_alpha(image):
        return image.convert("RGBA")
    if fmt == "tiff" and _has_alpha(image) and image.mode not in ("LA", "PA", "RGBA"):
        # A TIFF has no transparent palette entry and no transparent colour: only a channel can say it.
        if image.mode.startswith("I;16"):
            raise ValueError("a TIFF cannot keep the transparent colour of a 16-bit gray picture. "
                             "Convert it to PNG, which can")
        return image.convert("LA" if image.mode in ("1", "L") else "RGBA")
    if fmt != "jpeg":
        return image
    # JPEG has no transparency, so lay transparent pixels on white.
    if _has_alpha(image):
        background = Image.new("RGB", image.size, (255, 255, 255))
        rgba = image.convert("RGBA")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if image.mode not in ("RGB", "L"):
        return image.convert("RGB")
    return image


def _rgb_profile(image):
    """The embedded RGB colour profile, unless the pixels are no longer the RGB it describes."""
    profile = image.info.get("icc_profile")
    return profile if profile and profile[16:20] == b"RGB " and image.mode in ("P", "RGB", "RGBA") else None


def _profile_options(image, fmt):
    """Pillow embeds the profile in PNG and TIFF by itself, but only on request in JPEG and WebP."""
    profile = _rgb_profile(image) if fmt in ("jpeg", "webp") else None
    return {"icc_profile": profile} if profile else {}


def _save(image, output_dir, fmt="png", quality=90, name="image", resolution=None):
    path = os.path.join(output_dir, f"{name}.{'jpg' if fmt == 'jpeg' else fmt}")
    options = _profile_options(image, fmt)
    image = _for_export(image, fmt)
    if image.mode in ("1", "L", "LA", "I;16") and (image.info.get("icc_profile") or b"")[16:20] == b"RGB ":
        image.info.pop("icc_profile")  # it describes colours that a gray picture no longer has
    if fmt in ("jpeg", "webp"):
        options["quality"] = quality
    if resolution and fmt != "webp":        # WebP has no place for it
        options["dpi"] = resolution
    image.save(path, fmt.upper(), **options)
    return {"path": path, "format": fmt, "props": _props(image, fmt)}


def _on_color(image, operation):
    """Apply an RGB/L-only operation while keeping any transparency."""
    if _has_alpha(image):
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        result = operation(rgba.convert("RGB")).convert("RGBA")
        result.putalpha(alpha)
        return result
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    return operation(image)


def _on_rgb(image, operation):
    """Apply an RGB-only operation while preserving alpha if present."""
    if _has_alpha(image):
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        result = operation(rgba.convert("RGB")).convert("RGBA")
        result.putalpha(alpha)
        return result
    return operation(image.convert("RGB"))


def _parse_color(value, default=(255, 255, 255, 255)):
    if not value:
        return default
    raw = str(value).strip().lower()
    if raw == "transparent":
        return (0, 0, 0, 0)
    rgb = ImageColor.getrgb(raw)
    if len(rgb) == 3:
        return (rgb[0], rgb[1], rgb[2], 255)
    return rgb


def _apply_channel_lut(rgb_image, lut, channel="all"):
    if channel == "all":
        return rgb_image.point(lut * 3)
    bands = list(rgb_image.split())
    idx = {"red": 0, "green": 1, "blue": 2}[channel]
    bands[idx] = bands[idx].point(lut)
    return Image.merge("RGB", bands)


# ---------------------------------------------------------------- geometry

def scale(image, s):
    size = (max(1, round(image.width * s["factor"])), max(1, round(image.height * s["factor"])))
    return image.resize(size, Image.Resampling.LANCZOS)


def resize(image, s):
    width = s["width"]
    height = s.get("height") or max(1, round(image.height * width / image.width))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def rotate(image, s):
    # Pillow's bicubic rotation samples 16-bit modes as individual bytes.
    gray16 = image.mode.startswith("I;16")
    if gray16:
        image = image.convert("I")
    result = image.rotate(s["degrees"], resample=Image.Resampling.BICUBIC, expand=s["expand"])
    return result.convert("I;16") if gray16 else result


GRAVITY = {
    "center": (0.5, 0.5), "top": (0.5, 0.0), "bottom": (0.5, 1.0),
    "left": (0.0, 0.5), "right": (1.0, 0.5),
    "top-left": (0.0, 0.0), "top-right": (1.0, 0.0),
    "bottom-left": (0.0, 1.0), "bottom-right": (1.0, 1.0),
}


def _read_box(box, size):
    """The left, top, right and bottom of a box written as x,y,width,height, cut to the picture."""
    width, height = size
    try:
        x, y, w, h = (int(part) for part in str(box).split(","))
    except ValueError:
        raise ValueError("box must be four whole numbers: x,y,width,height") from None
    left, top = max(0, min(x, width)), max(0, min(y, height))
    right, bottom = max(0, min(x + w, width)), max(0, min(y + h, height))
    if right <= left or bottom <= top:
        raise ValueError(f"box {box!r} does not overlap the {width}x{height} image")
    return left, top, right, bottom


def crop(image, s):
    width, height = image.size
    if s.get("box"):
        return image.crop(_read_box(s["box"], image.size))
    ratio = float(s.get("aspect", 1))
    if ratio <= 0:
        raise ValueError("aspect must be positive, such as 1 for a square")
    if width / height > ratio:
        w, h = max(1, round(height * ratio)), height
    else:
        w, h = width, max(1, round(width / ratio))
    gx, gy = GRAVITY[s.get("gravity", "center")]
    left, top = round((width - w) * gx), round((height - h) * gy)
    return image.crop((left, top, left + w, top + h))


def flip(image, s):
    return ImageOps.mirror(image) if s.get("direction", "horizontal") == "horizontal" else ImageOps.flip(image)


def _border_mask(image, tolerance):
    rgb = _to_8bit(image).convert("RGB")
    border = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
    red, green, blue = ImageChops.difference(rgb, border).split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue).point(
        lambda d: 255 if d > tolerance else 0)


def trim(image, s):
    tolerance = s.get("tolerance", 0)
    if _has_alpha(image):
        alpha = image.convert("RGBA").getchannel("A")
        # A fully opaque alpha channel has no margins to trim by, so fall
        # back to the border colour. Most PNGs are opaque RGBA.
        if alpha.getextrema()[0] > tolerance:
            mask = _border_mask(image, tolerance)
        else:
            mask = alpha.point(lambda a: 255 if a > tolerance else 0)
    else:
        mask = _border_mask(image, tolerance)
    box = mask.getbbox()
    return image.crop(box) if box else image.copy()


def auto_orient(image, s):
    return ImageOps.exif_transpose(image)


def _on_canvas(image, size, color):
    """The picture in the middle of a larger canvas. On a gray one, a gray picture stays gray and keeps its 16 bits."""
    image = _to_rgb(image)
    gray = image.mode in ("1", "L", "LA", "I;16") and len(set(color[:3])) == 1
    at = (size[0] - image.width) // 2, (size[1] - image.height) // 2
    if color[3] < 255 or _has_alpha(image):
        canvas = Image.new("RGBA", size, color)
        canvas.alpha_composite(_to_8bit(image).convert("RGBA"), at)
        canvas = canvas.convert("LA") if gray else canvas
    elif gray:
        canvas = Image.new(image.mode, size, color[0] * 257 if image.mode == "I;16" else color[0])
        canvas.paste(image, at)
    else:
        canvas = Image.new("RGB", size, color[:3])
        canvas.paste(_to_8bit(image).convert("RGB"), at)
    if gray and image.info.get("icc_profile"):
        canvas.info["icc_profile"] = image.info["icc_profile"]
    return canvas


def pad(image, s):
    w, h = image.size
    target_w = int(s.get("width") or 0)
    target_h = int(s.get("height") or 0)
    aspect_str = (s.get("aspect") or "").strip()
    padding = int(s.get("padding", 24))
    if aspect_str:
        try:
            if ":" in aspect_str:
                aw, ah = (float(p) for p in aspect_str.split(":", 1))
                ratio = aw / ah
            else:
                ratio = float(aspect_str)
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError
        except (ValueError, ZeroDivisionError, OverflowError):
            raise ValueError(f"invalid aspect ratio {aspect_str!r}; use e.g. 1:1 or 16:9") from None
        if w / h > ratio:
            target_w, target_h = w, max(h, round(w / ratio))
        else:
            target_w, target_h = max(w, round(h * ratio)), h
    elif target_w or target_h:
        target_w = max(w, target_w or w)
        target_h = max(h, target_h or h)
    else:
        target_w, target_h = w + padding * 2, h + padding * 2
    rgba_color = _color_on(image, _parse_color(s.get("color", "#ffffff")))
    return _on_canvas(image, (target_w, target_h), rgba_color)


# ---------------------------------------------------------------- adjustments

def invert(image, s):
    return _on_color(image, ImageOps.invert)


def grayscale(image, s):
    if _has_alpha(image):
        return image.convert("LA")
    return ImageOps.grayscale(image)


def posterize(image, s):
    return _on_color(image, lambda im: ImageOps.posterize(im, s["bits"]))


def _visible(image):
    """A mask of the pixels that can be seen, or None when all of them can."""
    if not _has_alpha(image):
        return None
    return image.convert("RGBA").getchannel("A").point(lambda a: 255 if a else 0)


def _visible_stat(image, rgb):
    """Statistics for visible pixels, or None if there are no samples."""
    mask = _visible(image)
    if mask is not None and mask.getbbox() is None:
        return None
    return ImageStat.Stat(rgb, mask)


def auto_enhance(image, s):
    mode = s.get("mode", "autocontrast")
    cutoff = float(s.get("cutoff", 1))
    if mode == "equalize":
        return _on_color(image, lambda im: ImageOps.equalize(im, mask=_visible(image)))
    return _on_color(image, lambda im: ImageOps.autocontrast(im, cutoff=cutoff, mask=_visible(image)))


def brightness_contrast(image, s):
    brightness = float(s.get("brightness", 1.0))
    contrast = float(s.get("contrast", 1.0))

    def _op(im):
        if brightness != 1.0:
            im = ImageEnhance.Brightness(im).enhance(brightness)
        if contrast != 1.0:
            # Contrast turns around the average brightness. Hidden pixels must not move it.
            stat = _visible_stat(image, im.convert("L"))
            middle = int((stat.mean[0] if stat else 0) + 0.5)
            im = Image.blend(Image.new("L", im.size, middle).convert(im.mode), im, contrast)
        return im

    return _on_color(image, _op)


def curves(image, s):
    raw = str(s.get("points", "0:0,128:144,255:255"))
    pts = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            x_s, y_s = token.split(":", 1)
            pts.append((max(0, min(255, int(round(float(x_s))))),
                        max(0, min(255, int(round(float(y_s)))))))
        except ValueError:
            raise ValueError(f"invalid curve point {token!r}; expected input:output pairs like 0:0,128:144,255:255") from None
    if len(pts) < 2:
        raise ValueError("curves requires at least two control points")
    pts.sort(key=lambda p: p[0])
    if pts[0][0] > 0:
        pts.insert(0, (0, pts[0][1]))
    if pts[-1][0] < 255:
        pts.append((255, pts[-1][1]))
    lut = [0] * 256
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        span = max(1, x1 - x0)
        for x in range(x0, x1 + 1):
            t = (x - x0) / span
            lut[x] = max(0, min(255, round(y0 + t * (y1 - y0))))
    channel = s.get("channel", "all")
    return _on_rgb(image, lambda rgb: _apply_channel_lut(rgb, lut, channel))


def hue_saturation(image, s):
    hue = float(s.get("hue", 0))
    saturation = float(s.get("saturation", 1.0))

    def _op(rgb):
        out = rgb
        if hue % 360 != 0:
            shift = round((hue / 360.0) * 255) % 256
            h_ch, s_ch, v_ch = out.convert("HSV").split()
            h_ch = h_ch.point(lambda v: (v + shift) % 256)
            out = Image.merge("HSV", (h_ch, s_ch, v_ch)).convert("RGB")
        if saturation != 1.0:
            out = ImageEnhance.Color(out).enhance(saturation)
        return out

    return _on_rgb(image, _op)


def levels(image, s):
    black = int(s.get("black", 0))
    white = int(s.get("white", 255))
    if white <= black:
        raise ValueError("white point must be greater than black point")
    gamma = float(s.get("gamma", 1.0))
    inv_gamma = 1.0 / gamma
    span = white - black
    lut = []
    for v in range(256):
        norm = max(0.0, min(1.0, (v - black) / span))
        lut.append(max(0, min(255, round((norm ** inv_gamma) * 255))))
    channel = s.get("channel", "all")
    return _on_rgb(image, lambda rgb: _apply_channel_lut(rgb, lut, channel))


def _otsu_threshold(gray_image, mask=None):
    hist = gray_image.histogram(mask)[:256]
    total = sum(hist)
    if total == 0:
        return 128
    sum_total = sum(i * hist[i] for i in range(256))
    sum_bg, w_bg, best_var, best_t = 0.0, 0, -1.0, 128
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def threshold(image, s):
    gray = image.convert("L")
    # Otsu returns the top of the darker class, so auto needs one past it;
    # otherwise that whole class lands on the white side.
    cutoff = _otsu_threshold(gray, _visible(image)) + 1 if s.get("auto") else int(s.get("level", 128))
    binary = gray.point(lambda v: 255 if v >= cutoff else 0)
    if _has_alpha(image):
        out = binary.convert("LA")
        out.putalpha(image.convert("RGBA").getchannel("A"))
        return out
    return binary


TINT_PRESETS = {
    "sepia": ("#2b1d0e", "#f6e7cb", "#8b6342"),
    "cyanotype": ("#0b2239", "#eef7ff", "#3b76a8"),
    "warm": ("#23140d", "#fff2df", "#b47042"),
    "cool": ("#101929", "#e9f3ff", "#557fa8"),
}


def tint(image, s):
    preset = s.get("preset", "sepia")
    if preset in TINT_PRESETS:
        black, white, mid = TINT_PRESETS[preset]
    else:
        black = s.get("black", "#2b1d0e")
        white = s.get("white", "#f6e7cb")
        mid = (s.get("mid") or "").strip() or None

    def _op(rgb):
        gray = ImageOps.grayscale(rgb)
        toned = ImageOps.colorize(gray, black=black, white=white, mid=mid)
        return _toned_on(image, toned)

    return _on_rgb(image, _op)


def duotone(image, s):
    return duotone_mod.apply_duotone(image, s, lambda toned: _toned_on(image, toned))


def white_balance(image, s):
    method = s.get("method", "gray-world")
    strength = float(s.get("strength", 1.0))

    def _op(rgb):
        stat = _visible_stat(image, rgb)
        if stat is None:
            return rgb
        if method == "white-patch":
            refs = [max(1.0, float(hi)) for _, hi in stat.extrema]
            target = max(refs)
        else:
            refs = [max(1.0, float(m)) for m in stat.mean]
            target = sum(refs) / 3.0
        gains = [1.0 + strength * ((target / r) - 1.0) for r in refs]
        bands = []
        for band, gain in zip(rgb.split(), gains):
            lut = [max(0, min(255, round(i * gain))) for i in range(256)]
            bands.append(band.point(lut))
        return Image.merge("RGB", bands)

    return _on_rgb(image, _op)


# ---------------------------------------------------------------- filters & colour

def blur(image, s):
    gaussian = ImageFilter.GaussianBlur(s["radius"])
    if not _has_alpha(image):
        return image.filter(gaussian)
    # Weight colours by opacity, or the hidden colour of transparent pixels bleeds into the edges.
    return image.convert("RGBA").convert("RGBa").filter(gaussian).convert("RGBA")


def sharpen(image, s):
    radius = float(s.get("radius", 2.0))
    unsharp = ImageFilter.UnsharpMask(radius=radius, percent=int(s.get("percent", 150)),
                                      threshold=int(s.get("threshold", 3)))
    if not _has_alpha(image):
        return image.filter(unsharp)
    # Continue the visible colours under transparent pixels, or their hidden colour outlines every edge.
    rgba, visible = image.convert("RGBA"), _visible(image)
    rgb = rgba.convert("RGB")
    if visible.getbbox() is None:
        return image.copy()
    nearby = rgba.convert("RGBa").filter(ImageFilter.GaussianBlur(radius)).convert("RGBA")
    # Far from the artwork too little is left of its colour to read, so fade to the average.
    average = Image.new("RGB", rgb.size, tuple(round(v) for v in ImageStat.Stat(rgb, visible).mean))
    under = Image.composite(nearby.convert("RGB"), average, nearby.getchannel("A").point(lambda a: min(255, a * 32)))
    result = Image.composite(Image.composite(rgb, under, visible).filter(unsharp), rgb, visible)
    result.putalpha(rgba.getchannel("A"))
    return result.convert("LA") if image.mode in ("L", "LA") else result


def pixelate(image, s):
    block = max(2, int(s.get("block_size", 12)))
    small = (max(1, image.width // block), max(1, image.height // block))
    if _has_alpha(image):
        image = image.convert("RGBA")  # averaged by visibility, so hidden colours stay hidden
    elif image.mode in ("P", "1"):     # these can only be sampled, not averaged
        image = image.convert("RGB" if image.mode == "P" else "L")
    return image.resize(small, Image.Resampling.BOX).resize(image.size, Image.Resampling.NEAREST)


def _glitch_slices(image, strength, seed):
    """Move strips of random height sideways. What leaves on one side comes back on the other."""
    chance = random.Random(seed)
    result = image.copy()
    top = 0
    while top < image.height:
        bottom = min(image.height, top + max(1, round(image.height * chance.uniform(0.01, 0.12))))
        moves = chance.random() < 0.35 + 0.4 * strength
        by = round(image.width * 0.3 * strength * chance.uniform(-1, 1))
        if moves and by:
            strip = image.crop((0, top, image.width, bottom))
            result.paste(ImageChops.offset(strip, by, 0), (0, top))
        top = bottom
    return result


def _glitch_trail(image, strength, box, copies, direction):
    """Leave copies of one part behind it, the farthest at the back and the part itself in front."""
    rgba = image.convert("RGBA")
    if box:
        left, top, right, bottom = _read_box(box, image.size)
    else:
        w, h = image.size
        visible = rgba.getchannel("A").getbbox() if _has_alpha(image) else None
        left, top, right, bottom = visible or (w // 4, h // 4, max(w // 4 + 1, w * 3 // 4), max(h // 4 + 1, h * 3 // 4))
    part = rgba.crop((left, top, right, bottom))
    across = ("right" in direction) - ("left" in direction)
    down = ("down" in direction) - ("up" in direction)
    # Lift the part out first, so its soft edges are not laid over themselves.
    rgba.paste((0, 0, 0, 0), (left, top, right, bottom))
    steps = [0.4 * strength * copy / copies for copy in range(copies, -1, -1)]
    # On a small picture several copies can land on the same pixels: draw those once.
    for x, y in dict.fromkeys((round(across * far * image.width), round(down * far * image.height)) for far in steps):
        layer = Image.new("RGBA", image.size)
        layer.paste(part, (left + x, top + y))
        rgba.alpha_composite(layer)
    return rgba if _has_alpha(image) else rgba.convert("RGB")


def _slide(channel, by):
    """Move one colour channel sideways and fill the gap with the pixels at its edge."""
    width, height = channel.size
    moved = ImageChops.offset(channel, by, 0)
    edge = 0 if by > 0 else width - 1
    gap = min(abs(by), width)
    filling = channel.crop((edge, 0, edge + 1, height)).resize((gap, height), Image.Resampling.NEAREST)
    moved.paste(filling, (0 if by > 0 else width - gap, 0))
    return moved


def _split_colors(image, by):
    """Move red to the left and blue to the right, and show each wherever it lands."""
    if image.mode != "RGBA":
        red, green, blue = image.split()
        return Image.merge("RGB", (_slide(red, -by), green, _slide(blue, by)))
    # Weigh the colours by their visibility, or colours hidden under transparent pixels would show.
    red, green, blue, alpha = image.convert("RGBa").split()
    shown = ImageChops.lighter(alpha, ImageChops.lighter(_slide(alpha, -by), _slide(alpha, by)))
    return Image.merge("RGBa", (_slide(red, -by), green, _slide(blue, by), shown)).convert("RGBA")


def glitch(image, s):
    strength = s.get("strength", 0.5)
    image = image.convert("RGBA" if _has_alpha(image) else "RGB")
    if s.get("style", "slices") == "trail":
        result = _glitch_trail(image, strength, s.get("box", ""), s.get("copies", 5), s.get("direction", "down-right"))
    else:
        result = _glitch_slices(image, strength, s.get("seed", 1))
    by = round(image.width * s.get("color_split", 1) / 100)
    result = _split_colors(result, by) if by else result
    result.info.pop("icc_profile", None)    # one for grey pictures no longer fits; invoke() puts an RGB one back
    return result



def _tilt_shift_mask(size, shape, focus_x, focus_y, angle, band_width, falloff):
    """Build a smooth 0..255 blur-weight map (0 = sharp focus, 255 = full blur)."""
    w, h = size
    scale = min(1.0, 256.0 / max(w, h))
    mw, mh = max(1, round(w * scale)), max(1, round(h * scale))
    half_band = band_width * 0.5
    inv_falloff = 1.0 / falloff
    buf = bytearray(mw * mh)

    if shape == "linear":
        rad = math.radians(angle)
        nx, ny = -math.sin(rad), math.cos(rad)
        inv_span = 1.0 / max(1.0, abs(w * nx) + abs(h * ny))
        idx = 0
        for y in range(mh):
            py = (((y + 0.5) / mh) - focus_y) * h
            py_ny = py * ny
            for x in range(mw):
                px = (((x + 0.5) / mw) - focus_x) * w
                d = abs(px * nx + py_ny) * inv_span
                t = (d - half_band) * inv_falloff
                if t <= 0.0:
                    buf[idx] = 0
                elif t >= 1.0:
                    buf[idx] = 255
                else:
                    buf[idx] = round((t * t * (3.0 - 2.0 * t)) * 255.0)
                idx += 1
    else:
        idx = 0
        for y in range(mh):
            dy = ((y + 0.5) / mh) - focus_y
            dy2 = dy * dy
            for x in range(mw):
                dx = ((x + 0.5) / mw) - focus_x
                d = math.sqrt(dx * dx + dy2)
                t = (d - half_band) * inv_falloff
                if t <= 0.0:
                    buf[idx] = 0
                elif t >= 1.0:
                    buf[idx] = 255
                else:
                    buf[idx] = round((t * t * (3.0 - 2.0 * t)) * 255.0)
                idx += 1

    mask = Image.frombytes("L", (mw, mh), bytes(buf))
    if (mw, mh) != (w, h):
        mask = mask.resize((w, h), Image.Resampling.BILINEAR)
    return mask


def _progressive_blur(work, blur_map, radius):
    """Blend through progressive blur stages so focus fades naturally without double-image halos."""
    if radius <= 0:
        return work
    if radius <= 1.5:
        stops = (0.0, 1.0)
        radii = (0.0, radius)
    else:
        stops = (0.0, 0.25, 0.6, 1.0)
        radii = (0.0, radius * 0.22, radius * 0.55, radius)

    current = work
    for idx in range(len(stops) - 1):
        s0, s1 = stops[idx], stops[idx + 1]
        blurred = work.filter(ImageFilter.GaussianBlur(radius=radii[idx + 1]))
        span = s1 - s0
        lut = [
            0 if (v / 255.0) <= s0 else (255 if (v / 255.0) >= s1 else round(((v / 255.0) - s0) / span * 255.0))
            for v in range(256)
        ]
        current = Image.composite(blurred, current, blur_map.point(lut))
    return current


def tilt_shift(image, s):
    shape = str(s.get("shape", "linear")).strip().lower()
    if shape not in ("linear", "radial"):
        raise ValueError("shape must be 'linear' or 'radial'")
    focus_x = float(s.get("focus_x", 0.5))
    focus_y = float(s.get("focus_y", 0.5))
    angle = float(s.get("angle", 0.0))
    band_width = float(s.get("band_width", 0.2))
    falloff = float(s.get("falloff", 0.3))
    blur_radius = float(s.get("blur_radius", 8.0))
    saturation = float(s.get("saturation", 1.2))
    contrast = float(s.get("contrast", 1.05))

    if not (0.0 <= focus_x <= 1.0 and 0.0 <= focus_y <= 1.0):
        raise ValueError("focus_x and focus_y must be between 0 and 1")
    if not (-180.0 <= angle <= 180.0):
        raise ValueError("angle must be between -180 and 180 degrees")
    if not (0.0 <= band_width <= 1.0):
        raise ValueError("band_width must be between 0 and 1")
    if not (0.01 <= falloff <= 1.0):
        raise ValueError("falloff must be between 0.01 and 1")
    if not (0.0 <= blur_radius <= 100.0):
        raise ValueError("blur_radius must be between 0 and 100")
    if not (0.0 <= saturation <= 2.0):
        raise ValueError("saturation must be between 0 and 2")
    if not (0.0 <= contrast <= 2.0):
        raise ValueError("contrast must be between 0 and 2")

    blur_map = _tilt_shift_mask(image.size, shape, focus_x, focus_y, angle, band_width, falloff)

    if _has_alpha(image):
        rgba = image.convert("RGBA")
        # Premultiply alpha before blurring so colours hidden behind transparent pixels cannot bleed out.
        blurred_premul = _progressive_blur(rgba.convert("RGBa"), blur_map, blur_radius)
        result = blurred_premul.convert("RGBA")
        if saturation != 1.0 or contrast != 1.0:
            alpha = result.getchannel("A")
            rgb = result.convert("RGB")
            if saturation != 1.0:
                rgb = ImageEnhance.Color(rgb).enhance(saturation)
            if contrast != 1.0:
                rgb = ImageEnhance.Contrast(rgb).enhance(contrast)
            result = rgb.convert("RGBA")
            result.putalpha(alpha)
        result.info.pop("icc_profile", None)
        return result

    if image.mode == "L":
        result = _progressive_blur(image, blur_map, blur_radius)
        if contrast != 1.0:
            result = ImageEnhance.Contrast(result).enhance(contrast)
        return result

    rgb = image.convert("RGB")
    result = _progressive_blur(rgb, blur_map, blur_radius)
    if saturation != 1.0:
        result = ImageEnhance.Color(result).enhance(saturation)
    if contrast != 1.0:
        result = ImageEnhance.Contrast(result).enhance(contrast)
    result.info.pop("icc_profile", None)
    return result


_SRGB_TO_LINEAR_LUT = [(v / 255.0) ** 2.2 for v in range(256)]


def _parse_bloom_tint(raw, image):
    text = str(raw or "").strip()
    if not text:
        return None
    if text.lower() == "transparent":
        raise ValueError("tint must be an opaque hex colour such as #ffaa66")
    try:
        rgb = ImageColor.getrgb(text)
    except ValueError as exc:
        raise ValueError(f"tint must be a valid colour (e.g. #ffaa66), got {text!r}") from exc
    rgb = _color_on(image, rgb)
    return ((rgb[0] / 255.0) ** 2.2, (rgb[1] / 255.0) ** 2.2, (rgb[2] / 255.0) ** 2.2)


def _bloom_mask_lut(threshold, soft_knee):
    knee = soft_knee * 0.5
    lo = threshold - knee
    hi = threshold + knee
    lut = []
    for v in range(256):
        lum = v / 255.0
        if knee <= 1e-6:
            w = 1.0 if lum >= threshold else 0.0
        elif lum <= lo:
            w = 0.0
        elif lum >= hi:
            w = 1.0
        else:
            t = (lum - lo) / (hi - lo)
            w = t * t * (3.0 - 2.0 * t)
        lut.append(w)
    return lut


def _pyramid_blur_f(band_f, radius):
    """Multi-scale float32 linear-light bloom pyramid (core + wide halo, zero 8-bit banding)."""
    if radius <= 0.0 or (band_f.width <= 1 and band_f.height <= 1):
        return band_f
    w, h = band_f.size
    target = max(1.35, radius)
    n_steps = max(1, min(7, math.ceil(math.log2(max(1.5, target)))))
    ratio = target ** (1.0 / n_steps)

    pyramid = [band_f]
    cur = band_f
    scale = 1.0
    for _ in range(n_steps):
        scale *= ratio
        nw = max(1, round(w / scale))
        nh = max(1, round(h / scale))
        if (nw, nh) == cur.size:
            break
        cur = cur.resize((nw, nh), Image.Resampling.BILINEAR)
        pyramid.append(cur)

    if len(pyramid) == 1:
        return band_f

    acc = pyramid[-1]
    for lvl in reversed(pyramid[1:-1]):
        up = acc.resize(lvl.size, Image.Resampling.BILINEAR)
        acc = ImageMath.lambda_eval(lambda a: a["up"] * 0.65 + a["lvl"] * 0.35, up=up, lvl=lvl)
    return acc.resize((w, h), Image.Resampling.BILINEAR)


def _linear_to_srgb_l(band_f):
    return ImageMath.lambda_eval(
        lambda a: a["convert"](
            a["min"](a["max"](a["x"], 0.0), 1.0) ** (1.0 / 2.2) * 255.0 + 0.5,
            "L",
        ),
        x=band_f,
    )


def _composite_bloom_channel(base_f, glow_f):
    """Filmic linear-light glow blend: identity at 0, additive in shadows, smooth rolloff in highlights."""
    return ImageMath.lambda_eval(
        lambda a: 1.0 - (1.0 - a["b"]) / (1.0 + a["max"](a["g"], 0.0)),
        b=base_f,
        g=glow_f,
    )


def bloom(image, s):
    threshold = float(s.get("threshold", 0.75))
    soft_knee = float(s.get("soft_knee", 0.25))
    radius = float(s.get("radius", 18.0))
    intensity = float(s.get("intensity", 0.8))
    halation = float(s.get("halation", 0.0))
    tint_rgb = _parse_bloom_tint(s.get("tint", ""), image)

    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0 and 1")
    if not (0.0 <= soft_knee <= 1.0):
        raise ValueError("soft_knee must be between 0 and 1")
    if not (0.0 <= radius <= 200.0):
        raise ValueError("radius must be between 0 and 200")
    if not (0.0 <= intensity <= 3.0):
        raise ValueError("intensity must be between 0 and 3")
    if not (0.0 <= halation <= 1.0):
        raise ValueError("halation must be between 0 and 1")

    if intensity == 0.0 and halation == 0.0:
        return image.copy()

    mask_lut = _bloom_mask_lut(threshold, soft_knee)
    has_alpha = _has_alpha(image)
    alpha = None
    alpha_f = None

    # Pure grayscale fast path when no colour tint or warm halation is requested
    if image.mode in ("L", "LA") and halation == 0.0 and tint_rgb is None:
        if has_alpha:
            la = image.convert("LA")
            l_band, alpha = la.split()
            alpha_f = alpha.point([v / 255.0 for v in range(256)], mode="F")
        else:
            l_band = image
        base_f = l_band.point(_SRGB_TO_LINEAR_LUT, mode="F")
        mask_f = l_band.point(mask_lut, mode="F")
        if alpha_f is not None:
            hl_f = ImageMath.lambda_eval(lambda a: a["b"] * a["m"] * a["a"], b=base_f, m=mask_f, a=alpha_f)
        else:
            hl_f = ImageMath.lambda_eval(lambda a: a["b"] * a["m"], b=base_f, m=mask_f)
        blurred = _pyramid_blur_f(hl_f, radius)
        glow_f = ImageMath.lambda_eval(lambda a: a["g"] * intensity, g=blurred)
        out_l = _linear_to_srgb_l(_composite_bloom_channel(base_f, glow_f))
        if alpha is not None:
            return Image.merge("LA", (out_l, alpha))
        return out_l

    if has_alpha:
        rgba = image.convert("RGBA")
        r_u8, g_u8, b_u8, alpha = rgba.split()
        rgb = Image.merge("RGB", (r_u8, g_u8, b_u8))
        alpha_f = alpha.point([v / 255.0 for v in range(256)], mode="F")
    else:
        rgb = image.convert("RGB")
        r_u8, g_u8, b_u8 = rgb.split()

    lum_u8 = rgb.convert("L")
    mask_f = lum_u8.point(mask_lut, mode="F")
    if alpha_f is not None:
        mask_f = ImageMath.lambda_eval(lambda a: a["m"] * a["a"], m=mask_f, a=alpha_f)

    rf = r_u8.point(_SRGB_TO_LINEAR_LUT, mode="F")
    gf = g_u8.point(_SRGB_TO_LINEAR_LUT, mode="F")
    bf = b_u8.point(_SRGB_TO_LINEAR_LUT, mode="F")

    hr = ImageMath.lambda_eval(lambda a: a["c"] * a["m"], c=rf, m=mask_f)
    hg = ImageMath.lambda_eval(lambda a: a["c"] * a["m"], c=gf, m=mask_f)
    hb = ImageMath.lambda_eval(lambda a: a["c"] * a["m"], c=bf, m=mask_f)

    glow_r = glow_g = glow_b = None
    if intensity > 0.0:
        if tint_rgb is not None:
            hl_lum = ImageMath.lambda_eval(
                lambda a: a["r"] * 0.2126 + a["g"] * 0.7152 + a["b"] * 0.0722,
                r=hr, g=hg, b=hb,
            )
            bl = _pyramid_blur_f(hl_lum, radius)
            tr, tg, tb = tint_rgb
            glow_r = ImageMath.lambda_eval(lambda a: a["x"] * (intensity * tr), x=bl)
            glow_g = ImageMath.lambda_eval(lambda a: a["x"] * (intensity * tg), x=bl)
            glow_b = ImageMath.lambda_eval(lambda a: a["x"] * (intensity * tb), x=bl)
        else:
            br = _pyramid_blur_f(hr, radius)
            bg = _pyramid_blur_f(hg, radius)
            bb = _pyramid_blur_f(hb, radius)
            glow_r = ImageMath.lambda_eval(lambda a: a["x"] * intensity, x=br)
            glow_g = ImageMath.lambda_eval(lambda a: a["x"] * intensity, x=bg)
            glow_b = ImageMath.lambda_eval(lambda a: a["x"] * intensity, x=bb)

    if halation > 0.0:
        hal_src = ImageMath.lambda_eval(
            lambda a: a["r"] * 0.2126 + a["g"] * 0.7152 + a["b"] * 0.0722,
            r=hr, g=hg, b=hb,
        )
        hal_blur = _pyramid_blur_f(hal_src, radius * 1.15)
        hr_w = halation * 1.35
        hg_w = halation * 0.28
        hb_w = halation * 0.03
        if glow_r is None:
            glow_r = ImageMath.lambda_eval(lambda a: a["h"] * hr_w, h=hal_blur)
            glow_g = ImageMath.lambda_eval(lambda a: a["h"] * hg_w, h=hal_blur)
            glow_b = ImageMath.lambda_eval(lambda a: a["h"] * hb_w, h=hal_blur)
        else:
            glow_r = ImageMath.lambda_eval(lambda a: a["g"] + a["h"] * hr_w, g=glow_r, h=hal_blur)
            glow_g = ImageMath.lambda_eval(lambda a: a["g"] + a["h"] * hg_w, g=glow_g, h=hal_blur)
            glow_b = ImageMath.lambda_eval(lambda a: a["g"] + a["h"] * hb_w, g=glow_b, h=hal_blur)

    out_r = _linear_to_srgb_l(_composite_bloom_channel(rf, glow_r))
    out_g = _linear_to_srgb_l(_composite_bloom_channel(gf, glow_g))
    out_b = _linear_to_srgb_l(_composite_bloom_channel(bf, glow_b))

    if alpha is not None:
        result = Image.merge("RGBA", (out_r, out_g, out_b, alpha))
    else:
        result = Image.merge("RGB", (out_r, out_g, out_b))
    result.info.pop("icc_profile", None)
    return result


# ---------------------------------------------------------------- lens correction

_LENS_FITS = ("fill", "whole", "none")


class _LensCurve:
    """The division model: a point at radius r in the photo (1 = its corner) belongs at r / (1 - k1 r^2 - k2 r^4).

    Positive values push the edges outward, which straightens barrel distortion; negative values pull them in,
    which straightens pincushion distortion. The model stays smooth for strong barrel lenses, where a polynomial
    would fold the corners over.
    """

    SAMPLES = 4096

    def __init__(self, k1, k2):
        self.photo = [i / self.SAMPLES for i in range(self.SAMPLES + 1)]
        self.corrected = []
        for r in self.photo:
            r2 = r * r
            below = 1.0 - k1 * r2 - k2 * r2 * r2
            rising = 1.0 + k1 * r2 + 3.0 * k2 * r2 * r2       # the slope times below squared
            if below <= 0.05 or rising <= 0.05:
                raise ValueError(
                    f"distortion {k1:g} with edge_distortion {k2:g} is too strong: the corrected photo would fold "
                    "over itself near the corners. Use smaller values")
            self.corrected.append(r / below)
        self.reach = self.corrected[-1]

    def forward(self, r):
        """Where a photo radius from 0 to 1 belongs once corrected."""
        position = r * self.SAMPLES
        i = min(int(position), self.SAMPLES - 1)
        t = position - i
        return self.corrected[i] + (self.corrected[i + 1] - self.corrected[i]) * t

    def back(self, u):
        """The photo radius that belongs at corrected radius u; past the photo it keeps going outward."""
        if u >= self.reach:
            return 1.0 + (u - self.reach)
        i = bisect.bisect_right(self.corrected, u) - 1
        low, high = self.corrected[i], self.corrected[i + 1]
        return self.photo[i] + (u - low) / (high - low) / self.SAMPLES


def _lens_border_radii(width, height, count=720):
    """The edge of the frame all around the centre, as radii where 1 is a corner."""
    cx, cy = width / 2.0, height / 2.0
    half_diagonal = math.hypot(cx, cy)
    edges = [1.0]  # The angular samples can miss the exact corners.
    for i in range(count):
        angle = 2.0 * math.pi * i / count
        dx, dy = abs(math.cos(angle)), abs(math.sin(angle))
        reach = min(cx / dx if dx > 1e-12 else float("inf"), cy / dy if dy > 1e-12 else float("inf"))
        edges.append(min(1.0, reach / half_diagonal))
    return edges


def _lens_zoom(width, height, curve, fit):
    """How much to enlarge the corrected photo: fill leaves no empty edges, whole keeps all of the photo."""
    if fit == "none":
        return 1.0
    ratios = [b / curve.forward(b) for b in _lens_border_radii(width, height)]
    return max(ratios) if fit == "fill" else min(ratios)


def _lens_mesh(width, height, margin, curve, zoom, scale, step):
    """Quads that take each output cell from where its corners are in the photo (with margin on each side)."""
    cx, cy = width / 2.0, height / 2.0
    half_diagonal = math.hypot(cx, cy)
    xs = list(range(0, width, step)) + [width]
    ys = list(range(0, height, step)) + [height]

    def source(x, y):
        dx, dy = (x - cx) / zoom, (y - cy) / zoom
        u = math.hypot(dx, dy) / half_diagonal
        f = (curve.back(u) / u if u > 1e-12 else 1.0) * scale
        return cx + dx * f + margin, cy + dy * f + margin

    rows = [[source(x, y) for x in xs] for y in ys]
    mesh = []
    for j in range(len(ys) - 1):
        top, bottom = rows[j], rows[j + 1]
        for i in range(len(xs) - 1):
            ul, ur, ll, lr = top[i], top[i + 1], bottom[i], bottom[i + 1]
            mesh.append(((xs[i], ys[j], xs[i + 1], ys[j + 1]),
                         (ul[0], ul[1], ll[0], ll[1], lr[0], lr[1], ur[0], ur[1])))
    return mesh


def _extend_edges(band, margin):
    """Repeat the outermost pixels outwards, so sampling just past the edge finds the edge colour."""
    width, height = band.size
    out = Image.new(band.mode, (width + 2 * margin, height + 2 * margin))
    out.paste(band, (margin, margin))
    out.paste(band.crop((0, 0, width, 1)).resize((width, margin)), (margin, 0))
    out.paste(band.crop((0, height - 1, width, height)).resize((width, margin)), (margin, margin + height))
    tall = height + 2 * margin
    out.paste(out.crop((margin, 0, margin + 1, tall)).resize((margin, tall)), (0, 0))
    out.paste(out.crop((margin + width - 1, 0, margin + width, tall)).resize((margin, tall)), (margin + width, 0))
    return out


def lens_correction(image, s):
    k1 = float(s.get("distortion", 0.0))
    k2 = float(s.get("edge_distortion", 0.0))
    red = float(s.get("red_fringe", 0.0))
    blue = float(s.get("blue_fringe", 0.0))
    fit = str(s.get("fit", "fill"))
    for name, value, limit in (("distortion", k1, 0.5), ("edge_distortion", k2, 0.5),
                               ("red_fringe", red, 2.0), ("blue_fringe", blue, 2.0)):
        if not math.isfinite(value) or not -limit <= value <= limit:
            raise ValueError(f"{name} must be between {-limit:g} and {limit:g}, got {value:g}")
    if fit not in _LENS_FITS:
        raise ValueError(f"fit must be one of {', '.join(_LENS_FITS)}, got {fit!r}")

    if image.mode not in ("L", "LA", "RGB", "RGBA"):
        image = image.convert("RGBA" if _has_alpha(image) else "RGB")
    elif image.mode in ("RGB", "L") and _has_alpha(image):
        image = image.convert("RGBA" if image.mode == "RGB" else "LA")
    gray = image.mode in ("L", "LA")
    if gray:
        red = blue = 0.0                     # one gray layer has no colour fringes to line up
    if k1 == 0.0 and k2 == 0.0 and red == 0.0 and blue == 0.0:
        return image.copy()

    width, height = image.size
    curve = _LensCurve(k1, k2)
    zoom = _lens_zoom(width, height, curve, fit)
    half_diagonal = math.hypot(width / 2.0, height / 2.0)
    # Colour layers may reach a little past the edge; there they repeat the edge instead of turning black.
    margin = 2 + math.ceil(half_diagonal * max(abs(red), abs(blue)) / 100.0 * 1.5)
    step = max(4, math.ceil(max(width, height) / 256))

    alpha_mode = image.mode in ("LA", "RGBA")
    # Premultiplied, so colours hidden under transparent pixels do not bleed into the edges.
    work = image.convert({"LA": "La", "RGBA": "RGBa"}.get(image.mode, image.mode))
    bands = work.split()
    meshes = {}

    def resample(band, scale):
        if scale not in meshes:
            meshes[scale] = _lens_mesh(width, height, margin, curve, zoom, scale, step)
        return _extend_edges(band, margin).transform(
            (width, height), Image.Transform.MESH, meshes[scale], Image.Resampling.BICUBIC)

    if gray:
        scales = [1.0] * len(bands)
    else:
        # A layer that is too large by red_fringe percent is read that much further out, which shrinks it back.
        scales = [1.0 + red / 100.0, 1.0, 1.0 + blue / 100.0] + [1.0] * (len(bands) - 3)
    moved = [resample(band, scale) for band, scale in zip(bands, scales)]
    result = Image.merge(work.mode, moved).convert(image.mode)

    # Where the corrected frame reaches past the photo there is nothing to show: make it transparent.
    inside = Image.new("L", (width, height), 255).transform(
        (width, height), Image.Transform.MESH,
        _lens_mesh(width, height, 0, curve, zoom, 1.0, step), Image.Resampling.NEAREST, fillcolor=0)
    if inside.getextrema()[0] < 255:
        if not alpha_mode:
            result = result.convert("LA" if gray else "RGBA")
        alpha = ImageChops.multiply(result.getchannel("A"), inside)
        result.putalpha(alpha)
    result.info.pop("icc_profile", None)
    return result


def vignette(image, s):
    strength = float(s.get("strength", 0.5))
    radius = float(s.get("radius", 0.85))
    if strength <= 0:
        return image.copy()

    def _op(rgb):
        grad = Image.radial_gradient("L").resize(rgb.size, Image.Resampling.BILINEAR)
        # radial_gradient is 0 at center, 255 at edges -> build falloff mask
        start = max(0.0, min(0.99, radius * 0.55))

        def _curve(v):
            d = v / 255.0
            if d <= start:
                return 0
            t = min(1.0, (d - start) / max(0.01, 1.0 - start))
            return round((t * t) * strength * 255)

        mask = grad.point(_curve)
        dark = Image.new("RGB", rgb.size, (0, 0, 0))
        return Image.composite(dark, rgb, mask)

    return _on_rgb(image, _op)


INTENTS = {
    "perceptual": ImageCms.Intent.PERCEPTUAL,
    "relative": ImageCms.Intent.RELATIVE_COLORIMETRIC,
    "saturation": ImageCms.Intent.SATURATION,
    "absolute": ImageCms.Intent.ABSOLUTE_COLORIMETRIC,
}


def convert_profile(image, s):
    target_name = s.get("target", "srgb")
    intent = INTENTS[s.get("intent", "perceptual")]
    icc = image.info.get("icc_profile")
    src_profile = (ImageCms.ImageCmsProfile(io.BytesIO(icc)) if icc else
                   ImageCms.createProfile("LAB" if image.mode == "LAB" else "sRGB"))
    lab = target_name == "lab"
    dst_profile = ImageCms.createProfile("LAB" if lab else "sRGB")
    if _has_alpha(image):
        image = image.convert("RGBA")
        if lab and image.getchannel("A").getextrema()[0] < 255:
            raise ValueError("LAB cannot store transparency. Flatten the image first or choose sRGB.")
    elif image.mode != "LAB" and not (icc and image.mode in ("L", "CMYK")):
        image = image.convert("RGB")
    mode = "LAB" if lab else "RGBA" if image.mode == "RGBA" else "RGB"
    result = ImageCms.profileToProfile(image, src_profile, dst_profile, renderingIntent=intent, outputMode=mode)
    if result.info.get("icc_profile"):
        result.info["icc_profile"] = _undated_profile(result.info["icc_profile"])
    return result


def _undated_profile(profile):
    """A profile built here is stamped with the current time; give it one fixed date, 2000-01-01."""
    return profile[:24] + struct.pack(">6H", 2000, 1, 1, 0, 0, 0) + profile[36:]


# ---------------------------------------------------------------- composite & typeset

def _round_corners(image, radius):
    rgba = _to_8bit(image).convert("RGBA")
    mask = Image.new("L", rgba.size, 255)
    across = min(2 * radius, *rgba.size)
    side = (across + 1) // 2
    # Pillow draws curves without smoothing. Draw one corner large and shrink it, so its edge has soft steps.
    fine = 8
    corner = Image.new("L", (side * fine, side * fine), 0)
    ImageDraw.Draw(corner).ellipse([0, 0, across * fine - 1, across * fine - 1], fill=255)
    corner = corner.reduce(fine)
    right, bottom = rgba.width - side, rgba.height - side
    for at, turned in (((0, 0), corner), ((right, 0), ImageOps.mirror(corner)),
                       ((0, bottom), ImageOps.flip(corner)), ((right, bottom), ImageOps.flip(ImageOps.mirror(corner)))):
        mask.paste(turned, at)
    rgba.putalpha(ImageChops.darker(rgba.getchannel("A"), mask))
    return rgba.convert("LA") if image.mode in ("1", "L", "LA", "I;16") else rgba


def border(image, s):
    bw = int(s.get("width", 16))
    radius = int(s.get("radius", 0))
    rgba_color = _color_on(image, _parse_color(s.get("color", "#ffffff")))
    src = image
    if radius > 0:
        src = _round_corners(src, radius)
    if bw <= 0:
        return src
    canvas = _on_canvas(src, (src.width + bw * 2, src.height + bw * 2), rgba_color)
    return _round_corners(canvas, radius) if radius > 0 else canvas


def _plain_text(text):
    """Write tabs and other odd spaces as a space and drop invisible marks: the built-in font shows a box for them."""
    kept = []
    for char in unicodedata.normalize("NFC", text.replace("\r\n", "\n")):
        kind = unicodedata.category(char)
        if char == "\t" or kind == "Zs":
            char = " "
        elif char in "\r\v\f\x85" or kind in ("Zl", "Zp"):
            char = "\n"
        elif kind == "Cf" or "\ufe00" <= char <= "\ufe0f":  # the last ones only pick a style, as after an emoji
            char = ""
        kept.append(char)
    return "".join(kept)


def _wrap(text, font, width):
    """Break lines between words where they would be wider than this."""
    lines = []
    for line in text.split("\n"):
        words = line.split(" ")
        current = words[0]
        for word in words[1:]:
            if font.getlength(f"{current} {word}") <= width:
                current += " " + word
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return "\n".join(lines)


def _fit_text(text, size, stroke, room, gx, angle=0):
    """Lay out text so that all of it shows: as asked if it fits, else on more lines, else smaller too."""
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    font = _text_font(size, text)
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    longest = min(room[0] / cos, room[1] / sin if sin else math.inf)
    widths = [longest * part for part in ((1, 0.8, 0.6, 0.4) if angle else (1,))]  # slanted lines need more room
    asked = size
    while size >= min(6, asked):
        font = font.font_variant(size=size)
        edge = max(1, round(stroke * size / asked)) if stroke else 0
        for lines in dict.fromkeys([text] + [_wrap(text, font, width - 2 * edge) for width in widths]):
            style = {"font": font, "stroke_width": edge}
            if lines != text:
                style["align"] = "left" if gx == 0 else "right" if gx == 1 else "center"
            box = draw.multiline_textbbox((0, 0), lines, **style)
            w, h = box[2] - box[0], box[3] - box[1]
            if w * cos + h * sin <= room[0] and w * sin + h * cos <= room[1]:
                return lines, style, tuple(round(v) for v in box)
        size = min(size - 1, int(size * 0.95))
    raise ValueError("the text is too long to be readable on this picture. Use a shorter text or a larger picture")


def _place(side, length, margin, gravity):
    """Where text or an overlay starts along one side. The margin gives way before it does."""
    return min(margin, max(0, side - length) // 2) + round(max(0, side - length - 2 * margin) * gravity)


def _text_room(side, margin):
    return max(side - 2 * margin, side // 2)


def composite_text(image, s):
    text = _plain_text(str(s.get("text", "Sample text")))
    size = int(s.get("size", 32))
    fill = _color_on(image, _parse_color(s.get("color", "#ffffff")))
    stroke_w = int(s.get("stroke_width", 2))
    stroke_fill = _color_on(image, _parse_color(s.get("stroke_color", "#000000")))
    margin = int(s.get("margin", 20))
    gx, gy = GRAVITY[s.get("position", "bottom")]

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    room = _text_room(base.width, margin), _text_room(base.height, margin)
    text, style, bbox = _fit_text(text, size, stroke_w, room, gx)
    x = _place(base.width, bbox[2] - bbox[0], margin, gx) - bbox[0]
    y = _place(base.height, bbox[3] - bbox[1], margin, gy) - bbox[1]
    draw.multiline_text((x, y), text, fill=fill, stroke_fill=stroke_fill if stroke_w else None, **style)
    out = Image.alpha_composite(base, overlay)
    return out if _has_alpha(image) else out.convert("RGB")


def watermark(image, s):
    text = _plain_text(str(s.get("text", "WATERMARK")))
    opacity = float(s.get("opacity", 0.35))
    size = int(s.get("size", 28))
    r, g, b, _ = _color_on(image, _parse_color(s.get("color", "#ffffff")))
    fill = (r, g, b, max(1, min(255, round(opacity * 255))))
    placement = s.get("placement", "bottom-right")

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if placement == "tiled":
        text, style, bbox = _fit_text(text, size, 0, base.size, 0.5, angle=30)
        gap = round(style["font"].size)
        tile = Image.new("RGBA", (max(1, bbox[2] - bbox[0]) + gap * 2, max(1, bbox[3] - bbox[1]) + gap * 2), (0, 0, 0, 0))
        ImageDraw.Draw(tile).multiline_text((gap - bbox[0], gap - bbox[1]), text, fill=fill, **style)
        tile = tile.rotate(30, expand=True, resample=Image.Resampling.BICUBIC)
        # Center a tile that is larger than the picture: its corners are empty.
        left, top = (min(0, side - length) // 2 for side, length in zip(base.size, tile.size))
        for y in range(top, base.height, tile.height):
            for x in range(left, base.width, tile.width):
                overlay.paste(tile, (x, y))
    else:
        margin = max(12, size // 2)
        gx, gy = GRAVITY[placement]
        room = _text_room(base.width, margin), _text_room(base.height, margin)
        text, style, bbox = _fit_text(text, size, 0, room, gx)
        x = _place(base.width, bbox[2] - bbox[0], margin, gx) - bbox[0]
        y = _place(base.height, bbox[3] - bbox[1], margin, gy) - bbox[1]
        draw.multiline_text((x, y), text, fill=fill, **style)

    out = Image.alpha_composite(base, overlay)
    return out if _has_alpha(image) else out.convert("RGB")


def _read_text(path):
    """The text of a file. PowerShell and Notepad also save UTF-16, and older programs Windows-1252."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def typeset_text_image(text_path, s, output_dir):
    text = _plain_text(_read_text(text_path)).strip() or " "
    size = int(s.get("size", 36))
    fg = _parse_color(s.get("color", "#111111"))
    bg = _parse_color(s.get("background", "#ffffff"))
    pad_px = int(s.get("padding", 32))
    align = s.get("align", "left")

    font = _text_font(size, text)
    scratch = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    # Center and right alignment report float extents; the canvas needs ints.
    bbox = tuple(round(v) for v in scratch.multiline_textbbox((0, 0), text, font=font, align=align))
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    w, h = tw + pad_px * 2, th + pad_px * 2
    use_alpha = bg[3] < 255
    canvas = Image.new("RGBA" if use_alpha else "RGB", (w, h), bg if use_alpha else bg[:3])
    draw = ImageDraw.Draw(canvas)
    draw.multiline_text((pad_px - bbox[0], pad_px - bbox[1]), text, font=font,
                        fill=fg if use_alpha else fg[:3], align=align)
    return _save(canvas, output_dir, fmt="png", name="text")


# ---------------------------------------------------------------- analysis

def analyze_histogram(image, output_dir):
    rgb = image.convert("RGB")
    stat = _visible_stat(image, rgb)  # colours hidden behind transparent pixels are not part of the picture
    if stat is None:
        raise ValueError("the image is fully transparent, so it has no colours to measure")
    raw = stat.h
    channels = {}
    for idx, name in enumerate(("red", "green", "blue")):
        channels[name] = {
            "histogram": raw[idx * 256:(idx + 1) * 256],
            "mean": round(stat.mean[idx], 3),
            "median": stat.median[idx],
            "stddev": round(stat.stddev[idx], 3),
            "min": stat.extrema[idx][0],
            "max": stat.extrema[idx][1],
        }
    data = {"width": image.width, "height": image.height, "mode": image.mode, "channels": channels}
    path = os.path.join(output_dir, "histogram.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"path": path, "format": "json", "props": {"channels": ["red", "green", "blue"],
                                                      "mean_rgb": [channels[c]["mean"] for c in ("red", "green", "blue")]}}


def analyze_palette(image, s, output_dir):
    n_colors = int(s.get("colors", 6))
    rgb = image.convert("RGBA" if _has_alpha(image) else "RGB")
    # Downscale very large images for fast median-cut quantisation.
    if max(rgb.size) > 512:
        rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
    if rgb.mode == "RGBA":
        # Fully transparent pixels are not part of the picture, whatever colour they store.
        data = rgb.tobytes()
        visible = b"".join(data[i:i + 3] for i in range(0, len(data), 4) if data[i + 3])
        if not visible:
            raise ValueError("the image is fully transparent, so it has no colours to extract")
        rgb = Image.frombytes("RGB", (len(visible) // 3, 1), visible)
    quant = rgb.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
    pal = quant.getpalette() or []
    counts = sorted(quant.getcolors(maxcolors=256) or [], reverse=True)
    total = max(1, sum(c for c, _ in counts))
    swatches = []
    for count, idx in counts[:n_colors]:
        r, g, b = pal[idx * 3:idx * 3 + 3]
        swatches.append({
            "hex": f"#{r:02x}{g:02x}{b:02x}",
            "rgb": [r, g, b],
            "share": round(count / total, 4),
        })
    payload = {"colors": swatches, "count": len(swatches)}
    path = os.path.join(output_dir, "palette.palette")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return {"path": path, "format": "palette", "props": {"count": len(swatches),
                                                         "colors": [c["hex"] for c in swatches]}}


def _split_paths(value):
    """Prefer the shortest existing name that leaves a valid list, including empty slots."""
    pieces = value.split(",")
    count = len(pieces)

    def name(start, end):
        return ",".join(pieces[start:end]).strip()

    def file_end(start, ends):
        for end in ends:
            path = name(start, end)
            if not path or os.path.isfile(path):
                return end

    # Build valid suffixes backwards. Try the nearest boundary first, as in the original list.
    whole = {count: count}
    for start in reversed(range(count)):
        end = file_end(start, reversed(whole))
        if end:
            whole[start] = end

    paths, start = [], 0
    while start < count:
        end = whole.get(start) or file_end(start, range(start + 1, count + 1))
        if not end:
            # Report the first missing name, without splitting an existing folder at a dot.
            limit = next(e for e in reversed(whole) if e > start)
            folder = os.path.dirname(name(start, limit))
            first = start + (folder.count(",") if folder and os.path.isdir(folder) else 0)
            end = next((e for e in range(first + 1, limit)
                        if os.path.splitext(pieces[e - 1].strip())[1][1:].isalnum()), limit)
            paths.append(name(start, end))
            break
        if path := name(start, end):
            paths.append(path)
        start = end
    return paths


def composite_grid(image, s):
    cols = max(1, int(s.get("columns", 2)))
    rows = max(1, int(s.get("rows", 2)))
    gap = max(0, int(s.get("gap", 8)))
    tile_w = max(32, int(s.get("tile_width", 240)))
    bg = _parse_color(s.get("background", "#ffffff"))
    extras = _split_paths(str(s.get("extra_images") or ""))
    if len(extras) + 1 > cols * rows:
        needed = -(-(len(extras) + 1) // cols)
        room = f"rows {needed}" if needed <= 12 else "more columns, or make several grids"
        raise ValueError(f"{len(extras) + 1} images do not fit a grid of {cols} columns and {rows} rows. Use {room}")
    sources = [image] + [_to_8bit(ImageOps.exif_transpose(_open({"path": p}))) for p in extras]
    ratio = image.height / max(1, image.width)
    tile_h = max(16, round(tile_w * ratio))
    canvas_w = cols * tile_w + max(0, cols - 1) * gap
    canvas_h = rows * tile_h + max(0, rows - 1) * gap
    use_alpha = bg[3] < 255 or any(_has_alpha(im) for im in sources)
    profiles = {_rgb_profile(im) for im in sources}
    if len(profiles) == 1:      # the grid keeps this one
        bg = _color_on(image, bg)
    canvas = Image.new("RGBA" if use_alpha else "RGB", (canvas_w, canvas_h), bg if use_alpha else bg[:3])
    if len(profiles) == 1 and None not in profiles:
        canvas.info["icc_profile"] = profiles.pop()
    total = cols * rows
    for idx in range(total):
        src = sources[idx % len(sources)]
        fitted = ImageOps.fit(src.convert("RGBA" if use_alpha else "RGB"), (tile_w, tile_h),
                              method=Image.Resampling.LANCZOS)
        r_i, c_i = divmod(idx, cols)
        x = c_i * (tile_w + gap)
        y = r_i * (tile_h + gap)
        if use_alpha:
            canvas.alpha_composite(fitted, (x, y))
        else:
            canvas.paste(fitted, (x, y))
    return canvas


def _write_tile(archive, name, tile, fmt, resolution=None):
    buf = io.BytesIO()
    options = _profile_options(tile, fmt)
    if resolution and fmt != "webp":
        options["dpi"] = resolution
    _for_export(tile, fmt).save(buf, fmt.upper(), **options)
    info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
    archive.writestr(info, buf.getvalue())


def geometry_slice(image, s, output_dir, resolution=None):
    cols = max(1, int(s.get("columns", 2)))
    rows = max(1, int(s.get("rows", 2)))
    fmt = str(s.get("format", "png")).lower()
    ext = "jpg" if fmt == "jpeg" else fmt
    out = os.path.join(output_dir, "tiles.zip")
    w, h = image.size
    if cols > w or rows > h:
        raise ValueError(f"A {cols}x{rows} grid exceeds the {w}x{h} image. Each tile needs at least one pixel.")
    tiles = []
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r_i in range(rows):
            y0 = round(r_i * h / rows)
            y1 = round((r_i + 1) * h / rows)
            for c_i in range(cols):
                x0 = round(c_i * w / cols)
                x1 = round((c_i + 1) * w / cols)
                tile = image.crop((x0, y0, x1, y1))
                name = f"tile_r{r_i + 1}_c{c_i + 1}.{ext}"
                _write_tile(zf, name, tile, fmt, resolution)
                tiles.append({"file": name, "row": r_i + 1, "col": c_i + 1, "width": tile.width, "height": tile.height})
        info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
        zf.writestr(info, json.dumps({"columns": cols, "rows": rows, "tiles": tiles}, indent=2).encode("utf-8"))
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "count": len(tiles), "columns": cols, "rows": rows,
                      "bytes": os.path.getsize(out)}}


def web_icon_set(image, s, output_dir):
    image = _to_8bit(image)
    if _has_alpha(image) and image.mode not in ("LA", "RGBA"):
        image = image.convert("LA" if image.mode in ("1", "L") else "RGBA")
    logo = _optimize_color_mode_losslessly(image).convert("RGBA")
    background = _parse_color(s.get("background", "transparent"))
    padding = s.get("padding", 0)
    pngs = {16: "favicon-16x16.png", 32: "favicon-32x32.png", 180: "apple-touch-icon.png",
            192: "android-chrome-192x192.png", 512: "android-chrome-512x512.png"}
    icons = {}
    for size in (*pngs, 48):
        side = size - 2 * round(size * padding / 100)
        dimensions = tuple(max(1, round(d * side / max(logo.size))) for d in logo.size)
        fitted = logo.resize(dimensions, Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (size, size), background)
        canvas.alpha_composite(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
        icons[size] = canvas

    out = os.path.join(output_dir, "icons.zip")
    with zipfile.ZipFile(out, "w") as archive:
        def write(name, icon, fmt, **options):
            buf = io.BytesIO()
            icon.save(buf, fmt, **options)
            archive.writestr(zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0)), buf.getvalue())

        for size, name in pngs.items():
            write(name, icons[size], "PNG")
        write("favicon.ico", icons[48], "ICO", sizes=[(16, 16), (32, 32), (48, 48)],
              append_images=[icons[16], icons[32]])
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "count": len(pngs) + 1, "bytes": os.path.getsize(out)}}


def _playback_frames(im, max_frames):
    """Keep a separate APNG poster out of both playback timing and pixel compositing."""
    from PIL.PngImagePlugin import Blend, Disposal

    first = 1 if getattr(im, "default_image", False) else 0
    total = getattr(im, "n_frames", 1)
    stop = min(total, first + max_frames) if max_frames > 0 else total
    if not first:
        for index in range(stop):
            im.seek(index)
            yield im
        return

    # Pillow would blend the first frame over the poster. Decode each patch as
    # source pixels and apply it to a transparent canvas in playback order.
    canvas = Image.new("RGBA", im.size)
    for index in range(first, stop):
        im.seek(index)
        box, blend = im.dispose_extent, im.blend_op
        im.blend_op = Blend.OP_SOURCE
        patch = _to_8bit(im.crop(box)).convert("RGBA")
        previous = canvas.crop(box) if im.dispose_op == Disposal.OP_PREVIOUS else None
        if blend == Blend.OP_OVER:
            canvas.alpha_composite(patch, dest=box[:2])
        else:
            canvas.paste(patch, box)
        if "exif" in im.info:
            canvas.info["exif"] = im.info["exif"]
        yield canvas
        if previous is not None:
            canvas.paste(previous, box)
        elif im.dispose_op == Disposal.OP_BACKGROUND:
            canvas.paste((0, 0, 0, 0), box)


def animated_extract_frames(inp_path, s, output_dir):
    fmt = str(s.get("format", "png")).lower()
    max_frames = int(s.get("max_frames", 0))
    out = os.path.join(output_dir, "frames.zip")
    frames = []
    with _reading(inp_path) as im, zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, source in enumerate(_playback_frames(im, max_frames)):
            frame = _to_8bit(ImageOps.exif_transpose(source)).convert("RGBA")
            duration = int(im.info.get("duration", 100))
            buf = io.BytesIO()
            frame.save(buf, fmt.upper())
            name = f"frame_{idx + 1:04d}.{fmt}"
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            zf.writestr(info, buf.getvalue())
            frames.append({"file": name, "index": idx, "duration_ms": duration,
                           "width": frame.width, "height": frame.height})
        info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
        zf.writestr(info, json.dumps({"frame_count": len(frames), "frames": frames}, indent=2).encode("utf-8"))
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "frame_count": len(frames), "bytes": os.path.getsize(out)}}


def _in_colors_of(layer, base):
    """The layer in the colour space of the picture it is put on, whose profile the result keeps."""
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    own, wanted = _rgb_profile(layer) or srgb, _rgb_profile(base) or srgb
    rgba = _to_rgb(layer).convert("RGBA")
    if own == wanted:
        return rgba
    try:
        own, wanted = (ImageCms.ImageCmsProfile(io.BytesIO(profile)) for profile in (own, wanted))
        colors = ImageCms.profileToProfile(rgba.convert("RGB"), own, wanted)
    except (ImageCms.PyCMSError, OSError):
        return rgba         # a damaged profile says nothing about the colours
    colors.putalpha(rgba.getchannel("A"))
    return colors


def _color_on(image, color):
    """The numbers that show a chosen colour, which is meant as sRGB, on a picture whose profile the result keeps."""
    return _in_colors_of(Image.new("RGBA", (1, 1), color), image).getpixel((0, 0))


def _toned_on(image, toned):
    """The same for a picture made of chosen colours. Pillow gave it the profile of the original, which does not fit them."""
    toned.info.pop("icc_profile", None)
    return _in_colors_of(toned, image).convert("RGB")


def composite_overlay(image, s):
    ov_path = str(s.get("overlay_path") or "").strip()
    pos = str(s.get("position", "bottom-right"))
    scale_frac = float(s.get("scale", 0.25))
    opacity = max(0.0, min(1.0, float(s.get("opacity", 0.85))))
    margin = int(s.get("margin", 16))

    base = image.convert("RGBA")
    if ov_path:
        with _reading(ov_path) as ov_im:
            ov = _in_colors_of(_to_8bit(ImageOps.exif_transpose(ov_im)), image)
    else:
        ov = base.copy()
    target_w = max(1, int(round(base.width * scale_frac)))
    target_h = max(1, int(round(ov.height * (target_w / max(1, ov.width)))))
    if scale_frac <= 1 and target_h > base.height:      # as wide as asked, a tall logo would be cut off
        target_w, target_h = max(1, round(target_w * base.height / target_h)), base.height
    ov = ov.resize((target_w, target_h), Image.Resampling.LANCZOS)
    if opacity < 1.0:
        alpha = ov.getchannel("A").point(lambda a: int(round(a * opacity)))
        ov.putalpha(alpha)
    if pos == "center":
        x = round((base.width - ov.width) / 2)
        y = round((base.height - ov.height) / 2)
    else:
        gx, gy = GRAVITY.get(pos, (1.0, 1.0))
        x, y = _place(base.width, ov.width, margin, gx), _place(base.height, ov.height, margin, gy)
    base.alpha_composite(ov, (x, y))
    return base if _has_alpha(image) else base.convert("RGB")


def composite_blend(image, s):
    top_path = str(s.get("top_path") or "").strip()
    mode = str(s.get("mode", "multiply")).lower()
    opacity = max(0.0, min(1.0, float(s.get("opacity", 0.5))))

    base = image.convert("RGB")
    if top_path:
        with _reading(top_path) as top_im:
            layer = _in_colors_of(_to_8bit(ImageOps.exif_transpose(top_im)), image).resize(base.size, Image.Resampling.LANCZOS)
            top = layer.convert("RGB")
    else:
        top = base.copy()

    if mode == "multiply":
        blended = ImageChops.multiply(base, top)
    elif mode == "screen":
        blended = ImageChops.screen(base, top)
    elif mode == "overlay":
        blended = ImageChops.overlay(base, top)
    elif mode == "difference":
        blended = ImageChops.difference(base, top)
    elif mode == "darken":
        blended = ImageChops.darker(base, top)
    elif mode == "lighten":
        blended = ImageChops.lighter(base, top)
    elif mode == "add":
        blended = ImageChops.add(base, top)
    else:
        raise ValueError(f"unsupported blend mode: {mode}")

    out = Image.blend(base, blended, opacity)
    if top_path:
        out = Image.composite(out, base, layer.getchannel("A"))
    if _has_alpha(image):
        rgba = out.convert("RGBA")
        rgba.putalpha(image.convert("RGBA").getchannel("A"))
        return rgba
    return out


def composite_mask(image, s):
    mask_path = str(s.get("mask_path") or "").strip()
    invert_mask = bool(s.get("invert", False))
    rgba = image.convert("RGBA")
    if mask_path:
        with _reading(mask_path) as m_im:
            mask = _to_8bit(ImageOps.exif_transpose(m_im))
            if _has_alpha(mask):  # transparent parts of the mask hide the picture, whatever colour they store
                mask = Image.alpha_composite(Image.new("RGBA", mask.size, "black"), mask.convert("RGBA"))
            mask = mask.convert("L").resize(rgba.size, Image.Resampling.LANCZOS)
    else:
        mask = Image.new("L", rgba.size, 0)
        pad_x = max(1, rgba.width // 10)
        pad_y = max(1, rgba.height // 10)
        ImageDraw.Draw(mask).ellipse([pad_x, pad_y, rgba.width - pad_x, rgba.height - pad_y], fill=255)
    if invert_mask:
        mask = ImageOps.invert(mask)
    rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), mask))  # what was transparent stays transparent
    return rgba


def channel_pack(inputs):
    """Copy one gray map into each channel. Maps are data, so nothing is resized or colour managed."""
    maps = {}
    for name in ("red", "green", "blue", "alpha"):
        if not inputs.get(name):  # only alpha is optional
            continue
        image = ImageOps.exif_transpose(_open(inputs[name], require_single_frame=True))
        if image.mode in ("I", "F"):  # no fixed white point, and Pillow would clip the values
            raise ValueError(f"the {name} map has 32-bit samples; save it as an 8-bit or 16-bit image first")
        maps[name] = _to_rgb(_to_8bit(image)).convert("L")
        if maps[name].size != maps["red"].size:
            raise ValueError("the {} map is {}x{} but the red map is {}x{}; all maps must be the same size".format(
                name, *maps[name].size, *maps["red"].size))
    packed = Image.merge("RGBA" if "alpha" in maps else "RGB", list(maps.values()))
    packed.info.clear()  # merge copies the red map's profile and transparent colour
    return packed


def _natural_name_key(name):
    parts = re.split(r"([0-9]+)", name)  # every second part is a number
    return ([int(part) if i % 2 else part for i, part in enumerate(parts)], name)


def _load_frames_from_zip(zip_path):
    frames = []
    img_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted((n for n in zf.namelist() if not n.endswith("/") and n.lower().endswith(img_exts)),
                       key=_natural_name_key)
        for name in names:
            data = zf.read(name)
            if data.startswith(b"\0\5\x16\7"):  # Finder data that macOS zips beside each picture, as "._1.png"
                continue
            with Image.open(io.BytesIO(data)) as im:
                if _several_frames(im):
                    raise ValueError(f"ZIP entry {name!r} must be a single-frame image to avoid losing pages, frames or views. "
                                     "Extract its frames into separate images before packing or assembling")
                im.load()
                frames.append((name, _to_8bit(ImageOps.exif_transpose(im)).convert("RGBA")))
    if not frames:
        raise ValueError("ZIP archive contains no image frames")
    if len({os.path.basename(name) for name, _ in frames}) == len(frames):
        return [(os.path.basename(name), im) for name, im in frames]
    return frames  # walk/1.png and run/1.png: only the full path tells them apart


def _gif_frame(frame):
    # Reserve index zero even on opaque frames so disposal clears to transparency.
    colors = frame.convert("RGB").quantize(colors=255)
    indexed = colors.point(lambda i: i + 1)
    indexed.putpalette([0, 0, 0] + colors.getpalette())
    indexed.paste(0, mask=frame.getchannel("A").point(lambda a: 255 if a < 128 else 0))
    indexed.info["transparency"] = 0
    return indexed


def _apply_color_adjustments(rgb, temperature, tint_val, brightness, contrast, saturation):
    if temperature != 0.0 or tint_val != 0.0:
        t = max(-100.0, min(100.0, temperature)) / 100.0
        m = max(-100.0, min(100.0, tint_val)) / 100.0
        gains = (
            1.0 + 0.14 * t + 0.05 * m,
            1.0 + 0.04 * t - 0.12 * m,
            1.0 - 0.14 * t + 0.05 * m,
        )
        bands = []
        for band, gain in zip(rgb.split(), gains):
            lut = [max(0, min(255, round(i * gain))) for i in range(256)]
            bands.append(band.point(lut))
        rgb = Image.merge("RGB", bands)
    if brightness != 0.0:
        rgb = ImageEnhance.Brightness(rgb).enhance(max(0.0, 1.0 + brightness / 100.0))
    if contrast != 0.0:
        rgb = ImageEnhance.Contrast(rgb).enhance(max(0.0, 1.0 + contrast / 100.0))
    if saturation != 0.0:
        rgb = ImageEnhance.Color(rgb).enhance(max(0.0, 1.0 + saturation / 100.0))
    return rgb


def animated_color_adjust(inp_path, s, output_dir):
    temperature = float(s.get("temperature", 0.0))
    tint_val = float(s.get("tint", 0.0))
    brightness = float(s.get("brightness", 0.0))
    contrast = float(s.get("contrast", 0.0))
    saturation = float(s.get("saturation", 0.0))
    frames, durations = [], []
    with _reading(inp_path) as im:
        src_fmt = (im.format or "").lower()
        fmt = src_fmt if src_fmt in ("webp", "png") else "gif"    # an animated PNG has colours a GIF cannot hold
        loop = im.info.get("loop")  # a GIF without a loop count plays once, and 0 would repeat it forever
        for source in _playback_frames(im, 0):
            rgba = _to_8bit(ImageOps.exif_transpose(source)).convert("RGBA")
            # Read the time after the pixels: WebP only knows it once the frame is loaded.
            durations.append(max(10 if fmt == "gif" else 1, int(im.info.get("duration", 100))))
            rgb = _apply_color_adjustments(rgba.convert("RGB"), temperature, tint_val, brightness, contrast, saturation)
            out_frame = rgb.convert("RGBA")
            out_frame.putalpha(rgba.getchannel("A"))
            frames.append(out_frame)
    w, h = frames[0].size
    out = os.path.join(output_dir, f"animation.{fmt}")
    transparent = any(f.getchannel("A").getextrema()[0] < 255 for f in frames)
    if fmt == "webp":
        webp_opts = {"save_all": True, "append_images": frames[1:], "duration": durations, "loop": loop or 0}
        if transparent:
            webp_opts["background"] = (0, 0, 0, 0)
            webp_opts["kmax"] = 1
        frames[0].save(out, format="WEBP", **webp_opts)
    elif fmt == "png":
        frames[0].save(out, format="PNG", save_all=True, append_images=frames[1:], duration=durations,
                       loop=1 if loop is None else loop)
    else:
        options = {"optimize": True}
        if transparent:
            norm = [_gif_frame(f) for f in frames]
            options = {"disposal": 2, "optimize": False}
        else:
            norm = [f.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                              dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
        norm[0].save(out, format="GIF", save_all=True, append_images=norm[1:],
                     duration=durations, loop=loop, **options)
    return {"path": out, "format": fmt,
            "props": {"width": w, "height": h, "frames": len(frames), "loop": loop, "format": fmt}}


def animated_assemble(zip_path, s, output_dir):
    fps = max(0.5, float(s.get("fps", 10.0)))
    loop = max(0, int(s.get("loop", 0)))
    fmt = str(s.get("format", "gif")).lower()
    frames = [im for _, im in _load_frames_from_zip(zip_path)]
    w, h = frames[0].size
    # Fit frames of another shape inside the first one's size, never stretch them.
    norm = [f if f.size == (w, h) else ImageOps.pad(f, (w, h), Image.Resampling.LANCZOS, color=(0, 0, 0, 0)) for f in frames]
    # GIF counts time in 10 ms steps, and players slow a 10 ms frame down to 100 ms.
    unit = 10 if fmt == "gif" else 1
    requested = fps
    fps = min(fps, 50.0) if fmt == "gif" else fps
    # Round when each frame ends, not how long it lasts, so rounding never adds up.
    ends = [round(i * 1000.0 / fps / unit) * unit for i in range(len(norm) + 1)]
    durations = [end - start for start, end in zip(ends, ends[1:])]
    out = os.path.join(output_dir, f"animation.{fmt}")
    transparent = any(f.getchannel("A").getextrema()[0] < 255 for f in norm)
    if fmt == "webp":
        # Cropping frames to opaque rectangles can make WebP lose the canvas alpha flag.
        norm[0].save(out, format="WEBP", save_all=True, append_images=norm[1:],
                     duration=durations, loop=loop, kmax=1 if transparent else None)
    else:
        options = {"optimize": True}
        if transparent:
            norm = [_gif_frame(f) for f in norm]
            options = {"disposal": 2, "optimize": False}  # keep the reserved palette entry
        else:
            norm = [f.convert("P", palette=Image.Palette.ADAPTIVE) for f in norm]
        norm[0].save(out, format="GIF", save_all=True, append_images=norm[1:],
                     duration=durations, loop=loop, **options)
    props = {"width": w, "height": h, "frames": len(norm), "fps": fps, "format": fmt}
    if fps != requested:
        props["requested_fps"] = requested
        props["warnings"] = [f"GIF kept all frames at 50 fps. Use WebP for {requested:g} fps at the original duration."]
    return {"path": out, "format": fmt, "props": props}


def sprite_pack(zip_path, s, output_dir):
    cols = int(s.get("columns", 0))
    padding = max(0, int(s.get("padding", 2)))
    trim_frames = bool(s.get("trim", False))
    loaded = _load_frames_from_zip(zip_path)
    sprites = []
    for name, im in loaded:
        if trim_frames:
            bbox = im.getbbox()
            if bbox:
                im = im.crop(bbox)
        sprites.append((name, im))
    count = len(sprites)
    cols = cols if cols > 0 else max(1, math.ceil(math.sqrt(count)))
    rows = math.ceil(count / cols)
    cell_w = max(im.width for _, im in sprites)
    cell_h = max(im.height for _, im in sprites)
    sheet_w = cols * cell_w + max(0, cols - 1) * padding
    sheet_h = rows * cell_h + max(0, rows - 1) * padding
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))
    atlas = []
    for idx, (name, im) in enumerate(sprites):
        r, c = divmod(idx, cols)
        x = c * (cell_w + padding)
        y = r * (cell_h + padding)
        sheet.paste(im, (x, y))
        atlas.append({"name": name, "x": x, "y": y, "w": im.width, "h": im.height})
    saved = _save(sheet, output_dir, fmt="png", name="spritesheet")
    saved["props"]["frames"] = count
    saved["props"]["columns"] = cols
    saved["props"]["rows"] = rows
    saved["props"]["atlas"] = atlas
    return saved


def _sprite_filename(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("expected a non-empty frame name")
    # Keep folders such as walk/1.png and run/1.png distinct on every platform.
    parts = name.split("/")
    if any(part in ("", ".", "..") or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
           or re.search(r'[<>:"\\|?*\x00-\x1f\ud800-\udfff]', part) for part in parts):
        raise ValueError("use a safe relative frame name with forward slashes")
    return name if name.lower().endswith(".png") else name + ".png"


def _sprite_frames(atlas_path, size):
    with open(atlas_path, "rb") as source:      # json finds out by itself whether it is UTF-8 or UTF-16
        atlas = json.load(source)
    if isinstance(atlas, dict):
        atlas = atlas.get("atlas")
    if not isinstance(atlas, list) or not atlas:
        raise ValueError("expected a non-empty JSON atlas list")
    width, height = size
    frames = []
    files, folders = {"manifest.json"}, set()
    pixels = 0
    for index, entry in enumerate(atlas, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Atlas entry {index}: expected a frame object")
        name = entry.get("name")
        try:
            filename = _sprite_filename(name)
        except ValueError as exc:
            raise ValueError(f"Atlas entry {index}: {exc}") from exc
        label = f"Atlas entry {index} ({name})"
        if any(type(entry.get(key)) is not int for key in ("x", "y", "w", "h")):
            raise ValueError(f"{label}: x, y, w and h must be integers")
        x, y, w, h = (entry[key] for key in ("x", "y", "w", "h"))
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
            raise ValueError(f"{label}: rectangle ({x}, {y}, {w}, {h}) does not fit the {width}x{height} sheet")
        key = unicodedata.normalize("NFC", filename).casefold()
        parents = {str(parent) for parent in PurePosixPath(key).parents}
        if key in files or key in folders or parents & files:
            raise ValueError(f"{label}: conflicting output name {filename}")
        files.add(key)
        folders.update(parents)
        pixels += w * h
        if pixels > Image.MAX_IMAGE_PIXELS:
            raise ValueError(f"{label}: too many pixels across all frames")
        frames.append({"name": name, "file": filename, "x": x, "y": y, "w": w, "h": h})
    return frames


def sprite_unpack(image, atlas_path, output_dir):
    frames = _sprite_frames(atlas_path, image.size)
    out = os.path.join(output_dir, "sprites.zip")
    # Publish only a complete archive, even if a frame cannot be encoded.
    with tempfile.TemporaryDirectory(dir=output_dir) as work:
        staged = os.path.join(work, "sprites.zip")
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for frame in frames:
                x, y = frame["x"], frame["y"]
                tile = image.crop((x, y, x + frame["w"], y + frame["h"]))
                _write_tile(archive, frame["file"], tile, "png")
            manifest = {"frame_count": len(frames), "frames": frames}
            info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
            archive.writestr(info, json.dumps(manifest, indent=2).encode("utf-8"))
        os.replace(staged, out)
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "frame_count": len(frames), "bytes": os.path.getsize(out)}}


def extract_sheet_panels(ref, settings, output_dir):
    image = ImageOps.exif_transpose(_open(ref, require_single_frame=True))
    if image.info.get("depth_loss") or image.mode not in ("1", "L", "LA", "P", "RGB", "RGBA"):
        raise ValueError("Convert the sheet to an 8-bit RGB, grayscale or palette PNG before splitting")
    panels = panel_rectangles(image, settings)
    out = os.path.join(output_dir, "panels.zip")
    with tempfile.TemporaryDirectory(dir=output_dir) as work:
        staged = os.path.join(work, "panels.zip")
        with zipfile.ZipFile(staged, "w") as archive:
            for panel in panels:
                x, y = panel["x"], panel["y"]
                tile = image.crop((x, y, x + panel["width"], y + panel["height"]))
                _write_tile(archive, panel["file"], tile, "png", image.info.get("resolution"))
            info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
            archive.writestr(info, json.dumps({
                "sheet": {"width": image.width, "height": image.height},
                "panels": panels,
            }, indent=2))
        os.replace(staged, out)
    return {"path": out, "format": "zip",
            "props": {"format": "zip", "panel_count": len(panels), "bytes": os.path.getsize(out)}}


def inspect_color_profile(icc_path, output_dir):
    prof = ImageCms.getOpenProfile(icc_path)
    data = {
        "description": (ImageCms.getProfileDescription(prof) or "").strip(),
        "name": (ImageCms.getProfileName(prof) or "").strip(),
        "copyright": (ImageCms.getProfileCopyright(prof) or "").strip(),
        "manufacturer": (ImageCms.getProfileManufacturer(prof) or "").strip(),
        "model": (ImageCms.getProfileModel(prof) or "").strip(),
        "color_space": str(prof.profile.xcolor_space).strip(),
        "connection_space": str(prof.profile.connection_space).strip(),
        "device_class": str(prof.profile.device_class).strip(),
        "version": str(prof.profile.version),
        "rendering_intent": int(prof.profile.rendering_intent),
        "size_bytes": os.path.getsize(icc_path),
    }
    out = os.path.join(output_dir, "icc-profile.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return {"path": out, "format": "json",
            "props": {"color_space": data["color_space"], "description": data["description"]}}


def _convert_to_srgb_losslessly(img):
    """Convert embedded CMYK or wide-gamut ICC profiles to sRGB so colors stay true after stripping ICC."""
    icc_bytes = img.info.get("icc_profile")
    if icc_bytes:
        try:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            srgb_profile = ImageCms.createProfile("sRGB")
            return ImageCms.profileToProfile(img, src_profile, srgb_profile, outputMode="RGB")
        except Exception:
            pass
    return img


def _optimize_color_mode_losslessly(img):
    """Normalize color mode to sRGB RGB/RGBA and drop fully opaque redundant alpha channels."""
    alpha = None
    if img.mode == "I;16" and "transparency" in img.info:
        opacity = [255] * 65536
        opacity[img.info["transparency"]] = 0
        alpha = img.convert("I").point(opacity, mode="L")
        img = img.convert("L")
        img.info.pop("transparency", None)
    elif _has_alpha(img):
        if img.mode not in ("LA", "RGBA"):
            img = img.convert("LA" if img.mode in ("1", "L") else "RGBA")
        alpha = img.getchannel("A")
        img = img.getchannel("L") if img.mode == "LA" else img.convert("RGB")
    img = _convert_to_srgb_losslessly(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if alpha is not None and alpha.getextrema()[0] < 255:
        img.putalpha(alpha)
    return img


def _encode_webp_bytes(img, **webp_kwargs):
    buf = io.BytesIO()
    img.save(buf, format="WEBP", **webp_kwargs)
    return buf.getvalue()


class WebPBudgetError(ValueError):
    pass


def compress_web_budget(image_ref, s, output_dir):
    """3-stage hybrid WebP optimizer: exact lossless -> alpha-cleaned lossless -> binary-search KB cap."""
    file_path = image_ref["path"]
    max_size_kb = max(1, int(s.get("max_size_kb", 150)))
    max_size_bytes = max_size_kb * 1024
    strict_lossless = bool(s.get("strict_lossless", False))

    with _reading(file_path) as source:
        if _several_frames(source):
            raise ValueError("WebP budget compression requires a single-frame image to avoid losing frames")
        img = ImageOps.exif_transpose(source)
    original_dimensions = img.size
    img = _optimize_color_mode_losslessly(_to_8bit(img))

    # Stage 1: Strict mathematical lossless WebP (exact RGB)
    webp_bytes = _encode_webp_bytes(img, lossless=True, quality=100, method=6, exact=True)
    mode_used = "Stage 1: Lossless (Exact)"
    stage_num = 1
    best_q = 100

    # Stage 2: Mathematical lossless WebP with invisible alpha RGB cleaned
    if len(webp_bytes) > max_size_bytes and img.mode == "RGBA":
        candidate = _encode_webp_bytes(img, lossless=True, quality=100, method=6, exact=False)
        if len(candidate) < len(webp_bytes):
            webp_bytes = candidate
            mode_used = "Stage 2: Lossless (Alpha-Cleaned)"
            stage_num = 2

    # Stage 3: Binary search highest visually-lossless WebP quality <= target cap
    if len(webp_bytes) > max_size_bytes and not strict_lossless:
        low, high = 1, 100
        best_bytes = None
        while low <= high:
            mid_q = (low + high) // 2
            candidate = _encode_webp_bytes(
                img, lossless=False, quality=mid_q, method=6, alpha_quality=100
            )
            if len(candidate) <= max_size_bytes:
                best_bytes = candidate
                best_q = mid_q
                low = mid_q + 1
            else:
                high = mid_q - 1
        if best_bytes is None:
            raise WebPBudgetError(f"Could not fit the WebP within {max_size_kb} KB at {img.width}x{img.height}.")
        webp_bytes = best_bytes
        mode_used = f"Stage 3: BinarySearch (Q={best_q})"
        stage_num = 3

    out_path = os.path.join(output_dir, "compressed.webp")
    with open(out_path, "wb") as f:
        f.write(webp_bytes)

    with Image.open(out_path) as verify_img:
        if verify_img.size != original_dimensions:
            raise RuntimeError(f"Dimension mismatch! {original_dimensions} -> {verify_img.size}")

    bytes_before = os.path.getsize(file_path)
    bytes_after = len(webp_bytes)
    props = _props(img, "webp")
    props.update({
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "saved_percent": round((1.0 - bytes_after / max(1, bytes_before)) * 100.0, 2),
        "stage": stage_num,
        "quality": best_q,
        "mode_used": mode_used,
        "under_budget": bytes_after <= max_size_bytes,
    })
    return {"path": out_path, "format": "webp", "props": props}


IMAGE_TO_IMAGE = {
    "image.geometry.scale": scale,
    "image.geometry.resize": resize,
    "image.geometry.rotate": rotate,
    "image.geometry.crop": crop,
    "image.geometry.flip": flip,
    "image.geometry.trim": trim,
    "image.geometry.auto-orient": auto_orient,
    "image.geometry.pad": pad,
    "image.adjust.invert": invert,
    "image.adjust.grayscale": grayscale,
    "image.adjust.posterize": posterize,
    "image.adjust.auto-enhance": auto_enhance,
    "image.adjust.brightness-contrast": brightness_contrast,
    "image.adjust.curves": curves,
    "image.adjust.hue-saturation": hue_saturation,
    "image.adjust.levels": levels,
    "image.adjust.threshold": threshold,
    "image.adjust.tint": tint,
    "image.adjust.duotone": duotone,
    "image.adjust.white-balance": white_balance,
    "image.filter.bloom": bloom,
    "image.filter.blur": blur,
    "image.restore.lens-correction": lens_correction,
    "image.filter.sharpen": sharpen,
    "image.filter.pixelate": pixelate,
    "image.filter.glitch": glitch,
    "image.filter.tilt-shift": tilt_shift,
    "image.filter.vignette": vignette,
    "image.filter.dither": dither_mod.apply_dither,
    "image.color.convert-profile": convert_profile,
    "image.composite.border": border,
    "image.composite.blend": composite_blend,
    "image.composite.grid": composite_grid,
    "image.composite.mask": composite_mask,
    "image.composite.overlay": composite_overlay,
    "image.composite.text": composite_text,
    "image.composite.watermark": watermark,
}

# These only move or resample pixels, or report on the file, so 16-bit input stays 16-bit.
KEEPS_16_BIT = (
    "image.geometry.scale",
    "image.geometry.resize",
    "image.geometry.rotate",
    "image.geometry.crop",
    "image.geometry.flip",
    "image.geometry.trim",
    "image.geometry.auto-orient",
    "image.geometry.pad",
    "image.composite.border",
    "image.analyze.properties",
)

# Resampling and filtering need real pixel values, not palette indexes or single bits.
NEEDS_PIXELS = (
    "image.restore.lens-correction",
    "image.geometry.scale",
    "image.geometry.resize",
    "image.geometry.rotate",
    "image.filter.bloom",
    "image.filter.blur",
    "image.filter.sharpen",
    "image.filter.tilt-shift",
    "image.filter.dither",
    "image.adjust.duotone",
)

SPECIAL = (
    "image.convert.jigsaw",
    "image.compress.web-budget",
    "image.format.convert",
    "image.geometry.slice",
    "image.composite.print-sheet",
    "image.segment.sheet-panels",
    "image.web.icon-set",
    "image.animated.extract-frames",
    "image.animated.assemble",
    "image.animated.color-adjust",
    "animation.sprite.pack",
    "animation.sprite.unpack",
    "color.profile.inspect",
    "image.analyze.properties",
    "image.analyze.histogram",
    "image.analyze.palette",
    "design.typeset.text-image",
    "design.brand.extract-kit",
    "design.brand.apply-kit",
    "material.texture.channel-pack",
)


def invoke(params):
    capability = params["capability"].split("@")[0]
    settings = params.get("settings", {})
    output_dir = params["output_dir"]

    if capability == "image.segment.sheet-panels":
        return {"outputs": {"archive": extract_sheet_panels(params["inputs"]["image"], settings, output_dir)}}

    if capability == "design.typeset.text-image":
        return {"outputs": {"image": typeset_text_image(params["inputs"]["text"]["path"], settings, output_dir)}}

    if capability == "design.brand.apply-kit":
        return {"outputs": {"image": design_brand_apply_kit(
            params["inputs"]["source"]["path"], params["inputs"]["kit"]["path"], settings, output_dir)}}

    if capability == "image.animated.extract-frames":
        return {"outputs": {"archive": animated_extract_frames(params["inputs"]["image"]["path"], settings, output_dir)}}

    if capability == "image.convert.jigsaw":
        return {"outputs": {"archive": jigsaw.make(params["inputs"]["image"]["path"], settings, output_dir)}}

    if capability == "image.animated.assemble":
        return {"outputs": {"image": animated_assemble(params["inputs"]["frames"]["path"], settings, output_dir)}}

    if capability == "image.animated.color-adjust":
        return {"outputs": {"image": animated_color_adjust(params["inputs"]["image"]["path"], settings, output_dir)}}

    if capability == "animation.sprite.pack":
        return {"outputs": {"sprite_sheet": sprite_pack(params["inputs"]["frames"]["path"], settings, output_dir)}}

    if capability == "color.profile.inspect":
        return {"outputs": {"info": inspect_color_profile(params["inputs"]["profile"]["path"], output_dir)}}

    if capability == "material.texture.channel-pack":
        return {"outputs": {"image": _save(channel_pack(params["inputs"]), output_dir)}}

    if capability == "image.compress.web-budget":
        return {"outputs": {"image": compress_web_budget(params["inputs"]["image"], settings, output_dir)}}

    if capability not in IMAGE_TO_IMAGE and capability not in SPECIAL:
        raise LookupError(capability)
    one_picture = ("image.format.convert", "animation.sprite.unpack", "image.composite.print-sheet", "image.web.icon-set")
    single_frame = (capability in one_picture or capability in IMAGE_TO_IMAGE
                    or capability.startswith("image.geometry."))
    image = _open(params["inputs"]["image"], require_single_frame=single_frame)
    source_format = (image.format or "").lower()
    # The outputs carry no orientation tag, so turn the pixels the way viewers show them.
    image = ImageOps.exif_transpose(image)
    resolution = image.info.pop("resolution", None)
    keeps_depth = capability in KEEPS_16_BIT or capability == "animation.sprite.unpack" or (
        capability == "image.format.convert" and settings["format"] in ("png", "tiff")) or (
        capability == "image.geometry.slice" and settings.get("format", "png") == "png")
    if image.info.pop("depth_loss", False) and keeps_depth and capability != "image.analyze.properties":
        raise ValueError(f"Cannot preserve 16-bit color {source_format.upper()} samples. "
                         "Convert to 8-bit explicitly before editing.")
    if not keeps_depth:
        image = _to_8bit(image)
    elif capability != "image.analyze.properties":      # a report is about the file itself
        # Pillow reads signed 16-bit TIFF grays as mode I. PNG only stores unsigned samples.
        if image.mode == "I" and settings.get("format") != "tiff":
            image = _int_to_16bit(image)
        # Only a TIFF can keep float samples as they are.
        image = (_float_to_16bit(image) if image.mode == "F" and settings.get("format") != "tiff"
                 else _plain_16bit(image))
    if capability in NEEDS_PIXELS and image.mode in ("RGB", "L") and _has_alpha(image):
        image = image.convert("RGBA" if image.mode == "RGB" else "LA")
    if (image.mode in ("P", "PA", "1") and capability in NEEDS_PIXELS) or (image.mode == "CMYK" and (
            capability in IMAGE_TO_IMAGE and capability != "image.color.convert-profile"
            or capability == "animation.sprite.unpack"
            or capability == "image.geometry.slice"
            # Only a TIFF keeps the inks and their profile. A JPEG is written as RGB like the others, and
            # has to read the inks through the profile too, or the same file gets other colours as a JPEG.
            or capability == "image.format.convert" and settings["format"] != "tiff")):
        image = _to_rgb(image)

    if capability == "image.filter.dither" and _rgb_profile(image):
        # Only palette colours come out, and e-ink screens look for their exact numbers. So the picture becomes sRGB instead.
        try:
            image = convert_profile(image, {})
        except (ImageCms.PyCMSError, OSError):
            pass                # a damaged profile says nothing about the colours

    if capability in IMAGE_TO_IMAGE:
        result = IMAGE_TO_IMAGE[capability](image, settings)
        # A new canvas starts without the profile. A grid mixes images, so it decides for itself.
        if _rgb_profile(image) and result.mode in ("RGB", "RGBA") and capability != "image.composite.grid":
            result.info.setdefault("icc_profile", _rgb_profile(image))
        fmt = "tiff" if result.mode == "LAB" else "png"
        if resolution and capability == "image.geometry.rotate" and settings["degrees"] % 180:
            # Only a quarter turn that is not cropped again swaps the sides. In between, uneven pixels fit neither way.
            across, down = resolution
            resolution = resolution if across == down else (down, across) if settings["degrees"] % 90 == 0 else None
        return {"outputs": {"image": _save(result, output_dir, fmt, resolution=resolution)}}

    if capability == "image.format.convert":
        return {"outputs": {"image": _save(image, output_dir, settings["format"], settings["quality"], resolution=resolution)}}

    if capability == "image.geometry.slice":
        return {"outputs": {"archive": geometry_slice(image, settings, output_dir, resolution)}}

    if capability == "animation.sprite.unpack":
        return {"outputs": {"frames": sprite_unpack(image, params["inputs"]["atlas"]["path"], output_dir)}}

    if capability == "image.composite.print-sheet":
        sheet, dpi, facts = print_sheet(_to_rgb(image), settings)
        if _rgb_profile(image):
            sheet.info["icc_profile"] = _rgb_profile(image)
        made = _save(sheet, output_dir, resolution=(dpi, dpi))
        made["props"].update(facts)
        return {"outputs": {"image": made}}

    if capability == "image.web.icon-set":
        return {"outputs": {"archive": web_icon_set(image, settings, output_dir)}}

    if capability == "image.analyze.properties":
        props = _props(image, source_format)
        props["source_format"] = props.pop("format")
        path = os.path.join(output_dir, "properties.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(props, f, indent=2)
        return {"outputs": {"properties": {"path": path, "format": "json", "props": props}}}

    if capability == "image.analyze.histogram":
        return {"outputs": {"histogram": analyze_histogram(image, output_dir)}}

    if capability == "image.analyze.palette":
        return {"outputs": {"palette": analyze_palette(image, settings, output_dir)}}

    if capability == "design.brand.extract-kit":
        return {"outputs": {"kit": design_brand_extract_kit(image, settings, output_dir)}}

    raise LookupError(capability)


def describe(_params):
    names = list(IMAGE_TO_IMAGE) + list(SPECIAL)
    return {"provider": PROVIDER, "upstream_version": PIL.__version__,
            "bindings": [f"{name}@1" for name in names]}


# ---------------------------------------------------------------- protocol loop

METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")
        method = METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method",
                                  f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported",
                              f"pillow does not implement {exc}", "check the bindings in machine.yaml")
        except WebPBudgetError as exc:
            response = _error(request_id, "provider.failed", str(exc),
                              "increase max_size_kb or reduce the image dimensions")
        except Exception as exc:  # the provider must never crash the caller
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the input file is valid and settings are in range")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
