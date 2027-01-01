"""Cut a circular, elliptical, or rounded-square portrait or badge out of a picture."""
from PIL import Image, ImageChops, ImageDraw, ImageFilter

SHAPES = ("circle", "ellipse", "rounded-square")
FOCUSES = ("centre", "point")
SCALE = 4


def parse_hex(value, fallback, allow_transparent=False):
    text = str(value if value is not None else fallback).strip()
    if allow_transparent and text.lower() in ("transparent", "none", ""):
        return None
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        raise ValueError("colour must be a hex value" + (" or transparent" if allow_transparent else ""))
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4)) + (255,)


def clamp_int(value, low, high, name):
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a whole number") from exc
    if number < low or number > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def clamp_float(value, low, high, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if number < low or number > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def parse_settings(settings):
    raw = settings or {}
    shape = str(raw.get("shape", "circle") or "circle")
    if shape not in SHAPES:
        raise ValueError("shape must be circle, ellipse, or rounded-square")
    focus = str(raw.get("focus", "centre") or "centre")
    if focus == "center":
        focus = "centre"
    if focus not in FOCUSES:
        raise ValueError("focus must be centre or point")
    parsed = {
        "shape": shape,
        "focus": focus,
        "diameter": clamp_int(raw.get("diameter", 0) or 0, 0, 8192, "diameter"),
        "width": clamp_int(raw.get("width", 0) or 0, 0, 8192, "width"),
        "height": clamp_int(raw.get("height", 0) or 0, 0, 8192, "height"),
        "center_x": clamp_float(raw.get("center_x", 0.5), 0.0, 1.0, "center_x"),
        "center_y": clamp_float(raw.get("center_y", 0.5), 0.0, 1.0, "center_y"),
        "feather": clamp_float(raw.get("feather", 0.0) or 0.0, 0.0, 64.0, "feather"),
        "padding": clamp_int(raw.get("padding", 0) or 0, 0, 256, "padding"),
        "border_width": clamp_int(raw.get("border_width", 0) or 0, 0, 64, "border_width"),
        "corner_radius": clamp_int(raw.get("corner_radius", 0) or 0, 0, 512, "corner_radius"),
        "background": parse_hex(raw.get("background", "transparent"), "transparent", allow_transparent=True),
        "border_color": parse_hex(raw.get("border_color", "#FFFFFF"), "#FFFFFF"),
    }
    if parsed["diameter"] and parsed["diameter"] < 8:
        raise ValueError("diameter must be 0 or at least 8")
    return parsed


def focus_point(parsed):
    if parsed["focus"] == "centre":
        return 0.5, 0.5
    return parsed["center_x"], parsed["center_y"]


def cut_size(image, parsed):
    width, height = image.size
    short = min(width, height)
    diameter = parsed["diameter"] or short
    diameter = max(8, min(diameter, short))
    if parsed["shape"] == "ellipse":
        cut_w = parsed["width"] or diameter
        cut_h = parsed["height"] or max(8, int(round(diameter * 0.72)))
        cut_w = max(8, min(cut_w, width))
        cut_h = max(8, min(cut_h, height))
        return cut_w, cut_h
    side = diameter
    if parsed["width"]:
        side = max(8, min(parsed["width"], short))
    return side, side


def crop_box(image, parsed, cut_w, cut_h):
    width, height = image.size
    cx, cy = focus_point(parsed)
    left = int(round(cx * width - cut_w / 2.0))
    top = int(round(cy * height - cut_h / 2.0))
    left = max(0, min(left, width - cut_w))
    top = max(0, min(top, height - cut_h))
    return left, top, left + cut_w, top + cut_h


def corner_radius(parsed, cut_w, cut_h):
    if parsed["corner_radius"]:
        return min(parsed["corner_radius"], min(cut_w, cut_h) // 2)
    return max(4, min(cut_w, cut_h) // 5)


def draw_shape(draw, box, parsed, cut_w, cut_h, fill):
    if parsed["shape"] == "rounded-square":
        radius = corner_radius(parsed, cut_w, cut_h) * SCALE
        draw.rounded_rectangle(box, radius=radius, fill=fill)
        return
    draw.ellipse(box, fill=fill)


def shape_mask(cut_w, cut_h, parsed):
    hi = Image.new("L", (cut_w * SCALE, cut_h * SCALE), 0)
    draw_shape(ImageDraw.Draw(hi), (0, 0, cut_w * SCALE - 1, cut_h * SCALE - 1), parsed, cut_w, cut_h, 255)
    mask = hi.resize((cut_w, cut_h), Image.Resampling.LANCZOS)
    feather = parsed["feather"]
    if feather > 0:
        # Beyond the crop the mask is clear, even along a straight side.
        radius = min(feather, min(cut_w, cut_h) / 8.0)
        pad = int(3 * radius) + 1
        padded = Image.new("L", (cut_w + 2 * pad, cut_h + 2 * pad))
        padded.paste(mask, (pad, pad))
        mask = padded.filter(ImageFilter.GaussianBlur(radius)).crop((pad, pad, pad + cut_w, pad + cut_h))
    return mask


def ring_mask(cut_w, cut_h, parsed):
    width = parsed["border_width"]
    if width <= 0:
        return None
    outer = shape_mask(cut_w, cut_h, {**parsed, "feather": 0})
    inset = min(width, max(1, min(cut_w, cut_h) // 2 - 1))
    inner_w = max(1, cut_w - inset * 2)
    inner_h = max(1, cut_h - inset * 2)
    inner = shape_mask(inner_w, inner_h, {**parsed, "feather": 0, "corner_radius": max(0, parsed["corner_radius"] - inset)})
    hole = Image.new("L", (cut_w, cut_h), 0)
    hole.paste(inner, (inset, inset))
    return ImageChops.subtract(outer, hole)


def apply_cut(tile, parsed):
    cut_w, cut_h = tile.size
    mask = shape_mask(cut_w, cut_h, parsed)
    tile = tile.copy()
    tile.putalpha(ImageChops.multiply(tile.getchannel("A"), mask))
    ring = ring_mask(cut_w, cut_h, parsed)
    if ring is None:
        return tile
    border = Image.new("RGBA", tile.size, parsed["border_color"])
    border.putalpha(ring)
    return Image.alpha_composite(tile, border)


def place_on_canvas(tile, parsed):
    pad = parsed["padding"]
    canvas_w = tile.size[0] + pad * 2
    canvas_h = tile.size[1] + pad * 2
    fill = parsed["background"] or (0, 0, 0, 0)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), fill)
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    layer.paste(tile, (pad, pad))
    return Image.alpha_composite(canvas, layer)


def circle_crop(image, settings):
    parsed = parse_settings(settings)
    src = image.convert("RGBA")
    cut_w, cut_h = cut_size(src, parsed)
    box = crop_box(src, parsed, cut_w, cut_h)
    tile = src.crop(box)
    cut = apply_cut(tile, parsed)
    return place_on_canvas(cut, parsed)


def circle_crop_preview_box(image, settings):
    parsed = parse_settings(settings)
    cut_w, cut_h = cut_size(image, parsed)
    left, top, right, bottom = crop_box(image, parsed, cut_w, cut_h)
    return left, top, right - left, bottom - top
