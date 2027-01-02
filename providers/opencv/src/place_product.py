"""Place a transparent product cut-out into a scene.

The product is scaled to the requested height, stood on the ground, and given a
contact shadow, a cast shadow that follows the light, and a faded floor
reflection. Colour matching can be limited to brightness so brand hues stay.
"""
from __future__ import annotations

import math
import os
import re
import struct

import cv2
import numpy as np

MAX_PIXELS = 16_000_000
MAX_SIDE = 8192
MIN_PRODUCT = 16
LUMA = np.float32([0.114, 0.587, 0.299])


class Unsuitable(Exception):
    pass


class Unreadable(Exception):
    pass


def _exif_orientation(data):
    if data[:2] != b"\xff\xd8":
        return 1
    at = 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        marker, size = data[at + 1], struct.unpack(">H", data[at + 2:at + 4])[0]
        if marker == 0xE1 and data[at + 4:at + 10] == b"Exif\x00\x00":
            body = data[at + 10:at + 2 + size]
            endian = "<" if body[:2] == b"II" else ">"
            try:
                offset = struct.unpack(endian + "I", body[4:8])[0]
                count = struct.unpack(endian + "H", body[offset:offset + 2])[0]
            except struct.error:
                return 1
            for i in range(count):
                entry = offset + 2 + i * 12
                tag, typ, n = struct.unpack(endian + "HHI", body[entry:entry + 8])
                if tag == 0x0112:
                    value = struct.unpack(endian + "H", body[entry + 8:entry + 10])[0]
                    return int(value)
            return 1
        if marker == 0xDA:
            break
        at += 2 + size
    return 1


def _apply_orientation(picture, orientation):
    if orientation == 2:
        return cv2.flip(picture, 1)
    if orientation == 3:
        return cv2.rotate(picture, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(picture, 0)
    if orientation == 5:
        return cv2.flip(cv2.rotate(picture, cv2.ROTATE_90_CLOCKWISE), 1)
    if orientation == 6:
        return cv2.rotate(picture, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.rotate(picture, cv2.ROTATE_90_COUNTERCLOCKWISE), 1)
    if orientation == 8:
        return cv2.rotate(picture, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return picture


def read_picture(path, with_alpha=False):
    if not os.path.isfile(path):
        raise Unreadable(f"picture not found: {path}")
    with open(path, "rb") as handle:
        data = handle.read()
    if not data:
        raise Unreadable(f"{os.path.basename(path)} is empty")
    flags = (cv2.IMREAD_UNCHANGED if with_alpha else cv2.IMREAD_COLOR) | cv2.IMREAD_IGNORE_ORIENTATION
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    if picture is None:
        raise Unreadable(f"{os.path.basename(path)} is not a picture that can be read")
    picture = _apply_orientation(picture, _exif_orientation(data))
    if picture.ndim == 2:
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGRA if with_alpha else cv2.COLOR_GRAY2BGR)
    if with_alpha:
        if picture.shape[2] == 3:
            raise Unsuitable("the product has no transparency: cut it out first so the background is clear")
        if picture.shape[2] == 4:
            alpha = picture[:, :, 3]
            if int(alpha.min()) == 255:
                raise Unsuitable("the product has no transparency: every pixel is opaque")
            if int(alpha.max()) == 0:
                raise Unsuitable("the product is fully transparent")
        else:
            raise Unsuitable("the product picture has an unsupported number of channels")
    elif picture.ndim == 3 and picture.shape[2] == 4:
        picture = picture[:, :, :3]
    height, width = picture.shape[:2]
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise Unsuitable(f"the picture is {width}x{height}, above the size limit")
    return picture


def parse_position(text):
    parts = [p for p in re.split(r"[, ]+", str(text).strip()) if p]
    if len(parts) != 2:
        raise ValueError("position must be x,y as shares of the scene")
    x, y = float(parts[0]), float(parts[1])
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("position must use shares from 0 to 1")
    return x, y


def parse_ground(text, size):
    raw = str(text or "").strip().lower()
    width, height = size
    if raw.startswith("line"):
        parts = [p for p in re.split(r"[, ]+", raw) if p and p != "line"]
        if len(parts) != 1:
            raise ValueError("ground line must be line,y as a share of the scene")
        y = float(parts[0])
        if not (0.05 <= y <= 0.98):
            raise Unsuitable("the ground line is outside the scene")
        yy = y * (height - 1)
        quad = np.float32([[0, yy], [width - 1, yy], [width - 1, height - 1], [0, height - 1]])
        return {"kind": "line", "y": yy, "quad": quad}
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", raw)]
    if len(numbers) != 8:
        raise ValueError("ground must be line,y or four x,y corners")
    quad = np.float32(numbers).reshape(4, 2)
    if np.abs(quad).max() <= 1.5:
        quad *= np.float32([width, height])
    following = np.roll(quad, -1, 0)
    after = np.roll(quad, -2, 0)
    turns = (following[:, 0] - quad[:, 0]) * (after[:, 1] - following[:, 1]) - (following[:, 1] - quad[:, 1]) * (after[:, 0] - following[:, 0])
    if np.any(turns <= 0) or cv2.contourArea(quad) < 0.01 * width * height:
        raise Unsuitable("the ground corners do not make a usable floor")
    return {"kind": "quad", "y": float(quad[:, 1].mean()), "quad": quad}


def parse_light(text, background):
    raw = str(text or "auto").strip().lower()
    if raw == "auto":
        gray = background.astype(np.float32) @ LUMA
        height, width = gray.shape
        left = float(gray[:, : width // 2].mean())
        right = float(gray[:, width // 2 :].mean())
        top = float(gray[: height // 2].mean())
        bottom = float(gray[height // 2 :].mean())
        dx = right - left
        dy = bottom - top
        if abs(dx) < 1 and abs(dy) < 1:
            return 315.0
        angle = math.degrees(math.atan2(dy, dx)) % 360.0
        return angle
    try:
        angle = float(raw)
    except ValueError as exc:
        raise ValueError("light must be auto or an angle in degrees") from exc
    if not (0 <= angle <= 360):
        raise ValueError("light angle must be from 0 to 360")
    return angle % 360.0


def _opaque_box(alpha):
    ys, xs = np.where(alpha > 12)
    if len(xs) == 0:
        raise Unsuitable("the product has no visible pixels")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _resize_product(product, target_h):
    height, width = product.shape[:2]
    if height < 1 or width < 1:
        raise Unsuitable("the product picture is empty")
    scale = target_h / float(height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    if new_w * new_h > MAX_PIXELS:
        raise Unsuitable("the scaled product would be too large")
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(product, (new_w, new_h), interpolation=interp)


def match_product(bgr, alpha, background, amount, keep_brand):
    if amount <= 0:
        return bgr
    mask = alpha > 12
    if not np.any(mask):
        return bgr
    src = bgr.astype(np.float32)
    scene = background.astype(np.float32)
    # Light multiplies, so the match does too: dark parts keep their detail and
    # black stays black. The limits stop a night scene from swallowing the product.
    if keep_brand:
        gains = np.repeat((scene @ LUMA).mean() / max(float((src @ LUMA)[mask].mean()), 1.0), 3)
    else:
        gains = np.array([scene[..., c].mean() / max(float(src[..., c][mask].mean()), 1.0) for c in range(3)])
    gains = 1.0 + (np.clip(gains, 0.55, 1.6) - 1.0) * amount
    return np.clip(np.rint(src * gains.astype(np.float32)), 0, 255).astype(np.uint8)


def _shadow_offset(angle, length):
    # Light angle: 0 from the right, so the shadow falls left. Opposite of the light.
    rad = math.radians(angle)
    dx = -math.cos(rad) * length
    dy = -math.sin(rad) * length
    return dx, dy


def cast_shadow(alpha, angle, strength, ground_y):
    """Lay the product's outline down on the floor, away from the light.

    A point high on the product lands far from its foot, so the shadow starts at
    the foot, leans with the light, and gets softer and lighter along its length.
    """
    height, width = alpha.shape
    rows = np.where(alpha.max(axis=1) > 12)[0]
    if len(rows) == 0:
        return np.zeros((height, width), np.float32)
    foot = min(float(ground_y), float(rows[-1] + 1))
    tall = max(1.0, foot - float(rows[0]))
    dx, dy = _shadow_offset(angle, 1.0)
    lean = 0.85 * dx
    # A floor is seen at a slant, so depth looks short. Light from the side still leaves some.
    depth = 0.38 * dy
    if abs(depth) < 0.1:
        depth = -0.1 if depth < 0 else 0.1
    matrix = np.float32([[1, -lean, lean * foot], [0, -depth, foot + depth * foot]])
    laid = cv2.warpAffine(alpha.astype(np.float32) / 255.0, matrix, (width, height), flags=cv2.INTER_LINEAR)
    near = max(3, int(tall * 0.015) | 1)
    far = max(5, int(tall * 0.07) | 1)
    sharp = cv2.GaussianBlur(laid, (near, near), 0)
    soft = cv2.GaussianBlur(laid, (far, far), 0)
    # 0 at the foot, 1 where the top of the product lands.
    along = np.clip((np.arange(height, dtype=np.float32)[:, None] - foot) / (depth * tall), 0.0, 1.0)
    canvas = (sharp * (1.0 - along) + soft * along) * (1.0 - 0.6 * along)
    return np.clip(canvas * strength, 0.0, 1.0)


def contact_shadow(alpha, strength):
    height, width = alpha.shape
    foot = np.zeros_like(alpha, np.float32)
    rows = np.where(alpha.max(axis=1) > 12)[0]
    if len(rows) == 0:
        return foot
    bottom = int(rows[-1])
    band = alpha[max(0, bottom - 3) : bottom + 1].max(axis=0).astype(np.float32) / 255.0
    y0 = min(height - 1, bottom)
    y1 = min(height, bottom + max(3, height // 18))
    foot[y0:y1] = band
    k = max(3, (width // 20) | 1)
    foot = cv2.GaussianBlur(foot, (k, k), 0)
    return np.clip(foot * strength, 0.0, 1.0)


def reflection_layer(bgr, alpha, strength):
    flipped = cv2.flip(bgr, 0)
    flipped_a = cv2.flip(alpha, 0).astype(np.float32) / 255.0
    height = alpha.shape[0]
    fade = np.linspace(strength, 0.0, height, dtype=np.float32)[:, None]
    return flipped, np.clip(flipped_a * fade, 0.0, 1.0)


def composite(scene, product, settings):
    bg = scene.copy()
    height, width = bg.shape[:2]
    pos = parse_position(settings.get("position", "0.5,0.78"))
    ground = parse_ground(settings.get("ground", "line,0.78"), (width, height))
    angle = parse_light(settings.get("light", "auto"), bg)
    shadow_s = float(settings.get("shadow", 0.7))
    refl_s = float(settings.get("reflection", 0.25))
    match = float(settings.get("match_color", 0.45))
    keep_brand = bool(settings.get("keep_brand_colors", True))
    target_h = max(MIN_PRODUCT, int(round(float(settings.get("height", 0.38)) * height)))

    alpha = product[:, :, 3]
    x0, y0, x1, y1 = _opaque_box(alpha)
    if (x1 - x0) < MIN_PRODUCT or (y1 - y0) < MIN_PRODUCT:
        raise Unsuitable("the product resolution is too low: the visible part is smaller than 16 pixels")
    cropped = product[y0:y1, x0:x1]
    scaled = _resize_product(cropped, target_h)
    pb, pa = scaled[:, :, :3], scaled[:, :, 3]
    pb = match_product(pb, pa, bg, match, keep_brand)

    ph, pw = pa.shape
    cx = int(round(pos[0] * (width - 1)))
    by = int(round(ground["y"] if ground["kind"] == "line" else pos[1] * (height - 1)))
    left = cx - pw // 2
    top = by - ph
    if top < -ph or left < -pw or top >= height or left >= width:
        raise Unsuitable("the product does not land on the scene")

    def blit(dst, src, src_a, x, y, darken=False):
        h, w = src_a.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x0 >= x1 or y0 >= y1:
            return
        sx0, sy0 = x0 - x, y0 - y
        patch_a = src_a[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
        if src.ndim == 2:
            region = dst[y0:y1, x0:x1].astype(np.float32)
            dst[y0:y1, x0:x1] = np.clip(region * (1.0 - patch_a[..., None]), 0, 255).astype(np.uint8)
            return
        patch = src[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
        region = dst[y0:y1, x0:x1].astype(np.float32)
        a = patch_a[..., None]
        dst[y0:y1, x0:x1] = np.clip(patch * a + region * (1.0 - a), 0, 255).astype(np.uint8)

    shadow_canvas = np.zeros((height, width), np.float32)
    if shadow_s > 0:
        placed = np.zeros((height, width), np.uint8)
        x0p, y0p = max(0, left), max(0, top)
        x1p, y1p = min(width, left + pw), min(height, top + ph)
        if x0p < x1p and y0p < y1p:
            placed[y0p:y1p, x0p:x1p] = pa[y0p - top:y1p - top, x0p - left:x1p - left]
        cast = cast_shadow(placed, angle, shadow_s, by)
        contact = contact_shadow(placed, shadow_s)
        shadow_canvas = np.clip(np.maximum(cast, contact), 0.0, 1.0)
        bg = np.clip(bg.astype(np.float32) * (1.0 - 0.65 * shadow_canvas[..., None]), 0, 255).astype(np.uint8)

    if refl_s > 0:
        flipped, fade = reflection_layer(pb, pa, refl_s)
        blit(bg, flipped, fade, left, by)

    blit(bg, pb, pa.astype(np.float32) / 255.0, left, top)
    return bg, {"angle": angle, "left": left, "top": top, "width": pw, "height": ph, "ground": ground["y"]}


def apply(product_path, background_path, settings, out_dir):
    product = read_picture(product_path, with_alpha=True)
    background = read_picture(background_path, with_alpha=False)
    result, info = composite(background, product, settings)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "image.png")
    ok, data = cv2.imencode(".png", result)
    if not ok:
        raise Unreadable("the result could not be written")
    with open(path, "wb") as handle:
        handle.write(data.tobytes())
    height, width = result.shape[:2]
    return {"path": path, "format": "png", "props": {
        "width": width, "height": height, "mode": "RGB",
        "light_angle": round(float(info["angle"]), 2),
    }}
