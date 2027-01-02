"""Relight a photo with virtual lamps that follow estimated shape.

Depth is estimated once, turned into surface directions, and used to shade in
linear light. Soft shadows are marched through the depth map so a near object
can hide a far one from a lamp.
"""
from __future__ import annotations

import os
import re

import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 16_000_000
MIN_SIDE = 16
MAX_SIDE = 8192
MAX_LIGHTS = 8
FLAT_SPAN = 0.045
FLAT_STD = 0.018
SHADOW_STEPS = 18
LUMA = np.float32([0.2126, 0.7152, 0.0722])
DEFAULT_COLOUR = (1.0, 0.945, 0.839)


class Unsuitable(Exception):
    """The picture is readable but this utility cannot relight it well."""


class Invalid(Exception):
    """A setting cannot be used."""


def _srgb_to_linear(channel):
    x = np.clip(channel, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(channel):
    x = np.clip(channel, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def parse_lights(text):
    """Read up to 8 lamps. Empty text means no lamps."""
    raw = str(text or "").strip()
    if not raw:
        return []
    lights = []
    for item in raw.split():
        parts = item.split(",")
        if len(parts) < 2 or len(parts) > 6:
            raise Invalid(
                f"{item} is not a lamp: write x,y or x,y,distance or "
                "x,y,distance,#RRGGBB,strength,softness"
            )
        try:
            x = float(parts[0])
            y = float(parts[1])
            distance = float(parts[2]) if len(parts) > 2 else 0.7
        except ValueError as exc:
            raise Invalid(f"{item} has a place that is not a number") from exc
        colour = DEFAULT_COLOUR
        strength = 1.0
        softness = 0.4
        rest = parts[3:]
        if rest and rest[0].startswith("#"):
            hex_colour = rest[0]
            if not re.fullmatch(r"#[0-9A-Fa-f]{6}", hex_colour):
                raise Invalid(f"{item} needs a colour such as #FFF1D6")
            colour = tuple(int(hex_colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
            rest = rest[1:]
        try:
            if rest:
                strength = float(rest[0])
            if len(rest) > 1:
                softness = float(rest[1])
            if len(rest) > 2:
                raise Invalid(f"{item} has extra values after softness")
        except ValueError as exc:
            raise Invalid(f"{item} has a strength or softness that is not a number") from exc
        if not (-0.5 <= x <= 1.5 and -0.5 <= y <= 1.5):
            raise Invalid(f"{item} is outside the picture: use shares from about -0.5 to 1.5")
        if not (0.05 <= distance <= 4):
            raise Invalid(f"{item} has a distance outside 0.05 to 4")
        if not (0 <= strength <= 2):
            raise Invalid(f"{item} has a strength outside 0 to 2")
        if not (0 <= softness <= 1):
            raise Invalid(f"{item} has a softness outside 0 to 1")
        lights.append({
            "x": x, "y": y, "z": distance,
            "colour": np.float32(colour),
            "strength": float(strength),
            "softness": float(softness),
        })
    if len(lights) > MAX_LIGHTS:
        raise Unsuitable(f"{len(lights)} lamps is more than the limit of {MAX_LIGHTS}")
    return lights


def check_size(width, height):
    if width < 1 or height < 1:
        raise Unsuitable("the picture has no pixels")
    if width > MAX_SIDE or height > MAX_SIDE:
        raise Unsuitable(
            f"the picture is {width}x{height}, larger than the {MAX_SIDE} pixel side limit"
        )
    pixels = width * height
    if pixels > MAX_PIXELS:
        raise Unsuitable(
            f"the picture has {pixels} pixels, more than the {MAX_PIXELS} pixel limit"
        )
    if width < MIN_SIDE or height < MIN_SIDE:
        raise Unsuitable(
            f"the picture is {width}x{height}, smaller than {MIN_SIDE} pixels on a side"
        )


def open_picture(path):
    try:
        with Image.open(path) as opened:
            opened.load()
            image = ImageOps.exif_transpose(opened)
            if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
                rgba = image.convert("RGBA")
                rgb = rgba.convert("RGB")
                alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
            else:
                rgb = image.convert("RGB")
                alpha = None
    except (OSError, ValueError) as exc:
        raise Unsuitable(f"this file could not be read as a picture: {exc}") from exc
    check_size(*rgb.size)
    return rgb, alpha


def depth_from_estimate(depth_image, size):
    if isinstance(depth_image, np.ndarray):
        depth = np.asarray(depth_image, dtype=np.float32)
        if depth.shape != (size[1], size[0]):
            depth = np.asarray(
                Image.fromarray(depth, mode="F").resize(size, Image.Resampling.BICUBIC),
                dtype=np.float32,
            )
        return depth
    depth = np.asarray(depth_image.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    depth /= 255.0
    return depth


def refuse_if_flat(depth, picture=None):
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        raise Unsuitable("the shape of this picture could not be read")
    low = float(np.percentile(finite, 5))
    high = float(np.percentile(finite, 95))
    raw_span = high - low
    scale = max(abs(high), abs(low), 1e-5)
    relative = raw_span / scale
    spread = float(finite.std()) / scale
    picture_flat = False
    if picture is not None:
        picture_flat = float(np.asarray(picture, dtype=np.float32).std()) < 2.5
    if relative < 0.04 or spread < 0.012 or picture_flat:
        raise Unsuitable(
            "this picture is too flat to place lights on: the estimated shape barely changes. "
            "Use a photo of a face, a product or a room, not a flat scan or a solid colour"
        )
    # Keep a 0-1 map for shading, nearer is larger.
    if high - low <= 1e-8:
        scaled = np.zeros_like(depth, dtype=np.float32)
    else:
        scaled = np.clip((depth - finite.min()) / (finite.max() - finite.min()), 0.0, 1.0)
    return scaled.astype(np.float32), relative, spread


def _box_blur(values, radius):
    if radius <= 0:
        return values
    kernel = 2 * radius + 1
    pad = np.pad(values, [(radius, radius)] * values.ndim if values.ndim == 2 else [(radius, radius), (radius, radius), (0, 0)], mode="edge")
    if values.ndim == 2:
        # Running sums over a large photo need double precision, or the surface gets ripples.
        integ = np.pad(pad.astype(np.float64), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
        out = (integ[kernel:, kernel:] - integ[:-kernel, kernel:] - integ[kernel:, :-kernel] + integ[:-kernel, :-kernel])
        return (out / float(kernel * kernel)).astype(np.float32)
    channels = [_box_blur(values[..., c], radius) for c in range(values.shape[2])]
    return np.stack(channels, axis=2)


def normals_from_depth(depth, rgb):
    """Surface directions from depth, refined so colour edges stay sharp."""
    height, width = depth.shape
    scale = 0.55 * max(width, height)
    # The estimate is coarser than the photo, so smooth away its steps first.
    reach = max(1, int(round(max(width, height) / 480)))
    smooth = _box_blur(_box_blur(depth, reach), reach)
    dx = np.zeros_like(smooth)
    dy = np.zeros_like(smooth)
    dx[:, 1:-1] = (smooth[:, 2:] - smooth[:, :-2]) * 0.5
    dy[1:-1, :] = (smooth[2:, :] - smooth[:-2, :]) * 0.5
    dx[:, 0] = smooth[:, 1] - smooth[:, 0]
    dx[:, -1] = smooth[:, -1] - smooth[:, -2]
    dy[0, :] = smooth[1, :] - smooth[0, :]
    dy[-1, :] = smooth[-1, :] - smooth[-2, :]
    nx = -dx * scale
    ny = -dy * scale
    nz = np.ones_like(smooth)
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    normals = np.stack([nx / length, ny / length, nz / length], axis=2)

    colour = rgb.astype(np.float32) / 255.0
    guide = colour @ LUMA
    gx = np.zeros_like(guide)
    gy = np.zeros_like(guide)
    gx[:, 1:-1] = np.abs(guide[:, 2:] - guide[:, :-2])
    gy[1:-1, :] = np.abs(guide[2:, :] - guide[:-2, :])
    edge = np.clip((gx + gy) * 4.0, 0.0, 1.0)
    blurred = _box_blur(normals, 2)
    mix = (0.55 * (1.0 - edge))[..., None]
    refined = normals * (1.0 - mix) + blurred * mix
    length = np.sqrt((refined * refined).sum(axis=2, keepdims=True)) + 1e-8
    return refined / length


def _sample(depth, xs, ys):
    height, width = depth.shape
    xs = np.clip(xs, 0, width - 1.001)
    ys = np.clip(ys, 0, height - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    wx = xs - x0
    wy = ys - y0
    top = depth[y0, x0] * (1 - wx) + depth[y0, x1] * wx
    bot = depth[y1, x0] * (1 - wx) + depth[y1, x1] * wx
    return top * (1 - wy) + bot * wy


def soft_shadow(depth, light, softness):
    """1 is fully lit, 0 is fully blocked. March toward the lamp through depth."""
    height, width = depth.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    lx = light["x"] * (width - 1)
    ly = light["y"] * (height - 1)
    dx = lx - xx
    dy = ly - yy
    dist = np.sqrt(dx * dx + dy * dy) + 1e-5
    steps = SHADOW_STEPS
    occlusion = np.zeros_like(depth)
    bias = 0.012 + 0.02 * softness
    for step in range(1, steps + 1):
        t = step / float(steps)
        sx = xx + dx * t
        sy = yy + dy * t
        seen = _sample(depth, sx, sy)
        ray = depth + (light["z"] - depth) * t * 0.35
        hit = seen > ray + bias + 0.01 * t
        occlusion = np.maximum(occlusion, hit.astype(np.float32) * (1.0 - 0.35 * t))
    radius = int(round(1 + softness * 6))
    soft = _box_blur(occlusion, radius)
    return np.clip(1.0 - soft, 0.0, 1.0)


def shade(rgb, depth, lights, ambient, shadow, keep_colors, subject_only):
    if (not lights or all(light["strength"] == 0 for light in lights)) and ambient >= 0.999:
        preview = np.full(rgb.shape, 255, dtype=np.uint8)
        normals = np.zeros(rgb.shape, dtype=np.float32)
        normals[..., 2] = 1.0
        return rgb.copy(), preview, normals
    linear = _srgb_to_linear(rgb.astype(np.float32) / 255.0)
    normals = normals_from_depth(depth, rgb)
    height, width = depth.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    px = xx / max(width - 1, 1)
    py = yy / max(height - 1, 1)
    lighting = np.full(linear.shape, float(ambient), dtype=np.float32)
    preview = np.zeros((height, width), dtype=np.float32)

    for light in lights:
        vx = light["x"] - px
        vy = light["y"] - py
        vz = light["z"] - depth
        dist = np.sqrt(vx * vx + vy * vy + vz * vz) + 1e-5
        lx, ly, lz = vx / dist, vy / dist, vz / dist
        ndotl = np.clip(normals[..., 0] * lx + normals[..., 1] * ly + normals[..., 2] * lz, 0.0, 1.0)
        falloff = 1.0 / (1.0 + 1.8 * dist * dist)
        visibility = 1.0 - shadow * (1.0 - soft_shadow(depth, light, light["softness"]))
        amount = (light["strength"] * ndotl * falloff * visibility).astype(np.float32)
        lighting += amount[..., None] * light["colour"]
        preview += amount

    if keep_colors:
        luma_in = np.clip(linear @ LUMA, 1e-4, None)
        luma_light = np.clip(lighting @ LUMA, 0.0, None)
        scale = (luma_light / np.clip(float(ambient) + 0.3, 0.2, None))
        lit = linear * scale[..., None]
        # Keep hue: rebuild from original chroma and the new brightness.
        chroma = linear / luma_in[..., None]
        lit = chroma * np.clip(luma_in * scale, 0.0, 4.0)[..., None]
    else:
        lit = linear * lighting / np.clip(float(ambient) + 0.3, 0.2, None)

    if subject_only:
        cut = float(np.percentile(depth, 55))
        mask = np.clip((depth - cut) / 0.08, 0.0, 1.0)
        mask = _box_blur(mask, 3)[..., None]
        lit = lit * mask + linear * (1.0 - mask)
        preview *= mask[..., 0]

    lit = np.clip(lit, 0.0, 1.0)
    out = np.rint(_linear_to_srgb(lit) * 255.0).astype(np.uint8)
    preview_u8 = np.rint(np.clip(preview / max(float(preview.max()), 1e-5), 0.0, 1.0) * 255.0).astype(np.uint8)
    preview_rgb = np.stack([preview_u8, preview_u8, preview_u8], axis=2)
    return out, preview_rgb, normals


def shading_error(normals, known):
    """Mean angle in degrees between two normal maps."""
    a = normals / (np.linalg.norm(normals, axis=2, keepdims=True) + 1e-8)
    b = known / (np.linalg.norm(known, axis=2, keepdims=True) + 1e-8)
    dots = np.clip((a * b).sum(axis=2), -1.0, 1.0)
    return float(np.degrees(np.arccos(dots)).mean())


def sphere_maps(size=96, radius=0.38):
    """A grey sphere with known depth and normals, for tests and samples."""
    height = width = int(size)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    nx = (xx - cx) / (radius * width)
    ny = (yy - cy) / (radius * height)
    inside = nx * nx + ny * ny <= 1.0
    nz = np.zeros_like(nx)
    nz[inside] = np.sqrt(np.clip(1.0 - nx[inside] ** 2 - ny[inside] ** 2, 0.0, 1.0))
    normals = np.stack([nx, ny, nz], axis=2)
    length = np.sqrt((normals * normals).sum(axis=2, keepdims=True)) + 1e-8
    normals = np.where(inside[..., None], normals / length, np.float32([0, 0, 1]))
    depth = np.where(inside, 0.25 + 0.7 * nz, 0.12).astype(np.float32)
    shade_l = np.clip(normals[..., 2] * 0.55 + 0.35, 0.08, 1.0)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    grey = np.rint(shade_l * 200 + 30).astype(np.uint8)
    rgb[..., 0] = np.where(inside, grey, 36)
    rgb[..., 1] = np.where(inside, grey, 40)
    rgb[..., 2] = np.where(inside, np.clip(grey + 8, 0, 255), 48)
    return rgb, depth, normals, inside


def apply(path, settings, out_dir, estimate_depth):
    lights = parse_lights(settings.get("lights", ""))
    ambient = float(settings.get("ambient", 0.42))
    shadow = float(settings.get("shadow", 0.55))
    keep_colors = bool(settings.get("keep_colors", True))
    subject_only = bool(settings.get("subject_only", False))
    if not (0 <= ambient <= 1 and 0 <= shadow <= 1):
        raise Invalid("ambient and shadow must be between 0 and 1")

    rgb_image, alpha = open_picture(path)
    rgb = np.asarray(rgb_image, dtype=np.uint8)
    identity = (not lights or all(light["strength"] == 0 for light in lights)) and ambient >= 0.999

    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "image.png")
    preview_path = os.path.join(out_dir, "preview.png")

    if identity:
        out = rgb.copy()
        preview = np.full_like(rgb, 255)
        span = 0.0
        error = 0.0
        normals = None
    else:
        depth_image = estimate_depth(rgb_image)
        raw = depth_from_estimate(depth_image, rgb_image.size)
        depth, span, _spread = refuse_if_flat(raw, rgb)
        out, preview, normals = shade(rgb, depth, lights, ambient, shadow, keep_colors, subject_only)
        # How well a single facing-camera guess would have done, so a flat result is visible.
        facing = np.zeros_like(normals)
        facing[..., 2] = 1.0
        error = shading_error(normals, facing)

    if alpha is not None:
        rgba = np.dstack([out, alpha])
        Image.fromarray(rgba, "RGBA").save(image_path, format="PNG")
        preview_rgba = np.dstack([preview, alpha])
        Image.fromarray(preview_rgba, "RGBA").save(preview_path, format="PNG")
        mode = "RGBA"
    else:
        Image.fromarray(out, "RGB").save(image_path, format="PNG")
        Image.fromarray(preview, "RGB").save(preview_path, format="PNG")
        mode = "RGB"

    width, height = rgb_image.size
    props = {
        "width": width,
        "height": height,
        "mode": mode,
        "lights": len(lights),
        "depth_span": round(float(span), 4),
        "shading_error": round(float(error), 3),
    }
    return {
        "image": {"path": image_path, "format": "png", "props": props},
        "preview": {"path": preview_path, "format": "png", "props": {"width": width, "height": height, "mode": mode}},
    }


def relight_arrays(rgb, depth, lights, ambient=0.42, shadow=0.55, keep_colors=True, subject_only=False):
    """Shade from arrays, used by tests with known depth."""
    return shade(rgb, depth, parse_lights(lights) if isinstance(lights, str) else lights,
                 ambient, shadow, keep_colors, subject_only)
