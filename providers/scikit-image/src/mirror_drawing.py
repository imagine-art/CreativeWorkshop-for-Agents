"""Mirror drawing: bend a picture so that a shiny cylinder standing on the paper shows it straight again.

All lengths are millimetres. The mirror stands at the origin, the eye is at (0, -distance, height) and the paper is z = 0.
A light ray from the paper to the mirror to the eye makes equal angles with the mirror, and an upright mirror leaves its
slope alone. So the place where it touches the mirror is found on the flat plan first, and its height follows.
"""
import math
import os
import re
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

PAPERS = {"a4": (210.0, 297.0), "a3": (297.0, 420.0), "letter": (215.9, 279.4), "tabloid": (279.4, 431.8)}
DPI = 300
MARGIN = 8.0
WIDEST = 0.8        # share of the mirror's visible half that the picture may use; the rim squeezes everything
GAP = 2.0           # between the foot of the mirror and the picture on it


class Scene:
    def __init__(self, diameter, distance, height):
        self.radius, self.distance, self.height = diameter / 2, distance, height
        # The eye looks at the mirror a little above its foot.
        ahead = np.array([0.0, distance, self.radius - height])
        self.ahead = ahead / np.linalg.norm(ahead)
        self.side = np.array([1.0, 0.0, 0.0])
        self.up = np.cross(self.side, self.ahead)

    def seen(self, x, y, z):
        """Where the eye sees a point, as (right, up) on a flat view one unit away."""
        ray = np.stack([x, y + self.distance, z - self.height], -1)
        deep = ray @ self.ahead
        return ray @ self.side / deep, ray @ self.up / deep

    def touch(self, right, up):
        """Where a line of sight meets the mirror: angle from the front and height. Not a number where it misses."""
        ray = self.ahead + right[..., None] * self.side + up[..., None] * self.up
        a = ray[..., 0] ** 2 + ray[..., 1] ** 2
        b = -self.distance * ray[..., 1]
        inside = b * b - a * (self.distance ** 2 - self.radius ** 2)
        with np.errstate(invalid="ignore"):
            t = (-b - np.sqrt(inside)) / a
        return np.arctan2(t * ray[..., 0], self.distance - t * ray[..., 1]), self.height + t * ray[..., 2], t

    def reflect(self, right, up):
        """The point on the paper that shows in the mirror in this direction, and how high the ray touches the mirror."""
        angle, z, t = self.touch(right, up)
        ray = self.ahead + right[..., None] * self.side + up[..., None] * self.up
        nx, ny = np.sin(angle), -np.cos(angle)
        turn = 2 * (ray[..., 0] * nx + ray[..., 1] * ny)
        with np.errstate(invalid="ignore", divide="ignore"):
            down = np.where(ray[..., 2] < 0, -z / ray[..., 2], np.nan)
        x = self.radius * nx + down * (ray[..., 0] - turn * nx)
        y = self.radius * ny + down * (ray[..., 1] - turn * ny)
        return x, y, z

    def behind(self, x, y):
        """For points on the paper: where the eye sees them in the mirror. Not a number where it cannot."""
        far = np.hypot(x, y)
        limit = math.acos(self.radius / self.distance)      # the rim of the mirror as the eye sees it
        low, high = np.full(x.shape, -limit), np.full(x.shape, limit)

        def lean(angle):
            """Positive when the mirror would have to be touched further to the right."""
            px, py = self.radius * np.sin(angle), -self.radius * np.cos(angle)
            nx, ny = np.sin(angle), -np.cos(angle)
            ex, ey, gx, gy = -px, -self.distance - py, x - px, y - py
            # The tangent parts of both unit directions cancel where the two angles are equal.
            return ((gx * -ny + gy * nx) / np.maximum(np.hypot(gx, gy), 1e-9)
                    + (ex * -ny + ey * nx) / np.hypot(ex, ey))

        for _ in range(24):                                 # to a ten-millionth of a turn
            middle = (low + high) / 2
            right = lean(middle) > 0
            low, high = np.where(right, middle, low), np.where(right, high, middle)
        angle = (low + high) / 2
        px, py = self.radius * np.sin(angle), -self.radius * np.cos(angle)
        there, here = np.hypot(px, py + self.distance), np.hypot(x - px, y - py)
        z = self.height * here / (there + here)
        right, up = self.seen(px, py, z)
        lit = (far > self.radius) & ((x - px) * np.sin(angle) - (y - py) * np.cos(angle) > 0)
        return np.where(lit, right, np.nan), np.where(lit, up, np.nan)


def _edge(half, tall, foot, steps=60):
    """Points along the outline of a picture in the eye's view."""
    line = np.linspace(-1, 1, steps)
    across = np.concatenate([line * half, line * half, np.full(steps, -half), np.full(steps, half)])
    upward = np.concatenate([np.zeros(steps), np.full(steps, tall), (line + 1) / 2 * tall, (line + 1) / 2 * tall])
    return across, foot + upward


def place(scene, shape, paper):
    """The largest picture that fits: its half width and foot in the eye's view, and where the mirror stands on the page."""
    rim = math.tan(math.asin(scene.radius / scene.distance)) * scene.distance / math.hypot(scene.distance, scene.height)
    foot = float(scene.seen(np.array(0.0), np.array(-scene.radius), np.array(GAP))[1])
    best = None
    for page in (paper, paper[::-1]):
        room = page[0] - 2 * MARGIN, page[1] - 2 * MARGIN
        low, high, half, found = 0.0, rim * WIDEST, rim * WIDEST, None
        for _ in range(24):
            tall = 2 * half * shape[0] / shape[1]
            x, y, z = scene.reflect(*_edge(half, tall, foot))
            left, right = min(np.min(x), -scene.radius), max(np.max(x), scene.radius)
            front, back = min(np.min(y), -scene.radius), max(np.max(y), scene.radius)
            if np.isfinite(x).all() and right - left <= room[0] and back - front <= room[1]:
                found = (half, page, (page[0] / 2 - (left + right) / 2, page[1] / 2 + (front + back) / 2), float(np.max(z)))
                low = half
            else:
                high = half
            if low == high:                              # already as wide as the mirror allows
                break
            half = (low + high) / 2
        if found and (best is None or found[0] > best[0] * 1.001):
            best = found
    if best is None or best[0] < rim * 0.25:
        raise ValueError("the drawing does not fit on this paper. Use larger paper or a thinner mirror, or hold your eye higher")
    return best[0], foot, best[1], best[2], best[3]


def bend(picture, scene, half, foot, page, spot):
    """The drawing on the page. `picture` is rows x columns x 3, values 0 to 1."""
    high, wide = picture.shape[:2]
    rows, columns = (round(length / 25.4 * DPI) for length in page[::-1])
    out = np.ones((rows, columns, 3), np.float32)
    # A picture far finer than the print would leave speckles.
    fine = wide / (2 * half * scene.distance / 25.4 * DPI) / 2
    if fine > 1:
        picture = gaussian_filter(picture, (fine / 2, fine / 2, 0))
    step = 25.4 / DPI
    x, y, _ = scene.reflect(*_edge(half, 2 * half * high / wide, foot))
    first, last = (int(np.clip((spot[1] - edge) / step + pad, 0, rows)) for edge, pad in ((y.max(), -3), (y.min(), 3)))
    begin, end = (int(np.clip((spot[0] + edge) / step + pad, 0, columns)) for edge, pad in ((x.min(), -3), (x.max(), 3)))
    for start in range(first, last, 256):                # in strips, so that A3 does not need gigabytes
        y, x = np.mgrid[start:min(last, start + 256), begin:end].astype(np.float64)
        right, up = scene.behind((x + 0.5) * step - spot[0], spot[1] - (y + 0.5) * step)
        across = (right / half + 1) / 2 * wide - 0.5
        down = high - 0.5 - (up - foot) / (2 * half) * wide
        inside = (across > -0.5) & (across < wide - 0.5) & (down > -0.5) & (down < high - 0.5)
        for channel in range(3):
            values = map_coordinates(picture[..., channel], [down[inside], across[inside]], order=1, mode="nearest")
            out[start:start + len(x), begin:end, channel][inside] = values
    return out


def look(sheet, scene, page, spot, tall, side=1200):
    """The paper with the mirror on it, traced ray by ray from the eye."""
    corners = np.array([[a * page[0] - spot[0], spot[1] - b * page[1]] for a in (0, 1) for b in (0, 1)])
    right, up = scene.seen(corners[:, 0], corners[:, 1], np.zeros(4))
    top = float(scene.seen(np.array(0.0), np.array(scene.radius), np.array(tall))[1])
    left, right, low, high = right.min(), right.max(), up.min(), max(up.max(), top)
    pad = 0.04 * (right - left)
    left, right, low, high = left - pad, right + pad, low - pad, high + pad
    scale = side / max(right - left, high - low)
    fine = 2                                             # traced at twice the size, then averaged
    wide, deep = (max(2, round(span * scale)) for span in (right - left, high - low))
    b, a = np.mgrid[0:deep * fine, 0:wide * fine].astype(np.float64)
    a, b = left + (a + 0.5) / scale / fine, high - (b + 0.5) / scale / fine
    rows, columns = sheet.shape[:2]
    table = np.array([0.80, 0.77, 0.73], np.float32)

    def paper(x, y):
        across, down = (x + spot[0]) / page[0] * columns - 0.5, (spot[1] - y) / page[1] * rows - 0.5
        on = (across > -0.5) & (across < columns - 0.5) & (down > -0.5) & (down < rows - 0.5)
        color = np.broadcast_to(table, x.shape + (3,)).copy()
        for channel in range(3):
            color[..., channel][on] = map_coordinates(sheet[..., channel], [down[on], across[on]], order=1, mode="nearest")
        return color

    ray = scene.ahead + a[..., None] * scene.side + b[..., None] * scene.up
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ray[..., 2] < -1e-9, -scene.height / ray[..., 2], np.nan)
    image = paper(np.nan_to_num(t * ray[..., 0], nan=1e9), np.nan_to_num(t * ray[..., 1] - scene.distance, nan=1e9))
    angle, z, _ = scene.touch(a, b)
    mirror = (z >= 0) & (z <= tall)
    x, y, _ = scene.reflect(a, b)
    shown = paper(np.nan_to_num(x, nan=1e9), np.nan_to_num(y, nan=1e9))
    shown *= (0.96 - 0.25 * np.abs(np.sin(np.nan_to_num(angle))) ** 6)[..., None].astype(np.float32)
    image[mirror] = shown[mirror]
    # The lid: lines of sight that come down on the top of the mirror.
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ray[..., 2] < -1e-9, (tall - scene.height) / ray[..., 2], np.nan)
        lid = (t > 0) & (np.hypot(t * ray[..., 0], t * ray[..., 1] - scene.distance) < scene.radius)
    image[lid] = (0.88, 0.89, 0.91)
    image = image.reshape(deep, fine, wide, fine, 3).mean((1, 3))
    return Image.fromarray((np.clip(image, 0, 1) * 255).round().astype(np.uint8))


def make(rgb, alpha, settings, out_dir):
    background = str(settings.get("background", "#ffffff"))
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", background):
        raise ValueError(f"background {background!r} is not a hex colour such as #ffffff")
    rgb = np.asarray(rgb, np.float32)
    if min(rgb.shape[:2]) < 2:
        raise ValueError("the picture is too small to bend")
    if alpha is not None:
        behind = np.array([int(background[n:n + 2], 16) / 255 for n in (1, 3, 5)], np.float32)
        cover = np.asarray(alpha, np.float32)[..., None]
        rgb = rgb * cover + behind * (1 - cover)
    diameter, distance, height = (float(settings.get(name, default)) for name, default in (
        ("mirror_diameter", 70), ("eye_distance", 400), ("eye_height", 400)))
    if distance < diameter:
        raise ValueError("the eye is too close to the mirror: eye_distance must be more than mirror_diameter")
    scene = Scene(diameter, distance, height)
    half, foot, page, spot, tallest = place(scene, rgb.shape, PAPERS[str(settings.get("paper", "a4"))])
    needed = math.ceil(tallest / 5) * 5
    sheet = bend(rgb, scene, half, foot, page, spot)

    printed = Image.fromarray((np.clip(sheet, 0, 1) * 255).round().astype(np.uint8))
    draw = ImageDraw.Draw(printed)
    dots = DPI / 25.4
    x, y, r = spot[0] * dots, spot[1] * dots, scene.radius * dots
    draw.ellipse((x - r, y - r, x + r, y + r), outline=(130, 130, 130), width=3)
    font = ImageFont.load_default(max(18, min(38, r / 6)))
    draw.multiline_text((x, y), f"Mirror here\n{diameter:g} mm wide\n{needed} mm tall or more", fill=(130, 130, 130), font=font,
                        anchor="mm", align="center")
    document, preview = os.path.join(out_dir, "mirror-drawing.pdf"), os.path.join(out_dir, "preview.png")
    moment = time.gmtime(0)
    printed.save(document, "PDF", resolution=DPI, quality=95, title="Mirror drawing", creationDate=moment, modDate=moment)
    picture = look(np.asarray(printed, np.float32) / 255, scene, page, spot, max(needed, tallest) * 1.1)
    picture.save(preview, optimize=True)
    return {"document": {"path": document, "format": "pdf", "props": {
                "format": "pdf", "pages": 1, "page_mm": list(page), "mirror_height_mm": needed, "bytes": os.path.getsize(document)}},
            "preview": {"path": preview, "format": "png", "props": {"width": picture.width, "height": picture.height, "format": "png"}}}
