"""String art: wind one thread from nail to nail, each time along the run that covers the darkest path.

What a run darkens is taken off the picture, so later runs go where shade is still missing.
"""
import io
import json
import math
import os
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from skimage.draw import line, line_aa

import depth

SIDE = 500            # the board is worked out at this many pixels
SKIP = 0.08           # runs between nails closer than this share of the ring add nothing but rim


def shade(path):
    """How dark each point inside the ring should be, 0 to 1, from the centre square."""
    with Image.open(path) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I;16"):          # scanners and Macs often store the bytes in the other order (I;16B)
            im = depth.gray16(im)
        elif im.mode in ("I", "F"):         # Pillow's own conversion clips them to black and white
            im = Image.fromarray(np.rint(depth.unit(np.asarray(im)) * 255).astype(np.uint8), "L")
        rgba = im.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    white.alpha_composite(rgba)
    grey = ImageOps.fit(white.convert("L"), (SIDE, SIDE), Image.LANCZOS)
    dark = 1 - np.asarray(grey, dtype=np.float32) / 255
    y, x = np.ogrid[:SIDE, :SIDE]
    centre = (SIDE - 1) / 2
    dark[(x - centre) ** 2 + (y - centre) ** 2 > centre ** 2] = 0
    if dark.max() < 0.05:
        raise ValueError("the picture is nearly white, so there is nothing to wind")
    return dark


def ring(nails):
    """Pixel position (row, column) of every nail, number 0 at the top, going clockwise."""
    centre = (SIDE - 1) / 2
    angle = 2 * np.pi * np.arange(nails) / nails
    return np.stack([centre - centre * np.cos(angle), centre + centre * np.sin(angle)], 1).round().astype(int)


def wind(dark, nails, most, strength):
    """The nails the thread visits, starting at nail 0."""
    points = ring(nails)
    need = dark.ravel().copy()
    skip = max(1, round(nails * SKIP))
    paths = {}

    def path(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in paths:
            rows, columns = line(*points[key[0]], *points[key[1]])
            paths[key] = rows * SIDE + columns
        return paths[key]

    order, used = [0], set()
    for _ in range(most):
        here = order[-1]
        best, gain = None, 0.0
        for there in range(nails):
            apart = abs(there - here)
            if min(apart, nails - apart) < skip or (min(here, there), max(here, there)) in used:
                continue
            pixels = need[path(here, there)]
            # how much closer to the picture the board gets: overshooting a light spot counts against
            value = float(np.mean(pixels ** 2 - (pixels - strength) ** 2))
            if value > gain:
                best, gain = there, value
        if best is None:
            break
        used.add((min(here, best), max(here, best)))
        need[path(here, best)] -= strength
        order.append(best)
    return order


def preview(order, nails, strength, side=1000):
    points = ring(nails) * ((side - 1) / (SIDE - 1))
    light = np.ones((side, side), np.float32)
    keep = 1 - strength * 0.9
    for a, b in zip(order, order[1:]):
        rows, columns, cover = line_aa(*points[a].round().astype(int), *points[b].round().astype(int))
        light[rows, columns] *= 1 - (1 - keep) * cover.astype(np.float32)
    return Image.fromarray((light * 255).round().astype(np.uint8))


def template(nails, diameter):
    """The ring at real size: a dot per nail, every tenth numbered."""
    radius, pad = diameter / 2, 12
    size = diameter + 2 * pad
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}mm" height="{size}mm" viewBox="0 0 {size} {size}">',
             f'<circle cx="{size / 2}" cy="{size / 2}" r="{radius}" fill="none" stroke="#999" stroke-width="0.3"/>']
    for i in range(nails):
        angle = 2 * math.pi * i / nails
        sx, sy = math.sin(angle), -math.cos(angle)
        parts.append(f'<circle cx="{size / 2 + radius * sx:.2f}" cy="{size / 2 + radius * sy:.2f}" r="0.6"/>')
        if i % 10 == 0:
            parts.append(f'<text x="{size / 2 + (radius + 6) * sx:.2f}" y="{size / 2 + (radius + 6) * sy + 1.2:.2f}" '
                         f'font-size="3.5" font-family="sans-serif" text-anchor="middle">{i}</text>')
    return "\n".join(parts) + "\n</svg>\n"


def make(path, settings, out_dir):
    nails = int(settings.get("nails", 200))
    diameter = int(settings.get("diameter", 400))
    strength = int(settings.get("strength", 18)) / 100
    order = wind(shade(path), nails, int(settings.get("lines", 2000)), strength)
    if len(order) < 2:
        raise ValueError("no run of thread brings the board closer to the picture; try a lower strength")
    length = sum(math.sin(math.pi * abs(b - a) / nails) * diameter for a, b in zip(order, order[1:])) / 1000
    steps = [f"Start at nail 0 (top, numbers go clockwise). {len(order) - 1} runs, about {length:.0f} m of thread."]
    steps += [f"{start:5d}-{min(start + 9, len(order) - 1):<5d} " + " ".join(map(str, order[start:start + 10]))
              for start in range(1, len(order), 10)]
    picture = io.BytesIO()
    preview(order, nails, strength).save(picture, "PNG")
    report = {"nails": nails, "runs": len(order) - 1, "diameter_mm": diameter, "thread_m": round(length, 1)}
    files = {"preview.png": picture.getvalue(), "template.svg": template(nails, diameter).encode(),
             "steps.txt": ("\n".join(steps) + "\n").encode(), "report.json": (json.dumps(report) + "\n").encode()}
    out = os.path.join(out_dir, "string-art.zip")
    with zipfile.ZipFile(out, "w") as z:
        for name, blob in files.items():
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, blob)
    return {"archive": {"path": out}}
