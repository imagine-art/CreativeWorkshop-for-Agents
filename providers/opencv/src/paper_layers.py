"""Paper layers: sheets with openings, one behind the other, each a step lighter or darker than the one in front.

A sheet always covers everything that the sheet in front of it covers. So a part that has come loose from its frame
finds paper right behind it, where it is glued on.
"""
import json
import os
import zipfile

import cv2
import numpy as np

import photos

LONGEST = 1400          # pixels along the longer side while the shapes are worked out
SMOOTH = 0.08           # how far a cut may be from the shape, in millimetres


class Unsuitable(ValueError):
    pass


def tones(light, count):
    """Limits between `count` groups of brightness, chosen so that every group is as even as it can be."""
    values = np.sort(light.ravel())[:: max(1, light.size // 50000)].astype(np.float64)
    if len(np.unique(values)) < count:
        raise Unsuitable(f"the picture has fewer than {count} different shades")
    centres = np.quantile(values, (np.arange(count) + 0.5) / count)
    if len(np.unique(centres)) < count:             # large plain areas: start from the range instead
        centres = np.linspace(values[0], values[-1], count)
    for _ in range(100):
        limits = (centres[1:] + centres[:-1]) / 2
        group = np.searchsorted(limits, values)
        moved = np.array([values[group == n].mean() if (group == n).any() else centres[n] for n in range(count)])
        if np.allclose(moved, centres, atol=0.01):
            break
        centres = moved
    return (centres[1:] + centres[:-1]) / 2


def _without_specks(mask, smallest):
    """Fill openings and drop pieces with fewer pixels than this."""
    for value in (0, 1):
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask == value).astype(np.uint8), connectivity=4 if value else 8)
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < smallest)
        mask[np.isin(labels, small[small > 0])] = 1 - value
    return mask


def sheets(light, count, border, detail, dark_in_front=True):
    """Masks of the paper from front to back, 1 where there is paper."""
    if not dark_in_front:
        light = 255 - light
    soft = cv2.GaussianBlur(light, (0, 0), max(0.6, detail / 2.5))
    inner = np.zeros(light.shape, np.uint8)
    inner[border:-border, border:-border] = 1
    round_tool = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, round(detail)) | 1,) * 2)
    stack, before = [], np.where(inner, 0, 1).astype(np.uint8)
    for limit in tones(soft[border:-border, border:-border], count):
        mask = ((soft < limit) | (inner == 0)).astype(np.uint8)
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, round_tool), cv2.MORPH_CLOSE, round_tool)
        mask = _without_specks(mask | before, 3 * detail * detail)
        mask |= before                              # nothing in front may be left without paper behind it
        stack.append(mask)
        before = mask
    stack.append(np.ones(light.shape, np.uint8))
    return stack


def outlines(mask, scale):
    """The edges of the openings and of the loose pieces, in millimetres, without the outside of the sheet."""
    found, tree = cv2.findContours(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes, loose = [], []
    for points, (_, _, _, parent) in zip(found, tree[0] if tree is not None else ()):
        line = points[:, 0].astype(np.float32) - 1
        if parent < 0 and line.min() <= 0:          # touches the edge of the paper: this is the sheet itself
            continue
        kernel = np.array([1, 2, 3, 2, 1], np.float32) / 9        # take the steps of the pixels off
        if len(line) > 12:
            line = sum(weight * np.roll(line, n - 2, 0) for n, weight in enumerate(kernel))
        line = cv2.approxPolyDP(line.astype(np.float32).reshape(-1, 1, 2), SMOOTH / scale, True)[:, 0]
        if len(line) > 2:
            (loose if parent < 0 else holes).append((line + 0.5) * scale)
    return holes, loose


def _path(line):
    return "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in line) + "Z"


def drawing(size, number, holes, loose, glue):
    """One sheet: red lines are cut, blue ones only show where the loose pieces of the sheet in front go."""
    wide, high = size
    cut = "".join(f'<path d="{_path(line)}"/>\n' for line in (*holes, *loose))
    marks = "".join(f'<path d="{_path(line)}"/>\n' for line in glue)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{wide:g}mm" height="{high:g}mm" viewBox="0 0 {wide:g} {high:g}">\n'
            f'<g id="marks" fill="none" stroke="#0000ff" stroke-width="0.1">\n{marks}</g>\n'
            f'<text x="2" y="{high - 1:g}" font-family="sans-serif" font-size="2.2" fill="#0000ff">{number}</text>\n'
            f'<g id="cut" fill="none" stroke="#ff0000" stroke-width="0.1">\n{cut}'
            f'<rect width="{wide:g}" height="{high:g}"/>\n</g>\n</svg>\n').encode()


def look(stack, colors, scale):
    """The stack from the front. Every sheet throws a soft shadow on the ones behind it."""
    image = np.empty((*stack[0].shape, 3), np.float32)
    image[:] = colors[-1]
    for mask, color in zip(stack[-2::-1], colors[-2::-1]):
        far = 1.2 / scale
        shadow = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.8, far))
        shadow = cv2.warpAffine(shadow, np.float32([[1, 0, far * 0.6], [0, 1, far * 0.9]]), mask.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        image *= (1 - 0.45 * shadow)[..., None]
        cover = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.6)[..., None]
        image = image * (1 - cover) + np.float32(color) * cover
    return np.rint(np.clip(image, 0, 255)).astype(np.uint8)


def make(bgr, alpha, settings, out_dir):
    if alpha is not None:
        cover = alpha.astype(np.float32)[..., None] / 255
        bgr = np.rint(bgr * cover + 255 * (1 - cover)).astype(np.uint8)
    count, wide, frame, detail = (int(settings.get("layers", 6)), float(settings.get("width", 200)),
                                  float(settings.get("frame", 10)), float(settings.get("detail", 1.5)))
    inside = wide - 2 * frame                       # the picture fills the frame and is not cut
    if inside < wide / 4:
        raise ValueError("the frame leaves too little room for the picture. Use a narrower frame or a larger width")
    high = round(inside * bgr.shape[0] / bgr.shape[1] + 2 * frame, 1)
    scale = max(wide, high) / LONGEST
    border = max(1, round(frame / scale))
    columns, rows = (max(2 * border + 8, round(length / scale)) for length in (wide, high))
    if min(columns, rows) - 2 * border < 40:
        raise ValueError("the picture is too narrow for this frame. Use a narrower frame")
    fit = cv2.resize(bgr, (columns - 2 * border, rows - 2 * border),
                     interpolation=cv2.INTER_AREA if bgr.shape[1] > columns else cv2.INTER_CUBIC)
    fit = cv2.copyMakeBorder(fit, border, border, border, border, cv2.BORDER_REPLICATE)
    light = cv2.cvtColor(fit, cv2.COLOR_BGR2LAB)[..., 0]
    in_front = settings.get("front", "dark") == "dark"
    stack = sheets(light, count, border, detail / scale, in_front)

    colors, before = [], np.zeros(light.shape, np.uint8)
    for mask in stack:                              # the colour of what is seen of each sheet
        seen = (mask == 1) & (before == 0)
        seen[:border] = seen[-border:] = seen[:, :border] = seen[:, -border:] = False
        colors.append(fit[seen].mean(0) if seen.any() else None)
        before = mask
    known = [n for n, color in enumerate(colors) if color is not None]
    colors = [colors[min(known, key=lambda other: (abs(other - n), other))] for n in range(count)]
    if settings.get("colors", "picture") == "white":
        colors = [np.array((246, 249, 250), np.float32)] * count

    archive, report, glue = os.path.join(out_dir, "paper-layers.zip"), [], []
    with zipfile.ZipFile(archive, "w") as z:
        def add(name, data):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)

        for n, (mask, color) in enumerate(zip(stack, colors), 1):
            holes, loose = outlines(mask, scale)
            name = f"sheet-{n:02d}.svg"
            add(name, drawing((wide, high), n, holes, loose, glue))
            report.append({"file": name, "place": "front" if n == 1 else "back" if n == count else f"{n} from the front",
                           "color": "#%02x%02x%02x" % tuple(int(round(float(value))) for value in color[::-1]),
                           "openings": len(holes), "loose_pieces": len(loose)})
            glue = loose
        add("sheets.json", json.dumps({"width_mm": wide, "height_mm": high, "sheets": report}, indent=1) + "\n")
    preview = os.path.join(out_dir, "preview.png")
    photos.write(preview, look(stack, colors, scale))
    return {"archive": {"path": archive, "format": "zip", "props": {
                "format": "zip", "sheets": count, "loose_pieces": sum(sheet["loose_pieces"] for sheet in report)}},
            "preview": {"path": preview, "format": "png", "props": {"width": columns, "height": rows, "format": "png"}}}
