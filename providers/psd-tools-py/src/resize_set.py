"""Resize a layered ad by moving and scaling each layer.

Each layer keeps its proportions. The solver tries several arrangements, scores
the ones that fit, and refuses a size that cannot hold the required layers.
"""
from __future__ import annotations

import io
import json
import os
import re
import zipfile

import numpy as np
from PIL import Image
from psd_tools import PSDImage

MAX_PIXELS = 16_000_000
MAX_SIDE = 8192
MAX_SIZES = 24
MIN_SIDE = 16
ROLE_WORDS = {
    "background": ("background", "backdrop", "bg"),
    "headline": ("headline", "heading", "title"),
    "product": ("product", "packshot", "bottle", "hero"),
    "logo": ("logo", "wordmark", "brandmark"),
    "button": ("button", "cta"),
}
# The widest a small part may be in a column, so a wordmark does not outgrow the headline.
SHARES = {"button": 0.6, "logo": 0.5}
FAMILIES = (
    ("stack", ("logo", "headline", "product", "button"), "down"),
    ("stack-low", ("logo", "product", "headline", "button"), "down"),
    ("row", ("logo", "headline", "product", "button"), "across"),
    ("row-product", ("logo", "product", "headline", "button"), "across"),
    ("split", ("logo", "headline", "button", "product"), "split"),
)


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


class Unreadable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def parse_sizes(text):
    sizes = []
    for item in str(text or "").split():
        found = re.fullmatch(r"(\d+)x(\d+)", item.lower())
        if not found:
            raise Unsuitable(f"{item} is not a size", "write widthxheight, such as 1080x1080")
        width, height = int(found[1]), int(found[2])
        if width < MIN_SIDE or height < MIN_SIDE:
            raise Unsuitable(f"{item} is smaller than {MIN_SIDE} pixels on a side",
                             "ask for a larger size")
        if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
            raise Unsuitable(f"{item} is above the size limit of {MAX_SIDE} pixels or {MAX_PIXELS} pixels",
                             "ask for a smaller size")
        sizes.append((width, height))
    if not sizes:
        raise Unsuitable("no size was given", "list sizes as widthxheight, separated by spaces")
    if len(sizes) > MAX_SIZES:
        raise Unsuitable(f"{len(sizes)} sizes is more than the limit of {MAX_SIZES}",
                         "ask for fewer sizes in one run")
    return sizes


def parse_roles(text):
    mapping = {}
    raw = str(text or "").strip()
    if not raw:
        return mapping
    for item in re.split(r"\s+(?=[A-Za-z]+=)", raw):
        if "=" not in item:
            raise Unsuitable(f"{item} is not a role", "write role=Layer name, such as headline=Title")
        role, name = item.split("=", 1)
        role, name = role.strip().lower(), name.strip()
        if role not in ROLE_WORDS:
            raise Unsuitable(f"{role} is not a known role",
                             "use headline, product, logo, button or background")
        if not name:
            raise Unsuitable(f"{role} has no layer name", "write role=Layer name")
        mapping[name] = role
    return mapping


def infer_role(name, mapping):
    if name in mapping:
        return mapping[name]
    lower = name.lower()
    parts = re.split(r"[^a-z]+", lower)
    for role, words in ROLE_WORDS.items():
        # A short word such as "cta" must stand alone, or "octagon" would be a button.
        if any(word in parts if len(word) < 4 else word in lower for word in words):
            return role
    return None


def _merge(parts):
    """Join the layers that share a role, each at its own place, so none is lost."""
    if len(parts) == 1:
        return parts[0]
    left = min(part["left"] for part in parts)
    top = min(part["top"] for part in parts)
    right = max(part["left"] + part["image"].width for part in parts)
    bottom = max(part["top"] + part["image"].height for part in parts)
    joined = Image.new("RGBA", (right - left, bottom - top), (0, 0, 0, 0))
    for part in parts:
        joined.alpha_composite(part["image"], (part["left"] - left, part["top"] - top))
    return {"name": " + ".join(part["name"] for part in parts), "role": parts[0]["role"],
            "image": joined, "left": left, "top": top}


def load_layers(path, mapping):
    if not os.path.isfile(path):
        raise Unreadable(f"file not found: {path}", "give the path of a layered PSD")
    with open(path, "rb") as handle:
        head = handle.read(4)
    if head != b"8BPS":
        raise Unreadable("this is not a Photoshop file with layers",
                         "save the ad as PSD with its layers, or run image.layers.to-psd first")
    psd = PSDImage.open(path)
    if psd.width * psd.height > MAX_PIXELS or max(psd.width, psd.height) > MAX_SIDE:
        raise Unsuitable("the source canvas is above the size limit",
                         "export a smaller layered file")
    if not len(psd):
        raise Unreadable("this file is one flat picture without layers",
                         "save it again with each part on its own layer")
    layers, unknown = [], []
    for layer in psd:
        if not layer.visible:
            continue
        picture = layer.composite()
        if picture is None:
            continue
        picture = picture.convert("RGBA")
        box = picture.getchannel("A").getbbox()
        if not box:
            continue
        image = picture.crop(box)
        role = infer_role(layer.name, mapping)
        if role is None:
            unknown.append(layer.name)
            continue
        layers.append({"name": layer.name, "role": role, "image": image,
                       "left": layer.left + box[0], "top": layer.top + box[1]})
    if unknown:
        raise Unsuitable(
            "these layers have no clear role: " + ", ".join(unknown),
            "name them headline, product, logo, button or background, or set roles",
        )
    if not layers:
        raise Unsuitable("no visible layer could be placed", "switch the ad layers on")
    if not any(layer["role"] == "background" for layer in layers):
        raise Unsuitable("the ad has no background layer", "add a layer named background")
    roles = dict.fromkeys(layer["role"] for layer in layers)
    layers = [_merge([layer for layer in layers if layer["role"] == role]) for role in roles]
    return layers, (psd.width, psd.height)


def _scale_to(image, max_w, max_h):
    width, height = image.size
    if width < 1 or height < 1 or max_w < 1 or max_h < 1:
        return None
    scale = min(max_w / width, max_h / height)
    new_w = max(1, min(max_w, int(width * scale)))
    new_h = max(1, min(max_h, int(round(new_w * height / width))))
    if new_h > max_h:
        new_h = max_h
        new_w = max(1, min(max_w, int(round(new_h * width / height))))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    used = new_w / width
    return resized, used, new_h / height


def _overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _inside(box, safe):
    return box[0] >= safe[0] and box[1] >= safe[1] and box[2] <= safe[2] and box[3] <= safe[3]


def cover_background(image, width, height):
    bw, bh = image.size
    scale = max(width / bw, height / bh)
    new_w = max(width, int(round(bw * scale)))
    new_h = max(height, int(round(bh * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = max(0, (new_w - width) // 2)
    top = max(0, (new_h - height) // 2)
    filled = resized.crop((left, top, left + width, top + height))
    if filled.size != (width, height):
        filled = filled.resize((width, height), Image.Resampling.LANCZOS)
    return filled, scale


def _weights(order):
    table = {"logo": 0.14, "headline": 0.18, "product": 0.54, "button": 0.14}
    raw = [table.get(role, 0.2) for role in order]
    total = sum(raw) or 1.0
    return [value / total for value in raw]


def _place_flow(by_role, order, direction, safe, gap):
    inner_w = safe[2] - safe[0]
    inner_h = safe[3] - safe[1]
    present = [role for role in order if role in by_role]
    if not present:
        return []
    weights = _weights(present)
    placed = []
    if direction == "down":
        usable = inner_h - gap * (len(present) - 1)
        cursor = safe[1]
        for role, weight in zip(present, weights):
            slot_h = max(1, int(usable * weight))
            fitted = _scale_to(by_role[role]["image"],
                               int(inner_w * SHARES.get(role, 1.0)), slot_h)
            if fitted is None:
                return None
            image, sx, sy = fitted
            x = safe[0] + max(0, (inner_w - image.size[0]) // 2)
            y = cursor
            placed.append(_item(by_role[role], image, x, y, sx, sy))
            cursor += image.size[1] + gap
        overflow = placed[-1]["box"][3] - safe[3]
        if overflow > 0:
            shift = min(overflow, placed[0]["box"][1] - safe[1])
            for item in placed:
                item["box"] = (item["box"][0], item["box"][1] - shift,
                               item["box"][2], item["box"][3] - shift)
        elif overflow < 0:
            shift = -overflow // 2
            for item in placed:
                item["box"] = (item["box"][0], item["box"][1] + shift,
                               item["box"][2], item["box"][3] + shift)
    else:
        usable = inner_w - gap * (len(present) - 1)
        cursor = safe[0]
        for role, weight in zip(present, weights):
            slot_w = max(1, int(usable * weight))
            cap_h = inner_h if role in ("product", "headline") else max(8, int(inner_h * 0.7))
            fitted = _scale_to(by_role[role]["image"], slot_w, cap_h)
            if fitted is None:
                return None
            image, sx, sy = fitted
            x = cursor
            y = safe[1] + max(0, (inner_h - image.size[1]) // 2)
            placed.append(_item(by_role[role], image, x, y, sx, sy))
            cursor += image.size[0] + gap
        overflow = placed[-1]["box"][2] - safe[2]
        if overflow > 0:
            shift = min(overflow, placed[0]["box"][0] - safe[0])
            for item in placed:
                item["box"] = (item["box"][0] - shift, item["box"][1],
                               item["box"][2] - shift, item["box"][3])
    return placed


def _place_split(by_role, safe, gap):
    inner_w = safe[2] - safe[0]
    inner_h = safe[3] - safe[1]
    left_w = max(8, int(inner_w * 0.42))
    right_x = safe[0] + left_w + gap
    right_w = safe[2] - right_x
    if right_w < 8:
        return None
    placed = []
    if "product" in by_role:
        fitted = _scale_to(by_role["product"]["image"], left_w, inner_h)
        if fitted is None:
            return None
        image, sx, sy = fitted
        x = safe[0] + max(0, (left_w - image.size[0]) // 2)
        y = safe[1] + max(0, (inner_h - image.size[1]) // 2)
        placed.append(_item(by_role["product"], image, x, y, sx, sy))
    text_roles = [role for role in ("logo", "headline", "button") if role in by_role]
    if text_roles:
        text_safe = (right_x, safe[1], safe[2], safe[3])
        text = _place_flow(by_role, text_roles, "down", text_safe, gap)
        if text is None:
            return None
        placed.extend(text)
    return placed


def _item(layer, image, x, y, sx, sy):
    return {
        "role": layer["role"],
        "name": layer["name"],
        "image": image,
        "source": layer["image"],
        "box": (x, y, x + image.size[0], y + image.size[1]),
        "scale_x": sx,
        "scale_y": sy,
    }


def _union(items):
    return (
        min(item["box"][0] for item in items),
        min(item["box"][1] for item in items),
        max(item["box"][2] for item in items),
        max(item["box"][3] for item in items),
    )


def spread_gaps(placed, safe, minimum_text):
    """Use leftover safe space as even gaps, without stretching a layer."""
    items = [item for item in placed if item["role"] != "background"]
    if len(items) < 2:
        return placed
    box = _union(items)
    room_h = safe[3] - safe[1]
    room_w = safe[2] - safe[0]
    tall = (box[3] - box[1]) < room_h * 0.92 and (box[2] - box[0]) >= room_w * 0.7
    wide = (box[2] - box[0]) < room_w * 0.92 and (box[3] - box[1]) >= room_h * 0.5
    ordered = sorted(items, key=lambda item: (item["box"][1], item["box"][0]) if tall or not wide
                     else (item["box"][0], item["box"][1]))
    rebuilt = []
    if tall:
        used = sum(item["box"][3] - item["box"][1] for item in ordered)
        extra = room_h - used
        gap = extra / (len(ordered) + 1)
        cursor = safe[1] + gap
        for item in ordered:
            height = item["box"][3] - item["box"][1]
            width = item["box"][2] - item["box"][0]
            x = safe[0] + max(0, (room_w - width) // 2)
            y = int(round(cursor))
            rebuilt.append({**item, "box": (x, y, x + width, y + height)})
            cursor += height + gap
    elif wide:
        used = sum(item["box"][2] - item["box"][0] for item in ordered)
        extra = room_w - used
        gap = extra / (len(ordered) + 1)
        cursor = safe[0] + gap
        for item in ordered:
            height = item["box"][3] - item["box"][1]
            width = item["box"][2] - item["box"][0]
            x = int(round(cursor))
            y = safe[1] + max(0, (room_h - height) // 2)
            rebuilt.append({**item, "box": (x, y, x + width, y + height)})
            cursor += width + gap
    else:
        return placed
    if not _valid(rebuilt, safe, minimum_text):
        return placed
    background = [item for item in placed if item["role"] == "background"]
    return background + rebuilt


def _valid(placed, safe, minimum_text):
    boxes = []
    for item in placed:
        if item["role"] == "background":
            continue
        if abs(item["scale_x"] - item["scale_y"]) > 0.03:
            return False
        if not _inside(item["box"], safe):
            return False
        if item["role"] == "headline" and (item["box"][3] - item["box"][1]) < minimum_text:
            return False
        for other in boxes:
            if _overlap(item["box"], other):
                return False
        boxes.append(item["box"])
    return True


def _score(placed, safe, short):
    area = max(1, (safe[2] - safe[0]) * (safe[3] - safe[1]))
    product = next((item for item in placed if item["role"] == "product"), None)
    headline = next((item for item in placed if item["role"] == "headline"), None)
    score = 0.0
    if product:
        box = product["box"]
        score += 2.0 * ((box[2] - box[0]) * (box[3] - box[1])) / area
    if headline:
        # A share of the short side, so the same shape gets the same layout at every scale.
        score += 7.0 * (headline["box"][3] - headline["box"][1]) / short
    score += 0.05 * len([item for item in placed if item["role"] != "background"])
    return score


def layout_one(layers, size, minimum_text, safe_area, keep, drop_order):
    width, height = size
    margin = int(round(min(width, height) * float(safe_area)))
    safe = (margin, margin, width - margin, height - margin)
    if safe[2] - safe[0] < 8 or safe[3] - safe[1] < 8:
        raise Unsuitable(f"{width}x{height} has no usable safe area",
                         "lower safe_area or ask for a larger size")
    by_role = {}
    for layer in layers:
        by_role[layer["role"]] = layer
    keep_roles = [role for role in str(keep).split() if role]
    drop_roles = [role for role in str(drop_order).split() if role]
    missing = [role for role in keep_roles if role not in by_role]
    if missing:
        raise Unsuitable("the ad is missing required layers: " + ", ".join(missing),
                         "add those layers or change keep")
    gap = max(2, int(round(min(width, height) * 0.03)))

    def search(active):
        local = {role: by_role[role] for role in active if role in by_role and role != "background"}
        best = None
        for _name, order, direction in FAMILIES:
            if width >= height * 3 and direction != "across":
                continue
            if height >= width * 2 and direction != "down":
                continue
            if direction == "split":
                placed = _place_split(local, safe, gap)
            else:
                placed = _place_flow(local, order, direction, safe, gap)
            if not placed or not _valid(placed, safe, minimum_text):
                continue
            score = _score(placed, safe, min(width, height))
            if best is None or score > best[0]:
                best = (score, placed)
        return None if best is None else best[1]

    active = [role for role in keep_roles if role in by_role]
    placed = search(active)
    dropped = []
    if placed is None:
        for role in drop_roles:
            if role in active and role != "background":
                active.remove(role)
                dropped.append(role)
                placed = search(active)
                if placed is not None:
                    break
    if placed is None:
        raise Unsuitable(
            f"{width}x{height} cannot hold the required layers without overlap or tiny text",
            "drop a layer, lower minimum_text, or ask for a larger size",
        )
    background = by_role["background"]
    filled, scale = cover_background(background["image"], width, height)
    placed = [{
        "role": "background", "name": background["name"], "image": filled,
        "box": (0, 0, width, height), "scale_x": scale, "scale_y": scale,
        "source": background["image"],
    }, *placed]
    placed = spread_gaps(placed, safe, minimum_text)
    return placed, dropped, safe


def render(placed, size):
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    for item in placed:
        canvas.alpha_composite(item["image"], (item["box"][0], item["box"][1]))
    return canvas


def _luma(rgb):
    return float(np.dot(np.asarray(rgb, dtype=np.float32), np.float32([0.2126, 0.7152, 0.0722])))


def contrast_ratio(picture, box):
    """Contrast of the layer against the background just outside its box."""
    rgb = picture.convert("RGB")
    width, height = rgb.size
    x0, y0, x1, y1 = box
    inside = np.asarray(rgb.crop((x0, y0, x1, y1)), dtype=np.float32)
    if inside.size == 0:
        return 0.0
    samples = []
    pad = 3
    bands = [
        (max(0, x0 - pad), y0, x0, y1),
        (x1, y0, min(width, x1 + pad), y1),
        (x0, max(0, y0 - pad), x1, y0),
        (x0, y1, x1, min(height, y1 + pad)),
    ]
    for band in bands:
        if band[2] > band[0] and band[3] > band[1]:
            samples.append(np.asarray(rgb.crop(band), dtype=np.float32).reshape(-1, 3))
    if not samples:
        return 99.0
    around = np.concatenate(samples, axis=0)
    layer = _luma(inside.reshape(-1, 3).mean(axis=0))
    ground = _luma(around.mean(axis=0))
    light, dark = max(layer, ground), min(layer, ground)
    return (light + 1.0) / (dark + 1.0)


def _store(archive, name, data):
    """Write one file with a fixed date, so two runs give the same ZIP."""
    entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    entry.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(entry, data)


def apply(path, settings, out_dir):
    sizes = parse_sizes(settings.get("sizes"))
    mapping = parse_roles(settings.get("roles", ""))
    minimum_text = int(settings.get("minimum_text", 12))
    safe_area = float(settings.get("safe_area", 0.06))
    keep = str(settings.get("keep", "headline product logo button background"))
    drop_order = str(settings.get("drop_order", "button logo"))
    layers, canvas = load_layers(path, mapping)

    os.makedirs(out_dir, exist_ok=True)
    report = {"source": {"width": canvas[0], "height": canvas[1]}, "sizes": []}
    archive_path = os.path.join(out_dir, "archive.zip")
    layout_path = os.path.join(out_dir, "layout.json")

    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for width, height in sizes:
            placed, dropped, safe = layout_one(
                layers, (width, height), minimum_text, safe_area, keep, drop_order)
            picture = render(placed, (width, height))
            name = f"{width}x{height}.png"
            data = io.BytesIO()
            picture.convert("RGB").save(data, format="PNG")
            _store(archive, name, data.getvalue())
            entries = []
            for item in placed:
                if item["role"] != "background":
                    ratio = contrast_ratio(picture, item["box"])
                    if ratio < 1.08:
                        raise Unsuitable(
                            f"{width}x{height} leaves {item['role']} with too little contrast",
                            "use a darker background or a lighter layer",
                        )
                entries.append({
                    "role": item["role"], "name": item["name"],
                    "x": item["box"][0], "y": item["box"][1],
                    "width": item["box"][2] - item["box"][0],
                    "height": item["box"][3] - item["box"][1],
                    "scale_x": round(float(item["scale_x"]), 4),
                    "scale_y": round(float(item["scale_y"]), 4),
                })
            report["sizes"].append({
                "width": width, "height": height, "file": name,
                "safe": list(safe), "dropped": dropped, "layers": entries,
            })
        payload = json.dumps(report, indent=2).encode("utf-8")
        _store(archive, "layout.json", payload)
    with open(layout_path, "wb") as handle:
        handle.write(payload)
    return {
        "archive": {"path": archive_path, "format": "zip", "props": {"sizes": len(sizes)}},
        "layout": {"path": layout_path, "format": "json", "props": {"sizes": len(sizes)}},
    }
