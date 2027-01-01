"""ColorAide provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

This file is the whole adapter. It knows ColorAide and the protocol; it knows nothing about
the rest of CreativeWorkshop.
"""
import json
import math
import os
import random
import re
import sys
import xml.etree.ElementTree as ET

import coloraide
from coloraide import Color
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dark_mode  # noqa: E402
import gradient as gradient_mod  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
import palettes  # noqa: E402
from palettes import parse_color  # noqa: E402
_color = parse_color
_read_text = palettes.read_text

PROVIDER = "coloraide"


# ---------------------------------------------------------------- helpers

def _read_json(path):
    return json.loads(palettes.read_text(path))


def _write_json(output_dir, name, payload, props):
    path = os.path.join(output_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return {"path": path, "format": "json", "props": props}


def _color_string(payload, key="color"):
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get(key), str):
        return payload[key]
    raise ValueError(f"expected a colour string or a JSON object with a string {key!r} field")


def _to_srgb(color, mapping="oklch-chroma"):
    # fit() maps into the sRGB gamut but may leave the colour in its current space,
    # so convert afterwards before reading the sRGB channels.
    return color.clone().fit("srgb", method=mapping).convert("srgb")


def _rgb8(srgb):
    channels = [max(0.0, min(1.0, float(v))) for v in srgb.coords(nans=False)[:3]]
    return [int(round(v * 255)) for v in channels]


def _hex(rgb):
    return "#" + "".join(f"{v:02x}" for v in rgb)


def _swatch(color, mapping="oklch-chroma", source=None):
    srgb = _to_srgb(color, mapping)
    rgb = _rgb8(srgb)
    swatch = {"hex": _hex(rgb), "rgb": rgb}
    if isinstance(source, dict):
        for keep in ("name", "share"):
            if keep in source:
                swatch[keep] = source[keep]
    if color.alpha() < 1.0:
        swatch["alpha"] = round(float(color.alpha()), 4)
    return swatch


def _channel(value, maximum):
    number = float(value)
    if isinstance(value, bool) or not math.isfinite(number):
        raise ValueError("palette RGB and alpha channels must be finite numbers")
    return max(0.0, min(maximum, number)) / maximum


def _swatch_color(item):
    if isinstance(item, str):
        return parse_color(item), None
    if not isinstance(item, dict):
        raise ValueError("palette colours must be strings or objects with hex or rgb")
    if isinstance(item.get("hex"), str):
        color = parse_color(item["hex"])
    elif isinstance(item.get("rgb"), list) and len(item["rgb"]) == 3:
        color = Color("srgb", [_channel(v, 255.0) for v in item["rgb"]])
    else:
        raise ValueError("palette colours need a 'hex' or a three-number 'rgb' field")
    if "alpha" in item:
        color = color.set("alpha", _channel(item["alpha"], 1.0))
    return color, item


def _load_palette(path, *, allow_list=False):
    return _palette_with_notes(path, allow_list=allow_list)[1]


def _palette_with_notes(path, *, allow_list=False):
    """The kind of file, its colours as (colour, what the file tells about it), and what could not be read."""
    kind, items, skipped = palettes.read(path)
    if items is None:
        payload = _read_json(path)
        items = payload.get("colors") if isinstance(payload, dict) else None
        if allow_list and isinstance(payload, list):
            items = payload
    if skipped and not items:
        raise ValueError(f"no colour of this palette can be read: {', '.join(skipped[:5])}")
    if not isinstance(items, list) or not items:
        raise ValueError("palette must contain a non-empty 'colors' list" if kind == "palette" else f"this {kind.upper()} file has no colours")
    return kind, [_swatch_color(item) for item in items], skipped


def _write_palette(output_dir, swatches, extra_props=None):
    payload = {"colors": swatches, "count": len(swatches)}
    path = os.path.join(output_dir, "palette.palette")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    props = {"count": len(swatches), "colors": [s["hex"] for s in swatches]}
    if extra_props:
        props.update(extra_props)
    return {"path": path, "format": "palette", "props": props}


# ---------------------------------------------------------------- pattern geometry
# Each style draws one period; _pattern_wrap repeats it across the edges, so every style is seamless.

def _pattern_ring(x, y, radius, count, turn=0.0, stretch=1.0):
    radii = radius if isinstance(radius, list) else [radius] * count
    return [(x + r * math.cos(turn + 2 * math.pi * n / count),
             y + r * stretch * math.sin(turn + 2 * math.pi * n / count)) for n, r in enumerate(radii)]


def _pattern_dots(rng, size, cells):
    cell = size / cells
    return [("circle", (i + 0.5 + 0.5 * (rng.random() - 0.5)) * cell, (j + 0.5 + 0.5 * (rng.random() - 0.5)) * cell,
             cell * (0.18 + 0.22 * rng.random())) for j in range(cells) for i in range(cells)]


def _pattern_blobs(rng, size, cells):
    cell = size / cells
    shapes = []
    for j in range(cells):
        for i in range(cells):
            x = (i + 0.5 + 0.4 * (rng.random() - 0.5)) * cell
            y = (j + 0.5 + 0.4 * (rng.random() - 0.5)) * cell
            radii = [cell * (0.25 + 0.25 * rng.random()) for _ in range(7)]
            shapes.append(("curve", _pattern_ring(x, y, radii, 7, rng.random() * math.pi)))
    return shapes


def _pattern_stripes(rng, size, cells):
    width = size / cells
    return [("polygon", [(k * width, 0), ((k + 1) * width, 0), ((k + 1) * width - size, size),
                         (k * width - size, size)]) for k in range(cells)]


def _pattern_waves(rng, size, cells):
    height = size / cells
    swing = height * (0.2 + 0.2 * rng.random())       # under half a band, so two edges never cross
    bends = 1 + int(rng.random() * 3)
    phases = [rng.random() * 0.5 for _ in range(cells)]
    steps = 24 * bends

    def edge(k):
        return [(size * n / steps,
                 k * height + swing * math.sin(2 * math.pi * (bends * n / steps + phases[k % cells])))
                for n in range(steps + 1)]

    return [("polygon", edge(k) + edge(k + 1)[::-1]) for k in range(cells)]


def _pattern_triangles(rng, size, cells):
    cell = size / cells
    nudge = [[(0.7 * (rng.random() - 0.5), 0.7 * (rng.random() - 0.5)) for _ in range(cells)] for _ in range(cells)]

    def point(i, j):
        dx, dy = nudge[j % cells][i % cells]
        return (i + dx) * cell, (j + dy) * cell

    shapes = []
    for j in range(cells):
        for i in range(cells):
            a, b, c, d = point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)
            halves = ([a, b, c], [a, c, d]) if rng.random() < 0.5 else ([a, b, d], [b, c, d])
            shapes += [("polygon", half) for half in halves]
    return shapes


def _pattern_hex_rows(cells):
    """The even number of rows that brings a tile of regular hexagons closest to square."""
    return max(2, 2 * round(cells / math.sqrt(3)))


def _pattern_height(style, size, cells):
    if style != "hexagons":
        return size
    return round(_pattern_hex_rows(cells) * size / cells * math.sqrt(3) / 2)


def _pattern_hexagons(rng, size, cells):
    # an even number of rows lets the half step of every other row repeat
    rows = _pattern_hex_rows(cells)
    across, down = size / cells, _pattern_height("hexagons", size, cells) / rows
    return [("polygon", [(x * across, y * down) for x, y in
                         ((i + (j % 2) / 2 + dx, j + dy) for dx, dy in
                          ((0, -2 / 3), (0.5, -1 / 3), (0.5, 1 / 3), (0, 2 / 3), (-0.5, 1 / 3), (-0.5, -1 / 3)))])
            for j in range(rows) for i in range(cells)]


_PATTERN_STYLES = {"dots": _pattern_dots, "blobs": _pattern_blobs, "stripes": _pattern_stripes,
                   "waves": _pattern_waves, "triangles": _pattern_triangles, "hexagons": _pattern_hexagons}


def _pattern_bounds(shape):
    if shape[0] == "circle":
        _, x, y, r = shape
        return x - r, y - r, x + r, y + r
    # the curve through the points can bulge past them a little, so leave room
    spare = 0.0
    xs, ys = [p[0] for p in shape[1]], [p[1] for p in shape[1]]
    if shape[0] == "curve":
        spare = 0.25 * max(max(xs) - min(xs), max(ys) - min(ys))
    return min(xs) - spare, min(ys) - spare, max(xs) + spare, max(ys) + spare


def _pattern_shifted(shape, dx, dy):
    if shape[0] == "circle":
        return "circle", shape[1] + dx, shape[2] + dy, shape[3]
    return shape[0], [(x + dx, y + dy) for x, y in shape[1]]


def _pattern_wrap(shape, size, repeat=1, height=None):
    """Every copy of a shape, one tile apart, that shows on a picture `repeat` tiles wide and high."""
    height = height or size
    copies = []
    for dy in range(-height, height * (repeat + 1), height):
        for dx in range(-size, size * (repeat + 1), size):
            copy = _pattern_shifted(shape, dx, dy)
            left, top, right, bottom = _pattern_bounds(copy)
            if right > 1e-6 and bottom > 1e-6 and left < size * repeat - 1e-6 and top < height * repeat - 1e-6:
                copies.append(copy)
    return copies


def _pattern_points(shape):
    """The outline of any shape as straight edges, fine enough to look round."""
    if shape[0] == "polygon":
        return shape[1]
    if shape[0] == "circle":
        _, x, y, r = shape
        return _pattern_ring(x, y, r, 64)
    p, points = shape[1], []
    n = len(p)
    for i in range(n):      # the same smooth curve that _outline draws
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        one = (b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6)
        two = (c[0] - (d[0] - b[0]) / 6, c[1] - (d[1] - b[1]) / 6)
        for step in range(12):
            t = step / 12
            u = 1 - t
            points.append(tuple(u ** 3 * b[k] + 3 * u * u * t * one[k] + 3 * u * t * t * two[k] + t ** 3 * c[k]
                                for k in (0, 1)))
    return points


def _pattern_overlap(style, shape, by=0.5):
    """A tile grown a little under its neighbours, so smoothing leaves no hairline between them."""
    points = shape[1]
    if style == "waves":      # a long band: only its lower edge (the second half) needs to move
        half = len(points) // 2
        return "polygon", points[:half] + [(x, y + by) for x, y in points[half:]]
    cx, cy = (sum(p[k] for p in points) / len(points) for k in (0, 1))
    return "polygon", [(x + by * (x - cx) / (math.hypot(x - cx, y - cy) or 1),
                        y + by * (y - cy) / (math.hypot(x - cx, y - cy) or 1)) for x, y in points]


def _pattern_clip(shape, width, height):
    """The shape cut to the picture, so that nothing hangs over its edges. None when nothing is left."""
    left, top, right, bottom = _pattern_bounds(shape)
    if left >= 0 and top >= 0 and right <= width and bottom <= height:
        return shape                      # wholly inside: keep circles and curves as they are
    points = _pattern_points(shape)
    for axis, limit, sign in ((0, 0, 1), (0, width, -1), (1, 0, 1), (1, height, -1)):
        kept = []
        for i, b in enumerate(points):
            a = points[i - 1]
            a_in, b_in = sign * (a[axis] - limit) >= 0, sign * (b[axis] - limit) >= 0
            if a_in != b_in:
                t = (limit - a[axis]) / (b[axis] - a[axis])
                kept.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if b_in:
                kept.append(b)
        points = kept
        if len(points) < 3:
            return None
    return "polygon", points


def _pattern_layout(style, seed, size, cells):
    """([shapes of one period], the random source, for colouring them)."""
    rng = random.Random(seed)
    return _PATTERN_STYLES[style](rng, size, cells), rng


# ---------------------------------------------------------------- capabilities

def convert_values(params):
    s = params["settings"]
    text = _color_string(_read_json(params["inputs"]["color"]["path"]))
    source = parse_color(text)
    target = source.convert(s["space"])
    names = Color.CS_MAP[s["space"]].channels
    values = dict(zip(names, target.coords(nans=False)))
    values["alpha"] = target.alpha(nans=False)
    srgb = _to_srgb(source, s["mapping"])
    rgb = _rgb8(srgb)
    report = {
        "input": text,
        "space": s["space"],
        "values": values,
        "css": target.to_string(fit=s["mapping"]),
        "hex": _hex(rgb),
        "rgb": rgb,
        "in_srgb_gamut": source.in_gamut("srgb"),
    }
    out = _write_json(params["output_dir"], "converted", report,
                      {"space": s["space"], "hex": report["hex"]})
    return {"outputs": {"converted": out}}


def accessibility_contrast(params):
    payload = _read_json(params["inputs"]["colors"]["path"])
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object with foreground and background colours")
    foreground, background = payload.get("foreground"), payload.get("background")
    if not isinstance(foreground, str) or not isinstance(background, str):
        raise ValueError("contrast JSON needs string 'foreground' and 'background' fields")
    front, back = parse_color(foreground), parse_color(background)
    if back.alpha(nans=False) < 1:
        raise ValueError("the background is see-through, so its contrast depends on what is behind it. "
                         "Give the solid colour that people see")
    ratio = Color.layer([front, back]).contrast(back)
    passes = {
        "aa_normal": ratio >= 4.5,
        "aa_large": ratio >= 3.0,
        "aaa_normal": ratio >= 7.0,
        "aaa_large": ratio >= 4.5,
    }
    report = {"foreground": foreground, "background": background,
              "ratio": math.floor(ratio * 100 + 1e-9) / 100, "passes": passes}
    out = _write_json(params["output_dir"], "contrast", report,
                      {"ratio": report["ratio"], "aa_normal": passes["aa_normal"],
                       "aaa_normal": passes["aaa_normal"]})
    return {"outputs": {"report": out}}


CONTRAST_LEVELS = {"large-text": 3.0, "text": 4.5, "strict": 7.0}      # WCAG 2.1: AA large, AA and AAA


def _readable(color, back, wanted):
    """The closest lightness at which a colour stands out from the background, or None when none does."""
    base, best = color.clone().set("alpha", 1).convert("oklch"), None
    start = base["lightness"]

    def at(lightness):
        # Judge the colour that is saved, after it was fitted to the screen and rounded to a hex code.
        return Color(_hex(_rgb8(_to_srgb(base.clone().set("lightness", lightness)))))

    if at(start).contrast(back) >= wanted:
        return at(start)
    for end in (0.0, 1.0):
        if at(end).contrast(back) < wanted:
            continue
        near, far = start, end
        for _ in range(14):
            middle = (near + far) / 2
            near, far = (near, middle) if at(middle).contrast(back) >= wanted else (middle, far)
        if best is None or abs(far - start) < abs(best - start):
            best = far
    return None if best is None else at(best)


def accessibility_fix_contrast(params):
    s = params["settings"]
    entries = _load_palette(params["inputs"]["palette"]["path"])
    back, wanted = parse_color(s["background"]), CONTRAST_LEVELS[s["level"]]
    if back.alpha(nans=False) < 1:
        raise ValueError("the background is see-through, so its contrast depends on what is behind it. "
                         "Give the solid colour that people see")
    back = Color(_hex(_rgb8(_to_srgb(back))))
    swatches, changes = [], []
    for color, item in entries:
        # Compare displayed colours on both sides, including saved transparency.
        swatch = _swatch(color, source=item)
        if "alpha" in swatch:
            swatch["alpha"] = float(color.alpha())
        seen = Color.layer([_swatch_color(swatch)[0], back])
        before = Color(_swatch(seen)["hex"])
        old = before.contrast(back)
        changed = old < wanted
        if changed:
            fixed = _readable(before, back, wanted)
            if fixed is None:
                most = max(Color(end).contrast(back) for end in ("black", "white"))
                raise ValueError(f"no colour reaches {wanted:g}:1 on {back.to_string(hex=True)}: black or white gives at most "
                                 f"{math.floor(most * 100) / 100:g}:1. Choose a lighter or darker background, or a lower level")
            swatch = _swatch(fixed, source=item)
        after = Color(swatch["hex"]) if changed else before
        swatches.append(swatch)
        changes.append({**({"name": swatch["name"]} if "name" in swatch else {}), "before": _swatch(before)["hex"],
                        "after": _swatch(after)["hex"], "changed": changed, "ratio_before": math.floor(old * 100 + 1e-9) / 100,
                        "ratio_after": math.floor(after.contrast(back) * 100 + 1e-9) / 100})
    count = sum(change["changed"] for change in changes)
    report = {"background": back.to_string(hex=True), "wanted_ratio": wanted, "changed": count, "colors": changes}
    return {"outputs": {
        "palette": _write_palette(params["output_dir"], swatches, {"changed": count, "background": report["background"]}),
        "report": _write_json(params["output_dir"], "contrast", report, {"changed": count, "wanted_ratio": wanted})}}


def accessibility_simulate_cvd(params):
    s = params["settings"]
    entries = _load_palette(params["inputs"]["palette"]["path"])
    swatches = []
    for color, item in entries:
        changed = color.filter(s["condition"], s["amount"], method=s["method"])
        swatches.append(_swatch(changed, source=item))
    out = _write_palette(params["output_dir"], swatches, {"condition": s["condition"]})
    return {"outputs": {"palette": out}}


def _tints_and_shades(base, space, count):
    """The shades and tints of a colour, from dark to light.

    In HSL the saturation of white is nothing divided by nothing, and ColorAide gets a half out of the rounding. Its
    tints drifted towards that half, so a grey turned pink and a pale colour turned strong. Mixing a colour with white
    leaves its HSL saturation as it is, so a tint keeps the saturation of its colour here.
    """
    colors = base.harmony("mono", space=space, count=count)
    if space == "hsl":
        own = base.convert("hsl")
        light, strength = own.get("lightness", nans=False), own.get("saturation", nans=False)
        for color in colors:
            if color.get("lightness", nans=False) > light:
                color.set("saturation", strength)
    if base.is_achromatic():
        # A grey has only greys beside it, also where the three channels of one would round apart.
        colors = [Color("srgb", [sum(color.convert("srgb").coords(nans=False)) / 3] * 3, color.alpha())
                  for color in colors]
    return colors


def palette_harmony(params):
    s = params["settings"]
    text = _color_string(_read_json(params["inputs"]["color"]["path"]))
    base = parse_color(text)
    if s["harmony"] == "mono":
        colors = _tints_and_shades(base, s["space"], s["count"])
    else:
        colors = base.harmony(s["harmony"], space=s["space"])
    swatches = [_swatch(color) for color in colors]
    out = _write_palette(params["output_dir"], swatches, {"harmony": s["harmony"]})
    return {"outputs": {"palette": out}}


def palette_scale(params):
    s = params["settings"]
    entries = _load_palette(params["inputs"]["palette"]["path"])
    if len(entries) < 2:
        raise ValueError("a palette needs at least two colours to build a scale")
    colors = [color for color, _ in entries]
    scaled = Color.steps(colors, steps=s["steps"], space=s["space"])
    swatches = [_swatch(color) for color in scaled]
    out = _write_palette(params["output_dir"], swatches, {"space": s["space"]})
    return {"outputs": {"palette": out}}


def palette_swatches(params):
    entries = _load_palette(params["inputs"]["palette"]["path"])
    size = params["settings"]["size"]
    columns = min(params["settings"]["columns"], len(entries))
    rows = (len(entries) + columns - 1) // columns
    width, height = columns * size, rows * size
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width), height=str(height),
                     viewBox=f"0 0 {width} {height}", attrib={"font-family": "DejaVu Sans Mono, Consolas, monospace"})
    ET.SubElement(svg, "title").text = f"Palette of {len(entries)} colours"
    ET.SubElement(svg, "rect", width="100%", height="100%", fill="#ffffff")
    for i, (color, item) in enumerate(entries):
        rgb = _rgb8(_to_srgb(color))
        code = _hex(rgb)
        alpha = color.alpha(nans=False)
        label = code if alpha == 1 else f"{code}{round(alpha * 255):02x}"
        visible = Color.layer([Color(code).set("alpha", alpha), "white"])
        ink = max(("#000000", "#ffffff"), key=visible.contrast)
        x, y = (i % columns) * size, (i // columns) * size
        tile = ET.SubElement(svg, "g", id=f"swatch-{i + 1}", fill=ink,
                             transform=f"translate({x} {y}) scale({size / 200})")
        ET.SubElement(tile, "rect", x="4", y="4", width="192", height="192", rx="10", fill=code,
                      stroke="#000000", attrib={"stroke-opacity": "0.1", "fill-opacity": str(alpha)})
        ET.SubElement(tile, "text", x="20", y="33", attrib={"font-size": "14"}).text = f"{i + 1:02d}"
        share = item.get("share") if item else None
        if type(share) in (int, float) and 0 <= share <= 1:
            ET.SubElement(tile, "text", x="180", y="33",
                          attrib={"font-size": "14", "text-anchor": "end"}).text = f"{share:.1%}"
        ET.SubElement(tile, "text", x="20", y="150",
                      attrib={"font-size": "30" if alpha == 1 else "26", "font-weight": "bold"}).text = label.upper()
        ET.SubElement(tile, "text", x="20", y="176",
                      attrib={"font-size": "14"}).text = f"RGB {rgb[0]} {rgb[1]} {rgb[2]}"

    path = os.path.join(params["output_dir"], "swatches.svg")
    ET.indent(svg)
    ET.ElementTree(svg).write(path, encoding="utf-8")
    props = {"width": width, "height": height, "count": len(entries), "columns": columns, "rows": rows}
    return {"outputs": {"vector": {"path": path, "format": "svg", "props": props}}}


def palette_export_tokens(params):
    entries = _load_palette(params["inputs"]["palette"]["path"])
    prefix = params["settings"]["prefix"].strip()
    if not prefix or prefix.startswith("$") or any(c in prefix for c in "{}."):
        raise ValueError("token prefix must be non-empty, cannot start with $ or contain braces or dots")
    tokens = {}
    for i, (color, item) in enumerate(entries, start=1):
        srgb = _to_srgb(color)
        value = {
            "colorSpace": "srgb",
            "components": [round(max(0.0, min(1.0, v)), 8) for v in srgb.coords(nans=False)],
            "alpha": round(srgb.alpha(nans=False), 8),
            "hex": _hex(_rgb8(srgb)),
        }
        token = {"$type": "color", "$value": value}
        if item and isinstance(item.get("name"), str) and item["name"].strip():
            token["$description"] = item["name"]
        tokens[f"{prefix}-{i}"] = token
    out = _write_json(params["output_dir"], "palette.tokens", tokens, {"count": len(tokens)})
    return {"outputs": {"tokens": out}}


def _own_numbers(item):
    """CMYK, Lab or grey of a colour in a JSON palette, unless someone changed the hex code after they were written."""
    for key, count in palettes.OWN.items():
        values = item.get(key) if count > 1 else [item.get(key)]
        if isinstance(values, list) and len(values) == count and all(type(v) in (int, float) and -128 <= v <= 128 for v in values):
            known = {key: values if count > 1 else values[0]}
            if palettes.entry_of(**known)["hex"] == str(item.get("hex")).strip().lower():
                return known
    return {}


def palette_convert_format(params):
    source, settings = params["inputs"]["palette"]["path"], params["settings"]
    kind, loaded, skipped = _palette_with_notes(source)
    entries, colors = [], []
    for color, item in loaded:
        item = item or {}
        own = _own_numbers(item)
        text = {key: item[key] for key in ("name", "group") if isinstance(item.get(key), str)}
        entry = palettes.entry_of(color, **text, kind=item.get("kind") if item.get("kind") in ("global", "spot") else None)
        entries.append({**entry, **own, **({"share": item["share"]} if "share" in item else {})})
        colors.append(palettes.own_color(own) if own else color)
    to = settings["format"]
    if to == "palette":
        content = (json.dumps({"colors": entries, "count": len(entries)}, indent=2) + "\n").encode()
    elif to == "gpl":
        stem = os.path.splitext(os.path.basename(source))[0]
        if re.fullmatch(r"[0-9a-f]{64}", stem):     # the store's copy: its name is a code, not the user's
            stem = ""
        content = palettes.write_gpl(entries, stem)
    elif to == "css":
        content = palettes.write_css(entries, settings["prefix"])
    else:
        content = {"ase": palettes.write_ase, "aco": palettes.write_aco}[to](entries, colors)
    path = os.path.join(params["output_dir"], f"palette.{to}")
    with open(path, "wb") as f:
        f.write(content)
    report = {"from": kind, "to": to, "count": len(entries), "groups": len({e["group"] for e in entries if "group" in e}),
              "not_kept": palettes.losses(entries, colors, to), "not_read": skipped}
    return {"outputs": {
        "palette": {"path": path, "format": to, "props": {"count": len(entries), "colors": [e["hex"] for e in entries]}},
        "report": _write_json(params["output_dir"], "report", report, {"count": len(entries)})}}


def _outline(shape):
    """SVG path data: straight edges for a polygon, a smooth loop through the points for a curve."""
    kind, p = shape
    xy = lambda x, y: f"{round(x, 2):g} {round(y, 2):g}"
    if kind == "polygon":
        return "M" + "L".join(xy(*point) for point in p) + "Z"
    n = len(p)
    path = "M" + xy(*p[0])
    for i in range(n):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        path += "C" + " ".join((xy(b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6),
                                xy(c[0] - (d[0] - b[0]) / 6, c[1] - (d[1] - b[1]) / 6), xy(*c)))
    return path + "Z"


def _paint(color):
    paint = {"fill": _hex(_rgb8(_to_srgb(color)))}
    alpha = color.alpha(nans=False)
    if alpha < 1:
        paint["fill-opacity"] = f"{alpha:.3f}"
    return paint


def generate_pattern(params):
    s = params["settings"]
    size, style, shade = s["size"], s["style"], s["shade"]
    entries = _load_palette(params["inputs"]["palette"]["path"])
    colors = [color for color, _ in entries]
    # a palette read from a picture says how much of it each colour covers: keep that balance
    shares = [item.get("share") if item else None for _, item in entries]
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in shares):
        shares = [1] * len(colors)
    background, inks, weights = colors[0], colors[1:], shares[1:]
    if not inks:      # one colour: draw with a lighter or darker version of it
        far = max((Color("white"), Color("black")), key=background.contrast)
        inks, weights = [background.mix(far, 0.35, space="oklab").set("alpha", background.alpha(nans=False))], [1]

    shapes, rng = _pattern_layout(style, s["seed"], size, s["cells"])
    tiled = style in ("stripes", "waves", "triangles", "hexagons")      # these leave no gaps
    if tiled:
        # A one-colour palette still needs the contrasting ink when shading is disabled.
        inks, weights = [background, *inks], [shares[0], *weights]

    def pick(avoid=()):
        choices = [i for i in range(len(inks)) if i not in avoid] or list(range(len(inks)))
        at = rng.random() * sum(weights[i] for i in choices)
        for i in choices:
            at -= weights[i]
            if at <= 0:
                break
        return i

    tile_height = _pattern_height(style, size, s["cells"])
    width, height = size * s["repeat"], tile_height * s["repeat"]
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width), height=str(height),
                     viewBox=f"0 0 {width} {height}")
    ET.SubElement(svg, "title").text = f"Seamless {style} pattern, seed {s['seed']}"
    # plain shapes on one canvas, with no references or nesting, so every SVG tool reads it the same way
    if s["background"] == "palette" and not tiled:
        ET.SubElement(svg, "rect", width=str(width), height=str(height), **_paint(background))

    chosen = []
    for n, shape in enumerate(shapes):
        # neighbouring bands differ, and so do the last and first, which meet across the edge
        avoid = set(chosen[-1:] + (chosen[:1] if n == len(shapes) - 1 else [])) if style in ("stripes", "waves") else ()
        chosen.append(pick(avoid))
        color = inks[chosen[-1]]
        if shade:
            light = color.convert("oklab")["lightness"] + shade * (2 * rng.random() - 1)
            color = color.convert("oklab").set("lightness", min(1.0, max(0.0, light)))
        paint = _paint(color)
        if tiled and "fill-opacity" not in paint:      # see-through tiles would darken where they overlap
            shape = _pattern_overlap(style, shape)
        for copy in _pattern_wrap(shape, size, s["repeat"], tile_height):
            copy = _pattern_clip(copy, width, height)
            if copy is None:
                continue
            if copy[0] == "circle":
                ET.SubElement(svg, "circle", cx=f"{copy[1]:.2f}", cy=f"{copy[2]:.2f}", r=f"{copy[3]:.2f}", **paint)
            else:
                ET.SubElement(svg, "path", d=_outline(copy), **paint)

    path = os.path.join(params["output_dir"], "pattern.svg")
    ET.ElementTree(svg).write(path, encoding="utf-8")
    props = {"width": width, "height": height, "tile": size, "style": style, "seed": s["seed"]}
    return {"outputs": {"vector": {"path": path, "format": "svg", "props": props}}}


def _grade(ratio):
    return next((name for name, wanted in (("strict", 7.0), ("text", 4.5), ("large-text", 3.0)) if ratio >= wanted), "none")


def accessibility_contrast_grid(params):
    """Every colour as text on every other one, as a table to look at and as data."""
    names, colors = [], []
    for color, item in _load_palette(params["inputs"]["palette"]["path"]):
        alpha = round(color.alpha(nans=False) * 255)
        code = _hex(_rgb8(_to_srgb(color)))
        if alpha < 255:
            code += f"{alpha:02x}"
        if code not in colors:              # the same colour twice would only repeat a row
            colors.append(code)
            names.append(str((item or {}).get("name") or "").strip())
    for code in ("#ffffff", "#000000") if params["settings"].get("add_black_and_white", True) else ():
        if code not in colors:
            colors.append(code)
            names.append({"#ffffff": "White", "#000000": "Black"}[code])
    if not 2 <= len(colors) <= 40:
        raise ValueError(f"a grid needs 2 to 40 different colours, and this palette has {len(colors)}")
    # Use the same eight-bit values for deduplication, blending and the report.
    originals = [Color(code) for code in colors]
    # A see-through colour has no contrast of its own: as a background it is shown on the page's white,
    # and as text it is blended with whichever background it sits on.
    values = [Color.layer([color, "white"]) if color.alpha(nans=False) < 1 else color for color in originals]
    fills = [_hex(_rgb8(_to_srgb(value))) for value in values]
    # Score the exact eight-bit colours shown in the SVG, including blended text.
    backgrounds = [Color(fill) for fill in fills]
    pairs, cell, side, top = [], 96, 190, 96
    width, height = side + cell * len(colors), top + cell * len(colors) + 58
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width), height=str(height),
                     viewBox=f"0 0 {width} {height}", attrib={"font-family": "DejaVu Sans, Segoe UI, Arial, sans-serif"})
    ET.SubElement(svg, "title").text = f"Contrast of {len(colors)} colours"
    ET.SubElement(svg, "rect", width="100%", height="100%", fill="#ffffff")

    def write(x, y, text, size=13, **more):
        more = {key.replace("_", "-"): value for key, value in more.items()}
        ET.SubElement(svg, "text", x=str(x), y=str(y), attrib={"font-size": str(size), "fill": "#222222", **more}).text = text

    def short(text):
        return text if len(text) <= 20 else text[:19] + "\u2026"

    write(16, 34, "Background \u2192", 13)
    write(16, 54, "Text \u2193", 13)
    for i, (code, name) in enumerate(zip(colors, names)):
        x, y = side + i * cell, top + i * cell
        ET.SubElement(svg, "rect", x=str(x + 4), y="16", width=str(cell - 8), height="44", rx="6", fill=fills[i],
                      stroke="#000000", attrib={"stroke-opacity": "0.15"})
        write(x + cell / 2, 80, code.upper(), 12, text_anchor="middle")
        ET.SubElement(svg, "rect", x="16", y=str(y + 26), width="36", height="44", rx="6", fill=fills[i],
                      stroke="#000000", attrib={"stroke-opacity": "0.15"})
        write(62, y + 46, short(name) or code.upper(), 13)
        if name:
            write(62, y + 63, code.upper(), 12)
    for row, original in enumerate(originals):
        for column, back in enumerate(backgrounds):
            x, y = side + column * cell, top + row * cell
            if row == column:
                ET.SubElement(svg, "rect", x=str(x + 4), y=str(y + 4), width=str(cell - 8), height=str(cell - 8), rx="8",
                              fill="none", stroke="#cccccc")
                continue
            front = Color.layer([original, back]) if original.alpha(nans=False) < 1 else original
            ink = _hex(_rgb8(_to_srgb(front)))
            ratio = Color(ink).contrast(back)
            grade, shown = _grade(ratio), math.floor(ratio * 100 + 1e-9) / 100      # 4.499 must not read as 4.5
            pairs.append({"text": colors[row], "background": colors[column], "ratio": shown, "use": grade})
            tile = ET.SubElement(svg, "g", id=f"pair-{row + 1}-{column + 1}")
            ET.SubElement(tile, "rect", x=str(x + 4), y=str(y + 4), width=str(cell - 8), height=str(cell - 8), rx="8",
                          fill=fills[column], stroke="#000000", attrib={"stroke-opacity": "0.15"})
            ET.SubElement(tile, "text", x=str(x + cell / 2), y=str(y + 46), fill=ink,
                          attrib={"font-size": "26", "font-weight": "bold", "text-anchor": "middle"}).text = "Aa"
            # The verdict has to be readable on every tile, so it does not use the colours it judges.
            ET.SubElement(tile, "rect", x=str(x + 12), y=str(y + 60), width=str(cell - 24), height="22", rx="11", fill="#ffffff")
            mark = {"strict": "AAA", "text": "AA", "large-text": "large", "none": "no"}[grade]
            ET.SubElement(tile, "text", x=str(x + cell / 2), y=str(y + 75), fill="#222222",
                          attrib={"font-size": "12", "text-anchor": "middle"}).text = f"{shown:g} {mark}"
    write(16, height - 34, "AAA for all text. AA for ordinary text.", 12)
    write(16, height - 16, "Large for 24 px headings, icons and borders. No for decoration.", 11)
    path = os.path.join(params["output_dir"], "contrast-grid.svg")
    ET.indent(svg)
    ET.ElementTree(svg).write(path, encoding="utf-8")
    best = {}
    for pair in pairs:
        if pair["ratio"] > best.get(pair["background"], {"ratio": 0})["ratio"]:
            best[pair["background"]] = pair
    report = {"colors": [{"hex": code, **({"name": name} if name else {})} for code, name in zip(colors, names)],
              "pairs": pairs, "best_text": [{"background": code, "text": best[code]["text"], "ratio": best[code]["ratio"]}
                                            for code in colors]}
    readable = sum(pair["ratio"] >= 4.5 for pair in pairs)
    return {"outputs": {"vector": {"path": path, "format": "svg", "props": {"width": width, "height": height, "colors": len(colors)}},
                        "report": _write_json(params["output_dir"], "contrast-grid", report,
                                              {"pairs": len(pairs), "readable_pairs": readable})}}


def palette_dark_mode(params):
    settings = params.get("settings") or {}
    entries = _load_palette(params["inputs"]["palette"]["path"])
    swatches, surface_hex = dark_mode.convert_palette(
        entries,
        direction=str(settings.get("direction", "to-dark")),
        surface_lightness=float(settings.get("surface_lightness", 0.16)),
        min_contrast=float(settings.get("min_contrast", 4.5)),
        desaturate=float(settings.get("desaturate", 0.15)),
        preserve_names=bool(settings.get("preserve_names", True)),
    )
    return {"outputs": {"palette": _write_palette(
        params["output_dir"], swatches, {"direction": str(settings.get("direction", "to-dark")), "surface": surface_hex}
    )}}


def palette_gradient(params):
    _, entries, skipped = _palette_with_notes(params["inputs"]["palette"]["path"], allow_list=True)
    if skipped:
        raise ValueError(f"cannot read every gradient stop: {', '.join(skipped[:5])}")
    stops = [color for color, _ in entries]
    return {"outputs": gradient_mod.build_gradient(stops, params.get("settings") or {}, params["output_dir"])}



CAPABILITIES = {
    "color.generate.pattern": generate_pattern,
    "color.convert.values": convert_values,
    "color.accessibility.contrast": accessibility_contrast,
    "color.accessibility.contrast-grid": accessibility_contrast_grid,
    "color.accessibility.fix-contrast": accessibility_fix_contrast,
    "color.accessibility.simulate-cvd": accessibility_simulate_cvd,
    "color.palette.harmony": palette_harmony,
    "color.palette.gradient": palette_gradient,
    "color.palette.scale": palette_scale,
    "color.palette.swatches": palette_swatches,
    "color.palette.export-tokens": palette_export_tokens,
    "color.palette.dark-mode": palette_dark_mode,
    "color.palette.convert-format": palette_convert_format,
}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in CAPABILITIES:
        raise LookupError(capability)
    return CAPABILITIES[capability](params)


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": coloraide.__version__,
            "bindings": [f"{name}@1" for name in CAPABILITIES]}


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
                              f"coloraide does not implement {exc}", "check the bindings in machine.yaml")
        except Exception as exc:  # the provider must never crash the caller
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the input JSON holds valid colours and the settings are in range")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
