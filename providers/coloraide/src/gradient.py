"""Perceptual multi-stop colour gradient generator built on ColorAide."""
import json
import os

from coloraide import Color


def _extract_stops(palette_path):
    with open(palette_path, encoding="utf-8") as f:
        data = json.load(f)
    raw_colors = []
    if isinstance(data, dict) and isinstance(data.get("colors"), list):
        for item in data["colors"]:
            if isinstance(item, str):
                raw_colors.append(item)
            elif isinstance(item, dict) and item.get("hex"):
                raw_colors.append(str(item["hex"]))
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                raw_colors.append(item)
            elif isinstance(item, dict) and item.get("hex"):
                raw_colors.append(str(item["hex"]))
    if len(raw_colors) < 2:
        raise ValueError("input palette must contain at least 2 colours to build a gradient")
    return [Color(c) for c in raw_colors[:16]]


def _ease(t, mode):
    if mode == "linear":
        return t
    if mode == "ease-in":
        return t * t
    if mode == "ease-out":
        return 1.0 - (1.0 - t) * (1.0 - t)
    if mode == "ease-in-out":
        return 2.0 * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 2) / 2.0
    raise ValueError(f"unsupported easing curve: {mode!r}")


def build_gradient(inp_path, settings, out_dir):
    steps = max(3, min(64, int(settings.get("steps", 9))))
    space = str(settings.get("space", "oklch")).strip().lower()
    if space not in ("oklch", "oklab", "lab", "lch", "hsl", "srgb"):
        raise ValueError(f"unsupported interpolation space: {space!r}")
    hue_method = str(settings.get("hue_method", "shorter")).strip().lower()
    if hue_method not in ("shorter", "longer", "increasing", "decreasing"):
        raise ValueError(f"unsupported hue_method: {hue_method!r}")
    easing = str(settings.get("easing", "linear")).strip().lower()
    include_css = bool(settings.get("include_css", True))

    stops = _extract_stops(inp_path)
    interp = Color.interpolate(stops, space=space, hue=hue_method)

    swatches = []
    hex_list = []
    for i in range(steps):
        raw_t = i / float(steps - 1)
        t = _ease(raw_t, easing)
        c = interp(t).convert("srgb").fit(method="oklch-chroma")
        hx = c.to_string(hex=True)
        r, g, b = [max(0, min(255, int(round(ch * 255.0)))) for ch in c.coords()[:3]]
        ok = c.convert("oklch")
        l_val, ch_val, h_val = [0.0 if (v is None or v != v) else float(v) for v in ok.coords()[:3]]
        swatches.append({
            "step": i,
            "position": round(raw_t, 4),
            "hex": hx,
            "rgb": [r, g, b],
            "oklch": [round(l_val, 4), round(ch_val, 4), round(h_val, 2)],
        })
        hex_list.append(hx)

    payload = {
        "space": space,
        "hue_method": hue_method,
        "easing": easing,
        "count": len(swatches),
        "colors": swatches,
    }
    if include_css:
        css_stops = ", ".join(f"{s['hex']} {round(s['position'] * 100, 1)}%" for s in swatches)
        payload["css"] = f"linear-gradient(90deg, {css_stops})"

    out_path = os.path.join(out_dir, "gradient.palette")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)

    return {
        "palette": {
            "path": out_path,
            "format": "palette",
            "props": {
                "count": len(swatches),
                "space": space,
                "colors": hex_list,
            },
        }
    }
