"""ColorAide provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

This file is the whole adapter. It knows ColorAide and the protocol; it knows nothing about
the rest of CreativeWorkshop.
"""
import json
import os
import sys

import coloraide
from coloraide import Color

PROVIDER = "coloraide"


# ---------------------------------------------------------------- helpers

def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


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
    channels = [max(0.0, min(1.0, float(v))) for v in srgb.coords()[:3]]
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


def _swatch_color(item):
    if isinstance(item, str):
        return Color(item), None
    if not isinstance(item, dict):
        raise ValueError("palette colours must be strings or objects with hex or rgb")
    if isinstance(item.get("hex"), str):
        color = Color(item["hex"])
    elif isinstance(item.get("rgb"), list) and len(item["rgb"]) == 3:
        color = Color("srgb", [max(0.0, min(255.0, float(v))) / 255.0 for v in item["rgb"]])
    else:
        raise ValueError("palette colours need a 'hex' or a three-number 'rgb' field")
    if "alpha" in item:
        color = color.set("alpha", max(0.0, min(1.0, float(item["alpha"]))))
    return color, item


def _load_palette(path):
    payload = _read_json(path)
    items = payload.get("colors") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("palette JSON must contain a non-empty 'colors' list")
    return [_swatch_color(item) for item in items]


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


# ---------------------------------------------------------------- capabilities

def convert_values(params):
    s = params["settings"]
    text = _color_string(_read_json(params["inputs"]["color"]["path"]))
    source = Color(text)
    target = source.convert(s["space"])
    names = [str(c) for c in Color.CS_MAP[s["space"]].channels][:len(target.coords())]
    values = {name: float(v) for name, v in zip(names, target.coords())}
    values["alpha"] = float(target.alpha())
    srgb = _to_srgb(source, s["mapping"])
    rgb = _rgb8(srgb)
    report = {
        "input": text,
        "space": s["space"],
        "values": values,
        "css": target.to_string(),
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
    ratio = float(Color(foreground).contrast(background))
    passes = {
        "aa_normal": ratio >= 4.5,
        "aa_large": ratio >= 3.0,
        "aaa_normal": ratio >= 7.0,
        "aaa_large": ratio >= 4.5,
    }
    report = {"foreground": foreground, "background": background,
              "ratio": round(ratio, 2), "passes": passes}
    out = _write_json(params["output_dir"], "contrast", report,
                      {"ratio": report["ratio"], "aa_normal": passes["aa_normal"],
                       "aaa_normal": passes["aaa_normal"]})
    return {"outputs": {"report": out}}


def accessibility_simulate_cvd(params):
    s = params["settings"]
    entries = _load_palette(params["inputs"]["palette"]["path"])
    swatches = []
    for color, item in entries:
        changed = color.filter(s["condition"], s["amount"], method=s["method"])
        swatches.append(_swatch(changed, source=item))
    out = _write_palette(params["output_dir"], swatches, {"condition": s["condition"]})
    return {"outputs": {"palette": out}}


def palette_harmony(params):
    s = params["settings"]
    text = _color_string(_read_json(params["inputs"]["color"]["path"]))
    base = Color(text)
    options = {"count": s["count"]} if s["harmony"] == "mono" else {}
    colors = base.harmony(s["harmony"], space=s["space"], **options)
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


CAPABILITIES = {
    "color.convert.values": convert_values,
    "color.accessibility.contrast": accessibility_contrast,
    "color.accessibility.simulate-cvd": accessibility_simulate_cvd,
    "color.palette.harmony": palette_harmony,
    "color.palette.scale": palette_scale,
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
