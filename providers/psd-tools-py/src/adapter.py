"""psd-tools provider: speaks provider-protocol@1 to save the layers of a Photoshop file as pictures."""
import io
import json
import os
import re
import sys
import unicodedata
import zipfile
from pathlib import PureWindowsPath

import numpy as np
from PIL import Image, ImageChops
from psd_tools import PSDImage
from psd_tools.api.layers import AdjustmentLayer
from psd_tools.composite import composite

PROVIDER = "psd-tools-py"
# The effects the renderer draws; any other one that is switched on is reported, not lost in silence.
DRAWN_EFFECTS = {"coloroverlay", "patternoverlay", "gradientoverlay", "stroke", "dropshadow"}


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _open(path):
    with open(path, "rb") as f:
        head = f.read(4)
    if head != b"8BPS":
        raise Stop("image.not-a-psd", "this is not a Photoshop file with layers",
                   "save it as PSD in your drawing app; for an Illustrator file, run image.layers.to-psd first")
    psd = PSDImage.open(path)
    if not len(psd):
        raise Stop("image.no-layers", "this PSD is one flat picture without layers",
                   "save it again with its layers, before they are flattened or merged")
    return psd


def _file_name(name):
    """A layer's name as a file name that Windows, macOS and Linux all accept."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', "_", unicodedata.normalize("NFC", name))
    name = re.sub(r"\.(png|jpe?g|gif|svg|webp)$", "", name.strip(), flags=re.IGNORECASE)     # "icon.png" is a common layer name
    name = name[:80].strip(" .") or "layer"
    return f"_{name}" if PureWindowsPath(name).is_reserved() else name


def _unique(folder, name, taken):
    """Two layers called 'Shadow' become Shadow and Shadow-2, also where 'shadow' is the same file."""
    number, candidate = 1, name
    while (folder + candidate).casefold() in taken:
        number += 1
        candidate = f"{name}-{number}"
    taken.add((folder + candidate).casefold())
    return candidate


def _shown_inside(layer, top):
    """Whether a layer shows once the group it is saved with is switched on."""
    while layer is not top:
        if not layer.visible:
            return False
        layer = layer.parent
    return True


def _clip_base(layer):
    """The layer that a clipped layer is cut to: the nearest one below it that is not clipped itself."""
    siblings = list(layer.parent)
    below = siblings[:next(i for i, other in enumerate(siblings) if other is layer)]
    return next((other for other in reversed(below) if not other.clipping), None)


def _draw(layer, box):
    """One layer or group on its own, with its mask, opacity and effects, as the design shows it."""
    def wanted(other):
        return other is layer or (other.parent is not layer.parent and _shown_inside(other, layer))
    base = _clip_base(layer) if layer.clipping else None
    if base is not None:
        layer.clipping = False          # the renderer draws a clipped layer only as part of its base
    image = layer.composite(viewport=box, layer_filter=wanted)
    if image is None:
        return None
    if image.mode not in ("RGBA", "LA"):        # CMYK and Lab pictures have no place for transparency
        alpha = composite(layer, viewport=box, layer_filter=wanted, as_layer=True)[2]
        image = image.convert("RGB")
        image.putalpha(Image.fromarray(np.rint(np.clip(alpha[:, :, 0], 0, 1) * 255).astype(np.uint8)))
    image = image.convert("RGBA")
    if base is not None:
        layer.clipping = True
        shape = _draw(base, box)
        image.putalpha(ImageChops.multiply(image.getchannel("A"), shape.getchannel("A")))
    return image


def _effects_not_drawn(layer):
    """Effects such as an inner glow that are switched on, but that the renderer cannot draw yet."""
    if not layer.effects.enabled:
        return []
    names = {type(effect).__name__ for effect in layer.effects if effect.enabled}
    return sorted(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower() for name in names if name.lower() not in DRAWN_EFFECTS)


def export_layers(inp, s, out_dir):
    psd = _open(inp)
    merged, hidden = s.get("groups", "separate") == "merged", bool(s.get("hidden", False))
    canvas = (0, 0, psd.width, psd.height)
    out = os.path.join(out_dir, "layers.zip")
    saved, skipped, taken = [], [], {"layers.json"}

    def save(layer, folder, groups, archive):
        entry = {"name": layer.name, "groups": groups}
        if isinstance(layer, AdjustmentLayer):
            skipped.append({**entry, "reason": "changes the colours of the layers below and has no picture of its own"})
            return
        visible = layer.is_visible()
        layer.visible = True        # a group that is switched off measures as empty
        box = canvas if s.get("size", "layer") == "canvas" else layer.effects_bbox
        image = _draw(layer, box) if box[2] > box[0] and box[3] > box[1] else None
        filled = image.getchannel("A").getbbox() if image else None
        if not filled:
            skipped.append({**entry, "reason": "nothing to see on it"})
            return
        if box is not canvas:
            image = image.crop(filled)
            box = (box[0] + filled[0], box[1] + filled[1])
        data = io.BytesIO()
        image.save(data, "PNG")
        path = folder + _unique(folder, _file_name(layer.name), taken) + ".png"
        archive.writestr(zipfile.ZipInfo(path, (2020, 1, 1, 0, 0, 0)), data.getvalue())
        entry.update(file=path, x=box[0], y=box[1], width=image.width, height=image.height,
                     opacity=round(layer.opacity / 255, 3), blend_mode=layer.blend_mode.name.lower().replace("_", "-"),
                     visible=visible)
        missing = _effects_not_drawn(layer)
        if missing:
            entry["effects_not_drawn"] = missing
        saved.append(entry)

    def walk(node, folder, groups, archive):
        for layer in reversed(list(node)):      # the library lists the bottom of the stack first
            if not (layer.visible or hidden):
                skipped.append({"name": layer.name, "groups": groups, "reason": "switched off"})
            elif layer.is_group() and not merged:
                inside = folder + _unique(folder, _file_name(layer.name), taken) + "/"
                walk(layer, inside, [*groups, layer.name], archive)
            else:
                save(layer, folder, groups, archive)

    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        walk(psd, "", [], archive)
        if not saved:
            raise Stop("image.no-visible-layers", "no layer of this PSD has anything to save",
                       "switch the layers on in your drawing app, or set hidden to true")
        report = {"canvas": {"width": psd.width, "height": psd.height}, "layers": saved, "skipped": skipped}
        archive.writestr(zipfile.ZipInfo("layers.json", (2020, 1, 1, 0, 0, 0)),
                         json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))
    return {"archive": {"path": out, "format": "zip",
                        "props": {"layers": len(saved), "skipped": len(skipped), "width": psd.width, "height": psd.height}}}


def resize_ad(inp, s, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import resize_set
    try:
        return resize_set.apply(inp, s, out_dir)
    except resize_set.Unreadable as exc:
        code = "image.not-a-psd" if "Photoshop" in str(exc) or "flat" in str(exc) else "input.unreadable"
        raise Stop(code, str(exc), exc.fix) from exc
    except resize_set.Unsuitable as exc:
        raise Stop("design.unsuitable", str(exc), exc.fix) from exc


CAPABILITIES = {"image.layers.export": export_layers, "design.layout.resize-set": resize_ad}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in CAPABILITIES:
        raise LookupError(cap)
    return {"outputs": CAPABILITIES[cap](params["inputs"]["layered"]["path"], params.get("settings") or {},
                                         params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": "1.28.0", "bindings": [f"{cap}@1" for cap in CAPABILITIES]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"psd-tools does not implement {exc}", "check machine.yaml bindings")
        except Stop as exc:
            resp = _error(rid, exc.code, str(exc), exc.fix)
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the PSD opens in your drawing app")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
