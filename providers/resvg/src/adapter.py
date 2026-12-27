"""resvg provider: speaks provider-protocol@1 for SVG rasterization, path normalization, and text outlining."""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

import resvg_py

PROVIDER = "resvg"
MAX_PIXELS = 32768 * 32768  # 4 GiB of RGBA


def _png_size(data):
    return struct.unpack(">II", data[16:24])


def _usvg_bin():
    name = "usvg.exe" if os.name == "nt" else "usvg"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    exe = os.path.join(bin_dir, name)
    if not os.path.isfile(exe):
        exe = shutil.which(name) or exe
    return exe


def _run_usvg(args):
    proc = subprocess.run([_usvg_bin()] + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"usvg failed (exit {proc.returncode}): {msg[-400:]}")


def _check_size(inp, width, height, zoom, out_dir):
    """Refuse a render too large for memory: the system kills the process without a message."""
    probe = os.path.join(out_dir, "probe.svg")
    _run_usvg([inp, probe])  # resolves units and viewBox into a plain pixel size
    with open(probe, encoding="utf-8") as f:
        root = re.search(r'<svg width="([^"]+)" height="([^"]+)"', f.read(4096))
    os.remove(probe)
    w, h = float(root[1]), float(root[2])
    if width and height:
        w, h = width, height
    elif width:
        w, h = width, width * h / w
    elif height:
        w, h = height * w / h, height
    else:
        w, h = w * zoom, h * zoom
    if w * h > MAX_PIXELS:
        raise ValueError(f"output of {w:.0f}x{h:.0f} pixels is too large to render; lower zoom, width or height")


def _find_missing_linked_images(svg_path):
    try:
        tree = ET.parse(svg_path)
    except (ET.ParseError, OSError):
        return []
    base_dir = Path(svg_path).parent.resolve()
    svg = "{http://www.w3.org/2000/svg}"
    xlink_href = "{http://www.w3.org/1999/xlink}href"
    missing = []
    for elem in tree.iter():
        if elem.tag not in ("image", "feImage", f"{svg}image", f"{svg}feImage"):
            continue
        href = elem.get("href", elem.get(xlink_href, "")).strip()
        try:
            url = urlsplit(href)
            name = Path(unquote(url.path))
            if url.scheme or url.netloc or not url.path or name.anchor:
                continue
            asset = (base_dir / name).resolve()
            if asset.is_relative_to(base_dir) and not asset.is_file():
                missing.append(href)
        except (OSError, RuntimeError, ValueError):
            # An invalid or unreadable relative reference is also unavailable.
            missing.append(href)
    return list(dict.fromkeys(missing))


def render_raster(inp, s, out_dir):
    width = int(s.get("width") or 0)
    height = int(s.get("height") or 0)
    zoom = float(s.get("zoom", 1.0))
    _check_size(inp, width, height, zoom, out_dir)

    kwargs = {"svg_path": inp, "dpi": 96}  # without it, sizes in mm/in/pt are rejected
    if width > 0:
        kwargs["width"] = width
    if height > 0:
        kwargs["height"] = height
    if width == 0 and height == 0 and zoom != 1.0:
        kwargs["zoom"] = zoom

    png_bytes = resvg_py.svg_to_bytes(**kwargs)
    out = os.path.join(out_dir, "rendered.png")
    with open(out, "wb") as f:
        f.write(png_bytes)
    w, h = _png_size(png_bytes)
    props = {"width": w, "height": h, "format": "png"}
    missing = _find_missing_linked_images(inp)
    if missing:
        props["warnings"] = [f"Missing linked SVG image: {link!r}" for link in missing]
    return {"image": {"path": out, "format": "png", "props": props}}


def svg_normalize(inp, s, out_dir):
    indent = int(s.get("indent", 2))
    out = os.path.join(out_dir, "normalized.svg")
    args = ["--indent", str(indent) if indent > 0 else "none", inp, out]
    _run_usvg(args)
    with open(out, encoding="utf-8") as f:
        svg = f.read()
    return {"vector": {"path": out, "format": "svg",
                       "props": {"paths": svg.count("<path"), "bytes": os.path.getsize(out), "format": "svg"}}}


def text_to_path(inp, s, out_dir):
    default_font = str(s.get("default_font", "sans-serif")).strip() or "sans-serif"
    out = os.path.join(out_dir, "outlined.svg")
    _run_usvg(["--font-family", default_font, inp, out])
    with open(out, encoding="utf-8") as f:
        svg = f.read()
    return {"vector": {"path": out, "format": "svg",
                       "props": {"paths": svg.count("<path"), "remaining_text_nodes": svg.count("<text"),
                                 "bytes": os.path.getsize(out), "format": "svg"}}}


HANDLERS = {
    "vector.render.raster": render_raster,
    "vector.svg.normalize": svg_normalize,
    "vector.text.to-path": text_to_path,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["vector"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(resvg_py, "__version__", "0.51.0"),
            "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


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
            resp = _error(rid, "provider.unsupported", f"resvg does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid SVG")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
