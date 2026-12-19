"""resvg provider: speaks provider-protocol@1 for SVG rasterization, path normalization, and text outlining."""
import json
import os
import shutil
import struct
import subprocess
import sys

import resvg_py

PROVIDER = "resvg"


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


def render_raster(inp, s, out_dir):
    width = int(s.get("width") or 0)
    height = int(s.get("height") or 0)
    zoom = float(s.get("zoom", 1.0))

    kwargs = {"svg_path": inp}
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
    return {"image": {"path": out, "format": "png", "props": {"width": w, "height": h, "format": "png"}}}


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
