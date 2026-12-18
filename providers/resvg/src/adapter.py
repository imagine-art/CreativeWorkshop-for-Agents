"""resvg provider: speaks provider-protocol@1 for fast, crisp SVG-to-PNG rendering."""
import json
import os
import struct
import sys

import resvg_py

PROVIDER = "resvg"


def _png_size(data):
    return struct.unpack(">II", data[16:24])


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


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "vector.render.raster":
        raise LookupError(cap)
    return {"outputs": render_raster(params["inputs"]["vector"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(resvg_py, "__version__", "0.5.0"),
            "bindings": ["vector.render.raster@1"]}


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
