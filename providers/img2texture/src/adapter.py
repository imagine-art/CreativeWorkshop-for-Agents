"""img2texture provider: speaks provider-protocol@1 for creating seamless tileable textures."""
import importlib.metadata
import json
import os
import sys

from PIL import Image
from img2texture import image_to_seamless

PROVIDER = "img2texture"


def make_tileable(inp, s, out_dir):
    overlap = float(s.get("overlap", 0.2))
    with Image.open(inp) as im:
        im.load()
        src = im.convert("RGB")
    result = image_to_seamless(src, overlap=overlap)
    out = os.path.join(out_dir, "tileable.png")
    result.save(out, "PNG")
    return {"image": {"path": out, "format": "png",
                      "props": {"width": result.width, "height": result.height, "format": "png",
                                "overlap": overlap, "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "material.texture.make-tileable":
        raise LookupError(cap)
    return {"outputs": make_tileable(params["inputs"]["image"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("img2texture")
    except Exception:
        ver = "1.1.2.post2"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["material.texture.make-tileable@1"]}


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
            resp = _error(rid, "provider.unsupported", f"img2texture does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid image")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
