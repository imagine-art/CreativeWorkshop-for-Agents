"""python-barcode provider: speaks provider-protocol@1 for SVG barcode generation."""
import importlib.metadata
import json
import os
import sys

import barcode
from barcode.writer import SVGWriter

PROVIDER = "python-barcode"


def generate_barcode(inp, s, out_dir):
    with open(inp, encoding="utf-8") as f:
        code_text = f.read().strip().splitlines()[0].strip()
    if not code_text:
        raise ValueError("barcode text input is empty")
    symbology = str(s.get("symbology", "code128")).lower()
    cls = barcode.get_barcode_class(symbology)
    instance = cls(code_text, writer=SVGWriter())
    opts = {
        "write_text": bool(s.get("write_text", True)),
        "foreground": str(s.get("foreground", "#000000")),
        "background": str(s.get("background", "#ffffff")),
    }
    base = os.path.join(out_dir, "barcode")
    out = instance.save(base, options=opts)
    return {"vector": {"path": out, "format": "svg",
                       "props": {"format": "svg", "symbology": symbology,
                                 "code": instance.get_fullcode(), "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "design.code.barcode":
        raise LookupError(cap)
    return {"outputs": generate_barcode(params["inputs"]["text"]["path"],
                                        params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("python-barcode")
    except Exception:
        ver = "0.16.1"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["design.code.barcode@1"]}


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
            resp = _error(rid, "provider.unsupported", f"python-barcode does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input text is valid for the chosen barcode format")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
