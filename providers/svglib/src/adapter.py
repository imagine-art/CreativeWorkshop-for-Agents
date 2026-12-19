"""svglib provider: speaks provider-protocol@1 for vector SVG to PDF conversion."""
import importlib.metadata
import json
import os
import sys

from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg

PROVIDER = "svglib"


def convert_pdf(inp, s, out_dir):
    drawing = svg2rlg(inp)
    if drawing is None:
        raise ValueError("could not parse SVG file")
    out = os.path.join(out_dir, "vector.pdf")
    renderPDF.drawToFile(drawing, out)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "width": round(float(drawing.width), 2),
                                   "height": round(float(drawing.height), 2),
                                   "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "vector.convert.pdf":
        raise LookupError(cap)
    return {"outputs": convert_pdf(params["inputs"]["vector"]["path"],
                                   params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("svglib")
    except Exception:
        ver = "2.6.0"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["vector.convert.pdf@1"]}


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
            resp = _error(rid, "provider.unsupported", f"svglib does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid SVG")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
