"""xhtml2pdf provider: speaks provider-protocol@1 for HTML and CSS to PDF conversion."""
import importlib.metadata
import json
import logging
import os
import sys

from xhtml2pdf import pisa

logging.getLogger("xhtml2pdf").setLevel(logging.ERROR)

PROVIDER = "xhtml2pdf"


def html_to_pdf(inp, s, out_dir):
    enc = str(s.get("encoding", "utf-8")).strip() or "utf-8"
    with open(inp, encoding=enc, errors="replace") as f:
        html_text = f.read()
    out = os.path.join(out_dir, "document.pdf")
    with open(out, "wb") as dst:
        status = pisa.CreatePDF(html_text, dest=dst, encoding=enc)
    if status.err:
        raise RuntimeError(f"HTML to PDF rendering reported {status.err} error(s)")
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "document.convert.html-to-pdf":
        raise LookupError(cap)
    return {"outputs": html_to_pdf(params["inputs"]["document"]["path"],
                                   params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("xhtml2pdf")
    except Exception:
        ver = "0.2.29"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["document.convert.html-to-pdf@1"]}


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
            resp = _error(rid, "provider.unsupported", f"xhtml2pdf does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is valid HTML")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
