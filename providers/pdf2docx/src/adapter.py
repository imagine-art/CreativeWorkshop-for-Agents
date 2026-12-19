"""pdf2docx provider: speaks provider-protocol@1 for PDF to editable Word (DOCX) conversion."""
import contextlib
import importlib.metadata
import io
import json
import os
import sys

from pdf2docx import Converter

PROVIDER = "pdf2docx"


def convert_pdf_to_docx(inp, s, out_dir):
    start_page = int(s.get("start_page", 0))
    end_page = int(s.get("end_page", 0))
    out = os.path.join(out_dir, "document.docx")
    # Redirect library progress logs off stdout so JSON-RPC stdio stays clean.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cv = Converter(inp)
        try:
            cv.convert(out, start=start_page, end=end_page if end_page > 0 else None)
        finally:
            cv.close()
    return {"document": {"path": out, "format": "docx",
                         "props": {"format": "docx", "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "document.convert.pdf-to-docx":
        raise LookupError(cap)
    return {"outputs": convert_pdf_to_docx(params["inputs"]["document"]["path"],
                                           params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("pdf2docx")
    except Exception:
        ver = "0.5.13"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["document.convert.pdf-to-docx@1"]}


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
            resp = _error(rid, "provider.unsupported", f"pdf2docx does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid PDF")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
