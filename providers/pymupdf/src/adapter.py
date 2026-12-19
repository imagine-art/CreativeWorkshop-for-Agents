"""PyMuPDF provider: speaks provider-protocol@1 for permanent PDF redaction."""
import json
import os
import sys

import fitz

PROVIDER = "pymupdf"


def _parse_rgb(hex_color):
    h = str(hex_color or "#000000").strip().lstrip("#")
    if len(h) != 6:
        return (0.0, 0.0, 0.0)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def pdf_redact(inp, s, out_dir):
    terms = [t.strip() for t in str(s.get("terms") or "").split(",") if t.strip()]
    box_str = str(s.get("box") or "").strip()
    page_num = int(s.get("page", 0))
    fill = _parse_rgb(s.get("fill", "#000000"))

    rect = None
    if box_str:
        parts = [float(x.strip()) for x in box_str.split(",")]
        if len(parts) != 4:
            raise ValueError("box must be four comma-separated numbers: x0,y0,x1,y1")
        rect = fitz.Rect(parts)

    out = os.path.join(out_dir, "redacted.pdf")
    redactions = 0
    with fitz.open(inp) as doc:
        page_count = len(doc)
        for idx, page in enumerate(doc, start=1):
            changed = False
            for term in terms:
                for hit in page.search_for(term):
                    page.add_redact_annot(hit, fill=fill)
                    redactions += 1
                    changed = True
            if rect is not None and (page_num == 0 or page_num == idx):
                page.add_redact_annot(rect, fill=fill)
                redactions += 1
                changed = True
            if changed:
                page.apply_redactions()
        doc.save(out, garbage=4, deflate=True)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "pages": page_count, "redactions": redactions,
                                   "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "document.pdf.redact":
        raise LookupError(cap)
    return {"outputs": pdf_redact(params["inputs"]["document"]["path"],
                                  params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(fitz, "version", ("1.27.2.3",))[0],
            "bindings": ["document.pdf.redact@1"]}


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
            resp = _error(rid, "provider.unsupported", f"pymupdf does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid PDF")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
