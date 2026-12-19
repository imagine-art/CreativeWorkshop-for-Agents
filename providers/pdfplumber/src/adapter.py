"""pdfplumber provider: speaks provider-protocol@1 for PDF table extraction to JSON or CSV."""
import csv
import importlib.metadata
import json
import os
import sys

import pdfplumber

PROVIDER = "pdfplumber"


def _parse_pages(spec, total):
    raw = str(spec or "").strip()
    if not raw:
        return list(range(1, total + 1))
    picked = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            raise ValueError("empty page in selection")
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if lo < 1 or hi > total or lo > hi:
                raise ValueError(f"page range {part!r} out of bounds for {total}-page PDF")
            picked.extend(range(lo, hi + 1))
        else:
            p = int(part)
            if p < 1 or p > total:
                raise ValueError(f"page {p} out of bounds for {total}-page PDF")
            picked.append(p)
    return picked


def extract_tables(inp, s, out_dir):
    fmt = str(s.get("format", "json")).lower()
    tables_out = []
    total_rows = 0
    with pdfplumber.open(inp) as pdf:
        pages = _parse_pages(s.get("pages", ""), len(pdf.pages))
        for page_num in pages:
            page = pdf.pages[page_num - 1]
            extracted = page.extract_tables() or []
            for idx, rows in enumerate(extracted, start=1):
                clean_rows = [["" if cell is None else str(cell).strip() for cell in row] for row in rows]
                tables_out.append({"page": page_num, "table_index": idx, "rows": clean_rows})
                total_rows += len(clean_rows)

    if fmt == "csv":
        out = os.path.join(out_dir, "tables.csv")
        with open(out, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            for table in tables_out:
                for row in table["rows"]:
                    writer.writerow(row)
    else:
        out = os.path.join(out_dir, "tables.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"table_count": len(tables_out), "row_count": total_rows, "tables": tables_out}, f, indent=2)

    return {"tables": {"path": out, "format": fmt,
                       "props": {"format": fmt, "table_count": len(tables_out), "row_count": total_rows,
                                 "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "document.extract.tables":
        raise LookupError(cap)
    return {"outputs": extract_tables(params["inputs"]["document"]["path"],
                                      params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("pdfplumber")
    except Exception:
        ver = "0.11.11"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["document.extract.tables@1"]}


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
            resp = _error(rid, "provider.unsupported", f"pdfplumber does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid PDF")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
