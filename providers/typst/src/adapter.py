"""Typst provider: speaks provider-protocol@1 for fast markup & template typesetting to PDF."""
import json
import os
import sys

import typst

PROVIDER = "typst"


def typeset(inp, s, out_dir):
    margin = float(s.get("margin_mm", 20))
    paper = s.get("paper", "a4")
    with open(inp, encoding="utf-8") as f:
        body = f.read()
    preamble = f'#set page(paper: "{paper}", margin: {margin}mm)\n#set text(size: 11pt)\n\n'
    src_path = os.path.join(out_dir, "source.typ")
    with open(src_path, "w", encoding="utf-8") as f:
        f.write(preamble + body)
    out = os.path.join(out_dir, "document.pdf")
    pdf_bytes = typst.compile(src_path)
    with open(out, "wb") as f:
        f.write(pdf_bytes)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "paper": paper, "bytes": len(pdf_bytes)}}}


def from_template(inp, s, out_dir):
    layout = s.get("layout", "report")
    fallback_title = str(s.get("title", "Document"))
    with open(inp, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        data = {"items": data}
    inputs = {}

    def text(value):
        key = str(len(inputs))
        inputs[key] = str(value)
        return f'#sys.inputs.at("{key}")'

    title = text(data.get("title") or fallback_title)
    subtitle = data.get("subtitle")
    rows = []
    for k, v in data.items():
        if k in ("title", "subtitle"):
            continue
        val_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
        rows.append(f"  [*{text(k)}*], [{text(val_str)}],")
    table_body = "\n".join(rows) or "  [*Status*], [Ready],"

    if layout == "card":
        page = '#set page(width: 120mm, height: auto, margin: 12mm)'
    else:
        page = '#set page(paper: "a4", margin: 20mm)'

    markup = (
        f"{page}\n"
        "#set text(size: 11pt)\n"
        f"= {title}\n"
        + (f"_{text(subtitle)}_\n\n" if subtitle else "\n")
        + "#table(columns: (auto, 1fr), inset: 6pt, stroke: 0.5pt + luma(200),\n"
        + table_body
        + "\n)\n"
    )
    src_path = os.path.join(out_dir, "template.typ")
    with open(src_path, "w", encoding="utf-8") as f:
        f.write(markup)
    out = os.path.join(out_dir, "document.pdf")
    pdf_bytes = typst.compile(src_path, sys_inputs=inputs)
    with open(out, "wb") as f:
        f.write(pdf_bytes)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "layout": layout, "bytes": len(pdf_bytes)}}}


HANDLERS = {
    "document.generate.typeset": typeset,
    "document.generate.from-template": from_template,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    port = "text" if cap == "document.generate.typeset" else "data"
    return {"outputs": HANDLERS[cap](params["inputs"][port]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(typst, "__version__", "0.15.2"),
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
            resp = _error(rid, "provider.unsupported", f"typst does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input markup or JSON is valid")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
