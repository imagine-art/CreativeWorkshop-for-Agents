"""markitdown provider: extract structured Markdown and convert spreadsheets/office formats offline."""
import csv
import io
import json
import os
import sys

import openpyxl
from markitdown import MarkItDown

_MD = None


def _converter():
    global _MD
    if _MD is None:
        _MD = MarkItDown(enable_plugins=False)
    return _MD


def _rows_to_markdown(rows):
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [["" if v is None else str(v).replace("|", "\\|").replace("\n", " ") for v in list(r) + [""] * (width - len(r))] for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    for r in norm[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _sheet_markdown(name, rows):
    rows = [r for r in rows if any(c is not None and c != "" for c in r)]
    return f"## {name}\n\n{_rows_to_markdown(rows)}"


def _xlsx_to_markdown(path):
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        sections = []
        for name in wb.sheetnames:
            ws = wb[name]
            sections.append(_sheet_markdown(name, ws.iter_rows(values_only=True)))
        return "\n\n".join(sections).strip() + "\n"
    finally:
        wb.close()


def _load_tabular(path, sheet=""):
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext == "xlsx":
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            target = sheet or wb.sheetnames[0]
            ws = wb[target]
            return target, [list(r) for r in ws.iter_rows(values_only=True)]
        finally:
            wb.close()
    if ext == "csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            return "Sheet1", list(csv.reader(f))
    return None, None


def _extract_markdown(src):
    ext = os.path.splitext(src)[1].lower().lstrip(".")
    if ext == "xlsx":
        return _xlsx_to_markdown(src)
    if ext in ("md", "markdown"):
        with open(src, encoding="utf-8", errors="replace") as f:
            return f.read()
    if ext == "csv":
        _, rows = _load_tabular(src)
        return _rows_to_markdown(rows) + "\n"
    res = _converter().convert(src)
    return (res.text_content or "").strip() + "\n"


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["document"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

    if cap == "document.extract.markdown@1":
        text = _extract_markdown(src)
        max_chars = int(s.get("max_chars", 0))
        if max_chars > 0 and len(text) > max_chars:
            text = text[:max_chars]
        out = os.path.join(out_dir, "document.md")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return {"outputs": {"document": {"path": out, "format": "md",
                                         "props": {"characters": len(text), "lines": text.count("\n")}}}}

    if cap == "document.convert.office-format@1":
        to = str(s.get("to", "csv")).lower()
        sheet_name, rows = _load_tabular(src, s.get("sheet", ""))

        if to == "csv":
            out = os.path.join(out_dir, "converted.csv")
            if rows is None:
                text = _extract_markdown(src)
                rows = [[line] for line in text.splitlines() if line.strip()]
            with open(out, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                for row in rows:
                    writer.writerow(["" if v is None else v for v in row])
            return {"outputs": {"document": {"path": out, "format": "csv", "props": {"rows": len(rows)}}}}

        if to == "xlsx":
            out = os.path.join(out_dir, "converted.xlsx")
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = (sheet_name or "Sheet1")[:31]
            if rows is None:
                text = _extract_markdown(src)
                rows = [[line] for line in text.splitlines() if line.strip()]
            for i, row in enumerate(rows, 1):
                for j, value in enumerate(row, 1):
                    cell = ws.cell(i, j)
                    if isinstance(value, str) and len(value) > 32767:
                        raise ValueError(f"Cell {cell.coordinate} exceeds the XLSX limit of 32767 characters")
                    cell.value = value
                    if isinstance(value, str):
                        cell.data_type = "s"
            wb.save(out)
            return {"outputs": {"document": {"path": out, "format": "xlsx", "props": {"rows": len(rows)}}}}

        if to == "json":
            out = os.path.join(out_dir, "converted.json")
            if rows is not None and len(rows) >= 2:
                headers = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
                if len(set(headers)) != len(headers) or any(len(r) > len(headers) for r in rows[1:]):
                    raise ValueError("JSON export requires a unique column name for every column")
                records = [dict(zip(headers, r)) for r in rows[1:]]
                payload = {"sheet": sheet_name, "rows": records}
            elif rows is not None:
                payload = {"sheet": sheet_name, "rows": rows}
            else:
                payload = {"markdown": _extract_markdown(src)}
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
            return {"outputs": {"document": {"path": out, "format": "json", "props": {"bytes": os.path.getsize(out)}}}}

        if to == "md":
            if os.path.splitext(src)[1].lower() == ".xlsx":
                text = _sheet_markdown(sheet_name, rows).strip() + "\n"
            elif rows is not None:
                text = _rows_to_markdown(rows) + "\n"
            else:
                text = _extract_markdown(src)
            out = os.path.join(out_dir, "converted.md")
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            return {"outputs": {"document": {"path": out, "format": "md", "props": {"characters": len(text)}}}}

        if to == "txt":
            if rows is not None:
                buf = io.StringIO()
                for row in rows:
                    buf.write("\t".join("" if v is None else str(v) for v in row) + "\n")
                text = buf.getvalue()
            else:
                text = _extract_markdown(src)
            out = os.path.join(out_dir, "converted.txt")
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            return {"outputs": {"document": {"path": out, "format": "txt", "props": {"characters": len(text)}}}}

        raise ValueError(f"unsupported output format: {to}")

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'markitdown', "upstream_version": '0.1.10', "bindings": ['document.extract.markdown@1', 'document.convert.office-format@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "markitdown.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
