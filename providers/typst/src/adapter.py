"""Typst provider: speaks provider-protocol@1 for fast markup & template typesetting to PDF."""
import codecs
import json
import os
import re
import sys
import unicodedata

import typst

PROVIDER = "typst"


# code, formulas, comments, links, commands, settings and labels: in Latin letters, whatever the text is in
MARKUP = re.compile(r"""(`{3,}).*?(?:\1|\Z)|`[^`]*`|\$[^$]*\$|(?<!:)//[^\n]*|/\*.*?(?:\*/|\Z)|https?://[^\s"\])]+"""
                    r"""|#[\w.-]+|(?<![\w-])[a-z-]+:(?:\s*"[^"\n]*")?|[<@][\w:-]+>?""", re.DOTALL | re.ASCII)


def _reads_right(char):
    return unicodedata.bidirectional(char) in ("R", "AL")


def _language(text):
    """The language of text that is mostly written from right to left, or nothing. Typst lays out a page by it."""
    right = [char for char in text if _reads_right(char)]
    if len(right) <= sum(unicodedata.bidirectional(char) == "L" for char in text):
        return ""

    def share(letters):
        return sum(char in letters for char in right) / len(right)

    if sum("\u0590" <= char <= "\u05ff" for char in right) * 2 > len(right):
        return "he"
    # one borrowed word does not change the language
    return "ur" if share("ٹڈڑںھہے") > 0.05 else "fa" if share("پچژگکی") > 0.05 else "ar"


# Typst stamps the PDF with the time it was made, so the same text gave a different file each run. A fixed
# compile timestamp would also change datetime.today() in the document, so leave the date out instead.
UNDATED = "#set document(date: none)\n"


def _set_language(code):
    return f'#set text(lang: "{code}")\n' if code else ""


def _read_text(path):
    """The text of a file. PowerShell and Notepad also save UTF-16, and older programs Windows-1252."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def typeset(inp, s, out_dir):
    margin = float(s.get("margin_mm", 20))
    paper = s.get("paper", "a4")
    body = _read_text(inp)
    preamble = f'{UNDATED}#set page(paper: "{paper}", margin: {margin}mm)\n#set text(size: 11pt)\n{_set_language(_language(MARKUP.sub(" ", body)))}\n'
    src_path = os.path.join(out_dir, "source.typ")
    with open(src_path, "w", encoding="utf-8", newline="") as f:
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
    data = json.loads(_read_text(inp))
    if not data and data != 0:
        raise ValueError("the JSON data is empty, so there is nothing to put in the document")
    listed = isinstance(data, list) and all(isinstance(row, dict) for row in data)
    if not isinstance(data, dict):
        data = {"items": data}
    inputs = {}

    def text(value):
        key = str(len(inputs))
        inputs[key] = str(value)
        return f'#sys.inputs.at("{key}")'

    title = text(data.get("title") or fallback_title)
    subtitle = text(data["subtitle"]) if data.get("subtitle") else ""

    def table(columns, body):
        return f"#table(columns: {columns}, inset: 6pt, stroke: 0.5pt + luma(200),\n{body}\n)"

    def content(value):
        if isinstance(value, dict) and value:
            return table("(auto, 1fr)", "\n".join(f"  [*{text(k)}*], [{content(v)}]," for k, v in value.items()))
        if isinstance(value, list) and any(value) and all(isinstance(row, dict) for row in value):
            names = list(dict.fromkeys(name for row in value for name in row))
            head = "  table.header(" + ", ".join(f"[*{text(name)}*]" for name in names) + "),\n"
            return table(len(names), head + "\n".join(
                "  " + " ".join(f"[{content(row.get(name))}]," for name in names) for row in value))
        # JSON spelling for true, false and plain lists; null is an empty cell, not the word "None"
        return text(value if isinstance(value, str) else "" if value is None else json.dumps(value, ensure_ascii=False))

    details = {k: v for k, v in data.items() if k not in ("title", "subtitle")}
    body = content(data["items"] if listed else details) if details else ""

    if layout == "card":
        page = '#set page(width: 120mm, height: auto, margin: 12mm)'
    else:
        page = '#set page(paper: "a4", margin: 20mm)'

    language = _language("".join(inputs.values()))
    if language:        # else a phone number such as 0300 1234567 is turned around
        inputs = {k: v if any(map(_reads_right, v)) else f"\u2066{v}\u2069" for k, v in inputs.items()}

    markup = (
        UNDATED
        + f"{page}\n"
        "#set text(size: 11pt)\n"
        f"{_set_language(language)}"
        f"= {title}\n"
        + (f"_{subtitle}_\n\n" if subtitle else "\n")
        + body + "\n"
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


def photo_calendar(inp, s, out_dir, events=None):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import photo_calendar as calendar_pages
    return calendar_pages.write(inp, _read_text(events) if events else "", s, out_dir, UNDATED)


def labels(params):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import labels as sheets
    inputs = params["inputs"]
    return sheets.write(_read_text(inputs["list"]["path"]), params.get("settings") or {}, params["output_dir"],
                        (inputs.get("font") or {}).get("path"), UNDATED, _language)


def flipbook(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import flipbook as leaves
    return leaves.write(inp, s, out_dir, UNDATED)


def storyboard(inp, s, out_dir, shots=None):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import storyboard as boards
    if shots and os.path.splitext(shots)[1].lower() not in (".csv", ".tsv"):
        raise boards.Stop("the shot list is not a CSV file", "save the table as CSV")
    return boards.write(inp, _read_text(shots) if shots else None, s, out_dir)


def fill_design(inputs, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fill_design as cards
    return cards.write(inputs["template"]["path"], _read_text(inputs["list"]["path"]),
                       (inputs.get("photos") or {}).get("path"), s, out_dir)


def crossword(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import crossword as puzzles
    return puzzles.write(_read_text(inp), s, out_dir, UNDATED, _language)


def invoke(params):
    if params["capability"].split("@")[0] == "document.generate.labels":
        return {"outputs": labels(params)}
    if params["capability"].split("@")[0] == "document.generate.photo-calendar":
        inputs = params["inputs"]
        return {"outputs": photo_calendar(inputs["photos"]["path"], params.get("settings") or {}, params["output_dir"],
                                          (inputs.get("events") or {}).get("path"))}
    cap = params["capability"].split("@")[0]
    if cap == "document.generate.flipbook":
        return {"outputs": flipbook(params["inputs"]["frames"]["path"], params.get("settings") or {}, params["output_dir"])}
    if cap == "document.generate.storyboard":
        inputs = params["inputs"]
        return {"outputs": storyboard(inputs["pictures"]["path"], params.get("settings") or {}, params["output_dir"],
                                      (inputs.get("shots") or {}).get("path"))}
    if cap == "design.template.render":
        return {"outputs": fill_design(params["inputs"], params.get("settings") or {}, params["output_dir"])}
    if cap == "document.generate.crossword":
        return {"outputs": crossword(params["inputs"]["words"]["path"], params.get("settings") or {}, params["output_dir"])}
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
            if hasattr(exc, "fix"):
                resp = _error(rid, exc.code, str(exc), exc.fix)
            else:
                resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input markup or JSON is valid")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
