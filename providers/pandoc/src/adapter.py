"""Pandoc provider: speaks provider-protocol@1 via the single prebuilt Pandoc binary (GPL process boundary)."""
import base64
import codecs
import csv
import html
import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile
from urllib.parse import quote

PROVIDER = "pandoc"

TO_FORMAT = {
    "html": "html5",
    "docx": "docx",
    "epub": "epub",
    "md": "gfm",
    "rst": "rst",
    "tex": "latex",
    "rtf": "rtf",
    "odt": "odt",
}


PACKED = (".docx", ".odt", ".epub", ".rtf")     # documents that carry their pictures inside
MARKDOWN = (".md", ".markdown", ".txt")
STARTS_BLOCK = re.compile(rb"[^\n]\r?\n[ >]*([-*+#>]|\d+[.)])")
MISREAD = re.compile(rb"^[ \t>*+-]*(-{3}|\([cC]\)\s)|\A%\S", re.M)       # a line, a copyright sign, or a percent sign at the start
COLUMNS = re.compile(rb"[ \t>]*(?=.*--)-+( +-+)+\s*$")       # the line of a table that shows how wide its columns are
# The first line of metadata: a name of any alphabet, a note or a list in braces. YAML has another use for the signs left out.
METADATA = re.compile(r"\s*(?:[#{]|(?!- )[^\s*>|\[`@%&!].*?:(?:\s|$))")
TEXT = (".md", ".markdown", ".html", ".htm", ".rst", ".tex", ".txt", ".org", ".csv")
CHARSET = re.compile(rb"""(?:<meta[^>]+charset|^\s*<\?xml[^>]+encoding)\s*=\s*["']?\s*([\w.:-]+)""", re.I)
# Browsers read these names as the larger Windows encoding, or know them where Python does not.
CHARSETS = {"ascii": "cp1252", "iso8859-1": "cp1252", "iso8859-9": "cp1254", "shift_jis": "cp932", "gb2312": "gb18030",
            "gbk": "gb18030", "euc_kr": "cp949", "windows-31j": "cp932", "windows-874": "cp874", "windows-949": "cp949",
            "iso-8859-8-i": "iso8859-8", "big5": "cp950", "tis-620": "cp874", "iso8859-11": "cp874"}


def _bin():
    name = "pandoc.exe" if os.name == "nt" else "pandoc"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    exe = os.path.join(bin_dir, name)
    if not os.path.isfile(exe):
        exe = shutil.which(name) or exe
    return exe


def _version():
    proc = subprocess.run([_bin(), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"pandoc\s+(\S+)", proc.stdout or "")
    return m.group(1) if m else "3.15"


class MissingResource(ValueError):
    """A successful exit alone does not guarantee that the output kept the content."""

    def __init__(self, message, fix="embed images in the document and paste included sections or tables inline, then try again"):
        super().__init__(message)
        self.fix = fix


def _named_encoding(page):
    """The encoding that a web page names for itself, or Windows-1252 when it names none that can be right."""
    named = CHARSET.search(page[:4096])
    label = named[1].decode("ascii", "replace").lower().removeprefix("x-") if named else "cp1252"
    try:
        name = codecs.lookup(CHARSETS.get(label, label)).name
        name = CHARSETS.get(name, name)
        # The name itself was read as ASCII, which rules out UTF-16 and the like.
        return name if name != "utf-8" and b"<meta charset+=>".decode(name, "replace") == "<meta charset+=>" else "cp1252"
    except (LookupError, UnicodeError):
        return "cp1252"


def _as_utf8(inp, folder):
    """Pandoc only reads UTF-8. Windows programs also save UTF-16. Older files use Windows-1252, or what a web page names."""
    if not inp.lower().endswith(TEXT):
        return inp
    with open(inp, "rb") as f:
        data = f.read()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = data.decode("utf-16", "replace")
    elif (b"\x1b" in data and data.isascii() and inp.lower().endswith((".html", ".htm"))
          and _named_encoding(data) == "iso2022_jp"):
        # Japanese escape sequences are also valid ASCII. A UTF-8 check alone would leave them in the document.
        text = data.decode("iso2022_jp", "replace")
    else:
        try:
            data.decode("utf-8")
            return inp
        except UnicodeDecodeError:
            text = data.decode(_named_encoding(data) if inp.lower().endswith((".html", ".htm")) else "cp1252", "replace")
    copy = os.path.join(folder, "source" + os.path.splitext(inp)[1].lower())
    with open(copy, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return copy


def _csv_rows(text):
    """The rows of a table. Excel separates columns with semicolons where the comma is the decimal mark, or with tabs."""
    def read(separator):
        lines = csv.reader(io.StringIO(text, newline=""), delimiter=separator, skipinitialspace=True)
        return [row for row in lines if row]

    named = re.match(r"sep=([^\r\n])[\r\n]+", text, re.IGNORECASE)      # a note to Excel, not a row
    if named:
        text = text[named.end():]
        return read(named[1])
    def score(rows):
        # A separator inside quoted fields can also yield a rectangular table.
        # Prefer the parse that consumed the quotes, even for uneven rows.
        quotes = sum(cell.count('"') for row in rows for cell in row)
        regular = all(len(row) == len(rows[0]) for row in rows)
        return -quotes, regular, len(rows[0])

    # Prefer commas on a tie. A heading alone is not evidence of a separator.
    tables = (rows for rows in map(read, ",;\t") if rows and len(rows[0]) > 1 and any(len(row) > 1 for row in rows[1:]))
    return max(tables, key=score, default=None) or read(",")


def _with_commas(source, folder):
    """Pandoc only separates columns at commas, and drops the cells of a row that is longer than the first."""
    csv.field_size_limit(2 ** 31 - 1)       # a cell can hold a whole article
    with open(source, encoding="utf-8-sig", newline="") as f:
        rows = _csv_rows(f.read())
    if not rows:
        return source
    rows[0] += [""] * (max(map(len, rows)) - len(rows[0]))
    copy = os.path.join(folder, "table.csv")
    with open(copy, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n", quoting=csv.QUOTE_ALL).writerows(rows)
    return copy


def _blocks_on_github(blocks, inside=b""):
    """The line at which each block starts, its type, and what stands before it in a quote."""
    for block in blocks:
        kind, content, attributes = block["t"], block["c"] if "c" in block else None, []
        if kind == "Div":
            attributes, block = content[0][2], content[1][0] if content[1] else block
            kind, content = block["t"], block.get("c")
        elif kind == "Header":
            attributes = content[1][2]
        place = re.search(r"(?:^|@)(\d+):", dict(attributes).get("data-pos", ""))
        if place:
            yield int(place[1]) - 1, kind, inside
        if kind == "BlockQuote":
            yield from _blocks_on_github(content, inside + b">")


def _formula_lines(blocks):
    """Protect display math that GFM split at a list or heading.

    Intact formulas are already a single Math node. Only adjacent plain
    dollar signs can form the delimiters of a split formula. Code spans,
    fenced blocks and escaped dollars do not contribute delimiters.
    """
    def dollars(node):
        if isinstance(node, list):
            for child in node:
                yield from dollars(child)
        elif isinstance(node, dict) and "c" in node:
            content = node["c"]
            if node["t"] == "Span" and content[1] == [{"t": "Str", "c": "$"}]:
                pos = dict(content[0][2]).get("data-pos", "")
                match = re.search(r"(?:^|@)(\d+):(\d+)-\d+:(\d+)$", pos)
                if match and int(match[3]) == int(match[2]) + 1:
                    yield int(match[1]) - 1, int(match[2])
            else:
                yield from dollars(content)

    protected = set()
    previous = opening = None
    for line, column in dollars(blocks):
        if previous == (line, column - 1):
            if opening is None:
                opening = line
            else:
                protected.update(range(opening + 1, line + 1))
                opening = None
            previous = None
        else:
            previous = line, column
    return protected


def _placed(blocks):
    """The line at which each block starts, at any depth, and its type."""
    waiting = [blocks]
    while waiting:      # not a call for each level, because text can be nested deeper than Python allows
        node = waiting.pop()
        if isinstance(node, list):
            waiting.extend(node)
        elif isinstance(node, dict) and "c" in node:
            waiting.append(node["c"])
            heading = node["t"] == "Header"
            if heading or node["t"] == "Div" and node["c"][1]:
                position = dict(node["c"][1 if heading else 0][2]).get("data-pos", "")
                places = [int(line) - 1 for line in re.findall(r"(?:^|[@;])(\d+):", position)]
                if heading and len(places) > 1 and places[0] - places[-1] > 1:
                    yield places[0], "HorizontalRule"       # Pandoc underlines one line only, and prints the dashes below more
                elif places:
                    yield places[0], node["t"] if heading else node["c"][1][0]["t"]


def _in_formula(lines, number):
    """Whether a line of dashes belongs to a formula, which cannot go on below an empty line."""
    while number and lines[number - 1].strip(b" \t\r>"):
        number -= 1
        if b"$$" in lines[number]:
            return True
    return False


def _keep_text(lines, blocks, protected):
    """Write what Pandoc takes for something else in a way that it cannot.

    Text between two lines of dashes is metadata or a table to Pandoc, and (c) is the third item of a list.
    """
    columns = any(map(COLUMNS.match, lines))
    letters = {line.lstrip(b" \t>*+-")[:3] for line in lines}
    for number, kind in _placed(blocks):
        line = lines[number]
        if kind == "HorizontalRule" and not COLUMNS.match(line) and not (number in protected and _in_formula(lines, number)):
            rule = re.search(rb"(-{3,})\s*$", line)
            if rule and (len(rule[1]) == 3 or not columns):
                before, after = line[:rule.start()], line[rule.end(1):]
                lines[number] = before + b"___" + after
                if number and lines[number - 1].strip(b" \t\r>") and not before.strip(b" \t>"):
                    lines[number] = before + after + b"\n" + lines[number]      # else it is part of the text above
        elif kind in ("Para", "Plain"):
            sign = re.match(rb"[ \t>*+-]*(?:\d+[.)]\s+)?(\(([cC])\))\s", line)
            if sign and not letters & ({b"(b)", b"(d)"} if sign[2] == b"c" else {b"(B)", b"(D)"}):
                lines[number] = line[:sign.start(1)] + b"\\" + line[sign.start(1):]


def _as_on_github(source, folder):
    """Put an empty line above each list, heading and quote that has none, and keep text that Pandoc takes for something else.

    Without that line they become part of the text above. People write for GitHub, so let its rules say where they are.
    """
    with open(source, "rb") as f:
        data = f.read()
    if not STARTS_BLOCK.search(data) and not MISREAD.search(data.removeprefix(codecs.BOM_UTF8)):
        return source
    copy = os.path.join(folder, "as-on-github" + os.path.splitext(source)[1].lower())
    text = data.removeprefix(codecs.BOM_UTF8)
    data = text.lstrip(b"\r\n")
    with open(copy, "wb") as f:
        f.write(data)
    lines = data.split(b"\n")
    metadata = len(lines) > 1 and METADATA.match(lines[1].decode("utf-8", "replace"))
    proc = subprocess.run([_bin(), "--sandbox", "-f", "gfm+sourcepos" + ("+" if metadata else "-") + "yaml_metadata_block",
                           "-t", "json", copy], capture_output=True)
    if proc.returncode:
        return source
    blocks = json.loads(proc.stdout)["blocks"]
    protected = _formula_lines(blocks) if data.count(b"$$") >= 2 else set()
    previous_kind, previous_quote = "", b""
    places = {}
    for line, kind, quote in _blocks_on_github(blocks):
        above = lines[line - 1].strip(b" \t\r>") if line else b""
        if kind == "Header" and not lines[line].lstrip(b" \t>").startswith(b"#"):       # underlined, and this is the second line
            above = b""
        starts_list = kind.endswith("List") and not previous_kind.endswith("List")
        if above and line not in protected and (kind in ("Header", "BlockQuote") or starts_list):
            places[line] = quote[:-1] if kind == "BlockQuote" and not previous_quote else quote
        previous_kind, previous_quote = kind, quote
    end = b"\r" if lines[0].endswith(b"\r") else b""
    _keep_text(lines, blocks, protected)
    if re.match(rb"%\S" if data == text else b"%", lines[0]):       # "% Title" on the first line is the title of the document
        lines[0] = b"\\" + lines[0]
    with open(copy, "wb") as f:
        f.write(b"\n".join(places[i] + end + b"\n" + line if i in places else line for i, line in enumerate(lines)))
    return copy


def _tables_from_the_right(path):
    """Pandoc turns the text of a table around, but not its columns."""
    with zipfile.ZipFile(path) as package:
        parts = [(info, package.read(info)) for info in package.infolist()]
    changed = False
    with zipfile.ZipFile(path + ".new", "w", zipfile.ZIP_DEFLATED) as package:
        for info, data in parts:
            if info.filename == "word/document.xml":
                tables = re.split(rb"(?=<w:tbl>)", data)
                turned = [re.sub(rb"(<w:tblPr>\s*(?:<w:tblStyle [^>]*/>)?)", rb"\1<w:bidiVisual />", table, count=1)
                          if b"<w:bidi />" in table[:table.find(b"</w:p>")] else table for table in tables]
                changed = turned != tables
                data = b"".join(turned)
            package.writestr(info, data)
    (os.replace if changed else lambda new, _: os.remove(new))(path + ".new", path)


def _embed_pictures(path, folder, fmt, media):
    """The result is a single file, so the pictures unpacked next to it have to move into the text."""
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    if media + "/" not in text:
        return
    if fmt == "tex":
        raise MissingResource("LaTeX cannot hold the pictures of this document",
                              "choose html, md, docx, odt, epub or rtf, or remove the pictures first")
    pictures = [os.path.join(base, name) for base, _, names in os.walk(os.path.join(folder, media)) for name in names]
    for full in sorted(pictures, key=len, reverse=True):    # so that image1 does not match inside image10
        ref = os.path.relpath(full, folder).replace(os.sep, "/")
        with open(full, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        uri = f"data:{mimetypes.guess_type(full)[0] or 'application/octet-stream'};base64,{data}"
        for spelling in {ref, quote(ref), html.escape(ref)}:
            text = text.replace(spelling, uri)
    if media + "/" in text:
        raise MissingResource("conversion stopped because an image would be missing")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def _render(args, log):
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          cwd=os.path.dirname(log))
    # A missing CSV include can exit with 99 before a log is written. Other missing
    # resources are warnings, even when an entire section disappeared.
    if proc.returncode == 99:
        raise MissingResource("a required document resource was unavailable")
    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout).strip()
        if len(message) > 400:      # the kind of mistake comes first, and then a path of any length
            message = f"{message[:100]} ... {message[-300:]}"
        raise RuntimeError(f"pandoc failed: {message}")
    with open(log, encoding="utf-8") as f:
        events = json.load(f)
    # TeX style packages use the same event type at INFO. Only missing content is a warning.
    warnings = {event["type"] for event in events if event["verbosity"] == "WARNING"}
    if warnings & {"CouldNotFetchResource", "CouldNotLoadIncludeFile"}:
        raise MissingResource("conversion stopped because an image or included section would be missing")
    return {event["type"] for event in events}


def convert_markup(inp, s, out_dir):
    fmt = s.get("format", "html")
    standalone = bool(s.get("standalone", True))
    to_fmt = TO_FORMAT[fmt]
    out = os.path.join(out_dir, f"document.{fmt}")
    with tempfile.TemporaryDirectory(dir=os.path.abspath(out_dir)) as tmp:
        staged = os.path.join(tmp, f"document.{fmt}")
        log = os.path.join(tmp, "messages.json")
        source = _as_utf8(os.path.abspath(inp), tmp)
        if source.lower().endswith(".csv"):
            source = _with_commas(source, tmp)
        args = [_bin(), "--sandbox", "--log", log, source, "-t", to_fmt, "-o", staged]
        if source.lower().endswith(MARKDOWN):
            args[args.index(source)] = _as_on_github(source, tmp)
            if fmt != "tex":        # else C:\new and all else that looks like LaTeX is taken for it, and dropped
                args += ["-f", "markdown-raw_tex"]
            # Pandoc cannot open a filter whose Windows path has letters outside the system's code page.
            # It runs inside this folder, so a copy here is found by its name alone.
            for name in ("markdown.lua", "direction.lua"):
                shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), os.path.join(tmp, name))
                args.append(f"--lua-filter={name}")
        if fmt == "md" and source.lower().endswith((".html", ".htm")):
            shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "page_meta.lua"),
                            os.path.join(tmp, "page_meta.lua"))
            args.append("--lua-filter=page_meta.lua")
        unpack = fmt in ("html", "md", "rst", "tex") and source.lower().endswith(PACKED)
        if unpack:
            # Only replace paths generated for this conversion, never literal paths in the author's text.
            media = "cw-pictures-" + uuid.uuid4().hex
            args.append(f"--extract-media={media}")
        if standalone or fmt in ("docx", "epub", "odt", "rtf"):
            args.append("--standalone")
        if fmt == "html":
            args.append("--verbose")
        events = _render(args, log)
        if fmt == "html" and "NoTitleElement" in events:
            _render([*args, "--metadata", "pagetitle=Document"], log)
        if unpack:
            _embed_pictures(staged, tmp, fmt, media)
        if fmt == "docx" and source.lower().endswith(MARKDOWN):
            _tables_from_the_right(staged)
        os.replace(staged, out)
    return {"document": {"path": out, "format": fmt,
                         "props": {"format": fmt, "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "document.convert.markup":
        raise LookupError(cap)
    return {"outputs": convert_markup(params["inputs"]["document"]["path"],
                                      params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": _version(),
            "bindings": ["document.convert.markup@1"]}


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
        except MissingResource as exc:
            resp = _error(rid, "provider.failed", str(exc), exc.fix)
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"pandoc does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a supported markup document")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
