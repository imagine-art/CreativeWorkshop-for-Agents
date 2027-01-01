"""opentype-sanitizer provider: speaks provider-protocol@1 to say whether browsers would load a font."""

import json
import os
import re
import sys
import tempfile

import ots

PROVIDER = "opentype-sanitizer"
UPSTREAM_VERSION = "9.2.0"
# A line names a table by its four bytes, which can be anything in a damaged font, even a line break.
LINE = re.compile(r"^(ERROR|WARNING): (?:((?s:.{4})): )?(.*)$", re.M)
# Chrome, Edge and Firefox load these tables as they are. Here a fault in one fails the whole font.
NOT_CHECKED_BY_BROWSERS = ("GDEF", "GPOS", "GSUB")
DIRECTORY = 1024        # bytes at the start of a font that hold its list of tables: enough for 49


def _check(data, out_dir):
    """Whether browsers would pass the font, and the messages about it as (level, table, message)."""
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        # On Windows it cannot open a path with letters outside the system's code page.
        with open(os.path.join(work, "font"), "wb") as f:
            f.write(data)
        done = ots.sanitize("font", "passed", cwd=work, capture_output=True, encoding="latin-1")
        if done.returncode not in (0, 1) or not done.stdout:        # it prints every verdict, but not a failed start
            detail = done.stderr.strip()[-300:]
            raise RuntimeError(f"the font check stopped before it finished (exit {done.returncode}): {detail}")
        accepted = done.returncode == 0
        if accepted:
            with open(os.path.join(work, "passed"), "rb") as f:
                tables = f.read(DIRECTORY)
    found = []
    for level, table, message in LINE.findall(done.stderr):
        if message == "Table discarded":      # always follows the reason, which names the table
            table = found[-1][1]
        found.append((level, table.strip() or None, message))
    if accepted and not re.search(b"glyf|CFF[ 2]", tables):
        accepted = False
        found.append(("ERROR", None, "Firefox does not load fonts that hold only bitmap pictures"))
    return accepted, found


def _merged(found):
    """One entry for messages that differ only in their numbers, such as one for every glyph."""
    entries = {}
    for _, table, message in found:
        entry = entries.setdefault((table, re.sub(r"\d+", "0", message)),
                                   {"table": table, "message": message, "count": 0})
        entry["count"] += 1
    return list(entries.values())


def web_safe(font, out_dir):
    with open(font, "rb") as f:
        data = f.read()
    broken = None
    if data.startswith((b"ttcf", b"wOF2ttcf")):
        accepted = False
        found = [("ERROR", None, "Firefox does not load font collections, so use one file for each font")]
    else:
        accepted, found = _check(data, out_dir)
        # It stops at the first fault it cannot pass. A lone last line means that the table could not be unpacked,
        # and browsers refuse that too.
        table = found[-1][1] if found else None
        if not accepted and table in NOT_CHECKED_BY_BROWSERS and len(found) > 1 and found[-2][1] == table:
            broken = table
            # Under another name the check skips these tables and judges the rest.
            renamed = re.sub(b"GDEF|GPOS|GSUB", lambda tag: tag[0][:3] + b"X", data[:DIRECTORY]) + data[DIRECTORY:]
            accepted, rest = _check(renamed, out_dir)
            accepted = accepted or rest == found        # a WOFF2 file does not spell the names out
            found = [("WARNING", *entry[1:]) for entry in found] + [entry for entry in rest if entry not in found]

    if not accepted:
        _, table, message = found[-1]
        summary = ("At least one of Chrome, Edge and Firefox would refuse this font. "
                   + (f"The problem is its {table} table." if table else f"The reason: {message}."))
    elif broken:
        summary = (f"Chrome, Edge and Firefox should load this font, but its {broken} table is broken, so letters "
                   "may join or space wrongly.")
    else:
        summary = "Chrome, Edge and Firefox should load this font."
    problems = [] if accepted else [entry for entry in found if entry[0] == "ERROR"]
    warnings = [entry for entry in found if accepted or entry[0] == "WARNING"]

    path = os.path.join(out_dir, "report.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"accepted": accepted, "summary": summary,
                   "problems": _merged(problems), "warnings": _merged(warnings)}, f, indent=2)
    return {"report": {"path": path, "format": "json", "props": {"accepted": accepted}}}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": UPSTREAM_VERSION, "bindings": ["font.validate.web-safe@1"]}


def invoke(params):
    if params["capability"] != "font.validate.web-safe@1":
        raise LookupError(params["capability"])
    return {"outputs": web_safe(params["inputs"]["font"]["path"], params["output_dir"])}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")
        method = METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method",
                                  f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"{PROVIDER} does not implement {exc}",
                              "check the bindings in machine.yaml")
        except Exception as exc:
            response = _error(request_id, "provider.failed", str(exc), "check that the font file can be opened")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
