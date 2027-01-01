"""python-barcode provider: speaks provider-protocol@1 for SVG barcode generation."""
import codecs
import importlib.metadata
import json
import os
import re
import sys
import unicodedata

import barcode
from PIL import ImageColor
from barcode.writer import SVGWriter

PROVIDER = "python-barcode"


def _color(value, name):
    """A colour that viewers understand. They paint an unknown one black, which can hide the bars."""
    color = str(value).strip()
    if name == "background" and color.lower() in ("transparent", "none"):
        return "none"
    if re.fullmatch(r"(?:[0-9a-fA-F]{3}){1,2}", color):     # typed without its #
        color = "#" + color
    if not re.fullmatch(r"#(?:[0-9a-fA-F]{3}){1,2}|[a-zA-Z]+", color) or (not color.startswith("#") and color.lower() not in ImageColor.colormap):
        raise ValueError(f"{name} must be a hex colour such as #224488, got {value!r}")
    return color


def _same_color(first, second):
    """Whether two colours are equal, however they are written: #fff is #ffffff."""
    return second != "none" and ImageColor.getrgb(first) == ImageColor.getrgb(second)


PRODUCT_CODES = ("ean13", "ean8", "upca")


def _digits(text):
    """Product codes are printed with spaces or hyphens, as in ISBN 978-3-16-148410-0, and typed on any keyboard."""
    text = re.sub(r"[\s\u2010-\u2015-]", "", text)
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def _read_text(path):
    """PowerShell and Notepad also save UTF-16. Another encoding is not guessed: a wrong letter would only show after scanning."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        return data.decode("utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("the text is not in UTF-8. Save the file as UTF-8 and try again") from None


def generate_barcode(inp, s, out_dir):
    # Not with splitlines(): it also breaks a code at the separators that GS1 puts between its fields.
    # Plain strip() treats the group separator itself as whitespace.
    rows = re.split(r"[\n\r\v\f\x85\u2028\u2029]", _read_text(inp))
    lines = [line.strip(" \t") for line in rows if line.strip(" \t")]
    if not lines:
        raise ValueError("barcode text input is empty")
    if len(lines) > 1:
        raise ValueError(f"a barcode holds one line, but the text has {len(lines)}. Make one barcode for each")
    code_text = lines[0]
    symbology = str(s.get("symbology", "code128")).lower()
    if symbology in PRODUCT_CODES:
        code_text = _digits(code_text)
    cls = barcode.get_barcode_class(symbology)
    # Code 39 has no mandatory check character, and scanners read one as part of the data
    extra = {"add_checksum": False} if symbology == "code39" else {}
    instance = cls(code_text, writer=SVGWriter(), **extra)
    foreground = _color(s.get("foreground", "#000000"), "foreground")
    background = _color(s.get("background", "#ffffff"), "background")
    if _same_color(foreground, background):
        raise ValueError(f"the bars and the background are both {foreground}, so no scanner could read the barcode")
    opts = {
        "write_text": bool(s.get("write_text", True)),
        "foreground": foreground,
        "background": background,
    }
    if symbology in PRODUCT_CODES and len(code_text) > instance.digits:
        # the library drops the check digit and anything after it, then computes its own
        expected = instance.get_fullcode()
        if code_text != expected:
            raise ValueError(f"{code_text!r} is not a valid {symbology} code: expected {expected!r}. "
                             f"Pass {instance.digits} digits, or {instance.digits + 1} with the right check digit")
    base = os.path.join(out_dir, "barcode")
    words = re.sub(r"[\0-\x08\x0b\x0c\x0e-\x1f]", " ", code_text)        # these are not allowed in an SVG
    out = instance.save(base, options=opts, text=words if opts["write_text"] and words != code_text else None)
    return {"vector": {"path": out, "format": "svg",
                       "props": {"format": "svg", "symbology": symbology,
                                 "code": instance.get_fullcode(), "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "design.code.barcode":
        raise LookupError(cap)
    return {"outputs": generate_barcode(params["inputs"]["text"]["path"],
                                        params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("python-barcode")
    except Exception:
        ver = "0.16.1"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["design.code.barcode@1"]}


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
            resp = _error(rid, "provider.unsupported", f"python-barcode does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input text is valid for the chosen barcode format")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
