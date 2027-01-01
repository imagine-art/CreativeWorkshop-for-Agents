"""segno provider: speaks provider-protocol@1 for vector QR code generation."""
import codecs
import json
import os
import sys

import segno

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch  # noqa: E402

PROVIDER = "segno"


def _read_text(path):
    """PowerShell and Notepad also save UTF-16. Another encoding is not guessed: a wrong letter would only show after scanning."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        return data.decode("utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("the text is not in UTF-8. Save the file as UTF-8 and try again") from None


def generate_qr(inp, s, out_dir):
    payload = _read_text(inp).replace("\r\n", "\n").strip()
    if not payload:
        raise ValueError("QR code text input is empty")
    err = str(s.get("error_correction", "M")).upper()
    scale = int(s.get("scale", 8))
    border = int(s.get("border", 4))
    dark, light = batch.colours(s)
    try:
        qr = segno.make_qr(payload, error=err)
    except segno.DataOverflowError:
        raise ValueError(f"the text is too long for a QR code at error correction {err} ({len(payload)} characters). "
                         "Shorten it, choose L, or put the text online and encode its link") from None
    out = os.path.join(out_dir, "qr.svg")
    qr.save(out, scale=scale, border=border, dark=dark, light=light)
    w, h = qr.symbol_size(scale=scale, border=border)
    return {"vector": {"path": out, "format": "svg",
                       "props": {"format": "svg", "version": str(qr.version), "error": qr.error,
                                 "width": w, "height": h, "bytes": os.path.getsize(out)}}}


def generate_qr_batch(inp, s, out_dir):
    return batch.write(_read_text(inp), s, out_dir)


def generate_branded_qr(inputs, s, out_dir):
    import branded      # it needs more than a plain code does, so load it only here
    text = _read_text(inputs["text"]["path"]).replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("QR code text input is empty")
    return branded.write(text, (inputs.get("logo") or {}).get("path"), s, out_dir)


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap == "design.code.qr-batch":
        return {"outputs": generate_qr_batch(params["inputs"]["list"]["path"], params.get("settings") or {}, params["output_dir"])}
    if cap == "design.code.qr-branded":
        return {"outputs": generate_branded_qr(params["inputs"], params.get("settings") or {}, params["output_dir"])}
    if cap != "design.code.qr":
        raise LookupError(cap)
    return {"outputs": generate_qr(params["inputs"]["text"]["path"],
                                   params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(segno, "__version__", "1.6.6"),
            "bindings": ["design.code.qr@1", "design.code.qr-batch@1", "design.code.qr-branded@1"]}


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
            resp = _error(rid, "provider.unsupported", f"segno does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check the text, the logo and the colours")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
