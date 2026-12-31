"""skia-pathops provider: speaks provider-protocol@1, draws comic pages and rounds the corners of shapes."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder

import comic  # noqa: E402
import pathops  # noqa: E402
import round_corners  # noqa: E402
from stop import Stop  # noqa: E402

PROVIDER = "skia-pathops"


def _comic_page(inputs, settings, out_dir):
    script, font = (inputs[name]["path"] if inputs.get(name) else None for name in ("script", "font"))
    return comic.draw(inputs["pictures"]["path"], script, font, settings, out_dir)


def _round_corners(inputs, settings, out_dir):
    return round_corners.run(inputs["vector"]["path"], settings, out_dir)


HANDLERS = {"design.comic.page": _comic_page, "vector.path.round-corners": _round_corners}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": pathops.__version__, "bindings": [f"{name}@1" for name in HANDLERS]}


def invoke(params):
    handler = HANDLERS.get(params["capability"].split("@")[0])
    if handler is None:
        raise LookupError(params["capability"])
    return {"outputs": handler(params["inputs"], params.get("settings") or {}, params["output_dir"])}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    out, sys.stdout = sys.stdout, sys.stderr        # stray prints must never corrupt the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except Stop as exc:
            response = _error(request_id, exc.code, str(exc), exc.fix)
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"{PROVIDER} does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check the input files: pictures come as a ZIP of images, a script as a text file and a drawing as an SVG")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
