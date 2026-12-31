"""skia-pathops provider: speaks provider-protocol@1 and draws comic pages."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder

import comic  # noqa: E402
import pathops  # noqa: E402
from stop import Stop  # noqa: E402

PROVIDER = "skia-pathops"
CAPABILITY = "design.comic.page"


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": pathops.__version__, "bindings": [f"{CAPABILITY}@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    inputs = params["inputs"]
    script, font = (inputs[name]["path"] if inputs.get(name) else None for name in ("script", "font"))
    return {"outputs": comic.draw(inputs["pictures"]["path"], script, font, params.get("settings") or {}, params["output_dir"])}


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
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the pictures are a ZIP of images and the script is a text file")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
