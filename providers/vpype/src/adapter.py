"""vpype provider: speaks provider-protocol@1 and writes G-code for pen plotters and laser cutters."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder

import gcode  # noqa: E402
from stop import Stop  # noqa: E402

PROVIDER = "vpype"
CAPABILITY = "vector.convert.gcode"


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": "1.15.0", "bindings": [f"{CAPABILITY}@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    inputs = params["inputs"]
    return {"outputs": gcode.write(inputs["vector"]["path"], params.get("settings") or {}, params["output_dir"])}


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
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the file is an SVG with shapes or lines")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
