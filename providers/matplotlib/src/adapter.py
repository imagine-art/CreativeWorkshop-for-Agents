"""matplotlib provider: speaks provider-protocol@1 for charts from tables."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
os.environ.setdefault("MPLCONFIGDIR", os.path.join(sys.prefix, "matplotlib"))       # its font list, and no settings of the user
if not os.access(sys.prefix, os.W_OK):
    os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="matplotlib-")

import matplotlib  # noqa: E402

import chart  # noqa: E402
from table import Stop  # noqa: E402

PROVIDER = "matplotlib"
CAPABILITY = "design.chart.from-table"


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": matplotlib.__version__, "bindings": [f"{CAPABILITY}@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    inputs = params["inputs"]
    font = inputs["font"]["path"] if inputs.get("font") else None
    return {"outputs": chart.write(inputs["table"]["path"], params.get("settings") or {}, params["output_dir"], font)}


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
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the table is a CSV with numbers")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
