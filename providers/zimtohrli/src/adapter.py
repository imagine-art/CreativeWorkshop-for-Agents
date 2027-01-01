"""zimtohrli provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare import compare  # noqa: E402
from recording import Refusal  # noqa: E402

PROVIDER, VERSION = "zimtohrli", "0.2.1.post1"


def compare_quality(inputs, settings, out_dir):
    if not inputs.get("original"):
        raise Refusal("input.missing", "there is no original to compare with", "give the original recording as well, as original")
    return {"report": compare(inputs["audio"]["path"], inputs["original"]["path"], settings, out_dir)}


HANDLERS = {"audio.analyze.compare-quality": compare_quality}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise Refusal("provider.unsupported", f"{PROVIDER} does not implement {capability}", "check the bindings in machine.yaml")
    return {"outputs": HANDLERS[capability](params["inputs"], params.get("settings") or {}, params["output_dir"])}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def _reply(line):
    try:
        request = json.loads(line)
    except ValueError:
        request = None
    if not isinstance(request, dict) or not isinstance(request.get("method"), str):
        return _error(None, "protocol.invalid-request", "expected a request object with a method", "send a JSON object with a method")
    request_id, method = request.get("id"), METHODS.get(request["method"])
    if method is None:
        return _error(request_id, "protocol.unknown-method", f"unknown method {request['method']!r}", "use describe or invoke")
    try:
        return {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
    except Refusal as exc:
        return _error(request_id, exc.code, str(exc), exc.fix)
    except Exception as exc:
        return _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that both files are valid recordings")


def main():
    out, sys.stdout = sys.stdout, sys.stderr      # stray prints must never corrupt the protocol
    for line in sys.stdin:
        if line.strip():
            out.write(json.dumps(_reply(line)) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
