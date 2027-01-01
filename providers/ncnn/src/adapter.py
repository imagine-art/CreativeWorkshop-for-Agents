"""ncnn provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROVIDER, VERSION = "ncnn", "1.0.20261020"


class ProviderError(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.message, self.fix = code, message, fix


def interpolate(path, settings, out_dir):
    import rife
    import smooth
    try:
        return {"video": smooth.smooth(path, settings, out_dir)}
    except smooth.Refusal as exc:
        raise ProviderError(exc.code, str(exc), exc.fix) from exc
    except rife.MissingModel as exc:
        raise ProviderError("provider.missing-model", str(exc), "run: bin/cw add ncnn") from exc
    except MemoryError as exc:
        raise ProviderError("provider.out-of-memory", str(exc) or "not enough memory",
                            "close other programs or make the video smaller first") from exc


HANDLERS = {"video.enhance.interpolate": ("video", interpolate)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise ProviderError("provider.unsupported", f"{PROVIDER} does not implement {capability}",
                            "check the bindings in machine.yaml")
    port, handler = HANDLERS[capability]
    return {"outputs": handler(params["inputs"][port]["path"], params.get("settings") or {}, params["output_dir"])}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    out, sys.stdout = sys.stdout, sys.stderr      # stray prints must never corrupt the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or not isinstance(request.get("method"), str):
                raise ValueError("expected a request object with a method")
            request_id = request.get("id")
            method = METHODS.get(request["method"])
        except ValueError as exc:
            response = _error(None, "protocol.invalid-request", str(exc), "send a JSON object with a method")
            out.write(json.dumps(response) + "\n")
            out.flush()
            continue
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method",
                                  f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except ProviderError as exc:
            response = _error(request_id, exc.code, exc.message, exc.fix)
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the file is a valid video")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
