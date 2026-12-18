"""vtracer provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

Maps the tool-neutral contract settings (palette, curves …) to vtracer's own options.
"""
import json
import os
import re
import sys
from importlib.metadata import version

import vtracer

CURVES = {"smooth": "spline", "polygon": "polygon", "pixel": "pixel"}


def trace(params):
    s = params.get("settings", {})
    source = params["inputs"]["image"]["path"]
    target = os.path.join(params["output_dir"], "vector.svg")
    config = vtracer.Config(
        clustering="binary" if s["palette"] == "black-and-white" else "color-cluster",
        mode=CURVES[s["curves"]],
        filter_speckle=s["ignore_specks"],
        color_precision=s["color_detail"],
    )
    vtracer.convert_file(source, target, config)
    with open(target, encoding="utf-8") as f:
        svg = f.read()
    size = re.search(r'width="(\d+)" height="(\d+)"', svg)
    props = {"paths": svg.count("<path"), "bytes": len(svg.encode())}
    if size:
        props.update(width=int(size.group(1)), height=int(size.group(2)))
    return {"outputs": {"vector": {"path": target, "format": "svg", "props": props}}}


CAPABILITIES = {"image.vectorize.trace": trace}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in CAPABILITIES:
        raise LookupError(capability)
    return CAPABILITIES[capability](params)


def describe(_params):
    return {"provider": "vtracer", "upstream_version": version("vtracer"),
            "bindings": [f"{name}@1" for name in CAPABILITIES]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}",
                                  "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"vtracer does not implement {exc}",
                              "check the bindings in machine.yaml")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the input file is a valid image")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
