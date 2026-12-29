"""Provider protocol entry point for editable timeline export."""

import json
from pathlib import Path
import sys
from zipfile import BadZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import opentimelineio as otio

from edit_bundle import export
from edit_time import EditError


BINDING = "video.timeline.export-edit@1"


def dispatch(method, params):
    if method == "describe":
        return {"provider": "opentimelineio", "upstream_version": otio.__version__, "bindings": [BINDING]}
    if method == "invoke" and params.get("capability") == BINDING:
        return {"outputs": export(params["inputs"], params["settings"], params["output_dir"])}
    raise EditError(f"Unsupported method or capability: {method}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise EditError("The request must be an object")
            request_id = request.get("id")
            params = request.get("params")
            if not isinstance(params, (dict, type(None))):
                raise EditError("params must be an object")
            reply = {"result": dispatch(request.get("method"), params or {})}
        except (EditError, LookupError, TypeError, AttributeError, ValueError, OSError, BadZipFile, RuntimeError) as exc:
            reply = {"error": {"code": -32000, "message": str(exc), "data": {
                "code": "export-edit.invalid", "message": str(exc),
                "fix": "Check the cut list, media map, original media, and export settings.",
            }}}
        print(json.dumps({"jsonrpc": "2.0", "id": request_id, **reply}), flush=True)


if __name__ == "__main__":
    main()
