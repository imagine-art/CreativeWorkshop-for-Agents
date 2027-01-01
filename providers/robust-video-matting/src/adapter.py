"""robust-video-matting provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio)."""
import json
import os
import sys

PROVIDER, VERSION = "robust-video-matting", "1.0.0"


class ProviderError(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.message, self.fix = code, message, fix


def remove_background(path, settings, out_dir, picture=None):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import matting
    settings = {"color": "", "transparent": "webm", **settings}
    try:
        return {"video": matting.cut_out(path, settings, out_dir, picture)}
    except matting.MissingModel as exc:
        raise ProviderError("provider.missing-model", str(exc), "run: bin/cw add robust-video-matting") from exc
    except matting.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except matting.Nobody as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "this finds people only; for a product or an animal, cut out a still with image.background.remove") from exc
    except ValueError as exc:
        raise ProviderError("input.invalid", str(exc),
                            "use a hex colour such as #00B140, a readable picture, and a video of up to 5 minutes") from exc


def behind_subject(path, settings, out_dir, font=None):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import av
    import matting
    import titled_video
    try:
        return titled_video.run(path, settings, out_dir, font)
    except matting.MissingModel as exc:
        raise ProviderError("provider.missing-model", str(exc), "run: bin/cw add robust-video-matting") from exc
    except (matting.DecodeError, av.error.FFmpegError, OSError) as exc:
        raise ProviderError("input.unreadable", str(exc), "check the font or export the video again") from exc
    except ValueError as exc:
        raise ProviderError("input.invalid", str(exc), "check the title, colour and chosen interval") from exc


HANDLERS = {"video.segment.remove-background": ("video", remove_background),
            "video.effects.text-behind-subject": ("video", behind_subject)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise ProviderError("provider.unsupported", f"{PROVIDER} does not implement {capability}",
                            "check the bindings in machine.yaml")
    port, handler = HANDLERS[capability]
    others = {name: item["path"] for name, item in params["inputs"].items() if name != port}
    return {"outputs": handler(params["inputs"][port]["path"], params.get("settings") or {}, params["output_dir"], **others)}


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
