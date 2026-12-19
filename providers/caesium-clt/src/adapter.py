"""caesium-clt provider: speaks provider-protocol@1 via the single prebuilt caesiumclt binary."""
import json
import os
import re
import shutil
import struct
import subprocess
import sys

PROVIDER = "caesium-clt"


def _bin():
    name = "caesiumclt.exe" if os.name == "nt" else "caesiumclt"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    exe = os.path.join(bin_dir, name)
    if not os.path.isfile(exe):
        exe = shutil.which(name) or exe
    return exe


def _version():
    proc = subprocess.run([_bin(), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"(\d+\.\d+\.\d+)", proc.stdout or proc.stderr or "")
    return m.group(1) if m else "1.5.0"


def _png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", head[16:24])
    return None


def _run_compress(inp, args, out_dir):
    stage = os.path.join(out_dir, "_stage")
    os.makedirs(stage, exist_ok=True)
    proc = subprocess.run([_bin()] + args + ["-o", stage, inp],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"caesiumclt failed (exit {proc.returncode}): {msg[-400:]}")
    files = [os.path.join(stage, f) for f in sorted(os.listdir(stage)) if os.path.isfile(os.path.join(stage, f))]
    if not files:
        # When input is already optimal, copy input cleanly into output_dir.
        ext = os.path.splitext(inp)[1].lower().lstrip(".") or "png"
        out = os.path.join(out_dir, f"compressed.{ext}")
        shutil.copyfile(inp, out)
    else:
        src = files[0]
        ext = os.path.splitext(src)[1].lower().lstrip(".") or "png"
        out = os.path.join(out_dir, f"compressed.{ext}")
        shutil.move(src, out)
    shutil.rmtree(stage, ignore_errors=True)
    fmt = "jpeg" if ext == "jpg" else ext
    before = os.path.getsize(inp)
    after = os.path.getsize(out)
    props = {
        "format": fmt,
        "bytes_before": before,
        "bytes_after": after,
        "saved_percent": round((1.0 - after / max(1, before)) * 100.0, 2),
    }
    if fmt == "png":
        sz = _png_size(out)
        if sz:
            props["width"], props["height"] = sz
    return {"image": {"path": out, "format": fmt, "props": props}}


def compress_lossy(inp, s, out_dir):
    quality = int(s.get("quality", 78))
    max_size = int(s.get("max_size", 0))
    args = ["--max-size", str(max_size)] if max_size > 0 else ["-q", str(quality)]
    if s.get("keep_metadata", False):
        args.append("--exif")
    return _run_compress(inp, args, out_dir)


def compress_optimize(inp, s, out_dir):
    args = ["--lossless"]
    if s.get("keep_metadata", False):
        args.append("--exif")
    return _run_compress(inp, args, out_dir)


def animated_optimize(inp, s, out_dir):
    args = ["--lossless"] if s.get("lossless", False) else ["-q", str(int(s.get("quality", 80)))]
    return _run_compress(inp, args, out_dir)


HANDLERS = {
    "image.compress.lossy": compress_lossy,
    "image.compress.optimize": compress_optimize,
    "image.animated.optimize": animated_optimize,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["image"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": _version(),
            "bindings": [f"{k}@1" for k in HANDLERS]}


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
            resp = _error(rid, "provider.unsupported", f"caesium-clt does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a supported image")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
