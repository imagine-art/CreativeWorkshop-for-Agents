"""Chromaprint provider: speaks provider-protocol@1 via the prebuilt fpcalc binary."""
import json
import math
import os
import re
import shutil
import subprocess
import sys

PROVIDER = "chromaprint"
STEP = 4096 / 3 / 11025         # seconds between two values of a fingerprint
SILENCE = 627964279             # the value Chromaprint gives to silence


def _bin():
    name = "fpcalc.exe" if os.name == "nt" else "fpcalc"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    exe = os.path.join(bin_dir, name)
    if not os.path.isfile(exe):
        exe = shutil.which(name) or exe
    return exe


def _run(args):
    return subprocess.run([_bin()] + args, capture_output=True, text=True, encoding="utf-8", errors="replace")


def _version():
    m = re.search(r"\d+\.\d+\.\d+", _run(["-version"]).stdout)
    return m.group() if m else "1.6.2"


def _fingerprint(path, seconds, name):
    proc = _run(["-raw", "-json", "-length", str(seconds), path])
    if proc.returncode != 0:
        reason = proc.stderr.strip().removeprefix("ERROR: ")
        if reason in ("Empty fingerprint", "Not enough audio data"):
            raise ValueError(f"{name} is too short to fingerprint; it needs at least 3 seconds of sound")
        raise ValueError(f"cannot read {name}: {reason[-400:]}")
    result = json.loads(proc.stdout)
    if set(result["fingerprint"]) == {SILENCE}:
        raise ValueError(f"{name} is silent in the part analysed, so it has no fingerprint")
    return result


def _pack(values):
    """The fingerprint as one long number, and a mask of its silent values."""
    return (int.from_bytes(b"".join(v.to_bytes(4, "little") for v in values), "little"),
            int.from_bytes(b"".join((b"\xff" if v == SILENCE else b"\0") * 4 for v in values), "little"))


def _compare(first, second):
    """Slide one fingerprint along the other and count equal bits where they match best."""
    (a, a_silent), (b, b_silent) = _pack(first), _pack(second)
    # Half of the shorter recording must take part, or a few lucky values would decide.
    enough = min(sum(v != SILENCE for v in values) for values in (first, second)) / 2
    best = None
    for shift in range(1 - len(first), len(second)):        # how much later the sound is in the second one
        skip_a, skip_b = max(-shift, 0), max(shift, 0)
        length = min(len(first) - skip_a, len(second) - skip_b)
        window = (1 << 32 * length) - 1
        # Silence matches silence in any two recordings, so it says nothing.
        silent = (a_silent >> 32 * skip_a) & (b_silent >> 32 * skip_b) & window
        count = length - silent.bit_count() // 32
        if count < enough:
            continue
        different = (((a >> 32 * skip_a) ^ (b >> 32 * skip_b)) & window).bit_count()
        similarity = 1 - different / (32 * count)
        # A long match is better evidence than a slightly closer short one, such as a repeated chorus.
        rank = ((similarity - 0.5) * math.sqrt(count), -abs(shift), shift)
        if best is None or rank > best[0]:
            best = rank, similarity, shift, count
    _, similarity, shift, count = best
    return {"similarity": round(similarity, 4), "offset_seconds": round(shift * STEP, 2),
            "compared_seconds": round(count * STEP, 2)}


def fingerprint(inputs, s, out_dir):
    seconds = int(s.get("seconds", 120))
    other = inputs.get("other")
    first = _fingerprint(inputs["audio"]["path"], seconds, "the first recording" if other else "the recording")
    data = {"duration": first["duration"], "fingerprint": first["fingerprint"]}
    props = {"duration": first["duration"]}
    if other:
        second = _fingerprint(other["path"], seconds, "the second recording")
        match = _compare(first["fingerprint"], second["fingerprint"])
        data["other"] = {"duration": second["duration"], "fingerprint": second["fingerprint"]}
        data["comparison"] = {**match, "scale": "1 is the same sound; unrelated sound scores about 0.5 to 0.7, not 0"}
        props.update(match)
    path = os.path.join(out_dir, "fingerprint.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"fingerprint": {"path": path, "format": "json", "props": props}}


HANDLERS = {"audio.analyze.fingerprint": fingerprint}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"], params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": _version(), "bindings": [f"{k}@1" for k in HANDLERS]}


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
            resp = _error(rid, "provider.unsupported", f"chromaprint does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}",
                          "use audio files with at least 3 seconds of audible sound")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
