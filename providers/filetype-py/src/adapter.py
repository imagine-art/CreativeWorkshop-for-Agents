"""filetype-py provider: true file-type signature detection and streaming checksums."""
import codecs
import hashlib
import json
import os
import re
import sys
import zlib

import filetype


def _detect_text_kind(src):
    with open(src, "rb") as f:
        sample = f.read(4096)
    if b"\x00" in sample:
        return None
    try:
        decoder = codecs.getincrementaldecoder("utf-8-sig")()
        text = decoder.decode(sample, final=len(sample) < 4096).lstrip()
    except UnicodeDecodeError:
        return None
    low = text.lower()
    root = re.search(r"<([a-z][\w:.-]*)", low) if low.startswith("<") else None
    if low.startswith("<!doctype html") or (root and root[1] == "html"):
        return {"extension": "html", "mime": "text/html", "category": "document"}
    if root and root[1] == "svg":
        return {"extension": "svg", "mime": "image/svg+xml", "category": "vector"}
    if low.startswith("<?xml"):
        return {"extension": "xml", "mime": "application/xml", "category": "data"}
    if text.startswith("{") or text.startswith("["):
        try:
            with open(src, encoding="utf-8-sig") as f:
                json.load(f)
            return {"extension": "json", "mime": "application/json", "category": "data"}
        except Exception:
            pass
    if low.startswith("webvtt"):
        return {"extension": "vtt", "mime": "text/vtt", "category": "subtitle"}
    return {"extension": "txt", "mime": "text/plain", "category": "text"}


def _probe_file_type(src):
    size = os.path.getsize(src)
    kind = filetype.guess(src)
    if kind is not None:
        cat = kind.mime.split("/", 1)[0]
        return {
            "extension": kind.extension,
            "mime": kind.mime,
            "category": cat,
            "detected_by": "magic",
            "size_bytes": size,
        }
    text_kind = _detect_text_kind(src)
    if text_kind is not None:
        text_kind["detected_by"] = "text-signature"
        text_kind["size_bytes"] = size
        return text_kind
    return {
        "extension": os.path.splitext(src)[1].lstrip(".").lower() or "bin",
        "mime": "application/octet-stream",
        "category": "binary",
        "detected_by": "fallback",
        "size_bytes": size,
    }


def _checksums(src, algorithm, expected):
    algos = ["sha256", "sha1", "md5", "blake2b"] if algorithm == "all" else ([] if algorithm == "crc32" else [algorithm])
    hashers = {a: hashlib.new(a) for a in algos}
    need_crc = algorithm in ("all", "crc32")
    crc = 0
    total = 0
    with open(src, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            total += len(chunk)
            for h in hashers.values():
                h.update(chunk)
            if need_crc:
                crc = zlib.crc32(chunk, crc)
    digests = {a: h.hexdigest() for a, h in hashers.items()}
    if need_crc:
        digests["crc32"] = f"{crc & 0xFFFFFFFF:08x}"
    payload = {"size_bytes": total, "checksums": digests}
    exp = expected.strip().lower()
    if exp:
        matched = [k for k, v in digests.items() if v.lower() == exp]
        payload["verified"] = bool(matched)
        payload["matched_algorithm"] = matched[0] if matched else None
    return payload


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["file"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

    if cap == "media.probe.file-type@1":
        payload = _probe_file_type(src)
        out = os.path.join(out_dir, "file-type.json")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2)
        return {"outputs": {"info": {"path": out, "format": "json",
                                     "props": {"mime": payload["mime"], "extension": payload["extension"]}}}}

    if cap == "media.hash.checksum@1":
        payload = _checksums(src, str(s.get("algorithm", "all")), str(s.get("expected", "")))
        out = os.path.join(out_dir, "checksums.json")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2)
        return {"outputs": {"checksums": {"path": out, "format": "json",
                                          "props": {"size_bytes": payload["size_bytes"]}}}}

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'filetype-py', "upstream_version": '1.2.0', "bindings": ['media.probe.file-type@1', 'media.hash.checksum@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "filetype-py.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
