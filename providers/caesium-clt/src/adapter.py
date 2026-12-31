"""caesium-clt provider: speaks provider-protocol@1 via the single prebuilt caesiumclt binary."""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib

PROVIDER = "caesium-clt"


class Unsupported(Exception):
    """A healthy file of a kind this tool cannot read."""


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


def _chunks(data):
    """Split a PNG or WebP file into its chunks, each a (name, whole chunk) pair."""
    png = data[:8] == b"\x89PNG\r\n\x1a\n"
    if not png and (data[:4] != b"RIFF" or data[8:12] != b"WEBP"):
        return []
    found, at = [], 8 if png else 12
    while at + 8 <= len(data):
        if png:
            size, name = struct.unpack_from(">I4s", data, at)
            end = at + 12 + size
        else:
            name, size = struct.unpack_from("<4sI", data, at)
            end = at + 8 + size + size % 2
        if end > len(data):
            raise ValueError("truncated image chunk")
        found.append((name, data[at:end]))
        at = end
    return found


def _profile_chunk(path):
    """The colour profile caesium drops from PNG and WebP. JPEG keeps its own."""
    with open(path, "rb") as f:
        header = f.read(12)
        if header[:8] == b"\x89PNG\r\n\x1a\n":
            wanted = b"iCCP"
        elif header[:4] == b"RIFF" and header[8:] == b"WEBP":
            wanted = b"ICCP"
        else:
            return b""
        f.seek(0)
        return next((chunk for name, chunk in _chunks(f.read()) if name == wanted), b"")


def _png_space(profile):
    """Only the first 20 uncompressed bytes are needed to read the ICC colour space."""
    name, _, payload = profile[8:-4].partition(b"\0")
    if 1 <= len(name) <= 79 and payload.startswith(b"\0"):
        try:
            header = zlib.decompressobj().decompress(payload[1:], 20)
        except zlib.error as exc:
            raise ValueError("invalid PNG colour profile") from exc
        if len(header) == 20:
            return header[16:20]
    raise ValueError("invalid PNG colour profile")


def _restore_profile(path, profile):
    """Put the colour profile back, or wide-gamut photos look dull. The compressed pixels are not touched.

    caesium also misplaces a profile it was told to keep in a transparent or animated WebP, which makes the file
    unreadable, and does not announce the metadata it kept, so the WebP header is always written anew.
    """
    if not profile and not path.lower().endswith(".webp"):
        return
    with open(path, "rb") as f:
        data = f.read()
    chunks = [(name, chunk) for name, chunk in _chunks(data) if name not in (b"iCCP", b"ICCP")]
    if not chunks:
        return
    name, first = chunks[0]
    if name == b"IHDR":
        if not profile:
            return
        space = _png_space(profile)
        if space != (b"GRAY" if first[17] in (0, 4) else b"RGB "):  # reduced to gray, which an RGB profile cannot describe
            return
        data = data[:8] + first + profile + b"".join(chunk for _, chunk in chunks[1:])
    else:
        kept = dict(chunks)
        if name == b"VP8X":
            size, alpha = first[12:18], first[8] >> 4 & 1
        elif not profile:                           # a plain WebP holds nothing but the picture
            return
        else:
            if name == b"VP8L":
                bits = struct.unpack_from("<I", first, 9)[0]
                width, height = bits & 0x3FFF, bits >> 14 & 0x3FFF
            else:
                width, height = ((side & 0x3FFF) - 1 for side in struct.unpack_from("<HH", first, 14))
            size, alpha = width.to_bytes(3, "little") + height.to_bytes(3, "little"), 0
        alpha |= b"ALPH" in kept or b"VP8L" in kept and kept[b"VP8L"][12] >> 4 & 1
        flags = (bool(profile) << 5 | alpha << 4 | (b"EXIF" in kept) << 3 | (b"XMP " in kept) << 2
                 | (b"ANIM" in kept) << 1)
        body = (b"WEBPVP8X" + struct.pack("<II", 10, flags) + size + profile
                + b"".join(chunk for name, chunk in chunks if name != b"VP8X"))
        data = b"RIFF" + struct.pack("<I", len(body)) + body
    with open(path, "wb") as f:
        f.write(data)


def _print_size(data):
    """How large the picture prints: a whole PNG chunk, or the unit and density bytes of a JPEG."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return dict(_chunks(data)).get(b"pHYs", b"")
    if data[:4] == b"\xff\xd8\xff\xe0" and data[6:11] == b"JFIF\0":
        return data[13:18]
    return b""


def _gif_controls(parts):
    """The control block for each frame, including a slot for frames without one."""
    controls, pending = [], None
    for at, (kind, block) in enumerate(parts):
        if kind == b"!\xf9" and len(block) == 8:
            pending = at
        elif kind == b"frame":
            controls.append(pending)
            pending = None
        elif kind == b"!\x01":     # a plain text block consumes its own control
            pending = None
    return controls


def _gif_times(source, result):
    """Restore explicit frame delays. The encoder can shorten the pause on the last frame."""
    original, parts = _parts(source), _parts(result)
    wanted = [original[at][1][4:6] if at is not None else None for at in _gif_controls(original)]
    held = _gif_controls(parts)
    if not wanted or not held:
        return result
    if len(wanted) == len(held):
        times = wanted
    else:                               # frames were merged, so give what is missing to the last one
        held = [at for at in held if at is not None]
        if not held:
            return result
        now = [int.from_bytes(parts[at][1][4:6], "little") for at in held]
        total = sum(int.from_bytes(time, "little") for time in wanted if time is not None)
        now[-1] = min(0xFFFF, now[-1] + max(0, total - sum(now)))
        times = [time.to_bytes(2, "little") for time in now]
    for at, time in zip(held, times):
        if at is not None and time is not None:
            name, part = parts[at]
            parts[at] = (name, part[:4] + time + part[6:])
    return b"".join(part for _, part in parts)


def _restore_details(path, source):
    """Put back what caesium loses without being asked to: the print size, and how long each frame stays.

    It gives every WebP frame the time of the next one, and the last GIF frame the time of the one before it,
    which is visible in any animation with a pause.
    """
    with open(path, "rb") as f:
        data = f.read()
    size, fixed = _print_size(source), data
    if data[:3] == b"\xff\xd8\xff" and size and _print_size(data):
        fixed = data[:13] + size + data[18:]
    elif data[:8] == b"\x89PNG\r\n\x1a\n" and size and not _print_size(data):
        fixed = data[:33] + size + data[33:]        # straight after the signature and header
    elif data[:3] == b"GIF" and source[:3] == b"GIF":
        fixed = _gif_times(source, data)
    elif data[8:12] == b"WEBP" and source[8:12] == b"WEBP":
        times = [chunk[20:23] for name, chunk in _chunks(source) if name == b"ANMF"]
        chunks = _chunks(data)
        if times and len(times) == sum(name == b"ANMF" for name, _ in chunks):
            fixed = data[:12] + b"".join(chunk[:20] + times.pop(0) + chunk[23:] if name == b"ANMF" else chunk
                                         for name, chunk in chunks)
    if fixed != data:
        with open(path, "wb") as f:
            f.write(fixed)


NOTES = {b"eXIf", b"tEXt", b"zTXt", b"iTXt", b"tIME", b"EXIF", b"XMP ", b"note"}
GIF_NEEDS = (b"NETSCAPE2.0", b"ANIMEXTS1.0", b"ICCRGBG1012")


def _jpeg_parts(data):
    """A JPEG as its start, the segments before the picture, the picture, and whatever follows it."""
    found, at = [(b"start", data[:2])], 2
    scanning = False
    picture = None
    while True:
        if scanning:
            # Skip compressed data, including stuffed bytes and restart markers.
            while True:
                at = data.index(b"\xff", at)
                if data[at + 1] == 0xFF:
                    at += 1
                elif data[at + 1] == 0 or 0xD0 <= data[at + 1] <= 0xD7:
                    at += 2
                else:
                    break
            scanning = False
        marker = data[at + 1]
        if data[at] != 0xFF or marker < 0xC0 or marker == 0xFF or 0xD0 <= marker <= 0xD8:
            raise ValueError("not a JPEG segment")
        if marker == 0xD9:
            if picture is None:
                raise ValueError("missing JPEG scan")
            found.append((b"picture", data[picture:at + 2]))
            at += 1
            break
        end = at + 2 + int.from_bytes(data[at + 2:at + 4], "big")
        if end < at + 4 or end > len(data):
            raise ValueError("invalid JPEG segment length")
        # Comments and application metadata can also occur between progressive scans.
        label = data[at + 4:end]
        note = marker == 0xFE or 0xE1 <= marker <= 0xEF and not (
            marker == 0xE2 and label.startswith(b"ICC_PROFILE\0") or marker == 0xEE and label.startswith(b"Adobe"))
        scanning = marker == 0xDA
        if scanning and picture is None:
            picture = at
        if picture is None:
            found.append((b"note" if note else data[at:at + 2], data[at:end]))
        elif note:
            found.append((b"picture", data[picture:at]))
            found.append((b"note", data[at:end]))
            picture = end
        at = end
    return found + [(b"note", data[at + 1:])] * (at + 1 < len(data))


def _gif_parts(data):
    """A GIF as its header, its blocks, its last byte, and whatever follows that."""
    def table(flags):
        return 3 << (flags & 7) + 1 if flags & 0x80 else 0
    at = 13 + table(data[10])
    found = [(b"start", data[:at])]
    while data[at] != 0x3B:
        start, kind = at, data[at:at + 2]
        if kind[0] == 0x2C:
            kind, at = b"frame", at + 11 + table(data[at + 9])
        elif kind[0] == 0x21:
            if kind[1] == 0xFE or kind[1] == 0xFF and data[at + 3:at + 14] not in GIF_NEEDS:
                kind = b"note"
            at += 2
        else:
            raise ValueError("unknown GIF block")
        while data[at]:
            at += data[at] + 1
        at += 1
        found.append((kind, data[start:at]))
    found.append((b"end", data[at:at + 1]))
    return found + [(b"note", data[at + 1:])] * (at + 1 < len(data))


def _parts(data):
    """Split a picture file into named pieces that join back into the file, or into nothing if it cannot be read."""
    try:
        if data[:3] == b"\xff\xd8\xff":
            return _jpeg_parts(data)
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return _gif_parts(data)
        chunks = _chunks(data)
    except (ValueError, IndexError):
        return []
    return [(b"start", data[:8 if data[:4] != b"RIFF" else 12])] + chunks if chunks else []


def _nothing_private(data):
    """Whether a picture can be handed back as it is, without passing on notes nobody asked to keep."""
    names = {name for name, _ in _parts(data)}
    return bool(names) and not names & NOTES


def _bare(source, result):
    """The original picture without its notes, except the ones the result kept, such as which way up it goes."""
    parts = [part for part in _parts(source) if part[0] not in NOTES]
    if not parts:
        return b""
    # A GIF has no such note, and the one caesium writes in it is the name of its own encoder.
    kept = [part for part in _parts(result) if part[0] in NOTES and source[:3] != b"GIF"]
    if source[:4] == b"RIFF":
        at = len(parts)                 # after the picture
    else:
        at = 1 + (parts[1][0] in (b"IHDR", b"\xff\xe0"))
    data = b"".join(part for _, part in parts[:at] + kept + parts[at:])
    if source[:4] == b"RIFF":
        data = data[:4] + struct.pack("<I", len(data) - 8) + data[8:]
    return data


def _squeeze(inp, source, args, stage):
    """Run caesium once. Gives the finished file, or nothing when caesium chose to leave the picture alone."""
    os.makedirs(stage, exist_ok=True)
    proc = subprocess.run([_bin(), "--json"] + args + ["-o", stage, inp],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        if "Unable to compute the base path for the files." in msg:
            if os.path.getsize(inp) == 0:
                raise RuntimeError("input file is empty (0 bytes)")
            raise RuntimeError("could not read the input image. Check for damage or try a PNG or JPEG file.")
        raise RuntimeError(f"caesiumclt failed (exit {proc.returncode}): {msg[-400:]}")
    # A decoder error can still exit zero. Only skipped files can safely reuse the input.
    report = json.loads(proc.stdout)
    for item in report["files"]:
        if item["status"] == "error":
            raise RuntimeError(f"caesiumclt failed: {item['message']}")
    files = [os.path.join(stage, f) for f in sorted(os.listdir(stage)) if os.path.isfile(os.path.join(stage, f))]
    if not files:
        if not report["summary"]["skipped"]:
            raise RuntimeError("caesiumclt produced no output image")
        return None
    _restore_profile(files[0], _profile_chunk(inp))
    _restore_details(files[0], source)
    return files[0]


def _no_larger(inp, source, args, made, stage):
    """What to give in place of a result that is no smaller than the original. Nothing stands for the original.

    A picture saved at a low quality grows when it is saved again at a higher one, and so does one that was
    already packed well.
    """
    if "--lossless" not in args and source[:2] in (b"\xff\xd8", b"\x89P"):
        # The same JPEG or PNG packed tighter is smaller than the original, and no detail is lost.
        keep = [arg for arg in args if arg in ("--exif", "--keep-orientation")]
        try:
            again = _squeeze(inp, source, ["--lossless"] + keep, os.path.join(stage, "again"))
        except RuntimeError:            # it is stricter about a damaged file than the run that worked
            again = None
        if again and os.path.getsize(again) < os.path.getsize(made):
            made = again
        if os.path.getsize(made) < len(source):
            return made
    if "--exif" in args or _nothing_private(source):
        return None
    with open(made, "rb") as f:
        bare = _bare(source, f.read())
    if bare and len(bare) < os.path.getsize(made):
        with open(made, "wb") as f:
            f.write(bare)
        _restore_profile(made, _profile_chunk(inp))     # a WebP header has to say what the file still holds
    return made


def _run_compress(inp, args, out_dir, max_size=0):
    with open(inp, "rb") as f:
        source = f.read()
    if source[:4] in (b"II*\0", b"MM\0*"):
        raise Unsupported("TIFF pictures cannot be compressed here")
    if b"acTL" in source and any(name == b"acTL" for name, _ in _chunks(source)):
        # Lossy PNG compression only knows still pictures and would keep nothing but the first frame.
        args = ["--lossless"] + [arg for arg in args if arg in ("--exif", "--keep-orientation")]
    stage = os.path.join(out_dir, "_stage")
    try:
        made = _squeeze(inp, source, args, stage)
        if made and os.path.getsize(made) >= len(source):
            made = _no_larger(inp, source, args, made, stage)
        src = made or inp
        # The encoder can return its smallest image even when it misses the target.
        if max_size and os.path.getsize(src) > max_size:
            raise ValueError(f"cannot fit the image within {max_size} bytes. Increase max_size or resize it first")
        ext = os.path.splitext(src)[1].lower().lstrip(".") or "png"
        out = os.path.join(out_dir, f"compressed.{ext}")
        if made:
            shutil.move(made, out)
        else:
            shutil.copyfile(inp, out)
    finally:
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
    if max_size > 0:                    # leave room for the profile and print size that are put back
        profile = _profile_chunk(inp)
        with open(inp, "rb") as f:
            size = _print_size(f.read())
        extra = (len(profile) + 18 if profile else 0) + (len(size) if len(size) > 5 else 0)
        args = ["--max-size", str(max(1, max_size - extra))]
    else:
        args = ["-q", str(quality)]
    args.append("--exif" if s.get("keep_metadata", False) else "--keep-orientation")
    return _run_compress(inp, args, out_dir, max_size)


def compress_optimize(inp, s, out_dir):
    args = ["--lossless"]
    args.append("--exif" if s.get("keep_metadata", False) else "--keep-orientation")
    return _run_compress(inp, args, out_dir)


def animated_optimize(inp, s, out_dir):
    max_size_kb = int(s.get("max_size_kb", 0))
    upright = ["--keep-orientation"]        # a phone photo given here must not come out sideways
    if max_size_kb <= 0:
        args = ["--lossless"] if s.get("lossless", False) else ["-q", str(int(s.get("quality", 80)))]
        return _run_compress(inp, upright + args, out_dir)

    limit = max_size_kb * 1024
    scratch = os.path.join(out_dir, "_budget")
    os.makedirs(scratch, exist_ok=True)
    try:
        lossless_dir = os.path.join(scratch, "lossless")
        os.makedirs(lossless_dir, exist_ok=True)
        res = _run_compress(inp, upright + ["--lossless"], lossless_dir)
        size = res["image"]["props"]["bytes_after"]
        if size <= limit:
            src = res["image"]["path"]
            ext = os.path.splitext(src)[1] or ".gif"
            dest = os.path.join(out_dir, f"compressed{ext}")
            shutil.move(src, dest)
            res["image"]["path"] = dest
            res["image"]["props"]["lossless"] = True
            return res
        if s.get("lossless", False):
            raise ValueError(
                f"lossless output ({size} bytes) exceeds max_size_kb ({max_size_kb} KB). "
                "Set lossless to false or increase max_size_kb"
            )

        lo, hi = 1, 99
        best = None
        smallest = size
        while lo <= hi:
            mid = (lo + hi) // 2
            step_dir = os.path.join(scratch, f"q{mid}")
            os.makedirs(step_dir, exist_ok=True)
            cand = _run_compress(inp, upright + ["-q", str(mid)], step_dir)
            cand_size = cand["image"]["props"]["bytes_after"]
            if cand_size < smallest:
                smallest = cand_size
            if cand_size <= limit:
                best = (mid, cand)
                lo = mid + 1
            else:
                hi = mid - 1

        if best is None:
            raise ValueError(
                f"cannot fit the animated GIF within {max_size_kb} KB "
                f"(smallest output is {smallest} bytes). Increase max_size_kb or resize it first"
            )

        selected_q, chosen = best
        src = chosen["image"]["path"]
        ext = os.path.splitext(src)[1] or ".gif"
        dest = os.path.join(out_dir, f"compressed{ext}")
        shutil.move(src, dest)
        chosen["image"]["path"] = dest
        chosen["image"]["props"]["lossless"] = False
        chosen["image"]["props"]["selected_quality"] = selected_q
        return chosen
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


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
        except Unsupported as exc:
            resp = _error(rid, "image.unsupported", str(exc),
                          "use image.compress.web-budget for a small WebP, or image.format.convert first")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a supported image")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
