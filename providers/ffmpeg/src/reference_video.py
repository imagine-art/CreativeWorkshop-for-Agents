"""Check reference and motion videos before AI generation and optionally write a prepared package."""
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from decimal import Decimal
from fractions import Fraction

CHECKED = "2026-12-30"
DOCS = {
    "imagineart-reference": "https://docs.imagine.art/video-tools/reference-video",
    "imagineart-motion-control": "https://docs.imagine.art/video-tools/motion-control",
    "imagineart-api": "https://docs.imagine.art/api/uploads",
}
FORMATS = ["mp4", "mov"]
PRESETS = {
    "generic": {"max_file_mb": 0, "documented": []},
    "imagineart-reference": {"max_file_mb": 80, "documented": ["formats", "max_file_mb"]},
    "imagineart-motion-control": {"max_file_mb": 100, "documented": ["max_file_mb"]},
    "imagineart-api": {"max_file_mb": 100, "documented": ["max_file_mb"]},
}
DEFAULTS = {
    "action": "check",
    "preset": "generic",
    "max_file_mb": -1,
    "min_side": -1,
    "max_side": -1,
    "aspect": "keep",
    "fit": "pad",
    "upscale": False,
    "transparency": "flatten",
    "background": "#ffffff",
    "output_format": "auto",
    "min_seconds": 0,
    "max_seconds": 0,
    "trim": "stop",
    "min_fps": 0,
    "max_fps": 0,
    "blur_threshold": 30,
    "samples": 5,
    "sound": "keep",
    "extra_streams": "stop",
    "strip_metadata": False,
    "on_fail": "report",
}
ENUMS = {
    "action": ["check", "prepare"],
    "preset": list(PRESETS),
    "fit": ["pad", "crop"],
    "transparency": ["flatten", "stop"],
    "output_format": ["auto", "mp4", "mov"],
    "trim": ["stop", "start", "end"],
    "sound": ["keep", "remove"],
    "extra_streams": ["stop", "remove"],
    "on_fail": ["report", "stop"],
}
RANGES = {
    "max_file_mb": (-1, 10000),
    "min_side": (-1, 8192),
    "max_side": (-1, 8192),
    "min_seconds": (0, 86400),
    "max_seconds": (0, 86400),
    "min_fps": (0, 240),
    "max_fps": (0, 240),
    "blur_threshold": (0, 1000000),
    "samples": (2, 30),
}
INTS = {"min_side", "max_side", "samples"}
MAX_PIXELS = 50_000_000


def settings(given):
    given = given or {}
    if not isinstance(given, dict):
        raise ValueError("settings must be an object")
    unknown = sorted(set(given) - set(DEFAULTS))
    if unknown:
        raise ValueError("unknown setting: " + ", ".join(unknown))
    s = dict(DEFAULTS)
    s.update(given)
    for key, default in DEFAULTS.items():
        v = s[key]
        if isinstance(default, bool):
            ok = isinstance(v, bool)
        elif key in INTS:
            ok = isinstance(v, int) and not isinstance(v, bool)
        elif isinstance(default, (int, float)):
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        else:
            ok = isinstance(v, str)
        if not ok:
            raise ValueError(f"invalid {key}: {v!r}")
        if key in ENUMS and v not in ENUMS[key]:
            raise ValueError(f"invalid {key}: {v!r}; use one of {', '.join(ENUMS[key])}")
        if key in RANGES:
            lo, hi = RANGES[key]
            if not lo <= v <= hi or (v < 0 and v != -1):
                raise ValueError(f"invalid {key}: {v!r}")
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", s["background"]):
        raise ValueError("background must be an opaque colour such as #ffffff")
    if s["min_seconds"] and s["max_seconds"] and s["min_seconds"] > s["max_seconds"]:
        raise ValueError("min_seconds cannot be greater than max_seconds")
    for key in ("min_fps", "max_fps"):
        if 0 < s[key] < 1:
            raise ValueError(f"{key} must be 0 (disabled) or at least 1")
    if s["min_fps"] and s["max_fps"] and s["min_fps"] > s["max_fps"]:
        raise ValueError("min_fps cannot be greater than max_fps")
    p = PRESETS[s["preset"]]
    s["aspects"] = parse_aspects(s["aspect"])
    mb = p["max_file_mb"] if s["max_file_mb"] == -1 else s["max_file_mb"]
    s["bytes_limit"] = int(Decimal(str(mb)) * Decimal(1000000))
    if mb > 0 and s["bytes_limit"] < 1:
        raise ValueError("max_file_mb is smaller than one byte")
    s["advisory_min"] = s["min_side"] == -1
    s["low"] = 256 if s["min_side"] == -1 else s["min_side"]
    s["high"] = 0 if s["max_side"] == -1 else s["max_side"]
    if not s["advisory_min"] and s["low"] and s["high"] and s["low"] > s["high"]:
        raise ValueError("min_side cannot be greater than max_side")
    if s["high"] == 1:
        raise ValueError("max_side must be at least 2 for a video")
    return s


def parse_aspects(value):
    if value == "keep":
        return []
    parts = value.split(",")
    if not value.strip() or len(parts) > 20:
        raise ValueError("aspect must be keep or a comma-separated list such as 1:1,16:9,9:16")
    out = []
    for part in parts:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*", part)
        if not m:
            raise ValueError(f"invalid aspect {part!r}; use keep or ratios such as 1:1,16:9,9:16")
        a, b = float(m.group(1)), float(m.group(2))
        if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b <= 0:
            raise ValueError(f"invalid aspect {part!r}; both numbers must be greater than zero")
        r = a / b
        if not .05 <= r <= 20:
            raise ValueError(f"invalid aspect {part!r}; the ratio must be between 1:20 and 20:1")
        out.append((part.strip(), r))
    return out


def matches(w, h, r):
    return abs((w / h) / r - 1) <= .01


def num(x):
    return f"{x:.9f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def add(items, code, severity, message, suggestion, fixable=False):
    items.append({"code": code, "severity": severity, "message": message,
                  "suggestion": suggestion, "fixable": bool(fixable)})


def mp4_structure(path):
    size = os.path.getsize(path)
    duration = None
    found_moov = False
    with open(path, "rb") as f:
        pos = 0
        while pos < size:
            f.seek(pos)
            head = f.read(8)
            if len(head) < 8:
                raise ValueError("the video container is truncated")
            n, kind = struct.unpack(">I4s", head)
            header = 8
            if n == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    raise ValueError("the video container is truncated")
                n = struct.unpack(">Q", ext)[0]
                header = 16
            elif n == 0:
                n = size - pos
            if n < header or pos + n > size:
                raise ValueError("the video container is truncated or damaged")
            if kind == b"moov":
                found_moov = True
                end = pos + n
                child = pos + header
                while child + 8 <= end:
                    f.seek(child)
                    ch = f.read(8)
                    cn, ck = struct.unpack(">I4s", ch)
                    hh = 8
                    if cn == 1:
                        cn = struct.unpack(">Q", f.read(8))[0]
                        hh = 16
                    elif cn == 0:
                        cn = end - child
                    if cn < hh or child + cn > end:
                        raise ValueError("the video metadata is damaged")
                    if ck == b"mvhd":
                        body = f.read(min(cn - hh, 32))
                        if body and body[0] == 1 and len(body) >= 32:
                            scale, dur = struct.unpack(">IQ", body[20:32])
                            unknown = dur == (1 << 64) - 1
                        elif body and body[0] == 0 and len(body) >= 20:
                            scale, dur = struct.unpack(">II", body[12:20])
                            unknown = dur == (1 << 32) - 1
                        else:
                            raise ValueError("the video duration header is damaged")
                        if scale and dur and not unknown:
                            duration = dur / scale
                    child += cn
            pos += n
    fragmented = False
    if not found_moov:
        raise ValueError("the video container has no movie metadata")
    return duration, fragmented


def mp4_mirrored(path, video_stream_index):
    """Read the MP4/MOV track matrix to recognise mirrored pictures."""
    data_tracks = []
    with open(path, "rb") as f:
        def boxes(start, end):
            pos = start
            while pos + 8 <= end:
                f.seek(pos)
                head = f.read(8)
                n, kind = struct.unpack(">I4s", head)
                h = 8
                if n == 1:
                    n = struct.unpack(">Q", f.read(8))[0]
                    h = 16
                elif n == 0:
                    n = end - pos
                if n < h or pos + n > end:
                    raise ValueError("the video container is damaged")
                yield kind, pos + h, pos + n
                pos += n

        end = os.path.getsize(path)
        for kind, start, stop in boxes(0, end):
            if kind == b"moov":
                for sub, a, b in boxes(start, stop):
                    if sub == b"trak":
                        matrix = None
                        for k, x, y in boxes(a, b):
                            if k == b"tkhd":
                                f.seek(x)
                                version = f.read(1)[0]
                                offset = 52 if version == 1 else 40
                                f.seek(x + offset)
                                raw = f.read(36)
                                if len(raw) == 36:
                                    matrix = struct.unpack(">9i", raw)
                        data_tracks.append(matrix)
    if 0 <= video_stream_index < len(data_tracks):
        m = data_tracks[video_stream_index]
        if m:
            return m[0] * m[4] - m[1] * m[3] < 0
    return False


def container(path):
    with open(path, "rb") as f:
        h = f.read(256)
    if h[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"):
        if h[4:8] == b"ftyp":
            brand = h[8:12]
            if brand in (b"avif", b"avis", b"heic", b"heix", b"mif1"):
                raise ValueError("the file is a still image, not a video")
            fmt = "mov" if brand == b"qt  " else ("m4v" if brand in (b"M4V ", b"M4VH", b"M4VP") else "mp4")
        else:
            fmt = "mov"
        return fmt, "mov"
    if h[:4] == b"\x1aE\xdf\xa3":
        return ("webm" if b"webm" in h[:64] else "mkv"), "matroska"
    if h[:4] == b"RIFF" and h[8:12] == b"AVI ":
        return "avi", "avi"
    if h[:3] == b"FLV":
        return "flv", "flv"
    if h[:1] == b"G" and (len(h) < 189 or h[188] == 0x47):
        return "ts", "mpegts"
    raise ValueError("the file is not a readable video container")


def run_ff(ffmpeg, args, *, check=True):
    p = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-nostats"] + args,
                       capture_output=True)
    err = p.stderr.decode("utf-8", errors="replace")
    if check and p.returncode:
        tail = " | ".join(err.strip().splitlines()[-5:])
        raise ValueError("video decoding or encoding failed" + (": " + tail if tail else ""))
    return p.returncode, p.stdout, err


def input_args(path, info):
    args = ["-protocol_whitelist", "file", "-f", info["demuxer"]]
    if info.get("webm_alpha"):
        args += ["-c:" + str(info["video_index"]), "libvpx-vp9" if info["video_codec"] == "vp9" else "libvpx"]
    return args + ["-i", path]


def parse_streams(text):
    streams = []
    current = None
    global_meta = {}
    section = None
    started = False
    for line in text.splitlines():
        if line.startswith("Input #0,"):
            started = True
        if not started:
            continue
        m = re.match(r"\s*Stream #0:(\d+)(?:\[[^\]]*\])?(?:\([^)]*\))?:\s*(Video|Audio|Subtitle|Data|Attachment):\s*(.*)", line)
        if m:
            current = {"index": int(m.group(1)), "type": m.group(2), "description": m.group(3),
                       "metadata": {}, "lines": []}
            streams.append(current)
            section = None
            continue
        if line.strip() == "Metadata:":
            section = "metadata"
            continue
        if line.strip() in ("Side data:", "Chapters:") or line.startswith("  Duration:"):
            section = None
        if line.strip() in ("Chapters:",) or line.startswith("At least one output"):
            if line.startswith("At least one output"):
                break
        if current is not None:
            current["lines"].append(line)
        if section == "metadata":
            m = re.match(r"\s{4,}([^:]+?)\s*:\s?(.*)", line)
            if m:
                (current["metadata"] if current is not None else global_meta)[m.group(1).strip()] = m.group(2).strip()
            elif line.strip() and not line.startswith("      "):
                section = None
    return streams, global_meta


def alpha_format(pixel):
    pixel = pixel or ""
    return (pixel.startswith(("yuva", "gbrap", "gbrap", "ya", "rgba", "bgra", "argb", "abgr", "ayuv"))
            or pixel in ("pal8", "rgba64le", "rgba64be")
            or re.match(r"^(vuya|vuyx)", pixel) is not None and pixel == "vuya")


def bit_depth(pixel):
    p = pixel or ""
    m = re.search(r"(?:p|le|be)?(9|10|12|14|16)(?:le|be)$", p)
    if p in ("rgb48le", "rgb48be", "bgr48le", "bgr48be", "rgba64le", "rgba64be",
             "bgra64le", "bgra64be", "gray16le", "gray16be", "ya16le", "ya16be"):
        return 16
    if p.startswith(("p010",)):
        return 10
    if p.startswith(("p012",)):
        return 12
    if p.startswith(("p016",)):
        return 16
    if m:
        return int(m.group(1))
    return 8


FULL_RANGE_PIXELS = {"yuvj420p", "yuvj422p", "yuvj444p", "yuvj440p", "yuvj411p"}
# swscale emits this deprecation notice for valid full-range video. Match the whole
# line and its component so that a decoder error is never discarded with it.
DEPRECATED_PIXEL_WARNING = re.compile(
    r"\s*(?:\[[^\[\]\n]+ @ (?:0x)?[0-9a-fA-F]+\] )*"
    r"\[swscaler @ (?:0x)?[0-9a-fA-F]+\] "
    r"deprecated pixel format used, make sure you did set range correctly\s*"
)


def colour_range(pixel, desc):
    """Read the range attached to the pixel format, not other parts of the stream description."""
    if not pixel:
        return "unspecified"
    if pixel in FULL_RANGE_PIXELS:
        return "full"
    for part in re.finditer(r"(?:^|,\s*)" + re.escape(pixel) + r"\(([^()]*)\)", desc):
        first = part.group(1).split(",", 1)[0].strip()
        if first in ("pc", "jpeg"):
            return "full"
        if first in ("tv", "mpeg"):
            return "limited"
    if pixel.startswith(("rgb", "bgr", "argb", "abgr", "gbr", "0rgb", "0bgr", "x2rgb", "x2bgr")) or pixel == "pal8":
        return "full"
    return "unspecified"


def range_filter(info, output=None):
    source = {"full": "pc", "limited": "tv"}.get(info.get("colour_range"), "auto")
    return f":in_range={source}:out_range={output or source}"


def probe(ffmpeg, path):
    if not os.path.isfile(path):
        raise ValueError("the input file does not exist")
    size = os.path.getsize(path)
    if size == 0:
        raise ValueError("the file is empty")
    fmt, demuxer = container(path)
    precise = None
    if demuxer == "mov":
        precise, _ = mp4_structure(path)
    _, _, log = run_ff(ffmpeg, ["-protocol_whitelist", "file", "-f", demuxer, "-i", path], check=False)
    if "Input #0," not in log:
        raise ValueError("the video header cannot be read")
    streams, meta = parse_streams(log)
    videos = [x for x in streams if x["type"] == "Video" and "(attached pic)" not in x["description"]]
    if not videos:
        raise ValueError("the file has no video track")
    v = videos[0]
    desc = v["description"]
    codec = re.match(r"([\w-]+)", desc)
    if not codec or codec.group(1) == "none":
        raise ValueError("the video codec cannot be read")
    dim = re.search(r"(?<![\w])([1-9]\d{0,5})x([1-9]\d{0,5})(?![\w])", desc)
    if not dim:
        raise ValueError("the video dimensions cannot be read")
    sw, sh = int(dim.group(1)), int(dim.group(2))
    if sw * sh > MAX_PIXELS:
        raise ValueError(f"the video frames are larger than {MAX_PIXELS:,} pixels")

    # Pixel format follows the codec and its parenthesized profile.
    plain = desc
    while re.search(r"\([^()]*\)", plain):
        plain = re.sub(r"\([^()]*\)", "", plain)
    parts = [p.strip() for p in plain.split(",")]
    pixel = None
    for i, part in enumerate(parts[1:], 1):
        if re.match(r"^[1-9]\d*x[1-9]\d*", part):
            pixel = parts[i - 1] if i > 1 else None
            break
    if pixel and not re.fullmatch(r"[a-zA-Z0-9_]+", pixel):
        pixel = None

    body = "\n".join(v["lines"])
    rot = re.findall(r"rotation of\s+(-?[\d.]+)\s+degrees", body)
    rotation = float(rot[-1]) if rot else 0.0
    rotation = ((rotation + 180) % 360) - 180
    sar = re.search(r"\bSAR\s+(\d+):(\d+)", desc)
    pixel_aspect = Fraction(int(sar.group(1)), int(sar.group(2))) if sar and int(sar.group(1)) and int(sar.group(2)) else Fraction(1)
    fps_match = re.search(r"([\d.]+)(k?)\s+fps", desc)
    tbr = re.search(r"([\d.]+)(k?)\s+tbr", desc)
    fm = fps_match or tbr
    fps = float(fm.group(1)) * (1000 if fm.group(2) else 1) if fm else 0.0

    quarter = abs(abs(rotation) - 90) < .01
    w, h = (sh, sw) if quarter else (sw, sw + 0)
    if not quarter:
        w, h = sw, sh
    shown_aspect = float(1 / pixel_aspect) if quarter else float(pixel_aspect)
    width = w
    # Stretch the shorter pixel dimension to square pixels without discarding stored detail.
    if shown_aspect > 1:
        width = max(1, int(round(w * shown_aspect)))
    elif shown_aspect < 1:
        h = max(1, int(round(h / shown_aspect)))
    if width * h > MAX_PIXELS:
        raise ValueError(f"the displayed video frames are larger than {MAX_PIXELS:,} pixels")

    audio = []
    extra = []
    for x in streams:
        if x is v:
            continue
        if x["type"] == "Audio":
            c = re.match(r"([\w-]+)", x["description"])
            sr = re.search(r"(\d+)\s+Hz", x["description"])
            audio.append({"index": x["index"], "codec": c.group(1) if c else "unknown",
                          "sample_rate": int(sr.group(1)) if sr else None,
                          "language": x["metadata"].get("language"),
                          "description": x["description"]})
        else:
            extra.append({"index": x["index"], "type": x["type"],
                          "attached_picture": "(attached pic)" in x["description"]})

    duration = None
    dm = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", log)
    if dm:
        duration = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))
    if precise is not None:
        duration = precise

    all_meta = dict(meta)
    ignored = {"major_brand", "minor_version", "compatible_brands", "encoder", "handler_name",
               "vendor_id", "language", "duration", "alpha_mode", "bps", "number_of_frames",
               "number_of_bytes", "_statistics_writing_app", "_statistics_writing_date_utc",
               "_statistics_tags", "creation_time"}
    meaningful = [k for k, val in all_meta.items() if val and k.lower() not in ignored]
    stream_meta = []
    for x in streams:
        for k, val in x["metadata"].items():
            if val and k.lower() not in ignored and not k.lower().startswith(("_statistics", "bps-", "duration-")):
                stream_meta.append(k)
    creation = any(k.lower() == "creation_time" for d in [meta] + [x["metadata"] for x in streams] for k in d)
    metadata_keys = sorted(set(meaningful + stream_meta + (["creation_time"] if creation else [])))
    location = any("location" in k.lower() or "gps" in k.lower() for k in metadata_keys)

    ext = os.path.splitext(path)[1].lower().lstrip(".")
    info = {
        "format": fmt, "extension": ext, "demuxer": demuxer, "size_bytes": size,
        "video_index": v["index"], "video_codec": codec.group(1), "pixel_format": pixel,
        "bit_depth": bit_depth(pixel), "stored_width": sw, "stored_height": sh,
        "width": width, "height": h, "rotation": rotation if rotation != -180 else 180,
        "sample_aspect_ratio": f"{pixel_aspect.numerator}:{pixel_aspect.denominator}",
        "display_width_before_square_pixels": w,
        "fps": fps, "duration_seconds": duration,
        "hdr": bool(re.search(r"arib-std-b67|smpte2084", desc)),
        "colour_description": desc,
        "colour_range": colour_range(pixel, desc),
        "alpha_channel": bool(alpha_format(pixel)),
        "webm_alpha": bool(re.search(r"^\s*1\s*$", v["metadata"].get("alpha_mode", v["metadata"].get("ALPHA_MODE", "")))),
        "audio": audio, "extra_streams": extra,
        "metadata_keys": metadata_keys, "has_location": location,
    }
    # Matroska metadata keys are often upper case.
    if any(k.lower() == "alpha_mode" and val.strip() == "1" for k, val in v["metadata"].items()):
        info["webm_alpha"] = info["video_codec"] in ("vp8", "vp9")
        info["alpha_channel"] = True
    colours = re.search(r"([\w-]+)/([\w-]+)/(arib-std-b67|smpte2084)", desc)
    info["hdr_setparams"] = ""
    if info["hdr"] and not colours:
        info["hdr_setparams"] = "setparams=colorspace=bt2020nc:color_primaries=bt2020,"
    del info["colour_description"]
    info["mirrored"] = mp4_mirrored(path, info["video_index"]) if demuxer == "mov" else False
    return info


def scan(ffmpeg, path, info):
    args = ["-v", "warning", "-xerror", "-err_detect", "explode"] + input_args(path, info)
    args += ["-map", f"0:{info['video_index']}"]
    for a in info["audio"]:
        args += ["-map", f"0:{a['index']}"]
    args += ["-vf", "scale=2:2:flags=neighbor" + range_filter(info, "pc") + ",setsar=1,format=gray",
             "-fps_mode", "passthrough",
             "-c:v", "rawvideo", "-c:a", "pcm_s16le", "-f", "framecrc", "-"]
    code, out, err = run_ff(ffmpeg, args, check=False)
    significant = []
    ignored_conversion = False
    for line in err.splitlines():
        if not line.strip():
            continue
        if DEPRECATED_PIXEL_WARNING.fullmatch(line):
            ignored_conversion = True
            continue
        if ignored_conversion and re.fullmatch(r"\s*Last message repeated \d+ times?\s*", line):
            continue
        ignored_conversion = False
        if "The bitrate parameter is set too low" in line or re.search(r"Guessed Channel Layout:\s*\S+", line):
            continue
        significant.append(line)
    if code or significant:
        detail = " | ".join(significant[-4:])
        raise ValueError("the video is damaged or truncated" + (": " + detail if detail else ""))
    bases = {}
    times = []
    audio_end = {}
    audio_start = {}
    for line in out.decode("ascii", errors="replace").splitlines():
        m = re.match(r"#tb (\d+):\s*(\d+)/(\d+)", line)
        if m:
            bases[int(m.group(1))] = Fraction(int(m.group(2)), int(m.group(3)))
            continue
        if not line or line.startswith("#"):
            continue
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4:
            continue
        try:
            idx = int(p[0])
            pts = int(p[2])
            dur = int(p[3])
        except ValueError:
            continue
        tb = bases.get(idx, Fraction(1, 1000))
        t = float(pts * tb)
        if idx == 0:
            times.append((t, float(dur * tb)))
        else:
            audio_start[idx] = min(t, audio_start.get(idx, t))
            audio_end[idx] = max(t + float(dur * tb), audio_end.get(idx, t))
    if not times:
        raise ValueError("the video contains no decodable frames")
    times.sort()
    first = times[0][0]
    last, last_duration = times[-1]
    if len(times) > 1:
        intervals = [times[i + 1][0] - times[i][0] for i in range(len(times) - 1)]
        positive = sorted(d for d in intervals if d > 0)
        typical = positive[len(positive) // 2] if positive else 0
    else:
        intervals = []
        typical = 1 / info["fps"] if info["fps"] > 0 else 0
    if last_duration <= 0:
        last_duration = typical
    duration = last + last_duration - first
    if duration <= 0:
        raise ValueError("the video duration cannot be determined")
    measured_fps = (len(times) - 1) / (last - first) if len(times) > 1 and last > first else info["fps"]
    if info["fps"] <= 0:
        info["fps"] = measured_fps
    variable = bool(typical and any(abs(d - typical) > max(.002, typical * .25) for d in intervals))
    info.update(frame_count=len(times), duration_seconds=round(duration, 6),
                container_duration_seconds=None if info["duration_seconds"] is None else round(info["duration_seconds"], 6),
                variable_frame_rate=variable)
    # The container can carry a longer audio track; report and check the whole playable length.
    origin = min([first] + list(audio_start.values()))
    end = max([last + last_duration] + list(audio_end.values()))
    info["audio_extends_video"] = bool(audio_end and end - origin > duration + .05)
    return times


def sample_size(w, h, maximum=320):
    if max(w, h) <= maximum:
        return w, h
    f = maximum / max(w, h)
    return max(1, int(round(w * f))), max(1, int(round(h * f)))


def detail(frame, w, h, bg):
    if w < 3 or h < 3:
        return None
    gray = [0.0] * (w * h)
    for i in range(w * h):
        j = i * 4
        a = frame[j + 3] / 255
        r = frame[j] * a + bg[0] * (1 - a)
        g = frame[j + 1] * a + bg[1] * (1 - a)
        b = frame[j + 2] * a + bg[2] * (1 - a)
        gray[i] = .299 * r + .587 * g + .114 * b
    total = squares = 0.0
    for y in range(1, h - 1):
        row = y * w
        for x in range(1, w - 1):
            i = row + x
            v = gray[i - w] + gray[i + w] + gray[i - 1] + gray[i + 1] - 4 * gray[i]
            total += v
            squares += v * v
    n = (w - 2) * (h - 2)
    mean = total / n
    return max(0.0, squares / n - mean * mean)


def samples(ffmpeg, path, info, times, s):
    count = len(times)
    n = min(count, s["samples"])
    indices = [0] if n == 1 else [round(i * (count - 1) / (n - 1)) for i in range(n)]
    w, h = sample_size(info["width"], info["height"])
    # times are sorted; select by decoded frame order.
    expr = "+".join(r"eq(n\,{})".format(i) for i in indices)
    vf = f"select={expr},scale={w}:{h}:flags=area{range_filter(info, 'pc')},format=rgba"
    args = ["-v", "error", "-xerror"] + input_args(path, info)
    args += ["-map", f"0:{info['video_index']}", "-vf", vf, "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
    _, data, _ = run_ff(ffmpeg, args)
    size = w * h * 4
    if len(data) != size * len(indices):
        raise ValueError("could not decode all sampled video frames")
    bg = [int(s["background"][i:i + 2], 16) for i in (1, 3, 5)]
    result = []
    for k, idx in enumerate(indices):
        frame = data[k * size:(k + 1) * size]
        score = detail(frame, w, h, bg)
        alphas = frame[3::4]
        result.append({
            "frame": idx,
            "time_seconds": round(times[idx][0] - times[0][0], 6),
            "detail_score": None if score is None else round(score, 4),
            "transparent": min(alphas) < 255,
            "visible": max(alphas) > 0,
        })
    return result


def check(info, frames, s):
    items = []
    w, h = info["width"], info["height"]
    d = info["duration_seconds"]
    if info["format"] not in FORMATS:
        add(items, "format", "error", f"The video container is {info['format']}; accepted containers are MP4 and MOV.",
            "Prepare an MP4 copy.", True)
    ext = info["extension"]
    equivalent = ext == info["format"] or (ext in ("mp4", "m4v") and info["format"] in ("mp4", "m4v") and ext == "m4v")
    if not equivalent:
        add(items, "extension", "error", f"The file ending .{ext} does not match the actual {info['format']} content.",
            "Prepare a copy with the correct file ending.", True)
    if s["bytes_limit"] and info["size_bytes"] > s["bytes_limit"]:
        add(items, "file_size", "error", f"The file is {info['size_bytes']} bytes; the limit is {s['bytes_limit']} bytes.",
            "Prepare a compressed copy.", True)
    if s["low"] and min(w, h) < s["low"]:
        if s["advisory_min"]:
            add(items, "low_resolution", "warning",
                f"The video is {w}x{h}; the shorter side is below the generic recommendation of {s['low']} pixels.",
                "Use a larger original, or set min_side and upscale to require a larger copy.")
        else:
            add(items, "low_resolution", "error", f"The video is {w}x{h}; the shorter side must be at least {s['low']} pixels.",
                "Use a larger original or prepare with upscale enabled.", s["upscale"])
    if s["high"] and max(w, h) > s["high"]:
        add(items, "high_resolution", "error", f"The video is {w}x{h}; the longer side must be at most {s['high']} pixels.",
            "Prepare a smaller copy.", True)
    if s["aspects"] and not any(matches(w, h, r) for _, r in s["aspects"]):
        add(items, "aspect_ratio", "error", f"The displayed aspect ratio is {w}:{h}; allowed ratios are {s['aspect']}.",
            "Prepare a padded copy, or use fit=crop.", True)

    rotation = info["rotation"]
    orthogonal = abs(rotation / 90 - round(rotation / 90)) < .001
    if not orthogonal:
        add(items, "orientation", "error", f"The video has an unsupported rotation of {rotation:g} degrees.",
            "Rotate the video to a multiple of 90 degrees first.")
    elif abs(rotation) > .001 or info.get("mirrored"):
        add(items, "orientation", "warning", f"The video has orientation metadata (rotation {rotation:g} degrees).",
            "Prepare a copy with orientation applied to its frames.", True)
    if info["sample_aspect_ratio"] != "1:1":
        add(items, "pixel_aspect", "warning", "The video uses non-square pixels.",
            "Prepare a copy with square pixels.", True)

    if s["min_seconds"] and d < s["min_seconds"]:
        add(items, "duration", "error", f"The video lasts {d:g} seconds; the minimum is {s['min_seconds']:g} seconds.",
            "Use a longer video. This tool does not invent missing motion.")
    if s["max_seconds"] and d > s["max_seconds"]:
        add(items, "duration", "error", f"The video lasts {d:g} seconds; the maximum is {s['max_seconds']:g} seconds.",
            "Choose trim=start or trim=end to keep that part of the video.", s["trim"] != "stop")

    fps = info["fps"]
    if s["min_fps"] and (fps <= 0 or fps < s["min_fps"] - .001):
        add(items, "frame_rate", "error", f"The video frame rate is {fps:g}; the minimum is {s['min_fps']:g}.",
            "Prepare a copy at the minimum frame rate.", True)
    if s["max_fps"] and fps > s["max_fps"] + .001:
        add(items, "frame_rate", "error", f"The video frame rate is {fps:g}; the maximum is {s['max_fps']:g}.",
            "Prepare a copy at the maximum frame rate.", True)
    if info["variable_frame_rate"]:
        add(items, "variable_frame_rate", "info", "The video has a variable frame rate.",
            "A rewritten copy uses a constant frame rate.")

    if info["video_codec"] != "h264":
        add(items, "video_codec", "warning",
            f"The video codec is {info['video_codec']}; H.264 is the generic compatibility format.",
            "Prepare an H.264 copy.", True)
    if info["pixel_format"] not in ("yuv420p", "yuvj420p"):
        add(items, "pixel_format", "warning",
            f"The pixel format is {info['pixel_format'] or 'unknown'}; yuv420p is the generic compatibility format.",
            "Prepare an 8-bit yuv420p copy.", True)
    if w % 2 or h % 2:
        add(items, "odd_dimensions", "warning", f"The video dimensions {w}x{h} are not both even.",
            "Prepare a copy padded to even dimensions.", True)
    if info["hdr"]:
        add(items, "hdr", "warning", "The video uses HDR colours.", "Prepare a copy converted to standard colours.", True)

    if frames and not any(f["visible"] for f in frames):
        add(items, "empty_video", "error", "All sampled video frames are completely transparent.",
            "Use a video with a visible subject.")
    elif info["alpha_channel"]:
        actual = any(f["transparent"] for f in frames)
        if actual:
            message = "The video contains transparent frames."
        else:
            message = "The video has an alpha channel; transparency may occur outside the sampled frames."
        if s["transparency"] == "stop":
            add(items, "transparency", "error", message, "Set transparency=flatten to prepare an opaque copy.")
        else:
            add(items, "transparency", "warning", message,
                f"Prepare a copy flattened onto {s['background']}.", True)

    if s["sound"] == "remove" and info["audio"]:
        add(items, "sound", "warning", "The video contains sound, which the current setting removes.",
            "Prepare a copy without sound.", True)
    elif info["audio"]:
        bad = [a["codec"] for a in info["audio"] if a["codec"] != "aac"]
        if bad:
            add(items, "audio_codec", "warning", "The video contains non-AAC sound: " + ", ".join(bad) + ".",
                "Prepare a copy with AAC sound.", True)
        if info["audio_extends_video"] and s["max_seconds"]:
            add(items, "audio_duration", "warning", "The sound continues after the last video frame.",
                "Prepare a copy whose sound ends with the picture.", True)

    important = [x for x in info["extra_streams"] if x["type"] in ("Subtitle", "Video", "Attachment")]
    if important:
        kinds = ", ".join(sorted(set("attached picture" if x["attached_picture"] else x["type"].lower() for x in important)))
        remove = s["extra_streams"] == "remove"
        add(items, "extra_streams", "info" if remove else "warning",
            f"The video contains additional streams: {kinds}.",
            "Set extra_streams=remove if a rewritten copy may leave these streams out.", remove)

    if info["metadata_keys"]:
        add(items, "metadata", "warning" if s["strip_metadata"] else "info",
            "The video contains metadata" + (" including location data." if info["has_location"] else "."),
            "Set strip_metadata=true when preparing to remove metadata.", s["strip_metadata"])

    blurry = [f for f in frames if s["blur_threshold"] and f["detail_score"] is not None
              and f["detail_score"] < s["blur_threshold"]]
    if blurry:
        at = ", ".join(f"{f['time_seconds']:g}s" for f in blurry)
        add(items, "blur", "warning", f"{len(blurry)} of {len(frames)} sampled frames may be blurry or have little detail ({at}).",
            "Use a sharper video. Preparing a copy does not sharpen the video.")
    return items


def geometry(info, s, extra=1.0):
    w, h = info["width"], info["height"]
    crop = (0, 0, w, h)
    cw, ch = w, h
    change = bool(s["aspects"] and not any(matches(w, h, r) for _, r in s["aspects"]))
    if change:
        r = min(s["aspects"], key=lambda x: abs(math.log((w / h) / x[1])))[1]
        if s["fit"] == "pad":
            if w / h > r:
                ch = max(h, int(round(w / r)))
            else:
                cw = max(w, int(round(h * r)))
        else:
            if w / h > r:
                cw = max(1, min(w, int(round(h * r))))
            else:
                ch = max(1, min(h, int(round(w / r))))
            x, y = (w - cw) // 2, (h - ch) // 2
            crop = (x, y, x + cw, y + ch)

    low = 0 if s["advisory_min"] else s["low"]
    high = s["high"]
    scale = 1.0
    if high and max(cw, ch) > high:
        scale = high / max(cw, ch)
    scale *= extra
    if low and min(cw, ch) * scale < low:
        if extra < 1:
            raise ValueError("cannot reduce the file size further without going below min_side")
        if not s["upscale"]:
            raise ValueError(f"the prepared video would have a shorter side below {low} pixels; "
                             "use a larger original or set upscale=true")
        scale = low / min(cw, ch)
        if high and max(cw, ch) * scale > high + 1e-6:
            raise ValueError("min_side and max_side cannot both be met with this aspect ratio; change the limits or aspect")

    fw, fh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))

    def even(value):
        if value % 2 == 0:
            return max(2, value)
        if not high or value + 1 <= high:
            return value + 1
        return value - 1

    fw, fh = even(fw), even(fh)
    if high and max(fw, fh) > high:
        raise ValueError("the prepared video cannot meet max_side with even dimensions")
    if low and min(fw, fh) < low:
        # Odd minimum requires the next even size.
        def raise_to_min(a, b):
            target = low + low % 2
            return target, even(max(b, int(math.ceil(b * target / a))))
        if fw < low:
            fw, fh = raise_to_min(fw, fh)
        if fh < low:
            fh, fw = raise_to_min(fh, fw)
        if high and max(fw, fh) > high:
            raise ValueError("min_side and max_side cannot both be met with even video dimensions")
    if fw * fh > MAX_PIXELS:
        raise ValueError(f"the prepared video would be larger than {MAX_PIXELS:,} pixels")

    src_w, src_h = crop[2] - crop[0], crop[3] - crop[1]
    factor = min(fw / src_w, fh / src_h)
    # Use the full canvas when the aspect difference is only rounding, unless this would visibly stretch it.
    if not change or s["fit"] == "crop":
        if abs((fw / fh) / (src_w / src_h) - 1) <= .02:
            rw, rh = fw, fh
        else:
            rw, rh = max(1, min(fw, round(src_w * factor))), max(1, min(fh, round(src_h * factor)))
    else:
        rw, rh = max(1, min(fw, round(src_w * factor))), max(1, min(fh, round(src_h * factor)))
    ox, oy = (fw - rw) // 2, (fh - rh) // 2
    return {"crop": crop, "content": (rw, rh), "canvas": (fw, fh), "offset": (ox, oy)}


def frame_rate(info, s):
    fps = info["fps"] if info["fps"] and info["fps"] > 0 else 30.0
    if s["min_fps"] and fps < s["min_fps"]:
        fps = float(s["min_fps"])
    if s["max_fps"] and fps > s["max_fps"]:
        fps = float(s["max_fps"])
    # Restore common fractional rates displayed as rounded decimals.
    for standard in (Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001),
                     Fraction(120000, 1001)):
        if abs(fps - float(standard)) < .006:
            fps = float(standard)
            return standard
    return Fraction(fps).limit_denominator(100000)


def hdr_filter(info):
    if not info["hdr"]:
        return ""
    return (info["hdr_setparams"] +
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=rgba,")


def encode(ffmpeg, path, dest, info, s, plan, start, length, rate, tmp, bitrate=0):
    w, h = info["width"], info["height"]
    x0, y0, x1, y1 = plan["crop"]
    rw, rh = plan["content"]
    fw, fh = plan["canvas"]
    ox, oy = plan["offset"]
    fps = f"{rate.numerator}/{rate.denominator}"
    chain = []
    # Align the chosen video track and all sound tracks to the same starting point.
    offset = info.get("_video_offset", 0.0)
    vs = start + offset
    chain.append(f"setpts=PTS-STARTPTS")
    if start > 0:
        chain.append(f"trim=start={num(float(start))},setpts=PTS-STARTPTS")
    chain.append(f"trim=duration={num(float(length))},setpts=PTS-STARTPTS")
    hdr = hdr_filter(info)
    if hdr:
        chain.append(hdr.rstrip(","))
    source_range = ":in_range=pc:out_range=pc" if hdr else range_filter(info)
    chain += [f"scale={w}:{h}:flags=lanczos{source_range}", "setsar=1"]
    if (x0, y0, x1, y1) != (0, 0, w, h):
        # RGB working format avoids chroma-dependent rounding in the crop filter.
        chain += ["format=rgba", f"crop=w={x1-x0}:h={y1-y0}:x={x0}:y={y0}:exact=1"]
    chain += [f"scale={rw}:{rh}:flags=lanczos", "setsar=1", f"fps={fps}", "format=rgba"]

    bg = "0x" + s["background"][1:]
    graph = (
        f"[0:{info['video_index']}]" + ",".join(chain) + "[fg];"
        + f"color=c={bg}:s={fw}x{fh}:r={fps}:d={num(float(length))},format=rgba[bg];"
        + f"[bg][fg]overlay=x={ox}:y={oy}:shortest=1:format=rgb,"
        + "scale=in_range=pc:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1[v]"
    )
    audio = info["audio"] if s["sound"] == "keep" else []
    for j, a in enumerate(audio):
        # Use a common origin so delayed audio retains its timing.
        delay = a.get("_offset", 0.0)
        parts = ["asetpts=PTS-STARTPTS"]
        if a.get("_leading", 0):
            parts += [f"atrim=start={num(float(a['_leading']))}", "asetpts=PTS-STARTPTS"]
        if delay > .0005:
            ms = int(round(delay * 1000))
            parts.append(f"adelay={ms}:all=1")
        parts += [f"atrim=start={num(float(start))}:end={num(float(start + length))}",
                  "asetpts=PTS-STARTPTS", "apad", f"atrim=duration={num(float(length))}"]
        graph += f";[0:{a['index']}]" + ",".join(parts) + f"[a{j}]"

    fmt = "mov" if s["output_format"] == "mov" else "mp4"
    base = ["-v", "error", "-y", "-xerror"] + input_args(path, info)
    output = ["-filter_complex", graph, "-map", "[v]"]
    for j in range(len(audio)):
        output += ["-map", f"[a{j}]"]
    output += ["-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
               "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
               "-color_range", "tv"]
    metadata = ["-map_metadata", "-1" if s["strip_metadata"] else "0",
                "-map_chapters", "-1"]
    if s["strip_metadata"]:
        metadata += ["-map_metadata:s", "-1"]
    else:
        for j, a in enumerate(audio):
            metadata += [f"-map_metadata:s:a:{j}", f"0:s:{a['index']}"]
    metadata += ["-metadata:s:v:0", "rotate=0"]
    finish = ["-t", num(float(length)), "-sn", "-dn", "-movflags", "+faststart", "-f", fmt, dest]

    if not bitrate:
        args = base + output + ["-crf", "20"]
    else:
        log = os.path.join(tmp, "pass")
        # The first pass encodes only the picture.
        first_graph = graph.split(";[0:")[0]
        first = base + ["-filter_complex", first_graph, "-map", "[v]", "-c:v", "libx264", "-preset", "fast",
                        "-pix_fmt", "yuv420p", "-b:v", str(bitrate), "-pass", "1", "-passlogfile", log,
                        "-an", "-t", num(float(length)), "-f", "null", os.devnull]
        run_ff(ffmpeg, first)
        args = base + output + ["-b:v", str(bitrate), "-pass", "2", "-passlogfile", log]
    if audio:
        args += ["-c:a", "aac", "-b:a", "96000" if bitrate else "128000", "-ar", "48000"]
    run_ff(ffmpeg, args + metadata + finish)


def limits(s):
    p = PRESETS[s["preset"]]
    overridden = [k for k in ("max_file_mb", "min_side", "max_side") if s[k] != -1]
    overridden += [k for k in ("min_seconds", "max_seconds", "min_fps", "max_fps") if s[k]]
    if s["aspect"] != "keep":
        overridden.append("aspect")
    return {
        "formats": FORMATS,
        "max_file_bytes": s["bytes_limit"] or None,
        "min_side": s["low"] or None,
        "min_side_kind": "generic recommendation" if s["advisory_min"] else "configured limit",
        "max_side": s["high"] or None,
        "aspect": s["aspect"],
        "min_seconds": s["min_seconds"] or None,
        "max_seconds": s["max_seconds"] or None,
        "min_fps": s["min_fps"] or None,
        "max_fps": s["max_fps"] or None,
        "blur_threshold": s["blur_threshold"],
        "bytes_per_mb": 1000000,
        "source": DOCS.get(s["preset"]),
        "source_checked": CHECKED if s["preset"] in DOCS else None,
        "documented_by_imagineart": [k for k in p["documented"] if k not in overridden],
        "overridden": overridden,
        "note": ("Only the fields listed in documented_by_imagineart come from ImagineArt documentation. "
                 "Other values are generic or set by the caller. MB is counted conservatively as 1,000,000 bytes."),
    }


def public(info):
    return {k: v for k, v in info.items()
            if k not in ("demuxer", "hdr_setparams", "display_width_before_square_pixels")
            and not k.startswith("_") and k != "audio"} | {
                "audio": [{k: v for k, v in a.items() if not k.startswith("_") and k != "description"}
                          for a in info["audio"]]}


def package(out_dir, report, media=None):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "reference.zip")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        entry = zipfile.ZipInfo("report.json", date_time=(1980, 1, 1, 0, 0, 0))
        entry.external_attr = 0o644 << 16
        z.writestr(entry, json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
        if media:
            entry = zipfile.ZipInfo(os.path.basename(media), date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o644 << 16
            with open(media, "rb") as src, z.open(entry, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst)
    messages = [f"{i['severity']}: {i['message']} {i['suggestion']}" for i in report["remaining"]
                if i["severity"] in ("error", "warning")]
    return {"package": {"path": path, "format": "zip",
                        "props": {"ready": report["ready"], "action": report["action"],
                                  "prepared": media is not None, **({"warnings": messages} if messages else {})}}}


def analyse(ffmpeg, path, s):
    info = probe(ffmpeg, path)
    if abs(info["rotation"] / 90 - round(info["rotation"] / 90)) >= .001:
        # Do not pretend to sample an unsupported orientation as if it were upright.
        raise ValueError(f"unsupported video rotation of {info['rotation']:g} degrees; rotate it by a multiple of 90 first")
    times = scan(ffmpeg, path, info)
    frames = samples(ffmpeg, path, info, times, s)
    items = check(info, frames, s)
    return info, frames, items


def run(ffmpeg, path, given, out_dir):
    s = settings(given)
    try:
        info, frames, items = analyse(ffmpeg, path, s)
    except Exception as exc:
        message = f"Cannot read the video: {exc}"
        if s["action"] == "prepare" or s["on_fail"] == "stop":
            raise ValueError(message) from exc
        issues = []
        add(issues, "unreadable", "error", message, "Use an undamaged video file in a supported format.")
        report = {"action": s["action"], "preset": s["preset"], "ready": False, "limits": limits(s),
                  "input": {"size_bytes": os.path.getsize(path) if os.path.isfile(path) else None},
                  "issues": issues, "remaining": issues, "changes": [], "output": None}
        return package(out_dir, report)

    source = public(info)
    source.update(aspect_ratio=round(info["width"] / info["height"], 6), samples=frames)
    report = {"action": s["action"], "preset": s["preset"],
              "ready": not any(i["severity"] == "error" for i in items),
              "limits": limits(s), "input": source, "issues": items,
              "remaining": items, "changes": [], "output": None}
    if s["action"] == "check":
        if s["on_fail"] == "stop" and not report["ready"]:
            raise ValueError("the reference video is not ready: " +
                             "; ".join(i["message"] for i in items if i["severity"] == "error"))
        return package(out_dir, report)

    blocking = [i for i in items if i["severity"] == "error" and not i["fixable"]]
    if blocking:
        raise ValueError("cannot prepare the reference video: " +
                         "; ".join(f"{i['message']} {i['suggestion']}" for i in blocking))

    requested = s["output_format"]
    rewrite = any(i["fixable"] for i in items) or (requested != "auto" and requested != info["format"]) or s["strip_metadata"]
    important = [x for x in info["extra_streams"] if x["type"] in ("Subtitle", "Video", "Attachment")]
    if rewrite and important and s["extra_streams"] != "remove":
        raise ValueError("preparing this video would remove subtitles, additional video tracks or attached pictures; "
                         "set extra_streams=remove to allow this")

    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reference-", dir=out_dir) as tmp:
        if not rewrite:
            dest = os.path.join(tmp, "reference." + info["format"])
            shutil.copyfile(path, dest)
        else:
            fmt = "mp4" if requested == "auto" else requested
            dest = os.path.join(tmp, "reference." + fmt)
            duration = info["duration_seconds"]
            start, length = 0.0, duration
            rate = frame_rate(info, s)
            if s["max_seconds"] and duration > s["max_seconds"]:
                length = float(s["max_seconds"])
                # An integer number of output frames prevents rounding beyond the requested maximum.
                whole = math.floor(length * float(rate) + 1e-7)
                if whole < 1:
                    raise ValueError("max_seconds is shorter than one video frame")
                length = whole / float(rate)
                if s["trim"] == "end":
                    start = max(0.0, duration - length)
            if s["min_seconds"] and length < s["min_seconds"]:
                raise ValueError("the trimmed video would be shorter than min_seconds; change the duration limits")

            offsets(ffmpeg, path, info)
            plan = geometry(info, s)
            changes = report["changes"]
            limit = s["bytes_limit"]
            bitrate = 0
            compressed = False
            audio_count = len(info["audio"]) if s["sound"] == "keep" else 0
            extra = 1.0
            for attempt in range(6):
                if attempt == 0 and limit and info["size_bytes"] > limit:
                    bitrate = int(limit * 8 / length * .90 - audio_count * 96000)
                if bitrate and bitrate < 10000:
                    raise ValueError("max_file_mb is too small for this video's duration; increase max_file_mb or trim the video")
                encode(ffmpeg, path, dest, info, s, plan, start, length, rate, tmp, bitrate)
                size = os.path.getsize(dest)
                if bitrate:
                    compressed = True
                if not limit or size <= limit:
                    break
                ratio = limit / size
                if bitrate:
                    bitrate = int(bitrate * ratio * .90)
                else:
                    bitrate = int(limit * 8 / length * .90 - audio_count * 96000)
                if attempt >= 2:
                    extra *= .75
                    try:
                        plan = geometry(info, s, extra)
                    except ValueError:
                        pass
            else:
                raise ValueError("cannot prepare a video within max_file_mb; increase max_file_mb or trim the video")

            if info["format"] != fmt or info["video_codec"] != "h264":
                changes.append(f"Converted {info['format']}/{info['video_codec']} to {fmt}/h264.")
            if info["extension"] != fmt:
                changes.append(f"Named the copy with the .{fmt} ending.")
            if info["rotation"] or info.get("mirrored"):
                changes.append(f"Applied video orientation ({info['rotation']:g} degrees"
                               + (", mirrored" if info.get("mirrored") else "") + ").")
            if info["sample_aspect_ratio"] != "1:1":
                changes.append("Converted non-square pixels to square pixels.")
            if info["hdr"]:
                changes.append("Converted HDR colours to standard colours.")
            if info["alpha_channel"]:
                changes.append(f"Flattened transparency onto {s['background']}.")
            if plan["crop"] != (0, 0, info["width"], info["height"]):
                changes.append("Cropped the centre to fit the requested aspect ratio.")
            if plan["content"] != plan["canvas"]:
                changes.append(f"Added {s['background']} padding around the picture.")
            if tuple(plan["canvas"]) != (info["width"], info["height"]):
                changes.append(f"Changed the frame size from {info['width']}x{info['height']} "
                               f"to {plan['canvas'][0]}x{plan['canvas'][1]}.")
                cw, ch = plan["crop"][2] - plan["crop"][0], plan["crop"][3] - plan["crop"][1]
                if plan["content"][0] > cw or plan["content"][1] > ch:
                    changes.append("Upscaling does not restore missing detail.")
            if length < duration:
                changes.append(f"Kept {length:g} seconds starting at {start:g} seconds.")
            changes.append(f"Encoded at a constant {float(rate):.5g} frames per second.")
            if s["sound"] == "remove" and info["audio"]:
                changes.append("Removed sound, as requested.")
            elif info["audio"]:
                changes.append(f"Kept {len(info['audio'])} sound track(s) as AAC.")
            if info["extra_streams"]:
                changes.append(f"Removed {len(info['extra_streams'])} additional non-audio stream(s), "
                               "such as data, subtitles or attachments.")
            if info.get("colour_range") == "full":
                changes.append("Converted full-range colours to limited-range video.")
            if info["bit_depth"] > 8:
                changes.append(f"Converted {info['bit_depth']}-bit video to 8-bit.")
            if compressed:
                changes.append("Compressed the video to meet max_file_mb.")
            if s["strip_metadata"]:
                changes.append("Removed descriptive metadata.")

        after, after_frames, remaining = analyse(ffmpeg, dest, s)
        errors = [i for i in remaining if i["severity"] == "error"]
        if errors:
            raise ValueError("the prepared video did not pass verification: " + "; ".join(i["message"] for i in errors))
        expected_audio = len(info["audio"]) if s["sound"] == "keep" else 0
        if len(after["audio"]) != expected_audio:
            raise ValueError("the prepared video did not preserve the expected sound tracks")
        output = public(after)
        output.update(file=os.path.basename(dest), samples=after_frames,
                      aspect_ratio=round(after["width"] / after["height"], 6),
                      sha256=digest(dest), unchanged=not rewrite)
        report.update(ready=True, remaining=remaining, output=output)
        return package(out_dir, report, dest)


def offsets(ffmpeg, path, info):
    """Measure each stream's start relative to the video, so sound stays synchronized."""
    args = ["-v", "error", "-xerror", "-copyts"] + input_args(path, info)
    args += ["-map", f"0:{info['video_index']}"]
    for a in info["audio"]:
        args += ["-map", f"0:{a['index']}"]
    args += ["-vf", "scale=2:2:flags=neighbor" + range_filter(info, "pc") + ",setsar=1,format=gray",
             "-fps_mode", "passthrough",
             "-c:v", "rawvideo", "-c:a", "pcm_s16le", "-f", "framecrc", "-"]
    if not info["audio"]:
        return
    _, out, _ = run_ff(ffmpeg, args)
    bases, starts = {}, {}
    for line in out.decode("ascii", errors="replace").splitlines():
        m = re.match(r"#tb (\d+):\s*(\d+)/(\d+)", line)
        if m:
            bases[int(m.group(1))] = Fraction(int(m.group(2)), int(m.group(3)))
        elif line and not line.startswith("#"):
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 4:
                try:
                    idx, pts = int(p[0]), int(p[2])
                except ValueError:
                    continue
                t = float(pts * bases.get(idx, Fraction(1, 1000)))
                starts[idx] = min(t, starts.get(idx, t))
    video_start = starts.get(0, 0.0)
    for j, a in enumerate(info["audio"], 1):
        delta = starts.get(j, video_start) - video_start
        if delta < -.02:
            # Audio starts before the picture: discard its leading part in the encoder below.
            a["_offset"] = delta
        else:
            a["_offset"] = max(0.0, delta)
    # Negative offsets are handled by prepending a trim to that audio stream.
    for a in info["audio"]:
        if a.get("_offset", 0) < 0:
            a["_leading"] = -a["_offset"]
            a["_offset"] = 0.0


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
