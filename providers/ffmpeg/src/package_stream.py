"""Ladder parsing and ZIP packing for video.encode.package-stream."""
import json
import os
import zipfile

DEFAULT_HEIGHTS = (1080, 720, 480)
DEFAULT_VIDEO_KBPS = (
    (1080, 5000),
    (720, 2800),
    (480, 1400),
    (360, 800),
    (240, 500),
    (0, 300),
)


def even(n):
    n = int(n)
    if n < 2:
        return 2
    return n if n % 2 == 0 else n - 1


def default_video_kbps(height):
    for threshold, kbps in DEFAULT_VIDEO_KBPS:
        if height >= threshold:
            return kbps
    return 300


def _height_of(value):
    if isinstance(value, bool):
        raise ValueError("rendition height must be a number")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("rendition height must be a whole number")
        height = int(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        if text.endswith("p"):
            text = text[:-1]
        if not text.isdigit():
            raise ValueError(f"unknown rendition {value!r}")
        height = int(text)
    else:
        raise ValueError("each rendition must be a height or an object with height")
    if height < 2 or height > 4320:
        raise ValueError("rendition height must be from 2 to 4320")
    return height


def _bitrate(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{name} must be a whole number of kbps")
    value = int(value)
    if not low <= value <= high:
        raise ValueError(f"{name} must be from {low} to {high} kbps")
    return value


def read_ladder(value):
    if value is None:
        return [{"height": h} for h in DEFAULT_HEIGHTS]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("ladder must be a non-empty list of renditions")
        try:
            value = json.loads(text)
        except ValueError:
            raise ValueError("ladder must be a list, or that list as JSON text") from None
    if not isinstance(value, list) or not value:
        raise ValueError("ladder must be a non-empty list of renditions")
    if len(value) > 8:
        raise ValueError("ladder can have at most 8 renditions")
    items = []
    for item in value:
        if isinstance(item, dict):
            if "height" not in item:
                raise ValueError("each rendition object needs height")
            entry = {"height": _height_of(item["height"])}
            if "video_bitrate" in item and item["video_bitrate"] is not None:
                entry["video_bitrate"] = _bitrate(item["video_bitrate"], "video_bitrate", 50, 20000)
            if "audio_bitrate" in item and item["audio_bitrate"] is not None:
                entry["audio_bitrate"] = _bitrate(item["audio_bitrate"], "audio_bitrate", 32, 320)
            items.append(entry)
        else:
            items.append({"height": _height_of(item)})
    return items


def plan_renditions(ladder, source_height, source_width, audio_bitrate):
    """Lower heights above the source, drop repeats, and keep the source size if nothing fits."""
    source_height = even(source_height)
    source_width = even(source_width)
    planned = []
    seen = set()
    for item in ladder:
        height = even(min(item["height"], source_height))
        if height in seen:
            continue
        seen.add(height)
        width = even(round(source_width * height / source_height))
        planned.append({
            "height": height,
            "width": width,
            "video_bitrate": item.get("video_bitrate", default_video_kbps(height)),
            "audio_bitrate": item.get("audio_bitrate", audio_bitrate),
        })
    if not planned:
        planned.append({
            "height": source_height,
            "width": source_width,
            "video_bitrate": default_video_kbps(source_height),
            "audio_bitrate": audio_bitrate,
        })
    planned.sort(key=lambda r: r["height"], reverse=True)
    return planned


def pack_tree(stage_dir, zip_path, manifest):
    names = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(stage_dir):
            dirs.sort()
            for fname in sorted(files):
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, stage_dir).replace(os.sep, "/")
                info = zipfile.ZipInfo(rel, date_time=(2020, 1, 1, 0, 0, 0))
                with open(full, "rb") as src:
                    zf.writestr(info, src.read())
                names.append(rel)
        info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
        zf.writestr(info, json.dumps({**manifest, "files": names}, indent=2).encode("utf-8"))
        names.append("manifest.json")
    return names
