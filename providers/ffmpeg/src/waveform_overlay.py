"""Burn a moving waveform strip onto a video picture."""
import os
import re
import subprocess

STYLES = {
    "line": ("waves", "line"),
    "bars": ("freqs", "bar"),
    "mirrored": ("waves", "cline"),
    "dots": ("waves", "point"),
}
POSITIONS = ("top", "bottom", "center", "custom")
HEX = re.compile(r"^[0-9A-Fa-f]{6}$")
SILENCE_DB = -50.0
PLATE_OPACITY = 0.45


def fail(adapter, code, message, fix):
    stop = getattr(adapter, "Stop", None)
    if stop is not None:
        raise stop(code, message, fix)
    raise ValueError(message)


def even(value):
    number = int(value)
    return number if number % 2 == 0 else number - 1


def parse_hex(value, name, allow_empty=False):
    text = str(value or "").strip()
    if allow_empty and text == "":
        return ""
    text = text.lstrip("#")
    if not HEX.match(text):
        raise ValueError(f"{name} must be a 6-digit hex colour")
    return text.upper()


def parse_settings(settings):
    raw = settings or {}
    style = str(raw.get("style", "mirrored") or "mirrored")
    if style not in STYLES:
        raise ValueError("style must be line, bars, mirrored, or dots")
    position = str(raw.get("position", "bottom") or "bottom")
    if position not in POSITIONS:
        raise ValueError("position must be top, bottom, center, or custom")
    try:
        height = int(raw.get("height", 72))
        width = int(raw.get("width", 0) or 0)
        margin = int(raw.get("margin", 8))
        custom_y = int(raw.get("y", 0) or 0)
        opacity = float(raw.get("opacity", 0.85))
    except (TypeError, ValueError) as exc:
        raise ValueError("height, width, margin, y, and opacity must be numbers") from exc
    if height < 24 or height > 480:
        raise ValueError("height must be between 24 and 480")
    if width < 0 or width > 3840:
        raise ValueError("width must be between 0 and 3840")
    if margin < 0 or margin > 200:
        raise ValueError("margin must be between 0 and 200")
    if custom_y < 0 or custom_y > 4096:
        raise ValueError("y must be between 0 and 4096")
    if opacity < 0.1 or opacity > 1:
        raise ValueError("opacity must be between 0.1 and 1")
    color = parse_hex(raw.get("color", "#7C5CFF"), "color")
    background = parse_hex(raw.get("background", ""), "background", allow_empty=True)
    return {
        "style": style,
        "position": position,
        "height": even(height),
        "width": even(width) if width else 0,
        "margin": margin,
        "y": custom_y,
        "opacity": opacity,
        "color": color,
        "background": background,
    }


def layout_strip(video_width, video_height, parsed):
    height = parsed["height"]
    width = parsed["width"] or even(video_width)
    width = min(width, even(video_width))
    if width < 16 or height < 24:
        raise ValueError("the waveform strip is too small for this picture")
    if height > video_height or width > video_width:
        raise ValueError("the waveform strip does not fit inside the picture")
    x = max(0, (video_width - width) // 2)
    margin = parsed["margin"]
    position = parsed["position"]
    if position == "top":
        y = margin
    elif position == "bottom":
        y = video_height - height - margin
    elif position == "center":
        y = (video_height - height) // 2
    else:
        y = parsed["y"]
    if x < 0 or y < 0 or x + width > video_width or y + height > video_height:
        raise ValueError("the waveform strip sits outside the picture; reduce height, margin, or y")
    return {"x": x, "y": y, "width": width, "height": height}


def peak_volume_db(adapter, path):
    proc = subprocess.run(
        [adapter.FFMPEG, "-hide_banner", "-nostdin", "-i", path, "-vn",
         "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    match = re.search(r"max_volume:\s*(-?inf|-?[\d.]+)\s*dB", proc.stderr or "")
    if not match:
        raise ValueError("could not measure the soundtrack level")
    token = match.group(1)
    if token in ("-inf", "inf"):
        return float("-inf")
    return float(token)


def require_audible(adapter, path, label):
    info = adapter._probe(path)
    if not info.get("has_audio"):
        fail(adapter, "audio.no-sound", f"{label} has no audio track",
             "choose a file with sound, or pass a separate audio track")
    peak = peak_volume_db(adapter, path)
    if peak < SILENCE_DB:
        fail(adapter, "audio.silent", f"{label} is silent, so there is no waveform to draw",
             "use a louder take, or pass a separate audio track that has sound")
    return info


def choose_sound(adapter, video_path, video_info, audio_path):
    if audio_path:
        sound_info = require_audible(adapter, audio_path, "the separate audio track")
        return audio_path, sound_info, True
    if not video_info.get("has_audio"):
        fail(adapter, "video.no-sound", "this video has no audio track to draw",
             "pass a separate audio track, or choose a video that has sound")
    require_audible(adapter, video_path, "this video")
    return video_path, video_info, False


def wave_source(style, width, height, color, rate):
    kind, mode = STYLES[style]
    size = f"{width}x{height}"
    paint = f"0x{color}"
    if kind == "freqs":
        return (f"showfreqs=s={size}:mode={mode}:ascale=log:fscale=log:"
                f"colors={paint}:win_size=1024")
    fps = max(1, int(round(rate or 25)))
    return f"showwaves=s={size}:mode={mode}:colors={paint}:rate={fps}"


def filter_graph(parsed, box, duration, sound_index, rate):
    hold = max(0.04, float(duration or 0.04))
    draw = wave_source(parsed["style"], box["width"], box["height"], parsed["color"], rate)
    opacity = parsed["opacity"]
    parts = [
        f"[{sound_index}:a]aformat=sample_fmts=fltp:channel_layouts=mono,"
        f"apad=whole_dur={hold:.3f},atrim=0:{hold:.3f},asetpts=PTS-STARTPTS,{draw},"
        f"format=yuva420p,colorchannelmixer=aa={opacity:.3f}[wave]"
    ]
    if parsed["background"]:
        parts.append(
            f"color=c=0x{parsed['background']}@{PLATE_OPACITY:.2f}:s={box['width']}x{box['height']}:"
            f"r={max(1, int(round(rate or 25)))},format=yuva420p[plate]"
        )
        parts.append("[plate][wave]overlay=0:0:shortest=1[strip]")
        overlay = "[strip]"
    else:
        overlay = "[wave]"
    parts.append("[0:v]setpts=PTS-STARTPTS[base]")
    parts.append(f"[base]{overlay}overlay={box['x']}:{box['y']}:eof_action=pass[v]")
    return ";".join(parts)


def encode_args(adapter, separate, has_video_audio):
    args = ["-map", "[v]"]
    if has_video_audio:
        args += ["-map", "0:a:0"]
    elif separate:
        args += ["-map", "1:a:0"]
    else:
        args += ["-an"]
    args += adapter._video_encode_args()
    return args


def waveform_overlay(adapter, inp, settings, out_dir, audio=None):
    video_info = adapter._probe(inp)
    if not video_info.get("has_video"):
        fail(adapter, "video.no-picture", "this file has no picture",
             "choose a video file")
    if video_info.get("width", 0) < 32 or video_info.get("height", 0) < 32:
        fail(adapter, "video.too-small", "this picture is too small for a waveform strip",
             "choose a video at least 32 by 32 pixels")
    try:
        parsed = parse_settings(settings)
        box = layout_strip(video_info["width"], video_info["height"], parsed)
    except ValueError as exc:
        fail(adapter, "settings.invalid", str(exc),
             "check style, size, colour, opacity, and placement")
    sound_path, _sound_info, separate = choose_sound(adapter, inp, video_info, audio)
    duration = float(video_info.get("duration") or 0)
    if duration <= 0:
        fail(adapter, "video.unknown-length", "the video has no measurable duration",
             "choose a video with a valid timeline")
    graph = filter_graph(parsed, box, duration, 1 if separate else 0, video_info.get("fps") or 25)
    out = os.path.join(out_dir, "waveform-video.mp4")
    command = ["-i", inp]
    if separate:
        command += ["-i", sound_path]
    command += ["-filter_complex", graph]
    command += encode_args(adapter, separate, bool(video_info.get("has_audio")))
    command += ["-t", f"{duration:.3f}", out]
    adapter._run(command)
    result = adapter._video_out(out, "mp4")
    result["props"].update({
        "waveform_height": box["height"],
        "waveform_width": box["width"],
        "position": parsed["position"],
        "style": parsed["style"],
        "x": box["x"],
        "y": box["y"],
        "sound_source": "audio" if separate else "video",
    })
    return {"video": result}
