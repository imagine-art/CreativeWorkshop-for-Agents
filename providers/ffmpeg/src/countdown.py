"""Render a countdown slate with a beep on each number and a final tone."""
import json
import os
import shutil
import tempfile

BACKGROUNDS = ("black", "white", "#101018", "#1B2430")


def read_spec(path):
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read().strip()
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("countdown spec must be a JSON object")
    known = {
        "start", "width", "height", "fps", "background", "color", "font_size",
        "beep_hz", "final_hz", "beep_ms", "hold", "label", "end_text", "progress",
    }
    return {key: data[key] for key in known if key in data}


def clamp_int(value, low, high, name):
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a whole number") from exc
    if number < low or number > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def clamp_float(value, low, high, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if number < low or number > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def parse_color(value, fallback):
    text = str(value or fallback).strip()
    named = {"black": "black", "white": "white", "red": "red", "yellow": "yellow"}
    if text.lower() in named:
        return named[text.lower()]
    raw = text[1:] if text.startswith("#") else text
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in raw):
        raise ValueError("colour must be a name or a hex value")
    return "0x" + raw.upper()


def parse_settings(settings):
    raw = settings or {}
    parsed = {
        "start": clamp_int(raw.get("start", 5) or 5, 1, 30, "start"),
        "width": clamp_int(raw.get("width", 1280) or 1280, 160, 3840, "width"),
        "height": clamp_int(raw.get("height", 720) or 720, 90, 2160, "height"),
        "fps": clamp_int(raw.get("fps", 25) or 25, 8, 60, "fps"),
        "font_size": clamp_int(raw.get("font_size", 0) or 0, 0, 800, "font_size"),
        "beep_hz": clamp_float(raw.get("beep_hz", 880) or 880, 200, 2000, "beep_hz"),
        "final_hz": clamp_float(raw.get("final_hz", 1320) or 1320, 200, 2400, "final_hz"),
        "beep_ms": clamp_float(raw.get("beep_ms", 120) or 120, 40, 400, "beep_ms"),
        "hold": clamp_float(raw.get("hold", 1.0) or 1.0, 0.4, 3.0, "hold"),
        "background": parse_color(raw.get("background", "black"), "black"),
        "color": parse_color(raw.get("color", "white"), "white"),
        "label": str(raw.get("label", "") or "").strip(),
        "end_text": str(raw.get("end_text", "") or "").strip(),
        "progress": bool(raw.get("progress", True)),
    }
    if parsed["width"] % 2:
        parsed["width"] -= 1
    if parsed["height"] % 2:
        parsed["height"] -= 1
    if parsed["font_size"] == 0:
        parsed["font_size"] = max(48, parsed["height"] // 3)
    return parsed


def font_path(adapter):
    font = os.path.join(getattr(adapter, "FILES", ""), "Poppins-ExtraBold.ttf")
    return font if os.path.isfile(font) else None


def filter_path(path):
    return path.replace("\\", "/").replace(":", "\\:")


def write_caption(work, name, text):
    path = os.path.join(work, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return name


def draw_filter(parsed, caption_path, font, label_path=None):
    size = parsed["font_size"]
    color = parsed["color"]
    caption = filter_path(caption_path)
    draw = (
        f"drawtext=textfile='{caption}':expansion=none:fontsize={size}:fontcolor={color}:"
        f"x=(w-text_w)/2:y=(h-text_h)/2"
    )
    if font:
        draw = (
            f"drawtext=fontfile='{filter_path(font)}':textfile='{caption}':expansion=none:"
            f"fontsize={size}:fontcolor={color}:x=(w-text_w)/2:y=(h-text_h)/2"
        )
    if label_path:
        label_size = max(18, size // 6)
        label = filter_path(label_path)
        extra = (
            f",drawtext=textfile='{label}':expansion=none:fontsize={label_size}:fontcolor={color}:"
            f"x=(w-text_w)/2:y=h*0.82"
        )
        if font:
            extra = (
                f",drawtext=fontfile='{filter_path(font)}':textfile='{label}':expansion=none:"
                f"fontsize={label_size}:fontcolor={color}:x=(w-text_w)/2:y=h*0.82"
            )
        draw += extra
    return draw


def progress_filter(parsed, done):
    if not parsed["progress"]:
        return ""
    width = max(8, int(parsed["width"] * done / parsed["start"]))
    bar_h = max(6, parsed["height"] // 40)
    y = parsed["height"] - bar_h - max(8, parsed["height"] // 30)
    color = parsed["color"]
    return f",drawbox=x=0:y={y}:w={width}:h={bar_h}:color={color}:t=fill"


def render_slate(adapter, parsed, number, font, work, text=None):
    shown = str(number) if text is None else text
    clip = os.path.join(work, "count_end.mp4" if text is not None else f"count_{number}.mp4")
    caption = write_caption(work, "count_end.txt" if text is not None else f"count_{number}.txt", shown)
    label = write_caption(work, "count_label.txt", parsed["label"]) if parsed["label"] else None
    hold = parsed["hold"]
    fps = parsed["fps"]
    hz = parsed["final_hz"] if number <= 1 else parsed["beep_hz"]
    beep = parsed["beep_ms"] / 1000.0
    picture = (
        f"color=c={parsed['background']}:s={parsed['width']}x{parsed['height']}:"
        f"d={hold:.3f}:r={fps}"
    )
    tone = f"sine=frequency={hz}:sample_rate=44100:duration={beep:.3f}"
    done = parsed["start"] if text is not None else parsed["start"] - number + 1
    vf = draw_filter(parsed, caption, font, label) + progress_filter(parsed, done)
    adapter._run([
        "-f", "lavfi", "-i", picture,
        "-f", "lavfi", "-i", tone,
        "-vf", vf,
        "-af", f"apad=whole_dur={hold:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-t", f"{hold:.3f}", clip,
    ], cwd=work)
    return clip


def concat_clips(adapter, clips, work, out):
    listing = os.path.join(work, "concat.txt")
    with open(listing, "w", encoding="utf-8") as fh:
        for clip in clips:
            fh.write(f"file '{os.path.basename(clip)}'\n")
    adapter._run(["-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", out])


def countdown(adapter, spec_path, settings, out_dir):
    merged = dict(settings or {})
    merged.update(read_spec(spec_path))
    parsed = parse_settings(merged)
    font = font_path(adapter)
    out = os.path.join(out_dir, "countdown.mp4")
    with tempfile.TemporaryDirectory(dir=os.path.abspath(out_dir)) as work:
        # Relative filter and concat paths also work inside folders containing quotes.
        if font:
            shutil.copyfile(font, os.path.join(work, "face.ttf"))
            font = "face.ttf"
        clips = [render_slate(adapter, parsed, number, font, work)
                 for number in range(parsed["start"], 0, -1)]
        if parsed["end_text"]:
            clips.append(render_slate(adapter, parsed, 0, font, work, text=parsed["end_text"]))
        concat_clips(adapter, clips, work, out)
    result = adapter._video_out(out, "mp4")
    cards = parsed["start"] + (1 if parsed["end_text"] else 0)
    result["props"].update({
        "start": parsed["start"],
        "fps": parsed["fps"],
        "hold": parsed["hold"],
        "beep_hz": parsed["beep_hz"],
        "final_hz": parsed["final_hz"],
        "font_size": parsed["font_size"],
        "seconds": round(cards * parsed["hold"], 3),
        "end_text": parsed["end_text"],
    })
    return {"video": result}
