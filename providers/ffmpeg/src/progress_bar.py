"""A progress bar drawn over a video, cut into one part for each chapter.

The bar is written as an ASS subtitle file of rectangles. libass opens each part of it with an animated clip, so
FFmpeg draws the whole bar in one pass and it moves on every frame.
"""
import re

WAITING = "80"          # how see-through the parts still to come are, from 00 (solid) to FF (invisible)
SHORTEST_PART = 2       # pixels


def colour(value):
    """"#RRGGBB" as the blue-green-red order that ASS reads."""
    found = re.fullmatch(r"#?([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})", str(value).strip())
    if not found:
        raise ValueError(f"{value!r} is not a colour such as #FF0033")
    red, green, blue = found.groups()
    return f"&H{blue}{green}{red}&".upper()


def layout(width, height, starts, length, thickness, position):
    """The place of each part: [{start, end, left, right, top, bottom}], in seconds and pixels."""
    margin = round(min(width, height) * 0.03)
    tall = max(2, round(height * thickness))
    top = margin if position == "top" else height - margin - tall
    gap = max(2, round(width * 0.004)) if len(starts) > 1 else 0
    usable = width - 2 * margin - gap * (len(starts) - 1)
    if usable < SHORTEST_PART * len(starts):
        raise ValueError(f"{len(starts)} chapters do not fit on a picture {width} pixels wide")
    ends = list(starts[1:]) + [length]
    parts = []
    for number, (start, end) in enumerate(zip(starts, ends)):
        left = margin + gap * number + round(usable * start / length)
        right = margin + gap * number + round(usable * end / length)
        parts.append({"start": start, "end": end, "left": left, "right": max(right, left + 1),
                      "top": top, "bottom": top + tall})
    return parts


def _stamp(seconds):
    hundredths = max(0, round(seconds * 100))
    return f"{hundredths // 360000}:{hundredths // 6000 % 60:02d}:{hundredths // 100 % 60:02d}.{hundredths % 100:02d}"


def _box(part, ink, alpha, clip=""):
    left, right, top, bottom = (part[key] for key in ("left", "right", "top", "bottom"))
    return (f"{{\\an7\\pos(0,0)\\bord0\\shad0\\1c{ink}\\1a&H{alpha}&{clip}\\p1}}"
            f"m {left} {top} l {right} {top} {right} {bottom} {left} {bottom}")


def _event(layer, start, end, style, text):
    return f"Dialogue: {layer},{_stamp(start)},{_stamp(end)},{style},,0,0,0,,{text}"


def _title_size(title, width, height):
    """Text about 3.5% of the shorter side high, made smaller when a long title would leave the picture."""
    wanted = min(width, height) * 0.045
    fitting = width * 0.94 / (max(1, len(title)) * 0.6)
    return max(8, round(min(wanted, fitting)))


def _words(title):
    # A word joiner after each backslash keeps libass from reading it as a command.
    return title.replace("\\", "\\\u2060").replace("{", "\\{").replace("}", "\\}")


def script(width, height, parts, titles, color, track_color, position, font="Arial"):
    """The ASS file that draws the bar and, when titles are given, the name of the chapter being played."""
    ink, waiting = colour(color), colour(track_color)
    length = parts[-1]["end"]
    events = []
    for number, part in enumerate(parts):
        start, end = part["start"], part["end"]
        left, right, top, bottom = (part[key] for key in ("left", "right", "top", "bottom"))
        events.append(_event(0, 0, length, "Bar", _box(part, waiting, WAITING)))
        moving = (f"\\clip({left},{top},{left},{bottom})"
                  f"\\t(0,{round((end - start) * 1000)},\\clip({left},{top},{right},{bottom}))")
        events.append(_event(1, start, end, "Bar", _box(part, ink, "00", moving)))
        if end < length:
            events.append(_event(1, end, length, "Bar", _box(part, ink, "00")))
        if titles and titles[number]:
            margin = parts[0]["left"]
            space = max(2, (bottom - top) // 2 + 2)
            anchor, y = (7, bottom + space) if position == "top" else (1, top - space)
            size = _title_size(titles[number], width, height)
            text = f"{{\\an{anchor}\\pos({margin},{y})\\fs{size}}}{_words(titles[number])}"
            events.append(_event(2, start, end, "Title", text))

    edge = max(1, round(min(width, height) * 0.003))
    style = "Style: {},{},{},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,{},0,0,0,100,100,0,0,1,{},0,7,0,0,0,1"
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        style.format("Bar", font, 20, 0, 0),
        style.format("Title", font, 20, -1, edge), "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        *events, ""])
