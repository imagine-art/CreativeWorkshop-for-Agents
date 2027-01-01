"""A screen recording on a gradient background, with rounded corners, a shadow and smooth zooms.

The background and its shadow are drawn once as a still picture and the recording is laid on it. A zoom then moves
over the whole framed picture: for every frame the `perspective` filter is told which rectangle to fill the screen
with. It takes fractions of a pixel, so a slow zoom does not shake.
"""
import json
import math
import re

from camera_move import _num, _piecewise

MAX_ZOOMS = 32
MAX_ZOOM = 4.0
WORK_EDGE = 3840        # the picture that is zoomed into never gets a longer side than this
FIELDS = (("at", None, 0, 86400), ("duration", 2.5, 0.2, 86400), ("x", 0.5, 0, 1), ("y", 0.5, 0, 1),
          ("zoom", 2.0, 1, MAX_ZOOM))


def read_zooms(value):
    """Check the zooms and return them as dicts with every field filled."""
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else []
        except json.JSONDecodeError:
            raise ValueError("zooms must be a JSON list")
    if not isinstance(value, list):
        raise ValueError("zooms must be a list")
    if len(value) > MAX_ZOOMS:
        raise ValueError(f"at most {MAX_ZOOMS} zooms")
    zooms = []
    for number, item in enumerate(value, 1):
        if not isinstance(item, dict) or "at" not in item:
            raise ValueError(f"zoom {number} needs a time `at` in seconds")
        unknown = sorted(set(item) - {field[0] for field in FIELDS})
        if unknown:
            raise ValueError(f"zoom {number} has unknown fields: {', '.join(unknown)}")
        zoom = {}
        for key, default, low, high in FIELDS:
            raw = item.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                raise ValueError(f"zoom {number}: {key} must be a number")
            if not low <= raw <= high:
                raise ValueError(f"zoom {number}: {key} must be from {low:g} to {high:g}")
            zoom[key] = float(raw)
        if zooms and zoom["at"] <= zooms[-1]["at"]:
            raise ValueError("give the zooms in time order")
        zooms.append(zoom)
    return zooms


def camera_path(zooms, ease):
    """Camera positions over time. Zooms that touch or overlap glide from one point to the next without zooming out."""
    frames = []

    def add(t, zoom, x, y):
        if frames and t == frames[-1]["t"] and (zoom, x, y) == (
                frames[-1]["zoom"], frames[-1]["x"], frames[-1]["y"]):
            return
        if frames and t <= frames[-1]["t"] + 1e-6:
            t = frames[-1]["t"] + 1e-3
        frames.append({"t": t, "zoom": zoom, "x": x, "y": y})

    previous = None
    for index, z in enumerate(zooms):
        end = z["at"] + z["duration"]
        move = min(ease, z["duration"] / 2)
        following = zooms[index + 1] if index + 1 < len(zooms) else None
        joined = following is not None and following["at"] <= end
        if previous is None:
            add(z["at"], 1.0, z["x"], z["y"])
        else:
            add(z["at"], previous["zoom"], previous["x"], previous["y"])
        arrival = min(z["at"] + move, following["at"]) if joined else z["at"] + move
        add(arrival, z["zoom"], z["x"], z["y"])
        if not joined:
            add(end - move, z["zoom"], z["x"], z["y"])
            add(end, 1.0, z["x"], z["y"])
        previous = z if joined else None
    return frames


def layout(source_w, source_h, width, height, padding, radius):
    """Where the recording sits on the canvas: its left, top, width, height and corner radius, all in pixels."""
    margin = padding * min(width, height)
    scale = min((width - 2 * margin) / source_w, (height - 2 * margin) / source_h)
    w, h = (max(2, 2 * int(side * scale / 2 + 0.5)) for side in (source_w, source_h))
    w, h = min(w, width), min(h, height)
    return (width - w) // 2, (height - h) // 2, w, h, radius * min(w, h)


def supersample(zooms, source_w, inner_w, width, height):
    """How much larger to compose, so that a zoom shows the real detail of the recording and not enlarged pixels."""
    deepest = max((z["zoom"] for z in zooms), default=1.0)
    return max(1.0, min(deepest, source_w / inner_w, WORK_EDGE / max(width, height)))


def rounded(radius):
    """A geq expression for a white rectangle with smooth round corners on black."""
    if radius <= 0.5:
        return "255"
    r = _num(radius)
    dx = f"max(max({r}-X-0.5,X+0.5-(W-{r})),0)"
    dy = f"max(max({r}-Y-0.5,Y+0.5-(H-{r})),0)"
    return f"255*clip({r}+0.5-hypot({dx},{dy}),0,1)"


def colours(text):
    """One or two #rrggbb colours, as two RGB triples."""
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    found = []
    for part in parts:
        match = re.fullmatch(r"#?([0-9a-fA-F]{6})", part)
        if not match:
            raise ValueError(f"{part!r} is not a colour such as #6c56e8")
        found.append(tuple(int(match[1][i:i + 2], 16) for i in (0, 2, 4)))
    if len(found) not in (1, 2):
        raise ValueError("give one colour, or two for a gradient")
    return found[0], found[-1]


def backdrop(width, height, background, place, shadow):
    """A filter graph that draws the gradient and the soft shadow under the recording, as one picture [out]."""
    first, last = colours(background)
    left, top, w, h, radius = place
    ramp = "(X/(W-1)+Y/(H-1))/2"
    channels = ":".join(f"{name}='{a}+({b - a})*{ramp}'" for name, a, b in zip("rgb", first, last))
    blur = max(1.0, 0.025 * min(width, height))
    edge = int(3 * blur) + 1         # room for the blur to fade out beyond the canvas
    return (f"color=c=black:s={width}x{height}:d=1,format=gbrp,geq={channels}[colours];"
            f"color=c=black:s={w}x{h}:d=1,format=gray,geq=lum='{rounded(radius)}',"
            f"pad={width + 2 * edge}:{height + 2 * edge}:{edge + left}:{edge + top + int(blur / 2)}:black,"
            f"gblur=sigma={blur:.3f},crop={width}:{height}:{edge}:{edge},lut=y='val*{shadow:.3f}'[soft];"
            f"color=c=black:s={width}x{height}:d=1,format=gbrp[black];[black][soft]alphamerge[dark];"
            f"[colours][dark]overlay=format=gbrp,format=gbrp[out]")


def camera(zooms, ease, place, width, height, fps):
    """The perspective filter that moves over the composed picture. x and y of a zoom are on the recording."""
    left, top, w, h, _ = place
    frames = camera_path(zooms, ease)
    for frame in frames:
        frame["x"] = (left + frame["x"] * w) / width
        frame["y"] = (top + frame["y"] * h) / height
    zoom, x, y = (re.sub(r"\bt\b", f"(on/{_num(fps)})", _piecewise(frames, key, "ease-in-out"))
                  for key in ("zoom", "x", "y"))
    x0 = f"clip(({x})*W-W/(2*({zoom})),0,W-W/({zoom}))"
    y0 = f"clip(({y})*H-H/(2*({zoom})),0,H-H/({zoom}))"
    x1, y1 = f"{x0}+W/({zoom})", f"{y0}+H/({zoom})"
    corners = (x0, y0, x1, y0, x0, y1, x1, y1)
    names = (f"{axis}{corner}" for corner in range(4) for axis in "xy")
    points = ":".join(f"{name}='{value}'" for name, value in zip(names, corners))
    # redrawing every frame is slow, so leave the others untouched
    moving = "+".join(f"between(t,{_num(a['t'])},{_num(b['t'])})" for a, b in zip(frames, frames[1:])
                      if a["zoom"] > 1 or b["zoom"] > 1)
    return f"perspective={points}:interpolation=cubic:eval=frame:enable='{moving or 0}'"
