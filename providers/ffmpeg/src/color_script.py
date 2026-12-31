"""The colours of a film over time: a strip with a block for every shot, and the numbers behind it."""
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict

SAMPLE = (64, 36)               # pixels that are read of each sampled frame
MOST_SAMPLES = 1500             # frames read of a long film
SAME = 0.03                     # colours closer than this in OKLab look like one
LINE, PAPER, INK = (12, 12, 14), (18, 18, 20), "0xd8d8dc"


def oklab(rgb):
    """A colour (0 to 255) in OKLab, where distances match what the eye sees."""
    r, g, b = ((v / 255 / 12.92) if v <= 10.31475 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in rgb)
    l, m, s = ((a * r + c * g + d * b) ** (1 / 3) for a, c, d in (
        (0.4122214708, 0.5363325363, 0.0514459929), (0.2119034982, 0.6806995451, 0.1073969566), (0.0883024619, 0.2817188376, 0.6299787005)))
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _apart(a, b):
    return math.dist(a, b)


def tally(frames):
    """Count the pixels of some frames in 32 steps per channel. Gives [pixels, average colour] for each step in use."""
    bins = defaultdict(lambda: [0, 0, 0, 0])
    for frame in frames:
        for r, g, b in zip(frame[0::3], frame[1::3], frame[2::3]):
            found = bins[(r >> 3) << 10 | (g >> 3) << 5 | b >> 3]
            found[0] += 1
            found[1] += r
            found[2] += g
            found[3] += b
    return [(count, (r / count, g / count, b / count)) for _, (count, r, g, b) in sorted(bins.items())]


def dominant(bins, most):
    """The main colours as [(share, colour)], the largest first. Fewer than asked when the picture has fewer."""
    points = [(count, colour, oklab(colour)) for count, colour in bins]
    total = sum(count for count, _, _ in points)
    centres = [max(points, key=lambda p: (p[0], p[1]))[2]]
    while len(centres) < most:      # next, the colour that is both common and far from those we have
        far = max(points, key=lambda p: (p[0] * min(_apart(p[2], c) for c in centres) ** 2, p[1]))
        if min(_apart(far[2], c) for c in centres) < SAME:
            break
        centres.append(far[2])
    groups = []
    for _ in range(12):
        groups = [[] for _ in centres]
        for point in points:
            groups[min(range(len(centres)), key=lambda n: _apart(point[2], centres[n]))].append(point)
        groups = [group for group in groups if group]
        moved = [tuple(sum(c * lab[k] for c, _, lab in group) / sum(c for c, _, _ in group) for k in range(3)) for group in groups]
        if len(moved) == len(centres) and all(_apart(a, b) < 1e-4 for a, b in zip(moved, centres)):
            break
        centres = moved
    colours = []
    for group in groups:
        count = sum(c for c, _, _ in group)
        colours.append((count, tuple(sum(c * rgb[k] for c, rgb, _ in group) / count for k in range(3))))
    joined = []
    for count, colour in sorted(colours, reverse=True):     # two centres can end up on one colour
        for n, (other, seen) in enumerate(joined):
            if _apart(oklab(colour), oklab(seen)) < SAME:
                joined[n] = (other + count, tuple((a * count + b * other) / (count + other) for a, b in zip(colour, seen)))
                break
        else:
            joined.append((count, colour))
    return [(count / total, tuple(round(v) for v in colour)) for count, colour in sorted(joined, reverse=True)]


def mood(bins):
    """Average brightness and saturation from 0 to 1, and warmth from -1 (all blue) to 1 (all red)."""
    total = sum(count for count, _ in bins)
    bright = sum(count * (0.2126 * r + 0.7152 * g + 0.0722 * b) for count, (r, g, b) in bins) / total / 255
    vivid = sum(count * ((max(c) - min(c)) / max(c) if max(c) else 0) for count, c in bins) / total
    warm = sum(count * (r - b) for count, (r, _, b) in bins) / total / 255
    return round(bright, 4), round(vivid, 4), round(warm, 4)


def _light(colour):
    return 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2]


def edges(bounds, width):
    """Where each block starts and ends in pixels. Every block keeps at least one pixel."""
    length, count = bounds[-1] - bounds[0], len(bounds) - 1
    marks = [round((t - bounds[0]) / length * width) for t in bounds]
    for n in range(1, count):
        marks[n] = min(width - (count - n), max(marks[n - 1] + 1, marks[n]))
    return marks


def draw(blocks, marks, width, height):
    """The strip as RGB rows: in each block the colours lie on each other, light ones on top, as high as their share."""
    columns = []
    for colours in blocks:
        stops, reach = [], 0.0
        for share, colour in sorted(colours, key=lambda c: (-_light(c[1]), c[1])):
            reach += share
            stops.append((round(reach * height), bytes(colour)))
        stops[-1] = (height, stops[-1][1])
        columns.append(stops)
    line = 2 if width >= 960 else 1
    cuts = sorted({0, height, *(stop for stops in columns for stop, _ in stops)})
    out = bytearray()
    for top, bottom in zip(cuts, cuts[1:]):
        row = bytearray()
        for n, stops in enumerate(columns):
            colour = next(colour for stop, colour in stops if stop > top)
            size = marks[n + 1] - marks[n]
            edge = line if n and size > 3 * line else 0
            row += bytes(LINE) * edge + colour * (size - edge)
        out += bytes(row) * (bottom - top)
    return bytes(out)


def clock(seconds):
    tenths = round(seconds * 10)
    hours = f"{tenths // 36000}:{tenths // 600 % 60:02}" if tenths >= 36000 else f"{tenths // 600}"
    return f"{hours}:{tenths // 10 % 60:02}" + (f".{tenths % 10}" if tenths % 10 else "")


def _samples(kit, inp, info, bounds, stage):
    """Small RGB frames for every block. Each sample is the frame that is on screen at that moment."""
    rate = min(float(info["rate"]), 12.0, max(0.5, MOST_SAMPLES / info["duration"]))
    size, path = SAMPLE[0] * SAMPLE[1] * 3, os.path.join(stage, "samples.raw")
    look = f"{kit._sdr(info)}{kit._square(info)}scale={SAMPLE[0]}:{SAMPLE[1]}:flags=area,format=rgb24"

    def read(before, filters):
        kit._run([*before, "-i", inp, "-map", "0:V:0", "-vf", f"{filters},{look}", "-fps_mode", "passthrough", "-f", "rawvideo", path])
        with open(path, "rb") as f:
            data = f.read()
        return [data[at:at + size] for at in range(0, len(data) - size + 1, size)]

    found = [[] for _ in bounds[1:]]
    block = 0
    for n, frame in enumerate(read([], f"setpts=PTS-STARTPTS,fps={rate:.6f}:round=up:start_time=0")):
        while block < len(found) - 1 and n / rate >= bounds[block + 1] - 1e-4:
            block += 1
        found[block].append(frame)
    for n, frames in enumerate(found):
        if not frames:          # shorter than the time between two samples: go and fetch its middle
            middle = info["start"] + (bounds[n] + bounds[n + 1]) / 2 - 0.5 / float(info["rate"])
            before, rest = kit._seek(info, max(0.0, middle))
            frames += read(before, f"trim=start={rest:.6f},trim=end_frame=1")[:1]
        if not frames:
            raise kit.Stop("video.unreadable-shot", f"No picture could be read at {clock(bounds[n])}", "convert the video to MP4 and retry")
    return found


def _number(s, name, default, low, high, kind=int):
    value = kind(s.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _bounds(kit, inp, info, s, width):
    by = str(s.get("by", "shot"))
    if by not in ("shot", "interval"):
        raise ValueError("by must be shot or interval")
    if by == "shot":
        bounds = kit._scene_boundaries(inp, info, _number(s, "threshold", 10, 0, 100, float), 0)
    else:
        step = _number(s, "interval", 1, 0.1, 600, float)
        count = max(1, math.ceil(info["duration"] / step - 0.1))      # a last sliver joins the block before it
        bounds = [n * step for n in range(min(count, width + 1))] + [info["duration"]]
    if len(bounds) - 1 > width // 2:
        raise kit.Stop("video.too-many-blocks", f"{len(bounds) - 1} blocks do not fit in {width} pixels",
                       "use a larger width, " + ("a higher threshold" if by == "shot" else "a longer interval"))
    return by, bounds


def _label_filters(kit, bounds, marks, top, band):
    """The start time under each block, wherever there is room for it."""
    size = max(9, round(band * 0.52))
    parts, free = [], 0
    for start, left in zip(bounds, marks[:-1]):
        text = clock(start)
        wide = len(text) * size * 0.66
        if left < free or left + wide > marks[-1]:
            continue
        free = left + wide + size * 0.6
        parts.append(f"drawtext=fontfile=label.ttf:text='{kit._ff_escape(text)}':expansion=none:fontsize={size}:fontcolor={INK}"
                     f":x={left + 3}:y={top + round((band - size) / 2)}:y_align=font")
    return ",".join(parts)


def render(inp, s, out_dir, kit):
    most = _number(s, "colors_per_shot", 3, 1, 6)
    width, height = _number(s, "width", 1600, 480, 3840), _number(s, "height", 240, 80, 1080)
    labels = kit._flag(s.get("labels"), True)
    info = kit._edit_video_info(inp)        # the clock of the picture alone: sound may run on after it
    by, bounds = _bounds(kit, inp, info, s, width)
    band = min(48, max(18, round(height * 0.12))) if labels else 0
    marks = edges(bounds, width)

    out = os.path.join(out_dir, "color-script.zip")
    with tempfile.TemporaryDirectory(dir=out_dir) as stage, tempfile.TemporaryDirectory(dir=out_dir) as pack:
        blocks, report = [], []
        for n, frames in enumerate(_samples(kit, inp, info, bounds, stage)):
            bins = tally(frames)
            colours = dominant(bins, most)
            blocks.append(colours)
            bright, vivid, warm = mood(bins)
            report.append({"number": n + 1, "start": round(bounds[n], 3), "end": round(bounds[n + 1], 3),
                           "colors": [{"hex": "#%02x%02x%02x" % colour, "share": round(share, 4)} for share, colour in colours],
                           "brightness": bright, "saturation": vivid, "warmth": warm})
        with open(os.path.join(stage, "strip.raw"), "wb") as f:
            f.write(draw(blocks, marks, width, height - band) + bytes(PAPER) * (width * band))
        write = []
        if labels:
            font = os.path.join(kit.FILES, "Poppins-Medium.ttf")
            if not os.path.isfile(font):
                raise kit.Stop("provider.missing-font", "the label font is not downloaded yet", "run: bin/cw add ffmpeg")
            shutil.copyfile(font, os.path.join(stage, "label.ttf"))
            with open(os.path.join(stage, "labels.txt"), "w", encoding="utf-8") as f:
                f.write(_label_filters(kit, bounds, marks, height - band, band))
            write = ["-/vf", "labels.txt"]
        kit._run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-i", "strip.raw", *write, "-frames:v", "1",
                  os.path.join(os.path.abspath(pack), "color-script.png")], cwd=stage)
        with open(os.path.join(pack, "color-script.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"by": by, "duration": round(info["duration"], 3), "blocks": report}, f, indent=2)
            f.write("\n")
        files = kit._pack_zip(pack, out)
    return {"script": {"path": out, "format": "zip", "props": {
        "format": "zip", "count": len(files), "blocks": len(blocks), "width": width, "height": height}}}
