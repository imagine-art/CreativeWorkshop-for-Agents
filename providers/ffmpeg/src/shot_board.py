"""A storyboard sheet of a finished video: one sharp picture for every shot, with its number, start and length."""
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor

LOOK_WIDTH = 160        # sharpness is judged on a small grey copy, where noise and grain hardly count
PAPER, INK, QUIET = (20, 20, 22), "0xffffff", "0xa8a8b0"
LARGEST_SHEET = 100_000_000     # pixels


def sharpness(grey, width, height):
    """How much fine detail a grey picture has: the variance of its Laplacian. Blur and black score close to 0."""
    total = squares = 0
    for y in range(1, height - 1):
        row = y * width
        above, line, below = grey[row - width:row], grey[row:row + width], grey[row + width:row + 2 * width]
        for up, down, left, right, here in zip(above[1:-1], below[1:-1], line, line[2:], line[1:-1]):
            edge = up + down + left + right - 4 * here
            total += edge
            squares += edge * edge
    count = max(1, (width - 2) * (height - 2))
    return squares / count - (total / count) ** 2


def frame_choices(start, end, rate, count):
    """Frame numbers to look at, spread over the middle of a shot. The first and last frames often belong to a transition."""
    first, last = round(start * rate), max(round(start * rate), round(end * rate) - 1)
    margin = (last - first) * 0.12
    spread = [first + margin + (last - first - 2 * margin) * (n + 0.5) / count for n in range(count)]
    return sorted({min(last, max(first, round(n))) for n in spread})


def sharpest(scores):
    """The place of the best score. Between equals, the one closest to the middle of the shot wins."""
    middle = (len(scores) - 1) / 2
    return max(range(len(scores)), key=lambda n: (round(scores[n], 3), -abs(n - middle), -n))


def shots_to_show(bounds, most):
    """Every shot as (number, start, end). When there are too many, the longest ones stay, in their own order."""
    shots = [(n, a, b) for n, (a, b) in enumerate(zip(bounds, bounds[1:]), 1)]
    kept = sorted(shots, key=lambda shot: (shot[1] - shot[2], shot[0]))[:most]
    return sorted(kept)


def clock(seconds):
    hundredths = round(seconds * 100)
    return f"{hundredths // 360000:02}:{hundredths // 6000 % 60:02}:{hundredths // 100 % 60:02}.{hundredths % 100:02}"


def _pictures(kit, inp, info, frames, tile, look, folder):
    """Read some frames of one shot, each as a tile in colour and as a small grey copy to judge."""
    args, graph = [], []
    for n, frame in enumerate(frames):
        # Keep the frame already on screen at the sample time. The next decoded frame
        # can be in a different shot when a variable-rate video holds a still picture.
        seek, rest = kit._seek(info, max(0.0, float(info["start"] + frame / info["rate"])))
        args += [*seek, "-noaccurate_seek", "-i", inp]
        pick = f"fps=fps={info['rate']}:start_time={rest:.6f}:round=up:eof_action=pass"
        graph.append(f"[{n}:V:0]{pick},trim=end_frame=1,setpts=PTS-STARTPTS,{kit._sdr(info)}{kit._square(info)}"
                     f"scale={tile[0]}:{tile[1]}:flags=lanczos,setsar=1,format=rgb24,split[a{n}][b{n}];"
                     f"[b{n}]scale={look[0]}:{look[1]}:flags=area,format=gray[g{n}]")
    ends = range(len(frames))
    graph.append("".join(f"[a{n}]" for n in ends) + f"concat=n={len(frames)}[tiles]")
    graph.append("".join(f"[g{n}]" for n in ends) + f"concat=n={len(frames)}[looks]")
    colour, grey = os.path.join(folder, "tiles.raw"), os.path.join(folder, "looks.raw")
    raw = ["-fps_mode", "passthrough", "-f", "rawvideo"]
    kit._run([*args, "-filter_complex", ";".join(graph), "-map", "[tiles]", *raw, colour, "-map", "[looks]", *raw, grey])
    found = []
    for path, size in ((colour, tile[0] * tile[1] * 3), (grey, look[0] * look[1])):
        with open(path, "rb") as f:
            data = f.read()
        found.append([data[at:at + size] for at in range(0, len(data) - size + 1, size)])
    return found


def _best_picture(kit, inp, info, shot, samples, tile, look, stage):
    number, start, end = shot
    frames = frame_choices(start, end, info["rate"], samples)
    with tempfile.TemporaryDirectory(dir=stage) as folder:
        tiles, looks = _pictures(kit, inp, info, frames, tile, look, folder)
    if not tiles or len(tiles) != len(looks):
        raise kit.Stop("video.unreadable-shot", f"No picture could be read from shot {number}, at {clock(start)}",
                       "convert the video to MP4 and retry")
    scores = [sharpness(grey, *look) for grey in looks]
    best = sharpest(scores)
    return tiles[best], float(frames[best] / info["rate"]), scores[best]


def _paste(sheet, sheet_width, tile, width, height, left, top):
    for y in range(height):
        at = ((top + y) * sheet_width + left) * 3
        sheet[at:at + width * 3] = tile[y * width * 3:(y + 1) * width * 3]


def _label_filters(kit, shots, places, tile, size):
    """Two short lines under each picture: the shot number, then when it starts and how long it lasts."""
    parts = []
    for (number, start, end), (left, top) in zip(shots, places):
        for line, (font, colour, text) in enumerate((("strong.ttf", INK, f"Shot {number}"),
                                                     ("light.ttf", QUIET, f"{clock(start)}  {end - start:.2f} s"))):
            parts.append(f"drawtext=fontfile={font}:text='{kit._ff_escape(text)}':expansion=none:fontsize={size}:fontcolor={colour}"
                         f":x={left}:y={top + tile[1] + round(size * (0.55 + 1.35 * line))}:y_align=font")
    return ",".join(parts)


def _fonts(kit, folder):
    for name, asked in (("strong.ttf", "Poppins-ExtraBold.ttf"), ("light.ttf", "Poppins-Medium.ttf")):
        path = os.path.join(kit.FILES, asked)
        if not os.path.isfile(path):
            raise kit.Stop("provider.missing-font", "the label fonts are not downloaded yet", "run: bin/cw add ffmpeg")
        shutil.copyfile(path, os.path.join(folder, name))


def _setting(s, name, default, low, high, kind=int):
    value = kind(s.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def render(inp, s, out_dir, kit):
    threshold = _setting(s, "threshold", 10, 0, 100, float)
    shortest = _setting(s, "min_shot", 0.4, 0, 60, float)
    columns = _setting(s, "columns", 4, 1, 8)
    width = _setting(s, "tile_width", 320, 120, 960)
    most = _setting(s, "max_shots", 60, 1, 200)
    samples = _setting(s, "sample_per_shot", 5, 1, 20)
    labels = kit._flag(s.get("labels"), True)

    info = kit._edit_video_info(inp)        # the clock of the picture alone: sound may run on after it
    bounds = kit._scene_boundaries(inp, info, threshold, shortest)
    shots = shots_to_show(bounds, most)
    tile = width, max(2, round(width / float(info["aspect"])))       # upright phone footage gives upright tiles
    look = LOOK_WIDTH, max(3, round(LOOK_WIDTH * tile[1] / tile[0]))

    size = min(34, max(9, round(width * 0.055)))
    band = round(size * 3.4) if labels else 0
    gap = max(8, round(width * 0.05))
    columns = min(columns, len(shots))
    rows = -(-len(shots) // columns)
    sheet_width = gap + columns * (width + gap)
    sheet_height = gap + rows * (tile[1] + band + gap)
    if sheet_width * sheet_height > LARGEST_SHEET:
        raise kit.Stop("video.sheet-too-large", f"The sheet would be {sheet_width} by {sheet_height} pixels",
                       "use a smaller tile_width, or fewer max_shots")
    places = [(gap + n % columns * (width + gap), gap + n // columns * (tile[1] + band + gap)) for n in range(len(shots))]

    out = os.path.join(out_dir, "shot-board.zip")
    with tempfile.TemporaryDirectory(dir=out_dir) as stage, tempfile.TemporaryDirectory(dir=out_dir) as pack:
        with ThreadPoolExecutor(4) as pool:
            best = list(pool.map(lambda shot: _best_picture(kit, inp, info, shot, samples, tile, look, stage), shots))
        sheet = bytearray(bytes(PAPER) * (sheet_width * sheet_height))
        for (picture, _, _), (left, top) in zip(best, places):
            _paste(sheet, sheet_width, picture, *tile, left, top)
        with open(os.path.join(stage, "sheet.raw"), "wb") as f:
            f.write(sheet)
        look_args = []
        if labels:
            _fonts(kit, stage)
            with open(os.path.join(stage, "labels.txt"), "w", encoding="utf-8") as f:
                f.write(_label_filters(kit, shots, places, tile, size))
            look_args = ["-/vf", "labels.txt"]
        png = os.path.join(os.path.abspath(pack), "shot-board.png")
        kit._run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{sheet_width}x{sheet_height}", "-i", "sheet.raw",
                  *look_args, "-frames:v", "1", png], cwd=stage)
        report = {"duration": round(info["duration"], 3), "shots_found": len(bounds) - 1, "shots_shown": len(shots),
                  "shots": [{"shot": number, "start": round(start, 3), "end": round(end, 3), "duration": round(end - start, 3),
                             "timecode": clock(start), "frame_time": round(at, 3), "sharpness": round(score, 1)}
                            for (number, start, end), (_, at, score) in zip(shots, best)]}
        with open(os.path.join(pack, "shots.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        files = kit._pack_zip(pack, out)
    return {"archive": {"path": out, "format": "zip", "props": {
        "format": "zip", "count": len(files), "shots": len(shots), "shots_found": len(bounds) - 1,
        "sheet_width": sheet_width, "sheet_height": sheet_height}}}
