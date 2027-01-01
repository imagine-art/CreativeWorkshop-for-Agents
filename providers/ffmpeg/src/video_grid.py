"""Several videos playing together in a grid: every clip gets a cell of the same size on one clock."""
import math
import os
import shutil
import tempfile

SHAPES = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:5": (4, 5)}
MOST = 9
LARGEST = 8192      # pixels along one side, more than players and the encoder handle well


def grid(count, columns):
    """Columns and rows for some clips. Columns that would stay empty are left out."""
    columns = min(columns, count)
    return columns, -(-count // columns)


def cell_size(width, shape):
    across, down = SHAPES[shape]
    even = max(2, width // 2 * 2)
    return even, max(2, round(even * down / across / 2) * 2)


def places(count, columns, width, height, gap):
    """The left top corner of every cell, row by row."""
    return [(n % columns * (width + gap), n // columns * (height + gap)) for n in range(count)]


def play_length(lengths, which):
    return min(lengths) if which == "shortest" else max(lengths)


def _choice(s, name, default, options):
    value = str(s.get(name, default))
    if value not in options:
        raise ValueError(f"{name} must be one of: {', '.join(options)}")
    return value


def _number(s, name, default, low, high):
    value = int(s.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _clips(kit, inp, s):
    clips = [inp] + (kit._split_paths(str(s.get("extra_videos") or "")) or [inp])
    if len(clips) > MOST:
        raise kit.Stop("video.too-many-clips", f"{len(clips)} videos were given and a grid holds {MOST}", "leave some out, or make two grids")
    infos = []
    for path in clips:
        if not os.path.isfile(path):
            raise kit.Stop("video.missing-clip", f"video not found: {path}", "check the paths in extra_videos, with commas between them")
        info = kit._probe(path, exclude_cover_art=True)
        if not info["has_video"]:
            raise kit.Stop("video.no-picture", f"{os.path.basename(path)} has no moving picture", "give only videos")
        info["duration"] = info["duration"] or kit._measure(path) or 1 / (info["fps"] or 25)
        infos.append(info)
    return clips, infos


def _cell(kit, n, info, size, fit, background, rate, length):
    """One clip in the size of a cell, on the common clock, in ordinary colours."""
    width, height = size
    if fit == "cover":
        shape = f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos:{{}},crop={width}:{height}"
    else:
        shape = (f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos:{{}},"
                 f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:{background}")
    matrix = "bt709" if info["bt709"] or info["hdr"] else "bt601"
    # start_time=0 shows the first picture from the start when the sound begins before it
    return (f"[{n}:V:0]{kit._sdr(info)}{kit._square(info)}{shape.format(f'in_color_matrix={matrix}:out_color_matrix=bt709')},"
            f"setsar=1,fps={rate:.6f}:start_time=0,format=yuv420p,tpad=stop=-1:stop_mode=clone,trim=end={length:.6f}")


def _label_font(kit, text, folder):
    """The bundled font, or one from the computer for letters that it lacks."""
    own = os.path.join(kit.FILES, "Poppins-Medium.ttf")
    path = own if os.path.isfile(own) else kit._system_font()
    if not path:
        raise kit.Stop("provider.missing-font", "the label font is not downloaded yet", "run: bin/cw add ffmpeg")
    try:
        kit._require_font_chars(text, path)
    except ValueError:
        path = kit._system_font() or path
        kit._require_font_chars(text, path)
    stem = "label" if path == own else "fallback"
    copy = os.path.join(folder, stem + os.path.splitext(path)[1].lower())
    if not os.path.exists(copy):
        shutil.copyfile(path, copy)
    return path, os.path.basename(copy)


def _label(kit, text, size, folder):
    """A caption in the lower left corner of a cell, made smaller until it fits."""
    width, height = size
    path, name = _label_font(kit, text, folder)
    letters = max(10, round(min(width, height) * 0.07))
    inset, room = max(4, round(letters * 0.6)), width - 2 * max(4, round(letters * 0.6)) - letters
    wide = kit._title_size(text, letters, path)[0]
    if math.isfinite(wide) and wide > room:
        letters = max(6, int(letters * room / wide))
    border = max(2, round(letters * 0.4))
    return (f"drawtext=fontfile={name}:text='{kit._ff_escape(text)}':expansion=none:fontsize={letters}:fontcolor=white"
            f":box=1:boxcolor=black@0.6:boxborderw={border}:x={inset + border}:y=h-{inset + border + round(letters * 1.5)}:y_align=font")


def _sound(kit, mode, cell, infos, length):
    """The filter for the sound, and a remark when there is none to give."""
    heard = [cell - 1] if mode == "first" else list(range(len(infos))) if mode == "mix" else []
    silent = [n for n in heard if not infos[n]["has_audio"]]
    heard = [n for n in heard if infos[n]["has_audio"]]
    if not heard:
        return "", [f"Clip {cell} has no sound, so the grid is silent."] if mode == "first" else ["None of the clips has sound."] if silent else []
    common = kit._common_sound([infos[n] for n in heard])[1]
    parts = [f"[{n}:a:0]{kit.SOUND_FROM_START},{same},apad,atrim=end={length:.6f}[s{n}]" for n, same in zip(heard, common)]
    if len(heard) == 1:
        return f"{parts[0]};[s{heard[0]}]anull[aout]", []
    # full level for all of them would clip, and an equal share each would be too quiet
    parts.append("".join(f"[s{n}]" for n in heard) + f"amix=inputs={len(heard)}:duration=longest:normalize=0,"
                 f"volume={1 / math.sqrt(len(heard)):.4f},alimiter=limit=0.95:level=false[aout]")
    return ";".join(parts), []


def render(inp, s, out_dir, kit):
    columns = _number(s, "columns", 2, 1, 3)
    width = _number(s, "cell_width", 640, 120, 1920)
    gap = _number(s, "gap", 8, 0, 64)
    aspect = _choice(s, "cell_aspect", "16:9", SHAPES)
    fit = _choice(s, "fit", "cover", ("cover", "contain"))
    audio = _choice(s, "audio", "first", ("first", "mix", "none"))
    short = _choice(s, "short_clips", "hold", ("hold", "loop"))
    until = _choice(s, "length", "longest", ("longest", "shortest"))
    background = "0x%02x%02x%02x" % kit._rgba(str(s.get("background", "black")).strip() or "black")[:3]
    clips, infos = _clips(kit, inp, s)
    cell = _number(s, "audio_cell", 1, 1, MOST)
    if cell > len(clips):
        raise ValueError(f"audio_cell is {cell} and there are only {len(clips)} videos")
    labels = [name.strip() for name in str(s.get("labels") or "").split(",")]
    if len(labels) > len(clips):
        raise ValueError(f"{len(labels)} labels were given for {len(clips)} videos")

    size = cell_size(width, aspect)
    columns, rows = grid(len(clips), columns)
    corners = places(len(clips), columns, *size, gap)
    full = [kit._even(side + 1) for side in (columns * (size[0] + gap) - gap, rows * (size[1] + gap) - gap)]
    if max(full) > LARGEST:
        raise kit.Stop("video.grid-too-large", f"The grid would be {full[0]} by {full[1]} pixels", "use a smaller cell_width")
    length = play_length([info["duration"] for info in infos], until)
    rate = min(60, max(kit._playback_rate(info) for info in infos))

    out = os.path.join(out_dir, "grid.mp4")
    with tempfile.TemporaryDirectory(dir=out_dir) as stage:
        args, graph = [], []
        for n, (path, info) in enumerate(zip(clips, infos)):
            if short == "loop" and info["duration"] < length - 0.02:
                args += ["-stream_loop", "-1"]
            args += ["-i", os.path.abspath(path)]
            picture = _cell(kit, n, info, size, fit, background, rate, length)
            if n < len(labels) and labels[n]:
                picture += "," + _label(kit, labels[n], size, stage)
            graph.append(f"{picture}[c{n}]")
        spots = "|".join(f"{x}_{y}" for x, y in corners)
        graph.append("".join(f"[c{n}]" for n in range(len(clips))) + f"xstack=inputs={len(clips)}:layout={spots}:fill={background},"
                     f"pad={full[0]}:{full[1]}:0:0:{background},setsar=1[grid]")
        sound, notes = _sound(kit, audio, cell, infos, length)
        if sound:
            graph.append(sound)
        with open(os.path.join(stage, "graph.txt"), "w", encoding="utf-8") as f:       # nine clips can pass the length Windows allows
            f.write(";".join(graph))
        kit._run([*args, "-/filter_complex", "graph.txt", "-map", "[grid]", *(["-map", "[aout]"] if sound else ["-an"]),
                  *kit._video_encode_args("mp4", crf=20), "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                  "-t", f"{length:.6f}", os.path.abspath(out)], cwd=stage, even_frame=False)
    result = kit._video_out(out, "mp4")
    result["props"].update({"clips": len(clips), "columns": columns, "rows": rows})
    if notes:
        result["props"]["warnings"] = notes
    return {"video": result}
