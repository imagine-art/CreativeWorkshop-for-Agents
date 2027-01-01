"""Change the timing of an animation: its speed, its direction, which part is kept and how often it plays."""
import os

from PIL import Image, ImageOps

# GIF counts in steps of 10 ms. Browsers show a GIF frame of 10 ms or less for 100 ms, and are not
# reliable much below 20 ms, so newly timed frames use this minimum.
STEP = {"gif": 10, "webp": 1, "png": 1}
SHORTEST = 20
BROWSER_DEFAULT = 100


def keep_part(durations, start, end):
    """(frame number, milliseconds) of the frames between two moments; the ends are shortened to fit."""
    kept, begins = [], 0
    for number, duration in enumerate(durations):
        shown = min(begins + duration, end) - max(begins, start)
        if shown > 0:
            kept.append((number, shown))
        begins += duration
    return kept


def in_order(frames, direction):
    if direction == "reverse":
        return frames[::-1]
    if direction == "boomerang":
        return frames + frames[-2:0:-1]          # the two ends are not shown twice in a row
    return frames


def retimed(frames, speed, step):
    """The same (frame, milliseconds) pairs at another speed.

    Each frame ends at a rounded moment of the whole animation, so rounding never adds up. A frame that would
    last less than viewers can show is left out, and its time goes to the next one.
    """
    result, clock, written = [], 0.0, 0
    for number, duration in frames:
        clock += duration / speed
        ends = round(clock / step) * step
        if ends - written >= SHORTEST:
            result.append((number, ends - written))
            written = ends
    rest = round(clock / step) * step - written
    if not result:
        return [(frames[0][0], SHORTEST)]
    if rest > 0:
        result[-1] = (result[-1][0], result[-1][1] + rest)
    return result


def _loop(wanted, fmt, original):
    """Pillow's loop count. 0 plays forever; a GIF without a count plays once, the others need 1 for that."""
    if wanted == "forever":
        return 0
    if wanted == "once":
        return None if fmt == "gif" else 1
    return original if fmt == "gif" else original or 0


def _save(pictures, times, out, fmt, loop, gif_frame):
    options = {"save_all": True, "append_images": pictures[1:], "duration": times}
    transparent = any(picture.getchannel("A").getextrema()[0] < 255 for picture in pictures)
    if loop is not None:
        options["loop"] = loop
    if fmt == "webp":
        options["lossless"] = True
        if transparent:
            options.update(background=(0, 0, 0, 0), kmax=1)
    elif fmt == "png":
        options.update(disposal=1, blend=0)
    elif transparent:
        pictures = [gif_frame(picture) for picture in pictures]
        options.update(append_images=pictures[1:], disposal=2, optimize=False)
    else:
        pictures = [picture.convert("RGB").quantize(colors=256, dither=Image.Dither.NONE) for picture in pictures]
        options.update(append_images=pictures[1:], optimize=True)
    pictures[0].save(out, format=fmt.upper(), **options)


def retime(path, settings, out_dir, *, reading, playback_frames, to_8bit, gif_frame):
    speed = float(settings.get("speed", 1.0))
    start = round(float(settings.get("start_seconds", 0.0)) * 1000)
    end = round(float(settings.get("end_seconds", 0.0)) * 1000)
    if end and end <= start:
        raise ValueError("end_seconds must be later than start_seconds")
    pictures, durations = [], []
    with reading(path) as image:
        fmt = (image.format or "").lower()
        if fmt not in STEP:
            if getattr(image, "n_frames", 1) > 1:
                raise ValueError("this has several pages or views, not an animation: use a GIF, WebP or PNG")
            fmt = "png"
        original = image.info.get("loop")
        for source in playback_frames(image, 0):
            picture = to_8bit(ImageOps.exif_transpose(source)).convert("RGBA")
            picture.info = {}                   # or the old loop count would be written again
            pictures.append(picture)
            # Read the time after the pixels: WebP only knows it once the frame is loaded.
            duration = int(image.info.get("duration", BROWSER_DEFAULT))
            durations.append(BROWSER_DEFAULT if fmt == "gif" and duration <= 10 else max(1, duration))
    out = os.path.join(out_dir, f"animation.{fmt}")
    if len(pictures) < 2:                       # a still picture stays as it is, whatever was asked
        pictures[0].save(out, format=fmt.upper(), **({"lossless": True} if fmt == "webp" else {}))
        return {"path": out, "format": fmt, "props": {
            "width": pictures[0].width, "height": pictures[0].height, "format": fmt, "frames": 1,
            "seconds": 0.0, "bytes": os.path.getsize(out),
            "warnings": ["This picture does not move, so its timing cannot change."]}}
    length = sum(durations)
    if start >= length:
        raise ValueError(f"start_seconds is past the end: the animation is {length / 1000:g} seconds long")
    kept = keep_part(durations, start, end or length)
    ordered = in_order(kept, settings.get("direction", "forward"))
    # Changing the loop count alone must not discard existing short WebP or PNG frames.
    same_timing = speed == 1 and not start and not end and settings.get("direction", "forward") == "forward"
    frames = ordered if same_timing and fmt in ("webp", "png") else retimed(ordered, speed, STEP[fmt])
    loop = _loop(settings.get("repeat", "keep"), fmt, original)
    _save([pictures[number] for number, _ in frames], [time for _, time in frames], out, fmt, loop, gif_frame)
    props = {"width": pictures[0].width, "height": pictures[0].height, "format": fmt, "frames": len(frames),
             "seconds": round(sum(time for _, time in frames) / 1000, 3), "bytes": os.path.getsize(out)}
    if len(frames) < len(ordered):
        props["warnings"] = [f"{len(ordered) - len(frames)} frames were left out: viewers cannot show them that fast."]
    return {"path": out, "format": fmt, "props": props}
